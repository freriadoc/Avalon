// GGML_OP_WIN_ATTN, mode 2 (ggml_draft_attn): the attention of a drafter's block (DFlash2 of Muse Glimmer: 16 rows that all see one
// another and the window of context rows before them) in one launch per layer, by QEngine's k_attention<false, true>: the norms
// of Q and K, RoPE, Q in INT8, the block's K and V rows stored, INT8 scores, P x V, and the INT8 rows of the product that reads
// the output. The kernel, its plan (att_plan) and its key tiles (T8: INT8 K and V of 64 positions, a scale a row) are QEngine's
// (qe/, github.com/bpx03/qengine; MIT License, Copyright (c) 2026 Krzysztof Jagus, see qe/LICENSE), with the changes marked
// AVALON there.
//
// The keys: a ring of 34 tiles (DA_RING, of 64 positions) by layer and K/V head beside llama.cpp's cache. The context rows stay what
// llama.cpp writes to its cache (normed and turned, F16); the launch takes those it has not seen yet into the ring first
// (AttP::imp, the step's message says which). The block's own rows go to the ring only: they are gone when the pass ends.
// The plan of a step, its tokens, the RoPE rows and the rows to take are host work when llama.cpp sets the step's input tensor
// (GGML_CUDA_DRAFT_ATTN_STEP), copied to device tables at fixed addresses that the captured graphs read.
#include "draft-attn.cuh"

#if defined(GGML_USE_HIP)

#include "draft-attn-amd.cuh"
#include "q4g-tiles.cuh"

#include <cstring>
#include <mutex>

namespace {

struct da_state {
    bool tried = false, ok = false;
    da_ring * ring = nullptr;      // by layer
    da_rows * rows = nullptr;
    int32_t * step = nullptr;      // the message of the pass: {n, first position, imp first, imp n, cells}
    int n = 0;
    static constexpr int SLOTS = 8;   // as win-attn.cu
    void * h_step[SLOTS] = {}; cudaEvent_t h_done[SLOTS] = {}; int slot = 0;
    cudaStream_t stream = nullptr;
    ggml_backend_buffer_t owner_kv = nullptr;
    const ggml_backend_cuda_context * owner_ctx = nullptr;
};
da_state g_da[GGML_CUDA_MAX_DEVICES];
std::mutex g_da_lock;

ggml_backend_buffer_t da_kv_of(const ggml_tensor * op) {
    const ggml_tensor * kk = op->src[5];
    return kk == nullptr ? nullptr : kk->view_src ? kk->view_src->buffer : kk->buffer;
}

void da_free(da_state & s) {
    for (void * p : { (void *) s.ring, (void *) s.rows, (void *) s.step }) {
        if (p != nullptr) {
            CUDA_CHECK(cudaFree(p));
        }
    }
    for (int i = 0; i < da_state::SLOTS; ++i) {
        if (s.h_step[i] != nullptr) {
            CUDA_CHECK(cudaFreeHost(s.h_step[i]));
            CUDA_CHECK(cudaEventDestroy(s.h_done[i]));
        }
    }
}

// (g_da_lock held)
da_state & da_init(int device) {
    da_state & s = g_da[device];
    if (s.tried) {
        return s;
    }
    s.tried = true;
    if (!GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc)) {
        return s;
    }
    ggml_cuda_set_device(device);
    const size_t sz[3] = { sizeof(da_ring)*DA_LAYERS, sizeof(da_rows), DA_WORDS*sizeof(int32_t) };
    void * p[3] = {};
    bool ok = true;
    for (int i = 0; i < 3 && ok; ++i) {
        ok = cudaMalloc(&p[i], sz[i]) == cudaSuccess && cudaMemset(p[i], 0, sz[i]) == cudaSuccess;
    }
    s.ring = (da_ring *) p[0]; s.rows = (da_rows *) p[1]; s.step = (int32_t *) p[2];
    if (!ok) {
        (void) cudaGetLastError();
        da_free(s);
        s = da_state();
        s.tried = true;
        GGML_LOG_WARN("%s: no memory for the drafter's keys (%.0f MiB): the op is not offered\n", __func__, sz[0]/1048576.0);
        return s;
    }
    for (int i = 0; i < da_state::SLOTS; ++i) {
        CUDA_CHECK(cudaMallocHost(&s.h_step[i], sz[2]));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.h_done[i], cudaEventDisableTiming));
    }
    s.ok = true;
    GGML_LOG_INFO("%s: the drafter's attention in two launches a layer, %.0f MiB of keys\n", __func__, sz[0]/1048576.0);
    return s;
}

}   // namespace

bool ggml_cuda_draft_attn_supported(int device, const ggml_tensor * op) {
    static const bool on = !getenv("GGML_CUDA_DRAFT_ATTN") || atoi(getenv("GGML_CUDA_DRAFT_ATTN")) != 0;
    if (!on || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2], * kk = op->src[5], * kv = op->src[6];
    const int64_t T = q->ne[1];
    const int layer = ggml_get_op_params_i32(op, 1);
    if (T < 1 || T > DA_T || q->ne[0] != 4096 || k->ne[0] != 1024 || v->ne[0] != 1024 || ggml_nelements(op->src[3]) != 128 || ggml_nelements(op->src[7]) != 128 ||
            op->src[3]->type != GGML_TYPE_F32 || op->src[7]->type != GGML_TYPE_F32 || ggml_nelements(op->src[4]) != DA_WORDS ||
            kk->type != GGML_TYPE_F16 || kv->type != GGML_TYPE_F16 || ggml_nelements(kk) % 1024 != 0 || ggml_nelements(kk) != ggml_nelements(kv) ||
            layer < 0 || layer >= DA_LAYERS || ggml_get_op_params_f32(op, 3) <= 1.0f) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_da_lock);
    da_state & s = da_init(device);
    if (!s.ok) {
        return false;
    }
    const ggml_backend_buffer_t buf = da_kv_of(op);
    if (buf == nullptr) {
        return true;   // (asked before the cache is allocated: can a card take the op at all)
    }
    if (s.owner_kv == nullptr) {
        s.owner_kv = buf;
    }
    return s.owner_kv == buf;
}

void ggml_cuda_draft_attn_release(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_da_lock);
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
        da_state & s = g_da[device];
        if (!s.ok || (s.owner_ctx != ctx && s.owner_ctx != nullptr)) {
            continue;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        da_free(s);
        s = da_state();
    }
}

void ggml_cuda_draft_attn_step(int device, const int32_t * d, int count) {
    da_state & s = g_da[device];
    if (!s.ok) {
        return;
    }
    GGML_ASSERT(count == DA_WORDS && d[0] >= 1 && d[0] <= DA_T && d[1] >= 0 && d[3] >= 0 && d[3] <= GGML_CUDA_DRAFT_ATTN_IMP && d[2] + d[3] <= d[1]);
    ggml_cuda_set_device(device);
    s.slot = (s.slot + 1) % da_state::SLOTS;
    CUDA_CHECK(cudaEventSynchronize(s.h_done[s.slot]));
    memcpy(s.h_step[s.slot], d, (4 + d[3])*sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(s.step, s.h_step[s.slot], (4 + d[3])*sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaEventRecord(s.h_done[s.slot], s.stream));
    if (!s.stream) {
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    s.n = d[0];
}

void ggml_cuda_op_draft_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    da_state & s = g_da[ctx.device];
    GGML_ASSERT(s.ok && s.owner_kv == da_kv_of(dst) && "ggml_draft_attn: the keys serve another KV cache");
    s.owner_ctx = &ctx;
    cudaStream_t stream = ctx.stream();
    s.stream = stream;
    const int layer = ggml_get_op_params_i32(dst, 1);
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const int T = (int) q->ne[1];
    GGML_ASSERT(s.n == T && ggml_is_contiguous(dst) && "ggml_draft_attn: no plan for this step");
    da_prep_args p;
    p.q = (const float *) q->data; p.k = (const float *) k->data; p.v = (const float *) v->data;
    p.sq = q->nb[1]/sizeof(float); p.sk = k->nb[1]/sizeof(float); p.sv = v->nb[1]/sizeof(float);
    p.qn = (const float *) dst->src[3]->data; p.kn = (const float *) dst->src[7]->data;
    p.k16 = (const half *) dst->src[5]->data; p.v16 = (const half *) dst->src[6]->data;
    p.step = s.step; p.ring = s.ring + layer; p.rows = s.rows;
    p.theta_scale = powf(ggml_get_op_params_f32(dst, 3), -2.0f/128); p.qscale = ggml_get_op_params_f32(dst, 2)/sqrtf(128.0f); p.T = T;
    k_da_prep<<<(DA_IMP_WAVES + 48*T + 7)/8, 256, 0, stream>>>(p);

    const bool rows_only = ctx.wz_rows_only;
    ctx.wz_rows_only = false;
    da_args a = {};
    a.step = s.step; a.ring = p.ring; a.rows = s.rows; a.T = T;
    const bool img = rows_only && ggml_cuda_q4g_tiles_act(ctx, 4096, T, &a.q, &a.xs, &a.ldt);
    a.out = img ? nullptr : (float *) dst->data;
    k_da<<<8*((T + 3)/4), WA_TH, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    if (img) {
        ctx.q4g_act = dst;   // ggml_cuda_q4g_tiles_mul takes them for this tensor
        ctx.q4g_glu_done = true;
    }
}

#else

#include "q4g-tiles.cuh"
#include "qe/config.h"
#include "qe/kernels/attention.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr int DA_T      = 16;                    // rows of a block
constexpr int DA_NQ     = 32, DA_NK = 8;         // query and K/V heads
constexpr int DA_LAYERS = 5;
constexpr int DA_PAGES  = DA_LAYERS*DA_NK;
constexpr int DA_QT     = DA_T*(DA_NQ/DA_NK)/16; // row tiles of a K/V head
constexpr int DA_PARTS  = 512;                   // room for parts (50,688 B each)
constexpr int DA_GRID   = 256;                   // SMs at most
constexpr int DA_SEGS   = 8*DA_GRID;             // gl::segs_of
constexpr int DA_SPLITS = 2*64;
constexpr int DA_RING   = 34;                                // tiles of 64 positions a ring: 2048 of the window and the 16 rows span 34 at most (62 MiB of pages at QEngine's 64, 33 at 34)
constexpr int DA_IMP    = GGML_CUDA_DRAFT_ATTN_IMP;

// a step's tables on the device
struct da_step {
    int off[DA_GRID + 1 + gl::OFF_X]; gl::AttSplit split[DA_SPLITS]; gl::AttSeg seg[DA_SEGS];
    gl::AttTok tok[DA_T]; float4 rope[DA_T*32]; int imp[2 + DA_IMP];
};

struct da_state {
    bool tried = false, ok = false;
    int sms = 0;
    char * pool = nullptr, * part = nullptr, * fold = nullptr, * q8 = nullptr;
    unsigned * sync = nullptr;
    uint32_t * ring = nullptr;                   // [layer][K/V head]: its page
    float * amax = nullptr, * qs = nullptr, * o8s = nullptr;
    int8_t * o8 = nullptr;                       // the output's INT8 rows and their scales, when the reader is not a product on tiles
    da_step * step = nullptr;
    size_t bytes = 0;
    int n = 0, parts_most = 0;
    float freq_base = 0.0f;
    bool plan_ok = false;
    std::vector<int32_t> last;                   // the step's message, until the frequencies are known (the first pass)
    // as for the window attention (win-attn.cu): the tables go to the card when the input is set, queued on the stream that
    // runs the op, from pinned host slots taken in turn, each guarded by an event
    static constexpr int SLOTS = 8;
    da_step * h_step[SLOTS] = {}; cudaEvent_t h_done[SLOTS] = {}; int slot = 0;
    cudaStream_t stream = nullptr;
    ggml_backend_buffer_t owner_kv = nullptr;
    const ggml_backend_cuda_context * owner_ctx = nullptr;
};
da_state g_da[GGML_CUDA_MAX_DEVICES];
std::mutex g_da_lock;

ggml_backend_buffer_t da_kv_of(const ggml_tensor * op) {
    const ggml_tensor * kk = op->src[5];
    return kk == nullptr ? nullptr : kk->view_src ? kk->view_src->buffer : kk->buffer;
}

da_state & da_init(int device) {
    da_state & s = g_da[device];
    if (s.tried) {
        return s;
    }
    std::lock_guard<std::mutex> lock(g_da_lock);
    if (s.tried) {
        return s;
    }
    s.tried = true;
    if (ggml_cuda_highest_compiled_arch(ggml_cuda_info().devices[device].cc) < GGML_CUDA_CC_AMPERE || GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[device].cc)) {
        return s;
    }
    ggml_cuda_set_device(device);
    cudaDeviceProp pr;
    if (cudaGetDeviceProperties(&pr, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return s;
    }
    s.sms = pr.multiProcessorCount;
    if (s.sms > DA_GRID || s.sms < 16) {
        return s;
    }
    void * p[11] = {};
    const size_t sz[11] = { (size_t) DA_PAGES*DA_RING*gl::T8_B, (size_t) DA_PARTS*gl::PART_B, gl::fold_bytes(s.sms), (size_t) DA_NK*DA_QT*2048, sizeof(unsigned),
                           DA_PAGES*sizeof(uint32_t), DA_T*sizeof(float), (size_t) DA_NK*DA_QT*16*sizeof(float), sizeof(da_step),
                           (size_t) DA_T*DA_NQ*gl::HD, (size_t) (DA_T + DA_NQ/2*DA_T)*sizeof(float) };
    s.bytes = 0;
    for (int i = 0; i < 11; ++i) {
        if (cudaMalloc(&p[i], sz[i]) != cudaSuccess) {
            (void) cudaGetLastError();
            for (int j = 0; j < i; ++j) {
                cudaFree(p[j]);
            }
            GGML_LOG_WARN("%s: no memory for the drafter's key tiles: the op is not offered\n", __func__);
            return s;
        }
        CUDA_CHECK(cudaMemset(p[i], 0, sz[i]));
        s.bytes += sz[i];
    }
    s.pool = (char *) p[0]; s.part = (char *) p[1]; s.fold = (char *) p[2]; s.q8 = (char *) p[3]; s.sync = (unsigned *) p[4];
    s.ring = (uint32_t *) p[5]; s.amax = (float *) p[6]; s.qs = (float *) p[7]; s.step = (da_step *) p[8];
    s.o8 = (int8_t *) p[9]; s.o8s = (float *) p[10];
    uint32_t pages[DA_PAGES];
    for (int i = 0; i < DA_PAGES; ++i) {
        pages[i] = i;
    }
    CUDA_CHECK(cudaMemcpy(s.ring, pages, sizeof(pages), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaFuncSetAttribute(gl::k_attention<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, gl::A_SMEM<false>));
    gl::att_switches(s.sms);
    s.ok = true;
    GGML_LOG_INFO("%s: the drafter's block attention in one launch (QEngine's k_attention), %d blocks, %.1f MiB of key tiles and buffers\n", __func__, s.sms,
            s.bytes/1048576.0);
    return s;
}

// the step's message as the device tables: d = {n, first position, imp first, imp n, cells}
void da_plan(da_state & s, const int32_t * d) {
    const int n = d[0], pos0 = d[1], imp_n = d[3];
    s.slot = (s.slot + 1) & (da_state::SLOTS - 1);
    CUDA_CHECK(cudaEventSynchronize(s.h_done[s.slot]));   // (its last copy ran; an event never recorded returns at once)
    da_step * h = s.h_step[s.slot];

    gl::AttRun r{(uint64_t) s.ring, 0, pos0, n};
    r.open = true;
    const gl::AttDims dims{DA_NQ, DA_NK, DA_NQ/DA_NK};
    const gl::AttPlan p = gl::att_plan({r}, dims, s.sms, false, true, DA_PARTS);
    GGML_ASSERT((int) p.off.size() == s.sms + gl::OFF_X && p.seg.size() <= (size_t) DA_SEGS && p.split.size() <= (size_t) DA_SPLITS && p.parts <= DA_PARTS);
    if (p.parts > s.parts_most) {
        s.parts_most = p.parts;
        GGML_LOG_DEBUG("%s: %d parts, %d segments, %d splits\n", __func__, p.parts, (int) p.seg.size(), (int) p.split.size());
    }
    memcpy(h->off, p.off.data(), p.off.size()*sizeof(int));
    memcpy(h->split, p.split.data(), p.split.size()*sizeof(gl::AttSplit));
    memcpy(h->seg, p.seg.data(), p.seg.size()*sizeof(gl::AttSeg));
    const auto tok = gl::att_tokens({r}, dims, [](int, int, int) { return 0u; });
    memcpy(h->tok, tok.data(), tok.size()*sizeof(gl::AttTok));
    for (int t = 0; t < n; ++t) {   // (cos, sin) of the position at the frequencies 2 i and 2 i + 1 (QEngine's k_rope)
        for (int i = 0; i < 32; ++i) {
            const float f0 = 1.0f/powf(s.freq_base, 2.0f*(2*i)/gl::HD), f1 = 1.0f/powf(s.freq_base, 2.0f*(2*i + 1)/gl::HD), q = (float) (pos0 + t);
            h->rope[t*32 + i] = make_float4(cosf(q*f0), sinf(q*f0), cosf(q*f1), sinf(q*f1));
        }
    }
    h->imp[0] = d[2]; h->imp[1] = imp_n;
    memcpy(h->imp + 2, d + 4, imp_n*sizeof(int32_t));
    // (segments beyond the plan's and cells beyond the import's are not read: the head of the table, the tokens, the rows to take)
    const size_t head = offsetof(da_step, seg) + p.seg.size()*sizeof(gl::AttSeg), rest = offsetof(da_step, imp) - offsetof(da_step, tok) + (2 + imp_n)*sizeof(int);
    CUDA_CHECK(cudaMemcpyAsync(s.step, h, head, cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaMemcpyAsync((char *) s.step + offsetof(da_step, tok), (const char *) h + offsetof(da_step, tok), rest, cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaEventRecord(s.h_done[s.slot], s.stream));
    if (!s.stream) {
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    s.n = n; s.plan_ok = true;
}

// the INT8 rows of the kernel's last stage as fp32 rows (the reader is not a product on tiles: a pass kernel by kernel, another weight type)
__global__ void k_da_rows(const int8_t * __restrict__ q, const float * __restrict__ scale, float * __restrict__ y, const int K) {
    const int t = blockIdx.x;
    const float s = scale[t];
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        y[(size_t) t*K + c] = (float) q[(size_t) t*K + gl::x_pos(c)]*s;
    }
}

}   // namespace

bool ggml_cuda_draft_attn_supported(int device, const ggml_tensor * op) {
    static const bool on = !getenv("GGML_CUDA_DRAFT_ATTN") || atoi(getenv("GGML_CUDA_DRAFT_ATTN")) != 0;
    if (!on || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2];
    const int64_t T = q->ne[1];
    const int layer = ggml_get_op_params_i32(op, 1);
    if (!(T >= 1 && T <= DA_T && q->ne[0] == DA_NQ*gl::HD && k->ne[0] == DA_NK*gl::HD && v->ne[0] == DA_NK*gl::HD &&
           ggml_nelements(op->src[3]) == gl::HD && ggml_nelements(op->src[7]) == gl::HD && ggml_nelements(op->src[4]) == 4 + DA_IMP &&
           op->src[5]->type == GGML_TYPE_F16 && op->src[6]->type == GGML_TYPE_F16 && ggml_nelements(op->src[5]) % (DA_NK*gl::HD) == 0 && ggml_nelements(op->src[5]) == ggml_nelements(op->src[6]) &&
           layer >= 0 && layer < DA_LAYERS && ggml_get_op_params_f32(op, 3) > 1.0f && da_init(device).ok)) {
        return false;
    }
    const ggml_backend_buffer_t kv = da_kv_of(op);
    std::lock_guard<std::mutex> lock(g_da_lock);
    da_state & s = g_da[device];
    if (kv == nullptr) {
        return true;   // (asked before the cache is allocated: can a card take the op at all)
    }
    if (s.owner_kv == nullptr) {
        s.owner_kv = kv;
    }
    return s.owner_kv == kv;
}

void ggml_cuda_draft_attn_release(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_da_lock);
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
        da_state & s = g_da[device];
        if (!s.ok || (s.owner_ctx != ctx && s.owner_ctx != nullptr)) {
            continue;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (void * p : { (void *) s.pool, (void *) s.part, (void *) s.fold, (void *) s.q8, (void *) s.sync, (void *) s.ring, (void *) s.amax, (void *) s.qs,
                          (void *) s.step, (void *) s.o8, (void *) s.o8s }) {
            if (p != nullptr) {
                CUDA_CHECK(cudaFree(p));
            }
        }
        for (int i = 0; i < da_state::SLOTS; ++i) {
            if (s.h_step[i] != nullptr) {
                CUDA_CHECK(cudaFreeHost(s.h_step[i]));
                CUDA_CHECK(cudaEventDestroy(s.h_done[i]));
            }
        }
        s = da_state();
    }
}

void ggml_cuda_draft_attn_step(int device, const int32_t * d, int count) {
    da_state & s = da_init(device);
    if (!s.ok) {
        return;
    }
    GGML_ASSERT(count == 4 + DA_IMP && d[0] >= 1 && d[0] <= DA_T && d[1] >= 0 && d[3] >= 0 && d[3] <= DA_IMP && d[2] + d[3] <= d[1]);
    ggml_cuda_set_device(device);
    if (!s.h_step[0]) {
        for (int i = 0; i < da_state::SLOTS; ++i) {
            CUDA_CHECK(cudaMallocHost((void **) &s.h_step[i], sizeof(da_step)));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.h_done[i], cudaEventDisableTiming));
        }
    }
    if (s.freq_base == 0.0f) {   // the first pass: the op makes the tables when it knows the frequencies (it runs kernel by kernel)
        s.last.assign(d, d + count);
        s.plan_ok = false;
        return;
    }
    da_plan(s, d);
}

void ggml_cuda_op_draft_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    da_state & s = da_init(ctx.device);
    GGML_ASSERT(s.ok);
    {
        std::lock_guard<std::mutex> lock(g_da_lock);
        const ggml_backend_buffer_t kv = da_kv_of(dst);
        if (s.owner_kv == nullptr) {
            s.owner_kv = kv;
        }
        GGML_ASSERT(s.owner_kv == kv && "ggml_draft_attn: the key tiles serve another KV cache");
        s.owner_ctx = &ctx;
    }
    cudaStream_t stream = ctx.stream();
    s.stream = stream;
    const int layer = ggml_get_op_params_i32(dst, 1);
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * qn = dst->src[3], * kk = dst->src[5], * kv = dst->src[6], * kn = dst->src[7];
    const int T = (int) q->ne[1];
    const float freq_base = ggml_get_op_params_f32(dst, 3);
    if (s.freq_base != freq_base) {
        GGML_ASSERT(s.freq_base == 0.0f && !s.last.empty() && "ggml_draft_attn: one drafter a device");
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
        GGML_ASSERT(cap == cudaStreamCaptureStatusNone && "ggml_draft_attn: the first pass inside a captured graph");
        s.freq_base = freq_base;
        da_plan(s, s.last.data());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    GGML_ASSERT(s.plan_ok && s.n == T && "ggml_draft_attn: no plan for this step (its input was not set through the backend)");
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(qn) && ggml_is_contiguous(kn));
    const bool rows_only = ctx.wz_rows_only;
    ctx.wz_rows_only = false;
    // the INT8 rows of the product on tiles that alone reads the output (the kernel's last stage)
    int8_t * o8 = nullptr; float * o8s = nullptr; int o8ldt = 0;
    const bool img = rows_only && ggml_cuda_q4g_tiles_act(ctx, DA_NQ*gl::HD, T, &o8, &o8s, &o8ldt);
    if (!img) {
        o8 = s.o8; o8s = s.o8s + DA_T; o8ldt = DA_T;
    }
    static int said = 0;
    if (!(said >> (img ? 0 : 1) & 1)) {
        said |= img ? 1 : 2;
        GGML_LOG_DEBUG("%s: %d rows, the output %s (reader on tiles alone: %d)\n", __func__, T, img ? "as the product's INT8 rows" : "as fp32 rows, one launch more", (int) rows_only);
    }

    gl::AttP a = {};
    a.d = gl::AttDims{DA_NQ, DA_NK, DA_NQ/DA_NK}; a.kv0 = 0; a.nkv = DA_NK;
    for (int i = 0; i < DA_NK; ++i) {
        a.at.q[i] = (uint8_t) (i*(DA_NQ/DA_NK)); a.at.g[i] = 0; a.at.k[i] = (uint8_t) (DA_NQ + i); a.at.v[i] = (uint8_t) (DA_NQ + DA_NK + i);
    }
    a.q32 = (const float *) q->data; a.k32 = (const float *) k->data; a.v32 = (const float *) v->data;
    a.sq32 = (int) (q->nb[1]/sizeof(float)); a.sk32 = (int) (k->nb[1]/sizeof(float)); a.sv32 = (int) (v->nb[1]/sizeof(float));
    a.tok = s.step->tok; a.rope = s.step->rope; a.off = s.step->off; a.seg = s.step->seg; a.split = s.step->split;
    a.layer = layer; a.pool = s.pool; a.ring_n = DA_RING; a.q8 = s.q8; a.qs = s.qs; a.qcap = DA_QT;
    a.part = s.part; a.fold = s.fold; a.sync = s.sync;
    a.ldy = DA_NQ*gl::HD; a.amax = s.amax;
    a.yq = o8; a.ys = o8s; a.lds = o8ldt;
    a.qscale = ggml_get_op_params_f32(dst, 2)*gl::A_LOG; a.gate = false;
    a.qn = (const float *) qn->data; a.kn = (const float *) kn->data;
    a.k16 = (__half *) kk->data; a.v16 = (__half *) kv->data; a.ld16 = DA_NK*gl::HD; a.imp = s.step->imp;
    gl::k_attention<false, true><<<s.sms, gl::A_TH<false>, gl::A_SMEM<false>, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    if (img) {
        ctx.q4g_act = dst;   // ggml_cuda_q4g_tiles_mul takes them for this tensor
        ctx.q4g_glu_done = true;
    } else {
        k_da_rows<<<T, 256, 0, stream>>>(s.o8, s.o8s, (float *) dst->data, DA_NQ*gl::HD);
        CUDA_CHECK(cudaGetLastError());
    }
}

#endif   // GGML_USE_HIP
