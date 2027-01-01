// GGML_OP_WIN_ATTN, mode 1 (ggml_glob_attn): Muse Glimmer's full-attention layers of a pass of 1 to 16 tokens of one sequence in
// one launch per layer, by QEngine's k_attention: the norms of Q and K, the K and V rows stored in the model's trained 4-bit
// format, INT8 scores over every cell in use, P x V, sigmoid(gate) x the output. The kernel and its plan (att_plan) are QEngine's
// (qe/, github.com/bpx03/qengine; MIT License, Copyright (c) 2026 Krzysztof Jagus, see qe/LICENSE), with the changes marked
// AVALON there.
//
// The keys are llama.cpp's cache itself, laid as QEngine's T4 tiles (GGML_TENSOR_FLAG_KV4_TILES, convert.cuh: the K and V keys of 64
// consecutive cells and a K/V head in 10,240 B, 320 B a cell and layer as rows would take; QEngine: tiles by position in pages of
// its own), which the kernel writes and reads in place with QEngine's own loaders. A pass sees every cell below the first tile that holds
// one of its own cells or an empty one, and of the (at most two) tiles from there on what the step's table says, token by
// token: a tree of drafts needs no private copies, its rows have cells of their own.
// Nothing here depends on how many cells are in use when a graph is built or captured: the plan of a step (which block takes
// which key tiles for which tokens), the tokens' cells and those masks are host work when llama.cpp sets the step's input
// tensor (GGML_CUDA_GLOB_ATTN_STEP), copied to device tables at fixed addresses that the captured graphs read.
#include "glob-attn.cuh"
#include "q4g-tiles.cuh"
#include "convert.cuh"

#if defined(GGML_USE_HIP)

#include "glob-attn-amd.cuh"

#include <cstring>
#include <mutex>

namespace {

struct ga_state {
    bool tried = false, ok = false;
    ga_rows * rows = nullptr;
    ga_step * step = nullptr;
    int n = 0;                        // of the pass whose tables the device holds, 0: none
    static constexpr int SLOTS = 8;   // passes are queued with the host ahead (win-attn.cu)
    ga_step * h_step[SLOTS] = {}; cudaEvent_t h_done[SLOTS] = {}; int slot = 0;
    cudaStream_t stream = nullptr;
    const ggml_backend_cuda_context * owner_ctx = nullptr;
};
ga_state g_ga[GGML_CUDA_MAX_DEVICES];
std::mutex g_ga_lock;

void ga_free(ga_state & s) {
    for (void * p : { (void *) s.rows, (void *) s.step }) {
        if (p != nullptr) {
            CUDA_CHECK(cudaFree(p));
        }
    }
    for (int i = 0; i < ga_state::SLOTS; ++i) {
        if (s.h_step[i] != nullptr) {
            CUDA_CHECK(cudaFreeHost(s.h_step[i]));
            CUDA_CHECK(cudaEventDestroy(s.h_done[i]));
        }
    }
}

ga_state & ga_init(int device) {
    std::lock_guard<std::mutex> lock(g_ga_lock);
    ga_state & s = g_ga[device];
    if (s.tried) {
        return s;
    }
    s.tried = true;
    if (!GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc)) {
        return s;
    }
    ggml_cuda_set_device(device);
    void * p[2] = {};
    const bool ok = cudaMalloc(&p[0], sizeof(ga_rows)) == cudaSuccess && cudaMemset(p[0], 0, sizeof(ga_rows)) == cudaSuccess &&
                    cudaMalloc(&p[1], sizeof(ga_step)) == cudaSuccess && cudaMemset(p[1], 0, sizeof(ga_step)) == cudaSuccess;
    s.rows = (ga_rows *) p[0]; s.step = (ga_step *) p[1];
    if (!ok) {
        (void) cudaGetLastError();
        ga_free(s);
        s = ga_state();
        s.tried = true;
        return s;
    }
    for (int i = 0; i < ga_state::SLOTS; ++i) {
        CUDA_CHECK(cudaMallocHost((void **) &s.h_step[i], sizeof(ga_step)));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.h_done[i], cudaEventDisableTiming));
    }
    s.ok = true;
    return s;
}

}   // namespace

bool ggml_cuda_glob_attn_supported(int device, const ggml_tensor * op) {
    static const bool on = !getenv("GGML_CUDA_GLOB_ATTN") || atoi(getenv("GGML_CUDA_GLOB_ATTN")) != 0;
    if (!on || device < 0 || device >= GGML_CUDA_MAX_DEVICES || ggml_get_op_params_i32(op, 3) != 0) {
        return false;
    }
    const ggml_tensor * q = op->src[0], * kk = op->src[5], * kv = op->src[6];
    const int64_t T = ggml_nelements(q)/4096;
    const int layer = ggml_get_op_params_i32(op, 1);
    if (T < 1 || T > WA_T || ggml_nelements(q) != T*4096 || ggml_nelements(op->src[1]) != T*256 || ggml_nelements(op->src[2]) != T*256 || ggml_nelements(op->src[3]) != T*4096 ||
            ggml_nelements(op->src[4]) != GGML_GLOB_ATTN_STEP_WORDS(T) || kk->type != GGML_TYPE_KV4 || kv->type != GGML_TYPE_KV4 || ggml_nelements(kk) % (256*64) != 0 ||
            ggml_nelements(kk) != ggml_nelements(kv) || layer < 0 || layer >= GA_LAYERS || !ga_init(device).ok) {
        return false;
    }
    if ((kk->view_src ? kk->view_src->buffer : kk->buffer) == nullptr) {
        return true;   // (asked before the cache is allocated: can a card take the op at all)
    }
    return ggml_cuda_kv4t_root(kk) != nullptr && ggml_cuda_kv4t_root(kk) == ggml_cuda_kv4t_root(kv);
}

void ggml_cuda_glob_attn_release(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_ga_lock);
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
        ga_state & s = g_ga[device];
        if (!s.ok || (s.owner_ctx != ctx && s.owner_ctx != nullptr)) {
            continue;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        ga_free(s);
        s = ga_state();
    }
}

void ggml_cuda_glob_attn_step(int device, const int32_t * d, int count) {
    ga_state & s = ga_init(device);
    if (!s.ok) {
        return;
    }
    int n = 0;
    ggml_cuda_set_device(device);
    const int slot = (s.slot + 1) % ga_state::SLOTS;
    CUDA_CHECK(cudaEventSynchronize(s.h_done[slot]));
    ga_step & h = *s.h_step[slot];
    const auto add = [&](const int m, const int used, const int tail0, const int32_t * cells, const int32_t * vis) {
        for (int i = 0; i < m; ++i, ++n) {
            h.cell[n] = cells[i]; h.used[n] = used; h.tail0[n] = tail0;
            for (int w = 0; w < 2; ++w) {
                h.vis[n][w] = (uint64_t) (uint32_t) vis[4*i + 2*w] | (uint64_t) (uint32_t) vis[4*i + 2*w + 1] << 32;
            }
        }
    };
    if (count <= 3 + 5*32) {
        GGML_ASSERT(d[0] >= 1 && count == 3 + 5*d[0]);
        add(d[0], d[1], d[2], d + 3, d + 3 + d[0]);
    } else {   // records of at most 16 rows: each sees the rows of those before it, all stored before the scores here
        int all = 0;
        for (int j = 0; j < d[0]; ++j) {
            all += d[1 + j*GGML_GLOB_ATTN_RECORD];
        }
        if (all > WA_T) {
            s.n = 0;
            return;   // (a prompt's: no op of it comes here)
        }
        for (int j = 0; j < d[0]; ++j) {
            const int32_t * r = d + 1 + j*GGML_GLOB_ATTN_RECORD;
            add(r[0], r[1], r[2], r + 3, r + 19);
        }
    }
    h.n = s.n = n;
    s.slot = slot;
    CUDA_CHECK(cudaMemcpyAsync(s.step, &h, sizeof(h), cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaEventRecord(s.h_done[slot], s.stream));
    if (!s.stream) {
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
}

void ggml_cuda_op_glob_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ga_state & s = ga_init(ctx.device);
    GGML_ASSERT(s.ok);
    s.owner_ctx = &ctx;
    cudaStream_t stream = ctx.stream();
    s.stream = stream;
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * g = dst->src[3];
    const int T = (int) (ggml_nelements(q)/4096);
    const ggml_tensor * root = ggml_cuda_kv4t_root(dst->src[5]);
    GGML_ASSERT(s.n == T && "ggml_glob_attn: no plan for this step");
    GGML_ASSERT(ggml_is_contiguous(dst) && root != nullptr && dst->src[5]->data == root->data);
    const auto step = [](const ggml_tensor * t, int per) { return (int64_t) ((t->ne[0] == per ? t->nb[1] : t->nb[2])/sizeof(float)); };   // [per, T] or [128, heads, T]
    ga_prep_args p;
    p.q = (const float *) q->data; p.k = (const float *) k->data; p.v = (const float *) v->data;
    p.sq = step(q, 4096); p.sk = step(k, 256); p.sv = step(v, 256);
    p.step = s.step; p.rows = s.rows; p.t4 = (char *) root->data;
    p.qscale = ggml_get_op_params_f32(dst, 2)/sqrtf(128.0f); p.T = T;
    k_ga_prep<<<(36*T + 7)/8, 256, 0, stream>>>(p);

    const bool rows_only = ctx.wz_rows_only;
    ctx.wz_rows_only = false;
    ga_args a = {};
    a.step = s.step; a.rows = s.rows; a.t4 = p.t4;
    a.gate = (const float *) g->data; a.sg = step(g, 4096);
    const bool img = rows_only && ggml_cuda_q4g_tiles_act(ctx, 4096, T, &a.q, &a.xs, &a.ldt);
    a.out = img ? nullptr : (float *) dst->data;
    k_ga<<<2*T, GA_NW*32, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    if (img) {
        ctx.q4g_act = dst;   // ggml_cuda_q4g_tiles_mul takes them for this tensor
        ctx.q4g_glu_done = true;
    }
}

bool ggml_cuda_win_chunk_supported(int) { return false; }
bool ggml_cuda_chunk_fixed(int, int64_t) { return false; }
void ggml_cuda_win_chunk_step(int, int, int) {}
void ggml_cuda_op_win_chunk(ggml_backend_cuda_context &, ggml_tensor *, char *, const float *) {}

#else

#include "qe/config.h"
#include "qe/kernels/attention.cuh"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr int GA_T      = 32;                    // tokens of a step
constexpr int GA_NQ     = gl::HEADS, GA_NK = gl::KV_HEADS;
constexpr int GA_RAW    = (2*GA_NQ + 2*GA_NK)*gl::HD;   // a token's raw rows: q, k, v, gate
// room for parts (50,688 B each): a unit of rows whose segments of keys would need more parts than there is room stays whole, on one block
// (16 rows x 2 K/V heads x ~20 segments = 640 at a long context). GGML_CUDA_GA_PARTS (trial; QEngine: 2,048 = 104 MiB)
static int ga_parts() { static const int n = getenv("GGML_CUDA_GA_PARTS") ? std::max(64, atoi(getenv("GGML_CUDA_GA_PARTS"))) : 1024; return n; }
#define GA_PARTS ga_parts()
constexpr int GA_GRID   = 256;                   // SMs at most
constexpr int GA_SEGS   = 8*GA_GRID;             // gl::segs_of
constexpr int GA_SPLITS = GA_T*GA_NK;
// where a token's raw rows lie, in pieces of 128: q [32], k [2], v [2], gate [32]
constexpr size_t GA_Y8 = (size_t) GA_T*GA_NQ*gl::HD + (size_t) (GA_NQ*gl::HD/256 + 1)*GA_T*sizeof(float);   // INT8 rows, scales and sums
constexpr gl::AttAt GA_AT{{0, 16}, {36, 52}, {32, 33}, {34, 35}};

// a step's tables on the device: the plan changes when the cells in use pass a tile, the rest at every step
struct ga_plan { int off[GA_GRID + 1 + gl::OFF_X]; gl::AttSplit split[GA_SPLITS]; gl::AttSeg seg[GA_SEGS]; };
struct ga_toks { gl::AttTok tok[GA_T]; uint64_t vis[1 + 2*GA_T]; };

struct ga_state {
    bool tried = false, ok = false;
    int sms = 0;
    char * part = nullptr, * fold = nullptr, * q8 = nullptr;
    unsigned * sync = nullptr;
    float * amax = nullptr, * qs = nullptr;
    gl::bf16 * raw = nullptr;
    const ggml_tensor * raw_op = nullptr;   // the op whose raw rows its products wrote (ggml_cuda_glob_attn_raw)
    char * y8 = nullptr;                    // INT8 rows and sums that nothing reads: the output goes to its fp32 rows
    ga_plan * plan = nullptr;
    ga_toks * toks = nullptr;
    size_t bytes = 0;
    // the plan the device holds: tokens, tiles
    int n = 0, key[3] = {-1, -1, -1};
    size_t plan_bytes = 0;
    bool plan_ok = false;
    // as for the window attention (win-attn.cu): the tables go to the card when the input is set, queued on the stream that
    // runs the op, from pinned host slots taken in turn, each guarded by an event
    // a pass of more than 16 tokens (GGML_GLOB_ATTN_STEP_WORDS): its records' plans one after the other in b_plan (b_off: where, on the
    // host), their tokens and masks in b_toks; grown when a pass needs more
    char * b_plan = nullptr, * hb_plan = nullptr; ga_toks * b_toks = nullptr, * hb_toks = nullptr;
    size_t b_plan_cap = 0, b_toks_cap = 0;
    std::vector<size_t> b_off; std::vector<int> b_n, b_splits;
    int b_T = 0;
    // the tokens' cells follow one another behind full ones (a prompt): one plan for all of them, one launch (gl::KEYS_CHAIN), its rows of q and largest values in c_*
    bool chain = false; int c_cap = 0;
    char * c_q8 = nullptr; float * c_qs = nullptr, * c_amax = nullptr;
    cudaEvent_t b_done = nullptr;
    // the window layers of such a pass (ggml_cuda_win_chunk): pieces of whole tiles, each with its plan and tokens in w_buf; the ring table of
    // their pages, the RoPE rows
    struct w_piece { int tok, n, splits; size_t off, toks; };
    std::vector<w_piece> w; int w_pos0 = -1, w_T = 0, w_rope_T = 0;
    char * w_buf = nullptr, * hw_buf = nullptr; size_t w_cap = 0;
    uint32_t * w_rings = nullptr; float4 * w_rope = nullptr;
    cudaEvent_t w_done = nullptr;
    // 33 to GF_T consecutive tokens (copies): both plans at fixed places of buffers of their own, which stay: a captured graph replays any such
    // step (ggml_cuda_chunk_fixed). [0] global, [1] window; the rows of q, largest values and RoPE rows of either
    char * f_buf[2] = {}, * hf_buf[2] = {}; cudaEvent_t f_done[2] = {}; bool f_tried = false, f_ok = false, b_fixed = false, w_fixed = false;
    char * f_q8 = nullptr; float * f_qs = nullptr, * f_amax = nullptr; float4 * f_rope = nullptr;
    static constexpr int SLOTS = 8;
    ga_plan * h_plan[SLOTS] = {}; ga_toks * h_toks[SLOTS] = {}; cudaEvent_t h_done[SLOTS] = {}; int slot = 0;
    cudaStream_t stream = nullptr;
    ggml_backend_buffer_t owner_kv = nullptr;
    const ggml_backend_cuda_context * owner_ctx = nullptr;
};
ga_state g_ga[GGML_CUDA_MAX_DEVICES];
std::mutex g_ga_lock;

ggml_backend_buffer_t ga_kv_of(const ggml_tensor * op) {
    const ggml_tensor * kk = op->src[5];
    return kk == nullptr ? nullptr : kk->view_src ? kk->view_src->buffer : kk->buffer;
}

// a pass of at most 16 tokens: the kernel's last stage writes the INT8 rows of the product that reads the output (as QEngine's). GGML_CUDA_GLOB_ATTN_Q8=0: a
// kernel of its own does
bool ga_dec() {
    static const bool on = !getenv("GGML_CUDA_GLOB_ATTN_Q8") || atoi(getenv("GGML_CUDA_GLOB_ATTN_Q8")) != 0;
    return on;
}

ga_state & ga_init(int device) {
    ga_state & s = g_ga[device];
    if (s.tried) {
        return s;
    }
    std::lock_guard<std::mutex> lock(g_ga_lock);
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
    if (s.sms > GA_GRID || s.sms < 16) {
        return s;
    }
    void * p[10] = {};
    const size_t sz[10] = { (size_t) GA_PARTS*gl::PART_B, gl::fold_bytes(s.sms), (size_t) GA_NK*GA_T*2048, sizeof(unsigned), GA_T*sizeof(float),
                           (size_t) GA_NK*GA_T*16*sizeof(float), (size_t) GA_T*GA_RAW*sizeof(gl::bf16), sizeof(ga_plan), sizeof(ga_toks), GA_Y8 };
    s.bytes = 0;
    for (int i = 0; i < 10; ++i) {
        if (cudaMalloc(&p[i], sz[i]) != cudaSuccess) {
            (void) cudaGetLastError();
            for (int j = 0; j < i; ++j) {
                cudaFree(p[j]);
            }
            GGML_LOG_WARN("%s: no memory for the full attention's buffers: the op is not offered\n", __func__);
            return s;
        }
        CUDA_CHECK(cudaMemset(p[i], 0, sz[i]));
        s.bytes += sz[i];
    }
    s.part = (char *) p[0]; s.fold = (char *) p[1]; s.q8 = (char *) p[2]; s.sync = (unsigned *) p[3]; s.amax = (float *) p[4];
    s.qs = (float *) p[5]; s.raw = (gl::bf16 *) p[6]; s.plan = (ga_plan *) p[7]; s.toks = (ga_toks *) p[8]; s.y8 = (char *) p[9];
    CUDA_CHECK(cudaFuncSetAttribute(gl::k_attention<true, false, 0, gl::KEYS_ALL>, cudaFuncAttributeMaxDynamicSharedMemorySize, gl::A_SMEM<true>));
    CUDA_CHECK(cudaFuncSetAttribute(gl::k_attention<true, true, 0, gl::KEYS_ALL>, cudaFuncAttributeMaxDynamicSharedMemorySize, gl::A_SMEM<true>));
    CUDA_CHECK(cudaFuncSetAttribute(gl::k_attention<true, false, 0, gl::KEYS_CHAIN>, cudaFuncAttributeMaxDynamicSharedMemorySize, gl::A_SMEM<true>));
    CUDA_CHECK(cudaFuncSetAttribute(gl::k_attention<false, false, 0, gl::KEYS_CHAIN>, cudaFuncAttributeMaxDynamicSharedMemorySize, gl::A_SMEM<false>));
    CUDA_CHECK(cudaFuncSetAttribute(gl::k_attention<true, false, 0, gl::KEYS_ROWS16>, cudaFuncAttributeMaxDynamicSharedMemorySize, gl::A_SMEM<true>));
    CUDA_CHECK(cudaFuncSetAttribute(gl::k_attention<false, false, 0, gl::KEYS_ROWS16>, cudaFuncAttributeMaxDynamicSharedMemorySize, gl::A_SMEM<false>));
    gl::att_switches(s.sms);
    s.ok = true;
    GGML_LOG_INFO("%s: full attention in one launch on 4-bit cache rows (QEngine's k_attention), %d blocks, %.1f MiB of buffers\n", __func__, s.sms,
            s.bytes/1048576.0);
    return s;
}

// the four products' fp32 rows as the bf16 raw rows k_attention reads: [token][q 4096 | k 256 | v 256 | gate 4096]
__global__ void k_ga_raw(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v, const float * __restrict__ g,
        gl::bf16 * __restrict__ raw, const int nq, const int nk, const int sq, const int sk, const int sv, const int sg) {   // s*: floats from a token to the next
    const int t = blockIdx.y, per = 2*nq + 2*nk;
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < per/2; i += gridDim.x*blockDim.x) {
        const int c = 2*i;
        const float * s = c < nq ? q + (size_t) t*sq + c : c < nq + nk ? k + (size_t) t*sk + (c - nq) : c < nq + 2*nk ? v + (size_t) t*sv + (c - nq - nk)
                                                                                                              : g + (size_t) t*sg + (c - nq - 2*nk);
        *reinterpret_cast<__nv_bfloat162 *>(raw + (size_t) t*per + c) = __floats2bfloat162_rn(s[0], s[1]);
    }
}

}   // namespace

bool ggml_cuda_glob_attn_supported(int device, const ggml_tensor * op) {
    static const bool on = !getenv("GGML_CUDA_GLOB_ATTN") || atoi(getenv("GGML_CUDA_GLOB_ATTN")) != 0;
    if (!on || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const bool store = ggml_get_op_params_i32(op, 3) != 0;   // K and V alone
    const ggml_tensor * q = op->src[0], * k = op->src[1];
    const int64_t T = ggml_nelements(q)/((store ? GA_NK : GA_NQ)*gl::HD);
    const int layer = ggml_get_op_params_i32(op, 1);
    if (!(T >= 1 && T <= 65536 && ggml_nelements(op->src[4]) == GGML_GLOB_ATTN_STEP_WORDS(T) && ggml_nelements(q) == T*(store ? GA_NK : GA_NQ)*gl::HD && (!store || T > GA_T) && ggml_nelements(k) == T*GA_NK*gl::HD &&
           op->src[5]->type == GGML_TYPE_KV4 && op->src[6]->type == GGML_TYPE_KV4 && ggml_nelements(op->src[5]) % (GA_NK*gl::HD*gl::KT) == 0 && ggml_nelements(op->src[5]) == ggml_nelements(op->src[6]) &&
           layer >= 0 && layer < gl::GLOBAL_LAYERS && ga_init(device).ok)) {
        return false;
    }
    const ggml_backend_buffer_t kv = ga_kv_of(op);
    std::lock_guard<std::mutex> lock(g_ga_lock);
    ga_state & s = g_ga[device];
    if (kv == nullptr) {
        return true;   // (asked before the cache is allocated: can a card take the op at all)
    }
    if (ggml_cuda_kv4t_root(op->src[5]) == nullptr || ggml_cuda_kv4t_root(op->src[5]) != ggml_cuda_kv4t_root(op->src[6])) {
        return false;  // (rows a cell, not the tiles that the kernel reads: a cache that is not on a card)
    }
    if (s.owner_kv == nullptr) {
        s.owner_kv = kv;
    }
    return s.owner_kv == kv;
}

void ggml_cuda_glob_attn_release(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_ga_lock);
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
        ga_state & s = g_ga[device];
        if (!s.ok || (s.owner_ctx != ctx && s.owner_ctx != nullptr)) {
            continue;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (void * p : { (void *) s.part, (void *) s.fold, (void *) s.q8, (void *) s.sync, (void *) s.amax, (void *) s.qs, (void *) s.raw,
                          (void *) s.plan, (void *) s.toks, (void *) s.b_plan, (void *) s.b_toks, (void *) s.w_buf, (void *) s.w_rings, (void *) s.w_rope, (void *) s.c_q8, (void *) s.c_qs, (void *) s.c_amax,
                          (void *) s.f_buf[0], (void *) s.f_buf[1], (void *) s.f_q8, (void *) s.f_qs, (void *) s.f_amax, (void *) s.f_rope }) {
            if (p != nullptr) {
                CUDA_CHECK(cudaFree(p));
            }
        }
        if (s.b_done != nullptr) {
            CUDA_CHECK(cudaEventDestroy(s.b_done));
            if (s.hb_plan != nullptr) { CUDA_CHECK(cudaFreeHost(s.hb_plan)); }
            if (s.hb_toks != nullptr) { CUDA_CHECK(cudaFreeHost(s.hb_toks)); }
        }
        if (s.w_done != nullptr) {
            CUDA_CHECK(cudaEventDestroy(s.w_done));
            if (s.hw_buf != nullptr) { CUDA_CHECK(cudaFreeHost(s.hw_buf)); }
        }
        for (int i = 0; i < 2; ++i) {
            if (s.hf_buf[i] != nullptr) { CUDA_CHECK(cudaFreeHost(s.hf_buf[i])); }
            if (s.f_done[i] != nullptr) { CUDA_CHECK(cudaEventDestroy(s.f_done[i])); }
        }
        for (int i = 0; i < ga_state::SLOTS; ++i) {
            if (s.h_plan[i] != nullptr) {
                CUDA_CHECK(cudaFreeHost(s.h_plan[i]));
                CUDA_CHECK(cudaFreeHost(s.h_toks[i]));
                CUDA_CHECK(cudaEventDestroy(s.h_done[i]));
            }
        }
        s = ga_state();
    }
}

// whether the cells of the pass follow one another and every token sees all cells up to its own: what the masks say, record by record. GGML_CUDA_GA_CHAIN=0: never
static bool ga_is_chain(const int32_t * d, int C) {
    static const bool on = !getenv("GGML_CUDA_GA_CHAIN") || atoi(getenv("GGML_CUDA_GA_CHAIN")) != 0;
    int at = d[1 + 3];
    for (int j = 0; on && j < C; ++j) {
        const int32_t * r = d + 1 + j*GGML_GLOB_ATTN_RECORD, * cells = r + 3, * vis = r + 19;
        for (int i = 0; i < r[0]; ++i, ++at) {
            if (cells[i] != at || r[2] > at/gl::KT) {
                return false;
            }
            for (int w = 0; w < 2; ++w) {
                const int64_t n = (int64_t) at + 1 - (int64_t) (r[2] + w)*gl::KT;   // cells of this tile up to the token's own
                const uint64_t want = n <= 0 ? 0 : n >= 64 ? ~0ull : (1ull << n) - 1;
                if (((uint64_t) (uint32_t) vis[4*i + 2*w] | (uint64_t) (uint32_t) vis[4*i + 2*w + 1] << 32) != want) {
                    return false;
                }
            }
            if (at/gl::KT > r[2] + 1) {
                return false;
            }
        }
    }
    return on;
}
constexpr int GF_T = 64, GF_SPLITS = 512, GF_SEGS = 1024;
static size_t gf_split(const ga_state & s) { return ((size_t) (s.sms + gl::OFF_X)*sizeof(int) + 63) & ~(size_t) 63; }
static size_t gf_tok(const ga_state & s)   { return gf_split(s) + ((GF_SPLITS*sizeof(gl::AttSplit) + 63) & ~(size_t) 63); }
static size_t gf_seg(const ga_state & s)   { return gf_tok(s) + GF_T*sizeof(gl::AttTok); }
static bool gf_init(ga_state & s) {
    if (s.f_tried) {
        return s.f_ok;
    }
    s.f_tried = true;
    static const bool on = !getenv("GGML_CUDA_GA_FIXED") || atoi(getenv("GGML_CUDA_GA_FIXED")) != 0;   // 0: launch by launch, as a prompt
    bool ok = on;
    const size_t bytes = gf_seg(s) + GF_SEGS*sizeof(gl::AttSeg);
    for (int i = 0; i < 2 && ok; ++i) {
        ok = cudaMalloc((void **) &s.f_buf[i], bytes) == cudaSuccess && cudaMallocHost((void **) &s.hf_buf[i], bytes) == cudaSuccess &&
             cudaEventCreateWithFlags(&s.f_done[i], cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaMalloc((void **) &s.f_q8, (size_t) GA_NK*GF_T*2048) == cudaSuccess && cudaMalloc((void **) &s.f_qs, (size_t) GA_NK*GF_T*16*sizeof(float)) == cudaSuccess &&
         cudaMalloc((void **) &s.f_amax, (size_t) GF_T*sizeof(float)) == cudaSuccess && cudaMalloc((void **) &s.f_rope, (size_t) GF_T*32*sizeof(float4)) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();   // (what was allocated stays, and goes with the state)
    }
    return s.f_ok = ok;
}
// false: the plan does not fit, or no memory: the way of a prompt
static bool gf_put(ga_state & s, int i, const gl::AttPlan & p, uint64_t win, int pos0, int T) {
    if (!gf_init(s) || p.split.size() > (size_t) GF_SPLITS || p.seg.size() > (size_t) GF_SEGS || p.off.size()*sizeof(int) > gf_split(s)) {
        return false;
    }
    CUDA_CHECK(cudaEventSynchronize(s.f_done[i]));   // (the copy of the step before ran)
    char * h = s.hf_buf[i];
    memcpy(h, p.off.data(), p.off.size()*sizeof(int));
    memcpy(h + gf_split(s), p.split.data(), p.split.size()*sizeof(gl::AttSplit));
    memcpy(h + gf_seg(s), p.seg.data(), p.seg.size()*sizeof(gl::AttSeg));
    gl::AttTok * t = (gl::AttTok *) (h + gf_tok(s));
    for (int j = 0; j < T; ++j) {
        t[j] = gl::AttTok{win, {0, 0}, pos0 + j, j, 0, 0};
    }
    CUDA_CHECK(cudaMemcpyAsync(s.f_buf[i], h, gf_seg(s) + p.seg.size()*sizeof(gl::AttSeg), cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaEventRecord(s.f_done[i], s.stream));
    if (!s.stream) {
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    return true;
}
static void gf_args(const ga_state & s, int i, gl::AttP & a) {
    const char * d = s.f_buf[i];
    a.off = (const int *) d; a.split = (const gl::AttSplit *) (d + gf_split(s)); a.seg = (const gl::AttSeg *) (d + gf_seg(s)); a.tok = (const gl::AttTok *) (d + gf_tok(s));
    a.q8 = s.f_q8; a.qs = s.f_qs; a.qcap = GF_T; a.amax = s.f_amax;
}
// room for the rows of q (INT8, scales) and largest values of T tokens in one launch
static bool ga_chunk_rows(ga_state & s, int T) {
    if (T <= s.c_cap) {
        return true;
    }
    CUDA_CHECK(cudaStreamSynchronize(s.stream));
    for (void * p : { (void *) s.c_q8, (void *) s.c_qs, (void *) s.c_amax }) {
        if (p != nullptr) {
            CUDA_CHECK(cudaFree(p));
        }
    }
    s.c_q8 = nullptr; s.c_qs = s.c_amax = nullptr;
    s.c_cap = (T + 63)/64*64;
    if (cudaMalloc((void **) &s.c_q8, (size_t) GA_NK*s.c_cap*2048) != cudaSuccess || cudaMalloc((void **) &s.c_qs, (size_t) GA_NK*s.c_cap*16*sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **) &s.c_amax, (size_t) s.c_cap*sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        s.c_cap = 0;   // (what was allocated is freed at the next try, or with the state)
        return false;
    }
    return true;
}
// a pass of more than 16 tokens: the plan, tokens and masks of each of its records, or one plan for a chain
static void ga_step_chain(ga_state & s, int device, const int32_t * d, int count) {
    const int C = d[0];
    int T = 0;
    for (int j = 0; j < C; ++j) {
        T += d[1 + j*GGML_GLOB_ATTN_RECORD];
    }
    GGML_ASSERT(C >= 1 && T > GA_T && count == GGML_GLOB_ATTN_STEP_WORDS(T));
    ggml_cuda_set_device(device);
    if (s.b_done == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&s.b_done, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventSynchronize(s.b_done));   // (the copies of the pass before ran: the host buffers are free)
    s.chain = ga_is_chain(d, C);
    s.b_fixed = s.chain && T <= GF_T &&
        gf_put(s, 0, gl::att_plan({gl::AttRun{0, 0, d[1 + 3], T}}, gl::AttDims{GA_NQ, GA_NK, GA_NQ/GA_NK}, s.sms, true, false, GA_PARTS), 0, d[1 + 3], T);
    if (s.b_fixed) {
        s.b_T = T;
        return;
    }
    s.chain = s.chain && ga_chunk_rows(s, T);
    std::vector<gl::AttPlan> plans(C);
    s.b_off.assign(C, 0); s.b_n.assign(C, 0); s.b_splits.assign(C, 0);
    size_t bytes = 0;
    if (s.chain) {
        plans[0] = gl::att_plan({gl::AttRun{0, 0, d[1 + 3], T}}, gl::AttDims{GA_NQ, GA_NK, GA_NQ/GA_NK}, s.sms, true, false, GA_PARTS);
        const gl::AttPlan & p = plans[0];
        GGML_ASSERT((int) p.off.size() == s.sms + gl::OFF_X && p.parts <= GA_PARTS);
        s.b_n[0] = T; s.b_splits[0] = (int) p.split.size();
        bytes = (p.off.size()*sizeof(int) + p.split.size()*sizeof(gl::AttSplit) + p.seg.size()*sizeof(gl::AttSeg) + 63) & ~(size_t) 63;
    }
    for (int j = 0; j < C && !s.chain; ++j) {
        const int32_t * r = d + 1 + j*GGML_GLOB_ATTN_RECORD;
        const int n = r[0], used = r[1], tail0 = r[2];
        GGML_ASSERT(n >= 1 && n <= GA_T && used >= n && tail0 >= 0 && tail0 < 65536 && (used - 1)/gl::KT <= tail0 + 1);
        gl::AttRun run{0, 0, used - n, n};
        run.open = true;
        plans[j] = gl::att_plan({run}, gl::AttDims{GA_NQ, GA_NK, GA_NQ/GA_NK}, s.sms, true, false, GA_PARTS);
        const gl::AttPlan & p = plans[j];
        GGML_ASSERT((int) p.off.size() == s.sms + gl::OFF_X && p.parts <= GA_PARTS);
        s.b_off[j] = bytes; s.b_n[j] = n; s.b_splits[j] = (int) p.split.size();
        bytes += (p.off.size()*sizeof(int) + p.split.size()*sizeof(gl::AttSplit) + p.seg.size()*sizeof(gl::AttSeg) + 63) & ~(size_t) 63;
    }
    const size_t n_toks = s.chain ? (T*sizeof(gl::AttTok) + sizeof(ga_toks) - 1)/sizeof(ga_toks) : C;   // a chain: its tokens alone, one after the other
    if (bytes > s.b_plan_cap || n_toks > s.b_toks_cap) {
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        if (s.b_plan != nullptr) {
            CUDA_CHECK(cudaFree(s.b_plan)); CUDA_CHECK(cudaFree(s.b_toks)); CUDA_CHECK(cudaFreeHost(s.hb_plan)); CUDA_CHECK(cudaFreeHost(s.hb_toks));
        }
        s.b_plan_cap = bytes + bytes/2; s.b_toks_cap = n_toks + 32;
        CUDA_CHECK(cudaMalloc((void **) &s.b_plan, s.b_plan_cap));
        CUDA_CHECK(cudaMalloc((void **) &s.b_toks, s.b_toks_cap*sizeof(ga_toks)));
        CUDA_CHECK(cudaMallocHost((void **) &s.hb_plan, s.b_plan_cap));
        CUDA_CHECK(cudaMallocHost((void **) &s.hb_toks, s.b_toks_cap*sizeof(ga_toks)));
    }
    for (int j = 0; j < C; ++j) {
        const int32_t * r = d + 1 + j*GGML_GLOB_ATTN_RECORD, * cells = r + 3, * vis = r + 19;
        const gl::AttPlan & p = plans[j];
        char * h = s.hb_plan + s.b_off[j];
        memcpy(h, p.off.data(), p.off.size()*sizeof(int));                           h += p.off.size()*sizeof(int);
        memcpy(h, p.split.data(), p.split.size()*sizeof(gl::AttSplit));              h += p.split.size()*sizeof(gl::AttSplit);
        memcpy(h, p.seg.data(), p.seg.size()*sizeof(gl::AttSeg));
        if (s.chain) {
            gl::AttTok * t = (gl::AttTok *) s.hb_toks;
            for (int i = 0; i < T; ++i) {
                t[i] = gl::AttTok{0, {0, 0}, d[1 + 3] + i, i, 0, 0};
            }
            break;
        }
        ga_toks * t = s.hb_toks + j;
        memset(t, 0, sizeof(*t));
        for (int i = 0; i < r[0]; ++i) {
            t->tok[i] = gl::AttTok{0, {0, 0}, cells[i], i, 0, 0};
            t->vis[1 + 2*i]     = (uint64_t) (uint32_t) vis[4*i]     | (uint64_t) (uint32_t) vis[4*i + 1] << 32;
            t->vis[1 + 2*i + 1] = (uint64_t) (uint32_t) vis[4*i + 2] | (uint64_t) (uint32_t) vis[4*i + 3] << 32;
        }
        t->vis[0] = (uint64_t) r[2];
    }
    CUDA_CHECK(cudaMemcpyAsync(s.b_plan, s.hb_plan, bytes, cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaMemcpyAsync(s.b_toks, s.hb_toks, n_toks*sizeof(ga_toks), cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaEventRecord(s.b_done, s.stream));
    if (!s.stream) {
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    s.b_T = T;
}

void ggml_cuda_glob_attn_step(int device, const int32_t * d, int count) {
    ga_state & s = ga_init(device);
    if (!s.ok) {
        return;
    }
    if (count > 3 + 5*GA_T) {
        ga_step_chain(s, device, d, count);
        return;
    }
    const int n = d[0], used = d[1], tail0 = d[2];
    const int32_t * cells = d + 3, * vis = d + 3 + n;
    GGML_ASSERT(n >= 1 && n <= GA_T && count == 3 + 5*n && used >= n && tail0 >= 0 && tail0 < 65536 && (used - 1)/gl::KT <= tail0 + 1);

    ggml_cuda_set_device(device);
    if (!s.h_plan[0]) {
        for (int i = 0; i < ga_state::SLOTS; ++i) {
            CUDA_CHECK(cudaMallocHost((void **) &s.h_plan[i], sizeof(ga_plan)));
            CUDA_CHECK(cudaMallocHost((void **) &s.h_toks[i], sizeof(ga_toks)));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.h_done[i], cudaEventDisableTiming));
        }
    }
    s.slot = (s.slot + 1) & (ga_state::SLOTS - 1);
    CUDA_CHECK(cudaEventSynchronize(s.h_done[s.slot]));   // (its last copies ran; an event never recorded returns at once)

    // The plan: every row sees the tiles of all cells in use (an open run that ends at the last one); which of the last cells a
    // row does not see is the masks' business. It changes with the tokens and when the cells in use pass a tile
    const int key[3] = { n, (used - n)/gl::KT, (used - 1)/gl::KT };
    if (!s.plan_ok || memcmp(key, s.key, sizeof(key)) != 0) {
        gl::AttRun r{0, 0, used - n, n};
        r.open = true;
        const gl::AttPlan p = gl::att_plan({r}, gl::AttDims{GA_NQ, GA_NK, GA_NQ/GA_NK}, s.sms, true, ga_dec(), GA_PARTS);
        GGML_ASSERT((int) p.off.size() == s.sms + gl::OFF_X && p.seg.size() <= (size_t) GA_SEGS && p.split.size() <= (size_t) GA_SPLITS && p.parts <= GA_PARTS);
        ga_plan * h = s.h_plan[s.slot];
        memcpy(h->off, p.off.data(), p.off.size()*sizeof(int));
        memcpy(h->split, p.split.data(), p.split.size()*sizeof(gl::AttSplit));
        memcpy(h->seg, p.seg.data(), p.seg.size()*sizeof(gl::AttSeg));
        s.plan_bytes = offsetof(ga_plan, seg) + p.seg.size()*sizeof(gl::AttSeg);
        CUDA_CHECK(cudaMemcpyAsync(s.plan, h, s.plan_bytes, cudaMemcpyHostToDevice, s.stream));   // (s.stream null, the first step: the default stream)
        memcpy(s.key, key, sizeof(key));
    }
    ga_toks * t = s.h_toks[s.slot];
    for (int i = 0; i < n; ++i) {
        t->tok[i] = gl::AttTok{0, {0, 0}, cells[i], i, 0, 0};
        t->vis[1 + 2*i]     = (uint64_t) (uint32_t) vis[4*i]     | (uint64_t) (uint32_t) vis[4*i + 1] << 32;
        t->vis[1 + 2*i + 1] = (uint64_t) (uint32_t) vis[4*i + 2] | (uint64_t) (uint32_t) vis[4*i + 3] << 32;
    }
    t->vis[0] = (uint64_t) tail0;
    CUDA_CHECK(cudaMemcpyAsync(s.toks, t, sizeof(ga_toks), cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaEventRecord(s.h_done[s.slot], s.stream));
    if (!s.stream) {
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    s.n = n; s.plan_ok = true;
}

void * ggml_cuda_glob_attn_raw(int device, const ggml_tensor * op) {
    static const bool on = !getenv("GGML_CUDA_ATTN_RAW") || atoi(getenv("GGML_CUDA_ATTN_RAW")) != 0;
    ga_state & s = ga_init(device);
    if (!on || !s.ok || ggml_nelements(op->src[0]) > (int64_t) GA_T*GA_NQ*gl::HD) {
        return nullptr;
    }
    s.raw_op = op;
    return s.raw;
}

bool ggml_cuda_glob_attn_chain(int device, int64_t T) {
    ga_state & s = ga_init(device);
    return s.ok && T > GA_T && s.chain && s.b_T == T;
}

void ggml_cuda_op_glob_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool half = ctx.q4g_half4 == dst;
    ctx.q4g_half4 = nullptr;
    const bool rows_only = ctx.wz_rows_only;
    ctx.wz_rows_only = false;
    const bool att_next = ctx.q4g_att_next;
    ctx.q4g_att_next = false;
    ga_state & s = ga_init(ctx.device);
    GGML_ASSERT(s.ok);
    {
        std::lock_guard<std::mutex> lock(g_ga_lock);
        const ggml_backend_buffer_t kv = ga_kv_of(dst);
        if (s.owner_kv == nullptr) {
            s.owner_kv = kv;
        }
        GGML_ASSERT(s.owner_kv == kv && "ggml_glob_attn: the buffers serve another KV cache");
        s.owner_ctx = &ctx;
    }
    cudaStream_t stream = ctx.stream();
    s.stream = stream;
    const int layer = ggml_get_op_params_i32(dst, 1);

    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * g = dst->src[3];
    const ggml_tensor * kk = dst->src[5], * kv = dst->src[6];
    const bool store = ggml_get_op_params_i32(dst, 3) != 0;   // K and V alone (q: k, no gate)
    const int T = (int) (ggml_nelements(q)/((store ? GA_NK : GA_NQ)*gl::HD));
    GGML_ASSERT((T > GA_T ? s.b_T == T : s.plan_ok && s.n == T) && "ggml_glob_attn: no plan for this step (its input was not set through the backend)");
    GGML_ASSERT(ggml_is_contiguous(dst));
    const auto step = [](const ggml_tensor * t, int per) { return (int) ((t->ne[0] == per ? t->nb[1] : t->nb[2])/sizeof(float)); };   // [per, T] or [128, heads, T]

    const int sq = store ? 0 : step(q, GA_NQ*gl::HD), sk = step(k, GA_NK*gl::HD), sv = step(v, GA_NK*gl::HD), sg = store ? 0 : step(g, GA_NQ*gl::HD);
    gl::AttP a = {};
    a.x = s.raw; a.ldx = GA_RAW; a.at = GA_AT;
    a.d = gl::AttDims{GA_NQ, GA_NK, GA_NQ/GA_NK}; a.kv0 = 0; a.nkv = GA_NK;
    a.layer = layer; a.q8 = s.q8; a.qs = s.qs; a.qcap = GA_T;
    a.part = s.part; a.fold = s.fold; a.sync = s.sync;
    a.ldy = GA_NQ*gl::HD; a.amax = s.amax;
    a.qscale = ggml_get_op_params_f32(dst, 2)*gl::A_LOG; a.gate = true;
    // the layer's cache in T4 tiles (GGML_TENSOR_FLAG_KV4_TILES): kk and kv are its K and its V plane
    const ggml_tensor * root = ggml_cuda_kv4t_root(kk);
    GGML_ASSERT(root != nullptr && root == ggml_cuda_kv4t_root(kv) && kk->data == root->data && ggml_nbytes(kk) + ggml_nbytes(kv) == ggml_nbytes(root) &&
                ggml_nbytes(root) % (GA_NK*gl::T4_B) == 0 && "ggml_glob_attn: the cache is not in tiles");
    a.t4 = (char *) root->data;
    if (store) {
        GGML_ASSERT(!half && T > GA_T);
        a.sk32 = sk; a.sv32 = sv;
        const int C = s.chain ? 1 : (int) s.b_n.size();   // one launch, or the pass's records one after the other
        for (int j = 0, row = 0; j < C; ++j) {
            const int n = s.chain ? T : s.b_n[j];
            if (!s.chain) {
                a.tok = s.b_toks[j].tok;
            } else if (s.b_fixed) {
                gf_args(s, 0, a);
            } else {
                a.tok = (const gl::AttTok *) s.b_toks;
            }
            a.k32 = (const float *) k->data + (size_t) row*sk; a.v32 = (const float *) v->data + (size_t) row*sv; a.q32 = a.k32;   // q32: "in fp32 rows"; not read
            a.x16 = false;
            gl::k_att_store<gl::KEYS_STORE><<<s.sms, 512, 0, stream>>>(a, n);
            CUDA_CHECK(cudaGetLastError());
            row += n;
        }
        return;
    }
    if (T > GA_T && s.chain) {
        if (!s.b_fixed) {
            a.off = (const int *) s.b_plan; a.split = (const gl::AttSplit *) (s.b_plan + (size_t) (s.sms + gl::OFF_X)*sizeof(int));
            a.seg = (const gl::AttSeg *) ((const char *) a.split + (size_t) s.b_splits[0]*sizeof(gl::AttSplit));
            a.tok = (const gl::AttTok *) s.b_toks;
        }
        a.vis = nullptr;
        a.q8 = s.c_q8; a.qs = s.c_qs; a.qcap = s.c_cap; a.amax = s.c_amax;
        if (s.b_fixed) {
            gf_args(s, 0, a);
        }
        a.q32 = (const float *) q->data; a.k32 = (const float *) k->data; a.v32 = (const float *) v->data; a.g32 = (const float *) g->data;
        const int pk = half && ggml_cuda_q4g_pack4() ? 2 : 1;
        a.sq32 = sq/pk; a.sk32 = sk/pk; a.sv32 = sv/pk; a.sg32 = sg/pk;
        a.y32 = (float *) dst->data; a.x16 = half;
        if (half && att_next) {
            a.y = (gl::bf16 *) dst->data; a.y32 = nullptr;
            ctx.q4g_att = dst; ctx.q4g_att_amax = s.c_amax;
            gl::k_attention<true, false, 0, gl::KEYS_ROWS16><<<s.sms, gl::A_TH<true>, gl::A_SMEM<true>, stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        gl::k_attention<true, false, 0, gl::KEYS_CHAIN><<<s.sms, gl::A_TH<true>, gl::A_SMEM<true>, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    GGML_ASSERT(!half);
    // a pass of at most 16 tokens: one launch, on the step's tables; more: its records one after the other, each on its own
    const int C = T > GA_T ? (int) s.b_n.size() : 1;
    const bool given = s.raw_op == dst && T <= GA_T;   // the products wrote the raw rows
    s.raw_op = nullptr;
    for (int j = 0, row = 0; j < C; ++j) {
        const int n = T > GA_T ? s.b_n[j] : T;
        if (!given) k_ga_raw<<<dim3(9, n), 512, 0, stream>>>((const float *) q->data + (size_t) row*sq, (const float *) k->data + (size_t) row*sk, (const float *) v->data + (size_t) row*sv,
                (const float *) g->data + (size_t) row*sg, s.raw, GA_NQ*gl::HD, GA_NK*gl::HD, sq, sk, sv, sg);
        if (T > GA_T) {
            const char * p = s.b_plan + s.b_off[j];
            a.off = (const int *) p; a.split = (const gl::AttSplit *) (p + (size_t) (s.sms + gl::OFF_X)*sizeof(int));
            a.seg = (const gl::AttSeg *) ((const char *) a.split + (size_t) s.b_splits[j]*sizeof(gl::AttSplit));
            a.tok = s.b_toks[j].tok; a.vis = s.b_toks[j].vis;
        } else {
            a.tok = s.toks->tok; a.off = s.plan->off; a.seg = s.plan->seg; a.split = s.plan->split; a.vis = s.toks->vis;
        }
        a.y32 = (float *) dst->data + (size_t) row*a.ldy;
        if (T <= GA_T && ga_dec()) {
            int8_t * o8 = nullptr; float * o8s = nullptr; int o8ldt = 0;
            const bool img = rows_only && ggml_cuda_q4g_tiles_act(ctx, GA_NQ*gl::HD, T, &o8, &o8s, &o8ldt);
            if (img) {
                a.y32 = nullptr; a.yq = o8; a.ys = o8s; a.lds = o8ldt;
            } else {
                a.yq = (int8_t *) s.y8; a.ys = (float *) (s.y8 + (size_t) GA_T*GA_NQ*gl::HD) + GA_T; a.lds = GA_T;
            }
            gl::k_attention<true, true, 0, gl::KEYS_ALL><<<s.sms, gl::A_TH<true>, gl::A_SMEM<true>, stream>>>(a);
            if (img) {
                ctx.q4g_act = dst;   // ggml_cuda_q4g_tiles_mul takes them for this tensor
                ctx.q4g_glu_done = true;
            }
            break;
        }
        gl::k_attention<true, false, 0, gl::KEYS_ALL><<<s.sms, gl::A_TH<true>, gl::A_SMEM<true>, stream>>>(a);
        row += n;
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---- the window layers of a pass of more than 16 consecutive tokens (win-attn.cu), by QEngine's k_attention<false>: its plan, one launch a piece. A piece
// ends with a tile, and has 2048 tokens at most: with the 2047 positions before it, the 64 tiles of a ring. (Here for the buffers, and for this file's level of
// register usage)

// (cos, sin) of positions pos0 + t at the frequencies 2 i, 2 i + 1
__global__ void k_wc_rope(const int pos0, const float * __restrict__ inv, float4 * __restrict__ rope, const int T) {
    const int i = threadIdx.x;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        float a, b, c, d;
        const float p = (float) (pos0 + t);
        sincosf(p*inv[2*i], &a, &b);
        sincosf(p*inv[2*i + 1], &c, &d);
        rope[(size_t) t*32 + i] = make_float4(b, a, d, c);
    }
}

// the same from the tokens' own positions: a captured graph replays it for another step
__global__ void k_wf_rope(const gl::AttTok * __restrict__ tok, const float * __restrict__ inv, float4 * __restrict__ rope) {
    const int i = threadIdx.x, t = blockIdx.x;
    float a, b, c, d;
    const float p = (float) tok[t].pos;
    sincosf(p*inv[2*i], &a, &b);
    sincosf(p*inv[2*i + 1], &c, &d);
    rope[(size_t) t*32 + i] = make_float4(b, a, d, c);
}

bool ggml_cuda_chunk_fixed(int device, int64_t T) {
    const ga_state & s = ga_init(device);
    return s.ok && T > GA_T && T <= GF_T && s.b_fixed && s.chain && s.b_T == T && s.w_fixed && s.w_T == T;
}

bool ggml_cuda_win_chunk_supported(int device) { return ga_init(device).ok; }

void ggml_cuda_win_chunk_step(int device, int pos0, int T) {
    ga_state & s = ga_init(device);
    GGML_ASSERT(s.ok && T > 0 && pos0 >= 0);
    ggml_cuda_set_device(device);
    if (s.w_done == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&s.w_done, cudaEventDisableTiming));
        uint32_t rings[gl::WINDOW_LAYERS*GA_NK];
        for (int i = 0; i < gl::WINDOW_LAYERS*GA_NK; ++i) {
            rings[i] = (uint32_t) i;
        }
        CUDA_CHECK(cudaMalloc((void **) &s.w_rings, sizeof(rings)));
        CUDA_CHECK(cudaMemcpy(s.w_rings, rings, sizeof(rings), cudaMemcpyHostToDevice));
    }
    s.w_fixed = T <= GF_T && T <= gl::WINDOW - pos0 % gl::KT &&
        gf_put(s, 1, gl::att_plan({gl::AttRun{(uint64_t) (uintptr_t) s.w_rings, 0, pos0, T}}, gl::AttDims{GA_NQ, GA_NK, GA_NQ/GA_NK}, s.sms, false, false, GA_PARTS),
               (uint64_t) (uintptr_t) s.w_rings, pos0, T);
    if (s.w_fixed) {
        s.w_pos0 = pos0; s.w_T = T;
        return;
    }
    CUDA_CHECK(cudaEventSynchronize(s.w_done));   // (the copy of the pass before ran: the host buffer is free)
    s.w.clear();
    std::vector<gl::AttPlan> plans;
    size_t bytes = 0;
    int most = 0;
    for (int at = 0; at < T;) {
        const int pos = pos0 + at, n = std::min(T - at, gl::WINDOW - pos % gl::KT);
        plans.push_back(gl::att_plan({gl::AttRun{(uint64_t) (uintptr_t) s.w_rings, 0, pos, n}}, gl::AttDims{GA_NQ, GA_NK, GA_NQ/GA_NK}, s.sms, false, false, GA_PARTS));
        const gl::AttPlan & p = plans.back();
        GGML_ASSERT((int) p.off.size() == s.sms + gl::OFF_X && p.parts <= GA_PARTS);
        const size_t toks = bytes + p.off.size()*sizeof(int) + p.split.size()*sizeof(gl::AttSplit) + p.seg.size()*sizeof(gl::AttSeg);
        s.w.push_back({ at, n, (int) p.split.size(), bytes, toks });
        bytes = (toks + n*sizeof(gl::AttTok) + 63) & ~(size_t) 63;
        most = std::max(most, n);
        at += n;
    }
    if (bytes > s.w_cap || T > s.w_rope_T) {
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        if (s.w_buf != nullptr) {
            CUDA_CHECK(cudaFree(s.w_buf)); CUDA_CHECK(cudaFreeHost(s.hw_buf)); CUDA_CHECK(cudaFree(s.w_rope));
        }
        s.w_cap = bytes + bytes/2; s.w_rope_T = T;
        CUDA_CHECK(cudaMalloc((void **) &s.w_buf, s.w_cap));
        CUDA_CHECK(cudaMallocHost((void **) &s.hw_buf, s.w_cap));
        CUDA_CHECK(cudaMalloc((void **) &s.w_rope, (size_t) T*32*sizeof(float4)));
    }
    GGML_ASSERT(ga_chunk_rows(s, std::max(most, std::min(T, 2048))) && "GGML_OP_WIN_ATTN: no memory for a prompt's rows");
    for (size_t j = 0; j < plans.size(); ++j) {
        const gl::AttPlan & p = plans[j];
        char * h = s.hw_buf + s.w[j].off;
        memcpy(h, p.off.data(), p.off.size()*sizeof(int));                           h += p.off.size()*sizeof(int);
        memcpy(h, p.split.data(), p.split.size()*sizeof(gl::AttSplit));              h += p.split.size()*sizeof(gl::AttSplit);
        memcpy(h, p.seg.data(), p.seg.size()*sizeof(gl::AttSeg));                    h += p.seg.size()*sizeof(gl::AttSeg);
        gl::AttTok * t = (gl::AttTok *) h;
        for (int i = 0; i < s.w[j].n; ++i) {
            t[i] = gl::AttTok{(uint64_t) (uintptr_t) s.w_rings, {0, 0}, pos0 + s.w[j].tok + i, i, 0, 0};
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(s.w_buf, s.hw_buf, bytes, cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaEventRecord(s.w_done, s.stream));
    if (!s.stream) {
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    s.w_pos0 = pos0; s.w_T = T;
}

void ggml_cuda_op_win_chunk(ggml_backend_cuda_context & ctx, ggml_tensor * dst, char * pool, const float * inv) {
    ga_state & s = ga_init(ctx.device);
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * g = dst->src[3], * kk = dst->src[5], * kv = dst->src[6], * cells = dst->src[7];
    const int T = (int) ggml_nelements(cells), layer = ggml_get_op_params_i32(dst, 1);
    GGML_ASSERT(s.ok && s.w_T == T && ggml_is_contiguous(dst) && "GGML_OP_WIN_ATTN: no plan for this prompt batch");
    cudaStream_t stream = ctx.stream();
    s.stream = stream;
    if (layer == 0 && s.w_fixed) {
        k_wf_rope<<<T, 32, 0, stream>>>((const gl::AttTok *) (s.f_buf[1] + gf_tok(s)), inv, s.f_rope);
    } else if (layer == 0) {
        k_wc_rope<<<std::min(T, 4*s.sms), 32, 0, stream>>>(s.w_pos0, inv, s.w_rope, T);
    }
    const auto step = [](const ggml_tensor * t, int per) { return (int) ((t->ne[0] == per ? t->nb[1] : t->nb[2])/sizeof(float)); };   // [per, T] or [128, heads, T]
    gl::AttP a = {};
    a.x16 = ctx.q4g_half4 == dst;
    ctx.q4g_half4 = nullptr;
    const bool r16 = a.x16 && ctx.q4g_att_next && T <= s.c_cap;
    ctx.q4g_att_next = false;
    a.ldx = GA_RAW; a.at = GA_AT; a.d = gl::AttDims{GA_NQ, GA_NK, GA_NQ/GA_NK}; a.kv0 = 0; a.nkv = GA_NK;
    a.layer = layer; a.pool = pool; a.q8 = s.c_q8; a.qs = s.c_qs; a.qcap = s.c_cap; a.amax = s.c_amax;
    a.part = s.part; a.fold = s.fold; a.sync = s.sync; a.ldy = GA_NQ*gl::HD;
    a.qscale = ggml_get_op_params_f32(dst, 2)*gl::A_LOG; a.gate = true;
    a.k16 = (__half *) kk->data; a.v16 = (__half *) kv->data; a.ld16 = GA_NK*gl::HD;
    a.sq32 = step(q, GA_NQ*gl::HD); a.sk32 = step(k, GA_NK*gl::HD); a.sv32 = step(v, GA_NK*gl::HD); a.sg32 = step(g, GA_NQ*gl::HD);
    if (a.x16 && ggml_cuda_q4g_pack4()) {
        a.sq32 /= 2; a.sk32 /= 2; a.sv32 /= 2; a.sg32 /= 2;
    }
    if (r16) {
        ctx.q4g_att = dst; ctx.q4g_att_amax = s.c_amax;
    }
    if (s.w_fixed) {
        gf_args(s, 1, a);
        a.rope = s.f_rope; a.cells = (const int64_t *) cells->data;
        a.q32 = (const float *) q->data; a.k32 = (const float *) k->data; a.v32 = (const float *) v->data; a.g32 = (const float *) g->data; a.y32 = (float *) dst->data;
        if (r16) {
            a.y = (gl::bf16 *) dst->data; a.y32 = nullptr;
            gl::k_attention<false, false, 0, gl::KEYS_ROWS16><<<s.sms, gl::A_TH<false>, gl::A_SMEM<false>, stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        gl::k_attention<false, false, 0, gl::KEYS_CHAIN><<<s.sms, gl::A_TH<false>, gl::A_SMEM<false>, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    for (const auto & w : s.w) {
        a.off = (const int *) (s.w_buf + w.off); a.split = (const gl::AttSplit *) (s.w_buf + w.off + (size_t) (s.sms + gl::OFF_X)*sizeof(int));
        a.seg = (const gl::AttSeg *) ((const char *) a.split + (size_t) w.splits*sizeof(gl::AttSplit));
        a.tok = (const gl::AttTok *) (s.w_buf + w.toks); a.rope = s.w_rope + (size_t) w.tok*32;
        a.cells = (const int64_t *) cells->data + w.tok;
        a.q32 = (const float *) q->data + (size_t) w.tok*a.sq32; a.k32 = (const float *) k->data + (size_t) w.tok*a.sk32;
        a.v32 = (const float *) v->data + (size_t) w.tok*a.sv32; a.g32 = (const float *) g->data + (size_t) w.tok*a.sg32;
        a.y32 = (float *) dst->data + (size_t) w.tok*a.ldy;
        if (r16) {
            a.y = (gl::bf16 *) dst->data + (size_t) w.tok*a.ldy; a.y32 = nullptr; a.amax = s.c_amax + w.tok;
            gl::k_attention<false, false, 0, gl::KEYS_ROWS16><<<s.sms, gl::A_TH<false>, gl::A_SMEM<false>, stream>>>(a);
            continue;
        }
        gl::k_attention<false, false, 0, gl::KEYS_CHAIN><<<s.sms, gl::A_TH<false>, gl::A_SMEM<false>, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif   // GGML_USE_HIP
