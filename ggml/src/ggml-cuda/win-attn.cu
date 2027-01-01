// GGML_OP_WIN_ATTN: Muse Glimmer's sliding-window attention of a verification pass (1 to 16 consecutive tokens of one sequence)
// in one launch per layer, by QEngine's k_winzero: the norms of Q and K, RoPE, the K and V rows stored, the INT8 scores over the
// last 2048 positions, P x V, sigmoid(gate) x the output. The kernel, its plan (wz_plan) and its key tiles (T8: INT8 K and V of 64
// positions, a scale a row) are QEngine's (qe/, github.com/bpx03/qengine; MIT License, Copyright (c) 2026 Krzysztof Jagus, see
// qe/LICENSE), with the changes marked AVALON there.
//
// The keys: a ring of 64 tiles (4096 positions) by window layer and K/V head, 85 MB for Muse Glimmer, kept beside llama.cpp's
// KV cache, which stays what every other reader takes (prompt batches, saved states, the paths without this op): k_winzero writes
// each token's K and V rows to both. The ring is filled from the cache's rows (ggml_cuda_win_attn_import) whenever something else
// wrote them (llama.cpp decides: a prompt, a restored state).
// The plan of a step (which block takes which keys for which tokens) is host work on the tokens' positions and parents: made when
// llama.cpp sets that input tensor (GGML_CUDA_WIN_ATTN_POS), copied to a device table the captured graphs read.
// A tree of drafts (a token sees the cache, its ancestors and itself), as QEngine's step.cuh does it: the rows of the first chain go to
// the ring, those of every other branch, and its ancestors once more (AttP::twice), to a private copy of the ring's last tiles
// (AttP::tail), filled first with the ring's tile when the pass starts inside one; the pass after the acceptance takes the copy of
// the accepted branch back into the ring (k_wz_tails, both ways, from the same table).
#include "win-attn.cuh"
#include "q4g-tiles.cuh"
#include "glob-attn.cuh"

#if defined(GGML_USE_HIP)

#include "win-attn-amd.cuh"

#include <cstring>
#include <mutex>

namespace {

struct wa_state {
    bool tried = false, ok = false;
    wa_ring * ring = nullptr;      // by layer
    wa_own  * own  = nullptr;      // by layer, two each
    wa_rows * rows = nullptr;
    wa_step * step = nullptr;
    int32_t * dimp = nullptr;      // the import's {first, n, cells}
    wa_step host = {};
    std::vector<int> par;          // the last pass's parents
    std::vector<int> branch;       // and the branch of each of its rows
    bool imported = false;         // since the last pass
    bool plan_ok  = false;
    const half * kk[WA_LAYERS] = {}, * kv[WA_LAYERS] = {};
    uint64_t pending = 0;
    int imp_first = 0, imp_n = 0;
    static constexpr int SLOTS = 8;   // as win-attn.cu's NVIDIA state: passes are queued with the host ahead
    void * h_step[SLOTS] = {}; cudaEvent_t h_done[SLOTS] = {}; int slot = 0;
    cudaStream_t stream = nullptr;
    ggml_backend_buffer_t owner_kv = nullptr;
    const ggml_backend_cuda_context * owner_ctx = nullptr;
};
wa_state g_wa[GGML_CUDA_MAX_DEVICES];
std::mutex g_wa_lock;

ggml_backend_buffer_t wa_kv_of(const ggml_tensor * op) {
    const ggml_tensor * kk = op->src[5];
    return kk == nullptr ? nullptr : kk->view_src ? kk->view_src->buffer : kk->buffer;
}

void wa_free(wa_state & s) {
    for (void * p : { (void *) s.ring, (void *) s.own, (void *) s.rows, (void *) s.step, (void *) s.dimp }) {
        if (p != nullptr) {
            CUDA_CHECK(cudaFree(p));
        }
    }
    for (int i = 0; i < wa_state::SLOTS; ++i) {
        if (s.h_step[i] != nullptr) {
            CUDA_CHECK(cudaFreeHost(s.h_step[i]));
            CUDA_CHECK(cudaEventDestroy(s.h_done[i]));
        }
    }
}

wa_state & wa_init(int device) {
    wa_state & s = g_wa[device];
    if (s.tried) {
        return s;
    }
    std::lock_guard<std::mutex> lock(g_wa_lock);
    if (s.tried) {
        return s;
    }
    s.tried = true;
    if (!GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc)) {
        return s;
    }
    ggml_cuda_set_device(device);
    const size_t sz[5] = { sizeof(wa_ring)*WA_LAYERS, sizeof(wa_own)*2*WA_LAYERS, sizeof(wa_rows), sizeof(wa_step), (2 + WA_WIN)*sizeof(int32_t) };
    void * p[5] = {};
    bool ok = true;
    for (int i = 0; i < 5 && ok; ++i) {
        ok = cudaMalloc(&p[i], sz[i]) == cudaSuccess && cudaMemset(p[i], 0, sz[i]) == cudaSuccess;
    }
    s.ring = (wa_ring *) p[0]; s.own = (wa_own *) p[1]; s.rows = (wa_rows *) p[2]; s.step = (wa_step *) p[3]; s.dimp = (int32_t *) p[4];
    if (!ok) {
        (void) cudaGetLastError();
        wa_free(s);
        s = wa_state();
        s.tried = true;
        GGML_LOG_WARN("%s: no memory for the window attention's keys (%.0f MiB): the op is not offered\n", __func__, (sz[0] + sz[1])/1048576.0);
        return s;
    }
    for (int i = 0; i < wa_state::SLOTS; ++i) {
        CUDA_CHECK(cudaMallocHost(&s.h_step[i], sizeof(wa_step)));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.h_done[i], cudaEventDisableTiming));
    }
    s.ok = true;
    GGML_LOG_INFO("%s: window attention in two launches a layer, %.0f MiB of keys\n", __func__, (sz[0] + sz[1])/1048576.0);
    return s;
}

void wa_import_layer(wa_state & s, int layer, cudaStream_t stream) {
    if (s.imp_n > 0) {
        k_wa_import<<<(2*s.imp_n + 7)/8, 256, 0, stream>>>(s.kk[layer], s.kv[layer], s.dimp + 2, s.ring + layer, s.imp_first, s.imp_n);
        CUDA_CHECK(cudaGetLastError());
    }
}

}   // namespace

bool ggml_cuda_win_attn_supported(int device, const ggml_tensor * op) {
    static const bool on = !getenv("GGML_CUDA_WIN_ATTN") || atoi(getenv("GGML_CUDA_WIN_ATTN")) != 0;
    if (!on || device < 0 || device >= GGML_CUDA_MAX_DEVICES || ggml_get_op_params_i32(op, 0) != 0) {
        return false;
    }
    const int64_t T = ggml_nelements(op->src[7]);
    const int layer = ggml_get_op_params_i32(op, 1);
    if (T < 1 || T > WA_T || ggml_nelements(op->src[0]) != T*4096 || ggml_nelements(op->src[1]) != T*256 || layer < 0 || layer >= WA_LAYERS || !wa_init(device).ok) {
        return false;
    }
    const ggml_backend_buffer_t kv = wa_kv_of(op);
    std::lock_guard<std::mutex> lock(g_wa_lock);
    wa_state & s = g_wa[device];
    if (kv == nullptr || !s.ok) {
        return false;
    }
    if (s.owner_kv == nullptr) {
        s.owner_kv = kv;
    }
    return s.owner_kv == kv;
}

void ggml_cuda_win_attn_release(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_wa_lock);
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
        wa_state & s = g_wa[device];
        if (!s.ok || (s.owner_ctx != ctx && s.owner_ctx != nullptr)) {
            continue;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        wa_free(s);
        s = wa_state();   // (allocated again when a cache next asks)
    }
}

void ggml_cuda_win_attn_import(int device, const int32_t * imp, const void *) {
    wa_state & s = wa_init(device);
    if (!s.ok || imp[1] <= 0) {
        return;
    }
    GGML_ASSERT(imp[1] <= WA_WIN);
    s.imp_first = imp[0]; s.imp_n = imp[1]; s.imported = true; s.pending = 0;
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaDeviceSynchronize());   // (the passes that wrote those rows; once a request)
    CUDA_CHECK(cudaMemcpy(s.dimp, imp, (2 + imp[1])*sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int l = 0; l < WA_LAYERS; ++l) {
        if (s.kk[l] == nullptr) {
            s.pending |= 1ull << l;
        } else {
            wa_import_layer(s, l, s.stream);
        }
    }
}

void ggml_cuda_win_attn_positions(int device, const int32_t * d, int count) {
    wa_state & s = wa_init(device);
    const int n = (count - 3)/2;
    if (!s.ok || n > WA_T) {
        return;
    }
    const int32_t * pos = d, * par = d + n, * back = d + 2*n;
    GGML_ASSERT(n >= 1 && count == 2*n + 3);
    wa_step & h = s.host;
    // the accepted rows of the pass before: the last of its branch `back` (0: the first chain) before this pass, and its ancestors; none behind an import, which
    // took the whole window from llama.cpp's cache
    h.n_take = 0;
    if (!s.imported && s.plan_ok) {
        int at = -1;
        for (int i = 0; i < h.n; ++i) {
            if (s.branch[i] == back[0] && h.pos[i] < pos[0] && (at < 0 || h.pos[i] > h.pos[at])) {
                at = i;
            }
        }
        for (; at >= 0; at = s.par[at]) {
            h.take[h.n_take++] = make_int2(at, h.pos[at]);
        }
    }
    s.imported = false;
    s.par.assign(par, par + n);
    s.branch.assign(n, 0);
    for (int i = 0, b = 0; i < n; ++i) {
        GGML_ASSERT(i == 0 ? par[0] == -1 : par[i] >= 0 && par[i] < i);
        b += i > 0 && par[i] != i - 1;
        s.branch[i] = b;
        h.pos[i] = pos[i];
        h.see[i] = (i > 0 ? h.see[par[i]] : 0) | 1ull << i;
    }
    h.pos0 = pos[0]; h.n = n; h.odd ^= 1;
    ggml_cuda_set_device(device);
    s.slot = (s.slot + 1) % wa_state::SLOTS;
    CUDA_CHECK(cudaEventSynchronize(s.h_done[s.slot]));
    memcpy(s.h_step[s.slot], &h, sizeof(h));
    CUDA_CHECK(cudaMemcpyAsync(s.step, s.h_step[s.slot], sizeof(h), cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaEventRecord(s.h_done[s.slot], s.stream));
    if (!s.stream) {
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    s.plan_ok = true;
}

void * ggml_cuda_win_attn_raw(int, const ggml_tensor *) { return nullptr; }

void ggml_cuda_op_win_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    wa_state & s = wa_init(ctx.device);
    GGML_ASSERT(s.ok);
    {
        std::lock_guard<std::mutex> lock(g_wa_lock);
        const ggml_backend_buffer_t kv = wa_kv_of(dst);
        if (s.owner_kv == nullptr) {
            s.owner_kv = kv;
        }
        GGML_ASSERT(s.owner_kv == kv && "GGML_OP_WIN_ATTN: the keys serve another KV cache");
        s.owner_ctx = &ctx;
    }
    cudaStream_t stream = ctx.stream();
    s.stream = stream;
    const int layer = ggml_get_op_params_i32(dst, 1);
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * g = dst->src[3], * kk = dst->src[5], * kv = dst->src[6], * cells = dst->src[7];
    const int T = (int) ggml_nelements(cells);
    GGML_ASSERT(s.plan_ok && s.host.n == T && "GGML_OP_WIN_ATTN: no plan for this step");
    GGML_ASSERT(ggml_is_contiguous(dst));
    const auto step = [](const ggml_tensor * t, int per) { return (int64_t) ((t->ne[0] == per ? t->nb[1] : t->nb[2])/sizeof(float)); };   // [per, T] or [128, heads, T]
    s.kk[layer] = (const half *) kk->data; s.kv[layer] = (const half *) kv->data;
    if (s.pending >> layer & 1) {   // (the first pass: run kernel by kernel, never inside a capture)
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
        GGML_ASSERT(cap == cudaStreamCaptureStatusNone && "GGML_OP_WIN_ATTN: an import inside a captured graph");
        wa_import_layer(s, layer, stream);
        s.pending &= ~(1ull << layer);
    }
    wa_prep_args p;
    p.q = (const float *) q->data; p.k = (const float *) k->data; p.v = (const float *) v->data;
    p.sq = step(q, 4096); p.sk = step(k, 256); p.sv = step(v, 256);
    p.step = s.step; p.ring = s.ring + layer; p.own = s.own + 2*layer; p.rows = s.rows;
    p.k16 = (half *) kk->data; p.v16 = (half *) kv->data; p.cells = (const int64_t *) cells->data;
    p.theta_scale = powf(ggml_get_op_params_f32(dst, 3), -2.0f/128); p.qscale = ggml_get_op_params_f32(dst, 2)/sqrtf(128.0f); p.T = T;
    k_wa_prep<<<(2*WA_T + 36*T + 7)/8, 256, 0, stream>>>(p);

    const bool rows_only = ctx.wz_rows_only;
    ctx.wz_rows_only = false;
    wa_args a = {};
    a.step = s.step; a.ring = p.ring; a.own = p.own; a.rows = s.rows;
    a.gate = (const float *) g->data; a.sg = step(g, 4096);
    const bool img = rows_only && ggml_cuda_q4g_tiles_act(ctx, 4096, T, &a.q, &a.xs, &a.ldt);
    a.out = img ? nullptr : (float *) dst->data;
    k_wa<<<2*T, WA_TH, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    if (img) {
        ctx.q4g_act = dst;   // ggml_cuda_q4g_tiles_mul takes them for this tensor
        ctx.q4g_glu_done = true;
    }
}

#else

#include "qe/kernels/attention_zero.cuh"

#include <cstring>
#include <mutex>

namespace {

constexpr int WZ_T      = 32;                    // tokens of a step (a chain no deeper than WZ_KEYS x 8)
constexpr int WZ_NQ     = gl::HEADS, WZ_NK = gl::KV_HEADS;
constexpr int WZ_RAW    = (2*WZ_NQ + 2*WZ_NK)*gl::HD;   // a token's raw rows: q, k, v, gate
constexpr int WZ_PAGES  = gl::WINDOW_LAYERS*WZ_NK;
constexpr int WZ_COPIES = 24;                    // private copies: branches beside the first chain (llama_kv_cache::wz_ok), 2.7 MB each
constexpr int WZ_TWICE  = WZ_COPIES*WZ_T;        // rows stored once more

struct wz_jobs { int n; int j[WZ_COPIES][3]; };  // {copy, first tile, tiles}
// a step's table on the device
struct wz_step {
    gl::WzP plan;
    int2    twice[WZ_TWICE];
    wz_jobs fork, back;                          // the ring's tiles into copies; a copy back into the ring
};
// where a token's raw rows lie, in pieces of 128: q [32], k [2], v [2], gate [32]
constexpr gl::AttAt WZ_AT{{0, 16}, {36, 52}, {32, 33}, {34, 35}};

struct wz_state {
    bool tried = false, ok = false;
    int sms = 0;
    char * pool = nullptr, * part = nullptr;
    unsigned * sync = nullptr;
    float * amax = nullptr, * inv = nullptr;
    float4 * rope = nullptr;
    gl::bf16 * raw = nullptr;
    const ggml_tensor * raw_op = nullptr;   // the op whose raw rows its products wrote (ggml_cuda_win_attn_raw)
    wz_step * step = nullptr;
    char * tail = nullptr;
    float freq_base = 0.0f;
    int pos0 = -1, n = 0;
    bool plan_ok = false;
    const __half * kk[gl::WINDOW_LAYERS] = {}, * kv[gl::WINDOW_LAYERS] = {};   // the layers' rows in llama.cpp's cache, as the op last saw them
    uint64_t pending = 0;                                                      // layers whose import waits for the op
    int imp_first = 0, imp_n = 0;
    // the step's positions and the import's {first, n, cells} in buffers of our own: a graph input's memory on the card does
    // not hold until the op runs (a reused graph: found changed at the first window layer)
    int32_t * dpos = nullptr, * dimp = nullptr;
    // the step's table and positions go to the card when the inputs are set, queued on the stream that runs the op, from
    // pinned host slots taken in turn, each guarded by an event: passes without an output are queued one behind the other
    // with the host ahead (measured: 7 to 9 ms of work left on the card when the next inputs are set), so a copy outside
    // the stream changed the table under the pass before, and one host buffer was written again before its copy ran
    static constexpr int SLOTS = 8;
    void * h_plan[SLOTS] = {}; int32_t * h_pos[SLOTS] = {}; cudaEvent_t h_done[SLOTS] = {}; int slot = 0;
    cudaStream_t stream = nullptr;   // the op's, known from its first pass on
    const int32_t * imp_dev = nullptr;                                         // {first, n, cells}: the import tensor on the device
    // the one cache these tiles serve (the buffer of its K rows), and the backend context that runs its op (null until it has)
    ggml_backend_buffer_t owner_kv = nullptr;
    const ggml_backend_cuda_context * owner_ctx = nullptr;
};
wz_state g_wz[GGML_CUDA_MAX_DEVICES];
std::mutex g_wz_lock;

ggml_backend_buffer_t wz_kv_of(const ggml_tensor * op) {
    const ggml_tensor * kk = op->src[5];
    return kk == nullptr ? nullptr : kk->view_src ? kk->view_src->buffer : kk->buffer;
}

wz_state & wz_init(int device) {
    wz_state & s = g_wz[device];
    if (s.tried) {
        return s;
    }
    std::lock_guard<std::mutex> lock(g_wz_lock);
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
    const size_t pool_bytes = (size_t) WZ_PAGES*gl::PAGE_B, part_bytes = (size_t) gl::WZ_TOK*2*gl::WZ_SEGS*gl::WZ_PART;
    const size_t tail_bytes = (size_t) WZ_COPIES*WZ_NK*gl::TAIL_KV_B;
    void * p[9] = {};
    const size_t sz[9] = { pool_bytes, part_bytes, sizeof(unsigned), WZ_T*sizeof(float), 64*sizeof(float), (size_t) WZ_T*32*sizeof(float4),
                           (size_t) WZ_T*WZ_RAW*sizeof(gl::bf16), sizeof(wz_step), tail_bytes };
    for (int i = 0; i < 9; ++i) {
        if (cudaMalloc(&p[i], sz[i]) != cudaSuccess) {
            (void) cudaGetLastError();
            for (int j = 0; j < i; ++j) {
                cudaFree(p[j]);
            }
            GGML_LOG_WARN("%s: no memory for the window attention's key tiles (%.0f MiB): the op is not offered\n", __func__, pool_bytes/1048576.0);
            return s;
        }
        CUDA_CHECK(cudaMemset(p[i], 0, sz[i]));
    }
    s.pool = (char *) p[0]; s.part = (char *) p[1]; s.sync = (unsigned *) p[2]; s.amax = (float *) p[3]; s.inv = (float *) p[4];
    s.rope = (float4 *) p[5]; s.raw = (gl::bf16 *) p[6]; s.step = (wz_step *) p[7]; s.tail = (char *) p[8];
    CUDA_CHECK(cudaFuncSetAttribute(gl::k_winzero<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, gl::WZ_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(gl::k_winzero<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, gl::WZ_SMEM));
    s.ok = true;
    GGML_LOG_INFO("%s: window attention in one launch (QEngine's k_winzero), %d blocks, %.0f MiB of INT8 key tiles\n", __func__, s.sms,
            (pool_bytes + part_bytes + tail_bytes)/1048576.0);
    return s;
}

// (cos, sin) of a token's position at the frequencies 2 i and 2 i + 1 (QEngine's k_rope; pos I32)
__global__ void k_wz_rope(const int32_t * __restrict__ pos, const float * __restrict__ inv, float4 * __restrict__ rope, const int T) {
    const int i = threadIdx.x;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        float a, b, c, d;
        const float p = (float) pos[t];
        sincosf(p*inv[2*i], &a, &b);
        sincosf(p*inv[2*i + 1], &c, &d);
        rope[(size_t) t*32 + i] = make_float4(b, a, d, c);
    }
}

// the four products' fp32 rows as the bf16 raw rows k_winzero reads: [token][q 4096 | k 256 | v 256 | gate 4096]
__global__ void k_wz_raw(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v, const float * __restrict__ g,
        gl::bf16 * __restrict__ raw, const int nq, const int nk, const int sq, const int sk, const int sv, const int sg) {   // s*: floats from a token to the next
    const int t = blockIdx.y, per = 2*nq + 2*nk;
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < per/2; i += gridDim.x*blockDim.x) {
        const int c = 2*i;
        const float * s = c < nq ? q + (size_t) t*sq + c : c < nq + nk ? k + (size_t) t*sk + (c - nq) : c < nq + 2*nk ? v + (size_t) t*sv + (c - nq - nk)
                                                                                                              : g + (size_t) t*sg + (c - nq - 2*nk);
        // Q and K: llama.cpp turns the pairs (2 j, 2 j + 1) (LLAMA_ROPE_TYPE_NORM), k_winzero the pairs (j, 64 + j): dim 2 j of a
        // head goes to j, dim 2 j + 1 to 64 + j (the same permutation on both sides leaves the scores as they are)
        float x = s[0], y = s[1];
        if (c < nq + nk) {
            const int cl = c < nq ? c : c - nq, e = cl & 127;
            const float * h = s - e;
            x = e < 64 ? h[2*e] : h[2*(e - 64) + 1];
            y = e < 64 ? h[2*e + 2] : h[2*(e - 64) + 3];
        }
        *reinterpret_cast<__nv_bfloat162 *>(raw + (size_t) t*per + c) = __floats2bfloat162_rn(x, y);
    }
}

// The F16 rows cells[i] of llama.cpp's KV cache as the keys of positions pos0 + i in the layer's ring: a warp a row (position, K/V
// head, K or V), lane i the dims 2 i, 2 i + 1, 64 + 2 i, 65 + 2 i; the scale, the codes and their places as k_winzero's kv_calc and
// kv_put write them
__global__ void k_wz_import(const __half * __restrict__ k16, const __half * __restrict__ v16, const int32_t * __restrict__ cells, char * pool,
        const int layer, const int pos0, const int n, const int nk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap();
#else
    using namespace gl;
    const int lane = threadIdx.x & 31, d0 = 2*lane, G = d0 >> 5, hb = (d0 >> 4) & 1, pt = (d0 >> 2) & 3, e4 = d0 & 3;
    for (int it = blockIdx.x*(blockDim.x >> 5) + (threadIdx.x >> 5); it < n*2*nk; it += gridDim.x*(blockDim.x >> 5)) {
        const int e = it/(2*nk), h = it - e*2*nk, kv = h % nk;
        const bool isv = h >= nk;
        const int pos = pos0 + e, key = pos & (KT - 1);
        if (cells[e] < 0) {
            continue;   // (a position the cache no longer holds)
        }
        const __half2 * r = reinterpret_cast<const __half2 *>((isv ? v16 : k16) + (size_t) cells[e]*nk*HD + kv*HD + d0);
        const __half2 * rk = reinterpret_cast<const __half2 *>(k16 + (size_t) cells[e]*nk*HD + kv*HD + 2*d0);   // K: the pairs side by side
        const float2 x = __half22float2(isv ? r[0] : rk[0]), y = __half22float2(isv ? r[32] : rk[1]);
        const float f[4] = { x.x, isv ? x.y : y.x, isv ? y.x : x.y, y.y };
        const float am = shmax<32>(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        const float s = up5(fmaxf(am*(1.f/127.f), isv ? 0x1p-14f : 0.f)), inv = 1.f/s;
        const int c0 = a8(f[0], inv), c1 = a8(f[1], inv), c2 = a8(f[2], inv), c3 = a8(f[3], inv);
        char * o = pool + (size_t) (layer*nk + kv)*PAGE_B + (size_t) ((pos/KT) & (RING_TILES - 1))*T8_B;
        if (!isv) {
            char * w = o + key*HD + pt*16 + (G & 1)*8 + hb*4 + e4;
            *reinterpret_cast<uint16_t *>(w + (key & 1)*64)  = (uint16_t) bytes4(c0, c1, 0, 0);
            *reinterpret_cast<uint16_t *>(w + (~key & 1)*64) = (uint16_t) bytes4(c2, c3, 0, 0);
        } else {
            char * w = o + 8192 + (d0*4 + ((key >> 1) & 3))*16 + (key >> 4)*4 + ((key >> 3) & 1)*2 + (key & 1);
            w[0] = (char) c0, w[64] = (char) c1, w[4096] = (char) c2, w[4096 + 64] = (char) c3;
        }
        if (lane == 0) {
            if (isv) {
                reinterpret_cast<__half *>(o + T8_V)[rec_at(key)] = v_scale(s);
            } else {
                reinterpret_cast<float2 *>(o + T8_K)[key] = make_float2(s, -MAGIC*s);
            }
        }
    }
#endif
}

// tiles of the ring into private copies (back = false), or a copy back into the ring, in every window layer
// rope (null: not asked): its last T blocks make the step's RoPE rows instead (k_wz_rope: one launch less a step)
__global__ void k_wz_tails(const wz_jobs * __restrict__ q, char * pool, char * tail, const bool back, const int nk,
        const int32_t * __restrict__ pos, const float * __restrict__ inv, float4 * __restrict__ rope, const int T) {
    using namespace gl;
    const int per = WINDOW_LAYERS*nk, n = q->n, grid = rope ? (int) gridDim.x - T : (int) gridDim.x;
    if ((int) blockIdx.x >= grid) {
        const int t = blockIdx.x - grid, i = threadIdx.x;
        if (i < 32) {
            float a, b, c, d;
            const float p = (float) pos[t];
            sincosf(p*inv[2*i], &a, &b);
            sincosf(p*inv[2*i + 1], &c, &d);
            rope[(size_t) t*32 + i] = make_float4(b, a, d, c);
        }
        return;
    }
    for (int u = blockIdx.x; u < n*TAIL_TILES*per; u += grid) {
        const int * j = q->j[u/(TAIL_TILES*per)];
        const int i = u/per % TAIL_TILES, x = u % per, kv = x % nk, l = x/nk;
        if (i >= j[2]) {
            continue;
        }
        char * own  = pool + (size_t) (l*nk + kv)*PAGE_B + (size_t) ((j[1] + i) & (RING_TILES - 1))*T8_B;
        char * copy = tail + (size_t) ((j[0] - 1)*nk + kv)*TAIL_KV_B + (size_t) (l*TAIL_TILES + i)*T8_B;   // tail_at<false>
        const uint4 * from = reinterpret_cast<const uint4 *>(back ? copy : own);
        uint4 * to = reinterpret_cast<uint4 *>(back ? own : copy);
        for (int k = threadIdx.x; k < T8_B/16; k += blockDim.x) {
            to[k] = from[k];
        }
    }
}

void wz_import_layer(wz_state & s, int layer, const int32_t * imp, cudaStream_t stream) {
    const int rows = s.imp_n*2*WZ_NK;
    if (rows > 0) {
        k_wz_import<<<std::min((rows + 15)/16, 4*s.sms), 512, 0, stream>>>(s.kk[layer], s.kv[layer], imp + 2, s.pool, layer, s.imp_first, s.imp_n, WZ_NK);
    }
}

}   // namespace

void ggml_cuda_win_attn_import(int device, const int32_t * imp, const void * imp_dev) {
    wz_state & s = wz_init(device);
    if (!s.ok || imp[1] <= 0) {
        return;
    }
    s.imp_first = imp[0]; s.imp_n = imp[1]; (void) imp_dev;
    ggml_cuda_set_device(device);
    if (!s.dimp) {
        CUDA_CHECK(cudaMalloc(&s.dimp, (2 + gl::WINDOW)*sizeof(int32_t)));
    }
    GGML_ASSERT(imp[1] <= gl::WINDOW);
    CUDA_CHECK(cudaMemcpy(s.dimp, imp, (2 + imp[1])*sizeof(int32_t), cudaMemcpyHostToDevice));
    s.imp_dev = s.dimp;
    s.pending = 0;
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaDeviceSynchronize());   // (the passes that wrote those rows; once a request)
    cudaStream_t st = nullptr;             // the default stream
    for (int l = 0; l < gl::WINDOW_LAYERS; ++l) {
        if (s.kk[l] == nullptr) {
            s.pending |= 1ull << l;
        } else {
            wz_import_layer(s, l, s.imp_dev, st);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
}

bool ggml_cuda_win_attn_supported(int device, const ggml_tensor * op) {
    static const bool on = !getenv("GGML_CUDA_WIN_ATTN") || atoi(getenv("GGML_CUDA_WIN_ATTN")) != 0;
    if (!on || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    if (ggml_get_op_params_i32(op, 0) != 0) {
        return false;
    }
    const ggml_tensor * q = op->src[0], * k = op->src[1];
    const int64_t T = ggml_nelements(op->src[7]);
    const int layer = ggml_get_op_params_i32(op, 1);
    if (!(T >= 1 && (T <= WZ_T || (T <= 65536 && ggml_cuda_win_chunk_supported(device))) && ggml_nelements(q) == T*WZ_NQ*gl::HD && ggml_nelements(k) == T*WZ_NK*gl::HD &&
           layer >= 0 && layer < gl::WINDOW_LAYERS && wz_init(device).ok && wz_init(device).sms*gl::WZ_FOLDS >= WZ_T*WZ_NK*8)) {
        return false;
    }
    const ggml_backend_buffer_t kv = wz_kv_of(op);
    std::lock_guard<std::mutex> lock(g_wz_lock);
    wz_state & s = g_wz[device];
    if (kv == nullptr || !s.ok) {
        return false;
    }
    if (s.owner_kv == nullptr) {
        s.owner_kv = kv;
    }
    return s.owner_kv == kv;
}

void ggml_cuda_win_attn_release(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_wz_lock);
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
        wz_state & s = g_wz[device];
        // (an owner that has not run its op yet has nothing in the tiles: any context that goes frees them, and that owner's next
        // graph, or its op, takes new ones)
        if (!s.ok || (s.owner_ctx != ctx && s.owner_ctx != nullptr)) {
            continue;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (void * p : { (void *) s.pool, (void *) s.part, (void *) s.sync, (void *) s.amax, (void *) s.inv, (void *) s.rope, (void *) s.raw,
                          (void *) s.step, (void *) s.tail, (void *) s.dpos, (void *) s.dimp }) {
            if (p != nullptr) {
                CUDA_CHECK(cudaFree(p));
            }
        }
        for (int i = 0; i < wz_state::SLOTS; ++i) {
            if (s.h_plan[i] != nullptr) {
                CUDA_CHECK(cudaFreeHost(s.h_plan[i]));
                CUDA_CHECK(cudaFreeHost(s.h_pos[i]));
                CUDA_CHECK(cudaEventDestroy(s.h_done[i]));
            }
        }
        s = wz_state();   // (tried again, and allocated again, when a cache next asks)
    }
}

void ggml_cuda_win_attn_positions(int device, const int32_t * d, int count) {
    wz_state & s = wz_init(device);
    if (!s.ok) {
        return;
    }
    const int n = (count - 3)/2;
    const int32_t * pos = d, * par = d + n, * back = d + 2*n;
    GGML_ASSERT(n >= 1 && count == 2*n + 3);
    if (n > WZ_T) {   // a prompt's tokens, one after the other (llama_kv_cache::wz_ok)
        ggml_cuda_win_chunk_step(device, pos[0], n);
        s.pos0 = pos[0]; s.n = n; s.plan_ok = true;
        return;
    }

    static wz_step host;
    static uint32_t rings[WZ_PAGES];
    if (rings[WZ_PAGES - 1] == 0) {
        for (int i = 0; i < WZ_PAGES; ++i) {
            rings[i] = (uint32_t) i;
        }
    }
    // the branches (QEngine's Step::add_tree): a new one wherever a row does not follow the row before it; its ancestors go to its copy too
    gl::AttRun r{0, 0, pos[0], n};
    std::vector<int> at(n);
    std::vector<gl::AttBranch> br;
    const int tile = pos[0]/gl::KT;
    int copies = 0, ntw = 0;
    for (int i = 0; i < n; ++i) {
        const int q = par[i];
        GGML_ASSERT(i == 0 ? q == -1 : q >= 0 && q < i);
        at[i] = i ? at[q] + 1 : pos[0];
        GGML_ASSERT(at[i] == pos[i]);
        if (i == 0) {
            br.push_back({0, 0});
        } else if (q != i - 1) {
            ++copies;
            br.push_back({i, 0});
            for (int k = q; k >= 0; k = par[k]) {
                GGML_ASSERT(ntw < WZ_TWICE);
                host.twice[ntw++] = make_int2(k, gl::tail_word(copies, tile));
            }
        }
        br.back().n++;
    }
    GGML_ASSERT(copies <= WZ_COPIES);
    if (copies > 0) {
        r.at = at; r.br = br; r.ver = 1;
    }
    host.fork.n = 0;
    for (int c = 1; c <= copies && pos[0] % gl::KT != 0; ++c) {   // (a pass that starts a tile: nothing before it there)
        const int j = host.fork.n++;
        host.fork.j[j][0] = c; host.fork.j[j][1] = tile; host.fork.j[j][2] = 1;
    }
    host.back.n = back[0] > 0 ? 1 : 0;
    GGML_ASSERT(back[0] <= WZ_COPIES && back[2] <= gl::TAIL_TILES);
    host.back.j[0][0] = back[0]; host.back.j[0][1] = back[1]; host.back.j[0][2] = back[2];

    if (!gl::wz_plan(r, copies > 0 ? par : nullptr, ntw, rings, WZ_NK, 0, WZ_NK, WZ_NQ/WZ_NK, s.sms, 0, gl::WZ_GA, host.plan)) {
        GGML_ABORT("GGML_OP_WIN_ATTN: no plan for %d tokens from position %d", n, pos[0]);   // (a replayed graph would run the plan before)
    }
    ggml_cuda_set_device(device);
    if (!s.dpos) {
        CUDA_CHECK(cudaMalloc(&s.dpos, WZ_T*sizeof(int32_t)));
        for (int i = 0; i < wz_state::SLOTS; ++i) {
            CUDA_CHECK(cudaMallocHost(&s.h_plan[i], sizeof(host)));
            CUDA_CHECK(cudaMallocHost(&s.h_pos[i], WZ_T*sizeof(int32_t)));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.h_done[i], cudaEventDisableTiming));
        }
    }
    s.slot = (s.slot + 1) & (wz_state::SLOTS - 1);
    CUDA_CHECK(cudaEventSynchronize(s.h_done[s.slot]));   // (its last copies ran; an event never recorded returns at once)
    memcpy(s.h_plan[s.slot], &host, sizeof(host));
    memcpy(s.h_pos[s.slot], pos, n*sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(s.step, s.h_plan[s.slot], sizeof(host), cudaMemcpyHostToDevice, s.stream));   // (s.stream null, the first step: the default stream)
    CUDA_CHECK(cudaMemcpyAsync(s.dpos, s.h_pos[s.slot], n*sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaEventRecord(s.h_done[s.slot], s.stream));
    if (!s.stream) {
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    s.pos0 = pos[0]; s.n = n; s.plan_ok = true;
}

void * ggml_cuda_win_attn_raw(int device, const ggml_tensor * op) {
    static const bool on = !getenv("GGML_CUDA_ATTN_RAW") || atoi(getenv("GGML_CUDA_ATTN_RAW")) != 0;
    wz_state & s = wz_init(device);
    if (!on || !s.ok || ggml_nelements(op->src[7]) > WZ_T) {
        return nullptr;
    }
    s.raw_op = op;
    return s.raw;
}

void ggml_cuda_op_win_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    wz_state & s = wz_init(ctx.device);
    GGML_ASSERT(s.ok);
    {
        std::lock_guard<std::mutex> lock(g_wz_lock);
        const ggml_backend_buffer_t kv = wz_kv_of(dst);
        if (s.owner_kv == nullptr) {
            s.owner_kv = kv;   // (its claim went with another context: nothing was kept, see ggml_cuda_win_attn_release)
        }
        GGML_ASSERT(s.owner_kv == kv && "GGML_OP_WIN_ATTN: the key tiles serve another KV cache");
        s.owner_ctx = &ctx;
    }
    cudaStream_t stream = ctx.stream();
    s.stream = stream;
    const int layer = ggml_get_op_params_i32(dst, 1);

    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * g = dst->src[3], * pos = dst->src[4];
    const ggml_tensor * kk = dst->src[5], * kv = dst->src[6], * cells = dst->src[7];
    const int T = (int) ggml_nelements(cells);
    const float freq_base = ggml_get_op_params_f32(dst, 3);
    GGML_ASSERT(s.plan_ok && s.n == T && "GGML_OP_WIN_ATTN: no plan for this step (positions not consecutive, or not set through the backend)");
    GGML_ASSERT(ggml_is_contiguous(dst));
    const auto step = [](const ggml_tensor * t, int per) { return (int) ((t->ne[0] == per ? t->nb[1] : t->nb[2])/sizeof(float)); };   // [per, T] or [128, heads, T]
    s.kk[layer] = (const __half *) kk->data; s.kv[layer] = (const __half *) kv->data;
    if (s.pending >> layer & 1) {   // the rows asked for before this layer's cache was known (the first pass: run kernel by kernel)
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
        GGML_ASSERT(cap == cudaStreamCaptureStatusNone && "GGML_OP_WIN_ATTN: an import inside a captured graph");
        wz_import_layer(s, layer, s.imp_dev, stream);
        s.pending &= ~(1ull << layer);
    }

    if (s.freq_base != freq_base) {   // (the first step runs kernel by kernel: never inside a capture)
        float iv[64];
        for (int i = 0; i < 64; ++i) {
            iv[i] = 1.0f/powf(freq_base, 2.0f*i/gl::HD);
        }
        CUDA_CHECK(cudaMemcpyAsync(s.inv, iv, sizeof(iv), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        s.freq_base = freq_base;
    }
    if (T > WZ_T) {
        ctx.wz_rows_only = false;
        ggml_cuda_op_win_chunk(ctx, dst, s.pool, s.inv);
        return;
    }
    // One switch a piece (0: the kernel of its own, as before): GGML_CUDA_WIN_ATTN_Q8 k_winzero writes the INT8 rows of the product that reads its output (no vt_quant_row), GGML_CUDA_WIN_ATTN_PREP the
    // RoPE rows come with the copies of the branches.
    static const auto env_on = [](const char * name) { const char * e = getenv(name); return !e || atoi(e) != 0; };
    static const bool q8_on = env_on("GGML_CUDA_WIN_ATTN_Q8"), prep_on = env_on("GGML_CUDA_WIN_ATTN_PREP");
    const bool rows_only = ctx.wz_rows_only;
    ctx.wz_rows_only = false;
    if (layer == 0) {
        if (prep_on) {
            k_wz_tails<<<gl::TAIL_TILES*WZ_PAGES + T, 256, 0, stream>>>(&s.step->back, s.pool, s.tail, true, WZ_NK, s.dpos, s.inv, s.rope, T);
        } else {
            k_wz_tails<<<gl::TAIL_TILES*WZ_PAGES, 256, 0, stream>>>(&s.step->back, s.pool, s.tail, true, WZ_NK, nullptr, nullptr, nullptr, 0);
        }
        if (T > 2) {   // (a branch beside the first chain: three rows at least; behind the copy back, which may write the tiles it takes)
            k_wz_tails<<<std::min(8*s.sms, WZ_COPIES*WZ_PAGES), 256, 0, stream>>>(&s.step->fork, s.pool, s.tail, false, WZ_NK, nullptr, nullptr, nullptr, 0);
        }
        if (!prep_on) {
            k_wz_rope<<<T, 32, 0, stream>>>(s.dpos, s.inv, s.rope, T);
        }
    }
    const int sq = step(q, WZ_NQ*gl::HD), sk = step(k, WZ_NK*gl::HD), sv = step(v, WZ_NK*gl::HD), sg = step(g, WZ_NQ*gl::HD);
    const bool given = s.raw_op == dst;   // the products wrote the raw rows
    s.raw_op = nullptr;
    if (!given) {
        k_wz_raw<<<dim3(9, T), 512, 0, stream>>>((const float *) q->data, (const float *) k->data, (const float *) v->data, (const float *) g->data,
                s.raw, WZ_NQ*gl::HD, WZ_NK*gl::HD, sq, sk, sv, sg);
    }
    // the INT8 rows of the product on tiles that alone reads the output, by the kernel's own last stage (QEngine's: the row's largest value behind a barrier of the grid)
    int8_t * o8 = nullptr; float * o8s = nullptr; int o8ldt = 0;
    const bool img = q8_on && rows_only && ggml_cuda_q4g_tiles_act(ctx, WZ_NQ*gl::HD, T, &o8, &o8s, &o8ldt);

    gl::AttP a = {};
    a.x = s.raw; a.ldx = WZ_RAW; a.at = WZ_AT;
    a.d = gl::AttDims{WZ_NQ, WZ_NK, WZ_NQ/WZ_NK}; a.kv0 = 0; a.nkv = WZ_NK;
    a.rope = s.rope; a.layer = layer; a.pool = s.pool; a.part = s.part; a.sync = s.sync;
    a.ldy = WZ_NQ*gl::HD; a.amax = s.amax; a.lds = WZ_T;
    a.qscale = ggml_get_op_params_f32(dst, 2)*gl::A_LOG; a.gate = true;
    a.zero = &s.step->plan; a.twice = s.step->twice; a.tail = s.tail;
    a.k16 = (__half *) kk->data; a.v16 = (__half *) kv->data; a.cells = (const int64_t *) cells->data; a.ld16 = WZ_NK*gl::HD;
    a.y32 = img ? nullptr : (float *) dst->data;
    if (img) {
        a.yq = o8; a.ys = o8s; a.lds = o8ldt;
    }
    if (img) {
        gl::k_winzero<true, false><<<s.sms, gl::WZ_TH, gl::WZ_SMEM, stream>>>(a, a.zero, nullptr);
    } else {
        gl::k_winzero<false, false><<<s.sms, gl::WZ_TH, gl::WZ_SMEM, stream>>>(a, a.zero, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
    if (img) {
        ctx.q4g_act = dst;   // ggml_cuda_q4g_tiles_mul takes them for this tensor
        ctx.q4g_glu_done = true;
    }
}

#endif   // GGML_USE_HIP
