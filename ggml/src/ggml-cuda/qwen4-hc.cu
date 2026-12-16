// Fused hyper-connection boundary for small batches (qwen4exp decoding).
//
// Between two blocks the graph runs, per token, 15 nodes on a [n_embd, hc] residual:
//   combine: SCALE, SIGMOID, SCALE, DSV4_HC_POST       residual += block * (2*sigmoid(inject/hc))
//   norm:    RMS_NORM, MUL                             xn = rms_norm(stream) * gamma
//   mix:     MUL_MAT inject, MUL_MAT down, SCALE, SILU  inject = W_i xn, lo = silu(W_d xn / hc)
//            MUL_MAT up, DSV4_HC_PRE                   mixed = mean_c xn_c * sigmoid(W_u lo)_c
// For one token these tensors are a few KiB: every node is a kernel launch and a pass over
// data that fits in cache, while only the three low-rank weights are real memory traffic.
// Three kernels do the same work:
//   K1 combine + grouped norm   (reads the residual once, writes the new residual and xn)
//   K2 W_i and W_d over xn      (one pass; xn in f16, written by K1 when the two follow each other)
//   K3 W_u with the gated stream mean as its epilogue (the four rows of an embedding
//      channel, e + c*n_embd, are computed by the same warp)
// The weights are Q8_0 (our quantization) or BF16 (as some quantizations publish them, e.g. ISTA's): a "block" is 32
// weights of a row either way; BF16 weights are exact in f32 and are multiplied there.

#include "qwen4-hc.cuh"
#include "tp-add-peer.cuh"
#include "common.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <atomic>
#include <cmath>
#include <mutex>
#include <unordered_map>

static constexpr int QWEN4_HC_MAX_TOKENS = 8;

// GGML_CUDA_QWEN4_HC_DP4A: 0 = original F16/F32 path, 1 = DP4A K2 + K3 (default), 2 = DP4A K2 only
static int qwen4_hc_dp4a_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_QWEN4_HC_DP4A");
        return e ? atoi(e) : 1;
    }();
    return m;
}


// ---------------------------------------------------------------- F2.2: In-place coalesced HC Q8_0 repack

// Bitmask: 0 = off, 1 = K2 only, 2 = K3 only, 3 = K2 + K3 (default on HIP)
static int qwen4_hc_repack_mask() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_QWEN4_HC_REPACK");
        if (e) {
            int v = atoi(e);
            return v == 1 ? 1 : (v == 2 ? 2 : (v != 0 ? 3 : 0));
        }
#if defined(GGML_USE_HIP)
        return 3;
#else
        return 0;
#endif
    }();
    return m;
}
static bool qwen4_hc_repack_enabled() { return qwen4_hc_repack_mask() != 0; }

struct qwen4_hc_repack_dev_table {
    std::mutex mu;
    std::unordered_map<const void *, ggml_cuda_hc_repack_info> map;
    std::atomic<int> count{0};
    std::atomic<int> logged_k2{0};
    std::atomic<int> logged_k3{0};
};

static qwen4_hc_repack_dev_table g_qwen4_hc_repack[GGML_CUDA_MAX_DEVICES];

bool ggml_cuda_hc_repack_lookup(int device, const void * ptr, ggml_cuda_hc_repack_info * out) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !ptr) {
        return false;
    }
    auto & tbl = g_qwen4_hc_repack[device];
    if (tbl.count.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(tbl.mu);
    auto it = tbl.map.find(ptr);
    if (it == tbl.map.end()) {
        return false;
    }
    if (out) {
        *out = it->second;
    }
    return true;
}

void ggml_cuda_qwen4_hc_repack_release(int device, const void * base, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !base || size == 0) {
        return;
    }
    auto & tbl = g_qwen4_hc_repack[device];
    if (tbl.count.load(std::memory_order_acquire) == 0) {
        return;
    }
    const uintptr_t b0 = (uintptr_t) base;
    const uintptr_t b1 = b0 + size;
    std::lock_guard<std::mutex> lk(tbl.mu);
    for (auto it = tbl.map.begin(); it != tbl.map.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= b0 && p < b1) {
            it = tbl.map.erase(it);
        } else {
            ++it;
        }
    }
    tbl.count.store((int) tbl.map.size(), std::memory_order_release);
}

static __global__ void k_hc_repack_k2(const block_q8_0 * __restrict__ src, char * __restrict__ dst, int nrows, int nb) {
    const size_t total = (size_t) nrows * nb;
    int8_t * dst_qs = (int8_t *) dst;
    half   * dst_ds = (half *) (dst + total * QK8_0);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const block_q8_0 b = src[idx];
        dst_ds[idx] = b.d;
        int8_t * out = dst_qs + idx * QK8_0;
#pragma unroll
        for (int k = 0; k < QK8_0; ++k) {
            out[k] = b.qs[k];
        }
    }
}

static __global__ void k_hc_repack_k3(const block_q8_0 * __restrict__ src, char * __restrict__ dst,
        int n_embd, int hc, int nb) {
    const int n_eb = n_embd / 32;
    const size_t total_lanes = (size_t) n_eb * hc * nb * 32;
    int4 * dst_qs = (int4 *) dst;
    half * dst_ds = (half *) (dst + (size_t) n_embd * hc * nb * QK8_0);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total_lanes; idx += (size_t) gridDim.x * blockDim.x) {
        const int lane    = (int) (idx & 31);
        const size_t blk  = idx >> 5;
        const int ib      = (int) (blk % nb);
        const size_t ec   = blk / nb;
        const int c       = (int) (ec % hc);
        const int e_blk   = (int) (ec / hc);
        const int e       = e_blk * 32 + lane;
        const int row     = c * n_embd + e;
        const block_q8_0 b = src[(size_t) row * nb + ib];
        int4 w0, w1;
        memcpy(&w0, b.qs,      16);
        memcpy(&w1, b.qs + 16, 16);
        dst_qs[blk * 64 + 0  + lane] = w0;
        dst_qs[blk * 64 + 32 + lane] = w1;
        dst_ds[blk * 32 + lane]      = b.d;
    }
}

static __device__ __forceinline__ void hc_unpack_q8_half16(const int4 w, const float d, uint4 * out4) {
    const auto pack2 = [](const int word, const float sc) -> uint2 {
        const half2 h0 = __floats2half2_rn(sc * (float) (int8_t) (word      ), sc * (float) (int8_t) (word >>  8));
        const half2 h1 = __floats2half2_rn(sc * (float) (int8_t) (word >> 16), sc * (float) (int8_t) (word >> 24));
        uint2 u;
        memcpy(&u.x, &h0, 4);
        memcpy(&u.y, &h1, 4);
        return u;
    };
    const uint2 a = pack2(w.x, d);
    const uint2 b = pack2(w.y, d);
    const uint2 c = pack2(w.z, d);
    const uint2 e = pack2(w.w, d);
    out4[0] = make_uint4(a.x, a.y, b.x, b.y);
    out4[1] = make_uint4(c.x, c.y, e.x, e.y);
}

static __device__ __forceinline__ void hc_unpack_q8_half16_wn(const int4 w, const float d,
        const float * __restrict__ wn, const float gain, uint4 * out4) {
    auto pack2 = [&](int word, const float * wnp) -> uint2 {
        const half2 h0 = __floats2half2_rn(
            d * (float) (int8_t) (word      ) * (wnp[0] * gain),
            d * (float) (int8_t) (word >>  8) * (wnp[1] * gain));
        const half2 h1 = __floats2half2_rn(
            d * (float) (int8_t) (word >> 16) * (wnp[2] * gain),
            d * (float) (int8_t) (word >> 24) * (wnp[3] * gain));
        uint2 u;
        memcpy(&u.x, &h0, 4);
        memcpy(&u.y, &h1, 4);
        return u;
    };
    const uint2 a = pack2(w.x, wn +  0);
    const uint2 b = pack2(w.y, wn +  4);
    const uint2 c = pack2(w.z, wn +  8);
    const uint2 e = pack2(w.w, wn + 12);
    out4[0] = make_uint4(a.x, a.y, b.x, b.y);
    out4[1] = make_uint4(c.x, c.y, e.x, e.y);
}

template <bool WN>
static __global__ void k_hc_dequant_k2_f16(const char * __restrict__ src, int nrows_total, int nb,
        int64_t r0, int64_t n_rows, half * __restrict__ out, const float * __restrict__ wn, float wn_gain) {
    const int4 * qs = (const int4 *) src;
    const half * ds = (const half *) (src + (size_t) nrows_total * nb * QK8_0);
    const int64_t total = n_rows * nb;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t lrow = i / nb;
        const int     ib   = (int) (i - lrow * nb);
        const size_t  gidx = (size_t) (r0 + lrow) * nb + ib;
        const float   d    = __half2float(ds[gidx]);
        const int4    w0   = qs[gidx * 2 + 0];
        const int4    w1   = qs[gidx * 2 + 1];
        uint4 * o = (uint4 *) (out + i * QK8_0);
        if constexpr (WN) {
            hc_unpack_q8_half16_wn(w0, d, wn + ib * QK8_0 +  0, wn_gain, o + 0);
            hc_unpack_q8_half16_wn(w1, d, wn + ib * QK8_0 + 16, wn_gain, o + 2);
        } else {
            hc_unpack_q8_half16(w0, d, o + 0);
            hc_unpack_q8_half16(w1, d, o + 2);
        }
    }
}

template <bool WN>
static __global__ void k_hc_dequant_k3_f16(const char * __restrict__ src, int n_embd, int hc, int nb,
        int64_t r0, int64_t n_rows, half * __restrict__ out, const float * __restrict__ wn, float wn_gain) {
    const int4 * qs = (const int4 *) src;
    const half * ds = (const half *) (src + (size_t) n_embd * hc * nb * QK8_0);
    const int64_t total = n_rows * nb;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t lrow  = i / nb;
        const int     ib    = (int) (i - lrow * nb);
        const int64_t row   = r0 + lrow;
        const int     c     = (int) (row / n_embd);
        const int     e     = (int) (row - (int64_t) c * n_embd);
        const int     e_blk = e >> 5;
        const int     lane  = e & 31;
        const size_t  blk   = ((size_t) e_blk * hc + c) * nb + ib;
        const float   d     = __half2float(ds[blk * 32 + lane]);
        const int4    w0    = qs[blk * 64 + 0  + lane];
        const int4    w1    = qs[blk * 64 + 32 + lane];
        uint4 * o = (uint4 *) (out + i * QK8_0);
        if constexpr (WN) {
            hc_unpack_q8_half16_wn(w0, d, wn + ib * QK8_0 +  0, wn_gain, o + 0);
            hc_unpack_q8_half16_wn(w1, d, wn + ib * QK8_0 + 16, wn_gain, o + 2);
        } else {
            hc_unpack_q8_half16(w0, d, o + 0);
            hc_unpack_q8_half16(w1, d, o + 2);
        }
    }
}

void ggml_cuda_hc_dequant_rows_f16(const void * data, const ggml_cuda_hc_repack_info & ri,
        int64_t r0, int64_t n_rows, void * out_f16, cudaStream_t stream,
        const float * wn, float wn_gain) {
    const int nb = ri.ne0 / QK8_0;
    const int64_t total = n_rows * nb;
    const unsigned grid = (unsigned) std::min<int64_t>((total + 255) / 256, 8192);
    if (ri.kind == GGML_CUDA_HC_REPACK_K2) {
        if (wn) {
            k_hc_dequant_k2_f16<true><<<grid, 256, 0, stream>>>((const char *) data, ri.ne1, nb, r0, n_rows, (half *) out_f16, wn, wn_gain);
        } else {
            k_hc_dequant_k2_f16<false><<<grid, 256, 0, stream>>>((const char *) data, ri.ne1, nb, r0, n_rows, (half *) out_f16, nullptr, 1.0f);
        }
    } else if (ri.kind == GGML_CUDA_HC_REPACK_K3) {
        if (wn) {
            k_hc_dequant_k3_f16<true><<<grid, 256, 0, stream>>>((const char *) data, ri.n_embd, ri.hc, nb, r0, n_rows, (half *) out_f16, wn, wn_gain);
        } else {
            k_hc_dequant_k3_f16<false><<<grid, 256, 0, stream>>>((const char *) data, ri.n_embd, ri.hc, nb, r0, n_rows, (half *) out_f16, nullptr, 1.0f);
        }
    } else {
        GGML_ABORT("invalid hc repack kind");
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool qwen4_hc_tensor_repackable(const ggml_tensor * w) {
    return w && w->type == GGML_TYPE_Q8_0 && w->data && !w->view_src &&
        ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1 &&
        ((uintptr_t) w->data & 15) == 0 &&
        w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static bool qwen4_hc_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
        return false;
    }
    return st != cudaStreamCaptureStatusNone;
}

static bool qwen4_hc_ensure_repack_k2(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if ((qwen4_hc_repack_mask() & 1) == 0 || !qwen4_hc_tensor_repackable(w)) {
        return false;
    }
    const int ne0 = (int) w->ne[0];
    const int ne1 = (int) w->ne[1];
    if (ne0 % (16 * QK8_0) != 0 || ne1 <= 0) {
        return false;
    }
    ggml_cuda_hc_repack_info cur;
    if (ggml_cuda_hc_repack_lookup(ctx.device, w->data, &cur)) {
        return cur.kind == GGML_CUDA_HC_REPACK_K2 && cur.ne0 == ne0 && cur.ne1 == ne1;
    }
    cudaStream_t stream = ctx.stream();
    if (qwen4_hc_stream_capturing(stream)) {
        return false;
    }
    const int nb = ne0 / QK8_0;
    const size_t nbytes = (size_t) ne1 * nb * sizeof(block_q8_0);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool(), nbytes);
    const size_t total = (size_t) ne1 * nb;
    const unsigned grid = (unsigned) std::min<size_t>((total + 255) / 256, 4096);
    k_hc_repack_k2<<<grid, 256, 0, stream>>>((const block_q8_0 *) w->data, tmp.get(), ne1, nb);
    CUDA_CHECK(cudaMemcpyAsync(w->data, tmp.get(), nbytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaGetLastError());

    auto & tbl = g_qwen4_hc_repack[ctx.device];
    {
        std::lock_guard<std::mutex> lk(tbl.mu);
        tbl.map[w->data] = { GGML_CUDA_HC_REPACK_K2, ne0, ne1, 0, 0 };
        tbl.count.store((int) tbl.map.size(), std::memory_order_release);
    }
    if (tbl.logged_k2.exchange(1, std::memory_order_relaxed) == 0) {
        fprintf(stderr, "[qwen4-hc] dev %d: enabled in-place K2 coalesced Q8_0 repack (%dx%d)\n", ctx.device, ne0, ne1);
    }
    return true;
}

static bool qwen4_hc_ensure_repack_k3(ggml_backend_cuda_context & ctx, const ggml_tensor * w, int n_embd, int hc) {
    if ((qwen4_hc_repack_mask() & 2) == 0 || !qwen4_hc_tensor_repackable(w)) {
        return false;
    }
    const int ne0 = (int) w->ne[0];
    const int ne1 = (int) w->ne[1];
    if ((ne0 != 10 * QK8_0 && ne0 != 8 * QK8_0) || hc != 4 || n_embd <= 0 || n_embd % 32 != 0 || ne1 != n_embd * hc) {
        return false;
    }
    ggml_cuda_hc_repack_info cur;
    if (ggml_cuda_hc_repack_lookup(ctx.device, w->data, &cur)) {
        return cur.kind == GGML_CUDA_HC_REPACK_K3 && cur.ne0 == ne0 && cur.ne1 == ne1 &&
            cur.n_embd == n_embd && cur.hc == hc;
    }
    cudaStream_t stream = ctx.stream();
    if (qwen4_hc_stream_capturing(stream)) {
        return false;
    }
    const int nb = ne0 / QK8_0;
    const size_t nbytes = (size_t) ne1 * nb * sizeof(block_q8_0);
    ggml_cuda_pool_alloc<char> tmp(ctx.pool(), nbytes);
    const size_t total_lanes = (size_t) (n_embd / 32) * hc * nb * 32;
    const unsigned grid = (unsigned) std::min<size_t>((total_lanes + 255) / 256, 4096);
    k_hc_repack_k3<<<grid, 256, 0, stream>>>((const block_q8_0 *) w->data, tmp.get(), n_embd, hc, nb);
    CUDA_CHECK(cudaMemcpyAsync(w->data, tmp.get(), nbytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaGetLastError());

    auto & tbl = g_qwen4_hc_repack[ctx.device];
    {
        std::lock_guard<std::mutex> lk(tbl.mu);
        tbl.map[w->data] = { GGML_CUDA_HC_REPACK_K3, ne0, ne1, n_embd, hc };
        tbl.count.store((int) tbl.map.size(), std::memory_order_release);
    }
    if (tbl.logged_k3.exchange(1, std::memory_order_relaxed) == 0) {
        fprintf(stderr, "[qwen4-hc] dev %d: enabled in-place K3 coalesced Q8_0 repack (%dx%d, n_embd=%d, hc=%d)\n",
                ctx.device, ne0, ne1, n_embd, hc);
    }
    return true;
}

static bool qwen4_hc_weight_type(ggml_type t) {
    return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_BF16;
}

// bytes of a row of n weights
template <ggml_type WT>
static __host__ __device__ __forceinline__ size_t qwen4_hc_row_bytes(int n) {
    return WT == GGML_TYPE_Q8_0 ? (size_t) (n / QK8_0) * sizeof(block_q8_0) : (size_t) n * sizeof(uint16_t);
}

// a BF16 pair (one 32-bit word, element order) as f32
static __device__ __forceinline__ float qwen4_hc_bf16_lo(const int w) { return __uint_as_float((unsigned) w << 16); }
static __device__ __forceinline__ float qwen4_hc_bf16_hi(const int w) { return __uint_as_float((unsigned) w & 0xffff0000u); }

static bool qwen4_hc_is_unary(const ggml_tensor * t, ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

static bool qwen4_hc_f32_cont(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

// Collects the nodes of an expected op sequence starting at node i, allowing view-like nodes
// (no computation) in between. Fills idx[] with the positions of the expected ops, all[] and ops[]
// with every node of the span; views are reported separately so they can be declared as outputs.
struct qwen4_hc_span {
    int idx[8];
    int n_idx = 0;
    int all[24];
    ggml_op ops[24];
    int n_all = 0;
    int views[16];
    int n_views = 0;
};

static bool qwen4_hc_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW;
}

static bool qwen4_hc_collect(const ggml_cgraph * cgraph, int i, const ggml_op * expected, int n_expected,
        qwen4_hc_span & span) {
    int j = i;
    for (int k = 0; k < n_expected; ++k) {
        while (k > 0 && j < cgraph->n_nodes && qwen4_hc_is_view(cgraph->nodes[j]) && expected[k] != cgraph->nodes[j]->op) {
            if (span.n_all >= 24 || span.n_views >= 16) {
                return false;
            }
            span.views[span.n_views++] = j;
            span.ops[span.n_all] = cgraph->nodes[j]->op;
            span.all[span.n_all++] = j;
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != expected[k] || span.n_all >= 24) {
            return false;
        }
        span.idx[span.n_idx++] = j;
        span.ops[span.n_all] = cgraph->nodes[j]->op;
        span.all[span.n_all++] = j;
        ++j;
    }
    return true;
}

// the span is fusable if nothing outside uses an elided node; outputs are the given expected-op
// positions plus every view (views write nothing but may be read later)
static bool qwen4_hc_span_fusable(const ggml_cgraph * cgraph, const qwen4_hc_span & span,
        const int * out_k, int n_out_k) {
    int outputs[24];
    int n = 0;
    for (int k = 0; k < n_out_k; ++k) {
        outputs[n++] = span.idx[out_k[k]];
    }
    for (int k = 0; k < span.n_views; ++k) {
        outputs[n++] = span.views[k];
    }
    return ggml_can_fuse_subgraph_ext(cgraph, span.all, span.n_all, span.ops, outputs, n);
}

static bool qwen4_hc_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * al = (const char *) a->data, * ah = al + ggml_nbytes(a);
    const char * bl = (const char *) b->data, * bh = bl + ggml_nbytes(b);
    return al < bh && bl < ah;
}

static const ggml_tensor * qwen4_hc_view_base(const ggml_tensor * t) {
    while (t && qwen4_hc_is_view(t)) {
        t = t->src[0];
    }
    return t;
}

// ---------------------------------------------------------------- K1

// One workgroup per (stream, token): the norm is over the embedding of one stream. Every input of
// the stream (residual, block output, inject) is read before the barrier of the norm reduction and
// every output is written after it, so an output may alias the residual exactly (ggml-alloc gives
// the new residual, or xn, the old residual's memory); any other overlap refuses the fusion, since
// the block output and the inject are shared by the streams of a token.
static constexpr int QWEN4_HC_K1_THREADS = 1024;
static constexpr int QWEN4_HC_K1_PER_THREAD = 4; // n_embd <= 4096, 4 contiguous values per thread

// The block output is either read (block) or computed here (red.experts): the weighted reduction of the routed
// experts plus the gated shared expert, the arithmetic of moe_weighted_reduction_f32 in the same order (same bits),
// redone by each stream of a token.
struct qwen4_hc_reduction {
    const float * experts = nullptr;       // rows (token, expert) x n_embd
    const float * expert_scale = nullptr;  // per row, or nullptr
    const float * weights = nullptr;       // per row, or nullptr: 1 (ggml_mul_mat_id_sum's down: one row, already weighted)
    const float * sh = nullptr;            // shared expert, token x n_embd, or nullptr
    const float * sh_logit = nullptr;      // its gate's logit, per token
    int n_used = 0;
};

static constexpr int QWEN4_HC_RED_MAX_EXPERTS = 16;

// 4 contiguous values per thread, read and written 16 bytes at a time (n_embd % 4 == 0, 16-byte aligned rows): with
// the reduction computed here, one workgroup per (stream, token) reads ~11 rows of the embedding, and scalar loads
// made the fused kernel 6.6 us against 3.3 + 2.4 for K1 and the reduction (issue-bound on one CU).
static __device__ __forceinline__ float4 qwen4_hc_ld4(const float * p) { return *(const float4 *) p; }

// every load issued before the sum, then the arithmetic of moe_weighted_reduction_f32 in its order (same bits)
static __device__ __forceinline__ float4 qwen4_hc_block_value(const qwen4_hc_reduction & red, int t, int e, int n_embd) {
    const uint64_t first_row = (uint64_t) t * red.n_used;
    float4 v[QWEN4_HC_RED_MAX_EXPERTS];
#pragma unroll
    for (int expert = 0; expert < QWEN4_HC_RED_MAX_EXPERTS; ++expert) {
        v[expert] = expert < red.n_used ? qwen4_hc_ld4(red.experts + (first_row + expert) * n_embd + e) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const float4 sh = red.sh != nullptr ? qwen4_hc_ld4(red.sh + (size_t) t * n_embd + e) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float s0 = red.expert_scale != nullptr ? red.expert_scale[first_row] : 1.0f;
    const float w0 = red.weights != nullptr ? red.weights[first_row] : 1.0f;
    float4 sum = make_float4((v[0].x * s0) * w0, (v[0].y * s0) * w0, (v[0].z * s0) * w0, (v[0].w * s0) * w0);
#pragma unroll
    for (int expert = 1; expert < QWEN4_HC_RED_MAX_EXPERTS; ++expert) {
        if (expert < red.n_used) {
            const uint64_t row = first_row + expert;
            const float sc = red.expert_scale != nullptr ? red.expert_scale[row] : 1.0f;
            const float w = red.weights != nullptr ? red.weights[row] : 1.0f;
            sum.x += (v[expert].x * sc) * w;
            sum.y += (v[expert].y * sc) * w;
            sum.z += (v[expert].z * sc) * w;
            sum.w += (v[expert].w * sc) * w;
        }
    }
    if (red.sh != nullptr) {
        const float g = 1.0f + expf(-red.sh_logit[t]);
        sum.x += sh.x / g;
        sum.y += sh.y / g;
        sum.z += sh.z / g;
        sum.w += sh.w / g;
    }
    return sum;
}

struct qwen4_hc_k1_args {
    const float * residual;
    const float * block;
    qwen4_hc_reduction red;
    const float * inject;
    const float * gamma;
    float * res_out;
    float * xn;
    half * xh;
    block_q8_1 * xq8;
    int n_embd, hc;
    float s1, b1, s2, b2, eps;
};

// the workgroup of stream c, token t (QWEN4_HC_K1_THREADS threads)
static __device__ __forceinline__ void qwen4_hc_combine_norm_body(const qwen4_hc_k1_args & a, const int c, const int t) {
    const float * residual = a.residual;
    const float * block = a.block;
    const qwen4_hc_reduction & red = a.red;
    const float * inject = a.inject;
    const float * gamma = a.gamma;
    float * res_out = a.res_out;
    float * xn = a.xn;
    half * xh = a.xh;
    const int n_embd = a.n_embd, hc = a.hc;
    const float s1 = a.s1, b1 = a.b1, s2 = a.s2, b2 = a.b2, eps = a.eps;

    const float v = inject[c + t*hc] * s1 + b1;
    const float w = (1.0f / (1.0f + expf(-v))) * s2 + b2;

    const size_t row = ((size_t) t*hc + c)*n_embd;
    const int e = 4*threadIdx.x;
    const bool active = e < n_embd;

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const float4 bv = block ? qwen4_hc_ld4(block + (size_t) t*n_embd + e) : qwen4_hc_block_value(red, t, e, n_embd);
        const float4 ri = qwen4_hc_ld4(residual + row + e);
        r = make_float4(ri.x + bv.x * w, ri.y + bv.y * w, ri.z + bv.z * w, ri.w + bv.w * w);
    }
    float ss = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;

    __shared__ float partial[QWEN4_HC_K1_THREADS / 32];
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    ss = warp_reduce_sum(ss);
    if (lane == 0) {
        partial[warp] = ss;
    }
    __syncthreads(); // every input of the stream has been read
    float sum = lane < (int) (blockDim.x / WARP_SIZE) ? partial[lane] : 0.0f;
    sum = warp_reduce_sum(sum);
    const float scale = rsqrtf(sum / n_embd + eps);

    if (active) {
        const float4 g = qwen4_hc_ld4(gamma + (size_t) c*n_embd + e);
        const float4 xv = make_float4(r.x * scale * g.x, r.y * scale * g.y, r.z * scale * g.z, r.w * scale * g.w);
        *(float4 *) (res_out + row + e) = r;
        *(float4 *) (xn + row + e) = xv;
        if (xh) {
            // for K2, the same layout as xn
            half2 * h = (half2 *) (xh + row + e);
            h[0] = __floats2half2_rn(xv.x, xv.y);
            h[1] = __floats2half2_rn(xv.z, xv.w);
        }
        if (a.xq8) {
            const float amax4 = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            const float amax  = warp_reduce_max<8>(amax4);
            const float d     = amax / 127.0f;
            const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
            const int8_t q0 = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(xv.x * inv_d));
            const int8_t q1 = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(xv.y * inv_d));
            const int8_t q2 = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(xv.z * inv_d));
            const int8_t q3 = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(xv.w * inv_d));
            const int qpack = ((int) (uint8_t) q0) | (((int) (uint8_t) q1) << 8) | (((int) (uint8_t) q2) << 16) | (((int) (uint8_t) q3) << 24);
            const int blk_in_row = (int) threadIdx.x >> 3;
            const int sub        = (int) threadIdx.x & 7;
            const size_t blk_idx = ((size_t) t * hc + c) * (size_t) (n_embd / QK8_1) + blk_in_row;
            ((int *) a.xq8[blk_idx].qs)[sub] = qpack;
            if (sub == 0) {
                a.xq8[blk_idx].ds = make_half2(__float2half(d), __float2half(0.0f));
            }
        }
    }
}

// launched with QWEN4_HC_K1_THREADS threads: the bound keeps NVIDIA's compiler at 64 registers (96 without it, a
// launch that fails "too many resources requested")
static __global__ void __launch_bounds__(QWEN4_HC_K1_THREADS, 1) qwen4_hc_combine_norm_f32(const qwen4_hc_k1_args a) {
    qwen4_hc_combine_norm_body(a, blockIdx.x, blockIdx.y);
}

static bool qwen4_hc_match_k1(const ggml_cgraph * cgraph, int i) {
    static const ggml_op ops[] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST,
                                   GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int outputs[] = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 6, ops, outputs, 2)) {
        return false;
    }
    const ggml_tensor * sc1  = cgraph->nodes[i];
    const ggml_tensor * sig  = cgraph->nodes[i + 1];
    const ggml_tensor * sc2  = cgraph->nodes[i + 2];
    const ggml_tensor * post = cgraph->nodes[i + 3];
    const ggml_tensor * rms  = cgraph->nodes[i + 4];
    const ggml_tensor * mul  = cgraph->nodes[i + 5];

    const ggml_tensor * inject   = sc1->src[0];
    const ggml_tensor * block    = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * gamma    = mul->src[1];

    const int64_t n_embd = residual->ne[0];
    const int64_t hc     = residual->ne[1];
    const int64_t T      = residual->ne[2];

    return qwen4_hc_is_unary(sig, GGML_UNARY_OP_SIGMOID) &&
        sig->src[0] == sc1 && sc2->src[0] == sig && post->src[2] == sc2 && post->src[3] == nullptr &&
        rms->src[0] == post && mul->src[0] == rms &&
        qwen4_hc_f32_cont(inject) && qwen4_hc_f32_cont(block) && qwen4_hc_f32_cont(residual) &&
        qwen4_hc_f32_cont(gamma) && qwen4_hc_f32_cont(post) && qwen4_hc_f32_cont(mul) &&
        residual->ne[3] == 1 && T >= 1 && T <= QWEN4_HC_MAX_TOKENS &&
        hc <= 4 && n_embd <= QWEN4_HC_K1_THREADS*QWEN4_HC_K1_PER_THREAD &&
        inject->ne[0] == hc && ggml_nelements(inject) == hc*T &&
        block->ne[0] == n_embd && ggml_nelements(block) == n_embd*T &&
        gamma->ne[0] == n_embd && gamma->ne[1] == hc && ggml_nelements(gamma) == n_embd*hc &&
        ggml_are_same_shape(post, residual) && ggml_are_same_shape(mul, residual);
}

// ---------------------------------------------------------------- K2

// xn is multiplied in f16 (the graph allows converting it down to F16, ggml_prec_set_src): the Q8_0 weights
// convert exactly, the products of two f16 are exact in f32 and are summed in f32. The activation is 10240
// per token and every row's workgroup reads it all, so its size matters: f16 halves the f32 traffic, and the
// conversion is free when K1 writes it (otherwise one launch, like the q8 quantization it replaces).
// Against an f64 reference (tests/hcbench, random data) the NMSE is ~3e-8, against 2 - 6e-5 for q8_1.
static __global__ void qwen4_hc_to_f16(const float * x, half * xh, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        xh[i] = __float2half(x[i]);
    }
}

// c + a.x*b.x + a.y*b.y with f32 accumulation
static __device__ __forceinline__ float qwen4_hc_dot2(const half2 a, const half2 b, const float c) {
#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4) || defined(CDNA))
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    h2 av, bv;
    memcpy(&av, &a, 4);
    memcpy(&bv, &b, 4);
    return __builtin_amdgcn_fdot2(av, bv, c, false);
#else
    const float2 af = __half22float2(a);
    const float2 bf = __half22float2(b);
    return fmaf(af.y, bf.y, fmaf(af.x, bf.x, c));
#endif
}

static constexpr int QWEN4_HC_K2_WARPS = 4; // warps sharing one output row

static __global__ void qwen4_hc_to_q8_1(const float * x, block_q8_1 * xq8, int n_blocks) {
    const int ib = blockIdx.x;
    if (ib >= n_blocks) {
        return;
    }
    const int lane = threadIdx.x;
    const float v = x[(size_t) ib * QK8_1 + lane];
    const float amax = warp_reduce_max<QK8_1>(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
    xq8[ib].qs[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
    if (lane == 0) {
        xq8[ib].ds = make_half2(__float2half(d), __float2half(0.0f));
    }
}

struct qwen4_hc_k2_args {
    const void * wa;
    const void * wb;
    const half * xh;
    const block_q8_1 * xq8;
    float * out_a;
    float * out_b;
    int n_in, n_a, n_b;
    float s, b;
};

// the workgroup of an output row (QWEN4_HC_K2_WARPS warps, tid its thread), partial its shared memory
// (a row past the last, active false: the group only takes part in the block's barrier)
template <int T, ggml_type WT>
static __device__ __forceinline__ void qwen4_hc_down_inject_body(const qwen4_hc_k2_args & a, const int row, const int tid,
        float (*partial)[T], const bool active = true) {
    const int nb   = a.n_in / QK8_0;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const size_t rb = qwen4_hc_row_bytes<WT>(a.n_in);
    const char * wrow = row < a.n_a ? (const char *) a.wa + (size_t) row * rb : (const char *) a.wb + (size_t) (row - a.n_a) * rb;

    float acc[T] = { 0.0f };
    if constexpr (WT == GGML_TYPE_BF16) {
        // the 32 weights of a block (four 16-byte loads) times the f16 activations, in f32
        for (int ib = tid; active && ib < nb; ib += QWEN4_HC_K2_WARPS*WARP_SIZE) {
            const int4 * wb4 = (const int4 *) (wrow + (size_t) ib*QK8_0*sizeof(uint16_t));
            int wi[QK8_0/2];
#pragma unroll
            for (int q = 0; q < QK8_0/8; ++q) {
                const int4 v = wb4[q];
                wi[4*q + 0] = v.x; wi[4*q + 1] = v.y; wi[4*q + 2] = v.z; wi[4*q + 3] = v.w;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int4 * xb = (const int4 *) (a.xh + (size_t) t*a.n_in + ib*QK8_0);
                float sum = 0.0f;
#pragma unroll
                for (int q = 0; q < QK8_0/8; ++q) {
                    const int4 v = xb[q];
                    const int vv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        half2 xv;
                        memcpy(&xv, &vv[u], 4);
                        const float2 xf = __half22float2(xv);
                        sum = fmaf(qwen4_hc_bf16_lo(wi[4*q + u]), xf.x, sum);
                        sum = fmaf(qwen4_hc_bf16_hi(wi[4*q + u]), xf.y, sum);
                    }
                }
                acc[t] += sum;
            }
        }
    }
    const block_q8_0 * w = (const block_q8_0 *) wrow;
    for (int ib = tid; WT == GGML_TYPE_Q8_0 && active && ib < nb; ib += QWEN4_HC_K2_WARPS*WARP_SIZE) {
        const float dw = __half2float(w[ib].d);
        half2 wh[QK8_0/2];
#pragma unroll
        for (int j = 0; j < QK8_0/4; ++j) {
            const int wi = get_int_b2(w[ib].qs, j);
            wh[2*j + 0] = make_half2(__int2half_rn((int8_t) wi),         __int2half_rn((int8_t) (wi >> 8)));
            wh[2*j + 1] = make_half2(__int2half_rn((int8_t) (wi >> 16)), __int2half_rn((int8_t) (wi >> 24)));
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 * xb = (const int4 *) (a.xh + (size_t) t*a.n_in + ib*QK8_0);
            float sum = 0.0f;
#pragma unroll
            for (int q = 0; q < QK8_0/8; ++q) {
                const int4 v = xb[q];
                const int vv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    half2 xv;
                    memcpy(&xv, &vv[u], 4);
                    sum = qwen4_hc_dot2(wh[4*q + u], xv, sum);
                }
            }
            acc[t] += dw * sum;
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            partial[warp][t] = v;
        }
    }
    __syncthreads();
    if (active && tid < T) {
        const int t = tid;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < QWEN4_HC_K2_WARPS; ++k) {
            v += partial[k][t];
        }
        if (row < a.n_a) {
            a.out_a[(size_t) t*a.n_a + row] = v;
        } else {
            const float y = v * a.s + a.b;
            a.out_b[(size_t) t*a.n_b + row - a.n_a] = y / (1.0f + expf(-y));
        }
    }
}

// one workgroup per output row: rows [0, n_a) from W_a, [n_a, n_a + n_b) from W_b (then scale + silu);
// a thread takes whole Q8_0 blocks, neighbouring threads neighbouring blocks. With n_b = 0 it is a plain
// product (ggml_cuda_mul_mat_q8_0_f16, the unfused path), with the same numbers.
template <int T, ggml_type WT>
static __global__ void qwen4_hc_down_inject_f16(
        const void * wa, const void * wb, const half * xh,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b) {
    __shared__ float partial[QWEN4_HC_K2_WARPS][T];
    qwen4_hc_down_inject_body<T, WT>({ wa, wb, xh, nullptr, out_a, out_b, n_in, n_a, n_b, s, b }, blockIdx.x, threadIdx.x, partial);
}

// Coalesced Q8_0 x Q8_1 DP4A K2 body: 4 warps/row (128 threads/row = 8 rows per 1024-thread block in K1+K2, 41 blocks <= 73 < 84 CUs)
static constexpr int QWEN4_HC_K2_DP4A_WARPS = 4;
static constexpr int QWEN4_HC_K12_DP4A_ROWS = QWEN4_HC_K1_THREADS / (QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE);

template <int T>
static __device__ __forceinline__ void qwen4_hc_down_inject_dp4a_body(const qwen4_hc_k2_args & a, const int row, const int tid,
        float (*partial)[T], const bool active = true) {
    const int nb   = a.n_in / QK8_0;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int grp  = tid >> 3;
    const int sub  = tid & 7;
    constexpr int N_GRPS = QWEN4_HC_K2_DP4A_WARPS * (WARP_SIZE / 8);
    const size_t rb = (size_t) nb * sizeof(block_q8_0);
    const char * wrow = row < a.n_a ? (const char *) a.wa + (size_t) row * rb : (const char *) a.wb + (size_t) (row - a.n_a) * rb;
    const block_q8_0 * w = (const block_q8_0 *) wrow;

    float acc[T] = { 0.0f };
    for (int ib = grp; active && ib < nb; ib += N_GRPS) {
        const float dw = __half2float(w[ib].d);
        const int   wi = get_int_b2(w[ib].qs, sub);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 & xb = a.xq8[(size_t) t * nb + ib];
            const int xi = ((const int *) xb.qs)[sub];
            const float dx = __low2float(xb.ds);
            acc[t] = fmaf(dw * dx, (float) ggml_cuda_dp4a(wi, xi, 0), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            partial[warp][t] = v;
        }
    }
    __syncthreads();
    if (active && tid < T) {
        const int t = tid;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < QWEN4_HC_K2_DP4A_WARPS; ++k) {
            v += partial[k][t];
        }
        if (row < a.n_a) {
            a.out_a[(size_t) t * a.n_a + row] = v;
        } else {
            const float y = v * a.s + a.b;
            a.out_b[(size_t) t * a.n_b + row - a.n_a] = y / (1.0f + expf(-y));
        }
    }
}

template <int T>
static __global__ void qwen4_hc_down_inject_dp4a(
        const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b) {
    __shared__ float partial[QWEN4_HC_K2_DP4A_WARPS][T];
    qwen4_hc_down_inject_dp4a_body<T>({ wa, wb, nullptr, xq8, out_a, out_b, n_in, n_a, n_b, s, b }, blockIdx.x, threadIdx.x, partial);
}

// Multi-row DP4A K2 (plan 2P.5, GGML_CUDA_QWEN4_HC_K2_MR, default on): a group of QWEN4_HC_K2_MR_WARPS warps computes
// QWEN4_HC_K2_MR_ROWS rows, groups of 8 lanes striding over the blocks as above; the activation words and scales of a
// block are read once and used for both rows. Twice the warps per row and half the activation reads: 9.3 us against
// 11.1 us for the 4-warp body (scripts/p2/hcbench.hip, T = 5, 324 rows of 10240, weights from VRAM). In K1+K2 the
// 1024-thread workgroups still take 8 rows (4 groups of 2), so the grid is unchanged.
static constexpr int QWEN4_HC_K2_MR_WARPS = 8;
static constexpr int QWEN4_HC_K2_MR_ROWS  = 2;
static constexpr int QWEN4_HC_K2_MR_THREADS = QWEN4_HC_K2_MR_WARPS * WARP_SIZE;
static_assert(QWEN4_HC_K1_THREADS / QWEN4_HC_K2_MR_THREADS * QWEN4_HC_K2_MR_ROWS == QWEN4_HC_K12_DP4A_ROWS,
        "K1+K2 takes the same rows per workgroup with either K2 body");

static bool qwen4_hc_k2_mr_on() {
    static const bool on = !getenv("GGML_CUDA_QWEN4_HC_K2_MR") || atoi(getenv("GGML_CUDA_QWEN4_HC_K2_MR")) != 0;
    return on;
}

// row0: the group's first row, tid: the thread in the group, partial: the group's shared memory; every thread of the
// workgroup calls it (a barrier inside)
template <int T>
static __device__ __forceinline__ void qwen4_hc_down_inject_dp4a_mr_body(const qwen4_hc_k2_args & a, const int row0, const int tid,
        float (*partial)[QWEN4_HC_K2_MR_ROWS][T]) {
    constexpr int R = QWEN4_HC_K2_MR_ROWS;
    const int nb     = a.n_in / QK8_0;
    const int n_rows = a.n_a + a.n_b;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int grp  = tid >> 3;
    const int sub  = tid & 7;
    constexpr int N_GRPS = QWEN4_HC_K2_MR_WARPS * (WARP_SIZE / 8);
    const size_t rb = (size_t) nb * sizeof(block_q8_0);
    const block_q8_0 * w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, n_rows - 1);
        w[r] = (const block_q8_0 *) (row < a.n_a ? (const char *) a.wa + (size_t) row * rb : (const char *) a.wb + (size_t) (row - a.n_a) * rb);
    }
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }
    for (int ib = grp; row0 < n_rows && ib < nb; ib += N_GRPS) {
        int   xi[T];
        float dx[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 & xb = a.xq8[(size_t) t * nb + ib];
            xi[t] = ((const int *) xb.qs)[sub];
            dx[t] = __low2float(xb.ds);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float dw = __half2float(w[r][ib].d);
            const int   wi = get_int_b2(w[r][ib].qs, sub);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[r][t] = fmaf(dw * dx[t], (float) ggml_cuda_dp4a(wi, xi[t], 0), acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = warp_reduce_sum(acc[r][t]);
            if (lane == 0) {
                partial[warp][r][t] = v;
            }
        }
    }
    __syncthreads();
    if (tid < R * T) {
        const int r = tid / T, t = tid % T, row = row0 + r;
        if (row < n_rows) {
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < QWEN4_HC_K2_MR_WARPS; ++k) {
                v += partial[k][r][t];
            }
            if (row < a.n_a) {
                a.out_a[(size_t) t * a.n_a + row] = v;
            } else {
                const float y = v * a.s + a.b;
                a.out_b[(size_t) t * a.n_b + row - a.n_a] = y / (1.0f + expf(-y));
            }
        }
    }
}

template <int T>
static __global__ void __launch_bounds__(QWEN4_HC_K2_MR_THREADS) qwen4_hc_down_inject_dp4a_mr(
        const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b) {
    __shared__ float partial[QWEN4_HC_K2_MR_WARPS][QWEN4_HC_K2_MR_ROWS][T];
    qwen4_hc_down_inject_dp4a_mr_body<T>({ wa, wb, nullptr, xq8, out_a, out_b, n_in, n_a, n_b, s, b },
            blockIdx.x * QWEN4_HC_K2_MR_ROWS, threadIdx.x, partial);
}


// F2.2 repacked K2 body: 4 warps/row, 512B coalesced int4 weight loads, 4x dp4a per FP32 FMA.
// Requires nb % 16 == 0 (320 = 20*16) and both wa/wb repacked in K2 layout ([nrows, nb, 32B qs] + [nrows, nb, half d]).
template <int T, int NW>
static __device__ __forceinline__ void qwen4_hc_down_inject_dp4a_repack_body(const qwen4_hc_k2_args & a, const int row,
        const int tid, float (*partial)[T], const bool active = true) {
    const int nb      = a.n_in / QK8_0;
    const int lane    = tid % WARP_SIZE;
    const int warp    = tid / WARP_SIZE;
    const int half_id = lane & 1;
    const int blk_off = lane >> 1;
    const int4 * wq = nullptr;
    const half * wd = nullptr;
    if (active) {
        const bool is_a   = row < a.n_a;
        const char * base = (const char *) (is_a ? a.wa : a.wb);
        const int nrows_t = is_a ? a.n_a : a.n_b;
        const int rloc    = is_a ? row : (row - a.n_a);
        wq = (const int4 *) base + (size_t) rloc * (nb * 2);
        wd = (const half *) (base + (size_t) nrows_t * nb * QK8_0) + (size_t) rloc * nb;
    }
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    for (int ib0 = warp * 16; active && ib0 < nb; ib0 += NW * 16) {
        const int   ib = ib0 + blk_off;
        const int4  w4 = wq[ib * 2 + half_id];
        const float dw = __half2float(wd[ib]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 & xb = a.xq8[(size_t) t * nb + ib];
            const int * xq = (const int *) xb.qs + half_id * 4;
            int s4 = ggml_cuda_dp4a(w4.x, xq[0], 0);
            s4 = ggml_cuda_dp4a(w4.y, xq[1], s4);
            s4 = ggml_cuda_dp4a(w4.z, xq[2], s4);
            s4 = ggml_cuda_dp4a(w4.w, xq[3], s4);
            acc[t] = fmaf(dw * __low2float(xb.ds), (float) s4, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            partial[warp][t] = v;
        }
    }
    __syncthreads();
    if (active && tid < T) {
        const int t = tid;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < NW; ++k) {
            v += partial[k][t];
        }
        if (row < a.n_a) {
            a.out_a[(size_t) t * a.n_a + row] = v;
        } else {
            const float y = v * a.s + a.b;
            a.out_b[(size_t) t * a.n_b + row - a.n_a] = y / (1.0f + expf(-y));
        }
    }
}

template <int T>
static __global__ void __launch_bounds__(QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE) qwen4_hc_down_inject_dp4a_repack(
        const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, float s, float b) {
    __shared__ float partial[QWEN4_HC_K2_DP4A_WARPS][T];
    qwen4_hc_down_inject_dp4a_repack_body<T, QWEN4_HC_K2_DP4A_WARPS>(
            { wa, wb, nullptr, xq8, out_a, out_b, n_in, n_a, n_b, s, b }, blockIdx.x, threadIdx.x, partial);
}

template <int T>
static void qwen4_hc_down_inject_dp4a_launch(
        const void * wa, const void * wb, const block_q8_1 * xq8,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, int T_run, float s, float b, cudaStream_t stream,
        bool repacked = false) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_down_inject_dp4a_launch<T - 1>(wa, wb, xq8, out_a, out_b, n_in, n_a, n_b, T_run, s, b, stream, repacked);
            return;
        }
    }
    if (repacked) {
        qwen4_hc_down_inject_dp4a_repack<T><<<n_a + n_b, QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE, 0, stream>>>(
                wa, wb, xq8, out_a, out_b, n_in, n_a, n_b, s, b);
        return;
    }
    if (qwen4_hc_k2_mr_on()) {
        qwen4_hc_down_inject_dp4a_mr<T><<<(n_a + n_b + QWEN4_HC_K2_MR_ROWS - 1) / QWEN4_HC_K2_MR_ROWS, QWEN4_HC_K2_MR_THREADS, 0, stream>>>(
                wa, wb, xq8, out_a, out_b, n_in, n_a, n_b, s, b);
        return;
    }
    qwen4_hc_down_inject_dp4a<T><<<n_a + n_b, QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE, 0, stream>>>(
            wa, wb, xq8, out_a, out_b, n_in, n_a, n_b, s, b);
}

template <int T, ggml_type WT>
static void qwen4_hc_down_inject_launch(
        const void * wa, const void * wb, const half * xh,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, int T_run, float s, float b, cudaStream_t stream) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_down_inject_launch<T - 1, WT>(wa, wb, xh, out_a, out_b, n_in, n_a, n_b, T_run, s, b, stream);
            return;
        }
    }
    qwen4_hc_down_inject_f16<T, WT><<<n_a + n_b, QWEN4_HC_K2_WARPS*WARP_SIZE, 0, stream>>>(
            wa, wb, xh, out_a, out_b, n_in, n_a, n_b, s, b);
}

static void qwen4_hc_down_inject_launch(ggml_type wt,
        const void * wa, const void * wb, const half * xh,
        float * out_a, float * out_b, int n_in, int n_a, int n_b, int T_run, float s, float b, cudaStream_t stream) {
    if (wt == GGML_TYPE_BF16) {
        qwen4_hc_down_inject_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_BF16>(wa, wb, xh, out_a, out_b, n_in, n_a, n_b, T_run, s, b, stream);
    } else {
        qwen4_hc_down_inject_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_Q8_0>(wa, wb, xh, out_a, out_b, n_in, n_a, n_b, T_run, s, b, stream);
    }
}

// ---------------------------------------------------------------- K1 -> K2 in one kernel

// K1's workgroups first (hc*T of them, K1's own body and size), then workgroups of the same size, each running K2 for
// QWEN4_HC_K12_ROWS rows by groups of QWEN4_HC_K2_WARPS warps (K2's body: the same bits), after waiting for all of K1's (a
// counter). Only a K2 workgroup waits, only for workgroups of lower index, dispatched before it: no barrier, no residency
// condition (tests/hcbench/hcfuse.hip, also with another queue holding the device). K1 lasts a few us: the K2 workgroups
// do not stay resident long (after a long wait of many resident workgroups, the next kernel starts ~4 us later:
// tests/waitbench). The last workgroup to finish resets the counters.
static constexpr int QWEN4_HC_K12_ROWS = QWEN4_HC_K1_THREADS / (QWEN4_HC_K2_WARPS*WARP_SIZE);

static __device__ __attribute__((aligned(256))) unsigned g_qwen4_hc_k12[128];   // K1 done [0], finished [64]

// ---------------------------------------------------------------- Tier 3.1: the TP exchange inside K1
// (GGML_TP_FUSE_K1=1) The exchange before K1 (the attention's partial sums, GGML_OP_TP_ADD_PEER) runs in K1's
// workgroups instead of its own single-workgroup kernel: the hc workgroups of token t each publish a quarter (an
// hc-th) of the rank's row t as FP16, the last of them raises the row's flag, all of them wait for the peer's flag,
// add the peer's quarter and write the sum (the exchange's output); a second count per row lets each workgroup then
// read the whole summed row for the combine. The flags, their parity and the payload layout are the single-block
// kernel's (tp-add-peer.cu): a rank that fuses and a rank that does not exchange the same bytes.
// [0, T): quarters published, [QWEN4_HC_MAX_TOKENS, +T): quarters summed; reset by the kernel's last workgroup
static __device__ __attribute__((aligned(256))) unsigned g_qwen4_hc_xrow[2 * QWEN4_HC_MAX_TOKENS];

static __device__ __forceinline__ void qwen4_hc_tp_stage(const ggml_cuda_tp_xargs & x, const int n_embd, const int hc,
        const int c, const int t) {
    __shared__ uint32_t s_mine;
    __shared__ int      s_ok;
    uint32_t * seq = x.seq;
    if (threadIdx.x == 0) {
        // read before this workgroup counts itself: the row's flag moves only after all hc counted
#if defined(GGML_USE_HIP)
        s_mine = __hip_atomic_load(&seq[x.self_idx * x.n_max + t], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
#else
        s_mine = ((volatile uint32_t *) seq)[x.self_idx * x.n_max + t] + 1;
#endif
        s_ok   = 1;
    }
    __syncthreads();
    const uint32_t mine   = s_mine;
    const int      parity = (int) (mine & 1u);
    const int      q      = n_embd / hc;    // the quarter, a multiple of 8 (checked on the host)
    const int      e0     = c * q;
    const int      j      = threadIdx.x;
    const bool     act    = j < q / 8;
    const float  * srow   = x.self + (size_t) t * n_embd + e0;
    half         * my_row = (half *) x.pay + ((size_t) (x.self_idx * 2 + parity) * x.n_max + t) * n_embd + e0;
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = a;
    if (act) {
        a = ((const float4 *) srow)[j * 2 + 0];
        b = ((const float4 *) srow)[j * 2 + 1];
        half2 h0 = __floats2half2_rn(a.x, a.y);
        half2 h1 = __floats2half2_rn(a.z, a.w);
        half2 h2 = __floats2half2_rn(b.x, b.y);
        half2 h3 = __floats2half2_rn(b.z, b.w);
        uint4 pack;
        pack.x = *(uint32_t *) &h0;
        pack.y = *(uint32_t *) &h1;
        pack.z = *(uint32_t *) &h2;
        pack.w = *(uint32_t *) &h3;
        ((uint4 *) my_row)[j] = pack;
    }
    __threadfence_system();   // this workgroup's quarter in host memory before it counts itself
    __syncthreads();
    if (threadIdx.x == 0) {
#if defined(GGML_USE_HIP)
        const unsigned arrived = __hip_atomic_fetch_add(&g_qwen4_hc_xrow[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (arrived == (unsigned) hc - 1) {
            __hip_atomic_store(&seq[x.self_idx * x.n_max + t], mine, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        uint32_t * peer_seq = &seq[(1 - x.self_idx) * x.n_max + t];
        const uint64_t t0 = (uint64_t) wall_clock64();
        uint32_t iters = 0;
        if (__hip_atomic_load(&x.hdr[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_ok = 0;
        }
        while (s_ok) {
            const uint32_t peer = __hip_atomic_load(peer_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((int32_t) (peer - mine) >= 0) {
                break;
            }
            if ((++iters & 15u) == 0u) {
                if (__hip_atomic_load(&x.hdr[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
                const uint64_t now_t = (uint64_t) wall_clock64();
                if (now_t > t0 && (now_t - t0) > x.wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&x.hdr[0], 0u, 1u) == 0u) {
                        x.hdr[1] = (uint32_t) x.self_idx;
                        x.hdr[2] = (uint32_t) t;
                        x.hdr[3] = mine;
                        x.hdr[4] = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
            __builtin_amdgcn_s_sleep(1);
        }
#else
        const unsigned arrived = atomicAdd(&g_qwen4_hc_xrow[t], 1u);
        if (arrived == (unsigned) hc - 1) {
            __threadfence_system();
            *(volatile uint32_t *) &seq[x.self_idx * x.n_max + t] = mine;
        }
        while ((int32_t) (*(volatile uint32_t *) &seq[(1 - x.self_idx) * x.n_max + t] - mine) < 0) {
        }
#endif
    }
    __syncthreads();
    if (act) {
        if (s_ok) {
            const half * peer_row = (const half *) x.pay + ((size_t) ((1 - x.self_idx) * 2 + parity) * x.n_max + t) * n_embd + e0;
#if defined(GGML_USE_HIP)
            typedef uint32_t q4_u32x4 __attribute__((ext_vector_type(4)));
            const q4_u32x4 v = __builtin_nontemporal_load(((const q4_u32x4 *) peer_row) + j);
            const uint4 pack = {v[0], v[1], v[2], v[3]};
#else
            const uint4 pack = ((const uint4 *) peer_row)[j];
#endif
            half2 h0, h1, h2, h3;
            *(uint32_t *) &h0 = pack.x;
            *(uint32_t *) &h1 = pack.y;
            *(uint32_t *) &h2 = pack.z;
            *(uint32_t *) &h3 = pack.w;
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
            b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
        }
        float * drow = x.dst + (size_t) t * n_embd + e0;
        ((float4 *) drow)[j * 2 + 0] = a;
        ((float4 *) drow)[j * 2 + 1] = b;
    }
    // the whole summed row before the combine reads it
    ggml_cuda_fence_release_device();
    __syncthreads();
    if (threadIdx.x == 0) {
#if defined(GGML_USE_HIP)
        __hip_atomic_fetch_add(&g_qwen4_hc_xrow[QWEN4_HC_MAX_TOKENS + t], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(&g_qwen4_hc_xrow[QWEN4_HC_MAX_TOKENS + t], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned) hc) {
            ggml_cuda_poll_pause();
        }
#else
        atomicAdd(&g_qwen4_hc_xrow[QWEN4_HC_MAX_TOKENS + t], 1u);
        while (ggml_cuda_load_relaxed_device(&g_qwen4_hc_xrow[QWEN4_HC_MAX_TOKENS + t]) < (unsigned) hc) {
            ggml_cuda_poll_pause();
        }
#endif
    }
    __syncthreads();
    ggml_cuda_fence_acquire_device();
}

template <int T, ggml_type WT>
__launch_bounds__(QWEN4_HC_K1_THREADS, 1)
static __global__ void qwen4_hc_k1_k2(const qwen4_hc_k1_args a1, const qwen4_hc_k2_args a2) {
    const int n_k1 = a1.hc * T;
    if ((int) blockIdx.x < n_k1) {
        qwen4_hc_combine_norm_body(a1, blockIdx.x % a1.hc, blockIdx.x / a1.hc);
        ggml_cuda_fence_release_device();
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicAdd(&g_qwen4_hc_k12[0], 1u);
        }
    } else {
        if (threadIdx.x == 0) {
            while (ggml_cuda_load_relaxed_device(&g_qwen4_hc_k12[0]) < (unsigned) n_k1) {
                ggml_cuda_poll_pause();
            }
        }
        __syncthreads();
        ggml_cuda_fence_acquire_device();
        __shared__ float partial[QWEN4_HC_K12_ROWS][QWEN4_HC_K2_WARPS][T];
        const int g   = threadIdx.x / (QWEN4_HC_K2_WARPS*WARP_SIZE);
        const int row = ((int) blockIdx.x - n_k1) * QWEN4_HC_K12_ROWS + g;
        qwen4_hc_down_inject_body<T, WT>(a2, row, threadIdx.x % (QWEN4_HC_K2_WARPS*WARP_SIZE), partial[g], row < a2.n_a + a2.n_b);
    }
    if (threadIdx.x == 0 && atomicAdd(&g_qwen4_hc_k12[64], 1u) == gridDim.x - 1) {
        g_qwen4_hc_k12[0]  = 0;
        g_qwen4_hc_k12[64] = 0;
        __threadfence();
    }
}

// K2_MODE: 0 = original DP4A, 1 = multi-row DP4A (MR), 2 = F2.2 repacked 512B coalesced int4 DP4A
template <int T, int K2_MODE, bool TPX = false>
__launch_bounds__(QWEN4_HC_K1_THREADS, 1)
static __global__ void qwen4_hc_k1_k2_dp4a(const qwen4_hc_k1_args a1, const qwen4_hc_k2_args a2, const ggml_cuda_tp_xargs tpx) {
    const int n_k1 = a1.hc * T;
    if ((int) blockIdx.x < n_k1) {
        if constexpr (TPX) {
            qwen4_hc_tp_stage(tpx, a1.n_embd, a1.hc, blockIdx.x % a1.hc, blockIdx.x / a1.hc);
        }
        qwen4_hc_combine_norm_body(a1, blockIdx.x % a1.hc, blockIdx.x / a1.hc);
        ggml_cuda_fence_release_device();
        __syncthreads();
        if (threadIdx.x == 0) {
#if defined(GGML_USE_HIP)
            __hip_atomic_fetch_add(&g_qwen4_hc_k12[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            atomicAdd(&g_qwen4_hc_k12[0], 1u);
#endif
        }
    } else {
        if (threadIdx.x == 0) {
#if defined(GGML_USE_HIP)
            while (__hip_atomic_load(&g_qwen4_hc_k12[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned) n_k1) {
                ggml_cuda_poll_pause();
            }
#else
            while (ggml_cuda_load_relaxed_device(&g_qwen4_hc_k12[0]) < (unsigned) n_k1) {
                ggml_cuda_poll_pause();
            }
#endif
        }
        __syncthreads();
        ggml_cuda_fence_acquire_device();
        if constexpr (K2_MODE == 2) {
            __shared__ float partial[QWEN4_HC_K12_DP4A_ROWS][QWEN4_HC_K2_DP4A_WARPS][T];
            const int g   = threadIdx.x / (QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE);
            const int row = ((int) blockIdx.x - n_k1) * QWEN4_HC_K12_DP4A_ROWS + g;
            qwen4_hc_down_inject_dp4a_repack_body<T, QWEN4_HC_K2_DP4A_WARPS>(a2, row,
                    threadIdx.x % (QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE), partial[g], row < a2.n_a + a2.n_b);
        } else if constexpr (K2_MODE == 1) {
            constexpr int N_G = QWEN4_HC_K1_THREADS / QWEN4_HC_K2_MR_THREADS;
            __shared__ float partial[N_G][QWEN4_HC_K2_MR_WARPS][QWEN4_HC_K2_MR_ROWS][T];
            const int g    = threadIdx.x / QWEN4_HC_K2_MR_THREADS;
            const int row0 = ((int) blockIdx.x - n_k1) * QWEN4_HC_K12_DP4A_ROWS + g * QWEN4_HC_K2_MR_ROWS;
            qwen4_hc_down_inject_dp4a_mr_body<T>(a2, row0, threadIdx.x % QWEN4_HC_K2_MR_THREADS, partial[g]);
        } else {
            __shared__ float partial[QWEN4_HC_K12_DP4A_ROWS][QWEN4_HC_K2_DP4A_WARPS][T];
            const int g   = threadIdx.x / (QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE);
            const int row = ((int) blockIdx.x - n_k1) * QWEN4_HC_K12_DP4A_ROWS + g;
            qwen4_hc_down_inject_dp4a_body<T>(a2, row, threadIdx.x % (QWEN4_HC_K2_DP4A_WARPS * WARP_SIZE), partial[g], row < a2.n_a + a2.n_b);
        }
    }
#if defined(GGML_USE_HIP)
    if (threadIdx.x == 0 && __hip_atomic_fetch_add(&g_qwen4_hc_k12[64], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
        if constexpr (TPX) {
            for (int k = 0; k < T; ++k) {
                __hip_atomic_store(&g_qwen4_hc_xrow[k], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&g_qwen4_hc_xrow[QWEN4_HC_MAX_TOKENS + k], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        __hip_atomic_store(&g_qwen4_hc_k12[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&g_qwen4_hc_k12[64], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
#else
    if (threadIdx.x == 0 && atomicAdd(&g_qwen4_hc_k12[64], 1u) == gridDim.x - 1) {
        if constexpr (TPX) {
            for (int k = 0; k < T; ++k) {
                g_qwen4_hc_xrow[k] = 0;
                g_qwen4_hc_xrow[QWEN4_HC_MAX_TOKENS + k] = 0;
            }
        }
        g_qwen4_hc_k12[0]  = 0;
        g_qwen4_hc_k12[64] = 0;
        __threadfence();
    }
#endif
}

// whether the fused K1 + K2 kernel (the only one that can take the exchange) runs for this shape
static bool qwen4_hc_k1_k2_dp4a_single(const qwen4_hc_k1_args & a1, const qwen4_hc_k2_args & a2, int T_run) {
    const int k2_blocks = (a2.n_a + a2.n_b + QWEN4_HC_K12_DP4A_ROWS - 1) / QWEN4_HC_K12_DP4A_ROWS;
    return a1.hc * T_run + k2_blocks <= 76;
}

template <int T>
static void qwen4_hc_k1_k2_dp4a_launch(const qwen4_hc_k1_args & a1, const qwen4_hc_k2_args & a2, int T_run, cudaStream_t stream,
        const ggml_cuda_tp_xargs * tpx = nullptr, bool repacked = false) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_k1_k2_dp4a_launch<T - 1>(a1, a2, T_run, stream, tpx, repacked);
            return;
        }
    }
    const int k2_blocks = (a2.n_a + a2.n_b + QWEN4_HC_K12_DP4A_ROWS - 1) / QWEN4_HC_K12_DP4A_ROWS;
    const ggml_cuda_tp_xargs no_tpx = {};
    if (a1.hc * T + k2_blocks > 76) {
        GGML_ASSERT(tpx == nullptr);
        qwen4_hc_combine_norm_f32<<<dim3(a1.hc, T), QWEN4_HC_K1_THREADS, 0, stream>>>(a1);
        qwen4_hc_down_inject_dp4a_launch<T>(a2.wa, a2.wb, a2.xq8, a2.out_a, a2.out_b, a2.n_in, a2.n_a, a2.n_b, T, a2.s, a2.b, stream, repacked);
    } else if (tpx) {
        if (repacked) {
            qwen4_hc_k1_k2_dp4a<T, 2, true><<<a1.hc * T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2, *tpx);
        } else if (qwen4_hc_k2_mr_on()) {
            qwen4_hc_k1_k2_dp4a<T, 1, true><<<a1.hc * T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2, *tpx);
        } else {
            qwen4_hc_k1_k2_dp4a<T, 0, true><<<a1.hc * T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2, *tpx);
        }
    } else if (repacked) {
        qwen4_hc_k1_k2_dp4a<T, 2><<<a1.hc * T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2, no_tpx);
    } else if (qwen4_hc_k2_mr_on()) {
        qwen4_hc_k1_k2_dp4a<T, 1><<<a1.hc * T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2, no_tpx);
    } else {
        qwen4_hc_k1_k2_dp4a<T, 0><<<a1.hc * T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2, no_tpx);
    }
}

template <int T, ggml_type WT>
static void qwen4_hc_k1_k2_launch(const qwen4_hc_k1_args & a1, const qwen4_hc_k2_args & a2, int T_run, cudaStream_t stream) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_k1_k2_launch<T - 1, WT>(a1, a2, T_run, stream);
            return;
        }
    }
    const int k2_blocks = (a2.n_a + a2.n_b + QWEN4_HC_K12_ROWS - 1) / QWEN4_HC_K12_ROWS;
    qwen4_hc_k1_k2<T, WT><<<a1.hc*T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2);
}

static void qwen4_hc_to_f16_launch(const float * x, half * xh, int n, cudaStream_t stream) {
    qwen4_hc_to_f16<<<(n + 255) / 256, 256, 0, stream>>>(x, xh, n);
}

bool ggml_cuda_mul_mat_q8_0_f16_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return qwen4_hc_weight_type(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->ne[1] >= 1 && src1->ne[1] <= QWEN4_HC_MAX_TOKENS && src0->ne[0] % QK8_0 == 0;
}

void ggml_cuda_mul_mat_q8_0_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_mul_mat_q8_0_f16_supported(src0, src1, dst));
    const int n = (int) src0->ne[0];
    const int T = (int) src1->ne[1];
    ggml_cuda_pool_alloc<half> xh(ctx.pool(), (size_t) T * n);
    qwen4_hc_to_f16_launch((const float *) src1->data, xh.get(), T * n, ctx.stream());
    qwen4_hc_down_inject_launch(src0->type, src0->data, nullptr, xh.get(),
            (float *) dst->data, nullptr, n, (int) src0->ne[1], 0, T, 1.0f, 0.0f, ctx.stream());
}

static bool qwen4_hc_match_k2(const ggml_cgraph * cgraph, int i, qwen4_hc_span & span) {
    static const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY };
    const int out_k[] = { 0, 3 };
    if (!qwen4_hc_collect(cgraph, i, ops, 4, span) || !qwen4_hc_span_fusable(cgraph, span, out_k, 2)) {
        return false;
    }
    const ggml_tensor * mm_a = cgraph->nodes[span.idx[0]];
    const ggml_tensor * mm_b = cgraph->nodes[span.idx[1]];
    const ggml_tensor * sc   = cgraph->nodes[span.idx[2]];
    const ggml_tensor * silu = cgraph->nodes[span.idx[3]];
    const ggml_tensor * x    = mm_a->src[1];

    // the fused kernel multiplies xn in f16, as the unfused products do when the graph allows it
    return qwen4_hc_is_unary(silu, GGML_UNARY_OP_SILU) && silu->src[0] == sc && sc->src[0] == mm_b &&
        mm_b->src[1] == x &&
        (ggml_prec) ggml_get_op_params_i32(mm_a, 3) == GGML_PREC_F16 &&
        (ggml_prec) ggml_get_op_params_i32(mm_b, 3) == GGML_PREC_F16 &&
        qwen4_hc_weight_type(mm_a->src[0]->type) && mm_b->src[0]->type == mm_a->src[0]->type &&
        ggml_is_contiguous(mm_a->src[0]) && ggml_is_contiguous(mm_b->src[0]) &&
        ggml_nelements(mm_a->src[0]) == mm_a->src[0]->ne[0]*mm_a->src[0]->ne[1] &&
        ggml_nelements(mm_b->src[0]) == mm_b->src[0]->ne[0]*mm_b->src[0]->ne[1] &&
        qwen4_hc_f32_cont(x) && x->ne[2] == 1 && x->ne[3] == 1 &&
        x->ne[1] >= 1 && x->ne[1] <= QWEN4_HC_MAX_TOKENS && x->ne[0] % QK8_0 == 0 &&
        mm_a->src[0]->ne[0] == x->ne[0] && mm_b->src[0]->ne[0] == x->ne[0] &&
        qwen4_hc_f32_cont(mm_a) && qwen4_hc_f32_cont(silu);
}

// ---------------------------------------------------------------- K3

// one warp per embedding channel e: the rows e + c*n_embd of W_u (c < hc <= 4) go to four groups
// of 8 lanes (qwen4_hc_row_q8_0_f32); each group reduces its gate, then the gated mean over the streams
// is the epilogue
static constexpr int QWEN4_HC_K3_THREADS = 256;
static constexpr int QWEN4_HC_K3_MAX_LO  = 512;

// Q8_0 weights times f32 activations without quantizing them, for a row of nb blocks read by a group of
// 8 lanes: lane k takes the k-th int (4 weights) of every block and the group reduces. x is [T][nb*32] (shared
// memory). Used both by the fused up/pre kernel and by the unfused product whose src[1] may not be
// converted below F32 (ggml_prec_set_src, ggml_cuda_mul_mat_q8_0_f32): the two paths compute the same numbers.
// NB > 0: nb known at compile time, the loop unrolled whole (every weight load issued at once; with a bound known at
// run time the compiler waits for each pair of blocks). Faster for one token, slower for three (9.60 -> 10.36 us).
template <int T, int NB = 0, ggml_type WT = GGML_TYPE_Q8_0>
static __device__ __forceinline__ void qwen4_hc_row_q8_0_f32(
        const char * wrow, int nb_rt, const float * x, int k, float * acc) {
    const int nb = NB > 0 ? NB : nb_rt;
    const float4 * x4 = (const float4 *) x;   // lane k reads the k-th float4 of a block: no bank conflict
    const int n4 = nb*QK8_0/4;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    const block_q8_0 * wr = (const block_q8_0 *) wrow;
    const auto block = [&](const int ib) {
        if constexpr (WT == GGML_TYPE_BF16) {
            // the same four weights of the block as BF16 (8 bytes)
            const int2 wi = *(const int2 *) (wrow + ((size_t) ib*QK8_0 + 4*k)*sizeof(uint16_t));
            const float w0 = qwen4_hc_bf16_lo(wi.x), w1 = qwen4_hc_bf16_hi(wi.x);
            const float w2 = qwen4_hc_bf16_lo(wi.y), w3 = qwen4_hc_bf16_hi(wi.y);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 xv = x4[t*n4 + ib*(QK8_0/4) + k];
                acc[t] += w0*xv.x + w1*xv.y + w2*xv.z + w3*xv.w;
            }
            return;
        }
        const float dw = __half2float(wr[ib].d);
        const int   wi = get_int_b2(wr[ib].qs, k);
        const float w0 = (float) (int8_t) (wi      );
        const float w1 = (float) (int8_t) (wi >>  8);
        const float w2 = (float) (int8_t) (wi >> 16);
        const float w3 = (float) (int8_t) (wi >> 24);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xv = x4[t*n4 + ib*(QK8_0/4) + k];
            acc[t] += dw * (w0*xv.x + w1*xv.y + w2*xv.z + w3*xv.w);
        }
    };
    if constexpr (NB > 0) {
#pragma unroll
        for (int ib = 0; ib < NB; ++ib) {
            block(ib);
        }
    } else {
#pragma unroll 2
        for (int ib = 0; ib < nb; ++ib) {
            block(ib);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = warp_reduce_sum<8>(acc[t]);
    }
}

// x (n floats, contiguous) into shared memory, n <= MAX: every load is issued before the first store, so
// the copy costs one memory latency rather than one per round
template <int MAX>
static __device__ __forceinline__ void qwen4_hc_load_shared(const float * x, int n, float * xs) {
    constexpr int ROUNDS = (MAX + 255) / 256;   // workgroups of at least 256 threads
    float v[ROUNDS];
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int i = threadIdx.x + r*blockDim.x;
        v[r] = i < n ? x[i] : 0.0f;
    }
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int i = threadIdx.x + r*blockDim.x;
        if (i < n) {
            xs[i] = v[r];
        }
    }
}

struct qwen4_hc_k3_args {
    const void * w;
    const float * lo;
    const float * xn;
    float * mixed;
    int n_lo, n_embd, hc;
    float scale;
    block_q8_1 * mixed_q8_1;
};

// workgroup bx (blockDim.x threads), smem its shared memory
template <int T, int NB = 0, ggml_type WT = GGML_TYPE_Q8_0>
static __device__ __forceinline__ void qwen4_hc_up_pre_body(const qwen4_hc_k3_args & a, const int bx, float * smem) {
    const int n_lo = a.n_lo, n_embd = a.n_embd, hc = a.hc;
    const int nb = n_lo / QK8_0;
    qwen4_hc_load_shared<T*QWEN4_HC_K3_MAX_LO>(a.lo, T*n_lo, smem);
    __syncthreads();

    const int e = bx * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (e < n_embd) {
        const int c = lane >> 3;
        const int k = lane & 7;

        float acc[T];
        qwen4_hc_row_q8_0_f32<T, NB, WT>((const char *) a.w + ((size_t) (e + min(c, hc - 1)*n_embd)) * qwen4_hc_row_bytes<WT>(n_lo),
                nb, smem, k, acc);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float m = (c < hc && k == 0) ? a.xn[((size_t) t*hc + c) * n_embd + e] / (1.0f + expf(-acc[t])) : 0.0f;
            m += __shfl_xor_sync(0xffffffff, m, 8, WARP_SIZE);
            m += __shfl_xor_sync(0xffffffff, m, 16, WARP_SIZE);
            if (lane == 0) {
                a.mixed[(size_t) t*n_embd + e] = a.scale * m;
                if (a.mixed_q8_1) {
                    smem[T*n_lo + t*QK8_1 + threadIdx.x / WARP_SIZE] = a.scale * m;
                }
            }
        }
    }
    if (a.mixed_q8_1) {
        // warp t quantizes the QK8_1 outputs of token t, lane = index in the block (quantize_q8_1's layout)
        __syncthreads();
        const int wt = threadIdx.x / WARP_SIZE;
        if (wt < T) {
            const float v    = smem[T*n_lo + wt*QK8_1 + lane];
            const float amax = warp_reduce_max<QK8_1>(fabsf(v));
            const float sum  = warp_reduce_sum<QK8_1>(v);
            const float d    = amax / 127.0f;
            block_q8_1 & y = a.mixed_q8_1[((size_t) wt*n_embd + bx * QK8_1) / QK8_1];
            y.qs[lane] = amax == 0.0f ? 0 : roundf(v / d);
            if (lane == 0) {
                y.ds = make_half2(d, sum);
            }
        }
    }
}

// mixed_q8_1 (null: none): the q8_1 of mixed as quantize_q8_1 writes it, for the product that reads it; then a
// workgroup has QK8_1 warps (n_embd % QK8_1 == 0): its outputs are one q8_1 block per token. Up to 1024 threads: the
// bound keeps NVIDIA's compiler at 64 registers (66 - 67 at 7 - 8 tokens without it: the launch failed on an A4000)
template <int T, int NB = 0, ggml_type WT = GGML_TYPE_Q8_0>
static __global__ void __launch_bounds__(1024, 1) qwen4_hc_up_pre_q8_0(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    extern __shared__ float qwen4_hc_k3_smem[];
    qwen4_hc_up_pre_body<T, NB, WT>({ w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1 }, blockIdx.x, qwen4_hc_k3_smem);
}

template <int T>
static __global__ void __launch_bounds__(1024, 1) qwen4_hc_up_pre_dp4a(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    extern __shared__ char qwen4_hc_k3_dp4a_smem[];
    const int nb = n_lo / QK8_1;
    const int lane = threadIdx.x % WARP_SIZE;
    const int w_id = threadIdx.x / WARP_SIZE;
    const int w_cnt = blockDim.x / WARP_SIZE;

    float * s_out = (float *) qwen4_hc_k3_dp4a_smem;
    block_q8_1 * s_lo = (block_q8_1 *) (s_out + (mixed_q8_1 ? (size_t) T * QK8_1 : 0));

    for (int b = w_id; b < T * nb; b += w_cnt) {
        const float v = lo[(size_t) b * QK8_1 + lane];
        const float amax = warp_reduce_max<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
        s_lo[b].qs[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
        if (lane == 0) {
            s_lo[b].ds = make_half2(__float2half(d), __float2half(0.0f));
        }
    }
    __syncthreads();

    const int e = blockIdx.x * w_cnt + w_id;
    if (e < n_embd) {
        const int c = lane >> 3;
        const int k = lane & 7;
        const size_t rb = (size_t) nb * sizeof(block_q8_0);
        const block_q8_0 * wr = (const block_q8_0 *) ((const char *) w + ((size_t) (e + min(c, hc - 1) * n_embd)) * rb);

        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = 0.0f;
        }
#pragma unroll 2
        for (int ib = 0; ib < nb; ++ib) {
            const float dw = __half2float(wr[ib].d);
            const int   wi = get_int_b2(wr[ib].qs, k);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const block_q8_1 & xb = s_lo[t * nb + ib];
                const int xi = ((const int *) xb.qs)[k];
                const float dx = __low2float(xb.ds);
                acc[t] = fmaf(dw * dx, (float) ggml_cuda_dp4a(wi, xi, 0), acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = warp_reduce_sum<8>(acc[t]);
            float m = (c < hc && k == 0) ? xn[((size_t) t * hc + c) * n_embd + e] / (1.0f + expf(-acc[t])) : 0.0f;
            m += __shfl_xor_sync(0xffffffff, m, 8, WARP_SIZE);
            m += __shfl_xor_sync(0xffffffff, m, 16, WARP_SIZE);
            if (lane == 0) {
                const float val = scale * m;
                mixed[(size_t) t * n_embd + e] = val;
                if (mixed_q8_1) {
                    s_out[t * QK8_1 + w_id] = val;
                }
            }
        }
    }
    if (mixed_q8_1) {
        __syncthreads();
        if (w_id < T) {
            const float v    = s_out[w_id * QK8_1 + lane];
            const float amax = warp_reduce_max<QK8_1>(fabsf(v));
            const float sum  = warp_reduce_sum<QK8_1>(v);
            const float d    = amax / 127.0f;
            block_q8_1 & y = mixed_q8_1[((size_t) w_id * n_embd + blockIdx.x * QK8_1) / QK8_1];
            y.qs[lane] = amax == 0.0f ? 0 : roundf(v / d);
            if (lane == 0) {
                y.ds = make_half2(d, sum);
            }
        }
    }
}

template <int T>
static void qwen4_hc_up_pre_dp4a_launch(int grid, int block, size_t smem, cudaStream_t stream,
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, int T_run, float scale, block_q8_1 * mixed_q8_1) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_up_pre_dp4a_launch<T - 1>(grid, block, smem, stream, w, lo, xn, mixed, n_lo, n_embd, hc, T_run, scale, mixed_q8_1);
            return;
        }
    }
    qwen4_hc_up_pre_dp4a<T><<<grid, block, smem, stream>>>(w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
}

// F2.2 repacked K3: 80 WGs x 20 warps (640 thr), transposed [e_blk, hc=4, nb=10, half, lane] 512B coalesced int4,
// IB_SPLIT = 5 (2 blocks/warp pre-issued in flight), 8x dp4a per FP32 FMA, in-warp mixed_q8_1 quant (zero s_out LDS).
template <int T, int NB>
static __global__ void __launch_bounds__((4 * (NB / 2)) * WARP_SIZE, 1) qwen4_hc_up_pre_dp4a_repack(
        const void * __restrict__ w, const float * __restrict__ lo, const float * __restrict__ xn,
        float * __restrict__ mixed, int n_embd, float scale, block_q8_1 * __restrict__ mixed_q8_1) {
    constexpr int HC = 4;
    constexpr int IB_SPLIT = NB / 2;
    constexpr int NWARPS = HC * IB_SPLIT; // 20 (NB=10) or 16 (NB=8)

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    __shared__ int4  s_xq[T * NB * 2];
    __shared__ float s_xd[T * NB];
    __shared__ float s_ch[NWARPS][T][32];

    for (int b = wid; b < T * NB; b += NWARPS) {
        const float v = lo[(size_t) b * QK8_1 + lane];
        const float amax = warp_reduce_max<QK8_1>(fabsf(v));
        const half dh = __float2half(amax / 127.0f);
        const float d = __half2float(dh);
        const float inv_d = amax == 0.0f ? 0.0f : 127.0f / amax;
        ((int8_t *) &s_xq[b * 2])[lane] = (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v * inv_d));
        if (lane == 0) {
            s_xd[b] = d;
        }
    }
    __syncthreads();

    const int e_blk = blockIdx.x;
    const int e     = e_blk * 32 + lane;
    const int c     = wid / IB_SPLIT;
    const int h     = wid % IB_SPLIT;
    const int ib0   = h * 2;

    const size_t qs_total_bytes = (size_t) n_embd * HC * NB * QK8_0;
    const int4 * qs_base = (const int4 *) w + (((size_t) e_blk * HC + c) * NB) * 64;
    const half * ds_base = (const half *) ((const char *) w + qs_total_bytes) + (((size_t) e_blk * HC + c) * NB) * 32;

    const int4  w0a = qs_base[(ib0 + 0) * 64 + 0  + lane];
    const int4  w1a = qs_base[(ib0 + 0) * 64 + 32 + lane];
    const float dwa = __half2float(ds_base[(ib0 + 0) * 32 + lane]);
    const int4  w0b = qs_base[(ib0 + 1) * 64 + 0  + lane];
    const int4  w1b = qs_base[(ib0 + 1) * 64 + 32 + lane];
    const float dwb = __half2float(ds_base[(ib0 + 1) * 32 + lane]);

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int4 x0a = s_xq[(t * NB + ib0 + 0) * 2 + 0];
        const int4 x1a = s_xq[(t * NB + ib0 + 0) * 2 + 1];
        int sa = ggml_cuda_dp4a(w0a.x, x0a.x, 0);
        sa = ggml_cuda_dp4a(w0a.y, x0a.y, sa);
        sa = ggml_cuda_dp4a(w0a.z, x0a.z, sa);
        sa = ggml_cuda_dp4a(w0a.w, x0a.w, sa);
        sa = ggml_cuda_dp4a(w1a.x, x1a.x, sa);
        sa = ggml_cuda_dp4a(w1a.y, x1a.y, sa);
        sa = ggml_cuda_dp4a(w1a.z, x1a.z, sa);
        sa = ggml_cuda_dp4a(w1a.w, x1a.w, sa);
        float a = (dwa * s_xd[t * NB + ib0 + 0]) * (float) sa;

        const int4 x0b = s_xq[(t * NB + ib0 + 1) * 2 + 0];
        const int4 x1b = s_xq[(t * NB + ib0 + 1) * 2 + 1];
        int sb = ggml_cuda_dp4a(w0b.x, x0b.x, 0);
        sb = ggml_cuda_dp4a(w0b.y, x0b.y, sb);
        sb = ggml_cuda_dp4a(w0b.z, x0b.z, sb);
        sb = ggml_cuda_dp4a(w0b.w, x0b.w, sb);
        sb = ggml_cuda_dp4a(w1b.x, x1b.x, sb);
        sb = ggml_cuda_dp4a(w1b.y, x1b.y, sb);
        sb = ggml_cuda_dp4a(w1b.z, x1b.z, sb);
        sb = ggml_cuda_dp4a(w1b.w, x1b.w, sb);
        acc[t] = fmaf(dwb * s_xd[t * NB + ib0 + 1], (float) sb, a);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        s_ch[wid][t][lane] = acc[t];
    }
    __syncthreads();
    if (wid < T) {
        const int t = wid;
        float m = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float a = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IB_SPLIT; ++hh) {
                a += s_ch[cc * IB_SPLIT + hh][t][lane];
            }
            m += xn[((size_t) t * HC + cc) * n_embd + e] / (1.0f + expf(-a));
        }
        const float val = scale * m;
        mixed[(size_t) t * n_embd + e] = val;
        if (mixed_q8_1) {
            const float amax = warp_reduce_max<QK8_1>(fabsf(val));
            const float sum  = warp_reduce_sum<QK8_1>(val);
            const float d    = amax / 127.0f;
            block_q8_1 & y   = mixed_q8_1[(size_t) t * (n_embd / QK8_1) + e_blk];
            y.qs[lane]       = amax == 0.0f ? 0 : roundf(val / d);
            if (lane == 0) {
                y.ds = make_half2(d, sum);
            }
        }
    }
}

template <int T, int NB = 10>
static void qwen4_hc_up_pre_dp4a_repack_launch(int n_embd, cudaStream_t stream,
        const void * w, const float * lo, const float * xn, float * mixed,
        int T_run, float scale, block_q8_1 * mixed_q8_1) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_up_pre_dp4a_repack_launch<T - 1, NB>(n_embd, stream, w, lo, xn, mixed, T_run, scale, mixed_q8_1);
            return;
        }
    }
    qwen4_hc_up_pre_dp4a_repack<T, NB><<<n_embd / 32, (4 * (NB / 2)) * WARP_SIZE, 0, stream>>>(
            w, lo, xn, mixed, n_embd, scale, mixed_q8_1);
}


static constexpr int QWEN4_HC_MM_MAX_N = 1024;

// dst[t][r] = W[r] . x[t] for Q8_0 or BF16 W [nrows][n <= QWEN4_HC_MM_MAX_N], f32 x [T][n]: four rows per warp
template <int T, ggml_type WT>
static __global__ void qwen4_hc_mul_mat_q8_0_f32(const void * w, const float * x, float * dst, int n, int nrows) {
    extern __shared__ float qwen4_hc_mm_smem[];
    qwen4_hc_load_shared<T*QWEN4_HC_MM_MAX_N>(x, T*n, qwen4_hc_mm_smem);
    __syncthreads();
    const int lane = threadIdx.x % WARP_SIZE;
    const int row  = (blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE) * 4 + (lane >> 3);
    if (row - (lane >> 3) >= nrows) {
        return;
    }
    const int nb = n / QK8_0;
    float acc[T];
    qwen4_hc_row_q8_0_f32<T, 0, WT>((const char *) w + (size_t) min(row, nrows - 1) * qwen4_hc_row_bytes<WT>(n), nb,
            qwen4_hc_mm_smem, lane & 7, acc);
    if (row < nrows && (lane & 7) == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            dst[(size_t) t*nrows + row] = acc[t];
        }
    }
}

template <int T, ggml_type WT>
static void qwen4_hc_mul_mat_launch(const void * w, const float * x, float * dst, int n, int nrows, int T_run,
        cudaStream_t stream) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_mul_mat_launch<T - 1, WT>(w, x, dst, n, nrows, T_run, stream);
            return;
        }
    }
    const int warps = 8;
    qwen4_hc_mul_mat_q8_0_f32<T, WT><<<(nrows + 4*warps - 1) / (4*warps), warps*WARP_SIZE, (size_t) T*n*sizeof(float), stream>>>(
            w, x, dst, n, nrows);
}

bool ggml_cuda_mul_mat_q8_0_f32_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return qwen4_hc_weight_type(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->ne[1] >= 1 && src1->ne[1] <= QWEN4_HC_MAX_TOKENS && src0->ne[0] % QK8_0 == 0 &&
        src0->ne[0] <= QWEN4_HC_MM_MAX_N;
}

void ggml_cuda_mul_mat_q8_0_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_mul_mat_q8_0_f32_supported(src0, src1, dst));
    if (src0->type == GGML_TYPE_BF16) {
        qwen4_hc_mul_mat_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_BF16>(src0->data, (const float *) src1->data,
                (float *) dst->data, (int) src0->ne[0], (int) src0->ne[1], (int) src1->ne[1], ctx.stream());
    } else {
        qwen4_hc_mul_mat_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_Q8_0>(src0->data, (const float *) src1->data,
                (float *) dst->data, (int) src0->ne[0], (int) src0->ne[1], (int) src1->ne[1], ctx.stream());
    }
}

template <int T, ggml_type WT>
static void qwen4_hc_up_pre_launch(int grid, int block, size_t smem, cudaStream_t stream,
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, int T_run, float scale, block_q8_1 * mixed_q8_1) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_up_pre_launch<T - 1, WT>(grid, block, smem, stream, w, lo, xn, mixed, n_lo, n_embd, hc, T_run, scale, mixed_q8_1);
            return;
        }
    }
    qwen4_hc_up_pre_q8_0<T, 0, WT><<<grid, block, smem, stream>>>(w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
}

// one token: the kernel with nb = n_lo / QK8_0 known at compile time (NB down to 1), the generic one past the bound
template <int NB, ggml_type WT>
static void qwen4_hc_up_pre_launch_1(int grid, int block, size_t smem, cudaStream_t stream,
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    if constexpr (NB > 1) {
        if (n_lo / QK8_0 < NB) {
            qwen4_hc_up_pre_launch_1<NB - 1, WT>(grid, block, smem, stream, w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
            return;
        }
    }
    if (n_lo / QK8_0 == NB) {
        qwen4_hc_up_pre_q8_0<1, NB, WT><<<grid, block, smem, stream>>>(w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
    } else {
        qwen4_hc_up_pre_q8_0<1, 0, WT><<<grid, block, smem, stream>>>(w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
    }
}

template <ggml_type WT>
static void qwen4_hc_up_pre_launch_t(int grid, int block, size_t smem, cudaStream_t stream,
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, int T, float scale, block_q8_1 * mixed_q8_1) {
    if (T == 1) {
        qwen4_hc_up_pre_launch_1<QWEN4_HC_K3_MAX_LO / QK8_0, WT>(grid, block, smem, stream, w, lo, xn, mixed, n_lo, n_embd, hc,
                scale, mixed_q8_1);
    } else {
        qwen4_hc_up_pre_launch<QWEN4_HC_MAX_TOKENS, WT>(grid, block, smem, stream, w, lo, xn, mixed, n_lo, n_embd, hc, T,
                scale, mixed_q8_1);
    }
}

static bool qwen4_hc_match_k3(const ggml_cgraph * cgraph, int i, qwen4_hc_span & span) {
    static const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
    const int out_k[] = { 1 };
    if (!qwen4_hc_collect(cgraph, i, ops, 2, span) || !qwen4_hc_span_fusable(cgraph, span, out_k, 1)) {
        return false;
    }
    const ggml_tensor * mm  = cgraph->nodes[span.idx[0]];
    const ggml_tensor * pre = cgraph->nodes[span.idx[1]];
    const ggml_tensor * lo  = mm->src[1];
    const ggml_tensor * xn  = pre->src[0];

    const int64_t n_embd = xn->ne[0];
    const int64_t hc     = xn->ne[1];
    const int64_t T      = xn->ne[2];

    // the fused kernel multiplies lo in f32, as the unfused product does when the graph forbids converting lo
    return qwen4_hc_view_base(pre->src[1]) == mm && ggml_is_contiguous(pre->src[1]) &&
        ggml_get_op_params_i32(pre, 1) != 0 && (ggml_prec) ggml_get_op_params_i32(mm, 3) == GGML_PREC_F32 &&
        qwen4_hc_weight_type(mm->src[0]->type) && ggml_is_contiguous(mm->src[0]) &&
        qwen4_hc_f32_cont(lo) && qwen4_hc_f32_cont(xn) && qwen4_hc_f32_cont(pre) && qwen4_hc_f32_cont(mm) &&
        hc >= 1 && hc <= 4 && T >= 1 && T <= QWEN4_HC_MAX_TOKENS && xn->ne[3] == 1 &&
        lo->ne[0] % QK8_0 == 0 && lo->ne[0] <= QWEN4_HC_K3_MAX_LO && ggml_nelements(lo) == lo->ne[0]*T &&
        mm->src[0]->ne[0] == lo->ne[0] && mm->src[0]->ne[1] == n_embd*hc &&
        ggml_nelements(pre) == n_embd*T;
}

// ---------------------------------------------------------------- entry

bool ggml_cuda_qwen4_hc_k1_at(const ggml_cgraph * cgraph, int i);

void ggml_cuda_qwen4_hc_alloc_deps(const ggml_cgraph * cgraph, void (*add)(void *, ggml_tensor *, ggml_tensor *), void * user) {
    static const bool tp_k1_deps = !getenv("GGML_TP_FUSE_K1_DEPS") || atoi(getenv("GGML_TP_FUSE_K1_DEPS")) != 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (tp_k1_deps && cgraph->nodes[i]->op == GGML_OP_TP_ADD_PEER && cgraph->nodes[i]->src[0] &&
                ggml_nrows(cgraph->nodes[i]->src[0]) <= QWEN4_HC_MAX_TOKENS) {
            int k1 = i + 1;
            while (k1 < cgraph->n_nodes && qwen4_hc_is_view(cgraph->nodes[k1])) {
                ++k1;
            }
            if (ggml_cuda_qwen4_hc_k1_at(cgraph, k1) && cgraph->nodes[k1 + 3]->src[0] == cgraph->nodes[i]) {
                // F3.4a: keep TP input/output alive across K1 outputs (post_n, mul_n) so ggml-alloc
                // does not alias them and block Tier 3.1 TP+K1+K2 fusion (58/96 -> 94/96).
                add(user, cgraph->nodes[i]->src[0], cgraph->nodes[k1 + 3]);
                add(user, cgraph->nodes[i]->src[0], cgraph->nodes[k1 + 5]);
                add(user, cgraph->nodes[i],         cgraph->nodes[k1 + 5]);
            }
        }
        qwen4_hc_span span;
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && qwen4_hc_match_k3(cgraph, i, span)) {
            ggml_tensor * mm  = cgraph->nodes[span.idx[0]];
            ggml_tensor * pre = cgraph->nodes[span.idx[1]];
            add(user, mm->src[1], pre);   // lo alive until pre: the fused kernel reads it while writing pre
        }
    }
}

// views write nothing: only K2's two real outputs enter the overlap check
static bool qwen4_hc_k2_ranges_ok(const ggml_cgraph * cgraph, int i, const qwen4_hc_span & span,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int)) {
    const int outputs[] = { span.idx[0], span.idx[3] };
    return check_ranges(cgraph, i, span.n_all, outputs, 2);
}

static void qwen4_hc_k2_launch(const ggml_cgraph * cgraph, const qwen4_hc_span & span, const half * xh, cudaStream_t stream) {
    ggml_tensor *       mm_a = cgraph->nodes[span.idx[0]];
    const ggml_tensor * mm_b = cgraph->nodes[span.idx[1]];
    const ggml_tensor * sc   = cgraph->nodes[span.idx[2]];
    ggml_tensor *       silu = cgraph->nodes[span.idx[3]];
    const ggml_tensor * x    = mm_a->src[1];
    qwen4_hc_down_inject_launch(mm_a->src[0]->type, mm_a->src[0]->data, mm_b->src[0]->data, xh,
            (float *) mm_a->data, (float *) silu->data, (int) x->ne[0], (int) mm_a->src[0]->ne[1], (int) mm_b->src[0]->ne[1],
            (int) x->ne[1], ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), stream);
}

// K1 at nodes i .. i + 5 (and K2 right after it when it matches). red: the block output is computed by K1 from the
// weighted reduction that produces it (its tensors given in red_ins, checked like the other inputs), nullptr: read.
// A workgroup per (stream, token) reads all of its stream's inputs before writing its stream's outputs: an output may
// alias the residual exactly (same layout: ggml-alloc gives the new residual the previous one's memory), whatever the
// number of tokens. Any other overlap refuses the fusion (the block output and the inject have another per-token
// layout, gamma is shared). Returns the nodes to skip after i, 0 if refused.
static int qwen4_hc_fuse_k1(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int),
        const qwen4_hc_reduction * red, const ggml_tensor * const * red_ins = nullptr, int n_red_ins = 0,
        const ggml_tensor * tp_node = nullptr, const ggml_cuda_tp_xargs * tpx = nullptr) {
    cudaStream_t stream = ctx.stream();
    const ggml_tensor * post_n = cgraph->nodes[i + 3];
    const ggml_tensor * mul_n  = cgraph->nodes[i + 5];
    std::vector<const ggml_tensor *> ins = { cgraph->nodes[i]->src[0], mul_n->src[1] };
    if (red) {
        ins.insert(ins.end(), red_ins, red_ins + n_red_ins);
    } else {
        ins.push_back(post_n->src[0]);
    }
    if (tpx) {
        // the exchange's input is read by K1's workgroups while others already write K1's outputs
        GGML_ASSERT(tp_node && !red);
        ins.push_back(tp_node->src[0]);
        const int hc_ = (int) post_n->src[1]->ne[1];
        const int ne0 = (int) post_n->src[1]->ne[0];
        if (post_n->src[0] != tp_node || hc_ < 1 || ne0 % (8 * hc_) != 0 || ne0 / hc_ / 8 > QWEN4_HC_K1_THREADS ||
                tp_node->src[0]->ne[0] != ne0 || ggml_nrows(tp_node->src[0]) != post_n->src[1]->ne[2] ||
                ((uintptr_t) tpx->self & 15) != 0 || ((uintptr_t) tpx->dst & 15) != 0) {
            return 0;
        }
    }
    const ggml_tensor * res    = post_n->src[1];
    const ggml_tensor * outs[2] = { post_n, mul_n };
    bool ok = !qwen4_hc_overlap(post_n, mul_n);
    for (const ggml_tensor * o : outs) {
        for (const ggml_tensor * in : ins) {
            ok = ok && (in == nullptr || !qwen4_hc_overlap(o, in));
        }
        ok = ok && (!qwen4_hc_overlap(o, res) ||
                    (o->data == res->data && ggml_nbytes(o) == ggml_nbytes(res) && ggml_is_contiguous(res) && ggml_is_contiguous(o)));
    }
    // 16-byte rows (qwen4_hc_ld4); the xh scratch comes from the pool, aligned
    const auto al16 = [](const void * p) { return ((uintptr_t) p & 15) == 0; };
    ok = ok && post_n->src[1]->ne[0] % 4 == 0 && al16(post_n->data) && al16(mul_n->data) && al16(post_n->src[1]->data) &&
         al16(mul_n->src[1]->data) && (red ? al16(red->experts) && (!red->sh || al16(red->sh)) : al16(post_n->src[0]->data));
    if (!ok) {
        return 0;
    }
    const ggml_tensor * sc1  = cgraph->nodes[i];
    const ggml_tensor * sc2  = cgraph->nodes[i + 2];
    ggml_tensor *       post = cgraph->nodes[i + 3];
    const ggml_tensor * rms  = cgraph->nodes[i + 4];
    ggml_tensor *       mul  = cgraph->nodes[i + 5];
    const ggml_tensor * residual = post->src[1];
    const int n_embd = (int) residual->ne[0];
    const int hc     = (int) residual->ne[1];
    const int T      = (int) residual->ne[2];
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));

    // K2 right after (views in between) on this xn: K1 also writes xn in f16 for it, no conversion launch
    int j = i + 6;
    while (j < cgraph->n_nodes && qwen4_hc_is_view(cgraph->nodes[j])) {
        ++j;
    }
    qwen4_hc_span span2;
    const bool with_k2 = j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_MUL_MAT &&
        qwen4_hc_match_k2(cgraph, j, span2) && qwen4_hc_view_base(cgraph->nodes[span2.idx[0]]->src[1]) == mul &&
        qwen4_hc_k2_ranges_ok(cgraph, j, span2, check_ranges);
    const bool k2_dp4a = with_k2 && qwen4_hc_dp4a_mode() >= 1 &&
        cgraph->nodes[span2.idx[0]]->src[0]->type == GGML_TYPE_Q8_0 && n_embd % QK8_1 == 0;
    if (tpx) {
        // only the single K1 + K2 kernel takes the exchange: anything else leaves the exchange to its own kernel
        if (!k2_dp4a || T > QWEN4_HC_MAX_TOKENS) {
            return 0;
        }
        const qwen4_hc_k1_args a1c = {};
        qwen4_hc_k1_args a1h = a1c;
        a1h.hc = hc;
        qwen4_hc_k2_args a2h = {};
        a2h.n_a = (int) cgraph->nodes[span2.idx[0]]->src[0]->ne[1];
        a2h.n_b = (int) cgraph->nodes[span2.idx[1]]->src[0]->ne[1];
        if (!qwen4_hc_k1_k2_dp4a_single(a1h, a2h, T)) {
            return 0;
        }
    }
    ggml_cuda_pool_alloc<half> xh(ctx.pool());
    ggml_cuda_pool_alloc<block_q8_1> xq8(ctx.pool());
    if (with_k2) {
        if (k2_dp4a) {
            xq8.alloc((size_t) T * hc * (n_embd / QK8_1));
        } else {
            xh.alloc((size_t) T * hc * n_embd);
        }
    }
    const qwen4_hc_k1_args a1 = {
            (const float *) residual->data, red ? nullptr : (const float *) post->src[0]->data, red ? *red : qwen4_hc_reduction(),
            (const float *) sc1->src[0]->data, (const float *) mul->src[1]->data,
            (float *) post->data, (float *) mul->data, (with_k2 && !k2_dp4a) ? xh.get() : nullptr, k2_dp4a ? xq8.get() : nullptr,
            n_embd, hc,
            ggml_get_op_params_f32(sc1, 0), ggml_get_op_params_f32(sc1, 1),
            ggml_get_op_params_f32(sc2, 0), ggml_get_op_params_f32(sc2, 1), eps };
    if (with_k2) {   // K1 and K2 in one kernel
        ggml_tensor *       mm_a = cgraph->nodes[span2.idx[0]];
        const ggml_tensor * mm_b = cgraph->nodes[span2.idx[1]];
        const ggml_tensor * sc   = cgraph->nodes[span2.idx[2]];
        ggml_tensor *       silu = cgraph->nodes[span2.idx[3]];
        const ggml_tensor * x    = mm_a->src[1];
        const qwen4_hc_k2_args a2 = { mm_a->src[0]->data, mm_b->src[0]->data,
            k2_dp4a ? nullptr : xh.get(), k2_dp4a ? xq8.get() : nullptr,
            (float *) mm_a->data, (float *) silu->data, (int) x->ne[0], (int) mm_a->src[0]->ne[1],
            (int) mm_b->src[0]->ne[1], ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1) };
        if (k2_dp4a) {
            const bool k2_rep = qwen4_hc_tensor_repackable(mm_a->src[0]) && qwen4_hc_tensor_repackable(mm_b->src[0]) &&
                mm_a->src[0]->ne[0] % (16 * QK8_0) == 0 && mm_b->src[0]->ne[0] % (16 * QK8_0) == 0 &&
                qwen4_hc_ensure_repack_k2(ctx, mm_a->src[0]) && qwen4_hc_ensure_repack_k2(ctx, mm_b->src[0]);
            qwen4_hc_k1_k2_dp4a_launch<QWEN4_HC_MAX_TOKENS>(a1, a2, T, stream, tpx, k2_rep);
        } else if (mm_a->src[0]->type == GGML_TYPE_BF16) {
            qwen4_hc_k1_k2_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_BF16>(a1, a2, T, stream);
        } else {
            qwen4_hc_k1_k2_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_Q8_0>(a1, a2, T, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return (j - i) + span2.n_all - 1;
    }
    qwen4_hc_combine_norm_f32<<<dim3(hc, T), QWEN4_HC_K1_THREADS, 0, stream>>>(a1);
    return 5;
}

int ggml_cuda_try_fuse_qwen4_hc(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int)) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_QWEN4_HC") != nullptr; // A/B against the unfused ops
    if (disabled) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    cudaStream_t stream = ctx.stream();

    if (node->op == GGML_OP_SCALE && qwen4_hc_match_k1(cgraph, i)) {
        return qwen4_hc_fuse_k1(ctx, cgraph, i, check_ranges, nullptr);
    }

    qwen4_hc_span span2;
    if (node->op == GGML_OP_MUL_MAT && qwen4_hc_match_k2(cgraph, i, span2) && qwen4_hc_k2_ranges_ok(cgraph, i, span2, check_ranges)) {
        ggml_tensor *       mm_a = cgraph->nodes[span2.idx[0]];
        const ggml_tensor * mm_b = cgraph->nodes[span2.idx[1]];
        const ggml_tensor * sc   = cgraph->nodes[span2.idx[2]];
        ggml_tensor *       silu = cgraph->nodes[span2.idx[3]];
        const ggml_tensor * x    = mm_a->src[1];
        if (qwen4_hc_dp4a_mode() >= 1 && mm_a->src[0]->type == GGML_TYPE_Q8_0 && ((int) x->ne[0]) % QK8_1 == 0) {
            const bool k2_rep = qwen4_hc_tensor_repackable(mm_a->src[0]) && qwen4_hc_tensor_repackable(mm_b->src[0]) &&
                mm_a->src[0]->ne[0] % (16 * QK8_0) == 0 && mm_b->src[0]->ne[0] % (16 * QK8_0) == 0 &&
                qwen4_hc_ensure_repack_k2(ctx, mm_a->src[0]) && qwen4_hc_ensure_repack_k2(ctx, mm_b->src[0]);
            const int n_blk = (int) (ggml_nelements(x) / QK8_1);
            ggml_cuda_pool_alloc<block_q8_1> xq8(ctx.pool(), (size_t) n_blk);
            qwen4_hc_to_q8_1<<<n_blk, QK8_1, 0, stream>>>((const float *) x->data, xq8.get(), n_blk);
            qwen4_hc_down_inject_dp4a_launch<QWEN4_HC_MAX_TOKENS>(mm_a->src[0]->data, mm_b->src[0]->data, xq8.get(),
                    (float *) mm_a->data, (float *) silu->data, (int) x->ne[0], (int) mm_a->src[0]->ne[1],
                    (int) mm_b->src[0]->ne[1], (int) x->ne[1], ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), stream, k2_rep);
        } else {
            ggml_cuda_pool_alloc<half> xh(ctx.pool(), (size_t) ggml_nelements(x));
            qwen4_hc_to_f16_launch((const float *) x->data, xh.get(), (int) ggml_nelements(x), stream);
            qwen4_hc_k2_launch(cgraph, span2, xh.get(), stream);
        }
        return span2.n_all - 1;
    }

    qwen4_hc_span span3;
    if (node->op == GGML_OP_MUL_MAT && qwen4_hc_match_k3(cgraph, i, span3)) {
        const ggml_tensor * mm  = cgraph->nodes[span3.idx[0]];
        ggml_tensor *       pre = cgraph->nodes[span3.idx[1]];
        const ggml_tensor * lo  = mm->src[1];
        const ggml_tensor * xn  = pre->src[0];
        // the kernel reads the weights, lo (every workgroup, into shared memory) and xn. ggml-alloc may
        // give the output the memory of lo, dead once the product read it: lo is then copied first (two
        // launches, against three unfused), so the fusion no longer depends on the placement. An
        // overlap with xn refuses it.
        if (qwen4_hc_overlap(pre, xn) || !ggml_is_contiguous(lo)) {
            return 0;
        }
        GGML_UNUSED(check_ranges);
        ggml_cuda_pool_alloc<float> lo_copy(ctx.pool());
        const float * lo_d = (const float *) lo->data;
        if (qwen4_hc_overlap(pre, lo)) {
            lo_copy.alloc(ggml_nelements(lo));
            CUDA_CHECK(cudaMemcpyAsync(lo_copy.get(), lo->data, ggml_nbytes(lo), cudaMemcpyDeviceToDevice, stream));
            lo_d = lo_copy.get();
        }
        const int n_lo   = (int) lo->ne[0];
        const int n_embd = (int) xn->ne[0];
        const int hc     = (int) xn->ne[1];
        const int T      = (int) xn->ne[2];
        // the q8_1 of the output too when the next quantized product reads it: QK8_1 warps per workgroup, the
        // outputs of a workgroup quantized together at the end
        block_q8_1 * q8_1 = n_embd % QK8_1 == 0 ? (block_q8_1 *) ggml_cuda_q8_1_produce(ctx, cgraph, span3.idx[1]) : nullptr;
        const int warps = q8_1 ? QK8_1 : QWEN4_HC_K3_THREADS / WARP_SIZE;
        const int grid = (n_embd + warps - 1) / warps;
        if (qwen4_hc_dp4a_mode() == 1 && mm->src[0]->type == GGML_TYPE_Q8_0 && n_lo % QK8_1 == 0) {
            if ((n_lo == 10 * QK8_1 || n_lo == 8 * QK8_1) && hc == 4 && n_embd % 32 == 0 && qwen4_hc_ensure_repack_k3(ctx, mm->src[0], n_embd, hc)) {
                if (n_lo == 8 * QK8_1) {
                    qwen4_hc_up_pre_dp4a_repack_launch<QWEN4_HC_MAX_TOKENS, 8>(n_embd, stream, mm->src[0]->data, lo_d,
                            (const float *) xn->data, (float *) pre->data, T, ggml_get_op_params_f32(pre, 0), q8_1);
                } else {
                    qwen4_hc_up_pre_dp4a_repack_launch<QWEN4_HC_MAX_TOKENS, 10>(n_embd, stream, mm->src[0]->data, lo_d,
                            (const float *) xn->data, (float *) pre->data, T, ggml_get_op_params_f32(pre, 0), q8_1);
                }
            } else {
                const size_t smem_dp4a = (size_t) T * ((q8_1 ? (size_t) QK8_1 * sizeof(float) : 0) + (size_t) (n_lo / QK8_1) * sizeof(block_q8_1));
                qwen4_hc_up_pre_dp4a_launch<QWEN4_HC_MAX_TOKENS>(grid, warps*WARP_SIZE, smem_dp4a, stream, mm->src[0]->data, lo_d,
                        (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T, ggml_get_op_params_f32(pre, 0), q8_1);
            }
        } else if (mm->src[0]->type == GGML_TYPE_BF16) {
            const size_t smem = (size_t) T * (n_lo + (q8_1 ? QK8_1 : 0)) * sizeof(float);
            qwen4_hc_up_pre_launch_t<GGML_TYPE_BF16>(grid, warps*WARP_SIZE, smem, stream, mm->src[0]->data, lo_d,
                    (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T, ggml_get_op_params_f32(pre, 0), q8_1);
        } else {
            const size_t smem = (size_t) T * (n_lo + (q8_1 ? QK8_1 : 0)) * sizeof(float);
            qwen4_hc_up_pre_launch_t<GGML_TYPE_Q8_0>(grid, warps*WARP_SIZE, smem, stream, mm->src[0]->data, lo_d,
                    (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T, ggml_get_op_params_f32(pre, 0), q8_1);
        }
        return span3.n_all - 1;
    }

    return 0;
}


// the tests of ggml_cuda_qwen4_hc_prepare_repack and qwen4_hc_ensure_repack_k2 on one weight
bool ggml_cuda_qwen4_hc_may_repack(const ggml_tensor * w) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_QWEN4_HC") != nullptr;
    return !disabled && (qwen4_hc_repack_mask() & 1) != 0 && qwen4_hc_dp4a_mode() >= 1 && qwen4_hc_tensor_repackable(w) &&
        w->ne[0] % (16 * QK8_0) == 0;
}

void ggml_cuda_qwen4_hc_prepare_repack(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_QWEN4_HC") != nullptr;
    if (disabled || !qwen4_hc_repack_enabled() || qwen4_hc_dp4a_mode() < 1) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT) {
            continue;
        }
        qwen4_hc_span span2;
        if (qwen4_hc_match_k2(cgraph, i, span2)) {
            const ggml_tensor * wa = cgraph->nodes[span2.idx[0]]->src[0];
            const ggml_tensor * wb = cgraph->nodes[span2.idx[1]]->src[0];
            if (wa->type == GGML_TYPE_Q8_0 && wb->type == GGML_TYPE_Q8_0 &&
                    qwen4_hc_tensor_repackable(wa) && qwen4_hc_tensor_repackable(wb) &&
                    wa->ne[0] % (16 * QK8_0) == 0 && wb->ne[0] % (16 * QK8_0) == 0) {
                qwen4_hc_ensure_repack_k2(ctx, wa);
                qwen4_hc_ensure_repack_k2(ctx, wb);
            }
            continue;
        }
        qwen4_hc_span span3;
        if (qwen4_hc_dp4a_mode() == 1 && qwen4_hc_match_k3(cgraph, i, span3)) {
            const ggml_tensor * mm  = cgraph->nodes[span3.idx[0]];
            const ggml_tensor * pre = cgraph->nodes[span3.idx[1]];
            const ggml_tensor * xn  = pre->src[0];
            qwen4_hc_ensure_repack_k3(ctx, mm->src[0], (int) xn->ne[0], (int) xn->ne[1]);
        }
    }
}

bool ggml_cuda_qwen4_hc_k1_at(const ggml_cgraph * cgraph, int i) {
    return i + 5 < cgraph->n_nodes && cgraph->nodes[i]->op == GGML_OP_SCALE && qwen4_hc_match_k1(cgraph, i);
}

int ggml_cuda_qwen4_hc_fuse_tp_k1(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int)) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_QWEN4_HC") != nullptr;
    const ggml_tensor * tp = cgraph->nodes[i];
    if (disabled || tp->op != GGML_OP_TP_ADD_PEER) {
        return 0;
    }
    int k1 = i + 1;
    while (k1 < cgraph->n_nodes && qwen4_hc_is_view(cgraph->nodes[k1])) {
        ++k1;
    }
    if (!ggml_cuda_qwen4_hc_k1_at(cgraph, k1) || cgraph->nodes[k1 + 3]->src[0] != tp) {
        return 0;
    }
    ggml_cuda_tp_xargs x;
    if (!ggml_cuda_tp_fusable(ctx, tp, &x)) {
        return 0;
    }
    const int skip = qwen4_hc_fuse_k1(ctx, cgraph, k1, check_ranges, nullptr, nullptr, 0, tp, &x);
    return skip > 0 ? (k1 - i) + skip : 0;
}

int ggml_cuda_qwen4_hc_fuse_reduction_k1(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int start, int k1,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int),
        const ggml_tensor * experts, const ggml_tensor * expert_scale, const ggml_tensor * weights,
        const ggml_tensor * sh, const ggml_tensor * sh_logit) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_QWEN4_HC") != nullptr || getenv("GGML_CUDA_DISABLE_REDUCE_K1") != nullptr;
    if (disabled || experts->ne[1] > QWEN4_HC_RED_MAX_EXPERTS || !ggml_cuda_qwen4_hc_k1_at(cgraph, k1) ||
            cgraph->nodes[k1 + 3]->src[0] != cgraph->nodes[k1 - 1]) {
        return 0;
    }
    const ggml_tensor * block = cgraph->nodes[k1 - 1];
    if (experts->ne[0] != block->ne[0] || experts->ne[2] * experts->ne[3] != cgraph->nodes[k1 + 3]->ne[2]) {
        return 0;
    }
    // the block output is used by K1 only: nothing but K1's two outputs leaves the span
    const int count = k1 + 6 - start;
    if (count > 32) {
        return 0;
    }
    enum ggml_op ops[32];
    for (int k = 0; k < count; k++) {
        ops[k] = cgraph->nodes[start + k]->op;
    }
    const int outputs[2] = { k1 + 3, k1 + 5 };
    if (!ggml_can_fuse_subgraph(cgraph, start, count, ops, outputs, 2)) {
        return 0;
    }
    qwen4_hc_reduction red;
    red.experts = (const float *) experts->data;
    red.expert_scale = expert_scale ? (const float *) expert_scale->data : nullptr;
    red.weights = weights ? (const float *) weights->data : nullptr;
    red.sh = sh ? (const float *) sh->data : nullptr;
    red.sh_logit = sh_logit ? (const float *) sh_logit->data : nullptr;
    red.n_used = (int) experts->ne[1];
    const ggml_tensor * red_ins[5] = { experts, expert_scale, weights, sh, sh_logit };
    const int skip = qwen4_hc_fuse_k1(ctx, cgraph, k1, check_ranges, &red, red_ins, 5);
    return skip > 0 ? (k1 - start) + skip : 0;
}
