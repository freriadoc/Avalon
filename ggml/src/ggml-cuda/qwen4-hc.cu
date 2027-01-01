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
#include "hc-tiles.cuh"
#include "gdn-block.cuh"
#include "common.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <cmath>

#if defined(GGML_USE_HIP)
#include <hip/hip_ext.h>   // hipExtLaunchKernelGGL, hipExtAnyOrderLaunch (GGML_CUDA_HC_CHAIN)
#endif // defined(GGML_USE_HIP)

static constexpr int QWEN4_HC_MAX_TOKENS = 8;
static int qwen4_hc_rows() { return ggml_cuda_step_rows(4); }   // of the boundary on tiles

// a weight layout of the kernels below, not a type: a Q8_0 matrix in tiles (hc-tiles.cuh, NVIDIA). The same codes and
// scales: the same bits as from its rows in the unfused products, the same products summed in another order in K1K2 and K3
static constexpr ggml_type QWEN4_HC_TILES = GGML_TYPE_COUNT;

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
        residual->ne[3] == 1 && T >= 1 && T <= qwen4_hc_rows() &&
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

struct qwen4_hc_k2_args {
    const void * wa;
    const void * wb;
    const half * xh;
    float * out_a;
    float * out_b;
    int n_in, n_a, n_b;
    float s, b;
};

// the workgroup of an output row (QWEN4_HC_K2_WARPS warps, tid its thread), partial its shared memory
// (a row past the last, active false: the group only takes part in the block's barrier)
template <int T, ggml_type WT, int K2W = QWEN4_HC_K2_WARPS>
static __device__ __forceinline__ void qwen4_hc_down_inject_body(const qwen4_hc_k2_args & a, const int row_, const int tid,
        float (*partial)[T], const bool active = true) {
    int row = row_;
    if constexpr (WT == QWEN4_HC_TILES) {
        // W_b's rows by pairs j, j + 8 of a tile, which share their words: the pair in one workgroup
        const int d = row_ - a.n_a;
        row = d >= 0 ? a.n_a + ((d & ~15) | ((d & 15) >> 1) | ((d & 1) << 3)) : row_;
    }
    const int nb   = a.n_in / QK8_0;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const size_t rb = qwen4_hc_row_bytes<WT>(a.n_in);
    const char * wrow = row < a.n_a ? (const char *) a.wa + (size_t) row * rb : (const char *) a.wb + (size_t) (row - a.n_a) * rb;

    float acc[T] = { 0.0f };
    if constexpr (WT == GGML_TYPE_BF16) {
        // the 32 weights of a block (four 16-byte loads) times the f16 activations, in f32
        for (int ib = tid; active && ib < nb; ib += K2W*WARP_SIZE) {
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
    if constexpr (WT == QWEN4_HC_TILES) {
        // the loop below over the tiles of W_b, or of W_a (its rows padded to a multiple of 16)
        const bool in_a = row < a.n_a;
        const int  r = in_a ? row : row - a.n_a;
        const ggml_cuda_hc_tile_line l(in_a ? a.wa : a.wb, in_a ? (a.n_a + 15)/16*16 : a.n_b, nb, active ? r/16 : 0, r % 16);
        for (int ib = tid; active && ib < nb; ib += K2W*WARP_SIZE) {
            const float dw = l.scale(ib);
            uint32_t wi[QK8_0/4];
            l.block(ib, wi);
            half2 wh[QK8_0/2];
#pragma unroll
            for (int j = 0; j < QK8_0/4; ++j) {
                wh[2*j + 0] = make_half2(__int2half_rn((int8_t) wi[j]),         __int2half_rn((int8_t) (wi[j] >> 8)));
                wh[2*j + 1] = make_half2(__int2half_rn((int8_t) (wi[j] >> 16)), __int2half_rn((int8_t) (wi[j] >> 24)));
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
    }
    const block_q8_0 * w = (const block_q8_0 *) wrow;
    for (int ib = tid; WT == GGML_TYPE_Q8_0 && active && ib < nb; ib += K2W*WARP_SIZE) {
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
        for (int k = 0; k < K2W; ++k) {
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

// the same rows from W_b in tiles and W_a's tile (hc-tiles.cuh), two at a time: lines j and j + 8 of a tile share their
// words, so a thread takes half a block of both and reads no word twice. Pair p: the rows p and p + n_a/2 of W_a (hct_pack
// writes its second half as the lines 8.. too), then the n_b/2 pairs of W_b. 2*K2W warps a pair; the same products as above, summed in another order
template <int T, int K2W>
static __device__ __forceinline__ void qwen4_hc_down_inject_tiles_body(const qwen4_hc_k2_args & a, const int p, const int tid,
        float (*partial)[2][T], const bool active) {
    const int  warp = tid / WARP_SIZE, nb = a.n_in / QK8_0;
    const bool in_a = p < a.n_a/2;
    const int  d = in_a ? p : active ? p - a.n_a/2 : 0, r = in_a ? 0 : d / 8;
    const ggml_cuda_hc_tile_line l(in_a ? a.wa : a.wb, in_a ? (a.n_a + 15)/16*16 : a.n_b, nb, r, in_a ? p : d % 8);
    const int h = tid & 1;
    float acc[2][T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[0][t] = acc[1][t] = 0.0f;
    }
    for (int ib = tid >> 1; active && ib < nb; ib += K2W*WARP_SIZE) {
        const half s0 = l.s[(size_t) ib*16], s1 = l.s[(size_t) ib*16 + 8];
        uint2 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            v[u] = ((const uint2 *) &l.q[(size_t) ib*32 + u])[h];
        }
        int4 x[T][2];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 * xb = (const int4 *) (a.xh + (size_t) t*a.n_in + ib*QK8_0 + h*(QK8_0/2));
            x[t][0] = xb[0];
            x[t][1] = xb[1];
        }
        half2 w[2][8];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint32_t c = m ? v[u].y : v[u].x;
                w[0][4*m + u] = make_half2(__int2half_rn((int8_t) c),         __int2half_rn((int8_t) (c >> 8)));
                w[1][4*m + u] = make_half2(__int2half_rn((int8_t) (c >> 16)), __int2half_rn((int8_t) (c >> 24)));
            }
        }
        const float d0 = __half2float(s0), d1 = __half2float(s1);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s[2] = { 0.0f, 0.0f };
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int vv[4] = { x[t][m].x, x[t][m].y, x[t][m].z, x[t][m].w };
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    half2 xv;
                    memcpy(&xv, &vv[u], 4);
                    s[0] = qwen4_hc_dot2(w[0][4*m + u], xv, s[0]);
                    s[1] = qwen4_hc_dot2(w[1][4*m + u], xv, s[1]);
                }
            }
            acc[0][t] += d0*s[0];
            acc[1][t] += d1*s[1];
        }
    }
    // both rows' sums in one reduction: the first exchange leaves row h to the lanes of parity h
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[h][t] + __shfl_xor_sync(0xffffffff, acc[1 - h][t], 1, WARP_SIZE);
#pragma unroll
        for (int o = 2; o < WARP_SIZE; o <<= 1) {
            v += __shfl_xor_sync(0xffffffff, v, o, WARP_SIZE);
        }
        if (tid % WARP_SIZE < 2) {
            partial[warp][h][t] = v;
        }
    }
    __syncthreads();
    if (active && tid < 2*T) {
        const int t = tid >> 1, k = tid & 1;
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < 2*K2W; ++i) {
            v += partial[i][k][t];
        }
        if (!in_a) {
            const float y = v * a.s + a.b;
            a.out_b[(size_t) t*a.n_b + r*16 + d % 8 + 8*k] = y / (1.0f + expf(-y));
        } else {
            a.out_a[(size_t) t*a.n_a + p + k*(a.n_a/2)] = v;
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
    qwen4_hc_down_inject_body<T, WT>({ wa, wb, xh, out_a, out_b, n_in, n_a, n_b, s, b }, blockIdx.x, threadIdx.x, partial);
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
// K2W: the warps of a K2 row in the fused kernel (8 by default on NVIDIA, GGML_CUDA_HC_K2W): 4 rows a workgroup instead of
// 8, ~74 workgroups instead of 37 for Qwen4's ~296 rows (the RTX 3090's 82 SMs filled); the row's sum in another order)
template <int K2W> static constexpr __host__ __device__ int qwen4_hc_k12_rows() { return QWEN4_HC_K1_THREADS / (K2W*WARP_SIZE); }

static __device__ __align__(256) unsigned g_qwen4_hc_k12[128];   // K1 done [0], finished [64]

template <int T, ggml_type WT, int K2W = QWEN4_HC_K2_WARPS>
__launch_bounds__(QWEN4_HC_K1_THREADS, 1)
static __global__ void qwen4_hc_k1_k2(const qwen4_hc_k1_args a1, const qwen4_hc_k2_args a2) {
    constexpr int K12R = qwen4_hc_k12_rows<K2W>();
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
        if constexpr (WT == QWEN4_HC_TILES) {   // K12R / 2 pairs of rows
            __shared__ float partial2[K12R/2][2*K2W][2][T];
            const int g = threadIdx.x / (2*K2W*WARP_SIZE), p = ((int) blockIdx.x - n_k1) * (K12R/2) + g;
            qwen4_hc_down_inject_tiles_body<T, K2W>(a2, p, threadIdx.x % (2*K2W*WARP_SIZE), partial2[g], p < (a2.n_a + a2.n_b)/2);
        } else {
        __shared__ float partial[K12R][K2W][T];
        const int g   = threadIdx.x / (K2W*WARP_SIZE);
        const int row = ((int) blockIdx.x - n_k1) * K12R + g;
        qwen4_hc_down_inject_body<T, WT, K2W>(a2, row, threadIdx.x % (K2W*WARP_SIZE), partial[g], row < a2.n_a + a2.n_b);
        }
    }
    if (threadIdx.x == 0 && atomicAdd(&g_qwen4_hc_k12[64], 1u) == gridDim.x - 1) {
        g_qwen4_hc_k12[0]  = 0;
        g_qwen4_hc_k12[64] = 0;
        __threadfence();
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
    // GGML_CUDA_HC_K2W: the warps of a K2 row, 8 by default on NVIDIA (21 Dec., Fred: RTX 3090, Qwen4-35B-A3B IQ4K + MTP, the
    // short step -1.25 / -2.0 % in two B V V B), 4 elsewhere (HIP: TEST, the RX 7900 XT's 84 CUs)
    static const int k2w = getenv("GGML_CUDA_HC_K2W") ? atoi(getenv("GGML_CUDA_HC_K2W")) :
#if defined(GGML_USE_HIP)
        QWEN4_HC_K2_WARPS;
#else
        8;
#endif // defined(GGML_USE_HIP)
    if constexpr (WT == QWEN4_HC_TILES) {
        const int n_p = (a2.n_a + a2.n_b)/2;
        if (k2w == 8) {
            constexpr int p8 = qwen4_hc_k12_rows<8>()/2;
            qwen4_hc_k1_k2<T, WT, 8><<<a1.hc*T + (n_p + p8 - 1) / p8, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2);
        } else {
            constexpr int p4 = QWEN4_HC_K12_ROWS/2;
            qwen4_hc_k1_k2<T, WT><<<a1.hc*T + (n_p + p4 - 1) / p4, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2);
        }
        return;
    }
    if (k2w == 8) {
        constexpr int r8 = qwen4_hc_k12_rows<8>();
        qwen4_hc_k1_k2<T, WT, 8><<<a1.hc*T + (a2.n_a + a2.n_b + r8 - 1) / r8, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2);
        return;
    }
    const int k2_blocks = (a2.n_a + a2.n_b + QWEN4_HC_K12_ROWS - 1) / QWEN4_HC_K12_ROWS;
    qwen4_hc_k1_k2<T, WT><<<a1.hc*T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2);
}

#if defined(GGML_USE_HIP)
// GGML_CUDA_HC_CHAIN=1 (HIP): the K3 that follows a fused K1K2 of several tokens (views only in between) is launched
// without the AQL barrier (hipExtAnyOrderLaunch) and waits in the device for K1K2's last workgroup. On RDNA2 a launch
// behind the barrier starts ~4 us after the previous kernel ends, ~12 us after a wide kernel of 15 - 20 us (K1K2 with
// BF16 weights); without the barrier, under 1 us (standalone bench). Like K1K2's own counters: one pair at a time per
// device. g_qwen4_hc_k12[96]: K1K2 done, raised by its last workgroup, lowered by K3's; [112]: K3's workgroups finished

// qwen4_hc_k1_k2 whose last workgroup also raises the flag (the same text otherwise; a kernel of its own leaves
// qwen4_hc_k1_k2 as it is)
template <int T, ggml_type WT>
__launch_bounds__(QWEN4_HC_K1_THREADS, 1)
static __global__ void qwen4_hc_k1_k2_sig(const qwen4_hc_k1_args a1, const qwen4_hc_k2_args a2) {
    const int n_k1 = a1.hc * T;
    if (threadIdx.x == 0) {
        // a flag left raised (a K3 that never ran) must not let this pair's K3 through: every workgroup lowers it on
        // entry, and the raise comes after the last one has ended
        __hip_atomic_store(&g_qwen4_hc_k12[96], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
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
        ggml_cuda_fence_release_device();
        __syncthreads();   // every output of the workgroup is written before it counts itself finished
    }
    if (threadIdx.x == 0 && atomicAdd(&g_qwen4_hc_k12[64], 1u) == gridDim.x - 1) {
        g_qwen4_hc_k12[0]  = 0;
        g_qwen4_hc_k12[64] = 0;
        __hip_atomic_store(&g_qwen4_hc_k12[96], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
    }
}

template <int T, ggml_type WT>
static void qwen4_hc_k1_k2_sig_launch(const qwen4_hc_k1_args & a1, const qwen4_hc_k2_args & a2, int T_run, cudaStream_t stream) {
    if constexpr (T > 2) {
        if (T_run < T) {
            qwen4_hc_k1_k2_sig_launch<T - 1, WT>(a1, a2, T_run, stream);
            return;
        }
    }
    const int k2_blocks = (a2.n_a + a2.n_b + QWEN4_HC_K12_ROWS - 1) / QWEN4_HC_K12_ROWS;
    qwen4_hc_k1_k2_sig<T, WT><<<a1.hc*T + k2_blocks, QWEN4_HC_K1_THREADS, 0, stream>>>(a1, a2);
}

// a flag nobody took (not expected: see qwen4_hc_fuse_k1)
static __global__ void qwen4_hc_chain_reset() {
    g_qwen4_hc_k12[96]  = 0;
    g_qwen4_hc_k12[112] = 0;
}

// the K3 node the last K1K2 launched raises its flag for (k3 < 0: none), and the stream of that launch
struct qwen4_hc_chain_mark {
    const ggml_cgraph * cgraph;
    int k3;
    cudaStream_t stream;
    hipGraphNode_t tail;      // the capture's last node once K1K2 is launched (nullptr outside a capture)
    unsigned long long id;    // that capture
};
static thread_local qwen4_hc_chain_mark g_qwen4_hc_chain = { nullptr, -1, nullptr, nullptr, 0 };

// a raised flag whose K3 was not the next node this file was asked about (not expected: K1K2 raises it only for a K3 matched
// with the conditions of its launch site; another fusion took the node first). Lowered at once, on K1K2's stream, or a
// later chained K3 would not wait. The line must not appear: a pass that printed it is not a valid measurement.
static void qwen4_hc_chain_drop(const char * why) {
    if (g_qwen4_hc_chain.k3 < 0) {
        return;
    }
    GGML_LOG_ERROR("%s: GGML_CUDA_HC_CHAIN: the K3 of node %d was not launched (%s), flag lowered\n", __func__, g_qwen4_hc_chain.k3, why);
    qwen4_hc_chain_reset<<<1, 1, 0, g_qwen4_hc_chain.stream>>>();
    g_qwen4_hc_chain.k3 = -1;
}
#endif // defined(GGML_USE_HIP)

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
#if !defined(GGML_USE_HIP)
    if (ggml_cuda_hc_tiles_kind(src0) == 1) {
        qwen4_hc_down_inject_launch<QWEN4_HC_MAX_TOKENS, QWEN4_HC_TILES>(src0->data, nullptr, xh.get(), (float *) dst->data, nullptr,
                n, (int) src0->ne[1], 0, T, 1.0f, 0.0f, ctx.stream());
        return;
    }
#endif // !defined(GGML_USE_HIP)
    const ggml_cuda_hc_tiles_plain w0(ctx, src0);
    qwen4_hc_down_inject_launch(src0->type, w0.w->data, nullptr, xh.get(),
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
        x->ne[1] >= 1 && x->ne[1] <= qwen4_hc_rows() && x->ne[0] % QK8_0 == 0 &&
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
        const char * wrow, int nb_rt, const float * x, int k, float * acc, const ggml_cuda_hc_tile_line * tl = nullptr) {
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
        float dw;
        int   wi;
        if constexpr (WT == QWEN4_HC_TILES) {
            dw = tl->scale(ib);
            wi = (int) ((tl->codes(ib, 2*k) & 0xffffu) | (tl->codes(ib, 2*k + 1) << 16));
        } else {
            dw = __half2float(wr[ib].d);
            wi = get_int_b2(wr[ib].qs, k);
        }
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

// the gated means of a workgroup's channels from W_u in tiles: channels e and e + 2 of stream c are lines j and j + 8 of a
// tile, in the same words. A warp takes both (the first half of the warps works): lanes 8c - 8c + 7 stream c, a lane whole
// uint4 (eight codes of each row), nb/2 of them. out: smem past lo, [t][channel of the workgroup]
template <int T>
static __device__ __forceinline__ void qwen4_hc_up_tiles(const qwen4_hc_k3_args & a, const int bx, const float * lo, float * out) {
    const int nb = a.n_lo / QK8_0, warps = blockDim.x / WARP_SIZE, w = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE, c = lane >> 3, k = lane & 7;
    const int e0 = (w >> 1)*4 + (w & 1), e = bx*warps + e0;   // and e0 + 2
    if (e0 + 2 >= warps || e >= a.n_embd) {
        return;
    }
    // xn before the dot and every weight at once up to 2 tokens; past that the 64 registers do not hold them (sm_86)
    constexpr bool early = T <= 2;
    constexpr int  n_ur  = early ? 5 : 1;
    float xv[T];
#pragma unroll
    for (int t = 0; early && t < T; ++t) {
        xv[t] = k < 2 ? a.xn[((size_t) t*a.hc + c)*a.n_embd + e + 2*k] : 0.0f;
    }
    const ggml_cuda_hc_tile_line l(a.w, a.hc*a.n_embd, nb, e >> 2, 4*(e & 1) + c);
    float acc[2][T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[0][t] = acc[1][t] = 0.0f;
    }
    const int u = k & 3, f = k >> 2;
#pragma unroll n_ur
    for (int i = f; i < nb; i += 2) {
        const uint4 q = l.q[(size_t) i*32 + u];
        const float d0 = __half2float(l.s[(size_t) i*16]), d1 = __half2float(l.s[(size_t) i*16 + 8]);
        // lanes 4 - 7 take the words in the order 1 0 3 2: no bank conflict on lo
        const uint32_t v[4] = { f ? q.y : q.x, f ? q.x : q.y, f ? q.w : q.z, f ? q.z : q.w };
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float2 y = *(const float2 *) &lo[t*a.n_lo + i*QK8_0 + 8*(m ^ f) + 2*u];
                s0 += (float) (int8_t) (v[m])       * y.x + (float) (int8_t) (v[m] >> 8)  * y.y;
                s1 += (float) (int8_t) (v[m] >> 16) * y.x + (float) (int8_t) (v[m] >> 24) * y.y;
            }
            acc[0][t] += d0*s0;
            acc[1][t] += d1*s1;
        }
    }
    // both channels in one reduction: the first exchange leaves channel e + 2n to the lanes of parity n
    const int n = k & 1;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float g = acc[n][t] + __shfl_xor_sync(0xffffffff, acc[1 - n][t], 1, WARP_SIZE);
        g += __shfl_xor_sync(0xffffffff, g, 2, WARP_SIZE);
        g += __shfl_xor_sync(0xffffffff, g, 4, WARP_SIZE);
        float m = k < 2 ? (early ? xv[t] : a.xn[((size_t) t*a.hc + c)*a.n_embd + e + 2*n]) / (1.0f + expf(-g)) : 0.0f;
        m += __shfl_xor_sync(0xffffffff, m, 8, WARP_SIZE);
        m += __shfl_xor_sync(0xffffffff, m, 16, WARP_SIZE);
        if (lane < 2) {
            a.mixed[(size_t) t*a.n_embd + e + 2*n] = a.scale * m;
            if (a.mixed_q8_1) {
                out[t*QK8_1 + e0 + 2*n] = a.scale * m;
            }
        }
    }
}

// workgroup bx (blockDim.x threads), smem its shared memory
template <int T, int NB = 0, ggml_type WT = GGML_TYPE_Q8_0>
static __device__ __forceinline__ void qwen4_hc_up_pre_body(const qwen4_hc_k3_args & a, const int bx, float * smem) {
    const int n_lo = a.n_lo, n_embd = a.n_embd, hc = a.hc;
    const int nb = n_lo / QK8_0;
    const int e = bx * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int c = lane >> 3;
    const int k = lane & 7;
    // xn read before lo's copy: its latency under the copy and the dot rather than one per token after it (21 Dec.: RTX
    // 3090, up_pre alone, L2 flushed, with the loop at one token: 8.29 / 8.93 / 11.17 -> 7.01 / 8.29 / 10.50 us at 1 / 3 / 5)
    // (up to 7 tokens: at 8 the 64 registers of the bound no longer hold them, 8 bytes of stack on sm_86; read late there)
    constexpr bool xn_early = T <= 7;
    float xv[T];
#pragma unroll
    for (int t = 0; WT != QWEN4_HC_TILES && t < T; ++t) {
        xv[t] = (xn_early && e < n_embd && c < hc && k == 0) ? a.xn[((size_t) t*hc + c) * n_embd + e] : 0.0f;
    }
    qwen4_hc_load_shared<T*QWEN4_HC_K3_MAX_LO>(a.lo, T*n_lo, smem);
    __syncthreads();

    if constexpr (WT == QWEN4_HC_TILES) {
        qwen4_hc_up_tiles<T>(a, bx, smem, smem + T*n_lo);
    } else if (e < n_embd) {
        float acc[T];
        qwen4_hc_row_q8_0_f32<T, NB, WT>((const char *) a.w + ((size_t) (e + min(c, hc - 1)*n_embd)) * qwen4_hc_row_bytes<WT>(n_lo),
                nb, smem, k, acc);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float m = (c < hc && k == 0) ? (xn_early ? xv[t] : a.xn[((size_t) t*hc + c) * n_embd + e]) / (1.0f + expf(-acc[t])) : 0.0f;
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

#if defined(GGML_USE_HIP)
// K3 behind a K1K2 that raises the flag: waits for it (launched without the barrier, it may start before K1K2 ends), the
// same body, then its last workgroup lowers the flag
template <int T, ggml_type WT>
static __global__ void __launch_bounds__(1024, 1) qwen4_hc_up_pre_chained(
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, float scale, block_q8_1 * mixed_q8_1) {
    if (threadIdx.x == 0) {
        while (ggml_cuda_load_relaxed_device(&g_qwen4_hc_k12[96]) == 0) {
            ggml_cuda_poll_pause();
        }
    }
    __syncthreads();
    ggml_cuda_fence_acquire_device();
    extern __shared__ float qwen4_hc_k3c_smem[];
    // NB = -1: the generic body like 0, as an instance of its own (sharing 0's moves the blocks of qwen4_hc_up_pre_q8_0)
    qwen4_hc_up_pre_body<T, -1, WT>({ w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1 }, blockIdx.x, qwen4_hc_k3c_smem);
    ggml_cuda_fence_release_device();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(&g_qwen4_hc_k12[112], 1u) == gridDim.x - 1) {
        g_qwen4_hc_k12[112] = 0;
        __hip_atomic_store(&g_qwen4_hc_k12[96], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
    }
}

// any_order: nothing was put on the stream between K1K2 and this launch
template <int T, ggml_type WT>
static void qwen4_hc_up_pre_chained_launch(int grid, int block, size_t smem, cudaStream_t stream, bool any_order,
        const void * w, const float * lo, const float * xn, float * mixed,
        int n_lo, int n_embd, int hc, int T_run, float scale, block_q8_1 * mixed_q8_1) {
    if constexpr (T > 2) {
        if (T_run < T) {
            qwen4_hc_up_pre_chained_launch<T - 1, WT>(grid, block, smem, stream, any_order, w, lo, xn, mixed, n_lo, n_embd, hc, T_run,
                    scale, mixed_q8_1);
            return;
        }
    }
    if (any_order) {
        ggml_cuda_ao_note(reinterpret_cast<const void *>(&qwen4_hc_up_pre_chained<T, WT>), (unsigned) grid);
    }
    hipExtLaunchKernelGGL(qwen4_hc_up_pre_chained<T, WT>, dim3(grid), dim3(block), (uint32_t) smem, stream, nullptr, nullptr,
            any_order ? hipExtAnyOrderLaunch : 0, w, lo, xn, mixed, n_lo, n_embd, hc, scale, mixed_q8_1);
}
#endif // defined(GGML_USE_HIP)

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
    if constexpr (WT == QWEN4_HC_TILES) {   // an up matrix: 4 streams of nrows / 4 channels
        const int rr = min(row, nrows - 1), c = rr / (nrows/4), e = rr % (nrows/4);
        const ggml_cuda_hc_tile_line l(w, nrows, nb, e >> 2, 4*(e & 3) + c);
        qwen4_hc_row_q8_0_f32<T, 0, WT>(nullptr, nb, qwen4_hc_mm_smem, lane & 7, acc, &l);
    } else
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
#if !defined(GGML_USE_HIP)
    } else if (ggml_cuda_hc_tiles_kind(src0) == 2) {
        qwen4_hc_mul_mat_launch<QWEN4_HC_MAX_TOKENS, QWEN4_HC_TILES>(src0->data, (const float *) src1->data,
                (float *) dst->data, (int) src0->ne[0], (int) src0->ne[1], (int) src1->ne[1], ctx.stream());
#endif // !defined(GGML_USE_HIP)
    } else {
        const ggml_cuda_hc_tiles_plain w0(ctx, src0);
        qwen4_hc_mul_mat_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_Q8_0>(w0.w->data, (const float *) src1->data,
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
    // one token: the loop unrolled whole (NB) on AMD; on NVIDIA the loop by 2 as above (RTX 3090: 8.29 -> 7.01 us with xn early)
#if defined(GGML_USE_HIP)
    constexpr bool nb_known = true;
#else
    constexpr bool nb_known = false;
#endif // defined(GGML_USE_HIP)
    if (T == 1 && nb_known) {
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
        hc >= 1 && hc <= 4 && T >= 1 && T <= qwen4_hc_rows() && xn->ne[3] == 1 &&
        lo->ne[0] % QK8_0 == 0 && lo->ne[0] <= QWEN4_HC_K3_MAX_LO && ggml_nelements(lo) == lo->ne[0]*T &&
        mm->src[0]->ne[0] == lo->ne[0] && mm->src[0]->ne[1] == n_embd*hc &&
        ggml_nelements(pre) == n_embd*T;
}

// ---------------------------------------------------------------- the whole boundary on tiles (hc-tiles.cu)

// K1 at i, K2 and K3 after it, only views in between, nothing but the new residual, the inject and the mixed rows (and
// views of them) read after the run. Fills the spans, returns the run's last node, -1 if it does not match. norm: the place of
// K1's norm after i ; 0: nothing to combine before it (the first layer, the one that adds the per-layer embedding)
static int qwen4_hc_tiles_match(const ggml_cgraph * cgraph, int i, qwen4_hc_span & span2, qwen4_hc_span & span3, int norm = 4,
        const int min_t = ggml_cuda_hc_tiles_min()) {
    const ggml_tensor * post = norm > 0 ? cgraph->nodes[i + 3] : cgraph->nodes[i]->src[0];
    const ggml_tensor * mul  = cgraph->nodes[i + norm + 1];
    if (min_t == 0 || post->ne[2] < min_t) {
        return -1;
    }
    int j = i + norm + 2;
    while (j < cgraph->n_nodes && qwen4_hc_is_view(cgraph->nodes[j])) {
        ++j;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !qwen4_hc_match_k2(cgraph, j, span2) ||
            qwen4_hc_view_base(cgraph->nodes[span2.idx[0]]->src[1]) != mul) {
        return -1;
    }
    int j3 = span2.all[span2.n_all - 1] + 1;
    while (j3 < cgraph->n_nodes && qwen4_hc_is_view(cgraph->nodes[j3])) {
        ++j3;
    }
    if (j3 >= cgraph->n_nodes || cgraph->nodes[j3]->op != GGML_OP_MUL_MAT || !qwen4_hc_match_k3(cgraph, j3, span3)) {
        return -1;
    }
    const ggml_tensor * mm_a = cgraph->nodes[span2.idx[0]];
    const ggml_tensor * silu = cgraph->nodes[span2.idx[3]];
    const ggml_tensor * up   = cgraph->nodes[span3.idx[0]];
    const ggml_tensor * pre  = cgraph->nodes[span3.idx[1]];
    const int last = span3.idx[1], count = last - i + 1;
    if (qwen4_hc_view_base(up->src[1]) != silu || qwen4_hc_view_base(pre->src[0]) != mul || mm_a->src[1]->ne[1] != post->ne[2] || count > 48) {
        return -1;
    }
    // xn, lo and the gate are never written: no reader outside, their views included
    int idxs[48], outputs[48], n_out = 0;
    enum ggml_op ops[48];
    if (norm > 0) {
        outputs[n_out++] = i + 3;
    }
    outputs[n_out++] = span2.idx[0];
    outputs[n_out++] = last;
    for (int k = 0; k < count; ++k) {
        const ggml_tensor * n = cgraph->nodes[i + k];
        idxs[k] = i + k;
        ops[k]  = n->op;
        if (qwen4_hc_is_view(n)) {
            const ggml_tensor * b = qwen4_hc_view_base(n);
            if (b == post || b == mm_a || b == pre) {
                outputs[n_out++] = i + k;
            }
        }
    }
    return ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, outputs, n_out) ? last : -1;
}

// the boundary at i; the caller checked K1's outputs against its inputs. Returns the nodes to skip after i, 0 if not launched
// the first dense product on tiles after node last, within a layer's block: the start of its weights for hct_up's end
static void qwen4_hc_tiles_next(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int last, ggml_cuda_hc_tiles_args & a) {
    for (int j = last + 1; j < cgraph->n_nodes && j < last + 128; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        size_t bytes = 0;
        if (n->op == GGML_OP_MUL_MAT_ID || n->op == GGML_OP_DSV4_HC_PRE) {
            return;   // the shared expert's: no gain, the routing already reads them while it waits
        }
        if (n->op == GGML_OP_MUL_MAT && (a.pf = ggml_cuda_dense_tiles_codes(ctx, n->src[0], bytes)) != nullptr) {
            a.pfb = std::min(bytes, (size_t) 3 << 20);
            static bool said = false;
            if (!said) {
                said = true;
                GGML_LOG_INFO("%s: %s, %zu KiB\n", __func__, n->src[0]->name, a.pfb >> 10);
            }
            return;
        }
    }
}

static int qwen4_hc_tiles_fuse(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i, const qwen4_hc_reduction * red) {
    qwen4_hc_span span2, span3;
    const int last = qwen4_hc_tiles_match(cgraph, i, span2, span3);
    if (last < 0) {
        return 0;
    }
    const ggml_tensor * sc1  = cgraph->nodes[i];
    const ggml_tensor * sc2  = cgraph->nodes[i + 2];
    ggml_tensor *       post = cgraph->nodes[i + 3];
    const ggml_tensor * mul  = cgraph->nodes[i + 5];
    ggml_tensor *       mm_a = cgraph->nodes[span2.idx[0]];
    const ggml_tensor * mm_b = cgraph->nodes[span2.idx[1]];
    const ggml_tensor * sc   = cgraph->nodes[span2.idx[2]];
    ggml_tensor *       pre  = cgraph->nodes[span3.idx[1]];
    // the last kernel writes mixed and the inject while it reads the new residual and gamma
    if (qwen4_hc_overlap(pre, post) || qwen4_hc_overlap(pre, mul->src[1]) || qwen4_hc_overlap(mm_a, post) ||
            qwen4_hc_overlap(mm_a, mul->src[1]) || qwen4_hc_overlap(mm_a, pre)) {
        return 0;
    }
    ggml_cuda_hc_tiles_args a;
    a.residual = (const float *) post->src[1]->data;
    if (red) {
        a.experts = red->experts; a.expert_scale = red->expert_scale; a.weights = red->weights;
        a.sh = red->sh; a.sh_logit = red->sh_logit; a.n_used = red->n_used;
    } else {
        a.block = (const float *) post->src[0]->data;
    }
    a.inject = (const float *) sc1->src[0]->data;
    a.gamma  = (const float *) mul->src[1]->data;
    a.s1 = ggml_get_op_params_f32(sc1, 0); a.b1 = ggml_get_op_params_f32(sc1, 1);
    a.s2 = ggml_get_op_params_f32(sc2, 0); a.b2 = ggml_get_op_params_f32(sc2, 1);
    memcpy(&a.eps, cgraph->nodes[i + 4]->op_params, sizeof(float));
    a.lo_s = ggml_get_op_params_f32(sc, 0); a.lo_b = ggml_get_op_params_f32(sc, 1);
    a.pre_scale  = ggml_get_op_params_f32(pre, 0);
    a.w_inject   = mm_a->src[0];
    a.w_down     = mm_b->src[0];
    a.w_up       = cgraph->nodes[span3.idx[0]]->src[0];
    a.res_out    = (float *) post->data;
    a.inject_out = (float *) mm_a->data;
    a.mixed      = (float *) pre->data;
    a.T = (int) post->ne[2]; a.n_embd = (int) post->ne[0]; a.hc = (int) post->ne[1];
    if (!ggml_cuda_hc_tiles_ready(ctx.device, a)) {
        return 0;
    }
    // the q8_1 of mixed too when the next quantized product reads it (as K3 does): asked for once the launch is certain
    a.mixed_q8_1 = ggml_cuda_q8_1_produce(ctx, cgraph, last);
    qwen4_hc_tiles_next(ctx, cgraph, last, a);
    ggml_cuda_hc_tiles_launch(ctx, a);
    return last - i;
}

// the last mixer, from its norm: no combine before (the residual stays, read by the drafts) nor inject. The same kernels
static int qwen4_hc_tiles_fuse_head(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const ggml_op seq[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
    const int out_k[] = { 6 };
    qwen4_hc_span sp, span3;
    if (!qwen4_hc_collect(cgraph, i, seq, 7, sp) || !qwen4_hc_span_fusable(cgraph, sp, out_k, 1) || !qwen4_hc_match_k3(cgraph, sp.idx[5], span3)) {
        return 0;
    }
    const auto at = [&](int k) { return cgraph->nodes[sp.idx[k]]; };
    const ggml_tensor * norm = at(0), * x = norm->src[0], * mul = at(1), * down = at(2), * sc = at(3), * silu = at(4), * up = at(5);
    ggml_tensor * pre = at(6);
    if (mul->src[0] != norm || qwen4_hc_view_base(down->src[1]) != mul || sc->src[0] != down || silu->src[0] != sc || !qwen4_hc_is_unary(silu, GGML_UNARY_OP_SILU) ||
            qwen4_hc_view_base(up->src[1]) != silu || qwen4_hc_view_base(pre->src[0]) != mul || !qwen4_hc_f32_cont(x) || !qwen4_hc_f32_cont(mul->src[1]) ||
            x->ne[3] != 1 || mul->src[1]->ne[0] != x->ne[0] || ggml_nelements(mul->src[1]) != x->ne[0]*x->ne[1] || !qwen4_hc_f32_cont(pre) || qwen4_hc_overlap(pre, x) ||
            (ggml_prec) ggml_get_op_params_i32(down, 3) != GGML_PREC_F16) {
        return 0;
    }
    ggml_cuda_hc_tiles_args a;
    a.residual = a.block = a.inject = (const float *) x->data;   // plus its own values times 0
    a.gamma  = (const float *) mul->src[1]->data;
    memcpy(&a.eps, norm->op_params, sizeof(float));
    a.lo_s = ggml_get_op_params_f32(sc, 0); a.lo_b = ggml_get_op_params_f32(sc, 1);
    a.pre_scale = ggml_get_op_params_f32(pre, 0);
    a.w_down = down->src[0]; a.w_up = up->src[0];
    a.res_out = (float *) x->data;
    a.mixed   = (float *) pre->data;
    a.T = (int) x->ne[2]; a.n_embd = (int) x->ne[0]; a.hc = (int) x->ne[1];
    if (!ggml_cuda_hc_tiles_ready(ctx.device, a)) {
        return 0;
    }
    ggml_cuda_hc_tiles_launch(ctx, a);
    return sp.all[sp.n_all - 1] - i;
}

// the boundary without a combine: the same kernels, whose combine adds the residual's own values times 0
static int qwen4_hc_tiles_fuse_first(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * norm = cgraph->nodes[i];
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * mul = i + 8 < cgraph->n_nodes ? cgraph->nodes[i + 1] : nullptr;
    if (!mul || mul->op != GGML_OP_MUL || mul->src[0] != norm || !qwen4_hc_f32_cont(x) || !qwen4_hc_f32_cont(mul->src[1]) || x->ne[3] != 1 ||
            mul->src[1]->ne[0] != x->ne[0] || mul->src[1]->ne[1] != x->ne[1] || ggml_nelements(mul->src[1]) != x->ne[0]*x->ne[1]) {
        return 0;
    }
    qwen4_hc_span span2, span3;
    const int last = qwen4_hc_tiles_match(cgraph, i, span2, span3, 0);
    if (last < 0) {
        return 0;
    }
    ggml_tensor *       mm_a = cgraph->nodes[span2.idx[0]];
    const ggml_tensor * mm_b = cgraph->nodes[span2.idx[1]];
    const ggml_tensor * sc   = cgraph->nodes[span2.idx[2]];
    ggml_tensor *       pre  = cgraph->nodes[span3.idx[1]];
    if (qwen4_hc_overlap(pre, x) || qwen4_hc_overlap(mm_a, x) || qwen4_hc_overlap(mm_a, pre)) {
        return 0;
    }
    ggml_cuda_hc_tiles_args a;
    a.residual = a.block = a.inject = (const float *) x->data;
    a.gamma  = (const float *) mul->src[1]->data;
    a.s1 = a.b1 = a.s2 = a.b2 = 0.0f;
    memcpy(&a.eps, norm->op_params, sizeof(float));
    a.lo_s = ggml_get_op_params_f32(sc, 0); a.lo_b = ggml_get_op_params_f32(sc, 1);
    a.pre_scale  = ggml_get_op_params_f32(pre, 0);
    a.w_inject   = mm_a->src[0];
    a.w_down     = mm_b->src[0];
    a.w_up       = cgraph->nodes[span3.idx[0]]->src[0];
    a.res_out    = (float *) x->data;
    a.inject_out = (float *) mm_a->data;
    a.mixed      = (float *) pre->data;
    a.T = (int) x->ne[2]; a.n_embd = (int) x->ne[0]; a.hc = (int) x->ne[1];
    if (!ggml_cuda_hc_tiles_ready(ctx.device, a)) {
        return 0;
    }
    a.mixed_q8_1 = ggml_cuda_q8_1_produce(ctx, cgraph, last);
    qwen4_hc_tiles_next(ctx, cgraph, last, a);
    ggml_cuda_hc_tiles_launch(ctx, a);
    return last - i;
}

// ---------------------------------------------------------------- entry

void ggml_cuda_qwen4_hc_alloc_deps(const ggml_cgraph * cgraph, void (*add)(void *, ggml_tensor *, ggml_tensor *), void * user) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        qwen4_hc_span span;
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && qwen4_hc_match_k3(cgraph, i, span)) {
            ggml_tensor * mm  = cgraph->nodes[span.idx[0]];
            ggml_tensor * pre = cgraph->nodes[span.idx[1]];
            add(user, mm->src[1], pre);   // lo alive until pre: the fused kernel reads it while writing pre
        }
        // the tiles' last kernel reads the new residual and gamma while it writes the inject and pre
        if (ggml_cuda_hc_tiles_min() != 0 && ggml_cuda_qwen4_hc_k1_at(cgraph, i)) {
            qwen4_hc_span s2, s3;
            const int last = qwen4_hc_tiles_match(cgraph, i, s2, s3);
            if (last >= 0) {
                add(user, cgraph->nodes[i + 3], cgraph->nodes[last]);
                add(user, cgraph->nodes[i + 5]->src[1], cgraph->nodes[last]);
            }
        }
    }
}

// views write nothing: only K2's two real outputs enter the overlap check
static bool qwen4_hc_k2_ranges_ok(const ggml_cgraph * cgraph, int i, const qwen4_hc_span & span,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int)) {
    const int outputs[] = { span.idx[0], span.idx[3] };
    return check_ranges(cgraph, i, span.n_all, outputs, 2);
}

static void qwen4_hc_k2_launch(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const qwen4_hc_span & span, const half * xh,
        cudaStream_t stream) {
    ggml_tensor *       mm_a = cgraph->nodes[span.idx[0]];
    const ggml_tensor * mm_b = cgraph->nodes[span.idx[1]];
    const ggml_tensor * sc   = cgraph->nodes[span.idx[2]];
    ggml_tensor *       silu = cgraph->nodes[span.idx[3]];
    const ggml_tensor * x    = mm_a->src[1];
#if !defined(GGML_USE_HIP)
    if (const void * wi = ggml_cuda_hc_tiles_inject(mm_b->src[0], mm_a->src[0])) {
        qwen4_hc_down_inject_launch<QWEN4_HC_MAX_TOKENS, QWEN4_HC_TILES>(wi, mm_b->src[0]->data, xh, (float *) mm_a->data, (float *) silu->data,
                (int) x->ne[0], (int) mm_a->src[0]->ne[1], (int) mm_b->src[0]->ne[1], (int) x->ne[1], ggml_get_op_params_f32(sc, 0),
                ggml_get_op_params_f32(sc, 1), stream);
        return;
    }
#endif // !defined(GGML_USE_HIP)
    const ggml_cuda_hc_tiles_plain wa(ctx, mm_a->src[0]), wb(ctx, mm_b->src[0]);
    qwen4_hc_down_inject_launch(mm_a->src[0]->type, wa.w->data, wb.w->data, xh,
            (float *) mm_a->data, (float *) silu->data, (int) x->ne[0], (int) mm_a->src[0]->ne[1], (int) mm_b->src[0]->ne[1],
            (int) x->ne[1], ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), stream);
}

// ---------------------------------------------------------------- K1 -> K2 -> K3 in one launch (RDNA3)
#if defined(GGML_USE_HIP)
// K1's workgroups, K2's behind a counter of them, K3's behind a counter of K2's: each waits only for workgroups of lower index,
// as in qwen4_hc_k1_k2. K3 multiplies lo in FP16 (v_dot2, sums in FP32). At most 96 registers: two workgroups of 1024 threads a
// WGP. RX 7900 XT, standalone bench, us a boundary at 1 / 3 / 5 / 8 tokens: n_embd 2048 15.35 / 17.56 / 20.48 / 27.26 ->
// 14.13 / 16.51 / 18.91 / 22.58. The mixed rows' NMSE against f64: 9e-10 (4e-10 with lo in FP32)
template <int T>
static __device__ __forceinline__ void qwen4_hc_up_f16_body(const qwen4_hc_k3_args & a, const int bx, half * xs) {
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE, c = lane >> 3, k = lane & 7, e = bx*QK8_1 + warp;
    const int nb = a.n_lo / QK8_0;
    float xv[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        xv[t] = k == 0 ? a.xn[((size_t) t*a.hc + c)*a.n_embd + e] : 0.0f;
    }
    constexpr int ROUNDS = (T*QWEN4_HC_K3_MAX_LO + 1023) / 1024;
    float v[ROUNDS];
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int i = threadIdx.x + r*1024;
        v[r] = i < T*a.n_lo ? a.lo[i] : 0.0f;
    }
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int i = threadIdx.x + r*1024;
        if (i < T*a.n_lo) {
            xs[i] = __float2half(v[r]);
        }
    }
    __syncthreads();
    float * sq = (float *) (xs + T*a.n_lo);   // the workgroup's outputs, [t][channel]
    const block_q8_0 * w = (const block_q8_0 *) a.w + (size_t) (e + c*a.n_embd)*nb;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
#pragma unroll 2
    for (int ib = 0; ib < nb; ++ib) {
        const float d  = __half2float(w[ib].d);
        const int   wi = get_int_b2(w[ib].qs, k);
        const half2 w0 = make_half2(__int2half_rn((int8_t) wi), __int2half_rn((int8_t) (wi >> 8)));
        const half2 w1 = make_half2(__int2half_rn((int8_t) (wi >> 16)), __int2half_rn((int8_t) (wi >> 24)));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int2 q = *(const int2 *) (xs + t*a.n_lo + ib*QK8_0 + 4*k);
            half2 x0, x1;
            memcpy(&x0, &q.x, 4);
            memcpy(&x1, &q.y, 4);
            acc[t] += d*qwen4_hc_dot2(w1, x1, qwen4_hc_dot2(w0, x0, 0.0f));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float g = warp_reduce_sum<8>(acc[t]);
        float m = k == 0 ? xv[t] / (1.0f + expf(-g)) : 0.0f;
        m += __shfl_xor_sync(0xffffffff, m, 8, WARP_SIZE);
        m += __shfl_xor_sync(0xffffffff, m, 16, WARP_SIZE);
        if (lane == 0) {
            a.mixed[(size_t) t*a.n_embd + e] = a.scale * m;
            sq[t*QK8_1 + warp] = a.scale * m;
        }
    }
    if (a.mixed_q8_1) {   // as qwen4_hc_up_pre_body
        __syncthreads();
        if (warp < T) {
            const float q    = sq[warp*QK8_1 + lane];
            const float amax = warp_reduce_max<QK8_1>(fabsf(q));
            const float sum  = warp_reduce_sum<QK8_1>(q);
            const float d    = amax / 127.0f;
            block_q8_1 & y = a.mixed_q8_1[((size_t) warp*a.n_embd + bx*QK8_1) / QK8_1];
            y.qs[lane] = amax == 0.0f ? 0 : roundf(q / d);
            if (lane == 0) {
                y.ds = make_half2(d, sum);
            }
        }
    }
}

static __device__ __forceinline__ void qwen4_hc_wait(const unsigned * c, const unsigned n) {
    if (threadIdx.x == 0) {
        while (ggml_cuda_load_relaxed_device(c) < n) {
            ggml_cuda_poll_pause();
        }
    }
    __syncthreads();
    ggml_cuda_fence_acquire_device();
}

static __device__ __forceinline__ void qwen4_hc_signal(unsigned * c) {
    ggml_cuda_fence_release_device();
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(c, 1u);
    }
}

template <int T>
static __global__ void __attribute__((amdgpu_num_vgpr(96))) __launch_bounds__(QWEN4_HC_K1_THREADS, 1) qwen4_hc_k1_k2_k3(
        const qwen4_hc_k1_args a1, const qwen4_hc_k2_args a2, const qwen4_hc_k3_args a3, const int n_k2) {
    extern __shared__ __align__(16) half qwen4_hc_k123_smem[];
    const int n_k1 = a1.hc * T, b = blockIdx.x;
    if (b < n_k1) {
        qwen4_hc_combine_norm_body(a1, b % a1.hc, b / a1.hc);
        qwen4_hc_signal(&g_qwen4_hc_k12[0]);
    } else if (b < n_k1 + n_k2) {
        __shared__ float partial[QWEN4_HC_K12_ROWS][QWEN4_HC_K2_WARPS][T];
        qwen4_hc_wait(&g_qwen4_hc_k12[0], n_k1);
        const int g = threadIdx.x / (QWEN4_HC_K2_WARPS*WARP_SIZE), row = (b - n_k1)*QWEN4_HC_K12_ROWS + g;
        qwen4_hc_down_inject_body<T, GGML_TYPE_Q8_0>(a2, row, threadIdx.x % (QWEN4_HC_K2_WARPS*WARP_SIZE), partial[g], row < a2.n_a + a2.n_b);
        qwen4_hc_signal(&g_qwen4_hc_k12[32]);
    } else {
        qwen4_hc_wait(&g_qwen4_hc_k12[32], n_k2);
        qwen4_hc_up_f16_body<T>(a3, b - n_k1 - n_k2, qwen4_hc_k123_smem);
    }
    if (threadIdx.x == 0 && atomicAdd(&g_qwen4_hc_k12[64], 1u) == gridDim.x - 1) {
        g_qwen4_hc_k12[0]  = 0;
        g_qwen4_hc_k12[32] = 0;
        g_qwen4_hc_k12[64] = 0;
        __threadfence();
    }
}

template <int T>
static void qwen4_hc_k1_k2_k3_launch(const qwen4_hc_k1_args & a1, const qwen4_hc_k2_args & a2, const qwen4_hc_k3_args & a3, int T_run, cudaStream_t stream) {
    if constexpr (T > 1) {
        if (T_run < T) {
            qwen4_hc_k1_k2_k3_launch<T - 1>(a1, a2, a3, T_run, stream);
            return;
        }
    }
    const int n_k2 = (a2.n_a + a2.n_b + QWEN4_HC_K12_ROWS - 1) / QWEN4_HC_K12_ROWS;
    const size_t smem = (size_t) T*(a3.n_lo*sizeof(half) + QK8_1*sizeof(float));
    qwen4_hc_k1_k2_k3<T><<<a1.hc*T + n_k2 + a3.n_embd/QK8_1, QWEN4_HC_K1_THREADS, smem, stream>>>(a1, a2, a3, n_k2);
}
#endif // defined(GGML_USE_HIP)

// K1 at nodes i .. i + 5 (and K2 right after it when it matches). red: the block output is computed by K1 from the
// weighted reduction that produces it (its tensors given in red_ins, checked like the other inputs), nullptr: read.
// A workgroup per (stream, token) reads all of its stream's inputs before writing its stream's outputs: an output may
// alias the residual exactly (same layout: ggml-alloc gives the new residual the previous one's memory), whatever the
// number of tokens. Any other overlap refuses the fusion (the block output and the inject have another per-token
// layout, gamma is shared). Returns the nodes to skip after i, 0 if refused.
static int qwen4_hc_fuse_k1(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int),
        const qwen4_hc_reduction * red, const ggml_tensor * const * red_ins = nullptr, int n_red_ins = 0) {
    cudaStream_t stream = ctx.stream();
    const ggml_tensor * post_n = cgraph->nodes[i + 3];
    const ggml_tensor * mul_n  = cgraph->nodes[i + 5];
    std::vector<const ggml_tensor *> ins = { cgraph->nodes[i]->src[0], mul_n->src[1] };
    if (red) {
        ins.insert(ins.end(), red_ins, red_ins + n_red_ins);
    } else {
        ins.push_back(post_n->src[0]);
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
    if (ggml_cuda_hc_tiles_min() != 0) {   // the whole boundary, K3 included, on tiles
        const int skip = qwen4_hc_tiles_fuse(ctx, cgraph, i, red);
        if (skip > 0) {
            return skip;
        }
    }
    if (post_n->ne[2] > QWEN4_HC_MAX_TOKENS) {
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
    ggml_cuda_pool_alloc<half> xh(ctx.pool());
    if (with_k2) {
        xh.alloc((size_t) T * hc * n_embd);
    }
    const qwen4_hc_k1_args a1 = {
            (const float *) residual->data, red ? nullptr : (const float *) post->src[0]->data, red ? *red : qwen4_hc_reduction(),
            (const float *) sc1->src[0]->data, (const float *) mul->src[1]->data,
            (float *) post->data, (float *) mul->data, with_k2 ? xh.get() : nullptr, n_embd, hc,
            ggml_get_op_params_f32(sc1, 0), ggml_get_op_params_f32(sc1, 1),
            ggml_get_op_params_f32(sc2, 0), ggml_get_op_params_f32(sc2, 1), eps };
    if (with_k2) {   // K1 and K2 in one kernel
        ggml_tensor *       mm_a = cgraph->nodes[span2.idx[0]];
        const ggml_tensor * mm_b = cgraph->nodes[span2.idx[1]];
        const ggml_tensor * sc   = cgraph->nodes[span2.idx[2]];
        ggml_tensor *       silu = cgraph->nodes[span2.idx[3]];
        const ggml_tensor * x    = mm_a->src[1];
        // W_down in tiles, inject's tile beside it; without that tile, the rows back
        const void * wi = ggml_cuda_hc_tiles_inject(mm_b->src[0], mm_a->src[0]);
        const ggml_cuda_hc_tiles_plain wa(ctx, mm_a->src[0]);
        ggml_tensor none = {};
        const ggml_cuda_hc_tiles_plain wb(ctx, wi ? &none : mm_b->src[0]);
        const qwen4_hc_k2_args a2 = { wi ? wi : wa.w->data, wi ? mm_b->src[0]->data : wb.w->data,
            xh.get(), (float *) mm_a->data, (float *) silu->data, (int) x->ne[0], (int) mm_a->src[0]->ne[1],
            (int) mm_b->src[0]->ne[1], ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1) };
        bool sig = false;
#if defined(GGML_USE_HIP)
        // K3 too (GGML_CUDA_HC_ONE=0: two launches)
        static const bool one = getenv("GGML_CUDA_HC_ONE") == nullptr || atoi(getenv("GGML_CUDA_HC_ONE")) != 0;
        qwen4_hc_span s2, s3;
        const int last = one && GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc) && mm_a->src[0]->type == GGML_TYPE_Q8_0 &&
            mm_b->src[0]->type == GGML_TYPE_Q8_0 && n_embd % QK8_1 == 0 && hc == 4 ? qwen4_hc_tiles_match(cgraph, i, s2, s3, 4, 1) : -1;
        if (last >= 0 && cgraph->nodes[s3.idx[0]]->src[0]->type == GGML_TYPE_Q8_0) {
            ggml_tensor * pre = cgraph->nodes[last];
            if (!qwen4_hc_overlap(pre, mul) && !qwen4_hc_overlap(pre, post) && !qwen4_hc_overlap(pre, mm_a)) {
                // the mixed rows may have lo's memory, which nothing else reads: lo goes to the pool then
                ggml_cuda_pool_alloc<float> lo(ctx.pool());
                qwen4_hc_k2_args b2 = a2;
                if (qwen4_hc_overlap(pre, silu)) {
                    b2.out_b = lo.alloc(ggml_nelements(silu));
                }
                const qwen4_hc_k3_args a3 = { cgraph->nodes[s3.idx[0]]->src[0]->data, b2.out_b, (const float *) mul->data, (float *) pre->data,
                    a2.n_b, n_embd, hc, ggml_get_op_params_f32(pre, 0), (block_q8_1 *) ggml_cuda_q8_1_produce(ctx, cgraph, last) };
                qwen4_hc_chain_drop("the boundary in one launch");
                qwen4_hc_k1_k2_k3_launch<QWEN4_HC_MAX_TOKENS>(a1, b2, a3, T, stream);
                CUDA_CHECK(cudaGetLastError());
                static bool said = false;
                if (!said) {
                    said = true;
                    GGML_LOG_INFO("%s: the hyper-connection boundary in one launch\n", __func__);
                }
                return last - i;
            }
        }
        static const bool chain = getenv("GGML_CUDA_HC_CHAIN") != nullptr && atoi(getenv("GGML_CUDA_HC_CHAIN")) != 0;
        qwen4_hc_chain_drop("another K1K2 first");
        if (chain && T > 1 && ctx.curr_stream_no == 0 && ctx.stream_context().concurrent_events.empty()) {
            // the node the graph reaches after this span: a K3 that will be launched (the conditions of its launch site)?
            int k3 = j + span2.n_all;
            while (k3 < cgraph->n_nodes && qwen4_hc_is_view(cgraph->nodes[k3])) {
                ++k3;
            }
            qwen4_hc_span s2, s3;
            if (k3 < cgraph->n_nodes && cgraph->nodes[k3]->op == GGML_OP_MUL_MAT &&
                    (cgraph->nodes[k3]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && !qwen4_hc_match_k2(cgraph, k3, s2) &&
                    qwen4_hc_match_k3(cgraph, k3, s3)) {
                const ggml_tensor * pre3 = cgraph->nodes[s3.idx[1]];
                const ggml_tensor * xn3  = pre3->src[0];
                if (!qwen4_hc_overlap(pre3, xn3) && ggml_is_contiguous(cgraph->nodes[s3.idx[0]]->src[1]) && xn3->ne[2] > 1) {
                    sig = true;
                    g_qwen4_hc_chain = { cgraph, k3, stream, nullptr, 0 };
                }
            }
        }
        if (sig && mm_a->src[0]->type == GGML_TYPE_BF16) {
            qwen4_hc_k1_k2_sig_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_BF16>(a1, a2, T, stream);
            CUDA_CHECK(cudaGetLastError());
            g_qwen4_hc_chain.tail = ggml_cuda_capture_tail(stream, &g_qwen4_hc_chain.id);
            return (j - i) + span2.n_all - 1;
        } else if (sig) {
            qwen4_hc_k1_k2_sig_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_Q8_0>(a1, a2, T, stream);
            CUDA_CHECK(cudaGetLastError());
            g_qwen4_hc_chain.tail = ggml_cuda_capture_tail(stream, &g_qwen4_hc_chain.id);
            return (j - i) + span2.n_all - 1;
        }
#endif // defined(GGML_USE_HIP)
        GGML_UNUSED(sig);
        if (mm_a->src[0]->type == GGML_TYPE_BF16) {
            qwen4_hc_k1_k2_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_BF16>(a1, a2, T, stream);
#if !defined(GGML_USE_HIP)
        } else if (wi) {
            qwen4_hc_k1_k2_launch<QWEN4_HC_MAX_TOKENS, QWEN4_HC_TILES>(a1, a2, T, stream);
#endif // !defined(GGML_USE_HIP)
        } else {
            qwen4_hc_k1_k2_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_Q8_0>(a1, a2, T, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return (j - i) + span2.n_all - 1;
    }
    qwen4_hc_combine_norm_f32<<<dim3(hc, T), QWEN4_HC_K1_THREADS, 0, stream>>>(a1);
    return 5;
}

void ggml_cuda_qwen4_hc_chain_end() {
#if defined(GGML_USE_HIP)
    qwen4_hc_chain_drop("end of the graph");
#endif // defined(GGML_USE_HIP)
}

int ggml_cuda_try_fuse_qwen4_hc(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int)) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_QWEN4_HC") != nullptr; // A/B against the unfused ops
    if (disabled) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    cudaStream_t stream = ctx.stream();
#if defined(GGML_USE_HIP)
    // the K3 a K1K2 raised its flag for is the next node asked about here (views only in between), on the same stream
    if (g_qwen4_hc_chain.k3 >= 0 && !(g_qwen4_hc_chain.cgraph == cgraph && g_qwen4_hc_chain.k3 == i && g_qwen4_hc_chain.stream == stream)) {
        qwen4_hc_chain_drop("another node or stream first");
    }
#endif // defined(GGML_USE_HIP)

    if (node->op == GGML_OP_SCALE && qwen4_hc_match_k1(cgraph, i)) {
        return qwen4_hc_fuse_k1(ctx, cgraph, i, check_ranges, nullptr);
    }

    if (node->op == GGML_OP_RMS_NORM) {
        const int skip = qwen4_hc_tiles_fuse_first(ctx, cgraph, i);
        return skip > 0 ? skip : qwen4_hc_tiles_fuse_head(ctx, cgraph, i);
    }

    qwen4_hc_span span2;
    if (node->op == GGML_OP_MUL_MAT && node->ne[1] <= QWEN4_HC_MAX_TOKENS && qwen4_hc_match_k2(cgraph, i, span2) && qwen4_hc_k2_ranges_ok(cgraph, i, span2, check_ranges)) {
        const ggml_tensor * x = cgraph->nodes[span2.idx[0]]->src[1];
        ggml_cuda_pool_alloc<half> xh(ctx.pool(), (size_t) ggml_nelements(x));
        qwen4_hc_to_f16_launch((const float *) x->data, xh.get(), (int) ggml_nelements(x), stream);
        qwen4_hc_k2_launch(ctx, cgraph, span2, xh.get(), stream);
        return span2.n_all - 1;
    }

    qwen4_hc_span span3;
    if (node->op == GGML_OP_MUL_MAT && node->ne[1] <= QWEN4_HC_MAX_TOKENS && qwen4_hc_match_k3(cgraph, i, span3)) {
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
        const size_t smem = (size_t) T * (n_lo + (q8_1 ? QK8_1 : 0)) * sizeof(float);
        const int grid = (n_embd + warps - 1) / warps;
#if defined(GGML_USE_HIP)
        if (g_qwen4_hc_chain.k3 == i && T == 1) {   // not expected: the look-ahead asked for several tokens
            qwen4_hc_chain_drop("one token");
        }
        if (g_qwen4_hc_chain.k3 == i) {   // K1K2 raised the flag for this node (same graph and stream: checked on entry)
            g_qwen4_hc_chain.k3 = -1;
            // without the barrier only inside a graph capture whose last node is still K1K2's: nothing (a copy of lo, a
            // flushed kernel) went on the stream in between
            unsigned long long cap_id = 0;
            const bool any_order = lo_d == (const float *) lo->data && g_qwen4_hc_chain.tail != nullptr &&
                ggml_cuda_capture_tail(stream, &cap_id) == g_qwen4_hc_chain.tail && cap_id == g_qwen4_hc_chain.id;
            static bool said[2] = { false, false };
            if (!said[any_order]) {
                said[any_order] = true;
                GGML_LOG_INFO("%s: K3 chained behind K1K2, %s (GGML_CUDA_HC_CHAIN)\n", __func__,
                              any_order ? "launched without the barrier" : "barrier kept (not captured, or a launch in between)");
            }
            if (mm->src[0]->type == GGML_TYPE_BF16) {
                qwen4_hc_up_pre_chained_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_BF16>(grid, warps*WARP_SIZE, smem, stream, any_order,
                        mm->src[0]->data, lo_d, (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T,
                        ggml_get_op_params_f32(pre, 0), q8_1);
            } else {
                qwen4_hc_up_pre_chained_launch<QWEN4_HC_MAX_TOKENS, GGML_TYPE_Q8_0>(grid, warps*WARP_SIZE, smem, stream, any_order,
                        mm->src[0]->data, lo_d, (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T,
                        ggml_get_op_params_f32(pre, 0), q8_1);
            }
            CUDA_CHECK(cudaGetLastError());
            return span3.n_all - 1;
        }
#endif // defined(GGML_USE_HIP)
        if (mm->src[0]->type == GGML_TYPE_BF16) {
            qwen4_hc_up_pre_launch_t<GGML_TYPE_BF16>(grid, warps*WARP_SIZE, smem, stream, mm->src[0]->data, lo_d,
                    (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T, ggml_get_op_params_f32(pre, 0), q8_1);
#if !defined(GGML_USE_HIP)
        } else if (ggml_cuda_hc_tiles_kind(mm->src[0]) == 2) {
            qwen4_hc_up_pre_launch_t<QWEN4_HC_TILES>(grid, warps*WARP_SIZE, smem, stream, mm->src[0]->data, lo_d,
                    (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T, ggml_get_op_params_f32(pre, 0), q8_1);
#endif // !defined(GGML_USE_HIP)
        } else {
            const ggml_cuda_hc_tiles_plain w0(ctx, mm->src[0]);
            qwen4_hc_up_pre_launch_t<GGML_TYPE_Q8_0>(grid, warps*WARP_SIZE, smem, stream, w0.w->data, lo_d,
                    (const float *) xn->data, (float *) pre->data, n_lo, n_embd, hc, T, ggml_get_op_params_f32(pre, 0), q8_1);
        }
        return span3.n_all - 1;
    }

    return 0;
}

bool ggml_cuda_qwen4_hc_k1_at(const ggml_cgraph * cgraph, int i) {
    return i + 5 < cgraph->n_nodes && cgraph->nodes[i]->op == GGML_OP_SCALE && qwen4_hc_match_k1(cgraph, i);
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
