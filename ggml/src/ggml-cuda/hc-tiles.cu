// The hyper-connection boundary of 2 to 8 tokens on NVIDIA's FP16 tensor cores (GGML_CUDA_HC_TILES).
//
// Adapted from QEngine (bpx03, MIT, licenses/LICENSE-qengine; src/models/qfn/kernels/hc.cuh: k_hcd_s, k_hc_mid_dec, k_hcu):
//   down  W_i and W_d over the updated residual before its norm. The norm is one factor a stream, so the product does not
//         wait for it: partial sums per (token, stream, pair of 128-column groups). A warp holds 16 rows by 256 columns of
//         weights in registers before anything else and multiplies up to 8 tokens at once (m16n8k16).
//   mid   a block a token: the updated residual written, its norms, the partials summed with them: inject and lo.
//   up    a warp a tile of 4 channels x 4 streams, the gated mean of the streams in its epilogue, and the q8_1 image.
// Against qwen4-hc.cu's k1_k2 + up_pre the time hardly grows with the tokens. RTX 3090 (standalone bench, us a boundary,
// before -> after): n_embd 2048 at 1 / 3 / 4 / 5 / 8 tokens 14.4 -> 15.4, 18.5 -> 16.0, 22.6 -> 16.2, 26.4 -> 16.4,
// 38.0 -> 17.1.
// Here the weights are Q8_0's own codes and scales, in another order (QEngine requantizes them with gamma folded in):
// gamma multiplies the activation. Sums are not in the order of qwen4-hc.cu's kernels: not the same bits (NMSE against
// f64 ~1e-9 on the mixed rows, 5e-10 there).
// The tiles take the place of the down and up matrices in VRAM (as QEngine keeps one form only): the same bytes in another
// order. Only the inject matrix, whose 4 rows the prefill's kernels read, has its tile beside it (136 KiB a boundary at n_embd
// 2048, 170 at 2560). Every reader of our graphs takes the tiles as they are: 1 to 8 tokens
// (qwen4-hc.cu), a prompt batch's products (mmq-hct.cu, dense-kx.cu) and its gate + mix (hc-mix.cu). Any other product gets the rows
// back in the pool first (ggml_cuda_hc_tiles_plain), the host by ggml_cuda_hc_tiles_read.

#include "block-wait.cuh"
#include "hc-tiles.cuh"
#include "gdn-gates-body.cuh"
#include "gdn-block.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

// From 1 token on by default for n_embd 2048, hct_down and hct_mid in one launch (Qwen4, RTX 3090, a pass: 5.22 -> 4.99 ms at 1 token, 5.65 -> 5.36 at 2);
// from 3 for the others, whose launches are apart: at 2 tokens qwen4-hc.cu's kernels took a little less there (14.4 us against 15.6)
int ggml_cuda_hc_tiles_min() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return 0;
#else
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_HC_TILES");
        const int n = e ? atoi(e) : 1;
        return std::max(n, 0);
    }();
    return v;
#endif
}

// GGML_CUDA_DENSE_TILES: 1 the in-projections of the linear attentions, 2 the out-projections, 4 Q, K and V of the full ones
int ggml_cuda_dense_tiles_on() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return 0;
#else
    static const int v = ggml_cuda_hc_tiles_min() == 0 ? 0 : getenv("GGML_CUDA_DENSE_TILES") ? atoi(getenv("GGML_CUDA_DENSE_TILES")) : 7;
    return v;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static constexpr int HCT_HC = 4;
static constexpr int HCT_MAX_T = 8;
static constexpr int DNT_MAX_T = 16;   // the dense products and the linear attention's
static constexpr int HCT_MAX_EXPERTS = 16;

// NE: n_embd, NLO: the rank
template <int NE_, int NLO_> struct hct_dims {
    static constexpr int NE = NE_, NLO = NLO_, NIN = HCT_HC*NE, NDI = HCT_HC + NLO;
    static constexpr int NTD = (NDI + 15)/16, NRP = NTD*16;   // down: tiles of 16 rows (down's, then one of inject's 4)
    static constexpr int GPS = NE/128, NP = GPS/2;            // groups of 128 columns a stream, partials a stream
    static constexpr int NTU = NIN/16, UW = NLO/32;           // up: tiles of 4 channels x 4 streams, blocks of 32 a row
};
using hct_q4 = hct_dims<2048, 256>;
using hct_fn = hct_dims<2560, 320>;

struct hct_kargs {
    const uint4 * dq; const half * ds; const uint4 * iq; const half * is;   // down's tiles, inject's
    const uint4 * uq; const half * us;
    const float * R, * bo, * sh, * bw, * bs, * inj, * gamma;   // the block output: bo[t] bw[t] bs[t] + sh[t] sigmoid(sh_logit[t])
    const float * sh_logit;
    float * P, * zinj, * rinv; half * lo;                      // scratch
    float * res_out, * inj_out, * mixed; block_q8_1 * q8;
    float s1, b1, s2, b2, eps, lo_s, lo_b, pre_scale;
    int T, slot;   // slot: of g_hct_cnt
    const char * pf; size_t pfb;
};

static __device__ __forceinline__ void hct_mma(float c[4], const uint32_t a[4], const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else   // the tiles are never placed before Ampere
    GGML_UNUSED_VARS(c, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}
// bytes 2i, 2i + 1 of v as two FP16, exact: the halves 1024 + (code ^ 128), minus 1152
static __device__ __forceinline__ uint32_t hct_s8x2(const uint32_t v, const int i) {
    uint32_t t = ((__byte_perm(v, 0, i ? 0x4342 : 0x4140) ^ 0x00800080u) & 0x00FF00FFu) | 0x64006400u;
    half2 h;
    memcpy(&h, &t, 4);
    h = __hsub2(h, __float2half2_rn(1152.0f));
    memcpy(&t, &h, 4);
    return t;
}
static __device__ __forceinline__ uint32_t hct_h2(const float a, const float b) {
    const half2 h = __floats2half2_rn(a, b);
    uint32_t r;
    memcpy(&r, &h, 4);
    return r;
}
static __device__ __forceinline__ float hct_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o, 32);
    }
    return v;
}

// the factors of token t: the combine's of stream c, the block output's row and its shared expert
static __device__ __forceinline__ float hct_combine(const hct_kargs & a, const int t, const int c) {
    return a.s2/(1.0f + expf(-(a.inj[t*HCT_HC + c]*a.s1 + a.b1))) + a.b2;
}
static __device__ __forceinline__ float hct_row_scale(const hct_kargs & a, const int t) {
    return (a.bs ? a.bs[t] : 1.0f)*(a.bw ? a.bw[t] : 1.0f);
}
static __device__ __forceinline__ float hct_sh_scale(const hct_kargs & a, const int t) {
    return a.sh ? 1.0f/(1.0f + expf(-a.sh_logit[t])) : 0.0f;
}

// SH: a shared expert joins the block output; FT: the tokens, 0 when only a.T knows them. Both are settled at compile time: tested in
// the loops, they keep the loads from being issued ahead of their use (3090: 22.5 us a boundary at any T instead of 16)
// x = (R + y w) gamma without the norm; the partial sums only, no wait.
// A block is a pair of 128-column groups by HCT_TPB tiles, a warp a tile: its weights are asked for first, then the block builds
// the pair's activations once in shared memory, where the tiles' warps read them (QEngine does so for its batched steps, hc.cuh).
// With a block a tile's 4 pairs, every tile built the same activations again, 3 to 4 streams of loads each: RTX 3090, us a launch
// at 2 / 4 / 6 / 8 tokens, 7.6 / 7.6 / 8.2 / 9.1 -> 6.0 / 6.1 / 6.6 / 7.2, with a shared expert 9.0 / 9.4 / 10.3 / 11.8 -> 6.1 /
// 6.3 / 6.9 / 7.5 (standalone bench; QEngine's k_hcd_s on its own format: 6.9 / 7.1 / 7.3 / 7.6). The same values in the same
// order as before for every sum.
static constexpr int HCT_TPB = 9;
template <typename D, bool SH, int FT>
static __device__ __forceinline__ void hct_down_block(const hct_kargs & a, const int bx, const int by) {
    const int T = FT > 0 ? FT : a.T;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = bx*HCT_TPB + warp;
    const int gi0 = by*2, br = gi0/D::GPS, pq = (gi0 % D::GPS)/2;   // the block's two groups
    const int g = lane >> 2, t4 = lane & 3;                                 // row pair (and token) g, k pair t4
    constexpr int NG = FT < 0 ? 2 : 1;   // groups of 8 tokens
    __shared__ uint32_t xs[8*NG][128];
    const bool tile = r < D::NTD;
    const bool inj = r == D::NLO/16;
    uint4 w[8];
    if (tile) {
        const uint4 * qp = (inj ? a.iq : a.dq + (size_t) r*(D::NIN/32)*32) + lane;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = qp[(size_t) (gi0*4 + i)*32];
        }
    }
    for (int idx = threadIdx.x; idx < T*128; idx += HCT_TPB*32) {
        const int tok = idx >> 7, k = gi0*128 + (idx & 127)*2, e = k - br*D::NE;
        const float f = hct_combine(a, tok, br), fe = hct_row_scale(a, tok);
        float2 x = *(const float2 *) (a.R + (size_t) tok*D::NIN + k);
        float2 y = *(const float2 *) (a.bo + (size_t) tok*D::NE + e);
        const float2 gm = *(const float2 *) (a.gamma + k);
        y.x *= fe; y.y *= fe;
        if constexpr (SH) {
            const float fs = hct_sh_scale(a, tok);
            const float2 s = *(const float2 *) (a.sh + (size_t) tok*D::NE + e);
            y.x += s.x*fs; y.y += s.y*fs;
        }
        xs[tok][idx & 127] = hct_h2((x.x + y.x*f)*gm.x, (x.y + y.y*f)*gm.y);
    }
    __syncthreads();
    if (!tile) {
        return;
    }
    const half * sp = inj ? a.is : a.ds + (size_t) r*(D::NIN/32)*16;   // asked for before the barrier: the pass +0.02 ms (RTX 3090, 3 tokens)
    float acc[NG][4] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t ws[4] = { w[i].x, w[i].y, w[i].z, w[i].w };
        float c[NG][4] = {};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int kk = (i*2 + h)*8 + t4;
            const uint32_t aa[4] = { hct_s8x2(ws[2*h], 0), hct_s8x2(ws[2*h], 1), hct_s8x2(ws[2*h + 1], 0), hct_s8x2(ws[2*h + 1], 1) };
#pragma unroll
            for (int q = 0; q < NG; ++q) {
                // token 0's values for the lanes without a token, dropped: no branch around the loads
                const bool act = q*8 + g < T;
                const int tok = act ? q*8 + g : 0;
                const uint32_t b0 = act ? xs[tok][kk] : 0u, b1 = act ? xs[tok][kk + 4] : 0u;
                hct_mma(c[q], aa, b0, b1);
            }
        }
        const float s0 = __half2float(sp[(gi0*4 + i)*16 + g]), s1 = __half2float(sp[(gi0*4 + i)*16 + g + 8]);
#pragma unroll
        for (int q = 0; q < NG; ++q) {
            acc[q][0] += c[q][0]*s0; acc[q][1] += c[q][1]*s0; acc[q][2] += c[q][2]*s1; acc[q][3] += c[q][3]*s1;
        }
    }
#pragma unroll
    for (int j = 0; j < 2*NG; ++j) {
        const int n = j & 1, tk = (j >> 1)*8 + 2*t4 + n;
        if (tk < T) {
            float * pb = a.P + (((size_t) tk*HCT_HC + br)*D::NP + pq)*D::NRP + r*16;
            pb[g] = acc[j >> 1][n]; pb[g + 8] = acc[j >> 1][2 + n];
        }
    }
}

template <typename D, bool SH, int FT>
static __global__ void __launch_bounds__(HCT_TPB*32) hct_down(const hct_kargs a) {
    hct_down_block<D, SH, FT>(a, blockIdx.x, blockIdx.y);
}

// hct_down and hct_mid in one launch, for the ranks whose sums a block of hct_down's size holds. The last T blocks are hct_mid's: they load the
// residual, update it and take its norms while hct_down's blocks run, wait for them, then read the sums and write. The card hands the blocks out in
// order (block-wait.cuh)
static __device__ unsigned g_hct_cnt[GGML_CUDA_WAIT_SLOTS][32];

template <bool CG, typename T> static __device__ __forceinline__ T hct_ldw(const T * p) { return CG ? ld_cg(p) : *p; }

template <typename D, bool SH, int FT>
static __device__ __forceinline__ void hct_down_mid_block(const hct_kargs & a, const int n_down) {
    constexpr int NBX = (D::NTD + HCT_TPB - 1)/HCT_TPB, W = 256;
    unsigned * cnt = g_hct_cnt[a.slot];
    const int tid = threadIdx.x;
    if ((int) blockIdx.x < n_down) {
        hct_down_block<D, SH, FT>(a, blockIdx.x % NBX, blockIdx.x/NBX);
        block_signal(cnt);
        // while hct_mid ends: hct_up's weights to the L2, a slice a block, and their scales (RTX 3090, 3 tokens: the pass 5.82 -> 5.74 ms; the next
        // dense product's or the router's too: nothing more)
        block_prefetch((const char *) a.uq, (size_t) D::NTU*D::UW*32*sizeof(uint4), blockIdx.x, n_down);
        block_prefetch((const char *) a.us, (size_t) D::NTU*D::UW*16*sizeof(half), blockIdx.x, n_down);
        return;
    }
    const int T = FT > 0 ? FT : a.T, t = blockIdx.x - n_down;
    __shared__ float red[W/32][HCT_HC], ri[HCT_HC];
    float v[HCT_HC][D::NE/W];
    if (tid < W) {
        const float fe = hct_row_scale(a, t), fs = SH ? hct_sh_scale(a, t) : 0.0f;
        float f[HCT_HC], q[HCT_HC];
#pragma unroll
        for (int i = 0; i < HCT_HC; ++i) {
            f[i] = hct_combine(a, t, i);
            q[i] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < D::NE/W; ++j) {
            const int d = tid + j*W;
            float y = a.bo[(size_t) t*D::NE + d]*fe;
            if constexpr (SH) {
                y += a.sh[(size_t) t*D::NE + d]*fs;
            }
#pragma unroll
            for (int i = 0; i < HCT_HC; ++i) {
                v[i][j] = a.R[(size_t) t*D::NIN + i*D::NE + d] + y*f[i];
            }
        }
#pragma unroll
        for (int i = 0; i < HCT_HC; ++i) {
#pragma unroll
            for (int j = 0; j < D::NE/W; ++j) {
                q[i] += v[i][j]*v[i][j];
            }
            q[i] = hct_sum32(q[i]);
            if ((tid & 31) == 0) {
                red[tid >> 5][i] = q[i];
            }
        }
    }
    __syncthreads();
    if (tid < HCT_HC) {
        float s = 0.0f;
        for (int k = 0; k < W/32; ++k) {
            s += red[k][tid];
        }
        ri[tid] = rsqrtf(s/D::NE + a.eps);
        a.rinv[t*HCT_HC + tid] = ri[tid];
    }
    block_wait(cnt, n_down, T);
    if (tid < W) {
#pragma unroll
        for (int i = 0; i < HCT_HC; ++i) {
#pragma unroll
            for (int j = 0; j < D::NE/W; ++j) {
                a.res_out[(size_t) t*D::NIN + i*D::NE + tid + j*W] = v[i][j];
            }
        }
    }
    if (tid < D::NDI) {
        float pv[HCT_HC][D::NP], z = 0.0f;
#pragma unroll
        for (int i = 0; i < HCT_HC; ++i) {
#pragma unroll
            for (int p = 0; p < D::NP; ++p) {
                pv[i][p] = ld_cg(a.P + (((size_t) t*HCT_HC + i)*D::NP + p)*D::NRP + tid);
            }
        }
#pragma unroll
        for (int i = 0; i < HCT_HC; ++i) {
            float u = 0.0f;
#pragma unroll
            for (int p = 0; p < D::NP; ++p) {
                u += pv[i][p];
            }
            z += u*ri[i];
        }
        if (tid >= D::NLO) {
            a.zinj[t*HCT_HC + tid - D::NLO] = z;
        } else {
            const float y = z*a.lo_s + a.lo_b;
            a.lo[(size_t) t*D::NLO + tid] = __float2half(y/(1.0f + expf(-y)));
        }
    }
}

// a block a token. Every thread reads its values of the residual before it writes them: res_out may be the residual exactly
template <typename D, bool SH, int FT>
static __global__ void __launch_bounds__(512) hct_mid(const hct_kargs a) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float red[16][HCT_HC], ri[HCT_HC];
    float pv[HCT_HC][D::NP], f[HCT_HC], v[HCT_HC][D::NE/512], q[HCT_HC];
    if (tid < D::NRP) {
#pragma unroll
        for (int i = 0; i < HCT_HC; ++i) {
#pragma unroll
            for (int p = 0; p < D::NP; ++p) {
                pv[i][p] = a.P[(((size_t) t*HCT_HC + i)*D::NP + p)*D::NRP + tid];
            }
        }
    }
    const float fe = hct_row_scale(a, t), fs = SH ? hct_sh_scale(a, t) : 0.0f;
#pragma unroll
    for (int i = 0; i < HCT_HC; ++i) {
        f[i] = hct_combine(a, t, i);
        q[i] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < D::NE/512; ++j) {
        const int d = tid + j*512;
        float y = a.bo[(size_t) t*D::NE + d]*fe;
        if constexpr (SH) {
            y += a.sh[(size_t) t*D::NE + d]*fs;
        }
#pragma unroll
        for (int i = 0; i < HCT_HC; ++i) {
            v[i][j] = a.R[(size_t) t*D::NIN + i*D::NE + d] + y*f[i];
        }
    }
#pragma unroll
    for (int i = 0; i < HCT_HC; ++i) {
#pragma unroll
        for (int j = 0; j < D::NE/512; ++j) {
            q[i] += v[i][j]*v[i][j];
            a.res_out[(size_t) t*D::NIN + i*D::NE + tid + j*512] = v[i][j];
        }
        q[i] = hct_sum32(q[i]);
        if ((tid & 31) == 0) {
            red[tid >> 5][i] = q[i];
        }
    }
    __syncthreads();
    if (tid < HCT_HC) {
        float s = 0.0f;
        for (int k = 0; k < 16; ++k) {
            s += red[k][tid];
        }
        ri[tid] = rsqrtf(s/D::NE + a.eps);
        a.rinv[t*HCT_HC + tid] = ri[tid];
    }
    __syncthreads();
    if (tid < D::NDI) {
        float z = 0.0f;
#pragma unroll
        for (int i = 0; i < HCT_HC; ++i) {
            float u = 0.0f;
#pragma unroll
            for (int p = 0; p < D::NP; ++p) {
                u += pv[i][p];
            }
            z += u*ri[i];
        }
        if (tid >= D::NLO) {
            a.zinj[t*HCT_HC + tid - D::NLO] = z;
        } else {
            const float y = z*a.lo_s + a.lo_b;
            a.lo[(size_t) t*D::NLO + tid] = __float2half(y/(1.0f + expf(-y)));
        }
    }
}

template <typename D, bool SH, int FT>
static __global__ void __launch_bounds__(HCT_TPB*32) hct_down_mid(const hct_kargs a, const int n_down) {
    hct_down_mid_block<D, SH, FT>(a, n_down);
}

// 8 tiles a block: 32 channels, one q8_1 block a token. inject_out is written here: hct_mid's blocks may still read
// inputs whose memory it takes
// JOIN: in hct_all, the weights asked for before the wait for hct_mid's blocks, what these wrote read past the L1
template <typename D, int FT, bool JOIN>
static __device__ __forceinline__ void hct_up_block(const hct_kargs & a, const int bx, unsigned * cnt, const int n_up) {
    const int T = FT > 0 ? FT : a.T;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, U = bx*8 + warp;
    const int g = lane >> 2, t4 = lane & 3, st = g & 3;   // rows g and g + 8 of the tile: stream st, channels g >> 2 and (g >> 2) + 2
    constexpr int NG = FT < 0 ? 2 : 1, MT = 8*NG;
    __shared__ __align__(16) half hs[MT][D::NLO + 8];
    __shared__ float ri[MT][HCT_HC], sm[MT][32];
    uint4 w[D::UW];
    const uint4 * qp = a.uq + (size_t) U*D::UW*32 + lane;
#pragma unroll
    for (int i = 0; i < D::UW; ++i) {
        w[i] = qp[i*32];
    }
    if constexpr (JOIN) {
        block_wait(cnt, T, n_up);
    }
    float rr[4*NG];
#pragma unroll
    for (int e = 0; e < 4*NG; ++e) {
        const int d = U*4 + ((e >> 1) & 1)*2 + (g >> 2), tok = (e >> 2)*8 + 2*t4 + (e & 1);
        rr[e] = tok < T ? hct_ldw<JOIN>(a.res_out + (size_t) tok*D::NIN + st*D::NE + d)*a.gamma[st*D::NE + d] : 0.0f;
    }
    if (tid < T*HCT_HC) {
        ri[tid/HCT_HC][tid % HCT_HC] = hct_ldw<JOIN>(a.rinv + tid);
        if (bx == 0) {
            a.inj_out[tid] = hct_ldw<JOIN>(a.zinj + tid);
        }
    }
    constexpr int HV = D::NLO/8, IT = (MT*HV + 255)/256;
    uint4 hv[IT];
#pragma unroll
    for (int i = 0; i < IT; ++i) {
        const int x = tid + i*256;
        hv[i] = x < T*HV ? hct_ldw<JOIN>((const uint4 *) a.lo + x) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < IT; ++i) {
        const int x = tid + i*256;
        if (x < MT*HV) {
            ((uint4 *) &hs[x/HV][0])[x % HV] = hv[i];
        }
    }
    __syncthreads();
    float acc[4*NG] = {};
    const half * sp = a.us + (size_t) U*D::UW*16;
#pragma unroll
    for (int i = 0; i < D::UW; ++i) {
        const uint32_t ws[4] = { w[i].x, w[i].y, w[i].z, w[i].w };
        float c[NG][4] = {};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k0 = (i*2 + h)*16 + 2*t4;
            const uint32_t aa[4] = { hct_s8x2(ws[2*h], 0), hct_s8x2(ws[2*h], 1), hct_s8x2(ws[2*h + 1], 0), hct_s8x2(ws[2*h + 1], 1) };
#pragma unroll
            for (int q = 0; q < NG; ++q) {
                hct_mma(c[q], aa, *(const uint32_t *) &hs[q*8 + g][k0], *(const uint32_t *) &hs[q*8 + g][k0 + 8]);
            }
        }
        const float s0 = __half2float(sp[i*16 + g]), s1 = __half2float(sp[i*16 + g + 8]);
#pragma unroll
        for (int q = 0; q < NG; ++q) {
            acc[q*4] += c[q][0]*s0; acc[q*4 + 1] += c[q][1]*s0; acc[q*4 + 2] += c[q][2]*s1; acc[q*4 + 3] += c[q][3]*s1;
        }
    }
#pragma unroll
    for (int e = 0; e < 4*NG; ++e) {
        const int dd = ((e >> 1) & 1)*2 + (g >> 2), tok = (e >> 2)*8 + 2*t4 + (e & 1);
        float m = tok < T ? rr[e]*ri[tok][st]/(1.0f + expf(-acc[e])) : 0.0f;
        m += __shfl_xor_sync(0xffffffff, m, 4, 32);
        m += __shfl_xor_sync(0xffffffff, m, 8, 32);
        if (st == 0 && tok < T) {
            m *= a.pre_scale;
            a.mixed[(size_t) tok*D::NE + U*4 + dd] = m;
            sm[tok][warp*4 + dd] = m;
        }
    }
    if (!a.q8) {
        return;
    }
    __syncthreads();
    for (int q = 0, tok = warp; q < NG && tok < T; ++q, tok += 8) {
        // quantize_q8_1's arithmetic, a warp a token
        const float v = sm[tok][lane];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o, 32));
        }
        const float sum = hct_sum32(v), d = amax/127.0f;
        block_q8_1 & y = a.q8[(size_t) tok*(D::NE/32) + bx];
        y.qs[lane] = amax == 0.0f ? 0 : roundf(v/d);
        if (lane == 0) {
            y.ds = make_half2(d, sum);
        }
    }
}

template <typename D, bool SH, int FT>
static __global__ void __launch_bounds__(256, 1) hct_up(const hct_kargs a) {
    hct_up_block<D, FT, false>(a, blockIdx.x, nullptr, 0);
    tail_prefetch(a.pf, a.pfb);
}

// the three in one launch: hct_down's blocks, hct_mid's, hct_up's. Those of hct_up ask for their weights, then wait for hct_mid's
template <typename D, bool SH, int FT>
static __global__ void __launch_bounds__(HCT_TPB*32) hct_all(const hct_kargs a, const int n_down) {
    unsigned * cnt = g_hct_cnt[a.slot];
    const int T = FT > 0 ? FT : a.T, b = blockIdx.x;
    if (b < n_down + T) {
        hct_down_mid_block<D, SH, FT>(a, n_down);
        if (b >= n_down) {
            block_signal(cnt + 8);
        }
    } else if (threadIdx.x < 256) {
        hct_up_block<D, FT, true>(a, b - n_down - T, cnt + 8, D::NTU/8);
    }
}

// several routed rows a token: their weighted sum first (a block a token), as qwen4_hc_block_value without the shared expert
static __global__ void hct_reduce(const float * experts, const float * expert_scale, const float * weights, const int n_used,
        const int n_embd, float * out) {
    const size_t first = (size_t) blockIdx.x*n_used;
    for (int e = threadIdx.x; e < n_embd; e += blockDim.x) {
        float v[HCT_MAX_EXPERTS];
#pragma unroll
        for (int x = 0; x < HCT_MAX_EXPERTS; ++x) {
            v[x] = x < n_used ? experts[(first + x)*n_embd + e] : 0.0f;
        }
        float s = 0.0f;
#pragma unroll
        for (int x = 0; x < HCT_MAX_EXPERTS; ++x) {
            if (x < n_used) {
                s += v[x]*(expert_scale ? expert_scale[first + x] : 1.0f)*(weights ? weights[first + x] : 1.0f);
            }
        }
        out[(size_t) blockIdx.x*n_embd + e] = s;
    }
}

// ---------------------------------------------------------------- the copies

// GGML_CUDA_DENSE_S128=0: the dense matrices keep Q8_0's scales
static bool dnt_s128() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_DENSE_S128"); return !e || atoi(e) != 0; }();
    return on;
}

// w's Q8_0 rows (nrows of nb blocks) in tiles, lossless: the codes, then the scales, ggml_nbytes(w) in all when nrows is a
// multiple of 16. Tile r's line j is row 16r + j, or (up) channel 4r + j / 4 of stream j % 4. Lane 4 (j % 8) + t of block i holds
// the codes 2t, 2t + 1 (lines j, j + 8), then 2t + 8.., 2t + 16.., 2t + 24..: the operand A of m16n8k16 for columns 32i..32i + 15
// and 32i + 16..32i + 31. Scales [r][i][j]
static __global__ void hct_pack(const block_q8_0 * w0, const int nrows, const bool up, const int n_embd, const int nb, uint4 * q, half * s) {
    const int r = blockIdx.x, j = threadIdx.x & 15, kk = threadIdx.x >> 4;   // 16 lines x 16 codes
    // inject's 4 rows: lines 0 - 3, and 2, 3 again as lines 8, 9 (the pairs of qwen4_hc_down_inject_tiles_body)
    const int row = up ? (j & 3)*n_embd + 4*r + (j >> 2) : nrows < 16 && j >= 8 ? j - 8 + nrows/2 : 16*r + j;
    const block_q8_0 * w = w0 + (size_t) row*nb;
    const bool on = row < nrows;
    for (int i = 0; i < nb; ++i) {
        const size_t o = (size_t) r*nb + i;
        if (kk == 0) {
            s[o*16 + j] = on ? *(const half *) &w[i].d : __float2half(0.0f);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint8_t * dst = (uint8_t *) &q[o*32 + (j & 7)*4 + ((kk & 7) >> 1)];
            dst[(2*h + (kk >> 3))*4 + (j >> 3)*2 + (kk & 1)] = on ? (uint8_t) w[i].qs[16*h + kk] : 0;
        }
    }
}

// the rows back: a thread a block of 32 (line j of tile r, block i), OUT block_q8_0 or half (the values)
template <typename OUT>
static __global__ void dnt_unpack128(const void * base, const int nrows, const int nb, OUT * out) {
    const int x = blockIdx.x*blockDim.x + threadIdx.x, r = x/(16*nb), j = x/nb % 16, i = x % nb;
    if (r >= nrows/16) {
        return;
    }
    const int row = 16*r + j;
    const ggml_cuda_hc_tile_line l(base, nrows, nb, r, j);   // its codes only: the scales are [r][i / 4][j] here
    const half d = ((const half *) ((const char *) base + (size_t) nrows*nb*32))[((size_t) r*(nb/4) + i/4)*16 + j];
    uint32_t u[8];
    l.block(i, u);
    if constexpr (std::is_same_v<OUT, half>) {
        const float f = __half2float(d);
        half * o = out + ((size_t) row*nb + i)*QK8_0;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            o[k] = __float2half((float) (int8_t) (u[k >> 2] >> ((k & 3)*8))*f);
        }
    } else {
        uint16_t * o = (uint16_t *) &out[(size_t) row*nb + i];
        memcpy(o, &d, 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o[1 + 2*k] = (uint16_t) u[k];
            o[2 + 2*k] = (uint16_t) (u[k] >> 16);
        }
    }
}

// a dense matrix in tiles with QEngine's scales (its quantize_w8): one per 128 columns, [r][i / 4][j]; the codes rounded again from Q8_0's values.
// A scale per 32 costs 0.125 ms a pass of 3 tokens in its chain (gh/qverify4, RTX 3090)
static __global__ void dnt_pack128(const block_q8_0 * w0, const int nb, uint4 * q, half * s) {
    const int r = blockIdx.x, j = threadIdx.x & 15, kk = threadIdx.x >> 4;   // 16 lines x 16 codes
    const block_q8_0 * w = w0 + (size_t) (16*r + j)*nb;
    for (int g = 0; g < nb/4; ++g) {
        float mx = 0.0f;
        for (int b = 0; b < 4; ++b) {
            const float d = fabsf(__half2float(*(const half *) &w[4*g + b].d));
            for (int k = 0; k < 32; ++k) {
                mx = fmaxf(mx, fabsf((float) w[4*g + b].qs[k])*d);
            }
        }
        const half  hs = __float2half(mx/127.0f);
        const float is = __half2float(hs) > 0.0f ? 1.0f/__half2float(hs) : 0.0f;
        if (kk == 0) {
            s[((size_t) r*(nb/4) + g)*16 + j] = hs;
        }
        for (int b = 0; b < 4; ++b) {
            const float d = __half2float(*(const half *) &w[4*g + b].d);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float v = fminf(127.0f, fmaxf(-127.0f, roundf((float) w[4*g + b].qs[16*h + kk]*d*is)));
                uint8_t * dst = (uint8_t *) &q[((size_t) r*nb + 4*g + b)*32 + (j & 7)*4 + ((kk & 7) >> 1)];
                dst[(2*h + (kk >> 3))*4 + (j >> 3)*2 + (kk & 1)] = (uint8_t) (int8_t) (int) v;
            }
        }
    }
}

template <typename OUT>
static __global__ void hct_unpack(const void * base, const int nrows, const bool up, const int n_embd, const int nb, OUT * out) {
    const int x = blockIdx.x*blockDim.x + threadIdx.x, r = x/(16*nb), j = x/nb % 16, i = x % nb;
    if (r >= nrows/16) {
        return;
    }
    const int row = up ? (j & 3)*n_embd + 4*r + (j >> 2) : 16*r + j;
    const ggml_cuda_hc_tile_line l(base, nrows, nb, r, j);
    uint32_t u[8];
    l.block(i, u);
    if constexpr (std::is_same_v<OUT, half>) {
        const float d = l.scale(i);
        half2 * o = (half2 *) (out + ((size_t) row*nb + i)*QK8_0);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t w = u[k >> 1] >> ((k & 1)*16);
            o[k] = make_half2(__float2half((float) (int8_t) w*d), __float2half((float) (int8_t) (w >> 8)*d));
        }
    } else {
        uint16_t * o = (uint16_t *) &out[(size_t) row*nb + i];
        const half d = l.s[(size_t) i*16];
        memcpy(o, &d, 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o[1 + 2*k] = (uint16_t) u[k];
            o[2 + 2*k] = (uint16_t) (u[k] >> 16);
        }
    }
}

struct hct_copy {
    const void * data;       // the down or up matrix
    const void * inject;     // down: the inject matrix packed with it
    const void * buffer;
    int device;
    std::string name;
    int n_embd, n_lo;
    bool up;
    bool dense = false;      // a dense matrix (GGML_CUDA_DENSE_TILES), no inject matrix: d_rows rows of d_nb blocks
    int d_rows = 0, d_nb = 0;
    size_t q_bytes, w_bytes, i_bytes, bytes;   // the codes, codes + scales, inject's tile (down), the bytes added in VRAM
    char * mem = nullptr;                      // the bytes added: inject's tile (none for an up matrix)
    const char * tiles() const { return (const char *) data; }
    const char * inj() const { return mem; }
    int nrows() const { return dense ? d_rows : up ? HCT_HC*n_embd : n_lo; }
    int nb() const { return dense ? d_nb : (up ? n_lo : HCT_HC*n_embd)/QK8_0; }
    int chunk = -1;
    bool placed = false, failed = false, written = false;
};
struct hct_chunk { void * base; int device, n_live; };

static std::mutex g_hct_mutex;
static std::vector<hct_copy> g_hct_copies;                       // noted, in order
static std::atomic<int> g_hct_n_replaced{0};                     // matrices whose rows are gone
static std::unordered_map<const void *, size_t> g_hct_index;     // written ones, by data
static std::vector<hct_chunk> g_hct_chunks;
static std::unordered_map<std::string, const void *> g_hct_inject;   // "buffer/name" of a down -> its inject
static bool g_hct_todo[GGML_CUDA_MAX_DEVICES] = {};

static bool hct_name_part(const char * name, const char * part) {
    const char * p = strstr(name, "hc_attn_");
    p = p ? p : strstr(name, "hc_ffn_");
    p = p ? p : strstr(name, "output_hc_");      // the last mixer: no inject
    return p && strstr(p, part);
}
static std::string hct_key(const void * buffer, std::string name, const char * part) {
    const size_t p = name.rfind(part);
    if (p != std::string::npos) {
        name.erase(p, strlen(part));
    }
    char b[32];
    snprintf(b, sizeof(b), "%p/", buffer);
    return b + name;
}

// whether the tiles take this matrix. Fills c's shape
static bool hct_shape(const ggml_tensor * t, const int device, hct_copy & c) {
    if (ggml_cuda_hc_tiles_min() == 0 || device < 0 || device >= ggml_cuda_info().device_count ||
            ggml_cuda_highest_compiled_arch(ggml_cuda_info().devices[device].cc) < GGML_CUDA_CC_AMPERE ||
            !GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    if (t->type != GGML_TYPE_Q8_0 || t->view_src || !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1) {
        return false;
    }
    const auto take = [&](int ne, int nlo) -> bool {
        const bool down = t->ne[0] == HCT_HC*ne && t->ne[1] == nlo && hct_name_part(t->name, "_down");
        const bool up   = t->ne[0] == nlo && t->ne[1] == HCT_HC*ne && hct_name_part(t->name, "_up");
        if (!down && !up) {
            return false;
        }
        c.n_embd = ne; c.n_lo = nlo; c.up = up;
        const size_t lines = t->ne[1], nb = t->ne[0]/QK8_0;
        c.q_bytes = lines*nb*QK8_0;
        c.w_bytes = (c.q_bytes + lines*nb*sizeof(half) + 255) & ~(size_t) 255;
        c.i_bytes = down ? (16*nb*(QK8_0 + sizeof(half)) + 255) & ~(size_t) 255 : 0;
        c.bytes = c.i_bytes;
        return true;
    };
    if (take(hct_q4::NE, hct_q4::NLO) || take(hct_fn::NE, hct_fn::NLO)) {
        return true;
    }
    // the products of the linear and full attentions of Qwen4: in (12288 x 2048 with its gates) and out (2048 x 4096)
    const int dense = ggml_cuda_dense_tiles_on();
    const bool in  = ((dense & 1) && t->ne[0] == 2048 && (    // (attn_qkv_gate and ssm_beta_alpha in the file: the loader gives their halves)
        (t->ne[1] == 8192 && strstr(t->name, "attn_qkv.weight")) || (t->ne[1] == 4096 && strstr(t->name, "attn_gate.weight")) ||
        (t->ne[1] == 32 && (strstr(t->name, "ssm_beta.weight") || strstr(t->name, "ssm_alpha.weight"))) ||
        (t->ne[1] == 8192 && strstr(t->name, "ple_key.weight")) || (t->ne[1] == 2048 && strstr(t->name, "ple_value.weight")))) ||   // (Q8_0 only)
        ((dense & 4) && t->ne[0] == 2048 && ((t->ne[1] == 8192 && strstr(t->name, "attn_q.weight")) ||   // the full attention's, in one launch
            (t->ne[1] == 512 && (strstr(t->name, "attn_k.weight") || strstr(t->name, "attn_v.weight")))));
    const bool out = (dense & 2) && t->ne[0] == 4096 && t->ne[1] == 2048 && (strstr(t->name, "ssm_out.weight") || strstr(t->name, "attn_output.weight"));
    if (!in && !out) {
        return false;
    }
    c.dense = true; c.up = false; c.n_embd = 0; c.n_lo = 0;
    c.d_rows = (int) t->ne[1]; c.d_nb = (int) (t->ne[0]/QK8_0);
    c.q_bytes = (size_t) c.d_rows*c.d_nb*QK8_0;
    c.w_bytes = (c.q_bytes + (size_t) c.d_rows*c.d_nb*sizeof(half) + 255) & ~(size_t) 255;
    c.i_bytes = c.bytes = 0;
    return true;
}

size_t ggml_cuda_hc_tiles_weight_bytes(const ggml_tensor * t, int device) {
    hct_copy c;
    return hct_shape(t, device, c) ? c.bytes : 0;
}

void ggml_cuda_hc_tiles_note(const ggml_tensor * t, const void * buffer, int device) {
    if (ggml_cuda_hc_tiles_min() == 0 || !t->data) {
        return;
    }
    if (t->type == GGML_TYPE_Q8_0 && t->ne[1] == HCT_HC && hct_name_part(t->name, "_inject")) {
        std::lock_guard<std::mutex> lock(g_hct_mutex);
        g_hct_inject[hct_key(buffer, t->name, "_inject")] = t->data;
        return;
    }
    hct_copy c;
    if (!hct_shape(t, device, c)) {
        return;
    }
    c.data = t->data; c.inject = nullptr; c.buffer = buffer; c.device = device; c.name = t->name;
    std::lock_guard<std::mutex> lock(g_hct_mutex);
    g_hct_copies.push_back(c);
    g_hct_todo[device] = true;
}

// one allocation for every copy noted and not placed yet
static void hct_reserve_locked(int device) {
    size_t bytes = 0;
    int n = 0;
    for (const hct_copy & c : g_hct_copies) {
        if (c.device == device && !c.placed && !c.failed) {
            bytes += c.bytes;
            n++;
        }
    }
    if (n == 0) {
        return;
    }
    ggml_cuda_set_device(device);
    void * base = nullptr;
    const bool ok = bytes == 0 || cudaMalloc(&base, bytes) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: CUDA%d: no VRAM for %.1f MiB of hyper-connection tiles: these boundaries keep the other kernels\n",
                __func__, device, bytes/1048576.0);
    } else {
        GGML_LOG_INFO("%s: CUDA%d: %.1f MiB more for the tiles of %d hyper-connection matrices, in the place of their rows (GGML_CUDA_HC_TILES)\n", __func__,
                device, bytes/1048576.0, n);
        g_hct_chunks.push_back({ base, device, n });
    }
    size_t used = 0;
    for (hct_copy & c : g_hct_copies) {
        if (c.device == device && !c.placed && !c.failed) {
            c.failed = !ok;
            if (ok) {
                c.placed = true;
                c.mem = (char *) base + used;
                c.chunk = (int) g_hct_chunks.size() - 1;
                used += c.bytes;
            }
        }
    }
}

void ggml_cuda_hc_tiles_reserve(int device) {
    if (ggml_cuda_hc_tiles_min() == 0 || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_hct_mutex);
    hct_reserve_locked(device);
}

static void hct_write_inject(const hct_copy & c, cudaStream_t stream) {
    char * m = const_cast<char *>(c.inj());
    const int nb = c.nb();
    hct_pack<<<1, 256, 0, stream>>>((const block_q8_0 *) c.inject, HCT_HC, false, c.n_embd, nb, (uint4 *) m, (half *) (m + 16*(size_t) nb*QK8_0));
    CUDA_CHECK(cudaGetLastError());
}
// c's matrix to tiles, in the place of its rows (tmp: w_bytes of scratch); waits for nothing
static void hct_write(const hct_copy & c, void * tmp, cudaStream_t stream) {
    char * to = (char *) tmp;
    const int nrows = c.nrows(), nb = c.nb();
    if (c.dense && dnt_s128()) {
        dnt_pack128<<<nrows/16, 256, 0, stream>>>((const block_q8_0 *) c.data, nb, (uint4 *) to, (half *) (to + c.q_bytes));
    } else {
        hct_pack<<<nrows/16, 256, 0, stream>>>((const block_q8_0 *) c.data, nrows, c.up, c.n_embd, nb, (uint4 *) to, (half *) (to + c.q_bytes));
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void *>(c.data), to, c.q_bytes/QK8_0*sizeof(block_q8_0), cudaMemcpyDeviceToDevice, stream));
    if (!c.up && !c.dense && c.inject) {
        hct_write_inject(c, stream);
    }
}
template <typename OUT>
static void hct_unpack_launch(const hct_copy & c, OUT * out, cudaStream_t stream) {
    const int nrows = c.nrows(), nb = c.nb();
    if (c.dense && dnt_s128()) {
        dnt_unpack128<OUT><<<(nrows*nb + 255)/256, 256, 0, stream>>>(c.data, nrows, nb, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    hct_unpack<OUT><<<(nrows*nb + 255)/256, 256, 0, stream>>>(c.data, nrows, c.up, c.n_embd, nb, out);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_hc_tiles_prepare(int device, cudaStream_t stream) {
    if (ggml_cuda_hc_tiles_min() == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_hct_mutex);
    if (!g_hct_todo[device]) {
        return;
    }
    g_hct_todo[device] = false;
    hct_reserve_locked(device);
    size_t need = 0;
    for (const hct_copy & c : g_hct_copies) {
        need = c.device == device && c.placed && !c.written ? std::max(need, c.w_bytes) : need;
    }
    void * tmp = nullptr;
    if (need > 0 && cudaMalloc(&tmp, need) != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: CUDA%d: no VRAM for %.1f MiB of scratch: the hyper-connection matrices keep their rows\n", __func__, device, need/1048576.0);
        return;
    }
    int n = 0;
    for (size_t i = 0; i < g_hct_copies.size(); ++i) {
        hct_copy & c = g_hct_copies[i];
        if (c.device != device || !c.placed || c.written) {
            continue;
        }
        if (!c.up && !c.dense && c.name.find("output_hc_") == std::string::npos) {
            const auto it = g_hct_inject.find(hct_key(c.buffer, c.name, "_down"));
            if (it == g_hct_inject.end()) {
                GGML_LOG_WARN("%s: %s: no Q8_0 inject matrix beside it, its boundary keeps the other kernels\n", __func__, c.name.c_str());
                continue;
            }
            c.inject = it->second;
        }
        hct_write(c, tmp, stream);
        c.written = true;
        g_hct_index[c.data] = i;
        n++;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (tmp) {
        CUDA_CHECK(cudaFree(tmp));
        g_hct_n_replaced += n;
    }
    GGML_LOG_INFO("%s: CUDA%d: %d hyper-connection matrices tiled\n", __func__, device, n);
}

void ggml_cuda_hc_tiles_release(const void * buffer) {
    if (ggml_cuda_hc_tiles_min() == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_hct_mutex);
    std::vector<hct_copy> kept;
    for (const hct_copy & c : g_hct_copies) {
        if (c.buffer != buffer) {
            kept.push_back(c);
            continue;
        }
        g_hct_n_replaced -= c.written;
        if (c.placed && --g_hct_chunks[c.chunk].n_live == 0) {
            hct_chunk & k = g_hct_chunks[c.chunk];
            ggml_cuda_set_device(k.device);
            if (k.base) {
                CUDA_CHECK(cudaFree(k.base));
            }
            k.base = nullptr;
        }
    }
    if (kept.size() == g_hct_copies.size()) {
        return;
    }
    g_hct_copies.swap(kept);
    g_hct_index.clear();
    for (size_t i = 0; i < g_hct_copies.size(); ++i) {
        if (g_hct_copies[i].written) {
            g_hct_index[g_hct_copies[i].data] = i;
        }
    }
    const std::string head = hct_key(buffer, "", "_down");
    for (auto it = g_hct_inject.begin(); it != g_hct_inject.end();) {
        it = it->first.compare(0, head.size(), head) == 0 ? g_hct_inject.erase(it) : std::next(it);
    }
}

// ---------------------------------------------------------------- the readers of a replaced matrix

// the replaced matrix t is (a view of), false: none
static bool hct_replaced(const ggml_tensor * t, hct_copy & c) {
    if (g_hct_n_replaced.load(std::memory_order_relaxed) == 0 || !t || t->type != GGML_TYPE_Q8_0) {
        return false;
    }
    while (t->view_src) {
        t = t->view_src;
    }
    std::lock_guard<std::mutex> lock(g_hct_mutex);
    const auto it = g_hct_index.find(t->data);
    if (it == g_hct_index.end() || t->type != GGML_TYPE_Q8_0) {
        return false;
    }
    c = g_hct_copies[it->second];
    return true;
}

bool ggml_cuda_hc_tiles_any(const ggml_tensor * t) {
    hct_copy c;
    return hct_replaced(t, c);
}

int ggml_cuda_hc_tiles_kind(const ggml_tensor * t) {
    hct_copy c;
    return t->view_src || !hct_replaced(t, c) ? 0 : c.dense && dnt_s128() ? 4 : c.up ? 2 : 1;
}

const void * ggml_cuda_hc_tiles_inject(const ggml_tensor * w_down, const ggml_tensor * w_inject) {
    hct_copy c;
    return hct_replaced(w_down, c) && !c.up && c.inject == w_inject->data ? c.inj() : nullptr;
}

ggml_cuda_hc_tiles_plain::ggml_cuda_hc_tiles_plain(ggml_backend_cuda_context & ctx, const ggml_tensor * w) : w(w), mem(ctx.pool()) {
    hct_copy c;
    if (!hct_replaced(w, c)) {
        return;
    }
    char * rows = mem.alloc(c.q_bytes/QK8_0*sizeof(block_q8_0));
    hct_unpack_launch(c, (block_q8_0 *) rows, ctx.stream());
    t = *w;
    t.data = rows + ((const char *) w->data - (const char *) c.data);
    this->w = &t;
}

void ggml_cuda_hc_tiles_to_f16(const ggml_tensor * w, half * out, cudaStream_t stream) {
    hct_copy c;
    GGML_ASSERT(!w->view_src && hct_replaced(w, c));
    hct_unpack_launch(c, out, stream);
}

// a stream of its own for the host's accesses, and 2 - 3 MB of device memory
struct hct_host {
    cudaStream_t stream = nullptr;
    void * tmp = nullptr;
    explicit hct_host(const hct_copy & c) {
        ggml_cuda_set_device(c.device);
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMalloc(&tmp, c.w_bytes));
    }
    ~hct_host() {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(tmp));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }
};

void ggml_cuda_hc_tiles_read(const ggml_tensor * t, void * data, size_t offset, size_t size, size_t n_copies, size_t stride_t, size_t stride_data) {
    hct_copy c;
    GGML_ASSERT(hct_replaced(t, c));
    hct_host h(c);
    hct_unpack_launch(c, (block_q8_0 *) h.tmp, h.stream);
    const char * from = (const char *) h.tmp + ((const char *) t->data - (const char *) c.data) + offset;
    for (size_t i = 0; i < n_copies; ++i) {
        CUDA_CHECK(cudaMemcpyAsync((char *) data + i*stride_data, from + i*stride_t, size, cudaMemcpyDeviceToHost, h.stream));
    }
}

// the down matrix whose inject matrix t is (a view of)
static bool hct_inject_of(const ggml_tensor * t, hct_copy & c) {
    if (g_hct_n_replaced.load(std::memory_order_relaxed) == 0 || !t || t->type != GGML_TYPE_Q8_0) {
        return false;
    }
    while (t->view_src) {
        t = t->view_src;
    }
    if (t->ne[1] != HCT_HC) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_hct_mutex);
    for (const hct_copy & x : g_hct_copies) {
        if (x.written && !x.up && x.inject == t->data) {
            c = x;
            return true;
        }
    }
    return false;
}

bool ggml_cuda_hc_tiles_tracks(const ggml_tensor * t) {
    hct_copy c;
    return hct_replaced(t, c) || hct_inject_of(t, c);
}

void ggml_cuda_hc_tiles_open(const ggml_tensor * t) {
    hct_copy c;
    if (!hct_replaced(t, c)) {
        return;   // an inject matrix keeps its rows
    }
    hct_host h(c);
    hct_unpack_launch(c, (block_q8_0 *) h.tmp, h.stream);
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void *>(c.data), h.tmp, c.q_bytes/QK8_0*sizeof(block_q8_0), cudaMemcpyDeviceToDevice, h.stream));
}

void ggml_cuda_hc_tiles_close(const ggml_tensor * t) {
    hct_copy c;
    if (hct_replaced(t, c)) {
        const hct_host h(c);
        hct_write(c, h.tmp, h.stream);
    } else if (hct_inject_of(t, c)) {
        const hct_host h(c);
        hct_write_inject(c, h.stream);
    }
}

// ---------------------------------------------------------------- launch

static const hct_copy * hct_find(const ggml_tensor * w, const int device) {
    const auto it = g_hct_index.find(w->data);
    return it != g_hct_index.end() && g_hct_copies[it->second].device == device ? &g_hct_copies[it->second] : nullptr;
}

bool ggml_cuda_hc_tiles_ready(int device, const ggml_cuda_hc_tiles_args & a) {
    if (ggml_cuda_hc_tiles_min() == 0 || a.T < ggml_cuda_hc_tiles_min() || (a.n_embd != hct_q4::NE && a.T < 3 && !getenv("GGML_CUDA_HC_TILES")) || a.T > ggml_cuda_step_rows(4) || a.hc != HCT_HC || a.n_used > HCT_MAX_EXPERTS) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_hct_mutex);
    const hct_copy * d = hct_find(a.w_down, device), * u = hct_find(a.w_up, device);
    return d && u && !d->up && u->up && d->inject == (a.w_inject ? a.w_inject->data : nullptr) && d->n_embd == a.n_embd && u->n_embd == a.n_embd && d->n_lo == u->n_lo;
}

// the counters of the launches whose last blocks wait for the others (hct_down_mid, moe-kf.cu's k_kf_route): a slot a context, as two contexts may
// run at the same time. -1: none left
int ggml_cuda_wait_slot(const ggml_backend_cuda_context * ctx) {
    static std::mutex mutex;
    static std::unordered_map<const void *, int> slots;
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = slots.find(ctx);
    if (it != slots.end()) {
        return it->second;
    }
    const int s = slots.size() < (size_t) GGML_CUDA_WAIT_SLOTS ? (int) slots.size() : -1;
    if (s >= 0) {
        slots.emplace(ctx, s);
    }
    return s;
}

template <typename D>
static void hct_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_tiles_args & a, hct_kargs k) {
    cudaStream_t stream = ctx.stream();
    const auto up = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const size_t T = a.T, n_P = up(T*HCT_HC*D::NP*D::NRP*sizeof(float)), n_lo = up(T*D::NLO*sizeof(half)), n_r = up(T*HCT_HC*sizeof(float));
    const size_t n_i = k.inj_out ? 0 : n_r;   // the last mixer: an inject nobody reads
    const bool reduce = a.block == nullptr && a.n_used > 1;
    static const int join = getenv("GGML_CUDA_HC_JOIN") ? atoi(getenv("GGML_CUDA_HC_JOIN")) : 1;
    k.slot = join ? ggml_cuda_wait_slot(&ctx) : -1;
    ggml_cuda_pool_alloc<char> tmp(ctx.pool(), n_P + n_lo + 2*n_r + n_i + (reduce ? T*D::NE*sizeof(float) : 0));
    char * m = tmp.get();
    k.P = (float *) m; k.lo = (half *) (m + n_P); k.zinj = (float *) (m + n_P + n_lo); k.rinv = (float *) (m + n_P + n_lo + n_r);
    if (n_i > 0) {
        k.inj_out = (float *) (m + n_P + n_lo + 2*n_r);
    }
    if (reduce) {
        float * y = (float *) (m + n_P + n_lo + 2*n_r + n_i);
        hct_reduce<<<a.T, 512, 0, stream>>>(a.experts, a.expert_scale, a.weights, a.n_used, D::NE, y);
        CUDA_CHECK(cudaGetLastError());
        k.bo = y; k.bw = k.bs = nullptr;
    }
    const auto run = [&](auto sh, auto ft) {
        constexpr bool SH = decltype(sh)::value;
        constexpr int  FT = decltype(ft)::value;
        constexpr int NBX = (D::NTD + HCT_TPB - 1)/HCT_TPB;
        if constexpr (D::NDI <= HCT_TPB*32) {
            if (k.slot >= 0 && join == 2) {
                constexpr int nd = NBX*(D::NIN/256);
                hct_all<D, SH, FT><<<nd + a.T + D::NTU/8, HCT_TPB*32, 0, stream>>>(k, nd);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (k.slot >= 0) {
                hct_down_mid<D, SH, FT><<<NBX*(D::NIN/256) + a.T, HCT_TPB*32, 0, stream>>>(k, NBX*(D::NIN/256));
            }
        } else {
            k.slot = -1;
        }
        if (k.slot < 0) {
            hct_down<D, SH, FT><<<dim3(NBX, D::NIN/256), HCT_TPB*32, 0, stream>>>(k);
            CUDA_CHECK(cudaGetLastError());
            hct_mid<D, SH, 0><<<a.T, 512, 0, stream>>>(k);
        }
        CUDA_CHECK(cudaGetLastError());
        hct_up<D, false, FT><<<D::NTU/8, 256, 0, stream>>>(k);
        CUDA_CHECK(cudaGetLastError());
    };
    const auto tokens = [&](auto sh) {
        switch (a.T) {
            case 2:  run(sh, std::integral_constant<int, 2>()); break;
            case 3:  run(sh, std::integral_constant<int, 3>()); break;
            case 4:  run(sh, std::integral_constant<int, 4>()); break;
            case 5:  run(sh, std::integral_constant<int, 5>()); break;
            case 6:  run(sh, std::integral_constant<int, 6>()); break;
            case 7:  run(sh, std::integral_constant<int, 7>()); break;
            case 8:  run(sh, std::integral_constant<int, 8>()); break;
            default:
                if (a.T > 8) {
                    run(sh, std::integral_constant<int, -2>());
                } else {
                    run(sh, std::integral_constant<int, 0>());
                }
                break;
        }
    };
    if (k.sh) {
        tokens(std::true_type());
    } else {
        tokens(std::false_type());
    }
}

void ggml_cuda_hc_tiles_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_tiles_args & a) {
    hct_kargs k = {};
    {
        std::lock_guard<std::mutex> lock(g_hct_mutex);
        const hct_copy * d = hct_find(a.w_down, ctx.device), * u = hct_find(a.w_up, ctx.device);
        GGML_ASSERT(d && u);
        const char * md = d->tiles(), * mu = u->tiles(), * mi = d->inj();
        k.dq = (const uint4 *) md; k.ds = (const half *) (md + d->q_bytes);
        k.iq = (const uint4 *) mi; k.is = (const half *) (mi + 16*(size_t) HCT_HC*a.n_embd);
        if (!a.w_inject) {   // the last mixer: its inject tile reads down's first one, for nothing
            k.iq = k.dq; k.is = k.ds;
        }
        k.uq = (const uint4 *) mu; k.us = (const half *) (mu + u->q_bytes);
    }
    k.R = a.residual; k.inj = a.inject; k.gamma = a.gamma;
    if (a.block) {
        k.bo = a.block;
    } else {
        k.bo = a.experts; k.bw = a.weights; k.bs = a.expert_scale; k.sh = a.sh; k.sh_logit = a.sh_logit;
    }
    k.res_out = a.res_out; k.inj_out = a.inject_out; k.mixed = a.mixed; k.q8 = (block_q8_1 *) a.mixed_q8_1;
    k.s1 = a.s1; k.b1 = a.b1; k.s2 = a.s2; k.b2 = a.b2; k.eps = a.eps; k.lo_s = a.lo_s; k.lo_b = a.lo_b; k.pre_scale = a.pre_scale;
    k.T = a.T; k.pf = a.pf; k.pfb = a.pfb;
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_INFO("%s: the hyper-connection boundary on tiles, from %d tokens (first: %d tokens, %s)\n", __func__,
                ggml_cuda_hc_tiles_min(), a.T, a.block ? "block output read" : "with the experts' reduction");
    }
    if (a.n_embd == hct_q4::NE) {
        hct_launch<hct_q4>(ctx, a, k);
    } else {
        hct_launch<hct_fn>(ctx, a, k);
    }
}

// ---------------------------------------------------------------- dense products

// Products of 1 to 8 tokens over Q8_0 matrices in tiles, the epilogue of a linear attention's in-projection in the same launch.
// Adapted from QEngine (bpx03, MIT, licenses/LICENSE-qengine; gemv_w8v_kernel and gemv_w8_conv, src/common/kernels): a block a tile of 16 rows, a few warps along
// the columns, all the tokens at once on the FP16 tensor cores, the causal convolution of the tile's channels after the sums.
// Two blocks of 32 columns at a time, the next two in flight. RTX 3090, Qwen4's in-projection (12288 x 2048) at 3 tokens, launches in a row: 34.0 us
// with the convolution, against 33.5 for mul_mat_vec_q and 4.4 for the convolution and the gates
enum { DNT_PLAIN, DNT_CONV, DNT_ALPHA, DNT_BETA };
struct dnt_part { const uint4 * q; const half * s; float * y; int ldy, first, kind; };
struct dnt_kargs {
    dnt_part p[4]; int np;
    const float * x; int ldx, nb, m;
    // conv: channel c of the state's row (3 values a channel), the weights [c][4], silu(sum) in out [t][n_ch]; the state after token tail_col in each slot
    const float * state; const int32_t * ids; int64_t state_row; const float * w; float * out; int n_ch, n_slots;
    float * slot[DNT_MAX_T]; int tail_col[DNT_MAX_T];
    const float * dt, * a; float * g, * beta; int H;           // gates: softplus(alpha + dt) a, sigmoid(beta)
};
static __device__ __forceinline__ uint4 hct_ld(const uint4 * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *p;
#endif
}
// X16: the activation in FP16, every 64 values in the first half of their place in FP32 (its writers work on parts of a row, and may write over what they read)
// NG: groups of 8 tokens, the weights read once for all
template <bool X16, bool S128, int NG>
static __global__ void dnt_mul(const dnt_kargs a) {
    __shared__ float red[8][32][NG][4];
    __shared__ float val[16][8*NG];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, npw = blockDim.x >> 5, g = lane >> 2, t4 = lane & 3, nu = a.nb/2, m = a.m;
    int ip = 0;
    while (ip + 1 < a.np && (int) blockIdx.x >= a.p[ip + 1].first) {
        ++ip;
    }
    const dnt_part & P = a.p[ip];
    const int r = blockIdx.x - P.first, ub = warp*nu/npw, ue = (warp + 1)*nu/npw;
    const uint4 * qp = P.q + (size_t) r*a.nb*32 + lane;
    const half  * sp = P.s + (size_t) r*(S128 ? a.nb/4 : a.nb)*16 + g;
    const float * xr[NG];
#pragma unroll
    for (int k = 0; k < NG; ++k) {
        xr[k] = a.x + (size_t) (k*8 + g < m ? k*8 + g : 0)*a.ldx + (X16 ? 0 : 2*t4);
    }
    float gacc[NG][4] = {};   // S128: the sums under the current scale
    uint4 n0 = {}, n1 = {};
    float acc[NG][4] = {};
    if (ub < ue) {
        n0 = hct_ld(qp + (size_t) ub*64); n1 = hct_ld(qp + (size_t) ub*64 + 32);
    }
    for (int u = ub; u < ue; ++u) {
        const uint4 w[2] = { n0, n1 };
        if (u + 1 < ue) {
            n0 = hct_ld(qp + (size_t) (u + 1)*64); n1 = hct_ld(qp + (size_t) (u + 1)*64 + 32);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = u*2 + i;
            const uint32_t ws[4] = { w[i].x, w[i].y, w[i].z, w[i].w };
            float c[NG][4] = {};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t aa[4] = { hct_s8x2(ws[2*h], 0), hct_s8x2(ws[2*h], 1), hct_s8x2(ws[2*h + 1], 0), hct_s8x2(ws[2*h + 1], 1) };
#pragma unroll
                for (int k = 0; k < NG; ++k) {
                    uint32_t b0 = 0, b1 = 0;
                    if (k*8 + g < m) {
                        if (X16) {
                            const half * xh = (const half *) xr[k] + 2*t4 + b*32 + (b >> 1)*64 + h*16;
                            b0 = *(const uint32_t *) xh; b1 = *(const uint32_t *) (xh + 8);
                        } else {
                            const float2 f0 = *(const float2 *) (xr[k] + b*32 + h*16), f1 = *(const float2 *) (xr[k] + b*32 + h*16 + 8);
                            b0 = hct_h2(f0.x, f0.y); b1 = hct_h2(f1.x, f1.y);
                        }
                    }
                    hct_mma(c[k], aa, b0, b1);
                }
            }
            const float s0 = S128 ? 0.0f : __half2float(sp[(size_t) b*16]), s1 = S128 ? 0.0f : __half2float(sp[(size_t) b*16 + 8]);
#pragma unroll
            for (int k = 0; k < NG; ++k) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (S128) {
                        gacc[k][e] += c[k][e];
                    } else {
                        acc[k][e] += c[k][e]*(e < 2 ? s0 : s1);
                    }
                }
            }
        }
        if (S128 && ((u & 1) || u + 1 == ue)) {
            const float s0 = __half2float(sp[(size_t) (u >> 1)*16]), s1 = __half2float(sp[(size_t) (u >> 1)*16 + 8]);
#pragma unroll
            for (int k = 0; k < NG; ++k) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[k][e] += gacc[k][e]*(e < 2 ? s0 : s1);
                    gacc[k][e] = 0.0f;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4*NG; ++i) {
        red[warp][lane][i >> 2][i & 3] = acc[i >> 2][i & 3];
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
    for (int k = 1; k < npw; ++k) {
#pragma unroll
        for (int i = 0; i < 4*NG; ++i) {
            acc[i >> 2][i & 3] += red[k][lane][i >> 2][i & 3];
        }
    }
    const int row = r*16;
#pragma unroll
    for (int j = 0; j < 2*NG; ++j) {
        const int n = j & 1, tok = (j >> 1)*8 + 2*t4 + n;
        const float * sum = acc[j >> 1];
        if (P.kind == DNT_PLAIN) {
            if (tok < m) {
                P.y[(size_t) tok*P.ldy + row + g] = sum[n]; P.y[(size_t) tok*P.ldy + row + g + 8] = sum[2 + n];
            }
        } else {
            val[g][tok] = sum[n]; val[g + 8][tok] = sum[2 + n];
        }
    }
    if (P.kind == DNT_PLAIN) {
        return;
    }
    __syncwarp();
    if (lane >= 16) {
        return;
    }
    const int c = row + lane;
    if (P.kind != DNT_CONV) {
        for (int t = 0; t < m; ++t) {
            const float v = val[lane][t];
            if (P.kind == DNT_ALPHA) {
                a.g[t*a.H + c] = gdn_gates_softplus(v + a.dt[c])*a.a[c];
            } else {
                a.beta[t*a.H + c] = gdn_gates_sigmoid(v);
            }
        }
        return;
    }
    const float * st = a.state + (a.ids ? (int64_t) a.ids[0]*a.state_row : 0) + (int64_t) c*3;
    float win[3 + 8*NG], wc[4];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        win[k] = st[k];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        wc[k] = a.w[c*4 + k];
    }
#pragma unroll
    for (int t = 0; t < 8*NG; ++t) {
        win[3 + t] = t < m ? val[lane][t] : 0.0f;
    }
#pragma unroll
    for (int t = 0; t < 8*NG; ++t) {
        if (t < m) {
            const float s = win[t]*wc[0] + win[t + 1]*wc[1] + win[t + 2]*wc[2] + win[t + 3]*wc[3];
            a.out[(size_t) t*a.n_ch + c] = s/(1.0f + expf(-s));
        }
    }
    for (int k = 0; k < a.n_slots; ++k) {
        float * o = a.slot[k] + (int64_t) c*3;
        const int tc = a.tail_col[k];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            o[j] = win[tc + j];
        }
    }
}

// the tiles of w, or of the whole tiles of rows it is a view of
static bool dnt_get(const ggml_tensor * w, const int device, dnt_part & p, int & tiles) {
    hct_copy c;
    if (ggml_cuda_dense_tiles_on() == 0 || !hct_replaced(w, c) || !c.dense || c.device != device || w->ne[0] != (int64_t) c.d_nb*QK8_0 || !ggml_is_contiguous(w)) {
        return false;
    }
    const size_t off = (const char *) w->data - (const char *) c.data, row = c.d_nb*sizeof(block_q8_0);
    if (off % (16*row) != 0 || w->ne[1] % 16 != 0) {
        return false;
    }
    const size_t r0 = off/row;
    p.q = (const uint4 *) ((const char *) c.data + r0*c.d_nb*QK8_0);
    p.s = (const half *) ((const char *) c.data + c.q_bytes) + r0*(dnt_s128() ? c.d_nb/4 : c.d_nb);
    tiles = (int) (w->ne[1]/16);
    return true;
}
static bool dnt_act(const ggml_tensor * x) {
    return x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->nb[1] % 8 == 0 && (uintptr_t) x->data % 8 == 0 && x->ne[1] >= 1 && x->ne[1] <= ggml_cuda_step_rows(1) &&
        x->ne[2] == 1 && x->ne[3] == 1;
}
static void dnt_launch(ggml_backend_cuda_context & ctx, dnt_kargs & k, const ggml_tensor * x, const int blocks, const bool x16 = false, cudaStream_t stream = nullptr) {
    if (!stream) {
        stream = ctx.stream();
    }
    k.x = (const float *) x->data; k.ldx = (int) (x->nb[1]/sizeof(float)); k.nb = (int) (x->ne[0]/QK8_0); k.m = (int) x->ne[1];
    const auto run = [&](auto ng) {
        constexpr int NG = decltype(ng)::value;
        const auto f = x16 ? (dnt_s128() ? dnt_mul<true, true, NG> : dnt_mul<true, false, NG>) : (dnt_s128() ? dnt_mul<false, true, NG> : dnt_mul<false, false, NG>);
        f<<<blocks, blocks > 200 ? 128 : 256, 0, stream>>>(k);
    };
    if (k.m > 8) {
        run(std::integral_constant<int, 2>());
    } else {
        run(std::integral_constant<int, 1>());
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_dense_tiles_noted(const ggml_tensor * w) {
    if (ggml_cuda_dense_tiles_on() == 0 || !w) {
        return false;
    }
    while (w->view_src) {
        w = w->view_src;
    }
    std::lock_guard<std::mutex> lock(g_hct_mutex);
    return std::any_of(g_hct_copies.begin(), g_hct_copies.end(), [&](const hct_copy & c) { return c.dense && !c.failed && c.data == w->data; });
}

bool ggml_cuda_dense_tiles_ready(const ggml_backend_cuda_context & ctx, const ggml_tensor * mm) {
    dnt_part p;
    int tiles = 0;
    return dnt_get(mm->src[0], ctx.device, p, tiles) && dnt_act(mm->src[1]) && mm->type == GGML_TYPE_F32 && mm->nb[0] == sizeof(float);
}

const char * ggml_cuda_dense_tiles_codes(const ggml_backend_cuda_context & ctx, const ggml_tensor * w, size_t & bytes) {
    dnt_part p;
    int tiles = 0;
    if (!dnt_get(w, ctx.device, p, tiles)) {
        return nullptr;
    }
    bytes = (size_t) w->ne[0]*w->ne[1];
    return (const char *) p.q;
}

static bool dnt_prompt_shape(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * dst) {
    return dnt_s128() && w->ne[0] % 128 == 0 && w->ne[1] % 16 == 0 && ggml_nrows(w) == w->ne[1] && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
        x->nb[1] % 8 == 0 && x->ne[2] == 1 && x->ne[3] == 1 && dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float);
}
bool ggml_cuda_dense_prompt_takes(const int device, const ggml_tensor * mm) {
    return mm->src[1]->ne[1] > ggml_cuda_step_rows(1) && dnt_prompt_shape(mm->src[0], mm->src[1], mm) && ggml_cuda_dense_tiles_noted(mm->src[0]) &&
        ggml_cuda_dense_prompt_ok(device, mm->src[0]->ne[0], mm->src[0]->ne[1]);
}

bool ggml_cuda_dense_tiles_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * dst) {
    dnt_kargs k = {};
    int tiles = 0;
    if (x->ne[1] > ggml_cuda_step_rows(1)) {
        return dnt_prompt_shape(w, x, dst) && dnt_get(w, ctx.device, k.p[0], tiles) && ggml_cuda_dense_prompt(ctx, k.p[0].q, k.p[0].s, (int) w->ne[0], tiles*16,
            (const float *) x->data, (int) (x->nb[1]/sizeof(float)), (float *) dst->data, (int) (dst->nb[1]/sizeof(float)), (int) x->ne[1],
            dst->src[GGML_SCHED_SCRATCH_SRC]);
    }
    if (!dnt_get(w, ctx.device, k.p[0], tiles) || !dnt_act(x) || dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    k.np = 1;
    k.p[0].y = (float *) dst->data; k.p[0].ldy = (int) (dst->nb[1]/sizeof(float));
    const bool x16 = ctx.x16_mm == dst;     // ggml_cuda_dense_x16_plan
    if (x16) {
        ctx.x16_mm = nullptr;
    }
    dnt_launch(ctx, k, x, tiles, x16);
    return true;
}

// n products of one activation over matrices in tiles, in one launch
bool ggml_cuda_dense_tiles_mul_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, ggml_tensor * const * dst, const int n, const ggml_tensor * x) {
    dnt_kargs k = {};
    int blocks = 0;
    if (n < 1 || n > 4 || !dnt_act(x)) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        int tiles = 0;
        if (!dnt_get(w[i], ctx.device, k.p[i], tiles) || dst[i]->type != GGML_TYPE_F32 || dst[i]->nb[0] != sizeof(float)) {
            return false;
        }
        k.p[i].y = (float *) dst[i]->data; k.p[i].ldy = (int) (dst[i]->nb[1]/sizeof(float)); k.p[i].first = blocks;
        blocks += tiles;
    }
    k.np = n;
    dnt_launch(ctx, k, x, blocks);
    return true;
}

// The gates of a linear attention whose alpha and beta are BF16 rows (the published Qwen4 files), one block a row: alpha's rows then beta's, sums in FP32;
// the activations of up to 8 tokens in flight together
static __global__ void __launch_bounds__(256) k_gdn_gates_bf16(const uint4 * __restrict__ alpha, const uint4 * __restrict__ beta, const float * __restrict__ x, const int ldx,
        const int n_in, const int m, const int H, const float * __restrict__ dt, const float * __restrict__ a, float * __restrict__ g, float * __restrict__ b) {
    constexpr int NT = 8;
    __shared__ float red[8][DNT_MAX_T];
    const int row = blockIdx.x, c = row % H, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint4 * w = (row < H ? alpha : beta) + (size_t) c*(n_in/8);
    for (int t0 = 0; t0 < m; t0 += NT) {
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = 0.0f;
        }
        for (int o = tid*8; o < n_in; o += 256*8) {
            const uint4 v = w[o/8];
            float4 xv[NT][2];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t0 + t < m) {
                    const float4 * xp = (const float4 *) (x + (size_t) (t0 + t)*ldx + o);
                    xv[t][0] = xp[0]; xv[t][1] = xp[1];
                }
            }
            const uint32_t u[4] = { v.x, v.y, v.z, v.w };
            float wf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wf[2*i] = __uint_as_float(u[i] << 16); wf[2*i + 1] = __uint_as_float(u[i] & 0xFFFF0000u);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t0 + t < m) {
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        acc[t] += wf[4*q]*xv[t][q].x + wf[4*q + 1]*xv[t][q].y + wf[4*q + 2]*xv[t][q].z + wf[4*q + 3]*xv[t][q].w;
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t < m) {
                float s = acc[t];
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    s += __shfl_xor_sync(0xFFFFFFFF, s, d, 32);
                }
                if (lane == 0) {
                    red[warp][t0 + t] = s;
                }
            }
        }
    }
    __syncthreads();
    if (tid < m) {
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            s += red[q][tid];
        }
        if (row < H) {
            g[tid*H + c] = gdn_gates_softplus(s + dt[c])*a[c];
        } else {
            b[tid*H + c] = gdn_gates_sigmoid(s);
        }
    }
}

bool ggml_cuda_dense_tiles_gdn(ggml_backend_cuda_context & ctx, const ggml_cuda_dense_tiles_gdn_args & a) {
    dnt_kargs k = {};
    const ggml_tensor * mm[4] = { a.qkv, a.z, a.alpha, a.beta };
    const int kind[4] = { DNT_CONV, DNT_PLAIN, DNT_ALPHA, DNT_BETA };
    int blocks = 0;
    const ggml_tensor * wa = a.alpha->src[0], * wb = a.beta->src[0];
    const bool bf = wa->type == GGML_TYPE_BF16 && wb->type == GGML_TYPE_BF16 && wa->ne[0] == a.qkv->src[1]->ne[0] && wb->ne[0] == wa->ne[0] && wa->ne[0] % 16 == 0 &&
        (uintptr_t) wa->data % 16 == 0 && (uintptr_t) wb->data % 16 == 0 && (uintptr_t) a.qkv->src[1]->data % 16 == 0 && a.qkv->src[1]->nb[1] % 16 == 0;
    for (int i = 0; i < (bf ? 2 : 4); ++i) {
        int tiles = 0;
        if (!mm[i] || !dnt_get(mm[i]->src[0], ctx.device, k.p[i], tiles)) {
            return false;
        }
        k.p[i].first = blocks; k.p[i].kind = kind[i];
        blocks += tiles;
    }
    if (!dnt_act(a.qkv->src[1]) || a.n_slots > DNT_MAX_T || a.alpha->src[0]->ne[1] != a.beta->src[0]->ne[1]) {
        return false;
    }
    k.np = bf ? 2 : 4;
    k.p[1].y = (float *) a.z->data; k.p[1].ldy = (int) (a.z->nb[1]/sizeof(float));
    k.state = a.state; k.ids = a.ids; k.state_row = a.state_row; k.w = a.w; k.out = a.out; k.n_ch = (int) a.qkv->src[0]->ne[1]; k.n_slots = a.n_slots;
    for (int i = 0; i < a.n_slots; ++i) {
        k.slot[i] = a.slot[i]; k.tail_col[i] = a.tail_col[i];
    }
    k.dt = a.dt; k.a = a.a; k.g = a.g; k.beta = a.beta_out; k.H = (int) a.alpha->src[0]->ne[1];
    const auto gates = [&](cudaStream_t stream) {
        const ggml_tensor * x = a.qkv->src[1];
        k_gdn_gates_bf16<<<2*k.H, 256, 0, stream>>>((const uint4 *) wa->data, (const uint4 *) wb->data, (const float *) x->data, (int) (x->nb[1]/sizeof(float)), (int) wa->ne[0],
                (int) x->ne[1], k.H, k.dt, k.a, k.g, k.beta);
        CUDA_CHECK(cudaGetLastError());
    };
    if (ggml_cuda_gdn_block_on() & 1) {
        // as QEngine: the gates' small products on a second stream while the in-projection and its convolution run, both done before the delta rule
        static cudaEvent_t forks[GGML_CUDA_MAX_DEVICES] = {}, joins[GGML_CUDA_MAX_DEVICES] = {};
        cudaEvent_t & ef = forks[ctx.device], & ej = joins[ctx.device];
        if (!ef) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ef, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ej, cudaEventDisableTiming));
        }
        dnt_kargs s = k;
        const int main_blocks = bf ? blocks : k.p[2].first;
        s.np = 2; s.p[0] = k.p[2]; s.p[1] = k.p[3];
        s.p[0].first = 0; s.p[1].first = k.p[3].first - main_blocks;
        k.np = 2;
        cudaStream_t st = ctx.stream(), side = ctx.stream(ctx.device, 3);
        CUDA_CHECK(cudaEventRecord(ef, st));
        CUDA_CHECK(cudaStreamWaitEvent(side, ef, 0));
        if (bf) {   // the short one second: the kernel launched after the other starts 4 us later in a CUDA graph
            dnt_launch(ctx, k, a.qkv->src[1], main_blocks);
            gates(side);
        } else {
            dnt_launch(ctx, s, a.qkv->src[1], blocks - main_blocks, false, side);
        }
        CUDA_CHECK(cudaEventRecord(ej, side));
        if (!bf) {
            dnt_launch(ctx, k, a.qkv->src[1], main_blocks);
        }
        CUDA_CHECK(cudaStreamWaitEvent(st, ej, 0));
        return true;
    }
    if (bf) {
        gates(ctx.stream());
    }
    dnt_launch(ctx, k, a.qkv->src[1], blocks);
    return true;
}

#else // no FP16 tensor cores

bool   ggml_cuda_hc_tiles_ready(int, const ggml_cuda_hc_tiles_args &) { return false; }
void   ggml_cuda_hc_tiles_launch(ggml_backend_cuda_context &, const ggml_cuda_hc_tiles_args &) { GGML_ABORT("hc tiles: NVIDIA only"); }
size_t ggml_cuda_hc_tiles_weight_bytes(const ggml_tensor *, int) { return 0; }
void   ggml_cuda_hc_tiles_note(const ggml_tensor *, const void *, int) {}
void   ggml_cuda_hc_tiles_reserve(int) {}
void   ggml_cuda_hc_tiles_prepare(int, cudaStream_t) {}
void   ggml_cuda_hc_tiles_release(const void *) {}
int    ggml_cuda_hc_tiles_kind(const ggml_tensor *) { return 0; }
bool   ggml_cuda_hc_tiles_any(const ggml_tensor *) { return false; }
const void * ggml_cuda_hc_tiles_inject(const ggml_tensor *, const ggml_tensor *) { return nullptr; }
ggml_cuda_hc_tiles_plain::ggml_cuda_hc_tiles_plain(ggml_backend_cuda_context &, const ggml_tensor * w) : w(w) {}
void   ggml_cuda_hc_tiles_to_f16(const ggml_tensor *, half *, cudaStream_t) {}
void   ggml_cuda_hc_tiles_read(const ggml_tensor *, void *, size_t, size_t, size_t, size_t, size_t) {}
bool   ggml_cuda_hc_tiles_tracks(const ggml_tensor *) { return false; }
void   ggml_cuda_hc_tiles_open(const ggml_tensor *) {}
void   ggml_cuda_hc_tiles_close(const ggml_tensor *) {}

bool   ggml_cuda_dense_tiles_noted(const ggml_tensor *) { return false; }
bool   ggml_cuda_dense_prompt_takes(int, const ggml_tensor *) { return false; }
bool   ggml_cuda_dense_tiles_ready(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
bool   ggml_cuda_dense_tiles_mul(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
bool   ggml_cuda_dense_tiles_mul_multi(ggml_backend_cuda_context &, const ggml_tensor * const *, ggml_tensor * const *, int, const ggml_tensor *) { return false; }
bool   ggml_cuda_dense_tiles_gdn(ggml_backend_cuda_context &, const ggml_cuda_dense_tiles_gdn_args &) { return false; }
const char * ggml_cuda_dense_tiles_codes(const ggml_backend_cuda_context &, const ggml_tensor *, size_t &) { return nullptr; }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
