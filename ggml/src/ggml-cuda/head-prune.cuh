#pragma once

// GGML_CUDA_HEAD_PRUNE (mmvq.cu): the LM head (Q8_0) rewritten in place at load as bit planes, read whole (hp_full) or,
// when the backend sampler reads only its k best rows (greedy, top-k <= HP_MAX_K: op_params[4] of the product, set by
// llama's build_sampling), pruned: the output then holds the exact value of every row that can be among the k best of its
// column, -inf elsewhere; the top-k / argmax that follow pick the same rows with the same values as on the whole head.
//
// The idea, an exact head read through bit planes and a bound, is Seppia's (BUSL-1.1; its code not used). Here each int8
// code q of the head is split in two nibbles, u = (q >> 4) + 8 and l = q & 15 (q = 16 u + l - 128), stored in two planes
// in the head's own bytes (no copy, no byte more of VRAM). With the activation as mmvq quantizes it (q8_1: codes x_j,
// scale d8), a row's value is sum_g d_g d8_g sum_j q_j x_j and
//   q_j = 16 u_j - 120.5 + e_j, |e_j| <= 7.5   (e_j = l_j - 7.5)
// so from the high plane alone, per block, a = d d8 (16 sum u x - 120.5 sum x) is within |d| d8 7.5 sum |x| of the value.
//  1. hp_score: per row and column the bound U = a + slack (written to the output) and, per tile of 32 rows, the HP_PER
//     best a (candidates);
//  2. hp_select: per column, about k + HP_EXTRA of the best candidates by a, their exact values, tau = the k-th largest
//     (a lower bound on the column's k-th best exact value: any k rows' values are);
//  3. hp_mark: rows with U >= tau in some column are listed, the others get -inf; hp_rows: the listed rows' exact values
//     in every column (both planes).
// A row among a column's k best has value >= that k-th best >= tau, and U >= value: it is computed. The exact values are
// hp_exact's (an order of its own: not mmvq's bits, within ~1e-5 of them; the same in 2 and 3).

#include "common.cuh"
#include "vecdotq.cuh"

#include <cstdint>

static constexpr int HP_PER        = 4;     // candidates kept per tile of 32 rows and column
static constexpr int HP_MAX_K      = 64;
static constexpr int HP_EXTRA      = 32;    // candidates rescored past k for the threshold
static constexpr int HP_MAX_M      = HP_MAX_K + HP_EXTRA;
static constexpr int HP_MAX_COLS   = 8;
static constexpr int HP_THREADS    = 128;   // hp_mark / hp_rows: 4 warps
static constexpr int HP_SEL_THREADS = 1024;

static __host__ __device__ constexpr int64_t hp_tiles(int64_t n_rows) { return (n_rows + 31) / 32; }

// The planes, per row, in the row's own bytes (NG = n_in / 32 blocks of 34 bytes: NG x 34): the high plane (NG uint4,
// block g at 16 g), the low plane (NG uint4), the blocks' scales (NG FP16). In a plane's uint4, word c byte b holds value
// 8 c + b in its low nibble and value 8 c + 4 + b in its high one. A row whose value is needed reads its own bytes only.
// Then, in a buffer of its own: the candidates (HP_MAX_COLS x tiles of 32 rows x HP_PER float2) and the thresholds.
static __host__ __device__ constexpr size_t hp_row_bytes(int n_in) { return (size_t) (n_in / 32) * 34; }
static __host__ __device__ constexpr size_t hp_cand_bytes(int64_t n_rows) {
    return (size_t) HP_MAX_COLS * hp_tiles(n_rows) * HP_PER * sizeof(float2);
}

static __device__ __forceinline__ unsigned hp_fkey(const float x) {
    const unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static __device__ __forceinline__ float hp_fkey_inv(const unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// The head is read once a step: non-temporal loads (HIP: slc dlc, as mmvq's nt_w), which do not evict the L2 and the
// infinity cache of the other kernels' data
static __device__ __forceinline__ uint4 hp_ld(const char * p) {
#if defined(GGML_USE_HIP)
    typedef unsigned int hp_u32x4 __attribute__((ext_vector_type(4)));
    const hp_u32x4 v = __builtin_nontemporal_load((const hp_u32x4 *) p);
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return __ldcs((const uint4 *) p);
#endif // defined(GGML_USE_HIP)
}
static __device__ __forceinline__ half hp_ldh(const char * p) {
#if defined(GGML_USE_HIP)
    return __ushort_as_half(__builtin_nontemporal_load((const unsigned short *) p));
#else
    return __ldcs((const half *) p);
#endif // defined(GGML_USE_HIP)
}

// The int8 codes of a block from its two planes' uint4: q[k] = values 4 k .. 4 k + 3 (as q8_1's ints); (u << 4 | l) ^ 0x80
// = 16 u + l - 128 as an int8
static __device__ __forceinline__ void hp_compose(const uint4 h, const uint4 l, int * q) {
    const uint32_t hw[4] = { h.x, h.y, h.z, h.w };
    const uint32_t lw[4] = { l.x, l.y, l.z, l.w };
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        q[2 * c]     = (int) ((((hw[c] & 0x0F0F0F0Fu) << 4) | ( lw[c]       & 0x0F0F0F0Fu)) ^ 0x80808080u);
        q[2 * c + 1] = (int) ((  (hw[c] & 0xF0F0F0F0u)       | ((lw[c] >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);
    }
}

// A row's planes from its Q8_0 blocks, in place: a block of NG threads per row (thread g: block g), every read before
// any write.
static __global__ void hp_to_planes(char * __restrict__ w, const int ng) {
    char * row = w + (size_t) blockIdx.x * ng * 34;
    const int g = threadIdx.x;
    const uint8_t * b = (const uint8_t *) row + (size_t) g * 34;
    uint16_t d;
    memcpy(&d, b, 2);
    uint32_t hw[4], lw[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t h = 0, l = 0;
#pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            const int q0 = (int8_t) b[2 + 8 * c + bb];
            const int q1 = (int8_t) b[2 + 8 * c + 4 + bb];
            h |= ((uint32_t) ((q0 >> 4) + 8) | ((uint32_t) ((q1 >> 4) + 8) << 4)) << (8 * bb);
            l |= ((uint32_t) (q0 & 15)       | ((uint32_t) (q1 & 15)       << 4)) << (8 * bb);
        }
        hw[c] = h;
        lw[c] = l;
    }
    __syncthreads();
    reinterpret_cast<uint4 *>(row)[g]      = make_uint4(hw[0], hw[1], hw[2], hw[3]);
    reinterpret_cast<uint4 *>(row)[ng + g] = make_uint4(lw[0], lw[1], lw[2], lw[3]);
    reinterpret_cast<uint16_t *>(row + (size_t) ng * 32)[g] = d;
}

// The bounds, a warp per tile of 32 rows, HP_RU rows at a time (lane l: the row's blocks l, l + 32, ...; a warp sum per row
// and column), HP_SCORE_WARPS warps a block looping over tiles; the activation's codes and per-block constants staged
// once per block. Row i of the tile ends in lane i.
static constexpr int HP_SCORE_WARPS = 8;
static constexpr int HP_RU          = 4;
template <int N_IN, int T>
static __global__ void __launch_bounds__(HP_SCORE_WARPS * 32) hp_score(
        const char * __restrict__ w, const block_q8_1 * __restrict__ y,
        const int stride_col_y, const int n_rows, const int n_tiles, float2 * __restrict__ cand,
        unsigned * __restrict__ gmax, float * __restrict__ out, const int stride_col_dst) {
    constexpr int NG = N_IN / 32;
    constexpr int NB = (NG + 31) / 32;
    constexpr int NT = HP_SCORE_WARPS * 32;
    constexpr size_t RB = (size_t) NG * 34;
    __shared__ int    xi[T][N_IN / 4];
    __shared__ float4 xk[T][NG];   // 16 d8, 120.5 d8 sum x, 7.5 d8 sum |x|
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < T * (N_IN / 4); i += NT) {
        const int c = i / (N_IN / 4);
        const int j = i % (N_IN / 4);
        xi[c][j] = get_int_b4(y[(size_t) c * stride_col_y + j / 8].qs, j % 8);
    }
    __syncthreads();
    for (int i = tid; i < T * NG; i += NT) {
        const int c = i / NG;
        const int g = i % NG;
        int s = 0, sa = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int v = xi[c][g * 8 + k];
            s = ggml_cuda_dp4a(v, 0x01010101, s);
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                const int e = (int) (int8_t) (v >> (8 * bb));
                sa += e < 0 ? -e : e;
            }
        }
        const float d8 = __low2float(y[(size_t) c * stride_col_y + g].ds);
        xk[c][g] = make_float4(16.0f * d8, 120.5f * d8 * (float) s, 7.5f * d8 * (float) sa, 0.0f);
    }
    __syncthreads();

    unsigned best[T];
#pragma unroll
    for (int c = 0; c < T; ++c) {
        best[c] = 0u;
    }
    for (int tile = blockIdx.x * HP_SCORE_WARPS + warp; tile < n_tiles; tile += gridDim.x * HP_SCORE_WARPS) {
        float ma[T], mu[T];   // the lane's row: a and the bound
#pragma unroll
        for (int c = 0; c < T; ++c) {
            ma[c] = -INFINITY;
            mu[c] = -INFINITY;
        }
#pragma unroll 1
        for (int r0 = 0; r0 < 32; r0 += HP_RU) {
            uint4 h[HP_RU][NB];
            half  d[HP_RU][NB];
#pragma unroll
            for (int rr = 0; rr < HP_RU; ++rr) {
                const int row = min(tile * 32 + r0 + rr, n_rows - 1);
                const char * wr = w + (size_t) row * RB;
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    const int g = lane + 32 * j;
                    if (g < NG) {
                        h[rr][j] = hp_ld(wr + (size_t) g * 16);
                        d[rr][j] = hp_ldh(wr + NG * 32 + g * 2);
                    }
                }
            }
#pragma unroll
            for (int rr = 0; rr < HP_RU; ++rr) {
                float a[T], sl[T];
#pragma unroll
                for (int c = 0; c < T; ++c) {
                    a[c]  = 0.0f;
                    sl[c] = 0.0f;
                }
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    const int g = lane + 32 * j;
                    if (g < NG) {
                        const uint4 wk = h[rr][j];
                        const float df = __half2float(d[rr][j]);
                        const float ad = fabsf(df);
                        const int lo0 = (int) ( wk.x       & 0x0F0F0F0Fu), hi0 = (int) ((wk.x >> 4) & 0x0F0F0F0Fu);
                        const int lo1 = (int) ( wk.y       & 0x0F0F0F0Fu), hi1 = (int) ((wk.y >> 4) & 0x0F0F0F0Fu);
                        const int lo2 = (int) ( wk.z       & 0x0F0F0F0Fu), hi2 = (int) ((wk.z >> 4) & 0x0F0F0F0Fu);
                        const int lo3 = (int) ( wk.w       & 0x0F0F0F0Fu), hi3 = (int) ((wk.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                        for (int c = 0; c < T; ++c) {
                            const int4 x0 = *reinterpret_cast<const int4 *>(&xi[c][g * 8]);
                            const int4 x1 = *reinterpret_cast<const int4 *>(&xi[c][g * 8 + 4]);
                            int I = ggml_cuda_dp4a(lo0, x0.x, 0);
                            I = ggml_cuda_dp4a(hi0, x0.y, I);
                            I = ggml_cuda_dp4a(lo1, x0.z, I);
                            I = ggml_cuda_dp4a(hi1, x0.w, I);
                            I = ggml_cuda_dp4a(lo2, x1.x, I);
                            I = ggml_cuda_dp4a(hi2, x1.y, I);
                            I = ggml_cuda_dp4a(lo3, x1.z, I);
                            I = ggml_cuda_dp4a(hi3, x1.w, I);
                            const float4 kk = xk[c][g];
                            a[c]  += df * (kk.x * (float) I - kk.y);
                            sl[c] += ad * kk.z;
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < T; ++c) {
                    a[c]  = warp_reduce_sum<32>(a[c]);
                    sl[c] = warp_reduce_sum<32>(sl[c]);
                    if (lane == r0 + rr) {
                        ma[c] = a[c];
                        // the float sums' own rounding (~1e-5 here), with a wide margin
                        mu[c] = a[c] + sl[c] + 1e-3f + 1e-4f * (fabsf(a[c]) + sl[c]);
                    }
                }
            }
        }
        const int  row   = tile * 32 + lane;
        const bool valid = row < n_rows;
#pragma unroll
        for (int c = 0; c < T; ++c) {
            if (valid) {
                out[(size_t) c * stride_col_dst + row] = mu[c];
            }
            float v = valid ? ma[c] : -INFINITY;
            best[c] = max(best[c], valid ? hp_fkey(ma[c]) : 0u);
#pragma unroll
            for (int k = 0; k < HP_PER; ++k) {
                float bv = v;
                int   bi = lane;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffff, bv, o, 32);
                    const int   oi = __shfl_xor_sync(0xffffffff, bi, o, 32);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    cand[((size_t) c * n_tiles + tile) * HP_PER + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
                }
                if (lane == bi) {
                    v = -INFINITY;
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < T; ++c) {
        unsigned b = best[c];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            b = max(b, (unsigned) __shfl_xor_sync(0xffffffff, (int) b, o, 32));
        }
        if (lane == 0 && b != 0u) {
            atomicMax(&gmax[c], b);
        }
    }
}

// A row's exact values in the T columns, by one warp (lane l: the blocks l, l + 32, ...). The same in hp_select,
// hp_rows and hp_full.
template <int N_IN, int T>
static __device__ __forceinline__ void hp_exact(const char * __restrict__ w, const int row,
        const block_q8_1 * __restrict__ y, const int stride_col_y, const int lane, float * __restrict__ v) {
    constexpr int NG = N_IN / 32;
    const char * wr = w + (size_t) row * NG * 34;
    float acc[T];
#pragma unroll
    for (int c = 0; c < T; ++c) {
        acc[c] = 0.0f;
    }
#pragma unroll
    for (int b = lane; b < NG; b += 32) {
        const float d = __half2float(reinterpret_cast<const half *>(wr + NG * 32)[b]);
        int q[8];
        hp_compose(reinterpret_cast<const uint4 *>(wr)[b], reinterpret_cast<const uint4 *>(wr)[NG + b], q);
#pragma unroll
        for (int c = 0; c < T; ++c) {
            const block_q8_1 * yb = y + (size_t) c * stride_col_y + b;
            int s = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s = ggml_cuda_dp4a(q[k], get_int_b4(yb->qs, k), s);
            }
            acc[c] += d * __low2float(yb->ds) * (float) s;
        }
    }
#pragma unroll
    for (int c = 0; c < T; ++c) {
        v[c] = warp_reduce_sum<32>(acc[c]);
    }
}

// The whole head from its planes, every row exact: a warp per RU rows at a time, warps looping over the rows.
template <int N_IN, int T, int RU>
static __global__ void __launch_bounds__(HP_SCORE_WARPS * 32) hp_full(
        const char * __restrict__ w, const block_q8_1 * __restrict__ y, const int stride_col_y, const int n_rows,
        float * __restrict__ out, const int stride_col_dst) {
    constexpr int NG = N_IN / 32;
    constexpr int NB = (NG + 31) / 32;
    constexpr int NT = HP_SCORE_WARPS * 32;
    constexpr size_t RB = (size_t) NG * 34;
    __shared__ int   xi[T][N_IN / 4];
    __shared__ float xd[T][NG];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int i = tid; i < T * (N_IN / 4); i += NT) {
        const int c = i / (N_IN / 4);
        const int j = i % (N_IN / 4);
        xi[c][j] = get_int_b4(y[(size_t) c * stride_col_y + j / 8].qs, j % 8);
    }
    for (int i = tid; i < T * NG; i += NT) {
        xd[i / NG][i % NG] = __low2float(y[(size_t) (i / NG) * stride_col_y + i % NG].ds);
    }
    __syncthreads();
    const int n_groups = (n_rows + RU - 1) / RU;
    for (int grp = blockIdx.x * HP_SCORE_WARPS + warp; grp < n_groups; grp += gridDim.x * HP_SCORE_WARPS) {
        uint4 h[RU][NB], l[RU][NB];
        half  d[RU][NB];
#pragma unroll
        for (int rr = 0; rr < RU; ++rr) {
            const int row = min(grp * RU + rr, n_rows - 1);
            const char * wr = w + (size_t) row * RB;
#pragma unroll
            for (int j = 0; j < NB; ++j) {
                const int g = lane + 32 * j;
                if (g < NG) {
                    h[rr][j] = hp_ld(wr + (size_t) g * 16);
                    l[rr][j] = hp_ld(wr + (size_t) (NG + g) * 16);
                    d[rr][j] = hp_ldh(wr + NG * 32 + g * 2);
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < RU; ++rr) {
            float acc[T];
#pragma unroll
            for (int c = 0; c < T; ++c) {
                acc[c] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < NB; ++j) {
                const int g = lane + 32 * j;
                if (g < NG) {
                    int q[8];
                    hp_compose(h[rr][j], l[rr][j], q);
                    const float df = __half2float(d[rr][j]);
#pragma unroll
                    for (int c = 0; c < T; ++c) {
                        const int4 x0 = *reinterpret_cast<const int4 *>(&xi[c][g * 8]);
                        const int4 x1 = *reinterpret_cast<const int4 *>(&xi[c][g * 8 + 4]);
                        int I = ggml_cuda_dp4a(q[0], x0.x, 0);
                        I = ggml_cuda_dp4a(q[1], x0.y, I);
                        I = ggml_cuda_dp4a(q[2], x0.z, I);
                        I = ggml_cuda_dp4a(q[3], x0.w, I);
                        I = ggml_cuda_dp4a(q[4], x1.x, I);
                        I = ggml_cuda_dp4a(q[5], x1.y, I);
                        I = ggml_cuda_dp4a(q[6], x1.z, I);
                        I = ggml_cuda_dp4a(q[7], x1.w, I);
                        acc[c] += df * xd[c][g] * (float) I;
                    }
                }
            }
            const int row = grp * RU + rr;
#pragma unroll
            for (int c = 0; c < T; ++c) {
                const float v = warp_reduce_sum<32>(acc[c]);
                if (lane == c && row < n_rows) {
                    out[(size_t) c * stride_col_dst + row] = v;
                }
            }
        }
    }
}

static constexpr int   HP_LIST     = 256;     // candidates rescored at most
static constexpr float HP_BIN_INV  = 8.0f;    // histogram bins of 1/8 logit below the column's best approximate score

struct hp_select_shared {
    int   hist[256];
    int   cut;
    int   cnt;
    int   list[HP_LIST];
    float ex[HP_LIST];
};

// One block per column: the candidates within the smallest number of 1/8-logit bins below the best approximate score
// that holds m of them (at most HP_LIST, any of them past that), their exact values, tau = the k-th largest (-inf with
// fewer than k: every row is then computed). gmax is reset for the next call.
template <int N_IN>
static __global__ void __launch_bounds__(HP_SEL_THREADS) hp_select(
        const char * __restrict__ wp, const block_q8_1 * __restrict__ y, const int stride_col_y,
        const float2 * __restrict__ cand_all, const int nc, unsigned * __restrict__ gmax, const int k, const int m,
        float * __restrict__ tau, int * __restrict__ list) {
    __shared__ hp_select_shared f;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col  = blockIdx.x;
    const float2 * cand = cand_all + (size_t) col * nc;
    const float best = hp_fkey_inv(gmax[col]);
    if (tid < 256) {
        f.hist[tid] = 0;
    }
    if (tid == 0) {
        f.cnt = 0;
        f.cut = 255;
    }
    __syncthreads();
    for (int i = tid; i < nc; i += HP_SEL_THREADS) {
        const float a = cand[i].x;
        if (a > -INFINITY) {
            atomicAdd(&f.hist[min(255, (int) ((best - a) * HP_BIN_INV))], 1);
        }
    }
    __syncthreads();
    if (warp == 0) {
        // lane l: bins 8 l .. 8 l + 7; the cut: the first bin where the count from the top reaches m
        int b[8];
        int s = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            b[j] = f.hist[8 * lane + j];
            s += b[j];
        }
        int incl = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffff, incl, o, 32);
            if (lane >= o) {
                incl += t;
            }
        }
        const int excl = incl - s;
        if (excl < m && incl >= m) {
            int a = excl;
            int j = 0;
            while (a + b[j] < m) {
                a += b[j++];
            }
            f.cut = 8 * lane + j;
        }
    }
    __syncthreads();
    const int cut = f.cut;
    for (int i = tid; i < nc; i += HP_SEL_THREADS) {
        const float2 c = cand[i];
        if (c.x > -INFINITY && min(255, (int) ((best - c.x) * HP_BIN_INV)) <= cut) {
            const int slot = atomicAdd(&f.cnt, 1);
            if (slot < HP_LIST) {
                f.list[slot] = __float_as_int(c.y);
            }
        }
    }
    __syncthreads();
    const int n = min(f.cnt, HP_LIST);
    const block_q8_1 * yc = y + (size_t) col * stride_col_y;
    for (int i = warp; i < n; i += HP_SEL_THREADS / 32) {
        float v;
        hp_exact<N_IN, 1>(wp, f.list[i], yc, stride_col_y, lane, &v);
        if (lane == 0) {
            f.ex[i] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        gmax[col] = 0u;
        if (col == 0) {
            list[0] = 0;
        }
        if (n < k) {
            tau[col] = -INFINITY;
        }
    }
    if (tid < n) {
        const float vi = f.ex[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) {
            const float vj = f.ex[j];
            rank += vj > vi || (vj == vi && j < tid);
        }
        if (rank == k - 1) {
            tau[col] = vi;
        }
    }
}

// The rows whose bound reaches a column's threshold are listed (all columns computed for them), the others get -inf; a
// warp per tile of 32 rows. list[0] counts them (reset by hp_select), the rows follow.
template <int T>
static __global__ void __launch_bounds__(HP_THREADS) hp_mark(
        const int n_rows, const int n_tiles, const float * __restrict__ tau, float * __restrict__ out,
        const int stride_col_dst, int * __restrict__ list) {
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * (HP_THREADS / 32) + (threadIdx.x >> 5);
    if (tile >= n_tiles) {
        return;
    }
    const int  row   = tile * 32 + lane;
    const bool valid = row < n_rows;
    bool surv = false;
    if (valid) {
#pragma unroll
        for (int c = 0; c < T; ++c) {
            surv |= out[(size_t) c * stride_col_dst + row] >= tau[c];
        }
        if (!surv) {
#pragma unroll
            for (int c = 0; c < T; ++c) {
                out[(size_t) c * stride_col_dst + row] = -INFINITY;
            }
        }
    }
#if defined(GGML_USE_HIP)
    const uint32_t mask = (uint32_t) __ballot(surv);
#else
    const uint32_t mask = __ballot_sync(0xffffffff, surv);
#endif // defined(GGML_USE_HIP)
    if (mask == 0) {
        return;
    }
    int at = 0;
    if (lane == 0) {
        at = atomicAdd(&list[0], __popc(mask));
    }
    at = __shfl_sync(0xffffffff, at, 0, 32);
    if (surv) {
        list[1 + at + __popc(mask & ((1u << lane) - 1u))] = row;
    }
}

// The listed rows' exact values, a warp HP_RU rows at a time (their loads in flight together), warps looping over the
// list.
template <int N_IN, int T>
static __global__ void __launch_bounds__(HP_THREADS) hp_rows(
        const char * __restrict__ wp, const block_q8_1 * __restrict__ y, const int stride_col_y,
        const int * __restrict__ list, float * __restrict__ out, const int stride_col_dst) {
    constexpr int NG = N_IN / 32;
    constexpr int NB = (NG + 31) / 32;
    constexpr size_t RB = (size_t) NG * 34;
    const int lane = threadIdx.x & 31;
    const int n    = list[0];
    const int n_groups = (n + HP_RU - 1) / HP_RU;
    for (int grp = blockIdx.x * (HP_THREADS / 32) + (threadIdx.x >> 5); grp < n_groups;
            grp += gridDim.x * (HP_THREADS / 32)) {
        int   rr_row[HP_RU];
        uint4 h[HP_RU][NB], l[HP_RU][NB];
        half  d[HP_RU][NB];
#pragma unroll
        for (int rr = 0; rr < HP_RU; ++rr) {
            rr_row[rr] = list[1 + min(grp * HP_RU + rr, n - 1)];
            const char * wr = wp + (size_t) rr_row[rr] * RB;
#pragma unroll
            for (int j = 0; j < NB; ++j) {
                const int g = lane + 32 * j;
                if (g < NG) {
                    h[rr][j] = hp_ld(wr + (size_t) g * 16);
                    l[rr][j] = hp_ld(wr + (size_t) (NG + g) * 16);
                    d[rr][j] = hp_ldh(wr + NG * 32 + g * 2);
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < HP_RU; ++rr) {
            float acc[T];
#pragma unroll
            for (int c = 0; c < T; ++c) {
                acc[c] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < NB; ++j) {
                const int g = lane + 32 * j;
                if (g < NG) {
                    int q[8];
                    hp_compose(h[rr][j], l[rr][j], q);
                    const float df = __half2float(d[rr][j]);
#pragma unroll
                    for (int c = 0; c < T; ++c) {
                        const block_q8_1 * yb = y + (size_t) c * stride_col_y + g;
                        int sI = 0;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            sI = ggml_cuda_dp4a(q[k], get_int_b4(yb->qs, k), sI);
                        }
                        acc[c] += df * __low2float(yb->ds) * (float) sI;
                    }
                }
            }
            if (grp * HP_RU + rr < n) {
#pragma unroll
                for (int c = 0; c < T; ++c) {
                    const float v = warp_reduce_sum<32>(acc[c]);
                    if (lane == c) {
                        out[(size_t) c * stride_col_dst + rr_row[rr]] = v;
                    }
                }
            }
        }
    }
}

// GGML_CUDA_HEAD_PRUNE=2: the whole head (hp_full) against the pruned output, one block. stats: calls, columns, rows
// computed, rows past their column's threshold left out (must stay 0), the largest |pruned - mmvq|; a summary every 64
// calls, a line per miss.
static __global__ void __launch_bounds__(1024) hp_check(const float * __restrict__ full, const float * __restrict__ pruned,
        const int n_rows, const int T, const int stride_col_dst, const float * __restrict__ tau, const int k,
        unsigned long long * __restrict__ stats) {
    __shared__ unsigned long long s_n[3];
    __shared__ float s_diff;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_n[0] = s_n[1] = 0;
        s_diff = 0.0f;
    }
    __syncthreads();
    unsigned long long n_comp = 0, n_miss = 0;
    float diff = 0.0f;
    for (int c = 0; c < T; ++c) {
        const float t = tau[c];
        for (int i = tid; i < n_rows; i += 1024) {
            const float f = full[(size_t) c * stride_col_dst + i];
            const float p = pruned[(size_t) c * stride_col_dst + i];
            if (p > -INFINITY) {
                n_comp++;
                diff = fmaxf(diff, fabsf(p - f));
            } else if (f >= t) {
                n_miss++;
                printf("[head-prune] check: column %d row %d (%.5f) past the threshold %.5f left out\n", c, i, f, t);
            }
        }
    }
    atomicAdd(&s_n[0], n_comp);
    atomicAdd(&s_n[1], n_miss);
    atomicMax((unsigned int *) &s_diff, __float_as_uint(diff));
    __syncthreads();
    if (tid != 0) {
        return;
    }
    const unsigned long long calls = ++stats[0];
    stats[1] += T;
    stats[2] += s_n[0];
    stats[3] += s_n[1];
    const float md = fmaxf(__uint_as_float((unsigned int) stats[4]), s_diff);
    stats[4] = __float_as_uint(md);
    if (calls % 16 == 0) {
        printf("[head-prune] check %llu: k %d, %d columns, %.2f %% of the rows computed\n", calls, k, T,
                100.0 * (double) s_n[0] / ((double) T * n_rows));
    }
    if (calls % 64 == 0) {
        printf("[head-prune] check: %llu calls, %llu columns, %.2f %% of the rows computed, %llu missed, max |diff| %.3g\n",
                calls, stats[1], 100.0 * (double) stats[2] / ((double) stats[1] * n_rows), stats[3], md);
    }
}
