// The 2-bit screen of a Q8_0 head in planes (head-prune.cuh, hp_score2) on the FP16 tensor cores: up to 16 tokens for one reading of the weights, where the
// int8 dot products of hp_score2 read them once for 8 and take twice the time from 4 tokens to 8. The scheme, a head's high bits as FP16 fragments, is QEngine's
// (github.com/bpx03/qengine -- MIT License, Copyright (c) 2026 Krzysztof Jagus, licenses/LICENSE-qengine); the planes and the choice of the rows are head-prune.cuh's
#include "head-prune.cuh"
#include "head-prune-mma.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "moe-kf-xh.cuh"

// A token's activation in FP16, its largest value 16, in the order of the product's fragments: 32 lanes of 8 columns a line; then the tokens' factors back (floats)
static __global__ void __launch_bounds__(256) k_hp_x16(const float * __restrict__ x, const int64_t ldx, const int n_in, half * __restrict__ xh) {
    __shared__ float top[8];
    const float * xt = x + (size_t) blockIdx.x*ldx;
    const int tid = threadIdx.x;
    float m = 0.0f;
    for (int i = tid; i < n_in; i += 256) {
        m = fmaxf(m, fabsf(xt[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, o, 32));
    }
    if ((tid & 31) == 0) {
        top[tid >> 5] = m;
    }
    __syncthreads();
    m = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m = fmaxf(m, top[i]);
    }
    const float s = m > 0.0f ? 16.0f/m : 0.0f;
    const int tok = blockIdx.x;
    for (int i = tid; i < n_in; i += 256) {
        // column i: 256 columns kb, quarter t of a fragment, line l of 8 columns
        const int kb = i >> 8, t = (i >> 6) & 3, l = (i >> 3) & 7;
        xh[(size_t) (((tok >> 3)*(n_in/32) + kb*8 + l)*32 + (tok & 7)*4 + t)*8 + (i & 7)] = __float2half(xt[i]*s);
    }
    if (tid == 0) {
        ((float *) (xh + (size_t) HP_MMA_COLS*n_in))[tok] = m;
    }
}

// A block a tile of 32 rows: two warps for its first 16 rows, two for the others, each half of the columns. Then a token a warp at a time: the scores, the
// tile's HP_PER best, the token's best score
template <int NT>
static __global__ void __launch_bounds__(128) k_hp_score_mma(const char * __restrict__ w, const half * __restrict__ xh, const int n_rows, const int T,
        float2 * __restrict__ cand, unsigned * __restrict__ gmax, float * __restrict__ out, const int stride_col_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float red[2][8*NT][32];
    const int tile = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, half_ = warp >> 1, part = warp & 1;
    constexpr int KB = 4;     // groups of 256 columns a warp, all their loads first
    constexpr size_t RB = hp_row_bytes(2048);
    const int r0 = half_*16 + g;
    const char * w0 = w + (size_t) min(tile*32 + half_*16, n_rows - 16)*RB + (size_t) (part*KB)*RB;    // (head-prune.cuh, hp_at_a)
    uint4    p[KB][2];
    uint32_t dw[KB][2];
#pragma unroll
    for (int i = 0; i < KB; ++i) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const char * r = w0 + (size_t) (8*q + i)*RB;
            p[i][q]  = hp_ld(r + lane*16);
            dw[i][q] = __ldcs((const uint32_t *) (r + hp_off_d(64)) + lane);
        }
    }
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < KB; ++i) {
        const uint32_t pw[2][4] = { { p[i][0].x, p[i][0].y, p[i][0].z, p[i][0].w }, { p[i][1].x, p[i][1].y, p[i][1].z, p[i][1].w } };
        const uint4 * xr = (const uint4 *) xh + (size_t) (part*KB + i)*8*32 + lane;
        uint32_t h[NT][2];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            h[n][0] = h[n][1] = 0u;
        }
        // the four values of a code times the block's scale, 8 (u - 1.5) d, as 8 bytes: a prmt reads two codes' values
        uint32_t tab[2][2][2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const half  d = __ushort_as_half((unsigned short) (dw[i][q] >> (16*s)));
                const half2 dd = __halves2half2(d, d);
                const half2 lo = __hmul2(dd, __halves2half2(__float2half_rn(-12.0f), __float2half_rn(-4.0f)));
                tab[q][s][0] = *reinterpret_cast<const uint32_t *>(&lo);
                tab[q][s][1] = kfx::kf_prmt(tab[q][s][0], 0u, 0x1032u) ^ 0x80008000u;     // 4 d, 12 d
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 b[NT];
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                uint32_t a[4];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint32_t sel = ((pw[q][j] >> (2*f)) & 0x03030303u)*0x22u + 0x10101010u;       // a code c: the bytes 2 c and 2 c + 1
                    a[q]     = kfx::kf_prmt(tab[q][j >> 1][0], tab[q][j >> 1][1], sel);
                    a[q + 2] = kfx::kf_prmt(tab[q][j >> 1][0], tab[q][j >> 1][1], sel >> 16);
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if ((f & 1) == 0) {
                        b[n] = xr[(size_t) (n*64 + 2*j + (f >> 1))*32];
                    }
                    kfx::xh_mma(h[n], a, (f & 1) ? b[n].z : b[n].x, (f & 1) ? b[n].w : b[n].y);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            kfx::xh_flush(acc[n], h[n], 1.0f, 1.0f);
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            red[part][8*n + 2*t4 + i][r0]     = acc[n][i];
            red[part][8*n + 2*t4 + i][r0 + 8] = acc[n][2 + i];
        }
    }
    __syncthreads();
    const float * top = (const float *) (xh + (size_t) HP_MMA_COLS*2048);
    const int  row   = tile*32 + lane, n_tiles = (int) hp_tiles(n_rows);
    const bool valid = row < n_rows;
    for (int c = warp; c < T; c += 4) {
        float v = valid ? (red[0][c][lane] + red[1][c][lane])*(0.5f*top[c]) : -INFINITY;     // 64 / 8 and top / 16
        if (valid) {
            out[(size_t) c*stride_col_dst + row] = v;
        }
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
                cand[((size_t) c*n_tiles + tile)*HP_PER + k] = make_float2(bv, __int_as_float(tile*32 + bi));
                if (k == 0 && hp_fkey(bv) > *(volatile unsigned *) &gmax[c]) {
                    atomicMax(&gmax[c], hp_fkey(bv));
                }
            }
            if (lane == bi) {
                v = -INFINITY;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, xh, n_rows, T, cand, gmax, out, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

bool hp_score_mma_arch(const int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}
bool hp_score_mma_on() {
    static const bool on = !getenv("GGML_CUDA_HEAD_PRUNE_MMA") || atoi(getenv("GGML_CUDA_HEAD_PRUNE_MMA")) != 0;
    return on;
}

size_t hp_score_mma_scratch(const int n_in) { return (size_t) HP_MMA_COLS*(n_in*sizeof(half) + sizeof(float)); }

void hp_score_mma(const void * w, const int n_in, const int n_rows, const float * x, const int64_t ldx, const int T, void * scratch, void * cand, unsigned * gmax,
        float * out, const int stride_col_dst, cudaStream_t stream) {
    GGML_ASSERT(hp_tiled(n_in) && T <= HP_MMA_COLS);
    k_hp_x16<<<T, 256, 0, stream>>>(x, ldx, n_in, (half *) scratch);
    (T > 8 ? k_hp_score_mma<2> : k_hp_score_mma<1>)<<<(int) hp_tiles(n_rows), 128, 0, stream>>>((const char *) w, (const half *) scratch, n_rows, T, (float2 *) cand, gmax,
            out, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
}

#else

bool   hp_score_mma_arch(int) { return false; }
bool   hp_score_mma_on() { return false; }
size_t hp_score_mma_scratch(int) { return 0; }
void   hp_score_mma(const void *, int, int, const float *, int64_t, int, void *, void *, unsigned *, float *, int, cudaStream_t) { GGML_ABORT("head prune: NVIDIA only"); }

#endif
