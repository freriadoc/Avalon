// GGML_CUDA_HEAD_TILES (on by default on NVIDIA, Ampere or later; =0 keeps the rows): the LM head, a large 2D q6_K weight not
// tied to the token embeddings, is rewritten in place when the model is loaded as tiles of 16 rows in the order of the int8 MMA
// fragment (the same bytes in another order, 0 VRAM more), and its products of any number of columns go through
// k_head_tiles, 8 columns a launch: the tokens are the MMA's columns, so a verification row more costs almost nothing where
// mul_mat_vec_q_k32s redoes a dp4a product a column.
// RTX 3090, 248320 x 2048, the real head, us at 1 / 2 / 4 / 6 / 8 columns: k32s 515 / 513 / 557 / 735 / 834 ->
// 485 / 490 / 496 / 501 / 506.  The terms of mul_mat_vec_q_k32s (q8_1 codes of the activation, its scale as a half, the
// integer sums of a sub-block of 16 weighted by the q6_K scale) summed in another order: not the same bits.
// The memory holds tiles for the life of the buffer (a captured graph's k_head_tiles stays valid). The other readers, of the
// tensor or of a view of it (found by address range): the host's reads unpack what they read (ggml_cuda_head_tiles_get), its
// writes put the rows back for their duration (ggml_cuda_head_tiles_write), a graph's other paths (a view's product, another
// activation, GET_ROWS) get the rows written in the pool by a kernel on their stream (ggml_cuda_head_tiles_plain).
// The layout of the weight and the loop of the kernel follow Avalon's ktk_kernel (dense-kx.cu), itself after QEngine's
// repack_w4 / k_verify_t (github.com/bpx03/qengine -- MIT License, Copyright (c) 2026 Krzysztof Jagus).
//
// A tile group = 16 rows r x 256 columns (kb), 210 uint4 (the 16 q6_K blocks' 3360 bytes):
//   [0 .. 15]             row r: its 16 int8 scales
//   [16, 17]              d (half) of rows g and g + 8, side by side: 8 pairs
//   [18 + 32 k + lane]    k 0, 1; lane = 4 g + t (the A fragment of m16n8k16): half-words sb = 8 k + 0 .. 7, the 2 high bits of 8 weights: columns
//                         16 sb + 4 t + 0 .. 3 of row g (bits 0 .. 7) and of row g + 8 (8 .. 15). Together, so a screen reads them alone
//   [82 + 32 k + lane]    k 0 .. 3; words sb = 4 k + 0 .. 3: the same weights' low nibbles (row g: bits 0 .. 15, row g + 8: 16 .. 31)
// The activation of a launch (8 tokens, zeros past the last), written by k_head_tiles_act straight from the floats:
//   words  [kb][sb][lane]            token g's 4 codes of columns 16 sb + 4 t ..  (the B fragment)
//   floats [kb][2 blk + (tok & 1)][tok >> 1]   the q8_1 scale of the token's block of 32
#include "head-tiles.cuh"
#include "draw.cuh"
#include "dflash-screen.cuh"
#include "ggml-impl.h"

#include <atomic>
#include <mutex>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int HT_TG = 210;      // uint4 a tile group
constexpr int HT_TB = 2;        // tiles a block: the next one's loads are in flight during the products
constexpr int HT_CHUNK = 256;   // tiles rewritten at a time (6.9 MiB of scratch at K 2048)

__device__ __forceinline__ uint32_t ht_nib4(const uint32_t x) {     // 4 nibbles (16 bits) -> 4 bytes
    const uint32_t v = (x | (x << 8)) & 0x00FF00FFu;
    return (v | (v << 4)) & 0x0F0F0F0Fu;
}
__device__ __forceinline__ uint32_t ht_pair4(const uint32_t x) {    // 4 pairs of bits (8 bits) -> 4 bytes
    const uint32_t v = (x | (x << 12)) & 0x000F000Fu;
    return (v | (v << 6)) & 0x03030303u;
}

// 8 warps; warp w walks the groups of columns kb = w, w + 8, ... of HT_TB tiles
__launch_bounds__(256, 2)
__global__ void k_head_tiles(const uint4 * __restrict__ w, const uint4 * __restrict__ act, float * __restrict__ dst,
        const int n_tiles, const int nkb, const int T, const int64_t stride_col_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) char ht_sm[];
    uint32_t * sa  = (uint32_t *) ht_sm;                       // [nkb][16][32]
    float    * se  = (float *) (sa + nkb*16*32);               // [nkb][16][4]
    float    * red = se + nkb*16*4;                            // [HT_TB][8][32][4]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    for (int i = tid; i < nkb*144; i += 256) {
        ((uint4 *) ht_sm)[i] = act[i];
    }
    __syncthreads();
    struct Grp { uint4 s0, s1, c[6]; unsigned d; };
    const int nkb_w = (nkb - warp + 7) / 8;                    // this warp's groups of columns
    const int tile0 = blockIdx.x*HT_TB;
    const int ntile = n_tiles - tile0 < HT_TB ? n_tiles - tile0 : HT_TB;
    const auto load = [&](const int u) {
        Grp r;
        const uint4 * b = w + ((size_t) (tile0 + u / nkb_w)*nkb + warp + 8*(u % nkb_w))*HT_TG;
        r.s0 = __ldg(b + g); r.s1 = __ldg(b + g + 8); r.d = __ldg((const unsigned *) (b + 16) + g);
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            r.c[k] = __ldg(b + (k < 4 ? 82 + 32*k : 18 + 32*(k - 4)) + lane);
        }
        return r;
    };
    const int nu = ntile*nkb_w;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (nu == 0) {
#pragma unroll
        for (int i = 0; i < HT_TB; ++i) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                red[((i*8 + warp)*32 + lane)*4 + k] = 0.0f;
            }
        }
    } else {
        Grp nxt = load(0);
        for (int u = 0; u < nu; ++u) {
            const Grp cur = nxt;
            if (u + 1 < nu) {
                nxt = load(u + 1);
            }
            const int kb = warp + 8*(u % nkb_w);
            half2 hd;
            memcpy(&hd, &cur.d, 4);
            const float2 dw = __half22float2(hd);              // d of rows g and g + 8
            const uint32_t * lo = (const uint32_t *) cur.c;
            const unsigned short * hi = (const unsigned short *) (cur.c + 4);
            const signed char * s0 = (const signed char *) &cur.s0, * s1 = (const signed char *) &cur.s1;
            const uint32_t * xa = sa + kb*16*32 + lane;
            const float * xe = se + kb*16*4 + t;
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                int j0 = 0, j1 = 0, j2 = 0, j3 = 0;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int sb = 2*blk + h;
                    const uint32_t l = lo[sb], q = hi[sb];
                    const unsigned a0 = __vsub4(ht_nib4(l & 0xFFFFu) | (ht_pair4(q & 0xFFu) << 4), 0x20202020);
                    const unsigned a1 = __vsub4(ht_nib4(l >> 16) | (ht_pair4(q >> 8) << 4), 0x20202020);
                    const unsigned b0 = xa[sb*32];
                    const int z = (int) (threadIdx.x >> 30);   // a zero the compiler does not fold into the asm operand
                    int i0, i1, i2, i3;
                    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                        : "=r"(i0), "=r"(i1), "=r"(i2), "=r"(i3) : "r"(a0), "r"(a1), "r"(b0), "r"(z));
                    const int c0 = s0[sb], c1 = s1[sb];
                    j0 += c0*i0; j1 += c0*i1; j2 += c1*i2; j3 += c1*i3;
                }
                const float e0 = xe[(2*blk)*4], e1 = xe[(2*blk + 1)*4];
                acc[0] += dw.x*e0*(float) j0;
                acc[1] += dw.x*e1*(float) j1;
                acc[2] += dw.y*e0*(float) j2;
                acc[3] += dw.y*e1*(float) j3;
            }
            if (u % nkb_w == nkb_w - 1) {
                const int i = u / nkb_w;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    red[((i*8 + warp)*32 + lane)*4 + k] = acc[k];
                    acc[k] = 0.0f;
                }
            }
        }
    }
    __syncthreads();
    for (int o = tid; o < ntile*128; o += 256) {
        const int i = o >> 7, ln = (o >> 2) & 31, k = o & 3;
        float v = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            v += red[((i*8 + q)*32 + ln)*4 + k];
        }
        const int row = (tile0 + i)*16 + (ln >> 2) + (k >> 1)*8, tok = 2*(ln & 3) + (k & 1);
        if (tok < T) {
            dst[(size_t) tok*stride_col_dst + row] = v;
        }
    }
#else
    GGML_UNUSED_VARS(w, act, dst, n_tiles, nkb, T, stride_col_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= 800
}

// quantize_q8_1's arithmetic (d = amax / 127, roundf(x / d), d kept as a half), written in the fragment's order.
// grid (K / 32, 8) blocks of 32 threads: a q8_1 block of a token
__global__ void k_head_tiles_act(const float * __restrict__ x, const int64_t stride_col_x, uint4 * __restrict__ act,
        const int nkb, const int T) {
    const int ib = blockIdx.x, j = blockIdx.y, i = threadIdx.x;
    const float xi = j < T ? x[(size_t) j*stride_col_x + 32*ib + i] : 0.0f;
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    }
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    uint32_t v = (uint32_t) (uint8_t) q << (8*(i & 3));
    v |= __shfl_xor_sync(0xffffffff, v, 1);
    v |= __shfl_xor_sync(0xffffffff, v, 2);
    const int kb = ib >> 3, b8 = ib & 7;
    uint32_t * sa = (uint32_t *) act;
    float    * se = (float *) (sa + nkb*16*32);
    if ((i & 3) == 0) {
        const int m = i >> 2;
        sa[(kb*16 + 2*b8 + (m >> 2))*32 + 4*j + (m & 3)] = v;
    }
    if (i == 0) {
        se[(kb*16 + 2*b8 + (j & 1))*4 + (j >> 1)] = __half2float(__float2half(d));
    }
}

__device__ __forceinline__ int ht_q6(const block_q6_K * b, const int e) {    // the 6-bit code of column e of a q6_K block
    const int h = e >> 7, rr = (e >> 5) & 3, l = e & 31;
    const int lo = (b->ql[64*h + 32*(rr & 1) + l] >> (4*(rr >> 1))) & 15;
    const int hi = (b->qh[32*h + l] >> (2*rr)) & 3;
    return lo | (hi << 4);
}

// q6_K rows -> tiles. grid n_tiles * nkb blocks of 256 threads; x: the first tile's rows, out: its tile groups
__global__ void k_head_tiles_pack(const char * __restrict__ x, uint4 * __restrict__ out_all, const int nkb) {
    const int tile = blockIdx.x / nkb, kb = blockIdx.x % nkb, tid = threadIdx.x;
    uint4 * out = out_all + (size_t) blockIdx.x*HT_TG;
    const auto blk = [&](const int r) {
        return (const block_q6_K *) (x + ((size_t) (tile*16 + r)*nkb + kb)*sizeof(block_q6_K));
    };
    if (tid < 16) {
        const block_q6_K * b = blk(tid);
        for (int k = 0; k < 16; ++k) {
            ((int8_t *) (out + tid))[k] = b->scales[k];
        }
    } else if (tid < 32) {
        const int r = tid - 16;
        const uint8_t * d = (const uint8_t *) &blk(r)->d;
        uint8_t * o = (uint8_t *) (out + 16) + 4*(r % 8) + 2*(r / 8);
        o[0] = d[0]; o[1] = d[1];
    }
    for (int item = tid; item < 512; item += 256) {
        const int lane = item >> 4, sb = item & 15, g = lane >> 2, t = lane & 3;
        const block_q6_K * b0 = blk(g), * b1 = blk(g + 8);
        uint32_t lo = 0, hi = 0;
        for (int n = 0; n < 4; ++n) {
            const int v0 = ht_q6(b0, 16*sb + 4*t + n), v1 = ht_q6(b1, 16*sb + 4*t + n);
            lo |= (uint32_t) (v0 & 15) << (4*n) | (uint32_t) (v1 & 15) << (16 + 4*n);
            hi |= (uint32_t) (v0 >> 4) << (2*n) | (uint32_t) (v1 >> 4) << (8 + 2*n);
        }
        ((uint32_t *) (out + 82 + 32*(sb >> 2) + lane))[sb & 3] = lo;
        ((uint16_t *) (out + 18 + 32*(sb >> 3) + lane))[sb & 7] = (uint16_t) hi;
    }
}

// tiles -> q6_K rows. grid n_tiles * nkb blocks of 256 threads; in: the first tile's groups, x: its rows
__global__ void k_head_tiles_unpack(const uint4 * __restrict__ in_all, char * __restrict__ x, const int nkb) {
    const int tile = blockIdx.x / nkb, kb = blockIdx.x % nkb;
    const uint4 * in = in_all + (size_t) blockIdx.x*HT_TG;
    const auto lo4 = [&](const int r, const int e) {
        const int lane = 4*(r & 7) + ((e >> 2) & 3);
        return (int) ((((const uint32_t *) (in + 82 + 32*(e >> 6) + lane))[(e >> 4) & 3] >> (4*(e & 3) + 16*(r >> 3))) & 15);
    };
    const auto hi2 = [&](const int r, const int e) {
        const int lane = 4*(r & 7) + ((e >> 2) & 3);
        return (int) ((((const uint16_t *) (in + 18 + 32*(e >> 7) + lane))[(e >> 4) & 7] >> (2*(e & 3) + 8*(r >> 3))) & 3);
    };
    for (int item = threadIdx.x; item < 16*(int) sizeof(block_q6_K); item += 256) {
        const int r = item / (int) sizeof(block_q6_K), o = item % (int) sizeof(block_q6_K);
        int v;
        if (o < 128) {
            const int h = o >> 6, p = (o >> 5) & 1, l = o & 31;
            v = lo4(r, 128*h + 32*p + l) | (lo4(r, 128*h + 32*(p + 2) + l) << 4);
        } else if (o < 192) {
            const int h = (o - 128) >> 5, l = (o - 128) & 31;
            v = 0;
            for (int rr = 0; rr < 4; ++rr) {
                v |= hi2(r, 128*h + 32*rr + l) << (2*rr);
            }
        } else if (o < 208) {
            v = ((const uint8_t *) (in + r))[o - 192];
        } else {
            v = ((const uint8_t *) (in + 16))[4*(r % 8) + 2*(r / 8) + (o - 208)];
        }
        x[((size_t) (tile*16 + r)*nkb + kb)*sizeof(block_q6_K) + o] = (char) v;
    }
}

// ---- GGML_CUDA_HEAD_SCREEN: the 2 high bits of the tiles' codes score the vocabulary (a third of the codes' bytes, no copy), the best rows of a token (128 and those as
// near) are computed again on all their bits, and the best of these is the token. Not exact: the head's best row is missed when the high bits do not rank it among them (none
// of 68,066 tokens at 128 and more, one of 34,252 at 48). For a graph whose logits are read by greedy choices only (op_params[4] == 1). A screen then exact rows is QEngine's
// scheme (head4r.cu: github.com/bpx03/qengine -- MIT License, Copyright (c) 2026 Krzysztof Jagus, licenses/LICENSE-qengine), whose screen is a 4-bit copy. The rows are
// computed again with k_head_tiles' arithmetic in its order, so a token whose row is kept is the one the whole head gives.
__device__ __forceinline__ uint4 hs_ldg_stream(const uint4 * p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t hs_key(const float x) {     // the order of the floats, as integers
    const uint32_t b = __float_as_uint(x);
    return b ^ ((uint32_t) (-(int32_t) (b >> 31)) | 0x80000000u);
}

// The screen: the 2 high bits of the tiles' codes alone, each code the middle of the 16 it may be; k_head_tiles' sums. A block a tile, its warps
// split the groups of columns. NT: groups of 8 tokens in one reading of the head, each with its own activation (nkb*144 uint4)
template <int NT>
__global__ void k_head_high(const uint4 * __restrict__ w, const uint4 * __restrict__ act, float * __restrict__ y, const int64_t ldy,
        const int nkb, const int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float red[4][32][4*NT];
    const int tile = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5, g = lane >> 2, t = lane & 3;
    const int kb0 = warp*nkb/nw, kb1 = (warp + 1)*nkb/nw;
    struct Grp { uint4 s0, s1, c[2]; unsigned d; };
    const auto load = [&](const int kb) {
        Grp r;
        const uint4 * b = w + ((size_t) tile*nkb + kb)*HT_TG;
        r.s0 = hs_ldg_stream(b + g); r.s1 = hs_ldg_stream(b + g + 8); r.d = __ldg((const unsigned *) (b + 16) + g);
        r.c[0] = hs_ldg_stream(b + 18 + lane); r.c[1] = hs_ldg_stream(b + 50 + lane);
        return r;
    };
    float acc[4*NT];
#pragma unroll
    for (int i = 0; i < 4*NT; ++i) {
        acc[i] = 0.0f;
    }
    Grp nxt = load(kb0);
    for (int kb = kb0; kb < kb1; ++kb) {
        const Grp cur = nxt;
        if (kb + 1 < kb1) {
            nxt = load(kb + 1);
        }
        half2 hd;
        memcpy(&hd, &cur.d, 4);
        const float2 dw = __half22float2(hd);
        const unsigned short * hi = (const unsigned short *) cur.c;
        const signed char * s0 = (const signed char *) &cur.s0, * s1 = (const signed char *) &cur.s1;
        const uint32_t * xa = (const uint32_t *) act + kb*16*32 + lane;
        const float * xe = (const float *) ((const uint32_t *) act + nkb*16*32) + kb*16*4 + t;
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            int js[4*NT];
#pragma unroll
            for (int i = 0; i < 4*NT; ++i) {
                js[i] = 0;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int sb = 2*blk + h;
                const uint32_t q = hi[sb];
                // twice the code: 2 (16 h - 32 + 7.5)
                const unsigned a0 = __vsub4(ht_pair4(q & 0xFFu) << 5, 0x31313131), a1 = __vsub4(ht_pair4(q >> 8) << 5, 0x31313131);
                const int z = (int) (threadIdx.x >> 30);
                const int c0 = s0[sb], c1 = s1[sb];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const unsigned b0 = __ldg(xa + (size_t) n*nkb*144*4 + sb*32);
                    int i0, i1, i2, i3;
                    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                        : "=r"(i0), "=r"(i1), "=r"(i2), "=r"(i3) : "r"(a0), "r"(a1), "r"(b0), "r"(z));
                    js[4*n] += c0*i0; js[4*n + 1] += c0*i1; js[4*n + 2] += c1*i2; js[4*n + 3] += c1*i3;
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const float * xn = xe + (size_t) n*nkb*144*4;
                const float e0 = 0.5f*__ldg(xn + (2*blk)*4), e1 = 0.5f*__ldg(xn + (2*blk + 1)*4);
                acc[4*n]     += dw.x*e0*(float) js[4*n];
                acc[4*n + 1] += dw.x*e1*(float) js[4*n + 1];
                acc[4*n + 2] += dw.y*e0*(float) js[4*n + 2];
                acc[4*n + 3] += dw.y*e1*(float) js[4*n + 3];
            }
        }
    }
    if (nw > 1) {
#pragma unroll
        for (int i = 0; i < 4*NT; ++i) {
            red[warp][lane][i] = acc[i];
        }
        __syncthreads();
        if (warp != 0) {
            return;
        }
        for (int q = 1; q < nw; ++q) {
#pragma unroll
            for (int i = 0; i < 4*NT; ++i) {
                acc[i] += red[q][lane][i];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2*NT; ++i) {
        const int n = i >> 1, tok = 8*n + 2*t + (i & 1);
        if (tok < T) {
            y[(size_t) tok*ldy + tile*16 + g]     = acc[4*n + (i & 1)];
            y[(size_t) tok*ldy + tile*16 + g + 8] = acc[4*n + 2 + (i & 1)];
        }
    }
#else
    GGML_UNUSED_VARS(w, act, y, ldy, nkb, T);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= 800
}

__device__ __forceinline__ uint64_t hs_max(uint64_t v, uint64_t * sm) {     // the largest of the block's 512 threads, to all
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = max(v, (uint64_t) __shfl_xor_sync(0xffffffff, (unsigned long long) v, o));
    }
    if ((threadIdx.x & 31) == 0) {
        sm[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    v = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v = max(v, sm[i]);
    }
    __syncthreads();
    return v;
}

// k_head_tiles' value of row id for a token, by a warp: lane = a group of 256 columns and a quarter of its fragment
__device__ __forceinline__ float ht_exact(const uint4 * w, const uint4 * act, const int nkb, const int tok, const int id) {
            const int lane = threadIdx.x & 31, kb = lane >> 2, t = lane & 3, r = id & 15, sh = r >> 3;
            const uint4 * b = w + ((size_t) (id >> 4)*nkb + kb)*HT_TG;
            const int ln = 4*(r & 7) + t;
            const auto lo = [&](const int sb) { return ((const uint32_t *) (b + 82 + 32*(sb >> 2) + ln))[sb & 3]; };
            const auto hi = [&](const int sb) { return (uint32_t) ((const unsigned short *) (b + 18 + 32*(sb >> 3) + ln))[sb & 7]; };
            const signed char * sc = (const signed char *) (b + r);
            const float dw = __half2float(((const half *) (b + 16))[2*(r & 7) + sh]);
            const uint32_t * xa = (const uint32_t *) act + kb*16*32 + 4*tok + t;
            const float * xe = (const float *) ((const uint32_t *) act + nkb*16*32) + kb*16*4 + (tok >> 1);
            float acc = 0.0f, val = 0.0f;
    #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                int j0 = 0;
    #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int sb = 2*blk + h;
                    const uint32_t l = lo(sb) >> (16*sh), q = hi(sb) >> (8*sh);
                    const int a = (int) __vsub4(ht_nib4(l & 0xFFFFu) | (ht_pair4(q & 0xFFu) << 4), 0x20202020);
                    int i0 = ggml_cuda_dp4a(a, (int) xa[sb*32], 0);
                    i0 += __shfl_xor_sync(0xffffffff, i0, 1);
                    i0 += __shfl_xor_sync(0xffffffff, i0, 2);
                    j0 += sc[sb]*i0;
                }
                acc += dw*xe[(2*blk + (tok & 1))*4]*(float) j0;
            }
    #pragma unroll
            for (int q = 0; q < nkb; ++q) {
                val += __shfl_sync(0xffffffff, acc, 4*q);
            }
    return val;
}

constexpr int HS_DST = 64;
struct hs_dst { int32_t * p[HS_DST]; int row[HS_DST]; int n; };

// a token a block: the exact logits of the rows of its list (k_head_high's best), the best one (the lowest row of equals) to every choice that reads the token
__launch_bounds__(512, 1)
__global__ void k_head_high_best(const uint4 * __restrict__ w, const uint4 * __restrict__ act, const int * __restrict__ list, const int ld, const int * __restrict__ count,
        const int row0, const hs_dst dst) {
    __shared__ uint64_t sm[16];
    const int tok = blockIdx.x, n = count[tok];
    uint64_t best = 0;
    for (int k = threadIdx.x >> 5; k < n; k += 16) {
        const int id = list[tok*ld + k];
        best = max(best, (uint64_t) hs_key(ht_exact(w, act, 8, tok, id)) << 32 | (uint32_t) ~id);
    }
    best = hs_max(best, sm);
    if (threadIdx.x == 0) {
        for (int i = 0; i < dst.n; ++i) {
            if (dst.row[i] == row0 + tok) {
                *dst.p[i] = best ? (int) ~(uint32_t) best : 0;
            }
        }
    }
}

// the same lists, every value kept in the list's order, for a draw (draw.cu)
__launch_bounds__(512, 1)
__global__ void k_head_high_values(const uint4 * __restrict__ w, const uint4 * __restrict__ act, const int * __restrict__ list, const int ld, const int * __restrict__ count,
        float * __restrict__ val) {
    const int tok = blockIdx.x, n = count[tok];
    for (int k = threadIdx.x >> 5; k < n; k += 16) {
        const float v = ht_exact(w, act, 8, tok, list[tok*ld + k]);
        if ((threadIdx.x & 31) == 0) {
            val[tok*ld + k] = v;
        }
    }
}

// GGML_CUDA_HEAD_SCREEN=2: the whole head's best row of every token against the one chosen. stats: tokens, misses, misses whose
// logit differs from the chosen row's by more than 0.1
__global__ void k_head_screen_check(const float * __restrict__ full, const int64_t ldy, const int n, const int row0, const hs_dst dst, uint64_t * stats) {
    __shared__ float sv[8];
    __shared__ int   si[8];
    const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const float * y = full + (size_t) tok*ldy;
    float bv = -INFINITY;
    int   bi = INT_MAX;
    const auto pick = [&](const float v, const int i) {
        if (v > bv || (v == bv && i < bi)) {
            bv = v; bi = i;
        }
    };
    for (int i = tid; i < n; i += 256) {
        pick(y[i], i);
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float v = __shfl_xor_sync(0xffffffff, bv, o);
        const int   i = __shfl_xor_sync(0xffffffff, bi, o);
        pick(v, i);
    }
    if (lane == 0) {
        sv[tid >> 5] = bv; si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < 8; ++i) {
            pick(sv[i], si[i]);
        }
        for (int i = 0; i < dst.n; ++i) {
            if (dst.row[i] == row0 + tok) {
                const int c = *dst.p[i];
                atomicAdd((unsigned long long *) stats, 1ull);
                if (c != bi) {
                    atomicAdd((unsigned long long *) stats + 1, 1ull);
                    if (c < 0 || bv - y[c] > 0.1f) {
                        atomicAdd((unsigned long long *) stats + 2, 1ull);
                    }
                }
                break;
            }
        }
    }
}

struct ht_state {
    int          device;
    const char * w;
    size_t       nbytes;
    int64_t      n_rows;
    int          nkb;
    bool         screened = false;     // GGML_CUDA_HEAD_SCREEN
    uint64_t     * stats  = nullptr;
};

std::mutex            g_ht_mutex;
std::vector<ht_state> g_ht_states;
std::atomic<int>      g_ht_n{0};
std::atomic<uint64_t> g_ht_epoch{0};   // a weight put in tiles: the graphs captured before read rows there

bool ht_on() {
    static const bool on = !getenv("GGML_CUDA_HEAD_TILES") || atoi(getenv("GGML_CUDA_HEAD_TILES")) > 0;
    return on;
}

// GGML_CUDA_HEAD_SCREEN: 1 on (default), 0 off, 2 counts the tokens it misses, told when the model is freed
int hs_mode() {
    static const int mode = getenv("GGML_CUDA_HEAD_SCREEN") ? atoi(getenv("GGML_CUDA_HEAD_SCREEN")) : 1;
    return mode;
}

// the weight in tiles whose memory holds p (the tensor itself or a view of it). under g_ht_mutex
ht_state * ht_find(const void * p) {
    for (ht_state & s : g_ht_states) {
        if ((const char *) p >= s.w && (const char *) p < s.w + s.nbytes) {
            return &s;
        }
    }
    return nullptr;
}

bool ht_weight_fits(const ggml_tensor * w, const int cc) {
    return w->type == GGML_TYPE_Q6_K && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE && w->ne[2] == 1 && w->ne[3] == 1 &&
        w->ne[0] % 256 == 0 && w->ne[0] <= 4096 && w->ne[1] % 16 == 0 && w->ne[1] >= 32768 && !w->view_src && w->buffer != nullptr &&
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && (uintptr_t) w->data % 16 == 0 &&
        w->nb[1] == ggml_row_size(GGML_TYPE_Q6_K, w->ne[0]) && !ggml_is_transposed(w);
}

// rows <-> tiles in place, HT_CHUNK tiles at a time through scratch (HT_CHUNK tiles' bytes)
void ht_rewrite(const ht_state & s, const bool to_tiles, char * scratch, cudaStream_t stream) {
    const int64_t n_tiles = s.n_rows / 16;
    const size_t tile_bytes = (size_t) s.nkb*HT_TG*sizeof(uint4);
    for (int64_t t0 = 0; t0 < n_tiles; t0 += HT_CHUNK) {
        const int n = (int) std::min<int64_t>(HT_CHUNK, n_tiles - t0);
        char * p = (char *) s.w + (size_t) t0*tile_bytes;
        if (to_tiles) {
            k_head_tiles_pack<<<n*s.nkb, 256, 0, stream>>>(p, (uint4 *) scratch, s.nkb);
        } else {
            k_head_tiles_unpack<<<n*s.nkb, 256, 0, stream>>>((const uint4 *) p, scratch, s.nkb);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(p, scratch, (size_t) n*tile_bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

// with a scratch and a stream of its own (outside a graph's computation; nothing kept). under g_ht_mutex
void ht_rewrite_alone(const ht_state & s, const bool to_tiles) {
    ggml_cuda_set_device(s.device);
    char * scratch = nullptr;
    cudaStream_t stream;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaMalloc((void **) &scratch, (size_t) HT_CHUNK*s.nkb*HT_TG*sizeof(uint4)));
    ht_rewrite(s, to_tiles, scratch, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(scratch));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// the weight in tiles, registered. under g_ht_mutex
void ht_place(const ggml_tensor * w, const int device) {
    ht_state n;
    n.device = device;
    n.w      = (const char *) w->data;
    n.nbytes = ggml_nbytes(w);
    n.n_rows = w->ne[1];
    n.nkb    = (int) (w->ne[0] / 256);
    n.screened = hs_mode() > 0 && n.nkb == 8;
    if (n.screened && hs_mode() == 2) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc((void **) &n.stats, 64));
        CUDA_CHECK(cudaMemset(n.stats, 0, 64));
    }
    ht_rewrite_alone(n, true);
    g_ht_states.push_back(n);
    g_ht_n.store((int) g_ht_states.size());
    g_ht_epoch.fetch_add(1);
    GGML_LOG_INFO("%s: %s (%lld x %lld q6_K, %.1f MiB) rewritten in place as tiles of 16 rows (GGML_CUDA_HEAD_TILES=0 keeps its rows)\n", __func__,
            w->name, (long long) w->ne[1], (long long) w->ne[0], n.nbytes / 1048576.0);
}

} // namespace

bool ggml_cuda_head_tiles_prepare(const ggml_tensor * w, const int device) {
    if (!ht_on() || w == nullptr || w->data == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_ht_mutex);
    if (ht_find(w->data) != nullptr) {
        return true;
    }
    if (!ht_weight_fits(w, ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    ht_place(w, device);
    return true;
}

uint64_t ggml_cuda_head_tiles_epoch() {
    return g_ht_epoch.load(std::memory_order_relaxed);
}

bool ggml_cuda_head_tiles_placed(const ggml_tensor * t) {
    if (g_ht_n.load(std::memory_order_relaxed) == 0 || t == nullptr || t->data == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_ht_mutex);
    return ht_find(t->data) != nullptr;
}

void ggml_cuda_head_tiles_guard(const ggml_tensor * t, const char * who) {
    if (ggml_cuda_head_tiles_placed(t)) {
        GGML_ABORT("%s: %s reads %s, whose memory holds tiles and not q6_K rows (GGML_CUDA_HEAD_TILES=0 keeps the rows)\n", __func__, who, t->name);
    }
}

void ggml_cuda_head_tiles_release(const void * base, const size_t size) {
    if (g_ht_n.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_ht_mutex);
    for (size_t i = 0; i < g_ht_states.size();) {
        const char * p = g_ht_states[i].w;
        if (p >= (const char *) base && p < (const char *) base + size) {
            const ht_state & s = g_ht_states[i];
            if (s.stats != nullptr) {
                ggml_cuda_set_device(s.device);
                uint64_t n[3] = {0, 0, 0};
                CUDA_CHECK(cudaMemcpy(n, s.stats, sizeof(n), cudaMemcpyDeviceToHost));
                GGML_LOG_WARN("%s: HEAD_SCREEN check: %llu tokens, %llu missed, %llu of them by more than 0.1\n", __func__,
                        (unsigned long long) n[0], (unsigned long long) n[1], (unsigned long long) n[2]);
                CUDA_CHECK(cudaFree(s.stats));
            }
            g_ht_states.erase(g_ht_states.begin() + i);
        } else {
            i++;
        }
    }
    g_ht_n.store((int) g_ht_states.size());
}

bool ggml_cuda_head_tiles_get(const ggml_tensor * t, void * data, size_t offset, const size_t size) {
    if (g_ht_n.load(std::memory_order_relaxed) == 0 || t->data == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_ht_mutex);
    const ht_state * s = ht_find(t->data);
    if (s == nullptr) {
        return false;
    }
    if (size == 0) {
        return true;
    }
    offset += (size_t) ((const char *) t->data - s->w);   // t may be a view: bytes of the rows from the weight's start
    GGML_ASSERT(offset + size <= s->nbytes);
    ggml_cuda_set_device(s->device);
    const size_t tile_bytes = (size_t) s->nkb*HT_TG*sizeof(uint4);
    const size_t t0 = offset / tile_bytes, t1 = (offset + size + tile_bytes - 1) / tile_bytes;
    char * scratch = nullptr;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMalloc((void **) &scratch, (t1 - t0)*tile_bytes));
    k_head_tiles_unpack<<<(unsigned) ((t1 - t0)*s->nkb), 256>>>((const uint4 *) (s->w + t0*tile_bytes), scratch, s->nkb);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(data, scratch + (offset - t0*tile_bytes), size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(scratch));
    return true;
}

ggml_cuda_head_tiles_plain::ggml_cuda_head_tiles_plain(ggml_backend_cuda_context & ctx, const ggml_tensor * w) : w(w), mem(ctx.pool()) {
    if (g_ht_n.load(std::memory_order_relaxed) == 0 || w == nullptr || w->data == nullptr) {
        return;
    }
    ht_state s;
    {
        std::lock_guard<std::mutex> lock(g_ht_mutex);
        const ht_state * f = ht_find(w->data);
        if (f == nullptr) {
            return;
        }
        s = *f;
    }
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
        GGML_LOG_WARN("%s: %s is read by a path that does not know its tiles: its q6_K rows are written in the pool at each such use "
                "(%.1f MiB; GGML_CUDA_HEAD_TILES=0 keeps the rows)\n", __func__, w->name, s.nbytes / 1048576.0);
    }
    char * rows = mem.alloc(s.nbytes);
    k_head_tiles_unpack<<<(unsigned) (s.n_rows/16*s.nkb), 256, 0, ctx.stream()>>>((const uint4 *) s.w, rows, s.nkb);
    CUDA_CHECK(cudaGetLastError());
    t = *w;
    t.data = rows + ((const char *) w->data - s.w);
    this->w = &t;
}

ggml_cuda_head_tiles_write::ggml_cuda_head_tiles_write(const ggml_tensor * t) {
    if (g_ht_n.load(std::memory_order_relaxed) == 0 || t == nullptr || t->data == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_ht_mutex);
    const ht_state * s = ht_find(t->data);
    if (s == nullptr) {
        return;
    }
    base = s->w;
    ht_rewrite_alone(*s, false);
}

ggml_cuda_head_tiles_write::~ggml_cuda_head_tiles_write() {
    if (base == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_ht_mutex);
    const ht_state * s = ht_find(base);
    if (s != nullptr) {
        ht_rewrite_alone(*s, true);
    }
}

bool ggml_cuda_head_tiles_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (g_ht_n.load(std::memory_order_relaxed) == 0 || src0->type != GGML_TYPE_Q6_K) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    ht_state s;
    {
        std::lock_guard<std::mutex> lock(g_ht_mutex);
        const ht_state * f = ht_find(src0->data);
        if (f == nullptr) {
            return false;
        }
        s = *f;
    }
    // the whole weight and a product the kernel serves; anything else (a view of some rows, another activation type): the
    // caller reads the rows through ggml_cuda_head_tiles_plain
    if ((const char *) src0->data != s.w || src0->ne[1] != s.n_rows || src0->ne[0] != (int64_t) s.nkb*256 || src0->ne[2] != 1 ||
            src0->ne[3] != 1 || src0->nb[1] != ggml_row_size(GGML_TYPE_Q6_K, src0->ne[0]) || ggml_is_transposed(src0) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src1->ne[0] != src0->ne[0] ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || src1->nb[0] != sizeof(float) || src1->nb[1] % sizeof(float) != 0 ||
            dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1] || dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 ||
            ggml_is_transposed(src1) || ggml_is_transposed(dst)) {
        return false;
    }
    const int64_t ne11 = src1->ne[1];
    const size_t act_bytes = (size_t) s.nkb*144*sizeof(uint4);
    const size_t smem = act_bytes + (size_t) HT_TB*8*32*4*sizeof(float);
    ggml_cuda_pool_alloc<char> act(ctx.pool(), act_bytes);
    const int n_tiles = (int) (s.n_rows / 16);
    for (int64_t j0 = 0; j0 < ne11; j0 += 8) {
        const int T = (int) std::min<int64_t>(8, ne11 - j0);
        k_head_tiles_act<<<dim3(s.nkb*8, 8, 1), 32, 0, stream>>>((const float *) ((const char *) src1->data + j0*src1->nb[1]),
                (int64_t) (src1->nb[1] / sizeof(float)), (uint4 *) act.get(), s.nkb, T);
        k_head_tiles<<<(n_tiles + HT_TB - 1) / HT_TB, 256, smem, stream>>>((const uint4 *) s.w, (const uint4 *) act.get(),
                (float *) ((char *) dst->data + j0*dst->nb[1]), n_tiles, s.nkb, T, (int64_t) (dst->nb[1] / sizeof(float)));
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

int ggml_cuda_head_tiles_choose(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * y = cgraph->nodes[i], * w = y->src[0], * x = y->src[1];
    // (the logits always carry the output flag; op_params[4] == 1 says that only backend greedy chains read them: build_sampling)
    if (g_ht_n.load(std::memory_order_relaxed) == 0 || w->type != GGML_TYPE_Q6_K || ggml_get_op_params_i32(y, 4) < 1 ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
            x->ne[2] != 1 || x->ne[3] != 1 || y->ne[1] > HS_DST || y->ne[0] % 64 != 0 || y->ne[0] > 64*GGML_CUDA_PICK_GROUPS) {
        return 0;
    }
    ht_state s;
    {
        std::lock_guard<std::mutex> lock(g_ht_mutex);
        const ht_state * f = ht_find(w->data);
        if (f == nullptr || !f->screened || (const char *) w->data != f->w || w->ne[1] != f->n_rows || w->ne[0] != (int64_t) f->nkb*256) {
            return 0;
        }
        s = *f;
    }
    // every row's greedy choices, right after the product
    const int64_t ncols = y->ne[0], nrows = y->ne[1];
    hs_dst dst = {};
    const ggml_tensor * draw = nullptr;   // or the draw of every row
    uint64_t seen = 0;
    int last = 0;
    for (int j = i + 1; j < cgraph->n_nodes && dst.n < HS_DST; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (n->op == GGML_OP_DRAW && last == 0 && n->src[0] == y) {
            draw = n;
            last = j;
            break;
        }
        if (n->op != GGML_OP_ARGMAX || ggml_get_op_params_i32(y, 4) != 1) {
            break;
        }
        const ggml_tensor * a = n->src[0];
        const int64_t off = (const char *) a->data - (const char *) y->data, nb = ncols*sizeof(float);
        if ((a->view_src != y && a != y) || off < 0 || off % nb != 0 || off / nb >= nrows || a->ne[0] != ncols || ggml_nrows(a) != 1) {
            break;
        }
        dst.p[dst.n]     = (int32_t *) n->data;
        dst.row[dst.n++] = (int) (off / nb);
        seen |= 1ull << (off / nb);
        last = j;
    }
    if (last == 0 || (draw == nullptr && seen != (nrows == 64 ? ~0ull : (1ull << nrows) - 1))) {
        return 0;
    }
    // GGML_CUDA_DRAW_SCREEN (dflash-screen.cu): 0: a draw reads the whole head, 2: the check against it
    static const int draw_mode = getenv("GGML_CUDA_DRAW_SCREEN") ? atoi(getenv("GGML_CUDA_DRAW_SCREEN")) : 1;
    constexpr int draw_most = 384;
    if (draw != nullptr) {
        const char * d0 = (const char *) draw->data, * y0 = (const char *) y->data;
        if (draw_mode == 0 || ggml_get_op_params_i32(draw, 0) > draw_most/3 || (d0 < y0 + ggml_nbytes(y) && y0 < d0 + ggml_nbytes(draw))) {
            return 0;
        }
    }
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_INFO("%s: %lld choices from the 2 high bits of %s\n", __func__, (long long) nrows, w->name);
    }
    cudaStream_t stream = ctx.stream();
    const int K = s.nkb*256, n_tiles = (int) (s.n_rows / 16);
    ggml_cuda_pool_alloc<char>          act(ctx.pool(), (size_t) (nrows > 8 ? 2 : 1)*s.nkb*144*sizeof(uint4));
    ggml_cuda_pool_alloc<float>         gmax(ctx.pool(), (size_t) 8*std::max(n_tiles, GGML_CUDA_PICK_GROUPS));
    static const int most = getenv("GGML_CUDA_HEAD_SCREEN_ROWS") ? std::max(16, std::min(384, atoi(getenv("GGML_CUDA_HEAD_SCREEN_ROWS")))) : 128;   // exact logits a token
    ggml_cuda_pool_alloc<int>           list(ctx.pool(), 8*GGML_CUDA_PICK_LD + 8);
    ggml_cuda_pool_alloc<float>         val(ctx.pool());
    if (draw) {
        val.alloc(8*GGML_CUDA_PICK_LD);
    }
    // up to 16 rows, one reading of the head: the scores of the whole vocabulary in yj, then for each 8 the exact ones of the best rows and the choice
    const auto choose = [&](const int64_t j0, const int T, float * yj) {
        const auto act_of = [&](const int o) { return (uint4 *) act.get() + (size_t) (o / 8)*s.nkb*144; };
        for (int o = 0; o < T; o += 8) {
            k_head_tiles_act<<<dim3(s.nkb*8, 8, 1), 32, 0, stream>>>((const float *) x->data + (j0 + o)*K, K, act_of(o), s.nkb, std::min(8, T - o));
        }
        if (T > 8) {
            k_head_high<2><<<n_tiles, 64, 0, stream>>>((const uint4 *) s.w, (const uint4 *) act.get(), yj, ncols, s.nkb, T);
        } else {
            k_head_high<1><<<n_tiles, 64, 0, stream>>>((const uint4 *) s.w, (const uint4 *) act.get(), yj, ncols, s.nkb, T);
        }
        int * count = list.get() + 8*GGML_CUDA_PICK_LD;
        for (int o = 0; o < T; o += 8) {
            const int To = std::min(8, T - o);
            ggml_cuda_pick_lists(yj + (size_t) o*ncols, gmax.get(), (int) ncols, To, draw ? draw_most : most, list.get(), count, stream);
            if (draw) {
                k_head_high_values<<<To, 512, 0, stream>>>((const uint4 *) s.w, act_of(o), list.get(), GGML_CUDA_PICK_LD, count, val.get());
                ggml_cuda_draw_lists(draw, list.get(), val.get(), count, GGML_CUDA_PICK_LD, To, (int) j0 + o, stream);
                continue;
            }
            k_head_high_best<<<To, 512, 0, stream>>>((const uint4 *) s.w, act_of(o), list.get(), GGML_CUDA_PICK_LD, count, (int) j0 + o, dst);
        }
    };
    if (draw == nullptr && hs_mode() == 2) {
        ggml_cuda_pool_alloc<float> full(ctx.pool(), (size_t) nrows*ncols);
        ggml_tensor d = *y;
        d.data = full.get();
        GGML_ASSERT(ggml_cuda_head_tiles_mul_mat(ctx, w, x, &d));
        for (int64_t j0 = 0; j0 < nrows; j0 += 16) {
            const int T = (int) std::min<int64_t>(16, nrows - j0);
            float * yj = (float *) y->data + j0*ncols;
            choose(j0, T, yj);
            k_head_screen_check<<<T, 256, 0, stream>>>(full.get() + j0*ncols, ncols, (int) ncols, (int) j0, dst, s.stats);
        }
        CUDA_CHECK(cudaGetLastError());
        return last - i;
    }
    for (int64_t j0 = 0; j0 < nrows; j0 += 16) {
        const int T = (int) std::min<int64_t>(16, nrows - j0);
        float * yj = (float *) y->data + j0*ncols;
        choose(j0, T, yj);
    }
    if (draw && draw_mode == 2) {
        ggml_tensor d = *y;
        GGML_ASSERT(ggml_cuda_head_tiles_mul_mat(ctx, w, x, &d));
        ggml_cuda_draw_check(ctx, draw, (float *) y->data, 0.0f, 0.0f, 0.0f);
    }
    CUDA_CHECK(cudaGetLastError());
    return last - i;
}

#else

int ggml_cuda_head_tiles_choose(ggml_backend_cuda_context &, const ggml_cgraph *, int) { return 0; }
bool ggml_cuda_head_tiles_prepare(const ggml_tensor *, int) { return false; }
bool ggml_cuda_head_tiles_placed(const ggml_tensor *) { return false; }
uint64_t ggml_cuda_head_tiles_epoch() { return 0; }
void ggml_cuda_head_tiles_guard(const ggml_tensor *, const char *) {}
void ggml_cuda_head_tiles_release(const void *, size_t) {}
bool ggml_cuda_head_tiles_get(const ggml_tensor *, void *, size_t, size_t) { return false; }
bool ggml_cuda_head_tiles_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
ggml_cuda_head_tiles_plain::ggml_cuda_head_tiles_plain(ggml_backend_cuda_context & ctx, const ggml_tensor * w) : w(w), mem(ctx.pool()) {}
ggml_cuda_head_tiles_write::ggml_cuda_head_tiles_write(const ggml_tensor *) {}
ggml_cuda_head_tiles_write::~ggml_cuda_head_tiles_write() {}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
