// GGML_OP_WIN_ATTN on RDNA3: Muse Glimmer's window attention of a pass of up to 64 rows (a tree of drafts) in two launches a layer.
// The keys are kept beside llama.cpp's cache, which stays what every other reader takes, as win-attn.cu does on NVIDIA; the kernels and their layout are this
// card's: a block a (token, K/V head), whose 16 queries see the same keys, so that nothing is joined afterwards; scores in INT8 (a scale a row), P x V in F16.
// Ring of a (layer, K/V head): WA_RING positions in tiles of 16; K INT8 [tile][key][128], its scales [tile][even keys, odd keys]; V F16 by columns
// [tile][8][16 dims][16 keys] (P's product reads the keys of a dim side by side). A pass keeps its rows in a buffer of its own, laid out the same way, key i =
// row i: a token sees the ring before the pass and its ancestors in that buffer; the next pass takes the accepted rows into the ring first (wa_step::take).
#pragma once
#include "common.cuh"
#include "vtiles-amd.cuh"

typedef short wa_v16 __attribute__((vector_size(32)));
typedef int   wa_v4i __attribute__((vector_size(16)));
typedef float wa_v8f __attribute__((ext_vector_type(8)));
typedef int   wa_v8i __attribute__((vector_size(32)));

#if defined(RDNA3)
#define WA_WMMA_I8  __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32
#define WA_WMMA_F16 __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
#else   // never launched (wa_init, da_init, ga_init)
#define WA_WMMA_I8(sa, a, sb, b, c, clamp) (c)
#define WA_WMMA_F16(a, b, c) (c)
#endif

#define WA_RING   4096
#define WA_WIN    2048
#define WA_LAYERS 39
#define WA_T      64            // rows of a pass
#define WA_NW     24
#define WA_TH     (WA_NW*32)
#define WA_TILES  6             // of a wave: 129 tiles of the window and 4 of the pass by 24 waves

struct wa_step {
    int pos0, n, odd, n_take;   // odd: which of the two buffers of rows this pass writes
    int pos[WA_T];
    uint64_t see[WA_T];         // the rows of the pass a token sees, a bit each
    int2 take[WA_T];            // {row of the pass before, its position}
};
struct wa_own  { int8_t k[2][WA_T*128]; float s[2][WA_T]; half v[2][WA_T*128]; };
struct wa_ring { int8_t k[2][WA_RING*128]; float s[2][WA_RING]; half v[2][WA_RING*128]; };
struct wa_rows { int8_t q[WA_T*4096]; float qs[WA_T*32]; float y[WA_T*4096]; float peak[WA_T*2]; int done[WA_T]; };

static __device__ __forceinline__ int wa_slot(const int i) { return (i & ~15) + (i & 1)*8 + ((i & 15) >> 1); }

// four values of a row as INT8 (lane l: 4 l to 4 l + 3), by a wave; the scale returned
static __device__ __forceinline__ float wa_q8(const float4 v, uint32_t * o) {
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i, 32));
    const float s = fmaxf(m*(1.0f/127.0f), 1e-20f), inv = 1.0f/s;
    const auto c = [&](const float x) { return (uint32_t) max(-127, min(127, __float2int_rn(x*inv))) & 255u; };
    *o = c(v.x) | c(v.y) << 8 | c(v.z) << 16 | c(v.w) << 24;
    return s;
}
static __device__ __forceinline__ void wa_put_v(half * v, const int key, const int lane, const float4 x) {
    half * o = v + (size_t) (key >> 4)*2048 + (4*lane)*16 + (key & 15);
    o[0] = __float2half(x.x); o[16] = __float2half(x.y); o[32] = __float2half(x.z); o[48] = __float2half(x.w);
}

// the rows of the pass: Q normed, rotated and in INT8; K likewise, in llama.cpp's cache too; V in both; and before them the accepted rows of the pass before
struct wa_prep_args {
    const float * q, * k, * v; int64_t sq, sk, sv;   // floats from a token to the next
    const wa_step * step; wa_ring * ring; wa_own * own; wa_rows * rows;
    half * k16, * v16; const int64_t * cells;
    float theta_scale, qscale; int T;
};
static __global__ void __launch_bounds__(256) k_wa_prep(const wa_prep_args a) {
    const int lane = threadIdx.x & 31, T = a.T;
    int r = blockIdx.x*8 + (threadIdx.x >> 5);
    const int odd = a.step->odd;
    if (r < 2*WA_T) {
        const int i = r >> 1, h = r & 1;
        if (i < a.step->n_take) {
            const int2 c = a.step->take[i];
            const wa_own & o = a.own[odd ^ 1];
            const int key = c.y & (WA_RING - 1);
            reinterpret_cast<uint32_t *>(a.ring->k[h] + (size_t) key*128)[lane] = reinterpret_cast<const uint32_t *>(o.k[h] + c.x*128)[lane];
            const half * s = o.v[h] + (c.x >> 4)*2048 + (4*lane)*16 + (c.x & 15);
            half * d = a.ring->v[h] + (size_t) (key >> 4)*2048 + (4*lane)*16 + (key & 15);
            d[0] = s[0]; d[16] = s[16]; d[32] = s[32]; d[48] = s[48];
            if (lane == 0) {
                a.ring->s[h][wa_slot(key)] = o.s[h][wa_slot(c.x)];
            }
        }
        return;
    }
    r -= 2*WA_T;
    if (r >= 36*T) {
        return;
    }
    wa_own & own = a.own[odd];
    if (r < 2*T) {
        const int t = r >> 1, h = r & 1;
        const float4 x = reinterpret_cast<const float4 *>(a.v + t*a.sv + h*128)[lane];
        wa_put_v(own.v[h], t, lane, x);
        half * o = a.v16 + a.cells[t]*256 + h*128 + 4*lane;
        o[0] = __float2half(x.x); o[1] = __float2half(x.y); o[2] = __float2half(x.z); o[3] = __float2half(x.w);
        return;
    }
    r -= 2*T;
    const bool isk = r < 2*T;
    const int t = isk ? r >> 1 : (r - 2*T) >> 5, h = isk ? r & 1 : (r - 2*T) & 31;
    float4 v = reinterpret_cast<const float4 *>((isk ? a.k + t*a.sk : a.q + t*a.sq) + h*128)[lane];
    float ss = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
#pragma unroll
    for (int i = 16; i; i >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, i, 32);
    const float n = rsqrtf(ss/128 + 1e-5f), p = a.step->pos[t];
    const float a0 = p*powf(a.theta_scale, 2*lane), a1 = p*powf(a.theta_scale, 2*lane + 1);
    const float c0 = cosf(a0), s0 = sinf(a0), c1 = cosf(a1), s1 = sinf(a1);
    v = make_float4(n*(v.x*c0 - v.y*s0), n*(v.x*s0 + v.y*c0), n*(v.z*c1 - v.w*s1), n*(v.z*s1 + v.w*c1));
    uint32_t w;
    const float s = wa_q8(v, &w);
    if (isk) {
        reinterpret_cast<uint32_t *>(own.k[h] + t*128)[lane] = w;
        if (lane == 0) {
            own.s[h][wa_slot(t)] = s;
        }
        half * o = a.k16 + a.cells[t]*256 + h*128 + 4*lane;
        o[0] = __float2half(v.x); o[1] = __float2half(v.y); o[2] = __float2half(v.z); o[3] = __float2half(v.w);
    } else {
        reinterpret_cast<uint32_t *>(a.rows->q + (size_t) (t*32 + h)*128)[lane] = w;
        if (lane == 0) {
            a.rows->qs[t*32 + h] = s*a.qscale;
        }
    }
}

// the rows cells[i] of llama.cpp's cache as the keys of positions pos0 + i, a wave a (position, K/V head)
static __global__ void __launch_bounds__(256) k_wa_import(const half * __restrict__ k16, const half * __restrict__ v16, const int32_t * __restrict__ cells, wa_ring * ring, const int pos0, const int n) {
    const int lane = threadIdx.x & 31, r = blockIdx.x*8 + (threadIdx.x >> 5), i = r >> 1, h = r & 1;
    if (i >= n || cells[i] < 0) {   // (a position the cache no longer holds)
        return;
    }
    const int key = (pos0 + i) & (WA_RING - 1);
    const half * k = k16 + (size_t) cells[i]*256 + h*128 + 4*lane, * v = v16 + (size_t) cells[i]*256 + h*128 + 4*lane;
    uint32_t w;
    const float s = wa_q8(make_float4(__half2float(k[0]), __half2float(k[1]), __half2float(k[2]), __half2float(k[3])), &w);
    reinterpret_cast<uint32_t *>(ring->k[h] + (size_t) key*128)[lane] = w;
    if (lane == 0) {
        ring->s[h][wa_slot(key)] = s;
    }
    half * d = ring->v[h] + (size_t) (key >> 4)*2048 + (4*lane)*16 + (key & 15);
    d[0] = v[0]; d[16] = v[1]; d[32] = v[2]; d[48] = v[3];
}

template <int NW>
static __device__ __forceinline__ void wa_join(const wa_v8f (&o)[8], float (&so)[4][64][32]) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    // the waves' sums, four at a time, in a fixed order: the same bits at every run
#pragma unroll
    for (int g = 0; g < NW/4; ++g) {
        if (wave >> 2 == g) {
#pragma unroll
            for (int d = 0; d < 8; ++d)
#pragma unroll
                for (int r = 0; r < 8; ++r) so[wave & 3][d*8 + r][lane] = g == 0 ? o[d][r] : so[wave & 3][d*8 + r][lane] + o[d][r];
        }
        __syncthreads();
    }
}
// a block's last part: o [8][8] of each wave (o[d][r], lane: dim 16 d + 2 r + lane / 16 of query lane % 16) summed and divided by the sums of P in sh, times the gate:
// the token's fp32 row, or its INT8 row by the second of its two blocks
template <int NW>
static __device__ __forceinline__ void wa_end(const wa_v8f (&o)[8], float (&sh)[NW][32], float (&so)[4][64][32], const int tok, const int hk, const float * gate, const int64_t sg,
        float * out, float * ys, float * peak, int * done, int8_t * q, float * xs, const int ldt) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    wa_join<NW>(o, so);
    // 16 x 128 values over the first 512 threads, 4 side by side each, times the gate
    if (NW > 16 && threadIdx.x >= 512) {
        return;   // (a barrier does not wait for waves that ended)
    }
    const int at = 4*threadIdx.x, a = at >> 7, d = at & 127;
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) tot += sh[w][a];
    const float inv = 1.0f/tot;
    const float4 g4 = reinterpret_cast<const float4 *>(gate + tok*sg + hk*2048)[threadIdx.x];
    const float g[4] = { g4.x, g4.y, g4.z, g4.w };
    float y[4], m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float x = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) x += so[w][(d + j) >> 1][((d + j) & 1)*16 + a];
        y[j] = x*inv*(1.0f/(1.0f + __expf(-g[j])));
        m = fmaxf(m, fabsf(y[j]));
    }
    float * to = (out ? out : ys) + (size_t) tok*4096;
    *reinterpret_cast<float4 *>(to + hk*2048 + at) = make_float4(y[0], y[1], y[2], y[3]);
    if (out) {
        return;
    }
    // the second of a token's two blocks to finish makes its INT8 row
#pragma unroll
    for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i, 32));
    __syncthreads();
    sh[wave][lane] = m;
    __syncthreads();
    __shared__ int last;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 1; w < 16; ++w) m = fmaxf(m, sh[w][0]);
        peak[2*tok + hk] = m;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(done + tok, 1);
    }
    __syncthreads();
    if (last == 0) {
        return;
    }
    __threadfence();
    if (threadIdx.x == 0) {
        done[tok] = 0;
    }
    if (threadIdx.x >= 256) {
        return;
    }
    const float scale = vt::tok_scale(fmaxf(peak[2*tok], peak[2*tok + 1]));
    float u[16];
    vt::ld16f(to + threadIdx.x*16, u);
    if (threadIdx.x == 0) {
        xs[tok - ldt] = scale;
    }
    vt::put_tok(u, 1.0f/scale, threadIdx.x, q + (size_t) tok*4096, xs, ldt, tok);
}
struct wa_args {
    const wa_step * step; const wa_ring * ring; const wa_own * own; wa_rows * rows;
    const float * gate; int64_t sg;
    float * out;                       // the fp32 rows, or null: the INT8 rows q, xs of the product that alone reads them
    int8_t * q; float * xs; int ldt;
};
// 16 queries of a wave of lanes (Q: a lane's 128 dims, query lane % 16) on `total` tiles of 16 keys, K in INT8 and V in F16 by columns: P x V in o (wa_end), each
// wave's sum of P in sh. where(u, k, c, v): tile u's rows, scales and values; seen(u): the keys of it that the lane's query sees, a bit each
template <int TILES, class W, class M>
static __device__ __forceinline__ void wa_core(const uint4 (&Q)[8], const float qsc, const int total, const W & where, const M & seen, wa_v8f (&o)[8], float (&sh)[WA_NW][32]) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, half_ = lane >> 4, i16 = lane & 15;
    const int nmax = (total + WA_NW - 1)/WA_NW;
    float s[TILES][8], mx = -INFINITY;
    uint4 K[2][8]; float4 ks[2][2];
    const auto load = [&](const int i, const int b) {
        const int8_t * k; const float * c; const half * v;
        where(wave + i*WA_NW, k, c, v);
        k += i16*128; c += half_*8;
#pragma unroll
        for (int j = 0; j < 8; ++j) K[b][j] = reinterpret_cast<const uint4 *>(k)[j];
#pragma unroll
        for (int j = 0; j < 2; ++j) ks[b][j] = reinterpret_cast<const float4 *>(c)[j];
    };
    load(0, 0);
#pragma unroll
    for (int i = 0; i < TILES; ++i) {
        const int b = i & 1;
#pragma unroll
        for (int r = 0; r < 8; ++r) s[i][r] = -INFINITY;
        if (i < nmax) {
            if (i + 1 < TILES) load(i + 1, b ^ 1);   // ahead of the products
            wa_v8i c = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) c = WA_WMMA_I8(true, *reinterpret_cast<const wa_v4i *>(&K[b][j]), true, *reinterpret_cast<const wa_v4i *>(&Q[j]), c, false);   // c[r]: key 2 r + half, query i16
            const uint32_t m = seen(wave + i*WA_NW) >> half_;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 & k4 = ks[b][r >> 2];
                const float sk = (r & 3) == 0 ? k4.x : (r & 3) == 1 ? k4.y : (r & 3) == 2 ? k4.z : k4.w;
                s[i][r] = m >> (2*r) & 1 ? (float) c[r]*(sk*qsc) : -INFINITY;
                mx = fmaxf(mx, s[i][r]);
            }
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16, 32));
    sh[wave][lane] = mx;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < WA_NW; ++w) mx = fmaxf(mx, sh[w][lane]);
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = 0.0f;
    float sum = 0.0f;
    uint4 V[2][16];
    const auto loadv = [&](const int i, const int b) {
        const int8_t * k; const float * c; const half * v;
        where(wave + i*WA_NW, k, c, v);
        v += i16*16;
#pragma unroll
        for (int d = 0; d < 8; ++d) { V[b][2*d] = reinterpret_cast<const uint4 *>(v + d*256)[0]; V[b][2*d + 1] = reinterpret_cast<const uint4 *>(v + d*256)[1]; }
    };
    loadv(0, 0);
#pragma unroll
    for (int i = 0; i < TILES; ++i) {
        const int b = i & 1;
        if (i < nmax) {
            if (i + 1 < TILES) loadv(i + 1, b ^ 1);
            uint32_t pk[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float e = __expf(s[i][r] - mx);
                sum += e;
                const uint32_t x = __half_as_ushort(__float2half(e)), y = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);   // the other half's key
                pk[r] = half_ ? y | x << 16 : x | y << 16;
            }
            const uint4 P[2] = { make_uint4(pk[0], pk[1], pk[2], pk[3]), make_uint4(pk[4], pk[5], pk[6], pk[7]) };
#pragma unroll
            for (int d = 0; d < 8; ++d) o[d] = WA_WMMA_F16(*reinterpret_cast<const wa_v16 *>(&V[b][2*d]), *reinterpret_cast<const wa_v16 *>(P), o[d]);   // o[d][r]: dim 16 d + 2 r + half, query i16
        }
    }
    __syncthreads();
    sh[wave][lane] = sum + __shfl_xor_sync(0xffffffffu, sum, 16, 32);
}
static __global__ void __launch_bounds__(WA_TH) k_wa(const wa_args A) {
    __shared__ float sh[WA_NW][32];
    __shared__ float so[4][64][32];
    const int tok = blockIdx.x >> 1, hk = blockIdx.x & 1;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, half_ = lane >> 4, i16 = lane & 15;
    const int pos0 = A.step->pos0, nrows = A.step->n;
    const uint64_t see = A.step->see[tok];
    const wa_own & own = A.own[A.step->odd];
    const int lo = max(0, A.step->pos[tok] - (WA_WIN - 1)), t0 = lo >> 4, nt = pos0 > lo ? ((pos0 - 1) >> 4) - t0 + 1 : 0, total = nt + ((nrows + 15) >> 4);
    uint4 Q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) Q[j] = reinterpret_cast<const uint4 *>(A.rows->q + (size_t) (tok*32 + hk*16 + i16)*128)[j];
    const float qsc = A.rows->qs[tok*32 + hk*16 + i16];
    const auto where = [&](const int u, const int8_t * & k, const float * & c, const half * & v) {   // (past the last: any, its keys masked)
        const bool mine = u >= nt;
        const size_t t = u >= total ? 0 : mine ? u - nt : (t0 + u) & (WA_RING/16 - 1);
        k = (mine ? own.k[hk] : A.ring->k[hk]) + t*2048; c = (mine ? own.s[hk] : A.ring->s[hk]) + t*16; v = (mine ? own.v[hk] : A.ring->v[hk]) + t*2048;
    };
    const auto seen = [&](const int u) -> uint32_t {
        if (u >= total) return 0;
        if (u >= nt) return (uint32_t) (see >> (16*(u - nt))) & 0xffffu;
        const int a = (t0 + u)*16;
        uint32_t m = 0xffffu;
        if (lo > a) m &= 0xffffu << (lo - a);
        if (pos0 < a + 16) m &= 0xffffu >> (a + 16 - pos0);
        return m;
    };
    wa_v8f o[8];
    wa_core<WA_TILES>(Q, qsc, total, where, seen, o, sh);
    wa_end(o, sh, so, tok, hk, A.gate, A.sg, A.out, A.rows->y, A.rows->peak, A.rows->done, A.q, A.xs, A.ldt);
}
