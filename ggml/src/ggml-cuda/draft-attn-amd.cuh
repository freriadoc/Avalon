// ggml_draft_attn on RDNA3: the attention of a DFlash2 block (up to 16 rows that all see one another and the 2,047 positions before each) in two launches a layer,
// on a ring of keys beside llama.cpp's cache as for the window layers of the model (win-attn-amd.cuh, whose kernel's body it shares). The queries of four rows and
// of the four heads of a K/V head read the same keys: a block of 16 queries.
#pragma once
#include "win-attn-amd.cuh"
#include "draft-attn.cuh"

#define DA_T         16
#define DA_LAYERS    5
#define DA_RING      2176                            // positions of a ring: the window, the block, a tile at either end
#define DA_WORDS     (4 + GGML_CUDA_DRAFT_ATTN_IMP)
#define DA_IMP_WAVES 512                             // 64 rows of llama.cpp's cache at a time x 8 heads
struct da_ring { int8_t k[8][DA_RING*128]; float s[8][DA_RING]; half v[8][DA_RING*128]; };
struct da_rows { int8_t q[DA_T*4096]; float qs[DA_T*32]; float y[DA_T*4096]; float peak[DA_T*8]; int done[DA_T/4]; };

static __device__ __forceinline__ void da_put(da_ring * ring, const int h, const int pos, const int lane, const float4 * k, const float4 * v) {
    const int key = pos % DA_RING;
    if (k != nullptr) {
        uint32_t w;
        const float s = wa_q8(*k, &w);
        reinterpret_cast<uint32_t *>(ring->k[h] + (size_t) key*128)[lane] = w;
        if (lane == 0) {
            ring->s[h][wa_slot(key)] = s;
        }
    }
    if (v != nullptr) {
        wa_put_v(ring->v[h], key, lane, *v);
    }
}

struct da_prep_args {
    const float * q, * k, * v; int64_t sq, sk, sv;   // floats from a row to the next
    const float * qn, * kn;                          // weights of the norms of Q and K
    const half * k16, * v16;                         // the layer's rows in llama.cpp's cache, [cell][8 x 128]
    const int32_t * step; da_ring * ring; da_rows * rows;
    float theta_scale, qscale; int T;
};
// the context rows the ring does not hold yet, then the block's: Q in INT8, K and V to the ring
static __global__ void __launch_bounds__(256) k_da_prep(const da_prep_args a) {
    const int lane = threadIdx.x & 31, T = a.T;
    int r = blockIdx.x*8 + (threadIdx.x >> 5);
    if (r < DA_IMP_WAVES) {
        const int h = r & 7, first = a.step[2], n = a.step[3];
        for (int i = r >> 3; i < n; i += DA_IMP_WAVES/8) {
            const size_t at = (size_t) a.step[4 + i]*1024 + h*128 + 4*lane;
            const half * x = a.k16 + at, * y = a.v16 + at;
            const float4 k = make_float4(__half2float(x[0]), __half2float(x[1]), __half2float(x[2]), __half2float(x[3]));
            const float4 v = make_float4(__half2float(y[0]), __half2float(y[1]), __half2float(y[2]), __half2float(y[3]));
            da_put(a.ring, h, first + i, lane, &k, &v);
        }
        return;
    }
    r -= DA_IMP_WAVES;
    if (r >= 48*T) {
        return;
    }
    const int pos0 = a.step[1];
    if (r < 8*T) {
        const int t = r >> 3, h = r & 7;
        const float4 v = reinterpret_cast<const float4 *>(a.v + t*a.sv + h*128)[lane];
        da_put(a.ring, h, pos0 + t, lane, nullptr, &v);
        return;
    }
    r -= 8*T;
    const bool isk = r < 8*T;
    const int t = isk ? r >> 3 : (r - 8*T) >> 5, h = isk ? r & 7 : (r - 8*T) & 31;
    const float4 v = reinterpret_cast<const float4 *>((isk ? a.k + t*a.sk : a.q + t*a.sq) + h*128)[lane], w4 = reinterpret_cast<const float4 *>(isk ? a.kn : a.qn)[lane];
    float ss = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
#pragma unroll
    for (int i = 16; i; i >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, i, 32);
    const float n = rsqrtf(ss/128 + 1e-5f);
    const float x[4] = { n*v.x*w4.x, n*v.y*w4.y, n*v.z*w4.z, n*v.w*w4.w };
    float y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {   // value d turns with value d + 64
        const float an = (float) (pos0 + t)*powf(a.theta_scale, (float) (4*(lane & 15) + j)), o = __shfl_xor_sync(0xffffffffu, x[j], 16, 32);
        y[j] = lane < 16 ? x[j]*cosf(an) - o*sinf(an) : x[j]*cosf(an) + o*sinf(an);
    }
    const float4 z = make_float4(y[0], y[1], y[2], y[3]);
    if (isk) {
        da_put(a.ring, h, pos0 + t, lane, &z, nullptr);
        return;
    }
    uint32_t w;
    const float s = wa_q8(z, &w);
    reinterpret_cast<uint32_t *>(a.rows->q + (size_t) (t*32 + h)*128)[lane] = w;
    if (lane == 0) {
        a.rows->qs[t*32 + h] = s*a.qscale;
    }
}

struct da_args {
    const int32_t * step; const da_ring * ring; da_rows * rows; int T;
    float * out;                       // the fp32 rows, or null: the INT8 rows q, xs of the product that alone reads them
    int8_t * q; float * xs; int ldt;
};
static __global__ void __launch_bounds__(WA_TH) k_da(const da_args A) {
    __shared__ float sh[WA_NW][32];
    __shared__ float so[4][64][32];
    const int hk = blockIdx.x & 7, g = blockIdx.x >> 3, lane = threadIdx.x & 31, i16 = lane & 15, wave = threadIdx.x >> 5;
    const int n = A.step[0], pos0 = A.step[1], t0 = max(0, pos0 - (WA_WIN - 1)) >> 4, total = ((pos0 + n - 1) >> 4) - t0 + 1;
    const int lo = pos0 + 4*g + (i16 >> 2) - (WA_WIN - 1), qi = (4*g + (i16 >> 2))*32 + 4*hk + (i16 & 3);
    uint4 Q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) Q[j] = reinterpret_cast<const uint4 *>(A.rows->q + (size_t) qi*128)[j];
    const float qsc = A.rows->qs[qi];
    const auto where = [&](const int u, const int8_t * & k, const float * & c, const half * & v) {   // (past the last: any, its keys masked)
        const size_t t = (t0 + u) % (DA_RING/16);
        k = A.ring->k[hk] + t*2048; c = A.ring->s[hk] + t*16; v = A.ring->v[hk] + t*2048;
    };
    const auto seen = [&](const int u) -> uint32_t {
        if (u >= total) return 0;
        const int a = (t0 + u)*16;
        uint32_t m = 0xffffu;
        if (lo > a) m = lo - a > 15 ? 0u : m & 0xffffu << (lo - a);
        if (pos0 + n < a + 16) m &= 0xffffu >> (a + 16 - pos0 - n);
        return m;
    };
    wa_v8f o[8];
    wa_core<WA_TILES>(Q, qsc, total, where, seen, o, sh);
    wa_join<WA_NW>(o, so);
    if (threadIdx.x >= 512) {
        return;   // (a barrier does not wait for waves that ended)
    }
    // 16 queries x 128 values, 4 side by side a thread
    const int at = 4*threadIdx.x, a = at >> 7, d = at & 127, t = 4*g + (a >> 2);
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < WA_NW; ++w) tot += sh[w][a];
    const float inv = 1.0f/tot;
    float y[4], m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float x = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) x += so[w][(d + j) >> 1][((d + j) & 1)*16 + a];
        y[j] = x*inv;
        m = fmaxf(m, fabsf(y[j]));
    }
    float * to = A.out ? A.out : A.rows->y;
    if (t < A.T) {
        *reinterpret_cast<float4 *>(to + (size_t) t*4096 + (4*hk + (a & 3))*128 + d) = make_float4(y[0], y[1], y[2], y[3]);
    }
    if (A.out) {
        return;
    }
    // the last of the eight blocks of four rows makes their INT8 rows
#pragma unroll
    for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i, 32));
    __syncthreads();
    sh[wave][lane] = m;
    __syncthreads();
    __shared__ int last;
    if (threadIdx.x < 4) {
        A.rows->peak[(4*g + threadIdx.x)*8 + hk] = fmaxf(fmaxf(sh[4*threadIdx.x][0], sh[4*threadIdx.x + 1][0]), fmaxf(sh[4*threadIdx.x + 2][0], sh[4*threadIdx.x + 3][0]));
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(A.rows->done + g, 1);
    }
    __syncthreads();
    if (last != 7) {
        return;
    }
    __threadfence();
    if (threadIdx.x == 0) {
        A.rows->done[g] = 0;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = 4*g + 2*i + (threadIdx.x >> 8), j = threadIdx.x & 255;
        if (row >= A.T) {
            return;
        }
        float pk = 0.0f;
#pragma unroll
        for (int h = 0; h < 8; ++h) pk = fmaxf(pk, A.rows->peak[row*8 + h]);
        const float scale = vt::tok_scale(pk);
        float u[16];
        vt::ld16f(to + (size_t) row*4096 + j*16, u);
        if (j == 0) {
            A.xs[row - A.ldt] = scale;
        }
        vt::put_tok(u, 1.0f/scale, j, A.q + (size_t) row*4096, A.xs, A.ldt, row);
    }
}
