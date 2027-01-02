// ggml_glob_attn on RDNA3: Muse Glimmer's full-attention layers of a pass of up to 64 rows in two launches a layer, on the cache in the model's trained 4-bit
// format (GGML_TENSOR_FLAG_KV4_TILES), read where it lies. Its codes go to the INT8 products as they are, never unfolded: a value is (code m + c) u, with m and c
// by group of 32 dims and u by row, so a score is the sum over the groups of m (codes . q) + c sum(q), and P x V that of (P u m) . codes + sum(P u c).
// A block a (token, K/V head) as for the window (win-attn-amd.cuh); its waves take the keys by 16 in turn.
#pragma once
#include "win-attn-amd.cuh"
#include "convert.cuh"

#define GA_LAYERS 13
struct ga_step {
    int n;
    int cell[WA_T], used[WA_T], tail0[WA_T];   // a token's cell; the cells below `used` hold a key; all below tile tail0 are seen, of the two from there vis
    uint64_t vis[WA_T][2];
};
struct ga_rows { int8_t q[WA_T*4096]; float qs[WA_T*32]; int4 qg[WA_T*32]; float y[WA_T*4096]; float peak[WA_T*2]; int done[WA_T]; };

// quantize_f32_kv4_block by a wave, lane l the values 4 l to 4 l + 3: the lane's codes and, in every lane, the record of its group
static __device__ __forceinline__ void ga_kv4(const float4 x, int (&c)[4], uint32_t & rec) {
#pragma clang fp contract(off)
    float hi = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)), lo = fminf(fminf(x.x, x.y), fminf(x.z, x.w));
#pragma unroll
    for (int o = 4; o; o >>= 1) { hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o, 32)); lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o, 32)); }
    const float d = hi - lo, span = d > 0.0f ? d : fabsf(hi);
    const float scale = __half2float(__float2half_rn(fmaxf(__fdiv_rn(span, 15.0f), 0x1p-24f)));
    const float off   = __half2float(__float2half_rn(__fdiv_rn(lo, scale)));
    const float v[4] = { x.x, x.y, x.z, x.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = max(0, min(15, __float2int_rn(__fsub_rn(__fdiv_rn(v[i], scale), off))));
    float big = fmaxf(fabsf(__fmul_rn(off, scale)), fabsf(__fmul_rn(__fadd_rn(off, 15.0f), scale)));
    big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, 8, 32));
    big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, 16, 32));
    const float S = __uint_as_float((__float_as_uint(fmaxf(fmaxf(__fmul_rn(big, 1.0f/127.0f), 0x1p-14f), 1e-30f)) + 0x0007ffffu) & 0xfff80000u), z = __fdiv_rn(256.0f, S);
    const uint32_t m = (uint32_t) __float2int_rn(__fmul_rn(scale, z)), o = (uint32_t) (__float2int_rn(__fmul_rn(__fmul_rn(off, scale), z)) + 128);
    rec = m | ((__float_as_uint(S) >> 19) >> (3*((threadIdx.x & 31) >> 3)) & 7) << 13 | o << 16;
}

struct ga_prep_args {
    const float * q, * k, * v; int64_t sq, sk, sv;
    const ga_step * step; ga_rows * rows; char * t4;
    float qscale; int T;
};
static __global__ void __launch_bounds__(256) k_ga_prep(const ga_prep_args a) {
    const int lane = threadIdx.x & 31, T = a.T, r = blockIdx.x*8 + (threadIdx.x >> 5);
    if (r >= 36*T) {
        return;
    }
    const bool isv = r < 2*T, isk = !isv && r < 4*T;
    const int t = isv ? r >> 1 : isk ? (r - 2*T) >> 1 : (r - 4*T) >> 5, h = isv ? r & 1 : isk ? (r - 2*T) & 1 : (r - 4*T) & 31;
    float4 v = reinterpret_cast<const float4 *>((isv ? a.v + t*a.sv : isk ? a.k + t*a.sk : a.q + t*a.sq) + h*128)[lane];
    if (!isv) {
        float ss = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
#pragma unroll
        for (int i = 16; i; i >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, i, 32);
        const float n = rsqrtf(ss/128 + 1e-5f);
        v = make_float4(n*v.x, n*v.y, n*v.z, n*v.w);
    }
    if (!isv && !isk) {
        uint32_t w;
        const float s = wa_q8(v, &w);
        reinterpret_cast<uint32_t *>(a.rows->q + (size_t) (t*32 + h)*128)[lane] = w;
        int g = (int) (int8_t) w + (int) (int8_t) (w >> 8) + (int) (int8_t) (w >> 16) + (int) (int8_t) (w >> 24);
#pragma unroll
        for (int o = 4; o; o >>= 1) g += __shfl_xor_sync(0xffffffffu, g, o, 32);
        if ((lane & 7) == 0) {
            reinterpret_cast<int *>(a.rows->qg + t*32 + h)[lane >> 3] = g;
        }
        if (lane == 0) {
            a.rows->qs[t*32 + h] = s*a.qscale;
        }
        return;
    }
    const int64_t cell = a.step->cell[t];
    int c[4]; uint32_t rec;
    ga_kv4(v, c, rec);
    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t *>(a.t4 + ggml_cuda_kv4t_at(isv, cell, h, true))[lane >> 3] = rec;
    }
    if (isk) {   // value j of a group: word (j / 4) % 4 of the group's, its low halves for j < 16
        const uint32_t w = (uint32_t) (c[0] | c[1] << 8 | c[2] << 16 | c[3] << 24), up = __shfl_xor_sync(0xffffffffu, w, 4, 32);
        if (!(lane & 4)) {
            reinterpret_cast<uint32_t *>(a.t4 + ggml_cuda_kv4t_at(0, cell, h, false))[(lane & 3)*4 + (lane >> 3)] = w | up << 4;
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {   // four bits among those of eight cells: other tokens write theirs
        int sh;
        const size_t at = ggml_cuda_kv4t_vcode(cell, h, 4*lane + j, sh);
        uint32_t * w = reinterpret_cast<uint32_t *>(a.t4 + (at & ~(size_t) 3));
        const int s = (int) (at & 3)*8 + sh;
        atomicAnd(w, ~(15u << s));
        atomicOr(w, (uint32_t) c[j] << s);
    }
}

#ifndef GA_NW
#define GA_NW 24            // waves of a block: six a SIMD is what 256 registers leave room for
#endif
struct ga_args {
    const ga_step * step; ga_rows * rows; const char * t4;
    const float * gate; int64_t sg;
    float * out; int8_t * q; float * xs; int ldt;
};
static __device__ __forceinline__ uint32_t ga_get(const uint4 & v, const int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

static __global__ void __launch_bounds__(GA_NW*32) k_ga(const ga_args A) {
    __shared__ float sh[GA_NW][32];
    __shared__ float so[4][64][32];
    const int tok = blockIdx.x >> 1, hk = blockIdx.x & 1;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, half_ = lane >> 4, i16 = lane & 15;
    const int total = (A.step->used[tok] + 15) >> 4, tail = A.step->tail0[tok]*4;
    const uint64_t vis[2] = { A.step->vis[tok][0], A.step->vis[tok][1] };
    const int qi = tok*32 + hk*16 + i16;
    uint4 Q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) Q[j] = reinterpret_cast<const uint4 *>(A.rows->q + (size_t) qi*128)[j];
    const int4 qg4 = A.rows->qg[qi];
    const int qg[4] = { qg4.x, qg4.y, qg4.z, qg4.w };
    const float qsc = A.rows->qs[qi]*(1.0f/256.0f);
    const int qoff = 128*(qg[0] + qg[1] + qg[2] + qg[3]);
    wa_v8f o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = 0.0f;
    float mx = -INFINITY, sum = 0.0f, sp = 0.0f, og[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int u = wave; u < total; u += GA_NW) {
        uint32_t m = 0xffffu;
        if (u >= tail) {
            m = u >= tail + 8 ? 0u : (uint32_t) (vis[(u - tail) >> 2] >> (16*(u & 3))) & 0xffffu;
            if (m == 0) {
                continue;
            }
        }
        m >>= half_;
        const char * b = A.t4 + (size_t) ((u >> 2)*2 + hk)*GGML_CUDA_KV4T_TILE;
        const int e0 = (u & 3)*16;   // the tile's first key among the 64
        uint4 K[4], V[4], rk[8], rv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) K[j] = reinterpret_cast<const uint4 *>(b + (e0 + i16)*64)[j];
#pragma unroll
        for (int r = 0; r < 8; ++r) rk[r] = reinterpret_cast<const uint4 *>(b + 8192)[e0 + 2*r + half_];
#pragma unroll
        for (int j = 0; j < 4; ++j) V[j] = reinterpret_cast<const uint4 *>(b + 4096 + e0*64 + i16*64)[j];
#pragma unroll
        for (int r = 0; r < 8; ++r) rv[r] = reinterpret_cast<const uint4 *>(b + 9216)[e0 + 2*r + half_];
        const auto unit = [](const uint4 & r) { return __uint_as_float(((r.x >> 13 & 7) | (r.y >> 13 & 7) << 3 | (r.z >> 13 & 7) << 6 | (r.w >> 13 & 7) << 9) << 19); };   // (x 256)
        int si[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) si[r] = -qoff;
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) { const uint32_t w = ga_get(K[p], G); lo[p] = w & 0x0f0f0f0fu; hi[p] = (w >> 4) & 0x0f0f0f0fu; }
            wa_v8i c = {};
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, *reinterpret_cast<const wa_v4i *>(lo), true, *reinterpret_cast<const wa_v4i *>(&Q[2*G]), c, false);
            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, *reinterpret_cast<const wa_v4i *>(hi), true, *reinterpret_cast<const wa_v4i *>(&Q[2*G + 1]), c, false);
#pragma unroll
            for (int r = 0; r < 8; ++r) { const uint32_t w = ga_get(rk[r], G); si[r] = __mul24((int) (w & 0x1fff), c[r]) + si[r]; si[r] = (int) (int16_t) (w >> 16)*(int) (int16_t) qg[G] + si[r]; }
        }
        float s[8], top = -INFINITY;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r] = m >> (2*r) & 1 ? (float) si[r]*(unit(rk[r])*qsc) : -INFINITY;
            top = fmaxf(top, s[r]);
        }
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16, 32));
        if (__builtin_amdgcn_ballot_w32(top > mx) != 0) {   // a new largest score: what is summed so far to its scale
            const float n = fmaxf(mx, top), f = mx == -INFINITY ? 0.0f : __expf(mx - n);
            mx = n;
#pragma unroll
            for (int d = 0; d < 8; ++d) o[d] *= f;
            sum *= f; sp *= f;
#pragma unroll
            for (int G = 0; G < 4; ++G) og[G] *= f;
        }
        if (__builtin_amdgcn_ballot_w32(top > mx - 20.0f) == 0) {
            continue;   // no query gives a key here e^-20 of its largest weight: 131,072 of them are 3e-4 of it
        }
        float p[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            p[r] = __expf(s[r] - mx);
            sum += p[r];
            p[r] *= unit(rv[r]);
            sp += p[r];
        }
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            float w[8], big = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t x = ga_get(rv[r], G);
                w[r] = p[r]*(float) (x & 0x1fff);
                og[G] += p[r]*(float) ((int) x >> 16);
                big = fmaxf(big, w[r]);
            }
            big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, 16, 32));
            const float inv = big > 1e-30f ? 255.0f/big : 0.0f, sc = big*(1.0f/255.0f);
            uint32_t P[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t x = ((uint32_t) (w[2*j]*inv + 0.5f) | (uint32_t) (w[2*j + 1]*inv + 0.5f) << 16) << (8*half_);
                P[j] = x | __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);   // the other half's keys
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {   // dims 16 (2 G + j) + lane
                const int dt = 2*G + j;
                const uint32_t w0 = ga_get(V[dt >> 1], (dt & 1)*2), w1 = ga_get(V[dt >> 1], (dt & 1)*2 + 1);
                const uint32_t cv[4] = { w0 & 0x0f0f0f0fu, w1 & 0x0f0f0f0fu, (w0 >> 4) & 0x0f0f0f0fu, (w1 >> 4) & 0x0f0f0f0fu };
                wa_v8i c = {};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, *reinterpret_cast<const wa_v4i *>(cv), false, *reinterpret_cast<const wa_v4i *>(P), c, false);
#pragma unroll
                for (int r = 0; r < 8; ++r) o[dt][r] += (float) c[r]*sc;
            }
        }
    }
    // the waves' sums to the largest score of all
    sh[wave][lane] = mx;
    __syncthreads();
    float all = mx;
#pragma unroll
    for (int w = 0; w < GA_NW; ++w) all = fmaxf(all, sh[w][lane]);
    const float f = mx == -INFINITY ? 0.0f : __expf(mx - all);
#pragma unroll
    for (int G = 0; G < 4; ++G) {
        const float z = og[G] - 128.0f*sp, g = z + __shfl_xor_sync(0xffffffffu, z, 16, 32);
        o[2*G] = (o[2*G] + g)*(f*(1.0f/256.0f)); o[2*G + 1] = (o[2*G + 1] + g)*(f*(1.0f/256.0f));
    }
    __syncthreads();
    sh[wave][lane] = (sum + __shfl_xor_sync(0xffffffffu, sum, 16, 32))*f;
    wa_end(o, sh, so, tok, hk, A.gate, A.sg, A.out, A.rows->y, A.rows->peak, A.rows->done, A.q, A.xs, A.ldt);
}
