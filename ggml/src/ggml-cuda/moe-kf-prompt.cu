// The MoE block of a prompt with routed experts in KF4 tiles, as QEngine runs it (k_topk_rows, k_jobs_pf, k_xh_to_q, k_moe_gu_q, k_act_to_q,
// k_moe_dn_q2, k_moe_sum: kernels/router.cuh, moe_prefill.cuh, prefill_quant.cuh, moe_prefill_quant.cuh; MIT, Copyright (c) Krzysztof Jagus,
// licenses/LICENSE-qengine). A job: a group of 128 of an expert's intermediate rows and up to 64 of its tokens; INT8 activations against the kf levels
// in INT8, one pass over K for all the job's tokens; the products' outputs by (token, expert) slot, then summed in a fixed order.
// Here: our router product (router-thin.cu), our tensors' places, F32 activations quantized directly, the scratch inside the down's unwritten output.
#include "moe-kf.cuh"
#include "moe-cache.cuh"
#include "router-thin.cuh"

#ifndef GGML_USE_HIP

namespace {

constexpr int H = 2048, KF = 512, NE = 256, NW = NE/32, K8 = 8, GRP = 128, NG = KF/GRP, SHJ = 64;
constexpr size_t GU_Q = (size_t) 2*GRP*H/2, GU_S = (size_t) 2*GRP*(H/128)*2, GU_B = GU_Q + GU_S, DN_Q = (size_t) H*GRP/2, DN_S = (size_t) H*2, DN_B = DN_Q + DN_S;
constexpr size_t SGU_Q = 2*GU_Q, SGU_B = SGU_Q + GU_S, SDN_Q = 2*DN_Q, SDN_B = SDN_Q + DN_S, EXP_B = 2*GU_B;
constexpr float XH = 16.0f, XH_CLAMP = 2047.0f, MAGIC = 12582912.0f, KF_LV = 8.0f/127.0f;
constexpr int XQS = H/64;   // scales a row

struct pf_job { const uint4 * gq; const __half * gs; const uint4 * dq; const __half * ds; int off, n, aoff, ng; };   // gq's bit 0: the shared expert
struct pf_base { const char * gate, * up, * down, * sgu, * sdn; const uint64_t * tab; };   // tab: each expert's gate, up, down addresses (the expert cache)

__device__ __forceinline__ uint32_t prm(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ void q_mma(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void q_mma_init(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {   // from the bits of 1.5 * 2^23: the sums read as floats
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x4B400000u));
#else
    c[0] = c[1] = c[2] = c[3] = 0;
#endif
}
__device__ __forceinline__ void cp16(void * d, const void * s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned) __cvta_generic_to_shared(d)), "l"(s));
#endif
}
__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;");
#endif
}
template <int N> __device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
#endif
}
// a kf word -> the levels round(127 kf) of rows g and g + 8
__device__ __forceinline__ void kf_word(uint32_t w, uint32_t & rg, uint32_t & rg8) {
    const uint32_t s0 = (w >> 7) & 0x01010101u, s1 = (w >> 3) & 0x01010101u;
    const uint32_t r0 = (prm(0x2b1e1206u, 0x7f604b3au, w & 0x7777u) ^ (s0*255u)) + s0;
    const uint32_t r1 = (prm(0x2b1e1206u, 0x7f604b3au, (w >> 16) & 0x7777u) ^ (s1*255u)) + s1;
    rg  = prm(r0, r1, 0x5140u);
    rg8 = prm(r0, r1, 0x7362u);
}
__device__ __forceinline__ void deq_kf(uint32_t q0, uint32_t q1, uint32_t a[4]) { kf_word(q0, a[0], a[1]); kf_word(q1, a[2], a[3]); }
__device__ __forceinline__ void deq_w8(const uint4 & u, uint32_t a[4]) {
    a[0] = prm(u.x, u.y, 0x5140u); a[1] = prm(u.x, u.y, 0x7362u); a[2] = prm(u.z, u.w, 0x5140u); a[3] = prm(u.z, u.w, 0x7362u);
}
__device__ __forceinline__ float q_scale(float m) { return m > 0.0f ? __uint_as_float(__float_as_uint(m/127.0f) & ~3u) : 1.0f; }   // 22 bits: MAGIC * scale exact
__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t) v << 16); }
__device__ __forceinline__ int xh_pos(int k) { return (k & ~63) | (k & 1) | ((k >> 2) & 14) | ((k & 6) << 3); }
__device__ __forceinline__ void store_xh(__half * row, int k, float v) { row[xh_pos(k)] = __float2half_rn(fminf(fmaxf(v, -XH_CLAMP), XH_CLAMP)*(1.0f/XH)); }
__device__ __forceinline__ float silu_(float x) { return x/(1.0f + __expf(-x)); }
__device__ __forceinline__ unsigned fkey(float x) { const unsigned u = __float_as_uint(x); return u & 0x80000000u ? ~u : u | 0x80000000u; }
__device__ __forceinline__ float kfloat(unsigned k) { return __uint_as_float(k & 0x80000000u ? k & 0x7fffffffu : ~k); }
__device__ __forceinline__ uint32_t pack4(float a, float b, float c, float d, float inv) {
    return (uint32_t) (__float2int_rn(a*inv) & 255) | (uint32_t) (__float2int_rn(b*inv) & 255) << 8 | (uint32_t) (__float2int_rn(c*inv) & 255) << 16 | (uint32_t) (__float2int_rn(d*inv) & 255) << 24;
}

// a row a block: the 8 best experts, their softmax, the shared expert's gate
__global__ void __launch_bounds__(NE) k_kfp_topk(const float * __restrict__ lg, const float * __restrict__ sg, int * __restrict__ sel, float * __restrict__ wt, float * __restrict__ sh) {
    __shared__ unsigned ck[NW*2];
    __shared__ int ci[NW*2], wi[K8];
    __shared__ float wv[K8];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, t = blockIdx.x;
    unsigned key = fkey(lg[(size_t) t*NE + e]);
    if (e == 0) sh[t] = 1.0f/(1.0f + __expf(-sg[t]));
    for (int k = 0; k < K8; k++) {
        const int b = (k & 1)*NW;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const unsigned M = __reduce_max_sync(0xffffffffu, key);
#else
        const unsigned M = key;
#endif
        const int l = __ffs(__ballot_sync(0xffffffffu, key == M)) - 1;
        if (lane == 0) { ck[b + warp] = M; ci[b + warp] = warp*32 + l; }
        __syncthreads();
        unsigned bk = ck[b];
        int bi = ci[b];
#pragma unroll
        for (int w = 1; w < NW; w++) {
            if (ck[b + w] > bk) { bk = ck[b + w]; bi = ci[b + w]; }
        }
        if (bi == e) key = 0u;
        if (e == 0) { wv[k] = kfloat(bk); wi[k] = bi; }
    }
    __syncthreads();
    if (e < 32) {
        const float v = e < K8 ? __expf(wv[e] - wv[0]) : 0.0f;
        float tot = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (e < K8) { sel[t*K8 + e] = wi[e]; wt[t*K8 + e] = v/tot; }
    }
}

// the jobs: each expert's tokens and weights, its groups by chunks of SHJ tokens, then the shared expert's (every token)
__global__ void __launch_bounds__(NE) k_kfp_jobs(const int C, const pf_base base, const int * __restrict__ sel, const float * __restrict__ wt, const float * __restrict__ sh,
        pf_job * __restrict__ jobs, int * __restrict__ tl, float * __restrict__ wl, int * __restrict__ njobs, int * __restrict__ inv) {
    __shared__ int cnt[NE], off[NE], fill[NE], w1[NW], w2[NW];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    cnt[e] = 0; fill[e] = 0;
    __syncthreads();
    for (int i = e; i < C*K8; i += NE) atomicAdd(&cnt[sel[i]], 1);
    __syncthreads();
    const int c = cnt[e], nq = (c + SHJ - 1)/SHJ;
    int a = c, b = nq;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int na = __shfl_up_sync(0xffffffffu, a, o), nb = __shfl_up_sync(0xffffffffu, b, o);
        if (lane >= o) { a += na; b += nb; }
    }
    if (lane == 31) { w1[warp] = a; w2[warp] = b; }
    __syncthreads();
    int oa = 0, ob = 0, ta = 0, tb = 0;
    for (int w = 0; w < NW; w++) {
        if (w < warp) { oa += w1[w]; ob += w2[w]; }
        ta += w1[w]; tb += w2[w];
    }
    const int of = oa + a - c, jb = NG*(ob + b - nq);
    off[e] = of;
    __syncthreads();
    for (int i = e; i < C*K8; i += NE) {
        const int ex = sel[i], s = off[ex] + atomicAdd(&fill[ex], 1);
        tl[s] = i/K8; wl[s] = wt[i]; inv[i] = s;
    }
    for (int i = e; i < C; i += NE) { tl[ta + i] = i; wl[ta + i] = sh[i]; }
    const char * eg = base.gate + (size_t) e*EXP_B, * eu = base.up + (size_t) e*EXP_B, * ed = base.down + (size_t) e*EXP_B;
    if (base.tab) {
        eg = (const char *) (uintptr_t) base.tab[3*e]; eu = (const char *) (uintptr_t) base.tab[3*e + 1]; ed = (const char *) (uintptr_t) base.tab[3*e + 2];
    }
    for (int q = 0; q < nq; q++) {
        for (int g = 0; g < NG; g++) {
            const char * gu = (g < 2 ? eg : eu) + (size_t) (g & 1)*GU_B, * dn = ed + (size_t) g*DN_B;
            pf_job j = { (const uint4 *) gu, (const __half *) (gu + GU_Q), (const uint4 *) dn, (const __half *) (dn + DN_Q),
                of + q*SHJ, min(SHJ, c - q*SHJ), NG*of + g*c + q*SHJ, g == 0 ? NG : 0 };
            jobs[jb + q*NG + g] = j;
        }
    }
    const int sq = (C + SHJ - 1)/SHJ;
    for (int i = e; i < sq*NG; i += NE) {
        const int q = i/NG, g = i%NG;
        const char * gu = base.sgu + (size_t) g*SGU_B, * dn = base.sdn + (size_t) g*SDN_B;
        pf_job j = { (const uint4 *) ((uintptr_t) gu | 1), (const __half *) (gu + SGU_Q), (const uint4 *) dn, (const __half *) (dn + SDN_Q),
            ta + q*SHJ, min(SHJ, C - q*SHJ), NG*ta + g*C + q*SHJ, g == 0 ? NG : 0 };
        jobs[NG*tb + i] = j;
    }
    if (e == 0) *njobs = NG*(tb + sq);
}

// a row a block: F32 -> INT8 in the order of the tiles, a scale per 64 columns ({s, -MAGIC s})
__global__ void __launch_bounds__(H/16) k_kfp_x_to_q(const float * __restrict__ x, int8_t * __restrict__ xq, float2 * __restrict__ xqs) {
    const int r = blockIdx.x, i = threadIdx.x, c = i >> 2, t = i & 3;
    const float * s = x + (size_t) r*H + 64*c;
    float2 u[4], v[4];
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        u[j] = *(const float2 *) (s + 16*j + 2*t); v[j] = *(const float2 *) (s + 16*j + 2*t + 8);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(u[j].x), fabsf(u[j].y)), fmaxf(fabsf(v[j].x), fabsf(v[j].y))));
    }
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const float sc = q_scale(m), inv = m > 0.0f ? 1.0f/sc : 0.0f;
    *(uint4 *) (xq + (size_t) r*H + 16*i) = make_uint4(pack4(u[0].x, v[0].x, u[0].y, v[0].y, inv), pack4(u[1].x, v[1].x, u[1].y, v[1].y, inv),
        pack4(u[2].x, v[2].x, u[2].y, v[2].y, inv), pack4(u[3].x, v[3].x, u[3].y, v[3].y, inv));
    if (t == 0) xqs[(size_t) r*XQS + c] = make_float2(sc, -MAGIC*sc);
}

constexpr int TT = 64, KS = 128, NST = 4;
// gate and up of a job, the whole group in the block: warp w the tiles 2w and 2w + 1 (8 gate and 8 up rows each)
template <int NTT, bool S8>
__device__ __forceinline__ void gu_job(const pf_job & pj, const int * __restrict__ tl, const float * __restrict__ wl, const int8_t * __restrict__ xq,
        const float2 * __restrict__ xqs, __half * __restrict__ act, int8_t (*xs)[TT][KS], float2 (*ss)[TT][2]) {
    constexpr int NKS = H/KS, WT = 2, NQ = S8 ? 4 : 2;
    const int m = pj.n, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3, st_r = tid >> 2, st_h = tid & 3;
    const int8_t * xrow = xq + (size_t) tl[pj.off + (st_r < m ? st_r : m - 1)]*H;
    const float2 * srow = xqs + (size_t) tl[pj.off + (tid < m ? tid : m - 1)]*XQS;
    const auto stage = [&](const int ks) {
        const int b = ks % NST;
        if (st_r < 8*NTT) {
#pragma unroll
            for (int q = 0; q < 2; q++) {
                const int p = 2*st_h + q;
                cp16(&xs[b][st_r][(p ^ ((st_r & 1) << 2))*16], xrow + ks*KS + p*16);
            }
        }
        if (tid < 8*NTT) cp16(&ss[b][tid][0], srow + 2*ks);
        cp_commit();
    };
    const uint4 * qp[WT];
    const __half * sp[WT];
    float acc[WT][NTT][4];
    uint4 wn[WT][NQ], wn2[WT][NQ];
    __half sn[WT][2], sn2[WT][2];
#pragma unroll
    for (int a = 0; a < WT; a++) {
        qp[a] = (const uint4 *) ((uintptr_t) pj.gq & ~(uintptr_t) 1) + (size_t) (2*warp + a)*(H/128)*NQ*32 + lane;
        sp[a] = pj.gs + (size_t) (2*warp + a)*(H/128)*16 + g;
#pragma unroll
        for (int j = 0; j < NTT; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < NST - 1; s++) stage(s);
#pragma unroll
    for (int a = 0; a < WT; a++) {
#pragma unroll
        for (int i = 0; i < NQ; i++) { wn[a][i] = __ldg(qp[a] + i*32); wn2[a][i] = __ldg(qp[a] + (NQ + i)*32); }
        sn[a][0] = sp[a][0]; sn[a][1] = sp[a][8]; sn2[a][0] = sp[a][16]; sn2[a][1] = sp[a][24];
    }
    for (int ks = 0; ks < NKS; ks++) {
        const int b = ks % NST;
        uint4 w[WT][NQ];
        float sw0[WT], sw8[WT];
#pragma unroll
        for (int a = 0; a < WT; a++) {
#pragma unroll
            for (int i = 0; i < NQ; i++) { w[a][i] = wn[a][i]; wn[a][i] = wn2[a][i]; }
            if constexpr (S8) { sw0[a] = bf(__half_as_ushort(sn[a][0])); sw8[a] = bf(__half_as_ushort(sn[a][1])); }
            else              { sw0[a] = __half2float(sn[a][0])*KF_LV;   sw8[a] = __half2float(sn[a][1])*KF_LV; }
            sn[a][0] = sn2[a][0]; sn[a][1] = sn2[a][1];
            if (ks + 2 < NKS) {
#pragma unroll
                for (int i = 0; i < NQ; i++) wn2[a][i] = __ldg(qp[a] + (NQ*(ks + 2) + i)*32);
                sn2[a][0] = sp[a][(ks + 2)*16]; sn2[a][1] = sp[a][(ks + 2)*16 + 8];
            }
        }
        cp_wait<NST - 2>();
        __syncthreads();
        if (ks + NST - 1 < NKS) stage(ks + NST - 1); else cp_commit();
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t A[WT][2][4], ci[WT][NTT][4];
#pragma unroll
            for (int a = 0; a < WT; a++) {
                if constexpr (S8) { deq_w8(w[a][2*c], A[a][0]); deq_w8(w[a][2*c + 1], A[a][1]); }
                else              { deq_kf(w[a][c].x, w[a][c].y, A[a][0]); deq_kf(w[a][c].z, w[a][c].w, A[a][1]); }
            }
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const int row = 8*j + g;
                const uint4 bq = *(const uint4 *) &xs[b][row][((c*4 + t4) ^ ((row & 1) << 2))*16];
#pragma unroll
                for (int a = 0; a < WT; a++) q_mma_init(ci[a][j], A[a][0], bq.x, bq.y);
#pragma unroll
                for (int a = 0; a < WT; a++) q_mma(ci[a][j], A[a][1], bq.z, bq.w);
            }
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const float2 x0 = ss[b][8*j + 2*t4][c], x1 = ss[b][8*j + 2*t4 + 1][c];
#pragma unroll
                for (int a = 0; a < WT; a++) {
                    acc[a][j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][0]), x0.x, x0.y), sw0[a], acc[a][j][0]);
                    acc[a][j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][1]), x1.x, x1.y), sw0[a], acc[a][j][1]);
                    acc[a][j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][2]), x0.x, x0.y), sw8[a], acc[a][j][2]);
                    acc[a][j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][3]), x1.x, x1.y), sw8[a], acc[a][j][3]);
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();   // the block's next job stages the same buffers
#pragma unroll
    for (int a = 0; a < WT; a++) {
        const int col = (2*warp + a)*8 + g;
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const int n0 = 8*j + 2*t4, n1 = n0 + 1;
            if (n0 < m) store_xh(act + (size_t) (pj.aoff + n0)*GRP, col, silu_(acc[a][j][0])*acc[a][j][2]*wl[pj.off + n0]);
            if (n1 < m) store_xh(act + (size_t) (pj.aoff + n1)*GRP, col, silu_(acc[a][j][1])*acc[a][j][3]*wl[pj.off + n1]);
        }
    }
}
__global__ void __launch_bounds__(256, 1) k_kfp_gate_up(const pf_job * __restrict__ jobs, const int * __restrict__ njobs, const int * __restrict__ tl, const float * __restrict__ wl,
        const int8_t * __restrict__ xq, const float2 * __restrict__ xqs, __half * __restrict__ act) {
    __shared__ __align__(16) int8_t xs[NST][TT][KS];
    __shared__ __align__(16) float2 ss[NST][TT][2];
    const int nj = *njobs;
    for (int jb = blockIdx.x; jb < nj; jb += gridDim.x) {   // the shared expert's, full ones, first
        const pf_job pj = jobs[nj - 1 - jb];
        const bool s8 = ((uintptr_t) pj.gq & 1) != 0;
#define KFP_CASE(n) if (s8) gu_job<n, true>(pj, tl, wl, xq, xqs, act, xs, ss); else gu_job<n, false>(pj, tl, wl, xq, xqs, act, xs, ss); break;
        switch ((pj.n + 7) >> 3) {
            case 1: KFP_CASE(1) case 2: KFP_CASE(2) case 3: KFP_CASE(3) case 4: KFP_CASE(4) case 5: KFP_CASE(5) case 6: KFP_CASE(6) case 7: KFP_CASE(7) default: KFP_CASE(8)
        }
#undef KFP_CASE
    }
}

// the activations of a job in place, FP16 -> INT8 and a scale: 8 threads a row
__global__ void __launch_bounds__(256) k_kfp_act_to_q(__half * __restrict__ act, const int rows) {
    const int idx = blockIdx.x*256 + threadIdx.x, r = idx >> 3, i = idx & 7;
    if (r >= rows) return;
    unsigned char * row = (unsigned char *) (act + (size_t) r*GRP);
    const uint4 p0 = ((const uint4 *) row)[2*i], p1 = ((const uint4 *) row)[2*i + 1];
    const uint32_t w[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
    float2 v[8];
    float m = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; e++) { v[e] = __half22float2(*(const __half2 *) &w[e]); m = fmaxf(m, fmaxf(fabsf(v[e].x), fabsf(v[e].y))); }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float sc = q_scale(m), inv = m > 0.0f ? 1.0f/sc : 0.0f;
    uint32_t o4[4];
#pragma unroll
    for (int j = 0; j < 4; j++) o4[j] = pack4(v[2*j].x, v[2*j + 1].x, v[2*j].y, v[2*j + 1].y, inv);
    __syncwarp();
    *(uint4 *) (row + 16*i) = make_uint4(o4[0], o4[1], o4[2], o4[3]);
    if (i == 0) *(float2 *) (row + GRP) = make_float2(sc*XH, -MAGIC*sc*XH);
}

// down of an expert's chunk of tokens over its 4 groups: warp w the tiles w, w + 8, ... of 16 rows
template <int NTT, bool S8>
__device__ __forceinline__ void dn_job(const __half * __restrict__ act, __half * __restrict__ slots, unsigned char * xs, float4 * xsc, const pf_job * pjs) {
    const int pn = pjs[0].n, poff = pjs[0].off, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    constexpr int R = 8*NTT, NQ = S8 ? 4 : 2, nst = H/16/8*NG;
    const unsigned char * actb = (const unsigned char *) act;
    for (int i = tid; i < NG*R*8; i += 256) {
        const int k = i/(R*8), r = (i >> 3) % R, p = i & 7;
        cp16(xs + (k*TT + r)*128 + (p ^ (r & 7))*16, actb + (size_t) (pjs[k].aoff + (r < pn ? r : 0))*GRP*2 + p*16);
    }
    for (int i = tid; i < NG*R; i += 256) {
        const int k = i/R, r = i % R;
        cp16(xsc + k*TT + r, actb + (size_t) (pjs[k].aoff + (r < pn ? r : 0))*GRP*2 + GRP);
    }
    cp_commit();
    uint4 wn[NQ];
    float sn0, sn8;
    const auto ldw = [&](const int it) {
        const int tile = warp + 8*(it/NG), k = it % NG;
        const uint4 * q = pjs[k].dq + (size_t) tile*NQ*32 + lane;
#pragma unroll
        for (int i = 0; i < NQ; i++) wn[i] = __ldg(q + i*32);
        const __half * s = pjs[k].ds + tile*16 + g;
        if constexpr (S8) { sn0 = bf(__half_as_ushort(s[0])); sn8 = bf(__half_as_ushort(s[8])); }
        else              { sn0 = __half2float(s[0])*KF_LV;   sn8 = __half2float(s[8])*KF_LV; }
    };
    ldw(0);
    cp_wait<0>();
    __syncthreads();
    float acc[NTT][4];
    for (int it = 0; it < nst; it++) {
        const int k = it % NG;
        uint4 w[NQ];
#pragma unroll
        for (int i = 0; i < NQ; i++) w[i] = wn[i];
        const float s0 = sn0, s8 = sn8;
        if (it + 1 < nst) ldw(it + 1);
        if (k == 0) {
#pragma unroll
            for (int j = 0; j < NTT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        }
        const unsigned char * xk = xs + k*TT*128;
        uint32_t ci[NTT][4];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t A[2][4];
            if constexpr (S8) { deq_w8(w[2*c], A[0]); deq_w8(w[2*c + 1], A[1]); }
            else              { deq_kf(w[c].x, w[c].y, A[0]); deq_kf(w[c].z, w[c].w, A[1]); }
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const uint4 bq = *(const uint4 *) (xk + (8*j + g)*128 + ((4*c + t4) ^ g)*16);
                if (c == 0) q_mma_init(ci[j], A[0], bq.x, bq.y); else q_mma(ci[j], A[0], bq.x, bq.y);
                q_mma(ci[j], A[1], bq.z, bq.w);
            }
        }
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const float4 x0 = xsc[k*TT + 8*j + 2*t4], x1 = xsc[k*TT + 8*j + 2*t4 + 1];
            acc[j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][0]), x0.x, x0.y), s0, acc[j][0]);
            acc[j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][1]), x1.x, x1.y), s0, acc[j][1]);
            acc[j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][2]), x0.x, x0.y), s8, acc[j][2]);
            acc[j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[j][3]), x1.x, x1.y), s8, acc[j][3]);
        }
        if (k == NG - 1) {   // two lanes' values a store
            const int row0 = (warp + 8*(it/NG))*16;
            const bool ev = (g & 1) == 0;
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const __half h0 = __float2half_rn(acc[j][0]*(1.0f/XH)), h1 = __float2half_rn(acc[j][1]*(1.0f/XH));
                const __half h2 = __float2half_rn(acc[j][2]*(1.0f/XH)), h3 = __float2half_rn(acc[j][3]*(1.0f/XH));
                const unsigned u0 = __half_as_ushort(ev ? h1 : h0), u1 = __half_as_ushort(ev ? h3 : h2);
                const unsigned r = __shfl_xor_sync(0xffffffffu, u0 | (u1 << 16), 4);
                const __half q0 = __ushort_as_half((unsigned short) (r & 0xffffu)), q1 = __ushort_as_half((unsigned short) (r >> 16));
                const int n = 8*j + 2*t4 + (ev ? 0 : 1);
                if (n < pn) {
                    __half * o = slots + (size_t) (poff + n)*H + row0 + (g & ~1);
                    *(__half2 *) o       = ev ? __halves2half2(h0, q0) : __halves2half2(q0, h1);
                    *(__half2 *) (o + 8) = ev ? __halves2half2(h2, q1) : __halves2half2(q1, h3);
                }
            }
        }
    }
}
__global__ void __launch_bounds__(256, 2) k_kfp_down(const pf_job * __restrict__ jobs, const int * __restrict__ njobs, const __half * __restrict__ act, __half * __restrict__ slots) {
    __shared__ __align__(16) unsigned char xs[NG*TT*128];
    __shared__ __align__(16) float4 xsc[NG*TT];
    __shared__ pf_job pjs[NG];
    const int job = blockIdx.x*NG;
    if (job >= *njobs) return;
    if (threadIdx.x < NG) pjs[threadIdx.x] = jobs[job + threadIdx.x];
    __syncthreads();
    const bool s8 = ((uintptr_t) pjs[0].gq & 1) != 0;
#define KFP_CASE(n) if (s8) dn_job<n, true>(act, slots, xs, xsc, pjs); else dn_job<n, false>(act, slots, xs, xsc, pjs); break;
    switch ((pjs[0].n + 7) >> 3) {
        case 1: KFP_CASE(1) case 2: KFP_CASE(2) case 3: KFP_CASE(3) case 4: KFP_CASE(4) case 5: KFP_CASE(5) case 6: KFP_CASE(6) case 7: KFP_CASE(7) default: KFP_CASE(8)
    }
#undef KFP_CASE
}

// a row a block: the shared expert's slot, then the routed ones in the router's order
__global__ void __launch_bounds__(H/8) k_kfp_sum(const __half * __restrict__ slots, const int * __restrict__ inv, const int shoff, float * __restrict__ out) {
    const int t = blockIdx.x, i = threadIdx.x;
    __shared__ int sl[K8 + 1];
    if (i < K8) sl[i] = inv[t*K8 + i];
    if (i == K8) sl[K8] = shoff + t;
    __syncthreads();
    float a[8] = {};
#pragma unroll
    for (int k = 0; k <= K8; k++) {
        const uint4 v = ((const uint4 *) (slots + (size_t) sl[k == 0 ? K8 : k - 1]*H))[i];
        const __half2 * h = (const __half2 *) &v;
#pragma unroll
        for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2*q] += f.x; a[2*q + 1] += f.y; }
    }
    float4 * o = (float4 *) (out + (size_t) t*H) + 2*i;
    o[0] = make_float4(a[0]*XH, a[1]*XH, a[2]*XH, a[3]*XH);
    o[1] = make_float4(a[4]*XH, a[5]*XH, a[6]*XH, a[7]*XH);
}

struct kfp_sizes {
    size_t xq, xqs, act, slots, lg, sg, sel, wt, sh, tl, wl, inv, jobs, tab, total;
    int maxj;
    explicit kfp_sizes(const size_t C) {
        const auto p = [](size_t n) { return GGML_PAD(n, 256); };
        maxj = NG*(int) (C*K8/SHJ + NE + C/SHJ + 1);
        xq = p(C*H); xqs = p(C*XQS*8); act = p(C*(K8 + 1)*NG*GRP*2); slots = p(C*(K8 + 1)*H*2); lg = p(C*NE*4); sg = p(C*4);
        sel = p(C*K8*4); wt = p(C*K8*4); sh = p(C*4); tl = p(C*(K8 + 1)*4); wl = p(C*(K8 + 1)*4); inv = p(C*K8*4); jobs = p(maxj*sizeof(pf_job)); tab = p(NE*3*8);
        total = xq + xqs + act + slots + lg + sg + sel + wt + sh + tl + wl + inv + jobs + tab + 512;
    }
};

} // namespace

void ggml_cuda_moe_kf_prompt(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a, const char * shared) {
    static const int rows = getenv("GGML_CUDA_KF_PROMPT_ROWS") ? std::max(64, atoi(getenv("GGML_CUDA_KF_PROMPT_ROWS"))) : 4096;   // tokens a pass over the block
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    int CM = std::min(a.T, rows);
    // the summed down (ggml_mul_mat_id_sum) leaves an eighth of the products' memory: smaller passes rather than the pool's
    while (a.staged && a.scratch && CM > 512 && kfp_sizes(CM).total + 256 > a.scratch_size) {
        CM = std::max(512, CM - 256);
    }
    const kfp_sizes z(CM);
    ggml_cuda_pool_alloc<char> own(ctx.pool());
    char * mem = a.scratch && a.scratch_size >= z.total + 256 ? (char *) GGML_PAD((uintptr_t) a.scratch, 256) : own.alloc(z.total);
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_INFO("%s: a prompt's experts on their KF4 tiles, %d tokens a pass, %zu MiB of scratch%s\n", __func__, CM, z.total >> 20, own.ptr ? " from the pool" : "");
    }
    char * p = mem;
    const auto take = [&](size_t n) { char * r = p; p += n; return r; };
    int8_t * xq = (int8_t *) take(z.xq); float2 * xqs = (float2 *) take(z.xqs); __half * act = (__half *) take(z.act), * slots = (__half *) take(z.slots);
    float * lg = (float *) take(z.lg), * sg = (float *) take(z.sg); int * sel = (int *) take(z.sel); float * wt = (float *) take(z.wt), * sh = (float *) take(z.sh);
    int * tl = (int *) take(z.tl); float * wl = (float *) take(z.wl); int * inv = (int *) take(z.inv); pf_job * jobs = (pf_job *) take(z.jobs); uint64_t * tab = (uint64_t *) take(z.tab); int * nj = (int *) p;
    cudaStream_t st = ctx.stream();
    const pf_base base = { (const char *) a.gate, (const char *) a.up, (const char *) a.down, shared, shared + NG*SGU_B, a.staged ? tab : nullptr };
    if (a.staged) {
        uint64_t at[NE*3];
        const bool ok = ggml_cuda_moe_kf_stage(ctx, a.gate, a.up, a.down, EXP_B, NE, a.T, at);
        GGML_ASSERT(ok && "KF4 tiles above the expert cache: an expert without an address");
        CUDA_CHECK(cudaMemcpyAsync(tab, at, sizeof(at), cudaMemcpyHostToDevice, st));   // under 64 KiB: read before it returns
    }
    for (int t0 = 0; t0 < a.T; t0 += CM) {
        const int C = std::min(CM, a.T - t0), maxj = kfp_sizes(C).maxj;
        const float * x = a.x + (size_t) t0*H;
        const bool ok = ggml_cuda_router_thin_launch(cc, x, H, a.router, NE, lg, NE, a.shared_router, false, sg, 1, C, H, st);
        GGML_ASSERT(ok);
        k_kfp_topk<<<C, NE, 0, st>>>(lg, sg, sel, wt, sh);
        k_kfp_jobs<<<1, NE, 0, st>>>(C, base, sel, wt, sh, jobs, tl, wl, nj, inv);
        k_kfp_x_to_q<<<C, H/16, 0, st>>>(x, xq, xqs);
        k_kfp_gate_up<<<maxj, 256, 0, st>>>(jobs, nj, tl, wl, xq, xqs, act);
        k_kfp_act_to_q<<<(C*(K8 + 1)*NG*8 + 255)/256, 256, 0, st>>>(act, C*(K8 + 1)*NG);
        k_kfp_down<<<maxj/NG, 256, 0, st>>>(jobs, nj, act, slots);
        k_kfp_sum<<<C, H/8, 0, st>>>(slots, inv, C*K8, a.out + (size_t) t0*H);
    }
    CUDA_CHECK(cudaGetLastError());
    if (a.staged) {
        ggml_cuda_moe_kf_staged(ctx);
    }
}

#endif // GGML_USE_HIP
