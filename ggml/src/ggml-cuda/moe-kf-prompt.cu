// The MoE block of a prompt with routed experts in KF4 tiles, as QEngine runs it (k_topk_rows, k_jobs_pf, k_xh_to_q, k_moe_gu_q, k_act_to_q,
// k_moe_dn_q2, k_moe_sum: kernels/router.cuh, moe_prefill.cuh, prefill_quant.cuh, moe_prefill_quant.cuh; MIT, Copyright (c) Krzysztof Jagus,
// licenses/LICENSE-qengine). A job: a group of 128 of an expert's intermediate rows and up to 64 of its tokens; INT8 activations against the kf levels
// in INT8, one pass over K for all the job's tokens; the products' outputs by (token, expert) slot, then summed in a fixed order.
// Experts in IQ4_K, IQ5_K, IQ6_K: the same passes over the GGUF's own rows (kq_*): INT8 products of 16 columns, whose 6 or 8-bit scale multiplies the
// integer sum, exact up to the sum of 64 columns.
// Here: our router product (router-thin.cu), our tensors' places, F32 activations quantized directly, the scratch inside the down's unwritten output.
#include "moe-kf.cuh"
#include "moe-kf-xh.cuh"
#include "moe-cache.cuh"
#include "router-thin.cuh"
#include "gdn-block.cuh"

#ifndef GGML_USE_HIP

namespace {

constexpr int H = 2048, KF = 512, NE = 256, NW = NE/32, K8 = 8, GRP = 128, NG = KF/GRP, SHJ = 64;
constexpr size_t GU_Q = (size_t) 2*GRP*H/2, GU_S = (size_t) 2*GRP*(H/128)*2, GU_B = GU_Q + GU_S, DN_Q = (size_t) H*GRP/2, DN_S = (size_t) H*2, DN_B = DN_Q + DN_S;
constexpr size_t SGU_Q = 2*GU_Q, SGU_B = SGU_Q + GU_S, SDN_Q = 2*DN_Q, SDN_B = SDN_Q + DN_S, EXP_B = 2*GU_B;
constexpr float XH = 16.0f, XH_CLAMP = 2047.0f, MAGIC = 12582912.0f, KF_LV = 8.0f/127.0f;
constexpr int XQS = H/64;   // scales a row

// gq's bit 0: the shared expert; ng: its group, and the rows from a group's activations to the next's << 2. IQ rows: gq, gs the group's gate and up rows, dq the expert's down
struct pf_job { const uint4 * gq; const __half * gs; const uint4 * dq; const __half * ds; int off, n, aoff, ng; };
struct pf_base { const char * gate, * up, * down, * sgu, * sdn; const uint64_t * tab; size_t gu_step, dn_step, iq_gu; };   // iq_gu: bytes of a group's rows, 0: KF4's tiles
   // tab: each expert's gate, up, down addresses (the expert cache)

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
__device__ __forceinline__ void store_at(__half * row, int p, float v) { row[p] = __float2half_rn(fminf(fmaxf(v, -XH_CLAMP), XH_CLAMP)*(1.0f/XH)); }
// column k's place among the activations, and back. O 0: KF4's tiles; 4, 5: the shared expert's record beside IQ4_K, IQ5_K or IQ6_K rows (moe-kf.cu, kf_pos); 8: the rows' products, 4 columns in a row of a group of 16 a word
template <int O> __device__ __forceinline__ int kfp_pos(const int k) {
    if constexpr (O == 0) { return xh_pos(k); }
    if constexpr (O == 8) { return (k & ~63) | ((k & 12) << 2) | ((k >> 2) & 12) | ((k >> 1) & 1) | ((k & 1) << 1); }
    const int c = k & 255, w = (c >> 2) & 3, n = c & 3, u = O == 4 ? c >> 5 : 2*(c >> 6) + ((c >> 4) & 1), h = O == 4 ? (c >> 4) & 1 : (c >> 5) & 1;
    const int i = 8*(u >> 2) + 2*w + h;
    return (k & ~255) + 64*(i >> 2) + 16*(u & 3) + 4*(i & 3) + (n >> 1) + 2*(n & 1);
}
template <int O> __device__ __forceinline__ int kfp_col(const int p) {
    const int b = p & ~255, i = 4*((p >> 6) & 3) + ((p >> 2) & 3), t = (p >> 4) & 3, q = p & 3, n = 2*(q & 1) + (q >> 1);
    if constexpr (O == 0) { return (p & ~63) + 16*(i & 3) + 8*(q >> 1) + 2*t + (q & 1); }
    if constexpr (O == 8) { return (p & ~63) + 16*(i & 3) + 4*t + n; }
    const int w = (i >> 1) & 3, h = i & 1, u = t + 4*(i >> 3);
    if constexpr (O == 4) { return b + 32*u + 16*h + 4*w + n; }
    return b + 64*(u >> 1) + 32*h + 16*(u & 1) + 4*w + n;
}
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
    const char * eg = base.gate + e*base.gu_step, * eu = base.up + e*base.gu_step, * ed = base.down + e*base.dn_step;
    if (base.tab) {
        eg = (const char *) (uintptr_t) base.tab[3*e]; eu = (const char *) (uintptr_t) base.tab[3*e + 1]; ed = (const char *) (uintptr_t) base.tab[3*e + 2];
    }
    for (int q = 0; q < nq; q++) {
        for (int g = 0; g < NG; g++) {
            const char * gu = (g < 2 ? eg : eu) + (size_t) (g & 1)*GU_B, * dn = ed + (size_t) g*DN_B;
            pf_job j = { (const uint4 *) gu, (const __half *) (gu + GU_Q), (const uint4 *) dn, (const __half *) (dn + DN_Q),
                of + q*SHJ, min(SHJ, c - q*SHJ), NG*of + g*c + q*SHJ, 0 };
            if (base.iq_gu) { j.gq = (const uint4 *) (eg + g*base.iq_gu); j.gs = (const __half *) (eu + g*base.iq_gu); j.dq = (const uint4 *) ed; }
            jobs[jb + q*NG + g] = j;
        }
    }
    const int sq = (C + SHJ - 1)/SHJ;
    for (int i = e; i < sq*NG; i += NE) {
        const int q = i/NG, g = i%NG;
        const char * gu = base.sgu + (size_t) g*SGU_B, * dn = base.sdn + (size_t) g*SDN_B;
        pf_job j = { (const uint4 *) ((uintptr_t) gu | 1), (const __half *) (gu + SGU_Q), (const uint4 *) dn, (const __half *) (dn + SDN_Q),
            ta + q*SHJ, min(SHJ, C - q*SHJ), NG*ta + g*C + q*SHJ, g | (C << 2) };
        jobs[NG*tb + i] = j;
    }
    if (e == 0) *njobs = NG*(tb + sq);
}

// a row a block: F32 -> INT8 in the order of the products (kfp_col), a scale per 64 columns ({s, -MAGIC s})
template <int O>
__global__ void __launch_bounds__(H/16) k_kfp_x_to_q(const float * __restrict__ x, int8_t * __restrict__ xq, float2 * __restrict__ xqs) {
    const int r = blockIdx.x, i = threadIdx.x, c = i >> 2, t = i & 3;
    const float * s = x + (size_t) r*H;
    float2 u[4], v[4];
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int p = 64*c + 16*t + 4*j;
        if constexpr (O == 0) { u[j] = *(const float2 *) (s + 64*c + 16*j + 2*t); v[j] = *(const float2 *) (s + 64*c + 16*j + 2*t + 8); }
        else { u[j] = make_float2(s[kfp_col<O>(p)], s[kfp_col<O>(p + 1)]); v[j] = make_float2(s[kfp_col<O>(p + 2)], s[kfp_col<O>(p + 3)]); }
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
// gate and up of a job, the whole group in the block: a warp a tile (8 gate and 8 up rows)
template <int NTT, bool S8, int O>   // O: the order the down reads
__device__ __forceinline__ void gu_job(const pf_job & pj, const int * __restrict__ tl, const float * __restrict__ wl, const int8_t * __restrict__ xq,
        const float2 * __restrict__ xqs, __half * __restrict__ act, int8_t (*xs)[TT][KS], float2 (*ss)[TT][2]) {
    constexpr int NKS = H/KS, WT = 1, NQ = S8 ? 4 : 2;
    const int m = pj.n, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3, st_r = tid >> 3, st_h = tid & 7;
    const int8_t * xrow = xq + (size_t) tl[pj.off + (st_r < m ? st_r : m - 1)]*H;
    const float2 * srow = xqs + (size_t) tl[pj.off + (tid < m ? tid : m - 1)]*XQS;
    const auto stage = [&](const int ks) {
        const int b = ks % NST;
        if (st_r < 8*NTT) cp16(&xs[b][st_r][(st_h ^ ((st_r & 1) << 2))*16], xrow + ks*KS + st_h*16);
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
        qp[a] = (const uint4 *) ((uintptr_t) pj.gq & ~(uintptr_t) 1) + (size_t) (warp + a)*(H/128)*NQ*32 + lane;
        sp[a] = pj.gs + (size_t) (warp + a)*(H/128)*16 + g;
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
        int col = (warp + a)*8 + g;
        __half * out = act + (size_t) pj.aoff*GRP;
        if constexpr (O == 0) { col = xh_pos(col); }
        else { const int at = kfp_pos<O>((pj.ng & 3)*GRP + col); out += (ptrdiff_t) ((at >> 7) - (pj.ng & 3))*(pj.ng >> 2)*GRP; col = at & (GRP - 1); }   // 256 columns to an order: two groups
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const int n0 = 8*j + 2*t4, n1 = n0 + 1;
            if (n0 < m) store_at(out + (size_t) n0*GRP, col, silu_(acc[a][j][0])*acc[a][j][2]*wl[pj.off + n0]);
            if (n1 < m) store_at(out + (size_t) n1*GRP, col, silu_(acc[a][j][1])*acc[a][j][3]*wl[pj.off + n1]);
        }
    }
}

// ---- the rows of IQ4_K, IQ5_K, IQ6_K (block_iq4_k ...: 256 columns). A word of codes holds 4 columns in a row of two groups of 16 (low and high nibbles): a lane's
// part of two products. Its scale: d (FP16, 256 columns) x a 6 or 8-bit integer (16 columns)
template <int B> constexpr size_t KQ_ROW = (size_t) (B == 4 ? 144 : B == 5 ? 176 : 212);
struct kq_row { uint32_t q[4], h[2], x, a, b; float d; };   // half a block; x: the shifted grid's bits, the scales' high bits << 16; a, b: the scales
__device__ __forceinline__ uint32_t s8m(const uint32_t a) { return a ^ 0x80808080u; }
template <int B> __device__ __forceinline__ void kq_load(const char * p, const int hb, const int t4, kq_row & r) {
    const auto ld = [&](const int o) { return __ldg((const uint32_t *) (p + o)); };
    uint32_t w0;
    if constexpr (B == 6) {
        w0 = ld(0); r.a = ld(4 + 8*hb); r.b = ld(8 + 8*hb); r.x = (w0 >> (16 + 8*hb)) & 255u;
    } else {
        const uint4 hd = __ldg((const uint4 *) p);
        w0 = hd.x; r.a = hb ? hd.w : hd.z; r.b = 0; r.x = ((w0 >> (16 + 8*hb)) & 255u) | ((hd.y >> (16*hb)) << 16);
    }
    r.d = __half2float(__ushort_as_half((unsigned short) (w0 & 0xffffu)))*(B == 6 ? 1.0f : 0.25f);
#pragma unroll
    for (int u = 0; u < 4; u++) r.q[u] = ld((B == 6 ? 20 : 16) + 64*hb + 16*u + 4*t4);
    if constexpr (B == 5) { r.h[0] = ld(144 + 4*t4); r.h[1] = ld(160 + 4*t4); }
    if constexpr (B == 6) { r.h[0] = ld(148 + 32*hb + 4*t4); r.h[1] = ld(164 + 32*hb + 4*t4); }
}
__device__ __forceinline__ uint32_t kq_lut(const uint32_t s, const uint32_t m, const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    return (prm(t0, t1, s) & ~m) | (prm(t2, t3, s) & m);
}
// group i (of 8) of the half: its four values of this lane, its scale
template <int B> __device__ __forceinline__ void kq_get(const kq_row & r, const int hb, const int i, uint32_t & v, int & ls) {
    const int u = B == 4 ? i >> 1 : 2*(i >> 2) + (i & 1), h = B == 4 ? i & 1 : (i >> 1) & 1;
    uint32_t c = (r.q[u] >> (4*h)) & 0x0f0f0f0fu;
    c = (c | (c >> 4)) & 0x00ff00ffu; c |= c >> 8;
    const uint32_t s = c & 0x7777u, t = c & 0x8888u, m = prm(0u, 0x80808080u, t | (t >> 1)), e = (r.x >> i) & 1u;
    if constexpr (B == 4) {
        v = s8m(kq_lut(s, m, 0x3f2d1801u, 0x766a5d4fu, 0xa6998d81u, 0xf1d9c5b5u) + e*0x04040404u);
    } else if constexpr (B == 5) {
        const uint32_t f = ((r.h[u & 1] >> (4*hb + 2*(u >> 1) + h)) & 0x01010101u)*255u;
        v = s8m(((kq_lut(s, m, 0x24190e02u, 0x473f362du, 0x625c554eu, 0x7a746e68u) & ~f) | (kq_lut(s, m, 0x918b857fu, 0xaba49d97u, 0xcdc4bbb3u, 0xf9ede1d7u) & f)) + e*0x02020202u);
    } else {
        const uint32_t w = r.h[u & 1] >> (2*h + 4*(u >> 1)), f0 = (w & 0x01010101u)*255u, f1 = ((w >> 1) & 0x01010101u)*255u;
        const uint32_t lo = (kq_lut(s, m, 0x130d0701u, 0x28231e18u, 0x3a36312cu, 0x4a46423eu) & ~f0) | (kq_lut(s, m, 0x5854514du, 0x64615e5bu, 0x706d6a67u, 0x7b787573u) & f0), hi = (kq_lut(s, m, 0x8683807eu, 0x918e8c89u, 0x9e9b9794u, 0xaca8a4a1u) & ~f0) | (kq_lut(s, m, 0xbbb7b3afu, 0xcdc8c4bfu, 0xe2dcd7d2u, 0xf9f3ede7u) & f0);
        v = s8m(((lo & ~f1) | (hi & f1)) + e*0x01010101u);
    }
    if constexpr (B == 6) { ls = (int) (int8_t) ((i < 4 ? r.a : r.b) >> (8*(i & 3))); }
    else                  { ls = (int) (((r.a >> (4*i)) & 15u) | (((r.x >> (16 + 2*i)) & 3u) << 4)) - 32; }
}
__device__ __forceinline__ void kq_mma(int c[4], const uint32_t a0, const uint32_t a1, const uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(b), "r"(0));
#else
    c[0] = c[1] = c[2] = c[3] = 0;
#endif
}
// the four values of each of a word's two groups (low nibbles: v[0]); PRMT reads its selector's low 16 bits only
template <int B> __device__ __forceinline__ void kq_word(const kq_row & r, const int hb, const int u, uint32_t v[2]) {
    uint32_t w[2];
#pragma unroll
    for (int o = 0; o < 2; o++) {   // columns 0, 1 then 2, 3: a byte per nibble
        // PRMT gives 0 for a selector with bit 3 set (every table byte < 128): the half of the table the code is not in drops out, no mask
        const uint32_t s = r.q[u] >> (16*o), t = s ^ 0x8888u;
        if constexpr (B == 4) {        // V + 128
            w[o] = 0x80808080u + prm(0x26190d01u, 0x71594535u, t) - prm(0x4153687fu, 0x0a162331u, s);
        } else if constexpr (B == 5) { // f: 0xff where the 5th bit is set, else 0x80
            const uint32_t h = ((r.h[u & 1] >> (16*o + 4*hb + 2*(u >> 1))) & 0x0303u)*72u, f = prm(0x80808080u, 0x80808080u, h);
            w[o] = 0x7f7f7f7fu + ((prm(0x120c0600u, 0x2c251e18u, s) | prm(0x4e453c34u, 0x7a6e6258u, t)) & f) - ((prm(0x5b66717du, 0x38404952u, s) | prm(0x1d232a31u, 0x050b1117u, t)) & ~f);
        } else { w[o] = 0; }
    }
    v[0] = prm(w[0], w[1], 0x6420u); v[1] = prm(w[0], w[1], 0x7531u);
}
// 64 columns (groups 4c to 4c + 3) of rows r0 (lane's row g) and r1 (g + 8) decoded, then their products
// four scales, a byte each: 4 x (lo + 16 hi - 32)
__device__ __forceinline__ uint32_t kq_sc(uint32_t a, uint32_t h) {
    a &= 0xffffu; h &= 0xffu;
    a = (a | (a << 8)) & 0x00ff00ffu; a = (a | (a << 4)) & 0x0f0f0f0fu;
    h = (h | (h << 12)) & 0x000f000fu; h = (h | (h << 6)) & 0x03030303u;
    return ((a << 2) | (h << 6)) ^ 0x80808080u;
}
template <int B> struct kq_half { uint32_t a0[4], a1[4]; int s0[4], s1[4]; };
template <int B> __device__ __forceinline__ void kq_dec(const kq_row & r0, const kq_row & r1, const int hb, const int c, kq_half<B> & k) {
    if constexpr (B == 6) {
#pragma unroll
        for (int i = 0; i < 4; i++) { kq_get<B>(r0, hb, 4*c + i, k.a0[i], k.s0[i]); kq_get<B>(r1, hb, 4*c + i, k.a1[i], k.s1[i]); }
    } else {
        const uint32_t e0 = kq_sc(r0.a >> (16*c), r0.x >> (16 + 8*c)), e1 = kq_sc(r1.a >> (16*c), r1.x >> (16 + 8*c));
#pragma unroll
        for (int y = 0; y < 2; y++) {
            uint32_t v0[2], v1[2];
            kq_word<B>(r0, hb, 2*c + y, v0); kq_word<B>(r1, hb, 2*c + y, v1);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int i = B == 4 ? 2*y + h : 2*h + y, b = 4*c + i;
                constexpr uint32_t E = B == 4 ? 0x04040404u : 0x02020202u;
                k.a0[i] = s8m(v0[h] + ((r0.x >> b) & 1u)*E); k.a1[i] = s8m(v1[h] + ((r1.x >> b) & 1u)*E);
                k.s0[i] = (int) (int8_t) (e0 >> (8*i)); k.s1[i] = (int) (int8_t) (e1 >> (8*i));   // 4 x the scale
            }
        }
    }
}
template <int B> __device__ __forceinline__ void kq_prod(const kq_half<B> & k, const uint4 & x, int o[4]) {
    const uint32_t w[4] = { x.x, x.y, x.z, x.w };
    o[0] = o[1] = o[2] = o[3] = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int d[4];
        kq_mma(d, k.a0[i], k.a1[i], w[i]);
        o[0] += d[0]*k.s0[i]; o[1] += d[1]*k.s0[i]; o[2] += d[2]*k.s1[i]; o[3] += d[3]*k.s1[i];
    }
}
// gu_job from the rows: a tile 8 rows of gate and the 8 of up, a warp a tile
template <int NTT, int B>
__device__ __forceinline__ void gu_rows(const pf_job & pj, const int * __restrict__ tl, const float * __restrict__ wl, const int8_t * __restrict__ xq,
        const float2 * __restrict__ xqs, __half * __restrict__ act, int8_t (*xs)[TT][KS], float2 (*ss)[TT][2]) {
    constexpr int NKS = H/KS, WT = 1; constexpr size_t RB = (size_t) H/256*KQ_ROW<B>;
    const int m = pj.n, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3, st_r = tid >> 3, st_h = tid & 7;
    const int8_t * xrow = xq + (size_t) tl[pj.off + (st_r < m ? st_r : m - 1)]*H;
    const float2 * srow = xqs + (size_t) tl[pj.off + (tid < m ? tid : m - 1)]*XQS;
    const auto stage = [&](const int ks) {
        const int b = ks % NST;
        if (st_r < 8*NTT) cp16(&xs[b][st_r][(st_h ^ ((st_r & 1) << 2))*16], xrow + ks*KS + st_h*16);
        if (tid < 8*NTT) cp16(&ss[b][tid][0], srow + 2*ks);
        cp_commit();
    };
    float acc[WT][NTT][4];
    kq_row nx[WT][2];
    const auto load = [&](const int ks) {
#pragma unroll
        for (int a = 0; a < WT; a++) {
            const size_t o = (size_t) ((warp + a)*8 + g)*RB + (size_t) (ks >> 1)*KQ_ROW<B>;
            kq_load<B>((const char *) pj.gq + o, ks & 1, t4, nx[a][0]); kq_load<B>((const char *) pj.gs + o, ks & 1, t4, nx[a][1]);
        }
    };
#pragma unroll
    for (int a = 0; a < WT; a++)
#pragma unroll
        for (int j = 0; j < NTT; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.0f;
#pragma unroll
    for (int s = 0; s < NST - 1; s++) stage(s);
    load(0);
    for (int ks = 0; ks < NKS; ks++) {
        const int b = ks % NST, hb = ks & 1;
        kq_row w[WT][2];
#pragma unroll
        for (int a = 0; a < WT; a++) { w[a][0] = nx[a][0]; w[a][1] = nx[a][1]; }
        if (ks + 1 < NKS) load(ks + 1);
        cp_wait<NST - 2>();
        __syncthreads();
        if (ks + NST - 1 < NKS) stage(ks + NST - 1); else cp_commit();
#pragma unroll
        for (int c = 0; c < 2; c++) {
            kq_half<B> k[WT];
#pragma unroll
            for (int a = 0; a < WT; a++) kq_dec<B>(w[a][0], w[a][1], hb, c, k[a]);
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const int row = 8*j + g;
                const uint4 bq = *(const uint4 *) &xs[b][row][((c*4 + t4) ^ ((row & 1) << 2))*16];
                const float x0 = ss[b][8*j + 2*t4][c].x, x1 = ss[b][8*j + 2*t4 + 1][c].x;
#pragma unroll
                for (int a = 0; a < WT; a++) {
                    int o[4];
                    kq_prod<B>(k[a], bq, o);
                    acc[a][j][0] = __fmaf_rn((float) o[0]*x0, w[a][0].d, acc[a][j][0]);
                    acc[a][j][1] = __fmaf_rn((float) o[1]*x1, w[a][0].d, acc[a][j][1]);
                    acc[a][j][2] = __fmaf_rn((float) o[2]*x0, w[a][1].d, acc[a][j][2]);
                    acc[a][j][3] = __fmaf_rn((float) o[3]*x1, w[a][1].d, acc[a][j][3]);
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int a = 0; a < WT; a++) {
        const int col = kfp_pos<8>((warp + a)*8 + g);
#pragma unroll
        for (int j = 0; j < NTT; j++) {
            const int n0 = 8*j + 2*t4, n1 = n0 + 1;
            if (n0 < m) store_at(act + (size_t) (pj.aoff + n0)*GRP, col, silu_(acc[a][j][0])*acc[a][j][2]*wl[pj.off + n0]);
            if (n1 < m) store_at(act + (size_t) (pj.aoff + n1)*GRP, col, silu_(acc[a][j][1])*acc[a][j][3]*wl[pj.off + n1]);
        }
    }
}

template <int BG, int BD>   // the routed experts' bits (iq rows), 0: KF4's tiles
__global__ void __launch_bounds__(512, 1) k_kfp_gate_up(const pf_job * __restrict__ jobs, const int * __restrict__ njobs, const int * __restrict__ tl, const float * __restrict__ wl,
        const int8_t * __restrict__ xq, const float2 * __restrict__ xqs, const int8_t * __restrict__ xq2, const float2 * __restrict__ xqs2, __half * __restrict__ act) {
    constexpr int O = BD == 6 ? 5 : BD;
    __shared__ __align__(16) int8_t xs[NST][TT][KS];
    __shared__ __align__(16) float2 ss[NST][TT][2];
    const int nj = *njobs;
    for (int jb = blockIdx.x; jb < nj; jb += gridDim.x) {   // the shared expert's, full ones, first
        const pf_job pj = jobs[nj - 1 - jb];
        const bool s8 = ((uintptr_t) pj.gq & 1) != 0;
#define KFP_CASE(n) if (s8) gu_job<n, true, O>(pj, tl, wl, xq2, xqs2, act, xs, ss); else if constexpr (BG != 0) gu_rows<n, BG>(pj, tl, wl, xq, xqs, act, xs, ss); \
        else gu_job<n, false, 0>(pj, tl, wl, xq, xqs, act, xs, ss); break;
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

// the products' outputs by row (token, expert), in up to three areas
struct kfp_slots { __half * p[3]; int n0, n1; };   // the rows before n0 in the first, before n1 in the second
__device__ __forceinline__ __half * slot_row(const kfp_slots & s, const int r) {
    return r < s.n0 ? s.p[0] + (size_t) r*H : r < s.n1 ? s.p[1] + (size_t) (r - s.n0)*H : s.p[2] + (size_t) (r - s.n1)*H;
}
// down of an expert's chunk of tokens over its 4 groups: warp w the tiles w, w + 8, ... of 16 rows
template <int NTT, bool S8, int B>   // B: the rows' bits, 0: tiles
__device__ __forceinline__ void dn_job(const __half * __restrict__ act, const kfp_slots slots, unsigned char * xs, float4 * xsc, const pf_job * pjs) {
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
    kq_row rn[2];
    const auto ldw = [&](const int it) {
        const int tile = warp + 8*(it/NG), k = it % NG;
        if constexpr (B != 0) {
            const char * p = (const char *) pjs[0].dq + (size_t) (tile*16 + g)*2*KQ_ROW<B> + (size_t) (k >> 1)*KQ_ROW<B>;
            kq_load<B>(p, k & 1, t4, rn[0]); kq_load<B>(p + 16*KQ_ROW<B>, k & 1, t4, rn[1]);
            return;
        }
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
        kq_row rw[2];
        if constexpr (B != 0) { rw[0] = rn[0]; rw[1] = rn[1]; }
        else {
#pragma unroll
            for (int i = 0; i < NQ; i++) w[i] = wn[i];
        }
        const float s0 = sn0, s8 = sn8;
        if (it + 1 < nst) ldw(it + 1);
        if (k == 0) {
#pragma unroll
            for (int j = 0; j < NTT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        }
        const unsigned char * xk = xs + k*TT*128;
        if constexpr (B != 0) {
#pragma unroll
            for (int c = 0; c < 2; c++) {
                kq_half<B> kh;
                kq_dec<B>(rw[0], rw[1], k & 1, c, kh);
#pragma unroll
                for (int j = 0; j < NTT; j++) {
                    const uint4 bq = *(const uint4 *) (xk + (8*j + g)*128 + ((4*c + t4) ^ g)*16);
                    const float x0 = xsc[k*TT + 8*j + 2*t4].x, x1 = xsc[k*TT + 8*j + 2*t4 + 1].x;
                    int o[4];
                    kq_prod<B>(kh, bq, o);
                    acc[j][0] = __fmaf_rn((float) o[0]*x0, rw[0].d, acc[j][0]); acc[j][1] = __fmaf_rn((float) o[1]*x1, rw[0].d, acc[j][1]);
                    acc[j][2] = __fmaf_rn((float) o[2]*x0, rw[1].d, acc[j][2]); acc[j][3] = __fmaf_rn((float) o[3]*x1, rw[1].d, acc[j][3]);
                }
            }
        } else {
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
        }
        if (k == NG - 1) {   // two lanes' values a store
            const int row0 = (warp + 8*(it/NG))*16;
            const bool ev = (g & 1) == 0;
            // the job's rows: an area, the next one from row cut on. Looked for at each store: the kernel twice as long
            const int end0 = poff < slots.n0 ? slots.n0 : poff < slots.n1 ? slots.n1 : poff + TT, cut = end0 - poff;
            __half * const o0 = slot_row(slots, poff) + row0 + (g & ~1), * const o1 = cut < pn ? slot_row(slots, end0) - (ptrdiff_t) cut*H + row0 + (g & ~1) : o0;
#pragma unroll
            for (int j = 0; j < NTT; j++) {
                const __half h0 = __float2half_rn(acc[j][0]*(1.0f/XH)), h1 = __float2half_rn(acc[j][1]*(1.0f/XH));
                const __half h2 = __float2half_rn(acc[j][2]*(1.0f/XH)), h3 = __float2half_rn(acc[j][3]*(1.0f/XH));
                const unsigned u0 = __half_as_ushort(ev ? h1 : h0), u1 = __half_as_ushort(ev ? h3 : h2);
                const unsigned r = __shfl_xor_sync(0xffffffffu, u0 | (u1 << 16), 4);
                const __half q0 = __ushort_as_half((unsigned short) (r & 0xffffu)), q1 = __ushort_as_half((unsigned short) (r >> 16));
                const int n = 8*j + 2*t4 + (ev ? 0 : 1);
                if (n < pn) {
                    __half * o = (n < cut ? o0 : o1) + (size_t) n*H;
                    *(__half2 *) o       = ev ? __halves2half2(h0, q0) : __halves2half2(q0, h1);
                    *(__half2 *) (o + 8) = ev ? __halves2half2(h2, q1) : __halves2half2(q1, h3);
                }
            }
        }
    }
}
template <int BD>
__global__ void __launch_bounds__(256, BD == 0 ? 2 : 1) k_kfp_down(const pf_job * __restrict__ jobs, const int * __restrict__ njobs, const __half * __restrict__ act, const kfp_slots slots) {
    __shared__ __align__(16) unsigned char xs[NG*TT*128];
    __shared__ __align__(16) float4 xsc[NG*TT];
    __shared__ pf_job pjs[NG];
    const int job = blockIdx.x*NG;
    if (job >= *njobs) return;
    if (threadIdx.x < NG) pjs[threadIdx.x] = jobs[job + threadIdx.x];
    __syncthreads();
    const bool s8 = ((uintptr_t) pjs[0].gq & 1) != 0;
#define KFP_CASE(n) if (s8) dn_job<n, true, 0>(act, slots, xs, xsc, pjs); else dn_job<n, false, BD>(act, slots, xs, xsc, pjs); break;
    switch ((pjs[0].n + 7) >> 3) {
        case 1: KFP_CASE(1) case 2: KFP_CASE(2) case 3: KFP_CASE(3) case 4: KFP_CASE(4) case 5: KFP_CASE(5) case 6: KFP_CASE(6) case 7: KFP_CASE(7) default: KFP_CASE(8)
    }
#undef KFP_CASE
}

// a row a block: the shared expert's slot, then the routed ones in the router's order
__global__ void __launch_bounds__(H/8) k_kfp_sum(const kfp_slots slots, const int * __restrict__ inv, const int shoff, float * __restrict__ out) {
    const int t = blockIdx.x, i = threadIdx.x;
    __shared__ int sl[K8 + 1];
    if (i < K8) sl[i] = inv[t*K8 + i];
    if (i == K8) sl[K8] = shoff + t;
    __syncthreads();
    float a[8] = {};
#pragma unroll
    for (int k = 0; k <= K8; k++) {
        const uint4 v = ((const uint4 *) slot_row(slots, sl[k == 0 ? K8 : k - 1]))[i];
        const __half2 * h = (const __half2 *) &v;
#pragma unroll
        for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2*q] += f.x; a[2*q + 1] += f.y; }
    }
    float4 * o = (float4 *) (out + (size_t) t*H) + 2*i;
    o[0] = make_float4(a[0]*XH, a[1]*XH, a[2]*XH, a[3]*XH);
    o[1] = make_float4(a[4]*XH, a[5]*XH, a[6]*XH, a[7]*XH);
}

// ---- a step of 9 to 16 tokens over KF4 tiles, as QEngine runs it (k_moe_gu_g, k_moe_dn_g: kernels/moe.cuh, same licence): a job computes the tokens that
// chose its expert only, by tiles of 8, in the FP16 products of moe-kf.cu; the down adds up each token's experts itself, no slots and no sum afterwards
constexpr int GT = 16;   // tokens
template <int O>
__global__ void __launch_bounds__(256) k_kfg_input(const float * __restrict__ x, __half * __restrict__ xh) {   // a token a block
    const float * s = x + (size_t) blockIdx.x*H;
    const int p = threadIdx.x*8;
    __half h[8];
#pragma unroll
    for (int i = 0; i < 8; i++) h[i] = __float2half_rn(fminf(fmaxf(s[kfp_col<O>(p + i)], -XH_CLAMP), XH_CLAMP)*(1.0f/XH));
    *(uint4 *) (xh + (size_t) blockIdx.x*H + p) = *(const uint4 *) h;
}

template <int NT>
__global__ void __launch_bounds__(128) k_kfg_gate_up(const pf_job * __restrict__ jobs, const int * __restrict__ njobs, const int * __restrict__ tl, const float * __restrict__ wl,
        const __half * __restrict__ x, __half * __restrict__ act) {
    __shared__ float red[4][NT][32][4];
    const int nj = *njobs, r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    constexpr int groups = H >> 7, chunks = H >> 6, GW = groups/4;
    const int gb = warp*GW;
    for (int job = blockIdx.y; job < nj; job += gridDim.y) {
        const pf_job jb = jobs[job];
        const int cnt = jb.n, nt = (cnt + 7) >> 3;
        const bool s8 = ((uintptr_t) jb.gq & 1) != 0;
        const uint4 * xr[NT];
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int sl = 8*j + g;
            xr[j] = (const uint4 *) (x + (size_t) tl[jb.off + (sl < cnt ? sl : 0)]*H + t4*16);
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        }
        if (s8) {
            const uint4 * q8 = (const uint4 *) ((uintptr_t) jb.gq & ~(uintptr_t) 1) + (size_t) r*(H/32)*32 + lane;
            const uint16_t * sp = (const uint16_t *) jb.gs + (size_t) r*groups*16;
            uint4 nw[4];
#pragma unroll
            for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t) (4*gb + i)*32);
            uint16_t ns0 = sp[gb*16 + g], ns8 = sp[gb*16 + g + 8];
#pragma unroll 1
            for (int gi = gb; gi < gb + GW; gi++) {
                const uint4 cw[4] = { nw[0], nw[1], nw[2], nw[3] };
                const float sg = bf(ns0)*(16.f*XH), sg8 = bf(ns8)*(16.f*XH);
                if (gi + 1 < gb + GW) {
#pragma unroll
                    for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t) (4*(gi + 1) + i)*32);
                    ns0 = sp[(gi + 1)*16 + g]; ns8 = sp[(gi + 1)*16 + g + 8];
                }
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const size_t ch = 2*gi + c;
                    const uint32_t w8[8] = { cw[2*c].x, cw[2*c].y, cw[2*c].z, cw[2*c].w, cw[2*c + 1].x, cw[2*c + 1].y, cw[2*c + 1].z, cw[2*c + 1].w };
                    uint32_t h[NT][2];
                    uint4 b0[NT], b1[NT];
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        h[j][0] = h[j][1] = 0u;
                        if (j < nt) { b0[j] = xr[j][ch*8]; b1[j] = xr[j][ch*8 + 1]; }
                    }
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint32_t a[4];
                        kfx::xh_dequant_w8(w8[2*q], w8[2*q + 1], a);
#pragma unroll
                        for (int j = 0; j < NT; j++) {
                            if (j < nt) { const uint4 & b = (q >> 1) ? b1[j] : b0[j]; kfx::xh_mma(h[j], a, (q & 1) ? b.z : b.x, (q & 1) ? b.w : b.y); }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NT; j++) if (j < nt) kfx::xh_flush(acc[j], h[j], sg, sg8);
                }
            }
        } else {   // all of the warp's weights and scales first: one round trip to the memory
            const uint4 * qp = jb.gq + (size_t) r*chunks*32 + lane;
            const __half * sp = jb.gs + (size_t) r*groups*16;
            uint4 wv[GW][2];
            float sg[GW][2];
#pragma unroll
            for (int i = 0; i < GW; i++) {
                const int gi = gb + i;
                wv[i][0] = __ldg(qp + (size_t) (2*gi)*32); wv[i][1] = __ldg(qp + (size_t) (2*gi + 1)*32);
                sg[i][0] = __half2float(sp[gi*16 + g])*XH; sg[i][1] = __half2float(sp[gi*16 + g + 8])*XH;
            }
#pragma unroll
            for (int i = 0; i < GW; i++) {
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const size_t ch = 2*(gb + i) + c;
                    const uint32_t words[4] = { wv[i][c].x, wv[i][c].y, wv[i][c].z, wv[i][c].w };
                    uint32_t h[NT][2];
                    uint4 b0[NT], b1[NT];
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        h[j][0] = h[j][1] = 0u;
                        if (j < nt) { b0[j] = xr[j][ch*8]; b1[j] = xr[j][ch*8 + 1]; }
                    }
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint32_t a[4];
                        kfx::xh_dequant_kf(words[q], a);
#pragma unroll
                        for (int j = 0; j < NT; j++) {
                            if (j < nt) { const uint4 & b = (q >> 1) ? b1[j] : b0[j]; kfx::xh_mma(h[j], a, (q & 1) ? b.z : b.x, (q & 1) ? b.w : b.y); }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NT; j++) if (j < nt) kfx::xh_flush(acc[j], h[j], sg[i][0], sg[i][1]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            if (j < nt) {
#pragma unroll
                for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
            }
        }
        __syncthreads();
        if (warp == 0) {
            __half * ab = act + (size_t) jb.aoff*GRP;
            const int col = xh_pos(r*8 + g);
#pragma unroll
            for (int j = 0; j < NT; j++) {
                if (j >= nt) break;
#pragma unroll
                for (int w = 1; w < 4; w++)
#pragma unroll
                    for (int i = 0; i < 4; i++) acc[j][i] += red[w][j][lane][i];
                const int n0 = 8*j + 2*t4, n1 = n0 + 1;
                if (n0 < cnt) store_at(ab + (size_t) n0*GRP, col, silu_(acc[j][0])*acc[j][2]*wl[jb.off + n0]);
                if (n1 < cnt) store_at(ab + (size_t) n1*GRP, col, silu_(acc[j][1])*acc[j][3]*wl[jb.off + n1]);
            }
        }
        __syncthreads();
    }
}

// a block 16 output rows, 8 warps split the jobs; a token's sums by warp in shared memory, added up in the warps' order
__global__ void __launch_bounds__(256) k_kfg_down(const pf_job * __restrict__ jobs, const int * __restrict__ njobs, const int * __restrict__ tl, const __half * __restrict__ act,
        float * __restrict__ out, const int m) {
    __shared__ float sacc[8][GT][16];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    for (int i = threadIdx.x; i < 8*GT*16; i += 256) (&sacc[0][0][0])[i] = 0.0f;
    __syncthreads();
    const int nj = *njobs, jb0 = warp*nj/8, jb1 = (warp + 1)*nj/8;
    float (* sa)[16] = sacc[warp];
    struct pre { uint4 w[4], b[4]; float s0, s8; int cnt, off, aoff, r0, r1; bool q8; };   // the next job's, asked for while this one computes
    const auto rows = [&](const int aoff, const int sl, uint4 * b) {
        const uint4 * xr = (const uint4 *) (act + (size_t) (aoff + sl)*GRP + t4*16);
        b[0] = xr[0]; b[1] = xr[1]; b[2] = xr[8]; b[3] = xr[9];
    };
    const auto load = [&](const int jj, pre & p) {
        const pf_job jb = jobs[jj];
        p.q8 = ((uintptr_t) jb.gq & 1) != 0;
        p.cnt = jb.n; p.off = jb.off; p.aoff = jb.aoff;
        if (p.q8) {
            const uint4 * q = jb.dq + (size_t) r*4*32 + lane;
            const uint16_t * s = (const uint16_t *) jb.ds;
            p.w[0] = __ldg(q); p.w[1] = __ldg(q + 32); p.w[2] = __ldg(q + 64); p.w[3] = __ldg(q + 96);
            p.s0 = bf(s[r*16 + g])*(16.f*XH); p.s8 = bf(s[r*16 + g + 8])*(16.f*XH);
        } else {
            const uint4 * q = jb.dq + (size_t) r*2*32 + lane;
            p.w[0] = __ldg(q); p.w[1] = __ldg(q + 32);
            p.s0 = __half2float(jb.ds[r*16 + g])*XH; p.s8 = __half2float(jb.ds[r*16 + g + 8])*XH;
        }
        const int n0 = 2*t4;
        p.r0 = n0 < p.cnt ? tl[p.off + n0] : -1; p.r1 = n0 + 1 < p.cnt ? tl[p.off + n0 + 1] : -1;
        rows(p.aoff, g < p.cnt ? g : 0, p.b);
    };
    const auto tile = [&](const pre & p, const uint4 * b, const int row0, const int row1) {
        float acc[4] = { row0 >= 0 ? sa[row0][g] : 0.f, row1 >= 0 ? sa[row1][g] : 0.f, row0 >= 0 ? sa[row0][g + 8] : 0.f, row1 >= 0 ? sa[row1][g + 8] : 0.f };
#pragma unroll
        for (int c = 0; c < 2; c++) {
            uint32_t h[2] = { 0u, 0u };
            const uint4 b0 = b[2*c], b1 = b[2*c + 1];
            if (p.q8) {
                const uint4 wa = p.w[2*c], wb = p.w[2*c + 1];
                const uint32_t w8[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    kfx::xh_dequant_w8(w8[2*q], w8[2*q + 1], a);
                    const uint4 & bb = (q >> 1) ? b1 : b0;
                    kfx::xh_mma(h, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            } else {
                const uint32_t words[4] = { p.w[c].x, p.w[c].y, p.w[c].z, p.w[c].w };
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    kfx::xh_dequant_kf(words[q], a);
                    const uint4 & bb = (q >> 1) ? b1 : b0;
                    kfx::xh_mma(h, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
            kfx::xh_flush(acc, h, p.s0, p.s8);
        }
        if (row0 >= 0) { sa[row0][g] = acc[0]; sa[row0][g + 8] = acc[2]; }
        if (row1 >= 0) { sa[row1][g] = acc[1]; sa[row1][g + 8] = acc[3]; }
        __syncwarp();
    };
    pre cur, nxt;
    if (jb0 < jb1) load(jb0, nxt);
    for (int jj = jb0; jj < jb1; jj++) {
        cur = nxt;
        if (jj + 1 < jb1) load(jj + 1, nxt);
        tile(cur, cur.b, cur.r0, cur.r1);
        if (cur.cnt > 8) {
            const int n0 = 8 + 2*t4;
            uint4 b[4];
            rows(cur.aoff, 8 + g < cur.cnt ? 8 + g : 0, b);
            tile(cur, b, n0 < cur.cnt ? tl[cur.off + n0] : -1, n0 + 1 < cur.cnt ? tl[cur.off + n0 + 1] : -1);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < m*16; i += 256) {
        const int t = i >> 4, k = i & 15;
        float v = sacc[0][t][k];
#pragma unroll
        for (int w = 1; w < 8; w++) v += sacc[w][t][k];
        out[(size_t) t*H + r*16 + k] = v;
    }
}

// the same over the rows of IQ4_K, IQ5_K, IQ6_K experts (moe-kf.cu's k_iq_gate_up and k_iq_down, by job): a warp 256 columns, the shared expert's INT8 tiles as above.
// A job's place in its expert's activations is the down's order, which goes from a group to another
template <int B, int BD>
__global__ void __launch_bounds__(256, 2) k_iqg_gate_up(const pf_job * __restrict__ jobs, const int * __restrict__ njobs, const int * __restrict__ tl, const float * __restrict__ wl,
        const __half * __restrict__ x, __half * __restrict__ act) {
    constexpr int NT = GT/8, GW = (H >> 7)/8; constexpr size_t RB = (size_t) H/256*kfx::IQ_ROW<B>;
    __shared__ float red[8][NT][32][4];
    const int nj = *njobs, r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    for (int job = blockIdx.y; job < nj; job += gridDim.y) {
        const pf_job jb = jobs[job];
        const int cnt = jb.n, nt = (cnt + 7) >> 3;
        const uint4 * xr[NT];
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int sl = 8*j + g;
            xr[j] = (const uint4 *) (x + (size_t) tl[jb.off + (sl < cnt ? sl : 0)]*H + t4*16);
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        }
        const auto chunk = [&](const auto F32, const int ch, const auto & weights, const float s0, const float s8) {   // 64 columns; F32: the sums in FP32, their scale at the end
            uint32_t h[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                h[j][0] = h[j][1] = 0u;
                if (j < nt) { b0[j] = xr[j][ch*8]; b1[j] = xr[j][ch*8 + 1]; }
            }
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                weights(q, a);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j < nt) { const uint4 & b = (q >> 1) ? b1[j] : b0[j]; if constexpr (decltype(F32)::value) kfx::xh_mma_f32(acc[j], a, (q & 1) ? b.z : b.x, (q & 1) ? b.w : b.y); else kfx::xh_mma(h[j], a, (q & 1) ? b.z : b.x, (q & 1) ? b.w : b.y); }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) if (!decltype(F32)::value && j < nt) kfx::xh_flush(acc[j], h[j], s0, s8);
        };
        if (((uintptr_t) jb.gq & 1) != 0) {
            const uint4 * q8 = (const uint4 *) ((uintptr_t) jb.gq & ~(uintptr_t) 1) + (size_t) r*(H/32)*32 + lane;
            const uint16_t * sp = (const uint16_t *) jb.gs + (size_t) r*(H >> 7)*16;
#pragma unroll
            for (int i = 0; i < 2*GW; i++) {
                const int ch = warp*2*GW + i;
                const uint4 wa = __ldg(q8 + (size_t) (2*ch)*32), wb = __ldg(q8 + (size_t) (2*ch + 1)*32);
                const uint32_t w8[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
                chunk(std::false_type(), ch, [&](const int q, uint32_t * a) { kfx::xh_dequant_w8(w8[2*q], w8[2*q + 1], a); }, bf(sp[(ch >> 1)*16 + g])*(16.f*XH), bf(sp[(ch >> 1)*16 + g + 8])*(16.f*XH));
            }
        } else {
            const size_t o = (size_t) (r*8 + g)*RB + (size_t) warp*kfx::IQ_ROW<B>;
            kfx::iqr_row<B> ra, rb;
            kfx::iqr_load<B>((const char *) jb.gq + o, t4, ra); kfx::iqr_load<B>((const char *) jb.gs + o, t4, rb);
            constexpr float U = XH*(B == 6 ? 8192.0f : 2048.0f);
            const float da = __half2float(__low2half(kfx::u2h(ra.d)))*U, db = __half2float(__low2half(kfx::u2h(rb.d)))*U;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                chunk(std::true_type(), 4*warp + c, [&](const int q, uint32_t * a) {
                    const int ii = 4*c + q;
                    kfx::iqr_dequant<B>(ra, t4, ii >> 3, (ii >> 1) & 3, ii & 1, a[0], a[2]);
                    kfx::iqr_dequant<B>(rb, t4, ii >> 3, (ii >> 1) & 3, ii & 1, a[1], a[3]);
                }, 0.f, 0.f);
            }
#pragma unroll
            for (int j = 0; j < NT; j++) { acc[j][0] *= da; acc[j][1] *= da; acc[j][2] *= db; acc[j][3] *= db; }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            if (j < nt) {
#pragma unroll
                for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
            }
        }
        __syncthreads();
        if (warp == 0) {
            const int gr = job & (NG - 1), at = kfp_pos<BD == 6 ? 5 : BD>(gr*GRP + r*8 + g), col = at & (GRP - 1);
            __half * ab = act + (size_t) (jb.aoff + (at/GRP - gr)*cnt)*GRP;
#pragma unroll
            for (int j = 0; j < NT; j++) {
                if (j >= nt) break;
#pragma unroll
                for (int w = 1; w < 8; w++)
#pragma unroll
                    for (int i = 0; i < 4; i++) acc[j][i] += red[w][j][lane][i];
                const int n0 = 8*j + 2*t4, n1 = n0 + 1;
                if (n0 < cnt) store_at(ab + (size_t) n0*GRP, col, silu_(acc[j][0])*acc[j][2]*wl[jb.off + n0]);
                if (n1 < cnt) store_at(ab + (size_t) n1*GRP, col, silu_(acc[j][1])*acc[j][3]*wl[jb.off + n1]);
            }
        }
        __syncthreads();
    }
}

// a block 16 output rows; the warps split the experts' halves of 256 columns, the last four take the shared expert's groups
template <int B>
__global__ void __launch_bounds__(256, 2) k_iqg_down(const pf_job * __restrict__ jobs, const int * __restrict__ njobs, const int * __restrict__ tl, const __half * __restrict__ act,
        float * __restrict__ out, const int m) {
    constexpr int NT = GT/8; constexpr size_t RB = (size_t) 2*kfx::IQ_ROW<B>;
    __shared__ float sacc[8][GT][16];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    for (int i = threadIdx.x; i < 8*GT*16; i += 256) (&sacc[0][0][0])[i] = 0.0f;
    __syncthreads();
    const int ni = (*njobs - NG)/2, i0 = warp*ni/8, i1 = (warp + 1)*ni/8;
    float (* sa)[16] = sacc[warp];
    // nc chunks of 64 columns of an expert's activations from group g0 on, added to the sums of its tokens
    const auto item = [&](const pf_job & jb, const int g0, const auto NC, const auto F32, const auto & weights, const float s0, const float s8) {
        const int cnt = jb.n, nt = (cnt + 7) >> 3;
        int row[NT][2];
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int n0 = 8*j + 2*t4;
            row[j][0] = n0 < cnt ? tl[jb.off + n0] : -1; row[j][1] = n0 + 1 < cnt ? tl[jb.off + n0 + 1] : -1;
            acc[j][0] = !decltype(F32)::value && row[j][0] >= 0 ? sa[row[j][0]][g] : 0.f; acc[j][2] = !decltype(F32)::value && row[j][0] >= 0 ? sa[row[j][0]][g + 8] : 0.f;
            acc[j][1] = !decltype(F32)::value && row[j][1] >= 0 ? sa[row[j][1]][g] : 0.f; acc[j][3] = !decltype(F32)::value && row[j][1] >= 0 ? sa[row[j][1]][g + 8] : 0.f;
        }
#pragma unroll
        for (int c = 0; c < decltype(NC)::value; c++) {
            uint32_t h[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                h[j][0] = h[j][1] = 0u;
                const int sl = 8*j + g;
                if (j < nt) {
                    const uint4 * xr = (const uint4 *) (act + (size_t) (jb.aoff + (g0 + (c >> 1))*cnt + (sl < cnt ? sl : 0))*GRP + t4*16) + (c & 1)*8;
                    b0[j] = xr[0]; b1[j] = xr[1];
                }
            }
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                weights(c, q, a);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j < nt) { const uint4 & b = (q >> 1) ? b1[j] : b0[j]; if constexpr (decltype(F32)::value) kfx::xh_mma_f32(acc[j], a, (q & 1) ? b.z : b.x, (q & 1) ? b.w : b.y); else kfx::xh_mma(h[j], a, (q & 1) ? b.z : b.x, (q & 1) ? b.w : b.y); }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) if (!decltype(F32)::value && j < nt) kfx::xh_flush(acc[j], h[j], s0, s8);
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            if constexpr (decltype(F32)::value) {
                if (row[j][0] >= 0) { sa[row[j][0]][g] += acc[j][0]*s0; sa[row[j][0]][g + 8] += acc[j][2]*s8; }
                if (row[j][1] >= 0) { sa[row[j][1]][g] += acc[j][1]*s0; sa[row[j][1]][g + 8] += acc[j][3]*s8; }
                continue;
            }
            if (row[j][0] >= 0) { sa[row[j][0]][g] = acc[j][0]; sa[row[j][0]][g + 8] = acc[j][2]; }
            if (row[j][1] >= 0) { sa[row[j][1]][g] = acc[j][1]; sa[row[j][1]][g + 8] = acc[j][3]; }
        }
        __syncwarp();
    };
    for (int i = i0; i < i1; i++) {
        const pf_job jb = jobs[NG*(i >> 1)];
        const char * p = (const char *) jb.dq + (size_t) (r*16 + g)*RB + (size_t) (i & 1)*kfx::IQ_ROW<B>;
        kfx::iqr_row<B> ra, rb;
        kfx::iqr_load<B>(p, t4, ra); kfx::iqr_load<B>(p + 8*RB, t4, rb);
        constexpr float U = XH*(B == 6 ? 8192.0f : 2048.0f);
        item(jb, 2*(i & 1), std::integral_constant<int, 4>(), std::true_type(), [&](const int c, const int q, uint32_t * a) {
            const int ii = 4*c + q;
            kfx::iqr_dequant<B>(ra, t4, ii >> 3, (ii >> 1) & 3, ii & 1, a[0], a[2]);
            kfx::iqr_dequant<B>(rb, t4, ii >> 3, (ii >> 1) & 3, ii & 1, a[1], a[3]);
        }, __half2float(__low2half(kfx::u2h(ra.d)))*U, __half2float(__low2half(kfx::u2h(rb.d)))*U);
    }
    if (warp >= 4) {
        const pf_job jb = jobs[2*ni + warp - 4];   // its aoff: this group's
        const uint4 * q = jb.dq + (size_t) r*4*32 + lane;
        const uint4 w[4] = { __ldg(q), __ldg(q + 32), __ldg(q + 64), __ldg(q + 96) };
        const uint16_t * s = (const uint16_t *) jb.ds;
        item(jb, 0, std::integral_constant<int, 2>(), std::false_type(), [&](const int c, const int q_, uint32_t * a) {
            const uint32_t w8[8] = { w[2*c].x, w[2*c].y, w[2*c].z, w[2*c].w, w[2*c + 1].x, w[2*c + 1].y, w[2*c + 1].z, w[2*c + 1].w };
            kfx::xh_dequant_w8(w8[2*q_], w8[2*q_ + 1], a);
        }, bf(s[r*16 + g])*(16.f*XH), bf(s[r*16 + g + 8])*(16.f*XH));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < m*16; i += 256) {
        const int t = i >> 4, k = i & 15;
        float v = sacc[0][t][k];
#pragma unroll
        for (int w = 1; w < 8; w++) v += sacc[w][t][k];
        out[(size_t) t*H + r*16 + k] = v;
    }
}

struct kfp_sizes {
    size_t xq, xqs, xq2, xqs2, act, slots, lg, sg, sel, wt, sh, tl, wl, inv, jobs, tab, total;
    int maxj;
    kfp_sizes(const size_t C, const bool iq) {
        const auto p = [](size_t n) { return GGML_PAD(n, 256); };
        maxj = NG*(int) (C*K8/SHJ + NE + C/SHJ + 1);
        xq = p(C*H); xqs = p(C*XQS*8); xq2 = iq ? xq : 0; xqs2 = iq ? xqs : 0; act = p(C*(K8 + 1)*NG*GRP*2); slots = p(C*(K8 + 1)*H*2); lg = p(C*NE*4); sg = p(C*4);
        sel = p(C*K8*4); wt = p(C*K8*4); sh = p(C*4); tl = p(C*(K8 + 1)*4); wl = p(C*(K8 + 1)*4); inv = p(C*K8*4); jobs = p(maxj*sizeof(pf_job)); tab = p(NE*3*8);
        total = xq + xqs + xq2 + xqs2 + act + slots + lg + sg + sel + wt + sh + tl + wl + inv + jobs + tab + 512;
    }
};

typedef void (*kfp_gu_fn)(const pf_job *, const int *, const int *, const float *, const int8_t *, const float2 *, const int8_t *, const float2 *, __half *);
typedef void (*kfp_dn_fn)(const pf_job *, const int *, const __half *, kfp_slots);
typedef void (*kfp_xq_fn)(const float *, int8_t *, float2 *);
template <int G, int D> void kfp_set(kfp_gu_fn & gu, kfp_dn_fn & dn) { gu = k_kfp_gate_up<G, D>; dn = k_kfp_down<D>; }
void kfp_pick(const int g, const int d, kfp_gu_fn & gu, kfp_dn_fn & dn) {
    switch (10*g + d) {
        case 0:  kfp_set<0, 0>(gu, dn); break;
        case 44: kfp_set<4, 4>(gu, dn); break;
        case 45: kfp_set<4, 5>(gu, dn); break;
        case 46: kfp_set<4, 6>(gu, dn); break;
        case 54: kfp_set<5, 4>(gu, dn); break;
        case 55: kfp_set<5, 5>(gu, dn); break;
        case 56: kfp_set<5, 6>(gu, dn); break;
        case 66: kfp_set<6, 6>(gu, dn); break;
        default: GGML_ABORT("moe-kf-prompt: types");
    }
}
typedef void (*kfg_gu_fn)(const pf_job *, const int *, const int *, const float *, const __half *, __half *);
typedef void (*kfg_dn_fn)(const pf_job *, const int *, const int *, const __half *, float *, int);
void kfg_pick(const int g, const int d, kfg_gu_fn & gu, kfg_dn_fn & dn) {
    dn = d == 0 ? k_kfg_down : d == 4 ? k_iqg_down<4> : d == 5 ? k_iqg_down<5> : k_iqg_down<6>;
    gu = g == 0 ? k_kfg_gate_up<GT/8> : g == 4 ? (d == 4 ? k_iqg_gate_up<4, 4> : k_iqg_gate_up<4, 5>) : g == 5 ? (d == 4 ? k_iqg_gate_up<5, 4> : k_iqg_gate_up<5, 5>) : k_iqg_gate_up<6, 5>;   // iq6's columns go in iq5's order
}
int kfp_bits(const ggml_type t) { return t == GGML_TYPE_IQ4_K ? 4 : t == GGML_TYPE_IQ5_K ? 5 : t == GGML_TYPE_IQ6_K ? 6 : 0; }
} // namespace

void ggml_cuda_moe_kf_prompt(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a, const char * shared) {
    static const int rows = getenv("GGML_CUDA_KF_PROMPT_ROWS") ? std::max(64, atoi(getenv("GGML_CUDA_KF_PROMPT_ROWS"))) : 8192;   // tokens a pass over the block
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    int CM = std::min(a.T, rows);
    const int bg = kfp_bits(a.gu_type), bd = kfp_bits(a.down_type);
    const bool iq = bg != 0;
    kfp_gu_fn f_gu; kfp_dn_fn f_dn;
    kfp_pick(bg, bd, f_gu, f_dn);
    const kfp_xq_fn f_xq = iq ? k_kfp_x_to_q<8> : k_kfp_x_to_q<0>, f_xq2 = bg == 4 ? k_kfp_x_to_q<4> : k_kfp_x_to_q<5>;
    // the outputs no kernel writes (gate, up: 16 KiB a token; the down, summed: 8; the activation: 16) against the 50 KiB a token of a pass: the slots over
    // the gate's, up's and down's, the rest in the activation's; the slots in the gate's, the rest in the down's; all in one. Smaller passes rather than
    // the pool's memory
    kfp_slots slots;
    char * mem = nullptr;
    const auto align = [](char * q) { return (char *) GGML_PAD((uintptr_t) q, 256); };
    const auto place = [&](const int c) {
        const kfp_sizes q(c, iq);
        const size_t rest = q.total - q.slots + 256, nr = (size_t) c*(K8 + 1), rb = H*2;
        const auto nrow = [&](const int k) { return a.scratch[k] && a.scratch_size[k] > 256 ? (a.scratch_size[k] - 256)/rb : (size_t) 0; };
        const size_t r0 = nrow(0), r1 = nrow(1), r2 = nrow(2);
        if (r0 >= nr && a.scratch[2] && rest <= a.scratch_size[2]) {
            slots = { { (__half *) align(a.scratch[0]), nullptr, nullptr }, (int) nr, (int) nr }; mem = align(a.scratch[2]);
            return true;
        }
        if (r0 && r1 && r0 + r1 + r2 >= nr && a.scratch[3] && rest <= a.scratch_size[3]) {
            slots = { { (__half *) align(a.scratch[0]), (__half *) align(a.scratch[1]), r2 ? (__half *) align(a.scratch[2]) : nullptr }, (int) std::min(r0, nr), (int) std::min(r0 + r1, nr) };
            mem = align(a.scratch[3]);
            return true;
        }
        for (int k = 0; k < 4; k++) {
            if (a.scratch[k] && q.total + 256 <= a.scratch_size[k]) {
                mem = align(a.scratch[k]); slots = { { nullptr, nullptr, nullptr }, 0, 0 };
                return true;
            }
        }
        return false;
    };
    while (a.staged && CM > 512 && !place(CM)) {
        CM = std::max(512, CM - 256);
    }
    const int np = (a.T + CM - 1)/CM;
    CM = (a.T + np - 1)/np;   // equal passes: a short last one reads as many weights
    const kfp_sizes z(CM, iq);
    ggml_cuda_pool_alloc<char> own(ctx.pool());
    if (!place(CM)) {
        mem = own.alloc(z.total); slots = { { nullptr, nullptr, nullptr }, 0, 0 };
    }
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_INFO("%s: a prompt's experts on their %s, %d tokens a pass, %zu MiB of scratch%s\n", __func__, iq ? "rows" : "KF4 tiles", CM, z.total >> 20, own.ptr ? " from the pool" : "");
    }
    char * p = mem;
    const auto take = [&](size_t n) { char * r = p; p += n; return r; };
    int8_t * xq = (int8_t *) take(z.xq); float2 * xqs = (float2 *) take(z.xqs); int8_t * xq2 = (int8_t *) take(z.xq2); float2 * xqs2 = (float2 *) take(z.xqs2); __half * act = (__half *) take(z.act);
    if (slots.n0 == 0) { slots = { { (__half *) take(z.slots), nullptr, nullptr }, CM*(K8 + 1), CM*(K8 + 1) }; }
    float * lg = (float *) take(z.lg), * sg = (float *) take(z.sg); int * sel = (int *) take(z.sel); float * wt = (float *) take(z.wt), * sh = (float *) take(z.sh);
    int * tl = (int *) take(z.tl); float * wl = (float *) take(z.wl); int * inv = (int *) take(z.inv); pf_job * jobs = (pf_job *) take(z.jobs); uint64_t * tab = (uint64_t *) take(z.tab); int * nj = (int *) p;
    cudaStream_t st = ctx.stream();
    const pf_base base = { (const char *) a.gate, (const char *) a.up, (const char *) a.down, shared, shared + NG*SGU_B, a.staged ? tab : nullptr,
        (size_t) a.gate_nb2, (size_t) a.down_nb2, bg == 4 ? GRP*(H/256)*KQ_ROW<4> : bg == 5 ? GRP*(H/256)*KQ_ROW<5> : bg == 6 ? GRP*(H/256)*KQ_ROW<6> : 0 };
    if (a.staged) {
        uint64_t at[NE*3];
        const bool ok = ggml_cuda_moe_kf_stage(ctx, a.gate, a.up, a.down, iq ? NG*base.iq_gu : EXP_B, iq ? H*ggml_row_size(a.down_type, KF) : EXP_B, a.gate_nb2, a.down_nb2, NE, a.T, at);
        GGML_ASSERT(ok && "a prompt's experts above the expert cache: an expert without an address");
        CUDA_CHECK(cudaMemcpyAsync(tab, at, sizeof(at), cudaMemcpyHostToDevice, st));   // under 64 KiB: read before it returns
    }
    for (int t0 = 0; t0 < a.T; t0 += CM) {
        const int C = std::min(CM, a.T - t0), maxj = kfp_sizes(C, iq).maxj;
        const float * x = a.x + (size_t) t0*H;
        const bool ok = ((ggml_cuda_step_rows(8) == 16 && C <= 16) && ggml_cuda_router_few(cc, x, a.router, NE, lg, (const float *) a.shared_router, sg, C, H, st)) ||
            ggml_cuda_router_thin_launch(cc, x, H, a.router, NE, lg, NE, a.shared_router, false, sg, 1, C, H, st);
        GGML_ASSERT(ok);
        k_kfp_topk<<<C, NE, 0, st>>>(lg, sg, sel, wt, sh);
        k_kfp_jobs<<<1, NE, 0, st>>>(C, base, sel, wt, sh, jobs, tl, wl, nj, inv);
        if (C <= GT && slots.n0 >= C && ggml_cuda_step_rows(32) == GT) {
            __half * xh = slots.p[0];
            kfg_gu_fn g_gu; kfg_dn_fn g_dn;
            kfg_pick(bg, bd, g_gu, g_dn);
            (bg == 0 ? k_kfg_input<0> : bg == 4 ? k_kfg_input<4> : k_kfg_input<5>)<<<C, 256, 0, st>>>(x, xh);
            g_gu<<<dim3(2*GRP/16, std::min(maxj, 320)), iq ? 256 : 128, 0, st>>>(jobs, nj, tl, wl, xh, act);
            g_dn<<<H/16, 256, 0, st>>>(jobs, nj, tl, act, a.out + (size_t) t0*H, C);
            continue;
        }
        f_xq<<<C, H/16, 0, st>>>(x, xq, xqs);
        if (iq) {
            f_xq2<<<C, H/16, 0, st>>>(x, xq2, xqs2);   // the shared expert's order
        }
        f_gu<<<maxj, 512, 0, st>>>(jobs, nj, tl, wl, xq, xqs, iq ? xq2 : xq, iq ? xqs2 : xqs, act);
        k_kfp_act_to_q<<<(C*(K8 + 1)*NG*8 + 255)/256, 256, 0, st>>>(act, C*(K8 + 1)*NG);
        f_dn<<<maxj/NG, 256, 0, st>>>(jobs, nj, act, slots);
        k_kfp_sum<<<C, H/8, 0, st>>>(slots, inv, C*K8, a.out + (size_t) t0*H);
    }
    CUDA_CHECK(cudaGetLastError());
    if (a.staged) {
        ggml_cuda_moe_kf_staged(ctx);
    }
}

#endif // GGML_USE_HIP
