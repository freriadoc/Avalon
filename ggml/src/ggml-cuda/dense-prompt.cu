// A prompt's product by a dense matrix in tiles (hc-tiles.cu, one scale per 128 columns), as QEngine runs it (k_x_to_r8, k_rows_qm: kernels/prefill_quant.cuh;
// MIT, Copyright (c) Krzysztof Jagus, licenses/LICENSE-qengine): INT8 activations with a scale per 128, blocks of 128 rows x 128 tokens (smaller ones and a deeper ring for few tokens), the stages
// of 128 columns fetched by cp.async into a ring guarded by mbarriers. Here: F32 activations, FP16 scales of the weights.
#include "hc-tiles.cuh"
#include <mutex>

#ifndef GGML_USE_HIP

namespace {

constexpr float MAGIC = 12582912.0f;
template <int WN, int WT, int TA> constexpr unsigned dnp_stage = WN*TA*16*128 + 32*WT*128 + 32*WT*4;

__device__ __forceinline__ void q_mma(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const bool first) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (first) {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x4B400000u));
    } else {
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
#endif
}
__device__ __forceinline__ void bar_wait(unsigned bar, unsigned par) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(par) : "memory");
    } while (!ok);
#endif
}
template <int B> __device__ __forceinline__ void cpa(unsigned d, const void * s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], %2;" :: "r"(d), "l"(s), "n"(B) : "memory");
#endif
}
__device__ __forceinline__ void cpa4(unsigned d, const void * s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d), "l"(s) : "memory");
#endif
}

// a row a block, K/16 threads: the bytes of (32 b + 16 h + 2 t) + {0, 1, 8, 9}, a scale per 128 columns
__global__ void k_dnp_x_to_q(const float * __restrict__ x, const int ldx, const int K, int8_t * __restrict__ xq, float * __restrict__ xs) {
    const int r = blockIdx.x, i = threadIdx.x, c = i >> 2, t = i & 3;
    const float * s = x + (size_t) r*ldx + 64*c;
    float2 u[4], v[4];
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        u[j] = *(const float2 *) (s + 16*j + 2*t); v[j] = *(const float2 *) (s + 16*j + 2*t + 8);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(u[j].x), fabsf(u[j].y)), fmaxf(fabsf(v[j].x), fabsf(v[j].y))));
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float sc = m > 0.0f ? __uint_as_float(__float_as_uint(m/127.0f) & ~3u) : 1.0f, inv = m > 0.0f ? 1.0f/sc : 0.0f;
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        o[j] = (uint32_t) (__float2int_rn(u[j].x*inv) & 255) | (uint32_t) (__float2int_rn(u[j].y*inv) & 255) << 8 |
            (uint32_t) (__float2int_rn(v[j].x*inv) & 255) << 16 | (uint32_t) (__float2int_rn(v[j].y*inv) & 255) << 24;
    }
    *(uint4 *) (xq + (size_t) r*K + 16*i) = make_uint4(o[0], o[1], o[2], o[3]);
    if ((i & 7) == 0) xs[(size_t) r*(K >> 7) + (i >> 3)] = sc;
}

// a block: WN x WT warps, a warp TA tiles of 16 outputs x 32 tokens, NST stages of 128 columns in the ring; shared memory: the stages, full[NST], empty[NST]
template <int WN, int WT, int TA, int NST> __global__ void __launch_bounds__(32*WN*WT, 1) k_dnp_mul(const uint4 * __restrict__ wq, const half * __restrict__ ws, const int K, const int N,
        const int8_t * __restrict__ xq, const float * __restrict__ xs, float * __restrict__ y, const int ldy, const int m) {
    constexpr int THR = 32*WN*WT, NB = WN*TA*16, TB = 32*WT, NW = NB*8/THR, NX = TB*8/THR, NSC = NB/8;
    constexpr unsigned STG = dnp_stage<WN, WT, TA>, WSS = NB*2;   // weights, activations, their scales ; the weights' scales
    extern __shared__ __align__(16) unsigned char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3, wn = warp & (WN - 1), wt = warp >> (WN == 2);
    const int t0 = blockIdx.x*TB, nb0 = blockIdx.y*(NB/16), ntile = N >> 4, nks = K >> 7;
    const unsigned sm0 = (unsigned) __cvta_generic_to_shared(sm), wss0 = sm0 + NST*STG, bar0 = wss0 + NST*WSS;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (tid == 0) {
        for (int b = 0; b < NST; b++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar0 + 8*b), "r"(THR));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar0 + 8*(NST + b)), "r"(WN*WT));
        }
    }
#endif
    const uint4 * wsrc[NW];
    const int8_t * xsrc[NX];
    unsigned wdst[NW], xdst[NX];
#pragma unroll
    for (int i = 0; i < NW; i++) {
        const int pc = tid + THR*i, T = min(nb0 + (pc >> 7), ntile - 1);
        wsrc[i] = wq + (size_t) T*(K >> 5)*32 + (pc & 127);
        wdst[i] = sm0 + pc*16;
    }
#pragma unroll
    for (int i = 0; i < NX; i++) {
        const int pc = tid + THR*i, r = pc >> 3, p = pc & 7, t = min(t0 + r, m - 1);
        xsrc[i] = xq + (size_t) t*K + p*16;
        xdst[i] = sm0 + NB*128 + r*128 + (p ^ ((r & 1) << 2))*16;
    }
    const float * ssrc = xs + (size_t) min(t0 + (tid & (TB - 1)), m - 1)*nks;
    const unsigned sdst = sm0 + NB*128 + TB*128 + (tid & (TB - 1))*4;
    const half * wssrc = ws + (size_t) min(nb0 + ((tid - (THR - NSC)) >> 1), ntile - 1)*nks*16 + 8*(tid & 1);
    __syncthreads();
    const auto stage = [&](const int ks) {
        const unsigned bo = (unsigned) (ks % NST)*STG;
#pragma unroll
        for (int i = 0; i < NW; i++) cpa<16>(wdst[i] + bo, wsrc[i] + ks*128);
#pragma unroll
        for (int i = 0; i < NX; i++) cpa<16>(xdst[i] + bo, xsrc[i] + ks*128);
        if (tid < TB) cpa4(sdst + bo, ssrc + ks);
        if (tid >= THR - NSC) cpa<16>(wss0 + (unsigned) (ks % NST)*WSS + (tid - (THR - NSC))*16, wssrc + ks*16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar0 + 8*(ks % NST)) : "memory");
#endif
    };
    float acc[TA][4][4];
#pragma unroll
    for (int a = 0; a < TA; a++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[a][j][0] = acc[a][j][1] = acc[a][j][2] = acc[a][j][3] = 0.0f;
#pragma unroll
    for (int s = 0; s < NST - 1; s++) {
        if (s < nks) stage(s);
    }
    for (int ks = 0; ks < nks; ks++) {
        const int b = ks % NST;
        bar_wait(bar0 + 8*b, (ks/NST) & 1);
        uint32_t ci[TA][4][4];
        const unsigned char * wsm = sm + b*STG, * xsm = wsm + NB*128;
#pragma unroll
        for (int cp = 0; cp < 2; cp++) {
            uint4 bx[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int r = 32*wt + 8*j + g;
                bx[j] = *(const uint4 *) (xsm + r*128 + ((cp*4 + t4) ^ ((r & 1) << 2))*16);
            }
#pragma unroll
            for (int kb = 0; kb < 2; kb++) {
                uint32_t A[TA][4];
#pragma unroll
                for (int a = 0; a < TA; a++) {
                    const uint4 u = *(const uint4 *) (wsm + ((TA*wn + a)*128 + (2*cp + kb)*32 + lane)*16);
                    A[a][0] = __byte_perm(u.x, u.y, 0x5410); A[a][1] = __byte_perm(u.x, u.y, 0x7632);
                    A[a][2] = __byte_perm(u.z, u.w, 0x5410); A[a][3] = __byte_perm(u.z, u.w, 0x7632);
                }
#pragma unroll
                for (int j = 0; j < 4; j++)
#pragma unroll
                    for (int a = 0; a < TA; a++) q_mma(ci[a][j], A[a], kb ? bx[j].z : bx[j].x, kb ? bx[j].w : bx[j].y, cp == 0 && kb == 0);
            }
        }
        float sw0[TA], sw8[TA], sx0[4], sx1[4];
        const half * wsc = (const half *) (sm + NST*STG + b*WSS);
        const float * xsc = (const float *) (xsm + TB*128);
#pragma unroll
        for (int a = 0; a < TA; a++) { sw0[a] = __half2float(wsc[(TA*wn + a)*16 + g]); sw8[a] = __half2float(wsc[(TA*wn + a)*16 + g + 8]); }
#pragma unroll
        for (int j = 0; j < 4; j++) { const float2 v = *(const float2 *) (xsc + 32*wt + 8*j + 2*t4); sx0[j] = v.x; sx1[j] = v.y; }
        __syncwarp();   // done with the buffer
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar0 + 8*(NST + b)) : "memory");
#endif
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float m0 = -MAGIC*sx0[j], m1 = -MAGIC*sx1[j];
#pragma unroll
            for (int a = 0; a < TA; a++) {
                acc[a][j][0] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][0]), sx0[j], m0), sw0[a], acc[a][j][0]);
                acc[a][j][1] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][1]), sx1[j], m1), sw0[a], acc[a][j][1]);
                acc[a][j][2] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][2]), sx0[j], m0), sw8[a], acc[a][j][2]);
                acc[a][j][3] = __fmaf_rn(__fmaf_rn(__uint_as_float(ci[a][j][3]), sx1[j], m1), sw8[a], acc[a][j][3]);
            }
        }
        const int nx = ks + NST - 1;
        if (nx < nks) {   // in the place of stage ks - 1, once every warp has read it
            if (ks >= 1) bar_wait(bar0 + 8*(NST + (ks - 1) % NST), ((ks - 1)/NST) & 1);
            stage(nx);
        }
    }
#pragma unroll
    for (int a = 0; a < TA; a++) {
        const int T = nb0 + TA*wn + a;
        if (T >= ntile) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int n0 = t0 + 32*wt + 8*j + 2*t4, n1 = n0 + 1;
            if (n0 < m) { y[(size_t) n0*ldy + T*16 + g] = acc[a][j][0]; y[(size_t) n0*ldy + T*16 + g + 8] = acc[a][j][2]; }
            if (n1 < m) { y[(size_t) n1*ldy + T*16 + g] = acc[a][j][1]; y[(size_t) n1*ldy + T*16 + g + 8] = acc[a][j][3]; }
        }
    }
}

template <int WN, int WT, int TA, int NST> constexpr unsigned dnp_smem() {
    constexpr unsigned n = NST*(dnp_stage<WN, WT, TA> + WN*TA*32) + 16*NST;
    static_assert(n <= 99*1024, "above the shared memory of sm_86");
    return n;
}
template <int WN, int WT, int TA, int NST> bool dnp_init() {
    return cudaFuncSetAttribute(k_dnp_mul<WN, WT, TA, NST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dnp_smem<WN, WT, TA, NST>()) == cudaSuccess;
}
template <int WN, int WT, int TA, int NST> void dnp_launch(cudaStream_t st, const uint4 * q, const half * s, const int K, const int N, const int8_t * xq, const float * xs, float * y, const int ldy, const int m) {
    k_dnp_mul<WN, WT, TA, NST><<<dim3((m + 32*WT - 1)/(32*WT), (N + WN*TA*16 - 1)/(WN*TA*16)), 32*WN*WT, dnp_smem<WN, WT, TA, NST>(), st>>>(q, s, K, N, xq, xs, y, ldy, m);
}

} // namespace

bool ggml_cuda_dense_prompt_ok(const int device, const int64_t K, const int64_t N) {
    static const bool on = !getenv("GGML_CUDA_DENSE_PROMPT") || atoi(getenv("GGML_CUDA_DENSE_PROMPT")) != 0;
    const int cc = ggml_cuda_info().devices[device].cc;
    return on && K % 128 == 0 && K <= 8192 && N % 16 == 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

bool ggml_cuda_dense_prompt(ggml_backend_cuda_context & ctx, const uint4 * q, const void * s, const int K, const int N, const float * x, const int ldx, float * y, const int ldy, const int m,
        const ggml_tensor * scratch) {
    if (!ggml_cuda_dense_prompt_ok(ctx.device, K, N) || m < 1) {
        return false;
    }
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool ok[GGML_CUDA_MAX_DEVICES];
    std::call_once(once[ctx.device], [&] {
        ok[ctx.device] = dnp_init<2, 4, 4, 3>() && dnp_init<2, 2, 2, 6>() && dnp_init<2, 1, 2, 7>();
        GGML_LOG_INFO("%s: a prompt's dense products on their tiles%s\n", __func__, ok[ctx.device] ? "" : ": shared memory refused, off");
    });
    GGML_ASSERT(ok[ctx.device]);
    // the scratch of the products that share this activation: quantized by the first of them, or by the gated norm that computed it
    ggml_cuda_pool_alloc<char> mem(ctx.pool());
    const bool in_scratch = scratch && scratch->data && ggml_nbytes(scratch) >= ggml_cuda_dense_prompt_bytes(K, m) && (uintptr_t) scratch->data % 16 == 0;
    char * p = in_scratch ? (char *) scratch->data : mem.alloc(ggml_cuda_dense_prompt_bytes(K, m));
    int8_t * xq = (int8_t *) p;
    float * xs = (float *) (p + ggml_cuda_dense_prompt_codes(K, m));
    if (!in_scratch || ctx.dnp_scratch != scratch || ctx.mmq_scratch_last == scratch || ctx.dnp_x != x || ctx.dnp_m != m || ctx.dnp_k != K) {
        k_dnp_x_to_q<<<m, K/16, 0, ctx.stream()>>>(x, ldx, K, xq, xs);
        if (in_scratch) {
            ctx.mmq_scratch_last = nullptr;
            ctx.dnp_scratch = scratch; ctx.dnp_x = x; ctx.dnp_m = m; ctx.dnp_k = K;
        }
    }
    // a block has an SM to itself and mostly waits for its next stage: with few blocks, smaller ones and more stages in flight. A wave of 64 x 64 takes
    // less than half one of 128 x 128 (RTX 3090, K 2048 to 8192, 42 tokens: 26 - 106 us -> 12 - 45; 64 x 32 up to 32 tokens). Same bits
    const int  sms = ggml_cuda_info().devices[ctx.device].nsm, rows = (N + 63)/64;
    const half * ws = (const half *) s;
    if      (m <= 32 && rows <= sms)          dnp_launch<2, 1, 2, 7>(ctx.stream(), q, ws, K, N, xq, xs, y, ldy, m);
    else if ((m + 63)/64*rows <= 2*sms)       dnp_launch<2, 2, 2, 6>(ctx.stream(), q, ws, K, N, xq, xs, y, ldy, m);
    else                                      dnp_launch<2, 4, 4, 3>(ctx.stream(), q, ws, K, N, xq, xs, y, ldy, m);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // GGML_USE_HIP
