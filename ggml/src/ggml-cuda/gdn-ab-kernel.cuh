#pragma once
// The gated delta net's two gate products of a prompt batch in one kernel (Qwen4-35B-A3B's ssm_beta and ssm_alpha):
// Yb[t][n] = sum_k Wb[n][k] X[t][k] and Ya[t][n] = sum_k Wa[n][k] X[t][k], for BF16 weights of 32 rows each and an F32
// activation of many tokens, on the RDNA3 matrix cores in FP16 accumulated in FP32. Through hipBLASLt they were two
// products of 64 x 64 tiles, each reading the activation once more after it was converted to BF16 (482 us a product and
// 470 us the conversion at 26 223 tokens, 794 us a product at 32 779: four tile waves for 513 tiles against three for 410).
// Here the activation is read once, in F32, for both (~0.28 ms at 26 223 tokens: 215 MB), and the kernel is bound by it.
//
// A block is 64 tokens x the 64 rows of both weights, 4 waves of 16 tokens x 64 rows (four 16 x 16 tiles), K by stages
// of KC: the 128 threads stage both operands in shared memory as FP16 (two buffers, one barrier a stage), the stages PD
// ahead held in registers meanwhile. The weights (256 KiB) are read by every block from the caches.
//
// Self-contained (HIP only) for the standalone bench (tests of ~/prefetch-experts/qwen4/abbench).

#include <cstdint>
#include <hip/hip_runtime.h>

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define GDN_AB_WMMA 1
#endif

namespace gdn_ab {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float    v8f  __attribute__((ext_vector_type(8)));

constexpr int ROWS = 32;           // rows of each weight
constexpr int BT   = 64;           // tokens of a block
constexpr int NT   = 128;          // threads of a block (4 waves of 16 tokens)
constexpr int KC   = 32;           // K of a stage
constexpr int LD   = KC + 8;       // a staged row, in halves
constexpr int PD   = 2;            // stages loaded ahead

static __device__ __forceinline__ v8f wmma(const v16h a, const v16h b, const v8f c) {
#if defined(GDN_AB_WMMA)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}

static __device__ __forceinline__ uint32_t pack_h(const float a, const float b) {
    const _Float16 v[2] = {(_Float16) a, (_Float16) b};
    return (uint32_t) __builtin_bit_cast(uint16_t, v[0]) | ((uint32_t) __builtin_bit_cast(uint16_t, v[1]) << 16);
}

// two BF16 to two FP16
static __device__ __forceinline__ uint32_t bf2_to_h2(const uint32_t u) {
    return pack_h(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

// a thread's part of a stage: 16 values of X of a token (row th / 2, half th % 2 of the stage's K), 16 weights of a row
struct stage {
    float4 x[4];
    uint4  w[2];
};

// X: T rows of K floats at nbx bytes; Wb, Wa: [32][K] BF16 contiguous; Yb, Ya: T rows of 32 floats at ldb, lda floats.
// K a multiple of KC, rows of X 16-byte aligned
static __global__ void __launch_bounds__(NT) k_gdn_ab(const char * __restrict__ X, const size_t nbx,
        const uint16_t * __restrict__ Wb, const uint16_t * __restrict__ Wa, float * __restrict__ Yb, float * __restrict__ Ya,
        const size_t ldb, const size_t lda, const int T, const int K) {
    __shared__ __align__(16) _Float16 sx[2][BT][LD];
    __shared__ __align__(16) _Float16 sw[2][2*ROWS][LD];
    const int th = threadIdx.x, lane = th & 31, wave = th >> 5, l16 = lane & 15, hi = lane >> 4;
    const int b0 = blockIdx.x*BT;
    // the thread's staging row and half
    const int sr = th >> 1, sh = (th & 1)*16;
    const float    * xr = (const float *) (X + (size_t) min(b0 + sr, T - 1)*nbx) + sh;
    const uint16_t * wr = (sr < ROWS ? Wb + (size_t) sr*K : Wa + (size_t) (sr - ROWS)*K) + sh;
    const int n_st = K/KC;
    stage st[PD];
    const auto load = [&](stage & s, const int c) {
        const int k = c*KC;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            s.x[q] = *(const float4 *) (xr + k + 4*q);
        }
        s.w[0] = *(const uint4 *) (wr + k);
        s.w[1] = *(const uint4 *) (wr + k + 8);
    };
    const auto put = [&](const stage & s, const int buf) {
        uint4 * dx = (uint4 *) &sx[buf][sr][sh];
        dx[0] = make_uint4(pack_h(s.x[0].x, s.x[0].y), pack_h(s.x[0].z, s.x[0].w), pack_h(s.x[1].x, s.x[1].y), pack_h(s.x[1].z, s.x[1].w));
        dx[1] = make_uint4(pack_h(s.x[2].x, s.x[2].y), pack_h(s.x[2].z, s.x[2].w), pack_h(s.x[3].x, s.x[3].y), pack_h(s.x[3].z, s.x[3].w));
        uint4 * dw = (uint4 *) &sw[buf][sr][sh];
        dw[0] = make_uint4(bf2_to_h2(s.w[0].x), bf2_to_h2(s.w[0].y), bf2_to_h2(s.w[0].z), bf2_to_h2(s.w[0].w));
        dw[1] = make_uint4(bf2_to_h2(s.w[1].x), bf2_to_h2(s.w[1].y), bf2_to_h2(s.w[1].z), bf2_to_h2(s.w[1].w));
    };
    const auto frag = [](const _Float16 * p) {
        struct { uint4 a, b; } t{*(const uint4 *) p, *(const uint4 *) (p + 8)};
        return __builtin_bit_cast(v16h, t);
    };
    v8f acc[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        acc[j] = (v8f) 0.0f;
    }
#pragma unroll
    for (int p = 0; p < PD; p++) {
        load(st[p], min(p, n_st - 1));
    }
    put(st[0], 0);
    load(st[0], min(PD, n_st - 1));
    __syncthreads();
    // stage c: computed from buffer c & 1; the registers of stage c + 1 (st[(c + 1) % PD]) put in the other buffer, then
    // loaded again with stage c + 1 + PD (an index held in range: the last ones load the last stage again, no branch)
#pragma unroll 1
    for (int c = 0; c < n_st; c += PD) {
#pragma unroll
        for (int p = 0; p < PD; p++) {
            const int cc = c + p, buf = cc & 1;
#pragma unroll
            for (int ks = 0; ks < KC; ks += 16) {
                const v16h a = frag(&sx[buf][16*wave + l16][ks]);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[j] = wmma(a, frag(&sw[buf][16*j + l16][ks]), acc[j]);
                }
            }
            stage & s = st[(p + 1) % PD];
            put(s, buf ^ 1);
            load(s, min(cc + 1 + PD, n_st - 1));
            __syncthreads();
        }
    }
    // element e of a lane: token 2 e + hi of the wave's 16, the lane's row of tile j
    const int t0 = b0 + 16*wave;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float * y = j < 2 ? Yb : Ya;
        const size_t ld = j < 2 ? ldb : lda;
        const int n = 16*(j & 1) + l16;
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int t = t0 + 2*e + hi;
            if (t < T) {
                y[(size_t) t*ld + n] = acc[j][e];
            }
        }
    }
}

} // namespace gdn_ab
