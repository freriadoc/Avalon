// GGML_CUDA_ROUTER_THIN (NVIDIA, on by default): a prompt's MoE router and the shared expert's gate in one thin BF16
// product (router-thin.cuh). Ported from Basalt's thin_kernel (src/models/qwen4exp/prefill/gemm.cu, MIT, Copyright (c)
// 2026 Jesus Gulfo, licenses/LICENSE-basalt): a block takes 64 tokens x 64 rows of W over the whole K in steps of 64, each
// warp 32 tokens x 32 rows on m16n8k16 (FP32 accumulate); W rows past N and tokens past T read zeros. The sum order
// depends on nothing but K: the same bits for any number of tokens.
// Changes from Basalt's kernel:
// - the activation is read in F32 and rounded to BF16 (round to nearest, as convert_unary did for cuBLAS) while it is
//   stored to shared memory: no conversion kernel before the product. Its loads go through registers, issued after the
//   step's barrier and stored at the next step (W keeps cp.async); two stages of each.
// - the shared expert's gate (one row) is not a fifth tile of 64 rows (63 of zeros) but an FP32 dot product of the F32
//   activation (the values the thread loads anyway) by the gate's row, in the blocks of the router's first 64 rows:
//   each thread 8 tokens x 4 columns per step, then a fixed butterfly over the 16 threads of the same tokens. Its sum
//   order also depends on K alone.
#include "router-thin.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cstdint>

namespace {

constexpr int RT_BM = 64;   // tokens per block
constexpr int RT_BN = 64;   // rows of W per block
constexpr int RT_BK = 64;   // K per step

static __device__ __forceinline__ int rt_at(const int row, const int ch) {
    return row * RT_BK + ((ch ^ (row & 7)) << 3);   // 16-byte chunks swizzled by the row (Basalt's th_at)
}

#ifdef AMPERE_MMA_AVAILABLE
static __device__ __forceinline__ void rt_cp16(void * smem, const void * gmem, const bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}

static __device__ __forceinline__ void rt_ldsm4(uint32_t (&r)[4], const void * smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}

static __device__ __forceinline__ void rt_mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint32_t rt_pack_bf16(const float lo, const float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);   // lo at the lower address
    return *(const uint32_t *) &v;
}
#endif // AMPERE_MMA_AVAILABLE

template <bool GW_BF16>
static __global__ void __launch_bounds__(128) k_router_thin(
        const float * __restrict__ x, const int64_t ldx, const uint16_t * __restrict__ w, const int N,
        float * __restrict__ y, const int64_t ldy, const void * __restrict__ gw, float * __restrict__ gy,
        const int64_t ldg, const int T, const int K) {
#ifdef AMPERE_MMA_AVAILABLE
    __shared__ __align__(16) uint16_t As[2][RT_BM * RT_BK];
    __shared__ __align__(16) uint16_t Bs[2][RT_BN * RT_BK];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t t0 = (int64_t) blockIdx.y * RT_BM;
    const int n0 = (int) blockIdx.x * RT_BN;
    const int KT = K / RT_BK;
    const bool do_gate = gw != nullptr && blockIdx.x == 0;

    // the activation: at each step, the thread's 4 columns (4*c4 .. 4*c4 + 3) of 8 tokens (xr0 + 8 i): a row of 64
    // values by 16 consecutive threads (256 bytes)
    const int xr0 = tid >> 4, c4 = tid & 15;
    float4 xv[8];
    const auto gload = [&](const int kt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = t0 + xr0 + 8*i;
            xv[i] = t < T ? __ldg((const float4 *) (x + t*ldx + (int64_t) kt*RT_BK + 4*c4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    float gacc[8] = {};
    const auto xstore = [&](const int st, const int kt) {
        if (do_gate) {
            const int64_t k = (int64_t) kt*RT_BK + 4*c4;
            float4 g;
            if constexpr (GW_BF16) {
                const uint2 u = *(const uint2 *) ((const uint16_t *) gw + k);
                g = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                                __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
            } else {
                g = __ldg((const float4 *) ((const float *) gw + k));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                gacc[i] = fmaf(xv[i].x, g.x, gacc[i]);
                gacc[i] = fmaf(xv[i].y, g.y, gacc[i]);
                gacc[i] = fmaf(xv[i].z, g.z, gacc[i]);
                gacc[i] = fmaf(xv[i].w, g.w, gacc[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint2 u;
            u.x = rt_pack_bf16(xv[i].x, xv[i].y);
            u.y = rt_pack_bf16(xv[i].z, xv[i].w);
            *(uint2 *) &As[st][rt_at(xr0 + 8*i, c4 >> 1) + (c4 & 1)*4] = u;
        }
    };
    // W: 64 rows x 8 chunks of 16 bytes per step, 4 chunks per thread
    const auto wload = [&](const int st, const int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i*128, row = id >> 3, ch = id & 7;
            const bool ok = n0 + row < N;
            rt_cp16(&Bs[st][rt_at(row, ch)], w + (ok ? (int64_t) (n0 + row)*K : 0) + (int64_t) kt*RT_BK + ch*8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const int wm = warp >> 1, wn = warp & 1;   // the warp's 32 tokens and 32 rows of the block
    float acc[2][4][4] = {};

    wload(0, 0);
    gload(0);
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int st = kt & 1;
        // As[st] was last read at step kt - 2, which every thread finished before the barrier of step kt - 1
        xstore(st, kt);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        // Bs[st ^ 1] was last read at step kt - 1, finished by every thread before this barrier
        if (kt + 1 < KT) {
            wload(st ^ 1, kt + 1);
            gload(kt + 1);
        }
        const uint16_t * a_s = As[st];
        const uint16_t * b_s = Bs[st];
#pragma unroll
        for (int kk = 0; kk < RT_BK/16; ++kk) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                rt_ldsm4(a[mt], a_s + rt_at(wm*32 + mt*16 + (lane & 15), kk*2 + (lane >> 4)));
            }
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                rt_ldsm4(b[nb], b_s + rt_at(wn*32 + nb*16 + (lane & 7) + ((lane >> 4) << 3), kk*2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    rt_mma(acc[mt][nt], a[mt], b[nt >> 1][(nt & 1)*2], b[nt >> 1][(nt & 1)*2 + 1]);
                }
            }
        }
    }

    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm*32 + mt*16 + rh*8 + g;
            if (t >= T) {
                continue;
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int n = n0 + wn*32 + nt*8 + 2*q + e;
                    if (n < N) {
                        y[t*ldy + n] = acc[mt][nt][rh*2 + e];
                    }
                }
            }
        }
    }

    if (do_gate) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = gacc[i];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            gacc[i] = v;
        }
        if (c4 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = t0 + xr0 + 8*i;
                if (t < T) {
                    gy[t*ldg] = gacc[i];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, ldx, w, N, y, ldy, gw, gy, ldg, T, K);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

} // namespace

bool ggml_cuda_router_thin_launch(const int cc, const float * x, const int64_t ldx, const void * w, const int N, float * y,
        const int64_t ldy, const void * gw, const bool gw_bf16, float * gy, const int64_t ldg, const int T, const int K,
        cudaStream_t stream) {
    const int64_t n_tiles_t = ((int64_t) T + RT_BM - 1) / RT_BM;
    if (!ampere_mma_available(cc) || K <= 0 || K % RT_BK != 0 || N < 1 || N > 1024 || T < 1 || n_tiles_t > 65535 ||
            ldx % 4 != 0 || (uintptr_t) x % 16 != 0 || (uintptr_t) w % 16 != 0 ||
            (gw != nullptr && ((uintptr_t) gw % (gw_bf16 ? 8 : 16) != 0 || gy == nullptr))) {
        return false;
    }
    const dim3 grid((unsigned) ((N + RT_BN - 1) / RT_BN), (unsigned) n_tiles_t);
    if (gw_bf16) {
        k_router_thin<true><<<grid, 128, 0, stream>>>(x, ldx, (const uint16_t *) w, N, y, ldy, gw, gy, ldg, T, K);
    } else {
        k_router_thin<false><<<grid, 128, 0, stream>>>(x, ldx, (const uint16_t *) w, N, y, ldy, gw, gy, ldg, T, K);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
