// A BF16 matrix of few, long rows times a few vectors (the 256 x 6656 projection of DFlash2's selector on Muse Glimmer). mul_mat_f
// gives 32 rows to a block: 8 blocks, a tenth of an RTX 3090, 25 us. Here the columns are cut too: a block takes 16 rows and 1,344
// columns, writes its sums apart, and the last block of 16 rows to finish adds them in the order of the columns (the same bits at every
// run), in the same launch.
#include "mm-few.cuh"
#if defined(GGML_USE_MUSA)
bool ggml_cuda_mul_mat_few(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
#elif defined(GGML_USE_HIP)
#include <cstdlib>
// A BF16 matrix stored by rows times up to 16 vectors, on RDNA3: v_wmma_f32_16x16x16_bf16. A block takes 16 rows, its NW waves the columns in turn by 64.
// Element (row, token) of a product lies in register row / 2, lane token + 16 (row % 2); a lane holds the 16 columns of its row (lane % 16).
typedef short  mb_v16 __attribute__((vector_size(32)));
typedef float  mb_v8f __attribute__((ext_vector_type(8)));
template <int NW> static __global__ void __launch_bounds__(NW * 32) mul_mat_bf16_rows(const uint16_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, const int K, const int T,
        const int64_t ldy, const int64_t ldd) {
    __shared__ float part[NW][8][32];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, half = lane >> 4, i16 = lane & 15;
    const uint16_t * xr = x + (int64_t) (blockIdx.x * 16 + i16) * K;
    const float    * yr = y + (int64_t) (i16 < T ? i16 : 0) * ldy;
    mb_v8f c = 0.0f;
    for (int k0 = wave * 64; k0 < K; k0 += NW * 64) {
        uint4 a[8]; float4 b[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = reinterpret_cast<const uint4 *>(xr + k0)[j];
#pragma unroll
        for (int j = 0; j < 8; ++j) { const float4 * p = reinterpret_cast<const float4 *>(yr + k0) + 2 * j; b[j][0] = p[0]; b[j][1] = p[1]; }
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const auto r   = [](const float v) { const uint32_t u = __float_as_uint(v); return u + 0x7fffu + ((u >> 16) & 1u); };   // to nearest, ties to even, in the high half
            const auto two = [&](const float p, const float q) { return (r(p) >> 16) | (r(q) & 0xffff0000u); };
            uint4 va[2] = { a[j], a[j + 1] }, vb[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) vb[h] = make_uint4(two(b[j + h][0].x, b[j + h][0].y), two(b[j + h][0].z, b[j + h][0].w), two(b[j + h][1].x, b[j + h][1].y), two(b[j + h][1].z, b[j + h][1].w));
#if defined(RDNA3)
            c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(*reinterpret_cast<const mb_v16 *>(va), *reinterpret_cast<const mb_v16 *>(vb), c);
#endif
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) part[wave][r][lane] = c[r];
    __syncthreads();
    if (wave || i16 >= T) return;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) s += part[w][r][lane];
        dst[(int64_t) i16 * ldd + blockIdx.x * 16 + 2 * r + half] = s;
    }
}

// every BF16 matrix of long rows by 2 to 16 vectors (DFlash2's convolutions and selector): 6,656 x 1,664 by 16 on a 7900 XT, 73 us in hipBLAS and a
// conversion around it, 37 here. GGML_CUDA_MM_FEW=0: hipBLAS
bool ggml_cuda_mul_mat_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t K = src0->ne[0], R = src0->ne[1], T = src1->ne[1];
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MM_FEW"); return !e || atoi(e) != 0; }();
    if (!on || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc) || src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            K < 2048 || K > 65536 || K % 64 != 0 || R % 16 != 0 || T < 2 || T > 16 || src0->ne[2]*src0->ne[3]*src1->ne[2]*src1->ne[3] != 1 || !ggml_is_contiguous(src0) ||
            src1->nb[0] != 4 || dst->nb[0] != 4 || src1->nb[1] % 16 != 0 || (uintptr_t) src1->data % 16 != 0 || (uintptr_t) src0->data % 16 != 0) {
        return false;
    }
    mul_mat_bf16_rows<8><<<(unsigned) (R/16), 8*32, 0, ctx.stream()>>>((const uint16_t *) src0->data, (const float *) src1->data, (float *) dst->data, (int) K, (int) T,
            (int64_t) (src1->nb[1]/4), (int64_t) (dst->nb[1]/4));
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#else
#include <algorithm>
#include <cstdlib>

static constexpr int MF_W = 21, MF_COLS = MF_W*64, MF_ROWS = 512, MF_PARTS = 7, MF_T = 16, MF_PAD = 34;   // warps, columns of a block; the most rows, parts, vectors

// N8: 8 vectors at a time
template <int N8> static __global__ void __launch_bounds__(MF_W*32, 1) mul_mat_few(const uint32_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        float * __restrict__ sums, int * __restrict__ count, const int K, const int T, const int ldy, const int ldd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap();
#else
    __shared__ uint32_t sa[MF_W][16][MF_PAD];   // two columns a word, two words of padding against conflicts
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, parts = gridDim.y, row0 = blockIdx.x*16;
    const int col = blockIdx.y*MF_COLS + warp*64;
    float c[N8][4] = {};
    if (col < K) {
        uint32_t a[16];
        float2   b[N8][8];   // a thread's own pairs: its row of every 8 vectors, 8 columns apart
#pragma unroll
        for (int i = 0; i < 16; ++i) a[i] = x[((int64_t) (row0 + i)*K + col)/2 + lane];
#pragma unroll
        for (int n = 0; n < N8; ++n) {
            const float * v = y + (int64_t) min(8*n + g, T - 1)*ldy + col + 2*q;
#pragma unroll
            for (int j = 0; j < 8; ++j) b[n][j] = *(const float2 *) (v + 8*j);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) sa[warp][i][lane] = a[i];
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t a0 = sa[warp][g][8*k + q], a1 = sa[warp][g + 8][8*k + q], a2 = sa[warp][g][8*k + 4 + q], a3 = sa[warp][g + 8][8*k + 4 + q];
#pragma unroll
            for (int n = 0; n < N8; ++n) {
                const __nv_bfloat162 v0 = __floats2bfloat162_rn(b[n][2*k].x, b[n][2*k].y), v1 = __floats2bfloat162_rn(b[n][2*k + 1].x, b[n][2*k + 1].y);
                const uint32_t b0 = *(const uint32_t *) &v0, b1 = *(const uint32_t *) &v1;
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c[n][0]), "+f"(c[n][1]), "+f"(c[n][2]), "+f"(c[n][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }
    __syncthreads();
    // the warps' sums, then the parts'
    float (* const sc)[N8*4][32] = (float (*)[N8*4][32]) sa;
    static_assert(N8*4 <= 16, "the warps' sums in the place of the rows");
#pragma unroll
    for (int n = 0; n < N8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[warp][4*n + i][lane] = c[n][i];
    }
    __syncthreads();
    const int slot = threadIdx.x;   // [n][i][lane], the first 128 N8 threads
    float * const mine = sums + (int64_t) row0*MF_T*MF_PARTS;
    if (slot < N8*128) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < MF_W; ++w) s += sc[w][slot >> 5][lane];
        mine[blockIdx.y*256 + slot] = s;
    }
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (threadIdx.x == 0) {
        last = atomicAdd(count + blockIdx.x, 1) == parts - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    if (threadIdx.x == 0) {
        count[blockIdx.x] = 0;
    }
    if (slot < N8*128) {
        const int n = slot >> 7, i = slot >> 5 & 3, t = 8*n + 2*q + (i & 1), r = row0 + g + (i >> 1)*8;
        float s = 0.0f;
        for (int p = 0; p < parts; ++p) s += __ldcg(mine + p*256 + slot);
        if (t < T) {
            dst[(int64_t) t*ldd + r] = s;
        }
    }
#endif
}

bool ggml_cuda_mul_mat_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t K = src0->ne[0], R = src0->ne[1], T = src1->ne[1];
    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || K < 2*MF_COLS || K > MF_PARTS*MF_COLS || K % 64 != 0 || R > MF_ROWS || R % 16 != 0 || T < 2 || T > MF_T ||
            src0->ne[2]*src0->ne[3]*src1->ne[2]*src1->ne[3] != 1 || !ggml_is_contiguous(src0) || src1->nb[0] != 4 || dst->nb[0] != 4 || src1->nb[1] % 8 != 0 ||
            (uintptr_t) src1->data % 8 != 0 || (uintptr_t) src0->data % 4 != 0) {
        return false;
    }
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MM_FEW"); return !e || atoi(e) != 0; }();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!on || !GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    if (ctx.mm_few_buf == nullptr) {   // the parts' sums, then the counters, at 0 between two launches
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
        const size_t n_sums = sizeof(float)*MF_ROWS*MF_T*MF_PARTS, n_count = sizeof(int)*(MF_ROWS/16);
        if (cap != cudaStreamCaptureStatusNone) {
            return false;
        }
        if (cudaMalloc(&ctx.mm_few_buf, n_sums + n_count) != cudaSuccess) {
            (void) cudaGetLastError();
            ctx.mm_few_buf = nullptr;
            return false;
        }
        CUDA_CHECK(cudaMemsetAsync(ctx.mm_few_buf, 0, n_sums + n_count, stream));
    }
    float * sums  = (float *) ctx.mm_few_buf;
    int   * count = (int *) (sums + MF_ROWS*MF_T*MF_PARTS);
    const dim3 grid(R/16, (K + MF_COLS - 1)/MF_COLS);
    if (T <= 8) {
        mul_mat_few<1><<<grid, MF_W*32, 0, stream>>>((const uint32_t *) src0->data, (const float *) src1->data, (float *) dst->data, sums, count, K, T, src1->nb[1]/4, dst->nb[1]/4);
    } else {
        mul_mat_few<2><<<grid, MF_W*32, 0, stream>>>((const uint32_t *) src0->data, (const float *) src1->data, (float *) dst->data, sums, count, K, T, src1->nb[1]/4, dst->nb[1]/4);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif
