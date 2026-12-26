// A prompt batch's 2D Q8_0 product with mul_mat_q's layout of the computation (a warp = 16 weight rows x the tile's 128 tokens,
// the weight fragment loaded once per 32 columns) and its arithmetic (the same sums in the same order: the same bits), on the
// load pipeline of Basalt's gemm for Ampere (two-stage cp.async, swizzled rows of 128 bytes, ldmatrix, grouped tile order).
// Basalt: MIT License, Copyright (c) Jesus Gulfo.
// The weight and the quantized activation are first copied to planes (codes [rows][K], scales [K / 32][rows]): the weight a
// slice of rows at a time into 4 MiB kept by the context, the activation quantized straight to planes in the place of
// mul_mat_q's blocks (the same bytes of the scratch).
#include "dense-kx.cuh"
#include "mmq.cuh"
#include <algorithm>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {
constexpr int BK = 128, ST = 2, BR = 128, BT = 128, NT = 256;
struct Args {
    const int8_t * act; const int8_t * w; const float * a_scale; const half * w_scale; float * dst;
    int64_t ld; int rows, ntok, tok_tiles, row_tiles, k_tiles, w_cols, a_sc_ld, w_sc_ld;
};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned su(const void * p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm2(unsigned & r0, unsigned & r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm4(unsigned & r0, unsigned & r1, unsigned & r2, unsigned & r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int & c0, int & c1, int & c2, int & c3, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }
__device__ __forceinline__ void cp16_z(void * dst, const void * src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
constexpr int smem_bytes() { return ST * (BT + BR) * BK + ST * 4 * BT * 4 + ST * 4 * BR * 2; }

__global__ __launch_bounds__(NT, 1) void kx_kernel(const Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char * act = raw;
    unsigned char * wt  = raw + ST * BT * BK;
    float  * asc = reinterpret_cast<float *>(wt + ST * BR * BK);
    half * wsc = reinterpret_cast<half *>(asc + ST * 4 * BT);

    constexpr int G = 4;
    const int gsz = G * p.tok_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg  = (grp + 1) * G <= p.row_tiles ? G : (p.row_tiles - grp * G);
    const int rt  = grp * G + rem % rg;
    const int tt  = rem / rg;
    const int row0 = rt * BR, tok0 = tt * BT;

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // A (16 weight rows x 32 codes, x4) and B (8 tokens x 32 codes, x2) fragment addresses, C at (row g / g + 8, token c2 / c2 + 1)
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int wrow = warp * 16;

    auto issue_stage = [&](int kt) {
        const int st = kt & 1;
        unsigned char * as_st = act + st * BT * BK;
        unsigned char * ws_st = wt + st * BR * BK;
        const int k_base = kt * BK;
#pragma unroll
        for (int it = 0; it < BT * 8 / NT; ++it) {
            const int idx = tid + it * NT, r = idx >> 3, c = (idx & 7) << 4;
            const bool ok = tok0 + r < p.ntok;
            cp16_z(as_st + sw(r, c), ok ? p.act + (int64_t) (tok0 + r) * p.w_cols + k_base + c : p.act, ok);
        }
#pragma unroll
        for (int it = 0; it < BR * 8 / NT; ++it) {
            const int idx = tid + it * NT, r = idx >> 3, c = (idx & 7) << 4;
            const bool ok = row0 + r < p.rows;
            cp16_z(ws_st + sw(r, c), ok ? p.w + (int64_t) (row0 + r) * p.w_cols + k_base + c : p.w, ok);
        }
        const int kb = kt * 4;
        if (tid < 4 * BT / 4) {      // act scales: 4 k-steps x BT floats, 16 bytes a copy (the planes pad to 128 tokens)
            const int ks = tid / (BT / 4), q = tid % (BT / 4);
            cp16_z(asc + st * 4 * BT + ks * BT + q * 4, p.a_scale + (int64_t) (kb + ks) * p.a_sc_ld + tok0 + q * 4, true);
        }
        if (tid < 4 * BR / 8) {      // weight scales: 4 k-steps x BR halves
            const int ks = tid / (BR / 8), q = tid % (BR / 8);
            cp16_z(wsc + st * 4 * BR + ks * BR + q * 8, p.w_scale + (int64_t) (kb + ks) * p.w_sc_ld + row0 + q * 8, true);
        }
        cp_commit();
    };

    float acc[BT / 8][4] = {};
    issue_stage(0);
    for (int kt = 0; kt < p.k_tiles; ++kt) {
        if (kt + 1 < p.k_tiles) {
            issue_stage(kt + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const int st = kt & 1;
        const unsigned char * as = act + st * BT * BK;
        const unsigned char * ws = wt + st * BR * BK;
        const float  * a_sc = asc + st * 4 * BT;
        const half * w_sc = wsc + st * 4 * BR;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned a0, a1, a2, a3;
            ldsm4(a0, a1, a2, a3, su(ws + sw(wrow + a_row, ks * 32 + a_col)));
            const float da0 = __half2float(w_sc[ks * BR + wrow + g]), da1 = __half2float(w_sc[ks * BR + wrow + g + 8]);
#pragma unroll
            for (int j = 0; j < BT / 8; ++j) {
                unsigned b0, b1;
                ldsm2(b0, b1, su(as + sw(j * 8 + b_row, ks * 32 + b_col)));
                const float2 db = *reinterpret_cast<const float2 *>(a_sc + ks * BT + j * 8 + c2);
                int c0, c1, c2i, c3;
                mma_s8(c0, c1, c2i, c3, a0, a1, a2, a3, b0, b1);
                acc[j][0] += (float) c0  * da0 * db.x;
                acc[j][1] += (float) c1  * da0 * db.y;
                acc[j][2] += (float) c2i * da1 * db.x;
                acc[j][3] += (float) c3  * da1 * db.y;
            }
        }
        if (kt + 1 < p.k_tiles) __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < BT / 8; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int tk = tok0 + j * 8 + c2 + e;
            if (tk >= p.ntok) continue;
            float * o = p.dst + (int64_t) tk * p.ld + row0 + wrow + g;
            if (row0 + wrow + g < p.rows)     o[0] = acc[j][e];
            if (row0 + wrow + g + 8 < p.rows) o[8] = acc[j][2 + e];
        }
    }
}
#else
__global__ void kx_kernel(const Args p) { GGML_UNUSED(p); }
constexpr int smem_bytes() { return ST * (BT + BR) * BK + ST * 4 * BT * 4 + ST * 4 * BR * 2; }
#endif

// the weight's planes: a thread a Q8_0 block
__global__ void kx_w_planes(const char * __restrict__ x, const int64_t row_blocks, const int rows, const int nkb, int8_t * __restrict__ w,
        const int64_t K, half * __restrict__ ws, const int w_sc_ld) {
    const int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int64_t row = idx / nkb;
    const int kb = (int) (idx % nkb);
    if (row >= rows) {
        return;
    }
    const uint16_t * b = (const uint16_t *) (x + (row * row_blocks + kb) * (int64_t) sizeof(block_q8_0));
    uint16_t v[17];
#pragma unroll
    for (int i = 0; i < 17; i++) {
        v[i] = b[i];
    }
    ((uint16_t *) ws)[(int64_t) kb * w_sc_ld + row] = v[0];
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        o[i] = (uint32_t) v[1 + 2 * i] | ((uint32_t) v[2 + 2 * i] << 16);
    }
    uint4 * d = (uint4 *) (w + row * K + kb * 32);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]);
    d[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// the same planes from a hyper-connection down matrix in tiles (hc-tiles.cuh; q, s: the slice's first tile, a multiple of 16 rows):
// a thread a block of the rows j and j + 8 of a tile, whose codes share their words
__global__ void kx_w_planes_tiles(const uint4 * __restrict__ q, const half * __restrict__ s, const int rows, const int nkb,
        int8_t * __restrict__ w, const int64_t K, half * __restrict__ ws, const int w_sc_ld) {
    const int idx = (int) (blockIdx.x * 256 + threadIdx.x);
    const int kb = idx % nkb, p = idx / nkb, r = p >> 3, j = p & 7;   // neighbouring threads: neighbouring blocks
    if (16*r >= rows) {
        return;
    }
    const size_t b = (size_t) r*nkb + kb;
    uint32_t v[4][4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
        const uint4 x = q[b*32 + 4*j + t];
        v[t][0] = x.x; v[t][1] = x.y; v[t][2] = x.z; v[t][3] = x.w;
    }
    const int row = 16*r + j;
    ws[(int64_t) kb * w_sc_ld + row]     = s[b*16 + j];
    ws[(int64_t) kb * w_sc_ld + row + 8] = s[b*16 + j + 8];
#pragma unroll
    for (int h = 0; h < 2; h++) {   // the block's halves: codes 16h .. 16h + 15
        uint32_t lo[4], hi[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t a = v[2*(k & 1)][2*h + (k >> 1)], d = v[2*(k & 1) + 1][2*h + (k >> 1)];
            lo[k] = (a & 0x0000ffffu) | (d << 16);
            hi[k] = (a >> 16) | (d & 0xffff0000u);
        }
        ((uint4 *) (w + row * K + kb * 32))[h]       = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        ((uint4 *) (w + (row + 8) * K + kb * 32))[h] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    }
}

// the activation's planes straight from its floats: quantize_mmq_q8_1's arithmetic (D4: a scale per 32 values), the same codes and
// scales; codes [T][K], scales [K / 32][ld]
__global__ void kx_a_quant(const float * __restrict__ x, const int64_t s01, const int64_t K, int8_t * __restrict__ act,
        float * __restrict__ as, const int64_t ld) {
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= K) {
        return;
    }
    const int64_t t = blockIdx.x;
    const float4 xi = ((const float4 *) x)[(t * s01 + i0) / 4];
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }
    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = 1.0f / d_inv;
    *(char4 *) (act + t * K + i0) = q;
    if (i0 % 32 == 0) {
        as[(i0 / 32) * ld + t] = d;
    }
}

constexpr size_t KX_SLICE = 4u << 20;   // the weight's planes, a slice of rows at a time
}

bool ggml_cuda_dense_kx_ready(ggml_backend_cuda_context & ctx) {
    if (ctx.kx_slice == nullptr && !ctx.kx_failed) {
        if (cudaMalloc(&ctx.kx_slice, KX_SLICE) != cudaSuccess) {
            (void) cudaGetLastError();
            ctx.kx_slice  = nullptr;
            ctx.kx_failed = true;
            GGML_LOG_WARN("%s: no %zu bytes for the weight's slice, the former kernel stays\n", __func__, KX_SLICE);
            return false;
        }
        CUDA_CHECK(cudaFuncSetAttribute(kx_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes()));
    }
    return ctx.kx_slice != nullptr;
}

static int64_t kx_a_ld(int64_t T) { return (T + 3) & ~(int64_t) 3; }
int64_t ggml_cuda_dense_kx_act_ld(int64_t T) { return kx_a_ld(T); }

// the activation's planes: bytes (codes, scales, the last tile's read past the last token)
size_t ggml_cuda_dense_kx_act_bytes(int64_t K, int64_t T) {
    return (size_t) (T * K + (K / 32) * kx_a_ld(T) * 4 + 128 * 4);
}

// rows of a weight slice for K columns (0: the slice is too small)
static int64_t kx_slice_rows(int64_t K) {
    return (int64_t) ((KX_SLICE - 64) / (size_t) (K + K / 16)) & ~(int64_t) 127;
}

bool ggml_cuda_dense_kx_fits(int64_t K) { return kx_slice_rows(K) >= 128; }

void ggml_cuda_dense_kx_quantize(const float * x, int64_t s01, char * planes, int64_t K, int64_t T, cudaStream_t stream) {
    const dim3 grid((unsigned) T, (unsigned) ((K + 511) / 512), 1);
    kx_a_quant<<<grid, 128, 0, stream>>>(x, s01, K, (int8_t *) planes, (float *) (planes + T * K), kx_a_ld(T));
}

void ggml_cuda_dense_kx(ggml_backend_cuda_context & ctx, const char * x, int64_t row_blocks, const char * planes, float * dst,
        int64_t K, int64_t rows, int64_t T, int64_t dst_ld, cudaStream_t stream, const bool tiles) {
    const int nkb = (int) (K / 32);
    const int64_t rs = kx_slice_rows(K);
    char * w_pl = (char *) ctx.kx_slice;
    half * w_sc = (half *) (w_pl + rs * K);
    for (int64_t r0 = 0; r0 < rows; r0 += rs) {
        const int64_t nr = std::min(rs, rows - r0);
        if (tiles) {
            kx_w_planes_tiles<<<(unsigned) ((nr/2 * nkb + 255) / 256), 256, 0, stream>>>((const uint4 *) (x + r0 * K), (const half *) (x + rows * K) + r0 * nkb,
                (int) nr, nkb, (int8_t *) w_pl, K, w_sc, (int) rs);
        } else
        kx_w_planes<<<(unsigned) ((nr * nkb + 255) / 256), 256, 0, stream>>>(x + r0 * row_blocks * (int64_t) sizeof(block_q8_0), row_blocks, (int) nr, nkb,
            (int8_t *) w_pl, K, w_sc, (int) rs);
        Args p{};
        p.act = (const int8_t *) planes; p.w = (const int8_t *) w_pl; p.a_scale = (const float *) (planes + T * K); p.w_scale = w_sc;
        p.dst = dst + r0; p.ld = dst_ld;
        p.rows = (int) nr; p.ntok = (int) T; p.tok_tiles = (int) ((T + BT - 1) / BT); p.row_tiles = (int) ((nr + BR - 1) / BR);
        p.k_tiles = (int) (K / BK); p.w_cols = (int) K; p.a_sc_ld = (int) kx_a_ld(T); p.w_sc_ld = (int) rs;
        kx_kernel<<<p.tok_tiles * p.row_tiles, NT, smem_bytes(), stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
