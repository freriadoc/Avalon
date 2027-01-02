#include "common.cuh"
#include "lightning-indexer.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"

// the mask of key i_kv for token i_batch: a row of the dense F16 mask, or from the positions (cpos, ggml_lightning_indexer_pos)
static __device__ __forceinline__ float li_mask(const half * m_row, const int32_t * cpos, const int32_t * tpos,
        const int64_t i_batch, const int64_t i_kv) {
    if (cpos) {
        const int32_t p = cpos[i_kv];
        return p >= 0 && p <= tpos[i_batch] ? 0.0f : -INFINITY;
    }
    return __half2float(m_row[i_kv]);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(TURING_MMA_AVAILABLE)

typedef union {
    int2 i2;
    half2 h2[2];
} half4;

// TODO add support for AMD cards via rocWMMA
#include <mma.h>
namespace wmma = nvcuda::wmma;

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_wmma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, const int32_t * __restrict__ k_idx, const int32_t * __restrict__ n_live,
        const int32_t * __restrict__ cpos, const int32_t * __restrict__ tpos
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int HEADS_PER_INNER_LOOP = 8;
    constexpr int K_EMBD_PER_INNER_LOOP = 16;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each block processes K_VECS_PER_BLOCK K vectors
    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load weights and first Q tile to shared memory

    __shared__ float w_shared[N_HEAD];
    __shared__ int2  q_shared_h[HEADS_PER_INNER_LOOP][N_EMBD_PADDED / 4];

    if (tid < N_HEAD) {
        w_shared[tid] = w_base[tid];
    }

    // total number of half4 elements in HEADS_PER_INNER_LOOP x N_EMBD Q tile
    constexpr int N_Q_TILE = HEADS_PER_INNER_LOOP * (N_EMBD / 4);
    // number of registers needed in each thread to store Q tile in thread block
    constexpr int N_Q_NEXT = (N_Q_TILE + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

#pragma unroll
    for (int i_q = tid; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
        const int i_head = i_q / (N_EMBD / 4);
        const int i_embd = i_q % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        half4 q_packed;
        q_packed.h2[0] = __float22half2_rn(make_float2(q.x, q.y));
        q_packed.h2[1] = __float22half2_rn(make_float2(q.z, q.w));
        q_shared_h[i_head][i_embd] = q_packed.i2;
    }

    // phase 2 - load (and dequantize if needed) K to shared mem

    __shared__ half2 k_shared_h[K_VECS_PER_BLOCK][N_EMBD_PADDED / 4][2];

    constexpr int n_k = K_VECS_PER_BLOCK * (N_EMBD / 4);

    if constexpr (TYPE_K == GGML_TYPE_F16) {
#pragma unroll
        for (int i_k = tid; i_k < n_k; i_k += THREADS_PER_BLOCK) {
            const int i_k_vec = i_k / (N_EMBD / 4);
            const int i_embd = i_k % (N_EMBD / 4);
            const int i_kv = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_base = (const int2 *) ((const char *) K + (k_idx ? (int64_t) k_idx[i_kv] : (int64_t) i_kv)*nbk2 + i_stream*nbk3);
                *(int2*) &k_shared_h[i_k_vec][i_embd] = k_base[i_embd];
            } else {
                *(int2*) &k_shared_h[i_k_vec][i_embd] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
#pragma unroll
        for (int i_k = tid; i_k < n_k; i_k += THREADS_PER_BLOCK) {
            const int i_k_vec = i_k / (N_EMBD / 4);
            const int i_embd = i_k % (N_EMBD / 4);
            const int i_kv = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + (k_idx ? (int64_t) k_idx[i_kv] : (int64_t) i_kv)*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_shared_h[i_k_vec][i_embd][0], i_embd * 4);
            } else {
                *(int2*) &k_shared_h[i_k_vec][i_embd] = make_int2(0, 0);
            }
        }
    }

    __syncthreads();

    // phase 3 - calculate lightning indexer scores

    __shared__ float qk_shared[WARPS_PER_BLOCK][HEADS_PER_INNER_LOOP][K_VECS_PER_BLOCK];

    // load K fragment
    wmma::fragment<wmma::matrix_b, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, half, wmma::col_major> frag_k;
    wmma::load_matrix_sync(frag_k, (half*) &k_shared_h[0][i_warp * K_EMBD_PER_INNER_LOOP / 4], N_EMBD_PADDED);

    float score_k = 0.0f;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += HEADS_PER_INNER_LOOP) {
        const int i_head_next = i_head_0 + HEADS_PER_INNER_LOOP;

        // we don't use accumulator for anything, fill it with zeros
        wmma::fragment<wmma::accumulator, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, float> frag_acc;
        wmma::fill_fragment(frag_acc, 0.0f);

        // load Q fragment
        wmma::fragment<wmma::matrix_a, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, half, wmma::row_major> frag_q;
        wmma::load_matrix_sync(frag_q, (half*) &q_shared_h[0][i_warp * K_EMBD_PER_INNER_LOOP / 4], N_EMBD_PADDED);

        // preload next Q tile to registers during matrix multiplication
        float4 q_next[N_Q_NEXT];

        if (i_head_next < N_HEAD) {
#pragma unroll
            for (int i_q = tid, i_q_next = 0; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
                const int i_head = i_head_next + i_q / (N_EMBD / 4);
                const int i_embd =               i_q % (N_EMBD / 4);
                q_next[i_q_next++] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
            }
        }

        // perform matrix multiplication
        wmma::mma_sync(frag_acc, frag_q, frag_k, frag_acc);
        wmma::store_matrix_sync((float*) &qk_shared[i_warp][0][0], frag_acc, K_VECS_PER_BLOCK, wmma::mem_row_major);

        // make sure all threads finished using q_shared_h so we can store next tile
        __syncthreads();

        // write preloaded Q tile to shared memory
        if (i_head_next < N_HEAD) {
#pragma unroll
            for (int i_q = tid, i_q_next = 0; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
                const int i_head = i_q / (N_EMBD / 4);
                const int i_embd = i_q % (N_EMBD / 4);
                half4 q_packed;
                q_packed.h2[0] = __float22half2_rn(make_float2(q_next[i_q_next].x, q_next[i_q_next].y));
                q_packed.h2[1] = __float22half2_rn(make_float2(q_next[i_q_next].z, q_next[i_q_next].w));
                q_shared_h[i_head][i_embd] = q_packed.i2;
                ++i_q_next;
            }
        }

        // accumulate QK multiplication results from all block warps
        // (there are 256 threads in block and 256 matmul outputs)
        // TODO it will break if WARP_SIZE is not 32
        const int h = tid / K_VECS_PER_BLOCK;
        const int k = tid % K_VECS_PER_BLOCK;
        const float w_val = w_shared[i_head_0 + h];

        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            sum += qk_shared[w][h][k];
        }

        // ReLU, weight
        sum = sum > 0.0f ? sum : 0.0f;
        sum *= w_val;

        // wait until qk_shared[0] is no longer used
        __syncthreads();

        // reuse qk_shared[0] for storing partial results
        qk_shared[0][h][k] = sum;

        // wait until all threads write their results
        __syncthreads();

        // accumulate result over heads
        if (tid < K_VECS_PER_BLOCK) {
#pragma unroll
            for (int i_head = 0; i_head < HEADS_PER_INNER_LOOP; ++i_head) {
                score_k += qk_shared[0][i_head][tid];
            }
        }

        // make sure all threads finished using qk_shared
        __syncthreads();
    }

    // phase 4 - store output to VRAM

    if (tid < K_VECS_PER_BLOCK) {
        const int i_kv = start_kv + tid;
        if (i_kv < n_kv) {
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_k + li_mask(m_base, cpos, tpos, i_batch, i_kv);
        }
    }
}

#else // defined(TURING_MMA_AVAILABLE)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_wmma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, const int32_t * __restrict__ k_idx, const int32_t * __restrict__ n_live,
        const int32_t * __restrict__ cpos, const int32_t * __restrict__ tpos
    ) {
    GGML_UNUSED_VARS(Q, K, W, M, dst,
        n_stream, n_batch, n_kv,
        nb1, nb2, nb3,
        nbq1, nbq2, nbq3,
        nbk1, nbk2, nbk3,
        nbw1, nbw2, nbw3,
        nem3, k_idx, n_live, cpos, tpos);
    NO_DEVICE_CODE;
}

#endif // defined(TURING_MMA_AVAILABLE)
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// NVIDIA from Ampere on (GGML_CUDA_INDEXER_F16=1, off by default): lightning_indexer_kernel_f16 on the FP16 tensor cores
// (mma m16n8k16, FP32 accumulators): the same block (32 tokens against up to 1024 keys, 128 keys a pass on 8 warps, a
// warp 16 keys), the same staging of the queries as FP16 in shared memory, the keys read as FP16 fragments from memory,
// the same epilogue (ReLU, the heads' weights summed in head order, the mask added as the scores are written by rows).
// The tile kernel scores on the FP32 cores (5090, a slice of ~3 800 tokens: 0.76 ms)
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define LIGHTNING_INDEXER_NV_TOK  32
#define LIGHTNING_INDEXER_NV_KEYS 1024

template <bool K16, bool POS>
static __global__ void __launch_bounds__(256) lightning_indexer_kernel_f16_nv(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        const int64_t n_batch, const int64_t n_kv,
        const size_t nb1, const size_t nb3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk2, const size_t nbk3,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3,
        const int64_t nem3, const int32_t * __restrict__ k_idx,
        const int32_t * __restrict__ cpos, const int32_t * __restrict__ tpos) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NH = 4, QLD = 136, TOK = 32, KT = 128, KP = 8;
    // dynamic shared memory (51 712 bytes, past the static 48 KiB): the queries, then the pass's scores
    extern __shared__ __align__(16) unsigned char li_dyn[];
    half * qs = (half *) li_dyn;
    float (*sc)[KT + 4] = (float (*)[KT + 4]) (li_dyn + NH*TOK*QLD*sizeof(half));
    __shared__ float ws[NH][TOK];
    __shared__ int vis;
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp*32 + lane;
    const int g = lane >> 2, tig = lane & 3;
    const int64_t start_kv = (int64_t) blockIdx.x*(KP*KT), start_batch = (int64_t) blockIdx.y*TOK;
    const int i_stream = blockIdx.z;

    // the queries: row h*TOK + token, 32 values a thread, 64 rows a pass
#pragma unroll
    for (int p = 0; p < NH*TOK/64; p++) {
        const int row = (tid >> 2) + 64*p, qd = (tid & 3)*32, h = row / TOK, r = row % TOK;
        uint32_t hw[16];
#pragma unroll
        for (int q = 0; q < 8; q++) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + h*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + (qd + 4*q)*sizeof(float));
            }
            const half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
            hw[2*q] = *(const uint32_t *) &a; hw[2*q + 1] = *(const uint32_t *) &b;
        }
        uint4 * d = (uint4 *) (qs + row*QLD + qd);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            d[q] = make_uint4(hw[4*q], hw[4*q + 1], hw[4*q + 2], hw[4*q + 3]);
        }
    }
    if (tid < NH*TOK) {
        const int wh = tid / TOK, wr = tid % TOK;
        ws[wh][wr] = start_batch + wr < n_batch ?
            ((const float *) ((const char *) W + (start_batch + wr)*nbw1 + i_stream*nbw3))[wh] : 0.0f;
    }
    if (tid == 0) {
        vis = 0;
    }
    __syncthreads();

    const int o_r = tid >> 3, o_c = (tid & 7)*16;
    const int64_t o_batch = start_batch + o_r;
    const half * m_row = POS ? nullptr : (const half *) ((const char *) M + o_batch*nbm1 + (i_stream % nem3)*nbm3);
    const int32_t o_pos = POS && o_batch < n_batch ? tpos[o_batch] : -1;
    float * d_row = (float *) ((char *) dst + o_batch*nb1 + i_stream*nb3);
#pragma unroll 1
    for (int kp = 0; kp < KP; kp++) {
        const int64_t base = start_kv + kp*KT;
        if (base >= n_kv) {
            break;
        }
        const bool whole = o_batch < n_batch && base + o_c + 16 <= n_kv;
        float mk[16];
        if constexpr (POS) {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const int32_t p = base + o_c + j < n_kv ? cpos[base + o_c + j] : -1;
                mk[j] = p >= 0 && p <= o_pos ? 0.0f : -INFINITY;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                mk[j] = o_batch < n_batch && base + o_c + j < n_kv ? __half2float(m_row[base + o_c + j]) : -INFINITY;
            }
        }
        {
            bool any = false;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                any = any || mk[j] > -INFINITY;
            }
            if (any) {
                vis = kp + 1;
            }
        }
        __syncthreads();
        const bool scored = vis == kp + 1;
        if (scored) {
            // B: the warp's 16 keys as two tiles of 8 (key 16 warp + 8 n + g), K = 128 in 8 steps of 16
            uint32_t kf[2][8][2];
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const int64_t i_kv = base + 16*warp + 8*n + g;
                const bool live = i_kv < n_kv;
                const char * k_row = K + (live ? (k_idx ? (int64_t) k_idx[i_kv] : i_kv) : 0)*nbk2 + i_stream*nbk3;
#pragma unroll
                for (int ks = 0; ks < 8; ks++) {
#pragma unroll
                    for (int hf = 0; hf < 2; hf++) {
                        const int kk = 16*ks + 8*hf + 2*tig;
                        uint32_t u = 0;
                        if (live) {
                            if constexpr (K16) {
                                u = *(const uint32_t *) ((const half *) k_row + kk);
                            } else {
                                const float2 v = *(const float2 *) ((const float *) k_row + kk);
                                const half2 hh = __floats2half2_rn(v.x, v.y);
                                u = *(const uint32_t *) &hh;
                            }
                        }
                        kf[n][ks][hf] = u;
                    }
                }
            }
#pragma unroll
            for (int gg = 0; gg < TOK/16; gg++) {
                float acc[NH][2][4];
#pragma unroll
                for (int h = 0; h < NH; h++)
#pragma unroll
                    for (int n = 0; n < 2; n++)
#pragma unroll
                        for (int q = 0; q < 4; q++) acc[h][n][q] = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 8; ks++) {
#pragma unroll
                    for (int h = 0; h < NH; h++) {
                        const uint32_t * ar0 = (const uint32_t *) (qs + (h*TOK + 16*gg + g)*QLD + 16*ks) + tig;
                        const uint32_t * ar1 = (const uint32_t *) (qs + (h*TOK + 16*gg + g + 8)*QLD + 16*ks) + tig;
                        const uint32_t A0 = ar0[0], A1 = ar1[0], A2 = ar0[4], A3 = ar1[4];
#pragma unroll
                        for (int n = 0; n < 2; n++) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(acc[h][n][0]), "+f"(acc[h][n][1]), "+f"(acc[h][n][2]), "+f"(acc[h][n][3])
                                : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(kf[n][ks][0]), "r"(kf[n][ks][1]));
                        }
                    }
                }
                // element q of acc[h][n]: token 16 gg + g + 8 (q >> 1), key 16 warp + 8 n + 2 tig + (q & 1)
#pragma unroll
                for (int n = 0; n < 2; n++)
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const int tk = 16*gg + g + 8*(q >> 1);
                        float score = 0.0f;
#pragma unroll
                        for (int h = 0; h < NH; h++) {
                            score += fmaxf(acc[h][n][q], 0.0f)*ws[h][tk];
                        }
                        sc[tk][16*warp + 8*n + 2*tig + (q & 1)] = score;
                    }
            }
        }
        __syncthreads();
        if (whole) {
            float4 * dp = (float4 *) (d_row + base + o_c);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 v = make_float4(mk[4*q], mk[4*q + 1], mk[4*q + 2], mk[4*q + 3]);
                if (scored) {
                    const float4 s = *(const float4 *) &sc[o_r][o_c + 4*q];
                    v.x += s.x; v.y += s.y; v.z += s.z; v.w += s.w;
                }
                dp[q] = v;
            }
        } else if (o_batch < n_batch) {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                if (base + o_c + j < n_kv) {
                    d_row[base + o_c + j] = (scored ? sc[o_r][o_c + j] : 0.0f) + mk[j];
                }
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, k_idx, cpos, tpos);
    NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
}

static constexpr size_t LIGHTNING_INDEXER_NV_SMEM = 4*32*136*sizeof(half) + 32*(128 + 4)*sizeof(float);

static bool lightning_indexer_f16_nv_on(const int cc) {
    static const bool on = getenv("GGML_CUDA_INDEXER_F16") && atoi(getenv("GGML_CUDA_INDEXER_F16")) != 0;
    return on && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4) || defined(CDNA))
#define LIGHTNING_INDEXER_TILE_FDOT2
#endif

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, const int32_t * __restrict__ k_idx, const int32_t * __restrict__ n_live,
        const int32_t * __restrict__ cpos, const int32_t * __restrict__ tpos
    ) {

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // past the live count (ggml_set_live_count): -inf, nothing computed
    const int64_t n_kv_live = n_live ? min(n_kv, (int64_t) max(*n_live, 0)) : n_kv;
    if (start_kv_block >= n_kv_live) {
        if (tid < K_VECS_PER_BLOCK && start_kv_block + tid < n_kv) {
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[start_kv_block + tid] = -INFINITY;
        }
        return;
    }

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv_live) {
                const float4 * k_base = (const float4 *) ((const char *) K + (k_idx ? (int64_t) k_idx[i_kv] : (int64_t) i_kv)*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv_live) {
                const void * k_base = (const void *) ((const char *) K + (k_idx ? (int64_t) k_idx[i_kv] : (int64_t) i_kv)*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
        if (i_kv < n_kv_live) {
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            dst_base[i_kv] = dst_shared[tid] + li_mask(m_base, cpos, tpos, i_batch, i_kv);
        } else if (i_kv < n_kv) {
            dst_base[i_kv] = -INFINITY;
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, const int32_t * __restrict__ k_idx, const int32_t * __restrict__ n_live,
        const int32_t * __restrict__ cpos, const int32_t * __restrict__ tpos
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
#ifdef LIGHTNING_INDEXER_TILE_FDOT2
    __shared__ half2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
#else
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
#endif
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (k_idx ? (int64_t) k_idx[start_kv + r] : (int64_t) (start_kv + r))*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

#ifdef LIGHTNING_INDEXER_TILE_FDOT2
            q_shared[h][r][2*c4 + 0] = make_half2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_half2(v.z, v.w);
#else
            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
#endif
        }

        __syncthreads();

        // phase 4 - dot products for the heads of this pass

#ifdef LIGHTNING_INDEXER_TILE_FDOT2
        typedef _Float16 h2_vec __attribute__((ext_vector_type(2)));
#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            h2_vec k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                const half2 kv = k_shared[kl + j*KEY_LANES][c];
                memcpy(&k_val[j], &kv, sizeof(h2_vec));
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const half2 qv = q_shared[h][tl][c];
                h2_vec q_val;
                memcpy(&q_val, &qv, sizeof(h2_vec));
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = __builtin_amdgcn_fdot2(k_val[j], q_val, qk[h0 + h][j], false);
                }
            }
        }
#else
#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
#endif
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + li_mask(m_base, cpos, tpos, i_batch, i_kv);
        }
    }
}

// RDNA3 (GGML_CUDA_INDEXER_F16=0: the tile kernel): the scores of a prompt batch on the matrix cores, FP16 operands
// accumulated in FP32. 4 heads of 128 values: the queries of the 4 heads are staged in shared memory as FP16 (rows of
// 136 halves), each wave reads the 8 fragments of its 16 keys from memory (an F32 or F16 K, converted in registers) and
// runs them against the 4 heads' rows; then the ReLU and the heads' weights per (token, key), the mask added as the
// scores are written by rows. RX 7900 XT, a slice of 4096 tokens against 32768 keys: 4.8 ms (28.6 TFLOPS), the tile
// kernel (F32, a thread per token and 8 keys) 17.6 ms.
#if defined(GGML_USE_HIP)
#if defined(RDNA3)
#define LIGHTNING_INDEXER_F16_DEVICE 1
#endif
typedef _Float16 li_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 li_h2  __attribute__((ext_vector_type(2)));
typedef float    li_f8  __attribute__((ext_vector_type(8)));
struct li_u4 { uint32_t x, y, z, w; };
#define LIGHTNING_INDEXER_F16_TOK  32     // tokens and keys a block of lightning_indexer_kernel_f16
#define LIGHTNING_INDEXER_F16_KEYS 1024

static __device__ __forceinline__ li_f8 li_wmma(const li_h16 a, const li_h16 b, const li_f8 c) {
#if defined(LIGHTNING_INDEXER_F16_DEVICE)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    GGML_UNUSED_VARS(a, b);
    return c;
#endif // defined(LIGHTNING_INDEXER_F16_DEVICE)
}

// a block scores 32 tokens against up to 1024 keys, 128 keys a pass: a wave holds the 8 fragments of 16 keys and runs
// them against the two groups of 16 tokens. A thread owns 16 consecutive keys of a token: it reads their mask first (a
// pass whose keys no token of the block sees, the future of a prompt batch, only writes it), keeps it in registers
// while the waves leave the scores in shared memory, then writes its 16 scores with the mask, 16 bytes at a time.
struct __attribute__((packed, aligned(2))) li_u4m { uint32_t x, y, z, w; };   // 8 halves of a mask row (2-byte aligned)
typedef _Float16 li_h8 __attribute__((ext_vector_type(8)));
typedef float    li_f4 __attribute__((ext_vector_type(4)));

template <bool K16, bool POS>
static __global__ void __launch_bounds__(256) lightning_indexer_kernel_f16(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        const int64_t n_batch, const int64_t n_kv,
        const size_t nb1, const size_t nb3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk2, const size_t nbk3,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3,
        const int64_t nem3, const int32_t * __restrict__ k_idx,
        const int32_t * __restrict__ cpos, const int32_t * __restrict__ tpos) {
    constexpr int NH = 4, QLD = 136, TOK = 32, KT = 128, KP = 8;
    __shared__ __align__(32) _Float16 qs[NH*TOK*QLD];
    __shared__ float ws[NH][TOK];
    __shared__ __align__(16) float sc[TOK][KT + 4];   // the pass's scores (4 floats of padding a row)
    __shared__ int vis;                                 // pass + 1 once a thread found a visible key in it
    const int lane = threadIdx.x, wave = threadIdx.y, tid = wave*32 + lane;
    const int l16 = lane & 15, hi = lane >> 4;
    const int64_t start_kv = (int64_t) blockIdx.x*(KP*KT), start_batch = (int64_t) blockIdx.y*TOK;
    const int i_stream = blockIdx.z;

    // the queries: row h*TOK + token, 32 values a thread, 64 rows a pass
#pragma unroll
    for (int p = 0; p < NH*TOK/64; p++) {
        const int row = (tid >> 2) + 64*p, qd = (tid & 3)*32, h = row / TOK, r = row % TOK;
        uint32_t hw[16];
#pragma unroll
        for (int q = 0; q < 8; q++) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + h*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + (qd + 4*q)*sizeof(float));
            }
            const li_h2 a = {(_Float16) v.x, (_Float16) v.y}, b = {(_Float16) v.z, (_Float16) v.w};
            hw[2*q] = __builtin_bit_cast(uint32_t, a); hw[2*q + 1] = __builtin_bit_cast(uint32_t, b);
        }
        li_u4 * d = (li_u4 *) (qs + row*QLD + qd);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            d[q] = li_u4{hw[4*q], hw[4*q + 1], hw[4*q + 2], hw[4*q + 3]};
        }
    }
    if (tid < NH*TOK) {
        const int wh = tid / TOK, wr = tid % TOK;
        ws[wh][wr] = start_batch + wr < n_batch ?
            ((const float *) ((const char *) W + (start_batch + wr)*nbw1 + i_stream*nbw3))[wh] : 0.0f;
    }
    if (tid == 0) {
        vis = 0;
    }
    __syncthreads();

    // the heads' weights of the lane's tokens: element i of group g is token 16 g + 2 i + hi
    li_f8 wr[TOK/16][NH];
#pragma unroll
    for (int g = 0; g < TOK/16; g++) {
#pragma unroll
        for (int h = 0; h < NH; h++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                wr[g][h][i] = ws[h][16*g + 2*i + hi];
            }
        }
    }

    // the thread's 16 consecutive keys of a token in a pass
    const int o_r = tid >> 3, o_c = (tid & 7)*16;
    const int64_t o_batch = start_batch + o_r;
    const half * m_row = POS ? nullptr : (const half *) ((const char *) M + o_batch*nbm1 + (i_stream % nem3)*nbm3);
    // POS: the token's position (-1 past the batch: no key visible)
    const int32_t o_pos = POS && o_batch < n_batch ? tpos[o_batch] : -1;
    float *      d_row = (float *) ((char *) dst + o_batch*nb1 + i_stream*nb3);
#pragma unroll 1
    for (int kp = 0; kp < KP; kp++) {
        const int64_t base = start_kv + kp*KT;
        if (base >= n_kv) {
            break;
        }
        // the mask of the thread's keys: -inf past the batch or the keys
        const bool whole = o_batch < n_batch && base + o_c + 16 <= n_kv;
        li_f8 mk[2];
        if constexpr (POS) {
            if (whole) {
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int4 c = ((const int4 *) (cpos + base + o_c))[q];
                    mk[q >> 1][4*(q & 1) + 0] = c.x >= 0 && c.x <= o_pos ? 0.0f : -INFINITY;
                    mk[q >> 1][4*(q & 1) + 1] = c.y >= 0 && c.y <= o_pos ? 0.0f : -INFINITY;
                    mk[q >> 1][4*(q & 1) + 2] = c.z >= 0 && c.z <= o_pos ? 0.0f : -INFINITY;
                    mk[q >> 1][4*(q & 1) + 3] = c.w >= 0 && c.w <= o_pos ? 0.0f : -INFINITY;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    const int32_t p = base + o_c + j < n_kv ? cpos[base + o_c + j] : -1;
                    mk[j >> 3][j & 7] = p >= 0 && p <= o_pos ? 0.0f : -INFINITY;
                }
            }
        } else if (whole) {
            const li_u4m * mp = (const li_u4m *) (m_row + base + o_c);
#pragma unroll
            for (int q = 0; q < 2; q++) {
                mk[q] = __builtin_convertvector(__builtin_bit_cast(li_h8, mp[q]), li_f8);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                mk[j >> 3][j & 7] = o_batch < n_batch && base + o_c + j < n_kv ? __half2float(m_row[base + o_c + j]) : -INFINITY;
            }
        }
        {
            bool any = false;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                any = any || mk[j >> 3][j & 7] > -INFINITY;
            }
            if (any) {
                vis = kp + 1;
            }
        }
        __syncthreads();
        const bool scored = vis == kp + 1;
        if (scored) {
            const int64_t i_kv = base + 16*wave + l16;
            const bool live = i_kv < n_kv;
            // the key's 8 fragments of 16 values
            li_h16 kf[8];
            const char * k_row = K + (live ? (k_idx ? (int64_t) k_idx[i_kv] : i_kv) : 0)*nbk2 + i_stream*nbk3;
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                struct { li_u4 a, b; } t;
                if constexpr (K16) {
                    t.a = ((const li_u4 *) k_row)[2*kk];
                    t.b = ((const li_u4 *) k_row)[2*kk + 1];
                } else {
                    uint32_t hw[8];
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float4 v = ((const float4 *) k_row)[4*kk + q];
                        const li_h2 a = {(_Float16) v.x, (_Float16) v.y}, b = {(_Float16) v.z, (_Float16) v.w};
                        hw[2*q] = __builtin_bit_cast(uint32_t, a); hw[2*q + 1] = __builtin_bit_cast(uint32_t, b);
                    }
                    t.a = li_u4{hw[0], hw[1], hw[2], hw[3]};
                    t.b = li_u4{hw[4], hw[5], hw[6], hw[7]};
                }
                if (!live) {
                    t.a = t.b = li_u4{0, 0, 0, 0};
                }
                kf[kk] = __builtin_bit_cast(li_h16, t);
            }
#pragma unroll
            for (int g = 0; g < TOK/16; g++) {
                li_f8 acc[NH];
#pragma unroll
                for (int h = 0; h < NH; h++) {
                    acc[h] = (li_f8) 0.0f;
                }
#pragma unroll
                for (int kk = 0; kk < 8; kk++) {
#pragma unroll
                    for (int h = 0; h < NH; h++) {
                        const li_u4 * q = (const li_u4 *) (qs + (h*TOK + 16*g + l16)*QLD + 16*kk);
                        struct { li_u4 a, b; } t{q[0], q[1]};
                        acc[h] = li_wmma(__builtin_bit_cast(li_h16, t), kf[kk], acc[h]);
                    }
                }
                // element i of a lane: token 2 i + hi of the group, the lane's key
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < NH; h++) {
                        score += fmaxf(acc[h][i], 0.0f)*wr[g][h][i];
                    }
                    sc[16*g + 2*i + hi][16*wave + l16] = score;
                }
            }
        }
        __syncthreads();
        if (whole) {
            li_u4 * dp = (li_u4 *) (d_row + base + o_c);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                li_f4 v = {mk[q >> 1][4*(q & 1)], mk[q >> 1][4*(q & 1) + 1], mk[q >> 1][4*(q & 1) + 2], mk[q >> 1][4*(q & 1) + 3]};
                if (scored) {
                    v += __builtin_bit_cast(li_f4, *(const li_u4 *) &sc[o_r][o_c + 4*q]);
                }
                dp[q] = __builtin_bit_cast(li_u4, v);
            }
        } else if (o_batch < n_batch) {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                if (base + o_c + j < n_kv) {
                    d_row[base + o_c + j] = (scored ? sc[o_r][o_c + j] : 0.0f) + mk[j >> 3][j & 7];
                }
            }
        }
        __syncthreads();
    }
}

static bool lightning_indexer_f16_on(const int cc) {
    static const bool on = !getenv("GGML_CUDA_INDEXER_F16") || atoi(getenv("GGML_CUDA_INDEXER_F16")) != 0;
    return on && GGML_CUDA_CC_IS_RDNA3(cc);
}

// The indexer with the top-k fused (ggml_lightning_indexer_pos_topk): no [n_kv, n_batch] scores. A block scores its 32
// tokens against every key, 128 a pass, as lightning_indexer_kernel_f16 (the same products, the same scores); after each
// pass a token's keys above its threshold go to its candidates in the scratch (LI_TOPK_CAP a token, in key order), and a
// token left without room for a pass has them reduced to its top k by one wave, the threshold raised to the k-th. The
// selection is ggml_top_k's: the k largest scores, the lowest keys first among equal ones (a later key never beats an equal
// earlier one, so the dropped equal ones never come back); the output is in key order. Masked keys score -inf as there.
#define LI_TOPK_CAP 1024

static __device__ __forceinline__ uint32_t li_float_to_ord(const float v) {
    const uint32_t bits = __float_as_uint(v);
    return bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u);
}

static __device__ __forceinline__ float li_ord_to_float(const uint32_t o) {
    return __uint_as_float(o & 0x80000000u ? o ^ 0x80000000u : ~o);
}

// one wave: the n candidates c (score key, key; in key order) cut to the top k in place, in order; *cnt = k and *thr the
// k-th score key (later keys enter above it only)
static __device__ __forceinline__ void li_topk_compact(uint2 * __restrict__ c, const int n, const int k, const int lane,
        int * cnt, int64_t * thr) {
    constexpr int PER = LI_TOPK_CAP/32;
    const uint64_t below = (1ull << lane) - 1;
    uint32_t h[PER];
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int j = 32*i + lane;
        h[i] = j < n ? c[j].x : 0u;   // 0: past the candidates, under every bit pattern tried below
    }
    // the k-th largest score key, bit by bit
    uint32_t T = 0;
#pragma unroll 1
    for (int b = 31; b >= 0; b--) {
        const uint32_t t = T | (1u << b);
        int m = 0;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            m += h[i] >= t;
        }
        if (warp_reduce_sum(m) >= k) {
            T = t;
        }
    }
    int above = 0;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        above += h[i] > T;
    }
    const int r = k - warp_reduce_sum(above);   // the ones equal to the k-th kept, the first in key order
    int kept = 0, eq = 0;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        if (32*i >= n) {
            break;
        }
        const int j = 32*i + lane;
        const bool is_eq = j < n && h[i] == T;
        const uint64_t me = __ballot(is_eq);
        const bool keep = j < n && (h[i] > T || (is_eq && eq + __popcll(me & below) < r));
        const uint64_t mk = __ballot(keep);
        uint2 v = make_uint2(0, 0);
        if (keep) {
            v = c[j];
        }
        // to a position at or before j: the chunk's loads are done (the stores use them), the later chunks not reached
        if (keep) {
            c[kept + __popcll(mk & below)] = v;
        }
        kept += __popcll(mk);
        eq   += __popcll(me);
    }
    if (lane == 0) {
        *cnt = k;
        *thr = (int64_t) T;
    }
}

// smin[p]: the least position >= 0 of the keys of passes p.. (128 keys a pass), INT_MAX for none: a block of queries
// stops at the first pass whose smin is past its last query's (lightning_indexer_topk_f16). One block of 1024 threads
static __global__ void __launch_bounds__(1024) lightning_indexer_pass_smin(const int32_t * __restrict__ cpos, const int64_t n_kv,
        const int n_pass, int32_t * __restrict__ smin) {
    __shared__ int32_t s[1024];
    int32_t carry = INT_MAX;
    // from the last chunk of 1024 passes to the first, a suffix minimum within each
    for (int c0 = ((n_pass - 1)/1024)*1024; c0 >= 0; c0 -= 1024) {
        const int p = c0 + (int) threadIdx.x;
        int32_t m = INT_MAX;
        if (p < n_pass) {
            const int64_t e = min((int64_t) (p + 1)*128, n_kv);
            for (int64_t i = (int64_t) p*128; i < e; i++) {
                const int32_t v = cpos[i];
                m = v >= 0 && v < m ? v : m;
            }
        }
        s[threadIdx.x] = m;
        __syncthreads();
        for (int d = 1; d < 1024; d <<= 1) {
            const int32_t o = threadIdx.x + d < 1024 ? s[threadIdx.x + d] : INT_MAX;
            __syncthreads();
            s[threadIdx.x] = min(s[threadIdx.x], o);
            __syncthreads();
        }
        if (p < n_pass) {
            smin[p] = min(s[threadIdx.x], carry);
        }
        carry = min(carry, s[0]);
        __syncthreads();
    }
}

template <bool K16>
static __global__ void __launch_bounds__(256) lightning_indexer_topk_f16(
        const float * Q, const char * K, const float * W, int32_t * dst, uint2 * __restrict__ cand,
        const int64_t n_batch, const int64_t n_kv, const int k_top,
        const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nbw1,
        const int32_t * __restrict__ k_idx, const int32_t * __restrict__ cpos, const int32_t * __restrict__ tpos,
        const int32_t * __restrict__ smin) {
    constexpr int NH = 4, QLD = 136, TOK = 32, KT = 128;
    __shared__ __align__(32) _Float16 qs[NH*TOK*QLD];
    __shared__ float ws[NH][TOK];
    __shared__ __align__(16) float sc[TOK][KT + 4];
    __shared__ int vis;
    __shared__ int32_t s_last;
    __shared__ int s_cnt[TOK];
    __shared__ int64_t s_thr[TOK];
    const int lane = threadIdx.x, wave = threadIdx.y, tid = wave*32 + lane;
    const int l16 = lane & 15, hi = lane >> 4;
    const int64_t start_batch = (int64_t) blockIdx.y*TOK;

#pragma unroll
    for (int p = 0; p < NH*TOK/64; p++) {
        const int row = (tid >> 2) + 64*p, qd = (tid & 3)*32, h = row / TOK, r = row % TOK;
        uint32_t hw[16];
#pragma unroll
        for (int q = 0; q < 8; q++) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + h*nbq1 + (start_batch + r)*nbq2 + (qd + 4*q)*sizeof(float));
            }
            const li_h2 a = {(_Float16) v.x, (_Float16) v.y}, b = {(_Float16) v.z, (_Float16) v.w};
            hw[2*q] = __builtin_bit_cast(uint32_t, a); hw[2*q + 1] = __builtin_bit_cast(uint32_t, b);
        }
        li_u4 * d = (li_u4 *) (qs + row*QLD + qd);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            d[q] = li_u4{hw[4*q], hw[4*q + 1], hw[4*q + 2], hw[4*q + 3]};
        }
    }
    if (tid < NH*TOK) {
        const int wh = tid / TOK, wr = tid % TOK;
        ws[wh][wr] = start_batch + wr < n_batch ? ((const float *) ((const char *) W + (start_batch + wr)*nbw1))[wh] : 0.0f;
    }
    if (tid < TOK) {
        s_cnt[tid] = 0;
        s_thr[tid] = -1;
    }
    if (tid == 0) {
        vis = 0;
        s_last = -1;
    }
    __syncthreads();
    if (tid < TOK && start_batch + tid < n_batch) {
        atomicMax(&s_last, tpos[start_batch + tid]);
    }
    __syncthreads();

    li_f8 wr[TOK/16][NH];
#pragma unroll
    for (int g = 0; g < TOK/16; g++) {
#pragma unroll
        for (int h = 0; h < NH; h++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                wr[g][h][i] = ws[h][16*g + 2*i + hi];
            }
        }
    }

    const int o_r = tid >> 3, o_c = (tid & 7)*16;
    const int64_t o_batch = start_batch + o_r;
    const int32_t o_pos = o_batch < n_batch ? tpos[o_batch] : -1;
    uint2 * c_row = cand + (o_batch < n_batch ? o_batch : 0)*LI_TOPK_CAP;
    const int n_pass = (int) ((n_kv + KT - 1)/KT);
#pragma unroll 1
    for (int kp = 0; kp < n_pass; kp++) {
        // no key of this pass or a later one visible to the block's queries: their keys, all masked, are only candidates
        // at the lowest score in key order while no cut happened, written as such below (the same selection)
        if (smin && smin[kp] > s_last) {
            break;
        }
        const int64_t base = (int64_t) kp*KT;
        const bool whole = o_batch < n_batch && base + o_c + 16 <= n_kv;
        li_f8 mk[2];
        if (whole) {
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int4 c = ((const int4 *) (cpos + base + o_c))[q];
                mk[q >> 1][4*(q & 1) + 0] = c.x >= 0 && c.x <= o_pos ? 0.0f : -INFINITY;
                mk[q >> 1][4*(q & 1) + 1] = c.y >= 0 && c.y <= o_pos ? 0.0f : -INFINITY;
                mk[q >> 1][4*(q & 1) + 2] = c.z >= 0 && c.z <= o_pos ? 0.0f : -INFINITY;
                mk[q >> 1][4*(q & 1) + 3] = c.w >= 0 && c.w <= o_pos ? 0.0f : -INFINITY;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const int32_t p = base + o_c + j < n_kv ? cpos[base + o_c + j] : -1;
                mk[j >> 3][j & 7] = p >= 0 && p <= o_pos ? 0.0f : -INFINITY;
            }
        }
        {
            bool any = false;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                any = any || mk[j >> 3][j & 7] > -INFINITY;
            }
            if (any) {
                vis = kp + 1;
            }
        }
        __syncthreads();
        const bool scored = vis == kp + 1;
        if (scored) {
            const int64_t i_kv = base + 16*wave + l16;
            const bool live = i_kv < n_kv;
            li_h16 kf[8];
            const char * k_row = K + (live ? (k_idx ? (int64_t) k_idx[i_kv] : i_kv) : 0)*nbk2;
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                struct { li_u4 a, b; } t;
                if constexpr (K16) {
                    t.a = ((const li_u4 *) k_row)[2*kk];
                    t.b = ((const li_u4 *) k_row)[2*kk + 1];
                } else {
                    uint32_t hw[8];
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float4 v = ((const float4 *) k_row)[4*kk + q];
                        const li_h2 a = {(_Float16) v.x, (_Float16) v.y}, b = {(_Float16) v.z, (_Float16) v.w};
                        hw[2*q] = __builtin_bit_cast(uint32_t, a); hw[2*q + 1] = __builtin_bit_cast(uint32_t, b);
                    }
                    t.a = li_u4{hw[0], hw[1], hw[2], hw[3]};
                    t.b = li_u4{hw[4], hw[5], hw[6], hw[7]};
                }
                if (!live) {
                    t.a = t.b = li_u4{0, 0, 0, 0};
                }
                kf[kk] = __builtin_bit_cast(li_h16, t);
            }
#pragma unroll
            for (int g = 0; g < TOK/16; g++) {
                li_f8 acc[NH];
#pragma unroll
                for (int h = 0; h < NH; h++) {
                    acc[h] = (li_f8) 0.0f;
                }
#pragma unroll
                for (int kk = 0; kk < 8; kk++) {
#pragma unroll
                    for (int h = 0; h < NH; h++) {
                        const li_u4 * q = (const li_u4 *) (qs + (h*TOK + 16*g + l16)*QLD + 16*kk);
                        struct { li_u4 a, b; } t{q[0], q[1]};
                        acc[h] = li_wmma(__builtin_bit_cast(li_h16, t), kf[kk], acc[h]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < NH; h++) {
                        score += fmaxf(acc[h][i], 0.0f)*wr[g][h][i];
                    }
                    sc[16*g + 2*i + hi][16*wave + l16] = score;
                }
            }
        }
        __syncthreads();
        // the thread's 16 keys above the token's threshold, appended in key order (the 8 threads of a token in lane order)
        {
            const int64_t thr = s_thr[o_r];
            const int     n0  = s_cnt[o_r];
            uint32_t ok[16];
            uint32_t sel = 0;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const float v = (scored ? sc[o_r][o_c + j] : 0.0f) + mk[j >> 3][j & 7];
                ok[j] = li_float_to_ord(v);
                if (o_batch < n_batch && base + o_c + j < n_kv && (int64_t) ok[j] > thr) {
                    sel |= 1u << j;
                }
            }
            const int cnt = __popc(sel);
            int incl = cnt;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const int x = __shfl_up(incl, d, 8);
                if ((lane & 7) >= d) {
                    incl += x;
                }
            }
            int pos = n0 + incl - cnt;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                if ((sel >> j) & 1) {
                    c_row[pos++] = make_uint2(ok[j], (uint32_t) (base + o_c + j));
                }
            }
            if ((lane & 7) == 7 && o_batch < n_batch) {
                s_cnt[o_r] = n0 + incl;
            }
        }
        __syncthreads();
        // a token without room for another pass: its candidates cut to the top k (a wave a token)
#pragma unroll 1
        for (int r = wave; r < TOK; r += 8) {
            const int n = s_cnt[r];
            if (start_batch + r < n_batch && n > LI_TOPK_CAP - KT) {
                li_topk_compact(cand + (start_batch + r)*LI_TOPK_CAP, n, k_top, lane, &s_cnt[r], &s_thr[r]);
            }
        }
        __syncthreads();
    }
    // the top k of each token, in key order: the keys, then their scores (the second plane)
#pragma unroll 1
    for (int r = wave; r < TOK; r += 8) {
        if (start_batch + r >= n_batch) {
            continue;
        }
        uint2 * c = cand + (start_batch + r)*LI_TOPK_CAP;
        const int n = s_cnt[r];
        if (n > k_top) {
            li_topk_compact(c, n, k_top, lane, &s_cnt[r], &s_thr[r]);
        }
        int32_t * d_idx = dst + (start_batch + r)*k_top;
        float   * d_sc  = (float *) (dst + n_batch*k_top) + (start_batch + r)*k_top;
        // past the candidates (the block stopped before its last passes): their masked keys in key order, as the passes
        // appended every key while the token had no threshold (n the keys of the passes done, < k_top only then)
        const bool uncut = s_thr[r] < 0;
        for (int j = lane; j < k_top; j += 32) {
            const uint2 v = j < n ? c[j] : make_uint2(li_float_to_ord(-INFINITY), uncut ? (uint32_t) j : 0u);
            d_idx[j] = (int32_t) v.y;
            d_sc[j]  = li_ord_to_float(v.x);
        }
    }
}

static bool lightning_indexer_topk_device(const int cc) {
    return lightning_indexer_f16_on(cc);
}
#endif // defined(GGML_USE_HIP)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// NVIDIA (GGML_CUDA_INDEXER_TOPK_NV, on by default; 0: the scores then ggml_top_k): the indexer with the top-k fused, lightning_indexer_topk_f16 on the
// FP16 tensor cores: the same passes, candidates, cuts and output (the selection of ggml_top_k), the scores as
// lightning_indexer_kernel_f16_nv computes them. No [n_kv, n_batch] scores written then read by the top-k
#define LI_TOPK_CAP_NV 1024

static __device__ __forceinline__ uint32_t li_float_to_ord_nv(const float v) {
    const uint32_t bits = __float_as_uint(v);
    return bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u);
}

static __device__ __forceinline__ float li_ord_to_float_nv(const uint32_t o) {
    return __uint_as_float(o & 0x80000000u ? o ^ 0x80000000u : ~o);
}

// one warp: li_topk_compact (32-bit ballots). CREG: the candidates wholly in registers before the first write, no
// read between the writes (the same list)
template <bool CREG>
static __device__ __forceinline__ void li_topk_compact_nv(uint2 * __restrict__ c, const int n, const int k, const int lane,
        int * cnt, int64_t * thr) {
    constexpr int PER = LI_TOPK_CAP_NV/32;
    const uint32_t below = (1u << lane) - 1;
    uint32_t h[PER];
    uint32_t hy[PER];
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int j = 32*i + lane;
        if (CREG) {
            const uint2 cv = j < n ? c[j] : make_uint2(0u, 0u);
            h[i] = cv.x; hy[i] = cv.y;
        } else {
            h[i] = j < n ? c[j].x : 0u; hy[i] = 0u;
        }
    }
    uint32_t T = 0;
#pragma unroll 1
    for (int b = 31; b >= 0; b--) {
        const uint32_t t = T | (1u << b);
        int m = 0;
#pragma unroll
        for (int i = 0; i < PER; i++) {
            m += h[i] >= t;
        }
        if (warp_reduce_sum(m) >= k) {
            T = t;
        }
    }
    int above = 0;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        above += h[i] > T;
    }
    const int r = k - warp_reduce_sum(above);
    int kept = 0, eq = 0;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        if (32*i >= n) {
            break;
        }
        const int j = 32*i + lane;
        const bool is_eq = j < n && h[i] == T;
        const uint32_t me = __ballot_sync(0xffffffffu, is_eq);
        const bool keep = j < n && (h[i] > T || (is_eq && eq + __popc(me & below) < r));
        const uint32_t mk = __ballot_sync(0xffffffffu, keep);
        uint2 v = make_uint2(0, 0);
        if (CREG) {
            v = make_uint2(h[i], hy[i]);
        } else {
            if (keep) {
                v = c[j];
            }
            __syncwarp();
        }
        if (keep) {
            c[kept + __popc(mk & below)] = v;
        }
        __syncwarp();
        kept += __popc(mk);
        eq   += __popc(me);
    }
    if (lane == 0) {
        *cnt = k;
        *thr = (int64_t) T;
    }
}

static __global__ void __launch_bounds__(1024) lightning_indexer_pass_smin_nv(const int32_t * __restrict__ cpos, const int64_t n_kv,
        const int n_pass, int32_t * __restrict__ smin) {
    __shared__ int32_t s[1024];
    int32_t carry = INT_MAX;
    for (int c0 = ((n_pass - 1)/1024)*1024; c0 >= 0; c0 -= 1024) {
        const int p = c0 + (int) threadIdx.x;
        int32_t m = INT_MAX;
        if (p < n_pass) {
            const int64_t e = min((int64_t) (p + 1)*128, n_kv);
            for (int64_t i = (int64_t) p*128; i < e; i++) {
                const int32_t v = cpos[i];
                m = v >= 0 && v < m ? v : m;
            }
        }
        s[threadIdx.x] = m;
        __syncthreads();
        for (int d = 1; d < 1024; d <<= 1) {
            const int32_t o = threadIdx.x + d < 1024 ? s[threadIdx.x + d] : INT_MAX;
            __syncthreads();
            s[threadIdx.x] = min(s[threadIdx.x], o);
            __syncthreads();
        }
        if (p < n_pass) {
            smin[p] = min(s[threadIdx.x], carry);
        }
        carry = min(carry, s[0]);
        __syncthreads();
    }
}

// pmax[p]: the greatest position of the keys of pass p when the pass is whole and every key lives, else INT_MAX
// (lightning_indexer_topk_f16_nv<., true>: a pass at or under the block's first query needs no mask). A block a pass
static __global__ void __launch_bounds__(128) lightning_indexer_pass_max_nv(const int32_t * __restrict__ cpos, const int64_t n_kv,
        int32_t * __restrict__ pmax) {
    __shared__ int32_t m;
    const int64_t i = (int64_t) blockIdx.x*128 + threadIdx.x;
    if (threadIdx.x == 0) {
        m = -1;
    }
    __syncthreads();
    const int32_t v = i < n_kv ? cpos[i] : -1;
    atomicMax(&m, v < 0 ? INT_MAX : v);
    __syncthreads();
    if (threadIdx.x == 0) {
        pmax[blockIdx.x] = m;
    }
}

// the keys to FP16 rows of 256 bytes, once a call (GGML_CUDA_INDEXER_V2=2): every block reads every key
static __global__ void lightning_indexer_keys_f16_nv(const char * __restrict__ K, const size_t nbk2, const int32_t * __restrict__ k_idx,
        const int64_t n_kv, const bool k16, uint32_t * __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x*256 + threadIdx.x, r = i >> 6;
    const int c = (int) (i & 63);
    if (r < n_kv) {
        const char * row = K + (k_idx ? (int64_t) k_idx[r] : r)*nbk2;
        if (k16) {
            dst[i] = ((const uint32_t *) row)[c];
        } else {
            const float2 v = ((const float2 *) row)[c];
            const half2 hh = __floats2half2_rn(v.x, v.y);
            dst[i] = *(const uint32_t *) &hh;
        }
    }
}

// V2 (GGML_CUDA_INDEXER_V2, the same selection): a row past the list's bound
// compacts every row of the block in that pass (one stall of the block in place of one a row), the candidates of a
// compaction in registers; the mask's positions not read for a pass every query of the block sees (smin[n_pass + p]: its
// greatest position); the next pass's keys loaded before the selection; two blocks an SM (128 registers; the queries at a
// row of 128 with their 16-byte groups swapped by the row, the scores unpadded: 50 064 bytes of shared memory)
// T16 (with V2; GGML_CUDA_INDEXER_V2=2): blocks of 16 queries and 4 warps, passes of 64 keys, four blocks an SM
template <bool K16, bool V2, bool T16>
static __global__ void __launch_bounds__(T16 ? 128 : 256, T16 ? 4 : V2 ? 2 : 1) lightning_indexer_topk_f16_nv(
        const float * Q, const char * K, const float * W, int32_t * dst, uint2 * __restrict__ cand,
        const int64_t n_batch, const int64_t n_kv, const int k_top,
        const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nbw1,
        const int32_t * __restrict__ k_idx, const int32_t * __restrict__ cpos, const int32_t * __restrict__ tpos,
        const int32_t * __restrict__ smin) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NH = 4, QLD = V2 ? 128 : 136, SCP = V2 ? 0 : 4, TOK = T16 ? 16 : 32, KT = T16 ? 64 : 128, NW = T16 ? 4 : 8, CJ = KT/8, KS = T16 ? 1 : 0;
    extern __shared__ __align__(16) unsigned char li_dyn[];
    half * qs = (half *) li_dyn;
    float (*sc)[KT + SCP] = (float (*)[KT + SCP]) (li_dyn + NH*TOK*QLD*sizeof(half));
    __shared__ float ws[NH][TOK];
    __shared__ int vis;
    __shared__ int32_t s_last;
    __shared__ int32_t s_first;
    __shared__ int s_need;
    __shared__ int s_cnt[TOK];
    __shared__ int64_t s_thr[TOK];
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp*32 + lane;
    const int g = lane >> 2, tig = lane & 3;
    const int64_t start_batch = (int64_t) blockIdx.y*TOK;

#pragma unroll
    for (int p = 0; p < NH*TOK/(8*NW); p++) {
        const int row = (tid >> 2) + 8*NW*p, qd = (tid & 3)*32, h = row / TOK, r = row % TOK;
        uint32_t hw[16];
#pragma unroll
        for (int q = 0; q < 8; q++) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + h*nbq1 + (start_batch + r)*nbq2 + (qd + 4*q)*sizeof(float));
            }
            const half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
            hw[2*q] = *(const uint32_t *) &a; hw[2*q + 1] = *(const uint32_t *) &b;
        }
        if (V2) {
            uint4 * d = (uint4 *) (qs + row*QLD);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                d[(4*(tid & 3) + q) ^ (r & 7)] = make_uint4(hw[4*q], hw[4*q + 1], hw[4*q + 2], hw[4*q + 3]);
            }
        } else {
            uint4 * d = (uint4 *) (qs + row*QLD + qd);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                d[q] = make_uint4(hw[4*q], hw[4*q + 1], hw[4*q + 2], hw[4*q + 3]);
            }
        }
    }
    if (tid < NH*TOK) {
        const int wh = tid / TOK, wr = tid % TOK;
        ws[wh][wr] = start_batch + wr < n_batch ? ((const float *) ((const char *) W + (start_batch + wr)*nbw1))[wh] : 0.0f;
    }
    if (tid < TOK) {
        s_cnt[tid] = 0;
        s_thr[tid] = -1;
    }
    if (tid == 0) {
        vis = 0;
        s_last = -1;
        s_first = INT_MAX;
        s_need = 0;
    }
    __syncthreads();
    if (tid < TOK && start_batch + tid < n_batch) {
        atomicMax(&s_last, tpos[start_batch + tid]);
        atomicMin(&s_first, tpos[start_batch + tid]);
    }
    __syncthreads();

    const int o_r = tid >> 3, o_c = (tid & 7)*CJ;
    const int64_t o_batch = start_batch + o_r;
    const int32_t o_pos = o_batch < n_batch ? tpos[o_batch] : -1;
    uint2 * c_row = cand + (o_batch < n_batch ? o_batch : 0)*LI_TOPK_CAP_NV;
    const int n_pass = (int) ((n_kv + KT - 1)/KT), n_pass128 = (int) ((n_kv + 127)/128);
    uint32_t kf[2][8][2];
    auto load_keys = [&](const int64_t kbase) {
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const int64_t i_kv = kbase + 16*warp + 8*n + g;
                const bool live = i_kv < n_kv;
                const char * k_row = K + (live ? (k_idx ? (int64_t) k_idx[i_kv] : i_kv) : 0)*nbk2;
#pragma unroll
                for (int ks = 0; ks < 8; ks++) {
#pragma unroll
                    for (int hf = 0; hf < 2; hf++) {
                        const int kk = 16*ks + 8*hf + 2*tig;
                        uint32_t u = 0;
                        if (live) {
                            if constexpr (K16) {
                                u = *(const uint32_t *) ((const half *) k_row + kk);
                            } else {
                                const float2 v = *(const float2 *) ((const float *) k_row + kk);
                                const half2 hh = __floats2half2_rn(v.x, v.y);
                                u = *(const uint32_t *) &hh;
                            }
                        }
                        kf[n][ks][hf] = u;
                    }
                }
            }
    };
    if (V2) load_keys(0);
#pragma unroll 1
    for (int kp = 0; kp < n_pass; kp++) {
        if (smin && smin[kp >> KS] > s_last) {
            break;
        }
        const int64_t base = (int64_t) kp*KT;
        float mk[CJ];
        if (V2 && smin[n_pass128 + (kp >> KS)] <= s_first) {
#pragma unroll
            for (int j = 0; j < CJ; j++) mk[j] = 0.0f;
            vis = kp + 1;
        } else {
#pragma unroll
        for (int j = 0; j < CJ; j++) {
            const int32_t p = o_batch < n_batch && base + o_c + j < n_kv ? cpos[base + o_c + j] : -1;
            mk[j] = p >= 0 && p <= o_pos ? 0.0f : -INFINITY;
        }
        {
            bool any = false;
#pragma unroll
            for (int j = 0; j < CJ; j++) {
                any = any || mk[j] > -INFINITY;
            }
            if (any) {
                vis = kp + 1;
            }
        }
        }
        __syncthreads();
        const bool scored = vis == kp + 1;
        if (scored) {
            if (!V2) load_keys(base);
#pragma unroll
            for (int gg = 0; gg < TOK/16; gg++) {
                float acc[NH][2][4];
#pragma unroll
                for (int h = 0; h < NH; h++)
#pragma unroll
                    for (int n = 0; n < 2; n++)
#pragma unroll
                        for (int q = 0; q < 4; q++) acc[h][n][q] = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 8; ks++) {
#pragma unroll
                    for (int h = 0; h < NH; h++) {
                        // V2: the row's 16-byte groups swapped by the row (no bank conflict at a row of 128)
                        const uint32_t * ar0 = (const uint32_t *) (qs + (h*TOK + 16*gg + g)*QLD);
                        const uint32_t * ar1 = (const uint32_t *) (qs + (h*TOK + 16*gg + g + 8)*QLD);
                        const int w0 = V2 ? (8*ks + tig) ^ (4*g) : 8*ks + tig, w1 = V2 ? (8*ks + 4 + tig) ^ (4*g) : 8*ks + 4 + tig;
                        const uint32_t A0 = ar0[w0], A1 = ar1[w0], A2 = ar0[w1], A3 = ar1[w1];
#pragma unroll
                        for (int n = 0; n < 2; n++) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(acc[h][n][0]), "+f"(acc[h][n][1]), "+f"(acc[h][n][2]), "+f"(acc[h][n][3])
                                : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(kf[n][ks][0]), "r"(kf[n][ks][1]));
                        }
                    }
                }
#pragma unroll
                for (int n = 0; n < 2; n++)
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const int tk = 16*gg + g + 8*(q >> 1);
                        float score = 0.0f;
#pragma unroll
                        for (int h = 0; h < NH; h++) {
                            score += fmaxf(acc[h][n][q], 0.0f)*ws[h][tk];
                        }
                        sc[tk][16*warp + 8*n + 2*tig + (q & 1)] = score;
                    }
            }
        }
        if (V2 && kp + 1 < n_pass) load_keys(base + KT);
        __syncthreads();
        {
            const int64_t thr = s_thr[o_r];
            const int     n0  = s_cnt[o_r];
            uint32_t ok[CJ];
            uint32_t sel = 0;
#pragma unroll
            for (int j = 0; j < CJ; j++) {
                const float v = (scored ? sc[o_r][o_c + j] : 0.0f) + mk[j];
                ok[j] = li_float_to_ord_nv(v);
                if (o_batch < n_batch && base + o_c + j < n_kv && (int64_t) ok[j] > thr) {
                    sel |= 1u << j;
                }
            }
            const int cnt = __popc(sel);
            int incl = cnt;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const int x = __shfl_up_sync(0xffffffffu, incl, d, 8);
                if ((lane & 7) >= d) {
                    incl += x;
                }
            }
            int pos = n0 + incl - cnt;
#pragma unroll
            for (int j = 0; j < CJ; j++) {
                if ((sel >> j) & 1) {
                    c_row[pos++] = make_uint2(ok[j], (uint32_t) (base + o_c + j));
                }
            }
            if ((lane & 7) == 7 && o_batch < n_batch) {
                s_cnt[o_r] = n0 + incl;
                if (V2 && n0 + incl > LI_TOPK_CAP_NV - KT) s_need = kp + 1;
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int r = warp; r < TOK; r += NW) {
            const int n = s_cnt[r];
            if (start_batch + r < n_batch && (V2 ? (s_need == kp + 1 && n > k_top) : n > LI_TOPK_CAP_NV - KT)) {
                li_topk_compact_nv<V2>(cand + (start_batch + r)*LI_TOPK_CAP_NV, n, k_top, lane, &s_cnt[r], &s_thr[r]);
            }
        }
        __syncthreads();
    }
#pragma unroll 1
    for (int r = warp; r < TOK; r += NW) {
        if (start_batch + r >= n_batch) {
            continue;
        }
        uint2 * c = cand + (start_batch + r)*LI_TOPK_CAP_NV;
        const int n = s_cnt[r];
        if (n > k_top) {
            li_topk_compact_nv<V2>(c, n, k_top, lane, &s_cnt[r], &s_thr[r]);
        }
        __syncwarp();
        int32_t * d_idx = dst + (start_batch + r)*k_top;
        float   * d_sc  = (float *) (dst + n_batch*k_top) + (start_batch + r)*k_top;
        const bool uncut = s_thr[r] < 0;
        const int nn = s_cnt[r];
        for (int j = lane; j < k_top; j += 32) {
            const uint2 v = j < nn ? c[j] : make_uint2(li_float_to_ord_nv(-INFINITY), uncut ? (uint32_t) j : 0u);
            d_idx[j] = (int32_t) v.y;
            d_sc[j]  = li_ord_to_float_nv(v.x);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, dst, cand, n_batch, n_kv, k_top, nbq1, nbq2, nbk2, nbw1, k_idx, cpos, tpos, smin);
    NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
}

static bool lightning_indexer_topk_nv_device(const int cc) {
    static const bool on = !getenv("GGML_CUDA_INDEXER_TOPK_NV") || atoi(getenv("GGML_CUDA_INDEXER_TOPK_NV")) != 0;
    return on && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// the scratch of the fused top-k (the candidates), 0 where the node is not one or its kernel does not run
size_t ggml_cuda_lightning_indexer_scratch_size(const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (dst->op != GGML_OP_LIGHTNING_INDEXER || ggml_get_op_params_i32(dst, GGML_LIGHTNING_INDEXER_TOPK_PARAM) <= 0) {
        return 0;
    }
    return (size_t) dst->src[0]->ne[2]*LI_TOPK_CAP*sizeof(uint2);
#elif !defined(GGML_USE_MUSA)
    if (dst->op != GGML_OP_LIGHTNING_INDEXER || ggml_get_op_params_i32(dst, GGML_LIGHTNING_INDEXER_TOPK_PARAM) <= 0 ||
        !lightning_indexer_topk_nv_device(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return 0;
    }
    return (size_t) dst->src[0]->ne[2]*LI_TOPK_CAP_NV*sizeof(uint2);
#else
    GGML_UNUSED(dst);
    return 0;
#endif // defined(GGML_USE_HIP)
}

// whether every device runs the fused top-k (ggml_moe_cache.indexer_topk)
bool ggml_cuda_lightning_indexer_topk_available() {
#if defined(GGML_USE_HIP)
    static const bool on = !getenv("GGML_CUDA_INDEXER_TOPK") || atoi(getenv("GGML_CUDA_INDEXER_TOPK")) != 0;
    const ggml_cuda_device_info & info = ggml_cuda_info();
    for (int i = 0; on && i < info.device_count; i++) {
        if (!lightning_indexer_topk_device(info.devices[i].cc)) {
            return false;
        }
    }
    return on && info.device_count > 0;
#elif !defined(GGML_USE_MUSA)
    const ggml_cuda_device_info & info = ggml_cuda_info();
    for (int i = 0; i < info.device_count; i++) {
        if (!lightning_indexer_topk_nv_device(info.devices[i].cc)) {
            return false;
        }
    }
    return info.device_count > 0;
#else
    return false;
#endif // defined(GGML_USE_HIP)
}

static void ggml_cuda_lightning_indexer_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const int32_t * k_idx = nullptr;
    ggml_tensor k_rows;
    if (const ggml_tensor * gr = ggml_cuda_gathered_rows_of(ctx, k)) {
        k_idx  = (const int32_t *) gr->src[1]->data;
        k_rows = *k;
        k_rows.type  = gr->src[0]->type;
        k_rows.data  = gr->src[0]->data;
        k_rows.nb[0] = ggml_type_size(k_rows.type);
        k_rows.nb[1] = ggml_row_size(k_rows.type, k->ne[0]);
        k_rows.nb[2] = gr->src[0]->nb[1];
        k_rows.nb[3] = k_rows.nb[2]*k->ne[2];
        k = &k_rows;
    }
    const ggml_tensor * w = dst->src[2];
    const int32_t * cpos = (const int32_t *) dst->src[3]->data;
    const int32_t * tpos = (const int32_t *) dst->src[GGML_LIGHTNING_INDEXER_TOK_POS_SRC]->data;
    const int k_top = ggml_get_op_params_i32(dst, GGML_LIGHTNING_INDEXER_TOPK_PARAM);
    const int64_t n_batch = q->ne[2], n_kv = k->ne[2];
    GGML_ASSERT(q->ne[0] == 128 && q->ne[1] == 4 && q->ne[3] == 1 && (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32));
    GGML_ASSERT(k_top > 0 && k_top <= LI_TOPK_CAP - 128 && n_kv >= k_top && n_kv <= INT32_MAX);
    GGML_ASSERT(q->nb[0] == sizeof(float) && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 && (uintptr_t) q->data % 16 == 0);
    GGML_ASSERT(k->nb[2] % 16 == 0 && (uintptr_t) k->data % 16 == 0 && (uintptr_t) cpos % 16 == 0);

    const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
    const size_t need = (size_t) n_batch*LI_TOPK_CAP*sizeof(uint2);
    ggml_cuda_pool_alloc<uint2> cand_alloc(ctx.pool());
    uint2 * cand = nullptr;
    if (scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= need) {
        cand = (uint2 *) scratch_t->data;
    } else {
        cand = cand_alloc.alloc((size_t) n_batch*LI_TOPK_CAP);
    }
    // the passes' suffix minima of the keys' positions (lightning_indexer_pass_smin): a block of queries stops at the
    // first pass it cannot see (the last ~ubatch / depth of the passes masked). GGML_CUDA_INDEXER_STOP=0: every pass
    static const bool stop_on = !getenv("GGML_CUDA_INDEXER_STOP") || atoi(getenv("GGML_CUDA_INDEXER_STOP")) != 0;
    const int n_pass = (int) ((n_kv + 127)/128);
    ggml_cuda_pool_alloc<int32_t> smin_alloc(ctx.pool());
    int32_t * smin = nullptr;
    if (stop_on) {
        smin = smin_alloc.alloc(n_pass);
        lightning_indexer_pass_smin<<<1, 1024, 0, ctx.stream()>>>(cpos, n_kv, n_pass, smin);
    }
    const dim3 block(32, 8);
    const dim3 grid(1, (unsigned) ((n_batch + LIGHTNING_INDEXER_F16_TOK - 1)/LIGHTNING_INDEXER_F16_TOK), 1);
#define LI_TOPK(K16) lightning_indexer_topk_f16<K16><<<grid, block, 0, ctx.stream()>>>((const float *) q->data, (const char *) k->data, \
        (const float *) w->data, (int32_t *) dst->data, cand, n_batch, n_kv, k_top, q->nb[1], q->nb[2], k->nb[2], w->nb[1], k_idx, cpos, tpos, smin)
    if (k->type == GGML_TYPE_F16) {
        LI_TOPK(true);
    } else {
        LI_TOPK(false);
    }
#undef LI_TOPK
#elif !defined(GGML_USE_MUSA)
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const int32_t * k_idx = nullptr;
    ggml_tensor k_rows;
    if (const ggml_tensor * gr = ggml_cuda_gathered_rows_of(ctx, k)) {
        k_idx  = (const int32_t *) gr->src[1]->data;
        k_rows = *k;
        k_rows.type  = gr->src[0]->type;
        k_rows.data  = gr->src[0]->data;
        k_rows.nb[0] = ggml_type_size(k_rows.type);
        k_rows.nb[1] = ggml_row_size(k_rows.type, k->ne[0]);
        k_rows.nb[2] = gr->src[0]->nb[1];
        k_rows.nb[3] = k_rows.nb[2]*k->ne[2];
        k = &k_rows;
    }
    const ggml_tensor * w = dst->src[2];
    const int32_t * cpos = (const int32_t *) dst->src[3]->data;
    const int32_t * tpos = (const int32_t *) dst->src[GGML_LIGHTNING_INDEXER_TOK_POS_SRC]->data;
    const int k_top = ggml_get_op_params_i32(dst, GGML_LIGHTNING_INDEXER_TOPK_PARAM);
    const int64_t n_batch = q->ne[2], n_kv = k->ne[2];
    GGML_ASSERT(q->ne[0] == 128 && q->ne[1] == 4 && q->ne[3] == 1 && (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32));
    GGML_ASSERT(k_top > 0 && k_top <= LI_TOPK_CAP_NV - 128 && n_kv >= k_top && n_kv <= INT32_MAX);
    GGML_ASSERT(q->nb[0] == sizeof(float) && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 && (uintptr_t) q->data % 16 == 0);
    GGML_ASSERT(k->nb[2] % 16 == 0 && (uintptr_t) k->data % 16 == 0 && (uintptr_t) cpos % 16 == 0);

    const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
    const size_t need = (size_t) n_batch*LI_TOPK_CAP_NV*sizeof(uint2);
    ggml_cuda_pool_alloc<uint2> cand_alloc(ctx.pool());
    uint2 * cand = nullptr;
    if (scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= need) {
        cand = (uint2 *) scratch_t->data;
    } else {
        cand = cand_alloc.alloc((size_t) n_batch*LI_TOPK_CAP_NV);
    }
    static const bool stop_on = !getenv("GGML_CUDA_INDEXER_STOP") || atoi(getenv("GGML_CUDA_INDEXER_STOP")) != 0;
    const int n_pass = (int) ((n_kv + 127)/128);
    ggml_cuda_pool_alloc<int32_t> smin_alloc(ctx.pool());
    int32_t * smin = nullptr;
    if (stop_on) {
        smin = smin_alloc.alloc(2*n_pass);
        lightning_indexer_pass_smin_nv<<<1, 1024, 0, ctx.stream()>>>(cpos, n_kv, n_pass, smin);
    }
    // GGML_CUDA_INDEXER_V2 (the same selection whatever its value): 2 (the default) the keys to FP16 once a call, then blocks of 16
    // queries (lightning_indexer_topk_f16_nv<true, true, true>); 1 blocks of 32 queries on the keys as they are; 0 the former kernel
    static const int v2 = !stop_on ? 0 : getenv("GGML_CUDA_INDEXER_V2") ? atoi(getenv("GGML_CUDA_INDEXER_V2")) : 2;
    static constexpr size_t smem_v2 = 4*32*128*sizeof(half) + 32*128*sizeof(float), smem_t16 = 4*16*128*sizeof(half) + 16*64*sizeof(float);
    if (v2 != 0) {
        lightning_indexer_pass_max_nv<<<n_pass, 128, 0, ctx.stream()>>>(cpos, n_kv, smin + n_pass);
    }
    static bool attr_done[GGML_CUDA_MAX_DEVICES] = {};
    if (!attr_done[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(lightning_indexer_topk_f16_nv<true, false, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) LIGHTNING_INDEXER_NV_SMEM));
        CUDA_CHECK(cudaFuncSetAttribute(lightning_indexer_topk_f16_nv<false, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) LIGHTNING_INDEXER_NV_SMEM));
        CUDA_CHECK(cudaFuncSetAttribute(lightning_indexer_topk_f16_nv<true, true, false>,   cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_v2));
        CUDA_CHECK(cudaFuncSetAttribute(lightning_indexer_topk_f16_nv<false, true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_v2));
        CUDA_CHECK(cudaFuncSetAttribute(lightning_indexer_topk_f16_nv<true, true, true>,    cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_t16));
        attr_done[ctx.device] = true;
    }
    ggml_cuda_pool_alloc<uint32_t> k16_alloc(ctx.pool());
    const bool k_f16 = k->type == GGML_TYPE_F16;
#define LI_TOPK_NV(K16, V2, T16, KD, KNB, KIDX, TOKS, WARPS, SMEM) lightning_indexer_topk_f16_nv<K16, V2, T16><<<dim3(1, (unsigned) ((n_batch + TOKS - 1)/TOKS), 1), \
        dim3(32, WARPS), SMEM, ctx.stream()>>>((const float *) q->data, (const char *) (KD), (const float *) w->data, (int32_t *) dst->data, cand, n_batch, n_kv, k_top, \
        q->nb[1], q->nb[2], KNB, w->nb[1], KIDX, cpos, tpos, smin)
    if (v2 == 2) {
        uint32_t * k16 = k16_alloc.alloc((size_t) n_kv*64);
        lightning_indexer_keys_f16_nv<<<(unsigned) ((n_kv*64 + 255)/256), 256, 0, ctx.stream()>>>((const char *) k->data, k->nb[2], k_idx, n_kv, k_f16, k16);
        LI_TOPK_NV(true, true, true, k16, (size_t) 256, (const int32_t *) nullptr, 16, 4, smem_t16);
    } else if (v2 != 0) {
        if (k_f16) { LI_TOPK_NV(true, true, false, k->data, k->nb[2], k_idx, 32, 8, smem_v2); } else { LI_TOPK_NV(false, true, false, k->data, k->nb[2], k_idx, 32, 8, smem_v2); }
    } else {
        if (k_f16) { LI_TOPK_NV(true, false, false, k->data, k->nb[2], k_idx, 32, 8, LIGHTNING_INDEXER_NV_SMEM); } else { LI_TOPK_NV(false, false, false, k->data, k->nb[2], k_idx, 32, 8, LIGHTNING_INDEXER_NV_SMEM); }
    }
#undef LI_TOPK_NV
#else
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("fused indexer top-k: HIP only");
#endif // defined(GGML_USE_HIP)
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3, k_idx, n_live, cpos_d, tpos_d                                             \
        );                                                                                  \
    } else

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, GGML_LIGHTNING_INDEXER_TOPK_PARAM) > 0) {
        ggml_cuda_lightning_indexer_topk(ctx, dst);
        return;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];

    // keys gathered by a GET_ROWS left to this kernel (ggml_cuda_indexer_absorbs_gather): each key is read in its
    // source row, through the row indices, instead of in a gathered copy
    const int32_t * k_idx = nullptr;
    ggml_tensor k_rows;
    if (const ggml_tensor * gr = ggml_cuda_gathered_rows_of(ctx, k)) {
        k_idx  = (const int32_t *) gr->src[1]->data;
        k_rows = *k;
        k_rows.type  = gr->src[0]->type;
        k_rows.data  = gr->src[0]->data;
        k_rows.nb[0] = ggml_type_size(k_rows.type);
        k_rows.nb[1] = ggml_row_size(k_rows.type, k->ne[0]);
        k_rows.nb[2] = gr->src[0]->nb[1];
        k_rows.nb[3] = k_rows.nb[2]*k->ne[2];
        k = &k_rows;
    }

    // the live count (ggml_set_live_count): the vector kernel scores only those keys
    const ggml_tensor * lc = dst->src[GGML_LIVE_COUNT_SRC];
    const int32_t * n_live = lc ? (const int32_t *) lc->data + ggml_get_op_params_i32(dst, GGML_LIVE_COUNT_PARAM) : nullptr;

    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_I32);
    // an I32 mask: the keys' positions, the tokens' in src[GGML_LIGHTNING_INDEXER_TOK_POS_SRC] (ggml_lightning_indexer_pos)
    const int32_t * cpos_d = m->type == GGML_TYPE_I32 ? (const int32_t *) m->data : nullptr;
    const int32_t * tpos_d = cpos_d ? (const int32_t *) dst->src[GGML_LIGHTNING_INDEXER_TOK_POS_SRC]->data : nullptr;

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = cpos_d ? nullptr : (const half  *) m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            // use wmma kernel
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK = 8;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        {
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            // use wmma kernel
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK = 8;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_wmma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        {
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
#if defined(GGML_USE_HIP)
    } else if (n_embd == 128 && n_head == 4 && n_batch >= 64 && (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) &&
            lightning_indexer_f16_on(ggml_cuda_info().devices[ctx.device].cc) && nbq2 % 16 == 0 && nbq1 % 16 == 0 &&
            (uintptr_t) q_d % 16 == 0 && nbk2 % 16 == 0 && nbk3 % 16 == 0 && (uintptr_t) k_d % 16 == 0 &&
            (uintptr_t) cpos_d % 16 == 0) {
        // RDNA3: the matrix cores
        const dim3 block(32, 8);
        const dim3 grid((unsigned) ((n_kv + LIGHTNING_INDEXER_F16_KEYS - 1) / LIGHTNING_INDEXER_F16_KEYS),
                        (unsigned) ((n_batch + LIGHTNING_INDEXER_F16_TOK - 1) / LIGHTNING_INDEXER_F16_TOK), (unsigned) n_stream);
#define LI_F16(K16, POS) lightning_indexer_kernel_f16<K16, POS><<<grid, block, 0, ctx.stream()>>>(q_d, k_d, w_d, m_d, dst_d, \
            n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, k_idx, cpos_d, tpos_d)
        if (k->type == GGML_TYPE_F16) {
            if (cpos_d) { LI_F16(true, true); } else { LI_F16(true, false); }
        } else {
            if (cpos_d) { LI_F16(false, true); } else { LI_F16(false, false); }
        }
#undef LI_F16
#endif // defined(GGML_USE_HIP)
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    } else if (n_embd == 128 && n_head == 4 && n_batch >= 64 && (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) &&
            lightning_indexer_f16_nv_on(cc) && nbq2 % 16 == 0 && nbq1 % 16 == 0 &&
            (uintptr_t) q_d % 16 == 0 && nbk2 % 16 == 0 && nbk3 % 16 == 0 && (uintptr_t) k_d % 16 == 0 &&
            nb1 % 16 == 0 && (uintptr_t) dst_d % 16 == 0) {
        // NVIDIA: the tensor cores (lightning_indexer_kernel_f16_nv)
        const dim3 block(32, 8);
        const dim3 grid((unsigned) ((n_kv + LIGHTNING_INDEXER_NV_KEYS - 1) / LIGHTNING_INDEXER_NV_KEYS),
                        (unsigned) ((n_batch + LIGHTNING_INDEXER_NV_TOK - 1) / LIGHTNING_INDEXER_NV_TOK), (unsigned) n_stream);
        static bool configured[GGML_CUDA_MAX_DEVICES] = {};
        if (!configured[device]) {
            CUDA_CHECK(cudaFuncSetAttribute(lightning_indexer_kernel_f16_nv<true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) LIGHTNING_INDEXER_NV_SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(lightning_indexer_kernel_f16_nv<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) LIGHTNING_INDEXER_NV_SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(lightning_indexer_kernel_f16_nv<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) LIGHTNING_INDEXER_NV_SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(lightning_indexer_kernel_f16_nv<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) LIGHTNING_INDEXER_NV_SMEM));
            configured[device] = true;
        }
#define LI_F16_NV(K16, POS) lightning_indexer_kernel_f16_nv<K16, POS><<<grid, block, LIGHTNING_INDEXER_NV_SMEM, ctx.stream()>>>(q_d, k_d, w_d, m_d, dst_d, \
            n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3, k_idx, cpos_d, tpos_d)
        if (k->type == GGML_TYPE_F16) {
            if (cpos_d) { LI_F16_NV(true, true); } else { LI_F16_NV(true, false); }
        } else {
            if (cpos_d) { LI_F16_NV(false, true); } else { LI_F16_NV(false, false); }
        }
#undef LI_F16_NV
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    // the fused top-k: the RDNA3 kernel's shape only (ggml_cuda_lightning_indexer_topk)
    if (ggml_get_op_params_i32(dst, GGML_LIGHTNING_INDEXER_TOPK_PARAM) > 0) {
#if defined(GGML_USE_HIP)
        const int k_top = ggml_get_op_params_i32(dst, GGML_LIGHTNING_INDEXER_TOPK_PARAM);
        return lightning_indexer_topk_device(ggml_cuda_info().devices[device].cc) && neq1 == 4 && neq3 == 1 &&
            (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32) && m->type == GGML_TYPE_I32 &&
            k_top <= LI_TOPK_CAP - 128 && nek2 >= k_top && nbq0 == sizeof(float) && nbq1 % 16 == 0 && nbq2 % 16 == 0 && nbk2 % 16 == 0;
#elif !defined(GGML_USE_MUSA)
        const int k_top = ggml_get_op_params_i32(dst, GGML_LIGHTNING_INDEXER_TOPK_PARAM);
        return lightning_indexer_topk_nv_device(ggml_cuda_info().devices[device].cc) && neq1 == 4 && neq3 == 1 &&
            (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32) && m->type == GGML_TYPE_I32 &&
            k_top <= LI_TOPK_CAP_NV - 128 && nek2 >= k_top && nbq0 == sizeof(float) && nbq1 % 16 == 0 && nbq2 % 16 == 0 && nbk2 % 16 == 0;
#else
        return false;
#endif // defined(GGML_USE_HIP)
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 4) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}
