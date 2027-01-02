// ggml_qsa_decode: the QSA attention of a few queries in one op, every size the cache's and the live counts read on the
// device (meta), so that a graph captured once serves every context length (as Basalt's step state). Five launches:
//   1. the indexer's score of every live pool visible to the query, -inf for the others (up to max(live, n_top) columns,
//      what the top-k reads);
//   2. the top n_top pools (the radix top-k; with no more live pools than n_top, written without its passes);
//   3. the visible cells of the chosen pools and of the tail, in order, first: their count, the attention's mask (0 for
//      them, -inf after) and its KV length (the count rounded up to FATTN_KQ_STRIDE);
//   4. those cells' K and V rows to F16 (zeros up to the KV length, nothing past it);
//   5. the flash attention over them, stopped at that KV length.
#include "qsa-decode.cuh"
#include "gdn-block.cuh"
#include "block-wait.cuh"
#include "hc-tiles.cuh"
#include "fattn.cuh"
#include "fattn-common.cuh"
#include "mk.cuh"
#include "top-k.cuh"
#include "getrows-body.cuh"
#include "fwht-gate-body.cuh"

#include <cstdint>

static __device__ __forceinline__ float qsa_dec_load(const char * row, const int type, const int i) {
    switch (type) {
        case GGML_TYPE_F32: return ((const float *) row)[i];
        case GGML_TYPE_F16: return __half2float(((const half *) row)[i]);
        case GGML_TYPE_Q8_0: {
            const block_q8_0 * b = (const block_q8_0 *) row + i / QK8_0;
            return __half2float(b->d) * (float) b->qs[i % QK8_0];
        }
        default: {   // GGML_TYPE_Q4_0
            const block_q4_0 * b = (const block_q4_0 *) row + i / QK4_0;
            const int j = i % QK4_0;
            const int q = j < QK4_0/2 ? (b->qs[j] & 0xF) : (b->qs[j - QK4_0/2] >> 4);
            return __half2float(b->d) * (float) (q - 8);
        }
    }
}

struct qsa_dec_args {
    const float * idx_q; const char * idx_k; const int32_t * members; const int32_t * tail; const int32_t * cell_pos;
    const int32_t * tok_pos; const int32_t * tok_rank; const int32_t * meta; const char * k; const char * v;
    float idx_scale;
    int idx_dim, n_idx_h, kpool, n_pool, n_top, n_tail, n_cells, n_t, n_kvh, D, n_sel;
    int idx_type, k_type, v_type;
    size_t s_idx_q1, s_idx_q2, s_idx_k, s_tail, k_nb1, k_nb2, v_nb1, v_nb2;
    float * score; int32_t * top; int32_t * rows; int32_t * cnt; int32_t * kv_max; half * mask; half * k16; half * v16;
};

// 1. a warp per pool (its key read once, the dimensions over the lanes), the query's indexer heads in shared memory. With no
// more live pools than n_top every visible one is chosen: 0 for them, no product
static constexpr int QSA_DEC_SCORE_WARPS = 8;

static __global__ void k_qsa_dec_score(const qsa_dec_args a) {
    extern __shared__ float s_q[];   // [n_idx_h * idx_dim]
    const int t = blockIdx.y;
    const int n_real = min(a.n_pool, max(a.meta[1], 0));
    const int p0 = blockIdx.x*QSA_DEC_SCORE_WARPS;
    if (p0 >= max(n_real, a.n_top) || p0 >= a.n_pool) {
        return;   // never read by the top-k
    }
    const bool all = n_real <= a.n_top;
    if (!all) {
        for (int i = threadIdx.x; i < a.n_idx_h*a.idx_dim; i += blockDim.x) {
            const int h = i / a.idx_dim, d = i % a.idx_dim;
            s_q[i] = *(const float *) ((const char *) a.idx_q + h*a.s_idx_q1 + t*a.s_idx_q2 + d*sizeof(float));
        }
        __syncthreads();
    }
    const int p = p0 + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (p >= max(n_real, a.n_top) || p >= a.n_pool) {
        return;
    }
    const int32_t pool_base = a.meta[0] < 0 ? 0 : a.meta[0];
    float * dst = a.score + (size_t) t*a.n_pool;
    if (p >= n_real || pool_base + (p + 1)*a.kpool - 1 > a.tok_rank[t]) {
        if (lane == 0) {
            dst[p] = -INFINITY;
        }
        return;
    }
    if (all) {
        if (lane == 0) {
            dst[p] = 0.0f;
        }
        return;
    }
    const char * kr = a.idx_k + (size_t) a.members[(size_t) p*a.kpool + a.kpool - 1]*a.s_idx_k;
    float kv[8];   // idx_dim <= 8*WARP_SIZE
    const int nd = (a.idx_dim + WARP_SIZE - 1) / WARP_SIZE;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = lane + j*WARP_SIZE;
        kv[j] = j < nd && d < a.idx_dim ? qsa_dec_load(kr, a.idx_type, d) : 0.0f;
    }
    float sc = 0.0f;
    for (int h = 0; h < a.n_idx_h; ++h) {
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int dd = lane + j*WARP_SIZE;
            if (j < nd && dd < a.idx_dim) {
                d += s_q[h*a.idx_dim + dd]*kv[j];
            }
        }
        d = warp_reduce_sum(d);
        sc += a.idx_scale*fmaxf(d, 0.0f);
    }
    if (lane == 0) {
        dst[p] = sc;
    }
}

// 1, a q8_0 indexer key (idx_dim = 128): 8 lanes per pool (16 values each, half a block), 4 pools per warp, every query
// of the batch in the block (each key read once): a pool's product per head reduced over its 8 lanes
static constexpr int QSA_DEC_SQ_POOLS = 32;   // per block of 256 threads
static constexpr int QSA_DEC_SQ_MAX_T = 8;

static __global__ void k_qsa_dec_score_q8(const qsa_dec_args a) {
    extern __shared__ float s_q[];   // [n_t][n_idx_h][128]
    const int n_real = min(a.n_pool, max(a.meta[1], 0));
    const int p0 = blockIdx.x*QSA_DEC_SQ_POOLS;
    const int n_cols = max(n_real, a.n_top);
    if (p0 >= n_cols || p0 >= a.n_pool) {
        return;
    }
    const bool all = n_real <= a.n_top;
    const int nq = a.n_idx_h*128;
    if (!all) {
        for (int i = threadIdx.x; i < a.n_t*nq; i += blockDim.x) {
            const int t = i / nq, h = (i % nq) / 128, d = i % 128;
            s_q[i] = *(const float *) ((const char *) a.idx_q + h*a.s_idx_q1 + t*a.s_idx_q2 + d*sizeof(float));
        }
        __syncthreads();
    }
    const int p = p0 + threadIdx.x / 8;
    const int l = threadIdx.x % 8;   // values 16*l .. 16*l + 15
    if (p >= n_cols || p >= a.n_pool) {
        return;
    }
    const bool live = p < n_real;
    float kv[16];
    if (live && !all) {
        const block_q8_0 * b = (const block_q8_0 *) (a.idx_k + (size_t) a.members[(size_t) p*a.kpool + a.kpool - 1]*a.s_idx_k) + l / 2;
        const float d = __half2float(b->d);
        const uint16_t * qs = (const uint16_t *) b->qs + (l % 2)*8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t w = qs[j];
            kv[2*j + 0] = d * (float) (int8_t) (w & 0xFF);
            kv[2*j + 1] = d * (float) (int8_t) (w >> 8);
        }
    }
    const int32_t pool_base = a.meta[0] < 0 ? 0 : a.meta[0];
    for (int t = 0; t < a.n_t; ++t) {
        const bool vis = live && pool_base + (p + 1)*a.kpool - 1 <= a.tok_rank[t];
        float sc = 0.0f;
        if (vis && !all) {
            for (int h = 0; h < a.n_idx_h; ++h) {
                const float * qh = s_q + t*nq + h*128 + 16*l;
                float dp = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    dp += qh[j]*kv[j];
                }
                dp += __shfl_xor_sync(0xffffffff, dp, 1, 8);
                dp += __shfl_xor_sync(0xffffffff, dp, 2, 8);
                dp += __shfl_xor_sync(0xffffffff, dp, 4, 8);
                sc += a.idx_scale*fmaxf(dp, 0.0f);
            }
        }
        if (l == 0) {
            a.score[(size_t) t*a.n_pool + p] = vis ? sc : -INFINITY;
        }
    }
}

// 1, q8_0 indexer key, 4 indexer heads (16 Dec., after Citron's qwen4_select STAGE 0): one row per blockIdx.y, the row's
// query in registers, 16 lanes per pool (lane t: channel pairs 2t + 32k, k < 4: one 32-bit load per q8_0 block), one
// accumulator per head, the pools strided over QSA_DEC_SC_GROUPS blocks. Standalone bench (65k cells, 5 rows): 64 -> 45 us
// cold, 58 -> 27 warm (the shared-memory query, the single FMA chain and the ds_bpermute reductions of k_qsa_dec_score_q8).
// Sums in another order: scores within ~3e-4 relative. GGML_CUDA_QSA_SCORE_CIT=0: k_qsa_dec_score_q8
static constexpr int QSA_DEC_SC_GROUPS = 256;

template <bool identity>
static __global__ void __launch_bounds__(256) k_qsa_dec_score_q8_rows(const qsa_dec_args a) {
    const int row = blockIdx.y;
    const int n_real = min(a.n_pool, max(a.meta[1], 0));
    const int n_cols = min(max(n_real, a.n_top), a.n_pool);
    const bool all = n_real <= a.n_top;
    const int t = threadIdx.x % 16, cl = threadIdx.x / 16;
    float2 q[4][4];
    if (!all) {
        const char * qr = (const char *) a.idx_q + row*a.s_idx_q2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                q[k][h] = *(const float2 *) (qr + h*a.s_idx_q1 + 2*(t + 16*k)*sizeof(float));
            }
        }
    }
    const int32_t pool_base = a.meta[0] < 0 ? 0 : a.meta[0];
    const int32_t rank = a.tok_rank[row];
    float * dst = a.score + (size_t) row*a.n_pool;
    for (int first = 16*blockIdx.x; first < n_cols; first += 16*gridDim.x) {
        const int p = first + cl;
        const bool vis = p < n_real && pool_base + (p + 1)*a.kpool - 1 <= rank;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (vis && !all) {
            const int32_t cell = identity && a.meta[0] < 0 ? p*a.kpool + a.kpool - 1 : a.members[(size_t) p*a.kpool + a.kpool - 1];
            const block_q8_0 * b = (const block_q8_0 *) (a.idx_k + (size_t) cell*a.s_idx_k);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float d = __half2float(b[k].d);
                const uint16_t w = *(const uint16_t *) (b[k].qs + 2*t);
                const float k0 = d*(float) (int8_t) (w & 0xFF);
                const float k1 = d*(float) (int8_t) (w >> 8);
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    s[h] += k0*q[k][h].x + k1*q[k][h].y;
                }
            }
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                s[h] += __shfl_xor_sync(0xffffffff, s[h], o, 16);
            }
        }
        if (t == 0 && p < n_cols) {
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                sc += a.idx_scale*fmaxf(s[h], 0.0f);
            }
            dst[p] = vis ? sc : -INFINITY;
        }
    }
}

// 3. a block per query: the visible cells in entry order (the chosen pools' members, then the tail), by chunks per thread
static constexpr int QSA_DEC_THREADS = 256;
static constexpr int QSA_DEC_CT_THREADS = 1024;   // the compaction's

static __device__ __forceinline__ int32_t qsa_dec_cell(const qsa_dec_args & a, const int t, const int j, const int n_real) {
    const int n_pooled = a.n_top*a.kpool;
    int32_t c;
    if (j < n_pooled) {
        const int p = a.top ? a.top[(size_t) t*a.n_top + j / a.kpool] : j / a.kpool;   // no top-k: every live block, in order
        const int32_t pool_base = a.meta[0] < 0 ? 0 : a.meta[0];
        if (p < 0 || p >= n_real || pool_base + (p + 1)*a.kpool - 1 > a.tok_rank[t]) {
            return -1;
        }
        c = a.members[(size_t) p*a.kpool + j % a.kpool];
    } else {
        c = *(const int32_t *) ((const char *) a.tail + t*a.s_tail + (j - n_pooled)*sizeof(int32_t));
    }
    if (c < 0 || c >= a.n_cells) {
        return -1;
    }
    const int32_t pc = a.cell_pos[c];
    return pc >= 0 && pc <= a.tok_pos[t] ? c : -1;
}

static __global__ void k_qsa_dec_compact(const qsa_dec_args a) {
    const int t = blockIdx.x;
    const int n_real = min(a.n_pool, max(a.meta[1], 0));
    const int n_e = a.n_top*a.kpool + a.n_tail;
    const int per = (n_e + QSA_DEC_CT_THREADS - 1) / QSA_DEC_CT_THREADS;
    const int j0 = threadIdx.x*per, j1 = min(n_e, j0 + per);
    int n = 0;
    for (int j = j0; j < j1; ++j) {
        n += qsa_dec_cell(a, t, j, n_real) >= 0;
    }
    __shared__ int s_n[QSA_DEC_CT_THREADS];
    s_n[threadIdx.x] = n;
    __syncthreads();
    for (int off = 1; off < QSA_DEC_CT_THREADS; off <<= 1) {   // inclusive scan
        const int add = threadIdx.x >= off ? s_n[threadIdx.x - off] : 0;
        __syncthreads();
        s_n[threadIdx.x] += add;
        __syncthreads();
    }
    int o = s_n[threadIdx.x] - n;
    int32_t * rows = a.rows + (size_t) t*a.n_sel;
    for (int j = j0; j < j1; ++j) {
        const int32_t c = qsa_dec_cell(a, t, j, n_real);
        if (c >= 0) {
            rows[o++] = c;
        }
    }
    const int total = s_n[QSA_DEC_CT_THREADS - 1];
    const int kv_max = min(a.n_sel, (total + FATTN_KQ_STRIDE - 1) / FATTN_KQ_STRIDE * FATTN_KQ_STRIDE);
    half * mask = a.mask + (size_t) t*a.n_sel;
    for (int i = threadIdx.x; i < a.n_sel; i += QSA_DEC_CT_THREADS) {
        mask[i] = i < total ? __float2half(0.0f) : __float2half(-INFINITY);
        if (i >= total) {
            // past the count: cell 0 (finite, masked) up to the KV length, then nothing to gather (get_rows_q skips -2).
            // Under CUDA every row past the count is cell 0: the tensor-core attention (stream-k, several blocks a tile)
            // runs a block's first batch even past the KV length, and a NaN left in rows that were not gathered makes
            // the output NaN (QSA_DECODE with 2 and 4 queries; a short answer made of token 0, no draft accepted).
            // RTX 4090, a launch: the gather 6.7 us against 3.5 on a short context, 11.1 either way after 19k tokens;
            // the attention a block a tile instead (it stops at the KV length) 8.4 us against 7.0 + 2.6, 40.8 against
            // 11.6 after 19k tokens
#if defined(GGML_USE_HIP)
            rows[i] = i < kv_max ? 0 : -2;
#else
            rows[i] = 0;
#endif // defined(GGML_USE_HIP)
        }
    }
    if (threadIdx.x == 0) {
        a.cnt[t]    = total;
        a.kv_max[t] = kv_max;
    }
}

// 4. a warp per (row, query): its K and V rows of every KV head to F16, zeros past the count, nothing past the KV length
static constexpr int QSA_DEC_GATHER_ROWS = QSA_DEC_THREADS / WARP_SIZE;

static __global__ void k_qsa_dec_gather(const qsa_dec_args a) {
    const int t = blockIdx.y;
    const int i = blockIdx.x*QSA_DEC_GATHER_ROWS + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
#if defined(GGML_USE_HIP)
    if (i >= a.kv_max[t]) {
        return;
    }
#endif // defined(GGML_USE_HIP)
    const int32_t c = i < a.cnt[t] ? a.rows[(size_t) t*a.n_sel + i] : -1;
    const size_t o = ((size_t) t*a.n_sel + i)*a.n_kvh*a.D;
    for (int h = 0; h < a.n_kvh; ++h) {
        const char * kr = c >= 0 ? a.k + (size_t) c*a.k_nb2 + h*a.k_nb1 : nullptr;
        const char * vr = c >= 0 ? a.v + (size_t) c*a.v_nb2 + h*a.v_nb1 : nullptr;
        for (int d = lane; d < a.D; d += WARP_SIZE) {
            a.k16[o + (size_t) h*a.D + d] = __float2half(kr ? qsa_dec_load(kr, a.k_type, d) : 0.0f);
            a.v16[o + (size_t) h*a.D + d] = __float2half(vr ? qsa_dec_load(vr, a.v_type, d) : 0.0f);
        }
    }
}

// 4, a q8_0 / q4_0 K or V whose cells hold their heads adjacent: get_rows_q's rows (K and V in one launch, blockIdx.z)
static __global__ void k_qsa_dec_gather_q(const get_rows_q_args ak, const get_rows_q_args av) {
    get_rows_q_body(blockIdx.z == 0 ? ak : av, blockIdx.x, threadIdx.x);
}

// 3 + 4 without the compaction (16 Dec.; Citron's sparse_tiles reads its chosen pools in place): slot j of query t is the
// j-th cell of the chosen pools (min(live pools, n_top) of them: the top-k's first entries), then the tail; a slot whose cell
// is not visible keeps its place, masked (-inf) and gathered from cell 0 (finite: see k_qsa_dec_compact). The attention's
// KV length: the pooled and tail slots, padded. The same cells as the compaction, a few masked holes among them.
// GGML_CUDA_QSA_COMPACT=1: k_qsa_dec_compact then k_qsa_dec_gather_q
template <bool identity>
static __device__ __forceinline__ int32_t qsa_dec_cell_direct(const qsa_dec_args & a, const int t, const int j, const int n_real,
        const int n_p) {
    int32_t c;
    if (j < n_p) {
        const int p = a.top ? a.top[(size_t) t*a.n_top + j / a.kpool] : j / a.kpool;   // no top-k: every live block, in order
        const int32_t pool_base = a.meta[0] < 0 ? 0 : a.meta[0];
        if (p < 0 || p >= n_real || pool_base + (p + 1)*a.kpool - 1 > a.tok_rank[t]) {
            return -1;
        }
        if (identity && a.meta[0] < 0) {
            // by order (meta[0] = -1): k_qsa_pool_layout's members are the identity (member i of the live pools is cell
            // i), and a pool ending at or before the query's rank holds cells of lower rank, at or before its position
            return p*a.kpool + j % a.kpool;
        }
        c = a.members[(size_t) p*a.kpool + j % a.kpool];
    } else {
        if (j - n_p >= a.n_tail) {
            return -1;
        }
        c = *(const int32_t *) ((const char *) a.tail + t*a.s_tail + (j - n_p)*sizeof(int32_t));
    }
    if (c < 0 || c >= a.n_cells) {
        return -1;
    }
    const int32_t pc = a.cell_pos[c];
    return pc >= 0 && pc <= a.tok_pos[t] ? c : -1;
}

template <bool identity>
static __global__ void k_qsa_dec_gather_direct(const qsa_dec_args a, const get_rows_q_args ak, const get_rows_q_args av) {
    const int n_real = min(a.n_pool, max(a.meta[1], 0));
    const int n_p = min(n_real, a.n_top)*a.kpool;
    const int kv_max = min(a.n_sel, (n_p + a.n_tail + FATTN_KQ_STRIDE - 1) / FATTN_KQ_STRIDE * FATTN_KQ_STRIDE);
    const int r = blockIdx.x*GET_ROWS_Q_ROWS_PER_BLOCK + threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    if (r >= a.n_sel*a.n_t) {
        return;
    }
    const int i = r % a.n_sel, t = r / a.n_sel;
    if (blockIdx.z == 0 && i == 0 && lane == 0) {
        a.cnt[t]    = n_p + a.n_tail;
        a.kv_max[t] = kv_max;
    }
    if (i >= kv_max) {
        return;   // past the attention's KV length: never read
    }
    const int32_t c = qsa_dec_cell_direct<identity>(a, t, i, n_real, n_p);
    if (blockIdx.z == 0 && lane == 0) {
        a.mask[(size_t) t*a.n_sel + i] = c >= 0 ? __float2half(0.0f) : __float2half(-INFINITY);
    }
    get_rows_q_copy(blockIdx.z == 0 ? ak : av, i, t, 0, c >= 0 ? c : 0, lane);
}

// 16 Dec.: ported from ~/avalon-hipport (1816d87f9) to read the chosen cells in place (Citron's sparse_tiles)
// GGML_CUDA_QSA_ATTN (on by default on CUDA, off on HIP: see the launch; 0: the compaction, gather and flash attention below): steps 3 to 5 in two
// launches, as Basalt's verify_attn: the attention reads each chosen cell's K and V where they are, by the entries (the
// chosen pools' members, then the tail), with no compaction, no F16 copy and no flash attention. The attention does not
// depend on the order of the cells: an invalid entry is skipped. A block per (chunk of QSA_ATTN_C entries, KV head,
// query): a lane per cell and a warp per 32 dimensions for Q.K (the lane's K block read once for the G query heads of
// the KV head), the partial products summed in shared memory, the chunk's softmax a warp per head, then a thread per
// dimension for P.V (its V values of the chunk's cells loaded first, while Q.K runs); then a block per (query head,
// query) merges the chunks. D = 256 only
static constexpr int QSA_ATTN_C     = 32;
static constexpr int QSA_ATTN_WARPS = 8;
static constexpr int QSA_ATTN_D     = 256;

// 8 consecutive dimensions d0 .. d0 + 7 of a K or V row (d0 a multiple of 8)
static __device__ __forceinline__ void qsa_attn_load8(const char * row, const int type, const int d0, float * x) {
    if (type == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) row + d0 / QK8_0;
        const float d = __half2float(b->d);
        const uint16_t * q = (const uint16_t *) (b->qs + d0 % QK8_0);   // 2-byte aligned
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t w = q[i];
            x[2*i + 0] = d * (float) (int8_t) (w & 0xFF);
            x[2*i + 1] = d * (float) (int8_t) (w >> 8);
        }
    } else if (type == GGML_TYPE_Q4_0) {
        const block_q4_0 * b = (const block_q4_0 *) row + d0 / QK4_0;
        const float d = __half2float(b->d);
        const int o = d0 % QK4_0;
        const int shift = o < QK4_0/2 ? 0 : 4;
        const uint16_t * q = (const uint16_t *) (b->qs + o % (QK4_0/2));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t w = q[i];
            x[2*i + 0] = d * (float) ((int) ((w >> shift) & 0xF) - 8);
            x[2*i + 1] = d * (float) ((int) ((w >> (8 + shift)) & 0xF) - 8);
        }
    } else {   // GGML_TYPE_F16
        const half2 * h = (const half2 *) ((const half *) row + d0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h[i]);
            x[2*i + 0] = f.x;
            x[2*i + 1] = f.y;
        }
    }
}

// the same, the type known at compile time (no branch between the loads: they are all in flight at once)
template<int T>
static __device__ __forceinline__ void qsa_attn_load8_t(const char * row, const int d0, float * x) {
    qsa_attn_load8(row, T, d0, x);   // T is a constant: the branches fold
}

// one dimension d of a V row
template<int T>
static __device__ __forceinline__ float qsa_attn_load1_t(const char * row, const int d) {
    if constexpr (T == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) row + d / QK8_0;
        return __half2float(b->d) * (float) b->qs[d % QK8_0];
    } else if constexpr (T == GGML_TYPE_Q4_0) {
        const block_q4_0 * b = (const block_q4_0 *) row + d / QK4_0;
        const int j = d % QK4_0;
        const int q = j < QK4_0/2 ? (b->qs[j] & 0xF) : (b->qs[j - QK4_0/2] >> 4);
        return __half2float(b->d) * (float) (q - 8);
    } else {
        return __half2float(((const half *) row)[d]);
    }
}

// the thread's dimension d of V for every cell of the chunk (an invalid cell reads cell 0 and is zeroed: no branch)
template<int T>
static __device__ __forceinline__ void qsa_attn_vload(const qsa_dec_args & a, const int32_t * s_cell, const int kvh, const int d, float * v) {
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int32_t c = s_cell[i];
        const float x = qsa_attn_load1_t<T>(a.v + (size_t) max(c, 0)*a.v_nb2 + kvh*a.v_nb1, d);
        v[i] = c >= 0 ? x : 0.0f;
    }
}

// the lane's 32 dimensions dk .. dk + 31 of K (an invalid cell reads cell 0: its score is replaced by -inf)
template<int T>
static __device__ __forceinline__ void qsa_attn_kload(const qsa_dec_args & a, const int32_t c, const int kvh, const int dk, float * k) {
    const char * kr = a.k + (size_t) max(c, 0)*a.k_nb2 + kvh*a.k_nb1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qsa_attn_load8_t<T>(kr, dk + i*8, k + i*8);
    }
}

struct qsa_attn_args {
    const float * q; size_t q_s1, q_s2;   // q[t][head][D], strides in floats
    float scale;
    int n_head, n_chunks;
    float2 * ml;   // [n_t][n_head][n_chunks]: the chunk's max and sum (-inf, 0: no visible cell)
    float * po;    // [n_t][n_head][n_chunks][D]: its unnormalized output
    float * dst; size_t d_s1, d_s3;
};

template<int G, bool identity>
static __global__ void __launch_bounds__(QSA_ATTN_WARPS*WARP_SIZE, 3) k_qsa_dec_attn(const qsa_dec_args a, const qsa_attn_args b) {
    static_assert(QSA_ATTN_C == WARP_SIZE && QSA_ATTN_D == QSA_ATTN_WARPS*WARP_SIZE, "a lane per cell, a thread per dimension");
    const int chunk = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    __shared__ int32_t s_cell[QSA_ATTN_C];
    __shared__ float s_q[G][QSA_ATTN_D];
    __shared__ float s_s[QSA_ATTN_WARPS][G][QSA_ATTN_C];   // Q.K by 32 dimensions
    __shared__ float s_p[G][QSA_ATTN_C];

    const int n_real = min(a.n_pool, max(a.meta[1], 0));
    const int n_e = a.n_top*a.kpool + a.n_tail;
    int any = 0;
    if (warp == 0) {
        const int j = chunk*QSA_ATTN_C + lane;
        const int32_t c = j < n_e ? qsa_dec_cell_direct<identity>(a, t, j, n_real, min(n_real, a.n_top)*a.kpool) : -1;
        s_cell[lane] = c;
        any = c >= 0;
    }
    for (int i = tid; i < G*QSA_ATTN_D; i += blockDim.x) {
        s_q[i / QSA_ATTN_D][i % QSA_ATTN_D] = b.q[(size_t) t*b.q_s2 + (size_t) (kvh*G + i / QSA_ATTN_D)*b.q_s1 + i % QSA_ATTN_D];
    }
    const size_t mo = ((size_t) t*b.n_head + kvh*G)*b.n_chunks + chunk;   // + g*n_chunks
    if (!__syncthreads_or(any)) {
        if (tid < G) {
            b.ml[mo + (size_t) tid*b.n_chunks] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }

    // the thread's dimension of V for every cell of the chunk, in flight during Q.K
    const int d = tid;
    float v[QSA_ATTN_C];
    switch (a.v_type) {
        case GGML_TYPE_Q4_0: qsa_attn_vload<GGML_TYPE_Q4_0>(a, s_cell, kvh, d, v); break;
        case GGML_TYPE_Q8_0: qsa_attn_vload<GGML_TYPE_Q8_0>(a, s_cell, kvh, d, v); break;
        default:             qsa_attn_vload<GGML_TYPE_F16> (a, s_cell, kvh, d, v); break;
    }

    // Q.K: the lane's cell, the warp's 32 dimensions
    {
        float k[32];
        switch (a.k_type) {
            case GGML_TYPE_Q8_0: qsa_attn_kload<GGML_TYPE_Q8_0>(a, s_cell[lane], kvh, warp*32, k); break;
            case GGML_TYPE_Q4_0: qsa_attn_kload<GGML_TYPE_Q4_0>(a, s_cell[lane], kvh, warp*32, k); break;
            default:             qsa_attn_kload<GGML_TYPE_F16> (a, s_cell[lane], kvh, warp*32, k); break;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const float4 q4 = *(const float4 *) &s_q[g][warp*32 + i];
                acc += q4.x*k[i] + q4.y*k[i + 1] + q4.z*k[i + 2] + q4.w*k[i + 3];
            }
            s_s[warp][g][lane] = acc;
        }
    }
    __syncthreads();

    // the chunk's softmax, a warp per head
    for (int g = warp; g < G; g += QSA_ATTN_WARPS) {
        float sc = 0.0f;
#pragma unroll
        for (int w = 0; w < QSA_ATTN_WARPS; ++w) {
            sc += s_s[w][g][lane];
        }
        sc = s_cell[lane] >= 0 ? sc*b.scale : -INFINITY;
        const float mx = warp_reduce_max(sc);   // finite: a cell at least is visible
        const float p = __expf(sc - mx);
        const float sum = warp_reduce_sum(p);
        s_p[g][lane] = p;
        if (lane == 0) {
            b.ml[mo + (size_t) g*b.n_chunks] = make_float2(mx, sum);
        }
    }
    __syncthreads();

    // P.V, a thread per dimension
    float o[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        o[g] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < QSA_ATTN_C; i += 4) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float4 p4 = *(const float4 *) &s_p[g][i];
            o[g] += p4.x*v[i] + p4.y*v[i + 1] + p4.z*v[i + 2] + p4.w*v[i + 3];
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        b.po[(mo + (size_t) g*b.n_chunks)*QSA_ATTN_D + d] = o[g];
    }
}

// a block per (query head, query): QSA_ATTN_MERGE_SPLIT groups of a thread per dimension, each over every
// QSA_ATTN_MERGE_SPLIT-th chunk (more loads in flight), then the groups summed
static constexpr int QSA_ATTN_MERGE_SPLIT = 4;   // 1 for the 8 chunks of k_qsa_dec_mma

#ifndef GGML_USE_HIP
// fwht_gate_row<64>, its values in FP16, in the first half of their place (GGML_CUDA_DENSE_X16)
static __device__ __forceinline__ void qsa_gate_row_h16(const float * row, const int64_t r, const int lane, const fwht_gate_args & a) {
    float v0 = row[lane]*a.scale, v1 = row[32 + lane]*a.scale;
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const float p0 = __shfl_xor_sync(0xFFFFFFFF, v0, h), p1 = __shfl_xor_sync(0xFFFFFFFF, v1, h);
        v0 = (lane & h) == 0 ? v0 + p0 : p0 - v0;
        v1 = (lane & h) == 0 ? v1 + p1 : p1 - v1;
    }
    const float o[2] = { v0 + v1, v0 - v1 };
    half z[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int64_t t = r*64 + i*32 + lane;
        const int64_t i0 = t % a.g_ne0; t /= a.g_ne0;
        const int64_t i1 = t % a.g_ne1; t /= a.g_ne1;
        const int64_t i2 = t % a.g_ne2; t /= a.g_ne2;
        const float g = *(const float *) (a.gate + i0*a.g_nb0 + i1*a.g_nb1 + i2*a.g_nb2 + t*a.g_nb3);
        z[i] = __float2half((1.0f / (1.0f + expf(-g)))*o[i]);
    }
    __syncwarp();   // dst may be the gate: the 64 values read before any is written
    half * d = (half *) (a.dst + r*64);
    d[lane] = z[0]; d[32 + lane] = z[1];
}
#endif

// GATED: the head rotated back and gated in the same block (QEngine's k_attn_mcomb1, bpx03, MIT), g its arguments
template <bool GATED, int MS>
static __global__ void __launch_bounds__(MS*QSA_ATTN_D) k_qsa_dec_attn_merge(const qsa_attn_args b, const fwht_gate_args g, const int64_t o16,
        const char * pf, const size_t pfb) {   // pf: the output product's weights, to the L2
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x % QSA_ATTN_D, grp = threadIdx.x / QSA_ATTN_D;
    const size_t mo = ((size_t) t*b.n_head + h)*b.n_chunks;
    __shared__ float s_mx[MS*QSA_ATTN_D / WARP_SIZE];
    __shared__ float s_acc[MS][QSA_ATTN_D];
    __shared__ float s_sum[MS];
    // the max over the chunks: a chunk a thread
    float mx = -INFINITY;
    for (int c = threadIdx.x; c < b.n_chunks; c += blockDim.x) {
        mx = fmaxf(mx, b.ml[mo + c].x);
    }
    mx = warp_reduce_max(mx);
    if (threadIdx.x % WARP_SIZE == 0) {
        s_mx[threadIdx.x / WARP_SIZE] = mx;
    }
    __syncthreads();
    mx = -INFINITY;
#pragma unroll
    for (int w = 0; w < MS*QSA_ATTN_D / WARP_SIZE; ++w) {
        mx = fmaxf(mx, s_mx[w]);
    }
    // every chunk's output read (an empty chunk's was not written: dropped by the select, not multiplied)
    float sum = 0.0f, acc = 0.0f;
#pragma unroll 8
    for (int c = grp; c < b.n_chunks; c += MS) {
        const float2 ml = b.ml[mo + c];
        const float po = b.po[(mo + c)*QSA_ATTN_D + d];
        const bool live = ml.x != -INFINITY;
        const float f = live ? __expf(ml.x - mx) : 0.0f;
        sum += live ? ml.y*f : 0.0f;
        acc += live ? po*f : 0.0f;
    }
    s_acc[grp][d] = acc;
    if (d == 0) {
        s_sum[grp] = sum;
    }
    __syncthreads();
    if (grp == 0) {
#pragma unroll
        for (int q = 1; q < MS; ++q) {
            acc += s_acc[q][d];
            sum += s_sum[q];
        }
        const float r = sum > 0.0f ? acc/sum : 0.0f;
        if constexpr (GATED) {
            s_acc[0][d] = r;
        } else {
            b.dst[(size_t) t*b.d_s3 + (size_t) h*b.d_s1 + d] = r;
        }
    }
    if constexpr (GATED) {
        __syncthreads();
        const int w = threadIdx.x / WARP_SIZE;   // a warp per group of 64
        if (w < QSA_ATTN_D / 64) {
#ifndef GGML_USE_HIP
            if (o16 > 0) {
                qsa_gate_row_h16(s_acc[0] + w*64, ((int64_t) t*b.n_head + h)*(QSA_ATTN_D / 64) + w, threadIdx.x % WARP_SIZE, g);
            } else
#endif
            fwht_gate_row<64>(s_acc[0] + w*64, ((int64_t) t*b.n_head + h)*(QSA_ATTN_D / 64) + w, threadIdx.x % WARP_SIZE, g);
        }
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    tail_prefetch(pf, pfb);
#endif
}


// GGML_CUDA_QSA_ATTN=3 (16 Dec., RDNA3): the attention over the chosen cells read in place, as Citron's
// qwen4_sparse_tiles (no F16 copy of K and V: 23 MiB written a layer at width 5 sat dirty in the L2 before the expert
// gate), with an online softmax over steps of 16 cells inside a split of GGML_CUDA_QSA_A2_SPLIT entries (default 64).
// A block per (split, KV head, query), 8 waves; the split's cells found first (a thread per entry). A step: 16 lanes a
// cell, a lane 16 consecutive dimensions of K and V (each cell's rows read by contiguous lanes), the next step's rows
// loaded while this one is computed (the barriers wait for shared memory only); Q in registers in FP16, Q.K by v_dot2
// with K's int8 values (exact in FP16), summed over the 16 lanes (G = 8: 8 exchanges for the 8 heads); V dequantized into
// a tile of the step; the softmax a wave per head; P.V a thread per 4 dimensions and G/4 heads. Tiles, scores and
// weights double-buffered (two barriers a step). K q8_0, V q4_0 / q8_0, D 256. Merged by k_qsa_dec_attn_merge.
// Measured (7900 XT, Qwen4 IQ3_XXS, width 5, 65k): 27.7 + 3.8 us a layer against 61.1 for the F16 copy, FA and combine;
// verification graph 10 553 -> 10 080 us. G = 12 (Qwen3.8): 60.3 + 8.7 us against 67.4 at the bench, not a gain
static constexpr int QSA_A3_P = 16;   // cells a step
static constexpr int QSA_A3_STEPS = 8;   // steps a split at most (its entries: QSA_A3_P*QSA_A3_STEPS)
static constexpr int QSA_A3_MAX = QSA_A3_P*QSA_A3_STEPS;

// c + a.x*b.x + a.y*b.y, f32 accumulation (v_dot2_f32_f16 on RDNA)
static __device__ __forceinline__ float qwen4_hc_dot2_a3(const half2 a, const half2 b, const float c) {
#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4) || defined(CDNA))
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    h2 av, bv;
    memcpy(&av, &a, 4);
    memcpy(&bv, &b, 4);
    return __builtin_amdgcn_fdot2(av, bv, c, false);
#else
    const float2 af = __half22float2(a);
    const float2 bf = __half22float2(b);
    return fmaf(af.y, bf.y, fmaf(af.x, bf.x, c));
#endif
}

template<int VT> struct qsa_a3_raw { int k[4]; int v[4]; uint32_t kd, vd; };   // the scales' FP16 bits (full registers: no d16 load)

// a barrier for shared memory only: __syncthreads() also waits for the global loads in flight (its fence), which would
// drain the next step's K and V loaded ahead
static __device__ __forceinline__ void qsa_a3_barrier() {
#if defined(GGML_USE_HIP)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

template<int VT>
static __device__ __forceinline__ qsa_a3_raw<VT> qsa_a3_load(const qsa_dec_args & a, const int32_t c, const int kvh, const int l) {
    qsa_a3_raw<VT> r;
    // K q8_0: dimensions 16l .. 16l+15 = block l/2, bytes 16(l%2) ..
    const char * kb = a.k + (size_t) c*a.k_nb2 + kvh*a.k_nb1 + (size_t) (l/2)*sizeof(block_q8_0);
    memcpy(&r.kd, kb, 4);   // the scale and the next 2 bytes, one 32-bit load (no d16 load into a shared register)
    const uint16_t * kq = (const uint16_t *) (kb + sizeof(half) + 16*(l % 2));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r.k[i] = (int) ((uint32_t) kq[2*i] | ((uint32_t) kq[2*i + 1] << 16));
    }
    if constexpr (VT == GGML_TYPE_Q4_0) {
        // dimensions 16l .. 16l+15: block l/2, the low (l even) or high (l odd) nibbles of its 16 bytes
        const char * vb = a.v + (size_t) c*a.v_nb2 + kvh*a.v_nb1 + (size_t) (l/2)*sizeof(block_q4_0);
        memcpy(&r.vd, vb, 4);
        const uint16_t * vq = (const uint16_t *) (vb + sizeof(half));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = (uint32_t) vq[2*i] | ((uint32_t) vq[2*i + 1] << 16);
            r.v[i] = (int) ((w >> (4*(l % 2))) & 0x0F0F0F0F);
        }
    } else {
        const char * vb = a.v + (size_t) c*a.v_nb2 + kvh*a.v_nb1 + (size_t) (l/2)*sizeof(block_q8_0);
        memcpy(&r.vd, vb, 4);
        const uint16_t * vq = (const uint16_t *) (vb + sizeof(half) + 16*(l % 2));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r.v[i] = (int) ((uint32_t) vq[2*i] | ((uint32_t) vq[2*i + 1] << 16));
        }
    }
    return r;
}

template<int G, bool identity, int VT>
static __global__ void __launch_bounds__(QSA_ATTN_WARPS*WARP_SIZE) k_qsa_dec_attn3(const qsa_dec_args a, const qsa_attn_args b, const int spl) {
    static_assert(QSA_ATTN_D == QSA_A3_P*16 && QSA_ATTN_WARPS*WARP_SIZE == QSA_A3_P*16, "16 lanes a cell, 16 dimensions a lane");
    constexpr int GW = (G + QSA_ATTN_WARPS - 1) / QSA_ATTN_WARPS;
    constexpr int VS = QSA_ATTN_D + 8;   // the tile's row in halves
    const int split = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int pc = tid / 16, l = tid % 16;   // the step's cell, the lane within it
    __shared__ int32_t s_cell[QSA_A3_MAX];
    __shared__ float s_s[2][G][QSA_A3_P];
    __shared__ __align__(16) float s_p[2][G][QSA_A3_P];
    __shared__ float s_r[2][G];
    __shared__ __align__(16) half s_v[2][QSA_A3_P][VS];

    const int n_real = min(a.n_pool, max(a.meta[1], 0));
    const int n_p = min(n_real, a.n_top)*a.kpool;
    const int n_e = min(n_p + a.n_tail, a.n_top*a.kpool + a.n_tail);
    const int j0 = split*spl;
    const size_t mo = ((size_t) t*b.n_head + kvh*G)*b.n_chunks + split;
    const int n_here = min(spl, n_e - j0);
    if (n_here <= 0) {
        if (tid < G) {
            b.ml[mo + (size_t) tid*b.n_chunks] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }
    for (int i = tid; i < spl; i += blockDim.x) {
        s_cell[i] = i < n_here ? qsa_dec_cell_direct<identity>(a, t, j0 + i, n_real, n_p) : -1;
    }
    __syncthreads();
    // Q in registers: the lane's 16 dimensions of the G heads, in FP16 (Q.K by v_dot2 with K's int8 values exact in FP16)
    half2 qh[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float2 * qr = (const float2 *) (b.q + (size_t) t*b.q_s2 + (size_t) (kvh*G + g)*b.q_s1 + 16*l);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = qr[i];
            qh[g][i] = __floats2half2_rn(f.x, f.y);
        }
    }

    const int n_steps = (n_here + QSA_A3_P - 1) / QSA_A3_P;
    qsa_a3_raw<VT> cur = qsa_a3_load<VT>(a, max(s_cell[pc], 0), kvh, l);
    // P.V: a thread per 4 dimensions and HP heads (fewer shared-memory reads than a thread per dimension)
    constexpr int HP = G / 4;
    static_assert(G % 4 == 0, "4 groups of heads");
    const int dg = tid % 64, hg = tid / 64;
    float o[HP][4];
#pragma unroll
    for (int h = 0; h < HP; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[h][i] = 0.0f;
        }
    }
    float m_run[GW], l_run[GW];
#pragma unroll
    for (int k = 0; k < GW; ++k) {
        m_run[k] = -INFINITY;
        l_run[k] = 0.0f;
    }
    for (int st = 0; st < n_steps; ++st) {
        const int buf = st & 1;
        // the next step's K and V (the last step reloads its own cells: no branch around the loads)
        const qsa_a3_raw<VT> nxt = qsa_a3_load<VT>(a, max(s_cell[min(st + 1, n_steps - 1)*QSA_A3_P + pc], 0), kvh, l);
        // V: the lane's 16 dimensions of its cell into the tile
        {
            const float d = __half2float(__ushort_as_half((unsigned short) cur.vd));
            half2 h[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int w = cur.v[i];
                if constexpr (VT == GGML_TYPE_Q4_0) {
                    h[2*i + 0] = __floats2half2_rn(d*(float) ((w & 0xFF) - 8), d*(float) (((w >> 8) & 0xFF) - 8));
                    h[2*i + 1] = __floats2half2_rn(d*(float) (((w >> 16) & 0xFF) - 8), d*(float) (((w >> 24) & 0xFF) - 8));
                } else {
                    h[2*i + 0] = __floats2half2_rn(d*(float) (int8_t) (w & 0xFF), d*(float) (int8_t) ((w >> 8) & 0xFF));
                    h[2*i + 1] = __floats2half2_rn(d*(float) (int8_t) ((w >> 16) & 0xFF), d*(float) (int8_t) (w >> 24));
                }
            }
            float4 * dstv = (float4 *) (s_v[buf][pc] + 16*l);
            dstv[0] = *(const float4 *) &h[0];
            dstv[1] = *(const float4 *) &h[4];
        }
        // Q.K: the lane's 16 dimensions for the G heads, summed over the cell's 16 lanes
        {
            half2 kh[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int w = cur.k[i];
                kh[2*i + 0] = __halves2half2(__int2half_rn((int8_t) (w & 0xFF)), __int2half_rn((int8_t) ((w >> 8) & 0xFF)));
                kh[2*i + 1] = __halves2half2(__int2half_rn((int8_t) ((w >> 16) & 0xFF)), __int2half_rn((int8_t) (w >> 24)));
            }
            const float kd = __half2float(__ushort_as_half((unsigned short) cur.kd))*b.scale;
            float acc[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float x = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    x = qwen4_hc_dot2_a3(qh[g][i], kh[i], x);
                }
                acc[g] = x*kd;
            }
            const bool valid = s_cell[st*QSA_A3_P + pc] >= 0 && st*QSA_A3_P + pc < n_here;
            if constexpr (G == 8) {
                // the sums of the 8 heads over the 16 lanes in 8 exchanges: each step halves the heads a lane keeps
                const bool b3 = l & 8, b2 = l & 4, b1 = l & 2;
                float r4[4];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    r4[h] = (b3 ? acc[h + 4] : acc[h]) + __shfl_xor_sync(0xffffffff, b3 ? acc[h] : acc[h + 4], 8, 16);
                }
                float r2[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    r2[h] = (b2 ? r4[h + 2] : r4[h]) + __shfl_xor_sync(0xffffffff, b2 ? r4[h] : r4[h + 2], 4, 16);
                }
                float r1 = (b1 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffff, b1 ? r2[0] : r2[1], 2, 16);
                r1 += __shfl_xor_sync(0xffffffff, r1, 1, 16);
                if (!(l & 1)) {
                    s_s[buf][(b3 ? 4 : 0) + (b2 ? 2 : 0) + (b1 ? 1 : 0)][pc] = valid ? r1 : -INFINITY;
                }
            } else {
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float x = acc[g];
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        x += __shfl_xor_sync(0xffffffff, x, off, 16);
                    }
                    if (l == 0) {
                        s_s[buf][g][pc] = valid ? x : -INFINITY;
                    }
                }
            }
        }
        qsa_a3_barrier();
        // the step's softmax: a wave per head, lanes 0 .. 15 the cells
#pragma unroll
        for (int k = 0; k < GW; ++k) {
            const int g = warp + k*QSA_ATTN_WARPS;
            if (G % QSA_ATTN_WARPS == 0 || g < G) {
                const float sc = lane < QSA_A3_P ? s_s[buf][g][lane] : -INFINITY;
                const float mx = warp_reduce_max(sc);
                const float m_new = fmaxf(m_run[k], mx);
                const float p = m_new == -INFINITY || lane >= QSA_A3_P ? 0.0f : __expf(sc - m_new);
                const float r = m_new == -INFINITY ? 1.0f : __expf(m_run[k] - m_new);
                l_run[k] = l_run[k]*r + warp_reduce_sum(p);
                m_run[k] = m_new;
                if (lane < QSA_A3_P) {
                    s_p[buf][g][lane] = p;
                }
                if (lane == 0) {
                    s_r[buf][g] = r;
                }
            }
        }
        qsa_a3_barrier();
        // P.V
        {
#pragma unroll
            for (int h = 0; h < HP; ++h) {
                const float r = s_r[buf][hg*HP + h];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o[h][i] *= r;
                }
            }
#pragma unroll
            for (int c = 0; c < QSA_A3_P; c += 4) {
                float v[4][4];
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) {
                    const float2 raw = *(const float2 *) (s_v[buf][c + cc] + 4*dg);
                    const float2 f0 = __half22float2(*(const half2 *) &raw.x), f1 = __half22float2(*(const half2 *) &raw.y);
                    v[cc][0] = f0.x; v[cc][1] = f0.y; v[cc][2] = f1.x; v[cc][3] = f1.y;
                }
#pragma unroll
                for (int h = 0; h < HP; ++h) {
                    const float4 p4 = *(const float4 *) &s_p[buf][hg*HP + h][c];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        o[h][i] += p4.x*v[0][i] + p4.y*v[1][i] + p4.z*v[2][i] + p4.w*v[3][i];
                    }
                }
            }
        }
        cur = nxt;
    }
#pragma unroll
    for (int k = 0; k < GW; ++k) {
        const int g = warp + k*QSA_ATTN_WARPS;
        if ((G % QSA_ATTN_WARPS == 0 || g < G) && lane == 0) {
            b.ml[mo + (size_t) g*b.n_chunks] = make_float2(m_run[k], l_run[k]);
        }
    }
#pragma unroll
    for (int h = 0; h < HP; ++h) {
        *(float4 *) (b.po + (mo + (size_t) (hg*HP + h)*b.n_chunks)*QSA_ATTN_D + 4*dg) = make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// The decode attention of QEngine (k_qsa_dec, bpx03, MIT, licenses/LICENSE-qengine) over the chosen cells read in place, K in Q8_0, V in
// Q8_0 or Q4_0. A block per (KV head, query, split): the KV head's G query heads are the rows of a 16 x 8 x 16 mma tile, so a K and a V
// tile of 16 cells serve them all; 4 warps each walk their own tiles of the split (no barrier between them), their online softmaxes
// merged at the end. The parts of the 8 splits are merged by k_qsa_dec_attn_merge
static constexpr int QSA_MMA_SPLITS = 8;
static constexpr int QSA_MMA_KEYS   = 16;
static constexpr int QSA_MMA_ROW    = QSA_ATTN_D + 8;
static constexpr size_t QSA_MMA_SMEM = (size_t) 4*2*QSA_MMA_KEYS*QSA_MMA_ROW*sizeof(half);

static __device__ __forceinline__ void qsa_mma16(float c[4], const uint32_t a[4], const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else   // never launched before Ampere
    GGML_UNUSED_VARS(c, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}
template <bool TRANS>
static __device__ __forceinline__ void qsa_ldsm4(uint32_t r[4], const void * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    if constexpr (TRANS) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    }
#else
    GGML_UNUSED_VARS(r, p);
    NO_DEVICE_CODE;
#endif
}
static __device__ __forceinline__ uint32_t qsa_h2(const float a, const float b) {
    const half2 h = __floats2half2_rn(a, b);
    uint32_t r;
    memcpy(&r, &h, 4);
    return r;
}
// The scores on tensor cores (after QEngine's k_idx_score_tcb, MIT, licenses/LICENSE-qengine; here q8_0 keys): a chunk of keys is
// read once for all the rows, k_qsa_dec_score_q8_rows reads it for each. A warp: 4 rows x 4 heads (m16) by 16 keys; the
// queries split into fp16 high and low parts, the keys' int8 exact in fp16, their scale applied a block of 32 at a time. The
// sums in another order: scores within 5e-6 for a maximum of 14. NT: tiles of 4 rows. GGML_CUDA_QSA_SCORE_TC=0: off
static constexpr int QSA_TC_WARPS = 4, QSA_TC_ROW = 136;   // (halves a key in shared memory: 128 and a pad, the banks)
template <int NT> static constexpr int    qsa_tc_keys = 16*QSA_TC_WARPS/NT;
template <int NT> static constexpr size_t qsa_tc_smem = qsa_tc_keys<NT>*(QSA_TC_ROW*sizeof(half) + 4*sizeof(float));

template <int NT, bool identity>
static __global__ void __launch_bounds__(QSA_TC_WARPS*32) k_qsa_dec_score_tc(const qsa_dec_args a) {
    constexpr int CH = qsa_tc_keys<NT>, WPT = QSA_TC_WARPS/NT;
    extern __shared__ __align__(16) half tc_sm[];
    half  * Ks = tc_sm;                                  // [CH][QSA_TC_ROW]
    float * Ds = (float *) (tc_sm + CH*QSA_TC_ROW);      // [CH][4]
    const int n_real = min(a.n_pool, max(a.meta[1], 0));
    const int n_cols = min(max(n_real, a.n_top), a.n_pool);
    const bool all = n_real <= a.n_top;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, h = g & 3;
    const int ra = 4*(warp/WPT) + (g >> 2), rb = ra + 2, kw = (warp % WPT)*16;
    uint32_t ah[8][4], al[8][4];
    if (!all) {
#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = (e & 1) ? rb : ra;
                const float2 v = r < a.n_t ? *(const float2 *) ((const char *) a.idx_q + r*a.s_idx_q2 + h*a.s_idx_q1 + (kk*16 + 2*t4 + ((e & 2) ? 8 : 0))*sizeof(float)) : make_float2(0.0f, 0.0f);
                ah[kk][e] = qsa_h2(v.x, v.y);
                al[kk][e] = qsa_h2(v.x - __half2float(__float2half(v.x)), v.y - __half2float(__float2half(v.y)));
            }
        }
    }
    const int32_t pool_base = a.meta[0] < 0 ? 0 : a.meta[0];
    const int32_t rank_a = ra < a.n_t ? a.tok_rank[ra] : -1, rank_b = rb < a.n_t ? a.tok_rank[rb] : -1;
    for (int first = CH*blockIdx.x; first < n_cols; first += CH*gridDim.x) {
        if (!all) {
            // an item: 8 values of a key's block of 32 (34 bytes: a scale, then the values, 2 bytes off a word in the even blocks)
            for (int i = threadIdx.x; i < CH*16; i += QSA_TC_WARPS*32) {
                const int b = i >> 4, k = (i >> 2) & 3, c = i & 3, p = first + b;
                uint2 w = make_uint2(0u, 0u);
                float d = 0.0f;
                if (p < n_real) {
                    const int32_t cell = identity && a.meta[0] < 0 ? p*a.kpool + a.kpool - 1 : a.members[(size_t) p*a.kpool + a.kpool - 1];
                    const char * bl = a.idx_k + (size_t) cell*a.s_idx_k + k*sizeof(block_q8_0);
                    if (k & 1) {
                        w = make_uint2(*(const uint32_t *) (bl + 2 + 8*c), *(const uint32_t *) (bl + 6 + 8*c));
                    } else {
                        const uint32_t w0 = *(const uint32_t *) (bl + 8*c), w1 = *(const uint32_t *) (bl + 4 + 8*c), w2 = *(const uint16_t *) (bl + 8 + 8*c);
                        w = make_uint2(w0 >> 16 | w1 << 16, w1 >> 16 | w2 << 16);
                    }
                    d = c == 0 ? __half2float(*(const half *) bl) : 0.0f;
                }
                half * to = Ks + b*QSA_TC_ROW + k*32 + c*8;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    to[j]     = __float2half((float) (int8_t) (w.x >> (8*j)));
                    to[4 + j] = __float2half((float) (int8_t) (w.y >> (8*j)));
                }
                if (c == 0) {
                    Ds[b*4 + k] = d;
                }
            }
            __syncthreads();
        }
        float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        if (!all) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
                for (int kk = 2*k; kk < 2*k + 2; kk++) {
                    uint32_t b[4];
                    qsa_ldsm4<false>(b, Ks + (kw + (lane & 7) + ((lane >> 4) << 3))*QSA_TC_ROW + kk*16 + ((lane >> 3) & 1)*8);
                    qsa_mma16(s[0], ah[kk], b[0], b[1]);
                    qsa_mma16(s[1], ah[kk], b[2], b[3]);
                    qsa_mma16(s[0], al[kk], b[0], b[1]);
                    qsa_mma16(s[1], al[kk], b[2], b[3]);
                }
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const float d0 = Ds[(kw + 8*j + 2*t4)*4 + k], d1 = Ds[(kw + 8*j + 2*t4 + 1)*4 + k];
                    c[j][0] += d0*s[j][0]; c[j][1] += d1*s[j][1]; c[j][2] += d0*s[j][2]; c[j][3] += d1*s[j][3];
                }
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    float v = fmaxf(c[j][e], 0.0f);
                    v += __shfl_xor_sync(0xffffffff, v, 4);
                    v += __shfl_xor_sync(0xffffffff, v, 8);
                    c[j][e] = v*a.idx_scale;
                }
            }
        }
        if (h == 0) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int p = first + kw + 8*j + 2*t4 + (e & 1), r = e < 2 ? ra : rb;
                    if (r < a.n_t && p < n_cols) {
                        const bool vis = p < n_real && pool_base + (p + 1)*a.kpool - 1 <= (e < 2 ? rank_a : rank_b);
                        a.score[(size_t) r*a.n_pool + p] = vis ? c[j][e] : -INFINITY;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 2 codes (bytes i of x: 4140 or 4342) as FP16, exact (1024 + code, less the bias), times the block's scale
static __device__ __forceinline__ uint32_t qsa_code2(const uint32_t x, const unsigned sel, const half2 bias, const half2 d) {
    const uint32_t w = __byte_perm(x, 0x64u, sel);
    half2 h;
    memcpy(&h, &w, 4);
    h = __hmul2(__hsub2(h, bias), d);
    uint32_t r;
    memcpy(&r, &h, 4);
    return r;
}
// 128 dimensions (4 blocks, 8-byte aligned: 136 bytes in Q8_0, 72 in Q4_0) of a row in FP16; zeros without a cell
template <int T>
static __device__ __forceinline__ void qsa_mma_row(const char * p, const bool ok, half * dst) {
    constexpr int BS = T == GGML_TYPE_Q8_0 ? 34 : 18;   // bytes a block
    uint32_t w[BS];
#pragma unroll
    for (int i = 0; i < BS/2; ++i) {
        const uint2 u = ok ? __ldg((const uint2 *) p + i) : make_uint2(0u, 0u);
        w[2*i] = u.x; w[2*i + 1] = u.y;
    }
    const half b1 = __float2half(T == GGML_TYPE_Q8_0 ? 1152.0f : 1032.0f);
    const half2 bias = __halves2half2(b1, b1);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int o = BS*b, i0 = o >> 2;
        const bool odd = o & 3;   // the scale at byte o, the codes from o + 2
        const half h = __ushort_as_half((unsigned short) (odd ? w[i0] >> 16 : w[i0] & 0xFFFFu));
        const half2 d = __halves2half2(h, h);
        uint32_t v[16];
#pragma unroll
        for (int j = 0; j < (BS - 2)/4; ++j) {
            const uint32_t x = odd ? w[i0 + 1 + j] : __funnelshift_r(w[i0 + j], w[i0 + 1 + j], 16);
            if constexpr (T == GGML_TYPE_Q8_0) {
                v[2*j]     = qsa_code2(x ^ 0x80808080u, 0x4140, bias, d);
                v[2*j + 1] = qsa_code2(x ^ 0x80808080u, 0x4342, bias, d);
            } else {   // the low nibbles are dimensions 0 .. 15, the high ones 16 .. 31
                const uint32_t lo = x & 0x0F0F0F0Fu, hi = (x >> 4) & 0x0F0F0F0Fu;
                v[2*j]     = qsa_code2(lo, 0x4140, bias, d);
                v[2*j + 1] = qsa_code2(lo, 0x4342, bias, d);
                v[2*j + 8] = qsa_code2(hi, 0x4140, bias, d);
                v[2*j + 9] = qsa_code2(hi, 0x4342, bias, d);
            }
        }
        uint4 * out = (uint4 *) (dst + b*32);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j] = make_uint4(v[4*j], v[4*j + 1], v[4*j + 2], v[4*j + 3]);
        }
    }
}

template <int G, bool identity, int VT>
static __global__ void __launch_bounds__(128) k_qsa_dec_mma(const qsa_dec_args a, const qsa_attn_args b) {
    constexpr int D = QSA_ATTN_D, NH = G > 8 ? 2 : 1;   // rows g and, for G = 12, g + 8 of the tile
    extern __shared__ __align__(16) unsigned char sm[];
    __shared__ int ok_s[4][QSA_MMA_KEYS];
    __shared__ float wm[4][16], wl[4][16];
    const int kvh = blockIdx.x, t = blockIdx.y, z = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    half * Ks = (half *) sm + (size_t) warp*2*QSA_MMA_KEYS*QSA_MMA_ROW, * Vs = Ks + QSA_MMA_KEYS*QSA_MMA_ROW;

    const int n_real = min(a.n_pool, max(a.meta[1], 0));
    const int n_p = min(n_real, a.n_top)*a.kpool;
    const int nit = min(n_p + a.n_tail, a.n_top*a.kpool + a.n_tail);
    const int ntile = (nit + QSA_MMA_KEYS - 1)/QSA_MMA_KEYS;
    const int tile0 = z*ntile/QSA_MMA_SPLITS, tile1 = (z + 1)*ntile/QSA_MMA_SPLITS;
    const size_t mo = ((size_t) t*b.n_head + kvh*G)*b.n_chunks + z;

    uint32_t qa[D/16][4];
    {
        const float * q0 = b.q + (size_t) t*b.q_s2 + (size_t) (kvh*G + g)*b.q_s1;
        const float * q1 = q0 + 8*b.q_s1;
        const bool hi = g + 8 < G;
#pragma unroll
        for (int k = 0; k < D/16; ++k) {
            const float2 x = *(const float2 *) (q0 + k*16 + 2*t4), y = *(const float2 *) (q0 + k*16 + 2*t4 + 8);
            qa[k][0] = qsa_h2(x.x*b.scale, x.y*b.scale);
            qa[k][2] = qsa_h2(y.x*b.scale, y.y*b.scale);
            qa[k][1] = qa[k][3] = 0u;
            if (NH == 2 && hi) {
                const float2 u = *(const float2 *) (q1 + k*16 + 2*t4), v = *(const float2 *) (q1 + k*16 + 2*t4 + 8);
                qa[k][1] = qsa_h2(u.x*b.scale, u.y*b.scale);
                qa[k][3] = qsa_h2(v.x*b.scale, v.y*b.scale);
            }
        }
    }
    float o[D/8][4];
#pragma unroll
    for (int j = 0; j < D/8; ++j) {
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    }
    float m[2] = { -INFINITY, -INFINITY }, l[2] = { 0.0f, 0.0f };
    for (int tile = tile0 + warp; tile < tile1; tile += 4) {
        {   // a lane per half row of K and V
            const int key = lane >> 1, hf = lane & 1, it = tile*QSA_MMA_KEYS + key;
            const int32_t c = it < nit ? qsa_dec_cell_direct<identity>(a, t, it, n_real, n_p) : -1;
            const bool ok = c >= 0;
            qsa_mma_row<GGML_TYPE_Q8_0>(a.k + (size_t) max(c, 0)*a.k_nb2 + kvh*a.k_nb1 + hf*136, ok, Ks + key*QSA_MMA_ROW + hf*128);
            qsa_mma_row<VT>(a.v + (size_t) max(c, 0)*a.v_nb2 + kvh*a.v_nb1 + hf*(VT == GGML_TYPE_Q8_0 ? 136 : 72), ok, Vs + key*QSA_MMA_ROW + hf*128);
            if (hf == 0) {
                ok_s[warp][key] = ok;
            }
        }
        __syncwarp();
        float sc[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
        }
#pragma unroll
        for (int k = 0; k < D/16; ++k) {
            uint32_t w[4];
            qsa_ldsm4<false>(w, Ks + ((lane & 7) + ((lane >> 4) << 3))*QSA_MMA_ROW + k*16 + ((lane >> 3) & 1)*8);
            qsa_mma16(sc[0], qa[k], w[0], w[1]);
            qsa_mma16(sc[1], qa[k], w[2], w[3]);
        }
        float cf[2] = { 1.0f, 1.0f };
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float & x = sc[j][2*h + e];
                    x = ok_s[warp][j*8 + t4*2 + e] ? x : -INFINITY;
                    mx = fmaxf(mx, x);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float nm = fmaxf(m[h], mx);
            cf[h] = nm == -INFINITY ? 1.0f : __expf(m[h] - nm);
            float ls = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float & x = sc[j][2*h + e];
                    x = nm == -INFINITY ? 0.0f : __expf(x - nm);
                    ls += x;
                }
            }
            l[h] = l[h]*cf[h] + ls;
            m[h] = nm;
        }
#pragma unroll
        for (int j = 0; j < D/8; ++j) {
            o[j][0] *= cf[0]; o[j][1] *= cf[0];
            if (NH == 2) {
                o[j][2] *= cf[1]; o[j][3] *= cf[1];
            }
        }
        const uint32_t p[4] = { qsa_h2(sc[0][0], sc[0][1]), NH == 2 ? qsa_h2(sc[0][2], sc[0][3]) : 0u,
                                qsa_h2(sc[1][0], sc[1][1]), NH == 2 ? qsa_h2(sc[1][2], sc[1][3]) : 0u };
#pragma unroll
        for (int k = 0; k < D/16; ++k) {
            uint32_t w[4];
            qsa_ldsm4<true>(w, Vs + ((lane & 7) + ((lane >> 3) & 1)*8)*QSA_MMA_ROW + k*16 + (lane >> 4)*8);
            qsa_mma16(o[2*k], p, w[0], w[1]);
            qsa_mma16(o[2*k + 1], p, w[2], w[3]);
        }
        __syncwarp();
    }
    // the 4 warps merged
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
        if (t4 == 0) {
            wm[warp][g + 8*h] = m[h];
            wl[warp][g + 8*h] = l[h];
        }
    }
    __syncthreads();   // the K and V tiles are read: their memory takes the warps' outputs
    float * acc = (float *) sm;   // [G][4 warps][D]
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        const int hd = g + 8*h;
        if (hd < G) {
            const float M = fmaxf(fmaxf(wm[0][hd], wm[1][hd]), fmaxf(wm[2][hd], wm[3][hd]));
            const float f = m[h] == -INFINITY ? 0.0f : __expf(m[h] - M);
            float * d = acc + ((size_t) hd*4 + warp)*D + 2*t4;
#pragma unroll
            for (int j = 0; j < D/8; ++j) {
                *(float2 *) (d + 8*j) = make_float2(o[j][2*h]*f, o[j][2*h + 1]*f);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < G) {
        const int hd = threadIdx.x;
        const float M = fmaxf(fmaxf(wm[0][hd], wm[1][hd]), fmaxf(wm[2][hd], wm[3][hd]));
        float L = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            L += wm[w][hd] == -INFINITY ? 0.0f : wl[w][hd]*__expf(wm[w][hd] - M);
        }
        b.ml[mo + (size_t) hd*b.n_chunks] = make_float2(M, L);
    }
    for (int i = threadIdx.x; i < G*D/4; i += 128) {
        const int hd = i/(D/4), d4 = i % (D/4);
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 x = ((const float4 *) (acc + ((size_t) hd*4 + w)*D))[d4];
            r.x += x.x; r.y += x.y; r.z += x.z; r.w += x.w;
        }
        ((float4 *) (b.po + (mo + (size_t) hd*b.n_chunks)*D))[d4] = r;
    }
}

template <int G, bool identity, int VT>
static void qsa_mma_launch(const qsa_dec_args & a, const qsa_attn_args & b, cudaStream_t stream) {
    static const cudaError_t attr = cudaFuncSetAttribute(k_qsa_dec_mma<G, identity, VT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) QSA_MMA_SMEM);
    CUDA_CHECK(attr);
    k_qsa_dec_mma<G, identity, VT><<<dim3(a.n_kvh, a.n_t, QSA_MMA_SPLITS), 128, QSA_MMA_SMEM, stream>>>(a, b);
}

// The prompt attention of QEngine from the depth where the queries' choices part (k_qsa_rowp, bpx03, MIT, licenses/LICENSE-qengine), over
// ggml_qsa_select_tiles' lists of one query and the KV cache's Q8_0 rows read in place. A block per (KV head, pair of queries): the pools of 4
// cells both chose (one load of K and V, two products), those only one chose, each query's last cells (its unfinished pool, masked) in
// its own stream; 4 warps walk the tiles of 16 cells, K then V in the same memory, two blocks an SM. The KV head's 8 query heads are the
// 8 columns of the mma tile. A list that is not made of whole pools goes on cell by cell in its query's own stream
struct qsa_pairs_args {
    const char * Q, * K, * V;     // f32 [256] per (query, head); q8_0 rows of 256 values
    const int32_t * lists;        // [n_list] per query, ascending, then the counts
    const half * mask;            // [n_list] per query: 0, or -inf where the cell is not visible
    float * out;                  // [256] per (query, head)
    int64_t sQ1, sQ2, sK1, sK2, sV1, sV2;   // bytes: per query, head; per cell, KV head
    int n_list, n_q, n_head_kv;
    float scale;
};
static constexpr int QSA_PAIRS_CAP = 640;   // pools of a stream
static constexpr size_t QSA_PAIRS_SMEM = (size_t) 4*QSA_MMA_KEYS*QSA_MMA_ROW*sizeof(half);
static_assert(QSA_PAIRS_SMEM >= (size_t) 16*QSA_MMA_ROW*sizeof(float), "the merge takes the tiles' memory");

struct qsa_pairs_row {
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;
    float o[QSA_ATTN_D/16][4];
};
// one query's softmax over a tile (sc: cells g, g + 8 by heads 2 t4, 2 t4 + 1), its running sums rescaled; the weights to ps[cell][head]
static __device__ __forceinline__ void qsa_pairs_tile(qsa_pairs_row & R, float sc[4], const int * ok, const int g, const int t4, half (*ps)[10]) {
    const bool k0 = ok[g], k1 = ok[g + 8];
    sc[0] = k0 ? sc[0] : -INFINITY; sc[1] = k0 ? sc[1] : -INFINITY;
    sc[2] = k1 ? sc[2] : -INFINITY; sc[3] = k1 ? sc[3] : -INFINITY;
    float mxa = fmaxf(sc[0], sc[2]), mxb = fmaxf(sc[1], sc[3]);
#pragma unroll
    for (int x = 4; x <= 16; x <<= 1) {
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, x));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, x));
    }
    const float nma = fmaxf(R.ma, mxa), nmb = fmaxf(R.mb, mxb);
    const float ca = nma == -INFINITY ? 1.0f : __expf(R.ma - nma);
    const float cb = nmb == -INFINITY ? 1.0f : __expf(R.mb - nmb);
    sc[0] = nma == -INFINITY ? 0.0f : __expf(sc[0] - nma);
    sc[1] = nmb == -INFINITY ? 0.0f : __expf(sc[1] - nmb);
    sc[2] = nma == -INFINITY ? 0.0f : __expf(sc[2] - nma);
    sc[3] = nmb == -INFINITY ? 0.0f : __expf(sc[3] - nmb);
    R.la = R.la*ca + (sc[0] + sc[2]);
    R.lb = R.lb*cb + (sc[1] + sc[3]);
    R.ma = nma;
    R.mb = nmb;
#pragma unroll
    for (int j = 0; j < QSA_ATTN_D/16; ++j) {
        R.o[j][0] *= ca; R.o[j][1] *= cb; R.o[j][2] *= ca; R.o[j][3] *= cb;
    }
    ps[g][2*t4]         = __float2half_rn(sc[0]);
    ps[g][2*t4 + 1]     = __float2half_rn(sc[1]);
    ps[g + 8][2*t4]     = __float2half_rn(sc[2]);
    ps[g + 8][2*t4 + 1] = __float2half_rn(sc[3]);
}

static __global__ void __launch_bounds__(128, 2) k_qsa_pairs(const qsa_pairs_args a) {
    constexpr int D = QSA_ATTN_D, G = 8;
    extern __shared__ __align__(16) unsigned char sm[];
    __shared__ float wm[4][16], wl[4][16], s_l[16];
    __shared__ __align__(16) half ps[4][2][16][10];
    __shared__ int ok_s[4][QSA_MMA_KEYS];
    __shared__ int lst[3][QSA_PAIRS_CAP];   // pools: both, only the first query's, only the second's
    __shared__ int s_n[3], s_wc[4], s_nb[2];
    const int kvh = blockIdx.x, t0 = 2*blockIdx.y;
    const bool two = t0 + 1 < a.n_q;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int32_t * l[2] = { a.lists + (int64_t) t0*a.n_list, a.lists + (int64_t) (t0 + (two ? 1 : 0))*a.n_list };
    const half    * m[2] = { a.mask  + (int64_t) t0*a.n_list, a.mask  + (int64_t) (t0 + (two ? 1 : 0))*a.n_list };
    const int cnt[2] = { a.lists[(int64_t) a.n_list*a.n_q + t0], two ? a.lists[(int64_t) a.n_list*a.n_q + t0 + 1] : 0 };
    if (threadIdx.x == 0) {
        s_n[0] = s_n[1] = s_n[2] = 0;
        s_nb[0] = cnt[0]/4; s_nb[1] = cnt[1]/4;
    }
    __syncthreads();
    // the leading whole pools of each list, every cell visible
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int bad = 0x7fffffff;
        for (int i = threadIdx.x; i < cnt[r]/4; i += 128) {
            const int4 c = *(const int4 *) (l[r] + 4*i);
            const uint2 v = *(const uint2 *) (m[r] + 4*i);
            if ((c.x & 3) != 0 || c.w != c.x + 3 || (v.x | v.y) != 0u) {
                bad = i;
                break;
            }
        }
        if (bad != 0x7fffffff) {
            atomicMin(&s_nb[r], bad);
        }
    }
    __syncthreads();
    const int nb[2] = { s_nb[0], s_nb[1] };
    const bool fit = nb[0] <= QSA_PAIRS_CAP && nb[1] <= QSA_PAIRS_CAP;
    if (fit) {
        for (int r = 0; r < 2; ++r) {
            const int32_t * lo_ = l[1 - r];
            const int no = nb[1 - r];
            for (int i0 = 0; i0 < nb[r]; i0 += 128) {
                const int i = i0 + threadIdx.x;
                bool in_o = false;
                int b = 0;
                if (i < nb[r]) {
                    b = l[r][4*i];
                    int lo = 0, hi = no;
                    while (lo < hi) {
                        const int mid = (lo + hi) >> 1;
                        if (lo_[4*mid] < b) { lo = mid + 1; } else { hi = mid; }
                    }
                    in_o = lo < no && lo_[4*lo] == b;
                }
                for (int c = r; c < 2; ++c) {   // the first query lists both and its own, the second its own
                    const bool f = i < nb[r] && (r == 0 && c == 0 ? in_o : !in_o);
                    const int cat = r == 0 ? c : 2;
                    const unsigned bal = __ballot_sync(0xffffffffu, f);
                    if (lane == 0) {
                        s_wc[warp] = __popc(bal);
                    }
                    __syncthreads();
                    int base = s_n[cat];
                    for (int w = 0; w < warp; ++w) {
                        base += s_wc[w];
                    }
                    if (f) {
                        lst[cat][base + __popc(bal & ((1u << lane) - 1u))] = b;
                    }
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        s_n[cat] += s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3];
                    }
                    __syncthreads();
                }
            }
        }
    }
    const int nbs[3] = { fit ? s_n[0] : 0, fit ? s_n[1] : nb[0], fit ? s_n[2] : nb[1] };
    const int nk[3]  = { nbs[0]*4, nbs[1]*4 + cnt[0] - 4*nb[0], nbs[2]*4 + cnt[1] - 4*nb[1] };

    half * KVs = (half *) sm + (size_t) warp*QSA_MMA_KEYS*QSA_MMA_ROW;
    uint32_t qf[2][D/16][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const char * q = a.Q + (int64_t) (t0 + (two ? r : 0))*a.sQ1 + (int64_t) (kvh*G + g)*a.sQ2;
#pragma unroll
        for (int k = 0; k < D/16; ++k) {
            const float2 x = ((const float2 *) q)[k*8 + t4], y = ((const float2 *) q)[k*8 + t4 + 4];
            qf[r][k][0] = qsa_h2(x.x*a.scale, x.y*a.scale);
            qf[r][k][1] = qsa_h2(y.x*a.scale, y.y*a.scale);
        }
    }
    qsa_pairs_row st[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < D/16; ++j) {
            st[r].o[j][0] = st[r].o[j][1] = st[r].o[j][2] = st[r].o[j][3] = 0.0f;
        }
    }
    const int nt0 = (nk[0] + QSA_MMA_KEYS - 1)/QSA_MMA_KEYS, nt1 = (nk[1] + QSA_MMA_KEYS - 1)/QSA_MMA_KEYS, nt2 = (nk[2] + QSA_MMA_KEYS - 1)/QSA_MMA_KEYS;
    for (int T = warp; T < nt0 + nt1 + nt2; T += 4) {
        const int s = T < nt0 ? 0 : T < nt0 + nt1 ? 1 : 2;
        const int k0 = (T - (s == 0 ? 0 : s == 1 ? nt0 : nt0 + nt1))*QSA_MMA_KEYS;
        const int key = lane >> 1, hf = lane & 1, it = k0 + key;
        int cell = 0;
        bool ok = it < nk[s];
        if (ok) {
            if (it < nbs[s]*4) {
                cell = (fit ? lst[s][it >> 2] : l[s - 1][it & ~3]) + (it & 3);
            } else {
                const int j = 4*nb[s - 1] + it - nbs[s]*4;
                cell = l[s - 1][j];
                ok   = *(const unsigned short *) (m[s - 1] + j) == 0;
                cell = ok ? cell : 0;
            }
        }
        const char * vrow = a.V + (int64_t) cell*a.sV1 + (int64_t) kvh*a.sV2 + hf*136;
        if (ok) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(vrow));
        }
        qsa_mma_row<GGML_TYPE_Q8_0>(a.K + (int64_t) cell*a.sK1 + (int64_t) kvh*a.sK2 + hf*136, ok, KVs + key*QSA_MMA_ROW + hf*128);
        if (hf == 0) {
            ok_s[warp][key] = ok;
        }
        __syncwarp();
        const bool r0 = s != 2, r1 = s != 1;
        float sc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, sc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int k = 0; k < D/16; ++k) {
            uint32_t w[4];
            qsa_ldsm4<false>(w, KVs + ((lane & 7) + ((lane >> 3) & 1)*8)*QSA_MMA_ROW + k*16 + (lane >> 4)*8);
            if (r0) { qsa_mma16(sc0, w, qf[0][k][0], qf[0][k][1]); }
            if (r1) { qsa_mma16(sc1, w, qf[1][k][0], qf[1][k][1]); }
        }
        if (r0) { qsa_pairs_tile(st[0], sc0, ok_s[warp], g, t4, ps[warp][0]); }
        if (r1) { qsa_pairs_tile(st[1], sc1, ok_s[warp], g, t4, ps[warp][1]); }
        __syncwarp();
        qsa_mma_row<GGML_TYPE_Q8_0>(vrow, ok, KVs + key*QSA_MMA_ROW + hf*128);
        __syncwarp();
        uint32_t pb[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const half2 h = __halves2half2(ps[warp][r][2*t4 + 8*e][g], ps[warp][r][2*t4 + 8*e + 1][g]);
                memcpy(&pb[r][e], &h, 4);
            }
        }
#pragma unroll
        for (int k = 0; k < D/16; ++k) {
            uint32_t w[4];
            qsa_ldsm4<true>(w, KVs + ((lane & 7) + (lane >> 4)*8)*QSA_MMA_ROW + k*16 + ((lane >> 3) & 1)*8);
            if (r0) { qsa_mma16(st[0].o[k], w, pb[0][0], pb[0][1]); }
            if (r1) { qsa_mma16(st[1].o[k], w, pb[1][0], pb[1][1]); }
        }
        __syncwarp();
    }
    // the 4 warps merged
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int x = 4; x <= 16; x <<= 1) {
            st[r].la += __shfl_xor_sync(0xffffffffu, st[r].la, x);
            st[r].lb += __shfl_xor_sync(0xffffffffu, st[r].lb, x);
        }
        if (g == 0) {
            wm[warp][8*r + 2*t4] = st[r].ma; wm[warp][8*r + 2*t4 + 1] = st[r].mb;
            wl[warp][8*r + 2*t4] = st[r].la; wl[warp][8*r + 2*t4 + 1] = st[r].lb;
        }
    }
    __syncthreads();
    float * acc = (float *) sm;   // [query*8 + head][QSA_MMA_ROW]
    float f[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float M[2] = { -INFINITY, -INFINITY };
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            M[0] = fmaxf(M[0], wm[w][8*r + 2*t4]);
            M[1] = fmaxf(M[1], wm[w][8*r + 2*t4 + 1]);
        }
        f[r][0] = st[r].ma == -INFINITY ? 0.0f : __expf(st[r].ma - M[0]);
        f[r][1] = st[r].mb == -INFINITY ? 0.0f : __expf(st[r].mb - M[1]);
    }
    if (threadIdx.x < 16) {
        const int h = threadIdx.x;
        float M = -INFINITY, L = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            M = fmaxf(M, wm[w][h]);
        }
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            L += wm[w][h] == -INFINITY ? 0.0f : __expf(wm[w][h] - M)*wl[w][h];
        }
        s_l[h] = L > 0.0f ? 1.0f/L : 0.0f;
    }
    for (int w = 0; w < 4; ++w) {
        if (warp == w) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int k = 0; k < D/16; ++k) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        float * x = acc + (8*r + 2*t4 + (e & 1))*QSA_MMA_ROW + k*16 + g + (e >> 1)*8;
                        const float v = st[r].o[k][e]*f[r][e & 1];
                        *x = w == 0 ? v : *x + v;
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < (two ? 2 : 1)*G*D/4; i += 128) {
        const int h = i/(D/4), d4 = i % (D/4), r = h/G;
        float4 v = ((const float4 *) (acc + h*QSA_MMA_ROW))[d4];
        const float s = s_l[h];
        v.x *= s; v.y *= s; v.z *= s; v.w *= s;
        ((float4 *) (a.out + ((int64_t) (t0 + r)*a.n_head_kv*G + kvh*G + h % G)*D))[d4] = v;
    }
}

bool ggml_cuda_qsa_pairs_on(const int cc) {
    static const bool on = !getenv("GGML_CUDA_QSA_PAIRS") || atoi(getenv("GGML_CUDA_QSA_PAIRS")) != 0;
    return on && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

void ggml_cuda_qsa_pairs(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];
    qsa_pairs_args a;
    a.Q = (const char *) Q->data; a.K = (const char *) K->data; a.V = (const char *) V->data;
    a.lists = (const int32_t *) mask->src[4]->data; a.mask = (const half *) mask->data; a.out = (float *) dst->data;
    a.sQ1 = Q->nb[1]; a.sQ2 = Q->nb[2]; a.sK1 = K->nb[1]; a.sK2 = K->nb[2]; a.sV1 = V->nb[1]; a.sV2 = V->nb[2];
    a.n_list = (int) mask->ne[0]; a.n_q = (int) Q->ne[1]; a.n_head_kv = (int) K->ne[2];
    memcpy(&a.scale, (const float *) dst->op_params + 0, sizeof(float));
    static const cudaError_t attr = cudaFuncSetAttribute(k_qsa_pairs, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) QSA_PAIRS_SMEM);
    CUDA_CHECK(attr);
    k_qsa_pairs<<<dim3((unsigned) a.n_head_kv, (unsigned) ((a.n_q + 1)/2)), 128, QSA_PAIRS_SMEM, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
#else
bool ggml_cuda_qsa_pairs_on(const int) { return false; }
void ggml_cuda_qsa_pairs(ggml_backend_cuda_context &, const ggml_tensor *) { GGML_ABORT("qsa_pairs"); }
#endif

static ggml_tensor qsa_dec_view(ggml_type type, void * data, ggml_backend_buffer_t buffer,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, size_t nb1, size_t nb2, size_t nb3) {
    ggml_tensor t = {};
    t.type = type; t.data = data; t.buffer = buffer;
    t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = ne3;
    t.nb[0] = ggml_type_size(type); t.nb[1] = nb1; t.nb[2] = nb2; t.nb[3] = nb3;
    return t;
}

// the op's sizes (no memory read): every field of qsa_dec_args but the pointers
static void qsa_dec_shape(const ggml_tensor * dst, qsa_dec_args & a) {
    const ggml_tensor * q = dst->src[0], * idx_q = dst->src[1], * idx_k = dst->src[2], * members = dst->src[3];
    const ggml_tensor * tail = dst->src[4], * k = dst->src[8], * v = dst->src[9];
    a.idx_scale = ggml_get_op_params_f32(dst, 1);
    a.idx_dim = (int) idx_k->ne[0]; a.n_idx_h = idx_q ? (int) idx_q->ne[1] : 0; a.kpool = (int) members->ne[0]; a.n_pool = (int) members->ne[1];
    a.n_top = std::min<int>(ggml_get_op_params_i32(dst, 2), a.n_pool); a.n_tail = (int) tail->ne[0];
    a.n_cells = (int) k->ne[2]; a.n_t = (int) q->ne[2]; a.n_kvh = (int) k->ne[1]; a.D = (int) q->ne[0];
    a.n_sel = GGML_PAD(a.n_top*a.kpool + a.n_tail, FATTN_KQ_STRIDE);
    a.idx_type = idx_k->type; a.k_type = k->type; a.v_type = v->type;
    a.s_idx_q1 = idx_q ? idx_q->nb[1] : 0; a.s_idx_q2 = idx_q ? idx_q->nb[2] : 0; a.s_idx_k = idx_k->nb[1]; a.s_tail = tail->nb[1];
    a.k_nb1 = k->nb[1]; a.k_nb2 = k->nb[2]; a.v_nb1 = v->nb[1]; a.v_nb2 = v->nb[2];
}

// the temporary memory of the op, in the scheduler's scratch (GGML_SCHED_SCRATCH_SRC): its own buffers, then the top-k's
// and the flash attention's. In the pool, each new count of queries (1 for a draft, up to 5 for an MTP check) added buffers
// that the pool kept: 124 MiB at the end of a 19k prompt and its answer on Qwen3.8 (12 buffers of 6 to 16 MiB), past the
// MoE cache's sizing; in the scratch the graph's compute buffer holds them, lent by the cache for the graph
struct qsa_dec_layout {
    size_t score = 0, top = 0, rows = 0, cnt = 0, mask = 0, k16 = 0, v16 = 0, topk = 0, fa = 0, size = 0;
};

static qsa_dec_layout qsa_dec_get_layout(const qsa_dec_args & a, size_t fa_bytes) {
    qsa_dec_layout l;
    const size_t n_t = a.n_t, n_sel = a.n_sel;
    l.score = l.size; l.size += GGML_PAD((size_t) a.n_pool*n_t*sizeof(float),   256);
    l.top   = l.size; l.size += GGML_PAD((size_t) a.n_top*n_t*sizeof(int32_t),  256);
    l.rows  = l.size; l.size += GGML_PAD(n_sel*n_t*sizeof(int32_t),              256);
    l.cnt   = l.size; l.size += GGML_PAD(2*n_t*sizeof(int32_t),                  256);
    l.mask  = l.size; l.size += GGML_PAD(n_sel*n_t*sizeof(half),                 256);
    l.k16   = l.size; l.size += GGML_PAD(n_sel*n_t*a.n_kvh*a.D*sizeof(half),     256);
    l.v16   = l.size; l.size += GGML_PAD(n_sel*n_t*a.n_kvh*a.D*sizeof(half),     256);
    l.topk  = l.size; l.size += GGML_PAD(ggml_cuda_top_k_live_scratch_size(a.n_pool, a.n_t), 256);
    l.fa    = l.size; l.size += GGML_PAD(fa_bytes, 256);
    return l;
}

// the flash attention of step 5 over the gathered rows (k16, v16, mask: may be null for a size query)
struct qsa_dec_fa {
    ggml_tensor tq, tk, tv, tm, fa;
};

static void qsa_dec_fa_build(qsa_dec_fa & f, const ggml_tensor * dst, const qsa_dec_args & a, half * k16, half * v16, half * mask) {
    const ggml_tensor * q = dst->src[0];
    // a query per stream, as the gathered attention of qwen4exp's graph (K/V [D, n_sel, n_kvh, n_t] of the rows)
    const int64_t D = a.D, n_head = q->ne[1], n_t = a.n_t, n_sel = a.n_sel, n_kvh = a.n_kvh;
    f.tq = qsa_dec_view(GGML_TYPE_F32, q->data, q->buffer, D, 1, n_head, n_t, q->nb[2], q->nb[1], q->nb[2]);
    const size_t hb = D*sizeof(half);
    f.tk = qsa_dec_view(GGML_TYPE_F16, k16, dst->buffer, D, n_sel, n_kvh, n_t, n_kvh*hb, hb, n_sel*n_kvh*hb);
    f.tv = qsa_dec_view(GGML_TYPE_F16, v16, dst->buffer, D, n_sel, n_kvh, n_t, n_kvh*hb, hb, n_sel*n_kvh*hb);
    f.tm = qsa_dec_view(GGML_TYPE_F16, mask, dst->buffer, n_sel, 1, 1, n_t,
                        n_sel*sizeof(half), n_sel*sizeof(half), n_sel*sizeof(half));
    f.fa = *dst;
    f.fa.op = GGML_OP_FLASH_ATTN_EXT;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        f.fa.src[i] = nullptr;
    }
    memset(f.fa.op_params, 0, sizeof(f.fa.op_params));
    const float params[3] = { ggml_get_op_params_f32(dst, 0), 0.0f, 0.0f };
    memcpy(f.fa.op_params, params, sizeof(params));
    f.fa.src[0] = &f.tq; f.fa.src[1] = &f.tk; f.fa.src[2] = &f.tv; f.fa.src[3] = &f.tm;
    ggml_prec_set_acc(&f.fa, GGML_PREC_F32);
}

size_t ggml_cuda_qsa_decode_scratch_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    qsa_dec_args a = {};
    qsa_dec_shape(dst, a);
    qsa_dec_fa f;
    qsa_dec_fa_build(f, dst, a, nullptr, nullptr, nullptr);
    // the KV length is given (fattn_kv_max), as in the op: no KV_max of the attention's own; the query also records the
    // kernel's private memory for the queues' scratch (ggml_cuda_prime_queues)
    int dummy = 0;
    ctx.fattn_kv_max = &dummy;
    const size_t fa_bytes = ggml_cuda_flash_attn_ext_scratch_size(ctx, &f.fa);
    ctx.fattn_kv_max = nullptr;
    return qsa_dec_get_layout(a, fa_bytes).size;
}

void ggml_cuda_op_qsa_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * idx_q    = dst->src[1];
    const ggml_tensor * idx_k    = dst->src[2];
    const ggml_tensor * members  = dst->src[3];
    const ggml_tensor * tail     = dst->src[4];
    const ggml_tensor * cell_pos = dst->src[5];
    const ggml_tensor * tok_pos  = dst->src[6];
    const ggml_tensor * meta     = dst->src[7];
    const ggml_tensor * k        = dst->src[8];
    const ggml_tensor * v        = dst->src[9];
    cudaStream_t stream = ctx.stream();
    ggml_cuda_mk_direct(ctx.mk, stream);

    qsa_dec_args a = {};
    qsa_dec_shape(dst, a);
    a.idx_q = idx_q ? (const float *) idx_q->data : nullptr; a.idx_k = (const char *) idx_k->data; a.members = (const int32_t *) members->data;
    a.tail = (const int32_t *) tail->data; a.cell_pos = (const int32_t *) cell_pos->data;
    a.tok_pos = (const int32_t *) tok_pos->data;
    a.tok_rank = tok_pos->ne[1] >= 2 ? (const int32_t *) ((const char *) tok_pos->data + tok_pos->nb[1]) : a.tok_pos;
    a.meta = (const int32_t *) meta->data; a.k = (const char *) k->data; a.v = (const char *) v->data;

    // the scheduler's scratch when it gave one (its own buffers at least: the top-k's and the attention's check theirs),
    // else pool memory
    const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
    const size_t scratch_bytes = scratch_t && scratch_t->data ? ggml_nbytes(scratch_t) : 0;
    const qsa_dec_layout l = qsa_dec_get_layout(a, 0);
    char * scratch = scratch_bytes >= l.fa ? (char *) scratch_t->data : nullptr;
    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float>   score(pool);
    ggml_cuda_pool_alloc<int32_t> top(pool);
    ggml_cuda_pool_alloc<int32_t> rows(pool);
    ggml_cuda_pool_alloc<int32_t> cnt(pool);
    ggml_cuda_pool_alloc<half>    mask(pool);
    ggml_cuda_pool_alloc<half>    k16(pool);
    ggml_cuda_pool_alloc<half>    v16(pool);
    if (scratch) {
        a.score = (float *) (scratch + l.score); a.top = (int32_t *) (scratch + l.top); a.rows = (int32_t *) (scratch + l.rows);
        a.cnt = (int32_t *) (scratch + l.cnt); a.mask = (half *) (scratch + l.mask);
        a.k16 = (half *) (scratch + l.k16); a.v16 = (half *) (scratch + l.v16);
    } else {
        a.score = score.alloc((size_t) a.n_pool*a.n_t); a.top = top.alloc((size_t) a.n_top*a.n_t);
        a.rows = rows.alloc((size_t) a.n_sel*a.n_t); a.cnt = cnt.alloc(2*(size_t) a.n_t); a.mask = mask.alloc((size_t) a.n_sel*a.n_t);
        a.k16 = k16.alloc((size_t) a.n_sel*a.n_t*a.n_kvh*a.D); a.v16 = v16.alloc((size_t) a.n_sel*a.n_t*a.n_kvh*a.D);
    }
    a.kv_max = a.cnt + a.n_t;

    // 1, 2
    // TEST (16 Dec.): GGML_CUDA_QSA_IDENTITY=0 reads members even when the layout is by order (the identity)
    static const bool qsa_identity = !getenv("GGML_CUDA_QSA_IDENTITY") || atoi(getenv("GGML_CUDA_QSA_IDENTITY")) != 0;
    if (!idx_q) {
        a.top = nullptr;   // every live block selected (the graph's choice: no more of them than n_top): no score, no top-k
    } else {
        static const bool score_cit = [] { const char * e = getenv("GGML_CUDA_QSA_SCORE_CIT"); return !e || atoi(e) != 0; }();
        static const int score_tc = getenv("GGML_CUDA_QSA_SCORE_TC") ? atoi(getenv("GGML_CUDA_QSA_SCORE_TC")) : 1;
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        const bool tc = score_tc != 0 && idx_k->type == GGML_TYPE_Q8_0 && a.idx_dim == 128 && a.n_idx_h == 4 && a.n_t <= 8 && a.s_idx_k % 4 == 0 &&
            (uintptr_t) a.idx_k % 4 == 0 && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
        const auto launch_tc = [&](const qsa_dec_args & b) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            const int g = std::min(328, (b.n_pool + (b.n_t <= 4 ? qsa_tc_keys<1> : qsa_tc_keys<2>) - 1)/(b.n_t <= 4 ? qsa_tc_keys<1> : qsa_tc_keys<2>));
            if (b.n_t <= 4) {
                if (qsa_identity) k_qsa_dec_score_tc<1, true ><<<g, QSA_TC_WARPS*32, qsa_tc_smem<1>, stream>>>(b);
                else              k_qsa_dec_score_tc<1, false><<<g, QSA_TC_WARPS*32, qsa_tc_smem<1>, stream>>>(b);
            } else {
                if (qsa_identity) k_qsa_dec_score_tc<2, true ><<<g, QSA_TC_WARPS*32, qsa_tc_smem<2>, stream>>>(b);
                else              k_qsa_dec_score_tc<2, false><<<g, QSA_TC_WARPS*32, qsa_tc_smem<2>, stream>>>(b);
            }
#else
            GGML_UNUSED(b);
#endif
        };
        if (tc) {
            launch_tc(a);
        } else if (score_cit && idx_k->type == GGML_TYPE_Q8_0 && a.idx_dim == 128 && a.n_idx_h == 4) {
            const int n_cols = a.n_pool;   // an upper bound: the kernel reads the live count on the device
            const dim3 g(std::min(QSA_DEC_SC_GROUPS, (n_cols + 15) / 16), a.n_t);
            if (qsa_identity) {
                k_qsa_dec_score_q8_rows<true><<<g, 256, 0, stream>>>(a);
            } else {
                k_qsa_dec_score_q8_rows<false><<<g, 256, 0, stream>>>(a);
            }
        } else if (idx_k->type == GGML_TYPE_Q8_0 && a.idx_dim == 128 && a.n_t <= QSA_DEC_SQ_MAX_T) {
            const size_t smem = (size_t) a.n_t*a.n_idx_h*128*sizeof(float);
            k_qsa_dec_score_q8<<<(a.n_pool + QSA_DEC_SQ_POOLS - 1) / QSA_DEC_SQ_POOLS, 8*QSA_DEC_SQ_POOLS, smem, stream>>>(a);
        } else {
            const size_t smem = (size_t) a.n_idx_h*a.idx_dim*sizeof(float);
            k_qsa_dec_score<<<dim3((a.n_pool + QSA_DEC_SCORE_WARPS - 1) / QSA_DEC_SCORE_WARPS, a.n_t), QSA_DEC_SCORE_WARPS*WARP_SIZE, smem, stream>>>(a);
        }
        CUDA_CHECK(cudaGetLastError());
        const bool topk_scratch = scratch && scratch_bytes >= l.fa && ggml_cuda_top_k_live_scratch_size(a.n_pool, a.n_t) > 0;
        ggml_cuda_top_k_live(pool, a.score, a.top, a.n_pool, a.n_t, a.n_top, a.meta + 1, stream, topk_scratch ? scratch + l.topk : nullptr);
    }
    // 3 to 5, GGML_CUDA_QSA_ATTN (on by default on CUDA, off on HIP; 0 for the path below): the attention by the entries (k_qsa_dec_attn), its chunks' parts in the K copy's
    // memory (unused on this path)
    {
        // on by default on CUDA; off by default on HIP: RX 7900 XT, Qwen3.8 (G = 12, K q8_0, V q4_0), replay at 19k with
        // T = 3, the step 20.16 / 20.18 ms off against 20.30 / 20.33 on (+0.7 %), the gather and the flash attention (WMMA)
        // faster there; GGML_CUDA_QSA_ATTN=1 turns it on
        static const bool attn_list = [] {
            const char * e = getenv("GGML_CUDA_QSA_ATTN");
#if defined(GGML_USE_HIP)
            return e && atoi(e) != 0;
#else
            return !e || atoi(e) != 0;
#endif // defined(GGML_USE_HIP)
        }();
        const ggml_tensor * q = dst->src[0];
        const int n_head = (int) q->ne[1], G = n_head / a.n_kvh;
        const int n_e = a.n_top*a.kpool + a.n_tail;
        // HIP: in place (3, k_qsa_dec_attn3) by default where it applies, K q8_0 and V q4_0 / q8_0 (Fred, 17 Dec.; Qwen4 G = 8
        // in service 31.5 against 61.1 us a layer, Qwen3.8 G = 12 replay 19k ahead 4 pairs out of 4); elsewhere the gather and
        // the flash attention as before. GGML_CUDA_QSA_ATTN=0 turns it off
        // CUDA (26 Dec., RTX 3090, Qwen4 UD-Q3_K_XL, 6 rows, traces of one binary): in place too for G = 8, with a split of 128
        // entries: the merge's time follows the bytes of the parts (71 chunks of the cell list a row and a head, 7 MB, more
        // than the L2: 13.0 us; 18 parts: 6.4), the attention 19.5 -> 19.0 us a layer; the main pass 8 723 -> 8 639 us. A split
        // of 64: 20.6 + 7.6; of 256: 29.3 + 4.9. G = 12 not measured there: the cell list. GGML_CUDA_QSA_ATTN=1: the cell list
        static const bool in_place_default = getenv("GGML_CUDA_QSA_ATTN") == nullptr;   // in place where nothing is asked
#if defined(GGML_USE_HIP)
        static const int a2_spl_default = 64;
#else
        static const int a2_spl_default = 128;
#endif // defined(GGML_USE_HIP)
        static const int attn_mode = [] { const char * e = getenv("GGML_CUDA_QSA_ATTN"); return e ? atoi(e) : (in_place_default ? 3 : 0); }();
        static const int a2_spl = [] { const char * e = getenv("GGML_CUDA_QSA_A2_SPLIT"); return e ? atoi(e) : a2_spl_default; }();
        GGML_ASSERT(a2_spl >= QSA_A3_P && a2_spl <= QSA_A3_MAX && a2_spl % QSA_A3_P == 0);
#if defined(GGML_USE_HIP)
        const bool a2_here = true;
#else
        const bool a2_here = !in_place_default || G == 8;
#endif // defined(GGML_USE_HIP)
        const bool a2 = attn_mode == 3 && a2_here && k->type == GGML_TYPE_Q8_0 && (v->type == GGML_TYPE_Q4_0 || v->type == GGML_TYPE_Q8_0);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        // Ampere and later, a step (up to 16 rows), a KV of whole Q8_0 / Q4_0 rows: k_qsa_dec_mma. GGML_CUDA_QSA_MMA=0: k_qsa_dec_attn3
        static const bool mma_on = !getenv("GGML_CUDA_QSA_MMA") || atoi(getenv("GGML_CUDA_QSA_MMA")) != 0;
        const bool mma = a2 && mma_on && a.n_t <= ggml_cuda_step_rows(16) && a.k_nb1 == 272 && a.v_nb1 == (v->type == GGML_TYPE_Q8_0 ? 272u : 144u) &&
            (uintptr_t) k->data % 8 == 0 && (uintptr_t) v->data % 8 == 0 && a.k_nb2 % 8 == 0 && a.v_nb2 % 8 == 0 && ggml_cuda_highest_compiled_arch(ggml_cuda_info().devices[ctx.device].cc) >= GGML_CUDA_CC_AMPERE;
#else
        const bool mma = false;
#endif
        const int n_chunks = mma ? 8 : a2 ? (n_e + a2_spl - 1) / a2_spl : (n_e + QSA_ATTN_C - 1) / QSA_ATTN_C;
        const size_t ml_bytes = GGML_PAD((size_t) a.n_t*n_head*n_chunks*sizeof(float2), 256);
        const size_t part_bytes = ml_bytes + (size_t) a.n_t*n_head*n_chunks*QSA_ATTN_D*sizeof(float);
        if ((attn_list || (in_place_default && a2)) && a.D == QSA_ATTN_D && (G == 8 || G == 12) &&
                part_bytes <= (size_t) a.n_sel*a.n_t*a.n_kvh*a.D*sizeof(half) &&
                dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && q->nb[0] == sizeof(float)) {
            static bool logged[2] = { false, false };   // once per G
            if (!logged[G == 12]) {
                logged[G == 12] = true;
                GGML_LOG_INFO("%s: QSA decode attention by the cell list (GGML_CUDA_QSA_ATTN=0 to disable, %d query heads a KV head)\n", __func__, G);
            }
            qsa_attn_args b = {};
            b.q = (const float *) q->data; b.q_s1 = q->nb[1] / sizeof(float); b.q_s2 = q->nb[2] / sizeof(float);
            b.scale = ggml_get_op_params_f32(dst, 0);
            b.n_head = n_head; b.n_chunks = n_chunks;
            b.ml = (float2 *) a.k16;
            b.po = (float *) ((char *) a.k16 + ml_bytes);
            b.dst = (float *) dst->data; b.d_s1 = dst->nb[1] / sizeof(float); b.d_s3 = dst->nb[3] / sizeof(float);
            const dim3 grid(n_chunks, a.n_kvh, a.n_t);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (mma) {
                const bool v4 = v->type == GGML_TYPE_Q4_0;
#define QSA_MMA_L(GG) \
                if (qsa_identity) { if (v4) qsa_mma_launch<GG, true,  GGML_TYPE_Q4_0>(a, b, stream); else qsa_mma_launch<GG, true,  GGML_TYPE_Q8_0>(a, b, stream); } \
                else              { if (v4) qsa_mma_launch<GG, false, GGML_TYPE_Q4_0>(a, b, stream); else qsa_mma_launch<GG, false, GGML_TYPE_Q8_0>(a, b, stream); }
                if (G == 8) { QSA_MMA_L(8) } else { QSA_MMA_L(12) }
#undef QSA_MMA_L
            } else
#endif
            if (a2) {
#define QSA_A2_L(GG, ID, VV) k_qsa_dec_attn3<GG, ID, VV><<<grid, QSA_ATTN_WARPS*WARP_SIZE, 0, stream>>>(a, b, a2_spl)
                const bool v4 = v->type == GGML_TYPE_Q4_0;
                if (G == 8) {
                    if (qsa_identity) { if (v4) QSA_A2_L(8, true, GGML_TYPE_Q4_0); else QSA_A2_L(8, true, GGML_TYPE_Q8_0); }
                    else              { if (v4) QSA_A2_L(8, false, GGML_TYPE_Q4_0); else QSA_A2_L(8, false, GGML_TYPE_Q8_0); }
                } else {
                    if (qsa_identity) { if (v4) QSA_A2_L(12, true, GGML_TYPE_Q4_0); else QSA_A2_L(12, true, GGML_TYPE_Q8_0); }
                    else              { if (v4) QSA_A2_L(12, false, GGML_TYPE_Q4_0); else QSA_A2_L(12, false, GGML_TYPE_Q8_0); }
                }
#undef QSA_A2_L
            } else if (G == 8) {
                if (qsa_identity) k_qsa_dec_attn<8, true><<<grid, QSA_ATTN_WARPS*WARP_SIZE, 0, stream>>>(a, b);
                else k_qsa_dec_attn<8, false><<<grid, QSA_ATTN_WARPS*WARP_SIZE, 0, stream>>>(a, b);
            } else {
                if (qsa_identity) k_qsa_dec_attn<12, true><<<grid, QSA_ATTN_WARPS*WARP_SIZE, 0, stream>>>(a, b);
                else k_qsa_dec_attn<12, false><<<grid, QSA_ATTN_WARPS*WARP_SIZE, 0, stream>>>(a, b);
            }
            CUDA_CHECK(cudaGetLastError());
            // the output rotated back and gated by the merge itself, unless ggml-alloc placed the product over the parts
            // that other blocks still read (the scratch is free after this node)
            static const bool merge_gate = !getenv("GGML_CUDA_QSA_MERGE_GATE") || atoi(getenv("GGML_CUDA_QSA_MERGE_GATE")) != 0;
            const fwht_gate_args * ga = merge_gate ? ctx.fattn_gate : nullptr;
            if (ga) {
                const char * gl = (const char *) ga->dst, * gh = gl + ga->n_dst*sizeof(float);
                const char * pl = (const char *) b.ml, * ph = pl + part_bytes;
                if (gl < ph && pl < gh) {
                    ga = nullptr;
                }
            }
            const dim3 mg(n_head, a.n_t);
            if (ga) {
                const int64_t o16 = ctx.x16_mm != nullptr && ctx.x16_p == ga->dst ? ctx.x16_mm->src[1]->ne[0] : 0;
                size_t pfb = 0;
                const char * pf = o16 > 0 ? ggml_cuda_dense_tiles_codes(ctx, ctx.x16_mm->src[0], pfb) : nullptr;
                pfb = std::min(pfb, (size_t) 3 << 20);
                if (mma) {
                    k_qsa_dec_attn_merge<true, 1><<<mg, QSA_ATTN_D, 0, stream>>>(b, *ga, o16, pf, pfb);
                } else {
                    k_qsa_dec_attn_merge<true, QSA_ATTN_MERGE_SPLIT><<<mg, QSA_ATTN_MERGE_SPLIT*QSA_ATTN_D, 0, stream>>>(b, *ga, o16, pf, pfb);
                }
                ctx.fattn_gate_done = true;
            } else if (mma) {
                k_qsa_dec_attn_merge<false, 1><<<mg, QSA_ATTN_D, 0, stream>>>(b, fwht_gate_args {}, 0, nullptr, 0);
            } else {
                k_qsa_dec_attn_merge<false, QSA_ATTN_MERGE_SPLIT><<<mg, QSA_ATTN_MERGE_SPLIT*QSA_ATTN_D, 0, stream>>>(b, fwht_gate_args {}, 0, nullptr, 0);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    // 3, 4
    const auto quant = [](ggml_type t) { return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0; };
    const bool rows_q = quant(k->type) && quant(v->type) && (a.n_kvh*a.D) % 16 == 0 &&
        k->nb[1] == ggml_row_size(k->type, a.D) && v->nb[1] == ggml_row_size(v->type, a.D);
    static const bool compact = getenv("GGML_CUDA_QSA_COMPACT") && atoi(getenv("GGML_CUDA_QSA_COMPACT")) != 0;
    if (compact || !rows_q) {
        k_qsa_dec_compact<<<a.n_t, QSA_DEC_CT_THREADS, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
    }
    if (rows_q) {
        const auto args = [&](const ggml_tensor * src, half * dst16) {
            get_rows_q_args g = {};
            g.src0 = src->data; g.ids = a.rows; g.dst = dst16;
            g.ne00 = (int64_t) a.n_kvh*a.D; g.nb01 = src->nb[2]; g.nb02 = 0; g.nb03 = 0;
            g.ne10 = a.n_sel; g.ne11 = a.n_t; g.ne12 = 1;
            g.s10 = 1; g.s11 = a.n_sel; g.s12 = 0;
            g.s1 = (size_t) a.n_kvh*a.D; g.s2 = (size_t) a.n_sel*a.n_kvh*a.D; g.s3 = 0;
            g.type = src->type; g.n_rows = a.n_sel*a.n_t;
            return g;
        };
        const get_rows_q_args ak = args(k, a.k16), av = args(v, a.v16);
        if (compact) {
            k_qsa_dec_gather_q<<<dim3((ak.n_rows + GET_ROWS_Q_ROWS_PER_BLOCK - 1) / GET_ROWS_Q_ROWS_PER_BLOCK, 1, 2), 256, 0, stream>>>(ak, av);
        } else {
            const dim3 g((ak.n_rows + GET_ROWS_Q_ROWS_PER_BLOCK - 1) / GET_ROWS_Q_ROWS_PER_BLOCK, 1, 2);
            if (qsa_identity) {
                k_qsa_dec_gather_direct<true><<<g, 256, 0, stream>>>(a, ak, av);
            } else {
                k_qsa_dec_gather_direct<false><<<g, 256, 0, stream>>>(a, ak, av);
            }
        }
    } else {
        k_qsa_dec_gather<<<dim3((a.n_sel + QSA_DEC_GATHER_ROWS - 1) / QSA_DEC_GATHER_ROWS, a.n_t), QSA_DEC_THREADS, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());

    // 5
    qsa_dec_fa f;
    qsa_dec_fa_build(f, dst, a, a.k16, a.v16, a.mask);
    // the rest of the scratch: the attention takes it if it is enough (launch_fattn checks), else the pool
    ggml_tensor fa_scratch = {};
    if (scratch && scratch_bytes > l.fa) {
        fa_scratch = qsa_dec_view(GGML_TYPE_I8, scratch + l.fa, dst->buffer, (int64_t) (scratch_bytes - l.fa), 1, 1, 1,
                                  scratch_bytes - l.fa, scratch_bytes - l.fa, scratch_bytes - l.fa);
        f.fa.src[GGML_SCHED_SCRATCH_SRC] = &fa_scratch;
    }
    ctx.fattn_kv_max = a.kv_max;
    ggml_cuda_flash_attn_ext(ctx, &f.fa);
    ctx.fattn_kv_max = nullptr;
}

bool ggml_cuda_qsa_decode_supported(const ggml_tensor * op) {
    const ggml_tensor * idx_k = op->src[2];
    const ggml_tensor * k = op->src[8];
    const ggml_tensor * v = op->src[9];
    const auto kv_ok = [](ggml_type t) { return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0; };
    return (idx_k->type == GGML_TYPE_F32 || idx_k->type == GGML_TYPE_F16 || idx_k->type == GGML_TYPE_Q8_0) &&
           kv_ok(k->type) && kv_ok(v->type) && op->src[0]->ne[0] % WARP_SIZE == 0 && (!op->src[1] || (op->src[1]->ne[0] <= 8*WARP_SIZE &&
           (int64_t) op->src[1]->ne[0]*op->src[1]->ne[1]*sizeof(float) <= 48*1024));
}
