#pragma once

// The k largest (k <= 16) of a few long rows, in two launches: the columns of top_k_small in the same order (keys of
// top_k_float_to_ordered; among equal keys the lowest columns).
// Derived from QEngine's k_top16 (src/models/glimmer/kernels/drafter.cuh, commit aaaec5e; MIT, Copyright (c) 2026
// Krzysztof Jagus, licenses/LICENSE-qengine): a row is cut in ranges, a block each; a thread keeps the largest key of 64
// neighbours; the K best groups hold the range's K best columns, which are then taken one by one. Here: integer keys, so
// that ties go to the lowest column, rows of any length, and a merge of the ranges in top_k_small's order.
// top_k_small has one block a row, so 5 to 8 of a card's SMs, and offers every column to a list of K.
// Needs top_k_float_to_ordered (top-k.cu, which includes it).

#define TOP_K_SPLIT_THREADS 512
#define TOP_K_SPLIT_RANGES  4    // blocks a row
#define TOP_K_SPLIT_GROUP   64   // columns of a group
#define TOP_K_SPLIT_PER     4    // groups a thread at most

static constexpr int top_k_split_max_cols = TOP_K_SPLIT_RANGES * TOP_K_SPLIT_THREADS * TOP_K_SPLIT_PER * TOP_K_SPLIT_GROUP;   // 524,288

// the largest value of a block, to all its threads; sm: a value a warp and the result
static __device__ __forceinline__ uint64_t top_k_split_max(uint64_t v, uint64_t * sm) {
    constexpr int warp_size = 32, n_warps = TOP_K_SPLIT_THREADS / warp_size;
#pragma unroll
    for (int off = warp_size/2; off > 0; off >>= 1) {
        v = max(v, (uint64_t) __shfl_xor_sync(0xFFFFFFFF, v, off, warp_size));
    }
    if (threadIdx.x % warp_size == 0) {
        sm[threadIdx.x / warp_size] = v;
    }
    __syncthreads();
    if (threadIdx.x < warp_size) {
        v = threadIdx.x < n_warps ? sm[threadIdx.x] : 0;
#pragma unroll
        for (int off = warp_size/2; off > 0; off >>= 1) {
            v = max(v, (uint64_t) __shfl_xor_sync(0xFFFFFFFF, v, off, warp_size));
        }
        if (threadIdx.x == 0) {
            sm[n_warps] = v;
        }
    }
    __syncthreads();
    v = sm[n_warps];
    __syncthreads();
    return v;
}

// a range of a row: its K best entries, key << 32 | ~column (the larger the better), 0 past its columns. out [row][range][K]
template <int K>
__launch_bounds__(TOP_K_SPLIT_THREADS, 1)
static __global__ void top_k_split_range(const float * __restrict__ src, uint64_t * __restrict__ out, const int ncols) {
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "wave32");
    constexpr int T = TOP_K_SPLIT_THREADS, G = TOP_K_SPLIT_GROUP, PER = TOP_K_SPLIT_PER, N = (K*G + T - 1) / T;
    __shared__ uint64_t sm[T/32 + 1];
    __shared__ int s_group[K];
    const int tid = threadIdx.x, row = blockIdx.x / TOP_K_SPLIT_RANGES, range = blockIdx.x % TOP_K_SPLIT_RANGES;
    const int n_groups = (ncols + G - 1) / G;
    const int g0 = range * n_groups / TOP_K_SPLIT_RANGES, g1 = (range + 1) * n_groups / TOP_K_SPLIT_RANGES;
    const float * row_src = src + (size_t) row * ncols;
    const bool aligned = ((uintptr_t) row_src & 15) == 0;
    uint64_t best[PER];   // a group: its largest key << 32 | ~group
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int g = g0 + tid + T*i;
        best[i] = 0;
        if (g < g1) {
            uint32_t m = 0;
            if (aligned && (g + 1)*G <= ncols) {
                const float4 * p = (const float4 *) (row_src + (size_t) g*G);
#pragma unroll
                for (int j = 0; j < G/4; ++j) {
                    const float4 f = p[j];
                    m = max(m, max(max(top_k_float_to_ordered(f.x), top_k_float_to_ordered(f.y)),
                                   max(top_k_float_to_ordered(f.z), top_k_float_to_ordered(f.w))));
                }
            } else {
                for (int c = g*G; c < min(ncols, (g + 1)*G); ++c) {
                    m = max(m, top_k_float_to_ordered(row_src[c]));
                }
            }
            best[i] = (uint64_t) m << 32 | (uint32_t) ~g;
        }
    }
#pragma unroll 1
    for (int r = 0; r < K; ++r) {
        uint64_t v = best[0];
#pragma unroll
        for (int i = 1; i < PER; ++i) {
            v = max(v, best[i]);
        }
        v = top_k_split_max(v, sm);
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            best[i] = best[i] == v ? 0 : best[i];
        }
        if (tid == 0) {
            s_group[r] = v ? (int) ~(uint32_t) v : -1;
        }
    }
    __syncthreads();
    uint64_t e[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int x = tid + T*i;
        e[i] = 0;
        if (x < K*G) {
            const int g = s_group[x / G], c = g*G + x % G;
            if (g >= 0 && c < ncols) {
                e[i] = (uint64_t) top_k_float_to_ordered(row_src[c]) << 32 | (uint32_t) ~c;
            }
        }
    }
#pragma unroll 1
    for (int r = 0; r < K; ++r) {
        uint64_t v = e[0];
#pragma unroll
        for (int i = 1; i < N; ++i) {
            v = max(v, e[i]);
        }
        v = top_k_split_max(v, sm);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            e[i] = e[i] == v ? 0 : e[i];
        }
        if (tid == 0) {
            out[(size_t) blockIdx.x*K + r] = v;
        }
    }
}

// the k best of a row's ranges, in top_k_small's order: the keys above the k-th by column, then its equals by column
template <int K>
__launch_bounds__(TOP_K_SPLIT_RANGES * K, 1)
static __global__ void top_k_split_merge(const uint64_t * __restrict__ in, int * __restrict__ dst, const int k) {
    constexpr int n = TOP_K_SPLIT_RANGES * K;
    __shared__ uint64_t s[n];
    __shared__ uint32_t s_kth;
    const uint64_t v = in[(size_t) blockIdx.x*n + threadIdx.x];
    s[threadIdx.x] = v;
    __syncthreads();
    int rank = 0;
    for (int i = 0; i < n; ++i) {
        rank += s[i] > v;
    }
    const bool kept = v && rank < k;
    if (kept && rank == k - 1) {
        s_kth = (uint32_t) (v >> 32);
    }
    __syncthreads();
    const uint32_t col = ~(uint32_t) v;
    const uint64_t ord = kept ? (uint64_t) ((uint32_t) (v >> 32) == s_kth) << 32 | col : ~0ull;
    s[threadIdx.x] = ord;
    __syncthreads();
    if (kept) {
        int pos = 0;
        for (int i = 0; i < n; ++i) {
            pos += s[i] < ord;
        }
        dst[(size_t) blockIdx.x*k + pos] = (int) col;
    }
}

static size_t top_k_split_entries(int nrows, int k) {
    return (size_t) nrows * TOP_K_SPLIT_RANGES * (k <= 8 ? 8 : 16);
}

// tmp: top_k_split_entries(nrows, k); k <= 16, k <= ncols <= top_k_split_max_cols
static void top_k_split_launch(const float * src, int * dst, uint64_t * tmp, int ncols, int nrows, int k, cudaStream_t stream) {
    if (k <= 8) {
        top_k_split_range<8><<<nrows * TOP_K_SPLIT_RANGES, TOP_K_SPLIT_THREADS, 0, stream>>>(src, tmp, ncols);
        top_k_split_merge<8><<<nrows, TOP_K_SPLIT_RANGES * 8, 0, stream>>>(tmp, dst, k);
    } else {
        top_k_split_range<16><<<nrows * TOP_K_SPLIT_RANGES, TOP_K_SPLIT_THREADS, 0, stream>>>(src, tmp, ncols);
        top_k_split_merge<16><<<nrows, TOP_K_SPLIT_RANGES * 16, 0, stream>>>(tmp, dst, k);
    }
    CUDA_CHECK(cudaGetLastError());
}
