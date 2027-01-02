#include "argsort.cuh"
#include "top-k.cuh"
#include "ggml-backend-impl.h"
#if !defined(GGML_USE_MUSA)
#    include "grid-barrier.cuh"
#endif

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

#endif                            // CUB_TOP_K_AVAILABLE

#if !defined(GGML_USE_MUSA)

// a warp's vote, as a mask of lanes (HIP: __ballot; CUDA: __ballot_sync over the whole warp)
static __device__ __forceinline__ uint64_t top_k_ballot(bool pred) {
#if defined(GGML_USE_HIP)
    return __ballot(pred);
#else
    return __ballot_sync(0xffffffffu, pred);
#endif // defined(GGML_USE_HIP)
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// the columns a row takes: all, or max(live count, k) (ggml_set_live_count: the columns past the count score -inf)
static __device__ __forceinline__ int top_k_ncols_live(int ncols, int k, const int * __restrict__ n_live) {
    return n_live ? min(ncols, max(*n_live, k)) : ncols;
}

struct top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int blocks_per_row,
        int shift,
        int k,
        const int * __restrict__ n_live) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    const int ncols_live = top_k_ncols_live(ncols, k, n_live);
    for (int col = row_block * BLOCK_SIZE + tid;
         col < ncols_live;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
#pragma unroll 8
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    // the bin of the rank-th largest key, by a suffix sum over the bins (one thread walking the bins from
    // the top took most of the kernel's time); the rank read before the barriers, the chosen thread rewrites it
    const int rank = states[row].rank;
    histogram[tid] = count;
    __syncthreads();
    for (int off = 1; off < NBINS; off <<= 1) {
        const int add = tid + off < NBINS ? histogram[tid + off] : 0;
        __syncthreads();
        histogram[tid] += add;
        __syncthreads();
    }
    // histogram[b]: the keys in bins >= b; the bin is the highest one whose suffix reaches the rank (bin 0
    // if none does, as the walk ended)
    const int suffix = histogram[tid];
    const int above = tid + 1 < NBINS ? histogram[tid + 1] : 0;
    if ((suffix >= rank || tid == 0) && above < rank) {
        top_k_radix_state state = states[row];
        state.rank -= above;
        state.prefix |= (uint32_t) tid << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

// The gather is deterministic: each block of a row takes a contiguous run of columns, counts its keys above the
// k-th value's key (prefix) and equal to it, then writes them in column order after the counts of the blocks
// before it. Ties at the k-th value keep the lowest columns. (Gathering through atomic counters, the order of
// the columns and which of several equal keys were kept followed the threads' timing: two runs of an indexer's
// top-k could keep different blocks when scores tie at the cut, and everything after them differed.)
template<int BLOCK_SIZE>
static __global__ void top_k_radix_count(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int2 * __restrict__ counts,
        int ncols,
        int chunk,
        int blocks_per_row,
        int k,
        const int * __restrict__ n_live) {
    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const uint32_t prefix = states[row].prefix;
    const int begin = row_block * chunk;
    const int end = min(begin + chunk, top_k_ncols_live(ncols, k, n_live));

    int g = 0;
    int e = 0;
    for (int col = begin + tid; col < end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        g += key > prefix;
        e += key == prefix;
    }
    // block sums through the warps (a shared counter for every thread serialized them)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps = BLOCK_SIZE / warp_size;
    __shared__ int warp_g[n_warps];
    __shared__ int warp_e[n_warps];
    g = warp_reduce_sum<warp_size>(g);
    e = warp_reduce_sum<warp_size>(e);
    if (tid % warp_size == 0) {
        warp_g[tid / warp_size] = g;
        warp_e[tid / warp_size] = e;
    }
    __syncthreads();
    if (tid == 0) {
        int greater = 0;
        int equal = 0;
        for (int w = 0; w < n_warps; ++w) {
            greater += warp_g[w];
            equal += warp_e[w];
        }
        counts[(size_t) row * blocks_per_row + row_block] = make_int2(greater, equal);
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const top_k_radix_state * __restrict__ states,
        const int2 * __restrict__ counts,
        int ncols,
        int k,
        int chunk,
        int blocks_per_row,
        const int * __restrict__ n_live) {
    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    const uint32_t prefix = states[row].prefix;
    const int rank = states[row].rank;
    const int begin = row_block * chunk;
    const int end = min(begin + chunk, top_k_ncols_live(ncols, k, n_live));

    int g_off = 0;
    int e_off = 0;
#pragma unroll 8
    for (int b = 0; b < row_block; ++b) {
        const int2 c = counts[(size_t) row * blocks_per_row + b];
        g_off += c.x;
        e_off += c.y;
    }

    // a block's positions from the warps' ballots: two barriers per BLOCK_SIZE columns
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps = BLOCK_SIZE / warp_size;
    __shared__ int warp_g[n_warps];
    __shared__ int warp_e[n_warps];
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const uint64_t below = (1ull << lane) - 1;
    for (int base = begin; base < end; base += BLOCK_SIZE) {
        const int col = base + tid;
        const uint32_t key = col < end ? top_k_float_to_ordered(row_src[col]) : 0;
        const bool is_g = col < end && key > prefix;
        const bool is_e = col < end && key == prefix;
        const uint64_t mg = top_k_ballot(is_g);
        const uint64_t me = top_k_ballot(is_e);
        if (lane == 0) {
            warp_g[warp] = __popcll(mg);
            warp_e[warp] = __popcll(me);
        }
        __syncthreads();
        int pg = 0, pe = 0, tg = 0, te = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (w < warp) {
                pg += warp_g[w];
                pe += warp_e[w];
            }
            tg += warp_g[w];
            te += warp_e[w];
        }
        if (is_g) {
            row_dst[g_off + pg + __popcll(mg & below)] = col;
        }
        if (is_e) {
            const int pos = e_off + pe + __popcll(me & below);
            if (pos < rank) {
                row_dst[k - rank + pos] = col;
            }
        }
        g_off += tg;
        e_off += te;
        __syncthreads();
    }
}

// The whole selection in one kernel for a few rows (generation, verification): one block per row block, all resident
// at once, the steps above separated by grid barriers (11 launches of ~1.5 us, each behind the ~2.4 us a dependent
// launch costs, become one). Same arithmetic as the step kernels: every block of a row redoes its row's selection
// from the blocks' histograms and keeps the state in registers. The histograms alternate between two buffers (a
// block may still read pass p's while another writes pass p + 1's); the gather's counts go in the first, free from
// pass 3 on.
static __device__ __align__(256) unsigned g_top_k_bar[128];   // count [0], generation [64]: two lines

#if !defined(GGML_USE_HIP)
// TRIAL (GGML_CUDA_TOPK_BAR=1): ggml_cuda_grid_barrier as cooperative groups' grid sync does it, the block's thread 0 alone
// ordering the block's writes (after the block barrier) by an acquire-release add, and the generation stored with release
// and polled with acquire: no fence by every thread before and after
static __device__ __forceinline__ void top_k_grid_barrier_light(unsigned * count, unsigned * gen_var, unsigned & gen) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned target = gen + 1;
        unsigned old;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(count) : "memory");
        if (old == gridDim.x - 1) {
            asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(count) : "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(gen_var), "r"(target) : "memory");
        } else {
            unsigned g;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(gen_var) : "memory");
            } while (g != target);
        }
    }
    gen++;
    __syncthreads();
}
#endif // !defined(GGML_USE_HIP)

static __device__ __forceinline__ void top_k_grid_barrier(const top_k_qsa_tail & qt, unsigned & gen) {
#if !defined(GGML_USE_HIP)
    if (qt.light_bar) {
        top_k_grid_barrier_light(&g_top_k_bar[0], &g_top_k_bar[64], gen);
        return;
    }
#else
    GGML_UNUSED(qt);
#endif // !defined(GGML_USE_HIP)
    ggml_cuda_grid_barrier(&g_top_k_bar[0], &g_top_k_bar[64], gen);
}

#define TOP_K_QSA_TAIL_PER_THREAD 8   // selection slots a thread of the fused kernel holds

#if !defined(GGML_USE_HIP)
// CUDA: a row of at most TOP_K_ONE_RUNS * 32 live columns by one block of the fused kernel, the others of its row leaving
// at once. The decode step's indexer scores are sized for the largest context (65536 pools) and the grid with them, while a
// 19k prompt has ~4.8k live pools: the fused kernel's 5 grid barriers over 32 blocks per row (3 of which had columns to
// gather) were most of its 17 us on an RTX 5090, ~2 us a barrier.
// One block is bound by the latency of its reads of the row (~0.23 us per TOP_K_ONE_LOADS columns a thread, from the L2),
// so the row is read 3 times instead of 6: the passes of bits 31..24 and 23..16, then a third read that keeps, for each
// run of 32 columns (column 32 r + lane: a warp's ballot at a step), the mask of the keys above the 16-bit prefix and
// compacts the keys at it (candidates) into shared memory with the histogram of their bits 15..8; the pass of bits 7..0
// and the masks of the candidates above / at the k-th key then use the candidates only. The gather writes the same ids at
// the same places as the step kernels from the masks: positions by one scan over the runs (above the k-th key's in the
// high 16 bits, equal to it in the low 16). More candidates than TOP_K_ONE_CAND (ties): passes 3 and 4 and the masks
// read the row. The keys are not kept in registers: 32 of them a thread took the kernel from 48 to 112 registers, and
// its occupancy sets the grid's bound.
#define TOP_K_ONE_RUNS  512    // runs of 32 columns: 16384 columns
#define TOP_K_ONE_LOADS 16     // loads in flight a thread
#define TOP_K_ONE_CAND  1024   // candidates in shared memory

// the bin of the rank-th largest key from a block's histogram (top_k_radix_select's suffix sum: within the warp by
// shuffles, then the warps above): sel = {bin, keys above it, keys in it}
template<int BLOCK_SIZE>
static __device__ __forceinline__ void top_k_one_select(const int * hist, int * warp_tot, int * sel, const int rank) {
    constexpr int n_warps = BLOCK_SIZE / WARP_SIZE;
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int c = hist[tid];
    int suffix = c;
#pragma unroll
    for (int off = 1; off < WARP_SIZE; off <<= 1) {
        const int t = __shfl_down_sync(0xffffffffu, suffix, off);
        suffix += lane + off < WARP_SIZE ? t : 0;
    }
    if (lane == 0) {
        warp_tot[warp] = suffix;
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < n_warps; ++w) {
        suffix += w > warp ? warp_tot[w] : 0;
    }
    const int above = suffix - c;
    if ((suffix >= rank || tid == 0) && above < rank) {
        sel[0] = tid;
        sel[1] = above;
        sel[2] = c;
    }
    __syncthreads();
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __device__ __forceinline__ void top_k_radix_one(const float * row_src, int * row_dst, const int live, const int k) {
    constexpr int NBINS = 1 << RADIX_BITS;
    static_assert(NBINS == BLOCK_SIZE && RADIX_BITS == 8, "one bin per thread, 4 passes");
    constexpr int warp_size = WARP_SIZE;
    constexpr int n_warps = BLOCK_SIZE / warp_size;
    static_assert(BLOCK_SIZE == 8 * warp_size, "a step of a warp is a run of 32 columns");
    constexpr int PER = TOP_K_ONE_RUNS / BLOCK_SIZE;
    static_assert(TOP_K_ONE_RUNS % BLOCK_SIZE == 0 && TOP_K_ONE_RUNS * 32 < 65536, "the scan's entries, 16-bit counts");
    constexpr int L = TOP_K_ONE_LOADS;
    __shared__ int hist[NBINS];
    __shared__ int warp_tot[n_warps];
    __shared__ uint32_t gm[TOP_K_ONE_RUNS];   // a run's columns above the k-th key
    __shared__ uint32_t em[TOP_K_ONE_RUNS];   // at it
    __shared__ int offs[TOP_K_ONE_RUNS];
    __shared__ uint32_t c_key[TOP_K_ONE_CAND];
    __shared__ int c_col[TOP_K_ONE_CAND];
    __shared__ int sel[3];
    __shared__ int s_n;
    const int tid = threadIdx.x, lane = tid % warp_size, warp = tid / warp_size;
    const uint32_t below = (1u << lane) - 1;
    const int n_j = (live + BLOCK_SIZE - 1) / BLOCK_SIZE;   // steps of the block: n_j * n_warps runs

    uint32_t prefix = 0, mask = 0;
    int rank = k;
    // a pass over the row: the histogram of the keys' bits [shift, shift + 8) under the prefix
    const auto row_hist = [&](const int shift) {
        hist[tid] = 0;
        __syncthreads();
        for (int base = tid; base < live; base += L * BLOCK_SIZE) {
            uint32_t kk[L];
#pragma unroll
            for (int u = 0; u < L; ++u) {
                kk[u] = base + u * BLOCK_SIZE < live ? top_k_float_to_ordered(__ldg(row_src + base + u * BLOCK_SIZE)) : 0;
            }
#pragma unroll
            for (int u = 0; u < L; ++u) {
                if (base + u * BLOCK_SIZE < live && (kk[u] & mask) == prefix) {
                    atomicAdd(&hist[(kk[u] >> shift) & (NBINS - 1)], 1);
                }
            }
        }
        __syncthreads();
    };
    const auto take = [&](const int shift) {
        top_k_one_select<BLOCK_SIZE>(hist, warp_tot, sel, rank);
        rank -= sel[1];
        prefix |= (uint32_t) sel[0] << shift;
        mask |= (uint32_t) (NBINS - 1) << shift;
    };
    row_hist(24);
    take(24);
    row_hist(16);
    take(16);

    if (sel[2] <= TOP_K_ONE_CAND) {   // the same for the whole block
        // the third read: masks above the 16-bit prefix, the candidates at it and their bits 15..8
        hist[tid] = 0;
        if (tid == 0) {
            s_n = 0;
        }
        __syncthreads();
        for (int j0 = 0; j0 < n_j; j0 += L) {
            uint32_t kk[L];
#pragma unroll
            for (int u = 0; u < L; ++u) {
                const int col = (j0 + u) * BLOCK_SIZE + tid;
                kk[u] = col < live ? top_k_float_to_ordered(__ldg(row_src + col)) : 0;
            }
#pragma unroll
            for (int u = 0; u < L; ++u) {
                const int col = (j0 + u) * BLOCK_SIZE + tid;
                const uint32_t bg = __ballot_sync(0xffffffffu, col < live && (kk[u] & mask) > prefix);
                const uint32_t bc = __ballot_sync(0xffffffffu, col < live && (kk[u] & mask) == prefix);
                if (lane == 0 && j0 + u < n_j) {
                    gm[(j0 + u) * n_warps + warp] = bg;
                    em[(j0 + u) * n_warps + warp] = 0;
                }
                if (bc) {
                    int pos = 0;
                    if (lane == 0) {
                        pos = atomicAdd(&s_n, __popc(bc));
                    }
                    pos = __shfl_sync(0xffffffffu, pos, 0) + __popc(bc & below);
                    if ((bc >> lane) & 1) {
                        c_key[pos] = kk[u];
                        c_col[pos] = col;
                        atomicAdd(&hist[(kk[u] >> 8) & (NBINS - 1)], 1);
                    }
                }
            }
        }
        __syncthreads();
        take(8);
        const int n_c = s_n;
        hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n_c; i += BLOCK_SIZE) {
            if ((c_key[i] & mask) == prefix) {
                atomicAdd(&hist[c_key[i] & (NBINS - 1)], 1);
            }
        }
        __syncthreads();
        take(0);
        for (int i = tid; i < n_c; i += BLOCK_SIZE) {
            const uint32_t key = c_key[i];
            const int col = c_col[i];
            if (key > prefix) {
                atomicOr(&gm[col / 32], 1u << (col % 32));
            } else if (key == prefix) {
                atomicOr(&em[col / 32], 1u << (col % 32));
            }
        }
    } else {
        row_hist(8);
        take(8);
        row_hist(0);
        take(0);
        for (int j0 = 0; j0 < n_j; j0 += L) {
            uint32_t kk[L];
#pragma unroll
            for (int u = 0; u < L; ++u) {
                const int col = (j0 + u) * BLOCK_SIZE + tid;
                kk[u] = col < live ? top_k_float_to_ordered(__ldg(row_src + col)) : 0;
            }
#pragma unroll
            for (int u = 0; u < L; ++u) {
                const int col = (j0 + u) * BLOCK_SIZE + tid;
                const uint32_t bg = __ballot_sync(0xffffffffu, col < live && kk[u] > prefix);
                const uint32_t be = __ballot_sync(0xffffffffu, col < live && kk[u] == prefix);
                if (lane == 0 && j0 + u < n_j) {
                    gm[(j0 + u) * n_warps + warp] = bg;
                    em[(j0 + u) * n_warps + warp] = be;
                }
            }
        }
    }
    __syncthreads();

    // the runs' exclusive prefix sums in column order (the runs past the live ones count 0)
    const int n_runs = n_j * n_warps;
    int r[PER];
    int sum = 0;
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int i = tid * PER + p;
        r[p] = i < n_runs ? (__popc(gm[i]) << 16) | __popc(em[i]) : 0;
        sum += r[p];
    }
    int incl = sum;
#pragma unroll
    for (int off = 1; off < warp_size; off <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, off);
        incl += lane >= off ? t : 0;
    }
    if (lane == warp_size - 1) {
        warp_tot[warp] = incl;
    }
    __syncthreads();
    int ex = incl - sum;
#pragma unroll
    for (int w = 0; w < n_warps; ++w) {
        ex += w < warp ? warp_tot[w] : 0;
    }
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        offs[tid * PER + p] = ex;
        ex += r[p];
    }
    __syncthreads();

    // the ids from the masks: a warp a run, a lane a column
    for (int run = warp; run < n_runs; run += n_warps) {
        const int col = run * 32 + lane;
        const uint32_t g = gm[run], e = em[run];
        const int off = offs[run];
        if ((g >> lane) & 1) {
            row_dst[(off >> 16) + __popc(g & below)] = col;
        }
        if ((e >> lane) & 1) {
            const int pos = (off & 0xffff) + __popc(e & below);
            if (pos < rank) {
                row_dst[k - rank + pos] = col;
            }
        }
    }
}
#endif // !defined(GGML_USE_HIP)

// __restrict__ on HIP only: GGML_CUDA_RESTRICT differs between nvcc's host and device passes under PDL, which a template
// kernel's stub does not take (its declaration no longer matches); no __restrict__ under PDL anyway
#if defined(GGML_USE_HIP)
#define TOPK_FUSED_RESTRICT __restrict__
#else
#define TOPK_FUSED_RESTRICT
#endif // defined(GGML_USE_HIP)

// with tail, the QSA selection of the rows after one more barrier (top_k_qsa_tail)
template<int BLOCK_SIZE, int RADIX_BITS, bool tail>
__launch_bounds__(BLOCK_SIZE, 1)
static __global__ void top_k_radix_fused(
        const float * TOPK_FUSED_RESTRICT src,
        int * TOPK_FUSED_RESTRICT dst,
        int * TOPK_FUSED_RESTRICT histograms,
        size_t hist_stride,
        int ncols,
        int k,
        int chunk,
        int blocks_per_row,
        const int * TOPK_FUSED_RESTRICT n_live,
        const top_k_qsa_tail qt) {
    constexpr int NBINS = 1 << RADIX_BITS;
    static_assert(NBINS == BLOCK_SIZE, "one bin per thread");
    ggml_cuda_pdl_sync();   // no-op without PDL (no __restrict__ with PDL)
    ggml_cuda_pdl_lc();
    unsigned gen = ggml_cuda_grid_barrier_start(&g_top_k_bar[64]);

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int ncols_live = top_k_ncols_live(ncols, k, n_live);
    // top_k_qsa_tail::all_live (ggml_cuda_top_k_live): with no more live columns than k, the top-k is every column below
    // k (the live ones first, then columns scoring -inf): written as such, no pass
    const bool all_live = qt.all_live && n_live && *n_live <= k;
#if defined(GGML_CUDA_TOPK_TRACE) && !defined(GGML_USE_HIP)   // conformity runs: the path each launch takes
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        printf("TOPK_PATH %s live=%d ncols=%d nrows=%d k=%d\n", all_live ? "all_live" : !tail && ncols_live <= qt.one_max ? "one" : "multi",
               ncols_live, ncols, (int) gridDim.x / blocks_per_row, k);
    }
#endif
#if !defined(GGML_USE_HIP)
    if constexpr (!tail) {
        // every block takes the same branch (one live count for the grid) and none meets a grid barrier: the barrier's
        // count and generation stay as they were for the next launch
        if (!all_live && ncols_live <= qt.one_max) {
            if (row_block == 0) {
                top_k_radix_one<BLOCK_SIZE, RADIX_BITS>(row_src, dst + (size_t) row * k, ncols_live, k);
            }
            return;
        }
    }
#endif // !defined(GGML_USE_HIP)
    __shared__ int histogram[NBINS];
    __shared__ int s_bin, s_above;

    uint32_t prefix = 0, prefix_mask = 0;
    int rank = k;
    if (all_live) {
        int * row_dst = dst + (size_t) row * k;
        for (int c = row_block * BLOCK_SIZE + tid; c < k; c += blocks_per_row * BLOCK_SIZE) {
            row_dst[c] = c;
        }
    }
    for (int pass = 0, shift = 32 - RADIX_BITS; !all_live && shift >= 0; pass++, shift -= RADIX_BITS) {
        int * hist = histograms + (pass & 1) * hist_stride;
        // top_k_radix_histogram
        histogram[tid] = 0;
        __syncthreads();
        for (int col = row_block * BLOCK_SIZE + tid; col < ncols_live; col += blocks_per_row * BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();
        hist[((size_t) row * blocks_per_row + row_block) * NBINS + tid] = histogram[tid];
        top_k_grid_barrier(qt, gen);

        // top_k_radix_select
        int count = 0;
#pragma unroll 8
        for (int b = 0; b < blocks_per_row; ++b) {
            count += hist[((size_t) row * blocks_per_row + b) * NBINS + tid];
        }
        histogram[tid] = count;
        __syncthreads();
        for (int off = 1; off < NBINS; off <<= 1) {
            const int add = tid + off < NBINS ? histogram[tid + off] : 0;
            __syncthreads();
            histogram[tid] += add;
            __syncthreads();
        }
        const int suffix = histogram[tid];
        const int above = tid + 1 < NBINS ? histogram[tid + 1] : 0;
        if ((suffix >= rank || tid == 0) && above < rank) {
            s_bin = tid;
            s_above = above;
        }
        __syncthreads();
        rank -= s_above;
        prefix |= (uint32_t) s_bin << shift;
        prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        __syncthreads();
    }

    // top_k_radix_count
    int2 * counts = (int2 *) histograms;
    const int begin = row_block * chunk;
    const int end = all_live ? begin : min(begin + chunk, ncols_live);
    if (!all_live) {
        int g = 0;
        int e = 0;
        for (int col = begin + tid; col < end; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            g += key > prefix;
            e += key == prefix;
        }
        constexpr int warp_size = ggml_cuda_get_physical_warp_size();
        constexpr int n_warps = BLOCK_SIZE / warp_size;
        __shared__ int warp_g[n_warps];
        __shared__ int warp_e[n_warps];
        g = warp_reduce_sum<warp_size>(g);
        e = warp_reduce_sum<warp_size>(e);
        if (tid % warp_size == 0) {
            warp_g[tid / warp_size] = g;
            warp_e[tid / warp_size] = e;
        }
        __syncthreads();
        if (tid == 0) {
            int greater = 0;
            int equal = 0;
            for (int w = 0; w < n_warps; ++w) {
                greater += warp_g[w];
                equal += warp_e[w];
            }
            counts[(size_t) row * blocks_per_row + row_block] = make_int2(greater, equal);
        }
    }
    if (!all_live) {
        top_k_grid_barrier(qt, gen);
    }

    // top_k_radix_gather
    int * row_dst = dst + (size_t) row * k;
    int g_off = 0;
    int e_off = 0;
#pragma unroll 8
    for (int b = 0; b < row_block; ++b) {
        const int2 c = counts[(size_t) row * blocks_per_row + b];
        g_off += c.x;
        e_off += c.y;
    }
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps = BLOCK_SIZE / warp_size;
    __shared__ int warp_g[n_warps];
    __shared__ int warp_e[n_warps];
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const uint64_t below = (1ull << lane) - 1;
    for (int base = begin; base < end; base += BLOCK_SIZE) {
        const int col = base + tid;
        const uint32_t key = col < end ? top_k_float_to_ordered(row_src[col]) : 0;
        const bool is_g = col < end && key > prefix;
        const bool is_e = col < end && key == prefix;
        const uint64_t mg = top_k_ballot(is_g);
        const uint64_t me = top_k_ballot(is_e);
        if (lane == 0) {
            warp_g[warp] = __popcll(mg);
            warp_e[warp] = __popcll(me);
        }
        __syncthreads();
        int pg = 0, pe = 0, tg = 0, te = 0;
        for (int w = 0; w < n_warps; ++w) {
            if (w < warp) {
                pg += warp_g[w];
                pe += warp_e[w];
            }
            tg += warp_g[w];
            te += warp_e[w];
        }
        if (is_g) {
            row_dst[g_off + pg + __popcll(mg & below)] = col;
        }
        if (is_e) {
            const int pos = e_off + pe + __popcll(me & below);
            if (pos < rank) {
                row_dst[k - rank + pos] = col;
            }
        }
        g_off += tg;
        e_off += te;
        __syncthreads();
    }

    if constexpr (tail) {
        // everything read, a barrier, then everything written: ggml-alloc may place the selection's results over the
        // top-k or the scores (their last reader in the graph is the scores' GET_ROWS)
        top_k_grid_barrier(qt, gen);
        const int nrows = gridDim.x / blocks_per_row;
        const int64_t n_pooled = (int64_t) k * qt.kpool;
        const int64_t n_sel = n_pooled + qt.n_tail;
        const int64_t stride = (int64_t) gridDim.x * BLOCK_SIZE;
        const int64_t i0 = (int64_t) blockIdx.x * BLOCK_SIZE + tid;
        int32_t c_r[TOP_K_QSA_TAIL_PER_THREAD];
        float   s_r[TOP_K_QSA_TAIL_PER_THREAD];
        bool    v_r[TOP_K_QSA_TAIL_PER_THREAD];
#pragma unroll
        for (int u = 0; u < TOP_K_QSA_TAIL_PER_THREAD; u++) {
            const int64_t i = i0 + u*stride;
            if (i < nrows * n_sel) {
                const int64_t t = i / n_sel, j = i % n_sel;
                if (j < n_pooled) {
                    const int32_t pool = dst[t*k + j / qt.kpool];
                    c_r[u] = qt.pool_idxs[pool*qt.s_pool + j % qt.kpool];
                    s_r[u] = src[t*ncols + pool];
                } else {
                    c_r[u] = qt.tail[t*qt.s_tail + (j - n_pooled)];
                    s_r[u] = 0.0f;
                }
                const bool cell = c_r[u] >= 0 && c_r[u] < qt.n_kv;
                if (qt.mask) {   // k_qsa_select_body<GGML_QSA_SELECT_MASK, true>
                    const int32_t pc = cell ? qt.cell_pos[c_r[u]] : -1;
                    v_r[u] = cell && s_r[u] != -INFINITY && pc >= 0 && pc <= qt.tok_pos[t];
                }
            }
        }
        top_k_grid_barrier(qt, gen);
#pragma unroll
        for (int u = 0; u < TOP_K_QSA_TAIL_PER_THREAD; u++) {
            const int64_t i = i0 + u*stride;
            if (i < nrows * n_sel) {
                const int64_t t = i / n_sel, j = i % n_sel;
                const int32_t c = c_r[u];
                if (j < n_pooled && j % qt.kpool == 0) {
                    qt.top_score[t*k + j / qt.kpool] = s_r[u];
                }
                qt.sel[t*qt.s_sel + j]   = c;
                qt.rows[t*qt.s_rows + j] = c >= 0 && c < qt.n_kv ? c : 0;
                if (qt.mask) {
                    qt.mask[t*qt.s_mask + j] = v_r[u] ? __float2half(0.0f) : __float2half(-INFINITY);
                }
            }
        }
    }
}

static constexpr int top_k_radix_bins = 1 << 8;

static int top_k_radix_blocks_per_row(int ncols) {
    return std::min((ncols + 1023) / 1024, 64);
}

// sized for the next power of two of blocks_per_row: it grows with ncols (with the context, for an indexer's
// scores), and the legacy pool keeps every buffer it outgrows; this way they add up to at most the last one
static size_t top_k_radix_hist_count(int ncols, int nrows) {
    int hist_blocks = 1;
    while (hist_blocks < top_k_radix_blocks_per_row(ncols)) {
        hist_blocks *= 2;
    }
    return (size_t) nrows * hist_blocks * top_k_radix_bins;
}

static size_t top_k_radix_states_bytes(int nrows) {
    return GGML_PAD(nrows * sizeof(top_k_radix_state), 256);
}

// ggml_cuda_top_k_live: the fused kernel's short-circuit with no more live columns than k (top_k_qsa_tail::all_live)
static bool g_top_k_all_live = false;

// the rows the fused kernel may take (its second histogram buffer is part of the scratch for them only)
static constexpr int top_k_radix_fused_max_rows = 16;

static size_t top_k_radix_scratch_bytes(int ncols, int nrows) {
    const size_t hist = top_k_radix_hist_count(ncols, nrows) * sizeof(int);
    return top_k_radix_states_bytes(nrows) + (nrows <= top_k_radix_fused_max_rows ? 2 : 1) * hist;
}

// the fused kernel if it applies (few rows, all its blocks resident at once: else its barriers would wait for ever);
// false if not launched
template<int BLOCK_SIZE, int RADIX_BITS>
static bool top_k_radix_fused_cuda(int * histograms, size_t hist_count, const float * src, int * dst, int ncols, int nrows,
        int k, cudaStream_t stream, const int * n_live, const top_k_qsa_tail * qt) {
#if !defined(GGML_USE_HIP)
    // the fused kernel in place of the decode step's selection (11 launches of 1 - 3 us on an RTX 5060 Ti), its blocks
    // bounded by the occupancy below; GGML_CUDA_TOPK_FUSED=0 keeps the step kernels
    static const bool fused_on = [] { const char * e = getenv("GGML_CUDA_TOPK_FUSED"); return !e || atoi(e) != 0; }();
    if (!fused_on) {
        return false;
    }
#endif // !defined(GGML_USE_HIP)
    if (nrows > top_k_radix_fused_max_rows) {
        return false;
    }
    static int cap = 0;
    if (cap == 0) {
        int per_cu = 0, per_cu_t = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, top_k_radix_fused<BLOCK_SIZE, RADIX_BITS, false>, BLOCK_SIZE, 0));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu_t, top_k_radix_fused<BLOCK_SIZE, RADIX_BITS, true>, BLOCK_SIZE, 0));
        // every block resident at once: half the occupancy, and under the waves the device dispatches whatever other
        // queues hold (grid-barrier.cuh)
        cap = std::max(1, std::min(std::min(per_cu, per_cu_t) / 2 * ggml_cuda_info().devices[ggml_cuda_get_device()].nsm,
                                   ggml_cuda_grid_barrier_max_blocks(BLOCK_SIZE)));
    }
    // at most 32 blocks per row (2048 columns each at 256k): the gather keeps the columns' order, the same result
    int blocks_per_row = std::min(top_k_radix_blocks_per_row(ncols), 32);
    // more rows than the resident blocks hold at that width (an indexer's 4 - 6 verified tokens at 64k cells and more:
    // 4 x 32 > 126 here): fewer blocks per row, each over a longer chunk, instead of the 11 launches of the step kernels.
    // GGML_CUDA_TOPK_FUSED_SHRINK=0: the step kernels then (as before 15 Dec.)
    static const bool shrink = !getenv("GGML_CUDA_TOPK_FUSED_SHRINK") || atoi(getenv("GGML_CUDA_TOPK_FUSED_SHRINK")) != 0;
    if (blocks_per_row * nrows > cap && shrink) {
        blocks_per_row = cap / nrows;
    }
    if (blocks_per_row < 1 || blocks_per_row * nrows > cap) {
        return false;
    }
    const int chunk = (ncols + blocks_per_row - 1) / blocks_per_row;
    if (qt && (int64_t) nrows * ((int64_t) k * qt->kpool + qt->n_tail) >
              (int64_t) TOP_K_QSA_TAIL_PER_THREAD * blocks_per_row * nrows * BLOCK_SIZE) {
        return false;   // more slots than the threads hold
    }
    if (qt) {
        top_k_radix_fused<BLOCK_SIZE, RADIX_BITS, true><<<blocks_per_row * nrows, BLOCK_SIZE, 0, stream>>>(
            src, dst, histograms, hist_count, ncols, k, chunk, blocks_per_row, n_live, *qt);
    } else {
        top_k_qsa_tail none{};
        none.all_live = g_top_k_all_live;
#if !defined(GGML_USE_HIP)
        // GGML_CUDA_TOPK_ONE=N: a row by one block up to N live columns (at most TOP_K_ONE_RUNS * 32), 0: never
        static const int one_max = [] {
            const char * e = getenv("GGML_CUDA_TOPK_ONE");
            return std::min(e ? atoi(e) : TOP_K_ONE_RUNS * 32, TOP_K_ONE_RUNS * 32);
        }();
        none.one_max = one_max;
        static const bool light_bar = [] { const char * e = getenv("GGML_CUDA_TOPK_BAR"); return e && atoi(e) != 0; }();
        none.light_bar = light_bar;
#endif // !defined(GGML_USE_HIP)
        top_k_radix_fused<BLOCK_SIZE, RADIX_BITS, false><<<blocks_per_row * nrows, BLOCK_SIZE, 0, stream>>>(
            src, dst, histograms, hist_count, ncols, k, chunk, blocks_per_row, n_live, none);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// A row by one block (for 64 rows or more; GGML_CUDA_TOPK_ROW=N sets the bound, 0 keeps the kernels below), with the
// rule of the step kernels (every key above the k-th value's, then the lowest columns of those equal to it at the end):
// the same set of columns, in another order among the keys above (see below). The step kernels read every row from
// memory once per pass (9 launches over the whole [ncols, nrows] scores: 268 MiB per slice of the QSA indexer at 131k
// cells); a block reads its row a few times while it stays in the L2 (the rows of the resident blocks: ~128 KiB each
// at 131k cells).
//
// Three radix passes of 11, 11 and 10 bits. After the first, when the bin of the k-th key holds at most
// TOP_K_ROW_CAND keys, one selection over the row writes the columns of the higher bins to dst and compacts that bin's
// (key, column) into shared memory, in column order; the two other passes and the gather then run on them: 3 reads of
// the row (one of them from memory) instead of 5. More keys than that (many equal scores: masked columns): the passes
// and the gather read the row, 5 reads. The output: the columns of the bins above the k-th key's in column order,
// then (compacted) those of its bin above it in column order, then the equal ones.
// RX 7900 XT, alone, k = 512, normal scores, against 4 passes of 8 bits and a gather with a barrier per 1024 columns:
// [32768, 2048] 2.25 -> 0.97 ms, [65536, 2048] 4.6 -> 1.8 ms, [32768, 9536] 10.6 -> 4.5 ms (the gather's barriers
// were 0.5 ms of the 2.25, the 4 reads from the L2 0.55 ms, the histograms' atomics 0.05 - 0.2 ms).
#define TOP_K_ROW_THREADS 1024
#define TOP_K_ROW_SUBHIST 2      // sub-histograms (warps modulo 2); 1, 8 or 32 measured the same
#define TOP_K_ROW_CAND    2048   // candidates kept in shared memory (40 KiB with the histograms: under CUDA's 48 KiB)

// An ordered selection without a barrier per 1024 inputs: each warp takes a contiguous segment of the n inputs; a first
// pass counts each warp's selected of two kinds (a, b), one barrier and a prefix sum over the warps give each warp its
// offsets, a second pass writes: positions in input order (the warps in order, each one's inputs in order)
// masks (2 words per warp_size inputs, or null): the first pass leaves each warp's two selections there and the second
// reads an input's key only when it is selected, instead of every key again
template<class Key, class IsA, class IsB, class WriteA, class WriteB>
static __device__ __forceinline__ void top_k_seg_select(const int n, int * warp_a, int * warp_b, int & total_a, int & total_b,
        Key key_of, IsA is_a, IsB is_b, WriteA write_a, WriteB write_b, uint32_t * masks = nullptr) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps = TOP_K_ROW_THREADS / warp_size;
    const int lane = threadIdx.x % warp_size, warp = threadIdx.x / warp_size;
    const uint64_t below = (1ull << lane) - 1;
    // wave64: el ballot tiene 64 bits → 2 palabras por voto (wave32: 1); el layout de masks
    // pasa de 2 palabras por warp a 2*words (mismos bits por input en ambos casos)
    constexpr int words = warp_size / 32;
    const int seg = (((n + n_warps - 1) / n_warps) + warp_size - 1) / warp_size * warp_size;
    const int lo = min(n, warp * seg), hi = min(n, lo + seg);
    int ca = 0, cb = 0;
    for (int base = lo; base < hi; base += warp_size) {
        const int i = base + lane;
        const uint32_t key = i < hi ? key_of(i) : 0;
        const uint64_t ma = top_k_ballot(i < hi && is_a(key)), mb = top_k_ballot(i < hi && is_b(key));
        ca += __popcll(ma);
        cb += __popcll(mb);
        if (masks && lane == 0) {
            uint32_t * m = masks + 2*words*(base / warp_size);
            m[0] = (uint32_t) ma; m[1] = (uint32_t) mb;
            if (words == 2) { m[2] = (uint32_t) (ma >> 32); m[3] = (uint32_t) (mb >> 32); }
        }
    }
    if (lane == 0) {
        warp_a[warp] = ca;
        warp_b[warp] = cb;
    }
    __syncthreads();
    int pa = 0, pb = 0, ta = 0, tb = 0;
    for (int w = 0; w < n_warps; ++w) {
        if (w < warp) {
            pa += warp_a[w];
            pb += warp_b[w];
        }
        ta += warp_a[w];
        tb += warp_b[w];
    }
    for (int base = lo; masks && base < hi; base += warp_size) {
        const int i = base + lane;
        const uint32_t * m = masks + 2*words*(base / warp_size);
        const uint64_t ma = words == 2 ? ((uint64_t) m[2] << 32) | m[0] : m[0];
        const uint64_t mb = words == 2 ? ((uint64_t) m[3] << 32) | m[1] : m[1];
        if ((ma >> lane) & 1) {
            write_a(pa + (int) __popcll(ma & below), i, key_of(i));
        }
        if ((mb >> lane) & 1) {
            write_b(pb + (int) __popcll(mb & below), i, key_of(i));
        }
        pa += __popcll(ma);
        pb += __popcll(mb);
    }
    for (int base = lo; !masks && base < hi; base += warp_size) {
        const int i = base + lane;
        const uint32_t key = i < hi ? key_of(i) : 0;
        const bool a = i < hi && is_a(key), b = i < hi && is_b(key);
        const uint64_t ma = top_k_ballot(a), mb = top_k_ballot(b);
        if (a) {
            write_a(pa + (int) __popcll(ma & below), i, key);
        }
        if (b) {
            write_b(pb + (int) __popcll(mb & below), i, key);
        }
        pa += __popcll(ma);
        pb += __popcll(mb);
    }
    __syncthreads();
    total_a = ta;
    total_b = tb;
}

__launch_bounds__(TOP_K_ROW_THREADS, 1)
static __global__ void top_k_radix_row(
        const float * __restrict__ src, int * __restrict__ dst, int ncols, int k, const int * __restrict__ n_live, const bool use_masks) {
    constexpr int NB = 2048, SUB = TOP_K_ROW_SUBHIST, T = TOP_K_ROW_THREADS, CAP = TOP_K_ROW_CAND;
    static_assert(NB == 2 * T, "two bins a thread");
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps = T / warp_size;
    __shared__ int hist[SUB][NB];
    __shared__ int scan[NB];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_rank, s_ncand;
    __shared__ int warp_g[n_warps];
    __shared__ int warp_e[n_warps];
    __shared__ uint32_t c_key[CAP];
    __shared__ int c_col[CAP];

    const int tid = threadIdx.x;
    const int warp = tid / warp_size;
    const float * row_src = src + (size_t) blockIdx.x * ncols;
    int * row_dst = dst + (size_t) blockIdx.x * k;
    const int live = top_k_ncols_live(ncols, k, n_live);

    if (tid == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_rank = k;
    }
    bool compact = false;   // the candidates are in shared memory
    int n_c = 0;            // their count
    int g_total = 0;        // the columns of the higher bins, already in dst
    for (int p = 0; p < 3; p++) {
        const int shift = p == 0 ? 21 : p == 1 ? 10 : 0;
        const uint32_t nbm = p == 2 ? 1023u : 2047u;
        for (int i = tid; i < SUB * NB; i += T) {
            (&hist[0][0])[i] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
        int * h = hist[warp % SUB];
        if (!compact) {
            for (int col = tid; col < live; col += T) {
                const uint32_t key = top_k_float_to_ordered(row_src[col]);
                if ((key & mask) == prefix) {
                    atomicAdd(&h[(key >> shift) & nbm], 1);
                }
            }
        } else {
            for (int i = tid; i < n_c; i += T) {
                const uint32_t key = c_key[i];
                if ((key & mask) == prefix) {
                    atomicAdd(&h[(key >> shift) & nbm], 1);
                }
            }
        }
        __syncthreads();
        // the bin of the rank-th largest key by a suffix sum over the bins (two a thread), as top_k_radix_select
        const int rank = s_rank;
#pragma unroll
        for (int q = 0; q < 2; q++) {
            int c = 0;
#pragma unroll
            for (int j = 0; j < SUB; ++j) {
                c += hist[j][tid + q*T];
            }
            scan[tid + q*T] = c;
        }
        __syncthreads();
        for (int off = 1; off < NB; off <<= 1) {
            const int a0 = tid + off < NB ? scan[tid + off] : 0;
            const int a1 = tid + T + off < NB ? scan[tid + T + off] : 0;
            __syncthreads();
            scan[tid] += a0;
            scan[tid + T] += a1;
            __syncthreads();
        }
#pragma unroll
        for (int q = 0; q < 2; q++) {
            const int b = tid + q*T;
            const int suffix = scan[b];
            const int above = b + 1 < NB ? scan[b + 1] : 0;
            if ((suffix >= rank || b == 0) && above < rank) {
                s_rank = rank - above;
                s_prefix = prefix | ((uint32_t) b << shift);
                s_mask = mask | (nbm << shift);
                s_ncand = suffix - above;
            }
        }
        __syncthreads();
        if (p == 0 && s_ncand <= CAP) {
            const uint32_t prefix1 = s_prefix, mask1 = s_mask;
            top_k_seg_select(live, warp_g, warp_e, g_total, n_c,
                [&](int i) { return top_k_float_to_ordered(row_src[i]); },
                [&](uint32_t key) { return (key & mask1) > prefix1; },
                [&](uint32_t key) { return (key & mask1) == prefix1; },
                [&](int pos, int i, uint32_t) { row_dst[pos] = i; },
                [&](int pos, int i, uint32_t key) { c_key[pos] = key; c_col[pos] = i; },
                // the histograms are free until the next pass clears them: the selection's masks go there
                use_masks && 2*(warp_size/32)*((live + warp_size - 1) / warp_size) <= SUB*NB ? (uint32_t *) &hist[0][0] : nullptr);
            compact = true;
        }
    }

    // the gather: the keys above the k-th, in input order, then the first of those equal to it
    const uint32_t prefix = s_prefix;
    const int rank = s_rank;
    int tg, te;
    top_k_seg_select(compact ? n_c : live, warp_g, warp_e, tg, te,
        [&](int i) { return compact ? c_key[i] : top_k_float_to_ordered(row_src[i]); },
        [&](uint32_t key) { return key > prefix; },
        [&](uint32_t key) { return key == prefix; },
        [&](int pos, int i, uint32_t) { row_dst[g_total + pos] = compact ? c_col[i] : i; },
        [&](int pos, int i, uint32_t) {
            if (pos < rank) {
                row_dst[k - rank + pos] = compact ? c_col[i] : i;
            }
        });
}

static int top_k_row_min_rows() {
    static const int n = [] { const char * e = getenv("GGML_CUDA_TOPK_ROW"); return e ? atoi(e) : 64; }();
    return n;
}

#if defined(GGML_USE_HIP)
#include "top-k-reg.cuh"

// The rows of top_k_radix_row with their keys in registers (top-k-reg.cuh, after Strata's block_topk_reg_kernel), on RDNA
// and up to 65,536 columns; the same selection, another order in dst (GGML_CUDA_TOPK_REG=0: top_k_radix_row). RX 7900 XT,
// standalone bench (the QSA prompt selection, 512 of the blocks): x1.67 at 4.8k columns, x1.80 at 8k, x1.20 at 32k,
// x1.05 at 65k; a prompt of 19k: 52.9 -> 27.7 ms of GPU
static bool top_k_reg_cuda(const float * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream, const int * n_live) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_TOPK_REG"); return !e || atoi(e) != 0; }();
    return on && GGML_CUDA_CC_IS_RDNA(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
        top_k_reg_launch(src, dst, ncols, nrows, k, stream, n_live);
}
#endif // defined(GGML_USE_HIP)

// A few rows, k <= 16 (the DFlash2 selector: top-8 of the 65k-token head for 8 rows): one block of 1024 threads a row,
// each thread its best K in registers, then a warp's best K by K rounds of a warp maximum, then the block's from the
// warps' lists. The same set as the radix selection (key, then the lowest column among equal keys) and its order: the
// keys above the k-th value by column, then the equal ones by column (the radix gather's). Before: top_k_radix_fused,
// 8 blocks for 4 passes and their grid barriers, ~140 us; GGML_CUDA_TOPK_SMALL=0 keeps it. Checked against it in a
// server (top-16 of 248,320 columns, 8 rows, every call of 563 steps): the same columns in the same order; step (ISTA
// IQ3_XXS, DFlash2, HRX, 3 + 3 runs) -0.085 ms english, -0.05 ms code, same texts
template <int K>
__launch_bounds__(1024, 1)
static __global__ void top_k_small(const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int k) {
    constexpr int warp_size = 32;
#if defined(GGML_USE_HIP) && (defined(__GFX9__) || defined(__GFX8__))
    (void) warp_size; (void) src; (void) dst; (void) ncols; (void) k;
    __builtin_trap();   // wave64: el host gate (top_k_small_cuda, warp_size != 32) nunca lanza este kernel
#else
    static_assert(ggml_cuda_get_physical_warp_size() == warp_size, "wave32");
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid % warp_size, warp = tid / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    // an entry: key << 32 | ~col (the larger the better: higher key, then lower column); 0 = none
    uint64_t best[K];
#pragma unroll
    for (int j = 0; j < K; j++) {
        best[j] = 0;
    }
    for (int col = tid; col < ncols; col += 1024) {
        const uint64_t e = (uint64_t) top_k_float_to_ordered(row_src[col]) << 32 | (uint32_t) ~col;
        if (e > best[K - 1]) {
            uint64_t v = e;
#pragma unroll
            for (int j = 0; j < K; j++) {   // insertion, best first
                const uint64_t hi = max(best[j], v), lo = min(best[j], v);
                best[j] = hi;
                v = lo;
            }
        }
    }
    // K rounds of a warp maximum over the lanes' heads: the warp's best K, best first
    __shared__ uint64_t wbest[32][K];
#pragma unroll
    for (int r = 0; r < K; r++) {
        uint64_t m = best[0];
#pragma unroll
        for (int off = warp_size/2; off > 0; off >>= 1) {
            m = max(m, (uint64_t) __shfl_xor_sync(0xFFFFFFFF, m, off, warp_size));
        }
        if (best[0] == m) {   // the winner (columns differ: a single lane, or all at 0)
#pragma unroll
            for (int j = 0; j < K - 1; j++) {
                best[j] = best[j + 1];
            }
            best[K - 1] = 0;
        }
        if (lane == 0) {
            wbest[warp][r] = m;
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < K; j++) {
        best[j] = wbest[lane][j];
    }
    uint64_t mine = 0;   // lane r: the block's r-th best
#pragma unroll
    for (int r = 0; r < K; r++) {
        uint64_t m = best[0];
#pragma unroll
        for (int off = warp_size/2; off > 0; off >>= 1) {
            m = max(m, (uint64_t) __shfl_xor_sync(0xFFFFFFFF, m, off, warp_size));
        }
        if (best[0] == m) {
#pragma unroll
            for (int j = 0; j < K - 1; j++) {
                best[j] = best[j + 1];
            }
            best[K - 1] = 0;
        }
        if (lane == r) {
            mine = m;
        }
    }
    // the radix gather's order among the k kept: keys above the k-th first, then the equal ones, each by column
    const uint32_t kth = (uint32_t) (__shfl_sync(0xFFFFFFFF, mine, k - 1, warp_size) >> 32);
    const uint32_t key = (uint32_t) (mine >> 32), col = ~(uint32_t) mine;
    const uint64_t ord = (uint64_t) (key == kth) << 32 | col;
    int pos = 0;
#pragma unroll
    for (int j = 0; j < K; j++) {
        const uint64_t o = __shfl_sync(0xFFFFFFFF, ord, j, warp_size);
        pos += j < k && o < ord;
    }
    if (lane < k) {
        dst[(size_t) row * k + pos] = (int) col;
    }
#endif
}

#include "top-k-split.cuh"

// whether top-k-split.cuh takes these rows: from the first size at which it is the faster one in a cold bench of 4,096 to
// 248,320 columns, 1 to 16 rows, k 8 and 16. RTX 3090: 12,288 (14 against 14 us for k 8, 22 against 25 for k 16; 202,048: 21
// against 108 and 29 against 225). RX 7900 XT: 49,152 up to 8 rows (24 against 28 us, 30 against 37), with 16 rows only the
// sizes of a vocabulary (202,048: 83 to 108 against 102 to 189). GGML_CUDA_TOPK_SPLIT=N: from N columns on, 0: never
static bool top_k_split_takes(const int ncols, const int nrows) {
    static const int env = [] { const char * e = getenv("GGML_CUDA_TOPK_SPLIT"); return e ? atoi(e) : -1; }();
    if (ncols > top_k_split_max_cols || env == 0) {
        return false;
    }
    if (env > 0) {
        return ncols >= env;
    }
#if defined(GGML_USE_HIP)
    return ncols >= (nrows <= 8 ? 49152 : 200000);
#else
    GGML_UNUSED(nrows);
    return ncols >= 12288;
#endif
}

static bool top_k_small_cuda(ggml_cuda_pool & pool, const float * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream, const int * n_live) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_TOPK_SMALL"); return !e || atoi(e) != 0; }();
    if (!on || n_live || k > 16 || k > ncols || nrows > top_k_radix_fused_max_rows ||
            ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return false;
    }
    if (top_k_split_takes(ncols, nrows)) {
        ggml_cuda_pool_alloc<uint64_t> tmp(pool, top_k_split_entries(nrows, k));
        top_k_split_launch(src, dst, tmp.get(), ncols, nrows, k, stream);
        return true;
    }
    if (k <= 8) {
        top_k_small<8><<<nrows, 1024, 0, stream>>>(src, dst, ncols, k);
    } else {
        top_k_small<16><<<nrows, 1024, 0, stream>>>(src, dst, ncols, k);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool, char * scratch,
        const float * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream, const int * n_live) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    static_assert(NBINS == top_k_radix_bins, "top-k radix bins");
    if (top_k_row_min_rows() > 0 && nrows >= top_k_row_min_rows()) {
        // GGML_CUDA_TOPK_MASKS=0: the selection reads every key twice. Alone, [32768, 4096], k = 512: 2.67 ms either way;
        // in a server reading 131k tokens, 4 alternated pairs: 0.00 to -0.79 s of 48 s with the masks
        static const bool use_masks = !getenv("GGML_CUDA_TOPK_MASKS") || atoi(getenv("GGML_CUDA_TOPK_MASKS")) != 0;
#if defined(GGML_USE_HIP)
        if (top_k_reg_cuda(src, dst, ncols, nrows, k, stream, n_live)) {
            return;
        }
#endif // defined(GGML_USE_HIP)
        top_k_radix_row<<<nrows, TOP_K_ROW_THREADS, 0, stream>>>(src, dst, ncols, k, n_live, use_masks);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (top_k_small_cuda(pool, src, dst, ncols, nrows, k, stream, n_live)) {
        return;
    }

    const int blocks_per_row = top_k_radix_blocks_per_row(ncols);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool);
    const size_t hist_count = top_k_radix_hist_count(ncols, nrows);
    const bool few = nrows <= top_k_radix_fused_max_rows;
    top_k_radix_state * states = scratch ? (top_k_radix_state *) scratch : states_alloc.alloc(nrows);
    int * histograms = scratch ? (int *) (scratch + top_k_radix_states_bytes(nrows)) : histograms_alloc.alloc((few ? 2 : 1) * hist_count);

    if (few && top_k_radix_fused_cuda<BLOCK_SIZE, RADIX_BITS>(histograms, hist_count, src, dst, ncols, nrows, k, stream, n_live, nullptr)) {
        return;
    }

    top_k_radix_init<<<(nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, nrows, k);

    const dim3 row_grid(blocks_per_row * nrows);
    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, states, histograms, ncols, blocks_per_row, shift, k, n_live);
        top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
            <<<nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
    }

    // the histograms are no longer read: they hold the blocks' counts (2 per block <= NBINS per block)
    const int chunk = (ncols + blocks_per_row - 1) / blocks_per_row;
    int2 * counts = (int2 *) histograms;
    top_k_radix_count<BLOCK_SIZE>
        <<<row_grid, BLOCK_SIZE, 0, stream>>>(src, states, counts, ncols, chunk, blocks_per_row, k, n_live);
    top_k_radix_gather<BLOCK_SIZE>
        <<<row_grid, BLOCK_SIZE, 0, stream>>>(
            src, dst, states, counts, ncols, k, chunk, blocks_per_row, n_live);
}

#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();
#if !defined(GGML_USE_MUSA)
    if (ncols > 1024) {
        // the radix top-k, its temporaries in the scheduler's scratch (GGML_SCHED_SCRATCH_SRC) when it gave one, else
        // in the pool. CUDA without CUB's DeviceTopK sorted every row whole instead, its temporary storage from the pool
        // growing with the rows: the QSA indexer's top-k ran out of memory at 180k tokens on an RTX 4090
        const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
        const size_t        need      = ggml_cuda_top_k_scratch_size(dst);
        char * scratch = need > 0 && scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= need ? (char *) scratch_t->data : nullptr;
        // the live count (ggml_set_live_count): only that many columns are read
        const ggml_tensor * lc = dst->src[GGML_LIVE_COUNT_SRC];
        const int * n_live = lc ? (const int *) lc->data + ggml_get_op_params_i32(dst, GGML_LIVE_COUNT_PARAM) : nullptr;
        top_k_radix_cuda(pool, scratch, src0_d, dst_d, ncols, nrows, k, stream, n_live);
        return;
    }
#endif // !defined(GGML_USE_MUSA)
#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Switch to `DeviceSegmentedTopK` for multi-row TopK once implemented
    // https://github.com/NVIDIA/cccl/issues/6391
    // TODO: investigate if there exists a point where parallelized argsort is faster than sequential top-k
    for (int i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    // Fall back to argsort + copy
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_bitonic    = shared_mem <= max_shared_mem && ncols <= 1024;
    const int    chunk_nrows    = argsort_f32_i32_cuda_cub_chunk_nrows(src0->nb[1], nrows);

    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * chunk_nrows);
    int *                     tmp_dst = temp_dst_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        if (use_bitonic) {
            argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        } else {
            argsort_f32_i32_cuda_cub(pool, src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src0_d += ncols * iter_nrows;
        dst_d  += k     * iter_nrows;
    }
#else                             // GGML_CUDA_USE_CUB
    // the scheduler's scratch when it gave one (GGML_SCHED_SCRATCH_SRC), else pool memory
    const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
    const size_t        need      = ggml_cuda_top_k_scratch_size(dst);
    char * scratch = need > 0 && scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= need ? (char *) scratch_t->data : nullptr;
    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool);
    int *                     tmp_dst = scratch ? (int *) scratch : temp_dst_alloc.alloc(ncols * nrows);
    argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
    CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), nrows,
                                 cudaMemcpyDeviceToDevice, stream));
#endif
}

bool ggml_cuda_top_k_qsa_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const top_k_qsa_tail & tail) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * src0 = dst->src[0];
    const int ncols = (int) src0->ne[0];
    const int nrows = (int) ggml_nrows(src0);
    const int k     = (int) dst->ne[0];
    if (src0->type != GGML_TYPE_F32 || !ggml_is_contiguous(src0) || ncols <= 1024 ||
            nrows > top_k_radix_fused_max_rows) {
        return false;
    }
    const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
    const size_t        need      = ggml_cuda_top_k_scratch_size(dst);
    char * scratch = scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= need ? (char *) scratch_t->data : nullptr;
    const ggml_tensor * lc = dst->src[GGML_LIVE_COUNT_SRC];
    const int * n_live = lc ? (const int *) lc->data + ggml_get_op_params_i32(dst, GGML_LIVE_COUNT_PARAM) : nullptr;
    const size_t hist_count = top_k_radix_hist_count(ncols, nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(ctx.pool());
    int * histograms = scratch ? (int *) (scratch + top_k_radix_states_bytes(nrows)) : histograms_alloc.alloc(2 * hist_count);
    return top_k_radix_fused_cuda<256, 8>(histograms, hist_count, (const float *) src0->data, (int *) dst->data, ncols,
                                          nrows, k, ctx.stream(), n_live, &tail);
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(tail);
    return false;
#endif
}

size_t ggml_cuda_top_k_scratch_size(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const int ncols = (int) src0->ne[0];
    const int nrows = (int) ggml_nrows(src0);
#if !defined(GGML_USE_MUSA)
    if (ncols > 1024) {
        // a batch of rows goes to the row kernels (top_k_radix_cuda: top_k_reg_cuda, top_k_radix_row), which keep
        // their state in registers and shared memory: no states, no histograms. The block was reserved and never
        // written (GGML_CUDA_BLOCK_AUDIT, 30 Nov.): 29, 58 then 116 MiB for the three batches of 22 260 tokens of a
        // prompt, growing with the depth of the KV
        if (top_k_row_min_rows() > 0 && nrows >= top_k_row_min_rows()) {
            return 0;
        }
        return top_k_radix_scratch_bytes(ncols, nrows);
    }
#endif // !defined(GGML_USE_MUSA)
#if !defined(GGML_CUDA_USE_CUB)
    // the bitonic sort's full index rows
    return (size_t) ncols * nrows * sizeof(int);
#else
    return 0;
#endif
}

#if !defined(GGML_USE_HIP)
// The top-k of a verification step's few rows in segments (after QEngine's k_idx_local_seg1, MIT, licenses/LICENSE-qengine;
// here the columns are kept, in the order of the fused kernel): each block reads its segment of the row once into shared
// memory, takes the segment's top-k there and leaves the columns that can still be among the row's (at least the largest
// k-th key any segment has found so far); the last block of the row to finish merges them. No grid barrier: the fused
// kernel had 5 and read the row 6 times. The same columns at the same places.
#define TOP_K_SEG_COLS   4096   // columns of a segment, more past TOP_K_SEG_MAX segments
#define TOP_K_SEG_MAX    32
#define TOP_K_SEG_THR    512    // threads of a block
#define TOP_K_SEG_RUNS   512    // runs of 32 entries
static __device__ uint32_t g_top_k_seg_done[top_k_radix_fused_max_rows];   // a row's finished segments; back to 0 by its last block
static __device__ uint32_t g_top_k_seg_thr[top_k_radix_fused_max_rows];    // the largest k-th key of its segments; the same

// the rank-th largest of n keys (4 passes of 8 bits); rank: what is left to take among those equal to it
template <typename F>
static __device__ __forceinline__ uint32_t top_k_seg_kth(const F & key, const int n, int & rank, uint32_t * hist, uint32_t * sel) {
    const int tid = threadIdx.x;
    uint32_t prefix = 0, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) {
            hist[tid] = 0;
        }
        __syncthreads();
        for (int i = tid; i < n; i += TOP_K_SEG_THR) {
            const uint32_t x = key(i);
            if ((x & mask) == prefix) {
                atomicAdd(&hist[(x >> shift) & 255], 1u);
            }
        }
        __syncthreads();
        if (tid < 32) {   // lane l: bins 255 - 8 l down to 248 - 8 l
            uint32_t c = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                c += hist[255 - 8*tid - i];
            }
            uint32_t incl = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
                incl += tid >= o ? v : 0;
            }
            const uint32_t reached = __ballot_sync(0xffffffffu, incl >= (uint32_t) rank);
            if (tid == (reached ? __ffs(reached) - 1 : 31)) {
                uint32_t acc = incl - c;
                int d = 255 - 8*tid;
                for (int i = 0; i < 7 && acc + hist[d] < (uint32_t) rank; i++) {
                    acc += hist[d];
                    d--;
                }
                sel[0] = d;
                sel[1] = acc;
            }
        }
        __syncthreads();
        prefix |= sel[0] << shift;
        mask   |= 255u << shift;
        rank   -= sel[1];
        __syncthreads();
    }
    return prefix;
}

// for each run of 32 entries, how many are above (high 16 bits) and at (low 16) the threshold before it
static __device__ __forceinline__ void top_k_seg_scan(const uint32_t * gm, const uint32_t * em, const int n_runs, uint32_t * offs, uint32_t * warp_tot) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const uint32_t v = tid < n_runs ? (uint32_t) __popc(gm[tid]) << 16 | __popc(em[tid]) : 0;
    uint32_t incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t t = __shfl_up_sync(0xffffffffu, incl, o);
        incl += lane >= o ? t : 0;
    }
    if (lane == 31) {
        warp_tot[warp] = incl;
    }
    __syncthreads();
    uint32_t ex = incl - v;
#pragma unroll
    for (int w = 0; w < TOP_K_SEG_THR/32; w++) {
        ex += w < warp ? warp_tot[w] : 0;
    }
    offs[tid] = ex;
    __syncthreads();
}

static __global__ void __launch_bounds__(TOP_K_SEG_THR) k_top_k_seg(const float * src, int * dst, int * cand, uint32_t * cand_key, int * cnt,
        const int ncols, const int k, const int chunk, const int S, const int cap, const int * n_live) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    extern __shared__ uint32_t keys[];   // cap
    __shared__ uint32_t hist[256], gm[TOP_K_SEG_RUNS], em[TOP_K_SEG_RUNS], offs[TOP_K_SEG_RUNS], warp_tot[TOP_K_SEG_THR/32], sel[2];
    __shared__ int first[TOP_K_SEG_MAX + 1];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, s = blockIdx.x, row = blockIdx.y;
    const uint32_t below = (1u << lane) - 1;
    const float * row_src = src + (size_t) row*ncols;
    int * row_dst = dst + (size_t) row*k;
    if (*n_live <= k) {   // top_k_qsa_tail::all_live
        for (int c = tid; s == 0 && c < k; c += TOP_K_SEG_THR) {
            row_dst[c] = c;
        }
        return;
    }
    const int live = min(*n_live, ncols);
    const bool one = live <= cap;   // a short row: its first block alone, no candidates
    const int used = one ? 1 : (live + chunk - 1)/chunk;
    if (s >= used) {
        return;
    }
    const int lo = s*chunk, n = one ? live : min(live - lo, chunk);
    {
        uint32_t x[8];
        for (int base = tid; base < n; base += 8*TOP_K_SEG_THR) {
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = base + u*TOP_K_SEG_THR;
                x[u] = i < n ? top_k_float_to_ordered(row_src[lo + i]) : 0;
            }
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = base + u*TOP_K_SEG_THR;
                if (i < n) {
                    keys[i] = x[u];
                }
            }
        }
    }
    __syncthreads();
    int rank = n;
    uint32_t kth = 0;
    if (n > k) {
        rank = k;
        kth  = top_k_seg_kth([&](const int i) { return keys[i]; }, n, rank, hist, sel);
        if (tid == 0 && one) {
            sel[0] = kth;
        } else if (tid == 0) {
            const uint32_t t = max(atomicMax(&g_top_k_seg_thr[row], kth), kth);
            sel[0] = t;
        }
    } else if (tid == 0) {
        sel[0] = *(volatile uint32_t *) &g_top_k_seg_thr[row];
    }
    __syncthreads();
    if (sel[0] > kth) {   // another segment's: every key at it or above stays (fewer than k here)
        kth  = sel[0];
        rank = n;
    }
    const auto masks = [&](const int m) {
        for (int base = 0; base < m; base += TOP_K_SEG_THR) {
            const int i = base + tid;
            const uint32_t x = i < m ? keys[i] : 0;
            const uint32_t g = __ballot_sync(0xffffffffu, i < m && x > kth), e = __ballot_sync(0xffffffffu, i < m && x == kth);
            const int run = base/32 + warp;
            if (lane == 0 && run*32 < m) {
                gm[run] = g;
                em[run] = e;
            }
        }
        __syncthreads();
        top_k_seg_scan(gm, em, (m + 31)/32, offs, warp_tot);
    };
    // the row's columns: those above the k-th key in their order, then the first ones at it
    const auto write = [&](const int m, const auto & col) {
        for (int run = warp; run*32 < m; run += TOP_K_SEG_THR/32) {
            const uint32_t g = gm[run], e = em[run], off = offs[run];
            if ((g >> lane) & 1) {
                row_dst[(off >> 16) + __popc(g & below)] = col(run*32 + lane);
            } else if ((e >> lane) & 1) {
                const int eb = (int) (off & 0xffff) + __popc(e & below);
                if (eb < rank) {
                    row_dst[k - rank + eb] = col(run*32 + lane);
                }
            }
        }
    };
    masks(n);
    if (one) {
        write(n, [&](const int i) { return i; });
        return;
    }
    const size_t at = ((size_t) row*S + s)*k;
    for (int run = warp; run*32 < n; run += TOP_K_SEG_THR/32) {
        const uint32_t g = gm[run], e = em[run], off = offs[run];
        const int gb = (int) (off >> 16) + __popc(g & below), eb = (int) (off & 0xffff) + __popc(e & below), i = run*32 + lane;
        if (((g >> lane) & 1) || (((e >> lane) & 1) && eb < rank)) {
            const int p = gb + min(eb, rank);
            cand[at + p]     = lo + i;
            cand_key[at + p] = keys[i];
        }
    }
    if (tid == 0) {
        const int last = (n + 31)/32 - 1;
        const uint32_t off = offs[last];
        cnt[row*S + s] = (int) (off >> 16) + __popc(gm[last]) + min((int) (off & 0xffff) + __popc(em[last]), rank);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sel[0] = atomicAdd(&g_top_k_seg_done[row], 1u) == (uint32_t) used - 1;
        __threadfence();
    }
    __syncthreads();
    if (!sel[0]) {
        return;
    }
    __syncthreads();

    // the row's last block: the segments' candidates, in order
    if (tid == 0) {
        g_top_k_seg_done[row] = 0;
        g_top_k_seg_thr[row]  = 0;
        int acc = 0;
        for (int j = 0; j < used; j++) {
            first[j] = acc;
            acc += __ldcg(cnt + row*S + j);
        }
        first[used] = acc;
    }
    __syncthreads();
    const int m = first[used];
    int j = 0;   // the segment of entry i, walked upwards
    const auto place = [&](const int i) {
        while (i >= first[j + 1]) {
            j++;
        }
        return ((size_t) row*S + j)*k + i - first[j];
    };
    {
        uint32_t x[8];
        for (int base = tid; base < m; base += 8*TOP_K_SEG_THR) {
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = base + u*TOP_K_SEG_THR;
                x[u] = i < m ? __ldcg(cand_key + place(i)) : 0;
            }
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = base + u*TOP_K_SEG_THR;
                if (i < m) {
                    keys[i] = x[u];
                }
            }
        }
    }
    __syncthreads();
    rank = k;
    kth  = top_k_seg_kth([&](const int i) { return keys[i]; }, m, rank, hist, sel);
    masks(m);
    j = 0;
    write(m, [&](const int i) { return __ldcg(cand + place(i)); });
}

// The same past a few thousand columns, the blocks of a row together: a histogram summed over them finds the bin of the k-th largest key and the
// keys of that bin alone are ranked (after QEngine's k_idx_sel_h, MIT, licenses/LICENSE-qengine). k_top_k_seg ranked its own columns in every block
// (4 passes), then the candidates of all. A row that fits in one block stays there. The same columns at the same places (3090, 3 rows of 62 000:
// 24.5 us, now 15.4; of 122 000: 35.4, now 16.5). The blocks of a launch wait for each other: all of them must be resident
#define TOP_K_HIST_BINS 1024
#define TOP_K_HIST_LIST 1024
#define TOP_K_HIST_G    32
struct top_k_hist_state {   // a row's, zero between launches
    uint32_t hist[TOP_K_HIST_BINS];
    uint32_t arrived, claimed, written, done, thr, thr_ok, pad[2];
    uint32_t list[TOP_K_HIST_LIST];    // the keys of the threshold's bin
    uint32_t count[TOP_K_HIST_G];      // a block's: 1 << 31 | columns above the threshold << 16 | at it
};
static __device__ top_k_hist_state g_top_k_hist[top_k_radix_fused_max_rows];
static __device__ __forceinline__ int top_k_hist_bin(const uint32_t key) {   // 32 bins an octave from 2^-12 to 2^20, the ends open; monotone in the key
    return min(max((int) (key >> 18) - (0x2000 + (127 - 12)*32), 0), TOP_K_HIST_BINS - 1);
}
static __device__ __forceinline__ uint32_t top_k_hist_ld(const uint32_t * p) { return *(const volatile uint32_t *) p; }

static __global__ void __launch_bounds__(TOP_K_SEG_THR) k_top_k_hist(const float * src, int * dst, const int ncols, const int k, const int cap, const int * n_live) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    extern __shared__ uint32_t keys[];   // cap: a short row, or a block's share of the longest
    __shared__ __align__(16) uint32_t hist[TOP_K_HIST_BINS];
    __shared__ uint32_t gm[TOP_K_SEG_RUNS], em[TOP_K_SEG_RUNS], offs[TOP_K_SEG_RUNS], warp_tot[TOP_K_SEG_THR/32], sel[4];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, s = blockIdx.x, S = gridDim.x, row = blockIdx.y;
    const uint32_t below = (1u << lane) - 1;
    const float * row_src = src + (size_t) row*ncols;
    int * row_dst = dst + (size_t) row*k;
    if (*n_live <= k) {   // top_k_qsa_tail::all_live
        for (int c = tid; s == 0 && c < k; c += TOP_K_SEG_THR) {
            row_dst[c] = c;
        }
        return;
    }
    const int live = min(*n_live, ncols);
    const bool one = live <= cap;   // a short row: its first block alone
    if (one && s > 0) {
        return;
    }
    const int lo = one ? 0 : (int) ((long long) live*s/S), n = (one ? live : (int) ((long long) live*(s + 1)/S)) - lo;
    top_k_hist_state & st = g_top_k_hist[row];
    for (int i = tid; !one && i < TOP_K_HIST_BINS; i += TOP_K_SEG_THR) {
        hist[i] = 0;
    }
    {
        uint32_t x[8];
        for (int base = tid; base < n; base += 8*TOP_K_SEG_THR) {
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = base + u*TOP_K_SEG_THR;
                x[u] = i < n ? top_k_float_to_ordered(row_src[lo + i]) : 0;
            }
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = base + u*TOP_K_SEG_THR;
                if (i < n) {
                    keys[i] = x[u];
                }
            }
        }
    }
    __syncthreads();
    int rank = k;        // what is left to take among the keys at the threshold
    uint32_t kth;
    if (one) {
        kth = top_k_seg_kth([&](const int i) { return keys[i]; }, n, rank, hist, sel);
    } else {
        // the row's histogram, summed over its blocks, finds the bin of the k-th largest key; the keys of that bin alone are ranked
        for (int i = tid; i < n; i += TOP_K_SEG_THR) {
            atomicAdd(&hist[top_k_hist_bin(keys[i])], 1u);
        }
        __syncthreads();
        for (int i = tid; i < TOP_K_HIST_BINS; i += TOP_K_SEG_THR) {
            if (hist[i]) {
                atomicAdd(&st.hist[i], hist[i]);
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(&st.arrived, 1u);
            while (top_k_hist_ld(&st.arrived) != (uint32_t) S) {
                __nanosleep(20);
            }
            __threadfence();
        }
        __syncthreads();
        if (tid < 256) {   // thread t: bins 1023 - 4 t down to 1020 - 4 t
            uint32_t h[4], c = 0;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                h[i] = __ldcg(st.hist + 1023 - 4*tid - i);
                c += h[i];
            }
            uint32_t incl = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
                incl += lane >= o ? v : 0;
            }
            if (lane == 31) {
                warp_tot[warp] = incl;
            }
            offs[tid] = incl;
            gm[tid]   = c;
        }
        __syncthreads();
        if (tid < 256) {
            uint32_t hi = offs[tid];
#pragma unroll
            for (int w = 0; w < 8; w++) {
                hi += w < warp ? warp_tot[w] : 0;
            }
            uint32_t acc = hi - gm[tid];
            if (acc < (uint32_t) k && hi >= (uint32_t) k) {
                int b = 1023 - 4*tid;
                uint32_t h = __ldcg(st.hist + b);
                while (acc + h < (uint32_t) k) {
                    acc += h;
                    h = __ldcg(st.hist + --b);
                }
                sel[0] = b;
                sel[1] = acc;
                sel[2] = h;
            }
        }
        __syncthreads();
        const int bin = sel[0], nb = sel[2];
        rank = k - (int) sel[1];
        __syncthreads();
        if (nb <= TOP_K_HIST_LIST) {
            uint32_t mine = 0;
            for (int i = tid; i < n; i += TOP_K_SEG_THR) {
                mine += top_k_hist_bin(keys[i]) == bin;
            }
            if (mine) {
                uint32_t at = atomicAdd(&st.claimed, mine);
                for (int i = tid; i < n; i += TOP_K_SEG_THR) {
                    if (top_k_hist_bin(keys[i]) == bin) {
                        st.list[at++] = keys[i];
                    }
                }
                __threadfence();
                atomicAdd(&st.written, mine);
            }
            if (tid == 0) {
                while (top_k_hist_ld(&st.written) != (uint32_t) nb) {
                    __nanosleep(20);
                }
                __threadfence();
            }
            __syncthreads();
            // bit by bit from the top: how many of the keys that share the answer's bits so far have a one next
            for (int i = tid; i < nb; i += TOP_K_SEG_THR) {
                hist[i] = __ldcg(st.list + i);
            }
            __syncthreads();
            const int hi_bit = bin == 0 || bin == TOP_K_HIST_BINS - 1 ? 31 : 17;
            const uint32_t x0 = tid < nb ? hist[tid] : 0, x1 = tid + TOP_K_SEG_THR < nb ? hist[tid + TOP_K_SEG_THR] : 0;
            kth = hi_bit == 31 ? 0 : hist[0] >> 18 << 18;
            for (int b = hi_bit; b >= 0; b--) {
                const uint32_t want = (kth >> b) | 1u;
                int c = __syncthreads_count(tid < nb && (x0 >> b) == want);
                if (nb > TOP_K_SEG_THR) {
                    c += __syncthreads_count(tid + TOP_K_SEG_THR < nb && (x1 >> b) == want);
                }
                if (c >= rank) {
                    kth |= 1u << b;
                } else {
                    rank -= c;
                }
            }
        } else {   // many near keys: the row's first block ranks them all
            if (s == 0) {
                rank = k;
                kth  = top_k_seg_kth([&](const int i) { return top_k_float_to_ordered(row_src[i]); }, live, rank, hist, sel);
                if (tid == 0) {
                    st.thr = kth;
                    st.claimed = rank;
                    __threadfence();
                    atomicExch(&st.thr_ok, 1u);
                }
            } else {
                if (tid == 0) {
                    while (top_k_hist_ld(&st.thr_ok) == 0) {
                        __nanosleep(32);
                    }
                    __threadfence();
                    sel[0] = __ldcg(&st.thr);
                    sel[1] = __ldcg(&st.claimed);
                }
                __syncthreads();
                kth  = sel[0];
                rank = sel[1];
            }
        }
        __syncthreads();
    }
    for (int base = 0; base < n; base += TOP_K_SEG_THR) {
        const int i = base + tid;
        const uint32_t x = i < n ? keys[i] : 0;
        const uint32_t g = __ballot_sync(0xffffffffu, i < n && x > kth), e = __ballot_sync(0xffffffffu, i < n && x == kth);
        const int run = base/32 + warp;
        if (lane == 0 && run*32 < n) {
            gm[run] = g;
            em[run] = e;
        }
    }
    __syncthreads();
    top_k_seg_scan(gm, em, (n + 31)/32, offs, warp_tot);
    int g0 = 0, e0 = 0;   // the columns of the blocks before this one: above the threshold, at it
    if (!one) {
        const int last = (n + 31)/32 - 1;
        if (tid == 0) {
            atomicExch(&st.count[s], 1u << 31 | (((offs[last] >> 16) + __popc(gm[last])) << 16) | (uint32_t) min((int) (offs[last] & 0xffff) + __popc(em[last]), k));
        }
        uint32_t c = 0;
        if (tid < s) {   // s < 32
            while (((c = top_k_hist_ld(&st.count[tid])) >> 31) == 0) {
                __nanosleep(20);
            }
            c &= 0x7fffffffu;
        }
        if (tid < 32) {
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                c += __shfl_xor_sync(0xffffffffu, c, o);   // (at most k above in all; at the threshold up to 31 k: 15872 < 65536)
            }
        }
        if (tid == 0) {
            sel[0] = c;
        }
        __syncthreads();
        g0 = sel[0] >> 16;
        e0 = sel[0] & 0xffff;
    }
    // the row's columns: those above the k-th key in their order, then the first ones at it
    for (int run = warp; run*32 < n; run += TOP_K_SEG_THR/32) {
        const uint32_t g = gm[run], e = em[run], off = offs[run];
        if ((g >> lane) & 1) {
            row_dst[g0 + (off >> 16) + __popc(g & below)] = lo + run*32 + lane;
        } else if ((e >> lane) & 1) {
            const int eb = e0 + (int) (off & 0xffff) + __popc(e & below);
            if (eb < rank) {
                row_dst[k - rank + eb] = lo + run*32 + lane;
            }
        }
    }
    if (one) {
        return;
    }
    // the row's last block leaves the state as it found it
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sel[0] = atomicAdd(&st.done, 1u) == (uint32_t) S - 1;
    }
    __syncthreads();
    if (sel[0]) {
        for (int i = tid; i < TOP_K_HIST_BINS; i += TOP_K_SEG_THR) {
            st.hist[i] = 0;
        }
        if (tid < TOP_K_HIST_G) {
            st.count[tid] = 0;
        }
        if (tid == 0) {
            st.arrived = st.claimed = st.written = st.done = st.thr_ok = 0;
        }
    }
}

static int top_k_seg_chunk(const int ncols) { return std::max(TOP_K_SEG_COLS, GGML_PAD((ncols + TOP_K_SEG_MAX - 1)/TOP_K_SEG_MAX, 32)); }
static int top_k_seg_count(const int ncols) { return (ncols + top_k_seg_chunk(ncols) - 1)/top_k_seg_chunk(ncols); }

// false if not launched (GGML_CUDA_TOPK_HIST=0: never)
static bool top_k_hist_cuda(const float * src, int * dst, const int ncols, const int nrows, const int k, const int * n_live, cudaStream_t stream) {
    static const bool on = !getenv("GGML_CUDA_TOPK_HIST") || atoi(getenv("GGML_CUDA_TOPK_HIST")) != 0;
    if (!on || !n_live || nrows > top_k_radix_fused_max_rows || k > 512 || k >= ncols) {
        return false;
    }
    int device = 0, n_sm = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, device));
    // the most blocks a row such that two launches of two streams are resident together (each would wait for its own blocks for ever)
    for (int S = TOP_K_HIST_G; S >= 8; S -= 4) {
        const int cap = std::max(TOP_K_SEG_COLS, (int) GGML_PAD((ncols + S - 1)/S, 32));
        if (cap > TOP_K_SEG_RUNS*32) {
            return false;
        }
        const size_t smem = cap*sizeof(uint32_t);
        static size_t smem_max[GGML_CUDA_MAX_DEVICES] = {};
        if (smem > smem_max[device]) {
            if (cudaFuncSetAttribute(k_top_k_hist, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            smem_max[device] = smem;
        }
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_top_k_hist, TOP_K_SEG_THR, smem));
        if (S*nrows*2 <= per_sm*n_sm) {
            k_top_k_hist<<<dim3(S, nrows), TOP_K_SEG_THR, smem, stream>>>(src, dst, ncols, k, cap, n_live);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }
    return false;
}

// false if not launched (GGML_CUDA_TOPK_SEG=0: never)
static bool top_k_seg_cuda(char * scratch, const size_t scratch_bytes, const float * src, int * dst, const int ncols, const int nrows,
        const int k, const int * n_live, cudaStream_t stream) {
    static const bool on = !getenv("GGML_CUDA_TOPK_SEG") || atoi(getenv("GGML_CUDA_TOPK_SEG")) != 0;
    const int chunk = top_k_seg_chunk(ncols), S = top_k_seg_count(ncols);
    if (!on || !n_live || nrows > top_k_radix_fused_max_rows || chunk > 8192 || k > 512 || k >= ncols ||
            (size_t) nrows*S*(2*k + 1)*sizeof(int) > scratch_bytes) {
        return false;
    }
    const int    cap  = std::max(chunk, S*k);   // entries in shared memory: a segment, or a row's candidates
    const size_t smem = cap*sizeof(uint32_t);
    static size_t smem_max = 0;
    if (smem > smem_max) {   // past the 48 KB a kernel gets by default
        if (smem + 12*1024 > 48*1024 && cudaFuncSetAttribute(k_top_k_seg, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        smem_max = smem;
    }
    int * cand = (int *) scratch;
    k_top_k_seg<<<dim3(S, nrows), TOP_K_SEG_THR, smem, stream>>>(src, dst, cand, (uint32_t *) cand + (size_t) nrows*S*k, cand + (size_t) nrows*S*2*k,
            ncols, k, chunk, S, cap, n_live);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif // !defined(GGML_USE_HIP)

static size_t top_k_live_scratch_bytes(const int ncols, const int nrows) {
    size_t n = top_k_radix_scratch_bytes(ncols, nrows);
#if !defined(GGML_USE_HIP)
    if (nrows <= top_k_radix_fused_max_rows) {   // top_k_seg_cuda, k 512
        n = std::max(n, (size_t) nrows*top_k_seg_count(ncols)*(2*512 + 1)*sizeof(int));
    }
#endif // !defined(GGML_USE_HIP)
    return n;
}

void ggml_cuda_top_k_live(ggml_cuda_pool & pool, const float * src, int * dst, int ncols, int nrows, int k, const int * n_live,
        cudaStream_t stream, char * scratch) {
#if !defined(GGML_USE_HIP)
    if (nrows <= top_k_radix_fused_max_rows) {
        if (top_k_hist_cuda(src, dst, ncols, nrows, k, n_live, stream)) {
            return;
        }
        const size_t need = top_k_live_scratch_bytes(ncols, nrows);
        ggml_cuda_pool_alloc<char> tmp(pool);
        if (!scratch) {
            scratch = tmp.alloc(need);
        }
        if (top_k_seg_cuda(scratch, need, src, dst, ncols, nrows, k, n_live, stream)) {
            return;
        }
        g_top_k_all_live = true;
        top_k_radix_cuda(pool, scratch, src, dst, ncols, nrows, k, stream, n_live);
        g_top_k_all_live = false;
        return;
    }
#endif // !defined(GGML_USE_HIP)
    g_top_k_all_live = true;
    top_k_radix_cuda(pool, scratch, src, dst, ncols, nrows, k, stream, n_live);
    g_top_k_all_live = false;
}

size_t ggml_cuda_top_k_live_scratch_size(int ncols, int nrows) {
    return top_k_row_min_rows() > 0 && nrows >= top_k_row_min_rows() ? 0 : top_k_live_scratch_bytes(ncols, nrows);
}
