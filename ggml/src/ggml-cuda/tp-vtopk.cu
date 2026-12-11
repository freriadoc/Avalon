// Tensor-parallel vocab split (LLAMA_TP_VOCAB_SPLIT=1, LLAMA_TP_VOCAB_TOPK, plan 2P.3): each rank holds the logits of
// its half of the vocabulary. Instead of copying every row of them to the host (5 rows x 124,160 floats a rank at
// n_max = 4) and scanning them there, a kernel reads each row once on the device and writes a summary of it: the row's
// maximum and its first index, its log-sum-exp, and the K largest logits with their token ids, sorted, together with
// the K-th largest value (every token not in the list has a logit <= that value). The host merges the two ranks'
// summaries exactly. The kernel also keeps a copy of the rows on the device, so a consumer that needs the full row
// (n_probs, a grammar's resampling, a chain that is not a top-k) still gets the exact logits on demand.

#include "common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include <climits>
#include <cstdio>
#include <mutex>

#define VTK_THREADS 1024

#define VTK_CAP     2048   // most candidates collected before the sort
#define VTK_NTH     8      // thresholds counted in one pass

static_assert(GGML_CUDA_VTOPK_K <= VTK_THREADS, "one thread per candidate in the output");
static_assert(VTK_CAP == 2 * VTK_THREADS, "one compare-exchange a thread in each step of the sort");

// order-preserving map of a float to an unsigned key (larger float -> larger key); NaN below everything, as the host
// scans (`v > best`) never take it
static __device__ __forceinline__ uint32_t vtk_key(float f) {
    const uint32_t u = __float_as_uint(f);
    if (f != f) {
        return 0u;
    }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static __device__ __forceinline__ uint32_t vtk_wsum(uint32_t x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        x += __shfl_xor(x, o, 32);
    }
    return x;
}

// A row whose candidates cannot be found this way is written with n = 0 (the host then copies it in full).
// A threshold t with K <= #{v >= t} <= VTK_CAP is found by counting VTK_NTH thresholds below the maximum at a time (no
// contended atomics: a logit histogram puts most of the row in a few bins); the elements >= t are then sorted.
static __global__ void __launch_bounds__(VTK_THREADS) k_vtopk(
        const float * __restrict__ x, const int64_t ncols, const int64_t stride, float * __restrict__ copy,
        const int32_t id_off, ggml_cuda_vtopk_row * __restrict__ out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * xr = x + (int64_t) row * stride;
    float * cr = copy ? copy + (int64_t) row * ncols : nullptr;

    __shared__ float    rm[VTK_THREADS];
    __shared__ float    rs[VTK_THREADS];
    __shared__ int      ra[VTK_THREADS];
    __shared__ uint32_t s_key[VTK_CAP];
    __shared__ int32_t  s_id[VTK_CAP];
    __shared__ uint32_t s_cnt[VTK_NTH];
    __shared__ float    s_th[VTK_NTH];
    __shared__ float    s_t;
    __shared__ float    s_hi;
    __shared__ int      s_state;   // 0: searching, 1: found s_t, 2: give up, 3: sparse finite <= VTK_CAP
    __shared__ uint32_t s_n;
    __shared__ uint32_t s_fin;

    if (tid == 0) {
        s_fin = 0;
    }
    __syncthreads();

    // pass 0: copy; online maximum, sum of exp, finite count, and first argmax
    float    m   = -INFINITY;
    float    s   = 0.0f;
    int      a   = INT_MAX;
    uint32_t fin = 0;
    for (int64_t i = tid; i < ncols; i += VTK_THREADS) {
        const float v = xr[i];
        if (cr) {
            cr[i] = v;
        }
        if (v > -INFINITY) {
            ++fin;
        }
        if (v > m) {
            s = s * expf(m - v) + 1.0f;   // m = -inf: s is 0
            m = v;
            a = (int) i;                  // i grows: the first index of a value equal to the maximum stays
        } else if (v > -INFINITY) {       // NaN and -inf add nothing
            s += expf(v - m);
        }
    }
    {
        const uint32_t wf = vtk_wsum(fin);
        if ((tid & 31) == 0) {
            atomicAdd(&s_fin, wf);
        }
    }
    rm[tid] = m;
    rs[tid] = s;
    ra[tid] = a;
    __syncthreads();
    for (int off = VTK_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) {
            const float m1 = rm[tid], m2 = rm[tid + off];
            const float s1 = rs[tid], s2 = rs[tid + off];
            const int   a1 = ra[tid], a2 = ra[tid + off];
            const float M  = fmaxf(m1, m2);
            rs[tid] = M == -INFINITY ? 0.0f : s1 * expf(m1 - M) + s2 * expf(m2 - M);
            ra[tid] = m1 > m2 ? a1 : (m2 > m1 ? a2 : min(a1, a2));
            rm[tid] = M;
        }
        __syncthreads();
    }
    const float M = rm[0];
    const uint32_t k_want = ncols < GGML_CUDA_VTOPK_K ? (uint32_t) ncols : (uint32_t) GGML_CUDA_VTOPK_K;

    const uint32_t n_fin = s_fin;
    // the search for t: thresholds M - d for d = 1, 2, 4, ..., 128; then VTK_NTH steps between the last two that
    // bracket [K, CAP], up to three times. Sparse outputs (e.g. head-screen with <= VTK_CAP finite values) skip search.
    if (tid == 0) {
        if (M == -INFINITY || M != M || n_fin == 0) {
            s_state = 2;
        } else if (n_fin <= VTK_CAP) {
            s_state = 3;
            s_t     = -INFINITY;
        } else {
            s_state = 0;
        }
        s_hi = M;
        for (int j = 0; j < VTK_NTH; ++j) {
            s_th[j] = M - (float) (1 << j);
        }
    }
    __syncthreads();
    for (int round = 0; round < 4 && s_state == 0; ++round) {
        if (tid < VTK_NTH) {
            s_cnt[tid] = 0;
        }
        __syncthreads();
        float th[VTK_NTH];
#pragma unroll
        for (int j = 0; j < VTK_NTH; ++j) {
            th[j] = s_th[j];
        }
        uint32_t c[VTK_NTH] = {0};
        for (int64_t i = tid; i < ncols; i += VTK_THREADS) {
            const float v = xr[i];
#pragma unroll
            for (int j = 0; j < VTK_NTH; ++j) {
                c[j] += v >= th[j] ? 1u : 0u;
            }
        }
#pragma unroll
        for (int j = 0; j < VTK_NTH; ++j) {
            const uint32_t w = vtk_wsum(c[j]);
            if ((tid & 31) == 0) {
                atomicAdd(&s_cnt[j], w);
            }
        }
        __syncthreads();
        if (tid == 0) {
            // thresholds decrease, counts grow
            int found = -1;
            for (int j = 0; j < VTK_NTH; ++j) {
                if (s_cnt[j] >= k_want) {
                    found = j;
                    break;
                }
            }
            if (found < 0) {
                s_state = 2;              // fewer than K values within 128 of the maximum: the host copies the row
            } else if (s_cnt[found] <= VTK_CAP) {
                s_t     = s_th[found];
                s_state = 1;
            } else {
                // between the threshold above (fewer than K values, or the maximum) and this one (too many)
                const float hi = found == 0 ? s_hi : s_th[found - 1];
                const float lo = s_th[found];
                if (round == 3 || !(hi > lo)) {
                    s_state = 2;          // ties or a dense cluster the search does not split: the host copies the row
                } else {
                    s_hi = hi;
                    for (int j = 0; j < VTK_NTH - 1; ++j) {
                        s_th[j] = hi - (hi - lo) * (float) (j + 1) / (float) VTK_NTH;
                    }
                    s_th[VTK_NTH - 1] = lo;
                }
            }
        }
        __syncthreads();
    }

    ggml_cuda_vtopk_row * o = out + row;
    if (s_state != 1 && s_state != 3) {
        if (tid == 0) {
            o->max_logit = M;
            o->argmax    = ra[0] == INT_MAX ? -1 : ra[0] + id_off;
            o->lse       = M == -INFINITY ? -INFINITY : M + logf(rs[0]);
            o->kth       = M == -INFINITY ? -INFINITY : INFINITY;
            o->n         = 0;
        }
        return;
    }

    // collect the elements >= t (or all finite elements for s_state == 3), pad with keys below everything, sort descending
    if (tid == 0) {
        s_n = 0;
    }
    __syncthreads();
    const float t = s_t;
    const bool sparse = (s_state == 3);
    for (int64_t i = tid; i < ncols; i += VTK_THREADS) {
        const float v = xr[i];
        if (sparse ? (v > -INFINITY) : (v >= t)) {
            const uint32_t slot = atomicAdd(&s_n, 1u);
            if (slot < VTK_CAP) {
                s_key[slot] = vtk_key(v);
                s_id[slot]  = (int32_t) i;
            }
        }
    }
    __syncthreads();
    const uint32_t n_c = s_n < VTK_CAP ? s_n : VTK_CAP;
    uint32_t n2 = 64;
    while (n2 < n_c) {
        n2 <<= 1;
    }
    for (uint32_t i = n_c + tid; i < n2; i += VTK_THREADS) {
        s_key[i] = 0u;
        s_id[i]  = INT_MAX;
    }
    __syncthreads();
    // bitonic sort, descending: a before b when a's key is larger, or equal with a smaller id
    for (uint32_t k = 2; k <= n2; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            for (uint32_t p = tid; p < n2 / 2; p += VTK_THREADS) {
                const uint32_t i0 = 2 * j * (p / j) + (p % j);
                const uint32_t i1 = i0 + j;
                const bool desc = (i0 & k) == 0;
                const uint32_t k0 = s_key[i0], k1 = s_key[i1];
                const int32_t  d0 = s_id[i0],  d1 = s_id[i1];
                const bool first_is_0 = k0 > k1 || (k0 == k1 && d0 < d1);
                if (first_is_0 != desc) {
                    s_key[i0] = k1; s_key[i1] = k0;
                    s_id[i0]  = d1; s_id[i1]  = d0;
                }
            }
            __syncthreads();
        }
    }
    const uint32_t k_out = (sparse && n_c < k_want) ? n_c : k_want;
    if ((uint32_t) tid < k_out) {
        o->ids[tid]    = s_id[tid] + id_off;
        o->logits[tid] = xr[s_id[tid]];
    }
    if (tid == 0) {
        o->max_logit = M;
        o->argmax    = ra[0] == INT_MAX ? -1 : ra[0] + id_off;
        o->lse       = M + logf(rs[0]);
        o->kth       = (sparse && n_c <= k_want) ? -INFINITY : xr[s_id[k_out - 1]];
        o->n         = (int32_t) k_out;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
    }
}

#if defined(GGML_USE_HIP)
// Kernel-based 2D row copy from device copy buffer to mapped pinned host memory so vtopk_fetch
// never enqueues an SDMA packet behind a hosted MoE graph (k_moe_split_wait ABBA deadlock).
static __global__ void k_vtopk_fetch_rows(const float * __restrict__ src, float * __restrict__ dst,
                                          int64_t ncols, int64_t dst_stride, int32_t n_rows) {
    const int64_t total = (int64_t) n_rows * ncols;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t r = idx / ncols;
        const int64_t c = idx - r * ncols;
        dst[r * dst_stride + c] = src[idx];
    }
}
#endif


namespace {
struct vtk_dev_state {
    bool                  reserved = false;
    bool                  failed   = false;
    int64_t               ncols    = 0;      // the row length the copy buffer holds
    float               * copy     = nullptr;
    ggml_cuda_vtopk_row * d_out     = nullptr;
    ggml_cuda_vtopk_row * h_out     = nullptr;
    ggml_cuda_vtopk_row * h_out_dev = nullptr;
};
}

static std::mutex    g_vtk_mu;
static vtk_dev_state g_vtk[GGML_CUDA_MAX_DEVICES];

struct vtk_device_guard {
    int prev = -1;
    explicit vtk_device_guard(int dev) {
        if (cudaGetDevice(&prev) != cudaSuccess) {
            prev = -1;
        }
        CUDA_CHECK(cudaSetDevice(dev));
    }
    ~vtk_device_guard() {
        if (prev >= 0) {
            (void) cudaSetDevice(prev);
        }
    }
};

static ggml_backend_cuda_context * vtk_ctx(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return nullptr;
    }
    return (ggml_backend_cuda_context *) backend->context;
}

bool ggml_backend_cuda_vtopk_reserve(ggml_backend_t backend, int64_t ncols) {
    ggml_backend_cuda_context * ctx = vtk_ctx(backend);
    if (!ctx || ncols <= 0 || ncols > INT_MAX) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_vtk_mu);
    vtk_dev_state & st = g_vtk[ctx->device];
    if (st.failed) {
        return false;
    }
    if (st.reserved && st.ncols >= ncols) {
        return true;
    }
    vtk_device_guard dg(ctx->device);
    const size_t n_copy = (size_t) GGML_CUDA_VTOPK_MAX_ROWS * (size_t) ncols;
    float * copy = nullptr;
    ggml_cuda_vtopk_row * d_out     = nullptr;
    ggml_cuda_vtopk_row * h_out     = nullptr;
    ggml_cuda_vtopk_row * h_out_dev = nullptr;
    const size_t out_bytes = GGML_CUDA_VTOPK_MAX_ROWS * sizeof(ggml_cuda_vtopk_row);
#if defined(GGML_USE_HIP)
    const bool host_ok =
        hipHostMalloc((void **) &h_out, out_bytes, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer((void **) &h_out_dev, h_out, 0) == hipSuccess;
#else
    const bool host_ok = cudaMallocHost((void **) &h_out, out_bytes) == cudaSuccess;
#endif
    if (cudaMalloc((void **) &copy, n_copy * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **) &d_out, out_bytes) != cudaSuccess ||
        !host_ok) {
        (void) cudaGetLastError();
        if (copy)  { (void) cudaFree(copy); }
        if (d_out) { (void) cudaFree(d_out); }
        if (h_out) { (void) cudaFreeHost(h_out); }
        st.failed = true;
        GGML_LOG_WARN("%s: device %d: could not allocate %.1f MiB for the vocab top-k (full logit copies stay in use)\n",
                __func__, ctx->device, n_copy * sizeof(float) / 1048576.0);
        return false;
    }
    if (st.copy)  { (void) cudaFree(st.copy); }
    if (st.d_out) { (void) cudaFree(st.d_out); }
    if (st.h_out) { (void) cudaFreeHost(st.h_out); }
    st.copy      = copy;
    st.d_out     = d_out;
    st.h_out     = h_out;
    st.h_out_dev = h_out_dev;
    st.ncols     = ncols;
    st.reserved = true;
    GGML_LOG_INFO("%s: device %d: vocab top-k K=%d, %d rows x %lld logits (%.1f MiB)\n", __func__, ctx->device,
            GGML_CUDA_VTOPK_K, GGML_CUDA_VTOPK_MAX_ROWS, (long long) ncols, n_copy * sizeof(float) / 1048576.0);
    return true;
}

const ggml_cuda_vtopk_row * ggml_backend_cuda_vtopk_async(ggml_backend_t backend, const struct ggml_tensor * t,
                                                          int32_t n_rows, int32_t id_off) {
    ggml_backend_cuda_context * ctx = vtk_ctx(backend);
    if (!ctx || !t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || n_rows <= 0 ||
        n_rows > GGML_CUDA_VTOPK_MAX_ROWS || t->ne[1] < n_rows || t->ne[2] != 1 || t->ne[3] != 1 ||
        t->nb[1] % sizeof(float) != 0 || t->data == nullptr) {
        return nullptr;
    }
    vtk_dev_state * st;
    {
        std::lock_guard<std::mutex> lk(g_vtk_mu);
        st = &g_vtk[ctx->device];
        if (!st->reserved || st->failed || st->ncols < t->ne[0]) {
            return nullptr;
        }
    }
    vtk_device_guard dg(ctx->device);
    cudaStream_t stream = ctx->stream();
#if defined(GGML_USE_HIP)
    if (st->h_out_dev) {
        // Write the small top-K summary directly to mapped host memory from the kernel so we NEVER enqueue
        // an SDMA D2H copy on ctx->stream() behind a hosted MoE graph (prevents ROCr SDMA-ring ABBA deadlock
        // with moe_cache_worker's fill_stream when k_moe_split_wait is waiting for a moved expert).
        k_vtopk<<<n_rows, VTK_THREADS, 0, stream>>>((const float *) t->data, t->ne[0], (int64_t) (t->nb[1] / sizeof(float)),
                                                     st->copy, id_off, st->h_out_dev);
        CUDA_CHECK(cudaGetLastError());
    } else
#endif
    {
        k_vtopk<<<n_rows, VTK_THREADS, 0, stream>>>((const float *) t->data, t->ne[0], (int64_t) (t->nb[1] / sizeof(float)),
                                                     st->copy, id_off, st->d_out);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(st->h_out, st->d_out, (size_t) n_rows * sizeof(ggml_cuda_vtopk_row), cudaMemcpyDeviceToHost,
                                   stream));
    }
    return st->h_out;   // rows of t->ne[0] logits each, packed at that stride in the copy (see _fetch)
}

bool ggml_backend_cuda_vtopk_fetch(ggml_backend_t backend, int32_t n_rows, int64_t ncols, float * dst, int64_t dst_stride) {
    ggml_backend_cuda_context * ctx = vtk_ctx(backend);
    if (!ctx || n_rows <= 0 || n_rows > GGML_CUDA_VTOPK_MAX_ROWS || !dst) {
        return false;
    }
    vtk_dev_state * st;
    {
        std::lock_guard<std::mutex> lk(g_vtk_mu);
        st = &g_vtk[ctx->device];
        if (!st->reserved || st->failed || st->ncols < ncols) {
            return false;
        }
    }
    vtk_device_guard dg(ctx->device);
    cudaStream_t stream = ctx->stream();
#if defined(GGML_USE_HIP)
    if (ctx->split_wait_queued) {
        hipPointerAttribute_t attr;
        if (hipPointerGetAttributes(&attr, dst) == hipSuccess && attr.type == hipMemoryTypeHost && attr.devicePointer) {
            float * dst_dev = (float *) ((char *) attr.devicePointer + ((const char *) dst - (const char *) attr.hostPointer));
            k_vtopk_fetch_rows<<<64, 256, 0, stream>>>(st->copy, dst_dev, ncols, dst_stride, n_rows);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        (void) hipGetLastError();
    }
#endif
    // the kernel packs row r at r * ncols (its own row length)
    CUDA_CHECK(cudaMemcpy2DAsync(dst, (size_t) dst_stride * sizeof(float), st->copy, (size_t) ncols * sizeof(float),
                                 (size_t) ncols * sizeof(float), (size_t) n_rows, cudaMemcpyDeviceToHost, stream));
    return true;
}
