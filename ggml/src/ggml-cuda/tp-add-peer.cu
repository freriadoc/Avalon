#include "tp-add-peer.cuh"
#include "moe-cache.cuh"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

// Exchange memory owned by the CUDA/HIP backend (pinned, mapped, coherent host memory):
//   hdr   : tp_hdr (error report + optional GPU-side spin timing counters)
//   seq   : uint32 [2 ranks][n_max rows]
//   pay   : float  [2 ranks][2 parities][n_max rows][n_embd] (aligned to 64B)
struct tp_hdr {
    uint32_t err;          // 0 = fine; 1 = a wait ran out of time
    int32_t  rank;
    int32_t  row;
    uint32_t mine;
    uint32_t peer;
    uint32_t pad0[3];
    // GPU-side spin kernel tp_gpu_clock() stats per rank (ticks scaled by hipDeviceAttributeWallClockRate on HIP, 1 GHz on CUDA)
    unsigned long long spin_write_ticks[2];
    unsigned long long spin_wait_ticks[2];
    unsigned long long spin_add_ticks[2];
    unsigned long long spin_total_ticks[2];
    unsigned long long spin_count[2];
    uint64_t pad1[4];
    uint32_t single_seq0;
    uint32_t pad_s0[15];
    uint32_t single_seq1;
    uint32_t pad_s1[15];
};

static std::mutex  g_tp_mu;
static void      * g_tp_mem    = nullptr;
static void      * g_tp_pay    = nullptr;
static size_t      g_tp_bytes  = 0;
static int64_t     g_tp_n_embd = 0;
static int64_t     g_tp_n_max  = 0;
// 4-slot SDMA ring staging + pipelined H2D/D2H streams for large prefill exchanges (n_tokens > 1024).
static void      * g_tp_eager_pay[2][4]    = {};
static void      * g_tp_eager_dev[2][4]    = {};
static half      * g_tp_eager_f16[2]       = {nullptr, nullptr};
static void      * g_tp_eager_q8_out[2][2] = {};
static void      * g_tp_eager_q8_in[2][2]  = {};
static cudaStream_t g_tp_d2h_stream[2]     = {nullptr, nullptr};
static cudaStream_t g_tp_h2d_stream[2]     = {nullptr, nullptr};
static cudaEvent_t  g_tp_quant_ev[2][2]    = {};
static cudaEvent_t  g_tp_d2h_ev[2][2]      = {};
static cudaEvent_t  g_tp_h2d_ev[2][2]      = {};
static cudaEvent_t  g_tp_add_ev[2][2]      = {};
static bool         g_tp_add_ev_used[2][2] = {};
static std::atomic<uint64_t> g_tp_eager_seq[2] = {{0}, {0}};
static uint64_t    g_tp_eager_local[2]     = {0, 0};

static inline size_t tp_hdr_aligned() {
    return (sizeof(tp_hdr) + 63) & ~(size_t) 63;
}
static inline size_t tp_seq_aligned(int64_t n_max) {
    return ((size_t) (2 * n_max) * sizeof(uint32_t) + 63) & ~(size_t) 63;
}

static tp_hdr   * tp_hdr_ptr() { return (tp_hdr *) g_tp_mem; }
static uint32_t * tp_seq_ptr() { return (uint32_t *) ((char *) g_tp_mem + tp_hdr_aligned()); }
static float    * tp_pay_ptr() {
    return g_tp_pay ? (float *) g_tp_pay : (float *) ((char *) g_tp_mem + tp_hdr_aligned() + tp_seq_aligned(g_tp_n_max));
}

bool ggml_backend_cuda_tp_init(int64_t n_embd, int64_t n_max) {
    std::lock_guard<std::mutex> lk(g_tp_mu);
    if (g_tp_mem) {
        // Every exchange kernel takes runtime n_embd and g_tp_n_max as arguments, so a secondary context
        // (e.g. a smaller draft model) with n_embd <= g_tp_n_embd and n_max <= g_tp_n_max can safely reuse the slab.
        return n_embd > 0 && n_max > 0 && n_embd <= g_tp_n_embd && n_max <= g_tp_n_max;
    }
    const bool pay_noncoherent = !getenv("GGML_TP_PAY_NONCOHERENT") || atoi(getenv("GGML_TP_PAY_NONCOHERENT")) != 0;
    const size_t hdr_seq_bytes = tp_hdr_aligned() + tp_seq_aligned(n_max);
    const size_t pay_bytes     = (size_t) (4 * n_max * n_embd) * sizeof(float);
    const size_t mem_bytes     = pay_noncoherent ? hdr_seq_bytes : (hdr_seq_bytes + pay_bytes);
    void * mem = nullptr;
    void * pay = nullptr;
#if defined(GGML_USE_HIP)
    const hipError_t err = hipHostMalloc(&mem, mem_bytes, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable);
    if (err != hipSuccess) {
        fprintf(stderr, "%s: hipHostMalloc(%zu) failed: %s\n", __func__, mem_bytes, hipGetErrorString(err));
        (void) hipGetLastError();
        return false;
    }
    if (pay_noncoherent) {
        const hipError_t perr = hipHostMalloc(&pay, pay_bytes, hipHostMallocMapped | hipHostMallocPortable);
        if (perr != hipSuccess) {
            fprintf(stderr, "%s: hipHostMalloc noncoherent pay(%zu) failed: %s\n", __func__, pay_bytes, hipGetErrorString(perr));
            (void) hipGetLastError();
            (void) hipHostFree(mem);
            return false;
        }
        memset(pay, 0, pay_bytes);
    }
#else
    const cudaError_t err = cudaHostAlloc(&mem, mem_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: cudaHostAlloc(%zu) failed: %s\n", __func__, mem_bytes, cudaGetErrorString(err));
        (void) cudaGetLastError();
        return false;
    }
    if (pay_noncoherent) {
        const cudaError_t perr = cudaHostAlloc(&pay, pay_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (perr != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(mem);
            return false;
        }
        memset(pay, 0, pay_bytes);
    }
#endif
    memset(mem, 0, mem_bytes);
    g_tp_mem    = mem;
    g_tp_pay    = pay;
    g_tp_bytes  = mem_bytes + (pay ? pay_bytes : 0);
    g_tp_n_embd = n_embd;
    g_tp_n_max  = n_max;
    return true;
}

static inline size_t tp_q8_scales_bytes(int rows, int n_embd) {
    return (((size_t) rows * (size_t) (n_embd >> 5) * sizeof(half)) + 15u) & ~(size_t) 15u;
}
static inline size_t tp_q8_chunk_bytes(int rows, int n_embd) {
    return tp_q8_scales_bytes(rows, n_embd) + (size_t) rows * (size_t) n_embd;
}

static bool tp_eager_ensure_locked(int dev_idx, int self_idx, bool need_f16, bool need_q8) {
    const size_t half_bytes = (size_t) g_tp_n_max * (size_t) g_tp_n_embd * sizeof(half);
    const size_t q8_bytes   = tp_q8_chunk_bytes((int) g_tp_n_max, (int) g_tp_n_embd);
    const size_t slot_bytes = (need_f16 || need_q8)
        ? std::max(half_bytes, q8_bytes)
        : (size_t) g_tp_n_max * (size_t) g_tp_n_embd * sizeof(float);
    for (int r = 0; r < 2; ++r) {
        for (int p = 0; p < 4; ++p) {
            if (!g_tp_eager_pay[r][p]) {
                void * h = nullptr;
                void * d = nullptr;
#if defined(GGML_USE_HIP)
                if (hipHostMalloc(&h, slot_bytes, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess ||
                    hipHostGetDevicePointer(&d, h, 0) != hipSuccess) {
                    (void) hipGetLastError();
                    return false;
                }
#else
                if (cudaHostAlloc(&h, slot_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
#endif
                g_tp_eager_pay[r][p] = h;
                g_tp_eager_dev[r][p] = d;
            }
        }
    }
    ggml_cuda_set_device(dev_idx);
    if (need_q8) {
        for (int b = 0; b < 2; ++b) {
            if (!g_tp_eager_q8_in[self_idx][b] &&
                cudaMalloc(&g_tp_eager_q8_in[self_idx][b], q8_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!g_tp_eager_q8_out[self_idx][b] &&
                cudaMalloc(&g_tp_eager_q8_out[self_idx][b], q8_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!g_tp_quant_ev[self_idx][b] &&
                cudaEventCreateWithFlags(&g_tp_quant_ev[self_idx][b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!g_tp_d2h_ev[self_idx][b] &&
                cudaEventCreateWithFlags(&g_tp_d2h_ev[self_idx][b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!g_tp_h2d_ev[self_idx][b] &&
                cudaEventCreateWithFlags(&g_tp_h2d_ev[self_idx][b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!g_tp_add_ev[self_idx][b] &&
                cudaEventCreateWithFlags(&g_tp_add_ev[self_idx][b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        if (!g_tp_d2h_stream[self_idx] &&
            cudaStreamCreateWithFlags(&g_tp_d2h_stream[self_idx], cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (!g_tp_h2d_stream[self_idx] &&
            cudaStreamCreateWithFlags(&g_tp_h2d_stream[self_idx], cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    } else if (need_f16 && !g_tp_eager_f16[self_idx]) {
        if (cudaMalloc((void **) &g_tp_eager_f16[self_idx], half_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

void ggml_backend_cuda_tp_reset(void) {
    std::lock_guard<std::mutex> lk(g_tp_mu);
    if (g_tp_mem) {
        memset(g_tp_mem, 0, tp_hdr_aligned() + tp_seq_aligned(g_tp_n_max));
    }
    g_tp_eager_seq[0].store(0, std::memory_order_relaxed);
    g_tp_eager_seq[1].store(0, std::memory_order_relaxed);
    g_tp_eager_local[0] = 0;
    g_tp_eager_local[1] = 0;
}

static std::atomic<int> g_tp_rank_dev[2] = { {-1}, {-1} };

static uint64_t tp_wall_clock_khz(int dev) {
#if defined(GGML_USE_HIP)
    static std::atomic<uint64_t> cached[GGML_CUDA_MAX_DEVICES] = {};
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
        uint64_t v = cached[dev].load(std::memory_order_relaxed);
        if (v > 0) {
            return v;
        }
        int khz = 0;
        if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) == hipSuccess && khz > 0) {
            v = (uint64_t) khz;
        } else {
            (void) hipGetLastError();
            v = 100000ull; // fallback: 100 MHz
        }
        cached[dev].store(v, std::memory_order_relaxed);
        return v;
    }
    return 100000ull;
#else
    GGML_UNUSED(dev);
    return 1000000ull; // globaltimer is 1 GHz on CUDA
#endif
}

static bool tp_time_enabled() {
    static const bool on = getenv("GGML_TP_TIME") && atoi(getenv("GGML_TP_TIME")) != 0;
    return on;
}

static void tp_maybe_report_spin_stats() {
    if (!tp_time_enabled() || !g_tp_mem) {
        return;
    }
    static std::mutex rep_mu;
    static unsigned long long last_cnt[2] = {0, 0};
    static unsigned long long last_w[2]   = {0, 0};
    static unsigned long long last_s[2]   = {0, 0};
    static unsigned long long last_a[2]   = {0, 0};
    static unsigned long long last_t[2]   = {0, 0};
    static const unsigned long long stride = getenv("GGML_TP_TIME_N") ? (unsigned long long) std::max(1, atoi(getenv("GGML_TP_TIME_N"))) : 96ull;
    std::lock_guard<std::mutex> lk(rep_mu);
    volatile tp_hdr * h = tp_hdr_ptr();
    for (int r = 0; r < 2; ++r) {
        const unsigned long long c = h->spin_count[r];
        if (c - last_cnt[r] >= stride) {
            const unsigned long long dc = c - last_cnt[r];
            const unsigned long long dw = h->spin_write_ticks[r] - last_w[r];
            const unsigned long long ds = h->spin_wait_ticks[r]  - last_s[r];
            const unsigned long long da = h->spin_add_ticks[r]   - last_a[r];
            const unsigned long long dt = h->spin_total_ticks[r] - last_t[r];
            last_cnt[r] = c;
            last_w[r]   = h->spin_write_ticks[r];
            last_s[r]   = h->spin_wait_ticks[r];
            last_a[r]   = h->spin_add_ticks[r];
            last_t[r]   = h->spin_total_ticks[r];
            const int dev_r = g_tp_rank_dev[r].load(std::memory_order_relaxed);
            const double ticks_per_us = (double) tp_wall_clock_khz(dev_r) / 1000.0;
            const double inv = 1.0 / ((double) dc * ticks_per_us);
            fprintf(stderr, "tp spin: rank %d  n=%llu  write %.2f us, spin %.2f us, add %.2f us, total %.2f us\n",
                    r, dc, dw * inv, ds * inv, da * inv, dt * inv);
        }
    }
}

bool ggml_backend_cuda_tp_check(char * msg, size_t n) {
    if (!g_tp_mem) {
        return true;
    }
    tp_maybe_report_spin_stats();
    const volatile tp_hdr * h = tp_hdr_ptr();
    if (h->err == 0) {
        return true;
    }
    snprintf(msg, n, "tensor-parallel exchange: a wait ran out of time on rank %d, row %d (its seq %u, the peer's %u)",
             (int) h->rank, (int) h->row, (unsigned) h->mine, (unsigned) h->peer);
    return false;
}

uint32_t ggml_backend_cuda_tp_seq(int rank, int row) {
    if (!g_tp_mem || rank < 0 || rank > 1 || row < 0 || row >= g_tp_n_max) {
        return 0;
    }
    return ((volatile uint32_t *) tp_seq_ptr())[rank * g_tp_n_max + row];
}

static uint64_t tp_now_us() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t tp_now_ms() {
    return tp_now_us() / 1000ull;
}

static uint64_t tp_timeout_ms() {
    const char * env = getenv("GGML_TP_TIMEOUT_MS");
    return env ? (uint64_t) atoll(env) : 120000ull;
}

#if defined(GGML_USE_HIP)
typedef float    tp_f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t tp_u32x4 __attribute__((ext_vector_type(4)));
#endif

static __global__ void tp_f32_to_f16_kernel(
        const float * __restrict__ src,
        half        * __restrict__ dst,
        const int n_embd) {
    const int r = blockIdx.x;
    const float4 * s4 = (const float4 *) (src + (size_t) r * n_embd);
    uint4        * d4 = (uint4 *)        (dst + (size_t) r * n_embd);
    const int n8 = n_embd / 8;
    for (int j = threadIdx.x; j < n8; j += blockDim.x) {
        const float4 a = s4[j * 2 + 0];
        const float4 b = s4[j * 2 + 1];
        half2 h0 = __floats2half2_rn(a.x, a.y);
        half2 h1 = __floats2half2_rn(a.z, a.w);
        half2 h2 = __floats2half2_rn(b.x, b.y);
        half2 h3 = __floats2half2_rn(b.z, b.w);
        uint4 pack;
        pack.x = *(uint32_t *) &h0;
        pack.y = *(uint32_t *) &h1;
        pack.z = *(uint32_t *) &h2;
        pack.w = *(uint32_t *) &h3;
        d4[j] = pack;
    }
}

template <bool use_fp16>
static __global__ void tp_eager_add_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        const void  * __restrict__ peer_raw,
        const int n_embd,
        const int row0,
        const int ok) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;
    const float * src_row = self + (size_t) row * n_embd;
    float       * out_row = dst  + (size_t) row * n_embd;
    if constexpr (use_fp16) {
        const half * peer_row = (const half *) peer_raw + (size_t) r * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            float4 a = ((const float4 *) src_row)[j * 2 + 0];
            float4 b = ((const float4 *) src_row)[j * 2 + 1];
            if (ok) {
#if defined(GGML_USE_HIP)
                const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_row) + j);
                uint4 pack = {v[0], v[1], v[2], v[3]};
#else
                const uint4 pack = ((const uint4 *) peer_row)[j];
#endif
                half2 h0, h1, h2, h3;
                *(uint32_t *) &h0 = pack.x;
                *(uint32_t *) &h1 = pack.y;
                *(uint32_t *) &h2 = pack.z;
                *(uint32_t *) &h3 = pack.w;
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2);
                const float2 f3 = __half22float2(h3);
                a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            }
            ((float4 *) out_row)[j * 2 + 0] = a;
            ((float4 *) out_row)[j * 2 + 1] = b;
        }
    } else {
        const float * peer_row = (const float *) peer_raw + (size_t) r * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            float4 a = ((const float4 *) src_row)[j];
            if (ok) {
#if defined(GGML_USE_HIP)
                const tp_f32x4 p = __builtin_nontemporal_load(((const tp_f32x4 *) peer_row) + j);
                a.x += p[0]; a.y += p[1]; a.z += p[2]; a.w += p[3];
#else
                const float4 p = ((const float4 *) peer_row)[j];
                a.x += p.x; a.y += p.y; a.z += p.z; a.w += p.w;
#endif
            }
            ((float4 *) out_row)[j] = a;
        }
    }
}

// ---- Eager (host-wait) kernels: used on first uncaptured warmup pass (avoids rocBLAS lazy loader deadlock)
// and on large prefill chunks (> capture limit). Vectorized 16B nontemporal transfers.
template <bool use_fp16>
static __global__ void tp_publish_kernel(
        const float * __restrict__ self,
        uint32_t    * seq,
        void        * pay_raw,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_mine;
    if (tid == 0) {
        s_mine = ((volatile uint32_t *) seq)[self_idx * n_max + r] + 1;
    }
    __syncthreads();
    const uint32_t mine   = s_mine;
    const int      parity = (int) (mine & 1);

    const float * src_row = self + (size_t) row * n_embd;
    if constexpr (use_fp16) {
        half * my_pay = (half *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            const float4 a = ((const float4 *) src_row)[j * 2 + 0];
            const float4 b = ((const float4 *) src_row)[j * 2 + 1];
            half2 h0 = __floats2half2_rn(a.x, a.y);
            half2 h1 = __floats2half2_rn(a.z, a.w);
            half2 h2 = __floats2half2_rn(b.x, b.y);
            half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pack;
            pack.x = *(uint32_t *) &h0;
            pack.y = *(uint32_t *) &h1;
            pack.z = *(uint32_t *) &h2;
            pack.w = *(uint32_t *) &h3;
            ((uint4 *) my_pay)[j] = pack;
        }
    } else {
        float * my_pay = (float *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            ((float4 *) my_pay)[j] = ((const float4 *) src_row)[j];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
#if defined(GGML_USE_HIP)
        __hip_atomic_store(&seq[self_idx * n_max + r], mine, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        ((volatile uint32_t *) seq)[self_idx * n_max + r] = mine;
        __threadfence_system();
#endif
    }
}

template <bool use_fp16>
static __global__ void tp_add_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        const uint32_t * seq,
        const void     * pay_raw,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx,
        const int ok) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;
    const float * src_row = self + (size_t) row * n_embd;
    float       * out_row = dst  + (size_t) row * n_embd;
    if (!ok) {
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            ((float4 *) out_row)[j] = ((const float4 *) src_row)[j];
        }
        return;
    }
    const uint32_t mine   = ((const volatile uint32_t *) seq)[self_idx * n_max + r];
    const int      parity = (int) (mine & 1);
    if constexpr (use_fp16) {
        const half * peer_pay = (const half *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
#if defined(GGML_USE_HIP)
            const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_pay) + j);
            uint4 pack = {v[0], v[1], v[2], v[3]};
#else
            const uint4 pack = ((const uint4 *) peer_pay)[j];
#endif
            half2 h0, h1, h2, h3;
            *(uint32_t *) &h0 = pack.x;
            *(uint32_t *) &h1 = pack.y;
            *(uint32_t *) &h2 = pack.z;
            *(uint32_t *) &h3 = pack.w;
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            float4 a = ((const float4 *) src_row)[j * 2 + 0];
            float4 b = ((const float4 *) src_row)[j * 2 + 1];
            a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
            b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            ((float4 *) out_row)[j * 2 + 0] = a;
            ((float4 *) out_row)[j * 2 + 1] = b;
        }
    } else {
        const float * peer_pay = (const float *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
#if defined(GGML_USE_HIP)
            const tp_f32x4 a = ((const tp_f32x4 *) src_row)[j];
            const tp_f32x4 b = __builtin_nontemporal_load(((const tp_f32x4 *) peer_pay) + j);
            ((tp_f32x4 *) out_row)[j] = a + b;
#else
            const float4 a = ((const float4 *) src_row)[j];
            const float4 b = ((const float4 *) peer_pay)[j];
            ((float4 *) out_row)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
#endif
        }
    }
}

// ---- Fused capture-safe GPU-spin kernel: runs inside captured HIP/CUDA graphs (zero host sync).
// All Tensile/rocBLAS modules were pre-loaded during eager warmup before capture.
static __device__ __forceinline__ uint64_t tp_gpu_clock() {
#if defined(GGML_USE_HIP)
    return (uint64_t) wall_clock64();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return (uint64_t) t;
#endif
}

template <bool use_fp16, bool record_time>
static __global__ void tp_exchange_spin_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        uint32_t    * seq,
        void        * pay_raw,
        tp_hdr      * hdr,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx,
        const uint64_t wait_ticks) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;

    uint64_t t_start = 0, t_after_write = 0, t_after_spin = 0;
    if constexpr (record_time) {
        if (tid == 0 && r == 0) {
            t_start = tp_gpu_clock();
        }
    }

    __shared__ uint32_t s_mine;
    __shared__ int      s_ok;
    if (tid == 0) {
#if defined(GGML_USE_HIP)
        s_mine = __hip_atomic_load(&seq[self_idx * n_max + r], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
#else
        s_mine = ((volatile uint32_t *) seq)[self_idx * n_max + r] + 1;
#endif
        s_ok   = 1;
    }
    __syncthreads();
    const uint32_t mine   = s_mine;
    const int      parity = (int) (mine & 1);

    const float * src_row = self + (size_t) row * n_embd;
    if constexpr (use_fp16) {
        half * my_pay = (half *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            const float4 a = ((const float4 *) src_row)[j * 2 + 0];
            const float4 b = ((const float4 *) src_row)[j * 2 + 1];
            half2 h0 = __floats2half2_rn(a.x, a.y);
            half2 h1 = __floats2half2_rn(a.z, a.w);
            half2 h2 = __floats2half2_rn(b.x, b.y);
            half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pack;
            pack.x = *(uint32_t *) &h0;
            pack.y = *(uint32_t *) &h1;
            pack.z = *(uint32_t *) &h2;
            pack.w = *(uint32_t *) &h3;
            ((uint4 *) my_pay)[j] = pack;
        }
    } else {
        float * my_pay = (float *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            ((float4 *) my_pay)[j] = ((const float4 *) src_row)[j];
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
#if defined(GGML_USE_HIP)
        __hip_atomic_store(&seq[self_idx * n_max + r], mine, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        ((volatile uint32_t *) seq)[self_idx * n_max + r] = mine;
        __threadfence_system();
#endif
        if constexpr (record_time) {
            if (r == 0) {
                t_after_write = tp_gpu_clock();
            }
        }
        uint32_t * peer_seq_p = &seq[(1 - self_idx) * n_max + r];
        const uint64_t t0 = tp_gpu_clock();
        uint32_t peer = 0;
        uint32_t iters = 0;
#if defined(GGML_USE_HIP)
        if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_ok = 0;
        }
#else
        if (*(volatile uint32_t *) &hdr->err != 0u) {
            s_ok = 0;
        }
#endif
        while (s_ok) {
#if defined(GGML_USE_HIP)
            peer = __hip_atomic_load(peer_seq_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            peer = *(volatile uint32_t *) peer_seq_p;
#endif
            if ((int32_t) (peer - mine) >= 0) {
                break;
            }
            if ((++iters & 15u) == 0u) {
#if defined(GGML_USE_HIP)
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
#else
                if (*(volatile uint32_t *) &hdr->err != 0u) {
                    s_ok = 0;
                    break;
                }
#endif
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = row;
                        hdr->mine = mine;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
#if defined(GGML_USE_HIP)
            __builtin_amdgcn_s_sleep(1);
#endif
        }
        __threadfence_system();
        if constexpr (record_time) {
            if (r == 0) {
                t_after_spin = tp_gpu_clock();
            }
        }
    }
    __syncthreads();

    float * out_row = dst + (size_t) row * n_embd;
    const int ok = s_ok;
    if constexpr (use_fp16) {
        const half * peer_pay = (const half *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            float4 a = ((const float4 *) src_row)[j * 2 + 0];
            float4 b = ((const float4 *) src_row)[j * 2 + 1];
            if (ok) {
#if defined(GGML_USE_HIP)
                const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_pay) + j);
                uint4 pack = {v[0], v[1], v[2], v[3]};
#else
                const uint4 pack = ((const uint4 *) peer_pay)[j];
#endif
                half2 h0, h1, h2, h3;
                *(uint32_t *) &h0 = pack.x;
                *(uint32_t *) &h1 = pack.y;
                *(uint32_t *) &h2 = pack.z;
                *(uint32_t *) &h3 = pack.w;
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2);
                const float2 f3 = __half22float2(h3);
                a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            }
            ((float4 *) out_row)[j * 2 + 0] = a;
            ((float4 *) out_row)[j * 2 + 1] = b;
        }
    } else {
        const float * peer_pay = (const float *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
#if defined(GGML_USE_HIP)
            tp_f32x4 a = ((const tp_f32x4 *) src_row)[j];
            if (ok) {
                a += __builtin_nontemporal_load(((const tp_f32x4 *) peer_pay) + j);
            }
            ((tp_f32x4 *) out_row)[j] = a;
#else
            float4 a = ((const float4 *) src_row)[j];
            if (ok) {
                const float4 b = ((const float4 *) peer_pay)[j];
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            }
            ((float4 *) out_row)[j] = a;
#endif
        }
    }
    if constexpr (record_time) {
        __syncthreads();
        if (tid == 0 && r == 0) {
            const uint64_t t_end = tp_gpu_clock();
            atomicAdd(&hdr->spin_write_ticks[self_idx], (unsigned long long) (t_after_write - t_start));
            atomicAdd(&hdr->spin_wait_ticks[self_idx],  (unsigned long long) (t_after_spin  - t_after_write));
            atomicAdd(&hdr->spin_add_ticks[self_idx],   (unsigned long long) (t_end         - t_after_spin));
            atomicAdd(&hdr->spin_total_ticks[self_idx], (unsigned long long) (t_end         - t_start));
            atomicAdd(&hdr->spin_count[self_idx],       1ull);
        }
    }
}

// F2.3: Vectorized 8-lane/block (float4 load, 32-bit packed q8 store) Q8_0 prefill quantizer
static __global__ void tp_f32_to_q8_0_kernel(
        const float * __restrict__ src,
        void        * __restrict__ dst_raw,
        const int n_embd,
        const int scales_bytes) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int n_grps = blockDim.x >> 3;
    const int nb_row = n_embd >> 5;

    const float4 * srow4 = (const float4 *) (src + (size_t) r * n_embd);
    half         * dout  = (half *) dst_raw + (size_t) r * nb_row;
    uint32_t     * qout4 = (uint32_t *) ((char *) dst_raw + scales_bytes + (size_t) r * n_embd);

    for (int b = grp; b < nb_row; b += n_grps) {
        const float4 v = srow4[b * 8 + sub];
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = warp_reduce_max<8>(amax);
        const float d  = amax / 127.0f;
        const float id = amax == 0.0f ? 0.0f : 127.0f / amax;
        if (sub == 0) {
            dout[b] = __float2half(d);
        }
        const uint32_t q0 = (uint8_t) (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v.x * id));
        const uint32_t q1 = (uint8_t) (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v.y * id));
        const uint32_t q2 = (uint8_t) (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v.z * id));
        const uint32_t q3 = (uint8_t) (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v.w * id));
        qout4[b * 8 + sub] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

// F2.3: Vectorized 8-lane/block (float4 load/store, 32-bit packed q8 load) Q8_0 prefill adder
static __global__ void tp_eager_add_q8_0_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        const void  * __restrict__ q8_in,
        const int n_embd,
        const int scales_bytes,
        const int row0,
        const int ok) {
    const int r = blockIdx.x;
    const int row = row0 + r;
    const float * srow = self + (size_t) row * n_embd;
    float       * orow = dst  + (size_t) row * n_embd;
    if (!ok) {
        const int n4 = n_embd >> 2;
        for (int j = threadIdx.x; j < n4; j += blockDim.x) {
            ((float4 *) orow)[j] = ((const float4 *) srow)[j];
        }
        return;
    }
    const int tid = threadIdx.x;
    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int n_grps = blockDim.x >> 3;
    const int nb_row = n_embd >> 5;

    const half     * din  = (const half *) q8_in + (size_t) r * nb_row;
    const uint32_t * qin4 = (const uint32_t *) ((const char *) q8_in + scales_bytes + (size_t) r * n_embd);
    const float4   * s4p  = (const float4 *) srow;
    float4         * o4p  = (float4 *) orow;

    for (int b = grp; b < nb_row; b += n_grps) {
        const float scale = __half2float(din[b]);
        const int idx4 = b * 8 + sub;
        const uint32_t q4 = qin4[idx4];
        const float4 s4 = s4p[idx4];
        float4 o4;
        o4.x = s4.x + scale * (float) (int8_t) (q4      );
        o4.y = s4.y + scale * (float) (int8_t) (q4 >>  8);
        o4.z = s4.z + scale * (float) (int8_t) (q4 >> 16);
        o4.w = s4.w + scale * (float) (int8_t) (q4 >> 24);
        o4p[idx4] = o4;
    }
}

template <bool use_fp16, bool record_time, int MAX_CHUNK>
static __global__ void tp_exchange_spin_1blk_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        uint32_t    * seq,
        void        * pay_raw,
        tp_hdr      * hdr,
        const int n_embd,
        const int n_tokens,
        const int n_max,
        const int self_idx,
        const uint64_t wait_ticks) {
    const int tid = threadIdx.x;
    const int n_tot = n_tokens * n_embd;

    uint64_t t_start = 0, t_after_write = 0, t_after_spin = 0;
    if constexpr (record_time) {
        if (tid == 0) {
            t_start = tp_gpu_clock();
        }
    }

    __shared__ uint32_t s_mine[32];
    __shared__ int      s_ok;
    if (tid < n_tokens) {
#if defined(GGML_USE_HIP)
        s_mine[tid] = __hip_atomic_load(&seq[self_idx * n_max + tid], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
#else
        s_mine[tid] = ((volatile uint32_t *) seq)[self_idx * n_max + tid] + 1;
#endif
    }
    if (tid == 0) {
        s_ok = 1;
    }
    __syncthreads();

    float4 reg_a[MAX_CHUNK];
    float4 reg_b[MAX_CHUNK];

    if constexpr (use_fp16) {
        const int n8_row = n_embd >> 3;
        const int n8     = n_tot >> 3;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n8) {
                const int row    = j / n8_row;
                const int col    = j - row * n8_row;
                const int parity = (int) (s_mine[row] & 1u);
                half * my_pay_row = (half *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + row) * n_embd;
                const float4 a = ((const float4 *) self)[j * 2 + 0];
                const float4 b = ((const float4 *) self)[j * 2 + 1];
                reg_a[k] = a;
                reg_b[k] = b;
                half2 h0 = __floats2half2_rn(a.x, a.y);
                half2 h1 = __floats2half2_rn(a.z, a.w);
                half2 h2 = __floats2half2_rn(b.x, b.y);
                half2 h3 = __floats2half2_rn(b.z, b.w);
                uint4 pack;
                pack.x = *(uint32_t *) &h0;
                pack.y = *(uint32_t *) &h1;
                pack.z = *(uint32_t *) &h2;
                pack.w = *(uint32_t *) &h3;
                ((uint4 *) my_pay_row)[col] = pack;
            }
        }
    } else {
        const int n4_row = n_embd >> 2;
        const int n4     = n_tot >> 2;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n4) {
                const int row    = j / n4_row;
                const int col    = j - row * n4_row;
                const int parity = (int) (s_mine[row] & 1u);
                float * my_pay_row = (float *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + row) * n_embd;
                const float4 a = ((const float4 *) self)[j];
                reg_a[k] = a;
                ((float4 *) my_pay_row)[col] = a;
            }
        }
    }
    __threadfence_system();
    __syncthreads();

    // F2.3 (2P.4b): publish all per-row seq flags (1 cache line, compatible with qwen4_hc_tp_stage),
    // then spin with ONLY tid == 0 (cuts system-scope PCIe acquire polling traffic by n_tokens x).
    if (tid < n_tokens) {
        const uint32_t mine_r = s_mine[tid];
        uint32_t * my_seq_r   = &seq[self_idx * n_max + tid];
#if defined(GGML_USE_HIP)
        __hip_atomic_store(my_seq_r, mine_r, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        *(volatile uint32_t *) my_seq_r = mine_r;
#endif
    }
#if !defined(GGML_USE_HIP)
    if (tid == 0) {
        __threadfence_system();
    }
#endif
    if (tid == 0) {
        if constexpr (record_time) {
            t_after_write = tp_gpu_clock();
        }
        const uint64_t t0 = tp_gpu_clock();
        uint32_t iters = 0;
        int next_r = 0;
#if defined(GGML_USE_HIP)
        if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_ok = 0;
        }
#else
        if (*(volatile uint32_t *) &hdr->err != 0u) {
            s_ok = 0;
        }
#endif
        while (s_ok && next_r < n_tokens) {
            uint32_t * peer_seq_r = &seq[(1 - self_idx) * n_max + next_r];
            const uint32_t mine_r = s_mine[next_r];
#if defined(GGML_USE_HIP)
            const uint32_t peer = __hip_atomic_load(peer_seq_r, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            const uint32_t peer = *(volatile uint32_t *) peer_seq_r;
#endif
            if ((int32_t) (peer - mine_r) >= 0) {
                ++next_r;
                continue;
            }
            if ((++iters & 15u) == 0u) {
#if defined(GGML_USE_HIP)
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
#else
                if (*(volatile uint32_t *) &hdr->err != 0u) {
                    s_ok = 0;
                    break;
                }
#endif
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = next_r;
                        hdr->mine = mine_r;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
#if defined(GGML_USE_HIP)
            __builtin_amdgcn_s_sleep(1);
#endif
        }
    }
    __syncthreads();
    if constexpr (record_time) {
        if (tid == 0) {
            t_after_spin = tp_gpu_clock();
        }
    }

    const int ok = s_ok;
    if constexpr (use_fp16) {
        const int n8_row = n_embd >> 3;
        const int n8     = n_tot >> 3;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n8) {
                float4 a = reg_a[k];
                float4 b = reg_b[k];
                if (ok) {
                    const int row    = j / n8_row;
                    const int col    = j - row * n8_row;
                    const int parity = (int) (s_mine[row] & 1u);
                    const half * peer_pay_row = (const half *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + row) * n_embd;
#if defined(GGML_USE_HIP)
                    const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_pay_row) + col);
                    uint4 pack = {v[0], v[1], v[2], v[3]};
#else
                    const uint4 pack = ((const uint4 *) peer_pay_row)[col];
#endif
                    half2 h0, h1, h2, h3;
                    *(uint32_t *) &h0 = pack.x;
                    *(uint32_t *) &h1 = pack.y;
                    *(uint32_t *) &h2 = pack.z;
                    *(uint32_t *) &h3 = pack.w;
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    const float2 f2 = __half22float2(h2);
                    const float2 f3 = __half22float2(h3);
                    a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                    b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
                }
                ((float4 *) dst)[j * 2 + 0] = a;
                ((float4 *) dst)[j * 2 + 1] = b;
            }
        }
    } else {
        const int n4_row = n_embd >> 2;
        const int n4     = n_tot >> 2;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n4) {
                float4 a = reg_a[k];
                if (ok) {
                    const int row    = j / n4_row;
                    const int col    = j - row * n4_row;
                    const int parity = (int) (s_mine[row] & 1u);
                    const float * peer_pay_row = (const float *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + row) * n_embd;
#if defined(GGML_USE_HIP)
                    const tp_f32x4 p = __builtin_nontemporal_load(((const tp_f32x4 *) peer_pay_row) + col);
                    a.x += p[0]; a.y += p[1]; a.z += p[2]; a.w += p[3];
#else
                    const float4 p = ((const float4 *) peer_pay_row)[col];
                    a.x += p.x; a.y += p.y; a.z += p.z; a.w += p.w;
#endif
                }
                ((float4 *) dst)[j] = a;
            }
        }
    }
    if constexpr (record_time) {
        __syncthreads();
        if (tid == 0) {
            const uint64_t t_end = tp_gpu_clock();
            atomicAdd(&hdr->spin_write_ticks[self_idx], (unsigned long long) (t_after_write - t_start));
            atomicAdd(&hdr->spin_wait_ticks[self_idx],  (unsigned long long) (t_after_spin  - t_after_write));
            atomicAdd(&hdr->spin_add_ticks[self_idx],   (unsigned long long) (t_end         - t_after_spin));
            atomicAdd(&hdr->spin_total_ticks[self_idx], (unsigned long long) (t_end         - t_start));
            atomicAdd(&hdr->spin_count[self_idx],       1ull);
        }
    }
}

// Tier 3.3b (GGML_TP_DECODE_Q8=1): the decode/verification exchange with a Q8_0 payload instead of FP16. Same
// protocol as tp_exchange_spin_1blk_kernel (per-row sequence flags, two parities), so the flags stay compatible.
// A row's slot (2*n_embd bytes, the FP16 layout) holds n_embd int8 values, then n_embd/32 half scales.
// Thread j owns 8 consecutive values; the 4 threads of a 32-value block sit in one wave (rows are 320 threads,
// a multiple of the wave), so the block's max is a 4-lane reduction. Each rank adds its own exact partial to the
// peer's dequantized one, as the FP16 path does.
// PHASE 0: publish, spin, add (captured graphs); 1: publish only, 2: add only (the eager path waits on the host in
// between, ok_in = the wait's result), so an eager rank and a capturing rank use the same payload format.
template <bool record_time, int MAX_CHUNK, int PHASE = 0>
static __global__ void tp_exchange_spin_1blk_q8_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        uint32_t    * seq,
        void        * pay_raw,
        tp_hdr      * hdr,
        const int n_embd,
        const int n_tokens,
        const int n_max,
        const int self_idx,
        const uint64_t wait_ticks,
        const int ok_in = 1) {
    const int tid    = threadIdx.x;
    const int lane   = tid % WARP_SIZE;
    const int n8_row = n_embd >> 3;
    const int n8     = (n_tokens * n_embd) >> 3;

    uint64_t t_start = 0, t_after_write = 0, t_after_spin = 0;
    if constexpr (record_time) {
        if (tid == 0) {
            t_start = tp_gpu_clock();
        }
    }

    __shared__ uint32_t s_mine[32];
    __shared__ int      s_ok;
    if (tid < n_tokens) {
#if defined(GGML_USE_HIP)
        s_mine[tid] = __hip_atomic_load(&seq[self_idx * n_max + tid], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + (PHASE == 2 ? 0u : 1u);
#else
        s_mine[tid] = ((volatile uint32_t *) seq)[self_idx * n_max + tid] + (PHASE == 2 ? 0u : 1u);
#endif
    }
    if (tid == 0) {
        s_ok = PHASE == 2 ? ok_in : 1;
    }
    __syncthreads();

    float4 reg_a[MAX_CHUNK];
    float4 reg_b[MAX_CHUNK];

#pragma unroll
    for (int k = 0; k < MAX_CHUNK; ++k) {
        const int j = tid + k * 1024;
        if (PHASE != 2 && j < n8) {   // whole waves: n8 is a multiple of n8_row, itself a multiple of the wave
            const int row    = j / n8_row;
            const int col    = j - row * n8_row;
            const int parity = (int) (s_mine[row] & 1u);
            int8_t * my_row  = (int8_t *) ((half *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + row) * n_embd);
            half   * my_d    = (half *) (my_row + n_embd);
            const float4 a = ((const float4 *) self)[j * 2 + 0];
            const float4 b = ((const float4 *) self)[j * 2 + 1];
            reg_a[k] = a;
            reg_b[k] = b;
            float amax = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                               fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
            amax = warp_reduce_max<4>(amax);
            const float d   = amax / 127.0f;
            const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            const uint32_t lo = ((uint32_t) (uint8_t) (int8_t) __float2int_rn(a.x * inv))       |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(a.y * inv) << 8)  |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(a.z * inv) << 16) |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(a.w * inv) << 24);
            const uint32_t hi = ((uint32_t) (uint8_t) (int8_t) __float2int_rn(b.x * inv))       |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(b.y * inv) << 8)  |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(b.z * inv) << 16) |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(b.w * inv) << 24);
            ((uint2 *) my_row)[col] = make_uint2(lo, hi);
            // the wave's 8 scales from lanes 0, 4, .., 28, written by lanes 0 .. 7 (16 contiguous bytes)
            const float dw = __shfl_sync(0xffffffff, d, (lane & 7) * 4, WARP_SIZE);
            if (lane < 8) {
                my_d[(col - (lane & 31) + lane * 4) >> 2] = __float2half(dw);
            }
        }
    }
    if constexpr (PHASE != 2) {
        __threadfence_system();
    }
    __syncthreads();

    if (PHASE != 2 && tid < n_tokens) {
        const uint32_t mine_r = s_mine[tid];
        uint32_t * my_seq_r   = &seq[self_idx * n_max + tid];
#if defined(GGML_USE_HIP)
        __hip_atomic_store(my_seq_r, mine_r, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        *(volatile uint32_t *) my_seq_r = mine_r;
#endif
    }
#if !defined(GGML_USE_HIP)
    if (PHASE != 2 && tid == 0) {
        __threadfence_system();
    }
#endif
    if (PHASE != 2 && tid == 0) {
        if constexpr (record_time) {
            t_after_write = tp_gpu_clock();
        }
        const uint64_t t0 = tp_gpu_clock();
        uint32_t iters = 0;
        int next_r = 0;
        if (PHASE == 0) {
#if defined(GGML_USE_HIP)
            if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                s_ok = 0;
            }
#else
            if (*(volatile uint32_t *) &hdr->err != 0u) {
                s_ok = 0;
            }
#endif
        }
        while (PHASE == 0 && s_ok && next_r < n_tokens) {
            uint32_t * peer_seq_r = &seq[(1 - self_idx) * n_max + next_r];
            const uint32_t mine_r = s_mine[next_r];
#if defined(GGML_USE_HIP)
            const uint32_t peer = __hip_atomic_load(peer_seq_r, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            const uint32_t peer = *(volatile uint32_t *) peer_seq_r;
#endif
            if ((int32_t) (peer - mine_r) >= 0) {
                ++next_r;
                continue;
            }
            if ((++iters & 15u) == 0u) {
#if defined(GGML_USE_HIP)
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
#else
                if (*(volatile uint32_t *) &hdr->err != 0u) {
                    s_ok = 0;
                    break;
                }
#endif
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = next_r;
                        hdr->mine = mine_r;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
#if defined(GGML_USE_HIP)
            __builtin_amdgcn_s_sleep(1);
#endif
        }
    }
    __syncthreads();
    if constexpr (record_time) {
        if (tid == 0) {
            t_after_spin = tp_gpu_clock();
        }
    }

    const int ok = s_ok;
#pragma unroll
    for (int k = 0; k < MAX_CHUNK; ++k) {
        const int j = tid + k * 1024;
        if (PHASE != 1 && j < n8) {
            float4 a, b;
            if constexpr (PHASE == 2) {
                a = ((const float4 *) self)[j * 2 + 0];
                b = ((const float4 *) self)[j * 2 + 1];
            } else {
                a = reg_a[k];
                b = reg_b[k];
            }
            if (ok) {
                const int row    = j / n8_row;
                const int col    = j - row * n8_row;
                const int parity = (int) (s_mine[row] & 1u);
                const int8_t * peer_row = (const int8_t *) ((const half *) pay_raw +
                        ((size_t) ((1 - self_idx) * 2 + parity) * n_max + row) * n_embd);
                const half * peer_d = (const half *) (peer_row + n_embd);
#if defined(GGML_USE_HIP)
                typedef uint32_t tp_u32x2 __attribute__((ext_vector_type(2)));
                const tp_u32x2 qv = __builtin_nontemporal_load(((const tp_u32x2 *) peer_row) + col);
                const uint2 q = make_uint2(qv[0], qv[1]);
                const uint16_t dbits = __builtin_nontemporal_load(((const uint16_t *) peer_d) + (col >> 2));
                half dh;
                memcpy(&dh, &dbits, sizeof(dh));
                const float d = __half2float(dh);
#else
                const uint2 q = ((const uint2 *) peer_row)[col];
                const float d = __half2float(peer_d[col >> 2]);
#endif
                a.x += d * (float) (int8_t) (q.x);
                a.y += d * (float) (int8_t) (q.x >> 8);
                a.z += d * (float) (int8_t) (q.x >> 16);
                a.w += d * (float) (int8_t) (q.x >> 24);
                b.x += d * (float) (int8_t) (q.y);
                b.y += d * (float) (int8_t) (q.y >> 8);
                b.z += d * (float) (int8_t) (q.y >> 16);
                b.w += d * (float) (int8_t) (q.y >> 24);
            }
            ((float4 *) dst)[j * 2 + 0] = a;
            ((float4 *) dst)[j * 2 + 1] = b;
        }
    }
    if constexpr (record_time) {
        __syncthreads();
        if (tid == 0) {
            const uint64_t t_end = tp_gpu_clock();
            atomicAdd(&hdr->spin_write_ticks[self_idx], (unsigned long long) (t_after_write - t_start));
            atomicAdd(&hdr->spin_wait_ticks[self_idx],  (unsigned long long) (t_after_spin  - t_after_write));
            atomicAdd(&hdr->spin_add_ticks[self_idx],   (unsigned long long) (t_end         - t_after_spin));
            atomicAdd(&hdr->spin_total_ticks[self_idx], (unsigned long long) (t_end         - t_start));
            atomicAdd(&hdr->spin_count[self_idx],       1ull);
        }
    }
}

bool ggml_cuda_tp_fusable(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, ggml_cuda_tp_xargs * out) {
    static const bool fuse_on = !getenv("GGML_TP_FUSE_K1") || atoi(getenv("GGML_TP_FUSE_K1")) != 0;
    if (!fuse_on || !g_tp_mem || dst->op != GGML_OP_TP_ADD_PEER) {
        return false;
    }
    const ggml_tensor * self = dst->src[0];
    const int32_t self_idx = ggml_get_op_params_i32(dst, 0);
    const int n_embd   = (int) self->ne[0];
    const int n_tokens = (int) ggml_nrows(self);
    static const bool fp16_all   = getenv("GGML_TP_FP16") && atoi(getenv("GGML_TP_FP16")) != 0;
    static const bool dec_q8     = getenv("GGML_TP_DECODE_Q8") && atoi(getenv("GGML_TP_DECODE_Q8")) != 0;
    static const bool one_blk    = !getenv("GGML_TP_SPIN_1BLK") || atoi(getenv("GGML_TP_SPIN_1BLK")) != 0;
    static const bool force_spin = getenv("GGML_TP_FORCE_SPIN") && atoi(getenv("GGML_TP_FORCE_SPIN")) != 0;
    static const uint64_t spin_cap_ms = getenv("GGML_TP_SPIN_CAP_MS") ? (uint64_t) atoll(getenv("GGML_TP_SPIN_CAP_MS")) : 15000ull;
    if (self->type != GGML_TYPE_F32 || !ggml_is_contiguous(self) || (self_idx != 0 && self_idx != 1) ||
            n_embd <= 0 || n_embd > g_tp_n_embd || n_tokens < 1 || n_tokens > 32 || n_tokens > g_tp_n_max ||
            !fp16_all || dec_q8 || !one_blk || g_tp_pay == nullptr) {
        return false;
    }
    bool is_capturing = false;
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    is_capturing = hipStreamIsCapturing(ctx.stream(), &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    is_capturing = cudaStreamIsCapturing(ctx.stream(), &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone;
#endif
    if (!is_capturing && !force_spin) {
        return false;   // the eager form waits on the host
    }
    g_tp_rank_dev[self_idx].store(ctx.device, std::memory_order_relaxed);
    out->self       = (const float *) self->data;
    out->dst        = (float *) dst->data;
    out->seq        = tp_seq_ptr();
    out->pay        = g_tp_pay;
    out->hdr        = (uint32_t *) tp_hdr_ptr();
    out->n_max      = (int) g_tp_n_max;
    out->self_idx   = self_idx;
    out->wait_ticks = std::min<uint64_t>(tp_timeout_ms(), spin_cap_ms) * tp_wall_clock_khz(ctx.device);
    return true;
}

void ggml_cuda_op_tp_add_peer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * self = dst->src[0];

    const int32_t self_idx = ggml_get_op_params_i32(dst, 0);
    const int n_embd   = (int) self->ne[0];
    const int n_tokens = (int) ggml_nrows(self);

    GGML_ASSERT(self->type == GGML_TYPE_F32 && ggml_is_contiguous(self));
    GGML_ASSERT(self_idx == 0 || self_idx == 1);
    GGML_ASSERT(g_tp_mem && "ggml_backend_cuda_tp_init was not called");
    GGML_ASSERT(n_embd <= g_tp_n_embd);
    GGML_ASSERT(n_embd % 8 == 0);

    if (n_tokens == 0 || n_embd == 0) {
        return;
    }

    const float * self_d = (const float *) self->data;
    float       * dst_d  = (float *) dst->data;
    uint32_t    * seq    = tp_seq_ptr();
    void        * pay    = (void *) tp_pay_ptr();
    tp_hdr      * hdr    = tp_hdr_ptr();

    static const bool fp16_all   = getenv("GGML_TP_FP16") && atoi(getenv("GGML_TP_FP16")) != 0;
    static const bool fp16_pre   = !getenv("GGML_TP_PREFILL_FP16") || atoi(getenv("GGML_TP_PREFILL_FP16")) != 0;
    const bool use_fp16          = fp16_all || (fp16_pre && n_tokens > 32);
    static const bool force_spin = getenv("GGML_TP_FORCE_SPIN") && atoi(getenv("GGML_TP_FORCE_SPIN")) != 0;
    const bool time_on           = tp_time_enabled();
    const uint64_t timeout_ms    = tp_timeout_ms();

    bool is_capturing = false;
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(ctx.stream(), &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) {
        is_capturing = true;
    }
#else
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        is_capturing = true;
    }
#endif

    // Capture path (or GGML_TP_FORCE_SPIN=1 for small decode batches): single fused GPU-spin kernel.
    // All Tensile/rocBLAS modules were pre-loaded during the eager warmup pass.
    if ((is_capturing || force_spin) && n_tokens <= 32 && n_tokens <= (int) g_tp_n_max) {
        g_tp_rank_dev[self_idx].store(ctx.device, std::memory_order_relaxed);
        static const bool one_blk = !getenv("GGML_TP_SPIN_1BLK") || atoi(getenv("GGML_TP_SPIN_1BLK")) != 0;
        // GGML_TP_SPIN_CAP_MS (diagnostic): the cap of a GPU-side wait (15 s), raised to keep a hang in place for a debugger
        static const uint64_t spin_cap_ms = getenv("GGML_TP_SPIN_CAP_MS") ? (uint64_t) atoll(getenv("GGML_TP_SPIN_CAP_MS")) : 15000ull;
        const uint64_t wait_ticks = std::min<uint64_t>(timeout_ms, spin_cap_ms) * tp_wall_clock_khz(ctx.device);
        const int n_tot = n_tokens * n_embd;
        const int max_chunks_1blk = use_fp16 ? ((n_tot / 8 + 1023) / 1024) : ((n_tot / 4 + 1023) / 1024);
        // GGML_TP_DECODE_Q8=1 (Tier 3.3b): Q8_0 payload (the same env on both ranks: the payload layouts differ)
        static const bool dec_q8 = getenv("GGML_TP_DECODE_Q8") && atoi(getenv("GGML_TP_DECODE_Q8")) != 0;
        const int max_chunks_q8 = (n_tot / 8 + 1023) / 1024;
        if (dec_q8 && one_blk && n_embd % 256 == 0 && max_chunks_q8 >= 1 && max_chunks_q8 <= 5 && pay == g_tp_pay) {
            auto launch_q8 = [&]<int MC>() {
                if (time_on) {
                    tp_exchange_spin_1blk_q8_kernel<true, MC><<<1, 1024, 0, ctx.stream()>>>(
                        self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                } else {
                    tp_exchange_spin_1blk_q8_kernel<false, MC><<<1, 1024, 0, ctx.stream()>>>(
                        self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                }
            };
            switch (max_chunks_q8) {
                case 1: launch_q8.template operator()<1>(); break;
                case 2: launch_q8.template operator()<2>(); break;
                case 3: launch_q8.template operator()<3>(); break;
                case 4: launch_q8.template operator()<4>(); break;
                default: launch_q8.template operator()<5>(); break;
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (one_blk && max_chunks_1blk >= 1 && max_chunks_1blk <= 5 && pay == g_tp_pay) {
            auto launch_1blk = [&]<int MC>() {
                if (use_fp16) {
                    if (time_on) {
                        tp_exchange_spin_1blk_kernel<true, true, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                    } else {
                        tp_exchange_spin_1blk_kernel<true, false, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                    }
                } else {
                    if (time_on) {
                        tp_exchange_spin_1blk_kernel<false, true, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                    } else {
                        tp_exchange_spin_1blk_kernel<false, false, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                    }
                }
            };
            switch (max_chunks_1blk) {
                case 1: launch_1blk.template operator()<1>(); break;
                case 2: launch_1blk.template operator()<2>(); break;
                case 3: launch_1blk.template operator()<3>(); break;
                case 4: launch_1blk.template operator()<4>(); break;
                default: launch_1blk.template operator()<5>(); break;
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        const int block = use_fp16 ? std::min(n_embd / 8, 256) : std::min(n_embd / 4, 256);
        if (use_fp16) {
            if (time_on) {
                tp_exchange_spin_kernel<true, true><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            } else {
                tp_exchange_spin_kernel<true, false><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            }
        } else {
            if (time_on) {
                tp_exchange_spin_kernel<false, true><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            } else {
                tp_exchange_spin_kernel<false, false><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Fast hardware-SDMA double-buffered path for large ring-prefill exchanges (n_tokens > 1024).
    // Hosted MoE only runs for n_tokens <= ~819 (rows <= 8191): keeping SDMA strictly above 1024
    // guarantees zero ROCr SDMA-ring ABBA deadlock with moe_cache_worker's H2D fill stream while
    // keeping both ranks 100% lockstep on the exact same exchange path.
    static const bool sdma_on      = !getenv("GGML_TP_PREFILL_SDMA") || atoi(getenv("GGML_TP_PREFILL_SDMA")) != 0;
    static const int  sdma_min_tok = getenv("GGML_TP_SDMA_MIN_TOK") ? atoi(getenv("GGML_TP_SDMA_MIN_TOK")) : 1024;
    static const bool q8_pre       = !getenv("GGML_TP_PREFILL_Q8") || atoi(getenv("GGML_TP_PREFILL_Q8")) != 0;
    static const bool pipe_pre     = !getenv("GGML_TP_PREFILL_PIPE") || atoi(getenv("GGML_TP_PREFILL_PIPE")) != 0;
    if (sdma_on && n_tokens > sdma_min_tok && !is_capturing) {
        const bool use_q8 = q8_pre && use_fp16 && (n_embd % 32 == 0);
        bool sdma_ok = false;
        {
            std::lock_guard<std::mutex> lk(g_tp_mu);
            sdma_ok = tp_eager_ensure_locked(ctx.device, self_idx, use_fp16, use_q8);
        }
        if (sdma_ok && use_q8) {
            const int n_chunks = (n_tokens + (int) g_tp_n_max - 1) / (int) g_tp_n_max;
            uint64_t chunk_mine[64];
            auto rows_of = [&](int c) {
                return std::min((int) g_tp_n_max, n_tokens - c * (int) g_tp_n_max);
            };
            auto start_d2h = [&](int c) {
                const int rows = rows_of(c);
                const int row0 = c * (int) g_tp_n_max;
                const uint64_t mine = ++g_tp_eager_local[self_idx];
                chunk_mine[c & 63] = mine;
                const int slot = (int) (mine & 3ull);
                const int buf  = c & 1;
                const int sbytes = (int) tp_q8_scales_bytes(rows, n_embd);
                const size_t tbytes = tp_q8_chunk_bytes(rows, n_embd);
                if (c >= 2) {
                    CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), g_tp_d2h_ev[self_idx][buf], 0));
                }
                tp_f32_to_q8_0_kernel<<<rows, 256, 0, ctx.stream()>>>(
                    self_d + (size_t) row0 * n_embd, g_tp_eager_q8_out[self_idx][buf], n_embd, sbytes);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventRecord(g_tp_quant_ev[self_idx][buf], ctx.stream()));
                CUDA_CHECK(cudaStreamWaitEvent(g_tp_d2h_stream[self_idx], g_tp_quant_ev[self_idx][buf], 0));
                CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_pay[self_idx][slot], g_tp_eager_q8_out[self_idx][buf],
                    tbytes, cudaMemcpyDeviceToHost, g_tp_d2h_stream[self_idx]));
                CUDA_CHECK(cudaEventRecord(g_tp_d2h_ev[self_idx][buf], g_tp_d2h_stream[self_idx]));
            };
            start_d2h(0);
            for (int c = 0; c < n_chunks; ++c) {
                const int rows = rows_of(c);
                const int row0 = c * (int) g_tp_n_max;
                const uint64_t mine = chunk_mine[c & 63];
                const int slot = (int) (mine & 3ull);
                const int buf  = c & 1;
                const int sbytes = (int) tp_q8_scales_bytes(rows, n_embd);
                const size_t tbytes = tp_q8_chunk_bytes(rows, n_embd);

                CUDA_CHECK(cudaEventSynchronize(g_tp_d2h_ev[self_idx][buf]));
                g_tp_eager_seq[self_idx].store(mine, std::memory_order_release);
                const uint64_t t0 = tp_now_ms();
                bool ok = true;
                while (g_tp_eager_seq[1 - self_idx].load(std::memory_order_acquire) < mine) {
                    if (__atomic_load_n(&tp_hdr_ptr()->err, __ATOMIC_ACQUIRE) != 0u) {
                        ok = false;
                        break;
                    }
                    if (tp_now_ms() - t0 > timeout_ms) {
                        ok = false;
                        tp_hdr * h = tp_hdr_ptr();
                        if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                            h->rank = self_idx; h->row = row0;
                            h->mine = (uint32_t) mine;
                            h->peer = (uint32_t) g_tp_eager_seq[1 - self_idx].load(std::memory_order_relaxed);
                        }
                        break;
                    }
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                }
                static const bool fulldup = !getenv("GGML_TP_PREFILL_FULLDUP") || atoi(getenv("GGML_TP_PREFILL_FULLDUP")) != 0;
                if (fulldup) {
                    // F2.3 (2P.4c): Kick off H2D(c) immediately on dedicated h2d_stream so it overlaps
                    // quant(c+1) on ctx.stream() AND D2H(c+1) on d2h_stream (full-duplex PCIe SDMA!).
                    if (ok) {
                        if (g_tp_add_ev_used[self_idx][buf]) {
                            CUDA_CHECK(cudaStreamWaitEvent(g_tp_h2d_stream[self_idx], g_tp_add_ev[self_idx][buf], 0));
                        }
                        CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_q8_in[self_idx][buf], g_tp_eager_pay[1 - self_idx][slot],
                            tbytes, cudaMemcpyHostToDevice, g_tp_h2d_stream[self_idx]));
                        CUDA_CHECK(cudaEventRecord(g_tp_h2d_ev[self_idx][buf], g_tp_h2d_stream[self_idx]));
                    }
                    if (pipe_pre && c + 1 < n_chunks) {
                        start_d2h(c + 1);
                    }
                    if (ok) {
                        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), g_tp_h2d_ev[self_idx][buf], 0));
                    }
                    tp_eager_add_q8_0_kernel<<<rows, 256, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_q8_in[self_idx][buf], n_embd, sbytes, row0, ok ? 1 : 0);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaEventRecord(g_tp_add_ev[self_idx][buf], ctx.stream()));
                    g_tp_add_ev_used[self_idx][buf] = true;
                    if (!pipe_pre && c + 1 < n_chunks) {
                        start_d2h(c + 1);
                    }
                } else {
                    if (pipe_pre && c + 1 < n_chunks) {
                        start_d2h(c + 1);
                    }
                    if (ok) {
                        CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_q8_in[self_idx][0], g_tp_eager_pay[1 - self_idx][slot],
                            tbytes, cudaMemcpyHostToDevice, ctx.stream()));
                    }
                    tp_eager_add_q8_0_kernel<<<rows, 256, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_q8_in[self_idx][0], n_embd, sbytes, row0, ok ? 1 : 0);
                    CUDA_CHECK(cudaGetLastError());
                    if (!pipe_pre && c + 1 < n_chunks) {
                        start_d2h(c + 1);
                    }
                }
            }
            // Synchronize dedicated prefill SDMA copy streams so ROCclr releases both hardware SDMA
            // engines back to the pool (avoiding starving moe_cache_worker's polled fill_stream onto
            // ROCr's shared copy ring on subsequent hosted MoE steps).
            static const bool fulldup_sync = !getenv("GGML_TP_PREFILL_FULLDUP") || atoi(getenv("GGML_TP_PREFILL_FULLDUP")) != 0;
            CUDA_CHECK(cudaStreamSynchronize(g_tp_d2h_stream[self_idx]));
            if (fulldup_sync) {
                CUDA_CHECK(cudaStreamSynchronize(g_tp_h2d_stream[self_idx]));
            }
            return;
        }
        if (sdma_ok) {
            const int block = use_fp16 ? std::min(n_embd / 8, 256) : std::min(n_embd / 4, 256);
            struct tp_sdma_acc {
                cudaEvent_t pub0 = nullptr, pub1 = nullptr, add0 = nullptr, add1 = nullptr;
                bool add_pending = false;
                double pub_us = 0, add_us = 0, wait_us = 0;
                int n = 0;
            };
            static tp_sdma_acc sacc[2];
            tp_sdma_acc * ta = time_on ? &sacc[self_idx] : nullptr;
            if (ta && !ta->pub0) {
                CUDA_CHECK(cudaEventCreateWithFlags(&ta->pub0, 0));
                CUDA_CHECK(cudaEventCreateWithFlags(&ta->pub1, 0));
                CUDA_CHECK(cudaEventCreateWithFlags(&ta->add0, 0));
                CUDA_CHECK(cudaEventCreateWithFlags(&ta->add1, 0));
            }
            static const int eager_stride = getenv("GGML_TP_TIME_N") ? std::max(1, atoi(getenv("GGML_TP_TIME_N"))) : 96;
            for (int row0 = 0; row0 < n_tokens; row0 += (int) g_tp_n_max) {
                const int rows = std::min((int) g_tp_n_max, n_tokens - row0);
                const uint64_t mine = ++g_tp_eager_local[self_idx];
                const int parity = (int) (mine & 3ull);
                if (ta) { CUDA_CHECK(cudaEventRecord(ta->pub0, ctx.stream())); }
                if (use_fp16) {
                    tp_f32_to_f16_kernel<<<rows, std::min(n_embd / 8, 256), 0, ctx.stream()>>>(
                        self_d + (size_t) row0 * n_embd, g_tp_eager_f16[self_idx], n_embd);
                    CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_pay[self_idx][parity], g_tp_eager_f16[self_idx],
                        (size_t) rows * n_embd * sizeof(half), cudaMemcpyDeviceToHost, ctx.stream()));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_pay[self_idx][parity], self_d + (size_t) row0 * n_embd,
                        (size_t) rows * n_embd * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
                }
                if (ta) { CUDA_CHECK(cudaEventRecord(ta->pub1, ctx.stream())); }
                if (!ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, ctx.device)) {
                    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                }
                if (ta) {
                    float ms = 0;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ta->pub0, ta->pub1));
                    ta->pub_us += (double) ms * 1000.0;
                    if (ta->add_pending) {
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ta->add0, ta->add1));
                        ta->add_us += (double) ms * 1000.0;
                        ta->add_pending = false;
                    }
                }
                g_tp_eager_seq[self_idx].store(mine, std::memory_order_release);
                const uint64_t t0 = tp_now_ms();
                const uint64_t wait_t0_us = ta ? tp_now_us() : 0;
                bool ok = true;
                while (g_tp_eager_seq[1 - self_idx].load(std::memory_order_acquire) < mine) {
                    if (__atomic_load_n(&tp_hdr_ptr()->err, __ATOMIC_ACQUIRE) != 0u) {
                        ok = false;
                        break;
                    }
                    if (tp_now_ms() - t0 > timeout_ms) {
                        ok = false;
                        tp_hdr * h = tp_hdr_ptr();
                        if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                            h->rank = self_idx; h->row = row0;
                            h->mine = (uint32_t) mine;
                            h->peer = (uint32_t) g_tp_eager_seq[1 - self_idx].load(std::memory_order_relaxed);
                        }
                        break;
                    }
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                }
                if (ta) { CUDA_CHECK(cudaEventRecord(ta->add0, ctx.stream())); }
                if (use_fp16) {
                    tp_eager_add_kernel<true><<<rows, block, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_dev[1 - self_idx][parity], n_embd, row0, ok ? 1 : 0);
                } else {
                    tp_eager_add_kernel<false><<<rows, block, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_dev[1 - self_idx][parity], n_embd, row0, ok ? 1 : 0);
                }
                CUDA_CHECK(cudaGetLastError());
                if (ta) {
                    CUDA_CHECK(cudaEventRecord(ta->add1, ctx.stream()));
                    ta->add_pending = true;
                    const uint64_t now_us = tp_now_us();
                    ta->wait_us += (double) now_us - (double) wait_t0_us;
                    ta->n += 1;
                    if (ta->n % eager_stride == 0) {
                        const double inv = 1.0 / (double) eager_stride;
                        fprintf(stderr, "tp sdma: rank %d  publish %.2f us, peer wait %.2f us, add %.2f us\n",
                                self_idx, ta->pub_us * inv, ta->wait_us * inv, ta->add_us * inv);
                        ta->pub_us = ta->add_us = ta->wait_us = 0;
                    }
                }
            }
            return;
        }
    }

    // GGML_TP_DECODE_Q8: the eager form of the Q8 exchange for the batches the captured path takes (same format)
    {
        static const bool dec_q8 = getenv("GGML_TP_DECODE_Q8") && atoi(getenv("GGML_TP_DECODE_Q8")) != 0;
        static const bool one_blk = !getenv("GGML_TP_SPIN_1BLK") || atoi(getenv("GGML_TP_SPIN_1BLK")) != 0;
        const int max_chunks_q8 = (n_tokens * n_embd / 8 + 1023) / 1024;
        if (dec_q8 && one_blk && n_tokens <= 32 && n_tokens <= (int) g_tp_n_max && n_embd % 256 == 0 &&
                max_chunks_q8 >= 1 && max_chunks_q8 <= 5 && pay == g_tp_pay) {
            auto launch_ph = [&]<int MC, int PH>(int ok_in) {
                tp_exchange_spin_1blk_q8_kernel<false, MC, PH><<<1, 1024, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, 0, ok_in);
            };
            auto launch = [&]<int PH>(int ok_in) {
                switch (max_chunks_q8) {
                    case 1: launch_ph.template operator()<1, PH>(ok_in); break;
                    case 2: launch_ph.template operator()<2, PH>(ok_in); break;
                    case 3: launch_ph.template operator()<3, PH>(ok_in); break;
                    case 4: launch_ph.template operator()<4, PH>(ok_in); break;
                    default: launch_ph.template operator()<5, PH>(ok_in); break;
                }
            };
            launch.template operator()<1>(1);
            CUDA_CHECK(cudaGetLastError());
            if (!ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, ctx.device)) {
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            }
            const uint64_t t0 = tp_now_ms();
            int bad = -1;
            uint32_t bad_mine = 0, bad_peer = 0;
            for (int r = 0; r < n_tokens && bad < 0; ++r) {
                const uint32_t mine = ((volatile uint32_t *) seq)[self_idx * (int) g_tp_n_max + r];
                uint32_t peer = __atomic_load_n(&seq[(1 - self_idx) * (int) g_tp_n_max + r], __ATOMIC_ACQUIRE);
                while ((int32_t) (peer - mine) < 0) {
                    if (tp_now_ms() - t0 > timeout_ms) {
                        bad = r; bad_mine = mine; bad_peer = peer;
                        break;
                    }
                    peer = __atomic_load_n(&seq[(1 - self_idx) * (int) g_tp_n_max + r], __ATOMIC_ACQUIRE);
                }
            }
            if (bad >= 0) {
                tp_hdr * h = tp_hdr_ptr();
                if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                    h->rank = self_idx; h->row = bad; h->mine = bad_mine; h->peer = bad_peer;
                }
            }
            launch.template operator()<2>(bad < 0 ? 1 : 0);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    // Eager / prefill fallback: deadlock-safe publish + host wait + add (vectorized 16B transfers).
    const int block = use_fp16 ? std::min(n_embd / 8, 256) : std::min(n_embd / 4, 256);
    struct tp_time_acc {
        cudaEvent_t pub0 = nullptr, pub1 = nullptr, add0 = nullptr, add1 = nullptr;
        bool add_pending = false;
        double pub_us = 0, add_us = 0, wait_us = 0;
        int n = 0;
    };
    static tp_time_acc acc[2];
    tp_time_acc * ta = time_on ? &acc[self_idx] : nullptr;
    if (ta && !ta->pub0) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ta->pub0, 0));
        CUDA_CHECK(cudaEventCreateWithFlags(&ta->pub1, 0));
        CUDA_CHECK(cudaEventCreateWithFlags(&ta->add0, 0));
        CUDA_CHECK(cudaEventCreateWithFlags(&ta->add1, 0));
    }
    static const int eager_stride = getenv("GGML_TP_TIME_N") ? std::max(1, atoi(getenv("GGML_TP_TIME_N"))) : 96;

    for (int row0 = 0; row0 < n_tokens; row0 += (int) g_tp_n_max) {
        const int rows = std::min((int) g_tp_n_max, n_tokens - row0);
        if (ta) {
            CUDA_CHECK(cudaEventRecord(ta->pub0, ctx.stream()));
        }
        if (use_fp16) {
            tp_publish_kernel<true><<<rows, block, 0, ctx.stream()>>>(self_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx);
        } else {
            tp_publish_kernel<false><<<rows, block, 0, ctx.stream()>>>(self_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx);
        }
        CUDA_CHECK(cudaGetLastError());
        if (ta) {
            CUDA_CHECK(cudaEventRecord(ta->pub1, ctx.stream()));
        }
        if (!ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, ctx.device)) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        }
        if (ta) {
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ta->pub0, ta->pub1));
            ta->pub_us += (double) ms * 1000.0;
            if (ta->add_pending) {
                CUDA_CHECK(cudaEventElapsedTime(&ms, ta->add0, ta->add1));
                ta->add_us += (double) ms * 1000.0;
                ta->add_pending = false;
            }
        }

        const uint64_t t0 = tp_now_ms();
        const uint64_t wait_t0_us = ta ? tp_now_us() : 0;
        int bad = -1;
        uint32_t bad_mine = 0, bad_peer = 0;
        for (int r = 0; r < rows; ++r) {
            const uint32_t mine = ((volatile uint32_t *) seq)[self_idx * (int) g_tp_n_max + r];
            uint32_t peer = __atomic_load_n(&seq[(1 - self_idx) * (int) g_tp_n_max + r], __ATOMIC_ACQUIRE);
            while ((int32_t) (peer - mine) < 0) {
                if (tp_now_ms() - t0 > timeout_ms) {
                    bad = row0 + r;
                    bad_mine = mine;
                    bad_peer = peer;
                    break;
                }
                peer = __atomic_load_n(&seq[(1 - self_idx) * (int) g_tp_n_max + r], __ATOMIC_ACQUIRE);
            }
            if (bad >= 0) {
                break;
            }
        }
        if (bad >= 0) {
            tp_hdr * h = tp_hdr_ptr();
            if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                h->rank = self_idx;
                h->row  = bad;
                h->mine = bad_mine;
                h->peer = bad_peer;
            }
        }
        if (ta) {
            CUDA_CHECK(cudaEventRecord(ta->add0, ctx.stream()));
        }
        if (use_fp16) {
            tp_add_kernel<true><<<rows, block, 0, ctx.stream()>>>(self_d, dst_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx, bad < 0);
        } else {
            tp_add_kernel<false><<<rows, block, 0, ctx.stream()>>>(self_d, dst_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx, bad < 0);
        }
        CUDA_CHECK(cudaGetLastError());
        if (ta) {
            CUDA_CHECK(cudaEventRecord(ta->add1, ctx.stream()));
            ta->add_pending = true;
            const uint64_t now_us = tp_now_us();
            ta->wait_us += (double) now_us - (double) wait_t0_us;
            ta->n += 1;
            if (ta->n % eager_stride == 0) {
                const double inv = 1.0 / (double) eager_stride;
                fprintf(stderr, "tp eager: rank %d  per exchange publish %.2f us, peer wait %.2f us, add %.2f us\n",
                        self_idx, ta->pub_us * inv, ta->wait_us * inv, ta->add_us * inv);
                ta->pub_us = ta->add_us = ta->wait_us = 0;
            }
        }
    }
}
