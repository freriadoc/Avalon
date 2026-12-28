#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/moe-cache.cuh"
#include "ggml-cuda/dflash2.cuh"
#include "../ggml-backend-moe-cache.h"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/fwht-gate-body.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mm-few.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/dense-kx.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/moe-kf.cuh"
#include "ggml-cuda/head-tiles.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/qwen4-hc.cuh"
#include "ggml-cuda/hc-tiles.cuh"
#include "ggml-cuda/gdn-head.cuh"
#include "ggml-cuda/gdn-block.cuh"
#include "ggml-cuda/q4g-tiles.cuh"
#include "ggml-cuda/dflash-screen.cuh"
#include "ggml-cuda/mk.cuh"
#include "ggml-cuda/gdn-wmma.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/gdn-ab.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/draw.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/dflash-conv.cuh"
#include "ggml-cuda/qsa-select.cuh"
#include "ggml-cuda/qsa-decode.cuh"
#include "ggml-cuda/win-attn.cuh"
#include "ggml-cuda/glob-attn.cuh"
#include "ggml-cuda/draft-attn.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/router-thin.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <utility>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_set>
#include <vector>
#if defined(GGML_USE_HIP) && !defined(_WIN32)
#include <dlfcn.h>
#endif

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

// HRX is the one libamdhip64 exporting hipHRXSetDeviceEventSink
bool ggml_cuda_runtime_is_hrx() {
#if defined(GGML_USE_HIP) && !defined(_WIN32)
    static const bool hrx = dlsym(RTLD_DEFAULT, "hipHRXSetDeviceEventSink") != nullptr;
    return hrx;
#else
    return false;
#endif
}

cudaError_t ggml_cuda_stream_create_copy(cudaStream_t * stream, unsigned int flags, bool * transfer, bool own_queue) {
    if (transfer) {
        *transfer = false;
    }
#if defined(GGML_USE_HIP) && !defined(_WIN32)
    static const bool off = getenv("GGML_CUDA_HRX_SDMA") && atoi(getenv("GGML_CUDA_HRX_SDMA")) == 0;
    typedef hipError_t (*transfer_fn)(hipStream_t *, unsigned int);
    static const transfer_fn create_transfer = ggml_cuda_runtime_is_hrx() && !off ?
        (transfer_fn) dlsym(RTLD_DEFAULT, "hipHRXStreamCreateTransfer") : nullptr;
    if (create_transfer && create_transfer(stream, flags) == hipSuccess) {
        if (transfer) {
            *transfer = true;
        }
        static std::once_flag noted;
        std::call_once(noted, [] { GGML_LOG_INFO("%s: HRX runtime: copy streams on an SDMA queue\n", __func__); });
        return cudaSuccess;
    }
    (void) cudaGetLastError();
#endif
    return ggml_cuda_stream_create(stream, flags, 0, own_queue);
}

cudaError_t ggml_cuda_stream_create(cudaStream_t * stream, unsigned int flags, int priority, bool own_queue) {
    // GGML_CUDA_HRX_ALL_QUEUES=1: every stream on a queue of its own (9 queues or more here: GPU busy while idle)
    static const bool all = getenv("GGML_CUDA_HRX_ALL_QUEUES") && atoi(getenv("GGML_CUDA_HRX_ALL_QUEUES")) != 0;
    if (priority == 0 && (own_queue || all) && ggml_cuda_runtime_is_hrx()) {
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess && greatest != 0) {
            static std::once_flag noted;
            std::call_once(noted, [greatest] {
                GGML_LOG_INFO("%s: HRX runtime: %s at priority %d, on a hardware queue of its own "
                              "(ROCm/hrx-system#2968)\n", __func__, all ? "every stream" : "the compute and ring streams",
                              greatest);
            });
            priority = greatest;
        } else {
            (void) cudaGetLastError();
        }
    }
    return priority != 0 ? cudaStreamCreateWithPriority(stream, flags, priority) : cudaStreamCreateWithFlags(stream, flags);
}

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
static int ggml_cuda_physical_device_share_count(int device);

// the logical (possibly virtual) device last set by this thread, for the VRAM count of virtual devices
static thread_local int g_cuda_logical_device = -1;

#if defined(GGML_USE_HIP)
bool ggml_cuda_vtrack_on = false;
static std::mutex g_vtrack_mu;
static std::unordered_map<void *, std::pair<int, size_t>> g_vtrack_ptrs;
static size_t g_vtrack_used[GGML_CUDA_MAX_DEVICES] = {};

void ggml_cuda_vtrack_alloc(void * ptr, size_t size) {
    const int dev = g_cuda_logical_device;
    if (!ptr || dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_vtrack_mu);
    g_vtrack_ptrs[ptr] = {dev, size};
    g_vtrack_used[dev] += size;
}

void ggml_cuda_vtrack_free(void * ptr) {
    std::lock_guard<std::mutex> lock(g_vtrack_mu);
    const auto it = g_vtrack_ptrs.find(ptr);
    if (it != g_vtrack_ptrs.end()) {
        g_vtrack_used[it->second.first] -= it->second.second;
        g_vtrack_ptrs.erase(it);
    }
}
#endif

// The driver can announce as free memory it never gives: 158 MiB on an RTX 3090 under 595.91.07, the card empty or full. A cache sized
// on the announced figure left that much less than its reserve: captured graphs refused, then the server stopped for 2 MiB. Asked for
// once a card, at the first reading (14 ms there): the largest block given, freed at once
static size_t ggml_cuda_memory_withheld(int device, size_t free) {
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static std::mutex mutex;
    static std::map<int, size_t> known;
    constexpr size_t MiB = 1024 * 1024, step = 16 * MiB, most = 512 * MiB;
    const int physical = ggml_cuda_get_physical_device(device);
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = known.find(physical);
    if (it != known.end()) {
        return it->second;
    }
    int integrated = 0;
    if (free < 2 * most || cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, physical) != cudaSuccess || integrated) {
        return 0;
    }
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = physical;
    size_t granularity = 0;
    size_t withheld = 0;
    if (cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && granularity > 0) {
        for (size_t k = 0; k <= most; k += step) {
            CUmemGenericAllocationHandle handle;
            const CUresult result = cuMemCreate(&handle, (free - k) / granularity * granularity, &prop, 0);
            if (result == CUDA_SUCCESS) {
                CU_CHECK(cuMemRelease(handle));
                withheld = k;
                break;
            }
            if (result != CUDA_ERROR_OUT_OF_MEMORY) {
                break;
            }
        }
    }
    known[physical] = withheld;
    if (withheld > 0) {
        GGML_LOG_INFO("%s: device %d: %zu MiB announced as free are never given by the driver, not counted\n", __func__, physical, withheld / MiB);
    }
    return withheld;
#else
    (void) device; (void) free;
    return 0;
#endif
}

cudaError_t ggml_cuda_memory_info(int device, size_t * free, size_t * total) {
    const cudaError_t err = cudaMemGetInfo(free, total);
    if (err == cudaSuccess) {
        *free -= std::min(*free, ggml_cuda_memory_withheld(device, *free));
    }
    return err;
}

// virtual devices sharing one physical GPU: from the physical free / total memory, those of logical device `device`
// as if it were a card of its own of total/N: its share of the total, minus what it allocated, minus its share of what
// nobody counted (runtime, queues, other processes)
void ggml_cuda_virtual_memory(int device, size_t * free, size_t * total) {
    const int share_count = ggml_cuda_physical_device_share_count(device);
    if (share_count <= 1) {
        return;
    }
    const size_t used_phys = *total > *free ? *total - *free : 0;
    *total /= share_count;
#if defined(GGML_USE_HIP)
    if (ggml_cuda_vtrack_on) {
        const int physical = ggml_cuda_get_physical_device(device);
        size_t counted = 0;
        size_t own     = 0;
        {
            std::lock_guard<std::mutex> lock(g_vtrack_mu);
            for (int d = 0; d < ggml_cuda_info().device_count; d++) {
                if (ggml_cuda_get_physical_device(d) == physical) {
                    counted += g_vtrack_used[d];
                }
            }
            own = g_vtrack_used[device];
        }
        const size_t other = used_phys > counted ? (used_phys - counted) / share_count : 0;
        const size_t used  = own + other;
        *free = *total > used ? *total - used : 0;
        return;
    }
#endif
    *free /= share_count;
}

void ggml_cuda_set_device(int device) {
    g_cuda_logical_device = device;
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

#if defined(GGML_USE_HIP)
// ROCm gives a process 4 hardware queues per device by default and maps further streams onto
// them round-robin: two streams on one queue run one after the other. With a second context
// (an MTP sidecar), the expert prefetch stream landed on the queue of the target's compute
// stream and the uploads stopped overlapping the compute (45% -> 5% of the copy time under a
// kernel, prefill -20%). One process drives up to 8 streams at once (target compute and
// prefetch, draft compute, MoE cache fills and zone moves, VBR transcodes, null stream,
// auxiliaries): 8 queues give each its own. Set at library load, before the HIP runtime reads
// its settings on its first call; an explicit GPU_MAX_HW_QUEUES is kept.
//
// rocBLAS (behind hipBLAS) gives each handle 32 MiB of device memory at its first GEMM, which it
// offers to Tensile for the solutions that use a workspace; ggml makes one handle per backend
// context, after the MoE cache was sized from the free memory (target and MTP draft: 64 MiB on top
// of the peak). The GEMMs ggml sends run without it: with 64 KiB (0 would mean the managed 32 MiB)
// the prefill is unchanged (956 vs 955 t/s, 11k prompt) and nothing fails. An explicit
// ROCBLAS_DEVICE_MEMORY_SIZE is kept.
//
// A queue's scratch (the private memory of kernels that spill, the prefill's D=256 flash attention: 564 B per thread)
// is sized by ROCr for every wave the device can hold (84 CUs x 32 waves x 32 lanes x 576 B = 47.25 MiB) when it is
// under HSA_SCRATCH_SINGLE_LIMIT (default 140 MiB), and for the dispatch's grid above it: the target's 8192-token
// batches 42.7 MiB (47.25 for the reservation's grid, which fills the device), the MTP draft's 256-token batches
// under 1 MiB (with the 140 MiB scratch of the first kernel that used any: 234.5 -> 48 MiB). 1 MiB is under the device-wide size of any kernel that spills (16 B x 86016 lanes = 1.3 MiB), so every
// one is sized on its dispatch; ggml_cuda_prime_queues repeats the largest dispatch before the MoE cache is sized. An
// explicit HSA_SCRATCH_SINGLE_LIMIT is kept.
//
// A scratch sized on its dispatch is released by ROCr once the dispatch ends (scratch reclaim) and allocated again by the
// next one that spills. On an RX 7800 XT (gfx1101, ROCm 7.2.4) that path never finished: the first dispatch over the
// limit (ggml_cuda_prime_queues' k_scratch_prime, 192 x 256 threads, 480 B each) kept the GPU busy forever, and the
// context was never created (HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 did not help). Without the reclaim the scratch grows to
// the largest dispatch and stays, which is the size ggml_cuda_prime_queues reserves anyway. An explicit
// HSA_NO_SCRATCH_RECLAIM is kept.
//
// ROCclr pins the host pages of a copy from pageable memory larger than GPU_PINNED_MIN_XFER_SIZE (128 MiB: the prefetch
// of an expert tensor not registered in place) for the time of the copy, against KFD's system memory limit; when that
// limit is full (a 32 or 48 GB machine, or another process), the pin waits forever (ROCm/legacy-rocm-build#6582).
// Never pinning sends those copies through ROCclr's staging buffer. An explicit GPU_PINNED_MIN_XFER_SIZE is kept.
__attribute__((constructor)) static void ggml_hip_set_hw_queues() {
    // the shared expert on a second stream (GGML_CUDA_MOE_SHEXP_STREAM) takes the process from 6 to 9 compute queues, and
    // from 8 MES keeps the GPU busy while idle (MTP: a cap of 4 was not enough): 3 queues then.
    // 7, not 8: the cap counts the queues of one priority. With MTP the load opens 8 compute queues (7 of them under the
    // cap, the fill worker's low-priority stream outside it); the prefill ring's copy stream, created at the first long
    // prompt, opened a 9th and the GPU stayed at 99 % while idle (ROCm 10.2, RX 7900 XT; Avalon#45, #67). Under a cap of 7
    // it shares a queue: 8 queues, the GPU idle; prefill and generation unchanged (replay 19k, 2 pairs: 20.38 / 20.37
    // against 20.43 / 20.36 ms a pass)
    const char * sx = getenv("GGML_CUDA_MOE_SHEXP_STREAM");
    const char * hw_queues = sx && atoi(sx) != 0 ? "3" : "7";
#ifndef _WIN32
    // RDNA2 (gfx103x) opens 3 compute queues past the cap instead of 1: an RX 6700 XT (gfx1031, ROCm 7.13) reached 9 at load
    // and 10 after the first long prompt under the cap of 7, the runlist oversubscribed and requests hung (1 of 6 cycles);
    // a cap of 5 kept it at 8 queues, nothing hung, prefill and generation faster (Avalon#102). The GPUs read once from KFD's
    // topology, before the HIP runtime starts: a cap of 5 as soon as one of them is gfx103x
    if (!(sx && atoi(sx) != 0)) {
        for (int node = 0; node < 64; node++) {
            char path[96];
            snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%d/properties", node);
            FILE * f = fopen(path, "r");
            if (!f) {
                break;
            }
            char key[64];
            unsigned long long value = 0;
            bool rdna2 = false;
            while (fscanf(f, "%63s %llu", key, &value) == 2) {
                if (strcmp(key, "gfx_target_version") == 0) {
                    rdna2 = value >= 100300 && value < 100400;
                    break;
                }
            }
            fclose(f);
            if (rdna2) {
                hw_queues = "5";
                break;
            }
        }
    }
#endif
#ifdef _WIN32
    const auto set_default = [](const char * name, const char * value) {
        if (!getenv(name)) {
            _putenv_s(name, value);
        }
    };
    set_default("GPU_MAX_HW_QUEUES", hw_queues);
    set_default("ROCBLAS_DEVICE_MEMORY_SIZE", "65536");
    set_default("HSA_SCRATCH_SINGLE_LIMIT", "1048576");
    set_default("HSA_NO_SCRATCH_RECLAIM", "1");
    set_default("GPU_PINNED_MIN_XFER_SIZE", "1048576");
    set_default("GGML_CUDA_MOE_RING_PREFILL", "900");
#else
    setenv("GPU_MAX_HW_QUEUES", hw_queues, /*overwrite =*/ 0);
    setenv("ROCBLAS_DEVICE_MEMORY_SIZE", "65536", /*overwrite =*/ 0);
    setenv("HSA_SCRATCH_SINGLE_LIMIT", "1048576", /*overwrite =*/ 0);
    setenv("HSA_NO_SCRATCH_RECLAIM", "1", /*overwrite =*/ 0);
    setenv("GPU_PINNED_MIN_XFER_SIZE", "1048576", /*overwrite =*/ 0);
    // the prompt's expert ring (GGML_CUDA_MOE_RING_PREFILL, as on NVIDIA below): RX 7900 XT, 262k context with MTP, ABBA,
    // prefill and steps as with the prefetch's 4 slots, 900 MiB lent by the cache during a prefill instead of 1 800 and
    // ~10 % fewer entries moved and evicted per loan. Not measured on Windows. An explicit value is kept, 0 turns it off.
    setenv("GGML_CUDA_MOE_RING_PREFILL", "900", /*overwrite =*/ 0);
#endif
    // Under fewer than 3 hardware queues (a user's GPU_MAX_HW_QUEUES), the MoE cache's fill stream must not share the queue
    // of the compute stream: a kernel there that waits for the host (the hosted block's entry, k_moe_split_wait) holds the
    // queue, and a barrier ROCclr puts on the fill stream every DEBUG_CLR_MAX_BATCH_SIZE commands waits behind it, while
    // the host waits for that stream's copies: the GPU hangs (ROCm 10.2, an image batch then a text batch; Avalon#147,
    // #117). The fill stream is created at the least priority, but ROCm 10.2 maps every priority onto the same queues
    // unless DEBUG_HIP_IGNORE_STREAM_PRIORITY=0: then it gets a queue of its own (one more queue; under the default cap the
    // count is unchanged: 8 compute queues after a long prompt either way). An explicit value is kept
    {
        const char * q = getenv("GPU_MAX_HW_QUEUES");
        if (q && atoi(q) > 0 && atoi(q) < 3) {
#ifdef _WIN32
            set_default("DEBUG_HIP_IGNORE_STREAM_PRIORITY", "0");
#else
            setenv("DEBUG_HIP_IGNORE_STREAM_PRIORITY", "0", /*overwrite =*/ 0);
#endif
        }
    }
}
#elif !defined(GGML_USE_MUSA) && !defined(_WIN32)
// CUDA loads a module lazily, at the first launch of one of its kernels (the default since CUDA 12.2), and loading it
// waits for the device: with a hosted MoE block waiting for the host thread to serve its mailbox, the first launch of a
// kernel made meanwhile hung (cudaFuncGetAttributes -> cuLibraryGetModule, the first mul_mat_vec_f of the warm-up on an
// RTX 4090). Every module loaded with the library instead; an explicit CUDA_MODULE_LOADING is kept.
//
// The prompt's expert ring (GGML_CUDA_MOE_RING_PREFILL, MiB of the zones the scheduler borrows) on NVIDIA by default: the
// MoE blocks of a prompt hosted, their experts streamed through the ring and read in place from the cache, gate and up
// grouped (every RTX 4090 measurement of the 8th and 9th of November ran with 900). An explicit value is kept, 0 turns it off.

__attribute__((constructor)) static void ggml_cuda_set_module_loading() {
    setenv("CUDA_MODULE_LOADING", "EAGER", /*overwrite =*/ 0);
    setenv("GGML_CUDA_MOE_RING_PREFILL", "900", /*overwrite =*/ 0);
}
#endif

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
#if defined(GGML_USE_HIP)
        ggml_cuda_vtrack_on = true;
#endif
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        info.devices[id].total_vram   = device_vram; // the MoE cache's automatic reserve is bounded by it
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].prop_integrated = prop.integrated > 0;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instance != nullptr;
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaErrorMemoryAllocation) {
                // last resort: surrender MoE cache storage before aborting
                (void)cudaGetLastError();
                if (ggml_moe_cache_trim(device) > 0) {
                    err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
                }
            }
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    ggml_backend_cuda_context & ctx;
    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    ggml_cuda_pool_vmm(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            // on OOM, surrender MoE cache storage and retry once; each vendor returns its own
            // error enum from cuMemCreate (CUresult on CUDA, hipError_t on HIP, MUresult on MUSA)
            auto create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
            const auto out_of_memory_code = [](decltype(create_result) r) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                return r == cudaErrorMemoryAllocation;
#else
                return r == CUDA_ERROR_OUT_OF_MEMORY;
#endif
            };
            if (out_of_memory_code(create_result) && ggml_moe_cache_trim(device) > 0) {
                create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
            }
#ifdef USE_CUDA_GRAPH
            // then the captured graphs, the longest unused first (never the newest: it may be the one being captured). They fill
            // what the expert cache leaves free, one per batch shape met: the first pool growth after that aborted the server
            int n_left = 0;
            while (out_of_memory_code(create_result)) {
                if (n_left == 0) {
                    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
                    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
                    if (capture == cudaStreamCaptureStatusNone && !ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, device)) {
                        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));   // a graph still running keeps its memory
                    }
                }
                auto oldest = ctx.cuda_graphs.end();
                for (auto it = ctx.cuda_graphs.begin(); it != ctx.cuda_graphs.end(); ++it) {
                    if (it->second->instance != nullptr && it->second->last_used_time < ctx.graph_use_clock &&
                        (oldest == ctx.cuda_graphs.end() || it->second->last_used_time < oldest->second->last_used_time)) {
                        oldest = it;
                    }
                }
                if (oldest == ctx.cuda_graphs.end()) {
                    break;
                }
                ctx.cuda_graphs.erase(oldest);
                n_left++;
                create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
            }
            if (n_left > 0) {
                GGML_LOG_WARN("%s: no memory for %zu MiB more of temporary buffers (%zu MiB held, %zu in use), %d captured graphs freed\n", __func__,
                              reserve_size >> 20, pool_size >> 20, pool_used >> 20, n_left);
            }
#endif // USE_CUDA_GRAPH
            CU_CHECK(create_result);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(ctx, device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

static std::mutex g_cuda_contexts_mutex;
static std::vector<ggml_backend_cuda_context *> g_cuda_contexts;

void ggml_cuda_register_context(ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_cuda_contexts_mutex);
    g_cuda_contexts.push_back(ctx);
}

void ggml_cuda_unregister_context(ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_cuda_contexts_mutex);
    g_cuda_contexts.erase(std::remove(g_cuda_contexts.begin(), g_cuda_contexts.end(), ctx), g_cuda_contexts.end());
}

static __global__ void k_queue_prime() {}

// N bytes of private memory per thread (the compiler adds a little): the volatile array stays in scratch
template <int N>
static __global__ void k_scratch_prime(int * out, int sel) {
    volatile int buf[N/4];
    for (int i = 0; i < N/4; ++i) {
        buf[i] = i*sel + (int) threadIdx.x;
    }
    if (sel == 0x7fffffff) {
        out[threadIdx.x] = buf[(sel + threadIdx.x) % (N/4)];
    }
}

typedef void (*scratch_prime_t)(int *, int);
template <size_t... I>
static std::array<scratch_prime_t, sizeof...(I)> ggml_cuda_scratch_primes(std::index_sequence<I...>) {
    return {{ k_scratch_prime<16*(I + 1)>... }};
}

// the prime kernel with the least private memory that covers `bytes` (steps of 16 B up to 2 KiB), or nullptr
static scratch_prime_t ggml_cuda_pick_scratch_prime(size_t bytes, size_t & got) {
    static const auto kernels = ggml_cuda_scratch_primes(std::make_index_sequence<128>{});
    static std::vector<size_t> sizes;
    if (sizes.empty()) {
        for (scratch_prime_t k : kernels) {
            cudaFuncAttributes attr = {};
            sizes.push_back(cudaFuncGetAttributes(&attr, (const void *) k) == cudaSuccess ? attr.localSizeBytes : 0);
        }
    }
    for (size_t i = 0; i < kernels.size(); ++i) {
        if (sizes[i] >= bytes) {
            got = sizes[i];
            return kernels[i];
        }
    }
    return nullptr;
}

void ggml_cuda_prime_queues(int device) {
    std::lock_guard<std::mutex> lock(g_cuda_contexts_mutex);
    // the null stream too: the hosted MoE's first memset runs there, and since the buffer-init padding memsets moved to
    // the per-thread stream (#28782) nothing else dispatched on it before the cache was sized (a 38.4 MiB save area)
    {
        static bool null_primed[GGML_CUDA_MAX_DEVICES] = {};
        if (!null_primed[device]) {
            ggml_cuda_set_device(device);
            k_queue_prime<<<1, 1, 0, 0>>>();
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(0));
            null_primed[device] = true;
        }
    }
    for (ggml_backend_cuda_context * ctx : g_cuda_contexts) {
        if (ctx->device != device) {
            continue;
        }
        cudaStream_t stream = ctx->stream();
        if (!ctx->primed) {
            k_queue_prime<<<1, 1, 0, stream>>>();
            ctx->primed = true;
        }
        if (ctx->fattn_private > ctx->primed_private) {
            size_t got = 0;
            scratch_prime_t k = ggml_cuda_pick_scratch_prime(ctx->fattn_private, got);
            if (k) {
                // the scratch is sized on the dispatch (HSA_SCRATCH_SINGLE_LIMIT), up to every thread the device holds:
                // a grid past that (64 blocks of 256 per CU) sizes it as the largest launch of any kernel of that
                // private memory (the dense attention of a few queries fills the device: 86016 threads on an RX 7900 XT)
                const int blocks = 64*ggml_cuda_info().devices[device].nsm;
                k<<<blocks, 256, 0, stream>>>(nullptr, 0);
                GGML_LOG_INFO("%s: %s: queue scratch for %zu B of private memory per thread (prime kernel %zu B)\n",
                        __func__, ctx->name.c_str(), ctx->fattn_private, got);
                ctx->primed_private = got;
                ctx->primed_lanes = (size_t) blocks*256;
            }
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    ggml_cuda_win_attn_release(this);   // GGML_OP_WIN_ATTN: its key tiles, the stream and the cache rows they point to
    ggml_cuda_glob_attn_release(this);
    ggml_cuda_draft_attn_release(this);
    delete mk_owned;
    ggml_cuda_unregister_context(this);
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (q8_1_reuse.buf != nullptr) {
        CUDA_CHECK(cudaFree(q8_1_reuse.buf));
    }
    if (gdn_qk_side != nullptr) {
        CUDA_CHECK(cudaFree(gdn_qk_side));
    }
    if (kx_slice != nullptr) {
        CUDA_CHECK(cudaFree(kx_slice));
    }
    ggml_cuda_screen_free(screen);
    if (q4g_act_buf != nullptr) {
        CUDA_CHECK(cudaFree(q4g_act_buf));
    }
    if (q4g_chunk_buf != nullptr) {
        CUDA_CHECK(cudaFree(q4g_chunk_buf));
    }
    if (mm_few_buf != nullptr) {
        CUDA_CHECK(cudaFree(mm_few_buf));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    // false when the memory is not ours to free (borrowed from the MoE cache)
    bool owned = true;

    // set when the memory was borrowed from the MoE cache instead of allocated
    void *      moe_cache_session = nullptr;
    ggml_backend_t moe_cache_backend = nullptr;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr, bool owned = true) :
        device(device), dev_ptr(dev_ptr), owned(owned),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        if (moe_cache_session && ggml_moe_cache.give_back) {
            ggml_moe_cache.give_back(moe_cache_session, moe_cache_backend, dev_ptr);
        } else if (owned) {
            CUDA_CHECK(cudaFree(dev_ptr));
        }
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    // GGML_CUDA_DRAFT_HEAD_SCREEN: the screening copy of a head in this buffer (mmvq.cu)
    ggml_cuda_head_screen_release(ctx->dev_ptr, buffer->size);
    ggml_cuda_head_prune_release(ctx->dev_ptr, buffer->size);
    ggml_cuda_head_tiles_release(ctx->dev_ptr, buffer->size);   // GGML_CUDA_HEAD_TILES
    ggml_cuda_hc_tiles_release(buffer);   // GGML_CUDA_HC_TILES: the copies of the hc weights in this buffer
    ggml_cuda_q4g_tiles_release(ctx->dev_ptr, buffer->size);   // GGML_CUDA_Q4G_TILES
    ggml_cuda_moe_kf_release(ctx->dev_ptr, buffer->size);
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static __global__ void k_ggml_cuda_memset8(char * dst, unsigned char value, size_t n) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = value;
    }
}

// the stream of the backend buffers' one-shot synchronous ops: not the per-thread default stream, whose
// sync waits for more than the op itself (a prefill's background work then held a KV memset for good)
static cudaStream_t ggml_cuda_once_stream(int device) {
    static cudaStream_t st[GGML_CUDA_MAX_DEVICES] = {};
    ggml_cuda_set_device(device);
    cudaStream_t & s = st[device];
    if (!s && ggml_cuda_stream_create(&s, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        s = nullptr;
    }
    return s;
}

// a small fill by the compute engine: a DMA can sit behind a held copy lane for good, the kernel cannot
static void ggml_cuda_memset_by_kernel(void * dst, unsigned char value, size_t size, int device) {
    cudaStream_t st = ggml_cuda_once_stream(device);
    if (!st) {
        CUDA_CHECK(cudaMemsetAsync(dst, value, size, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }
    const int blocks = (int) std::min<size_t>(4096, (size + 4095) / 4096);
    k_ggml_cuda_memset8<<<blocks > 0 ? blocks : 1, 256, 0, st>>>((char *) dst, value, size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(st));
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        ggml_cuda_hc_tiles_note(tensor, buffer, ctx->device);   // GGML_CUDA_HC_TILES
        ggml_cuda_moe_kf_note(tensor);
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_memset_by_kernel((char *)tensor->data + original_size, 0, padded_size - original_size, ctx->device);
        }
    }
    return GGML_STATUS_SUCCESS;
}

// GGML_TENSOR_FLAG_KV4_TILES (convert.cuh): size bytes of the tensor's logical rows from offset, where they lie in the tiles on the card.
// out: read them; else written from in, or as value when in is null. The tiles that hold them come to the host, and go back when written
static void ggml_cuda_kv4t_io(const ggml_tensor * tensor, void * out, const void * in, const uint8_t value, const size_t offset, const size_t size, const int device) {
    const ggml_tensor * root = ggml_cuda_kv4t_root(tensor);
    const size_t half = ggml_nbytes(root)/2, at0 = (tensor->view_src ? tensor->view_offs : 0) + offset;
    GGML_ASSERT(at0 + size <= 2*half);
    cudaStream_t st = ggml_cuda_once_stream(device);
    std::vector<char> tiles;
    for (size_t done = 0; done < size;) {
        // the part of the range in one plane
        const size_t at = at0 + done;
        const int plane = at >= half;
        const size_t p0 = at - plane*half, n = std::min(size - done, half - p0);
        const size_t c0 = p0/GGML_CUDA_KV4T_ROW, c1 = (p0 + n - 1)/GGML_CUDA_KV4T_ROW;
        const size_t b0 = (c0 >> 6)*GGML_CUDA_KV4T_HEADS*GGML_CUDA_KV4T_TILE, b1 = ((c1 >> 6) + 1)*GGML_CUDA_KV4T_HEADS*GGML_CUDA_KV4T_TILE;
        tiles.resize(b1 - b0);
        CUDA_CHECK(cudaMemcpyAsync(tiles.data(), (const char *) root->data + b0, b1 - b0, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (size_t p = p0; p < p0 + n;) {
            const size_t  r    = p % GGML_CUDA_KV4T_ROW, b = r % 80;
            const int64_t cell = (int64_t) (p/GGML_CUDA_KV4T_ROW);
            const bool    rec  = b >= 64;
            const size_t  run  = std::min(p0 + n - p, (size_t) (rec ? 80 - b : 64 - b));
            char * t = tiles.data() + (ggml_cuda_kv4t_at(plane, cell, (int) (r/80), rec) - b0) + (rec ? b - 64 : b);
            const size_t i = done + (p - p0);
#if defined(GGML_USE_HIP)
            if (plane == 1 && !rec) {   // V's codes by columns
                for (size_t j = 0; j < run; j++) {
                    const int d = ggml_cuda_kv4t_dim((int) (b + j));
                    int s0, s1;
                    uint8_t & lo = (uint8_t &) tiles[ggml_cuda_kv4t_vcode(cell, (int) (r/80), d, s0) - b0];
                    uint8_t & hi = (uint8_t &) tiles[ggml_cuda_kv4t_vcode(cell, (int) (r/80), d + 16, s1) - b0];
                    if (out != nullptr) {
                        ((uint8_t *) out)[i + j] = (uint8_t) ((lo >> s0 & 15) | (hi >> s1 & 15) << 4);
                    } else {
                        const uint8_t v = in != nullptr ? ((const uint8_t *) in)[i + j] : value;
                        lo = (uint8_t) ((lo & ~(15 << s0)) | (v & 15) << s0);
                        hi = (uint8_t) ((hi & ~(15 << s1)) | (v >> 4) << s1);
                    }
                }
                p += run;
                continue;
            }
#endif
            if (out != nullptr) {
                memcpy((char *) out + i, t, run);
            } else if (in != nullptr) {
                memcpy(t, (const char *) in + i, run);
            } else {
                memset(t, value, run);
            }
            p += run;
        }
        if (out == nullptr) {
            CUDA_CHECK(cudaMemcpyAsync((char *) root->data + b0, tiles.data(), b1 - b0, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
        }
        done += n;
    }
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    if (ggml_cuda_kv4t_root(tensor) != nullptr) {
        ggml_cuda_kv4t_io(tensor, nullptr, nullptr, value, offset, size, ctx->device);
        return;
    }

    const ggml_cuda_hc_tiles_write rows(tensor);
    const ggml_cuda_head_tiles_write head_rows(tensor);   // GGML_CUDA_HEAD_TILES
    const ggml_cuda_q4g_tiles_write q4g_rows(tensor);     // GGML_CUDA_Q4G_TILES
    ggml_cuda_memset_by_kernel((char *) tensor->data + offset, value, size, ctx->device);
}

// hipMemcpy2DAsync copies zeros from a memory-mapped file on Windows: one copy per row there (elsewhere the pageable
// sources go through the bounce buffer before this)
static cudaError_t ggml_cuda_memcpy_2d_h2d_async(void * dst, size_t dpitch, const void * src, size_t spitch,
        size_t width, size_t height, cudaStream_t stream) {
#if defined(GGML_USE_HIP) && defined(_WIN32)
    for (size_t i = 0; i < height; i++) {
        const cudaError_t err = cudaMemcpyAsync((char *) dst + i*dpitch, (const char *) src + i*spitch, width, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            return err;
        }
    }
    return cudaSuccess;
#else
    return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyHostToDevice, stream);
#endif
}

// A source that starts inside host memory registered with the GPU and runs past it: the expert cache registers the
// model's mapping by whole pages (an expert tensor's range rounded outwards, the arena's too), which takes in the first or
// last bytes of a neighbour tensor, and ROCm then refuses the copy's size (invalid argument). Seen when --fit leaves such
// a neighbour on the CPU and the scheduler copies it to the GPU at every graph (two slots: the shared expert's weights of
// a layer, Avalon#66). Copied through a pinned staging buffer then, a chunk at a time, on the caller's stream, which
// set_tensor synchronizes anyway.
static cudaError_t ggml_cuda_h2d_staged(void * dst, const void * src, size_t size, int device, cudaStream_t st) {
    constexpr size_t chunk = 16u << 20;
    static std::mutex mu;
    static void * buf[GGML_CUDA_MAX_DEVICES] = {};   // never freed: at exit, the runtime may be gone first
    std::lock_guard<std::mutex> lock(mu);
    if (!buf[device] && cudaMallocHost(&buf[device], chunk) != cudaSuccess) {
        buf[device] = nullptr;
        return cudaErrorInvalidValue;
    }
    for (size_t off = 0; off < size; off += chunk) {
        const size_t n = std::min(chunk, size - off);
        memcpy(buf[device], (const char *) src + off, n);
        cudaError_t err = cudaMemcpyAsync((char *) dst + off, buf[device], n, cudaMemcpyHostToDevice, st);
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(st);
        }
        if (err != cudaSuccess) {
            return err;
        }
    }
    return cudaSuccess;
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    if (ggml_cuda_kv4t_root(tensor) != nullptr) {
        ggml_cuda_kv4t_io(tensor, nullptr, data, 0, offset, size, ctx->device);
        return;
    }
    const ggml_cuda_hc_tiles_write rows(tensor);
    const ggml_cuda_head_tiles_write head_rows(tensor);   // GGML_CUDA_HEAD_TILES
    const ggml_cuda_q4g_tiles_write q4g_rows(tensor);     // GGML_CUDA_Q4G_TILES

    // GGML_OP_WIN_ATTN: its two inputs carry a message to the backend (the step's plan, the rows to take first), not data
    // for a kernel: nothing is written on the card here, where the pass before may still run
    if (tensor->name[0] == 'g' && tensor->name[1] == 'a' && offset == 0 && strcmp(tensor->name, GGML_CUDA_GLOB_ATTN_STEP) == 0) {
        ggml_cuda_glob_attn_step(ctx->device, (const int32_t *) data, (int) (size / sizeof(int32_t)));   // ggml_glob_attn, likewise
        return;
    }
    if (tensor->name[0] == 'd' && tensor->name[1] == 'a' && offset == 0 && strcmp(tensor->name, GGML_CUDA_DRAFT_ATTN_STEP) == 0) {
        ggml_cuda_draft_attn_step(ctx->device, (const int32_t *) data, (int) (size / sizeof(int32_t)));   // ggml_draft_attn, likewise
        return;
    }
    if (tensor->name[0] == 'w' && tensor->name[1] == 'z' && offset == 0) {
        if (strcmp(tensor->name, GGML_CUDA_WIN_ATTN_POS) == 0) {
            ggml_cuda_win_attn_positions(ctx->device, (const int32_t *) data, (int) (size / sizeof(int32_t)));
            return;
        }
        if (strcmp(tensor->name, GGML_CUDA_WIN_ATTN_IMP) == 0) {
            ggml_cuda_win_attn_import(ctx->device, (const int32_t *) data, tensor->data);
            return;
        }
    }

    cudaStream_t st = ggml_cuda_once_stream(ctx->device);
    cudaError_t err = cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, st);
    if (err == cudaErrorInvalidValue && size > 0) {
        (void) cudaGetLastError();
        static bool said = false;
        if (!said) {
            said = true;
            GGML_LOG_INFO("%s: %s copied through a pinned staging buffer (its host source runs past memory registered with "
                    "the GPU)\n", __func__, tensor->name);
        }
        err = ggml_cuda_h2d_staged((char *) tensor->data + offset, data, size, ctx->device, st);
    }
    CUDA_CHECK(err);
    CUDA_CHECK(cudaStreamSynchronize(st));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    if (ggml_cuda_kv4t_root(tensor) != nullptr) {
        ggml_cuda_kv4t_io(tensor, data, nullptr, 0, offset, size, ctx->device);
        return;
    }
    if (ggml_cuda_hc_tiles_any(tensor)) {
        ggml_cuda_hc_tiles_read(tensor, data, offset, size, 1, 0, 0);
        return;
    }
    // GGML_CUDA_HEAD_TILES: the LM head in tiles reads back as its q6_K rows
    if (tensor->type == GGML_TYPE_Q6_K && ggml_cuda_head_tiles_get(tensor, data, offset, size)) {
        return;
    }
    if (ggml_cuda_q4g_tiles_any(tensor)) {
        ggml_cuda_q4g_tiles_read(tensor, data, offset, size, 1, 0, 0);
        return;
    }

    cudaStream_t st = ggml_cuda_once_stream(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    // GGML_CUDA_HEAD_PRUNE: the LM head in planes reads back as its Q8_0 rows
    if (tensor->type == GGML_TYPE_Q8_0) {
        ggml_cuda_head_prune_fix_get(tensor, data, offset, size);
    }
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    if (ggml_cuda_kv4t_root(tensor) != nullptr) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_cuda_kv4t_io(tensor, nullptr, (const char *) data + i*stride_data, 0, offset + i*stride_tensor, size, ctx->device);
        }
        return;
    }
    const ggml_cuda_hc_tiles_write rows(tensor);
    const ggml_cuda_head_tiles_write head_rows(tensor);   // GGML_CUDA_HEAD_TILES
    const ggml_cuda_q4g_tiles_write q4g_rows(tensor);     // GGML_CUDA_Q4G_TILES

    cudaStream_t st = ggml_cuda_once_stream(ctx->device);
    CUDA_CHECK(ggml_cuda_memcpy_2d_h2d_async(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    if (ggml_cuda_kv4t_root(tensor) != nullptr) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_cuda_kv4t_io(tensor, (char *) data + i*stride_data, nullptr, 0, offset + i*stride_tensor, size, ctx->device);
        }
        return;
    }
    if (ggml_cuda_hc_tiles_any(tensor)) {
        ggml_cuda_hc_tiles_read(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }
    if (tensor->type == GGML_TYPE_Q6_K && ggml_cuda_head_tiles_placed(tensor)) {   // GGML_CUDA_HEAD_TILES
        for (size_t i = 0; i < n_copies; i++) {
            ggml_cuda_head_tiles_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (ggml_cuda_q4g_tiles_any(tensor)) {
        ggml_cuda_q4g_tiles_read(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }

    cudaStream_t st = ggml_cuda_once_stream(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
}

#if defined(GGML_USE_HIP)
static bool ggml_cuda_host_copy_by_kernel(void * dst, const void * src, size_t size, bool to_host, cudaStream_t stream);
#endif
static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_cuda_hc_tiles_any(src) || ggml_cuda_hc_tiles_tracks(dst) || ggml_cuda_q4g_tiles_any(src) || ggml_cuda_q4g_tiles_any(dst)) {
        return false;   // through the host: get_tensor, set_tensor
    }
    if (ggml_cuda_kv4t_root(src) != nullptr || ggml_cuda_kv4t_root(dst) != nullptr) {
        return false;   // GGML_TENSOR_FLAG_KV4_TILES: likewise, a view's rows are not where its bytes are
    }
    if (ggml_cuda_head_tiles_placed(src) || ggml_cuda_head_tiles_placed(dst)) {
        return false;   // GGML_CUDA_HEAD_TILES: through the host, get_tensor gives the rows and set_tensor writes rows
    }
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            // the runtime's peer copy stages through host memory on the SDMA ring, whose one command
            // lane a prefill's expert fills can hold for good (Avalon issue #1, with and without
            // GGML_CUDA_P2P): two plain DMAs through pinned host memory instead, each on its device's
            // own stream. On HIP each hop goes by a kernel on the compute engine: a DMA queued behind
            // the ring's held lane never runs (the host then waits in its sync for good)
            static std::mutex mu;
            static void * host = nullptr;
            static size_t host_bytes = 0;
#if defined(GGML_USE_HIP)
            static cudaStream_t hop[GGML_CUDA_MAX_DEVICES] = {};
#endif
            const size_t nbytes = ggml_nbytes(src);
            std::lock_guard<std::mutex> lock(mu);
            if (host_bytes < nbytes) {
                if (host) {
                    (void) cudaFreeHost(host);
                    host = nullptr;
                    host_bytes = 0;
                }
                cudaError_t err = nbytes <= (size_t) 1 << 30 ? cudaMallocHost(&host, nbytes) : cudaErrorMemoryAllocation;
                if (err == cudaSuccess) {
                    host_bytes = nbytes;
                } else {
                    (void) cudaGetLastError();
                    host = nullptr;
                }
            }
            if (!host) {
                return false;
            }
#if defined(GGML_USE_HIP)
            const auto hop_copy = [&](int device, bool to_host, void * d, const void * s) -> bool {
                ggml_cuda_set_device(device);
                cudaStream_t & st = hop[device];
                if (!st && ggml_cuda_stream_create(&st, hipStreamDefault) != hipSuccess) {
                    (void) cudaGetLastError();
                    st = nullptr;
                }
                if (!st) {
                    return false;
                }
                if (!ggml_cuda_host_copy_by_kernel(d, s, nbytes, to_host, st)) {
                    CUDA_CHECK(cudaMemcpyAsync(d, s, nbytes, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, st));
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
                return true;
            };
            return hop_copy(src_ctx->device, true, host, src->data) &&
                   hop_copy(dst_ctx->device, false, dst->data, host);
#else
            ggml_cuda_set_device(src_ctx->device);
            CUDA_CHECK(cudaMemcpyAsync(host, src->data, nbytes, cudaMemcpyDeviceToHost, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            ggml_cuda_set_device(dst_ctx->device);
            CUDA_CHECK(cudaMemcpyAsync(dst->data, host, nbytes, cudaMemcpyHostToDevice, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            return true;
#endif
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_memset_by_kernel(ctx->dev_ptr, value, buffer->size, ctx->device);
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    // a node its fusion never writes (ggml_backend_cuda_graph_optimize): a stub; computed after all, it takes memory of
    // its own (ggml_cuda_elided_rescue)
    if (tensor->flags & GGML_TENSOR_FLAG_ELIDED) {
        if (ggml_nbytes(tensor) < 256 && getenv("GGML_CUDA_ELIDED_SMALL_LOG")) {   // diagnostic
            fprintf(stderr, "ELIDED_SMALL %s %s [%ld %ld %ld %ld] %zu bytes\n", ggml_op_name(tensor->op), tensor->name, (long) tensor->ne[0],
                    (long) tensor->ne[1], (long) tensor->ne[2], (long) tensor->ne[3], ggml_nbytes(tensor));
        }
        return std::min<size_t>(256, ggml_nbytes(tensor));   // (never more than the node: ggml_backend_buft_get_alloc_size asserts it)
    }
    // a node its backend writes at half its precision (ggml_backend_cuda_graph_optimize): the first half of its bytes;
    // written in full after all, it takes memory of its own too
    if (tensor->flags & GGML_TENSOR_FLAG_HALF) {
        return ggml_cuda_half_bytes(tensor);
    }
    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Compute buffers that borrow from the MoE cache.
//
// During a prefill the cache is bypassed, so its memory can host the compute buffer of
// the graph instead of being idle; the memory goes back to the cache when the buffer is
// freed. The buffer type keeps the name of the normal CUDA type, so every
// ggml_backend_buft_is_cuda check still holds, and only allocation differs. If the cache
// cannot lend, the normal allocation is used.
struct ggml_backend_cuda_borrowed_buffer_type_context {
    int device;
    void * session;
    ggml_backend_t backend;
    std::string name;
};

static size_t ggml_backend_cuda_borrowed_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    // the cache lends contiguous runs: ask ggml-alloc for chunks it can serve, the largest piece the device lends now
    // (the bands: all of the slab's free room, a graph's buffer in one chunk; pools apart: 1 GiB at most, see
    // moe_cache_largest_lend), rounded down to 64 MiB, 64 MiB at least (a single larger tensor keeps a chunk of its
    // own: ggml-alloc never splits a tensor). It was 256 MiB at least: on a card whose pools lend 173 MiB at most
    // (RTX 3060 Ti, Qwen4-35B-A3B) every chunk went to cudaMalloc, 255 MiB a prompt ubatch, 768 MiB at the reserve.
    // GGML_SCHED_BORROW_CHUNK_MB=N: N MiB at most. Chunks of 1 GiB at most
    // with the bands lost up to 400 MiB to placement (tensors of 200 - 670 MiB at a 9536-token ubatch)
    static const size_t max_chunk = [] () -> size_t {
        const char * text = getenv("GGML_SCHED_BORROW_CHUNK_MB");
        const long long value = text && text[0] ? atoll(text) : 0;
        return value > 0 ? (size_t)value << 20 : SIZE_MAX;
    }();
    const auto * ctx = (const ggml_backend_cuda_borrowed_buffer_type_context *) buft->context;
    const size_t lend = ggml_moe_cache.largest_lend ? ggml_moe_cache.largest_lend(ctx->session, ctx->backend) : 0;
    if (lend > 0) {
        const size_t mib64 = (size_t) 64 << 20;
        return std::min(max_chunk, std::max<size_t>(mib64, lend / mib64 * mib64));
    }
    return std::min(max_chunk, (size_t) 1 << 30);
}

static ggml_backend_buffer_t ggml_backend_cuda_borrowed_buffer_type_alloc_buffer(
        ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_borrowed_buffer_type_context * ctx =
        (ggml_backend_cuda_borrowed_buffer_type_context *)buft->context;

    void * ptr = ggml_moe_cache.borrow ? ggml_moe_cache.borrow(ctx->session, ctx->backend, size) : nullptr;
    if (!ptr) {
        return ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_cuda_buffer_type(ctx->device), size);
    }

    ggml_backend_cuda_buffer_context * buf_ctx =
        new ggml_backend_cuda_buffer_context(ctx->device, ptr, /*owned =*/ false);
    buf_ctx->moe_cache_session = ctx->session;
    buf_ctx->moe_cache_backend = ctx->backend;
    return ggml_backend_buffer_init(ggml_backend_cuda_buffer_type(ctx->device),
            ggml_backend_cuda_buffer_interface, buf_ctx, size);
}

static bool ggml_backend_cuda_buffer_lent(ggml_backend_buffer_t buf) {
    return buf && ggml_backend_buffer_is_cuda(buf) && ((ggml_backend_cuda_buffer_context *) buf->context)->moe_cache_session;
}

ggml_backend_buffer_type_t ggml_backend_cuda_borrowed_buffer_type(
        int device, void * session, ggml_backend_t backend) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    ggml_moe_cache.lent = ggml_backend_cuda_buffer_lent;

    static std::vector<ggml_backend_buffer_type *> types;
    for (ggml_backend_buffer_type * type : types) {
        const auto * ctx = (const ggml_backend_cuda_borrowed_buffer_type_context *)type->context;
        if (ctx->device == device && ctx->session == session && ctx->backend == backend) {
            return type;
        }
    }

    ggml_backend_buffer_type_i iface = ggml_backend_cuda_buffer_type_interface;
    iface.alloc_buffer = ggml_backend_cuda_borrowed_buffer_type_alloc_buffer;
    iface.get_max_size = ggml_backend_cuda_borrowed_buffer_type_get_max_size;

    ggml_backend_buffer_type * type = new ggml_backend_buffer_type{
        /* .iface   = */ iface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ new ggml_backend_cuda_borrowed_buffer_type_context{
            device, session, backend, GGML_CUDA_NAME + std::to_string(device)},
    };
    types.push_back(type);
    return type;
}

bool ggml_backend_cuda_borrowed_buffer_type_source(
        ggml_backend_buffer_type_t buft, void ** session, ggml_backend_t * backend) {
    if (!buft || buft->iface.alloc_buffer != ggml_backend_cuda_borrowed_buffer_type_alloc_buffer) {
        return false;
    }
    const auto * ctx = (const ggml_backend_cuda_borrowed_buffer_type_context *)buft->context;
    *session = ctx->session;
    *backend = ctx->backend;
    return true;
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// What ggml_cuda_mul_mat_cublas_impl converts, in a scratch (GGML_SCHED_SCRATCH_SRC) when the scheduler
// gave one, else in pool memory: src0 and src1 in the compute type, and the output when it is not F32.
struct cublas_scratch_layout {
    size_t src0 = 0;
    size_t src1 = 0;
    size_t dst  = 0;
    size_t size = 0;
};

static bool ggml_cuda_cublas_prefer_f32_output(ggml_type compute_type, int cc) {
    if (compute_type == GGML_TYPE_F16) {
        // F16 inputs accumulated in F32 by the tensor cores, F32 written directly (as Strata's prefill GEMMs): on NVIDIA by
        // default (GGML_CUDA_CUBLAS_F16_ACC32=0: F16 accumulation and an F16 output converted); not under HIP, where
        // rocBLAS halves the prefill with it on the 7900 XT (=1 to force it)
        static const bool acc32 = getenv("GGML_CUDA_CUBLAS_F16_ACC32") ? atoi(getenv("GGML_CUDA_CUBLAS_F16_ACC32")) != 0 :
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            false;
#else
            true;
#endif
        return acc32 || cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    }
    if (compute_type == GGML_TYPE_BF16) {
        return !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }
    return false;
}

static cublas_scratch_layout ggml_cuda_cublas_scratch_get_layout(const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst, ggml_type compute_type, int cc) {
    const size_t ts = ggml_type_size(compute_type);
    cublas_scratch_layout l;
    // src1 first: the products of a group sharing the scratch (the same activation) find its conversion at offset 0
    if (src1->type != compute_type) {
        l.src1 = l.size; l.size += GGML_PAD(ggml_nelements(src1)*ts, 256);
    }
    if (src0->type != compute_type) {
        l.src0 = l.size; l.size += GGML_PAD(ggml_nelements(src0)*ts, 256);
    }
    if (compute_type != GGML_TYPE_F32 && !ggml_cuda_cublas_prefer_f32_output(compute_type, cc)) {
        l.dst = l.size; l.size += GGML_PAD(ggml_nelements(dst)*ts, 256);
    }
    return l;
}

// the key of the conversion of src1 a cuBLAS product makes (ggml_cuda_add_mmq_scratch groups the products with the
// same one, the first converts); a key no other node has when there is nothing to convert
static void ggml_cuda_cublas_src1_key(const ggml_tensor * src1, const ggml_tensor * dst, ggml_type compute_type,
        int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY]) {
    for (int i = 0; i < GGML_CUDA_MMQ_SCRATCH_KEY; i++) {
        key[i] = 0;
    }
    // GGML_CUDA_CUBLAS_SHARE=0: every product converts src1 itself (to compare)
    static const bool share = !getenv("GGML_CUDA_CUBLAS_SHARE") || atoi(getenv("GGML_CUDA_CUBLAS_SHARE")) != 0;
    if (src1->type == compute_type || !share) {
        key[0] = -(int64_t) (intptr_t) dst;
        return;
    }
    key[0] = (int64_t) (intptr_t) src1->data;
    key[1] = -1 - (int64_t) compute_type;   // never an mmq key's ids pointer
    for (int i = 0; i < 4; i++) {
        key[2 + i] = src1->ne[i];
        key[6 + i] = (int64_t) src1->nb[i];
    }
    key[10] = (int64_t) src1->type;
}

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const cublas_scratch_layout scratch_l = ggml_cuda_cublas_scratch_get_layout(src0, src1, dst, compute_type, cc);
    const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
    char * scratch = scratch_l.size > 0 && scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= scratch_l.size ?
        (char *) scratch_t->data : nullptr;
    const auto conv_buf = [&](ggml_cuda_pool_alloc<cuda_t> & pool_alloc, size_t off, int64_t n) -> cuda_t * {
        return scratch ? (cuda_t *) (scratch + off) : pool_alloc.alloc(n);
    };

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // the F16 (or BF16) image of src1 left in this scratch by the previous product of its group (q / k / v, gate and
    // up of the same activation): converted once
    int64_t src1_key[GGML_CUDA_MMQ_SCRATCH_KEY];
    ggml_cuda_cublas_src1_key(src1, dst, compute_type, src1_key);
    const bool src1_reuse = scratch && src1->type != compute_type && ctx.mmq_scratch_last == scratch_t &&
        memcmp(ctx.mmq_scratch_key, src1_key, sizeof(src1_key)) == 0;
    ctx.mmq_scratch_last = scratch ? scratch_t : nullptr;
    memcpy(ctx.mmq_scratch_key, src1_key, sizeof(src1_key));
    ctx.kx_planes = nullptr;

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        cuda_t * src0_conv = conv_buf(src0_alloc, scratch_l.src0, ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            bool from_tiles = false;
            if constexpr (compute_type == GGML_TYPE_F16) {
                from_tiles = ggml_cuda_hc_tiles_kind(src0) != 0;
                if (from_tiles) {
                    ggml_cuda_hc_tiles_to_f16(src0, src0_conv, main_stream);
                }
            }
            if (!from_tiles) {
                const ggml_cuda_hc_tiles_plain w0(ctx, src0);
                convert_func(w0.w->data, src0_conv, ggml_nelements(src0), main_stream);
            }
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_conv, ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_conv;
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        cuda_t * src1_conv = conv_buf(src1_alloc, scratch_l.src1, ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            if (!src1_reuse) {
                ggml_cuda_f16_image_lost(dst, src1);
                convert_func(src1->data, src1_conv, ggml_nelements(src1), main_stream);
            }
            // GGML_CUDA_F16_IMAGE_CHECK=1 (diagnostic, synchronizes: with GGML_CUDA_DISABLE_GRAPHS=1): a src1 image found in
            // the scratch (left by the group's previous product or written by the producer, ggml_cuda_f16_image_target)
            // compared with a conversion made now
            static const bool img_check = getenv("GGML_CUDA_F16_IMAGE_CHECK") != nullptr;
            if (img_check && src1_reuse && sizeof(cuda_t) == 2) {
                const int64_t n = ggml_nelements(src1);
                ggml_cuda_pool_alloc<cuda_t> ref(ctx.pool(), n);
                convert_func(src1->data, ref.get(), n, main_stream);
                std::vector<uint16_t> a(n), b(n);
                CUDA_CHECK(cudaMemcpyAsync(a.data(), src1_conv, n*2, cudaMemcpyDeviceToHost, main_stream));
                CUDA_CHECK(cudaMemcpyAsync(b.data(), ref.get(), n*2, cudaMemcpyDeviceToHost, main_stream));
                CUDA_CHECK(cudaStreamSynchronize(main_stream));
                int64_t bad = 0;
                for (int64_t k = 0; k < n; k++) bad += a[k] != b[k];
                static int64_t n_checked = 0, n_bad = 0;
                n_checked++; n_bad += bad != 0;
                fprintf(stderr, "F16_IMAGE_CHECK %s (%s): %lld / %lld differ; products %lld, with differences %lld\n", dst->name,
                        src1->name, (long long) bad, (long long) n, (long long) n_checked, (long long) n_bad);
            }
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            if (!src1_reuse) {
                ggml_cuda_f16_image_lost(dst, src1);
                convert_func(src1->data, src1_conv, ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            }
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_conv;
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const bool prefer_f32_output = ggml_cuda_cublas_prefer_f32_output(compute_type, cc);

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) conv_buf(dst_temp, scratch_l.dst, ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda((const cuda_t *) dst_ptr, dst_ddf, ne_dst, main_stream);
    }
}

// the type ggml_cuda_mul_mat_cublas computes in
static ggml_type ggml_cuda_cublas_compute_type(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    const ggml_prec prec = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }
    // src1 that may not be converted below F32
    if ((ggml_prec) ggml_get_op_params_i32(dst, 3) == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    return compute_type;
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_type compute_type = ggml_cuda_cublas_compute_type(src0, src1, dst, cc);
    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, warp_size, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

// the most columns of a product by w that go to mmvq's entry: 8, or those of the kernels on tiles (GGML_CUDA_Q4G_TILES)
static int64_t ggml_cuda_mmvq_max_cols(const ggml_tensor * w) {
    return w->type == GGML_TYPE_Q4_G && ggml_cuda_q4g_tiles_class(w->type, ggml_cuda_info().devices[ggml_cuda_get_device()].cc, w->ne[0], w->ne[1]) &&
        !ggml_cuda_q4g_tiles_refused(w) ? std::max(MMVQ_MAX_BATCH_SIZE, ggml_cuda_q4g_tiles_tmax()) : MMVQ_MAX_BATCH_SIZE;
}
static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= ggml_cuda_mmvq_max_cols(src0);

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    // GGML_CUDA_HEAD_PRUNE: the head in planes is read by its own kernels only
    if (src0->type == GGML_TYPE_Q8_0 && (ggml_cuda_head_prune_planar(src0) || ggml_cuda_hc_tiles_any(src0))) {
        return false;
    }
    // no fusion for a product that MMQ takes (Ampere's threshold for q4_K, GGML_CUDA_MMVQ_MAX); the other cards as before
    static const bool mmvq_max_set = getenv("GGML_CUDA_MMVQ_MAX") != nullptr;
    if (tensor->op == GGML_OP_MUL_MAT && ggml_is_quantized(src0->type) && src1->ne[1] <= ggml_cuda_mmvq_max_cols(src0) &&
            (mmvq_max_set || (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_ADA_LOVELACE)) &&
            !ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1], src0->ne[1], src0)) {
        return false;
    }
    // up to MMVQ_MAX_BATCH_SIZE columns (the kernel fuses the gate and the GLU for each), as many as one matrix of
    // a few tokens; not batched products
    if (tensor->op == GGML_OP_MUL_MAT && (dst->ne[1] > ggml_cuda_mmvq_max_cols(src0) || dst->ne[2] != 1 || dst->ne[3] != 1)) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > ggml_cuda_mmid_mmvq_max(src0->type, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    // routed experts in host memory (the MoE expert cache): their block is the hosted MoE block's (gate, up, glu, down
    // in a row), which this fusion would break by moving the shared expert between the glu and the down projection
    if (!ggml_backend_buft_is_cuda(up->src[0]->buffer->buft)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// the kernel ggml_cuda_mul_mat computes dst with: the same answer before the graph is allocated (for the
// scheduler's scratch) and when it runs; a src0 without a buffer yet (an input copied from another backend,
// a result) will be in the compute buffer
enum ggml_cuda_mul_mat_path {
    GGML_CUDA_MM_FWHT,           // a Hadamard src0: the FWHT kernel, or the path without it if it declines
    GGML_CUDA_MM_MMVF,
    GGML_CUDA_MM_MMVF_T,         // a transposed vector: MMVF with src0 and src1 swapped
    GGML_CUDA_MM_MMF,
    GGML_CUDA_MM_MMVQ,
    GGML_CUDA_MM_MMQ,
    GGML_CUDA_MM_CUBLAS,
    GGML_CUDA_MM_Q8_0_F32,       // src1 that may not be converted below F32 (ggml_prec_set_src), small batch
    GGML_CUDA_MM_Q8_0_F16,       // src1 that may not be converted below F16, small batch
};

static ggml_cuda_mul_mat_path ggml_cuda_mul_mat_get_path(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device,
        bool fwht = true) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (fwht && ggml_cuda_op_mul_mat_use_fwht(dst)) {
        return GGML_CUDA_MM_FWHT;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = src0->buffer ?
        ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
            && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src :
        ggml_nbytes(src0) != ggml_backend_buft_get_alloc_size(ggml_backend_cuda_buffer_type(device), src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return GGML_CUDA_MM_CUBLAS;
    }

    // src1 may not be converted below F32 or F16 (ggml_prec_set_src): MMVQ and MMQ would quantize it, cuBLAS
    // computes in F32 (asked) or F16. BF16 weights take the same kernels when they can (the hyper-connection
    // products, fused or not, compute the same numbers), MMVF otherwise (src1 in F32)
    const ggml_prec prec_src1 = (ggml_prec) ggml_get_op_params_i32(dst, 3);
    if (ggml_is_quantized(src0->type) && prec_src1 == GGML_PREC_F32) {
        return ggml_cuda_mul_mat_q8_0_f32_supported(src0, src1, dst) ? GGML_CUDA_MM_Q8_0_F32 : GGML_CUDA_MM_CUBLAS;
    }
    if (ggml_is_quantized(src0->type) && prec_src1 == GGML_PREC_F16) {
        return ggml_cuda_mul_mat_q8_0_f16_supported(src0, src1, dst) ? GGML_CUDA_MM_Q8_0_F16 : GGML_CUDA_MM_CUBLAS;
    }
    if (src0->type == GGML_TYPE_BF16 && prec_src1 == GGML_PREC_F32 && ggml_cuda_mul_mat_q8_0_f32_supported(src0, src1, dst)) {
        return GGML_CUDA_MM_Q8_0_F32;
    }
    if (src0->type == GGML_TYPE_BF16 && prec_src1 == GGML_PREC_F16 && ggml_cuda_mul_mat_q8_0_f16_supported(src0, src1, dst)) {
        return GGML_CUDA_MM_Q8_0_F16;
    }

    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    if (ggml_cuda_should_use_mmvf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        return GGML_CUDA_MM_MMVF;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1->type, cc, warp_size, src1->ne, src1->nb, /*ne11 =*/ 1)) {
        return GGML_CUDA_MM_MMVF_T;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        return GGML_CUDA_MM_MMF;
    }
    if (ggml_cuda_should_use_mmvq(src0->type, cc, ne11, ne01, src0)) {
        return GGML_CUDA_MM_MMVQ;
    }
    // the dense Q8_0 products of at least 512 columns (the prefill's) by cuBLAS on NVIDIA, the weights converted to F16
    // (A4000, 19k prefill: 794 -> 908 t/s with F16 accumulation, perplexity within its error); MMQ under HIP, as fast as
    // the best of rocBLAS on the 7900 XT. GGML_CUDA_DENSE_CUBLAS=N: from N columns, 0: never
    // MMQ on Ampere too (sm_80 - sm_87; 21 Dec., Fred): RTX 3090, Qwen4-35B-A3B IQ4K, 19k prefill 5 710 -> 6 379 t/s
    // (+11.7 %; cuBLAS takes FP16 with an FP32 accumulation, half rate on GeForce Ampere), KLD against cuBLAS in F32 on
    // code, 4 x 8192: 0.02624 -> 0.02724 (FP16 accumulation: 0.06571)
    static const int64_t dense_cublas_env = getenv("GGML_CUDA_DENSE_CUBLAS") ? atoll(getenv("GGML_CUDA_DENSE_CUBLAS")) : -1;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    const int64_t dense_cublas = dense_cublas_env >= 0 ? dense_cublas_env : 0;
#else
    const int64_t dense_cublas = dense_cublas_env >= 0 ? dense_cublas_env :
        (cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_ADA_LOVELACE ? 0 : 512);
#endif
    if (dense_cublas > 0 && src0->type == GGML_TYPE_Q8_0 && ne11 >= dense_cublas) {
        return GGML_CUDA_MM_CUBLAS;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        return GGML_CUDA_MM_MMQ;
    }
    return GGML_CUDA_MM_CUBLAS;
}

// The image of an activation written by the kernel that produces it, in the scratch of the products that read it: the
// F16 (or BF16) conversion that cuBLAS reads, or the q8_1 quantization that MMQ reads, both at offset 0 of the scratch
// (ggml_cuda_mul_mat_cublas_impl converts src1 there, ggml_cuda_mul_mat_q quantizes it there). The conversion (a read
// of the F32 activation and a write of its image) is skipped, the producer writes the image along with its result: one
// copy per activation, made once, shared by the products of the group. The prompt's products: the hyper-connection
// norm (10240 values per token, read by the down product; 4090, 131k: 646 us per norm, 0.85 s of conversions), the
// streams' mix (DSV4_HC_PRE, read by q/k/v and the like, or the BF16 router), the gated norm of the GDN output. Here
// the products whose src1 a node can image: the cuBLAS path computing in F16 or BF16, or MMQ with Q8_0 weights (the
// D4 layout), src1 2D, contiguous and of the producer's size. q8_ok: the producer writes whole blocks of 32 by whole
// warps (each caller's condition). GGML_CUDA_F16_IMAGE=0: the products convert it themselves (to compare).
static bool ggml_cuda_f16_image_enabled() {
    static const bool on = !getenv("GGML_CUDA_F16_IMAGE") || atoi(getenv("GGML_CUDA_F16_IMAGE")) != 0;
    return on;
}

// A product about to convert (or quantize) its src1 although a producer of it was given the group's scratch to write
// the image there (ggml_cuda_add_mmq_scratch's image_producer): the kernel that ran in the producer's place did not write
// it. It happened once silently (e917e6e53: a new fused kernel took the place of the hc norm, the image's writer, and
// 0.8 s of conversions came back at 131k on a 4090): now said once per producer (an INFO line), whatever fused it.
// The producer is src1's root or a node at most two sources above it (the RMS_NORM under a MUL by the weights, under
// a MUL by a sigmoid), the node that holds the scratch as its own source.
void ggml_cuda_f16_image_lost(const ggml_tensor * dst, const ggml_tensor * src1) {
    // GGML_CUDA_F16_IMAGE_TRACE=1 (diagnostic): every conversion / quantization of a product's src1, with its size and
    // whether a scratch (a group) was there, to find the activations no producer images
    static const bool trace = getenv("GGML_CUDA_F16_IMAGE_TRACE") != nullptr;
    if (trace) {
        const ggml_tensor * root = src1->view_src ? src1->view_src : src1;
        GGML_LOG_INFO("F16_CONVERT %s <- %s (%s, producer %s) %lld x %lld, scratch %d\n", dst->name, src1->name, root->name,
                ggml_op_desc(root), (long long) src1->ne[0], (long long) ggml_nrows(src1),
                dst->src[GGML_SCHED_SCRATCH_SRC] != nullptr);
    }
    const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
    if (!ggml_cuda_f16_image_enabled() || scratch_t == nullptr) {
        return;
    }
    const ggml_tensor * root = src1->view_src ? src1->view_src : src1;
    const ggml_tensor * cand[7] = { root };
    int n = 1;
    for (int a = 0; a < 2; a++) {
        const ggml_tensor * s1 = root->src[a];
        if (s1 == nullptr) {
            continue;
        }
        cand[n++] = s1;
        for (int b = 0; b < 2; b++) {
            if (s1->src[b]) {
                cand[n++] = s1->src[b];
            }
        }
    }
    for (int k = 0; k < n; k++) {
        const ggml_tensor * p = cand[k];
        if (p == dst || p->src[GGML_SCHED_SCRATCH_SRC] != scratch_t) {
            continue;
        }
        static std::mutex mu;
        static std::unordered_set<std::string> said;
        std::string stem = p->name;
        const size_t dash = stem.rfind('-');
        if (dash != std::string::npos && dash + 1 < stem.size() && isdigit((unsigned char) stem[dash + 1])) {
            stem.resize(dash);
        }
        const std::string key = std::string(ggml_op_desc(p)) + " " + stem;
        std::lock_guard<std::mutex> lock(mu);
        if (said.insert(key).second) {
            GGML_LOG_INFO("%s: %s %s should have written the image of %s for %s, which converts it (a fusion took its place?)\n",
                    __func__, ggml_op_desc(p), p->name, src1->name, dst->name);
        }
        return;
    }
}

bool ggml_cuda_dense_f16_applies(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
size_t ggml_cuda_dense_f16_min_bytes(const ggml_tensor * src0);
void ggml_cuda_dense_f16(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, char * w16, size_t w16_bytes,
        cudaStream_t stream, const void * x16 = nullptr, const ggml_cuda_dense_f16_res * res = nullptr);
bool ggml_cuda_dense_f16_image_applies(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// the image a product of out can read (ggml_cuda_img_kind), -1: none
static int ggml_cuda_f16_image_kind(const ggml_tensor * mm, const ggml_tensor * out, int device) {
    if (mm->op != GGML_OP_MUL_MAT || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
        return -1;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * root = src1->view_src ? src1->view_src : src1;
    if (root != out || src1->view_offs != 0 || src1->type != GGML_TYPE_F32 || !ggml_is_contiguously_allocated(src1) ||
            ggml_nelements(src1) != ggml_nelements(out)) {
        return -1;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (ggml_cuda_dense_prompt_takes(device, mm)) {
        return -1;   // it reads the F32 activation (dense-prompt.cu)
    }
    switch (ggml_cuda_mul_mat_get_path(src0, src1, mm, device)) {
        case GGML_CUDA_MM_CUBLAS: {
            // the gate products of the gated delta net read the F32 activation themselves (gdn-ab.cu)
            if (ggml_cuda_dense_f16_applies(cc, src0, src1, mm) || ggml_cuda_gdn_ab_applies(cc, mm)) {
                return -1;
            }
            const ggml_type t = ggml_cuda_cublas_compute_type(src0, src1, mm, cc);
            return t == GGML_TYPE_F16 ? GGML_CUDA_IMG_F16 : t == GGML_TYPE_BF16 ? GGML_CUDA_IMG_BF16 : -1;
        }
        case GGML_CUDA_MM_MMQ: {
            // the FP16 product (dense-f16.cu) reads the F32 activation itself: no image, which would keep it on MMQ
            if (ggml_cuda_dense_f16_applies(cc, src0, src1, mm)) {
                return -1;
            }
            int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY];
            const bool ok = mmq_get_q8_1_ds_layout(src0->type) == MMQ_Q8_1_DS_LAYOUT_D4 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                src1->ne[0] % MATRIX_ROW_PADDING == 0 && ggml_cuda_mmq_scratch_size(mm, cc, key) > 0;
            return ok ? GGML_CUDA_IMG_Q8_1_D4 : -1;
        }
        default:
            return -1;
    }
}

static bool ggml_cuda_f16_image_product(const ggml_tensor * mm, const ggml_tensor * out, int device) {
    return ggml_cuda_f16_image_kind(mm, out, device) >= 0;
}

// at the producer node i (writing out): where to write the image, none if nowhere. The scratch is the producer's own
// source (ggml_cuda_add_mmq_scratch gave it the products' scratch), live from it to the last product: nothing in between
// writes there. *mm_out: the first product of the group, whose key ggml_cuda_f16_image_written records
static ggml_cuda_img ggml_cuda_f16_image_target(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_tensor * out, const ggml_tensor ** mm_out, const bool q8_ok, bool * small = nullptr, const bool r8_ok = false) {
    const ggml_tensor * scratch_t = cgraph->nodes[i]->src[GGML_SCHED_SCRATCH_SRC];
    if (small) {
        *small = false;
    }
    if (!ggml_cuda_f16_image_enabled() || scratch_t == nullptr || scratch_t->data == nullptr) {
        static int said = 0;
        if (getenv("GGML_CUDA_HC_XN_LOG") && (out->flags & GGML_TENSOR_FLAG_HALF) && said < 12) {
            said++;
            GGML_LOG_INFO("no image for %s: its producer %s has %s\n", out->name, cgraph->nodes[i]->name, scratch_t ? "a scratch without memory" : "no scratch");
        }
        return {};
    }
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 16; j++) {
        const ggml_tensor * mm = cgraph->nodes[j];
        if (mm->op != GGML_OP_MUL_MAT || mm->src[GGML_SCHED_SCRATCH_SRC] != scratch_t) {
            continue;
        }
        if (r8_ok && ggml_cuda_dense_prompt_takes(ctx.device, mm) && out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) && mm->src[1]->data == out->data &&
                ggml_is_contiguously_allocated(mm->src[1]) && ggml_nelements(mm->src[1]) == ggml_nelements(out) && (uintptr_t) scratch_t->data % 16 == 0 &&
                ggml_nbytes(scratch_t) >= ggml_cuda_dense_prompt_bytes(mm->src[1]->ne[0], mm->src[1]->ne[1])) {
            *mm_out = mm;
            ggml_cuda_img img;
            img.p = scratch_t->data; img.kind = GGML_CUDA_IMG_R8; img.ne10 = mm->src[1]->ne[0]; img.ne11 = mm->src[1]->ne[1];
            return img;
        }
        const int kind = ggml_cuda_f16_image_kind(mm, out, ctx.device);
        const size_t need = kind == GGML_CUDA_IMG_Q8_1_D4 ? (size_t) ggml_nelements(out) / 128 * 144 :
                                                            (size_t) ggml_nelements(out) * sizeof(half);
        // a scratch reserved for the FP16 weight of the down only (ggml_cuda_hc_down16_planned_scratch): no room for the
        // q8_1 image, which the caller must not write (it takes the streams' FP16 image, or nothing)
        const bool too_small = ggml_nbytes(scratch_t) < need;
        if (kind < 0 || (kind == GGML_CUDA_IMG_Q8_1_D4 && !q8_ok) ||
                (too_small && !(small && kind == GGML_CUDA_IMG_Q8_1_D4 && (out->flags & GGML_TENSOR_FLAG_HALF)))) {
            // DIAGNOSTIC GGML_CUDA_HC_XN_LOG=1: why a prompt batch's producer gets no image
            static int said = 0;
            if (getenv("GGML_CUDA_HC_XN_LOG") && (out->flags & GGML_TENSOR_FLAG_HALF) && said < 12) {
                said++;
                GGML_LOG_INFO("no image for %s: product %s (%s weight [%lld %lld]), kind %d, q8 ok %d, scratch %zu bytes for %zu, half %d\n",
                    out->name, mm->name, ggml_type_name(mm->src[0]->type), (long long) mm->src[0]->ne[0], (long long) mm->src[0]->ne[1], kind,
                    (int) q8_ok, ggml_nbytes(scratch_t), need, (int) ((out->flags & GGML_TENSOR_FLAG_HALF) != 0));
            }
            return {};
        }
        if (small) {
            *small = too_small;
        }
        *mm_out = mm;
        ggml_cuda_img img;
        img.p    = scratch_t->data;
        img.kind = kind;
        img.ne10 = mm->src[1]->ne[0];
        img.ne11 = mm->src[1]->ne[1];
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        // GGML_CUDA_DENSE_KX_IMG: the image as the planes of dense-kx.cu when every product that would find it (the same
        // activation and scratch: the same key) takes that kernel; else the q8_1 blocks, read by mul_mat_q
        if (kind == GGML_CUDA_IMG_Q8_1_D4 && !too_small) {
            bool planes = true;
            for (int q = i + 1; q < cgraph->n_nodes && planes; q++) {
                const ggml_tensor * n = cgraph->nodes[q];
                if (n->op == GGML_OP_MUL_MAT && n->src[1] == mm->src[1] && n->src[GGML_SCHED_SCRATCH_SRC] == scratch_t) {
                    planes = ggml_cuda_dense_kx_image_ok(const_cast<ggml_backend_cuda_context &>(ctx), n);
                }
            }
            if (planes) {
                img.planes = true;
                img.ld     = ggml_cuda_dense_kx_act_ld(img.ne11);
            }
        }
#endif
        return img;
    }
    if (getenv("GGML_CUDA_HC_XN_LOG") && (out->flags & GGML_TENSOR_FLAG_HALF)) {
        std::string next;
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 16; j++) {
            const ggml_tensor * mm = cgraph->nodes[j];
            if (mm->op == GGML_OP_MUL_MAT) {
                const ggml_tensor * sc = mm->src[GGML_SCHED_SCRATCH_SRC];
                next += std::string(" ") + mm->name + ":" + (sc ? std::to_string(ggml_nbytes(sc)) : std::string("none")) + (sc == scratch_t ? "=" : "");
            }
        }
        GGML_LOG_INFO("no image for %s: no product on the producer's scratch (%zu bytes) among the next 16 nodes:%s\n", out->name,
            ggml_nbytes(scratch_t), next.c_str());
    }
    return {};
}

// an image written by a kernel fused from node first to node last, at first's launch, into the scratch of one of the later
// nodes: ggml-alloc makes that scratch live from its own node only, so it may still hold a tensor the fused nodes read or
// write (the block output and the residual, which die at hc_post, given to the RMS_NORM's scratch): no image then, the
// products convert their src1 themselves
// The gate chain the producers start with (SCALE, UNARY, SCALE at first .. first + 2: the gate of hc_post) is computed
// inside the kernel from the chain's raw input, which stays tested: its three outputs are never read nor written. The
// walk's placement frees them at hc_post and may give their memory to the products' scratch, born at the RMS_NORM
// (1 Dec.: node_88 at the scratch's offset in the first batch of 8 348 tokens, -ub 9536, the image refused, the
// normalized streams reserved at half computed whole outside the buffer, 326 MiB, then out of memory)
static ggml_cuda_img ggml_cuda_f16_image_if_free(const ggml_cgraph * cgraph, int first, int last, const ggml_cuda_img & img,
        const ggml_tensor * out, const size_t cap = SIZE_MAX) {
    if (!img.p) {
        return img;
    }
    const size_t n  = std::min(cap,
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                               img.planes ? ggml_cuda_dense_kx_act_bytes(img.ne10, img.ne11) :
#endif
                               img.kind == GGML_CUDA_IMG_Q8_1_D4 ? (size_t) ggml_nelements(out) / 128 * 144 :
                                                                         (size_t) ggml_nelements(out) * sizeof(half));
    const char * a0 = (const char *) img.p, * a1 = a0 + n;
    const auto overlaps = [&](const ggml_tensor * t) {
        if (t == nullptr || t->data == nullptr) {
            return false;
        }
        const char * b0 = (const char *) t->data, * b1 = b0 + ggml_cuda_nbytes_own(t);
        return a0 < b1 && b0 < a1;
    };
    static const bool trace = getenv("GGML_CUDA_F16_IMAGE_TRACE") != nullptr;
    const bool gate_chain = first + 3 <= last && cgraph->nodes[first]->op == GGML_OP_SCALE && cgraph->nodes[first + 1]->op == GGML_OP_UNARY &&
        cgraph->nodes[first + 2]->op == GGML_OP_SCALE && cgraph->nodes[first + 3]->op == GGML_OP_DSV4_HC_POST;
    for (int j = first; j <= last; j++) {
        const ggml_tensor * t = cgraph->nodes[j];
        for (int s = -1; s < GGML_SCHED_SCRATCH_SRC; s++) {
            const ggml_tensor * u = s < 0 ? t : t->src[s];
            if (gate_chain && u && (u == cgraph->nodes[first] || u == cgraph->nodes[first + 1] || u == cgraph->nodes[first + 2])) {
                continue;
            }
            if (overlaps(u)) {
                if (trace) {
                    fprintf(stderr, "F16_IMAGE_TRACE %s: no image, its scratch holds %s (read or written by the fused nodes)\n",
                            out->name, u->name);
                    fprintf(stderr, "F16_IMAGE_TRACE   image [%p, +%zu) cap %zu kind %d; node %d %s (%s) src %d: %s %s [%p, +%zu) view_src %s flags %d; fused %d..%d:",
                            img.p, n, cap, img.kind, j, t->name, ggml_op_name(t->op), s, u->name, ggml_op_name(u->op), u->data, ggml_cuda_nbytes_own(u),
                            u->view_src ? u->view_src->name : "-", (int) u->flags, first, last);
                    for (int q = first; q <= last; q++) {
                        fprintf(stderr, " %d:%s(%s)", q, cgraph->nodes[q]->name, ggml_op_name(cgraph->nodes[q]->op));
                    }
                    {
                        const auto off = [](const ggml_tensor * x) -> long long {
                            if (!x || !x->buffer) return -1;
                            return (long long) ((const char *) x->data - (const char *) ggml_backend_buffer_get_base(x->buffer));
                        };
                        const ggml_tensor * sc = nullptr;
                        for (int q = first; q <= last && !sc; q++) {
                            if (cgraph->nodes[q]->src[GGML_SCHED_SCRATCH_SRC] && cgraph->nodes[q]->src[GGML_SCHED_SCRATCH_SRC]->data == img.p) sc = cgraph->nodes[q]->src[GGML_SCHED_SCRATCH_SRC];
                        }
                        fprintf(stderr, "\nF16_IMAGE_TRACE   offsets in their buffer: %s %lld (buffer %p), scratch %s %lld (buffer %p, %zu bytes)",
                            u->name, off(u), (void *) u->buffer, sc ? sc->name : "?", off(sc), sc ? (void *) sc->buffer : nullptr, sc ? ggml_nbytes(sc) : 0);
                    }
                    fprintf(stderr, "\n");
                }
                return {};
            }
        }
    }
    return img;
}

// after the producer's launch: the products of mm's group find their src1 converted (their reuse test)
static void ggml_cuda_f16_image_written(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_cuda_img & img) {
    if (img.kind == GGML_CUDA_IMG_R8) {
        ctx.mmq_scratch_last = nullptr;
        ctx.dnp_scratch = mm->src[GGML_SCHED_SCRATCH_SRC]; ctx.dnp_x = mm->src[1]->data; ctx.dnp_m = (int) img.ne11; ctx.dnp_k = (int) img.ne10;
        return;
    }
    int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (img.kind == GGML_CUDA_IMG_Q8_1_D4) {
        ggml_cuda_mmq_scratch_size(mm, cc, key);
    } else {
        ggml_cuda_cublas_src1_key(mm->src[1], mm, ggml_cuda_cublas_compute_type(mm->src[0], mm->src[1], mm, cc), key);
    }
    ctx.mmq_scratch_last = mm->src[GGML_SCHED_SCRATCH_SRC];
    memcpy(ctx.mmq_scratch_key, key, sizeof(key));
    ctx.kx_planes = img.planes ? mm->src[GGML_SCHED_SCRATCH_SRC] : nullptr;   // GGML_CUDA_DENSE_KX_IMG
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (ctx.screen_mm != nullptr && ctx.screen_mm == dst) {   // ggml_cuda_screen_match
        ggml_cuda_screen_mul(ctx, src1, dst);
        return;
    }
    if (src0->type == GGML_TYPE_Q4_G && ggml_cuda_head_planes_is(src0)) {
        ggml_cuda_head_planes_mul(ctx, src0, src1, dst);
        return;
    }
    // GGML_CUDA_HC_TILES: a hyper-connection matrix in tiles, read as it is by the products of up to 8 tokens without q8_1, by
    // MMQ and by cuBLAS's conversion; its rows back for the others
    if (ggml_cuda_hc_tiles_any(src0)) {
        if (ggml_cuda_dense_tiles_mul(ctx, src0, src1, dst)) {   // GGML_CUDA_DENSE_TILES
            return;
        }
        const ggml_cuda_mul_mat_path p = ggml_cuda_mul_mat_get_path(src0, src1, dst, ctx.device);
        if (src0->view_src || (p != GGML_CUDA_MM_Q8_0_F16 && p != GGML_CUDA_MM_Q8_0_F32 && p != GGML_CUDA_MM_CUBLAS && p != GGML_CUDA_MM_MMQ)) {
            const ggml_cuda_hc_tiles_plain w0(ctx, src0);
            ggml_cuda_mul_mat(ctx, w0.w, src1, dst);
            return;
        }
    }
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ctx.x16_mm == dst) {
        // its activation is an FP16 image (ggml_cuda_hc_down16 checked the product and its scratch): the FP16 product,
        // the weight decoded into the scratch
        const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
        ctx.mmq_scratch_last = nullptr;
        ggml_cuda_dense_f16(src0, src1, dst, (char *) scratch_t->data, ggml_nbytes(scratch_t), ctx.stream(), ctx.x16_p,
                ctx.x16_res.x ? &ctx.x16_res : nullptr);
        ctx.x16_mm = nullptr;
        ctx.x16_res = ggml_cuda_dense_f16_res();
        return;
    }

    // GGML_CUDA_HEAD_TILES: the q6_K LM head in tiles of 16 rows, its products on the tiles; a product they do not serve
    // (a view of the head, another activation) reads the rows written in the pool
    if (src0->type == GGML_TYPE_Q6_K && ggml_cuda_head_tiles_mul_mat(ctx, src0, src1, dst)) {
        return;
    }
    const ggml_cuda_head_tiles_plain head_rows(ctx, src0->type == GGML_TYPE_Q6_K ? src0 : nullptr);
    if (head_rows.w != nullptr) {
        src0 = head_rows.w;
    }

    // GGML_CUDA_HEAD_PRUNE: the LM head in planes, read only by its own kernels
    if (src0->type == GGML_TYPE_Q8_0 && ggml_cuda_head_prune_planar(src0)) {
        ggml_cuda_head_prune_mul_mat(ctx, src0, src1, dst);
        return;
    }

    ggml_cuda_mul_mat_path path = ggml_cuda_mul_mat_get_path(src0, src1, dst, ctx.device);
    if (path == GGML_CUDA_MM_FWHT) {
        if (ggml_cuda_op_fwht(ctx, src1, dst)) {
            return;
        }
        path = ggml_cuda_mul_mat_get_path(src0, src1, dst, ctx.device, /*fwht =*/ false);
    }

    switch (path) {
        case GGML_CUDA_MM_FWHT:
            GGML_ABORT("fatal error");
        case GGML_CUDA_MM_MMVF:
            ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
            return;
        case GGML_CUDA_MM_MMVF_T: {
            ggml_tensor dst_vec = *dst;
            dst_vec.ne[0] = ne11;
            dst_vec.ne[1] = 1;
            dst_vec.nb[1] = dst_vec.nb[0]*ne11;
            dst_vec.nb[2] = dst_vec.nb[1];
            dst_vec.nb[3] = dst_vec.nb[1];
            ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
            return;
        }
        case GGML_CUDA_MM_MMF:
            if (ggml_cuda_mul_mat_few(ctx, src0, src1, dst)) {
                return;
            }
            ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
            return;
        case GGML_CUDA_MM_MMVQ:
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
            return;
        case GGML_CUDA_MM_MMQ:
            // RDNA3, a prompt batch against Q4_K/Q4_G weights: the FP16 product (dense-f16.cu), its FP16 weight
            // in the MMQ scratch (or pool memory), in place of MMQ's q8_1 activation and int8 WMMA
            if (ggml_cuda_dense_f16_applies(ggml_cuda_info().devices[ctx.device].cc, src0, src1, dst)) {
                const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
                const size_t w16_min = ggml_cuda_dense_f16_min_bytes(src0);
                const bool   in_scratch = scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= w16_min &&
                    (uintptr_t) scratch_t->data % 16 == 0;
                ggml_cuda_pool_alloc<char> w16_pool(ctx.pool());
                const size_t w16_bytes = in_scratch ? ggml_nbytes(scratch_t) : w16_min;
                char * w16 = in_scratch ? (char *) scratch_t->data : w16_pool.alloc(w16_bytes);
                ctx.mmq_scratch_last = nullptr;
                ggml_cuda_dense_f16(src0, src1, dst, w16, w16_bytes, ctx.stream());
                return;
            }
            ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
            return;
        case GGML_CUDA_MM_CUBLAS:
#if defined(GGML_USE_HIP)
            if (ggml_cuda_mul_mat_few(ctx, src0, src1, dst)) {
                return;
            }
#endif
            // RDNA3, a prompt batch against BF16 weights: the FP16 product (dense-f16.cu), its FP16 weight in the scratch
            if (ggml_cuda_dense_f16_applies(ggml_cuda_info().devices[ctx.device].cc, src0, src1, dst)) {
                const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
                const size_t w16_min = ggml_cuda_dense_f16_min_bytes(src0);
                const bool   in_scratch = scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= w16_min &&
                    (uintptr_t) scratch_t->data % 16 == 0;
                ggml_cuda_pool_alloc<char> w16_pool(ctx.pool());
                const size_t w16_bytes = in_scratch ? ggml_nbytes(scratch_t) : (size_t) ne01*ne00*sizeof(half);
                char * w16 = in_scratch ? (char *) scratch_t->data : w16_pool.alloc(w16_bytes);
                ctx.mmq_scratch_last = nullptr;
                ggml_cuda_dense_f16(src0, src1, dst, w16, w16_bytes, ctx.stream());
                return;
            }
            ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
            return;
        case GGML_CUDA_MM_Q8_0_F32:
            ggml_cuda_mul_mat_q8_0_f32(ctx, src0, src1, dst);
            return;
        case GGML_CUDA_MM_Q8_0_F16:
            ggml_cuda_mul_mat_q8_0_f16(ctx, src0, src1, dst);
            return;
    }
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= ggml_cuda_mmid_mmvq_max(src0->type, cc)) {
                return false;
            }
        } else if (GGML_CUDA_CC_IS_AMD(cc)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// the path ggml_cuda_mul_mat_id takes for this node is MMQ (keep in line with it)
bool ggml_cuda_mul_mat_id_uses_mmq(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type) ? dst->ne[2] <= ggml_cuda_mmid_mmvq_max(src0->type, cc) : GGML_CUDA_CC_IS_AMD(cc)) {
            return false;
        }
    }
    return ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2]);
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    // a prefill reading experts in place: only MMQ reads the table of their addresses (ggml_cuda_moe_prefill_table)
    GGML_ASSERT(!ggml_cuda_moe_prefill_table(src0->data) || ggml_cuda_mul_mat_id_uses_mmq(dst));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = ggml_cuda_mmid_mmvq_max(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else {
                if (GGML_CUDA_CC_IS_AMD(cc)) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    // the stream drained first the way ggml_backend_cuda_synchronize does it: a hosted MoE block or a host rows node (PLE)
    // queued before this node waits for this thread, and a copy to pageable memory blocks inside the runtime without
    // serving them (a deadlock: IQ3_S experts on RDNA2, a prompt's last 5 - 8 tokens after the cached system prompt)
    if (!ggml_cuda_moe_hosted_wait((void *) stream, nullptr, ctx.device)) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;
        // MMQ reads its operands from dst (ggml_cuda_mmq_scratch_size): an expert's slice under MMQ's batch limit while
        // the node's tokens are over it (Volta: cuBLAS from 64 tokens, #158) dereferenced a null src[0]
        dst_slice.op     = GGML_OP_MUL_MAT;
        dst_slice.src[0] = &src0_slice;
        dst_slice.src[1] = &src1_slice;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

// ggml_mul_mat_id_sum outside the grouped block (mmq.cu): every product into pool memory, then each token's rows
// weighted and summed in the order of its slots by the weighted reduction kernel (the graph's mul and adds)
// GGML_CUDA_MOE_SUM_MMQ=1 (off by default): MMQ's summed variant, as the grouped block's down (mmq.cu): each row's
// product weighted and added into its token's row of the zeroed output (atomic adds: the order of the adds, so the last
// bits, vary from run to run), no [ne0, n_used, n_tokens] products in pool memory nor reduction
static bool ggml_cuda_moe_sum_mmq_on() {
    static const bool on = getenv("GGML_CUDA_MOE_SUM_MMQ") && atoi(getenv("GGML_CUDA_MOE_SUM_MMQ")) != 0;
    return on;
}

static void ggml_cuda_mul_mat_id_sum(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[2], * w = dst->src[3];
    const int64_t ne0 = dst->ne[0], nu = ids->ne[0], nt = ids->ne[1];
    {
        const bool sum_mmq = ggml_cuda_moe_sum_mmq_on();
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
        // the weights: [1, n_used, n_tokens] as the graph builds them (llama-graph), or [n_used, n_tokens]
        if (sum_mmq && nt > MMVQ_MAX_BATCH_SIZE && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
                ggml_nelements(w) == nu*nt && ggml_is_contiguous(dst) && dst->ne[1] == 1 &&
                ggml_is_quantized(src0->type) && ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], src0->ne[2]) &&
                ggml_cuda_mul_mat_q_summed_ok(src0, dst, cc)) {
            ggml_tensor p = *dst;
            p.ne[1] = nu; p.nb[1] = ne0*sizeof(float); p.nb[2] = p.nb[1]; p.nb[3] = p.nb[2]*nt;
            p.src[3] = nullptr;
            p.op_params[GGML_MUL_MAT_ID_SUM_PARAM] = 0;
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), ctx.stream()));
            ggml_cuda_mul_mat_q_summed(ctx, src0, src1, ids, &p, (const float *) w->data, (int) nu);
            return;
        }
        // the products in pool memory, outside the compute buffer the cache lends (#47): said once
        static bool said = false;
        if (!said) {
            said = true;
            GGML_LOG_WARN("%s: %s (%s, %lld tokens) summed from products in pool memory (%.0f MiB)%s\n", __func__, dst->name,
                    ggml_type_name(src0->type), (long long) nt, ne0*nu*nt*sizeof(float)/1048576.0,
                    sum_mmq ? "" : ", GGML_CUDA_MOE_SUM_MMQ=1 sums them in place");
        }
    }
    ggml_cuda_pool_alloc<float> prod(ctx.pool(), ne0*nu*nt);
    ggml_tensor p = *dst;
    p.ne[1] = nu; p.nb[1] = ne0*sizeof(float); p.nb[2] = p.nb[1]*nu; p.nb[3] = p.nb[2]*nt;
    p.data = prod.get();
    p.src[3] = nullptr;
    p.op_params[GGML_MUL_MAT_ID_SUM_PARAM] = 0;
    ggml_cuda_mul_mat_id(ctx, &p);
    // the graph's weighted reduction kernel (the same arithmetic as the mul and adds it fuses): the same bits
    ggml_cuda_op_moe_weighted_reduction(ctx, &p, nullptr, w, dst, nullptr, nullptr);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    // GGML_CUDA_HC_TILES: a matrix in tiles read by another op than a product (none in our graphs): its rows back first
    for (int k = 0; k < GGML_MAX_SRC; k++) {
        if ((k > 0 || dst->op != GGML_OP_MUL_MAT) && ggml_cuda_hc_tiles_any(dst->src[k])) {
            const ggml_cuda_hc_tiles_plain w(ctx, dst->src[k]);
            ggml_tensor d = *dst;
            d.src[k] = const_cast<ggml_tensor *>(w.w);
            return ggml_cuda_compute_forward(ctx, &d);
        }
        // GGML_CUDA_HEAD_TILES: the same for the LM head held in tiles (GET_ROWS of a tied head, any other reader)
        if ((k > 0 || dst->op != GGML_OP_MUL_MAT) && dst->src[k] != nullptr && dst->src[k]->type == GGML_TYPE_Q6_K &&
                ggml_cuda_head_tiles_placed(dst->src[k])) {
            const ggml_cuda_head_tiles_plain w(ctx, dst->src[k]);
            ggml_tensor d = *dst;
            d.src[k] = const_cast<ggml_tensor *>(w.w);
            return ggml_cuda_compute_forward(ctx, &d);
        }
        // GGML_CUDA_Q4G_TILES: the same for a Q4_G weight in tiles (its products take the tiles, or the rows themselves)
        // src[2] of a product is the basis of its screen (dflash-screen.cuh), read in tiles or not at all
        if ((k == 1 || dst->op != GGML_OP_MUL_MAT) && dst->src[k] != nullptr && dst->src[k]->type == GGML_TYPE_Q4_G &&
                ggml_cuda_q4g_tiles_any(dst->src[k])) {
            const ggml_cuda_q4g_tiles_plain w(ctx, dst->src[k]);
            ggml_tensor d = *dst;
            d.src[k] = const_cast<ggml_tensor *>(w.w);
            return ggml_cuda_compute_forward(ctx, &d);
        }
    }
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            if (ggml_mul_mat_id_is_sum(dst)) {
                ggml_cuda_mul_mat_id_sum(ctx, dst);
            } else {
                ggml_cuda_mul_mat_id(ctx, dst);
            }
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_CONV_DIL:
            ggml_cuda_op_ssm_conv_dil(ctx, dst);
            break;
        case GGML_OP_PLE_MIX:
            ggml_cuda_op_ple_mix(ctx, dst);
            break;
        case GGML_OP_DFLASH_CONV:
            if (ctx.q4g_act == dst) {   // done with its INT8 rows (ggml_cuda_q4g_tiles_conv)
                break;
            }
            ggml_cuda_op_dflash_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            if (ctx.screen_mm != nullptr && ctx.screen_mm == dst->src[0]) {   // ggml_cuda_screen_match
                ggml_cuda_screen_top_k(ctx, dst);
                ctx.screen_mm = nullptr;
                break;
            }
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_QSA_SELECT:
            ggml_cuda_op_qsa_select(ctx, dst);
            break;
        case GGML_OP_QSA_DECODE:
            ggml_cuda_op_qsa_decode(ctx, dst);
            break;
        case GGML_OP_DRAW:
            ggml_cuda_op_draw(ctx, dst);
            break;
        case GGML_OP_WIN_ATTN:
            if (ggml_get_op_params_i32(dst, 0) == 1) {
                ggml_cuda_op_glob_attn(ctx, dst);   // ggml_glob_attn
                break;
            }
            if (ggml_get_op_params_i32(dst, 0) == 2) {
                ggml_cuda_op_draft_attn(ctx, dst);   // ggml_draft_attn
                break;
            }
            ggml_cuda_op_win_attn(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

#if defined(GGML_USE_HIP)
// While a graph that waits for a fill of the MoE cache is queued on a compute stream (k_moe_split_wait: the hosted MoE
// dispatcher moves an expert to the GPU and the graph waits for its copy, ggml_backend_cuda_context::split_wait_queued),
// the stream's asynchronous copies to and from pinned host memory are made by a kernel on that stream, not by an SDMA
// engine. ROCr has one command ring per engine for the whole process (amd_gpu_agent.cpp) and a copy that depends on
// earlier work waits in it (a POLL_REGMEM packet, amd_blit_sdma.cpp), holding back every copy behind it. The outputs of
// a graph (logits, MTP hidden states, sampled tokens) are queued right after it, so they wait for its end; the fill it
// waits for could queue behind them in the same ring: a deadlock (seen with the logits, 970 KiB a token, ahead of a fill
// that found no free engine and fell back to engine 0). The kernel runs alone on its stream; reading or writing host
// memory from a kernel slows the kernels of other queues running meanwhile (tests/tlbbench: 3.6 -> 9.3 us), which is
// why the prefill's copies (MTP hidden states, 320 MiB a batch, while the draft computes) keep the engines: made by a
// kernel, the prefill with MTP fell from 1066 to 830 t/s. Up to 16 KiB ROCm uses a kernel already
// (GPU_FORCE_BLIT_COPY_SIZE).
static constexpr size_t ggml_cuda_host_copy_kernel_min = 16 << 10;
static constexpr int    ggml_cuda_host_copy_kernel_blocks = 16;
static __global__ void k_ggml_cuda_host_copy(const char * __restrict__ src, char * __restrict__ dst, size_t n) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t t = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t done = 0;
    if ((((uintptr_t) src | (uintptr_t) dst) & 15) == 0) {
        for (size_t i = t; i < n / 16; i += stride) {
            ((int4 *) dst)[i] = ((const int4 *) src)[i];
        }
        done = n / 16 * 16;
    }
    for (size_t i = done + t; i < n; i += stride) {
        dst[i] = src[i];
    }
}
// the device address of pinned host memory, or nullptr (pageable memory: left to cudaMemcpyAsync)
static void * ggml_cuda_pinned_device_ptr(const void * host) {
    hipPointerAttribute_t attr;
    if (hipPointerGetAttributes(&attr, host) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    if (attr.type != hipMemoryTypeHost || !attr.devicePointer) {
        return nullptr;
    }
    return (char *) attr.devicePointer + ((const char *) host - (const char *) attr.hostPointer);
}
// true when the copy was queued; to_host: dst is the host side, else src
static bool ggml_cuda_host_copy_by_kernel(void * dst, const void * src, size_t size, bool to_host, cudaStream_t stream) {
    if (size <= ggml_cuda_host_copy_kernel_min) {
        return false;
    }
    void * dev = ggml_cuda_pinned_device_ptr(to_host ? dst : src);
    if (!dev) {
        return false;
    }
    k_ggml_cuda_host_copy<<<ggml_cuda_host_copy_kernel_blocks, 256, 0, stream>>>(
        to_host ? (const char *) src : (const char *) dev, to_host ? (char *) dev : (char *) dst, size);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
// rows of width bytes, src's spitch apart, to dst's dpitch apart (src read with its pitch: the experts of a packed
// layer are an entry apart in the file, and an expert copied as if they were contiguous came back as other bytes)
static __global__ void k_ggml_cuda_host_copy_rows(const char * __restrict__ src, char * __restrict__ dst,
                                                  size_t width, size_t spitch, size_t dpitch, size_t rows) {
    const size_t n = rows * width;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t r = i / width;
        const size_t c = i - r * width;
        dst[r * dpitch + c] = src[r * spitch + c];
    }
}

static bool ggml_cuda_host_copy_rows_by_kernel(char * dst, size_t dpitch, const void * src, size_t spitch,
                                               size_t width, size_t height, cudaStream_t stream) {
    if (width * height <= ggml_cuda_host_copy_kernel_min) {
        return false;
    }
    void * dev = ggml_cuda_pinned_device_ptr(src);
    if (!dev) {
        return false;
    }
    const bool flat = height <= 1 || (dpitch == width && spitch == width);
    if (flat) {
        k_ggml_cuda_host_copy<<<ggml_cuda_host_copy_kernel_blocks, 256, 0, stream>>>(
            (const char *) dev, dst, width * height);
    } else {
        k_ggml_cuda_host_copy_rows<<<ggml_cuda_host_copy_kernel_blocks, 256, 0, stream>>>(
            (const char *) dev, dst, width, spitch, dpitch, height);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// host memory the runtime does not know, or knows without a device address: pageable
static bool ggml_cuda_host_ptr_pageable(const void * p) {
    hipPointerAttribute_t attr;
    if (hipPointerGetAttributes(&attr, p) != hipSuccess) {
        (void) hipGetLastError();
        return true; // plain host memory (the model file's mapping)
    }
    return attr.type != hipMemoryTypeDevice && !attr.devicePointer;
}

// A pageable host source cannot go to hipMemcpyAsync either: ROCm stages such a copy through
// internal pinned buffers, each chunk waiting for its SDMA completion on the one command ring the
// process shares, and a ring held back by other work never lets it finish (a prefill's experts
// copied from the model file's mapping, multi-card: most experts mapped, not registered, froze
// there for good). The CPU fills a pinned bounce buffer, a kernel moves it: the compute engine,
// never the ring. A slot is free for reuse once its kernel ends, an event on the stream right
// after it; the event is polled through ggml_cuda_moe_hosted_wait, which serves the stream's
// hosted MoE blocks meanwhile (they wait for this thread, and would otherwise hold the kernel,
// and with it every copy after it, back for good)
static constexpr size_t ggml_cuda_host_bounce_bytes = 16 << 20;
static constexpr int    ggml_cuda_host_bounce_slots = 4;
struct ggml_cuda_host_bounce {
    char *     host = nullptr; // the slots, pinned
    void *     dev = nullptr;  // the same, as the device sees it
    cudaEvent_t done[ggml_cuda_host_bounce_slots] = {};
    cudaEvent_t entry = nullptr;   // the caller's stream at the call: the kernels start after its earlier work
    cudaStream_t stream = nullptr; // the kernels' own: never a graph, so a slot's event tracks its kernel alone
    std::mutex mu;
    int next = 0; // the slot the next copy takes, round-robin
};
static ggml_cuda_host_bounce g_host_bounce[GGML_CUDA_MAX_DEVICES];

static void ggml_cuda_host_bounce_wait(cudaEvent_t event) {
    if (!ggml_cuda_moe_hosted_wait(nullptr, event, -1)) {
        CUDA_CHECK(cudaEventSynchronize(event));
    }
}

// copies rows of 'width' bytes (strided in src and dst) from pageable host memory; true when done.
// Small copies stay with cudaMemcpyAsync, whose staged path returns
bool ggml_cuda_host_copy_bounce(char * dst, size_t dpitch, const char * src, size_t spitch,
                                size_t width, size_t height, void * stream_v) {
    cudaStream_t stream = (cudaStream_t) stream_v;
    if (width == 0 || height == 0 || width * height <= ggml_cuda_host_copy_kernel_min ||
        !ggml_cuda_host_ptr_pageable(src)) {
        return false;
    }
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    ggml_cuda_host_bounce & b = g_host_bounce[device];
    std::lock_guard<std::mutex> lock(b.mu);
    if (!b.host) {
        const size_t bytes = (size_t) ggml_cuda_host_bounce_slots * ggml_cuda_host_bounce_bytes;
        if (hipHostMalloc((void **) &b.host, bytes, hipHostMallocPortable | hipHostMallocCoherent) != hipSuccess ||
            !b.host || !(b.dev = ggml_cuda_pinned_device_ptr(b.host))) {
            (void) hipGetLastError();
            b.host = nullptr;
            return false;
        }
        for (int i = 0; i < ggml_cuda_host_bounce_slots; ++i) {
            if (cudaEventCreateWithFlags(&b.done[i], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                for (int j = 0; j < i; ++j) {
                    (void) cudaEventDestroy(b.done[j]);
                    b.done[j] = nullptr;
                }
                b.host = nullptr;
                return false;
            }
        }
        if (ggml_cuda_stream_create(&b.stream, hipStreamDefault) != hipSuccess ||
            cudaEventCreateWithFlags(&b.entry, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            for (int i = 0; i < ggml_cuda_host_bounce_slots; ++i) {
                (void) cudaEventDestroy(b.done[i]);
                b.done[i] = nullptr;
            }
            b.entry = nullptr;
            b.host = nullptr;
            return false;
        }
    }
    // The kernels write dst from their own stream, so they must first wait for what the caller's stream queued before
    // this copy: a cudaMemcpyAsync on that stream did. Without it they overwrote memory still being read: a prefill ring
    // entry (its copy stream had waited for the group that reads it last) or a prefetch slot (the previous layer's
    // kernels): on an RX 7800 XT under Windows, where every expert is copied from the mapping, 100k-token prompts
    // answered "!!!!..." and generation at that depth fell from ~67 to ~42 t/s with the MTP draft's acceptance from 0.77
    // to 0.15. A capturing caller cannot hand an event to another stream: its copy stays with cudaMemcpyAsync
    {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
        CUDA_CHECK(cudaEventRecord(b.entry, stream));
        CUDA_CHECK(cudaStreamWaitEvent(b.stream, b.entry, 0));
    }
    const bool flat = height <= 1 || (dpitch == width && spitch == width);
    const size_t total = flat ? width * height : 0;
    for (size_t off = 0; flat ? off < total : off < height; ) {
        const int slot = b.next;
        b.next = (b.next + 1) % ggml_cuda_host_bounce_slots;
        ggml_cuda_host_bounce_wait(b.done[slot]);
        char * s = (char *) b.dev + (size_t) slot * ggml_cuda_host_bounce_bytes;
        char * d = flat ? dst + off : dst + off * dpitch;
        size_t n = 0, rows = 0;
        if (flat) {
            n = std::min(total - off, ggml_cuda_host_bounce_bytes);
            memcpy(b.host + (size_t) slot * ggml_cuda_host_bounce_bytes, src + off, n);
            k_ggml_cuda_host_copy<<<ggml_cuda_host_copy_kernel_blocks, 256, 0, b.stream>>>((const char *) s, d, n);
        } else {
            rows = std::min(height - off, std::max<size_t>(1, ggml_cuda_host_bounce_bytes / width));
            for (size_t i = 0; i < rows; i++) {
                memcpy(b.host + (size_t) slot * ggml_cuda_host_bounce_bytes + i * width,
                       src + (off + i) * spitch, width);
            }
            k_ggml_cuda_host_copy_rows<<<ggml_cuda_host_copy_kernel_blocks, 256, 0, b.stream>>>(
                (const char *) s, d, width, width, dpitch, rows);   // the slot's rows packed
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(b.done[slot], b.stream));
        // the caller's stream: its consumers (a graph, a prefetch slot's ready event) read the copy
        CUDA_CHECK(cudaStreamWaitEvent(stream, b.done[slot], 0));
        off += flat ? ggml_cuda_host_bounce_bytes : rows;
    }
    return true;
}
#endif

// The scheduler's small inputs from pinned host memory (ggml_backend_cuda_host_buffer_type, mapped at the same address
// on the device), copied by one kernel launch per split instead of one copy each (~30 per MTP step, ~1.9 us of host time
// and a small blit kernel each). ggml_backend_set_tensors_async, through the registry's proc address
#define GGML_CUDA_SET_TENSORS_MAX 32
struct ggml_cuda_set_tensors_args {
    const char * src[GGML_CUDA_SET_TENSORS_MAX];
    char *       dst[GGML_CUDA_SET_TENSORS_MAX];
    uint32_t     size[GGML_CUDA_SET_TENSORS_MAX];
};
static __global__ void k_ggml_cuda_set_tensors(const ggml_cuda_set_tensors_args a) {
    const char * __restrict__ src = a.src[blockIdx.x];
    char * __restrict__       dst = a.dst[blockIdx.x];
    const uint32_t n = a.size[blockIdx.x];
    uint32_t done = 0;
    if ((((uintptr_t) src | (uintptr_t) dst) & 15) == 0) {
        for (uint32_t i = threadIdx.x; i < n / 16; i += blockDim.x) {
            ((int4 *) dst)[i] = ((const int4 *) src)[i];
        }
        done = n / 16 * 16;
    }
    for (uint32_t i = done + threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// n contiguous copies src[i] -> dst[i] (same sizes) on the backend's stream; false, nothing queued, when a source is not
// in the CUDA host buffer type, a destination not in this device's buffer, or there are too many
static bool ggml_backend_cuda_set_tensors_async(ggml_backend_t backend, int n, ggml_tensor * const * dst, const ggml_tensor * const * src) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (n <= 0 || n > GGML_CUDA_SET_TENSORS_MAX) {
        return false;
    }
    ggml_backend_buffer_type_t host_buft = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_type_t dev_buft  = ggml_backend_cuda_buffer_type(cuda_ctx->device);
    ggml_cuda_set_tensors_args a;
    int nb = n;   // blocks
    for (int i = 0; i < n; i++) {
        const ggml_tensor * s = src[i];
        const ggml_tensor * d = dst[i];
        ggml_backend_buffer_t sb = s->view_src ? s->view_src->buffer : s->buffer;
        ggml_backend_buffer_t db = d->view_src ? d->view_src->buffer : d->buffer;
        if (!sb || sb->buft != host_buft || !db || db->buft != dev_buft || ggml_nbytes(s) != ggml_nbytes(d) ||
            ggml_nbytes(s) > UINT32_MAX || ggml_cuda_head_tiles_placed(d) || ggml_cuda_q4g_tiles_any(d)) {   // GGML_CUDA_HEAD_TILES: by the synchronous write
            return false;
        }
        a.src[i]  = (const char *) s->data;
        a.dst[i]  = (char *) d->data;
        a.size[i] = (uint32_t) ggml_nbytes(s);
    }
    // 4 KiB is one read of 256 threads: the rest of a longer copy to more blocks, while there are any
    for (int i = 0; i < nb; i++) {
        constexpr uint32_t chunk = 4096;
        if (a.size[i] > chunk && nb < GGML_CUDA_SET_TENSORS_MAX) {
            a.src[nb]  = a.src[i] + chunk;
            a.dst[nb]  = a.dst[i] + chunk;
            a.size[nb] = a.size[i] - chunk;
            a.size[i]  = chunk;
            nb++;
        }
    }
    ggml_cuda_set_device(cuda_ctx->device);
    k_ggml_cuda_set_tensors<<<nb, 256, 0, cuda_ctx->stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    if (ggml_cuda_hc_tiles_tracks(tensor) || ggml_cuda_head_tiles_placed(tensor) || ggml_cuda_q4g_tiles_any(tensor) || ggml_cuda_kv4t_root(tensor) != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        ggml_backend_cuda_buffer_set_tensor(buf, tensor, data, offset, size);
        return;
    }

#if defined(GGML_USE_HIP)
    // a pinned source by a kernel only while a hosted MoE block is queued (a DMA would wait behind its kernels on the
    // SDMA ring), else the DMA engine, faster; a pageable source by the bounce buffer (ROCclr would stage it on the ring)
    ggml_cuda_set_device(cuda_ctx->device);   // the kernel paths launch on this device's stream
    if ((cuda_ctx->split_wait_queued &&
         ggml_cuda_host_copy_by_kernel((char *) tensor->data + offset, data, size, false, cuda_ctx->stream())) ||
        ggml_cuda_host_copy_bounce((char *) tensor->data + offset, 0, (const char *) data, 0, size, 1,
                                   cuda_ctx->stream())) {
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    if (ggml_cuda_hc_tiles_any(tensor) || ggml_cuda_head_tiles_placed(tensor) || ggml_cuda_q4g_tiles_any(tensor) || ggml_cuda_kv4t_root(tensor) != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        ggml_backend_cuda_buffer_get_tensor(buf, tensor, data, offset, size);
        return;
    }

#if defined(GGML_USE_HIP)
    if (cuda_ctx->split_wait_queued &&
        ggml_cuda_host_copy_by_kernel(data, (const char *) tensor->data + offset, size, true, cuda_ctx->stream())) {
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    if (ggml_cuda_hc_tiles_tracks(tensor) || ggml_cuda_head_tiles_placed(tensor) || ggml_cuda_q4g_tiles_any(tensor) || ggml_cuda_kv4t_root(tensor) != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        ggml_backend_cuda_buffer_set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }

#if defined(GGML_USE_HIP)
    // as ggml_backend_cuda_set_tensor_async: a pinned source by a kernel only while a hosted MoE block is queued (the
    // experts of a packed layer, an entry apart: by kernel 1723 t/s against 2652 by DMA, a 19k prompt without the
    // prefill ring on an RX 7900 XT), a pageable one by the bounce buffer
    ggml_cuda_set_device(cuda_ctx->device);   // the kernel paths launch on this device's stream
    if ((cuda_ctx->split_wait_queued &&
         ggml_cuda_host_copy_rows_by_kernel((char *) tensor->data + offset, stride_tensor, data, stride_data,
                                            size, n_copies, cuda_ctx->stream())) ||
        ggml_cuda_host_copy_bounce((char *) tensor->data + offset, stride_tensor, (const char *) data, stride_data,
                                   size, n_copies, cuda_ctx->stream())) {
        return;
    }
#endif
    CUDA_CHECK(ggml_cuda_memcpy_2d_h2d_async(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    if (ggml_cuda_hc_tiles_any(tensor) || ggml_cuda_head_tiles_placed(tensor) || ggml_cuda_q4g_tiles_any(tensor) || ggml_cuda_kv4t_root(tensor) != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        ggml_backend_cuda_buffer_get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }

#if defined(GGML_USE_HIP)
    // while a hosted MoE block is queued, never the DMA engine, however small (a drafted batch's sampled tokens, 4 bytes each: the copy
    // waited for the graph on the SDMA ring, a fill of the cache behind it, the graph's next plan for that fill): a kernel, or a copy a
    // row, which ROCm makes by a kernel up to 16 KiB
    if (cuda_ctx->split_wait_queued) {
        ggml_cuda_set_device(cuda_ctx->device);
        if (void * dev = ggml_cuda_pinned_device_ptr(data)) {
            k_ggml_cuda_host_copy_rows<<<size * n_copies <= 4096 ? 1 : ggml_cuda_host_copy_kernel_blocks, 256, 0, cuda_ctx->stream()>>>(
                (const char *) tensor->data + offset, (char *) dev, size, stride_tensor, stride_data, n_copies);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        for (size_t i = 0; i < n_copies; i++) {
            CUDA_CHECK(cudaMemcpyAsync((char *) data + i * stride_data, (const char *) tensor->data + offset + i * stride_tensor, size,
                                       cudaMemcpyDeviceToHost, cuda_ctx->stream()));
        }
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (ggml_nbytes(dst) == 0) {
        return true;
    }
    if (ggml_cuda_hc_tiles_any(src) || ggml_cuda_hc_tiles_tracks(dst) || ggml_cuda_head_tiles_placed(src) || ggml_cuda_head_tiles_placed(dst) ||
            ggml_cuda_q4g_tiles_any(src) || ggml_cuda_q4g_tiles_any(dst) || ggml_cuda_kv4t_root(src) != nullptr || ggml_cuda_kv4t_root(dst) != nullptr) {
        return false;
    }

    // pinned host -> device: queue the DMA on the destination stream instead of a synchronous
    // set_tensor. The scheduler only lets a host backend write into its buffer again after it
    // has synchronized with this device (a split fed by the device waits for its outputs, and a
    // split without inputs waits for the previous split), so the DMA has completed by then.
    if (!ggml_backend_is_cuda(backend_src) && ggml_backend_is_cuda(backend_dst) &&
        buf_src && ggml_backend_buft_is_cuda_host(buf_src->buft) && ggml_backend_buffer_is_cuda(buf_dst) &&
        ggml_is_contiguous(src) && ggml_is_contiguous(dst) && ggml_nbytes(src) == ggml_nbytes(dst)) {
        ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;
        ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;
        if (cuda_ctx_dst->device != buf_ctx_dst->device) {
            return false;
        }
        ggml_cuda_set_device(cuda_ctx_dst->device);
#if defined(GGML_USE_HIP)
        if (!cuda_ctx_dst->split_wait_queued ||
            !ggml_cuda_host_copy_by_kernel(dst->data, src->data, ggml_nbytes(dst), false, cuda_ctx_dst->stream()))
#endif
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyHostToDevice, cuda_ctx_dst->stream()));
        return true;
    }

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            // the runtime may block the host in a peer copy until the source stream is done (seen with and without
            // GGML_CUDA_P2P, Avalon issue #1), while that stream's hosted MoE blocks wait for the host's plan: the
            // scheduler then synchronizes the source (ggml_cuda_moe_hosted_wait answers the blocks) and copies
            if (ggml_cuda_moe_hosted_active()) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    // a stream never created has nothing queued: creating it to wait on it would cost a hardware queue, which ROCm 10.1
    // keeps after the stream is gone (from 8 compute queues in a process, MES oversubscribes and the GPU stays busy idle)
    if (cuda_ctx->streams[cuda_ctx->device][cuda_ctx->curr_stream_no] == nullptr) {
        cuda_ctx->split_wait_queued = false;
        return;
    }

    // a hosted MoE block may be waiting for this thread to compute its missed experts
    if (!ggml_cuda_moe_hosted_wait((void *) cuda_ctx->stream(), nullptr, cuda_ctx->device)) {
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    }
    cuda_ctx->split_wait_queued = false;
    ggml_cuda_moe4_check();   // a router that saw NaN logits (MOE4's top-k left its record)

    GGML_UNUSED(backend);
}

#if defined(GGML_USE_HIP)
// The float products of an activation (qwen4exp's alpha / beta, BF16) launched without the barrier behind the
// quantized products of the same activation (qkv / z, 63 us): they read nothing of each other. On by default
// (GGML_CUDA_MM_AO=0 turns it off): RX 7900 XT, ROCm 10.2, Qwen4 IQ4K + MTP, short decode step 11.98 / 12.00 ->
// 11.87 / 11.88 ms; RX 6800 XT -0.85 / -1.05 % (#145).
// Sound because the quantized launch keeps its barrier: it starts once all before it has ended, and the float launch
// is behind it in the queue (tests/gapbench4). Only inside a graph capture, whose last node says that nothing was
// put on the stream between the two launches.
struct ggml_cuda_mm_ao_mark {
    const ggml_cgraph * cgraph = nullptr;
    int                 last   = -1;        // the last node of the quantized products
    const void *        act    = nullptr;   // their activation
    unsigned long long  id     = 0;         // the capture
    hipGraphNode_t      tail   = nullptr;   // its last node, their kernel
    cudaStream_t        stream = nullptr;
    int                 n      = 0;
    const char *        lo[GGML_CUDA_MMVQ_MULTI_MAX];
    const char *        hi[GGML_CUDA_MMVQ_MULTI_MAX];
};
static thread_local ggml_cuda_mm_ao_mark g_ggml_cuda_mm_ao;

static bool ggml_cuda_mm_ao_on() {
    static const bool on = getenv("GGML_CUDA_MM_AO") == nullptr || atoi(getenv("GGML_CUDA_MM_AO")) != 0;
    return on;
}

#endif // defined(GGML_USE_HIP)

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

// While graph_optimize plans a graph: the last node that reads each tensor or a view of it, or is a view of it. The
// tests of a tensor's readers ("no other reader") went to the end of the graph from every site of every layer: 18 - 32 ms
// of host time for each prompt batch of qwen4exp before its first kernel (RTX 3090 host, Ryzen 3800X). Past that node there
// is nothing to find. Built at the first question, the order of the nodes no longer changes then
struct ggml_cuda_last_touch {
    const ggml_cgraph * cgraph = nullptr;   // the graph being planned
    bool built = false;
    size_t mask = 0;
    std::vector<std::pair<const ggml_tensor *, int>> slots;

    std::pair<const ggml_tensor *, int> & slot(const ggml_tensor * t) {
        size_t h = (size_t) (((uintptr_t) t >> 4) * 0x9E3779B97F4A7C15ull >> 20) & mask;
        while (slots[h].first != nullptr && slots[h].first != t) {
            h = (h + 1) & mask;
        }
        return slots[h];
    }
    void touch(const ggml_tensor * t, int i) {
        for (; t != nullptr; t = t->view_src) {
            auto & e = slot(t);
            e.first  = t;
            e.second = i;
        }
    }
    void build() {
        size_t n = 1024;
        while (n < (size_t) cgraph->n_nodes * 8) {   // 2 to 3 distinct tensors a node
            n *= 2;
        }
        mask = n - 1;
        slots.assign(n, { nullptr, -1 });
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            touch(node->view_src, i);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                touch(node->src[j], i);
            }
        }
        built = true;
    }
};
static thread_local ggml_cuda_last_touch ggml_cuda_touch;

// one past the last node a search for the readers of t (and of u) has to look at: n_nodes outside graph_optimize
static int ggml_cuda_readers_end(const ggml_cgraph * cgraph, const ggml_tensor * t, const ggml_tensor * u = nullptr) {
    auto & lt = ggml_cuda_touch;
    if (lt.cgraph != cgraph) {
        return cgraph->n_nodes;
    }
    if (!lt.built) {
        lt.build();
    }
    return 1 + std::max(lt.slot(t).second, u ? lt.slot(u).second : -1);
}

#ifdef USE_CUDA_GRAPH
// ggml_glob_attn, ggml_win_attn (modes 1 and 0): the pass set last has at most 32 tokens, or tables that a captured graph reads where they are
static bool ggml_cuda_graph_chunk_ok(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (node->op != GGML_OP_WIN_ATTN || ggml_get_op_params_i32(node, 0) > 1) {
        return true;
    }
    const bool store = ggml_get_op_params_i32(node, 0) == 1 && ggml_get_op_params_i32(node, 3) != 0;   // K and V alone
    const int64_t T = ggml_nelements(node->src[0])/((store ? 2 : 32)*128);
#if defined(GGML_USE_HIP)
    return T <= 64;   // win-attn-amd.cuh
#else
    return T <= 32 || ggml_cuda_chunk_fixed(ctx.device, T);
#endif
}
// for a graph already found compatible: its first attention tells (the first layer's)
static bool ggml_cuda_graph_chunk_ok(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    for (int i = 0; i < std::min(cgraph->n_nodes, 64); i++) {
        if (cgraph->nodes[i]->op == GGML_OP_WIN_ATTN) {
            return ggml_cuda_graph_chunk_ok(ctx, cgraph->nodes[i]);
        }
    }
    return true;
}
static bool ggml_cuda_graph_check_compability(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;   // once: cudaGetDevice per MUL_MAT_ID was ~1 us

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // ggml_glob_attn on a pass of more than 32 tokens: its launches (how many, of how many rows, on which plan) follow the pass's
        // records, which a captured graph would replay as they were for another pass
        // (GGML_CUDA_GA_CHUNK_GRAPH=1, a trial: captured all the same, to show the failure)
        static const bool ga_chunk_graph = getenv("GGML_CUDA_GA_CHUNK_GRAPH") && atoi(getenv("GGML_CUDA_GA_CHUNK_GRAPH")) != 0;
        if (!ga_chunk_graph && !ggml_cuda_graph_chunk_ok(ctx, node)) {
            use_cuda_graph = false;
        }

        // a prompt's batch: never captured. Its launches cost the host less than the device's compute, a capture costs 40 ms of idle device
        // (RTX 3090, 1500 nodes) at each batch of the previous one's shape. GGML_CUDA_GRAPH_PROMPT=1: captured
        static const bool graph_prompt = getenv("GGML_CUDA_GRAPH_PROMPT") && atoi(getenv("GGML_CUDA_GRAPH_PROMPT")) != 0;
        if (!graph_prompt && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->ne[1] >= 1024 &&
                node->src[0]->buffer && ggml_backend_buffer_get_usage(node->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            use_cuda_graph = false;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            // a prompt's MoE block by groups reads its experts' rows back to the host (GGML_CUDA_MOE_GROUPED, and
            // the blocks the prefill ring takes: GGML_CUDA_MOE_RING_PREFILL)
            static const bool moe_grouped = getenv("GGML_CUDA_MOE_GROUPED") && atoi(getenv("GGML_CUDA_MOE_GROUPED")) > 0;
            if ((moe_grouped && node->src[2] && node->src[2]->ne[1] >= 128) || ggml_cuda_moe_ring_takes(ctx, node) ||
                    ((node->src[0]->type == GGML_TYPE_KF4 ? ggml_cuda_moe_kf_file_tiled() : (ggml_cuda_moe_kf_prompt_type(node->src[0]->type, node->src[0]->type, ctx.device) && node->src[2]->ne[1] > 8 &&
                      strncmp(node->name, "ffn_moe_gate-", 13) == 0 && ggml_cuda_moe_kf_stage_ok(ctx, node->src[0], node->src[0], node->src[0], (int) node->src[2]->ne[1]))) && node->src[2]->ne[1] > 8 && node->src[0]->buffer &&
                     ggml_backend_buffer_is_host(node->src[0]->buffer))) {   // its experts' addresses change (ggml_cuda_moe_kf_stage)
                use_cuda_graph = false;
            }
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

// A small graph computed in two parts, cut before the model's output product: the steps with a greedy and with a sampled chain have the
// same model before it, and a captured kernel takes ~7 KiB of VRAM whatever it is (gmem.cu, driver 610). A part is known by its content,
// the operations, the shapes and the places: the same content is the same capture. NVIDIA only. GGML_CUDA_GRAPH_CUT=0: one part
static constexpr uint64_t GGML_CUDA_PART_UID = 1ull << 63;

struct ggml_cuda_graph_parts {
    struct part { uint64_t shape, place, id; };
    std::vector<part> known;                                             // the latest last
    std::unordered_map<uint64_t, std::array<uint64_t, 3>> graphs;        // uid of a graph: its cut, its parts' ids
    uint64_t next = 0;
};

static uint64_t ggml_cuda_graph_part(ggml_backend_cuda_context * ctx, ggml_cuda_graph_parts & ps, const ggml_cgraph * cgraph) {
    uint64_t h = 0x9E3779B97F4A7C15ull, p = 0xC2B2AE3D27D4EB4Full;
    const auto mix = [](uint64_t & x, uint64_t v) { x = (x ^ v) * 0xff51afd7ed558ccdull; x ^= x >> 32; };
    const auto shape = [&](const ggml_tensor * t) {
        mix(h, ((uint64_t) t->op << 40) ^ ((uint64_t) t->type << 32) ^ (uint32_t) t->flags);
        for (int d = 0; d < GGML_MAX_DIMS; d++) { mix(h, (uint64_t) t->ne[d]); mix(h, (uint64_t) t->nb[d]); }
        mix(p, (uint64_t) (uintptr_t) t->data);
        mix(p, (uint64_t) (uintptr_t) t->buffer);
    };
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * t = cgraph->nodes[i];
        shape(t);
        uint64_t w[GGML_MAX_OP_PARAMS / sizeof(uint64_t)];
        memcpy(w, t->op_params, sizeof(w));
        for (const uint64_t v : w) { mix(h, v); }
        mix(h, (uint64_t) ggml_node_get_use_count(cgraph, i));
        uint64_t name = 0;
        for (const char * c = t->name; *c; c++) { name = name * 131 + (uint8_t) *c; }
        if (strncmp(t->name, "node_", 5) != 0) { mix(h, name); }   // node_N counts the nodes of the context
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (t->src[j]) { mix(h, j + 1); shape(t->src[j]); }
        }
    }
    int same = 0;
    for (const auto & k : ps.known) {
        if (k.shape == h && k.place == p) {
            return k.id;
        }
        same += k.shape == h;
    }
    if (same >= 2) {   // the same part at two other places already: the oldest, of a compute buffer that moved, goes
        const auto it = std::find_if(ps.known.begin(), ps.known.end(), [&](const auto & k) { return k.shape == h; });
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
        ctx->cuda_graphs.erase((const void *) (uintptr_t) it->id);
        ps.known.erase(it);
    }
    ps.known.push_back({ h, p, GGML_CUDA_PART_UID | ++ps.next });
    return ps.known.back().id;
}

// one graph per shape: the first node alone gave the verification batches of a speculative decoder (2, 3 or 4
// tokens, built in the same memory by llama.cpp) one shared entry, each change of draft length reset it (a step
// run kernel by kernel, then a new capture); the node count and the first node's shape tell them apart, and a
// collision only costs a capture (the properties of every node are compared before a replay)
static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    if (cgraph->uid & GGML_CUDA_PART_UID) {
        return (const void *) (uintptr_t) cgraph->uid;   // a part of a graph, known by its content (ggml_cuda_graph_part)
    }
    const ggml_tensor * n0 = cgraph->nodes[0];
    uintptr_t key = (uintptr_t) n0;
    key ^= (uintptr_t) cgraph->n_nodes * 0x9E3779B97F4A7C15ull;
    key ^= (uintptr_t) (n0->ne[1] * 0xC2B2AE3D27D4EB4Full + n0->ne[2] * 0x165667B19E3779F9ull);
    // the token count, which the first node may not carry (the MTP draft's passes of 1 and of 2 to 4 tokens have
    // the same node count and first node: one shared graph, its properties changed at every call, never captured)
    for (int i = 1; i < std::min(cgraph->n_nodes, 16); i++) {
        key = key*0x100000001B3ull ^ (uintptr_t) cgraph->nodes[i]->ne[1];
    }
    return (const void *) key;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

// The executable of a captured graph. Out of memory: the graphs unused for long leave one by one, then false (the caller
// runs the nodes kernel by kernel) instead of an abort. The expert cache leaves little free VRAM: a long generation with
// drafts met new batch shapes until the driver had none left (freriadoc/Avalon#187)
static bool ggml_cuda_graph_instantiate(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph) {
    int n_left = 0;
    // the last of the free VRAM stays for the temporary buffers: the driver gives a new graph what an old one leaves, but keeps it from
    // any other allocation (14 graphs destroyed did not free 4 MiB: the server aborted at the pool's next growth)
    bool low = false;
#if !defined(GGML_USE_HIP)
    size_t mem_free = 0, mem_total = 0;
    low = ggml_cuda_memory_info(cuda_ctx->device, &mem_free, &mem_total) == cudaSuccess && mem_free < (size_t) 48 << 20;
#endif
    while (true) {
        const cudaError_t err = low ? cudaErrorMemoryAllocation : cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0);
        low = false;
        if (err == cudaSuccess) {
            if (n_left > 0) {
                GGML_LOG_WARN("%s: no memory for a captured graph, %d unused ones freed\n", __func__, n_left);
            }
            return true;
        }
        if (err != cudaErrorMemoryAllocation) {
            CUDA_CHECK(err);
        }
        (void) cudaGetLastError();
        graph->instance = nullptr;
        const void * idle = cuda_ctx->cuda_graph_idle(graph);
        if (idle == nullptr) {
            return false;
        }
        if (n_left == 0 && !ggml_cuda_moe_hosted_wait((void *) cuda_ctx->stream(), nullptr, cuda_ctx->device)) {
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));   // a graph still running keeps its memory
        }
        cuda_ctx->cuda_graphs.erase(idle);
        n_left++;
    }
}

// false: no memory for the executable
static bool ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if defined(GGML_USE_HIP)
    // the launches without the barrier (hipExtAnyOrderLaunch) are not the same as in the capture the exec was built from
    if (graph->ao_sig != g_ggml_cuda_ao_sig) {
        graph->ao_sig = g_ggml_cuda_ao_sig;
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        return ggml_cuda_graph_instantiate(cuda_ctx, graph);
    }
#endif // defined(GGML_USE_HIP)

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        return ggml_cuda_graph_instantiate(cuda_ctx, graph);
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
    return true;
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm, neox and M-RoPE (text: not vision, no channel offset) modes
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_MROPE &&
        mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }
    if (((const int32_t *) rope->op_params)[15] != 0) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.

// Whether a node writes into [lo0, hi0) or [lo1, hi1): its result, or the temporary memory the scheduler gave it
// (src[GGML_SCHED_SCRATCH_SRC]), which ggml-alloc may also place over a tensor whose last reader in the graph has run.
static bool ggml_cuda_node_writes_into(const ggml_tensor * n, const char * lo0, const char * hi0, const char * lo1, const char * hi1) {
    const ggml_tensor * written[2] = { n, n->src[GGML_SCHED_SCRATCH_SRC] };
    for (const ggml_tensor * t : written) {
        if (t == nullptr || t->data == nullptr || ggml_nbytes(t) == 0) {
            continue;
        }
        const char * lo = (const char *) t->data;
        const char * hi = lo + ggml_cuda_nbytes_own(t);
        if ((lo < hi0 && lo0 < hi) || (lo < hi1 && lo1 < hi)) {
            return true;
        }
    }
    return false;
}

// A recurrent state gathered by GET_ROWS (one cache row per sequence) that only a gated delta net
// reads, through reshapes: the kernel can read the cache rows itself (one copy of the state, 3 MiB
// per layer in qwen4exp, and a kernel less). Each block reads its columns of the state before it
// writes them, so the kernel may write the new state over the row it reads; no node in between may
// write the cache.
// plan: by the graph alone, before the tensors have an address (what graph_optimize leaves unallocated)

// The uses of a tensor and of its views not met yet by a walk of the nodes in order: none left, no later node reads it, and the walk ends there instead
// of at the end of the graph (these searches were a third of a prompt batch's allocation)
struct ggml_cuda_uses_left {
    const ggml_cgraph * g; const ggml_tensor * t; int left;
    ggml_cuda_uses_left(const ggml_cgraph * g, int idx) : g(g), t(g->nodes[idx]), left(ggml_node_get_use_count(g, idx)) {}
    void met(int k) {   // node k, after idx
        const ggml_tensor * n = g->nodes[k];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            if (s && j != GGML_SCHED_SCRATCH_SRC && !(j == GGML_SCHED_ALIAS_SRC && (n->flags & GGML_TENSOR_FLAG_ALIAS)) && (s == t || s->view_src == t)) {
                left--;
            }
        }
        if (n->view_src == t) {
            left += ggml_node_get_use_count(g, k);
        }
    }
};
static bool ggml_cuda_gdn_absorbs_gather(const ggml_cgraph * cgraph, int idx, bool plan = false) {
    const ggml_tensor * gr = cgraph->nodes[idx];
    const ggml_tensor * src = gr->src[0];
    const ggml_tensor * ids = gr->src[1];
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(gr) || src->nb[0] != sizeof(float) || !ggml_is_contiguous(ids) ||
            gr->ne[2] != 1 || gr->ne[3] != 1 || src->ne[2] != 1 || src->ne[3] != 1 || ids->ne[0] != gr->ne[1] ||
            (gr->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    // the cache and the row indices must still hold their values when the GDN runs: ggml-alloc
    // takes the GET_ROWS for the last reader of the indices and may give their memory to a node in
    // between (seen in a prefill graph: the kernel then read past the cache and hung the queue)
    const char * src_lo = (const char *) src->data;
    const char * src_hi = src_lo + ggml_nbytes(src);
    const char * ids_lo = (const char *) ids->data;
    const char * ids_hi = ids_lo + ggml_nbytes(ids);
    const auto root = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0) {
            t = t->src[0];
        }
        return t;
    };
    int gdn_idx = -1;
    ggml_cuda_uses_left uses(cgraph, idx);
    for (int k = idx + 1; k < cgraph->n_nodes && (gdn_idx < 0 || uses.left > 0); k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        uses.met(k);
        if (n->op == GGML_OP_GATED_DELTA_NET && root(n->src[5]) == gr) {
            const ggml_tensor * v = n->src[2];
            if (gdn_idx >= 0 || gr->ne[0] != v->ne[0] * v->ne[0] * v->ne[1] || gr->ne[1] != v->ne[3] ||
                    !ggml_is_contiguous(n->src[5])) {
                return false;
            }
            // ggml-alloc frees the indices after the GET_ROWS: the GDN's own result may be placed over them, and
            // its blocks that finish first would overwrite indices others have not read yet (seen in a prefill:
            // a block then read its state far past the cache and hung the queue)
            if (!plan && ggml_cuda_node_writes_into(n, ids_lo, ids_hi, ids_lo, ids_hi)) {
                return false;
            }
            gdn_idx = k;
            continue;
        }
        // any other reader of the gathered rows (a view of them is fine only on the way to the GDN)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            if (s && (s == gr || s->view_src == gr) && !(ggml_cuda_is_view_or_noop(n) && root(n) == gr)) {
                return false;
            }
        }
        // nothing may write the cache or the indices before the GDN has read them
        if (!plan && gdn_idx < 0 && !ggml_cuda_is_view_or_noop(n) && ggml_cuda_node_writes_into(n, src_lo, src_hi, ids_lo, ids_hi)) {
            return false;
        }
    }
    return gdn_idx >= 0;
}


// The pooled keys of a lightning indexer gathered by GET_ROWS from the cache rows (qwen4exp's QSA: one key every
// kpool cells, all of them gathered at every step) that only the indexer of a small batch reads, through reshapes:
// the kernel reads each key in its cache row through the row indices (ggml_cuda_gathered_rows_of), with the
// dequantization it already does for a quantized K. The gathered f32 copy is never made. No node in between may
// write the cache or the indices.
static bool ggml_cuda_indexer_absorbs_gather(const ggml_cgraph * cgraph, int idx) {
    const ggml_tensor * gr = cgraph->nodes[idx];
    const ggml_tensor * src = gr->src[0];
    const ggml_tensor * ids = gr->src[1];
    switch (src->type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
            break;
        default:
            return false;
    }
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(gr) || src->nb[0] != ggml_type_size(src->type) || !ggml_is_contiguous(ids) ||
            gr->ne[2] != 1 || gr->ne[3] != 1 || src->ne[2] != 1 || src->ne[3] != 1 || ids->ne[0] != gr->ne[1] ||
            (gr->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const char * src_lo = (const char *) src->data;
    const char * src_hi = src_lo + ggml_nbytes(src);
    const char * ids_lo = (const char *) ids->data;
    const char * ids_hi = ids_lo + ggml_nbytes(ids);
    const auto root = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0) {
            t = t->src[0];
        }
        return t;
    };
    // several indexers may read them (a batch cut in query slices, one indexer each): each reads in place, so nothing
    // may write the cache or the indices before the last of them
    int li_idx = -1;
    bool written_since = false;
    for (int k = idx + 1; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->op == GGML_OP_LIGHTNING_INDEXER && root(n->src[1]) == gr) {
            const ggml_tensor * kt = n->src[1];
            if (written_since || !ggml_is_contiguous(kt) || kt->ne[0] != gr->ne[0] || kt->ne[0]*kt->ne[1] != gr->ne[0] ||
                    kt->ne[2] != gr->ne[1] || kt->ne[3] != 1) {
                return false;
            }
            // small batches only (decoding, MTP verification): a prefill reads every key once per token, so its
            // gather is amortized, and reading in place dequantizes each key again for every token (-0.5 % at 19 k)
            if (n->src[0]->ne[2] > 8) {
                return false;
            }
            // ggml-alloc frees the indices after the GET_ROWS: the scores may be placed over them (seen in a prefill)
            if (ggml_cuda_node_writes_into(n, src_lo, src_hi, ids_lo, ids_hi)) {
                return false;
            }
            li_idx = k;
            continue;
        }
        // any other reader of the gathered rows (a view of them is fine only on the way to the indexer)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            if (s && (s == gr || s->view_src == gr) && !(ggml_cuda_is_view_or_noop(n) && root(n) == gr)) {
                return false;
            }
        }
        // nothing may write the cache or the indices before an indexer has read them
        if (!ggml_cuda_is_view_or_noop(n) && ggml_cuda_node_writes_into(n, src_lo, src_hi, ids_lo, ids_hi)) {
            if (li_idx < 0) {
                return false;
            }
            written_since = true;
        }
    }
    return li_idx >= 0;
}

// concat(conv state, x) -> rollback-slot copies of its tail -> ssm_conv (-> silu), as qwen4exp's linear
// attention builds it (build_conv_state_at): one kernel, ggml_cuda_op_ssm_conv_cached
struct ggml_cuda_conv_cached_match {
    const ggml_tensor *       root   = nullptr;   // the state's source (a GET_ROWS of the cache, or any contiguous tensor)
    const ggml_tensor *       x      = nullptr;
    const ggml_tensor *       w      = nullptr;
    ggml_tensor *             out    = nullptr;   // ssm_conv, or the silu after it
    bool                      silu   = false;
    int                       last   = 0;
    ggml_cuda_ssm_conv_slots  slots;
    float *                   row_tail = nullptr; // a prompt batch: the output's rows as ggml_cuda_ssm_conv_out_row, those
                                                  // past the batch's in this block (the window's scratch)
    bool                      has_row_tail = false;
};

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0) {
        t = t->src[0];
    }
    return t;
}

// The gated delta net's l2 norm of q and k (rms_norm over heads of 128 of a view of the conv output's first
// channels, then scale) right after the cached conv that produces them (views in between): the conv computes
// it (ggml_cuda_op_ssm_conv_cached, qk_out). Returns the scale node's index, -1 if not.
// true when no node after `from` reads the first n_ch_lo channels of conv_out ([n_ch, n_t, n_s], a row per token): every
// later reader of it is a view whose bytes in a row start at or past them (the gated delta net's v view); a reader
// of conv_out itself, or a view across rows in another way, says no
// whether the product mm reading the F16 / BF16 image of out (ggml_cuda_f16_image_target) is out's only reader in the rest of
// the graph and finds the image still there: every later node that reads out or a view of it is mm or a view, and only
// views and no-ops run between them (no other product could take the scratch's reuse key first). Graphs of other splits
// cannot read it: same rule as ggml_cuda_conv_low_channels_unread
static bool ggml_cuda_only_image_reader(const ggml_cgraph * cgraph, int from, const ggml_tensor * out, const ggml_tensor * mm) {
    if (out->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    bool seen_mm = false;
    for (int j = from + 1; j < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        const bool view = ggml_cuda_is_view_or_noop(n);
        if (n == mm) {
            seen_mm = true;
            continue;
        }
        if (!seen_mm && !view) {
            return false;   // a computing node between the producer and its product
        }
        if (view) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * t = n->src[k];
            if (t == nullptr) {
                continue;
            }
            while (t->view_src) {
                t = t->view_src;
            }
            if (t == out) {
                return false;
            }
        }
    }
    return seen_mm;
}

// GGML_CUDA_DENSE_X16 (on by default, NVIDIA): out, written by the launch of node out_idx, is read only by the product right after
// it, over a matrix in tiles (hc-tiles.cu, its FP16 cores): out is written in FP16 in its own place, every 64 values at the start of theirs.
// Sets x16_mm / x16_p, which the producer and the product read
static bool ggml_cuda_dense_x16_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int out_idx, const ggml_tensor * out) {
    static const bool on = !getenv("GGML_CUDA_DENSE_X16") || atoi(getenv("GGML_CUDA_DENSE_X16")) != 0;
    if (!on || ctx.x16_mm != nullptr || out->view_src != nullptr || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
        return false;
    }
    int j = out_idx + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * mm = cgraph->nodes[j], * x = mm->src[1];
    if (!ggml_cuda_dense_tiles_ready(ctx, mm) || ggml_cuda_view_root(x) != out || x->data != out->data || !ggml_is_contiguous(x) ||
            ggml_nelements(x) != ggml_nelements(out) || !ggml_cuda_only_image_reader(cgraph, out_idx, out, mm)) {
        return false;
    }
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_INFO("%s: %s written in FP16 for %s\n", __func__, out->name, mm->name);
    }
    ctx.x16_mm = mm;
    ctx.x16_p  = out->data;
    return true;
}

static bool ggml_cuda_conv_low_channels_unread(const ggml_cgraph * cgraph, int from, const ggml_tensor * conv_out,
        int64_t n_ch_lo) {
    const int64_t rowb = conv_out->nb[1];
    const char * base = (const char *) conv_out->data;
    for (int j = from + 1, end = ggml_cuda_readers_end(cgraph, conv_out); j < end; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * t = n->src[k];
            if (!t) {
                continue;
            }
            const ggml_tensor * r = t;
            while (r->view_src) {
                r = r->view_src;
            }
            if (r != conv_out && t != conv_out) {
                continue;
            }
            if (t == conv_out || !t->view_src) {
                return false;
            }
            // (a direct view: its offset, known before the memory is placed)
            const int64_t off = t->view_src == conv_out ? (int64_t) t->view_offs : (const char *) t->data - base;
            if (off < 0) {
                return false;
            }
            // the bytes of a row this view covers: its dimensions below the row stride; those at multiples of it
            // step over rows
            int64_t in_row = ggml_element_size(t);
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                if (t->ne[d] <= 1) {
                    continue;
                }
                if (t->nb[d] < rowb) {
                    in_row += (t->ne[d] - 1) * t->nb[d];
                } else if (t->nb[d] % rowb != 0) {
                    return false;
                }
            }
            const int64_t c0 = off % rowb;
            if (c0 < n_ch_lo * (int64_t) sizeof(float) || c0 + in_row > rowb) {
                return false;
            }
        }
    }
    return true;
}

static int ggml_cuda_match_conv_l2_norm(const ggml_cgraph * cgraph, int last, const ggml_tensor * conv_out) {
    int j = last + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    if (j + 1 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * rms = cgraph->nodes[j];
    const ggml_tensor * sc  = cgraph->nodes[j + 1];
    if (rms->op != GGML_OP_RMS_NORM || sc->op != GGML_OP_SCALE || sc->src[0] != rms || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return -1;
    }
    const ggml_tensor * v = rms->src[0];
    if (v->view_src != conv_out || v->view_offs != 0 || v->type != GGML_TYPE_F32 || v->ne[0] != 128 ||
            v->nb[0] != sizeof(float) || v->nb[1] != 128 * sizeof(float) || v->nb[2] != conv_out->nb[1] ||
            v->ne[2] != conv_out->ne[1] || v->ne[3] != conv_out->ne[2] || (int64_t) v->ne[1] * 128 > conv_out->ne[0] ||
            !ggml_is_contiguous(rms) || !ggml_is_contiguous(sc) || ggml_nelements(sc) != ggml_nelements(v)) {
        return -1;
    }
    return j + 1;
}


// root_absorbed: the state's GET_ROWS is left to the kernel (ggml_cuda_conv_absorbs_gather), which then reads the
// cache rows and never the gathered copy: that copy's memory, dead once the window is built, may hold the output
// layout_only (graph_optimize: no memory placed yet): the nodes and their shapes, not the memory checks
static bool ggml_cuda_match_conv_cached(const ggml_cgraph * cgraph, int ci, ggml_cuda_conv_cached_match & m,
        bool root_absorbed, bool layout_only = false) {
    const ggml_tensor * cc = cgraph->nodes[ci];
    if (cc->op != GGML_OP_CONCAT || cc->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cc, 0) != 0) {
        return false;
    }
    const ggml_tensor * state = cc->src[0];
    const ggml_tensor * x     = cc->src[1];
    const int64_t n_cols = state->ne[0];
    const int64_t n_ch   = state->ne[1];
    const int64_t n_s    = state->ne[2];
    const int64_t n_t    = x->ne[0];
    const ggml_tensor * root = ggml_cuda_view_root(state);
    if (n_cols != 3 || state->type != GGML_TYPE_F32 || !ggml_is_contiguous(state) || state->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || x->ne[1] != n_ch || x->ne[2] != n_s || x->ne[3] != 1 ||
            n_t < 1 || (n_t > GGML_CUDA_SSM_CONV_CACHED_MAX_T && n_s != 1) || !root || !ggml_is_contiguous(root) ||
            ggml_nelements(root) != ggml_nelements(state)) {
        return false;
    }
    int nodes[64] = { ci };
    int n_nodes = 1;
    int outs[GGML_CUDA_SSM_CONV_CACHED_MAX_SLOTS + 1];   // a copy per slot, and the conv (or its SiLU)
    int n_outs = 0;
    m = {};
    for (int k = ci + 1; k < cgraph->n_nodes && n_nodes < 62; k++) {
        ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(n)) {
            if (n->view_src == cc) {
                nodes[n_nodes++] = k;
            }
            continue;
        }
        if (n->op == GGML_OP_CPY && !m.w) {
            const ggml_tensor * tail = n->src[0];
            const ggml_tensor * dst  = n->src[1];
            if (tail->view_src != cc || tail->ne[0] != 3 || tail->ne[1] != n_ch || tail->ne[2] != n_s ||
                    tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || tail->view_offs % sizeof(float) != 0 ||
                    (int64_t) (tail->view_offs / sizeof(float)) + 3 > 3 + n_t ||
                    dst->type != GGML_TYPE_F32 || dst->ne[0] != 3 * n_ch || dst->ne[1] != n_s || dst->nb[0] != sizeof(float) ||
                    m.slots.n >= GGML_CUDA_SSM_CONV_CACHED_MAX_SLOTS) {
                return false;
            }
            m.slots.dst[m.slots.n]      = (char *) dst->data;
            m.slots.nb1[m.slots.n]      = dst->nb[1];
            m.slots.tail_col[m.slots.n] = (int) (tail->view_offs / sizeof(float));
            m.slots.n++;
            nodes[n_nodes++] = k;
            outs[n_outs++]   = k;
            continue;
        }
        if (n->op == GGML_OP_SSM_CONV && !m.w && n->src[0] == cc) {
            const ggml_tensor * w = n->src[1];
            if (w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != n_ch || w->nb[0] != sizeof(float) ||
                    n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n)) {
                return false;
            }
            m.w   = w;
            m.out = n;
            m.last = k;
            nodes[n_nodes++] = k;
            continue;
        }
        if (m.w && n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SILU && n->src[0] == m.out &&
                ggml_is_contiguous(n)) {
            m.out  = n;
            m.silu = true;
            m.last = k;
            nodes[n_nodes++] = k;
        }
        break;
    }
    if (!m.w || m.slots.n == 0) {
        return false;
    }
    outs[n_outs++] = m.last;
    enum ggml_op ops[64];
    for (int j = 0; j < n_nodes; j++) {
        ops[j] = cgraph->nodes[nodes[j]]->op;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, nodes, n_nodes, ops, outs, n_outs)) {
        return false;
    }
    if (layout_only) {
        m.root = root;
        m.x    = x;
        return true;
    }
    // the output overlaps nothing the kernel reads
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * al = (const char *) a->data, * ah = al + ggml_nbytes(a);
        const char * bl = (const char *) b->data, * bh = bl + ggml_nbytes(b);
        return al < bh && bl < ah;
    };
    const ggml_tensor * reads[4] = { root, root->op == GGML_OP_GET_ROWS ? root->src[0] : root, x, m.w };
    // ggml-alloc may give the output the memory of x (dead once the window is built): a thread loads its
    // channel of x for every token before writing, and element (t, c) of the output sits where element
    // (t, c) of x does when x is the transposed [n_ch, n_t] tensor, so that exact alias is safe
    // (a prompt's batch: its chunks read the inputs before them, which the previous chunk's outputs would overwrite:
    // the outputs of those tokens go to rows after the batch's, GGML_TENSOR_FLAG_ROW_TAIL, ggml_cuda_conv_alias_root)
    {
        const ggml_tensor * tail = cgraph->nodes[ci]->src[GGML_SCHED_SCRATCH_SRC];
        const bool has = n_t > GGML_CUDA_SSM_CONV_CACHED_MAX_T && n_s == 1 && (m.out->flags & GGML_TENSOR_FLAG_ROW_TAIL) != 0;
        GGML_ASSERT(!has || (tail != nullptr && ggml_nbytes(tail) >=
            (size_t) ggml_cuda_ssm_conv_tail_rows(n_t, ggml_cuda_ssm_conv_long_t()) * (size_t) n_ch * sizeof(float)));
        m.row_tail = has ? (float *) tail->data : nullptr;
        m.has_row_tail = has;
    }
    const bool x_alias_ok = (n_t <= GGML_CUDA_SSM_CONV_CACHED_MAX_T || m.has_row_tail) && m.out->data == x->data && x->nb[1] == sizeof(float) &&
                            x->nb[0] == (size_t) n_ch * sizeof(float) && x->nb[2] == (size_t) (n_ch * n_t) * sizeof(float);
    for (const ggml_tensor * r : reads) {
        if (r == root && root_absorbed && root->op == GGML_OP_GET_ROWS) {
            continue;
        }
        if (overlap(m.out, r) && !(r == x && x_alias_ok)) {
            return false;
        }
    }
    m.root = root;
    m.x    = x;
    return true;
}

static bool ggml_cuda_conv_absorbs_gather(const ggml_cgraph * cgraph, int idx);

// GGML_CUDA_GDN_HEAD (0: off; on by default under HIP): a small batch's linear attention (qwen4exp) in three kernels up to its delta rule instead of four:
// the in-projection's warps compute the causal convolution of their row (and SiLU), the gate products their activations,
// the delta rule the l2 norm of q and k and the conv state's slots (the norm rounds differently: KL as with its scale one ulp off). The convolution in the projection is
// QEngine's idea (gemv_w8_conv, bpx03, MIT). RX 7900 XT, Qwen4 IQ4K + MTP, imposed text: step 19.56 -> 19.34 ms. The nodes from the qkv product to the delta rule must
// be exactly those (views aside, and the gathers of the recurrent states).
struct ggml_cuda_gdn_head_match {
    ggml_tensor * z = nullptr, * alpha = nullptr, * beta = nullptr, * gdn = nullptr, * sc = nullptr, * g = nullptr, * sig = nullptr;
    const ggml_tensor * dt = nullptr, * a = nullptr;
    ggml_cuda_conv_cached_match conv;
    int z_idx = -1, concat = -1, gather = -1, gdn_idx = -1;
    std::vector<int> nodes;   // computed by the three kernels, the products' own aside
    float eps = 0.0f, scale = 0.0f;
};

static bool ggml_cuda_gdn_head_on() {
#if defined(GGML_USE_HIP)
    static const bool on = getenv("GGML_CUDA_GDN_HEAD") == nullptr || atoi(getenv("GGML_CUDA_GDN_HEAD")) != 0;
    return on;   // on the Q8_0 rows
#else
    return (ggml_cuda_dense_tiles_on() & 1) != 0;   // on mul_mat_vec_q's rows it loses: 67.2 us a layer against 54.1 (RTX 3090)
#endif // defined(GGML_USE_HIP)
}

static bool ggml_cuda_gdn_head_find(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_head_match & h, bool layout_only) {
    ggml_tensor * qkv = cgraph->nodes[i];
    const ggml_tensor * act = qkv->src[1];
    if (qkv->op != GGML_OP_MUL_MAT || qkv->src[0]->type != GGML_TYPE_Q8_0 || qkv->type != GGML_TYPE_F32 || act->type != GGML_TYPE_F32 ||
            act->ne[1] < 2 || act->ne[1] > ggml_cuda_step_rows(2) || act->ne[2] != 1 || act->ne[3] != 1 || act->nb[0] != sizeof(float)) {
        return false;
    }
    const auto real = [&](int k) {
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        return k;
    };
    const auto product = [&](const ggml_tensor * n, ggml_type type) {
        return n->op == GGML_OP_MUL_MAT && n->src[0]->type == type && n->src[1] == act && ggml_is_contiguous(n) && ggml_is_contiguous(n->src[0]) &&
               n->src[0]->ne[2] == 1 && n->src[0]->ne[3] == 1 && !(n->flags & GGML_TENSOR_FLAG_OUTPUT);
    };
    int k[3];
    k[0] = real(i + 1);
    k[1] = real(k[0] + 1);
    k[2] = real(k[1] + 1);
    if (k[2] >= cgraph->n_nodes || !product(qkv, GGML_TYPE_Q8_0) || !product(cgraph->nodes[k[0]], GGML_TYPE_Q8_0) ||
            !((product(cgraph->nodes[k[1]], GGML_TYPE_BF16) && product(cgraph->nodes[k[2]], GGML_TYPE_BF16)) ||
              (product(cgraph->nodes[k[1]], GGML_TYPE_Q8_0) && product(cgraph->nodes[k[2]], GGML_TYPE_Q8_0) &&   // a merged ssm_beta_alpha
               cgraph->nodes[k[1]]->src[0]->ne[0] == qkv->src[0]->ne[0] && cgraph->nodes[k[2]]->src[0]->ne[0] == qkv->src[0]->ne[0]))) {
        return false;
    }
    h.z = cgraph->nodes[k[0]];
    h.z_idx = k[0];
    ggml_tensor * p1 = cgraph->nodes[k[1]], * p2 = cgraph->nodes[k[2]];
#if defined(GGML_USE_HIP)
    const bool q_ok = act->ne[1] <= 8 && p1->src[0]->type == GGML_TYPE_BF16 && ggml_cuda_mul_mat_vec_q_conv_supported(qkv, h.z);
#else
    const bool q_ok = ggml_cuda_dense_tiles_noted(qkv->src[0]);
#endif // defined(GGML_USE_HIP)
    if (!q_ok || !ggml_are_same_shape(p1, p2) || act->ne[0] % 256 != 0) {
        return false;
    }
    h.nodes = { k[1], k[2] };
    const auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    // up to the delta rule: gathers, the conv group, its l2 norm, the gates
    const ggml_tensor * add = nullptr, * sp = nullptr;
    const int64_t n_g = ggml_nelements(p1), H = p1->ne[0];
    const auto vec = [](const ggml_tensor * t, int64_t n) { return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n; };
    for (int j = real(k[2] + 1); j < cgraph->n_nodes && j < i + 100; j = real(j + 1)) {
        ggml_tensor * n = cgraph->nodes[j];
        if (n->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        if (n->op == GGML_OP_GET_ROWS) {
            continue;
        }
        if (n->op == GGML_OP_CONCAT && h.concat < 0) {
            const ggml_tensor * x = n->src[1];
            if (root(x) != qkv || x->view_offs != 0 || x->nb[1] != sizeof(float) || x->nb[0] != qkv->nb[1] || n->src[0]->ne[2] != 1 ||
                    x->ne[1] != qkv->ne[0]) {
                return false;
            }
            const bool gathered = ggml_cuda_view_root(n->src[0])->op == GGML_OP_GET_ROWS;
            if (!ggml_cuda_match_conv_cached(cgraph, j, h.conv, gathered, layout_only) || !h.conv.silu || h.conv.has_row_tail) {
                return false;
            }
            const int sc = ggml_cuda_match_conv_l2_norm(cgraph, h.conv.last, h.conv.out);
            if (sc <= 0) {
                return false;
            }
            h.concat = j;
            h.sc = cgraph->nodes[sc];
            memcpy(&h.eps, cgraph->nodes[sc - 1]->op_params, sizeof(float));
            h.scale = ggml_get_op_params_f32(h.sc, 0);
            for (int q = j; q <= sc; q++) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[q])) {
                    h.nodes.push_back(q);
                }
            }
            if (gathered) {
                for (int q = k[2] + 1; q < j; q++) {
                    if (cgraph->nodes[q] == h.conv.root) {
                        h.gather = q;
                    }
                }
                if (h.gather < 0) {
                    return false;
                }
            }
            j = sc;
            continue;
        }
        if (n->op == GGML_OP_ADD && add == nullptr) {
            h.alpha = root(n->src[0]) == p1 ? p1 : root(n->src[0]) == p2 ? p2 : nullptr;
            h.dt = n->src[1];
            if (h.alpha == nullptr || !vec(n, n_g) || !vec(n->src[0], n_g) || !vec(h.dt, H) || h.dt->ne[0] != H || n->ne[0] != H) {
                return false;
            }
            add = n;
        } else if (n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SOFTPLUS && add != nullptr && n->src[0] == add) {
            sp = n;
        } else if (n->op == GGML_OP_MUL && sp != nullptr && h.g == nullptr && (n->src[0] == sp || n->src[1] == sp)) {
            h.a = n->src[0] == sp ? n->src[1] : n->src[0];
            if (!vec(h.a, H) || h.a->ne[0] != H || !vec(n, n_g)) {
                return false;
            }
            h.g = n;
        } else if (n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SIGMOID && h.sig == nullptr) {
            h.beta = root(n->src[0]) == p1 ? p1 : root(n->src[0]) == p2 ? p2 : nullptr;
            if (h.beta == nullptr || !vec(n, n_g)) {
                return false;
            }
            h.sig = n;
        } else if (n->op == GGML_OP_GATED_DELTA_NET) {
            h.gdn = n;
            h.gdn_idx = j;
            break;
        } else {
            return false;
        }
        h.nodes.push_back(j);
    }
    if (h.gdn == nullptr || h.concat < 0 || h.g == nullptr || h.sig == nullptr || h.alpha == h.beta || h.conv.slots.n > std::min(ggml_cuda_step_rows(2), act->ne[1] <= 8 ? 8 : 16)) {
        return false;
    }
    const ggml_tensor * out = h.conv.out;
    if (!ggml_cuda_gdn_head_usable(h.gdn) || h.gdn->src[0]->view_src != h.sc || h.gdn->src[1]->view_src != h.sc ||
            h.gdn->src[2]->view_src != out || root(h.gdn->src[3]) != h.g || root(h.gdn->src[4]) != h.sig) {
        return false;
    }
    // nothing else reads what is not computed any more (the products' raw gates, the window, the norm) nor the conv's
    // output, whose q and k channels are not normalised
    for (int j = i + 1, end = cgraph->n_nodes; j < end; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n == h.gdn || ggml_cuda_is_view_or_noop(n) || std::find(h.nodes.begin(), h.nodes.end(), j) != h.nodes.end()) {
            continue;
        }
        for (int s = 0; s < GGML_SCHED_ALIAS_SRC; s++) {
            const ggml_tensor * t = n->src[s] ? root(n->src[s]) : nullptr;
            if (t == nullptr) {
                continue;
            }
            for (int q : h.nodes) {
                if (t == cgraph->nodes[q] && n->src[s]->op != GGML_OP_CPY && cgraph->nodes[q]->op != GGML_OP_CPY) {
                    return false;
                }
            }
        }
    }
    if (layout_only) {
        return true;
    }
    if (h.gather >= 0 && !ggml_cuda_conv_absorbs_gather(cgraph, h.gather)) {
        return false;
    }
    // what the first two kernels write (before its turn in the graph) and the delta rule's output, against what is read
    // since: graph_optimize keeps the activation and the products alive until the delta rule
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * al = (const char *) a->data, * bl = (const char *) b->data;
        return al < bl + ggml_nbytes(b) && bl < al + ggml_nbytes(a);
    };
    const ggml_tensor * w[3] = { out, h.g, h.sig };
    for (int q = 0; q < 3; q++) {
        if (overlap(w[q], act) || overlap(w[q], qkv) || overlap(w[q], h.z) || overlap(w[q], h.gdn) || (q > 0 && overlap(w[q], w[0]))) {
            return false;
        }
    }
    const ggml_tensor * ids = h.gather >= 0 ? cgraph->nodes[h.gather]->src[1] : nullptr;
    return !overlap(h.g, h.sig) && !overlap(qkv, act) && !overlap(h.z, act) && !overlap(qkv, h.z) && !overlap(h.gdn, qkv) &&
           (ids == nullptr || (!overlap(ids, h.gdn) && !overlap(ids, out) && !overlap(ids, h.g) && !overlap(ids, h.sig)));
}


static bool ggml_cuda_gdn_head_run(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int * last) {
    ggml_cuda_gdn_head_match h;
    if (!ggml_cuda_gdn_head_find(cgraph, i, h, false)) {
        return false;
    }
    ggml_tensor * qkv = cgraph->nodes[i];
    const ggml_tensor * gr = h.gather >= 0 ? cgraph->nodes[h.gather] : nullptr;
    ggml_cuda_gdn_head & d = ggml_cuda_gdn_heads(cuda_ctx)[h.sc];
    d.out       = (const float *) h.conv.out->data;
    d.x         = (const float *) qkv->data;
    d.state     = (const float *) (gr ? gr->src[0]->data : h.conv.root->data);
    d.ids       = gr ? (const int32_t *) gr->src[1]->data : nullptr;
    d.state_row = gr ? (int64_t) (gr->src[0]->nb[1] / sizeof(float)) : 0;
    d.n_ch      = qkv->ne[0];
    d.n_slots   = h.conv.slots.n;
    for (int k = 0; k < d.n_slots; k++) {
        d.slot[k]     = (float *) h.conv.slots.dst[k];
        d.tail_col[k] = h.conv.slots.tail_col[k];
    }
    d.eps   = h.eps;
    d.scale = h.scale;
    d.ng = {};
    d.alive[0] = h.conv.out; d.alive[1] = h.g; d.alive[2] = h.sig;
#if defined(GGML_USE_HIP)
    // the conv state's slots are left to the delta rule's kernel (d.n_slots)
    ggml_cuda_mul_mat_vec_q_conv(*cuda_ctx, qkv, h.z, d.state, d.ids, d.state_row, (const float *) h.conv.w->data, (float *) h.conv.out->data);
    // the gates' kernel reads nothing the products' writes: no barrier between them (ggml_cuda_mm_ao_mark)
    unsigned long long id = 0;
    g_ggml_cuda_launch_ao = ggml_cuda_mm_ao_on() && cuda_ctx->curr_stream_no == 0 && cuda_ctx->stream_context().concurrent_events.empty() &&
                            ggml_cuda_capture_tail(cuda_ctx->stream(), &id) != nullptr;
    ggml_cuda_gdn_ab_gates(*cuda_ctx, h.alpha, h.beta, (const float *) h.dt->data, (const float *) h.a->data, (float *) h.g->data, (float *) h.sig->data);
#else
    ggml_cuda_dense_tiles_gdn_args ta = {};
    ta.qkv = qkv; ta.z = h.z; ta.alpha = h.alpha; ta.beta = h.beta;
    ta.state = d.state; ta.ids = d.ids; ta.state_row = d.state_row; ta.w = (const float *) h.conv.w->data; ta.out = (float *) h.conv.out->data;
    ta.n_slots = d.n_slots;
    for (int k = 0; k < d.n_slots; k++) {
        ta.slot[k] = d.slot[k]; ta.tail_col[k] = d.tail_col[k];
    }
    ta.dt = (const float *) h.dt->data; ta.a = (const float *) h.a->data; ta.g = (float *) h.g->data; ta.beta_out = (float *) h.sig->data;
    if (!ggml_cuda_dense_tiles_gdn(*cuda_ctx, ta)) {
        ggml_cuda_gdn_heads(cuda_ctx).erase(h.sc);
        return false;
    }
    d.n_slots = 0;   // the conv state is written
#endif // defined(GGML_USE_HIP)
    for (int q : h.nodes) {
        cuda_ctx->absorbed.insert(cgraph->nodes[q]);
    }
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_INFO("%s: the linear attention's convolution in its in-projection's kernel, its gates in their products' (GGML_CUDA_GDN_HEAD)\n", __func__);
    }
    *last = h.z_idx;
    return true;
}

// The conv state's GET_ROWS (one cache row per sequence) left to the cached ssm_conv that reads it: one
// sequence only (a thread may then write the row it read), nothing in between writes the cache or the
// row indices (see ggml_cuda_gdn_absorbs_gather), the gathered rows read by nothing else.
static bool ggml_cuda_conv_absorbs_gather(const ggml_cgraph * cgraph, int idx) {
    const ggml_tensor * gr = cgraph->nodes[idx];
    if (gr->op != GGML_OP_GET_ROWS || gr->ne[1] != 1 || gr->src[0]->type != GGML_TYPE_F32 ||
            gr->src[1]->type != GGML_TYPE_I32 || gr->src[0]->nb[0] != sizeof(float) || (gr->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * src = gr->src[0];
    const ggml_tensor * ids = gr->src[1];
    const char * slo = (const char *) src->data, * shi = slo + ggml_nbytes(src);
    const char * ilo = (const char *) ids->data, * ihi = ilo + ggml_nbytes(ids);
    ggml_cuda_uses_left uses(cgraph, idx);
    for (int k = idx + 1; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        uses.met(k);
        if (n->op == GGML_OP_CONCAT && ggml_cuda_view_root(n->src[0]) == gr) {
            ggml_cuda_conv_cached_match m;
            if (!ggml_cuda_match_conv_cached(cgraph, k, m, true)) {
                return false;
            }
            // nothing after reads the gathered rows (the concat's views are inside the fused group)
            for (int j = k + 1; j <= m.last; j++) {
                uses.met(j);
            }
            for (int j = m.last + 1; j < cgraph->n_nodes && uses.left > 0; j++) {
                uses.met(j);
                for (int q = 0; q < GGML_MAX_SRC; q++) {
                    const ggml_tensor * sq = cgraph->nodes[j]->src[q];
                    if (sq && ggml_cuda_view_root(sq) == gr) {
                        return false;
                    }
                }
            }
            return true;
        }
        if (!ggml_cuda_is_view_or_noop(n)) {
            for (int q = 0; q < GGML_MAX_SRC; q++) {
                const ggml_tensor * sq = n->src[q];
                if (sq && ggml_cuda_view_root(sq) == gr) {
                    return false;   // another reader before the concat
                }
            }
            if (n->data && ggml_nbytes(n) > 0) {
                const char * lo = (const char *) n->data, * hi = lo + ggml_nbytes(n);
                if ((lo < shi && slo < hi) || (lo < ihi && ilo < hi)) {
                    return false;
                }
            }
        }
    }
    return false;
}

static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}
static bool ggml_cuda_fusion_disabled();

// the deferred commits of the gated delta nets (ggml_gated_delta_net_set_replay) of a verification pass made at the
// start of the graph, one kernel per layer, instead of inside each layer's kernel: the 2 MiB state a layer writes
// otherwise sits dirty in the L2 right before its FFN, whose reads write it back (gate 37.4 -> 43.7 us after a GDN
// layer, 16 Dec.). As Citron's qwen4_delta_commit. Only when every replayed node takes its state through an absorbed
// gather of the cache rows and writes it there (the fused cache), outside the chunked kernels.
// GGML_CUDA_GDN_PRECOMMIT=1 (off by default: 16 Dec., verification of width 5, +235 us per graph, the commits
// 30 x 6.5 us against a gate gain of 0 - 1.3 us after a GDN layer)
static void ggml_cuda_gdn_precommit(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    static const bool on = getenv("GGML_CUDA_GDN_PRECOMMIT") && atoi(getenv("GGML_CUDA_GDN_PRECOMMIT")) != 0;
    if (!on || ggml_cuda_fusion_disabled()) {
        return;
    }
    std::vector<const ggml_tensor *> gathers;
    std::vector<std::pair<int, ggml_cuda_gated_delta_net_fused_cache>> todo;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_GET_ROWS && ggml_cuda_gdn_absorbs_gather(cgraph, i)) {
            gathers.push_back(n);
            continue;
        }
        if (n->op != GGML_OP_GATED_DELTA_NET || n->src[6] == nullptr) {
            continue;
        }
        ggml_cuda_gated_delta_net_fused_cache fc;
        if (ggml_get_op_params_i32(n, 0) != 1 || n->src[3]->ne[0] != 1 || n->src[2]->ne[3] != 1 ||
                ggml_cuda_gdn_wmma_usable(n) || ggml_cuda_try_gdn_cache_fusion(cgraph, i, fc) <= 0) {
            return;
        }
        const ggml_tensor * t = n->src[5];
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0) {
            t = t->src[0];
        }
        if (std::find(gathers.begin(), gathers.end(), t) == gathers.end()) {
            return;
        }
        todo.push_back({ i, fc });
    }
    if (todo.empty()) {
        return;
    }
    for (const ggml_tensor * g : gathers) {
        ctx.gdn_gathers.insert(g);
    }
    for (auto & [i, fc] : todo) {
        ggml_cuda_op_gated_delta_net_commit(ctx, cgraph->nodes[i], fc);
    }
    ctx.gdn_precommit = true;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    // DIAGNOSTIC (GGML_CUDA_FUSION_REFUSALS=1): the fusions the placement refuses, each node name once
    if (!is_ok && getenv("GGML_CUDA_FUSION_REFUSALS")) {
        static std::mutex mu;
        static std::set<std::string> seen;
        std::lock_guard<std::mutex> lock(mu);
        const std::string name = std::string(ggml_op_desc(cgraph->nodes[node_idx])) + " " + cgraph->nodes[node_idx]->name +
            " x" + std::to_string(node_count) + " ne1=" + std::to_string(cgraph->nodes[node_idx]->ne[1]);
        if (seen.insert(name).second) {
            GGML_LOG_INFO("fusion refused by overlap: %s\n", name.c_str());
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       weighted     = nullptr;   // the last MUL (experts x weights), whose views the adds sum
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || n_tokens <= 0) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.weighted     = const_cast<ggml_tensor *>(weighted);
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip
static bool ggml_cuda_fusion_disabled() {
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    return disable_fusion;
}

// the nodes of the fused mean of gathered rows starting at GET_ROWS node i (ggml_cuda_try_fuse), 0 if it does not apply
// plan: by the graph alone, before the tensors have an address
static int ggml_cuda_get_rows_mean_match(const ggml_cgraph * cgraph, int i, int * n_group_out, bool plan = false) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op == GGML_OP_GET_ROWS && node->type == GGML_TYPE_F32 && i + 4 < cgraph->n_nodes &&
            (node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_Q4_0) &&
            node->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(node->src[1]) && ggml_is_contiguous(node) &&
            node->ne[2] == 1 && node->ne[3] == 1 && node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1) {
        const ggml_tensor * rs = cgraph->nodes[i + 1];
        const int n_group = rs->op == GGML_OP_RESHAPE && rs->src[0] == node && rs->ne[3] == 1 ? (int) rs->ne[1] : 0;
        const int count = 2 + 2*n_group + 1;   // GET_ROWS, RESHAPE, (VIEW, CONT|ADD) per member, SCALE
        if (n_group >= 2 && n_group <= 8 && i + count <= cgraph->n_nodes && node->ne[0] % 2 == 0) {
            bool ok = true;
            const ggml_tensor * prev = nullptr;
            for (int k = 0; k < n_group && ok; ++k) {
                const ggml_tensor * view = cgraph->nodes[i + 2 + 2*k];
                const ggml_tensor * op   = cgraph->nodes[i + 3 + 2*k];
                ok = view->op == GGML_OP_VIEW && view->src[0] == rs && view->view_offs == (size_t) k*rs->nb[1] &&
                     view->ne[0] == rs->ne[0] && view->ne[1] == rs->ne[2] && view->ne[2] == 1 && view->ne[3] == 1 &&
                     view->nb[1] == rs->nb[2] && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
                     ggml_are_same_shape(op, view) &&
                     (k == 0 ? op->op == GGML_OP_CONT && op->src[0] == view
                             : op->op == GGML_OP_ADD && op->src[0] == prev && op->src[1] == view);
                prev = op;
            }
            const ggml_tensor * scale = cgraph->nodes[i + count - 1];
            if (ok && scale->op == GGML_OP_SCALE && scale->src[0] == prev && ggml_is_contiguous(scale) &&
                    scale->type == GGML_TYPE_F32) {
                enum ggml_op ops[2 + 2*8 + 1];
                for (int k = 0; k < count; ++k) {
                    ops[k] = cgraph->nodes[i + k]->op;
                }
                const int out_idx = i + count - 1;
                // the output must not cover the rows or the indices the kernel reads
                const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                    const char * a0 = (const char *) a->data; const char * b0 = (const char *) b->data;
                    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
                };
                if (ggml_can_fuse_subgraph(cgraph, i, count, ops, &out_idx, 1) &&
                        (plan || (!overlaps(scale, node->src[0]) && !overlaps(scale, node->src[1])))) {
                    *n_group_out = n_group;
                    return count;
                }
            }
        }
    }
    return 0;
}

// the SET_ROWS (its index) of a Q8_0 row padded with zeros starting at FILL node i (ggml_cuda_try_fuse), -1 if none
static int ggml_cuda_set_rows_padded_match(const ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_SET_ROWS_PADDED") != nullptr;
    const ggml_tensor * node = cgraph->nodes[i];
    if (disabled || node->op != GGML_OP_FILL || node->type != GGML_TYPE_F32 || ggml_get_op_params_f32(node, 0) != 0.0f ||
            i + 2 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * cat = cgraph->nodes[i + 1];
    int nodes[8] = { i, i + 1 };
    ggml_op ops[8] = { GGML_OP_FILL, GGML_OP_CONCAT };
    int n = 2;
    int k = i + 2;
    const ggml_tensor * src = nullptr;
    while (k < cgraph->n_nodes && n < 7 && ggml_cuda_is_view_or_noop(cgraph->nodes[k]) && cgraph->nodes[k]->view_src == cat &&
           cgraph->nodes[k]->view_offs == 0) {
        nodes[n] = k;
        ops[n++] = cgraph->nodes[k]->op;
        k++;
    }
    const ggml_tensor * sr = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (sr && sr->op == GGML_OP_SET_ROWS) {
        src = sr->src[0];
    }
    const ggml_tensor * values = cat->src[0];
    if (src && (src == cat || (src->view_src == cat && src->view_offs == 0)) && cat->op == GGML_OP_CONCAT &&
            cat->src[1] == node && ggml_get_op_params_i32(cat, 0) == 0 && ggml_is_contiguous(cat) &&
            sr->type == GGML_TYPE_Q8_0 && values->type == GGML_TYPE_F32 && ggml_is_contiguous(values) &&
            values->ne[0] % QK8_0 == 0 && ggml_nrows(values) == ggml_nrows(src) && ggml_is_contiguous(src)) {
        nodes[n] = k;
        ops[n++] = GGML_OP_SET_ROWS;
        if (ggml_can_fuse_subgraph_ext(cgraph, nodes, n, ops, &k, 1)) {
            return k;
        }
    }
    return -1;
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst);

// a MoE router left to the hosted MoE block's entry kernel (k_moe_hosted_enter computes it with mul_mat_vec_f's
// arithmetic, its top-k waiting for it): BF16 weights of TOPK_MOE_HOSTED_N_EXPERT rows in device memory, a few
// contiguous F32 columns, the layout mul_mat_vec_f reads 4 values at a time with 256 threads, the next node reading the
// logits and a hosted block after it. GGML_CUDA_MOE_ROUTER=0: launched by its node
static bool ggml_cuda_router_defer_ok(const ggml_cgraph * cgraph, int i) {
    static const bool on = !getenv("GGML_CUDA_MOE_ROUTER") || atoi(getenv("GGML_CUDA_MOE_ROUTER")) != 0;
    const ggml_tensor * node = cgraph->nodes[i];
    if (!on || node->op != GGML_OP_MUL_MAT || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * y = node->src[1];
    const int64_t k = w->ne[0];
    if (w->type != GGML_TYPE_BF16 || !topk_moe_hosted_n_expert_ok(w->ne[1]) || w->ne[2] != 1 || w->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !w->buffer || !ggml_backend_buft_is_cuda(w->buffer->buft) ||
            y->type != GGML_TYPE_F32 || y->ne[0] != k || y->ne[1] < 1 || y->ne[1] > 8 || y->ne[2] != 1 || y->ne[3] != 1 ||
            y->nb[0] != sizeof(float) || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) ||
            k % 4 != 0 || (y->nb[1] / sizeof(float)) % 4 != 0 || (uintptr_t) w->data % 8 != 0 || (uintptr_t) y->data % 16 != 0) {
        return false;
    }
    // mul_mat_vec_f's block size for this width: 256 only
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    int64_t bs_best = warp_size, niter_best = (k + 2*warp_size - 1) / (2*warp_size);
    for (int64_t bs = 2*warp_size; bs <= 256; bs += warp_size) {
        const int64_t niter = (k + 2*bs - 1) / (2*bs);
        if (niter < niter_best) {
            niter_best = niter;
            bs_best = bs;
        }
    }
    if (bs_best != 256) {
        return false;
    }
    const ggml_tensor * next = cgraph->nodes[i + 1];
    if (next->op != GGML_OP_SOFT_MAX || next->src[0] != node) {
        return false;
    }
    for (int j = i + 2; j < std::min(i + 24, cgraph->n_nodes); j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_MUL_MAT_ID) {
            return n->src[0]->buffer && !ggml_backend_buft_is_cuda(n->src[0]->buffer->buft);
        }
    }
    return false;
}

void ggml_cuda_router_flush(ggml_backend_cuda_context & ctx) {
    ggml_tensor * node = (ggml_tensor *) ctx.router_pending;
    if (!node) {
        return;
    }
    ctx.router_pending = nullptr;
    ctx.router_next = -1;
    GGML_ASSERT(ggml_cuda_compute_forward(ctx, node));
}

static bool ggml_cuda_router_read(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (!ctx.router_pending) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * src = node->src[j];
        if (src && (src == ctx.router_pending || src->view_src == ctx.router_pending)) {
            return true;
        }
    }
    return false;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// GGML_CUDA_ROUTER_THIN (NVIDIA Ampere and newer, on by default; 0: the products apart): a prompt's MoE router and the shared expert's gate
// (ffn_gate_inp_shexp: one row, the same activation) in one thin BF16 product, a port of Basalt's thin_kernel
// (router-thin.cu, MIT). In place of the F32 -> BF16 conversion of the activation, the router's cuBLAS product and the
// gate's own mul_mat_vec_f (RTX 3090, Qwen4-35B-A3B: 15.0 ms at 8k, 67.7 at 40k; Basalt 8.3 / 39.8). The router's
// arithmetic changes (BF16 activation as before, FP32 accumulation in another order than cuBLAS), the gate's too (FP32,
// another order). RTX 3090, Qwen4-35B-A3B UD-Q3_K_XL, 23 Dec.: TTFT -8 / -14 / -28 ms at 8k / 19k / 40k (4 runs each);
// GGML_CUDA_ROUTER_THIN_CHECK=1: 3.07 M token-layers, no top-k flip, the logits identical, the gate within 9.5e-7.
// GGML_CUDA_ROUTER_THIN_MIN: the fewest tokens (default 64; at least 9: MOE4 and the hosted blocks take 8 at most)
static bool ggml_cuda_router_thin_on() {
    static const bool on = !getenv("GGML_CUDA_ROUTER_THIN") || atoi(getenv("GGML_CUDA_ROUTER_THIN")) != 0;
    return on;
}

static int64_t ggml_cuda_router_thin_min() {
    static const int64_t m = getenv("GGML_CUDA_ROUTER_THIN_MIN") ? std::max<int64_t>(9, atoll(getenv("GGML_CUDA_ROUTER_THIN_MIN"))) : 64;
    return m;
}

// a prompt batch's MoE router at node i: BF16 weights [K, N] in device memory (K % 64 == 0, N <= 1024), an F32
// activation [K, T] of unit stride (T >= the minimum), an F32 contiguous output read by the next node's SOFT_MAX.
// Shapes only (graph_optimize, before allocation)
static bool ggml_cuda_router_thin_router(const ggml_cgraph * cgraph, const int i, const int device) {
    if (!ggml_cuda_router_thin_on() || i < 0 || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    const ggml_tensor * next = cgraph->nodes[i + 1];
    if (node->op != GGML_OP_MUL_MAT || next->op != GGML_OP_SOFT_MAX || next->src[0] != node) {
        return false;
    }
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * y = node->src[1];
    const int cc = ggml_cuda_info().devices[device].cc;
    return ampere_mma_available(cc) && w->type == GGML_TYPE_BF16 && w->ne[1] >= 2 && w->ne[1] <= 1024 &&
           w->ne[0] % 64 == 0 && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) && w->buffer &&
           ggml_backend_buft_is_cuda(w->buffer->buft) &&
           y->type == GGML_TYPE_F32 && y->ne[0] == w->ne[0] && y->ne[1] >= ggml_cuda_router_thin_min() &&
           y->ne[2] == 1 && y->ne[3] == 1 && y->nb[0] == sizeof(float) && y->nb[1] % 16 == 0 &&
           node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && !ggml_cuda_op_mul_mat_use_fwht(node);
}

// the shared expert's gate of a router: a MUL_MAT of one row of the router's width (F32 or BF16, device memory) by the
// router's activation (the same tensor, or the same view of the same tensor), an F32 contiguous output. Shapes only
static bool ggml_cuda_router_thin_gate(const ggml_tensor * router, const ggml_tensor * t) {
    if (t->op != GGML_OP_MUL_MAT || t->type != GGML_TYPE_F32 || t->ne[0] != 1 || !ggml_is_contiguous(t)) {
        return false;
    }
    const ggml_tensor * y  = router->src[1];
    const ggml_tensor * tw = t->src[0];
    const ggml_tensor * ty = t->src[1];
    const bool same_y = ty == y || (ty->view_src && ty->view_src == y->view_src && ty->view_offs == y->view_offs &&
                                    ggml_are_same_shape(ty, y) && ggml_are_same_stride(ty, y));
    return same_y && (tw->type == GGML_TYPE_F32 || tw->type == GGML_TYPE_BF16) && tw->ne[0] == router->src[0]->ne[0] &&
           tw->ne[1] == 1 && tw->ne[2] == 1 && tw->ne[3] == 1 && ggml_is_contiguous(tw) && tw->buffer &&
           ggml_backend_buft_is_cuda(tw->buffer->buft) && !ggml_cuda_op_mul_mat_use_fwht(t);
}

// GGML_CUDA_ROUTER_THIN, in graph_optimize (before allocation): the shared expert's gate, which the graph computes after
// the routed experts (moe_interleave), moved right BEFORE its router, so that ggml-alloc places its output while the
// router's logits are placed (nothing between them to clash with) and the router stays next to its SOFT_MAX (the top-k
// fusions start there). Only when the gate reads nothing computed from the router on (its activation is the router's).
// Returns the number of gates moved
static int ggml_cuda_router_thin_reorder(const int device, ggml_cgraph * cgraph) {
    if (!ggml_cuda_router_thin_on()) {
        return 0;
    }
    int moved = 0;
    for (int i = 0; i + 2 < cgraph->n_nodes; i++) {
        if (!ggml_cuda_router_thin_router(cgraph, i, device)) {
            continue;
        }
        ggml_tensor * router = cgraph->nodes[i];
        if (i > 0 && ggml_cuda_router_thin_gate(router, cgraph->nodes[i - 1])) {
            continue;   // already in place (a graph optimized twice)
        }
        int g = -1;
        for (int j = i + 2; j < std::min(i + 256, cgraph->n_nodes) && g < 0; j++) {
            if (ggml_cuda_router_thin_router(cgraph, j, device)) {
                break;   // the next layer's router
            }
            if (ggml_cuda_router_thin_gate(router, cgraph->nodes[j])) {
                g = j;
            }
        }
        if (g < 0) {
            continue;
        }
        const ggml_tensor * gate = cgraph->nodes[g];
        bool reads_after = false;
        for (int s = 0; s < GGML_MAX_SRC && !reads_after; s++) {
            const ggml_tensor * src = gate->src[s];
            for (int k = i; k < g && src && !reads_after; k++) {
                reads_after = src == cgraph->nodes[k] || src->view_src == cgraph->nodes[k];
            }
        }
        if (reads_after) {
            continue;
        }
        std::rotate(cgraph->nodes + i, cgraph->nodes + g, cgraph->nodes + g + 1);
        moved++;
        i++;   // the router, now at i + 1
    }
    return moved;
}

// GGML_CUDA_ROUTER_THIN, at run time, node i: the shared expert's gate moved before its router (i + 1), or a router alone
// (no gate, or a gate left where it was). Fills *router and *gate (or nullptr); returns the number of nodes after i that
// the launch covers (1 with the gate, 0 without), -1: not taken. Addresses: the outputs overlap neither the activation
// nor each other; the activation is written whole (not elided, not at half precision)
static int ggml_cuda_router_thin_match(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i,
                                       ggml_tensor ** router_out, ggml_tensor ** gate_out) {
    if (!ggml_cuda_router_thin_on() || cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return -1;
    }
    ggml_tensor * node   = cgraph->nodes[i];
    ggml_tensor * gate   = nullptr;
    ggml_tensor * router = nullptr;
    if (ggml_cuda_router_thin_router(cgraph, i + 1, ctx.device) && ggml_cuda_router_thin_gate(cgraph->nodes[i + 1], node) &&
            (cgraph->nodes[i + 1]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        gate   = node;
        router = cgraph->nodes[i + 1];
    } else if (ggml_cuda_router_thin_router(cgraph, i, ctx.device)) {
        router = node;
    } else {
        return -1;
    }
    const ggml_tensor * y = router->src[1];
    const ggml_tensor * yr = y->view_src ? y->view_src : y;
    if (((y->flags | yr->flags) & (GGML_TENSOR_FLAG_ELIDED | GGML_TENSOR_FLAG_HALF)) || !y->data || !router->data ||
            (gate && (!gate->data || gate->src[1]->data != y->data))) {
        return -1;
    }
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    if (overlap(router, y) || (gate && (overlap(gate, y) || overlap(gate, router)))) {
        return -1;
    }
    *router_out = router;
    *gate_out   = gate;
    return gate ? 1 : 0;
}

// GGML_CUDA_ROUTER_THIN_CHECK=1 (diagnostic): the old path (cuBLAS router, mul_mat_vec_f
// gate) into a scratch beside the thin product, compared: max abs / relative difference of the logits and the gate, and
// the tokens whose top-k expert set differs (k from the MoE block's ids). The first 8 launches one line each, then a
// running summary every 40. Not while a CUDA graph is captured (synchronous copies)
struct ggml_cuda_router_thin_stats {
    int64_t calls = 0, tokens = 0, flips = 0, gate_calls = 0;
    double  max_dl = 0.0, max_rl = 0.0, max_dg = 0.0, max_rg = 0.0;
};

static void ggml_cuda_router_thin_compare(const ggml_cgraph * cgraph, const int r, const ggml_tensor * router,
        const float * ref_l, const ggml_tensor * gate, const float * ref_g, cudaStream_t stream) {
    static ggml_cuda_router_thin_stats st;
    const int64_t N = router->ne[0], T = router->ne[1];
    int64_t k = 8;
    for (int j = r + 1; j < std::min(r + 64, cgraph->n_nodes); j++) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_MUL_MAT_ID && t->src[2]) {
            k = t->src[2]->ne[0];
            break;
        }
    }
    k = std::min(k, N);
    std::vector<float> a(N*T), b(N*T), ga, gb;
    CUDA_CHECK(cudaMemcpyAsync(a.data(), router->data, N*T*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(b.data(), ref_l, N*T*sizeof(float), cudaMemcpyDeviceToHost, stream));
    if (gate) {
        ga.resize(T);
        gb.resize(T);
        const int64_t ldg = gate->nb[1] / sizeof(float);
        CUDA_CHECK(cudaMemcpy2DAsync(ga.data(), sizeof(float), gate->data, ldg*sizeof(float), sizeof(float), T, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpy2DAsync(gb.data(), sizeof(float), ref_g, ldg*sizeof(float), sizeof(float), T, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double dl = 0.0, ml = 0.0, dg = 0.0, mg = 0.0;
    int64_t flips = 0, first_flip = -1;
    std::vector<int> ia(N), ib(N);
    for (int64_t t = 0; t < T; t++) {
        const float * pa = a.data() + t*N, * pb = b.data() + t*N;
        for (int64_t n = 0; n < N; n++) {
            dl = std::max(dl, (double) fabsf(pa[n] - pb[n]));
            ml = std::max(ml, (double) fabsf(pb[n]));
        }
        for (int64_t n = 0; n < N; n++) {
            ia[n] = (int) n;
            ib[n] = (int) n;
        }
        std::partial_sort(ia.begin(), ia.begin() + k, ia.end(), [&](int u, int v) { return pa[u] > pa[v] || (pa[u] == pa[v] && u < v); });
        std::partial_sort(ib.begin(), ib.begin() + k, ib.end(), [&](int u, int v) { return pb[u] > pb[v] || (pb[u] == pb[v] && u < v); });
        std::sort(ia.begin(), ia.begin() + k);
        std::sort(ib.begin(), ib.begin() + k);
        if (!std::equal(ia.begin(), ia.begin() + k, ib.begin())) {
            flips++;
            if (first_flip < 0) {
                first_flip = t;
            }
        }
        if (gate) {
            dg = std::max(dg, (double) fabsf(ga[t] - gb[t]));
            mg = std::max(mg, (double) fabsf(gb[t]));
        }
    }
    const double rl = ml > 0.0 ? dl / ml : 0.0, rg = mg > 0.0 ? dg / mg : 0.0;
    st.calls++;
    st.tokens += T;
    st.flips  += flips;
    st.gate_calls += gate ? 1 : 0;
    st.max_dl = std::max(st.max_dl, dl);
    st.max_rl = std::max(st.max_rl, rl);
    st.max_dg = std::max(st.max_dg, dg);
    st.max_rg = std::max(st.max_rg, rg);
    if (st.calls <= 8) {
        GGML_LOG_INFO("router thin check %s%s%s: %lld tokens, %lld rows, logits max |d| %.3e (rel %.3e of max |ref| %.3g), "
                      "gate max |d| %.3e (rel %.3e), top-%lld set differs on %lld tokens (first %lld)\n",
                router->name, gate ? " + " : "", gate ? gate->name : "", (long long) T, (long long) N, dl, rl, ml, dg, rg,
                (long long) k, (long long) flips, (long long) first_flip);
    }
    if (st.calls % 40 == 0) {
        GGML_LOG_INFO("router thin check summary: %lld launches (%lld with the gate), %lld token-layers, top-k flips %lld "
                      "(%.4f %%), logits max |d| %.3e (rel %.3e), gate max |d| %.3e (rel %.3e)\n",
                (long long) st.calls, (long long) st.gate_calls, (long long) st.tokens, (long long) st.flips,
                st.tokens ? 100.0 * st.flips / st.tokens : 0.0, st.max_dl, st.max_rl, st.max_dg, st.max_rg);
    }
}

// GGML_CUDA_ROUTER_THIN: the launch for a match (ggml_cuda_router_thin_match); false: nothing launched (the nodes go
// their usual way)
static bool ggml_cuda_router_thin_run(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int r,
                                      ggml_tensor * router, ggml_tensor * gate) {
    static const bool check = getenv("GGML_CUDA_ROUTER_THIN_CHECK") && atoi(getenv("GGML_CUDA_ROUTER_THIN_CHECK")) != 0;
    const ggml_tensor * w = router->src[0];
    const ggml_tensor * y = router->src[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float> ref_l(ctx.pool());
    ggml_cuda_pool_alloc<float> ref_g(ctx.pool());
    bool do_check = false;
    if (check) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cs));
        if (cs == cudaStreamCaptureStatusNone) {
            do_check = true;
            // the old path, on copies of the nodes whose outputs go to the scratch
            ggml_tensor tr = *router;
            tr.data = ref_l.alloc(ggml_nelements(router));
            GGML_ASSERT(ggml_cuda_compute_forward(ctx, &tr));
            if (gate) {
                ggml_tensor tg = *gate;
                tg.data = ref_g.alloc(ggml_nelements(gate));
                GGML_ASSERT(ggml_cuda_compute_forward(ctx, &tg));
            }
        } else {
            static bool said = false;
            if (!said) {
                said = true;
                GGML_LOG_WARN("%s: GGML_CUDA_ROUTER_THIN_CHECK: no check while a CUDA graph is captured\n", __func__);
            }
        }
    }
    const ggml_tensor * gw = gate ? gate->src[0] : nullptr;
    const bool ok = ggml_cuda_router_thin_launch(cc, (const float *) y->data, (int64_t) (y->nb[1] / sizeof(float)), w->data,
            (int) w->ne[1], (float *) router->data, (int64_t) (router->nb[1] / sizeof(float)), gw ? gw->data : nullptr,
            gw && gw->type == GGML_TYPE_BF16, gate ? (float *) gate->data : nullptr,
            gate ? (int64_t) (gate->nb[1] / sizeof(float)) : 0, (int) y->ne[1], (int) w->ne[0], stream);
    if (!ok) {
        return false;   // the scratch of a check is freed unused; the nodes compute themselves
    }
    static std::atomic<int> n_log{0};
    if (n_log.load(std::memory_order_relaxed) < 2 && n_log.fetch_add(1) < 2) {
        GGML_LOG_INFO("router thin: %s%s%s in one product (%lld tokens)\n", router->name, gate ? " and " : "",
                gate ? gate->name : "", (long long) y->ne[1]);
    }
    if (do_check) {
        ggml_cuda_router_thin_compare(cgraph, r, router, ref_l.get(), gate, gate ? ref_g.get() : nullptr, stream);
    }
    return true;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// SCALE, SIGMOID, SCALE, DSV4_HC_POST (the gated hc_combine), RMS_NORM of its result, MUL by the [n_embd, hc] norm
// weights: the outputs are the combined streams (the next residual) and the normalized ones. xn may take the residual's
// own memory (ggml-alloc gives the norm the buffer hc_post freed; each thread reads its residual values before it writes
// them), nothing else it reads. GGML_CUDA_HC_POST_NORM=0 keeps the two kernels (comparisons)
static bool ggml_cuda_hc_post_norm_fusable(const ggml_cgraph * cgraph, int i) {
    static const bool enabled = !getenv("GGML_CUDA_HC_POST_NORM") || atoi(getenv("GGML_CUDA_HC_POST_NORM")) != 0;
    if (!enabled) {
        return false;
    }
    const ggml_tensor * post = cgraph->nodes[i + 3];
    const ggml_tensor * rms  = cgraph->nodes[i + 4];
    const ggml_tensor * mul  = cgraph->nodes[i + 5];
    if (post->op != GGML_OP_DSV4_HC_POST || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
            rms->src[0] != post || mul->src[0] != rms || mul->src[1] == rms) {
        return false;
    }
    const ggml_op ops[6] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int outputs[2] = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 6, ops, outputs, 2)) {
        return false;
    }
    if (!ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        return false;
    }
    if (!ggml_cuda_dsv4_hc_post_norm_supported(post, mul)) {
        return false;
    }
    const auto range = [](const ggml_tensor * t) {
        const int64_t a = (int64_t) t->data;
        return std::make_pair(a, a + (int64_t) ggml_cuda_nbytes_own(t));
    };
    const auto overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const auto ra = range(a), rb = range(b);
        return ra.first < rb.second && rb.first < ra.second;
    };
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * raw_gate = cgraph->nodes[i]->src[0];
    if (overlap(mul, post->src[0]) || overlap(mul, raw_gate) || overlap(mul, mul->src[1]) || overlap(mul, post)) {
        return false;
    }
    if (overlap(mul, residual) && (mul->data != residual->data || !ggml_is_contiguous(residual))) {
        return false;
    }
    return true;
}

// hc-mix.cu
bool ggml_cuda_hc_upmix_supported(int cc, const ggml_tensor * mm, const ggml_tensor * pre);
size_t ggml_cuda_hc_upmix_scratch_size(const ggml_tensor * mm, const ggml_tensor * pre);
void ggml_cuda_hc_upmix(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre, const ggml_tensor * res,
        const ggml_tensor * w_norm, bool res16);

// the gate of a hyper-connection read and its mix (qwen4exp, build_hc_mix): MUL_MAT (W_up, Q8_0 or BF16) of a prompt batch at i,
// the view of its result, DSV4_HC_PRE (gated) -> one kernel (hc-mix.cu). The mix's node, or -1: the nodes are not those,
// or the mix lies over the streams it reads
static int ggml_cuda_hc_upmix_match(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || i + 2 >= cgraph->n_nodes) {
        return -1;
    }
    int k = i + 1;
    while (k < cgraph->n_nodes && k < i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    const ggml_tensor * pre = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (!pre || pre->op != GGML_OP_DSV4_HC_PRE || k == i + 1 || !pre->src[1] || pre->src[1]->view_src != node ||
            !ggml_cuda_hc_upmix_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, node, pre)) {
        return -1;
    }
    int nodes[4];
    enum ggml_op ops[4];
    int n = 0;
    for (int j = i; j <= k; j++) {
        nodes[n] = j;
        ops[n++] = cgraph->nodes[j]->op;
    }
    const ggml_tensor * xn = pre->src[0];
    const ggml_tensor * lo = node->src[1];
    const char * a0 = (const char *) pre->data, * a1 = a0 + ggml_nbytes(pre);
    const char * b0 = (const char *) xn->data,  * b1 = b0 + ggml_cuda_nbytes_own(xn);
    const char * c0 = (const char *) lo->data,  * c1 = c0 + ggml_nbytes(lo);
    // the weight too: a copy of a weight left on the host (-ngl 0, the product offloaded) is a split input, dead for
    // ggml-alloc after the product, and the mix may take its memory (ggml_cuda_add_mmq_scratch keeps it alive)
    const char * d0 = (const char *) node->src[0]->data, * d1 = d0 + ggml_nbytes(node->src[0]);
    return ggml_can_fuse_subgraph_ext(cgraph, nodes, n, ops, &k, 1) && !(a0 < b1 && b0 < a1) && !(a0 < c1 && c0 < a1) &&
           !(a0 < d1 && d0 < a1) ? k : -1;
}

// the normalized streams of a hyper-connection read (mul, [n_embd, hc, T]) not written at all (GGML_CUDA_HC_XN_LAZY=0:
// written, F32): their producer leaves the norm's scale of each (token, stream) in their memory and the gate + mix
// kernel computes them again from the streams the norm read and its weights (1.34 GB less written at 32768 tokens; the
// write of half of it as FP16 took 2.1 ms of the producer's 7). Only when nothing reads them: their readers from
// `first` on are the inject (k_inject, computed by the producer), the batched Q8_0 products that read their q8_1 image
// (the down), and the mix, which the one kernel takes with its gate (ggml_cuda_hc_upmix_match, the same test as when it
// gets there). GGML_CUDA_HC_XN_LOG=1 says a refusal
static struct { const void * xn = nullptr; const ggml_tensor * res = nullptr, * w = nullptr; } g_hc_lazy;   // the streams last left so, until their mix
// GGML_CUDA_HC_XN_COUNT=1 (diagnostic): per prompt graph, the normalized streams left unwritten among the hc norms
static struct { long sites = 0, lazy = 0; } g_hc_xn_count;
static void ggml_cuda_hc_xn_count(const ggml_tensor * mul, bool lazy) {
    if (mul->ne[2] > 256) {
        g_hc_xn_count.sites++;
        g_hc_xn_count.lazy += lazy;
    }
}
// The one product of the normalized streams `mul` from `first` on other than the inject (k_inject) when it is BF16
// (Qwen4-35B-A3B's hc_ffn_down) and the FP16 kernel can read their FP16 image (ggml_cuda_hc_down16): no q8_1 image then,
// the producer writes the FP16 one in the streams' memory. nullptr: none, another type, or two products
static const ggml_tensor * ggml_cuda_hc_bf16_down(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
        const int first, const ggml_tensor * mul, const int k_inject) {
    const ggml_tensor * down = nullptr;
    for (int k = first, end = ggml_cuda_readers_end(cgraph, mul); k < end; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n == mul || k == k_inject || ggml_cuda_is_view_or_noop(n) || n->op != GGML_OP_MUL_MAT || !n->src[1] || n->src[1]->view_src != mul) {
            continue;
        }
        if (down) {
            return nullptr;
        }
        down = n;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!down || down->src[0]->type != GGML_TYPE_BF16 || down->ne[1] <= 8 || ggml_get_op_params_i32(down, 3) != GGML_PREC_DEFAULT ||
            down->src[1]->view_offs != 0 || ggml_nelements(down->src[1]) != ggml_nelements(mul) ||
            !ggml_cuda_dense_f16_image_applies(cc, down->src[0], down->src[1], down)) {
        return nullptr;
    }
    return down;
}

static bool ggml_cuda_hc_xn_lazy_ok(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int first,
        const ggml_tensor * mul, const int k_inject, const ggml_cuda_img & img, const ggml_tensor * img_mm) {
    static const bool on = !getenv("GGML_CUDA_HC_XN_LAZY") || atoi(getenv("GGML_CUDA_HC_XN_LAZY")) != 0;
    static const bool why = getenv("GGML_CUDA_HC_XN_LOG") != nullptr;
    static int said = 0;
    const auto no = [&](const char * reason, const ggml_tensor * t) {
        if (why && mul->ne[2] >= 256 && said < 12) {
            said++;
            GGML_LOG_INFO("hc lazy streams refused: %s (%s %s)\n", reason, t ? ggml_op_name(t->op) : "-", t ? t->name : "-");
        }
        return false;
    };
    // no q8_1 image: a BF16 down reads the FP16 image instead
    const ggml_tensor * down_bf16 = on && !img.p ? ggml_cuda_hc_bf16_down(cuda_ctx, cgraph, first, mul, k_inject) : nullptr;
    // the q8_1 image of MMQ; on NVIDIA also the BF16 / F16
    // image of cuBLAS (Qwen4-35B-A3B's BF16 hc_ffn_down): the product reads its image the same way (the producer's key)
#if !defined(GGML_USE_HIP)
    const bool img_kind_ok = img.kind == GGML_CUDA_IMG_Q8_1_D4 || img.kind == GGML_CUDA_IMG_BF16 ||
                             img.kind == GGML_CUDA_IMG_F16;
#else
    const bool img_kind_ok = img.kind == GGML_CUDA_IMG_Q8_1_D4;
#endif
    if (!on || (!down_bf16 && (!img.p || !img_kind_ok || !img_mm))) {
        return no("no q8_1 image", nullptr);
    }
    const auto reads = [&](const ggml_tensor * n) {
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (n->src[j] && (n->src[j] == mul || n->src[j]->view_src == mul)) {
                return true;
            }
        }
        return false;
    };
    int k_pre = -1;
    for (int k = first; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n == mul || ggml_cuda_is_view_or_noop(n) || !reads(n) || k == k_inject || (img_mm && n == img_mm) || n == down_bf16) {
            continue;
        }
        // a product of the image's group: the same activation, a Q8_0 matrix, batched (MMQ reads the q8_1 image)
        if (k_pre < 0 && img_mm && n->op == GGML_OP_MUL_MAT && n->src[0]->type == GGML_TYPE_Q8_0 && n->src[1] && n->src[1]->view_src == mul &&
                img_mm->src[1] && n->src[1]->data == img_mm->src[1]->data && ggml_are_same_shape(n->src[1], img_mm->src[1]) &&
                ggml_get_op_params_i32(n, 3) == GGML_PREC_DEFAULT && n->ne[1] > 8) {
            continue;
        }
#if !defined(GGML_USE_HIP)
        // GGML_CUDA_HC_XN_LAZY2 (NVIDIA, on by default; 0: off): a second cuBLAS product of the image's group (the same weight
        // type, src1 and scratch, after the image's product with no product in between): it finds the image the first one
        // read in the scratch (src1_reuse, the same key), never the streams
        if (k_pre < 0 && img_mm && n->op == GGML_OP_MUL_MAT && (img.kind == GGML_CUDA_IMG_BF16 || img.kind == GGML_CUDA_IMG_F16)) {
            static const bool lazy2 = !getenv("GGML_CUDA_HC_XN_LAZY2") || atoi(getenv("GGML_CUDA_HC_XN_LAZY2")) != 0;
            int k_img = -1;
            for (int q = first; q < k && lazy2; q++) {
                k_img = cgraph->nodes[q] == img_mm ? q : k_img;
            }
            bool between = false;
            for (int q = k_img + 1; k_img >= 0 && q < k; q++) {
                const ggml_tensor * t = cgraph->nodes[q];
                between = between || t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_OUT_PROD;
            }
            if (lazy2 && k_img >= 0 && !between && img_mm->src[1] && n->src[1] && n->src[0]->type == img_mm->src[0]->type &&
                    n->src[1]->data == img_mm->src[1]->data && ggml_are_same_shape(n->src[1], img_mm->src[1]) &&
                    ggml_are_same_stride(n->src[1], img_mm->src[1]) &&
                    n->src[GGML_SCHED_SCRATCH_SRC] && n->src[GGML_SCHED_SCRATCH_SRC] == img_mm->src[GGML_SCHED_SCRATCH_SRC] &&
                    ggml_get_op_params_i32(n, 3) == GGML_PREC_DEFAULT && ggml_get_op_params_i32(img_mm, 3) == GGML_PREC_DEFAULT &&
                    n->ne[1] > 8) {
                if (why && mul->ne[2] >= 256 && said < 12) {
                    said++;
                    GGML_LOG_INFO("hc lazy: %s takes the image of %s from the scratch\n", n->name, img_mm->name);
                }
                continue;
            }
        }
#endif // !defined(GGML_USE_HIP)
        if (n->op != GGML_OP_DSV4_HC_PRE || k_pre >= 0) {
            if (why && mul->ne[2] >= 256 && said < 12 && n->op == GGML_OP_MUL_MAT) {
                GGML_LOG_INFO("hc lazy: the other reader %s: %s [%lld %lld] src1 %s offs %zu [%lld %lld %lld]; image product %s: %s src1 %s [%lld %lld %lld], kind %d, bf16 down %s\n",
                    n->name, ggml_type_name(n->src[0]->type), (long long) n->src[0]->ne[0], (long long) n->src[0]->ne[1], n->src[1]->name,
                    n->src[1]->view_offs, (long long) n->src[1]->ne[0], (long long) n->src[1]->ne[1], (long long) n->src[1]->ne[2],
                    img_mm ? img_mm->name : "-", img_mm ? ggml_type_name(img_mm->src[0]->type) : "-", img_mm && img_mm->src[1] ? img_mm->src[1]->name : "-",
                    img_mm && img_mm->src[1] ? (long long) img_mm->src[1]->ne[0] : 0LL, img_mm && img_mm->src[1] ? (long long) img_mm->src[1]->ne[1] : 0LL,
                    img_mm && img_mm->src[1] ? (long long) img_mm->src[1]->ne[2] : 0LL, img.kind, down_bf16 ? down_bf16->name : "-");
            }
            return no("another reader", n);
        }
        k_pre = k;
    }
    if (k_pre < 0) {
        return no("no mix", nullptr);
    }
    const ggml_tensor * gate = cgraph->nodes[k_pre]->src[1] ? cgraph->nodes[k_pre]->src[1]->view_src : nullptr;
    for (int j = k_pre - 1; j >= std::max(first, k_pre - 4); j--) {
        if (cgraph->nodes[j] == gate) {
            return ggml_cuda_hc_upmix_match(cuda_ctx, cgraph, j) == k_pre ? true : no("the gate + mix kernel would not take it", gate);
        }
    }
    return no("gate not found before the mix", gate);
}

// the combined streams of a hyper-connection write (DSV4_HC_POST, [n_embd, hc, T]) as FP16 in the first half of their
// memory (GGML_CUDA_HC_RES16=0: F32): half the bytes the producer writes, the next producer and the gate + mix kernel
// read. The streams a producer wrote so, until the next producer has read them
static std::unordered_set<const void *> g_hc_res16;

// whether the kernel of the gated hc_post, its norm and the next half's inject (ggml_cuda_op_rms_norm_mul_inject) takes
// the nodes from the SCALE at i; *k_mm: the inject product's node
static bool ggml_cuda_hc_producer_match(const ggml_cgraph * cgraph, const int i, int * k_mm) {
    if (i < 0 || i + 5 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_SCALE || !ggml_cuda_hc_post_norm_fusable(cgraph, i)) {
        return false;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    const ggml_tensor * post = cgraph->nodes[i + 3];
    const ggml_tensor * rms  = cgraph->nodes[i + 4];
    const ggml_tensor * mul  = cgraph->nodes[i + 5];
    int k = i + 6;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    const ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    static const bool norm_inject = !getenv("GGML_CUDA_NORM_INJECT") || atoi(getenv("GGML_CUDA_NORM_INJECT")) != 0;
    if (!(norm_inject && mm && mm->op == GGML_OP_MUL_MAT && mm->ne[1] > 8 && mm->src[0]->ne[1] == 4 &&
            ggml_get_op_params_i32(mm, 3) == GGML_PREC_DEFAULT && ggml_cuda_rms_norm_mul_inject_supported(rms, mul, mm))) {
        return false;
    }
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * bo       = post->src[0];
    const ggml_tensor * raw      = node->src[0];
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data, * a1 = a0 + ggml_cuda_nbytes_own(a);
        const char * b0 = (const char *) b->data, * b1 = b0 + ggml_cuda_nbytes_own(b);
        return a0 < b1 && b0 < a1;
    };
    const int nodes[7] = { i, i + 1, i + 2, i + 3, i + 4, i + 5, k };
    const enum ggml_op ops[7] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM,
                                  GGML_OP_MUL, GGML_OP_MUL_MAT };
    const int outputs[3] = { i + 3, i + 5, k };
    if (k_mm) {
        *k_mm = k;
    }
    return residual->type == GGML_TYPE_F32 && residual->nb[0] == sizeof(float) && ggml_cuda_is_aligned(residual, 16) &&
        residual->nb[1] % 16 == 0 && residual->nb[2] % 16 == 0 && ggml_are_same_shape(residual, post) &&
        ggml_can_fuse_subgraph_ext(cgraph, nodes, 7, ops, outputs, 3) &&
        !overlaps(mm, residual) && !overlaps(mm, bo) && !overlaps(mm, raw) && !overlaps(mm, mul) && !overlaps(mm, post);
}

// whether the combined streams `post` that the producer at i writes (its inject product at k_mm) may be FP16: the gate +
// mix kernel reads them (lazy), and their only other reader after k_mm is the next hyper-connection write, as its
// residual, which the same producer kernel takes
static bool ggml_cuda_hc_res16_ok(const ggml_cgraph * cgraph, const ggml_tensor * post, const int k_mm) {
    static const bool on = !getenv("GGML_CUDA_HC_RES16") || atoi(getenv("GGML_CUDA_HC_RES16")) != 0;
    if (!on || !ggml_is_contiguous(post) || post->ne[1] != 4) {
        return false;
    }
    bool next = false;
    for (int k = k_mm + 1; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        bool reads = false;
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            reads = reads || (n->src[j] && (n->src[j] == post || n->src[j]->view_src == post));
        }
        if (!reads) {
            continue;
        }
        if (next || n->op != GGML_OP_DSV4_HC_POST || n->src[1] != post || n->src[0] == post ||
                !ggml_are_same_stride(n->src[1], post) || !ggml_cuda_hc_producer_match(cgraph, k - 3, nullptr)) {
            return false;
        }
        next = true;
    }
    return next;
}

// The normalized streams of a hyper-connection read left unwritten (lazy): their one batched Q8_0 product from `first`
// on (the down, 320 rows x 10240) on the FP16 kernel (dense-f16.cu), reading an FP16 image of the streams that the
// producer writes in the streams' own memory, after the norm's scales, in the place of the q8_1 image in the products'
// scratch: that memory is reserved for the F32 streams and holds 4 floats a token. The image then given to the
// producer, and the product noted for ggml_cuda_mul_mat; else img as it is. GGML_CUDA_HC_DOWN16=0: the q8_1 image
static bool ggml_cuda_hc_down16(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int first, const ggml_tensor * mul,
        const int k_inject, ggml_cuda_img * img) {
    static const bool on = !getenv("GGML_CUDA_HC_DOWN16") || atoi(getenv("GGML_CUDA_HC_DOWN16")) != 0;
    cuda_ctx->x16_mm = nullptr;
    cuda_ctx->x16_res = ggml_cuda_dense_f16_res();
    // the q8_1 image of Q8_0 products, or none for a BF16 down (ggml_cuda_hc_bf16_down)
    if (!on || (img->p && img->kind != GGML_CUDA_IMG_Q8_1_D4)) {
        return false;
    }
    const ggml_tensor * down = nullptr;
    for (int k = first; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n == mul || k == k_inject || ggml_cuda_is_view_or_noop(n) || n->op != GGML_OP_MUL_MAT || !n->src[1] || n->src[1]->view_src != mul) {
            continue;
        }
        if (down) {
            return false;   // two products read the image
        }
        down = n;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!down || !ggml_cuda_dense_f16_image_applies(cc, down->src[0], down->src[1], down) ||
            down->src[1]->view_offs != 0 || ggml_nelements(down->src[1]) != ggml_nelements(mul) ||
            (!img->p && down->src[0]->type != GGML_TYPE_BF16)) {
        return false;
    }
    const ggml_tensor * scratch_t = down->src[GGML_SCHED_SCRATCH_SRC];
    const size_t scales = GGML_PAD((size_t) mul->ne[1]*mul->ne[2]*sizeof(float), 64);
    // the weight decoded to FP16: all of a Q8_0 one, at least 256 rows of a BF16 one (ggml_cuda_dense_f16 goes by slices)
    const size_t w16 = down->src[0]->type == GGML_TYPE_BF16 ? ggml_cuda_dense_f16_min_bytes(down->src[0]) : ggml_nbytes(down->src[0])/34*64;
    if (!scratch_t || !scratch_t->data || (uintptr_t) scratch_t->data % 16 != 0 || ggml_nbytes(scratch_t) < w16 ||
            (uintptr_t) mul->data % 64 != 0 || scales + ggml_nelements(mul)*sizeof(half) > ggml_cuda_nbytes_own(mul)) {
        return false;
    }
    img->p      = (char *) mul->data + scales;
    img->kind   = GGML_CUDA_IMG_F16;
    img->planes = false;
    cuda_ctx->x16_mm = down;
    cuda_ctx->x16_p  = img->p;
    return true;
}

// The down of unwritten normalized streams (ggml_cuda_hc_down16 said yes) without their FP16 image either
// (GGML_CUDA_HC_DOWN_RES=0: the image): the product reads the streams the norm read (res: F32, or FP16 when res16; ns
// streams contiguous in a token, tokens tok_bytes apart), times the norm's scale as it stages them, the norm's weights w
// folded into its FP16 weight. The producer then writes 2 bytes a value less (312 MB at 19k tokens of Qwen4-35B-A3B,
// 0.5 ms of its 1.8) and the down reads as many bytes as before. Not where that product spills
// (ggml_cuda_dense_f16_res_ok: ROCm 7.2.4's compiler), unless GGML_CUDA_HC_DOWN_RES=1
bool ggml_cuda_dense_f16_res_ok();
static bool ggml_cuda_hc_down_res(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_img * img, const ggml_tensor * mul, const void * res,
        const bool res16, const bool contiguous, const size_t tok_bytes, const ggml_tensor * w) {
    static const bool on = getenv("GGML_CUDA_HC_DOWN_RES") ? atoi(getenv("GGML_CUDA_HC_DOWN_RES")) != 0 : ggml_cuda_dense_f16_res_ok();
    if (!on || !contiguous || !res || (uintptr_t) res % 16 != 0 || tok_bytes % 16 != 0 || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
            ggml_nelements(w) != mul->ne[0]*mul->ne[1] || (uintptr_t) w->data % 8 != 0 || mul->ne[0] % 64 != 0) {
        return false;
    }
    *img = ggml_cuda_img();
    cuda_ctx->x16_p            = nullptr;
    cuda_ctx->x16_res.x         = res;
    cuda_ctx->x16_res.x16       = res16;
    cuda_ctx->x16_res.tok_bytes = tok_bytes;
    cuda_ctx->x16_res.scales    = (const float *) mul->data;
    cuda_ctx->x16_res.wn        = (const float *) w->data;
    cuda_ctx->x16_res.ns        = (int) mul->ne[1];
    return true;
}

void ggml_cuda_elided_rescue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// rms_norm * w + rope (nodes i .. i + 2), the rotation of the rope's rows that follows (MUL_MAT by a 256-wide Hadamard
// matrix, its reshapes in between) and the SET_ROWS of these rows into a Q8_0 tensor: the nodes one kernel computes, by
// the graph alone (no address: the run-time site adds its overlap checks, the plan decides what is never written)
struct ggml_cuda_norm_rope_nodes {
    int           nodes[12];
    ggml_op       ops[12];
    int           n    = 3;         // with the rope's views and the rotation (fwht), when there is one
    ggml_tensor * fwht = nullptr;
    int           nq   = 0;         // with the views and the SET_ROWS (sr, node kq) next, when there is one
    int           kq   = -1;
    ggml_tensor * sr   = nullptr;
};
static void ggml_cuda_norm_rope_match(const ggml_cgraph * cgraph, const int i, ggml_cuda_norm_rope_nodes & m) {
    static const bool no_rope_fwht = getenv("GGML_CUDA_DISABLE_ROPE_FWHT") != nullptr;
    static const bool no_rope_q8   = getenv("GGML_CUDA_DISABLE_ROPE_SET_ROWS_Q8") != nullptr;
    ggml_tensor * rope = cgraph->nodes[i + 2];
    m.nodes[0] = i; m.nodes[1] = i + 1; m.nodes[2] = i + 2;
    m.ops[0] = GGML_OP_RMS_NORM; m.ops[1] = GGML_OP_MUL; m.ops[2] = GGML_OP_ROPE;
    int k = i + 3;
    while (k < cgraph->n_nodes && m.n < 7 && ggml_cuda_is_view_or_noop(cgraph->nodes[k]) &&
           cgraph->nodes[k]->view_src == rope && cgraph->nodes[k]->view_offs == 0) {
        m.nodes[m.n] = k;
        m.ops[m.n++] = cgraph->nodes[k]->op;
        k++;
    }
    ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (!no_rope_fwht && mm && ggml_cuda_op_mul_mat_use_fwht(mm) && mm->ne[0] == 256 && rope->ne[0] == 256 &&
            (mm->src[1] == rope || (mm->src[1]->view_src == rope && mm->src[1]->view_offs == 0)) &&
            rope->type == GGML_TYPE_F32 && ggml_is_contiguous(rope) && ggml_is_contiguous(mm) &&
            ggml_nelements(mm) == ggml_nelements(rope)) {
        m.fwht = mm;
        m.nodes[m.n] = k;
        m.ops[m.n++] = GGML_OP_MUL_MAT;
        k++;
    }
    // then the SET_ROWS of these rows (the rope's or their rotation's) into a Q8_0 tensor, views in between (a view of
    // the destination is an input): quantized by the same kernel (qwen4exp's K into its cache, the indexer's pooled key)
    const ggml_tensor * out = m.fwht ? m.fwht : rope;
    int nq = m.n;
    int kq = k;
    while (kq < cgraph->n_nodes && nq < 11 && ggml_cuda_is_view_or_noop(cgraph->nodes[kq])) {
        if (cgraph->nodes[kq]->view_src == out && cgraph->nodes[kq]->view_offs == 0) {
            m.nodes[nq] = kq;
            m.ops[nq++] = cgraph->nodes[kq]->op;
        }
        kq++;
    }
    ggml_tensor * sr = kq < cgraph->n_nodes ? cgraph->nodes[kq] : nullptr;
    const ggml_tensor * rows = sr && sr->op == GGML_OP_SET_ROWS ? sr->src[0] : nullptr;
    const ggml_tensor * ids  = rows ? sr->src[1] : nullptr;
    if (!no_rope_q8 && rows && (rows == out || (rows->view_src == out && rows->view_offs == 0)) &&
            sr->type == GGML_TYPE_Q8_0 && rows->type == GGML_TYPE_F32 && ggml_is_contiguous(rows) &&
            ggml_is_contiguous(rope) && rope->ne[3] == 1 && rope->ne[0] % QK8_0 == 0 && rope->ne[0] <= 256 &&
            rows->ne[0] == rope->ne[0]*rope->ne[1] && ggml_nrows(rows) == rope->ne[2] &&
            ids->type == GGML_TYPE_I64 && ggml_is_contiguous(ids) && ggml_nelements(ids) == rope->ne[2] &&
            sr->ne[0] == rows->ne[0] && sr->nb[1] % sizeof(block_q8_0) == 0) {
        m.nodes[nq] = kq;
        m.ops[nq++] = GGML_OP_SET_ROWS;
        m.nq = nq;
        m.kq = kq;
        m.sr = sr;
    }
}

// the gated norm rms_norm(x) * w * sigmoid(gate), w one vector, that one kernel computes from the RMS_NORM at i (the GDN's
// output norm of qwen4exp): idx, its three other computing nodes (the MUL by w, the sigmoid, the MUL by it), views in
// between (the gate's reshape). The placement is not looked at (the caller's aliasing test)
static bool ggml_cuda_norm_gate_match(const ggml_cgraph * cgraph, const int i, int idx[3]) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_RMS_NORM || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    int k = i;
    for (int j = 0; j < 3; j++) {
        k++;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        idx[j] = k < cgraph->n_nodes ? k : cgraph->n_nodes - 1;
    }
    const ggml_tensor * mul_w = cgraph->nodes[idx[0]];
    const ggml_tensor * sig   = cgraph->nodes[idx[1]];
    const ggml_tensor * out   = cgraph->nodes[idx[2]];
    const ggml_tensor * x     = node->src[0];
    const ggml_tensor * w     = mul_w->op == GGML_OP_MUL ? (mul_w->src[0] == node ? mul_w->src[1] : mul_w->src[0]) : nullptr;
    const ggml_tensor * gate  = sig->src[0];
    if (!(w && (mul_w->src[0] == node || mul_w->src[1] == node) &&
            sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
            out->op == GGML_OP_MUL && ((out->src[0] == mul_w && out->src[1] == sig) || (out->src[0] == sig && out->src[1] == mul_w)) &&
            x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && ggml_is_contiguous(out) && out->type == GGML_TYPE_F32 &&
            w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_nelements(w) == x->ne[0] &&
            gate->type == GGML_TYPE_F32 && gate->nb[0] == sizeof(float) && ggml_are_same_shape(gate, x) && ggml_are_same_shape(out, x))) {
        return false;
    }
    const int nodes[4] = { i, idx[0], idx[1], idx[2] };
    const enum ggml_op ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const int out_idx = idx[2];
    return ggml_can_fuse_subgraph_ext(cgraph, nodes, 4, ops, &out_idx, 1);
}

// the out of a gated norm (rms_norm(x) * w * sigmoid(gate)) may take the memory of x or of gate exactly, not of w
static bool ggml_cuda_norm_gate_alias_ok(const ggml_tensor * out, const ggml_tensor * x, const ggml_tensor * gate, const ggml_tensor * w) {
    const char * lo = (const char *) out->data, * hi = lo + ggml_nbytes(out);
    const ggml_tensor * ins[3] = { x, gate, w };
    for (int j = 0; j < 3; j++) {
        const char * il = (const char *) ins[j]->data, * ih = il + ggml_nbytes(ins[j]);
        const bool exact = j < 2 && il == lo && ih == hi && ggml_is_contiguous(ins[j]);
        if (!exact && il < hi && lo < ih) {
            return false;
        }
    }
    return true;
}

// GGML_CUDA_GDN_BLOCK: the gated norm of a delta rule's output, the next node after it (last: the last node its kernel covers), written by its kernel
static void ggml_cuda_gdn_norm_plan(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int i, const int last) {
    const ggml_tensor * gdn = cgraph->nodes[i], * v = gdn->src[2];
    auto & heads = ggml_cuda_gdn_heads(ctx);
    const auto it = gdn->src[0]->view_src ? heads.find(gdn->src[0]->view_src) : heads.end();
    if (it == heads.end() || it->second.n_slots != 0 || !(ggml_cuda_gdn_block_on() & 4) || !ggml_cuda_gdn_block_usable(v->ne[1], v->ne[2], v->ne[3])) {
        return;
    }
    int k = last + 1, idx[3];
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    if (k >= cgraph->n_nodes || !ggml_cuda_norm_gate_match(cgraph, k, idx)) {
        return;
    }
    const ggml_tensor * rms = cgraph->nodes[k], * x = rms->src[0], * mul_w = cgraph->nodes[idx[0]], * gate = cgraph->nodes[idx[1]]->src[0], * out = cgraph->nodes[idx[2]];
    const ggml_tensor * w = mul_w->src[0] == rms ? mul_w->src[1] : mul_w->src[0];
    if (ggml_cuda_view_root(x) != gdn || x->data != gdn->data || !ggml_is_contiguous(x) || x->ne[0] != 128 || x->ne[1] != v->ne[1] || x->ne[2] != v->ne[2] || x->ne[3] != 1 ||
            !ggml_cuda_norm_gate_alias_ok(out, x, gate, w)) {
        return;
    }
    // the last block of a head writes while other heads still read: nothing of the delta rule's inputs under it
    const char * lo = (const char *) out->data, * hi = lo + ggml_nbytes(out);
    for (const ggml_tensor * t : it->second.alive) {
        const char * tl = (const char *) t->data;
        if (tl < hi && lo < tl + ggml_nbytes(t)) {
            static bool said = false;
            if (!said) {
                said = true;
                GGML_LOG_INFO("%s: %s over %s\n", __func__, out->name, t->name);
            }
            return;
        }
    }
    int j = idx[2] + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_dense_tiles_ready(*ctx, cgraph->nodes[j])) {
        return;     // its product takes the norm's quantized output
    }
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    ggml_cuda_gdn_norm_gate & g = it->second.ng;
    g.w = (const float *) w->data; g.gate = (const float *) gate->data; g.out = (float *) out->data;
    g.sg1 = (int64_t) (gate->nb[1]/sizeof(float)); g.sg2 = (int64_t) (gate->nb[2]/sizeof(float)); g.eps = eps;
    g.o16 = ggml_cuda_dense_x16_plan(*ctx, cgraph, idx[2], out);
    size_t bytes = 0;
    g.pf  = ggml_cuda_dense_tiles_codes(*ctx, cgraph->nodes[j]->src[0], bytes);
    g.pfb = std::min(bytes, (size_t) 3 << 20);
    ctx->absorbed.insert(rms);
    for (const int q : idx) {
        ctx->absorbed.insert(cgraph->nodes[q]);
    }
}

// GGML_CUDA_NORM_GATE_SKIP_DST (NVIDIA, on by default; 0: off): a prompt batch's gated norm leaves its FP32 output unwritten
// when the product that reads its image is its only reader (ggml_cuda_only_image_reader); never under
// GGML_CUDA_F16_IMAGE_CHECK, which compares the image with it
static bool ggml_cuda_norm_gate_skip_dst() {
#ifdef GGML_USE_HIP
    static const bool on = getenv("GGML_CUDA_NORM_GATE_SKIP_DST") && atoi(getenv("GGML_CUDA_NORM_GATE_SKIP_DST")) != 0 &&
                           !getenv("GGML_CUDA_F16_IMAGE_CHECK");
#else
    static const bool on = (!getenv("GGML_CUDA_NORM_GATE_SKIP_DST") || atoi(getenv("GGML_CUDA_NORM_GATE_SKIP_DST")) != 0) &&
                           !getenv("GGML_CUDA_F16_IMAGE_CHECK");
#endif
    return on;
}

// GGML_CUDA_GDN_O16 (default 1 since 23 Dec., with GGML_CUDA_GDN_F16; 0: FP32 out): a prompt batch's GDN (node i) writes its output in FP16 when its one reader is
// a gated norm whose out is read only by an FP16 product right after it: the norm then reads FP16 and writes FP16, and the
// product reads it (compact FP16, row r at r * 128 halves, in the GDN's and the norm's own memory: none added).
// The GDN does it only when it takes the chunks of 64 on the conv's FP16 (ggml_cuda_gdn_f16)
static bool ggml_cuda_gdn_out16_plan(const ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = !getenv("GGML_CUDA_GDN_O16") || atoi(getenv("GGML_CUDA_GDN_O16")) != 0;
    const ggml_tensor * gdn = cgraph->nodes[i];
    // NVIDIA: the output of TC2 alone, read by the gated norm that writes only its product's image (norm.cu, 4 rows a warp)
#ifndef GGML_USE_HIP
    const bool nv = ggml_cuda_norm_gate_skip_dst() && ggml_cuda_gdn_tc2((int) gdn->src[2]->ne[1]);
#else
    const bool nv = false;
#endif
    if (!on || !(ggml_cuda_gdn_f16() || nv) || ggml_cuda_fusion_disabled() || !ggml_cuda_gdn_wmma_usable(gdn)) {
        return false;
    }
    const ggml_tensor * v = gdn->src[2];
    if (v->ne[0] != 128 || v->ne[3] != 1) {
        return false;
    }
    const size_t att = (size_t) ggml_nelements(v) * sizeof(float);
    int jn = -1;
    for (int j = i + 1; j < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * t = n->src[s];
            if (t == nullptr || ggml_cuda_view_root(t) != gdn || (t->view_src == gdn && t->view_offs >= att)) {
                continue;   // not the GDN's, or its states
            }
            if (jn < 0 && n->op == GGML_OP_RMS_NORM && s == 0 && t->view_src == gdn && t->view_offs == 0 && t->type == GGML_TYPE_F32 &&
                    t->ne[0] == 128 && ggml_is_contiguous(t) && (size_t) ggml_nelements(t) * sizeof(float) == att) {
                jn = j;
                continue;
            }
            return false;
        }
    }
    int idx[3];
    if (jn < 0 || !ggml_cuda_norm_gate_match(cgraph, jn, idx)) {
        return false;
    }
    const ggml_tensor * rms = cgraph->nodes[jn], * mul_w = cgraph->nodes[idx[0]], * sig = cgraph->nodes[idx[1]];
    const ggml_tensor * out = cgraph->nodes[idx[2]];
    const ggml_tensor * w = mul_w->src[0] == rms ? mul_w->src[1] : mul_w->src[0];
    if (((rms->flags | mul_w->flags | sig->flags | out->flags) & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_cuda_norm_gate_alias_ok(out, rms->src[0], sig->src[0], w) || (uintptr_t) out->data % 16 != 0 ||
            !ggml_is_contiguous(rms->src[0])) {
        return false;
    }
    if (nv) {   // out is not written (the norm asserts it); x in place of the GDN's FP32 rows
        const ggml_tensor * mmn = nullptr;
        for (int j = idx[2] + 1; j < cgraph->n_nodes && !mmn; j++) {
            if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                mmn = cgraph->nodes[j];
            }
        }
        // the same tests as the norm's own launch: an image for that product, the kernel that reads FP16
        const ggml_tensor * img_mm = nullptr;
        return mmn && mmn->op == GGML_OP_MUL_MAT && ggml_cuda_view_root(mmn->src[1]) == out && ggml_cuda_only_image_reader(cgraph, idx[2], out, mmn) &&
            ggml_nrows(out) > MMVQ_MAX_BATCH_SIZE && ggml_cuda_norm_gate_w4_applies(rms->src[0], w, sig->src[0], out) &&
            ggml_cuda_f16_image_target(*ctx, cgraph, jn, out, &img_mm, true).p != nullptr && img_mm == mmn;
    }
    {   // FP16 out compact: row r over FP32 rows r / 2 of gate, read by other waves: out apart from gate
        const ggml_tensor * gate = sig->src[0];
        const char * lo = (const char *) out->data, * hi = lo + ggml_nbytes(out);
        const char * gl = (const char *) gate->data, * gh = gl + ggml_nbytes(gate);
        if (gl < hi && lo < gh) {
            return false;
        }
    }
    const ggml_tensor * mm = nullptr;
    for (int j = idx[2] + 1; j < cgraph->n_nodes && !mm; j++) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            mm = cgraph->nodes[j];
        }
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (!mm || mm->op != GGML_OP_MUL_MAT || ggml_cuda_view_root(mm->src[1]) != out || mm->src[1]->view_offs != 0 ||
            ggml_nelements(mm->src[1]) != ggml_nelements(out) || mm->src[0]->type != GGML_TYPE_Q8_0 ||
            !ggml_cuda_only_image_reader(cgraph, idx[2], out, mm) || !ggml_cuda_dense_f16_image_applies(cc, mm->src[0], mm->src[1], mm)) {
        return false;
    }
    const ggml_tensor * scratch_t = mm->src[GGML_SCHED_SCRATCH_SRC];
    return scratch_t && scratch_t->data && (uintptr_t) scratch_t->data % 16 == 0 &&
           ggml_nbytes(scratch_t) >= ggml_cuda_dense_f16_min_bytes(mm->src[0]);
}

#ifndef GGML_USE_HIP
static ggml_tensor * ggml_cuda_gdn_qk_fuse_gdn(const ggml_cgraph * cgraph, int sc_idx, const ggml_cuda_conv_cached_match & m,
        const ggml_tensor * rms, const ggml_tensor * sc);
// GGML_CUDA_GDN_QK_FUSE: 1 (default) the prep computes q and k, the norm not allocated; 2 (diagnostic) the prep computes
// them, the norm still written by the conv; 0 off. RTX 3090, UD-Q3_K_XL, TTFT 19k: -27, -14, -17 ms in three A B B A; KL
// against cuBLAS F32 equal (0.005337 -> 0.005340)
static int ggml_cuda_gdn_qk_fuse_mode() {
    static const int v = getenv("GGML_CUDA_GDN_QK_FUSE") ? atoi(getenv("GGML_CUDA_GDN_QK_FUSE")) : 1;
    return v == 1 || v == 2 ? v : 0;
}
// GGML_CUDA_GDN_V_FUSE (on by default, 0: off; with GGML_CUDA_GDN_QK_FUSE=1): the scan of the chunked delta rule computes v from
// the conv's input too (the same conv of 4 taps and SiLU, the same bits), the conv writes no channel
static bool ggml_cuda_gdn_v_fuse_on() {
    static const bool on = !getenv("GGML_CUDA_GDN_V_FUSE") || atoi(getenv("GGML_CUDA_GDN_V_FUSE")) != 0;
    return on && ggml_cuda_gdn_qk_fuse_mode() == 1;
}
// whether the delta rule gdn is the only reader of the conv output's channels (its v; q and k go through the elided norm)
static bool ggml_cuda_gdn_v_only_reader(const ggml_cgraph * cgraph, const ggml_tensor * conv_out, const ggml_tensor * rms,
        const ggml_tensor * gdn) {
    if (gdn == nullptr || gdn->src[2] == nullptr || gdn->src[2]->view_src != conv_out || (conv_out->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            gdn->src[2]->nb[0] != sizeof(float) || gdn->src[2]->view_offs % 16 != 0) {
        return false;
    }
    for (int j = 0; j < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n == gdn || n == rms || n == conv_out || ggml_cuda_is_view_or_noop(n)) {
            if (n != gdn && n != rms && n != conv_out && (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const ggml_tensor * r = n;
                while (r->view_src) {
                    r = r->view_src;
                }
                if (r == conv_out) {
                    return false;
                }
            }
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * r = n->src[k];
            while (r && r->view_src) {
                r = r->view_src;
            }
            if (r == conv_out) {
                return false;
            }
        }
    }
    return true;
}
#endif
// every reader of node i (rows of a norm) is a product by a Q4_G weight in tiles that comes before the next norm: they all take its
// INT8 rows (ggml_cuda_q4g_tiles_residual), and the FP32 rows need not be written (3090, Glimmer: 416 KiB a product left dirty in
// the L2 right before it). GGML_CUDA_Q4G_ROWS_ONLY=0: written
static bool ggml_cuda_q4g_rows_only(const ggml_cgraph * cgraph, const int i) {
    static const bool on = (!getenv("GGML_CUDA_Q4G_ROWS_ONLY") || atoi(getenv("GGML_CUDA_Q4G_ROWS_ONLY")) != 0) && !ggml_cuda_q4g_tiles_check();
    const ggml_tensor * h = cgraph->nodes[i];
    if (!on || (h->flags & GGML_TENSOR_FLAG_OUTPUT) || h->view_src != nullptr) {
        return false;
    }
    int  readers = 0;
    bool other   = false;   // a product of other rows on tiles: it may leave its own INT8 rows in the buffer (GGML_CUDA_Q4G_ACT_KEEP)
    for (int j = i + 1; j < cgraph->n_nodes && cgraph->nodes[j]->op != GGML_OP_RMS_NORM && (h->op != GGML_OP_GLU || cgraph->nodes[j]->op != GGML_OP_GLU); j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (n->src[s] == h) {
                if (other || n->op != GGML_OP_MUL_MAT || s != 1 || !ggml_cuda_q4g_tiles_is(n->src[0])) {
                    return false;
                }
                readers++;
            }
        }
        if (n->view_src == h) {
            return false;
        }
        other = other || (n->op == GGML_OP_MUL_MAT && n->src[1] != h && ggml_cuda_q4g_tiles_is(n->src[0]));
    }
    return readers > 0 && readers == ggml_node_get_use_count(cgraph, i);
}

#if !defined(GGML_USE_HIP)
// the output of a prompt's attention (node i) is read by one product alone, on tiles in the prompt's form: it can be bf16 rows. GGML_CUDA_ATTN_ROWS16=0: fp32
static bool ggml_cuda_q4g_att_rows16(const ggml_cgraph * cgraph, const int i) {
    static const bool on = !getenv("GGML_CUDA_ATTN_ROWS16") || atoi(getenv("GGML_CUDA_ATTN_ROWS16")) != 0;
    const ggml_tensor * h = cgraph->nodes[i];
    if (!on || ggml_node_get_use_count(cgraph, i) != 1 || h->ne[0] != 4096 || h->ne[1] <= ggml_cuda_q4g_tiles_tmax() || h->ne[2] != 1 || h->ne[3] != 1 || !ggml_is_contiguous(h)) {
        return false;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    const ggml_tensor * n = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
    return n && n->op == GGML_OP_MUL_MAT && n->src[1] == h && ggml_cuda_q4g_tiles_chunk(n->src[0], h->ne[1]);
}
// Q, K, V and the gate of an attention in one launch (GGML_OP_WIN_ATTN, modes 0 and 1) that comes next and alone reads them: their products in tiles write its
// bf16 raw rows, not the four tensors (a conversion or a read twice as wide less, and half the bytes left in the L2). GGML_CUDA_ATTN_RAW=0: the tensors
static bool ggml_cuda_attn_raw_products(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int * idx, const int n, const ggml_tensor * src1) {
    int j = idx[n - 1] + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    const ggml_tensor * op = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
    if (n != 4 || !op || op->op != GGML_OP_WIN_ATTN || ggml_get_op_params_i32(op, 0) > 1) {
        return false;
    }
    const bool window = ggml_get_op_params_i32(op, 0) == 0;
    const int64_t T = src1->ne[1], nq = ggml_nelements(op->src[0])/T, nk = ggml_nelements(op->src[1])/T;
    const int at_src[4] = { 0, (int) nq, (int) (nq + nk), (int) (nq + 2*nk) };
    const ggml_tensor * w[4];
    int at[4]; bool perm[4]; int seen = 0;
    for (int m = 0; m < 4; m++) {
        const ggml_tensor * d = cgraph->nodes[idx[m]];
        int s = 0;
        while (s < 4 && op->src[s] != d && op->src[s]->view_src != d) {
            s++;
        }
        if (s == 4 || (seen >> s & 1) || ggml_nelements(op->src[s]) != ggml_nelements(d) || op->src[s]->data != d->data || (d->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_node_get_use_count(cgraph, idx[m]) != 1) {
            return false;
        }
        for (int k = idx[m] + 1; k < j; k++) {   // the view between them: read by the op alone
            const ggml_tensor * v = cgraph->nodes[k];
            if (v->view_src == d && (v != op->src[s] || (v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, k) != 1)) {
                return false;
            }
        }
        seen |= 1 << s;
        w[m] = d->src[0]; at[m] = at_src[s]; perm[m] = window && s < 2;
        if (!((int) ggml_cuda_q4g_tiles_get(ctx, w[m]))) {
            return false;
        }
    }
    if (T > ggml_cuda_q4g_tiles_tmax()) {   // a prompt's batch: in the tensors' own rows
        static const bool on = !getenv("GGML_CUDA_Q4G_HALF4") || atoi(getenv("GGML_CUDA_Q4G_HALF4")) != 0;   // 0: fp32 rows
        ctx.q4g_half4_next = on && (window ? T > 32 : ggml_cuda_glob_attn_chain(ctx.device, T)) ? op : nullptr;
        return false;   // the caller launches the four products
    }
    void * raw = window ? ggml_cuda_win_attn_raw(ctx.device, op) : ggml_cuda_glob_attn_raw(ctx.device, op);
    if (raw == nullptr) {
        return false;
    }
    GGML_ASSERT(ggml_cuda_q4g_tiles_mul_raw(ctx, w, 4, src1, raw, at, perm, 2*(nq + nk)) && "the products of an attention's raw rows");
    return true;
}
#endif

// qwen4exp's build_ple for a few tokens (its separate nodes, from the key's norm at node i to the sum over the streams) in two launches:
// the last node covered, or -1. The gather of the convolution's state, in the range, is computed between the two. GGML_CUDA_PLE_DEC=0: off
static int ggml_cuda_ple_match(const ggml_cgraph * cgraph, const int i, ggml_cuda_ple_args & a, ggml_tensor ** gather) {
    static const bool on = !getenv("GGML_CUDA_PLE_DEC") || atoi(getenv("GGML_CUDA_PLE_DEC")) != 0;
    const ggml_tensor * first = cgraph->nodes[i];
    if (!on || first->op != GGML_OP_RMS_NORM || first->ne[2] > ggml_cuda_step_rows(2) || first->ne[1] < 2 || first->ne[3] != 1) {
        return -1;
    }
    const int64_t E = first->ne[0], hc = first->ne[1], T = first->ne[2];
    const ggml_tensor * f = nullptr, * gated = nullptr;
    int end = -1;
    for (int k = i + 1; k < cgraph->n_nodes && k <= i + 80 && end < 0; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->op == GGML_OP_MUL && strncmp(n->name, "ple_gated_value-", 16) == 0) {   // not its reshapes, which carry its name
            gated = n;
        } else if (gated && n->op == GGML_OP_ADD && n->src[1]->op == GGML_OP_ADD && n->src[1]->src[0] == gated) {
            f = n;
            end = k;
        }
    }
    if (!f) {
        return -1;
    }
    std::unordered_set<const ggml_tensor *> own;
    const auto real = [](const ggml_tensor * t) {   // through the views of whole tensors
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE)) {
            t = t->src[0];
        }
        return t;
    };
    const auto take = [&](const ggml_tensor * t, ggml_op op) {
        t = real(t);
        if (!t || t->op != op) {
            return (const ggml_tensor *) nullptr;
        }
        own.insert(t);
        return t;
    };
    const auto un = [&](const ggml_tensor * t, ggml_unary_op op) {
        t = real(t);
        if (!t || t->op != GGML_OP_UNARY || ggml_get_unary_op(t) != op) {
            return (const ggml_tensor *) nullptr;
        }
        own.insert(t);
        return t;
    };
#define PLE_T(v, e) const ggml_tensor * v = (e); if (!v) return -1
    own.insert(f); own.insert(gated); own.insert(f->src[1]);
    if (gated->op != GGML_OP_MUL) return -1;
    PLE_T(rep,  take(gated->src[0], GGML_OP_REPEAT));
    PLE_T(gate, un(gated->src[1], GGML_UNARY_OP_SIGMOID));
    PLE_T(sm,   take(gate->src[0], GGML_OP_MUL));
    PLE_T(sgn,  un(sm->src[0], GGML_UNARY_OP_SGN));
    PLE_T(sq,   take(sm->src[1], GGML_OP_SQRT));
    PLE_T(cl,   take(sq->src[0], GGML_OP_CLAMP));
    PLE_T(ab,   un(cl->src[0], GGML_UNARY_OP_ABS));
    PLE_T(sc,   take(ab->src[0], GGML_OP_SCALE));
    PLE_T(sum,  take(sc->src[0], GGML_OP_SUM_ROWS));
    PLE_T(kq,   take(sum->src[0], GGML_OP_MUL));
    PLE_T(kn,   take(kq->src[0], GGML_OP_MUL));
    PLE_T(qn,   take(kq->src[1], GGML_OP_MUL));
    PLE_T(kr,   take(kn->src[0], GGML_OP_RMS_NORM));
    PLE_T(qr,   take(qn->src[0], GGML_OP_RMS_NORM));
    PLE_T(silu, un(f->src[1]->src[1], GGML_UNARY_OP_SILU));
    PLE_T(conv, take(silu->src[0], GGML_OP_SSM_CONV_DIL));
    PLE_T(pad,  take(conv->src[0], GGML_OP_CONCAT));
    PLE_T(cn,   take(pad->src[1], GGML_OP_MUL));
    PLE_T(cr,   take(cn->src[0], GGML_OP_RMS_NORM));
#undef PLE_T
    const ggml_tensor * w = conv->src[1], * state = pad->src[0], * hidden = f->src[0], * value = rep->src[0], * key = kr->src[0];
    if (w->op == GGML_OP_CPY && (w->src[0]->type == GGML_TYPE_BF16 || w->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(w->src[0]) && ggml_are_same_shape(w, w->src[0])) {   // the kernel's cast
        own.insert(w);
        w = w->src[0];
    }
    const int64_t hist = state->ne[0];
    const auto f32 = [](const ggml_tensor * t, int64_t n) { return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n; };
    if (sgn->src[0] != sc || real(cr->src[0]) != gated || kr != first) return -1;
    if (real(qr->src[0]) != real(hidden)) return -1;
    if (hist != 9 || w->ne[0] != 4 || ggml_get_op_params_i32(conv, 0) != 3) return -1;
    if (E % 256 != 0 || !f32(key, E*hc*T) || !f32(value, E*T) || !f32(hidden, E*hc*T) || !f32(f, E*hc*T) ||
            !f32(state, hist*E*hc)) return -1;
    if (!f32(kn->src[1], E*hc) || !f32(qn->src[1], E*hc) || !f32(cn->src[1], E*hc) || !ggml_is_contiguous(w) ||
            ggml_nelements(w) != 4*E*hc || (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F16)) return -1;
    if (ggml_get_op_params_f32(sc, 1) != 0.0f ||
            pad->ne[0] != hist + T || ggml_get_op_params_i32(pad, 0) != 0 || !std::isinf(ggml_get_op_params_f32(cl, 1)) ||
            memcmp(kr->op_params, qr->op_params, sizeof(float)) != 0 || memcmp(kr->op_params, cr->op_params, sizeof(float)) != 0) {
        return -1;
    }
    a = {};
    *gather = nullptr;
    for (int k = i; k <= end; k++) {
        ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(n) || own.count(n)) {
            continue;
        }
        if (n->op == GGML_OP_CPY && n->src[0]->view_src == pad && n->src[0]->nb[1] == pad->nb[1] && n->src[0]->ne[0] == hist && f32(n, hist*E*hc) && a.n_slots < 16 &&
                n->src[0]->view_offs % sizeof(float) == 0 && n->src[0]->view_offs/sizeof(float) <= (size_t) T) {
            a.slot[a.n_slots] = (float *) n->data;
            a.slot_col[a.n_slots++] = (int) (n->src[0]->view_offs/sizeof(float));
            continue;
        }
        if (n->op == GGML_OP_GET_ROWS && !*gather && n == real(state)) {
            *gather = n;
            continue;
        }
        return -1;
    }
    // nothing after the range reads what is no longer written
    for (int k = end + 1; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * r = n->src[s];
            while (r && r != f && !own.count(r) && r->view_src) r = r->view_src;
            if (r && r != f && own.count(r)) {
                return -1;
            }
        }
    }
    const auto overlap = [](const void * p, size_t n, const void * q, size_t m) { return (const char *) p < (const char *) q + m && (const char *) q < (const char *) p + n; };
    const size_t fb = ggml_nbytes(f), sb = hist*E*hc*sizeof(float);
    bool ok = (f->data == hidden->data || !overlap(f->data, fb, hidden->data, fb)) && !overlap(f->data, fb, value->data, ggml_nbytes(value)) &&
        !overlap(f->data, fb, state->data, sb) && (!*gather || !(overlap(state->data, sb, value->data, ggml_nbytes(value)) || overlap(state->data, sb, hidden->data, fb)));
    for (int s = 0; s < a.n_slots; s++) {
        ok = ok && !overlap(a.slot[s], sb, state->data, sb);
    }
    if (!ok) {
        return -1;
    }
    a.key = (const float *) key->data; a.value = (const float *) value->data; a.hidden = (const float *) hidden->data; a.state = (const float *) state->data;
    a.w_key = (const float *) kn->src[1]->data; a.w_query = (const float *) qn->src[1]->data; a.w_conv = (const float *) cn->src[1]->data;
    a.conv_w = w->data; a.conv_type = w->type;
    a.out = (float *) f->data;
    a.eps = ggml_get_op_params_f32(kr, 0); a.score_scale = ggml_get_op_params_f32(sc, 0); a.clamp_min = ggml_get_op_params_f32(cl, 0);
    a.E = (int) E; a.hc = (int) hc; a.T = (int) T; a.kern = 4; a.dil = 3;
    return end;
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    GGML_ASSERT(!cuda_ctx->q4g_half || (node->op == GGML_OP_RMS_NORM && node->src[0] == cuda_ctx->q4g_half));
    cuda_ctx->q4g_half_next = nullptr;
    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_Q4_G && i + 3 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + 1]->src[0] == node && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, i) == 1 &&
            ggml_cuda_can_fuse(cgraph, i + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_q4g_half_plan(*cuda_ctx, node);
    }

    if (node->op == GGML_OP_RMS_NORM) {
        ggml_cuda_ple_args pa;
        ggml_tensor * gather = nullptr;
        const int end = ggml_cuda_ple_match(cgraph, i, pa, &gather);
        if (end > 0) {
            ggml_cuda_pool_alloc<float> sc(cuda_ctx->pool(), (size_t) pa.T*pa.hc*2);
            pa.sc = sc.get();
            ggml_cuda_ple_gate(*cuda_ctx, pa);
            if (gather) {
                ggml_cuda_compute_forward(*cuda_ctx, gather);
            }
            ggml_cuda_ple_conv(*cuda_ctx, pa);
            return end - i;
        }
    }

    if (node->op == GGML_OP_WIN_ATTN) {   // the next thing launched: ggml_cuda_op_win_attn
        cuda_ctx->wz_rows_only = ggml_cuda_q4g_rows_only(cgraph, i);
#if !defined(GGML_USE_HIP)
        cuda_ctx->q4g_att_next = cuda_ctx->wz_rows_only && ggml_cuda_q4g_att_rows16(cgraph, i);
#endif
        return 0;
    }

#if !defined(GGML_USE_HIP)
    if (node->op == GGML_OP_MUL_MAT && node->src[2] != nullptr && ggml_cuda_screen_match(*cuda_ctx, cgraph, i)) {
        cuda_ctx->screen_mm = node;   // the drafts' head behind its screen (dflash-screen.cuh), launched by ggml_cuda_mul_mat
        return 0;
    }
    // GGML_CUDA_MOE_GLU_Q8 (NVIDIA, on by default; 0: off): a prompt's MoE SwiGLU read by the down MUL_MAT_ID alone: not
    // computed, the down's quantization (mmq.cu, ggml_cuda_mmq_set_glu) computes it from gate and up (the same bits)
    if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU) {
        static const bool glu_q8 = !getenv("GGML_CUDA_MOE_GLU_Q8") || atoi(getenv("GGML_CUDA_MOE_GLU_Q8")) != 0;
        const ggml_tensor * gate = node->src[0], * up = node->src[1];
        int j = i + 1;
        while (glu_q8 && j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            j++;
        }
        ggml_tensor * down = glu_q8 && j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
        const auto rows_ok = [&](const ggml_tensor * t) {
            return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % 16 == 0 && (uintptr_t) t->data % 16 == 0 &&
                t->nb[2] == t->nb[1]*t->ne[1] && t->ne[3] == 1 && ggml_are_same_shape(t, node);
        };
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        bool ok = down && gate && up && down->op == GGML_OP_MUL_MAT_ID && down->src[1] == node && node->src[2] == nullptr &&
            ggml_get_op_params_i32(node, 1) == 0 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && rows_ok(node) && rows_ok(gate) &&
            rows_ok(up) && node->ne[1] > 1 && node->ne[2] > MMVQ_MAX_BATCH_SIZE && ggml_is_quantized(down->src[0]->type) &&
            ggml_cuda_should_use_mmq(down->src[0]->type, cc, node->ne[2], down->src[0]->ne[2]);
        // nor may the down's output or scratch lie over gate or up, which its quantization still reads (graph_optimize keeps
        // them alive until the down; a placement it could not decide is refused here and the swiglu computed as before)
        if (ok) {
            const char * g_lo = (const char *) gate->data, * u_lo = (const char *) up->data;
            ok = !ggml_cuda_node_writes_into(down, g_lo, g_lo + ggml_nbytes(gate), u_lo, u_lo + ggml_nbytes(up));
        }
        for (int k = j + 1; ok && k < cgraph->n_nodes; k++) {   // the down its only reader
            const ggml_tensor * t = cgraph->nodes[k];
            for (int s = 0; s < GGML_MAX_SRC && ok; s++) {
                ok = !t->src[s] || (t->src[s] != node && t->src[s]->view_src != node);
            }
        }
        if (ok) {
            ggml_cuda_mmq_set_glu(node->data, (const float *) gate->data, (const float *) up->data,
                (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (up->nb[1]/sizeof(float)));
            ggml_cuda_compute_forward(*cuda_ctx, down);
            GGML_ASSERT(ggml_cuda_mmq_glu_consumed() && "the down's quantization did not take the SwiGLU");
            return j - i;
        }
    }
#endif // !defined(GGML_USE_HIP)

    // the gated delta net's gate products of a prompt batch, beta then alpha of the same activation (views in between):
    // one kernel that reads the activation once (gdn-ab.cu), in place of two hipBLASLt products and its BF16 conversion
    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_gdn_ab_applies(ggml_cuda_info().devices[cuda_ctx->device].cc, node)) {
        int j = i + 1;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            j++;
        }
        ggml_tensor * other = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * pa = (const char *) a->data, * pb = (const char *) b->data;
            return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
        };
        if (other && other->op == GGML_OP_MUL_MAT && other->src[1] == node->src[1] &&
                (other->flags & GGML_TENSOR_FLAG_COMPUTE) && (node->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                ggml_cuda_gdn_ab_applies(ggml_cuda_info().devices[cuda_ctx->device].cc, other) &&
                !overlaps(node, node->src[1]) && !overlaps(other, node->src[1]) && !overlaps(node, other)) {
            static bool said = false;
            if (!said) {
                said = true;
                GGML_LOG_INFO("%s: the gated delta net's gate products in one kernel (%s, %s)\n", __func__, node->src[0]->name, other->src[0]->name);
            }
            ggml_cuda_gdn_ab(*cuda_ctx, node, other);
            return j - i;
        }
    }

    // the mean of groups of gathered rows, as qwen4exp's indexer pools a block's raw keys (build_qsa_sel): GET_ROWS,
    // RESHAPE [n, n_group, n_out], CONT of the first VIEW [n, n_out], an ADD per following VIEW, SCALE; one kernel
    // (the same order of additions) instead of six
    {
        int n_group = 0;
        const int count = ggml_cuda_get_rows_mean_match(cgraph, i, &n_group);
        if (count > 0) {
            const ggml_tensor * scale = cgraph->nodes[i + count - 1];
            float sc, bias;
            memcpy(&sc,   (const float *) scale->op_params + 0, sizeof(float));
            memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));
            if (ggml_cuda_get_rows_mean(*cuda_ctx, node, (float *) scale->data, n_group, sc, bias)) {
                return count - 1;
            }
        }
    }

    // rows gathered to f32, then converted to f16 (the K/V cells a small batch attends, qwen4exp's QSA gather): the
    // rows are written to f16 at once (get_rows dequantizes to half as well), the f32 copy is never made
    if (node->op == GGML_OP_GET_ROWS && node->type == GGML_TYPE_F32 && i + 1 < cgraph->n_nodes &&
            ggml_can_fuse(cgraph, i, { GGML_OP_GET_ROWS, GGML_OP_CPY })) {
        ggml_tensor * cpy = cgraph->nodes[i + 1];
        // ggml_cast makes the copy its own src[1]: the generic overlap check would always refuse, so check what the
        // fused kernel reads (rows and indices) against what it writes
        auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * a0 = (const char *) a->data; const char * b0 = (const char *) b->data;
            return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
        };
        if (cpy->src[0] == node && cpy->type == GGML_TYPE_F16 && ggml_are_same_shape(node, cpy) &&
                ggml_is_contiguous(node) && ggml_is_contiguous(cpy) &&
                !overlaps(cpy, node->src[0]) && !overlaps(cpy, node->src[1])) {
            ggml_tensor rows_f16 = *node;
            rows_f16.type  = GGML_TYPE_F16;
            rows_f16.data  = cpy->data;
            rows_f16.nb[0] = ggml_type_size(GGML_TYPE_F16);
            for (int d = 1; d < GGML_MAX_DIMS; d++) {
                rows_f16.nb[d] = rows_f16.nb[d - 1] * rows_f16.ne[d - 1];
            }
            // the multi-task kernel takes a quantized one (mk.cuh)
            const ggml_tensor * src0 = node->src[0], * src1 = node->src[1];
            if (cuda_ctx->mk && (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0) && node->ne[0] % 2 == 0 &&
                    src0->nb[0] == ggml_type_size(src0->type) && src1->ne[3] == 1 &&
                    src1->ne[0] * src1->ne[1] * src1->ne[2] < INT_MAX) {
                get_rows_q_args a;
                a.src0 = src0->data; a.ids = (const int32_t *) src1->data; a.dst = (half *) cpy->data;
                a.ne00 = src0->ne[0]; a.nb01 = src0->nb[1]; a.nb02 = src0->nb[2]; a.nb03 = src0->nb[3];
                a.ne10 = src1->ne[0]; a.ne11 = src1->ne[1]; a.ne12 = src1->ne[2];
                a.s10 = src1->nb[0] / sizeof(int32_t); a.s11 = src1->nb[1] / sizeof(int32_t); a.s12 = src1->nb[2] / sizeof(int32_t);
                a.s1 = rows_f16.nb[1] / sizeof(half); a.s2 = rows_f16.nb[2] / sizeof(half); a.s3 = rows_f16.nb[3] / sizeof(half);
                a.type = src0->type; a.n_rows = (int) (src1->ne[0] * src1->ne[1] * src1->ne[2]);
                if (ggml_cuda_mk_add_gather(cuda_ctx->mk, a)) {
                    return 1;
                }
            }
            ggml_cuda_mk_direct(cuda_ctx->mk, cuda_ctx->stream());
            ggml_cuda_op_get_rows(*cuda_ctx, &rows_f16);
            return 1;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    // a row padded with zeros (FILL 0, CONCAT on dim 0) written into a Q8_0 tensor (qwen4exp's indexer keys): one
    // set_rows that reads the values and quantizes zeros past them. Only views lie between the concat and the set_rows:
    // nothing is allocated over the values before it reads them.
    {
        const int k = ggml_cuda_set_rows_padded_match(cgraph, i);
        if (k > 0) {
            ggml_tensor * sr = cgraph->nodes[k];
            ggml_cuda_op_set_rows_padded(*cuda_ctx, sr, cgraph->nodes[i + 1]->src[0]);
            return k - i;
        }
    }

    if (node->op == GGML_OP_GET_ROWS) {
        const int skip = ggml_cuda_try_fuse_qsa_select_pooled(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    // the attention output rotated back and gated: by the flash attention's combination when it has one
    if (node->op == GGML_OP_FLASH_ATTN_EXT || node->op == GGML_OP_QSA_DECODE) {
        fwht_gate_args ga;
        int64_t n_rows = 0;
        const int last = ggml_cuda_fwht_gate_after_fattn(*cuda_ctx, cgraph, i, &ga, &n_rows);
        if (last > 0) {
            cuda_ctx->fattn_gate      = &ga;
            cuda_ctx->fattn_gate_done = false;
            const bool x16 = node->op == GGML_OP_QSA_DECODE && cgraph->nodes[last]->data == (void *) ga.dst &&
                             ggml_cuda_dense_x16_plan(*cuda_ctx, cgraph, last, cgraph->nodes[last]);
            if (node->op == GGML_OP_QSA_DECODE) {
                ggml_cuda_op_qsa_decode(*cuda_ctx, node);   // its flash attention combines with the gate
            } else {
                ggml_cuda_flash_attn_ext(*cuda_ctx, node);
            }
            cuda_ctx->fattn_gate = nullptr;
            if (x16 && !cuda_ctx->fattn_gate_done) {
                cuda_ctx->x16_mm = nullptr;     // written in FP32 below
            }
            if (!cuda_ctx->fattn_gate_done) {
                ggml_cuda_fwht_gate_launch((const float *) node->data, n_rows, ga, cuda_ctx->stream());
            }
            return last - i;
        }
    }

    if (node->op == GGML_OP_TOP_K) {
        const int skip = ggml_cuda_try_fuse_qsa_select_rows(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        int skip = ggml_cuda_try_fuse_fwht_gate(*cuda_ctx, cgraph, i);
        if (skip == 0) {
            skip = ggml_cuda_try_fuse_fwht_set_rows(*cuda_ctx, cgraph, i);
        }
        if (skip > 0) {
            return skip;
        }
    }

    if (node->op == GGML_OP_SCALE || node->op == GGML_OP_MUL_MAT || (node->op == GGML_OP_RMS_NORM && ggml_cuda_hc_tiles_min() > 0)) {
        const int skip = ggml_cuda_try_fuse_qwen4_hc(*cuda_ctx, cgraph, i,
            [](const ggml_cgraph * g, int idx, int count, const int * outs, int n_outs) {
                return ggml_cuda_check_fusion_memory_ranges(g, idx, count, outs, n_outs);
            });
        if (skip > 0) {
            return skip;
        }
    }

    // sigmoid of the shared expert's gate -> gated shared expert, the weighted reduction of the routed
    // experts, then their sum: one kernel (qwen-style MoE with a gated shared expert). The gate's
    // product stays a kernel of its own: the output may reuse the memory of its input.
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && i + 2 < cgraph->n_nodes) {
        const ggml_tensor * sig   = node;
        const ggml_tensor * logit = sig->src[0];
        const ggml_tensor * gated = cgraph->nodes[i + 1];
        const ggml_tensor * sh    = gated->op == GGML_OP_MUL ? (gated->src[0] == sig ? gated->src[1] : gated->src[0]) : nullptr;
        ggml_cuda_moe_weighted_reduction_match match;
        // GGML_CUDA_SHEXP_LOG=1 (diagnostic): why a prompt batch's gated shared expert is not fused with the reduction
        static const bool shexp_log = getenv("GGML_CUDA_SHEXP_LOG") != nullptr;
        if (shexp_log && logit->ne[1] > 256) {
            static int said = 0;
            if (said++ < 6) {
                ggml_cuda_moe_weighted_reduction_match m2;
                const bool mr = ggml_cuda_match_moe_weighted_reduction(cgraph, i + 2, m2);
                const ggml_tensor * nx = i + 2 < cgraph->n_nodes ? cgraph->nodes[i + 2] : nullptr;
                const ggml_tensor * ad = mr && i + 2 + m2.node_count < cgraph->n_nodes ? cgraph->nodes[i + 2 + m2.node_count] : nullptr;
                GGML_LOG_INFO("SHEXP %s: logit %s [%lld %lld] gated %s (%s) sh %s, next %s (%s), reduction match %d (%d nodes), then %s (%s) srcs %s %s\n",
                    sig->name, logit->name, (long long) logit->ne[0], (long long) logit->ne[1], gated->name, ggml_op_name(gated->op), sh ? sh->name : "-",
                    nx ? nx->name : "-", nx ? ggml_op_name(nx->op) : "-", (int) mr, m2.node_count, ad ? ad->name : "-", ad ? ggml_op_name(ad->op) : "-",
                    ad && ad->src[0] ? ad->src[0]->name : "-", ad && ad->src[1] ? ad->src[1]->name : "-");
            }
        }
        if (logit->type == GGML_TYPE_F32 && ggml_is_contiguous(logit) && logit->ne[0] == 1 && logit->ne[2] == 1 && logit->ne[3] == 1 &&
                sh && (gated->src[0] == sig || gated->src[1] == sig) && sh->type == GGML_TYPE_F32 && ggml_is_contiguous(sh) &&
                ggml_is_contiguous(gated) && sh->ne[1] == logit->ne[1] &&
                !ggml_cuda_match_moe_weighted_reduction(cgraph, i + 2, match)) {
            // ggml_mul_mat_id_sum's block (LLAMA_MOE_DOWN_SUM): the routed sum is one tensor, the shared expert added
            // to it by the same kernel and formula (a row of weight 1), the same bits as the reduction's on the same sum
            int add_idx = i + 2;
            while (add_idx < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[add_idx])) {
                add_idx++;
            }
            ggml_tensor * add = add_idx < cgraph->n_nodes ? cgraph->nodes[add_idx] : nullptr;
            const ggml_tensor * routed = add && add->op == GGML_OP_ADD ? (add->src[0] == gated ? add->src[1] : add->src[1] == gated ? add->src[0] : nullptr) : nullptr;
            const ggml_tensor * summed = routed;
            while (summed && summed->view_src && summed->op != GGML_OP_MUL_MAT_ID) {
                summed = summed->view_src;
            }
            const int count = add_idx - i + 1;
            if (shexp_log && logit->ne[1] > 256) {
                static int said2 = 0;
                if (said2++ < 6) {
                    GGML_LOG_INFO("SHEXP2 %s: add %s (%s) routed %s summed %s (%s) is_sum %d contig %d %d type %d nel %d shape %d ne2 %d count %d\n",
                        sig->name, add ? add->name : "-", add ? ggml_op_name(add->op) : "-", routed ? routed->name : "-",
                        summed ? summed->name : "-", summed ? ggml_op_name(summed->op) : "-", summed ? (int) ggml_mul_mat_id_is_sum(summed) : -1,
                        routed ? (int) ggml_is_contiguous(routed) : -1, add ? (int) ggml_is_contiguous(add) : -1, add ? (int) add->type : -1,
                        summed && add ? (int) (ggml_nelements(add) == ggml_nelements(summed)) : -1, add ? (int) ggml_are_same_shape(sh, add) : -1,
                        summed ? (int) (summed->ne[2] == logit->ne[1]) : -1, count);
                }
            }
            if (summed && ggml_mul_mat_id_is_sum(summed) && ggml_is_contiguous(routed) && ggml_is_contiguous(add) &&
                    add->type == GGML_TYPE_F32 && ggml_nelements(add) == ggml_nelements(summed) && ggml_are_same_shape(sh, add) &&
                    summed->ne[2] == logit->ne[1] && count < 32) {
                // the computing nodes only: the routed sum's reshape in between is a view of a node before the group
                const int nodes3[3] = { i, i + 1, add_idx };
                const enum ggml_op ops3[3] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
                // what the kernel reads (the sum, the shared expert, its logit) against what it writes: each thread
                // reads its element before writing it, so the output may be the sum or the shared expert exactly
                // (the allocator places an ADD over a dead source), never a part of them nor the logit
                const auto range_ok = [&](const ggml_tensor * in, bool exact_ok) {
                    const char * a0 = (const char *) add->data, * a1 = a0 + ggml_nbytes(add);
                    const char * b0 = (const char *) in->data,  * b1 = b0 + ggml_nbytes(in);
                    return !(a0 < b1 && b0 < a1) || (exact_ok && a0 == b0 && a1 == b1);
                };
                // the hyper-connection combine + norm that reads the block output computes it (qwen4exp), as the
                // unsummed block's below: the summed row with weight 1
                const int with_k1 = ggml_cuda_qwen4_hc_fuse_reduction_k1(*cuda_ctx, cgraph, i, add_idx + 1,
                    [](const ggml_cgraph * g, int idx, int n, const int * outs, int n_outs) {
                        return ggml_cuda_check_fusion_memory_ranges(g, idx, n, outs, n_outs);
                    }, summed, nullptr, nullptr, sh, logit);
                if (with_k1 > 0) {
                    return with_k1;
                }
                if (ggml_can_fuse_subgraph_ext(cgraph, nodes3, 3, ops3, &add_idx, 1) &&
                        range_ok(summed, true) && range_ok(sh, true) && range_ok(logit, false)) {
                    ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, summed, nullptr, nullptr, add, sh, logit);
                    return count - 1;
                }
                static int n_refused = 0;
                if (n_refused++ < 8) {
                    GGML_LOG_WARN("%s: %s: the shared expert's add on the summed down not fused (subgraph %d, ranges %d %d %d)\n",
                        __func__, add->name, (int) ggml_can_fuse_subgraph_ext(cgraph, nodes3, 3, ops3, &add_idx, 1),
                        (int) range_ok(summed, true), (int) range_ok(sh, true), (int) range_ok(logit, false));
                }
            } else if (summed && ggml_mul_mat_id_is_sum(summed)) {
                static int n_nomatch = 0;
                if (n_nomatch++ < 8) {
                    GGML_LOG_WARN("%s: %s: the shared expert's add on the summed down does not match\n", __func__, add ? add->name : "?");
                }
            }
        }
        if (logit->type == GGML_TYPE_F32 && ggml_is_contiguous(logit) && logit->ne[0] == 1 && logit->ne[2] == 1 && logit->ne[3] == 1 &&
                sh && (gated->src[0] == sig || gated->src[1] == sig) && sh->type == GGML_TYPE_F32 && ggml_is_contiguous(sh) &&
                ggml_is_contiguous(gated) && sh->ne[1] == logit->ne[1] &&
                ggml_cuda_match_moe_weighted_reduction(cgraph, i + 2, match) && i + 2 + match.node_count < cgraph->n_nodes) {
            const int add_idx = i + 2 + match.node_count;
            const ggml_tensor * add = cgraph->nodes[add_idx];
            const int count = match.node_count + 3;
            if (add->op == GGML_OP_ADD && ggml_is_contiguous(add) && add->type == GGML_TYPE_F32 && count < 32 &&
                    ((add->src[0] == match.dst && add->src[1] == gated) || (add->src[0] == gated && add->src[1] == match.dst)) &&
                    ggml_are_same_shape(add, match.dst) && ggml_are_same_shape(sh, match.dst)) {
                // the hyper-connection combine + norm that reads the block output computes it (qwen4exp)
                const int with_k1 = ggml_cuda_qwen4_hc_fuse_reduction_k1(*cuda_ctx, cgraph, i, add_idx + 1,
                    [](const ggml_cgraph * g, int idx, int n, const int * outs, int n_outs) {
                        return ggml_cuda_check_fusion_memory_ranges(g, idx, n, outs, n_outs);
                    }, match.experts, match.expert_scale, match.weights, sh, logit);
                if (with_k1 > 0) {
                    return with_k1;
                }
                enum ggml_op ops[32];
                for (int k = 0; k < count; k++) {
                    ops[k] = cgraph->nodes[i + k]->op;
                }
                if (ggml_can_fuse_subgraph(cgraph, i, count, ops, &add_idx, 1) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, count, &add_idx, 1)) {
                    ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, match.experts, match.expert_scale, match.weights,
                                                        cgraph->nodes[add_idx], sh, logit);
                    return count - 1;
                }
            }
        }
    }

    // the conv state's window, its rollback copies and the convolution: one kernel
    if (node->op == GGML_OP_CONCAT) {
        ggml_cuda_conv_cached_match m;
        const bool gathered = cuda_ctx->gdn_gathers.count(ggml_cuda_view_root(node->src[0])) > 0;
        if (ggml_cuda_match_conv_cached(cgraph, i, m, gathered)) {
            const ggml_tensor * state = node->src[0];
            const float *   st  = gathered ? (const float *) m.root->src[0]->data : (const float *) m.root->data;
            const int32_t * ids = gathered ? (const int32_t *) m.root->src[1]->data : nullptr;
            const int64_t   row = gathered ? (int64_t) (m.root->src[0]->nb[1] / sizeof(float)) : state->ne[0] * state->ne[1];
            // the l2 norm of q and k after it, when its result overlaps nothing the conv reads or writes
            const int sc_idx = ggml_cuda_match_conv_l2_norm(cgraph, m.last, m.out);
            if (sc_idx > 0) {
                cuda_ctx->conv_qk_inplace.erase(cgraph->nodes[sc_idx]);
            }
            cuda_ctx->conv_out_f16.erase(m.out);
            // a prompt batch whose q/k norm was not allocated (GGML_TENSOR_FLAG_ELIDED, graph_optimize): the norm goes
            // to the q and k channels of the conv's own output, which nothing else reads; else it takes memory after all
            if (sc_idx > 0) {
                cuda_ctx->gdn_qk_fused.erase(cgraph->nodes[sc_idx]);
            }
#ifndef GGML_USE_HIP
            if (sc_idx > 0 && (cgraph->nodes[sc_idx]->flags & GGML_TENSOR_FLAG_ELIDED) && cuda_ctx->gdn_qk_side != nullptr) {
                ggml_tensor * sc = cgraph->nodes[sc_idx];
                const ggml_tensor * rms = cgraph->nodes[sc_idx - 1];
                const int64_t n_qk = rms->src[0]->ne[0] * rms->src[0]->ne[1];
                ggml_tensor * fgdn = ggml_cuda_gdn_qk_fuse_gdn(cgraph, sc_idx, m, rms, sc);
                if (fgdn != nullptr && state->ne[2] == 1 &&
                        cuda_ctx->gdn_qk_side_size >= (size_t) n_qk * 3 * sizeof(float) && (uintptr_t) m.x->data % 16 == 0 &&
                        (uintptr_t) m.w->data % 16 == 0) {
                    float eps;
                    memcpy(&eps, rms->op_params, sizeof(float));
                    float * side = (float *) cuda_ctx->gdn_qk_side;
                    const bool v_fuse = ggml_cuda_gdn_v_fuse_on() && cuda_ctx->gdn_qk_side_size >= (size_t) state->ne[1] * 3 * sizeof(float) &&
                                        state->ne[1] % 128 == 0 && ggml_cuda_gdn_v_only_reader(cgraph, m.out, rms, fgdn);
                    ggml_cuda_op_ssm_conv_cached(*cuda_ctx, st, ids, row, m.x, m.w, (float *) m.out->data,
                                                 state->ne[1], m.x->ne[0], state->ne[2], m.silu, m.slots,
                                                 side, n_qk, eps, ggml_get_op_params_f32(sc, 0), true, nullptr, false, false, side, true,
                                                 v_fuse);
                    cuda_ctx->gdn_qk_fused[sc] = { (const float *) m.x->data, (int64_t) (m.x->nb[0] / sizeof(float)),
                                                   (const float *) m.w->data, (int64_t) (m.w->nb[1] / sizeof(float)), side,
                                                   eps, ggml_get_op_params_f32(sc, 0), v_fuse ? m.out : nullptr, m.silu };
                    static bool said = false;
                    if (!said) {
                        said = true;
                        GGML_LOG_INFO("%s: q and k of a prompt batch computed by the delta rule's prep from the conv's input\n", __func__);
                    }
                    return sc_idx - i;
                }
            }
#endif
            if (sc_idx > 0 && (cgraph->nodes[sc_idx]->flags & GGML_TENSOR_FLAG_ELIDED)) {
                ggml_tensor * sc = cgraph->nodes[sc_idx];
                const ggml_tensor * rms = cgraph->nodes[sc_idx - 1];
                const int64_t n_qk = rms->src[0]->ne[0] * rms->src[0]->ne[1];
                if (m.has_row_tail && ggml_cuda_conv_low_channels_unread(cgraph, sc_idx, m.out, n_qk)) {
                    float eps;
                    memcpy(&eps, rms->op_params, sizeof(float));
                    // a row tail: the chunked gated delta rule and the norm are the output's only readers
                    // (ggml_cuda_conv_alias_root), so it may be FP16 for the chunks of 64
                    const bool f16 = ggml_cuda_gdn_f16() && state->ne[1] % 128 == 0 &&
                                     (ggml_cuda_ssm_conv_long_t() & (ggml_cuda_ssm_conv_long_t() - 1)) == 0;
                    ggml_cuda_op_ssm_conv_cached(*cuda_ctx, st, ids, row, m.x, m.w, (float *) m.out->data,
                                                 state->ne[1], m.x->ne[0], state->ne[2], m.silu, m.slots,
                                                 nullptr, n_qk, eps, ggml_get_op_params_f32(sc, 0), true, m.row_tail, true, f16);
                    cuda_ctx->conv_qk_inplace[sc] = m.out;
                    if (f16) {
                        cuda_ctx->conv_out_f16.insert(m.out);
                    }
                    return sc_idx - i;
                }
                ggml_cuda_elided_rescue(cuda_ctx, cgraph, sc_idx - 1);
                ggml_cuda_elided_rescue(cuda_ctx, cgraph, sc_idx);
            }
            if (sc_idx > 0) {
                ggml_tensor * sc = cgraph->nodes[sc_idx];
                const ggml_tensor * rms = cgraph->nodes[sc_idx - 1];
                const auto overlaps = [sc](const ggml_tensor * t) {
                    if (t == nullptr || t->data == nullptr) {
                        return false;
                    }
                    const char * a = (const char *) sc->data;
                    const char * b = (const char *) t->data;
                    return a < b + ggml_nbytes(t) && b < a + ggml_nbytes(sc);
                };
                // the state comes from the cache rows when the gather is skipped (its own memory is never used)
                bool ok = !overlaps(m.x) && !overlaps(m.w) && !overlaps(m.out) &&
                          (gathered ? !overlaps(m.root->src[0]) && !overlaps(m.root->src[1]) : !overlaps(m.root));
                for (int k = 0; k < m.slots.n && ok; k++) {
                    const char * a = (const char *) sc->data;
                    ok = !(a < m.slots.dst[k] + m.slots.nb1[k] * state->ne[2] && m.slots.dst[k] < a + ggml_nbytes(sc));
                }
#ifndef GGML_USE_HIP
                if (ok && ggml_cuda_gdn_qk_fuse_mode() == 2 && cuda_ctx->gdn_qk_side != nullptr && state->ne[2] == 1 &&
                        ggml_cuda_gdn_qk_fuse_gdn(cgraph, sc_idx, m, rms, sc) != nullptr) {
                    float eps;
                    memcpy(&eps, rms->op_params, sizeof(float));
                    const int64_t n_qk = rms->src[0]->ne[0] * rms->src[0]->ne[1];
                    float * side = (float *) cuda_ctx->gdn_qk_side;
                    ggml_cuda_op_ssm_conv_cached(*cuda_ctx, st, ids, row, m.x, m.w, (float *) m.out->data,
                                                 state->ne[1], m.x->ne[0], state->ne[2], m.silu, m.slots,
                                                 (float *) sc->data, n_qk, eps, ggml_get_op_params_f32(sc, 0), true, nullptr,
                                                 false, false, side, false);
                    cuda_ctx->gdn_qk_fused[sc] = { (const float *) m.x->data, (int64_t) (m.x->nb[0] / sizeof(float)),
                                                   (const float *) m.w->data, (int64_t) (m.w->nb[1] / sizeof(float)), side,
                                                   eps, ggml_get_op_params_f32(sc, 0) };
                    return sc_idx - i;
                }
#endif
                if (ok) {
                    float eps;
                    memcpy(&eps, rms->op_params, sizeof(float));
                    const int64_t n_qk = rms->src[0]->ne[0] * rms->src[0]->ne[1];
                    // a prompt batch: q and k are read from the norm's output only, their raw channels go unwritten
                    // (156 MB per layer at a 9536-token ubatch). GGML_CUDA_CONV_QK_DST=1 writes them anyway
                    static const bool qk_dst = getenv("GGML_CUDA_CONV_QK_DST") && atoi(getenv("GGML_CUDA_CONV_QK_DST")) != 0;
                    const bool qk_unused = !qk_dst && ggml_cuda_conv_low_channels_unread(cgraph, sc_idx, m.out, n_qk);
                    static bool qk_said = false;
                    if (qk_unused && !qk_said) {
                        qk_said = true;
                        GGML_LOG_INFO("%s: a prompt batch's conv leaves the raw q/k channels unwritten\n", __func__);
                    }
                    ggml_cuda_op_ssm_conv_cached(*cuda_ctx, st, ids, row, m.x, m.w, (float *) m.out->data,
                                                 state->ne[1], m.x->ne[0], state->ne[2], m.silu, m.slots,
                                                 (float *) sc->data, n_qk, eps,
                                                 ggml_get_op_params_f32(sc, 0), qk_unused, m.row_tail);
                    return sc_idx - i;
                }
            }
            // the l2 norm reads q and k in the conv's own rows: with the rows moved, only the conv computes it
            GGML_ASSERT(!m.has_row_tail && "a conv output with a row tail whose l2 norm the conv does not compute");
            ggml_cuda_op_ssm_conv_cached(*cuda_ctx, st, ids, row, m.x, m.w, (float *) m.out->data,
                                         state->ne[1], m.x->ne[0], state->ne[2], m.silu, m.slots);
            return m.last - i;
        }
    }

    // gated delta net gates: add(alpha, dt) -> softplus -> mul(A), then sigmoid(b), next to each other
    // (views in between): one kernel
    if (node->op == GGML_OP_ADD && i + 3 < cgraph->n_nodes) {
        int idx[4] = { i, -1, -1, -1 };   // add, softplus, mul, sigmoid
        int k = i + 1;
        const auto next_real = [&](int from) {
            while (from < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[from])) {
                from++;
            }
            return from;
        };
        k = next_real(k);       idx[1] = k < cgraph->n_nodes ? k : -1;
        k = next_real(k + 1);   idx[2] = idx[1] >= 0 && k < cgraph->n_nodes ? k : -1;
        k = next_real(k + 1);   idx[3] = idx[2] >= 0 && k < cgraph->n_nodes ? k : -1;
        if (idx[3] >= 0) {
            const ggml_tensor * add = node;
            const ggml_tensor * sp  = cgraph->nodes[idx[1]];
            ggml_tensor *       mul = cgraph->nodes[idx[2]];
            ggml_tensor *       sig = cgraph->nodes[idx[3]];
            const auto vec = [](const ggml_tensor * t, int64_t n) {
                return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n;
            };
            const int64_t H = add->ne[0];
            const int64_t n = ggml_nelements(add);
            const ggml_tensor * dt    = add->src[1];
            const ggml_tensor * alpha = add->src[0];
            const ggml_tensor * a     = mul->src[0] == sp ? mul->src[1] : mul->src[0];
            const ggml_tensor * b     = sig->src[0];
            if (sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS && sp->src[0] == add &&
                    mul->op == GGML_OP_MUL && (mul->src[0] == sp || mul->src[1] == sp) &&
                    sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                    vec(add, n) && vec(alpha, n) && vec(dt, H) && dt->ne[0] == H && vec(a, H) && a->ne[0] == H &&
                    vec(sp, n) && vec(mul, n) && vec(sig, n) && vec(b, n) && ggml_are_same_shape(add, alpha)) {
                const int count = idx[3] - i + 1;
                enum ggml_op ops[32];
                bool fits = count < 32;
                for (int j = 0; fits && j < count; j++) {
                    ops[j] = cgraph->nodes[i + j]->op;
                }
                // the outputs, and the views in between (the GDN reads g through a reshape)
                int outs[32];
                int n_outs = 0;
                for (int j = i; fits && j <= idx[3]; j++) {
                    if (j == idx[2] || j == idx[3] || ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                        outs[n_outs++] = j;
                    }
                }
                // each thread reads alpha[i] and b[i] before writing g[i] and beta[i]: an output may alias
                // alpha or b exactly (ggml-alloc gives beta the memory of alpha once the add has read
                // it), not dt or A (read by every token)
                const auto no_overlap = [&]() {
                    const ggml_tensor * ins[4] = { alpha, b, dt, a };
                    const ggml_tensor * os[2]  = { mul, sig };
                    for (const ggml_tensor * o : os) {
                        const char * lo = (const char *) o->data, * hi = lo + ggml_nbytes(o);
                        for (int j = 0; j < 4; j++) {
                            const char * il = (const char *) ins[j]->data, * ih = il + ggml_nbytes(ins[j]);
                            const bool exact = j < 2 && il == lo && ih == hi;
                            if (!exact && il < hi && lo < ih) {
                                return false;
                            }
                        }
                    }
                    const char * m0 = (const char *) mul->data, * s0 = (const char *) sig->data;
                    return !(m0 < s0 + ggml_nbytes(sig) && s0 < m0 + ggml_nbytes(mul));
                };
                if (fits && ggml_can_fuse_subgraph(cgraph, i, count, ops, outs, n_outs) && no_overlap()) {
                    ggml_cuda_op_gdn_gates(*cuda_ctx, alpha, dt, a, b, mul, sig);
                    return count - 1;
                }
            }
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        cuda_ctx->gdn_o16 = ggml_cuda_gdn_out16_plan(cuda_ctx, cgraph, i) ? node : nullptr;
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_gdn_norm_plan(cuda_ctx, cgraph, i, i + nodes_to_skip);
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    // the ids read next by a MoE block whose weights are in host memory (a hosted block): its entry
                    // kernel computes the top-k, a kernel less
                    bool hosted_reader = false;
                    for (int k = i + (int) ops.size(); k < cgraph->n_nodes; k++) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        if (n->op == GGML_OP_MUL_MAT_ID && n->src[2] == ids) {
                            hosted_reader = n->src[0]->buffer && !ggml_backend_buft_is_cuda(n->src[0]->buffer->buft);
                            break;
                        }
                    }
                    if (!(hosted_reader && ggml_cuda_topk_moe_defer(*cuda_ctx, logits, weights, ids, clamp, scale, args))) {
                        ggml_cuda_router_flush(*cuda_ctx);
                        ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    }
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (!ids && src1->ne[1] > ggml_cuda_q4g_tiles_tmax() && ggml_cuda_q4g_tiles_chunk_glu(*cuda_ctx, gate, up, glu,
                        up->src[0]->type == GGML_TYPE_Q4_G && ggml_cuda_q4g_rows_only(cgraph, i + 2))) {   // a prompt on tiles
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);
                // the q8_1 of the GLU for the product that reads it, written by the kernel (a dense FFN of a few
                // tokens: the shared expert's down); GGML_CUDA_FFN_Q8=0: quantized by that product
                static const bool ffn_q8 = !getenv("GGML_CUDA_FFN_Q8") || atoi(getenv("GGML_CUDA_FFN_Q8")) != 0;
                if (ffn_q8 && !ids && glu->ne[0] % QK8_1 == 0 && glu->ne[1] <= 8 && ggml_nrows(glu) == glu->ne[1]) {
                    fusion_data.q8_dst = ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, i + 2);
                    fusion_data.q8_stride = (uint32_t) (GGML_PAD(glu->ne[0], MATRIX_ROW_PADDING) / QK8_1);
                    fusion_data.q8_count = cuda_ctx->q8_1_out.count;
                }

                static const bool q4g_glu = !getenv("GGML_CUDA_Q4G_GLU_ROWS") || atoi(getenv("GGML_CUDA_Q4G_GLU_ROWS")) != 0;
                fusion_data.q4g_rows = q4g_glu && !ids && src0->type == GGML_TYPE_Q4_G && ggml_cuda_q4g_rows_only(cgraph, i + 2);
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // gated norm: rms_norm(x) * w * sigmoid(gate), w one vector
    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes) {
        int idx[3];
        if (ggml_cuda_norm_gate_match(cgraph, i, idx)) {
            const ggml_tensor * mul_w = cgraph->nodes[idx[0]];
            const ggml_tensor * sig   = cgraph->nodes[idx[1]];
            ggml_tensor *       out   = cgraph->nodes[idx[2]];
            const ggml_tensor * x     = node->src[0];
            const ggml_tensor * w     = mul_w->src[0] == node ? mul_w->src[1] : mul_w->src[0];
            const ggml_tensor * gate  = sig->src[0];
            const int out_idx = idx[2];
            const int count = idx[2] - i + 1;
            // a row of x and of gate is read before it is written: out may alias either exactly, not w
            const auto aliasing_ok = [&]() {
                const char * lo = (const char *) out->data, * hi = lo + ggml_nbytes(out);
                const ggml_tensor * ins[3] = { x, gate, w };
                for (int j = 0; j < 3; j++) {
                    const char * il = (const char *) ins[j]->data, * ih = il + ggml_nbytes(ins[j]);
                    const bool exact = j < 2 && il == lo && ih == hi && ggml_is_contiguous(ins[j]);
                    if (!exact && il < hi && lo < ih) {
                        return false;
                    }
                }
                return true;
            };
            // its x the FP16 output of the GDN before it (ggml_cuda_gdn_out16_plan, which checked all of this): FP16 out,
            // read by the product right after it
            bool x16_nv = false;
#ifndef GGML_USE_HIP
            if (cuda_ctx->gdn_o16_done != nullptr && x->view_src == cuda_ctx->gdn_o16_done) {
                cuda_ctx->gdn_o16_done = nullptr;
                x16_nv = true;
            }
#endif
            if (cuda_ctx->gdn_o16_done != nullptr && x->view_src == cuda_ctx->gdn_o16_done) {
                cuda_ctx->gdn_o16_done = nullptr;
                GGML_ASSERT(aliasing_ok());
                const ggml_tensor * mm = nullptr;
                for (int j = out_idx + 1; j < cgraph->n_nodes && !mm; j++) {
                    if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                        mm = cgraph->nodes[j];
                    }
                }
                GGML_ASSERT(mm && mm->op == GGML_OP_MUL_MAT && ggml_cuda_view_root(mm->src[1]) == out);
                ggml_cuda_op_rms_norm_mul_sigmoid_gate_h16(*cuda_ctx, node, w, gate, out);
                static bool said = false;
                if (!said) {
                    said = true;
                    GGML_LOG_INFO("%s: gated norm in FP16 between %s and %s\n", __func__, x->view_src->name, mm->name);
                }
                cuda_ctx->x16_mm  = mm;
                cuda_ctx->x16_p   = out->data;
                cuda_ctx->x16_res = ggml_cuda_dense_f16_res();
                return count - 1;
            }
            if (!x16_nv && x->ne[0] <= 4096 && x->ne[0] % 64 == 0 && aliasing_ok() && ggml_cuda_dense_x16_plan(*cuda_ctx, cgraph, out_idx, out)) {
                ggml_cuda_op_rms_norm_mul_sigmoid_gate(*cuda_ctx, node, w, gate, out, nullptr, {}, false, false);
                return count - 1;
            }
            if (x16_nv || aliasing_ok()) {
                // the q8_1 of the output too when the next product reads it (whole warps per q8_1 block)
                void * q8_1 = x->ne[0] % QK8_1 == 0 ? ggml_cuda_q8_1_produce(*cuda_ctx, cgraph, out_idx) : nullptr;
                const ggml_tensor * img_mm = nullptr;
                // q8_1: whole warps when every lane takes a value of each row (blocks of 128 threads)
                const ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i, out, &img_mm, x->ne[0] % 128 == 0, nullptr,
                    q8_1 == nullptr && ggml_cuda_norm_gate_w4_applies(x, w, gate, out));
                const bool dst_unused = ggml_cuda_norm_gate_skip_dst() && img.p && q8_1 == nullptr && ggml_cuda_only_image_reader(cgraph, out_idx, out, img_mm);
                static bool skip_said = false;
                if (dst_unused && !skip_said) {
                    skip_said = true;
                    GGML_LOG_INFO("%s: a prompt batch's gated norm writes only the image of %s for %s\n", __func__, out->name, img_mm->name);
                }
                GGML_ASSERT((!x16_nv || (img.p && dst_unused)) && "an FP16 input: the gated norm writes only the image");
                ggml_cuda_op_rms_norm_mul_sigmoid_gate(*cuda_ctx, node, w, gate, out, q8_1, img, dst_unused, x16_nv);
                if (img.p) {
                    ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
                }
                return count - 1;
            }
        }
        GGML_ASSERT(!(cuda_ctx->gdn_o16_done && ggml_cuda_view_root(node->src[0]) == cuda_ctx->gdn_o16_done) &&
                    "a GDN's FP16 output read by a norm that does not know it");
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        // the rotation of the rope's rows that follows and the SET_ROWS of these rows into a Q8_0 tensor: computed by the
        // same kernel (ggml_cuda_norm_rope_match; qwen4exp's Q and K before attention)
        ggml_tensor * rope = cgraph->nodes[i + 2];
        ggml_cuda_norm_rope_nodes m;
        ggml_cuda_norm_rope_match(cgraph, i, m);
        // a row of x is read whole (norm) before the row of the output is written; rows of x are views of the
        // projection, other rows of the output may be written meanwhile: no overlap at all
        const ggml_tensor * x = node->src[0];
        const auto overlaps_x = [x](const ggml_tensor * t) {
            const char * xl = (const char *) x->data, * xh = xl + ggml_nbytes(x);
            const char * ol = (const char *) t->data, * oh = ol + ggml_nbytes(t);
            return xl < oh && ol < xh;
        };
        if (m.sr && !overlaps_x(m.sr) && ggml_can_fuse_subgraph_ext(cgraph, m.nodes, m.nq, m.ops, &m.kq, 1)) {
            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], rope, m.sr, m.fwht);
            return m.kq - i;
        }
        // (an output the plan left unallocated, GGML_TENSOR_FLAG_ELIDED, written after all: device memory of its own)
        if (m.fwht && ggml_can_fuse_subgraph_ext(cgraph, m.nodes, m.n, m.ops, &m.nodes[m.n - 1], 1) && !overlaps_x(m.fwht)) {
            if (m.fwht->flags & GGML_TENSOR_FLAG_ELIDED) {
                ggml_cuda_elided_rescue(cuda_ctx, cgraph, m.nodes[m.n - 1]);
            }
            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], rope, nullptr, m.fwht);
            return m.nodes[m.n - 1] - i;
        }
        if (rope->flags & GGML_TENSOR_FLAG_ELIDED) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 2);
        }
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (node->op == GGML_OP_CONCAT && ggml_get_op_params_i32(node, 0) == 0) {
        // a chain of concatenations along the rows (a DFlash draft's target features) read by products by weights in tiles alone: their INT8 rows
        const ggml_tensor * x[8] = { node->src[0], node->src[1] };
        int n = 2, last = i;
        while (n < 8 && last + 1 < cgraph->n_nodes && cgraph->nodes[last + 1]->op == GGML_OP_CONCAT && ggml_get_op_params_i32(cgraph->nodes[last + 1], 0) == 0 &&
                cgraph->nodes[last + 1]->src[0] == cgraph->nodes[last] && cgraph->nodes[last + 1]->src[1] != cgraph->nodes[last] &&
                ggml_node_get_use_count(cgraph, last) == 1 && !(cgraph->nodes[last]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            x[n++] = cgraph->nodes[++last]->src[1];
        }
        if (last > i && ggml_cuda_q4g_rows_only(cgraph, last) && ggml_cuda_q4g_tiles_parts(*cuda_ctx, x, n, cgraph->nodes[last])) {
            return last - i;
        }
    }

    // the first weights the products of x ask for, from node k on (ggml_cuda_q4g_tiles_residual)
    const ggml_tensor * q4g_next[4];
    const auto q4g_nexts = [&](const int k, const ggml_tensor * x) {
        int n_q4g_next = 0;
        for (int j = k; j < std::min(cgraph->n_nodes, k + 16) && n_q4g_next < 4; j++) {
            const ggml_tensor * m = cgraph->nodes[j];
            if (m->op == GGML_OP_MUL_MAT && m->src[1] == x && m->src[0]->type == GGML_TYPE_Q4_G) {
                q4g_next[n_q4g_next++] = m->src[0];
            }
        }
        return n_q4g_next;
    };
    if (node->op == GGML_OP_DFLASH_CONV) {
        // a DFlash2 convolution with the INT8 rows of the product it feeds, or with the residual, the norm and its INT8 rows (GGML_CUDA_Q4G_TILES)
        int k[4], n = i + 1;
        for (int & v : k) {
            while (n < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[n])) {
                n++;
            }
            v = n++;
        }
        const auto tiles_read = [&](const int m, const ggml_tensor * x, const bool bf16 = false) {   // bf16: the next convolution's weights, by a product that reads fp32 rows
            const ggml_tensor * mm = m < cgraph->n_nodes ? cgraph->nodes[m] : nullptr;
            return mm && mm->op == GGML_OP_MUL_MAT && mm->src[1] == x && (mm->src[0]->type == GGML_TYPE_Q4_G || (bf16 && mm->src[0]->type == GGML_TYPE_BF16)) && !(x->flags & (GGML_TENSOR_FLAG_HALF | GGML_TENSOR_FLAG_ELIDED));
        };
        if (tiles_read(k[0], node) && ggml_cuda_q4g_tiles_conv(*cuda_ctx, node, nullptr, nullptr, node, cgraph->nodes[k[0]]->src[0], ggml_cuda_q4g_rows_only(cgraph, i))) {
            return 0;   // no other node taken: ggml_cuda_compute_forward sees it done (q4g_act)
        }
        if (k[3] < cgraph->n_nodes) {
            ggml_tensor * add = cgraph->nodes[k[0]], * norm = cgraph->nodes[k[1]], * mul = cgraph->nodes[k[2]];
            const int out[2] = { k[0], k[2] }, nodes[4] = { i, k[0], k[1], k[2] };
            const enum ggml_op ops[4] = { GGML_OP_DFLASH_CONV, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
            if (add->op == GGML_OP_ADD && (add->src[0] == node) != (add->src[1] == node) && norm->op == GGML_OP_RMS_NORM && norm->src[0] == add && mul->op == GGML_OP_MUL &&
                    (mul->src[0] == norm) != (mul->src[1] == norm) && !(add->flags & (GGML_TENSOR_FLAG_HALF | GGML_TENSOR_FLAG_ELIDED)) && tiles_read(k[3], mul, true) &&
                    ggml_can_fuse_subgraph_ext(cgraph, nodes, 4, ops, out, 2) &&
                    ggml_cuda_q4g_tiles_conv(*cuda_ctx, node, add, norm, mul, cgraph->nodes[k[3]]->src[0], ggml_cuda_q4g_rows_only(cgraph, k[2]))) {
                return k[2] - i;
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        // the residual, then the norm of the next product and its INT8 rows (GGML_CUDA_Q4G_TILES): one launch
        int k[3], n = i + 3;
        for (int & v : k) {
            while (n < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[n])) {
                n++;
            }
            v = n++;
        }
        if (k[2] < cgraph->n_nodes) {
            ggml_tensor * norm = cgraph->nodes[k[0]], * mul = cgraph->nodes[k[1]], * mm = cgraph->nodes[k[2]];
            const int nodes[2] = { k[0], k[1] };
            const enum ggml_op ops[2] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
            if (norm->op == GGML_OP_RMS_NORM && norm->src[0] == cgraph->nodes[i + 2] && mul->op == GGML_OP_MUL && mm->op == GGML_OP_MUL_MAT && mm->src[1] == mul &&
                    mm->src[0]->type == GGML_TYPE_Q4_G && !((mul->flags | cgraph->nodes[i + 2]->flags) & (GGML_TENSOR_FLAG_HALF | GGML_TENSOR_FLAG_ELIDED)) &&
                    ggml_can_fuse_subgraph_ext(cgraph, nodes, 2, ops, &k[1], 1) &&
                    ggml_cuda_q4g_tiles_residual(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], norm, mul, q4g_next, q4g_nexts(k[2], mul),
                            ggml_cuda_q4g_rows_only(cgraph, k[1]))) {
                return k[1] - i;
            }
        }
        ggml_cuda_q4g_half_restore(*cuda_ctx);
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // rms_norm(x) * w and its product by a Q8_0 matrix of 4 or 8 rows (qwen4exp's hc inject) in a prompt batch: one kernel
    // (ggml_cuda_op_rms_norm_mul_inject), not a cuBLAS or MMQ launch over the whole activation for 4 outputs (4090,
    // 131k: 249 us per launch, 0.31 s). GGML_CUDA_NORM_INJECT=0: the product apart
    static const bool norm_inject = !getenv("GGML_CUDA_NORM_INJECT") || atoi(getenv("GGML_CUDA_NORM_INJECT")) != 0;
    // the gate of a hyper-connection read and its mix in one kernel (ggml_cuda_hc_upmix_match);
    // GGML_CUDA_HC_UPMIX_LOG=1 counts the blocks taken, those whose normalized streams were not written, and those left to the two kernels
    if (node->op == GGML_OP_MUL_MAT) {
        static const bool say = getenv("GGML_CUDA_HC_UPMIX_LOG") != nullptr;
        static int64_t n_taken = 0, n_f16 = 0, n_left = 0;
        const int k = ggml_cuda_hc_upmix_match(cuda_ctx, cgraph, i);
        int kp = i + 1;
        while (kp < cgraph->n_nodes && kp < i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[kp])) {
            kp++;
        }
        const bool is_gate = kp < cgraph->n_nodes && cgraph->nodes[kp]->op == GGML_OP_DSV4_HC_PRE && cgraph->nodes[kp]->src[1] &&
            cgraph->nodes[kp]->src[1]->view_src == node;
        if (k >= 0) {
            ggml_tensor * pre = cgraph->nodes[k];
            const bool lazy = g_hc_lazy.xn != nullptr && pre->src[0]->data == g_hc_lazy.xn;
            ggml_cuda_hc_upmix(*cuda_ctx, node, pre, lazy ? g_hc_lazy.res : nullptr, lazy ? g_hc_lazy.w : nullptr,
                    lazy && g_hc_res16.count(g_hc_lazy.res->data) > 0);
            g_hc_lazy.xn = nullptr;
            n_taken++;
            n_f16 += lazy;
        } else if (is_gate) {
            // the producer left the streams unwritten only after the same test said the kernel takes this mix
            GGML_ASSERT((g_hc_lazy.xn == nullptr || cgraph->nodes[kp]->src[0]->data != g_hc_lazy.xn) && "unwritten streams of a mix the one kernel does not take");
            n_left += cgraph->nodes[kp]->src[0]->ne[2] >= 256;
        }
        if (say && k >= 0 && n_taken % 96 == 0) {
            GGML_LOG_INFO("%s: hc gate + mix in one kernel: %lld blocks taken (%lld with unwritten streams), %lld left\n", __func__,
                    (long long) n_taken, (long long) n_f16, (long long) n_left);
        }
        if (k >= 0) {
            return k - i;
        }
    }

    if (norm_inject && node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL) {
        int k = i + 2;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        ggml_tensor * mul = cgraph->nodes[i + 1];
        ggml_tensor * mm  = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
        if (mm && mm->op == GGML_OP_MUL_MAT && mm->ne[1] > 8 && (mul->src[0] == node || mul->src[1] == node) &&
                ggml_get_op_params_i32(mm, 3) == GGML_PREC_DEFAULT &&
                ggml_cuda_rms_norm_mul_inject_supported(node, mul, mm)) {
            const int nodes[3] = { i, i + 1, k };
            const enum ggml_op ops[3] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT };
            const int outputs[2] = { i + 1, k };
            const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * a1 = a0 + ggml_cuda_nbytes_own(a);
                const char * b0 = (const char *) b->data, * b1 = b0 + ggml_cuda_nbytes_own(b);
                return a0 < b1 && b0 < a1;
            };
            if (ggml_can_fuse_subgraph_ext(cgraph, nodes, 3, ops, outputs, 2) && !overlaps(mm, node->src[0]) &&
                    !overlaps(mm, mul) && !overlaps(mul, node->src[0])) {
                const ggml_tensor * img_mm = nullptr;
                bool img_small = false;
                ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i, mul, &img_mm, node->src[0]->ne[0] % 128 == 0, &img_small);
                bool lazy = ggml_cuda_hc_xn_lazy_ok(cuda_ctx, cgraph, i + 2, mul, k, img, img_mm) && node->src[0]->ne[1] == 4;
                const bool down16 = lazy && ggml_cuda_hc_down16(cuda_ctx, cgraph, i + 2, mul, k, &img);
                if (img_small && !down16) {
                    img  = {};      // no room for the q8_1 image: the streams in F32, the products convert them
                    lazy = false;
                }
                if ((mul->flags & GGML_TENSOR_FLAG_HALF) && !lazy) {
                    ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 1);   // reserved at half, written as F32 after all
                }
                if (down16) {
                    const ggml_tensor * x = node->src[0];
                    ggml_cuda_hc_down_res(cuda_ctx, &img, mul, x->data, false, x->nb[1] == (size_t) x->ne[0]*sizeof(float), x->nb[2],
                            mul->src[0] == node ? mul->src[1] : mul->src[0]);
                }
                ggml_cuda_op_rms_norm_mul_inject(*cuda_ctx, node, mul, mm, img, nullptr, nullptr, lazy);
                ggml_cuda_hc_xn_count(mul, lazy);
                g_hc_lazy.xn = lazy ? mul->data : nullptr;
                g_hc_lazy.res = node->src[0];
                g_hc_lazy.w = mul->src[0] == node ? mul->src[1] : mul->src[0];
                if (img.p && !down16) {
                    ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
                }
                return k - i;
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        const ggml_tensor * img_mm = nullptr;
        // q8_1: rms_norm_f32's float4 path, rows of 128 values (its dispatch checks it)
        const ggml_tensor * nx  = node->src[0];
        const ggml_tensor * nm  = cgraph->nodes[i + 1];
        const ggml_tensor * nw  = nm->src[0] == node ? nm->src[1] : nm->src[0];
        const bool          nq8 = nx->ne[0] % 128 == 0 && nx->ne[0] <= 16384 && ggml_cuda_is_aligned(nx, 16) &&
            ggml_cuda_is_aligned(nw, 16) && ggml_cuda_is_aligned(nm, 16) && nw->ne[0] == nx->ne[0];
        const ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i, nm, &img_mm, nq8);
        if ((nm->flags & GGML_TENSOR_FLAG_HALF) && getenv("GGML_CUDA_HC_HALF_TRACE")) {
            int k = i + 2;
            while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                k++;
            }
            const ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
            const int nodes[3] = { i, i + 1, k };
            const enum ggml_op ops[3] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT };
            const int outputs[2] = { i + 1, k };
            const auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * a1 = a0 + ggml_cuda_nbytes_own(a);
                const char * b0 = (const char *) b->data, * b1 = b0 + ggml_cuda_nbytes_own(b);
                return a0 < b1 && b0 < a1;
            };
            fprintf(stderr, "HALF_TRACE rms_norm_fused path %s T %ld: mm %s ne1 %ld prec %d supported %d fuse %d ov(mm,x) %d ov(mm,mul) %d ov(mul,x) %d norm_inject_next %s\n",
                    nm->name, (long) nm->ne[2], mm ? ggml_op_name(mm->op) : "-", mm ? (long) mm->ne[1] : -1L, mm ? ggml_get_op_params_i32(mm, 3) : -1,
                    mm && mm->op == GGML_OP_MUL_MAT ? (int) ggml_cuda_rms_norm_mul_inject_supported(node, nm, mm) : -1,
                    mm ? (int) ggml_can_fuse_subgraph_ext(cgraph, nodes, 3, ops, outputs, 2) : -1,
                    mm ? (int) ov(mm, node->src[0]) : -1, mm ? (int) ov(mm, nm) : -1, (int) ov(nm, node->src[0]), cgraph->nodes[i + 2]->name);
        }
        if (nm->flags & (GGML_TENSOR_FLAG_HALF | GGML_TENSOR_FLAG_ELIDED)) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 1);
        }
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1], img);
        if (img.p) {
            ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
        }
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        {
            const ggml_tensor * mul = cgraph->nodes[i + 1];
            int j = i + 2;
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                j++;
            }
            const ggml_tensor * mm = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
            if (mm && mm->op == GGML_OP_MUL_MAT && mm->src[1] == mul && mm->src[0]->type == GGML_TYPE_Q4_G && !(mul->flags & (GGML_TENSOR_FLAG_HALF | GGML_TENSOR_FLAG_ELIDED)) &&
                    ggml_cuda_q4g_tiles_gated(*cuda_ctx, node, cgraph->nodes[i + 1], mm->src[0], ggml_cuda_q4g_rows_only(cgraph, i + 1))) {
                return 1;
            }
        }
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // hc_combine, then the next half's grouped norm of its result (qwen4exp's prompt batches; the small ones fuse the
    // norm into their own hc kernels): the gated hc_post, RMS_NORM and the MUL by the norm weights in one kernel
    // With the next half's inject product right after (MUL_MAT [n_embd*hc] -> 4 by Q8_0 weights, views in between) the
    // kernel of RMS_NORM + MUL + MUL_MAT (ggml_cuda_op_rms_norm_mul_inject) computes the hc_post too; both write the
    // normalized streams' image for the products after them (ggml_cuda_f16_image_target, the scratch of the RMS_NORM node)
    if (node->op == GGML_OP_SCALE && i + 5 < cgraph->n_nodes && ggml_cuda_hc_post_norm_fusable(cgraph, i)) {
        ggml_tensor * post = cgraph->nodes[i + 3];
        ggml_tensor * rms  = cgraph->nodes[i + 4];
        ggml_tensor * mul  = cgraph->nodes[i + 5];
        const bool    q8   = rms->src[0]->ne[0] % 128 == 0;
        int k = i + 6;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
        static const bool norm_inject = !getenv("GGML_CUDA_NORM_INJECT") || atoi(getenv("GGML_CUDA_NORM_INJECT")) != 0;
        if (norm_inject && mm && mm->op == GGML_OP_MUL_MAT && mm->ne[1] > 8 && mm->src[0]->ne[1] == 4 &&
                ggml_get_op_params_i32(mm, 3) == GGML_PREC_DEFAULT && ggml_cuda_rms_norm_mul_inject_supported(rms, mul, mm)) {
            const ggml_tensor * residual = post->src[1];
            const ggml_tensor * bo       = post->src[0];
            const ggml_tensor * raw      = node->src[0];
            const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * a1 = a0 + ggml_cuda_nbytes_own(a);
                const char * b0 = (const char *) b->data, * b1 = b0 + ggml_cuda_nbytes_own(b);
                return a0 < b1 && b0 < a1;
            };
            const int nodes[7] = { i, i + 1, i + 2, i + 3, i + 4, i + 5, k };
            const enum ggml_op ops[7] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM,
                                          GGML_OP_MUL, GGML_OP_MUL_MAT };
            const int outputs[3] = { i + 3, i + 5, k };
            // the inject's 4 values per token may not take the block output's memory (freed by hc_post, often given to
            // them by ggml-alloc: 37 of 186 boundaries at 19k): a block writes them while others still read bo, so the
            // product runs apart then, from the image (the values of a product in F16 instead of F32, as before e917e6e53)
            // (ggml_backend_cuda_graph_optimize keeps the block output, the residual and the raw gate alive until mm)
            if (residual->type == GGML_TYPE_F32 && residual->nb[0] == sizeof(float) && ggml_cuda_is_aligned(residual, 16) &&
                    residual->nb[1] % 16 == 0 && residual->nb[2] % 16 == 0 && ggml_are_same_shape(residual, post) &&
                    ggml_can_fuse_subgraph_ext(cgraph, nodes, 7, ops, outputs, 3) &&
                    !overlaps(mm, residual) && !overlaps(mm, bo) && !overlaps(mm, raw) && !overlaps(mm, mul) && !overlaps(mm, post)) {
                const ggml_tensor * img_mm = nullptr;
                bool img_small = false;
                const ggml_tensor * img_scratch = cgraph->nodes[i + 4]->src[GGML_SCHED_SCRATCH_SRC];
                ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i + 4, mul, &img_mm, q8, &img_small);
                img = ggml_cuda_f16_image_if_free(cgraph, i, k, img, mul, img_small && img_scratch ? ggml_nbytes(img_scratch) : SIZE_MAX);
                // GGML_CUDA_HC_HALF_FORCE_RESCUE=N (test): the Nth producer site writes its streams in full after all
                static const long force_n = getenv("GGML_CUDA_HC_HALF_FORCE_RESCUE") ? atol(getenv("GGML_CUDA_HC_HALF_FORCE_RESCUE")) : -1;
                static long site_n = 0;
                const bool forced = force_n >= 0 && post->ne[2] > 256 && site_n++ == force_n;
                bool lazy = !forced && ggml_cuda_hc_xn_lazy_ok(cuda_ctx, cgraph, i + 6, mul, k, img, img_mm) && post->ne[1] == 4;
                const bool down16 = lazy && ggml_cuda_hc_down16(cuda_ctx, cgraph, i + 6, mul, k, &img);
                if (img_small && !down16) {
                    img  = {};      // no room for the q8_1 image: the streams in F32, the products convert them
                    lazy = false;
                }
                // the residual as the previous producer wrote it; the combined streams FP16 when their readers are known
                const bool x16   = g_hc_res16.erase(residual->data) > 0;
                const bool dst16 = lazy && ggml_cuda_hc_res16_ok(cgraph, post, k);
                // DIAGNOSTIC GGML_CUDA_HC_RES16_LOG=1: a prompt batch's producers, lazy streams and FP16 residuals (first 48)
                static const bool res16_log = getenv("GGML_CUDA_HC_RES16_LOG") != nullptr;
                static int res16_said = 0;
                if (res16_log && post->ne[2] > 256 && res16_said < 48) {
                    res16_said++;
                    fprintf(stderr, "RES16 producer %s: lazy %d down16 %d dst16 %d x16 %d\n", post->name, (int) lazy, (int) down16,
                            (int) dst16, (int) x16);
                }
                if (getenv("GGML_CUDA_HC_HALF_TRACE") && (((post->flags & GGML_TENSOR_FLAG_HALF) && !dst16) || ((mul->flags & GGML_TENSOR_FLAG_HALF) && !lazy))) {
                    fprintf(stderr, "HALF_TRACE producer %s: lazy %d down16 %d dst16 %d img %p kind %d post half %d mul half %d\n", post->name, lazy, down16, dst16,
                            (void *) img.p, img.kind, (post->flags & GGML_TENSOR_FLAG_HALF) != 0, (mul->flags & GGML_TENSOR_FLAG_HALF) != 0);
                }
                if ((post->flags & GGML_TENSOR_FLAG_HALF) && !dst16) {
                    ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 3);   // reserved at half, written as F32 after all
                }
                if ((mul->flags & GGML_TENSOR_FLAG_HALF) && !lazy) {
                    ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 5);
                }
                if (down16) {
                    // the combined streams as the kernel writes them: contiguous, FP16 or F32
                    ggml_cuda_hc_down_res(cuda_ctx, &img, mul, post->data, dst16, true,
                            (size_t) post->ne[0]*post->ne[1]*(dst16 ? sizeof(half) : sizeof(float)), mul->src[0] == rms ? mul->src[1] : mul->src[0]);
                }
                ggml_cuda_op_rms_norm_mul_inject(*cuda_ctx, rms, mul, mm, img, node, cgraph->nodes[i + 2], lazy, x16, dst16);
                if (dst16) {
                    g_hc_res16.insert(post->data);
                }
                {
                    static const bool say = getenv("GGML_CUDA_HC_UPMIX_LOG") != nullptr;
                    static int64_t n_w = 0, n_w16 = 0, n_r16 = 0;
                    n_w++; n_w16 += dst16; n_r16 += x16;
                    if (say && n_w % 96 == 0) {
                        GGML_LOG_INFO("%s: hc streams: %lld writes, %lld as FP16, %lld read as FP16\n", __func__, (long long) n_w,
                                (long long) n_w16, (long long) n_r16);
                    }
                }
                ggml_cuda_hc_xn_count(mul, lazy);
                g_hc_lazy.xn = lazy ? mul->data : nullptr;
                g_hc_lazy.res = post;   // the combined streams, which the kernel writes
                g_hc_lazy.w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
                if (img.p && !down16) {
                    ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
                }
                return k - i;
            }
        }
        // a residual written as FP16 is read by the kernel above only (ggml_cuda_hc_res16_ok made the same test)
        GGML_ASSERT(g_hc_res16.count(post->src[1]->data) == 0 && "an FP16 residual the producer kernel does not take");
        if (getenv("GGML_CUDA_HC_HALF_TRACE") && ((post->flags | mul->flags) & GGML_TENSOR_FLAG_HALF)) {
            fprintf(stderr, "HALF_TRACE post_norm path %s (the producer kernel did not take it)\n", post->name);
        }
        if (post->flags & GGML_TENSOR_FLAG_HALF) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 3);
        }
        if (mul->flags & GGML_TENSOR_FLAG_HALF) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 5);
        }
        const ggml_tensor * img_mm = nullptr;
        const ggml_cuda_img img = ggml_cuda_f16_image_if_free(cgraph, i, i + 5,
                ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i + 4, mul, &img_mm, q8), mul);
        ggml_cuda_op_dsv4_hc_post_norm(*cuda_ctx, post, node, cgraph->nodes[i + 2], rms, mul, img);
        if (img.p) {
            ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
        }
        return 5;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        if (cgraph->nodes[i + 3]->flags & GGML_TENSOR_FLAG_HALF) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 3);
        }
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_Q6_K) {   // the LM head and the greedy choice of every row
        if (const int covered = ggml_cuda_head_tiles_choose(*cuda_ctx, cgraph, i)) {
            return covered;
        }
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_Q4_G) {   // the same behind the head's high bits
        if (const int covered = ggml_cuda_head_planes_choose(*cuda_ctx, cgraph, i)) {
            return covered;
        }
    }
#endif
    if (node->op == GGML_OP_ARGMAX) {   // the greedy choice of every row of a screened head
        if (const int covered = ggml_cuda_head_prune_choose(*cuda_ctx, cgraph, i); covered >= 0) {
            return covered;
        }
    }
    if (node->op == GGML_OP_SCALE) {   // the logits' softcap and the greedy choice of every row
        if (const int covered = ggml_cuda_softcap_argmax(*cuda_ctx, cgraph, i)) {
            return covered;
        }
    }
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // consecutive mmvf products of the same activation by float matrices of one type, width and row stride (qwen4exp's
    // indexer key and query): one launch. A later product is taken only if no other fusion starts at it (its reader is
    // not an operation one takes next).
    if (node->op == GGML_OP_MUL_MAT && node->src[1]->ne[1] <= MMVF_MAX_BATCH_SIZE) {
        // GGML_CUDA_MMVF_MULTI_WIDE=0: groups only of products that each take mmvf (as before 15 Dec.)
        static const bool mmvf_multi_wide = !getenv("GGML_CUDA_MMVF_MULTI_WIDE") || atoi(getenv("GGML_CUDA_MMVF_MULTI_WIDE")) != 0;
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const ggml_tensor * src1 = node->src[1];
        const auto member = [&](const ggml_tensor * mm) {
            const ggml_tensor * w = mm->src[0];
            const ggml_tensor * a = mm->src[1];
            return mm->op == GGML_OP_MUL_MAT && w->type == node->src[0]->type &&
                   (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) &&
                   w->ne[0] == node->src[0]->ne[0] && w->nb[1] == node->src[0]->nb[1] && w->ne[2] == 1 && w->ne[3] == 1 &&
                   w->nb[0] == ggml_type_size(w->type) && w->buffer && ggml_backend_buft_is_cuda(w->buffer->buft) &&
                   (a == src1 || (a->data == src1->data && ggml_are_same_shape(a, src1) && ggml_are_same_stride(a, src1))) &&
                   a->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float) && a->ne[2] == 1 && a->ne[3] == 1 &&
                   mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) && !ggml_cuda_op_mul_mat_use_fwht(mm) &&
                   (ggml_cuda_should_use_mmvf(w->type, cc, ggml_cuda_info().devices[cuda_ctx->device].warp_size, w->ne, w->nb, a->ne[1]) ||
                    // up to MMVF_MAX_BATCH_SIZE columns as a group even where one product alone would take mmf (RDNA3, BF16:
                    // from 4 columns): the group's one launch instead of one each (qwen4exp's K / V, indexer Q / K)
                    (mmvf_multi_wide && w->type != GGML_TYPE_F32 && a->ne[1] <= MMVF_MAX_BATCH_SIZE &&
                     ggml_cuda_should_use_mmvf(w->type, cc, ggml_cuda_info().devices[cuda_ctx->device].warp_size, w->ne, w->nb, 1)));
        };
        const auto read_by_fusion = [&](int idx) {
            for (int k = idx + 1; k < std::min(idx + 4, cgraph->n_nodes); k++) {
                const ggml_tensor * n = cgraph->nodes[k];
                bool reads = false;
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    reads = reads || (n->src[j] && (n->src[j] == cgraph->nodes[idx] || n->src[j]->view_src == cgraph->nodes[idx]));
                }
                if (reads && (n->op == GGML_OP_GLU || n->op == GGML_OP_ADD || n->op == GGML_OP_MUL || n->op == GGML_OP_UNARY ||
                              n->op == GGML_OP_SOFT_MAX || n->op == GGML_OP_ARGSORT || n->op == GGML_OP_TOP_K)) {
                    return true;
                }
            }
            return false;
        };
        if (member(node) && !read_by_fusion(i)) {
            int idx[GGML_CUDA_MMVQ_MULTI_MAX] = { i };
            int n = 1;
            for (int k = i + 1; k < cgraph->n_nodes && n < GGML_CUDA_MMVQ_MULTI_MAX; k++) {
                const ggml_tensor * nk = cgraph->nodes[k];
                if (ggml_cuda_is_view_or_noop(nk)) {
                    continue;
                }
                if (!member(nk) || read_by_fusion(k)) {
                    break;
                }
                idx[n++] = k;
            }
            if (n >= 2) {
                const ggml_tensor * w[GGML_CUDA_MMVQ_MULTI_MAX];
                ggml_tensor *       d[GGML_CUDA_MMVQ_MULTI_MAX];
                bool ok = true;
                for (int m = 0; m < n; m++) {
                    w[m] = cgraph->nodes[idx[m]]->src[0];
                    d[m] = cgraph->nodes[idx[m]];
                    // the outputs overlap neither the activation nor each other
                    const char * lo = (const char *) d[m]->data, * hi = lo + ggml_nbytes(d[m]);
                    const char * al = (const char *) src1->data, * ah = al + ggml_nbytes(src1);
                    ok = ok && !(lo < ah && al < hi);
                    for (int q = 0; q < m && ok; q++) {
                        const char * ql = (const char *) d[q]->data, * qh = ql + ggml_nbytes(d[q]);
                        ok = !(lo < qh && ql < hi);
                    }
                }
                if (ok) {
#if defined(GGML_USE_HIP)
                    const ggml_cuda_mm_ao_mark & mk = g_ggml_cuda_mm_ao;
                    // the main stream only: a side stream forked behind the quantized products has their kernel as its tail too
                    // (and no concurrent streams at all: a fork behind the float products would wait for them only)
                    if (ggml_cuda_mm_ao_on() && mk.cgraph == cgraph && mk.act == src1->data && mk.tail != nullptr &&
                            cuda_ctx->curr_stream_no == 0 && mk.stream == cuda_ctx->stream() &&
                            cuda_ctx->stream_context().concurrent_events.empty()) {
                        int prev = i - 1;
                        while (prev > mk.last && ggml_cuda_is_view_or_noop(cgraph->nodes[prev])) {
                            prev--;
                        }
                        unsigned long long id = 0;
                        bool ao = prev == mk.last && ggml_cuda_capture_tail(cuda_ctx->stream(), &id) == mk.tail && id == mk.id;
                        const char * al = (const char *) src1->data, * ah = al + ggml_nbytes(src1);
                        for (int q = 0; q < mk.n && ao; q++) {
                            ao = !(al < mk.hi[q] && mk.lo[q] < ah);   // this activation's whole range, not its address only
                        }
                        for (int m = 0; m < n && ao; m++) {
                            const char * lo = (const char *) d[m]->data, * hi = lo + ggml_nbytes(d[m]);
                            const char * wl = (const char *) w[m]->data, * wh = wl + ggml_nbytes(w[m]);
                            for (int q = 0; q < mk.n && ao; q++) {
                                ao = !(lo < mk.hi[q] && mk.lo[q] < hi) && !(wl < mk.hi[q] && mk.lo[q] < wh);
                            }
                        }
                        if (ao) {
                            g_ggml_cuda_launch_ao = true;
                            static bool said = false;
                            if (!said) {
                                said = true;
                                GGML_LOG_INFO("%s: float products launched without the barrier behind the quantized ones of the same activation (GGML_CUDA_MM_AO)\n", __func__);
                            }
                        }
                    }
#endif // defined(GGML_USE_HIP)
                    ggml_cuda_mul_mat_vec_f_multi(*cuda_ctx, w, d, n, src1);
#if defined(GGML_USE_HIP)
                    if (g_ggml_cuda_launch_ao) {
                        g_ggml_cuda_launch_ao = false;   // not taken: no later launch may get it
                        GGML_LOG_ERROR("%s: the launch without the barrier was not taken (GGML_CUDA_MM_AO)\n", __func__);
                    }
#endif // defined(GGML_USE_HIP)
                    return idx[n - 1] - i;
                }
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_gdn_head_on()) {
        int last = 0;
        if (ggml_cuda_gdn_head_run(cuda_ctx, cgraph, i, &last)) {
            return last - i;
        }
    }

    // Q, K and V of a full attention, their matrices in tiles (GGML_CUDA_DENSE_TILES & 4): one launch
    if (node->op == GGML_OP_MUL_MAT && cuda_ctx->x16_mm != node && ggml_cuda_dense_tiles_ready(*cuda_ctx, node)) {
        const ggml_tensor * x = node->src[1];
        const ggml_tensor * w[4];
        ggml_tensor * d[4];
        int n = 0, last = i;
        const auto apart = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * al = (const char *) a->data, * bl = (const char *) b->data;
            return al + ggml_nbytes(a) <= bl || bl + ggml_nbytes(b) <= al;
        };
        for (int k = i; k < cgraph->n_nodes && n < 4; k++) {
            ggml_tensor * mm = cgraph->nodes[k];
            if (ggml_cuda_is_view_or_noop(mm)) {
                continue;
            }
            const ggml_tensor * a = mm->src[1];
            bool ok = mm->op == GGML_OP_MUL_MAT && (a == x || (a->data == x->data && ggml_are_same_shape(a, x) && ggml_are_same_stride(a, x))) &&
                mm->src[0]->ne[0] == node->src[0]->ne[0] && ggml_cuda_dense_tiles_ready(*cuda_ctx, mm) && apart(mm, x);
            for (int q = 0; q < n && ok; q++) {
                ok = apart(mm, d[q]);
            }
            if (!ok) {
                break;
            }
            w[n] = mm->src[0]; d[n++] = mm; last = k;
        }
        if (n >= 2 && ggml_cuda_dense_tiles_mul_multi(*cuda_ctx, w, d, n, x)) {
            return last - i;
        }
    }

    // consecutive mmvq products of the same activation by matrices of one type and width (qkv / z /
    // alpha / beta, Q / K / V): one launch. Last among the fusions, so that the others keep their nodes.
    if (node->op == GGML_OP_MUL_MAT) {
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const ggml_tensor * src1 = node->src[1];
        const auto member = [&](const ggml_tensor * mm) {
            const ggml_tensor * w = mm->src[0];
            const ggml_tensor * a = mm->src[1];
            return mm->op == GGML_OP_MUL_MAT && w->type == node->src[0]->type && ggml_is_quantized(w->type) &&
                   w->ne[0] == node->src[0]->ne[0] && w->ne[2] == 1 && w->ne[3] == 1 && w->nb[0] == ggml_type_size(w->type) &&
                   w->buffer && ggml_backend_buft_is_cuda(w->buffer->buft) &&
                   // a weight held in tiles (GGML_CUDA_HEAD_TILES, GGML_CUDA_HC_TILES) is read by its own path
                   !(w->type == GGML_TYPE_Q6_K && ggml_cuda_head_tiles_placed(w)) && !ggml_cuda_hc_tiles_any(w) &&
                   // a compute-buffer matrix would need its padding cleared first, as ggml_cuda_mul_mat_vec_q does
                   ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                   (a == src1 || (a->data == src1->data && ggml_are_same_shape(a, src1) && ggml_are_same_stride(a, src1))) &&
                   a->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float) && a->ne[2] == 1 && a->ne[3] == 1 &&
                   mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
                   !ggml_cuda_op_mul_mat_use_fwht(mm) &&
                   !ggml_cuda_should_use_mmvf(w->type, cc, ggml_cuda_info().devices[cuda_ctx->device].warp_size, w->ne, w->nb, a->ne[1]) &&
                   ggml_cuda_should_use_mmvq(w->type, cc, a->ne[1], w->ne[1], w);
        };
        // a member whose result an existing fusion takes next (bias add, glu) is left alone
        const auto taken_by_fusion = [&](int idx) {
            for (int k = idx + 1; k < std::min(idx + 4, cgraph->n_nodes); k++) {
                const ggml_tensor * n = cgraph->nodes[k];
                if ((n->op == GGML_OP_GLU || n->op == GGML_OP_ADD) && (n->src[0] == cgraph->nodes[idx] || n->src[1] == cgraph->nodes[idx])) {
                    return true;
                }
            }
            return false;
        };
        if (member(node) && !taken_by_fusion(i)) {
            int idx[GGML_CUDA_MMVQ_MULTI_MAX] = { i };
            int n = 1;
            for (int k = i + 1; k < cgraph->n_nodes && n < GGML_CUDA_MMVQ_MULTI_MAX; k++) {
                const ggml_tensor * nk = cgraph->nodes[k];
                if (ggml_cuda_is_view_or_noop(nk)) {
                    continue;
                }
                if (!member(nk) || taken_by_fusion(k) || nk->src[0]->ne[1] % 8 != 0 ||
                        cgraph->nodes[idx[n - 1]]->src[0]->ne[1] % 8 != 0) {
                    break;
                }
                idx[n++] = k;
            }
            if (n >= 2) {
                const ggml_tensor * w[GGML_CUDA_MMVQ_MULTI_MAX];
                ggml_tensor *       d[GGML_CUDA_MMVQ_MULTI_MAX];
                bool ok = true;
                for (int m = 0; m < n; m++) {
                    w[m] = cgraph->nodes[idx[m]]->src[0];
                    d[m] = cgraph->nodes[idx[m]];
                    // the outputs overlap neither the activation nor each other
                    const char * lo = (const char *) d[m]->data, * hi = lo + ggml_nbytes(d[m]);
                    const char * al = (const char *) src1->data, * ah = al + ggml_nbytes(src1);
                    ok = ok && !(lo < ah && al < hi);
                    for (int q = 0; q < m && ok; q++) {
                        const char * ql = (const char *) d[q]->data, * qh = ql + ggml_nbytes(d[q]);
                        ok = !(lo < qh && ql < hi);
                    }
                }
#if !defined(GGML_USE_HIP)
                if (ok && ggml_cuda_attn_raw_products(*cuda_ctx, cgraph, idx, n, src1)) {
                    return idx[n - 1] - i;
                }
#endif
                if (ok) {
                    ggml_cuda_mul_mat_vec_q_multi(*cuda_ctx, w, d, n, src1);
                    cuda_ctx->q4g_half4_next = nullptr;
#if defined(GGML_USE_HIP)
                    if (ggml_cuda_mm_ao_on()) {
                        ggml_cuda_mm_ao_mark & mk = g_ggml_cuda_mm_ao;
                        mk.cgraph = cgraph;
                        mk.last   = idx[n - 1];
                        mk.act    = src1->data;
                        mk.stream = cuda_ctx->stream();
                        mk.tail   = ggml_cuda_capture_tail(mk.stream, &mk.id);
                        mk.n      = n;
                        for (int m = 0; m < n; m++) {
                            mk.lo[m] = (const char *) d[m]->data;
                            mk.hi[m] = mk.lo[m] + ggml_nbytes(d[m]);
                        }
                    }
#endif // defined(GGML_USE_HIP)
                    return idx[n - 1] - i;
                }
            }
        }
    }

    return 0;
}

// DIAGNOSTIC (GGML_CUDA_DEPCHAIN=1): the dependency structure of a graph's launch units (a node, a fused group, a hosted
// MoE block: what the evaluation launches in one go), once per graph size. A unit depends on the units that produced its
// sources (through views) and on the last unit that wrote the memory a source views (a cache filled by set_rows). Per
// layer (the "-N" suffix of the unit's first computed node): its units and its longest chain of dependent units inside
// the layer; the gap between the two is what concurrent streams could overlap.
static void ggml_cuda_depchain_report(const ggml_cgraph * cgraph, const std::vector<std::pair<int, int>> & units) {
    static std::set<int> seen;
    if (!seen.insert(cgraph->n_nodes).second) {
        return;
    }
    const auto root = [](const ggml_tensor * t) { while (t->view_src) { t = t->view_src; } return t; };
    std::unordered_map<const ggml_tensor *, int> prod, last_writer;
    std::vector<int> depth(units.size(), 0), ldepth(units.size(), 0), layer(units.size(), -1);
    std::vector<int> has_fa(units.size(), 0), has_gdn(units.size(), 0);
    for (size_t u = 0; u < units.size(); u++) {
        for (int k = units[u].first; k <= units[u].second && k < cgraph->n_nodes; k++) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (layer[u] < 0 && !ggml_cuda_is_view_or_noop(n)) {
                const char * dash = strrchr(n->name, '-');
                if (dash && isdigit((unsigned char) dash[1])) {
                    layer[u] = atoi(dash + 1);
                }
            }
            has_fa[u] |= n->op == GGML_OP_FLASH_ATTN_EXT || n->op == GGML_OP_SET_ROWS && strstr(n->name, "cache_idx");
            has_gdn[u] |= n->op == GGML_OP_GATED_DELTA_NET;
        }
        if (layer[u] < 0 && u > 0) {   // a unit whose nodes carry no layer suffix: the layer of the unit before it
            layer[u] = layer[u - 1];
        }
        for (int k = units[u].first; k <= units[u].second && k < cgraph->n_nodes; k++) {
            const ggml_tensor * n = cgraph->nodes[k];
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                const ggml_tensor * src = n->src[j];
                for (int hop = 0; src && hop < 16; hop++) {   // through views to a producer
                    const auto pi = prod.find(src);
                    if (pi != prod.end() && pi->second != (int) u) {
                        depth[u] = std::max(depth[u], depth[pi->second]);
                        if (layer[pi->second] == layer[u]) {
                            ldepth[u] = std::max(ldepth[u], ldepth[pi->second]);
                        }
                        break;
                    }
                    const auto wi = last_writer.find(root(src));
                    if (wi != last_writer.end() && wi->second != (int) u) {
                        depth[u] = std::max(depth[u], depth[wi->second]);
                        if (layer[wi->second] == layer[u]) {
                            ldepth[u] = std::max(ldepth[u], ldepth[wi->second]);
                        }
                    }
                    src = src->view_src ? src->view_src : (ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr);
                }
            }
        }
        depth[u]++;
        ldepth[u]++;
        for (int k = units[u].first; k <= units[u].second && k < cgraph->n_nodes; k++) {
            prod[cgraph->nodes[k]] = (int) u;
            last_writer[root(cgraph->nodes[k])] = (int) u;
        }
    }
    std::map<int, std::array<int, 4>> per_layer;   // units, longest chain, flash attention, gated delta net
    int chain = 0;
    for (size_t u = 0; u < units.size(); u++) {
        auto & l = per_layer[layer[u]];
        l[0]++;
        l[1] = std::max(l[1], ldepth[u]);
        l[2] |= has_fa[u];
        l[3] |= has_gdn[u];
        chain = std::max(chain, depth[u]);
    }
    GGML_LOG_INFO("depchain: graph of %d nodes: %zu launch units, longest chain %d\n", cgraph->n_nodes, units.size(), chain);
    // GGML_CUDA_DEPCHAIN=2: the units of layers 4 and 7 (a linear attention layer, an attention one here), with their depth
    if (atoi(getenv("GGML_CUDA_DEPCHAIN")) >= 2 && units.size() > 500) {
        for (size_t u = 0; u < units.size(); u++) {
            if (layer[u] != 4 && layer[u] != 7) {
                continue;
            }
            std::string names;
            for (int k = units[u].first; k <= units[u].second && k < cgraph->n_nodes; k++) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    names += std::string(names.empty() ? "" : " + ") + ggml_op_desc(cgraph->nodes[k]) + "(" + cgraph->nodes[k]->name + ")";
                }
            }
            GGML_LOG_INFO("depchain:   L%d unit %4zu depth %2d: %s\n", layer[u], u, ldepth[u], names.substr(0, 160).c_str());
        }
    }
    std::map<std::string, std::array<long, 3>> by_type;   // layers, units, chain
    for (const auto & [l, v] : per_layer) {
        const std::string type = l < 0 ? "outside layers" : v[2] ? "attention (QSA)" : v[3] ? "linear attention (GDN)" : "other";
        auto & t = by_type[type];
        t[0]++; t[1] += v[0]; t[2] += v[1];
        GGML_LOG_INFO("depchain:   layer %3d %-24s %3d units, chain %3d\n", l, type.c_str(), v[0], v[1]);
    }
    for (const auto & [type, t] : by_type) {
        GGML_LOG_INFO("depchain: %-24s %ld layers, %.1f units and a chain of %.1f per layer\n", type.c_str(), t[0],
            (double) t[1] / t[0], (double) t[2] / t[0]);
    }
}

// GGML_CUDA_BLOCK_AUDIT=1 (diagnostic, synchronizes at every node; captured graphs off): how much of each block of a
// prompt graph's compute buffer is written. A block (the nodes that share an address) is filled with a marker before the
// node that owns it, when its memory holds nothing alive by the graph's readers (else it is left out), and the marker
// words left are counted after its last reader. By kind of block (op, name without the layer, size) at the graph's end
#define GGML_CUDA_AUDIT_MARK 0x7fc5a5a5u
static __global__ void k_audit_fill(uint32_t * p, const size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        p[i] = GGML_CUDA_AUDIT_MARK;
    }
}
static __global__ void k_audit_count(const uint32_t * p, const size_t n, unsigned int * out) {
    unsigned int c = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        c += p[i] == GGML_CUDA_AUDIT_MARK;
    }
    if (c) {
        atomicAdd(out, c);
    }
}
struct ggml_cuda_audit_block {
    char * p; size_t size; int first, last, owner; bool filled, done;
};
struct ggml_cuda_audit {
    std::vector<ggml_cuda_audit_block> blocks;
    std::vector<std::pair<const char *, size_t>> leafs;
    std::map<std::string, std::array<double, 6>> kinds;   // blocks, bytes, bytes left, blocks not measured
    unsigned int * counter = nullptr;
    bool on = false;
};
static ggml_cuda_audit g_audit;

static void ggml_cuda_audit_begin(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph) {
    static const bool enabled = getenv("GGML_CUDA_BLOCK_AUDIT") != nullptr;
    g_audit.on = false;
    if (!enabled || cgraph->n_nodes < 2000) {
        return;
    }
    g_audit.blocks.clear(); g_audit.leafs.clear(); g_audit.kinds.clear();
    const auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    for (int i = 0; i < cgraph->n_leafs; i++) {
        const ggml_tensor * l = cgraph->leafs[i];
        if (l->data) {
            g_audit.leafs.push_back({ (const char *) root(l)->data, ggml_nbytes(root(l)) });
        }
    }
    const auto in_buffer = [](const ggml_tensor * t, size_t nbytes) {
        if (!t->buffer) {
            return false;
        }
        const char * base = (const char *) ggml_backend_buffer_get_base(t->buffer);
        const size_t size = ggml_backend_buffer_get_size(t->buffer);
        return base != nullptr && (const char *) t->data >= base && (const char *) t->data + nbytes <= base + size;
    };
    // a block: a computed tensor (not a view), and the tensors computed in its place (an op over its own source's memory)
    std::unordered_map<const ggml_tensor *, int> index, block_of;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        index[cgraph->nodes[i]] = i;
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        const ggml_tensor * r = root(n);
        // a work block (GGML_SCHED_SCRATCH_SRC): its own block, from its first node to its last
        if (ggml_tensor * sc = n->src[GGML_SCHED_SCRATCH_SRC]) {
            if (sc->data && in_buffer(sc, ggml_nbytes(sc))) {
                auto is = block_of.find(sc);
                if (is == block_of.end()) {
                    block_of[sc] = (int) g_audit.blocks.size();
                    g_audit.blocks.push_back({ (char *) sc->data, ggml_nbytes(sc) / 4 * 4, i, i, -1 - i, false, false });
                } else {
                    g_audit.blocks[is->second].last = std::max(g_audit.blocks[is->second].last, i);
                }
            }
        }
        if (index.find(r) == index.end() || !r->data || (r->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_ELIDED)) ||
                !in_buffer(r, ggml_nbytes(r))) {
            continue;   // an input, a leaf, a tensor of another graph or outside its buffer
        }
        if (n == r && block_of.find(r) == block_of.end()) {
            int in_place = -1;
            for (int s = 0; s < GGML_SCHED_SCRATCH_SRC && in_place < 0; s++) {
                const ggml_tensor * src = n->src[s] ? root(n->src[s]) : nullptr;
                const auto is = src ? block_of.find(src) : block_of.end();
                if (is != block_of.end() && src->data == r->data) {
                    in_place = is->second;
                }
            }
            if (in_place >= 0) {
                block_of[r] = in_place;
            } else {
                block_of[r] = (int) g_audit.blocks.size();
                g_audit.blocks.push_back({ (char *) r->data, ggml_nbytes(r) / 4 * 4, i, i, i, false, false });
            }
        }
        const auto ib = block_of.find(r);
        if (ib != block_of.end()) {
            g_audit.blocks[ib->second].last = std::max(g_audit.blocks[ib->second].last, i);
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {   // a reader of a tensor keeps its block
            const ggml_tensor * src = n->src[s] ? root(n->src[s]) : nullptr;
            const auto is = src ? block_of.find(src) : block_of.end();
            if (is != block_of.end()) {
                g_audit.blocks[is->second].last = std::max(g_audit.blocks[is->second].last, i);
            }
        }
    }
    if (!g_audit.counter) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaMalloc(&g_audit.counter, sizeof(unsigned int)));
    }
    size_t largest = 0;
    for (const auto & b : g_audit.blocks) {
        largest = std::max(largest, b.size);
    }
    g_audit.on = largest >= ((size_t) 16 << 20);   // a prompt batch
}

// before node i (i == n_nodes: the end): the dead blocks counted, the blocks born from i on filled when their memory is free
static void ggml_cuda_audit_step(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    if (!g_audit.on) {
        return;
    }
    cudaStream_t stream = cuda_ctx->stream();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto kind_of = [&](const ggml_cuda_audit_block & b) {
        const bool work = b.owner < 0;   // the work block of node -1 - owner
        const ggml_tensor * t = cgraph->nodes[work ? -1 - b.owner : b.owner];
        std::string name = t->name;
        const size_t dash = name.rfind('-');
        if (dash != std::string::npos && dash + 1 < name.size() && isdigit((unsigned char) name[dash + 1])) {
            name = name.substr(0, dash);
        }
        if (name.rfind("node_", 0) == 0) {
            name = "(unnamed)";
        }
        char buf[256];
        snprintf(buf, sizeof(buf), "%-16s %-22s %9.1f MiB", work ? "work block of" : ggml_op_name(t->op), name.c_str(), b.size / 1048576.0);
        return std::string(buf);
    };
    for (auto & b : g_audit.blocks) {
        if (b.done || b.last >= i) {
            continue;
        }
        b.done = true;
        auto & k = g_audit.kinds[kind_of(b)];
        k[0] += 1; k[1] += (double) b.size;
        if (!b.filled) {
            k[3] += 1;
            continue;
        }
        CUDA_CHECK(cudaMemsetAsync(g_audit.counter, 0, sizeof(unsigned int), stream));
        k_audit_count<<<256, 256, 0, stream>>>((const uint32_t *) b.p, b.size / 4, g_audit.counter);
        unsigned int left = 0;
        CUDA_CHECK(cudaMemcpyAsync(&left, g_audit.counter, sizeof(left), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        k[2] += 4.0 * left;
        k[4] += 4.0 * left >= 0.99 * (double) b.size;   // blocks not written at all
        if (4.0 * left >= 0.99 * (double) b.size && b.size >= ((size_t) 1 << 20)) {   // which node, between what, read by whom
            const int o = b.owner < 0 ? -1 - b.owner : b.owner;
            const ggml_tensor * t = cgraph->nodes[o];
            fprintf(stderr, "AUDIT_EMPTY node %d %s %s%s %zu bytes flags %d [%ld %ld %ld %ld] nodes %d..%d :", o, ggml_op_name(t->op), t->name,
                    b.owner < 0 ? " (work block)" : "", b.size, (int) t->flags, (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3], b.first, b.last);
            for (int k2 = std::max(0, o - 3); k2 < std::min(cgraph->n_nodes, o + 5); k2++) {
                fprintf(stderr, " %d:%s(%s)", k2, ggml_op_name(cgraph->nodes[k2]->op), cgraph->nodes[k2]->name);
            }
            fprintf(stderr, " | readers:");
            for (int k2 = o + 1; k2 < cgraph->n_nodes; k2++) {
                for (int sidx = 0; sidx < GGML_MAX_SRC; sidx++) {
                    const ggml_tensor * u = cgraph->nodes[k2]->src[sidx];
                    if (u && (u == t || u->view_src == t)) {
                        fprintf(stderr, " %d:%s(%s)", k2, ggml_op_name(cgraph->nodes[k2]->op), cgraph->nodes[k2]->name);
                    }
                }
            }
            fprintf(stderr, "\n");
        }
        k[5] += 4.0 * left <= 0.005 * (double) b.size;  // blocks written whole
    }
    if (i >= cgraph->n_nodes) {
        fprintf(stderr, "BLOCK_AUDIT %d nodes, %zu blocks; kinds of 1 MiB or more: blocks, not measured, written\n", cgraph->n_nodes, g_audit.blocks.size());
        for (const auto & kv : g_audit.kinds) {
            const auto & k = kv.second;
            if (k[1] / k[0] >= 1048576.0) {
                const double measured = k[0] - k[3];
                fprintf(stderr, "BLOCK_AUDIT %s x %4.0f, %3.0f not measured, written %5.1f %% (%.0f whole, %.0f not at all)\n", kv.first.c_str(), k[0], k[3],
                        measured > 0 ? 100.0 * (1.0 - k[2] / (k[1] * measured / k[0])) : -1.0, k[5], k[4]);
            }
        }
        g_audit.on = false;
        return;
    }
    const auto overlaps = [](const char * a, size_t na, const char * b, size_t nb) { return a < b + nb && b < a + na; };
    for (auto & b : g_audit.blocks) {
        // its own node only (a block of a node further on may hold what a fused kernel or a host task still reads or has
        // written), and of some size (the small ones: rows the host writes ahead, indices)
        if (b.filled || b.done || b.first != i || b.size < ((size_t) 1 << 20)) {
            continue;
        }
        bool free_mem = true;
        for (const auto & l : g_audit.leafs) {
            free_mem = free_mem && !overlaps(b.p, b.size, l.first, l.second);
        }
        // (the allocator gave the node this memory: nothing alive is there, the kept inputs of fused kernels included)
        if (free_mem) {
            static const bool trace = getenv("GGML_CUDA_BLOCK_AUDIT_TRACE") != nullptr;
            if (trace) {
                const ggml_tensor * t = cgraph->nodes[b.owner < 0 ? -1 - b.owner : b.owner];
                fprintf(stderr, "AUDIT_FILL at node %d: block of node %d %s %s%s, %zu bytes at %p (buffer %p + %zu)\n", i, b.first, ggml_op_name(t->op), t->name,
                        b.owner < 0 ? " (work block)" : "", b.size, (void *) b.p, t->buffer ? ggml_backend_buffer_get_base(t->buffer) : nullptr,
                        t->buffer ? ggml_backend_buffer_get_size(t->buffer) : (size_t) 0);
            }
            if (trace) {   // everything of the graph at these addresses
                for (int k = 0; k < cgraph->n_nodes; k++) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    for (int sidx = -1; sidx < GGML_MAX_SRC; sidx++) {
                        const ggml_tensor * u = sidx < 0 ? n : n->src[sidx];
                        if (u && u->data && overlaps(b.p, b.size, (const char *) u->data, ggml_nbytes(u)) && abs(k - i) < 200 && k != b.first) {
                            fprintf(stderr, "   AUDIT_AT node %d%s %s %s%s%s, %zu bytes at %p\n", k, sidx < 0 ? "" : " src", ggml_op_name(u->op), u->name,
                                    u->view_src ? " (view)" : "", (u->flags & GGML_TENSOR_FLAG_INPUT) ? " (input)" : "", ggml_nbytes(u), u->data);
                        }
                    }
                }
            }
            k_audit_fill<<<256, 256, 0, stream>>>((uint32_t *) b.p, b.size / 4);
            if (trace) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            b.filled = true;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// A GGML_TENSOR_FLAG_ELIDED node computed after all (its fusion refused at run time, or the fusions off): device memory of
// its own until the end of the graph (ggml_cuda_elided_release), for it and for its views among the nodes that follow.
// Outside the compute buffer the cache lends: a path that must not be the usual one (said once)
bool ggml_cuda_elided_rescued(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * node) {
    for (const auto & r : cuda_ctx->elided_rescues) {
        if (!r.saved.empty() && r.saved[0].first == node) {
            return true;
        }
    }
    return false;
}

void ggml_cuda_elided_rescue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    if (ggml_cuda_elided_rescued(cuda_ctx, node)) {
        return;
    }
    ggml_backend_cuda_context::elided_rescue r;
    ggml_cuda_set_device(cuda_ctx->device);
    // in a graph being captured: memory of the graph's own, kept for its replays (freed with it, it was freed at the end
    // of the capture and the replays then wrote freed memory: an illegal memory access, 1 Dec., the MTP draft's graph
    // with GGML_ALLOC_PLAN=0). The same buffers at its next captures (no allocation, which synchronizes, in a capture)
    if (auto * pool = cuda_ctx->rescue_pool) {
        const size_t need = ggml_nbytes(node);
        while (cuda_ctx->rescue_pool_next < pool->size() && (*pool)[cuda_ctx->rescue_pool_next].second < need) {
            cuda_ctx->rescue_pool_next++;   // too small for this one: left to the graph, freed with it
        }
        if (cuda_ctx->rescue_pool_next < pool->size()) {
            r.mem = (*pool)[cuda_ctx->rescue_pool_next++].first;
        } else {
            CUDA_CHECK(cudaMalloc(&r.mem, need));
            pool->push_back({ r.mem, need });
            cuda_ctx->rescue_pool_next = pool->size();
        }
        r.pooled = true;
    } else {
        CUDA_CHECK(cudaMalloc(&r.mem, ggml_nbytes(node)));
    }
    r.saved.push_back({ node, node->data });
    node->data = r.mem;
    for (int k = i + 1; k < cgraph->n_nodes; k++) {
        ggml_tensor * v = cgraph->nodes[k];
        if (v->view_src == node) {
            r.saved.push_back({ v, v->data });
            v->data = (char *) r.mem + v->view_offs;
        }
    }
    cuda_ctx->elided_rescues.push_back(std::move(r));
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_WARN("%s: %s (%s, %.1f MiB) is computed after all: device memory outside the compute buffer\n", __func__,
            node->name, ggml_op_name(node->op), ggml_nbytes(node) / 1048576.0);
    }
    // DIAGNOSTIC GGML_CUDA_ELIDED_RESCUE_LOG=1: each of them, with its shape and the nodes around it
    if (getenv("GGML_CUDA_ELIDED_RESCUE_LOG")) {
        std::string around;
        for (int k = std::max(0, i - 3); k < std::min(cgraph->n_nodes, i + 8); k++) {
            around += std::string(k == i ? " [" : " ") + ggml_op_name(cgraph->nodes[k]->op) + ":" + cgraph->nodes[k]->name + (k == i ? "]" : "");
        }
        GGML_LOG_WARN("%s: node %d %s [%lld %lld %lld %lld] %s, src %s / %s |%s\n", __func__, i, node->name, (long long) node->ne[0], (long long) node->ne[1],
            (long long) node->ne[2], (long long) node->ne[3], ggml_type_name(node->type), node->src[0] ? node->src[0]->name : "-",
            node->src[1] ? node->src[1]->name : "-", around.c_str());
    }
}

static void ggml_cuda_elided_release(ggml_backend_cuda_context * cuda_ctx) {
    if (cuda_ctx->elided_rescues.empty()) {
        return;
    }
    bool sync = false;
    for (auto & r : cuda_ctx->elided_rescues) {
        for (auto & s : r.saved) {
            s.first->data = s.second;
        }
        if (!r.pooled) {
            if (!sync) {
                // a hosted MoE block launched outside a capture may still wait for its mailbox: served here first,
                // a plain device wait would never end (4 slots, a prompt's last ubatch with other slots decoding)
                (void) ggml_cuda_moe_hosted_wait((void *) cuda_ctx->stream(), nullptr, cuda_ctx->device);
                CUDA_CHECK(cudaDeviceSynchronize());
                sync = true;
            }
            CUDA_CHECK(cudaFree(r.mem));
        }
    }
    cuda_ctx->elided_rescues.clear();
}

// GGML_CUDA_MOE_IDS_GROUPED: the down tensor of each MoE block, by its ids (the MUL_MAT_ID on the same ids whose input is the
// output of the first: up / gate n_embd -> n_ff, down n_ff -> n_embd), for one plan a layer (mmvq.cu), made per graph
static thread_local std::unordered_map<const ggml_tensor *, const ggml_tensor *> g_mmid_down;
const ggml_tensor * ggml_cuda_mmid_down_of(const ggml_tensor * ids) {
    const auto it = g_mmid_down.find(ids);
    return it == g_mmid_down.end() ? nullptr : it->second;
}
static void ggml_cuda_mmid_down_scan(const ggml_cgraph * cgraph) {
    g_mmid_down.clear();
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> first;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * ids = n->src[2];
        const auto it = first.find(ids);
        if (it == first.end()) {
            first[ids] = n->src[0];
        } else if (n->src[0]->ne[0] == it->second->ne[1] && n->src[0]->ne[1] == it->second->ne[0]) {
            g_mmid_down[ids] = n->src[0];
        }
    }
}

// GGML_CUDA_MOE4: qwen4exp's MoE block, nodes ffn_moe_logits-<il> to ffn_out-<il>, of 1 to 8 tokens, in the 4 kernels of
// ggml_cuda_moe4 (mmvq.cu), experts on the device or served by the expert cache; the index of ffn_out-<il>, or -1. On by
// default (HIP since 19 Dec., Fred: the 19 Dec. curves ran with it; NVIDIA since 21 Dec.: RTX 3090, Qwen4 IQ4K + MTP, step
// 13.0 -> 11.3 ms, tg 163 -> 185 t/s); 0 turns it off
static int ggml_cuda_moe4_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, ggml_cuda_moe4_args & a) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE4");
        return !e || atoi(e) != 0;
    }();
    const ggml_tensor * lg = cgraph->nodes[i];
    if (!on || lg->op != GGML_OP_MUL_MAT || strncmp(lg->name, "ffn_moe_logits-", 15) != 0) {
        return -1;
    }
    const std::string il = lg->name + 15;
    const ggml_tensor * x = lg->src[1], * router = lg->src[0];
    const int64_t T = lg->ne[1];
    if (T < 1 || (T > 8 && !ggml_cuda_moe_kf_prompt_on()) || (lg->ne[0] != 256 && lg->ne[0] != 512) || lg->ne[2] != 1 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            (T > 8 && lg->ne[0] != 256) || (router->type != GGML_TYPE_BF16 && router->type != GGML_TYPE_F32) || !ggml_is_contiguous(router) ||
            ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return -1;
    }
    const ggml_tensor * gate = nullptr, * up = nullptr, * down = nullptr, * sg = nullptr, * su = nullptr, * sd = nullptr, * sr = nullptr;
    const ggml_tensor * out = nullptr, * down_n = nullptr, * gate_n = nullptr, * up_n = nullptr, * act_n = nullptr;
    int end = -1;
    for (int k = i + 1; k < cgraph->n_nodes && k <= i + 80 && end < 0; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        const std::string nm = n->name;
        if      (nm == "ffn_moe_gate-" + il && n->op == GGML_OP_MUL_MAT_ID) { gate = n->src[0]; gate_n = n; }
        else if (nm == "ffn_moe_up-" + il && n->op == GGML_OP_MUL_MAT_ID)   { up = n->src[0]; up_n = n; }
        else if (nm == "ffn_moe_swiglu-" + il)                              act_n = n;
        else if (nm == "ffn_moe_down-" + il && n->op == GGML_OP_MUL_MAT_ID) { down = n->src[0]; down_n = n; }
        else if (nm == "ffn_gate-" + il && n->op == GGML_OP_MUL_MAT)        sg = n->src[0];
        else if (nm == "ffn_up-" + il && n->op == GGML_OP_MUL_MAT)          su = n->src[0];
        else if (nm == "ffn_shexp-" + il && n->op == GGML_OP_MUL_MAT)       sd = n->src[0];
        else if (nm == "shared_expert_gate-" + il && n->op == GGML_OP_MUL_MAT) sr = n->src[0];
        else if (nm == "ffn_out-" + il && n->op == GGML_OP_ADD) { out = n; end = k; }
    }
    if (end < 0 || !gate || !up || !down || !sg || !su || !sd || !sr || (T > 8 && !ggml_cuda_moe_kf_prompt_type(gate->type, down->type, ctx.device))) {
        return -1;
    }
    // every node of the range reads the range, the input or weights (nothing else of the graph is computed there)
    std::unordered_set<const ggml_tensor *> in_range;
    for (int k = i; k <= end; k++) {
        in_range.insert(cgraph->nodes[k]);
    }
    for (int k = i + 1; k <= end; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            // the products' scratch (ggml_cuda_add_mmq_scratch, from 5 tokens on): memory for MMQ, which MOE4 replaces
            if (!s || (j == GGML_SCHED_SCRATCH_SRC && (n->op == GGML_OP_MUL_MAT_ID || (T > 8 && n->op == GGML_OP_MUL_MAT)))) continue;
            const ggml_tensor * r = s;
            while (r->view_src && !in_range.count(r)) r = r->view_src;
            const bool weight = r->buffer && ggml_backend_buffer_get_usage(r->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
            if (!in_range.count(s) && !in_range.count(r) && !weight && r != x && s != x && r != (x->view_src ? x->view_src : x)) {
                return -1;
            }
        }
    }
    const auto host = [](const ggml_tensor * t) { return !t->buffer || ggml_backend_buffer_is_host(t->buffer); };
    const auto rows_ok = [](const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2) {
        return t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == 1 && t->nb[1] == ggml_row_size(t->type, ne0);
    };
    // experts in host memory: served by the expert cache (the card plans from its table), all three or none
    const bool cached = host(gate) && host(up) && host(down);
    const int64_t E = x->ne[0], F = gate->ne[1], N = lg->ne[0], U = gate_n->src[2]->ne[0];
    if (((host(gate) || host(up) || host(down)) && !cached) || host(sg) || host(su) || host(sd) || host(sr) || host(router) ||
            gate->type != up->type || !ggml_cuda_moe4_supported(E, F, N, U, gate->type, down->type) ||
            sg->type != GGML_TYPE_Q8_0 || su->type != GGML_TYPE_Q8_0 || sd->type != GGML_TYPE_Q8_0 || sr->type != GGML_TYPE_F32 ||
            !rows_ok(gate, E, F, N) || !rows_ok(up, E, F, N) || !rows_ok(down, F, E, N) ||
            !rows_ok(sg, E, F, 1) || !rows_ok(su, E, F, 1) || !rows_ok(sd, F, E, 1) || ggml_nelements(sr) != E ||
            out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || out->ne[0] != E || out->ne[1] != T) {
        return -1;
    }
    a = {};
    a.x = (const float *) x->data; a.router = router->data; a.router_bf16 = router->type == GGML_TYPE_BF16;
    a.shared_router = (const float *) sr->data;
    a.gate = gate->data; a.up = up->data; a.gu_type = gate->type; a.gate_nb2 = gate->nb[2]; a.up_nb2 = up->nb[2];
    a.down = down->data; a.down_type = down->type; a.down_nb2 = down->nb[2];
    a.sgate = sg->data; a.sup = su->data; a.sdown = sd->data;
    a.out = (float *) out->data; a.T = (int) T; a.n_used = (int) U;
    if (cached && T > 8) {
        if (ctx.rescue_pool) {   // a capture: the check above found every layer on the generic products, a fill since then changes nothing
            return -1;
        }
        // KF4: only a file in tiles. IQ rows: every expert needs an address (else the generic products), and the cache's session, not there at the first graphs
        if (gate->type == GGML_TYPE_KF4 ? !ggml_cuda_moe_kf_file_tiled() || down->type != GGML_TYPE_KF4 : !ggml_cuda_moe_kf_stage_ok(ctx, gate, up, down, (int) T)) {
            return -1;
        }
        a.staged = true;
    } else if (cached && !ggml_cuda_moe4_cache_args(ctx, gate, up, down, (int) T, a)) {
        return -1;
    }
    if (T > 8) {
        const auto apart = [](const ggml_tensor * p, const ggml_tensor * q) {
            return (const char *) p->data + ggml_nbytes(p) <= (const char *) q->data || (const char *) q->data + ggml_nbytes(q) <= (const char *) p->data;
        };
        if (!ggml_cuda_moe_kf_ok(a, ctx.device) || (out->data != x->data && !apart(out, x))) {
            return -1;
        }
        const ggml_tensor * ns[4] = { gate_n, up_n, down_n, act_n };   // outputs nobody writes, kept apart by graph_optimize
        for (const int k : { 0, 2, 1, 3 }) {   // the down first
            bool ok = ns[k] && apart(ns[k], x) && apart(ns[k], out);
            for (int j = 0; j < 4; j++) {
                ok = ok && (!a.scratch[j] || apart(ns[k], ns[j]));
            }
            if (ok) {
                a.scratch[k] = (char *) ns[k]->data; a.scratch_size[k] = ggml_nbytes(ns[k]);
            }
        }
    }
    return end;
}

// false: captured, but no memory for the executable (nothing ran)
static bool ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
#if defined(GGML_USE_HIP)
    g_ggml_cuda_mm_ao = {};   // no mark from another graph
    g_ggml_cuda_ao_sig = 0;
#endif // defined(GGML_USE_HIP)
    struct elided_guard {
        ggml_backend_cuda_context * c;
        ~elided_guard() { ggml_cuda_elided_release(c); c->rescue_pool = nullptr; }
    } elided_guard_ { cuda_ctx };
#ifdef USE_CUDA_GRAPH
    // a capture: the nodes computed outside the compute buffer take the graph's own memory (ggml_cuda_elided_rescue)
    if (use_cuda_graph && cuda_graph_update_required) {
        cuda_ctx->rescue_pool      = &cuda_ctx->cuda_graph(graph_key)->rescue_mem;
        cuda_ctx->rescue_pool_next = 0;
    }
#endif // USE_CUDA_GRAPH
    bool graph_evaluated_or_captured = false;
    cuda_ctx->split_wait_captured = false;
    if (ggml_cuda_mmid_grouped_on()) {
        ggml_cuda_mmid_down_scan(cgraph);
    }
    // TEMPORARY: GGML_CUDA_DUMP_LAYER=<il>: the nodes of layer il (names ending in -il) of the first graph of a few tokens
    {
        static const char * dl = getenv("GGML_CUDA_DUMP_LAYER");
        static bool dumped = false;
        if (dl && !dumped && cgraph->n_nodes > 500) {
            const std::string suf = std::string("-") + dl;
            int first = -1, lastn = -1;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                const std::string nm = cgraph->nodes[i]->name;
                if (nm.size() > suf.size() && nm.compare(nm.size() - suf.size(), suf.size(), suf) == 0) {
                    if (first < 0) first = i;
                    lastn = i;
                }
            }
            const ggml_tensor * f0 = first >= 0 ? cgraph->nodes[first] : nullptr;
            if (f0 && f0->ne[1] >= 2 && f0->ne[1] <= 8) {
                dumped = true;
                for (int i = first; i <= lastn; i++) {
                    const ggml_tensor * n = cgraph->nodes[i];
                    fprintf(stderr, "NODE %4d %-14s %-34s %-6s [%lld,%lld,%lld,%lld] op_params0 %d <-", i, ggml_op_desc(n), n->name,
                        ggml_type_name(n->type), (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3],
                        n->op_params[0]);
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        if (n->src[j]) fprintf(stderr, " %s(%s)", n->src[j]->name, ggml_type_name(n->src[j]->type));
                    }
                    fprintf(stderr, "\n");
                }
            }
        }
    }

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            cuda_ctx->q8_1_reuse.valid = false;
            cuda_ctx->q8_1_out.valid = false;
            cuda_ctx->dnp_scratch = nullptr;
            // a graph continuing the previous split may find the quantized activation its first mmq shares (gate and
            // up of a prefill, each split taking one prefetched weight) in the scratch the previous one filled
            if (!cuda_ctx->mmq_continues.count(cgraph)) {
                cuda_ctx->mmq_scratch_last = nullptr;
            }
            cuda_ctx->gdn_gathers.clear();
            cuda_ctx->absorbed.clear();
            ggml_cuda_gdn_heads(cuda_ctx).clear();
            {
                static const bool xn_count = getenv("GGML_CUDA_HC_XN_COUNT") != nullptr;
                if (xn_count && g_hc_xn_count.sites > 0) {
                    fprintf(stderr, "HC_XN_COUNT previous graph: %ld norm + inject kernels on a prompt batch, %ld left their streams unwritten\n",
                            g_hc_xn_count.sites, g_hc_xn_count.lazy);
                }
                g_hc_xn_count.sites = g_hc_xn_count.lazy = 0;
            }
            // a node (or a fused group, a hosted MoE block) computed nodes [first, last]: drop the
            // reused activation quantization if one of them wrote over it
            static const bool depchain = getenv("GGML_CUDA_DEPCHAIN") && atoi(getenv("GGML_CUDA_DEPCHAIN")) > 0;
            std::vector<std::pair<int, int>> units;
            static const bool mk_enabled = !getenv("GGML_CUDA_MK") || atoi(getenv("GGML_CUDA_MK")) > 0;   // GGML_CUDA_MK=0: off
            // a prompt's batch runs its nodes' own kernels: the chains bound their blocks to what stays resident (the
            // GDN's recurrence of 9536 tokens 8.5 -> 18 ms a layer), prefill 1505 - 1514 -> 1557 - 1563 t/s without them
            // at 19k; generation keeps them (a verification pass 20.6 -> 20.0 ms). GGML_CUDA_MK_MAX_TOKENS=N: the bound
            static const int64_t mk_max_tokens = getenv("GGML_CUDA_MK_MAX_TOKENS") ? atoll(getenv("GGML_CUDA_MK_MAX_TOKENS")) : 64;
            int64_t graph_tokens = 0;
            for (int i = 0; i < cgraph->n_nodes && graph_tokens == 0; i++) {
                const ggml_tensor * n = cgraph->nodes[i];
                if (n->op == GGML_OP_GATED_DELTA_NET) {
                    graph_tokens = n->src[2]->ne[2];
                } else if (n->op == GGML_OP_FLASH_ATTN_EXT) {
                    graph_tokens = n->src[0]->ne[1];
                }
            }
            cuda_ctx->mk = nullptr;
            if (mk_enabled && graph_tokens <= mk_max_tokens) {
                if (!cuda_ctx->mk_owned) {
                    cuda_ctx->mk_owned = new ggml_cuda_mk();
                }
                cuda_ctx->mk = cuda_ctx->mk_owned;
                ggml_cuda_mk_begin_graph(cuda_ctx->mk, cgraph);
            }
            const auto written = [&](int first, int last) {
                if (depchain) {
                    units.push_back({first, last});
                }
                if (cuda_ctx->mk && !ggml_cuda_mk_unit_done(cuda_ctx->mk, cgraph, first, last, cuda_ctx->stream())) {
                    GGML_ABORT("%s: the multi-task kernel's tasks and %s ran out of order (GGML_CUDA_MK)", __func__,
                        cgraph->nodes[first]->name);
                }
                // a group that produced the quantization of its output wrote that output only (its other nodes
                // are not computed, though their addresses may cover it)
                for (int k = first; k <= last && k < cgraph->n_nodes && !cuda_ctx->q8_1_reuse.producer; k++) {
                    if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                        ggml_cuda_q8_1_reuse_written(*cuda_ctx, cgraph->nodes[k]);
                    }
                }
                cuda_ctx->q8_1_reuse.producer = nullptr;
                cuda_ctx->q8_1_out.producer = nullptr;
            };
            cuda_ctx->gdn_precommit = false;
            ggml_cuda_gdn_precommit(*cuda_ctx, cgraph);
            ggml_cuda_audit_begin(cuda_ctx, cgraph);
            int side_end = -1;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                ggml_cuda_audit_step(cuda_ctx, cgraph, i);
                // GGML_CUDA_SIDE (trial): the small products of a layer's input and what follows them up to its big
                // product run on a second stream, beside the big products (ggml_cuda_side_group)
                if (side_end >= 0 && i >= side_end) {
                    ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());   // the side's pending tasks, on the side
                    ggml_cuda_mk_side_end(cuda_ctx->mk, cuda_ctx->stream());
                    cuda_ctx->curr_stream_no = 0;
                    side_end = -1;
                }
                if (cuda_ctx->mk && side_end < 0) {
                    ggml_cuda_mk_side_check(cuda_ctx->mk, cgraph, i, cuda_ctx->stream());
                }
                // a gather that the gated delta net, the cached ssm_conv or the indexer reads itself launches nothing (below)
                const bool absorbed_gather = node->op == GGML_OP_GET_ROWS && !ggml_cuda_fusion_disabled() &&
                    (ggml_cuda_gdn_absorbs_gather(cgraph, i) || ggml_cuda_conv_absorbs_gather(cgraph, i) ||
                     ggml_cuda_indexer_absorbs_gather(cgraph, i));
                if (cuda_ctx->mk && !ggml_cuda_is_view_or_noop(node) && !absorbed_gather) {
                    // only a unit that can record its task joins the pending ones, and only if none of the nodes it
                    // will cover (the nodes after it that depend on it) conflicts with them; anything else runs after them
                    // the kind of unit it may start, and the operations its following nodes may have
                    enum { MK_NONE, MK_SELECT, MK_FWHT_SR, MK_ROPE, MK_CONV, MK_GATES, MK_GDN, MK_NORM_GATE, MK_GATHER, MK_FILL, MK_SR_PAD,
                           MK_GR_MEAN, MK_SR_F16 } kind = MK_NONE;
                    int mk_gr_mean_group = 0;
                    if (node->op == GGML_OP_QSA_SELECT) {
                        kind = MK_SELECT;
                    } else if (node->op == GGML_OP_SET_ROWS && ggml_cuda_mk_takes_set_rows_f16(cuda_ctx->mk, node)) {
                        kind = MK_SR_F16;
                    } else if (node->op == GGML_OP_FILL && ggml_cuda_set_rows_padded_match(cgraph, i) > 0) {
                        kind = MK_SR_PAD;
                    } else if (node->op == GGML_OP_GET_ROWS && ggml_cuda_get_rows_mean_match(cgraph, i, &mk_gr_mean_group) > 0) {
                        kind = MK_GR_MEAN;
                    } else if (node->op == GGML_OP_FILL && node->type == GGML_TYPE_F32 &&
                               (i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_CONCAT)) {
                        kind = MK_FILL;   // not the zeros a concat fuses (ggml_cuda_try_fuse)
                    } else if (node->op == GGML_OP_GET_ROWS && node->type == GGML_TYPE_F32 && i + 1 < cgraph->n_nodes &&
                               cgraph->nodes[i + 1]->op == GGML_OP_CPY && cgraph->nodes[i + 1]->type == GGML_TYPE_F16 &&
                               (node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_Q4_0)) {
                        kind = MK_GATHER;
                    } else if (node->op == GGML_OP_MUL_MAT && node->ne[0] == 64 && ggml_cuda_op_mul_mat_use_fwht(node)) {
                        kind = MK_FWHT_SR;
                    } else if (node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                               cgraph->nodes[i + 2]->op == GGML_OP_ROPE) {
                        kind = MK_ROPE;
                    } else if (node->op == GGML_OP_CONCAT && i + 3 < cgraph->n_nodes &&
                               (cgraph->nodes[i + 1]->op == GGML_OP_SSM_CONV || cgraph->nodes[i + 2]->op == GGML_OP_SSM_CONV ||
                                cgraph->nodes[i + 3]->op == GGML_OP_SSM_CONV)) {
                        kind = MK_CONV;
                    } else if (node->op == GGML_OP_ADD && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                               ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SOFTPLUS) {
                        kind = MK_GATES;
                    } else if (node->op == GGML_OP_GATED_DELTA_NET && ggml_cuda_gdn_mk_recordable(node)) {
                        kind = MK_GDN;
                    } else if (node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL) {
                        for (int k = i + 2; k < cgraph->n_nodes && k <= i + 4; k++) {
                            if (cgraph->nodes[k]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[k]) == GGML_UNARY_OP_SIGMOID) {
                                kind = MK_NORM_GATE;
                            }
                        }
                    }
                    const auto allowed = [&](const ggml_tensor * n) {
                        switch (kind) {
                            case MK_FWHT_SR: return n->op == GGML_OP_SET_ROWS;
                            case MK_ROPE:    return n->op == GGML_OP_MUL || n->op == GGML_OP_ROPE || n->op == GGML_OP_MUL_MAT ||
                                                    n->op == GGML_OP_SET_ROWS;
                            case MK_CONV:    return n->op == GGML_OP_CPY || n->op == GGML_OP_SSM_CONV || n->op == GGML_OP_UNARY ||
                                                    n->op == GGML_OP_RMS_NORM || n->op == GGML_OP_SCALE;
                            case MK_GATES:   return n->op == GGML_OP_UNARY || n->op == GGML_OP_MUL;
                            case MK_GDN:     return n->op == GGML_OP_CPY;
                            case MK_NORM_GATE: return n->op == GGML_OP_UNARY || n->op == GGML_OP_MUL;
                            case MK_GATHER:  return n->op == GGML_OP_CPY;
                            case MK_SR_PAD:  return n->op == GGML_OP_CONCAT || n->op == GGML_OP_SET_ROWS;
                            case MK_GR_MEAN: return n->op == GGML_OP_CONT || n->op == GGML_OP_ADD || n->op == GGML_OP_SCALE;
                            default:         return false;
                        }
                    };
                    bool flush = kind == MK_NONE;
                    // the nodes it will cover: the contiguous ones after it that depend on it with an allowed operation
                    // (views on the way); a unit covering more is checked once done (ggml_cuda_mk_unit_done)
                    int unit[13] = { i };
                    int n_unit = 1;
                    for (int k = i + 1; k < cgraph->n_nodes && k <= i + 12 && !flush; k++) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        bool dep = false;
                        for (int j = 0; j < GGML_MAX_SRC && !dep; j++) {
                            for (const ggml_tensor * s = n->src[j]; s && !dep; s = s->view_src) {
                                for (int u = 0; u < n_unit && !dep; u++) {
                                    dep = s == cgraph->nodes[unit[u]];
                                }
                            }
                        }
                        if (!dep || (!ggml_cuda_is_view_or_noop(n) && !allowed(n))) {
                            break;
                        }
                        unit[n_unit++] = k;
                    }
                    // a unit that may chain behind a grid barrier after the pending ones conflicts with them freely
                    // a rope recorded for sure (float rows under 1024, no frequency factors) chains after the indexer key's
                    // tasks: the indexer key's rope into its Q8_0 cache (the attention's ropes follow a projection, which
                    // launched the pending tasks)
                    bool rope_q8 = kind == MK_ROPE && node->ne[0] < 1024;
                    for (int u = 0; u < n_unit && rope_q8; u++) {
                        const ggml_tensor * n = cgraph->nodes[unit[u]];
                        rope_q8 = !(n->op == GGML_OP_ROPE && (n->type != GGML_TYPE_F32 || n->src[2] != nullptr));
                    }
                    const bool chain = ((kind == MK_CONV || kind == MK_GATES || kind == MK_GDN || kind == MK_NORM_GATE) &&
                                        ggml_cuda_mk_chainable(cuda_ctx->mk)) ||
                                       ((kind == MK_SR_PAD || kind == MK_GR_MEAN || rope_q8 || kind == MK_FILL ||
                                         (kind == MK_SELECT && ggml_get_op_params_i32(node, 1) != GGML_QSA_SELECT_DENSE &&
                                          ggml_get_op_params_i32(node, 1) < GGML_QSA_SELECT_POOL_MEMBERS)) &&
                                        ggml_cuda_mk_chainable256(cuda_ctx->mk));
                    flush = flush || (!chain && ggml_cuda_mk_unit_conflicts(cuda_ctx->mk, cgraph, unit, n_unit));
                    if (flush) {
                        ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                    }
                    ggml_cuda_mk_held_check(cuda_ctx->mk, cgraph, unit, n_unit,
                                            kind == MK_FWHT_SR || kind == MK_ROPE || kind == MK_SELECT || kind == MK_FILL, cuda_ctx->stream());
                }
                if (cuda_ctx->mk && side_end < 0 && !is_concurrent_event_active && ggml_cuda_side_enabled()) {
                    const int q = ggml_cuda_side_group(cgraph, i);
                    if (q > i) {
                        ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                        ggml_cuda_mk_side_join(cuda_ctx->mk, cuda_ctx->stream());
                        // stream 2, on a hardware queue of its own (Fred, 18 Dec.; Qwen4 only, see qwen4exp.cpp): with the shared queue
                        // (stream 1, GGML_CUDA_SIDE_OWNQ=0) a Qwen3.8 replay and a Qwen4 IQ4K server (expert cache, -ub 32768, no
                        // draft) hung at the first group (cause not found; not the GDN commit's stream); the step is the same on
                        // both (ISTA IQ3_XXS, DFlash2, 3 pairs: -0.06 to +0.006 ms)
                        static const bool side_ownq = !getenv("GGML_CUDA_SIDE_OWNQ") || atoi(getenv("GGML_CUDA_SIDE_OWNQ")) != 0;
                        const int side_no = side_ownq ? 2 : 1;
                        if (side_ownq && !cuda_ctx->streams[cuda_ctx->device][2]) {
                            ggml_cuda_set_device(cuda_ctx->device);
                            CUDA_CHECK(ggml_cuda_stream_create(&cuda_ctx->streams[cuda_ctx->device][2], cudaStreamNonBlocking, 0, true));
                        }
                        ggml_cuda_mk_side_begin(cuda_ctx->mk, cgraph, i, q, cuda_ctx->stream(), cuda_ctx->stream(cuda_ctx->device, side_no));
                        cuda_ctx->curr_stream_no = side_no;
                        side_end = q;
                    }
                }
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                // the deferred router, before anything but the top-k after it reads its logits
                if (cuda_ctx->router_pending && i != cuda_ctx->router_next && ggml_cuda_router_read(*cuda_ctx, node)) {
                    ggml_cuda_router_flush(*cuda_ctx);
                }
                // GGML_CUDA_MOE4: the whole MoE block in 4 kernels
                {
                    ggml_cuda_moe4_args m4;
                    const int end = cuda_ctx->router_pending ? -1 : ggml_cuda_moe4_match(*cuda_ctx, cgraph, i, m4);
                    if (end > i) {
                        if (cuda_ctx->mk) {
                            ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                        }
                        if (ggml_cuda_moe_kf_ok(m4, cuda_ctx->device)) {
                            ggml_cuda_moe_kf(*cuda_ctx, m4);
                        } else {
                            ggml_cuda_moe4(*cuda_ctx, m4);
                        }
                        written(i, end);
                        i = end;
                        continue;
                    }
                }
                // a MoE router whose top-k the hosted block's entry kernel computes: computed by that kernel too
                if (!cuda_ctx->router_pending && ggml_cuda_router_defer_ok(cgraph, i)) {
                    if (cuda_ctx->mk) {
                        ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                    }
                    cuda_ctx->router_pending = node;
                    cuda_ctx->router_next = i + 1;
                    written(i, i);
                    continue;
                }

                // a deferred top-k, before anything but its hosted block reads its ids or weights
                if (cuda_ctx->topk_pending.logits) {
                    const auto & tp = cuda_ctx->topk_pending;
                    const bool hosted = node->op == GGML_OP_MUL_MAT_ID && node->src[2] == tp.ids_t;
                    const auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
                    bool reads = false;
                    for (int j = 0; j < GGML_MAX_SRC && !reads && !hosted; j++) {
                        const ggml_tensor * src = node->src[j];
                        reads = src && (root(src) == root(tp.ids_t) || root(src) == root(tp.weights_t));
                    }
                    if (reads) {
                        ggml_cuda_topk_moe_pending_flush(*cuda_ctx);
                    }
                }

                // the CPU rows of a hosted MoE block, before a node (or a fusion starting here)
                // reads the block's output. Only the weighting reads it; the fusions that contain it
                // start at it or, with the shared expert's gate, two nodes earlier (sigmoid, gated
                // product, weighting): a window of 3. A wider one would also hold a node that runs
                // before such a fusion (the gate's product) behind the CPU rows.
                constexpr int hosted_read_window = 3;
                // Tried (Oct 22, removed): while the merge waits for the CPU rows, its blocks read into the device's
                // caches the weights of the MUL_MATs that follow (in device memory, not the compute buffer; up to 8
                // ranges, a 4-byte load per 128-byte line, the flag polled between two turns over the grid). On a
                // bench, K2 and K3 of qwen4exp's hc boundary that follows (3.5 MB each, cold): 10.4 -> 4.8 and
                // 12.3 -> 6.6 us at 3 tokens (tests/hcbench/hcwarm.hip); in the model they stay at 7.8 and 10.6 us,
                // even with all 8 MiB read every layer (not understood yet), and the replay is 0.3 - 0.5 % slower.
                for (int k = i; k < std::min(i + hosted_read_window, cgraph->n_nodes); k++) {
                    ggml_cuda_moe_hosted_flush(*cuda_ctx, cgraph->nodes[k]);
                }
                // computed by another kernel (the shared expert's gate, by the hosted MoE block's merge)
                if (cuda_ctx->absorbed.count(node)) {
                    written(i, i);
                    continue;
                }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                // GGML_CUDA_ROUTER_THIN: a prompt's router, and the shared expert's gate moved before it, in one product
                if (node->op == GGML_OP_MUL_MAT && !ggml_cuda_fusion_disabled()) {
                    ggml_tensor * rt_router = nullptr;
                    ggml_tensor * rt_gate   = nullptr;
                    const int rt_skip = ggml_cuda_router_thin_match(*cuda_ctx, cgraph, i, &rt_router, &rt_gate);
                    if (rt_skip >= 0) {
                        if (cuda_ctx->mk) {
                            ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                        }
                        if (ggml_cuda_router_thin_run(*cuda_ctx, cgraph, i + rt_skip, rt_router, rt_gate)) {
                            written(i, i + rt_skip);
                            i += rt_skip;
                            continue;
                        }
                    }
                }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

                // rows written by the host after the launch (qwen4exp's PLE rows): a kernel waits for them
                if (ggml_cuda_host_rows_node(*cuda_ctx, node)) {
                    written(i, i);
                    continue;
                }

                // GGML_CUDA_MOE_RING_PREFILL: a prompt's MoE block of host weights by groups of experts (the scheduler
                // hosts every MoE block of a prompt in that mode); a context without the ring (the MTP draft) keeps its
                // hosted blocks
                if (ggml_cuda_moe_ring_takes(*cuda_ctx, node)) {
                    if (i == cuda_ctx->router_next && cuda_ctx->router_pending) {
                        ggml_cuda_router_flush(*cuda_ctx);   // the block reads the routing
                    }
                    int covered = ggml_cuda_moe_ring_block(*cuda_ctx, cgraph, i);
                    if (covered <= 0) {
                        covered = ggml_cuda_moe_block_grouped_host(*cuda_ctx, cgraph, i);
                    }
                    if (covered > 0) {
                        written(i, i + covered);
                        i += covered;
                        continue;
                    }
                }

                // weights in host memory: the scheduler left a MoE block of the cache on the GPU
                if (node->op == GGML_OP_MUL_MAT_ID && node->src[0]->buffer &&
                        !ggml_backend_buft_is_cuda(node->src[0]->buffer->buft)) {
                    const int covered = ggml_cuda_moe_hosted_block(*cuda_ctx, cgraph, i);
                    if (covered <= 0) {
                        GGML_ABORT("%s: MUL_MAT_ID with host weights outside a hosted MoE block (%s)", __func__, node->name);
                    }
                    written(i, i + covered);
                    i += covered;
                    continue;
                }

                // a recurrent state's gather left to the gated delta net or the cached ssm_conv that reads it, the
                // pooled keys' gather left to the lightning indexer
                // (only with fusions on: the cached ssm_conv that reads the conv state's rows is a fusion)
                if (node->op == GGML_OP_GET_ROWS && !ggml_cuda_fusion_disabled() &&
                        (ggml_cuda_gdn_absorbs_gather(cgraph, i) || ggml_cuda_conv_absorbs_gather(cgraph, i) ||
                         ggml_cuda_indexer_absorbs_gather(cgraph, i))) {
                    cuda_ctx->gdn_gathers.insert(node);
                    continue;
                }

                static const bool moe_grouped = getenv("GGML_CUDA_MOE_GROUPED") && atoi(getenv("GGML_CUDA_MOE_GROUPED")) > 0;
                if (moe_grouped && node->op == GGML_OP_MUL_MAT_ID) {
                    if (i == cuda_ctx->router_next && cuda_ctx->router_pending) {
                        ggml_cuda_router_flush(*cuda_ctx);   // the block reads the routing
                    }
                    const int covered = ggml_cuda_moe_block_grouped(*cuda_ctx, cgraph, i);
                    if (covered > 0) {
                        written(i, i + covered);
                        i += covered;
                        continue;
                    }
                }

                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
                if (i == cuda_ctx->router_next && cuda_ctx->router_pending) {
                    // only the deferred top-k leaves the router pending past the node that reads its logits
                    GGML_ASSERT(nodes_to_skip == 0 || cuda_ctx->topk_pending.logits == cuda_ctx->router_pending->data);
                    if (nodes_to_skip == 0) {
                        ggml_cuda_router_flush(*cuda_ctx);
                    }
                }

                if (nodes_to_skip != 0) {
                    written(i, i + nodes_to_skip);
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                // a producer that writes the F16 image of its result for the cuBLAS products after it
                bool imaged = false;
                if (node->op == GGML_OP_DSV4_HC_PRE && node->src[GGML_SCHED_SCRATCH_SRC] != nullptr) {
                    const ggml_tensor * img_mm = nullptr;
                    const ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i, node, &img_mm, node->ne[0] % 32 == 0);
                    if (img.p) {
                        ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, node, img);
                        ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
                        imaged = true;
                    }
                }
                GGML_ASSERT(!(node->op == GGML_OP_SSM_CONV && (node->flags & GGML_TENSOR_FLAG_ROW_TAIL)) &&
                            "a conv whose output has a row tail, outside the cached conv that writes it");
                if ((node->flags & (GGML_TENSOR_FLAG_ELIDED | GGML_TENSOR_FLAG_HALF)) && !ggml_cuda_elided_rescued(cuda_ctx, node)) {
                    ggml_cuda_elided_rescue(cuda_ctx, cgraph, i);
                }
                bool ok = imaged || ggml_cuda_compute_forward(*cuda_ctx, node);
                written(i, i);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            if (side_end >= 0) {
                ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                ggml_cuda_mk_side_end(cuda_ctx->mk, cuda_ctx->stream());
                cuda_ctx->curr_stream_no = 0;
            }
            if (cuda_ctx->mk) {
                ggml_cuda_mk_side_join(cuda_ctx->mk, cuda_ctx->stream());
                ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                ggml_cuda_mk_held_launch(cuda_ctx->mk, cuda_ctx->stream());
                cuda_ctx->mk = nullptr;
            }
            ggml_cuda_moe_hosted_flush(*cuda_ctx, nullptr);
            ggml_cuda_topk_moe_pending_flush(*cuda_ctx);
            ggml_cuda_router_flush(*cuda_ctx);
            ggml_cuda_qwen4_hc_chain_end();   // a K1K2 whose chained K3 never came: its flag lowered inside this graph
            ggml_cuda_audit_step(cuda_ctx, cgraph, cgraph->n_nodes);
            if (depchain) {
                ggml_cuda_depchain_report(cgraph, units);
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph->split_wait = cuda_ctx->split_wait_captured;
            ggml_cuda_moe_split_capture_end(cuda_ctx->device, graph);
            ggml_cuda_moe_hosted_capture_end(graph);
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        const auto no_memory = [](ggml_cuda_graph * graph) {
            CUDA_CHECK(cudaGraphDestroy(graph->graph));
            graph->graph = nullptr;
            graph->no_memory = true;
            return false;
        };
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            if (!ggml_cuda_graph_instantiate(cuda_ctx, graph)) {
                return no_memory(graph);
            }
#if defined(GGML_USE_HIP)
            graph->ao_sig = g_ggml_cuda_ao_sig;
#endif // defined(GGML_USE_HIP)
        }
        if (cuda_graph_update_required) { // Update graph executable
            if (!ggml_cuda_graph_update_executable(cuda_ctx, graph_key)) {
                return no_memory(graph);
            }
        }
        // Launch graph (EXPERT SPLIT: the other cards' graphs recorded with it first)
        ggml_cuda_moe_split_graph_launch(cuda_ctx->device, graph);
        // its hosted MoE blocks served by the server thread (before the launch: it may itself wait for the device)
        ggml_cuda_moe_hosted_graph_launch(graph);
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
        cuda_ctx->split_wait_queued |= graph->split_wait;
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
    return true;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// routed experts in KF4: tiles for the layers MOE4 takes in this graph, rows for the others (moe-kf.cu), outside any capture. Looked at once per graph:
// the graphs of every step length are kept, and walking one for its blocks takes ~0.9 ms of host time with the card idle
static void ggml_cuda_moe_kf_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    static std::vector<uint64_t> seen;   // the graphs whose layers all have the form they read
    if (cgraph->uid != 0 && std::find(seen.begin(), seen.end(), cgraph->uid) != seen.end()) {
        return;
    }
    bool changed = false;
    static int waits = 0;   // the passes that found iq experts not served yet
    bool wait = false;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_MUL_MAT && strncmp(n->name, "ffn_moe_logits-", 15) == 0) {
            ggml_cuda_moe4_args a;
            const int end = ggml_cuda_moe4_match(ctx, cgraph, i, a);
            if (end > i && ggml_cuda_moe_kf_ok(a, ctx.device)) {
                changed |= ggml_cuda_moe_kf_tiles(ctx, a);
                i = end;
            }
        } else if (n->op == GGML_OP_MUL_MAT_ID && strncmp(n->name, "ffn_moe_down-", 13) == 0 && n->ne[2] > 0 && n->ne[2] <= 8 && ggml_cuda_moe_kf_iq(n->src[0]->type, n->src[0]->type, ctx.device)) {
            wait = true;   // reached: its block was not taken
        } else if (n->op == GGML_OP_MUL_MAT_ID && n->src[0]->type == GGML_TYPE_KF4 && !ggml_is_empty(n)) {   // no row: a prompt batch's last layer
            changed |= ggml_cuda_moe_kf_rows(ctx, n->src[0]->data);
        }
    }
    if (changed || seen.size() >= 256) {
        seen.clear();   // a layer changed form: the other graphs may read the former one
    }
    if (cgraph->uid != 0 && !(wait && waits++ < 64)) {
        seen.push_back(cgraph->uid);
    }
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

#if defined(USE_CUDA_GRAPH) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool cut_on = !getenv("GGML_CUDA_GRAPH_CUT") || atoi(getenv("GGML_CUDA_GRAPH_CUT")) != 0;
    if (cut_on && cgraph->uid != 0 && !(cgraph->uid & GGML_CUDA_PART_UID) && cgraph->n_nodes > 500) {
        if (!cuda_ctx->graph_parts) {
            cuda_ctx->graph_parts = std::make_shared<ggml_cuda_graph_parts>();
        }
        auto & ps = *std::static_pointer_cast<ggml_cuda_graph_parts>(cuda_ctx->graph_parts);
        auto it = ps.graphs.find(cgraph->uid);
        if (it == ps.graphs.end()) {
            int cut = 0;
            for (int i = cgraph->n_nodes - 2; i >= 500 && i > cgraph->n_nodes - 1000 && cut == 0; i--) {
                const ggml_tensor * n = cgraph->nodes[i];
                if (n->op == GGML_OP_MUL_MAT && n->ne[1] <= 64 && strcmp(n->name, "result_output") == 0) {
                    cut = i;
                }
            }
            std::array<uint64_t, 3> e = { (uint64_t) cut, 0, 0 };
            if (cut > 0) {
                const ggml_cgraph a = ggml_graph_view(cgraph, 0, cut), b = ggml_graph_view(cgraph, cut, cgraph->n_nodes);
                e[1] = ggml_cuda_graph_part(cuda_ctx, ps, &a);
                e[2] = ggml_cuda_graph_part(cuda_ctx, ps, &b);
            }
            if (ps.graphs.size() >= 1024) {
                ps.graphs.clear();
            }
            it = ps.graphs.emplace(cgraph->uid, e).first;
        }
        if (it->second[0] > 0) {
            const auto e = it->second;
            ggml_cgraph a = ggml_graph_view(cgraph, 0, (int) e[0]), b = ggml_graph_view(cgraph, (int) e[0], cgraph->n_nodes);
            a.uid = e[1];
            b.uid = e[2];
            const ggml_status st = ggml_backend_cuda_graph_compute(backend, &a);
            return st == GGML_STATUS_SUCCESS ? ggml_backend_cuda_graph_compute(backend, &b) : st;
        }
    }
#endif

    ggml_cuda_set_device(cuda_ctx->device);

    // a graph with a gated delta net after the deferred commits made apart (ggml_cuda_gdn_commit_async): it waits for
    // them, outside any capture
    ggml_cuda_gdn_commit_join(cuda_ctx->device, cuda_ctx->stream(), cgraph);

    ggml_cuda_hc_tiles_prepare(cuda_ctx->device, cuda_ctx->stream());   // GGML_CUDA_HC_TILES: the copies, once
    ggml_cuda_moe_kf_prepare(*cuda_ctx, cgraph);
    ggml_cuda_moe_tab_rewarm(cuda_ctx->device, cgraph);
    ggml_cuda_moe_tab_upload(cuda_ctx->device, cuda_ctx->stream());

    // the q8_1 reuse buffer (ggml_cuda_q8_1_reuse): allocated here, never inside a graph capture;
    // 1 MiB holds the activations of up to 64 rows of 10240 (larger ones are not reused)
    if (!cuda_ctx->q8_1_reuse.buf) {
        const size_t size = GGML_CUDA_Q8_1_REUSE_BYTES;
        if (cudaMalloc((void **) &cuda_ctx->q8_1_reuse.buf, size) == cudaSuccess &&
                cudaMalloc((void **) &cuda_ctx->q8_1_out.buf, size) == cudaSuccess &&
                cudaMalloc((void **) &cuda_ctx->q8_1_out.count, size / sizeof(block_q8_1) * sizeof(unsigned)) == cudaSuccess &&
                ggml_cuda_memset_now(cuda_ctx->q8_1_out.count, 0, size / sizeof(block_q8_1) * sizeof(unsigned)) == cudaSuccess) {
            cuda_ctx->q8_1_reuse.size = size;
        } else {
            (void) cudaGetLastError();
            cuda_ctx->q8_1_reuse.buf = nullptr;
        }
    }

    ggml_cuda_q4g_tiles_residual_prepare(*cuda_ctx);   // its buffer, never inside a graph capture

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    // GGML_CUDA_HEAD_TILES: a weight was put in tiles since the last graph: the captured ones read rows there
    if (const uint64_t e = ggml_cuda_head_tiles_epoch(); e != cuda_ctx->head_tiles_epoch) {
        cuda_ctx->head_tiles_epoch = e;
        cuda_ctx->cuda_graphs.clear();
    }

    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        // a graph llama.cpp reused (same uid as the one captured) was found compatible then: its ~7000 nodes are not
        // walked again (~150 us of host time per verification step on an EPYC 7542, the GPU idle meanwhile)
        const bool same_graph = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = same_graph ? ggml_cuda_graph_chunk_ok(*cuda_ctx, cgraph) : ggml_cuda_graph_check_compability(*cuda_ctx, cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                // GGML_CUDA_GRAPH_RECAPTURE=0: a graph whose properties changed runs kernel by kernel, then is captured at its next call:
                // two slow steps every 256 cells of the KV (the views' length). By default it is captured at once; a second change in
                // a row goes back to the warm-up
                static const bool recapture = !getenv("GGML_CUDA_GRAPH_RECAPTURE") || atoi(getenv("GGML_CUDA_GRAPH_RECAPTURE")) != 0;
                if (properties_changed && recapture && !graph->changed_last) {
                    graph->changed_last = true;
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                } else if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->changed_last = false;
                    graph->warmup_complete = false;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                } else {
                    graph->changed_last = false;
                    use_cuda_graph = true;
                    // a weight placed in tiles since the capture (GGML_CUDA_Q4G_TILES): the graph may read its rows
                    cuda_graph_update_required = graph->instance == nullptr || graph->q4g_epoch != ggml_cuda_q4g_tiles_epoch();
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
        cuda_ctx->cuda_graph(graph_key)->q4g_epoch = ggml_cuda_q4g_tiles_epoch();
        ggml_cuda_moe_split_capture_begin(cuda_ctx->device, cuda_ctx->cuda_graph(graph_key));
        ggml_cuda_moe_hosted_capture_begin(cuda_ctx->cuda_graph(graph_key));
    }

    if (!ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key)) {
        GGML_LOG_WARN("%s: no memory for a captured graph (%d nodes), it runs kernel by kernel\n", __func__, cgraph->n_nodes);
        ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, false, false, graph_key);
    }

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

// the scratch ggml_cuda_mul_mat(_id) takes for dst instead of pool memory, 0 if none; key: what it then
// holds (equal keys: nodes that can share the content, mmq's quantized activation)
static size_t ggml_cuda_mul_mat_scratch_size(const ggml_tensor * dst, int device, int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY]) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int cc = ggml_cuda_info().devices[device].cc;
    if (dst->op == GGML_OP_MUL_MAT_ID) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
            return 0;
        }
        if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE &&
                (ggml_is_quantized(src0->type) ? dst->ne[2] <= ggml_cuda_mmid_mmvq_max(src0->type, cc) : GGML_CUDA_CC_IS_AMD(cc))) {
            return 0;
        }
        if (!ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/ src0->ne[2])) {
            return 0;
        }
        return ggml_cuda_mmq_scratch_size(dst, cc, key);
    }
    switch (ggml_cuda_mul_mat_get_path(src0, src1, dst, device)) {
        case GGML_CUDA_MM_MMQ:
            return ggml_cuda_mmq_scratch_size(dst, cc, key);
        case GGML_CUDA_MM_MMVQ: {
            // the quantized activation, when the q8_1 reuse buffer cannot hold it (prompt batches of the
            // MTP draft's 3D products); nothing to share
            const size_t need = ggml_nrows(src1) * GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING) * sizeof(block_q8_1)/QK8_1;
            if (need <= GGML_CUDA_Q8_1_REUSE_BYTES) {
                return 0;
            }
            for (int i = 0; i < GGML_CUDA_MMQ_SCRATCH_KEY; i++) {
                key[i] = 0;
            }
            key[0] = -(int64_t) (intptr_t) dst;
            return need;
        }
        case GGML_CUDA_MM_CUBLAS: {
            // the products converting the same activation the same way share one scratch (its image at offset 0)
            const ggml_type compute_type = ggml_cuda_cublas_compute_type(src0, src1, dst, cc);
            ggml_cuda_cublas_src1_key(src1, dst, compute_type, key);
            // the FP16 product in its place (BF16 weights of a prompt batch: the MoE router, the indexer's keys) decodes
            // its weight into the scratch and converts nothing else: the weight's size (2.5 MiB for the router, against
            // 192 at 32 768 tokens). GGML_CUDA_DENSE_F16_SCRATCH_SMALL=0: the hipBLAS layout
            static const bool small = !getenv("GGML_CUDA_DENSE_F16_SCRATCH_SMALL") || atoi(getenv("GGML_CUDA_DENSE_F16_SCRATCH_SMALL")) != 0;
            if (small && ggml_cuda_dense_f16_applies(cc, src0, src1, dst)) {
                return GGML_PAD((size_t) src0->ne[0] * (size_t) src0->ne[1] * sizeof(uint16_t), 256);
            }
            return ggml_cuda_cublas_scratch_get_layout(src0, src1, dst, compute_type, cc).size;
        }
        default:
            return 0;
    }
}

// The temporary memory of the matrix products (mmq's and mmvq's quantized activation, mmq's expert ids,
// cuBLAS's conversions), of the radix top-k and of flash attention comes from the compute buffer: the scheduler counts it in the reservation, where the pool
// kept the largest request of each size for good (~380 MiB at 8192-token ubatches). Consecutive mmq
// nodes that quantize the same activation the same way (q/k/v, gate and up, hc down and inject) share
// one scratch, filled by the first: as long as no node in between writes over that activation. The sharing continues
// into a graph that continues the previous one (params->continues: the scheduler's next split on this backend).
size_t ggml_cuda_moe_down_rows_gate_scratch(const ggml_tensor * gate, const ggml_tensor * down, int cc);   // mmq.cu
bool ggml_cuda_moe_block_outputs_elided(const ggml_tensor * down, int cc);                                 // mmq.cu

// The nodes of a hyper-connection write and the next read's norm and inject from the SCALE at i, as the producer kernel
// takes them (ggml_cuda_hc_producer_match), without its tests on the placement, not known when the graph is planned
static bool ggml_cuda_hc_producer_pattern(const ggml_cgraph * cgraph, const int i, int * k_mm) {
    if (i < 0 || i + 6 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * post = cgraph->nodes[i + 3], * rms = cgraph->nodes[i + 4], * mul = cgraph->nodes[i + 5];
    if (cgraph->nodes[i]->op != GGML_OP_SCALE || cgraph->nodes[i + 1]->op != GGML_OP_UNARY || cgraph->nodes[i + 2]->op != GGML_OP_SCALE ||
            post->op != GGML_OP_DSV4_HC_POST || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms->src[0] != post ||
            mul->src[0] != rms || mul->src[1] == rms || !post->src[1] || post->src[1]->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(post->src[1], post)) {
        return false;
    }
    int k = i + 6;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    const ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (!mm || mm->op != GGML_OP_MUL_MAT || mm->ne[1] <= 8 || mm->src[0]->ne[1] != 4 || ggml_get_op_params_i32(mm, 3) != GGML_PREC_DEFAULT ||
            !mm->src[1] || mm->src[1]->view_src != mul || !ggml_cuda_rms_norm_mul_inject_supported(rms, mul, mm) ||
            !ggml_cuda_dsv4_hc_post_norm_supported(post, mul)) {
        return false;
    }
    *k_mm = k;
    return true;
}

static ggml_tensor * ggml_cuda_hc_gate_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i);

// whether the readers of the normalized streams `mul` from `first` on are, as far as the plan can tell, those that leave
// them unwritten (ggml_cuda_hc_xn_lazy_ok): the inject at k_inject, batched Q8_0 products, and one mix, which its gate's
// kernel takes
static bool ggml_cuda_hc_mix_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int first,
        const int k_inject, const ggml_tensor * mul) {
    bool mixed = false;
    for (int j = first, end = ggml_cuda_readers_end(cgraph, mul); j < end; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        bool reads = false;
        for (int s = 0; s < GGML_SCHED_ALIAS_SRC; s++) {
            reads = reads || (n->src[s] && (n->src[s] == mul || n->src[s]->view_src == mul));
        }
        if (j == k_inject || ggml_cuda_is_view_or_noop(n) || !reads) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0]->type == GGML_TYPE_Q8_0 && n->ne[1] > 8) {
            continue;
        }
        // a BF16 down that reads the FP16 image (the only product then, ggml_cuda_hc_bf16_down)
        if (n->op == GGML_OP_MUL_MAT && n->src[0]->type == GGML_TYPE_BF16 && n == ggml_cuda_hc_bf16_down(cuda_ctx, cgraph, first, mul, k_inject)) {
            continue;
        }
        if (n->op != GGML_OP_DSV4_HC_PRE || mixed) {
            return false;
        }
        const ggml_tensor * gate = n->src[1] ? n->src[1]->view_src : nullptr;
        bool found = false;
        for (int g = j - 1; g >= std::max(first, j - 4) && !found; g--) {
            found = cgraph->nodes[g] == gate && ggml_cuda_hc_gate_planned(cuda_ctx, cgraph, g) == n;
        }
        if (!found) {
            return false;
        }
        mixed = true;
    }
    return mixed;
}

// The normalized streams of a hyper-connection read (the RMS_NORM at i and the MUL in its place, 1 280 MiB at 32 768
// tokens) that their producer will leave unwritten: the norm's scales and the FP16 image of the down product are all
// their memory holds (ggml_cuda_hc_down16), half of it and the scales are reserved (GGML_TENSOR_FLAG_HALF on both).
// GGML_CUDA_HC_XN_HALF=0: all of it
static bool ggml_cuda_hc_xn_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i,
        const bool with_scratch = true) {
    static const bool on = (!getenv("GGML_CUDA_HC_XN_HALF") || atoi(getenv("GGML_CUDA_HC_XN_HALF")) != 0) &&
                           (!getenv("GGML_CUDA_HC_XN_LAZY") || atoi(getenv("GGML_CUDA_HC_XN_LAZY")) != 0);
    if (!on || ggml_cuda_fusion_disabled() || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * rms = cgraph->nodes[i], * mul = cgraph->nodes[i + 1];
    if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || mul->src[0] != rms || mul->src[1] == rms || rms->type != GGML_TYPE_F32 ||
            rms->ne[1] != 4 || rms->ne[2] <= 256 || rms->ne[3] != 1 || !ggml_are_same_shape(rms, mul) || !ggml_is_contiguous(mul) ||
            rms->view_src || mul->view_src || ((rms->flags | mul->flags) & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_ALIAS))) {
        return false;
    }
    int k = i + 2;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    // the q8_1 image is written in the norm's scratch; a BF16 down's FP16 image needs none
    if (with_scratch && rms->src[GGML_SCHED_SCRATCH_SRC] == nullptr && !ggml_cuda_hc_bf16_down(cuda_ctx, cgraph, i + 2, mul, k)) {
        return false;
    }
    const ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (!mm || mm->op != GGML_OP_MUL_MAT || mm->ne[1] <= 8 || mm->src[0]->ne[1] != 4 || ggml_get_op_params_i32(mm, 3) != GGML_PREC_DEFAULT ||
            !mm->src[1] || mm->src[1]->view_src != mul || !ggml_cuda_rms_norm_mul_inject_supported(rms, mul, mm)) {
        return false;
    }
    // the norm's own readers: the MUL only
    for (int j = i + 2, end = ggml_cuda_readers_end(cgraph, rms); j < end; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->view_src == rms) {
            return false;
        }
        for (int s = 0; s < GGML_SCHED_ALIAS_SRC; s++) {
            if (n->src[s] == rms) {
                return false;
            }
        }
    }
    return ggml_cuda_hc_mix_planned(cuda_ctx, cgraph, i + 2, k, mul);
}

// The scratch of the products of such streams (the RMS_NORM at i): their one batched product (the down) will read the FP16
// image in the streams' memory and decode its weight into the scratch (ggml_cuda_hc_down16), the q8_1 image (360 MiB at
// 32 768 tokens) is not written: the FP16 weight only is reserved (6 MiB), 0 if not so. GGML_CUDA_HC_SCRATCH_SMALL=0: the
// q8_1 image's size
static size_t ggml_cuda_hc_down16_planned_scratch(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = (!getenv("GGML_CUDA_HC_SCRATCH_SMALL") || atoi(getenv("GGML_CUDA_HC_SCRATCH_SMALL")) != 0) &&
                           (!getenv("GGML_CUDA_HC_DOWN16") || atoi(getenv("GGML_CUDA_HC_DOWN16")) != 0);
    if (!on || i < 0 || !ggml_cuda_hc_xn_planned(cuda_ctx, cgraph, i, false)) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    int k_inject = i + 2;
    while (k_inject < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k_inject])) {
        k_inject++;
    }
    const ggml_tensor * down = nullptr;
    for (int k = i + 2, end = ggml_cuda_readers_end(cgraph, mul); k < end; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (k == k_inject || ggml_cuda_is_view_or_noop(n) || n->op != GGML_OP_MUL_MAT || !n->src[1] || n->src[1]->view_src != mul) {
            continue;
        }
        if (down) {
            return 0;
        }
        down = n;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!down || !ggml_cuda_dense_f16_image_applies(cc, down->src[0], down->src[1], down) ||
            down->src[1]->view_offs != 0 || ggml_nelements(down->src[1]) != ggml_nelements(mul)) {
        return 0;
    }
    return GGML_PAD((size_t) down->src[0]->ne[0] * (size_t) down->src[0]->ne[1] * sizeof(uint16_t), 256);
}

// The combined streams of a hyper-connection write (DSV4_HC_POST at i + 3, 1 280 MiB at 32 768 tokens) that the producer
// kernel will write as FP16 in the first half of their memory (ggml_cuda_hc_res16_ok, as far as the plan can tell): that
// half only is reserved (GGML_TENSOR_FLAG_HALF). GGML_CUDA_HC_RES_HALF=0: all of it
static bool ggml_cuda_hc_res16_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = (!getenv("GGML_CUDA_HC_RES_HALF") || atoi(getenv("GGML_CUDA_HC_RES_HALF")) != 0) &&
                           (!getenv("GGML_CUDA_HC_RES16") || atoi(getenv("GGML_CUDA_HC_RES16")) != 0) &&
                           (!getenv("GGML_CUDA_HC_XN_LAZY") || atoi(getenv("GGML_CUDA_HC_XN_LAZY")) != 0);
    int k = -1;
    if (!on || ggml_cuda_fusion_disabled() || !ggml_cuda_hc_producer_pattern(cgraph, i, &k)) {
        return false;
    }
    // GGML_CUDA_HC_RES_HALF_LOG=1: why a site's streams are reserved in full
    static const bool why = getenv("GGML_CUDA_HC_RES_HALF_LOG") != nullptr;
    const auto no = [&](const char * reason, const ggml_tensor * t) {
        if (why && cgraph->nodes[i + 3]->ne[2] > 256) {
            GGML_LOG_INFO("hc streams %s reserved in full: %s (%s %s)\n", cgraph->nodes[i + 3]->name, reason,
                    t ? ggml_op_name(t->op) : "-", t ? t->name : "-");
        }
        return false;
    };
    const ggml_tensor * post = cgraph->nodes[i + 3], * mul = cgraph->nodes[i + 5];
    if (post->ne[1] != 4 || post->ne[2] <= 256 || post->type != GGML_TYPE_F32 || !ggml_is_contiguous(post) || post->view_src ||
            (post->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (cgraph->nodes[i + 4]->src[GGML_SCHED_SCRATCH_SRC] == nullptr && !ggml_cuda_hc_bf16_down(cuda_ctx, cgraph, i + 6, mul, k))) {
        return no("its shape, an output or no scratch", post);
    }
    const auto reads = [](const ggml_tensor * n, const ggml_tensor * t) {
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (j != GGML_SCHED_SCRATCH_SRC && n->src[j] && (n->src[j] == t || n->src[j]->view_src == t)) {
                return true;
            }
        }
        return false;
    };
    // the streams' readers: the norm, then the next write as its residual, which the same kernel takes
    bool next = false;
    for (int j = i + 5, end = ggml_cuda_readers_end(cgraph, post); j < end; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->view_src == post) {
            return no("a view of them", n);
        }
        if (!reads(n, post)) {
            continue;
        }
        int k2 = -1;
        if (next || n->op != GGML_OP_DSV4_HC_POST || n->src[1] != post || n->src[0] == post || !ggml_cuda_hc_producer_pattern(cgraph, j - 3, &k2)) {
            return no("another reader", n);
        }
        next = true;
    }
    if (!ggml_cuda_hc_mix_planned(cuda_ctx, cgraph, i + 6, k, mul)) {
        return no("the normalized streams' readers", mul);
    }
    const bool mixed = true;
    return next && mixed ? true : no(next ? "no mix" : "no next write", nullptr);
}

// The gate product of a hyper-connection read (qwen4exp, W_up lo, [4 n_embd, T]: 1 280 MiB at 32 768 tokens) when the
// gate + mix kernel takes it (ggml_cuda_hc_upmix_match without its tests on the placement, which is not known yet): no
// kernel writes it, the gate stays in the accumulators. Its mix, or nullptr. GGML_CUDA_HC_GATE_ELIDE=0: allocated
static ggml_tensor * ggml_cuda_hc_gate_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (ggml_cuda_fusion_disabled() || node->op != GGML_OP_MUL_MAT || (node->flags & GGML_TENSOR_FLAG_OUTPUT) || i + 2 >= cgraph->n_nodes) {
        return nullptr;
    }
    int k = i + 1;
    while (k < cgraph->n_nodes && k < i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    ggml_tensor * pre = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (!pre || pre->op != GGML_OP_DSV4_HC_PRE || k == i + 1 || !pre->src[1] || pre->src[1]->view_src != node ||
            !ggml_cuda_hc_upmix_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, node, pre)) {
        return nullptr;
    }
    int nodes[4];
    enum ggml_op ops[4];
    int n = 0;
    for (int j = i; j <= k; j++) {
        nodes[n] = j;
        ops[n++] = cgraph->nodes[j]->op;
    }
    return ggml_can_fuse_subgraph_ext(cgraph, nodes, n, ops, &k, 1) ? pre : nullptr;
}

static ggml_tensor * ggml_cuda_hc_gate_unwritten(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = !getenv("GGML_CUDA_HC_GATE_ELIDE") || atoi(getenv("GGML_CUDA_HC_GATE_ELIDE")) != 0;
    return on ? ggml_cuda_hc_gate_planned(cuda_ctx, cgraph, i) : nullptr;
}

static void ggml_cuda_add_mmq_scratch(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph,
        ggml_backend_graph_optimize_params * params) {
    if (params->add_scratch == nullptr) {
        return;
    }
    const auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };

    std::vector<ggml_tensor *> group;
    int64_t group_key[GGML_CUDA_MMQ_SCRATCH_KEY];
    size_t  group_size = 0;
    const ggml_tensor * group_src1 = nullptr;
    // the previous graph's last group, still usable by this graph's first nodes
    bool carry = params->continues && cuda_ctx->mmq_carry_scratch != nullptr;
    if (params->continues) {
        cuda_ctx->mmq_continues.insert(cgraph);
    } else {
        cuda_ctx->mmq_continues.erase(cgraph);
    }
    // the producer of a cuBLAS group's activation that can write its F16 image (ggml_cuda_f16_image_target): a fused
    // RMS_NORM + MUL right before; it takes the group's scratch as its own source, so that ggml-alloc keeps it from it on
    std::unordered_map<const ggml_tensor *, int> node_pos;
    if (ggml_cuda_f16_image_enabled()) {
        for (int i = 0; i < cgraph->n_nodes; i++) {
            node_pos[cgraph->nodes[i]] = i;
        }
    }
    // or the hyper-connections' DSV4_HC_PRE; no further than the run-time search looks (ggml_cuda_f16_image_target),
    // and no MoE block or attention in between (the scratch would be live over their peak)
    const auto image_producer = [&](const ggml_tensor * first) -> ggml_tensor * {
        const bool r8 = !node_pos.empty() && group_src1 != nullptr && ggml_cuda_dense_prompt_takes(cuda_ctx->device, first);   // the gated norm only
        if (node_pos.empty() || group_src1 == nullptr || (!r8 && !ggml_cuda_f16_image_product(first, group_src1, cuda_ctx->device))) {
            return nullptr;
        }
        const auto it = node_pos.find(group_src1);
        const auto it_first = node_pos.find(first);
        if (it == node_pos.end() || it_first == node_pos.end() || it->second < 1) {
            return nullptr;
        }
        ggml_tensor * producer = nullptr;
        int           p_pos    = -1;
        if (group_src1->op == GGML_OP_MUL) {
            ggml_tensor * norm = cgraph->nodes[it->second - 1];
            if (!r8 && norm->op == GGML_OP_RMS_NORM && (group_src1->src[0] == norm || group_src1->src[1] == norm)) {
                producer = norm;
                p_pos    = it->second - 1;
            }
            // rms_norm(x) * w * sigmoid(gate) (the GDN's gated norm, one kernel): the RMS_NORM under the MUL by w
            for (int k = 0; k < 2 && producer == nullptr; k++) {
                const ggml_tensor * mul_w = group_src1->src[k];
                const ggml_tensor * sig   = group_src1->src[1 - k];
                if (mul_w && sig && mul_w->op == GGML_OP_MUL && sig->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID) {
                    for (int l = 0; l < 2 && producer == nullptr; l++) {
                        ggml_tensor * norm = mul_w->src[l];
                        const auto itn = norm ? node_pos.find(norm) : node_pos.end();
                        if (itn != node_pos.end() && norm->op == GGML_OP_RMS_NORM && it->second - itn->second <= 8) {
                            producer = norm;
                            p_pos    = itn->second;
                        }
                    }
                }
            }
        } else if (!r8 && group_src1->op == GGML_OP_DSV4_HC_PRE) {
            producer = cgraph->nodes[it->second];
            p_pos    = it->second;
        }
        if (producer == nullptr || producer->src[GGML_SCHED_SCRATCH_SRC] != nullptr || it_first->second - p_pos > 16) {
            return nullptr;
        }
        for (int k = p_pos + 1; k < it_first->second; k++) {
            const ggml_op op = cgraph->nodes[k]->op;
            if (op == GGML_OP_MUL_MAT_ID || op == GGML_OP_FLASH_ATTN_EXT || op == GGML_OP_GATED_DELTA_NET) {
                return nullptr;
            }
        }
        return producer;
    };
    const auto flush = [&]() {
        if (!group.empty()) {
            if (ggml_tensor * producer = image_producer(group[0])) {
                group.push_back(producer);
            }
            params->add_scratch(params->user_data, group.data(), (int) group.size(), group_size);
            group.clear();
        }
    };

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY];
        size_t  need = 0;
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr) {
            // nothing for a product of no rows (the last layer's of a batch with no output: 6.2 and 12.5 MiB reserved)
            need = ggml_nelements(node) == 0 ? 0 : ggml_cuda_mul_mat_scratch_size(node, cuda_ctx->device, key);
            // the gate of a prompt's MoE block whose summed down computes its rows apart: its scratch holds some of them
            for (int k = i + 1; need > 0 && node->op == GGML_OP_MUL_MAT_ID && k < cgraph->n_nodes && k <= i + 8; k++) {
                need = std::max(need, ggml_cuda_moe_down_rows_gate_scratch(node, cgraph->nodes[k], ggml_cuda_info().devices[cuda_ctx->device].cc));
            }
            // the gate of a hyper-connection read its mix's kernel takes: not allocated (GGML_TENSOR_FLAG_ELIDED), and its
            // scratch is the kernel's (lo as FP16), not the quantized activation of a product that does not run
            // the products of hyper-connection streams left unwritten, whose down reads an FP16 image: its weight only
            if (node->op == GGML_OP_MUL_MAT && need > 0 && node->src[1] && node->src[1]->view_src &&
                    node->src[1]->view_src->op == GGML_OP_MUL) {
                for (int j = i - 1; j >= 1 && j >= i - 16; j--) {
                    if (cgraph->nodes[j] == node->src[1]->view_src) {
                        const size_t small = ggml_cuda_hc_down16_planned_scratch(cuda_ctx, cgraph, j - 1);
                        if (small > 0 && small < need) {
                            need = small;
                        }
                        break;
                    }
                }
            }
            if (node->op == GGML_OP_MUL_MAT) {
                if (const ggml_tensor * pre = ggml_cuda_hc_gate_unwritten(cuda_ctx, cgraph, i)) {
                    node->flags |= GGML_TENSOR_FLAG_ELIDED;
                    // lo as FP16 when the kernel reads it so, else none (2 MiB a layer never written at 4096 tokens)
                    const size_t lo16 = ggml_cuda_hc_upmix_scratch_size(node, pre);
                    need = lo16 > 0 ? GGML_PAD(lo16, 256) : 0;
                    for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                        key[k] = 0;
                    }
                    key[0] = -(int64_t) (intptr_t) node;
                } else {
                    node->flags &= ~GGML_TENSOR_FLAG_ELIDED;
                }
            }
        } else if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr) {
            ggml_cuda_set_device(cuda_ctx->device);
            need = ggml_cuda_flash_attn_ext_scratch_size(*cuda_ctx, node);
            for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                key[k] = 0;
            }
            key[0] = -(int64_t) (intptr_t) node;
        } else if (node->op == GGML_OP_QSA_DECODE && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr) {
            ggml_cuda_set_device(cuda_ctx->device);
            need = ggml_cuda_qsa_decode_scratch_size(*cuda_ctx, node);
            for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                key[k] = 0;
            }
            key[0] = -(int64_t) (intptr_t) node;
        } else if (node->op == GGML_OP_TOP_K && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr) {
            need = ggml_cuda_top_k_scratch_size(node);
            for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                key[k] = 0;
            }
            key[0] = -(int64_t) (intptr_t) node;
        } else if (node->op == GGML_OP_LIGHTNING_INDEXER && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr &&
                   ggml_cuda_lightning_indexer_scratch_size(node) > 0) {
            // the fused top-k's candidates: its own, as the delta rule's below
            need = ggml_cuda_lightning_indexer_scratch_size(node);
            for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                key[k] = 0;
            }
            key[0] = -(int64_t) (intptr_t) node;
            if (!group.empty()) {
                params->add_scratch(params->user_data, &node, 1, need);
                continue;
            }
        } else if (node->op == GGML_OP_GATED_DELTA_NET && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr &&
                   ggml_cuda_gdn_wmma_usable(node)) {
            need = ggml_cuda_gdn_wmma_scratch_size(node->src[2]->ne[2], node->src[2]->ne[1]);
            for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                key[k] = 0;
            }
            key[0] = -(int64_t) (intptr_t) node;
            // its scratch is its own and it writes no product's activation: the open group goes on past it (qwen4exp's
            // z, the gated norm's projection computed after the delta rule, reads the activation qkv quantized)
            if (need > 0 && !group.empty()) {
                params->add_scratch(params->user_data, &node, 1, need);
                continue;
            }
        }
        if (need > 0 && carry && group.empty() && need <= cuda_ctx->mmq_carry_size &&
                memcmp(key, cuda_ctx->mmq_carry_key, sizeof(key)) == 0) {
            node->src[GGML_SCHED_SCRATCH_SRC] = cuda_ctx->mmq_carry_scratch;
            continue;
        }
        if (need > 0) {
            carry = false;
        } else if (carry && cuda_ctx->mmq_carry_src1 && !ggml_cuda_is_view_or_noop(node) && root(node) == cuda_ctx->mmq_carry_src1) {
            carry = false;
        }
        if (need > 0) {
            if (!group.empty() && memcmp(key, group_key, sizeof(key)) == 0) {
                group.push_back(node);
                group_size = std::max(group_size, need);
                continue;
            }
            flush();
            group.push_back(node);
            memcpy(group_key, key, sizeof(key));
            group_size = need;
            group_src1 = node->src[1] ? root(node->src[1]) : nullptr;
            continue;
        }
        // a node that writes into the activation's memory (an op whose result is a view of it) ends the sharing
        if (!group.empty() && group_src1 && !ggml_cuda_is_view_or_noop(node) && root(node) == group_src1) {
            flush();
        }
    }
    if (!group.empty()) {
        ggml_tensor * first = group[0];
        flush();
        cuda_ctx->mmq_carry_scratch = first->src[GGML_SCHED_SCRATCH_SRC];
        memcpy(cuda_ctx->mmq_carry_key, group_key, sizeof(group_key));
        cuda_ctx->mmq_carry_size = group_size;
        cuda_ctx->mmq_carry_src1 = group_src1;
    } else if (!carry) {
        cuda_ctx->mmq_carry_scratch = nullptr;
    }
    // the scratch of an unwritten hc gate is read by the kernel while it writes the mix: alive until the mix
    // so is the gate's weight when it is not a resident weight: the copy of a weight left on the host (-ngl 0 or --fit
    // keeping layers on the CPU, the product offloaded) is a split input that ggml-alloc frees after the product, and the
    // mix was placed over it (#70: Qwen4-35B-A3B, -ngl 0, a ubatch of 9 212 tokens, the answer '3333...')
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT) {
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_ELIDED) && node->src[GGML_SCHED_SCRATCH_SRC] != nullptr) {
            if (ggml_tensor * pre = ggml_cuda_hc_gate_unwritten(cuda_ctx, cgraph, i)) {
                params->add_alloc_dep(params->user_data, node->src[GGML_SCHED_SCRATCH_SRC], pre);
            }
        }
        // and so is lo when no node of this graph writes it (the down computed on the CPU, or in an earlier split): an input
        // of the split, dead after the product too (the run-time test refused the kernel at the last layer, and the gate
        // was computed after all outside the compute buffer)
        if (ggml_tensor * pre = ggml_cuda_hc_gate_planned(cuda_ctx, cgraph, i)) {
            ggml_tensor * w = node->src[0], * lo = node->src[1];
            if (!(w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
                params->add_alloc_dep(params->user_data, w, pre);
            }
            bool lo_in = false;
            for (int j = i - 1; !lo_in && j >= 0; j--) {
                lo_in = cgraph->nodes[j] == (lo->view_src ? lo->view_src : lo);
            }
            if (!lo_in) {
                params->add_alloc_dep(params->user_data, lo, pre);
            }
        }
    }
}

#ifndef GGML_USE_HIP
// GGML_CUDA_GDN_QK_FUSE=1 (CUDA): a prompt batch's l2 norm of q and k (RMS_NORM, SCALE) after the cached conv, read only
// by the gated delta net that takes the chunked kernels (TC2, 32 value heads): the delta rule's prep computes q and k
// from the conv's input itself (conv, SiLU, norm), the conv leaves their channels (only copying the state before the
// batch), and the norm is never written (16 KiB a token). The delta rule, or null
static ggml_tensor * ggml_cuda_gdn_qk_fuse_gdn(const ggml_cgraph * cgraph, int sc_idx, const ggml_cuda_conv_cached_match & m,
        const ggml_tensor * rms, const ggml_tensor * sc) {
    const bool on = ggml_cuda_gdn_qk_fuse_mode() != 0;
    const ggml_tensor * x = m.x;
    if (!on || ggml_cuda_fusion_disabled() || m.has_row_tail || ((rms->flags | sc->flags) & GGML_TENSOR_FLAG_OUTPUT) ||
            x->view_src == nullptr || x->view_src->view_src != nullptr || x->ne[0] <= GGML_CUDA_SSM_CONV_CACHED_MAX_T ||
            x->ne[2] != 1 || x->nb[1] != sizeof(float) || x->nb[0] % 16 != 0 || x->view_offs % 16 != 0 ||
            m.w->nb[0] != sizeof(float) || m.w->nb[1] != 4 * sizeof(float) || sc->ne[0] * sc->ne[1] != rms->src[0]->ne[0] * rms->src[0]->ne[1]) {
        return nullptr;
    }
    const int64_t n_qk = rms->src[0]->ne[0] * rms->src[0]->ne[1];
    if (!ggml_cuda_conv_low_channels_unread(cgraph, sc_idx, m.out, n_qk)) {
        return nullptr;
    }
    ggml_tensor * gdn = nullptr;
    for (int k = sc_idx + 1, end = ggml_cuda_readers_end(cgraph, sc, rms); k < end; k++) {
        ggml_tensor * n = cgraph->nodes[k];
        if (n->op == GGML_OP_GATED_DELTA_NET && n->src[0] && n->src[1] && n->src[0]->view_src == sc && n->src[1]->view_src == sc) {
            if (gdn != nullptr) {
                return nullptr;
            }
            gdn = n;
            continue;
        }
        if (ggml_cuda_is_view_or_noop(n)) {
            if (n->view_src == rms) {
                return nullptr;
            }
            continue;
        }
        for (int s = 0; s < GGML_SCHED_ALIAS_SRC; s++) {
            const ggml_tensor * t = n->src[s];
            if (t && (t == sc || t == rms || t->view_src == sc || t->view_src == rms)) {
                return nullptr;
            }
        }
    }
    if (gdn == nullptr || gdn->src[2]->ne[1] != 32 || !ggml_cuda_gdn_wmma_usable(gdn) || gdn->src[0]->nb[2] != (size_t) n_qk * sizeof(float) ||
            gdn->src[0]->nb[0] != sizeof(float) || gdn->src[0]->view_offs % 16 != 0 || gdn->src[1]->view_offs % 16 != 0) {
        return nullptr;
    }
    return gdn;
}
#endif

// The tensor whose memory a prompt batch's conv output takes (GGML_TENSOR_FLAG_ALIAS, GGML_CUDA_CONV_ALIAS=0: none), the
// conv's node and its output (the SiLU over it): the new tokens x of the window cc (a transposed view of it), 40 KiB a
// token for qwen4exp's gated delta net, when the window is its only reader. The cached conv then writes over the
// tokens it reads, and the input and the output no longer live side by side at the peak of a prompt's compute buffer.
// The outputs of the tokens another chunk still reads go to rows after the batch's (GGML_TENSOR_FLAG_ROW_TAIL, no
// copy): only when everything that reads the output knows those rows, decided here once for the conv and its readers
// - the conv's own l2 norm of q and k, and the chunked gated delta rule that reads v (RDNA3)
static ggml_tensor * ggml_cuda_conv_alias_root(const ggml_cgraph * cgraph, int ci, ggml_tensor ** ssm_out, ggml_tensor ** conv_out,
        ggml_tensor ** gdn_out) {
#ifdef GGML_USE_HIP
    static const bool on = (!getenv("GGML_CUDA_CONV_ALIAS") || atoi(getenv("GGML_CUDA_CONV_ALIAS")) != 0) &&
                           (!getenv("GGML_CUDA_CONV_WINDOW_ELIDE") || atoi(getenv("GGML_CUDA_CONV_WINDOW_ELIDE")) != 0);
    ggml_tensor * cc = cgraph->nodes[ci];
    if (!on || ggml_cuda_fusion_disabled() || cc->op != GGML_OP_CONCAT || (cc->flags & GGML_TENSOR_FLAG_OUTPUT) || !cc->src[1] ||
            cc->src[1]->ne[0] <= GGML_CUDA_SSM_CONV_CACHED_MAX_T || cc->src[1]->ne[2] != 1) {
        return nullptr;
    }
    ggml_cuda_conv_cached_match m;
    if (!ggml_cuda_match_conv_cached(cgraph, ci, m, true, true)) {
        return nullptr;
    }
    const int sc_idx = ggml_cuda_match_conv_l2_norm(cgraph, m.last, m.out);
    if (sc_idx < 0 || (m.out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return nullptr;
    }
    const ggml_tensor * x = cc->src[1];
    ggml_tensor * root = x->view_src;
    const int64_t n_ch = x->ne[1], n_t = x->ne[0];
    if (root == nullptr || root->view_src != nullptr || root->type != GGML_TYPE_F32 || root->buffer != nullptr ||
            (root->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT)) || x->view_offs != 0 ||
            x->nb[1] != sizeof(float) || x->nb[0] != (size_t) n_ch * sizeof(float) || ggml_nelements(root) != n_ch * n_t ||
            root->ne[0] != n_ch || root->ne[1] != n_t || m.out->ne[0] != n_ch || m.out->ne[1] != n_t) {
        return nullptr;
    }
    ggml_tensor * ssm = nullptr, * gdn = nullptr;
    bool root_in = false;
    for (int k = 0; k < cgraph->n_nodes; k++) {
        ggml_tensor * n = cgraph->nodes[k];
        root_in = root_in || n == root;
        if (n->op == GGML_OP_SSM_CONV && n->src[0] == cc) {
            ssm = n;
        }
        const bool x_view   = n == cc || n->view_src == root;                                  // the window, the views it reads x through
        const bool out_view = n->view_src == m.out && ggml_cuda_is_view_or_noop(n);            // q, k and v of the output
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * src = n->src[s];
            if (src == nullptr || s == GGML_SCHED_SCRATCH_SRC || (s == GGML_SCHED_ALIAS_SRC && (n->flags & GGML_TENSOR_FLAG_ALIAS))) {
                continue;
            }
            if ((src == root || src->view_src == root) && !x_view) {
                return nullptr;   // another reader of x
            }
            if (k > m.last && (src == m.out || src->view_src == m.out) && !out_view) {
                // a reader of the output: the l2 norm the conv computes, or the chunked delta rule through its v
                if (k == sc_idx - 1) {
                    continue;
                }
                if (n->op != GGML_OP_GATED_DELTA_NET || s != 2 || !ggml_cuda_gdn_wmma_usable(n)) {
                    return nullptr;
                }
                gdn = n;
            }
        }
    }
    if (!root_in || !gdn || ssm == nullptr || ggml_nbytes(root) != ggml_nbytes(ssm) || ggml_nbytes(root) != ggml_nbytes(m.out) ||
            (ssm->src[GGML_SCHED_ALIAS_SRC] != nullptr && !(ssm->flags & GGML_TENSOR_FLAG_ALIAS))) {
        return nullptr;
    }
    *ssm_out  = ssm;
    *conv_out = m.out;
    *gdn_out  = gdn;
    return root;
#else
    GGML_UNUSED_VARS(cgraph, ci, ssm_out, conv_out, gdn_out);
    return nullptr;
#endif
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));

    // the index of the readers belongs to this call
    struct touch_guard {
        touch_guard()  { ggml_cuda_touch.cgraph = nullptr; ggml_cuda_touch.built = false; }
        ~touch_guard() { ggml_cuda_touch.cgraph = nullptr; ggml_cuda_touch.built = false; }
    } touch_guard;
    // not with GGML_CUDA_GRAPH_OPT: it reorders the nodes onto concurrent streams below
    static const bool graph_opt = getenv("GGML_CUDA_GRAPH_OPT") != nullptr && atoi(getenv("GGML_CUDA_GRAPH_OPT")) == 1;
    static const bool no_mmq_scratch = getenv("GGML_CUDA_SCRATCH") != nullptr && atoi(getenv("GGML_CUDA_SCRATCH")) == 0;

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // GGML_CUDA_ROUTER_THIN: each prompt router's shared expert gate moved before it, ahead of every other pass
    const bool kf_prompt = ggml_cuda_moe_kf_prompt_on() && std::any_of(cgraph->nodes, cgraph->nodes + cgraph->n_nodes, [&](const ggml_tensor * n) {
        return n->op == GGML_OP_MUL_MAT_ID && n->ne[2] > 8 && ggml_cuda_moe_kf_prompt_type(n->src[0]->type, n->src[0]->type, cuda_ctx->device);
    });
    if (!disable_fusion && !graph_opt && !kf_prompt) {
        ggml_cuda_router_thin_reorder(cuda_ctx->device, cgraph);
    }
    if (kf_prompt) {   // moe-kf-prompt.cu: the block's input read, and its scratch (the down's output) used, until the block's output is written
        ggml_tensor * x = nullptr, * down = nullptr, * gate = nullptr, * more[2] = { nullptr, nullptr };   // more: up's and the activation's: with them a pass takes 8,192 tokens, with the gate's alone 4/9 of the batch
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * n = cgraph->nodes[i];
            if      (n->op == GGML_OP_MUL_MAT && strncmp(n->name, "ffn_moe_logits-", 15) == 0)    { x = n->src[1]; down = gate = more[0] = more[1] = nullptr; }
            else if (n->op == GGML_OP_MUL_MAT_ID && strncmp(n->name, "ffn_moe_gate-", 13) == 0) { gate = n; }
            else if (n->op == GGML_OP_MUL_MAT_ID && strncmp(n->name, "ffn_moe_up-", 11) == 0) { more[0] = n; }
            else if (strncmp(n->name, "ffn_moe_swiglu-", 15) == 0) { more[1] = n; }
            else if (n->op == GGML_OP_MUL_MAT_ID && strncmp(n->name, "ffn_moe_down-", 13) == 0) { down = n; }
            else if (x && down && n->op == GGML_OP_ADD && strncmp(n->name, "ffn_out-", 8) == 0) {
                params->add_alloc_dep(params->user_data, x, n);
                params->add_alloc_dep(params->user_data, down, n);
                for (ggml_tensor * t : { gate, more[0], more[1] }) {
                    if (t) {
                        params->add_alloc_dep(params->user_data, t, n);
                    }
                }
                x = down = gate = more[0] = more[1] = nullptr;
            }
        }
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!disable_fusion) {
        // the gated hc_post + RMS_NORM + MUL (+ the inject product) kernel reads the block output, the residual and the
        // raw gate while writing the new residual, the normalized streams and the inject: kept alive until its last node,
        // so that ggml-alloc does not give their memory to those outputs (it did at most boundaries of the second prompt
        // batch with LLAMA_MOE_DOWN_SUM, refusing the fusion)
        // only tensors computed by this graph's nodes or by an earlier split's, not yet placed: an input (the first
        // boundary's residual, the MTP draft's states from the main model, a copy from another backend) is the
        // scheduler's to copy and keep. The graph is optimized split by split: the residual of a split's first boundary
        // is the previous split's last combine, placed by the same ggml-alloc, which gave its memory to the inject at the
        // 8k prompt of Qwen4 UD-Q3_K_XL (RTX 3090, 22 Dec.: hc_combine-38 under hc_inject-39, the fusion refused, the
        // normalized streams reserved at half computed whole outside the buffer, out of memory)
        std::unordered_set<const ggml_tensor *> computed;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            computed.insert(cgraph->nodes[i]);
        }
        const auto keep = [&](ggml_tensor * t, ggml_tensor * until) {
            const ggml_tensor * base = t->view_src ? t->view_src : t;
            if (computed.count(base) || (base->op != GGML_OP_NONE && base->buffer == nullptr && base->data == nullptr &&
                                         !(base->flags & GGML_TENSOR_FLAG_INPUT))) {
                params->add_alloc_dep(params->user_data, t, until);
            }
        };
#if !defined(GGML_USE_MUSA)
        // a DFlash2 convolution fused with the residual, the norm and the INT8 rows that follow (ggml_cuda_q4g_tiles_conv): a block
        // reads the rows before its own, so what it reads lives until the last output
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * conv = cgraph->nodes[i];
            if (conv->op != GGML_OP_DFLASH_CONV) {
                continue;
            }
            const enum ggml_op ops[3] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
            int k = i;
            for (int j = 0; j < 3 && k >= 0; ++j) {
                do { ++k; } while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k]));
                k = k < cgraph->n_nodes && cgraph->nodes[k]->op == ops[j] ? k : -1;
            }
            if (k > 0) {
                keep(conv->src[0], cgraph->nodes[k]);
                keep(conv->src[1], cgraph->nodes[k]);
            }
        }
#endif // !defined(GGML_USE_MUSA)
        // GGML_CUDA_MOE_SHEXP_STREAM=1: the nodes between a hosted MoE block and the first reader of its output
        // (the shared expert) run on a second stream from the block's publication (moe-cache.cu): what the block's kernels
        // read or write meanwhile (glu, the activations, the ids and the routing they come from) is kept alive until that
        // reader, ggml-alloc would give their memory to those nodes
        static const bool shexp_stream = getenv("GGML_CUDA_MOE_SHEXP_STREAM") && atoi(getenv("GGML_CUDA_MOE_SHEXP_STREAM")) != 0;
        for (int i = 0; shexp_stream && i + 4 < cgraph->n_nodes; ++i) {
            ggml_tensor * n0 = cgraph->nodes[i], * n1 = cgraph->nodes[i + 1], * glu = cgraph->nodes[i + 2], * down = cgraph->nodes[i + 3];
            if (n0->op != GGML_OP_MUL_MAT_ID || n1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
                    down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu || !n0->src[2] ||
                    n0->src[2]->ne[1] > GGML_CUDA_MOE_SIDE_MAX_TOKENS) {
                continue;
            }
            for (int k = i + 4; k < std::min(i + 4 + 48, cgraph->n_nodes); k++) {
                ggml_tensor * node = cgraph->nodes[k];
                bool reads = false;
                for (int j = 0; j < GGML_MAX_SRC && !reads; j++) {
                    const ggml_tensor * src = node->src[j];
                    reads = src && (src == down || src->view_src == down);
                }
                if (reads) {
                    if (k > i + 4) {
                        keep(glu, node);
                        keep(n0->src[1], node);
                        // the ids and their ancestors (top-k, softmax, the router's logits), read by the publication
                        std::vector<ggml_tensor *> todo = { n0->src[2] };
                        for (int d = 0; d < 5 && !todo.empty(); d++) {
                            std::vector<ggml_tensor *> next;
                            for (ggml_tensor * t : todo) {
                                keep(t, node);
                                ggml_tensor * b = t->view_src ? t->view_src : t;
                                for (int j = 0; j < GGML_MAX_SRC; j++) {
                                    if (b->src[j] && b->src[j]->op != GGML_OP_NONE) {
                                        next.push_back(b->src[j]);
                                    }
                                }
                            }
                            todo.swap(next);
                        }
                    }
                    break;
                }
            }
        }
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            ggml_tensor * post = cgraph->nodes[i + 3];
            ggml_tensor * rms  = cgraph->nodes[i + 4];
            ggml_tensor * mul  = cgraph->nodes[i + 5];
            if (cgraph->nodes[i]->op != GGML_OP_SCALE || cgraph->nodes[i + 1]->op != GGML_OP_UNARY ||
                    cgraph->nodes[i + 2]->op != GGML_OP_SCALE || post->op != GGML_OP_DSV4_HC_POST || rms->op != GGML_OP_RMS_NORM ||
                    mul->op != GGML_OP_MUL || rms->src[0] != post || mul->src[0] != rms) {
                continue;
            }
            int k = i + 6;
            while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                k++;
            }
            ggml_tensor * until = k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_MUL_MAT ? cgraph->nodes[k] : mul;
            keep(post->src[0], until);
            keep(post->src[1], until);   // the residual: otherwise partly under them
            keep(cgraph->nodes[i]->src[0], until);
        }
        // the gate + mix kernel (ggml_cuda_hc_upmix_match) reads the gate product's activation while it writes the mix:
        // kept alive until the mix. ggml-alloc, which sees it dead once the product has read it, placed the mix over it
        // in most layers of qwen4exp's prompt graph (and in the MTP draft's), and the kernel read rows already overwritten
        for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
            ggml_tensor * mm = cgraph->nodes[i];
            if (mm->op != GGML_OP_MUL_MAT) {
                continue;
            }
            int k = i + 1;
            while (k < cgraph->n_nodes && k < i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                k++;
            }
            ggml_tensor * pre = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
            if (pre && pre->op == GGML_OP_DSV4_HC_PRE && k > i + 1 && pre->src[1] && pre->src[1]->view_src == mm && mm->src[1]) {
                keep(mm->src[1], pre);
            }
        }
    }
    if (ggml_cuda_side_enabled()) {
        // GGML_CUDA_SIDE (trial): the tiny products of a layer input (at most 64 rows: the GDN's beta and alpha) moved
        // before its big ones, so that they start the side group (ggml_cuda_side_group)
        const auto is_view = [](const ggml_tensor * t) {
            return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
        };
        const auto prod = [](const ggml_tensor * t, const ggml_tensor * x) {
            return t->op == GGML_OP_MUL_MAT && t->src[1] == x;
        };
        const auto tiny = [&](const ggml_tensor * t, const ggml_tensor * x) {
            return prod(t, x) && t->ne[0] <= 64 &&
                   (t->src[0]->type == GGML_TYPE_BF16 || t->src[0]->type == GGML_TYPE_F16 || t->src[0]->type == GGML_TYPE_F32);
        };
        const auto view_of = [&](const ggml_tensor * t, int lo, int hi) {
            if (!is_view(t)) {
                return false;
            }
            for (int k = lo; k < hi; k++) {
                if (t->src[0] == cgraph->nodes[k]) {
                    return true;
                }
            }
            return false;
        };
        // (the GDN block runs alpha and beta on a stream of its own: ggml_cuda_dense_tiles_gdn)
        for (int i = 0; i < cgraph->n_nodes && !(ggml_cuda_dense_tiles_on() & 1); i++) {
            const ggml_tensor * p = cgraph->nodes[i];
            const ggml_tensor * x = p->src[1];
            if (p->op != GGML_OP_MUL_MAT || !x || x->type != GGML_TYPE_F32 || x->ne[1] > 8 || x->ne[2] != 1 || p->ne[0] < 2048) {
                continue;
            }
            int s = i + 1;
            while (s < cgraph->n_nodes && s < i + 12 && !tiny(cgraph->nodes[s], x) &&
                   ((prod(cgraph->nodes[s], x) && cgraph->nodes[s]->ne[0] >= 2048) || view_of(cgraph->nodes[s], i, s))) {
                s++;
            }
            if (s >= cgraph->n_nodes || !tiny(cgraph->nodes[s], x)) {
                continue;
            }
            int e = s + 1;
            while (e < cgraph->n_nodes && (tiny(cgraph->nodes[e], x) || view_of(cgraph->nodes[e], s, e))) {
                e++;
            }
            std::rotate(cgraph->nodes + i, cgraph->nodes + s, cgraph->nodes + e);
            i = e - 1;
        }
        // a side group's nodes and what they read kept alive until the first node that reads what it writes: ggml-alloc
        // would give their memory to the big products' nodes meanwhile, which would then wait for the side
        std::unordered_set<const ggml_tensor *> computed;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            computed.insert(cgraph->nodes[i]);
        }
        const auto base = [](const ggml_tensor * t) {
            while (t->view_src) {
                t = t->view_src;
            }
            return t;
        };
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const int end = ggml_cuda_side_group(cgraph, i);
            if (end <= i) {
                continue;
            }
            std::unordered_set<const ggml_tensor *> bases;
            for (int k = i; k < end; k++) {
                bases.insert(base(cgraph->nodes[k]));
            }
            int j = end;
            for (; j < cgraph->n_nodes; j++) {
                const ggml_tensor * n = cgraph->nodes[j];
                if (is_view(n) || n->op == GGML_OP_NONE) {
                    continue;
                }
                bool reads = false;
                for (int k = 0; k < GGML_MAX_SRC && !reads; k++) {
                    reads = n->src[k] && bases.count(base(n->src[k]));
                }
                if (reads) {
                    break;
                }
            }
            if (j < cgraph->n_nodes) {
                for (int k = i; k < end; k++) {
                    ggml_tensor * n = cgraph->nodes[k];
                    if (computed.count(base(n))) {
                        params->add_alloc_dep(params->user_data, n, cgraph->nodes[j]);
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (n->src[s] && computed.count(base(n->src[s]))) {
                            params->add_alloc_dep(params->user_data, n->src[s], cgraph->nodes[j]);
                        }
                    }
                }
            }
            i = end - 1;
        }
    }
    if (!disable_fusion) {
        ggml_cuda_qwen4_hc_alloc_deps(cgraph, params->add_alloc_dep, params->user_data);
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        // the nodes are in their final order
        ggml_cuda_touch.cgraph = cgraph;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // the l2 norm of q and k right after the cached conv (computed by the conv's kernel): the conv's inputs
            // (window, new tokens) live until the norm's last node, which is never placed over them. Not the window
            // (the CONCAT) itself: the cached conv reads its sources (the state rows, the new tokens), never it; kept, its
            // 373 MiB at a 9536-token ubatch were the peak of the GDN layers
            if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes) {
                const ggml_tensor * v = cgraph->nodes[i]->src[0];
                const ggml_tensor * conv_out = v->view_src;
                const ggml_tensor * ssm = conv_out && conv_out->op == GGML_OP_UNARY ? conv_out->src[0] : conv_out;
                if (ssm && ssm->op == GGML_OP_SSM_CONV && cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i]) {
                    ggml_tensor * sc = cgraph->nodes[i + 1];
                    for (int a = 0; a < GGML_MAX_SRC; a++) {
                        ggml_tensor * in = ssm->src[a];
                        if (!in) {
                            continue;
                        }
                        if (in->op != GGML_OP_CONCAT) {
                            params->add_alloc_dep(params->user_data, in, sc);
                        }
                        // not the new tokens when the conv's output takes their memory (ggml_cuda_conv_alias_root): alive
                        // as that output then, and one reader more would keep the output off them
                        bool alias_x = false;
                        if (in->op == GGML_OP_CONCAT) {
                            for (int k = 0; k < cgraph->n_nodes && !alias_x; k++) {
                                ggml_tensor * alias_ssm = nullptr, * alias_out = nullptr, * alias_gdn = nullptr;
                                alias_x = cgraph->nodes[k] == in && params->add_scratch != nullptr &&
                                          ggml_cuda_conv_alias_root(cgraph, k, &alias_ssm, &alias_out, &alias_gdn) != nullptr;
                            }
                        }
                        for (int b = 0; b < GGML_MAX_SRC; b++) {
                            if (in->src[b] && !(alias_x && b == 1)) {
                                params->add_alloc_dep(params->user_data, in->src[b], sc);
                            }
                        }
                    }
                }
            }
            // a prompt batch's product read through a reshape by its norm alone (rms_norm * w in one kernel, each thread
            // reading its values before the row's sum and writing after: the PLE's key of qwen4exp): the norm takes the
            // product's memory (GGML_TENSOR_FLAG_ALIAS; ggml-alloc gives no op the memory behind a view parent, and an
            // in-place node in the graph is never fused). 40 KiB a token less alive there. GGML_CUDA_NORM_ALIAS=0: none
            {
                static const bool norm_alias = !getenv("GGML_CUDA_NORM_ALIAS") || atoi(getenv("GGML_CUDA_NORM_ALIAS")) != 0;
                ggml_tensor * rn = cgraph->nodes[i];
                ggml_tensor * rv = rn->src[0];
                ggml_tensor * mm = rv ? rv->view_src : nullptr;
                if (norm_alias && rn->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes && mm != nullptr && rv->op == GGML_OP_RESHAPE &&
                        rv->view_offs == 0 && mm->op == GGML_OP_MUL_MAT && mm->view_src == nullptr && rn->ne[2] > 256 && rn->ne[3] == 1 &&
                        rn->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 && ggml_nbytes(mm) == ggml_nbytes(rn) &&
                        !(rn->flags & GGML_TENSOR_FLAG_ALIAS) && rn->src[GGML_SCHED_ALIAS_SRC] == nullptr &&
                        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {}) &&
                        !(i + 2 < cgraph->n_nodes && (cgraph->nodes[i + 2]->op == GGML_OP_ROPE || cgraph->nodes[i + 2]->op == GGML_OP_ADD))) {
                    rn->src[GGML_SCHED_ALIAS_SRC] = mm;
                    rn->flags |= GGML_TENSOR_FLAG_ALIAS;
                    static const bool norm_alias_log = getenv("GGML_CUDA_NORM_ALIAS_LOG") != nullptr;   // diagnostic
                    if (norm_alias_log) {
                        GGML_LOG_INFO("NORM_ALIAS %s takes %s (%lld x %lld x %lld)\n", rn->name, mm->name, (long long) rn->ne[0], (long long) rn->ne[1], (long long) rn->ne[2]);
                    }
                }
            }
            // rms_norm * w and its product by 4 or 8 Q8_0 rows in one kernel (ggml_cuda_op_rms_norm_mul_inject): the norm's
            // input lives until the product, never placed under the product's output (the kernel reads it while writing
            // it; the MTP draft's hc_norm-48 under the walk placement: 141 of 155 refused, 1 Dec.)
            if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL) {
                ggml_tensor * rms = cgraph->nodes[i];
                ggml_tensor * mul = cgraph->nodes[i + 1];
                int k = i + 2;
                while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    k++;
                }
                ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
                if (mm && mm->op == GGML_OP_MUL_MAT && mm->ne[1] > 8 && (mul->src[0] == rms || mul->src[1] == rms) && mm->src[1] &&
                        ggml_cuda_rms_norm_mul_inject_supported(rms, mul, mm)) {
                    ggml_tensor * x = rms->src[0];
                    params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, mm);
                }
            }
            // rms_norm * w, rope and the rotation of its rows in one kernel: the norm's input lives until the rotation,
            // never placed over it
            if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_ROPE) {
                ggml_tensor * rope = cgraph->nodes[i + 2];
                int k = i + 3;
                while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k]) && cgraph->nodes[k]->view_src == rope) {
                    k++;
                }
                if (k < cgraph->n_nodes && ggml_cuda_op_mul_mat_use_fwht(cgraph->nodes[k]) &&
                        (cgraph->nodes[k]->src[1] == rope || cgraph->nodes[k]->src[1]->view_src == rope)) {
                    ggml_tensor * x = cgraph->nodes[i]->src[0];
                    params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, cgraph->nodes[k]);
                }
            }
            // the rotation back x sigmoid(gate) (ggml_cuda_try_fuse_fwht_gate): the rotated rows and the gate's source
            // live until the product, never placed over them
            {
                ggml_tensor * rows = nullptr, * gate_src = nullptr;
                if (ggml_tensor * mul = ggml_cuda_match_fwht_gate(cgraph, i, &rows, &gate_src)) {
                    params->add_alloc_dep(params->user_data, rows, mul);
                    params->add_alloc_dep(params->user_data, gate_src->view_src ? gate_src->view_src : gate_src, mul);
                }
            }
            // the hyper-connection combine + norm (K1): its inputs live until its last node, so that its outputs are
            // never placed over them and its fusion never depends on the layout (an unrelated change of the layout
            // once left a layer's second boundary unfused: 6 kernels instead of 1)
            if (ggml_cuda_qwen4_hc_k1_at(cgraph, i)) {
                ggml_tensor * post = cgraph->nodes[i + 3];
                ggml_tensor * mul  = cgraph->nodes[i + 5];
                for (ggml_tensor * in : { cgraph->nodes[i]->src[0], post->src[0], post->src[1], mul->src[1] }) {
                    params->add_alloc_dep(params->user_data, in, mul);
                }
            }
            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                // with the gated shared expert added next and the hyper-connection K1 reading that sum, K1 computes
                // the reduction (ggml_cuda_qwen4_hc_fuse_reduction_k1): its inputs live until K1's last node, so that
                // K1's outputs are never placed over them
                ggml_tensor * until = match.dst;
                const int last = i + match.node_count - 1;
                if (last + 7 < cgraph->n_nodes) {
                    ggml_tensor * add = cgraph->nodes[last + 1];
                    if (add->op == GGML_OP_ADD && (add->src[0] == match.dst || add->src[1] == match.dst) &&
                            ggml_cuda_qwen4_hc_k1_at(cgraph, last + 2) && cgraph->nodes[last + 2 + 3]->src[0] == add) {
                        until = cgraph->nodes[last + 2 + 5];
                        ggml_tensor * gated = add->src[0] == match.dst ? add->src[1] : add->src[0];
                        if (gated->op == GGML_OP_MUL) {
                            for (ggml_tensor * in : { gated->src[0], gated->src[1] }) {
                                params->add_alloc_dep(params->user_data, in, until);
                                if (in->op == GGML_OP_UNARY && in->src[0]) {
                                    params->add_alloc_dep(params->user_data, in->src[0], until);   // the gate's logit
                                }
                            }
                        }
                    }
                }
                // the experts kept through the product that weights them, not as a second reader: their only reader
                // then is that MUL, which ggml-alloc places in their memory (an elementwise op on its parent's last
                // use; the fused kernel never runs it) - a second reader gave the weighted products a block of their
                // own, n_embd x n_expert_used x n_ubatch F32 that nothing writes (931 MiB at -ub 9536, a third of the
                // prompt's compute buffer). Same bytes kept alive, until the same node
                params->add_alloc_dep(params->user_data, match.weighted, until);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), until);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), until);
                }
                i += match.node_count - 1;
            }

            if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                    GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 4;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(),
                                       { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                            add_alloc_deps(i, i + ops.size());
                            // the gating activation (the probabilities of all the experts, 64 MiB at 32 768 tokens) is
                            // never written by the fused kernel, which reads the logits: not allocated
                            // (GGML_TENSOR_FLAG_ELIDED; GGML_CUDA_MOE_PROBS_ELIDE=0: allocated)
                            static const bool probs_elide = !getenv("GGML_CUDA_MOE_PROBS_ELIDE") || atoi(getenv("GGML_CUDA_MOE_PROBS_ELIDE")) != 0;
                            for (int k = i; probs_elide && k <= i_probs; k++) {
                                ggml_tensor * t = cgraph->nodes[k];
                                if (t->view_src == nullptr && !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                                    t->flags |= GGML_TENSOR_FLAG_ELIDED;
                                }
                            }
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }

    if (!graph_opt && !no_mmq_scratch) {
        ggml_cuda_add_mmq_scratch(cuda_ctx, cgraph, params);
    }
    // the combined streams of the hyper-connections their producer writes as FP16: half their bytes reserved
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_DSV4_HC_POST) {
            cgraph->nodes[i]->flags &= ~GGML_TENSOR_FLAG_HALF;
        }
    }
    for (int i = 0; i + 6 < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_SCALE && ggml_cuda_hc_res16_planned(cuda_ctx, cgraph, i)) {
            cgraph->nodes[i + 3]->flags |= GGML_TENSOR_FLAG_HALF;
        }
    }
    // the sigmoid of a prompt batch's gated norm (768 MiB at 32 768 tokens for qwen4exp's GDN): the kernel reads the gate
    // and never writes it, not allocated (GGML_TENSOR_FLAG_ELIDED; computed after all if the placement refuses the
    // kernel). GGML_CUDA_NORM_GATE_SIG_ELIDE=0: allocated
    {
        static const bool sig_elide = !getenv("GGML_CUDA_NORM_GATE_SIG_ELIDE") || atoi(getenv("GGML_CUDA_NORM_GATE_SIG_ELIDE")) != 0;
        for (int i = 0; sig_elide && !disable_fusion && i + 3 < cgraph->n_nodes; i++) {
            int idx[3];
            if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && ggml_cuda_norm_gate_match(cgraph, i, idx)) {
                ggml_tensor * sig = cgraph->nodes[idx[1]];
                if (sig->view_src == nullptr && !(sig->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_nbytes(sig) >= ((size_t) 8 << 20)) {
                    sig->flags |= GGML_TENSOR_FLAG_ELIDED;
                }
            }
        }
    }
    // what a kernel that reads its source itself leaves unwritten, 1 MiB or more (30 Nov., found by GGML_CUDA_BLOCK_AUDIT):
    // the zeros and the padded row of the SET_ROWS that quantizes zeros past the values (ggml_cuda_set_rows_padded_match:
    // qwen4exp's indexer keys), the gathered keys of the fused mean (ggml_cuda_get_rows_mean_match) and the recurrent
    // state the gated delta net reads in its cache rows (ggml_cuda_gdn_absorbs_gather). By the graph alone: a node the
    // run-time checks leave to its own kernel is computed after all (ggml_cuda_elided_rescue before any plain node).
    // GGML_CUDA_GATHER_ELIDE=0: allocated
    {
        static const bool gather_elide = !getenv("GGML_CUDA_GATHER_ELIDE") || atoi(getenv("GGML_CUDA_GATHER_ELIDE")) != 0;
        const auto elide = [](ggml_tensor * t) {
            if (t->view_src == nullptr && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_nbytes(t) >= ((size_t) 1 << 20)) {
                t->flags |= GGML_TENSOR_FLAG_ELIDED;
            }
        };
        for (int i = 0; gather_elide && !disable_fusion && i + 2 < cgraph->n_nodes; i++) {
            ggml_tensor * n0 = cgraph->nodes[i];
            int n_group = 0;
            if (n0->op == GGML_OP_FILL && ggml_cuda_set_rows_padded_match(cgraph, i) > 0) {
                elide(n0);
                elide(cgraph->nodes[i + 1]);
            } else if (n0->op == GGML_OP_GET_ROWS && (ggml_cuda_get_rows_mean_match(cgraph, i, &n_group, true) > 0 ||
                                                      ggml_cuda_gdn_absorbs_gather(cgraph, i, true))) {
                elide(n0);
            }
        }
    }
    // gate and up of a SwiGLU computed by one kernel on Q4_G tiles, which writes the SwiGLU alone: not allocated (computed after
    // all if the fusion is refused). For the time, not the memory: the lines the kernels before left dirty in the L2 slow this
    // product, but not those it writes over (3090, 16 tokens: 166 us, 173 behind QKV and o written elsewhere; the more the outputs
    // of a layer share their place, the less it loses). GGML_CUDA_Q4G_GLU_ELIDE=0: allocated
    {
        static const bool glu_elide = !getenv("GGML_CUDA_Q4G_GLU_ELIDE") || atoi(getenv("GGML_CUDA_Q4G_GLU_ELIDE")) != 0;
        for (int i = 0; glu_elide && params->add_alloc_dep && !disable_fusion && i + 2 < cgraph->n_nodes; i++) {
            ggml_tensor * m[2] = { cgraph->nodes[i], cgraph->nodes[i + 1] };
            const ggml_tensor * glu = cgraph->nodes[i + 2];
            if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || m[0]->op != GGML_OP_MUL_MAT || m[1]->op != GGML_OP_MUL_MAT ||
                    m[0]->src[1] != m[1]->src[1] || !((glu->src[0] == m[0] && glu->src[1] == m[1]) || (glu->src[0] == m[1] && glu->src[1] == m[0]))) {
                continue;
            }
            bool take = ggml_nrows(m[0]) == m[0]->ne[1] && (m[0]->ne[1] <= ggml_cuda_q4g_tiles_tmax() ||
                (m[0]->src[1]->ne[0] == 6656 && ggml_cuda_q4g_tiles_chunk(m[0]->src[0], m[0]->ne[1]) && ggml_cuda_q4g_tiles_chunk(m[1]->src[0], m[0]->ne[1])));
            for (ggml_tensor * t : m) {
                take = take && ggml_cuda_q4g_tiles_class(t->src[0]->type, ggml_cuda_info().devices[cuda_ctx->device].cc, t->src[0]->ne[0], t->src[0]->ne[1]) &&
                    !ggml_cuda_q4g_tiles_refused(t->src[0]) && t->view_src == nullptr && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, t == m[0] ? i : i + 1) == 1;
            }
            for (ggml_tensor * t : m) {
                if (take) { t->flags |= GGML_TENSOR_FLAG_ELIDED; }
            }
            if (take) {   // the kernel reads the rows while it writes the SwiGLU
                ggml_tensor * x = m[0]->src[1];
                params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, cgraph->nodes[i + 2]);
            }
        }
    }
    // the residual of a prompt batch and the norm of the next product in one launch (ggml_cuda_q4g_tiles_residual): it reads the
    // product before it while it writes the rows, which may lie on it exactly or not at all
    {
        for (int i = 0; params->add_alloc_dep && !disable_fusion && i + 2 < cgraph->n_nodes; i++) {
            ggml_tensor * n1 = cgraph->nodes[i], * m1 = cgraph->nodes[i + 1], * res = cgraph->nodes[i + 2];
            if (n1->op != GGML_OP_RMS_NORM || m1->op != GGML_OP_MUL || res->op != GGML_OP_ADD || n1->ne[1] <= ggml_cuda_q4g_tiles_tmax() ||
                    (m1->src[0] != n1 && m1->src[1] != n1) || (res->src[0] != m1 && res->src[1] != m1)) {
                continue;
            }
            ggml_tensor * k[3] = {};
            for (int j = i + 3, n = 0; j < cgraph->n_nodes && n < 3; j++) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                    k[n++] = cgraph->nodes[j];
                }
            }
            if (!k[2] || k[0]->op != GGML_OP_RMS_NORM || k[0]->src[0] != res || k[1]->op != GGML_OP_MUL || (k[1]->src[0] != k[0] && k[1]->src[1] != k[0]) ||
                    k[2]->op != GGML_OP_MUL_MAT || k[2]->src[1] != k[1] || !ggml_cuda_q4g_tiles_chunk(k[2]->src[0], n1->ne[1])) {
                continue;
            }
            ggml_tensor * y = n1->src[0];
            params->add_alloc_dep(params->user_data, y->view_src ? y->view_src : y, k[1]);
            // the residual's other term too: without a draft (no layer output kept) the norm was placed across it, the launch refused
            // in three layers of four, a prompt 4 % slower (Muse Glimmer, 3090)
            ggml_tensor * x = res->src[0] == m1 ? res->src[1] : res->src[0];
            params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, k[1]);
        }
    }
    // the q and k norms of a prompt batch before attention (rms_norm * w, rope, rotation: ggml_cuda_norm_rope_match): the
    // kernel writes the rotation alone, or the Q8_0 rows of the cache alone, so the norm, its product and the rope (and
    // the rotation then) are not allocated; nor is the rotation of v its SET_ROWS takes (ggml_cuda_fwht_set_rows_planned).
    // 96 + 64 + 64 MiB a layer at 32 768 tokens for qwen4exp. Computed after all if a kernel is refused at run time.
    // GGML_CUDA_QKV_ELIDE=0: allocated
    {
        static const bool qkv_elide = !getenv("GGML_CUDA_QKV_ELIDE") || atoi(getenv("GGML_CUDA_QKV_ELIDE")) != 0;
        const auto elide = [](ggml_tensor * t) {
            if (t->view_src == nullptr && !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                t->flags |= GGML_TENSOR_FLAG_ELIDED;
            }
        };
        for (int i = 0; qkv_elide && !disable_fusion && i + 2 < cgraph->n_nodes; i++) {
            ggml_tensor * n0 = cgraph->nodes[i];
            // from 1 MiB (8 before 30 Nov.): the norm of the indexer's pooled keys, 2.7 MiB at 22 260 tokens
            // DIAGNOSTIC GGML_CUDA_QKV_ELIDE_MIN_MB=N: from N MiB
            static const size_t qkv_min = (size_t) (getenv("GGML_CUDA_QKV_ELIDE_MIN_MB") ? atoi(getenv("GGML_CUDA_QKV_ELIDE_MIN_MB")) : 1) << 20;
            if (ggml_nbytes(n0) < qkv_min) {
                continue;
            }
            static const bool qkv_log = getenv("GGML_CUDA_QKV_ELIDE_LOG") != nullptr;   // DIAGNOSTIC: what the plan takes
            if (n0->op == GGML_OP_MUL_MAT && ggml_cuda_fwht_set_rows_planned(cgraph, i)) {
                if (qkv_log) {
                    fprintf(stderr, "QKV_ELIDE rotation %s %.1f MiB node %d (src1 %s)\n", n0->name, ggml_nbytes(n0) / 1048576.0, i, n0->src[1] ? n0->src[1]->name : "-");
                }
                elide(n0);
                continue;
            }
            ggml_tensor * mul = cgraph->nodes[i + 1], * rope = cgraph->nodes[i + 2];
            if (n0->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE ||
                    !ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }) ||
                    !ggml_cuda_should_fuse_rms_norm_mul_rope(n0, mul, rope)) {
                continue;
            }
            ggml_cuda_norm_rope_nodes m;
            ggml_cuda_norm_rope_match(cgraph, i, m);
            const bool q8 = m.sr   && ggml_can_fuse_subgraph_ext(cgraph, m.nodes, m.nq, m.ops, &m.kq, 1);
            const bool fw = m.fwht && ggml_can_fuse_subgraph_ext(cgraph, m.nodes, m.n, m.ops, &m.nodes[m.n - 1], 1);
            if (qkv_log) {
                fprintf(stderr, "QKV_ELIDE norm %s %.1f MiB node %d, rope %s, q8 %d fwht %d (sr %s, rotation %s)\n", n0->name, ggml_nbytes(n0) / 1048576.0, i,
                    rope->name, (int) q8, (int) fw, m.sr ? m.sr->name : "-", m.fwht ? m.fwht->name : "-");
            }
            elide(n0);
            elide(mul);
            // the norm's input lives until the kernel's last node: with the norm and its product left as stubs, the next
            // output could be placed over it, and the run-time overlap check would then refuse the fusion (the indexer's
            // q of the last layer, 30 Nov.: its product computed after all)
            if (params->add_alloc_dep) {
                ggml_tensor * x = n0->src[0];
                params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, q8 ? cgraph->nodes[m.kq] : fw ? m.fwht : rope);
            }
            if (q8 || fw) {
                elide(rope);
            }
            if (q8 && m.fwht) {
                elide(m.fwht);
            }
        }
    }
    // and their normalized streams, left unwritten: the scales and the FP16 image only
    for (int i = 0; i + 1 < cgraph->n_nodes; i++) {
        ggml_tensor * rms = cgraph->nodes[i], * mul = cgraph->nodes[i + 1];
        if (rms->op == GGML_OP_RMS_NORM && mul->op == GGML_OP_MUL) {
            const bool half = ggml_cuda_hc_xn_planned(cuda_ctx, cgraph, i);
            for (ggml_tensor * t : { rms, mul }) {
                t->flags = half ? t->flags | GGML_TENSOR_FLAG_HALF : t->flags & ~GGML_TENSOR_FLAG_HALF;
            }
        }
    }

    // a prompt's MoE block computed by groups (GGML_CUDA_MOE_RING_PREFILL, GGML_CUDA_MOE_GROUPED): gate's scratch (the
    // ids and the activation quantized once for gate and up, ~270 MiB at 9 536 tokens), gate and up are read by every
    // group until the last down product. The allocator sees them dead once the swiglu has read them: they live until
    // the down now (else the block took pool memory, which ggml-cuda's pool keeps, out of the cache)
    // the conv state's window of a prompt batch (CONCAT of the state and the new tokens, 40 KiB a token for the gated
    // delta net of qwen4exp): the cached conv reads its sources, never it (ggml_cuda_match_conv_cached). Not allocated
    // (GGML_TENSOR_FLAG_ELIDED): it was the peak of a prompt's compute buffer once the PLE's convolution was one node.
    // GGML_CUDA_CONV_WINDOW_ELIDE=0: allocated as before
    {
        static const bool elide = !getenv("GGML_CUDA_CONV_WINDOW_ELIDE") || atoi(getenv("GGML_CUDA_CONV_WINDOW_ELIDE")) != 0;
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * cc = cgraph->nodes[i];
            if (cc->op != GGML_OP_CONCAT) {
                continue;
            }
            ggml_cuda_conv_cached_match m;
            const bool take = elide && !ggml_cuda_fusion_disabled() && !(cc->flags & GGML_TENSOR_FLAG_OUTPUT) && cc->src[1] &&
                cc->src[1]->ne[0] > GGML_CUDA_SSM_CONV_CACHED_MAX_T && ggml_cuda_match_conv_cached(cgraph, i, m, true, true);
            cc->flags = take ? cc->flags | GGML_TENSOR_FLAG_ELIDED : cc->flags & ~GGML_TENSOR_FLAG_ELIDED;
            // and the conv's output over the new tokens it reads, some of its rows after the batch's
            // (those rows: a block of their own, the window's scratch, kept until the delta rule has read them. Apart
            // from the tensor, the placement plan puts it where it fits: 1 280 + 241 MiB in one piece left a hole of
            // 241 MiB under the next 1 280 MiB tensors at 32 768 tokens)
            ggml_tensor * ssm = nullptr, * out = nullptr, * gdn = nullptr;
            if (take) {   // decided again for this graph: the scratch of a previous pass is gone
                m.out->flags &= ~GGML_TENSOR_FLAG_ROW_TAIL;
                if (m.out->op != GGML_OP_SSM_CONV && m.out->src[0] != nullptr) {
                    m.out->src[0]->flags &= ~GGML_TENSOR_FLAG_ROW_TAIL;
                }
            }
            ggml_tensor * root = take && params->add_scratch != nullptr && cc->src[GGML_SCHED_SCRATCH_SRC] == nullptr
                ? ggml_cuda_conv_alias_root(cgraph, i, &ssm, &out, &gdn) : nullptr;
            if (root != nullptr) {
                ssm->src[GGML_SCHED_ALIAS_SRC] = root;
                ssm->flags |= GGML_TENSOR_FLAG_ALIAS;
                for (ggml_tensor * t : { ssm, out }) {
                    t->flags |= GGML_TENSOR_FLAG_ROW_TAIL;
                }
                params->add_scratch(params->user_data, &cc, 1,
                    (size_t) ggml_cuda_ssm_conv_tail_rows(root->ne[1], ggml_cuda_ssm_conv_long_t()) * (size_t) root->ne[0] * sizeof(float));
                params->add_alloc_dep(params->user_data, cc->src[GGML_SCHED_SCRATCH_SRC], gdn);
            }
            // the l2 norm of q and k of such a conv (RMS_NORM, SCALE in its place; 16 KiB a token, alive with the conv's
            // output until the delta rule): written by the conv in the q and k channels of its output, whose raw
            // values nothing reads, and not allocated. Only when the delta rule is its one reader.
            // GGML_CUDA_CONV_QK_INPLACE=0: allocated
            if (take) {
                static const bool qk_in = !getenv("GGML_CUDA_CONV_QK_INPLACE") || atoi(getenv("GGML_CUDA_CONV_QK_INPLACE")) != 0;
                const int sc_idx = ggml_cuda_match_conv_l2_norm(cgraph, m.last, m.out);
                if (sc_idx <= 0 && getenv("GGML_CUDA_CONV_QK_LOG") && cc->src[1]->ne[0] > 4096) {
                    GGML_LOG_INFO("conv qk in place: no l2 norm matched after node %d (%s)\n", m.last, m.out->name);
                }
                if (sc_idx > 0) {
                    ggml_tensor * rms = cgraph->nodes[sc_idx - 1], * sc = cgraph->nodes[sc_idx];
                    bool only = qk_in && root != nullptr && gdn != nullptr && gdn->src[0] && gdn->src[1] &&
                        gdn->src[0]->view_src == sc && gdn->src[1]->view_src == sc &&
                        !((rms->flags | sc->flags) & GGML_TENSOR_FLAG_OUTPUT) &&
                        ggml_cuda_conv_low_channels_unread(cgraph, sc_idx, m.out, rms->src[0]->ne[0] * rms->src[0]->ne[1]);
                    for (int k = sc_idx + 1, end = ggml_cuda_readers_end(cgraph, sc, rms); k < end && only; k++) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        if (n == gdn || ggml_cuda_is_view_or_noop(n)) {
                            only = n == gdn || n->view_src != rms;
                            continue;
                        }
                        for (int s = 0; s < GGML_SCHED_ALIAS_SRC && only; s++) {
                            only = !(n->src[s] && (n->src[s] == sc || n->src[s] == rms || n->src[s]->view_src == sc || n->src[s]->view_src == rms));
                        }
                    }
                    if (getenv("GGML_CUDA_CONV_QK_LOG") && cc->src[1]->ne[0] > 4096) {
                        GGML_LOG_INFO("conv qk in place %d: root %d gdn %s q.view_src %s k.view_src %s sc %s low unread %d\n", (int) only, root != nullptr,
                            gdn ? ggml_op_name(gdn->op) : "-", gdn && gdn->src[0] && gdn->src[0]->view_src ? gdn->src[0]->view_src->name : "-",
                            gdn && gdn->src[1] && gdn->src[1]->view_src ? gdn->src[1]->view_src->name : "-", sc->name,
                            (int) ggml_cuda_conv_low_channels_unread(cgraph, sc_idx, m.out, rms->src[0]->ne[0] * rms->src[0]->ne[1]));
                    }
#ifndef GGML_USE_HIP
                    // CUDA: the prep of the chunked delta rule computes q and k from the conv's input
                    // (ggml_cuda_gdn_qk_fuse_gdn): the norm is not allocated, the input lives until the delta rule
                    if (root == nullptr) {
                        ggml_tensor * fgdn = ggml_cuda_gdn_qk_fuse_gdn(cgraph, sc_idx, m, rms, sc);
                        if (fgdn != nullptr) {
                            only = ggml_cuda_gdn_qk_fuse_mode() == 1;   // 2 (diagnostic): the norm written as before
                            const size_t side = ggml_cuda_gdn_v_fuse_on() ? m.out->nb[1] * 3 :   // every channel of a token's row
                                                (size_t) rms->src[0]->ne[0] * rms->src[0]->ne[1] * 3 * sizeof(float);
                            if (cuda_ctx->gdn_qk_side_size < side) {
                                ggml_cuda_set_device(cuda_ctx->device);
                                if (cuda_ctx->gdn_qk_side != nullptr) {
                                    CUDA_CHECK(cudaFree(cuda_ctx->gdn_qk_side));
                                }
                                CUDA_CHECK(cudaMalloc(&cuda_ctx->gdn_qk_side, side));
                                cuda_ctx->gdn_qk_side_size = side;
                            }
                            params->add_alloc_dep(params->user_data, cc->src[1]->view_src, fgdn);
                        }
                        for (ggml_tensor * t : { rms, sc }) {
                            t->flags = only ? t->flags | GGML_TENSOR_FLAG_ELIDED : t->flags & ~GGML_TENSOR_FLAG_ELIDED;
                        }
                    }
#endif
                    if (root != nullptr || !(only)) {   // decided with the alias; a pass that keeps its scratch keeps the flags
                        for (ggml_tensor * t : { rms, sc }) {
                            t->flags = only ? t->flags | GGML_TENSOR_FLAG_ELIDED : t->flags & ~GGML_TENSOR_FLAG_ELIDED;
                        }
                    }
                }
            }
        }
    }

    // GGML_CUDA_GDN_HEAD: the products and their activation live until the delta rule (ggml_cuda_gdn_head_find)
    if (params->add_alloc_dep && !disable_fusion && ggml_cuda_gdn_head_on()) {
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_cuda_gdn_head_match h;
            if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && ggml_cuda_gdn_head_find(cgraph, i, h, true)) {
                ggml_tensor * act = cgraph->nodes[i]->src[1];
                params->add_alloc_dep(params->user_data, cgraph->nodes[i], h.gdn);
                params->add_alloc_dep(params->user_data, act->view_src ? act->view_src : act, h.gdn);
                if (h.gather >= 0) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[h.gather]->src[1], h.gdn);
                }
                // GGML_CUDA_GDN_BLOCK: the delta rule's kernel writes the gated norm after it (ggml_cuda_gdn_norm_plan)
                for (int k = h.gdn_idx + 1, idx[3]; (ggml_cuda_gdn_block_on() & 4) && k < cgraph->n_nodes && k < h.gdn_idx + 16; k++) {
                    if (cgraph->nodes[k]->op == GGML_OP_RMS_NORM) {
                        if (ggml_cuda_norm_gate_match(cgraph, k, idx)) {
                            for (const ggml_tensor * t : { (const ggml_tensor *) h.conv.out, (const ggml_tensor *) h.g, (const ggml_tensor *) h.sig }) {
                                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), cgraph->nodes[idx[2]]);
                            }
                        }
                        break;
                    }
                }
            }
        }
    }

#if !defined(GGML_USE_HIP)
    // GGML_CUDA_MOE_GLU_Q8: the down's quantization reads gate and up (ggml_cuda_mmq_set_glu), which the allocator sees dead
    // once the swiglu has run: alive until the down, also when they were computed in an earlier split (the expert cache
    // splits the graph at the gate / up products). Without it ggml-alloc gave their memory to the down's scratch and
    // output, the quantization wrote its q8 rows over the gate rows it had still to read (RTX 3090, Qwen4 UD-Q3_K_XL, a
    // prompt of 30 005 tokens: NaN from the first layer's MoE on, an illegal address in MOE4's plan)
    if (params->add_alloc_dep && !disable_fusion &&
            (!getenv("GGML_CUDA_MOE_GLU_Q8") || atoi(getenv("GGML_CUDA_MOE_GLU_Q8")) != 0)) {
        std::unordered_set<const ggml_tensor *> computed;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            computed.insert(cgraph->nodes[i]);
        }
        for (int i = 0; i + 1 < cgraph->n_nodes; i++) {
            ggml_tensor * glu = cgraph->nodes[i];
            if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[2] != nullptr || !glu->src[0] || !glu->src[1]) {
                continue;
            }
            int j = i + 1;
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                j++;
            }
            ggml_tensor * down = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
            if (!down || down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu) {
                continue;
            }
            for (ggml_tensor * t : { glu->src[0], glu->src[1] }) {
                const ggml_tensor * base = t->view_src ? t->view_src : t;
                if (computed.count(base) || (base->op != GGML_OP_NONE && base->buffer == nullptr && base->data == nullptr &&
                                             !(base->flags & GGML_TENSOR_FLAG_INPUT))) {
                    params->add_alloc_dep(params->user_data, t, down);
                }
            }
        }
    }
#endif // !defined(GGML_USE_HIP)

    static const bool moe_by_groups = (getenv("GGML_CUDA_MOE_RING_PREFILL") && atoi(getenv("GGML_CUDA_MOE_RING_PREFILL")) > 0) ||
                                      (getenv("GGML_CUDA_MOE_GROUPED") && atoi(getenv("GGML_CUDA_MOE_GROUPED")) > 0);
    if (moe_by_groups) {
        for (int i = 0; i + 3 < cgraph->n_nodes; i++) {
            ggml_tensor * gate = cgraph->nodes[i], * up = cgraph->nodes[i + 1], * glu = cgraph->nodes[i + 2], * down = cgraph->nodes[i + 3];
            if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
                    down->op != GGML_OP_MUL_MAT_ID || glu->src[0] != gate || glu->src[1] != up || down->src[1] != glu ||
                    !gate->src[2] || gate->src[2]->ne[1] < 128) {
                continue;
            }
            for (ggml_tensor * t : { gate->src[GGML_SCHED_SCRATCH_SRC], up->src[GGML_SCHED_SCRATCH_SRC], gate, up }) {
                if (t) {
                    params->add_alloc_dep(params->user_data, t, down);
                }
            }
            // the three outputs the FP16 kernels never write: not allocated, when the block is their only reader
            // (ggml_cuda_moe_block_outputs_elided)
            {
                bool only = !((gate->flags | up->flags | glu->flags) & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_cuda_moe_block_outputs_elided(down, ggml_cuda_info().devices[cuda_ctx->device].cc);
                for (int k = 0, end = std::max(ggml_cuda_readers_end(cgraph, gate, up), ggml_cuda_readers_end(cgraph, glu)); k < end && only; k++) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (n == up || n == glu || n == down) {
                        continue;
                    }
                    only = n->view_src != gate && n->view_src != up && n->view_src != glu;
                    for (int s = 0; s < GGML_MAX_SRC && only; s++) {
                        only = n->src[s] != gate && n->src[s] != up && n->src[s] != glu;
                    }
                }
                for (ggml_tensor * t : { gate, up, glu }) {
                    t->flags = only ? t->flags | GGML_TENSOR_FLAG_ELIDED : t->flags & ~GGML_TENSOR_FLAG_ELIDED;
                }
            }
            i += 3;
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(ggml_cuda_memory_info(device, free, total));

    // virtual devices sharing one physical GPU: each reports the memory of a card of its own of total/N
    ggml_cuda_virtual_memory(device, free, total);
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err == cudaErrorNotSupported) {
        // a platform without read-only registration (cudaDevAttrHostRegisterReadOnlySupported 0): registered read-write
        (void)cudaGetLastError();
        err = cudaHostRegister(buffer, size, cudaHostRegisterPortable);
    }
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = ggml_cuda_memory_info(ctx->device, free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system (read once at init: ggml_cuda_init)
    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = ggml_cuda_info().devices[ctx->device].prop_integrated || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU: each reports the memory of a card of its own of total/N
    ggml_cuda_virtual_memory(ctx->device, free, total);
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    // read once at init (ggml_cuda_init): the scheduler asks the device type for every hosted MoE node of every graph,
    // and a cudaGetDeviceProperties call costs ~1.3 ms on CUDA (2,698 calls in 15 s of MTP generation on an RTX 4090)
    return ggml_cuda_info().devices[ctx->device].prop_integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && ggml_get_op_params_i32(op, 3) == GGML_PREC_F32) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                if (a->type == GGML_TYPE_Q4_G && op->op != GGML_OP_MUL_MAT) {
                    return false; // dense products only (no expert kernels)
                }
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q4_G:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_K:
                    case GGML_TYPE_IQ3_KS:
                    case GGML_TYPE_IQ4_K:
                    case GGML_TYPE_IQ5_K:
                    case GGML_TYPE_IQ6_K:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_KF4:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                // rows kept quantized (ggml_get_rows_raw): CPU only
                if (ggml_is_quantized(op->type)) {
                    return false;
                }
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q4_G:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_K:
                    case GGML_TYPE_IQ3_KS:
                    case GGML_TYPE_IQ4_K:
                    case GGML_TYPE_IQ5_K:
                    case GGML_TYPE_IQ6_K:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_KF4:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL || op->type == GGML_TYPE_KV4) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_Q8_0 || src0_type == GGML_TYPE_Q4_0) && src1_type == GGML_TYPE_F16 &&
                        ggml_is_contiguous(op->src[1]) && op->src[0]->nb[0] == ggml_type_size(src0_type)) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_IQ4_NL || src0_type == GGML_TYPE_Q4_K || src0_type == GGML_TYPE_Q4_G) && src1_type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            return true;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_SSM_CONV_DIL:
            return ggml_cuda_ssm_conv_dil_supported(op);
        case GGML_OP_PLE_MIX:
            return ggml_cuda_ple_mix_supported(op);
        case GGML_OP_DFLASH_CONV:
            return true;
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
#if defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
            return true;
#else
            return op->src[0]->ne[0] <= 1024;
#endif // defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return true;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return true;
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_QSA_SELECT:
            return true;
        case GGML_OP_QSA_DECODE:
            return ggml_cuda_qsa_decode_supported(op);
        case GGML_OP_DRAW:
            return ggml_cuda_draw_supported(op);
        case GGML_OP_WIN_ATTN:
            return ggml_get_op_params_i32(op, 0) == 2 ? ggml_cuda_draft_attn_supported(dev_ctx->device, op) :
                   ggml_get_op_params_i32(op, 0) == 1 ? ggml_cuda_glob_attn_supported(dev_ctx->device, op) : ggml_cuda_win_attn_supported(dev_ctx->device, op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    if (!ggml_cuda_moe_hosted_wait(nullptr, event->context, -1)) {
        CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
    }
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// the gated delta nets' deferred commits made apart, from llama_memory_recurrent (gated_delta_net.cuh); ref: a tensor of
// the device's states
static bool ggml_backend_cuda_gdn_commit(const ggml_tensor * ref, float * const * states, float * const * stashes,
        int n_layers, int S_v, int H, int n_k_heads, int64_t row, int64_t w, int n_prefix, int half) {
    if (ref == nullptr || ref->buffer == nullptr || !ggml_backend_buffer_is_cuda(ref->buffer)) {
        return false;
    }
    const int device = ((const ggml_backend_cuda_buffer_context *) ref->buffer->context)->device;
    return ggml_cuda_gdn_commit_async(device, states, stashes, n_layers, S_v, H, n_k_heads, row, w, n_prefix, half);
}

static void ggml_backend_cuda_gdn_commit_wait(const ggml_tensor * ref) {
    if (ref != nullptr && ref->buffer != nullptr && ggml_backend_buffer_is_cuda(ref->buffer)) {
        ggml_cuda_gdn_commit_wait(((const ggml_backend_cuda_buffer_context *) ref->buffer->context)->device);
    }
}

// GGML_CUDA_DRAFT_HEAD_SCREEN: the 2-bit screening copy of an MTP draft's cut LM head, built when the model is loaded
// (llama, for a head with d2t); false when the variable is off or the head does not qualify (mmvq.cu)
static bool ggml_backend_cuda_head_screen_prepare(const ggml_tensor * w) {
    if (w == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_cuda(w->buffer)) {
        return false;
    }
    const ggml_backend_cuda_buffer_context * buf_ctx = (const ggml_backend_cuda_buffer_context *) w->buffer->context;
    return ggml_cuda_head_screen_prepare(w, buf_ctx->device);
}

// GGML_CUDA_HEAD_PRUNE: the 4-bit copy of a model's LM head (Q8_0), built when the model is loaded (llama, for a head
// without d2t on a CUDA / HIP device); false when the variable is off or the head does not qualify (mmvq.cu)
static bool ggml_backend_cuda_head_prune_prepare(const ggml_tensor * w) {
    if (w == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_cuda(w->buffer)) {
        return false;
    }
    const ggml_backend_cuda_buffer_context * buf_ctx = (const ggml_backend_cuda_buffer_context *) w->buffer->context;
    return ggml_cuda_head_prune_prepare(w, buf_ctx->device);
}

// GGML_CUDA_HEAD_TILES: the q6_K LM head rewritten in place as tiles of 16 rows when the model is loaded (head-tiles.cu)
static bool ggml_backend_cuda_head_tiles_prepare(const ggml_tensor * w) {
    if (w == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_cuda(w->buffer)) {
        return false;
    }
    const ggml_backend_cuda_buffer_context * buf_ctx = (const ggml_backend_cuda_buffer_context *) w->buffer->context;
    return ggml_cuda_head_tiles_prepare(w, buf_ctx->device);
}

// see ggml_backend_cuda_context::nt_weights; GGML_CUDA_NT_WEIGHTS=0: normal loads (with GGML_CUDA_MOE_MALL_PREFETCH: in
// case a non-temporal load, MALL NOALLOC on gfx11, does not hit what the merge's warm-up left in the infinity cache)
static void ggml_backend_cuda_set_weights_read_once(ggml_backend_t backend, bool read_once) {
    static const bool nt_on = !getenv("GGML_CUDA_NT_WEIGHTS") || atoi(getenv("GGML_CUDA_NT_WEIGHTS")) != 0;
    if (backend && ggml_backend_is_cuda(backend)) {
        ((ggml_backend_cuda_context *) backend->context)->nt_weights = read_once && nt_on;
    }
}

// the device memory a weight takes beside its buffer, for --fit (llama_model::memory_breakdown): the tiles of an hc
// matrix (GGML_CUDA_HC_TILES)
static size_t ggml_backend_cuda_dev_weight_extra_bytes(ggml_backend_dev_t dev, const ggml_tensor * t) {
    if (!dev || !t || ggml_backend_dev_backend_reg(dev) != ggml_backend_cuda_reg()) {
        return 0;
    }
    return ggml_cuda_hc_tiles_weight_bytes(t, ((ggml_backend_cuda_device_context *) dev->context)->device);
}

// whether q4_g products run by the tile kernels here (one NVIDIA GPU, Ampere on): the loader then turns q4_K into q4_g
// every card reads KF4 experts in tiles (moe-kf.cu)
static bool ggml_backend_cuda_has_kf4_tiles() {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    for (int i = 0; i < info.device_count; i++) {
        if (!GGML_CUDA_CC_IS_NVIDIA(info.devices[i].cc) || ggml_cuda_highest_compiled_arch(info.devices[i].cc) < GGML_CUDA_CC_AMPERE) {
            return false;
        }
    }
    return info.device_count > 0;
}

static bool ggml_backend_cuda_has_q4g_tiles() {
    return ggml_cuda_info().device_count == 1 &&
        ggml_cuda_q4g_tiles_class(GGML_TYPE_Q4_G, ggml_cuda_info().devices[0].cc, 6656, 6656);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_dev_weight_extra_bytes") == 0) {
        return (void *)ggml_backend_cuda_dev_weight_extra_bytes;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_set_weights_read_once") == 0) {
        return (void *)ggml_backend_cuda_set_weights_read_once;
    }
    if (strcmp(name, "ggml_backend_cuda_runtime_is_hrx") == 0) {
        return (void *)ggml_cuda_runtime_is_hrx;
    }
    if (strcmp(name, "ggml_backend_cuda_has_kf4_tiles") == 0) {
        return (void *)ggml_backend_cuda_has_kf4_tiles;
    }
    if (strcmp(name, "ggml_backend_cuda_has_q4g_tiles") == 0) {
        return (void *)ggml_backend_cuda_has_q4g_tiles;
    }
    if (strcmp(name, "ggml_backend_cuda_gdn_commit") == 0) {
        return (void *)ggml_backend_cuda_gdn_commit;
    }
    if (strcmp(name, "ggml_backend_cuda_gdn_commit_wait") == 0) {
        return (void *)ggml_backend_cuda_gdn_commit_wait;
    }
    if (strcmp(name, "ggml_backend_cuda_head_screen_prepare") == 0) {
        return (void *)ggml_backend_cuda_head_screen_prepare;
    }
    if (strcmp(name, "ggml_backend_cuda_head_prune_prepare") == 0) {
        return (void *)ggml_backend_cuda_head_prune_prepare;
    }
    if (strcmp(name, "ggml_backend_cuda_head_tiles_prepare") == 0) {
        return (void *)ggml_backend_cuda_head_tiles_prepare;
    }
    if (strcmp(name, "ggml_backend_set_tensors_async") == 0) {
        return (void *)ggml_backend_cuda_set_tensors_async;
    }
    if (strcmp(name, "ggml_backend_host_rows_buffer") == 0) {
        return (void *)ggml_cuda_host_rows_buffer;
    }
    if (strcmp(name, "ggml_backend_host_rows_task") == 0) {
        return (void *)ggml_cuda_host_rows_task;
    }
    // the DFlash2 drafter on the GPU (dflash2.cu, Strata's round); not under the HRX runtime by default: no faster than the ggml
    // drafter there (2 Jan. 2027, RX 7900 XT, 2 servers each, t/s native / ggml: Qwen3.8 114 / 119 short, 106 / 115 after 30k;
    // Qwen4 262 / 279 and 229 / 229). Without these entry points LLAMA_DFLASH_PACK is ignored and the ggml drafter runs on the
    // card. GGML_CUDA_DFLASH2_HRX=1: offered (its acceptance is the ggml drafter's since ROCm/hrx-system#3875; 0 before, its
    // kernel arguments at 8 mod 16 read wrong, #3846)
    static const bool df2_hrx = getenv("GGML_CUDA_DFLASH2_HRX") && atoi(getenv("GGML_CUDA_DFLASH2_HRX")) != 0;
    if (!ggml_cuda_runtime_is_hrx() || df2_hrx) {
        static const struct { const char * n; void * f; } df2[] = {
            { "ggml_backend_cuda_dflash2_init",           (void *) ggml_backend_cuda_dflash2_init },
            { "ggml_backend_cuda_dflash2_free",           (void *) ggml_backend_cuda_dflash2_free },
            { "ggml_backend_cuda_dflash2_taps",           (void *) ggml_backend_cuda_dflash2_taps },
            { "ggml_backend_cuda_dflash2_mask_token",     (void *) ggml_backend_cuda_dflash2_mask_token },
            { "ggml_backend_cuda_dflash2_reset",          (void *) ggml_backend_cuda_dflash2_reset },
            { "ggml_backend_cuda_dflash2_set_max_drafts", (void *) ggml_backend_cuda_dflash2_set_max_drafts },
            { "ggml_backend_cuda_dflash2_context_host",   (void *) ggml_backend_cuda_dflash2_context_host },
            { "ggml_backend_cuda_dflash2_draft",          (void *) ggml_backend_cuda_dflash2_draft },
            { "ggml_backend_cuda_dflash2_debug_top",      (void *) ggml_backend_cuda_dflash2_debug_top },
            { "ggml_backend_cuda_dflash2_debug_rows",     (void *) ggml_backend_cuda_dflash2_debug_rows },
        };
        for (const auto & e : df2) {
            if (strcmp(name, e.n) == 0) {
                return e.f;
            }
        }
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
#if !defined(GGML_USE_MUSA)
        ggml_moe_cache_register(&reg);
#endif
    }

    return &reg;
}

void ggml_cuda_qattn_i8_bench(int device);

ggml_backend_t ggml_backend_cuda_init(int device) {
    // the bench of the int8 QSA attention kernel (qattn-i8.cu), then nothing else
    if (getenv("GGML_CUDA_QATTN_BENCH")) {
        ggml_cuda_qattn_i8_bench(device);
        exit(0);
    }
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
