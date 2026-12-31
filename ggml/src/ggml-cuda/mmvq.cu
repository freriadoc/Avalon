#include "moe-kf.cuh"
#include "mmvq.cuh"
#include "head-tiles.cuh"
#include "ggml-backend-impl.h"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "head-screen.cuh"
#include "head-prune.cuh"
#include "head-prune-mma.cuh"
#include "q4g-tiles.cuh"
#include <memory>
#include <string>

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <type_traits>
#include <vector>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_KF4:
            return true;
        default:
            return false;
    }
}

static __device__ __forceinline__ void mmvq_prefetch_l2(const void * p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q4_G:    return vec_dot_q4_g_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_KF4:  return vec_dot_kf4_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        case GGML_TYPE_IQ3_K:   return vec_dot_iq3_k_q8_1;
        case GGML_TYPE_IQ3_KS:  return vec_dot_iq3_ks_q8_1;
        case GGML_TYPE_IQ4_K:   return vec_dot_iq4_k_q8_1;
        case GGML_TYPE_IQ5_K:   return vec_dot_iq5_k_q8_1;
        case GGML_TYPE_IQ6_K:   return vec_dot_iq6_k_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_G:    return VDR_Q4_G_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_K:   return VDR_IQ3_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_KS:  return VDR_IQ3_KS_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_K:   return VDR_IQ4_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ5_K:   return VDR_IQ5_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ6_K:   return VDR_IQ6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        case GGML_TYPE_KF4:  return VDR_KF4_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA2) || defined(RDNA3_5)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
    return MMVQ_PARAMETERS_GB10;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_DGX_SPARK) {
        return MMVQ_PARAMETERS_GB10;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_KF4:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_KF4:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_KF4:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_KF4:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11, int64_t ne01, const ggml_tensor * w) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // GGML_CUDA_Q4G_TILES: the weights in tiles keep mmvq's entries and fusions up to 16 tokens (their own kernels there)
    if (w && ggml_cuda_q4g_tiles_class(type, cc, w->ne[0], w->ne[1]) && !ggml_cuda_q4g_tiles_refused(w)) {
        return ne11 <= ggml_cuda_q4g_tiles_tmax() || ggml_cuda_q4g_tiles_chunk(w, ne11);
    }
    // GGML_CUDA_MMVQ_MAX=N: MMQ from N + 1 columns on, whatever the card and the type (8: the former thresholds of Ampere)
    static const int mmvq_max = getenv("GGML_CUDA_MMVQ_MAX") ? atoi(getenv("GGML_CUDA_MMVQ_MAX")) : -1;
    if (mmvq_max >= 0) {
        return ne11 <= mmvq_max;
    }
    // Ampere (RTX 3090, Muse Glimmer 30B, verification steps on an imposed text): mul_mat_vec_q costs 6.5 ms more a column
    // (it redoes the product for each), MMQ is flat from 3 to 8 columns: 2 columns 28.1 against 34.1 ms a step, 3 columns
    // 34.5 against 33.4, 6 columns 48.2 against 35.7, 8 columns 60.6 against 35.9. Large matrices only (test-backend-ops
    // perf, MUL_MAT_COLD, 3 columns, us a graph, mul_mat_vec_q / MMQ): 19968 x 6656: 959 / 785; 6656 x 19968: 905 / 864;
    // 6656 x 4096: 1044 / 982; 4096 x 6656: 975 / 972; 256 x 6656 (K, V): 240 / 573, MMQ loses there up to 8 columns
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_ADA_LOVELACE &&
            (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q4_G) && ne01 >= 4096) {
        return ne11 <= 2;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DGX_SPARK) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                case GGML_TYPE_KF4:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return halve_iters ? 4 : 2; // halve_iters: a long K loop (Q8_0, see mul_mat_vec_q_switch_ncols_dst)
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                case GGML_TYPE_KF4:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q8_0:
                    // 7900 XT, qwen4exp's Q8_0 products (K 2560 and 6144, 2.5 - 16.5 k rows, weights read cold), replay
                    // of a one-token pass: 8 warps 20.17 ms, 4 warps 19.45 - 19.50, 2 warps 19.18 - 19.26, 1 warp 19.62
                    return 2;
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        // the same Q8_0 products for 2 - 4 columns (MTP verification of 3 tokens): 1 warp 24.65 - 24.79 ms, 2 warps
        // 24.40 - 24.54, 4 warps 24.37 - 24.54, 8 warps 25.17; more rows per block slower (2: 25.0, 4: 25.7).
        // Q8_0 at 2 - 8 columns: 4 warps when mul_mat_vec_q_switch_ncols_dst asks for them (halve_iters), by the shape
        return type == GGML_TYPE_Q8_0 && halve_iters ? 4 : 1;
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    return 1;
}

static constexpr __host__ __device__ int calc_rows_per_block(int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_RDNA3_0 && ncols_dst == 1 && small_k) {
        return nwarps;
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10) {
        switch (ncols_dst) {
            case 1:
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// TEST kdec (16 Dec.): Citron's dense verification (tile_matvec, TOKEN_TILE): a weight block decoded once into int8 codes
// and float factors, then a dp4a dot per column, instead of vec_dot_*_q8_1 per column (scales, nibbles and high bits
// unpacked again for every column). The min term of Q4_K / Q5_K from the q8_1 block's sum (ds.y), as vec_dot_q4_1 does,
// instead of a dp4a of the activations per row. Same lane mapping as vec_dot_*_q8_1 (kbx, iqs).
static constexpr __host__ __device__ bool mmvq_kdec_type(ggml_type type) {
    // IQ4_XS left out: the compiler already hoists its decoding (16 Dec., test-backend-ops perf: equal, 12288 x 8 +3.5 %)
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q4_G || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

struct mmvq_kdec {
    int   v[8];
    float a[2];
    float b[2];
};

static __device__ __forceinline__ void mmvq_k45_scales(const uint8_t * scales_b, const int bq8_offset, uint8_t sc[4]) {
    const uint16_t * scales = (const uint16_t *) scales_b;
    const int j  = bq8_offset/2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * a8 = (const uint8_t *) aux;
    sc[0] = a8[0]; sc[1] = a8[1]; sc[2] = a8[2]; sc[3] = a8[3];
}

template <ggml_type type>
static __device__ __forceinline__ void mmvq_kdec_load(const void * __restrict__ vbq, const int kbx, const int iqs, mmvq_kdec & o) {
    if constexpr (type == GGML_TYPE_Q4_G) {
        const block_q4_g * bq = (const block_q4_g *) vbq + kbx;
        const int bq8_offset = 2 * ((iqs/2) / (QI8_1/2));
        const int * ql = (const int *)(bq->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
        const int vl0 = ql[0], vl1 = ql[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            o.v[2*i+0] = (vl0 >> (4*i)) & 0x0F0F0F0F;
            o.v[2*i+1] = (vl1 >> (4*i)) & 0x0F0F0F0F;
            o.a[i] = bq->d;
            o.b[i] = bq->m * 0.25f;   // a quarter of the block's sum per lane (4 lanes a q8_1 block)
        }
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
        const block_t * bq = (const block_t *) vbq + kbx;
        const int bq8_offset = 2 * ((iqs/2) / (QI8_1/2));
        const int * ql = (const int *)(bq->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
        const int vl0 = ql[0], vl1 = ql[4];
        int vh0 = 0, vh1 = 0;
        if constexpr (type == GGML_TYPE_Q5_K) {
            const int * qh = (const int *)(bq->qh + 4 * ((iqs/2)%4));
            vh0 = qh[0] >> bq8_offset;
            vh1 = qh[4] >> bq8_offset;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            o.v[2*i+0] = (vl0 >> (4*i)) & 0x0F0F0F0F;
            o.v[2*i+1] = (vl1 >> (4*i)) & 0x0F0F0F0F;
            if constexpr (type == GGML_TYPE_Q5_K) {
                o.v[2*i+0] |= ((vh0 >> i) << 4) & 0x10101010;
                o.v[2*i+1] |= ((vh1 >> i) << 4) & 0x10101010;
            }
        }
        uint8_t sc[4];
        mmvq_k45_scales(bq->scales, bq8_offset, sc);
        const float2 dm = __half22float2(bq->dm);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            o.a[i] = dm.x * sc[i];
            o.b[i] = dm.y * sc[2 + i] * 0.25f;   // a quarter of the block's sum per lane (4 lanes a q8_1 block)
        }
    } else {
        static_assert(type == GGML_TYPE_Q6_K, "kdec type");
        const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;
        const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
        const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));
        const int vl = get_int_b2(bq6_K->ql, iqs);
        const int vh = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4)) >> vh_shift;
        const float d = bq6_K->d;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int vil = (vl >> (4*i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4*i)) << 4) & 0x30303030;
            o.v[i] = __vsub4((vil | vih), 0x20202020);
            o.a[i] = d * bq6_K->scales[scale_offset + 4*i];
        }
    }
}

template <ggml_type type>
static __device__ __forceinline__ float mmvq_kdec_dot(const mmvq_kdec & o, const block_q8_1 * __restrict__ bq8_1, const int iqs) {
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q4_G || type == GGML_TYPE_Q5_K) {
        const int bq8_offset = 2 * ((iqs/2) / (QI8_1/2));
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
            const int * q8 = (const int *) bq8i->qs + ((iqs/2)%4);
            const int dot = ggml_cuda_dp4a(o.v[2*i+1], q8[4], ggml_cuda_dp4a(o.v[2*i+0], q8[0], 0));
            const float2 ds = __half22float2(bq8i->ds);
            s += ds.x * (o.a[i] * dot) - o.b[i] * ds.y;
        }
        return s;
    } else {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const block_q8_1 * b = bq8_1 + bq8_offset + 2*i;
            s += __low2float(b->ds) * (o.a[i] * ggml_cuda_dp4a(o.v[i], get_int_b4(b->qs, iqs % QI8_1), 0));
        }
        return s;
    }
}

// TEST k32 (16 Dec.): Citron's tile_matvec shape for the verification's dense products (Q4_K, Q5_K, Q6_K at 2 - 8 columns):
// a lane takes whole sub-blocks of 32 weights (lane, lane + 32, ...), decodes one into 8 int8 words and its factors
// once, then 8 dp4a per column against the column's q8_1 block of the same 32 values; a warp a row, 4 rows a block of
// 128 threads. The min term of Q4_K / Q5_K from the q8_1 block's sum (ds.y). GGML_CUDA_MMVQ_KDEC=2 (default; 1: the
// decode-once path in mul_mat_vec_q's lane mapping, 0: neither).
template <ggml_type type>
static __device__ __forceinline__ void mmvq_k32_load(const void * __restrict__ vrow, const int sb, int v[8], float & a0, float & a1) {
    const int kb = sb / 8, s = sb % 8;
    if constexpr (type == GGML_TYPE_Q4_G) {
        const block_q4_g * b = (const block_q4_g *) vrow + kb;
        const int * ql = (const int *) (b->qs + 32*(s/2));
        const int sh = 4*(s & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = (ql[k] >> sh) & 0x0F0F0F0F;
        }
        a0 = b->d;
        a1 = b->m;
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
        const block_t * b = (const block_t *) vrow + kb;
        const int * ql = (const int *) (b->qs + 32*(s/2));
        const int sh = 4*(s & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = (ql[k] >> sh) & 0x0F0F0F0F;
        }
        if constexpr (type == GGML_TYPE_Q5_K) {
            const int * qh = (const int *) b->qh;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[k] |= ((qh[k] >> s) & 0x01010101) << 4;
            }
        }
        const uint8_t * q = b->scales;
        int sc, m;
        if (s < 4) {
            sc = q[s] & 63;
            m  = q[s + 4] & 63;
        } else {
            sc = (q[s + 4] & 0xF) | ((q[s - 4] >> 6) << 4);
            m  = (q[s + 4] >>  4) | ((q[s]     >> 6) << 4);
        }
        const float2 dm = __half22float2(b->dm);
        a0 = dm.x * sc;
        a1 = dm.y * m;
    } else {
        static_assert(type == GGML_TYPE_Q6_K, "k32 type");
        const block_q6_K * b = (const block_q6_K *) vrow + kb;
        const int h = s / 4, r = s % 4;
        const int qlo = 64*h + 32*(r & 1), shl = 4*(r >> 1), shh = 2*r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lo = (get_int_b2(b->ql + qlo, k) >> shl) & 0x0F0F0F0F;
            const int hi = ((get_int_b2(b->qh + 32*h, k) >> shh) & 0x03030303) << 4;
            v[k] = __vsub4(lo | hi, 0x20202020);
        }
        const float d = b->d;
        a0 = d * b->scales[8*h + 2*r + 0];
        a1 = d * b->scales[8*h + 2*r + 1];
    }
}

template <ggml_type type, int ncols_dst>
__launch_bounds__(128, 1)
static __global__ void mul_mat_vec_q_k32(const void * __restrict__ vx_arg, const block_q8_1 * __restrict__ y, float * __restrict__ dst_arg,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst_arg,
        const ggml_cuda_mm_fusion_args_device fusion) {
    const int lane = threadIdx.x % 32;
    int row  = 4*blockIdx.x + threadIdx.x / 32;
    ggml_cuda_pdl_sync();
    if (row >= nrows_x) {
        return;
    }
    // several matrices in one launch (fusion.multi_n, ggml_cuda_mul_mat_vec_q_multi): the row selects the matrix
    const void * vx = vx_arg;
    float * dst = dst_arg;
    int stride_col_dst = stride_col_dst_arg;
    if (fusion.multi_n > 0) {
        int m = 0;
        while (m + 1 < fusion.multi_n && (uint32_t) row >= fusion.multi_row_end[m]) {
            m++;
        }
        const int shift = m > 0 ? (int) fusion.multi_row_end[m - 1] : 0;
        vx = fusion.multi_x[m];
        dst = fusion.multi_dst[m];
        stride_col_dst = (int) fusion.multi_row_end[m] - shift;
        row -= shift;
    }
    constexpr size_t bs = ggml_cuda_type_traits<type>::bs;
    const char * vrow = (const char *) vx + (size_t) row * stride_row_x * bs;
    const int nsb = ncols_x / 32;
    float sum[ncols_dst] = {0.0f};
    for (int sb = lane; sb < nsb; sb += 32) {
        int v[8];
        float a0, a1;
        mmvq_k32_load<type>(vrow, sb, v, a0, a1);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const block_q8_1 * b = y + (size_t) j*stride_col_y + sb;
            int d0 = 0, d1 = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                d0 = ggml_cuda_dp4a(v[k],     get_int_b4(b->qs, k),     d0);
                d1 = ggml_cuda_dp4a(v[k + 4], get_int_b4(b->qs, k + 4), d1);
            }
            const float2 ds = __half22float2(b->ds);
            if constexpr (type == GGML_TYPE_Q6_K) {
                sum[j] += ds.x * (a0*d0 + a1*d1);
            } else {
                sum[j] += ds.x * (a0 * (d0 + d1)) - a1 * ds.y;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float t = warp_reduce_sum<32>(sum[j]);
        if (lane == 0) {
            dst[(size_t) j*stride_col_dst + row] = t;
        }
    }
}

// k32 for a large matrix (the LM head at verification, 248320 rows; 22 Dec.): the columns' q8_1 codes repacked once a
// block into shared memory (int4 pairs, d and s as float2), 2 LDS.128 a column instead of 8 loads; at 2 - 4 columns
// (stage) the warp first copies its row into shared memory by 16-byte loads. Same lanes, same sums, same order as
// mul_mat_vec_q_k32: same bits. RTX 3090, Q6_K 248320 x 2048, weights cold: 2 / 3 / 4 / 5 / 6 / 8 columns 695 / 795 / 916 /
// 1024 / 1117 / 1330 -> 515 / 618 / 707 / 759 / 853 / 985 us. A warp walks 16 rows, 64 rows a block.
template <ggml_type type, int ncols_dst, bool stage>
__launch_bounds__(128)
static __global__ void mul_mat_vec_q_k32s(const void * __restrict__ vx, const block_q8_1 * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst) {
    extern __shared__ __align__(16) char k32s_sm[];
    const int nsb = ncols_x / 32;
    int4   * sq = (int4 *) k32s_sm;                                  // [ncols_dst][nsb][2]
    float2 * sd = (float2 *) (sq + 2*ncols_dst*nsb);                 // [ncols_dst][nsb]
    char   * sr = (char *) (sd + ncols_dst*nsb);                     // [4][row bytes] (stage)
    constexpr size_t bs = ggml_cuda_type_traits<type>::bs;
    const size_t rbytes = (size_t) stride_row_x * bs;
    ggml_cuda_pdl_sync();
    for (int i = threadIdx.x; i < ncols_dst*nsb; i += 128) {
        const int j = i / nsb, sb = i % nsb;
        const block_q8_1 * b = y + (size_t) j*stride_col_y + sb;
        sq[2*i + 0] = make_int4(get_int_b4(b->qs, 0), get_int_b4(b->qs, 1), get_int_b4(b->qs, 2), get_int_b4(b->qs, 3));
        sq[2*i + 1] = make_int4(get_int_b4(b->qs, 4), get_int_b4(b->qs, 5), get_int_b4(b->qs, 6), get_int_b4(b->qs, 7));
        sd[i] = __half22float2(b->ds);
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    for (int rr = 0; rr < 16; rr++) {
        const int row = 64*blockIdx.x + 16*w + rr;
        if (row >= nrows_x) {
            break;
        }
        const char * vrow = (const char *) vx + (size_t) row * rbytes;
        if constexpr (stage) {
            char * mine = sr + (size_t) w * rbytes;
            __syncwarp();
            const uint4 * src = (const uint4 *) vrow;
            uint4 * d = (uint4 *) mine;
            for (int i = lane; i < (int) (rbytes/16); i += 32) {
                d[i] = src[i];
            }
            __syncwarp();
            vrow = mine;
        }
        float sum[ncols_dst] = {0.0f};
        for (int sb = lane; sb < nsb; sb += 32) {
            int v[8];
            float a0, a1;
            mmvq_k32_load<type>(vrow, sb, v, a0, a1);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int4 q0 = sq[2*(j*nsb + sb) + 0], q1 = sq[2*(j*nsb + sb) + 1];
                int d0 = 0, d1 = 0;
                d0 = ggml_cuda_dp4a(v[0], q0.x, d0); d1 = ggml_cuda_dp4a(v[4], q1.x, d1);
                d0 = ggml_cuda_dp4a(v[1], q0.y, d0); d1 = ggml_cuda_dp4a(v[5], q1.y, d1);
                d0 = ggml_cuda_dp4a(v[2], q0.z, d0); d1 = ggml_cuda_dp4a(v[6], q1.z, d1);
                d0 = ggml_cuda_dp4a(v[3], q0.w, d0); d1 = ggml_cuda_dp4a(v[7], q1.w, d1);
                const float2 ds = sd[j*nsb + sb];
                if constexpr (type == GGML_TYPE_Q6_K) {
                    sum[j] += ds.x * (a0*d0 + a1*d1);
                } else {
                    sum[j] += ds.x * (a0 * (d0 + d1)) - a1 * ds.y;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float t = warp_reduce_sum<32>(sum[j]);
            if (lane == 0) {
                dst[(size_t) j*stride_col_dst + row] = t;
            }
        }
    }
}

// swiglu: the fused gate is a SwiGLU, known when compiled (the generic kernel holds every GLU op, chosen at run time)
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool nt_w = false,
          bool swiglu = false, bool kdec = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst_arg, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    // several matrices in one launch (fusion.multi_n): the block's rows select the matrix and its output
    const void * vx_sel         = vx_ptr;
    float *      dst_sel        = dst_ptr;
    uint32_t     stride_col_dst = stride_col_dst_arg;
    int          row_shift      = 0;
    if (fusion.multi_n > 0) {
        const uint32_t r = calc_rows_per_block(ncols_dst, get_device_table_id(), small_k,
                calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)) * blockIdx.x;
        int m = 0;
        while (m + 1 < fusion.multi_n && r >= fusion.multi_row_end[m]) {
            m++;
        }
        row_shift      = m > 0 ? (int) fusion.multi_row_end[m - 1] : 0;
        vx_sel         = fusion.multi_x[m];
        dst_sel        = fusion.multi_dst[m];
        stride_col_dst = fusion.multi_row_end[m] - row_shift;
    }
    const void    * GGML_CUDA_RESTRICT vx  = vx_sel;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_sel;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    // nt_w: Q8_0 weights read with non-temporal loads (a backend whose weights are read once per token)
    static_assert(!nt_w || type == GGML_TYPE_Q8_0, "nt_w: Q8_0 only");
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = nt_w ? vec_dot_q8_0_q8_1_nt : get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x - row_shift;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    channel_x  = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = swiglu || fusion.gate != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            // a bias: one row for every column (stride 0); an ADD of the result's shape (a residual): each column's row
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * fusion.x_bias_stride_col + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * fusion.gate_bias_stride_col + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            constexpr int pf_dist = 2; // loop iterations, not blocks
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    mmvq_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            mmvq_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

        if constexpr (kdec && mmvq_kdec_type(type)) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                mmvq_kdec w;
                mmvq_kdec_load<type>(vx, kbx_offset + i*stride_row_x + kbx, kqs, w);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j][i] += mmvq_kdec_dot<type>(w, &y[j*stride_col_y + kby], kqs);
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        mmvq_kdec_load<type>(vgate, kbx_offset + i*stride_row_x + kbx, kqs, w);
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            tmp_gate[j][i] += mmvq_kdec_dot<type>(w, &y[j*stride_col_y + kby], kqs);
                        }
                    }
                }
            }
            continue;
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        if constexpr (swiglu) {
                            result *= ggml_cuda_op_silu_single(gate_value);
                        } else {
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (has_fusion) {
        // fusion.q8_dst: the q8_1 of the result too, written by the last block to finish the rows of a q8_1 block (a
        // counter per block, reset by that block) with quantize_q8_1's code on the values in dst, one column after
        // the other; the block of the last rows also writes the padding's blocks (zeros, as quantize_q8_1)
        if (fusion.q8_dst) {
            constexpr int blocks_per_q8 = QK8_1 / rows_per_cuda_block;
            static_assert(QK8_1 % rows_per_cuda_block == 0, "q8_dst: rows per block");
            const uint32_t nrows = stride_col_dst;
            const uint32_t ib = (uint32_t) row0 / QK8_1;
            unsigned * count = fusion.q8_count + ib;
            const float * dst0 = dst - row0;
            ggml_cuda_fence_release_device();
            unsigned prev = 0;
            if (threadIdx.x == 0) {
                prev = atomicAdd(count, 1u);
            }
            prev = __shfl_sync(0xffffffff, prev, 0, warp_size);
            if (prev == blocks_per_q8 - 1 && threadIdx.x < QK8_1) {
                ggml_cuda_fence_acquire_device();
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float xi = dst0[j*stride_col_dst + ib*QK8_1 + threadIdx.x];
                    float amax = fabsf(xi);
                    float sum = xi;
                    amax = warp_reduce_max<QK8_1>(amax);
                    sum  = warp_reduce_sum<QK8_1>(sum);
                    const float  d = amax / 127.0f;
                    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                    block_q8_1 * yq = (block_q8_1 *) fusion.q8_dst + (size_t) j*fusion.q8_stride + ib;
                    yq->qs[threadIdx.x] = q;
                    if (threadIdx.x == 0) {
                        yq->ds = make_half2(d, sum);
                    }
                    if (ib == nrows/QK8_1 - 1) {
                        for (uint32_t b = nrows/QK8_1; b < fusion.q8_stride; ++b) {
                            block_q8_1 * yp = (block_q8_1 *) fusion.q8_dst + (size_t) j*fusion.q8_stride + b;
                            yp->qs[threadIdx.x] = 0;
                            if (threadIdx.x == 0) {
                                yp->ds = make_half2(0.0f, 0.0f);
                            }
                        }
                    }
                }
                if (threadIdx.x == 0) {
                    *count = 0;
                }
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// An address read from memory, declared global: a pointer of unknown address space makes the compiler use slower flat
// loads for everything read through it.
static __device__ __forceinline__ const void * mmvq_global_ptr(uint64_t addr) {
#if defined(GGML_USE_HIP)
    return (const void *) (const __attribute__((address_space(1))) char *) (uintptr_t) addr;
#else
    return (const void *) (uintptr_t) addr;
#endif
}

// entry_ptrs (the MoE cache): ids and gate_ids hold each routed row's entry address (64 bits, 0 for a row the cache does
// not hold) instead of a matrix index, one row per block: the address is read by a scalar load and the blocks inside
// the entry are counted in 32 bits, wherever the cache's ranges lie (the slab, memory lent by the KV cache).
// entry_ptrs: under HIP one warp per block (RDNA3); on NVIDIA up to MMVQ_ENTRY_MAX_WARPS independent warps per block, each
// on its own rows (an SM holds at most 24 blocks: one-warp blocks would leave half of its threads idle)
#if defined(GGML_USE_HIP)
#define MMVQ_ENTRY_MAX_WARPS 1   // 2, 4 or 8 warps per block measured equal on RDNA3 (19 Nov.), and a launch bound of 256
                                 // threads costs the IQ3_K kernel registers
#else
#define MMVQ_ENTRY_MAX_WARPS 8
#endif
// warps per block of the entry_ptrs launches (GGML_CUDA_MMVQ_ENTRY_WARPS, NVIDIA: 1, 2, 4 or 8; default 4)
static int mmvq_entry_warps() {
    static const int w = [] {
        const char * v = getenv("GGML_CUDA_MMVQ_ENTRY_WARPS");
        const int n = v ? atoi(v) : 4;
        return std::max(1, std::min(MMVQ_ENTRY_MAX_WARPS, n));
    }();
    return w;
}

// q8_out (entry_ptrs, one warp per block): the results also written as the q8_1 activation of down (fusion.q8_dst) by the
// last warp to finish the rows of a q8_1 block (a counter per block, fusion.q8_count, reset by that warp), with the code
// of quantize_q8_1 on the values in dst: no warp waits for another
template <ggml_type type, int c_rows_per_block, bool has_fusion, bool has_clamp, bool flat_hits = false, bool entry_ptrs = false,
          bool flat_k = false, bool q8_out = false>
__launch_bounds__((flat_hits ? 2 : entry_ptrs ? MMVQ_ENTRY_MAX_WARPS : get_mmvq_mmid_max_batch_for_device<type>())*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr,
        const int32_t * ids_ptr, const int32_t * act_ids_ptr,
        const void * gate_ptr, const int32_t * gate_ids_ptr,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const float up_min, const float up_max, const float gate_min, const float gate_max) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    const int32_t * GGML_CUDA_RESTRICT act_ids = act_ids_ptr;
    const int32_t * GGML_CUDA_RESTRICT gate_ids = gate_ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    // the shared expert fused by the caller runs in the last grid row (not with flat hits)
    const bool shared_expert = has_fusion && !flat_hits && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t token_idx;
    uint32_t channel_dst;
    uint32_t route_idx;
    if constexpr (flat_hits) {
        token_idx = 0;
        route_idx = blockIdx.y*blockDim.y + threadIdx.y;
        channel_dst = route_idx;
        if (route_idx >= ncols_dst) {
            return;
        }
    } else if constexpr (entry_ptrs) {
        token_idx = 0;
        route_idx = blockIdx.y;
        channel_dst = route_idx;
    } else {
        token_idx = threadIdx.y;
        channel_dst = shared_expert ? 0 : blockIdx.y;
        route_idx = channel_dst + token_idx*ids_stride;
        if (token_idx >= ncols_dst) {
            return;
        }
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    const bool   use_cache_gate = entry_ptrs ? gate_ids_ptr != nullptr : gate_ptr != nullptr;
    bool         use_gate    = use_cache_gate;
    const void  * vgate      = gate_ptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        if (fusion.gate != nullptr) {
            use_gate = true;
            vgate    = shared_expert ? fusion.shared_gate : fusion.gate;
        }
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }
    const int      row0        = c_rows_per_block*(entry_ptrs ? blockIdx.x*blockDim.y + threadIdx.y : blockIdx.x);
    if (entry_ptrs && row0 >= (int) nrows_x) {
        return;   // a warp of the last block past the rows (entry_ptrs: no block-wide synchronization)
    }
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    ggml_cuda_pdl_sync();
    uint32_t channel_x;
    uint32_t channel_gate;
    if constexpr (entry_ptrs) {
        const uint64_t up_entry = ((const uint64_t * GGML_CUDA_RESTRICT) ids_ptr)[route_idx];
        if (up_entry == 0) {
            return; // a row the cache does not hold: computed elsewhere
        }
        vx = mmvq_global_ptr(up_entry);
        if (use_cache_gate) {
            vgate = mmvq_global_ptr(((const uint64_t * GGML_CUDA_RESTRICT) gate_ids_ptr)[route_idx]);
        }
        channel_x    = 0;
        channel_gate = 0;
    } else {
        channel_x = shared_expert ? 0 : ids[route_idx];
        if ((int32_t) channel_x < 0) {
            return; // expert on another device (expert-parallel window): the row is zeroed by the caller
        }
        channel_gate = shared_expert ? 0 : (gate_ids ? gate_ids[route_idx] : channel_x);
    }
    const uint32_t channel_y = act_ids && !shared_expert
        ? act_ids[route_idx]
        : fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;
    const int gate_kbx_offset = channel_gate*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    if constexpr (flat_k) {
        // the (row, chunk) pairs of the block's rows numbered one after the other and dealt to the lanes: a row of
        // 80 chunks takes 2.5 passes of a warp, 2 rows 5 full passes (no lane idles at the end of each row)
        constexpr int lanes_per_block = qi/vdr;
        const int per_row   = blocks_per_row_x * lanes_per_block;
        const int rows_here = min(c_rows_per_block, (int) nrows_x - row0);
        int r = 0;
        int c = threadIdx.x;
        while (c >= per_row) {
            c -= per_row;
            ++r;
        }
        while (r < rows_here) {
            const int kbx = c / lanes_per_block;
            const int kqs = vdr * (c % lanes_per_block);
            const int kby = kbx * (qk/QK8_1);
            const float v = vec_dot_q_cuda(vx, &y[kby], kbx_offset + r*stride_row_x + kbx, kqs);
            float w = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    w = vec_dot_q_cuda(vgate, &y[kby], gate_kbx_offset + r*stride_row_x + kbx, kqs);
                }
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if (i == r) {
                    tmp[i] += v;
                    if constexpr (has_fusion) {
                        tmp_gate[i] += w;
                    }
                }
            }
            c += warp_size;
            while (c >= per_row) {
                c -= per_row;
                ++r;
            }
        }
    } else {
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if (uint32_t(row0 + i) < nrows_x) {
                    tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], gate_kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if (use_cache_gate) {
                    if constexpr (has_clamp) {
                        result = fmaxf(fminf(result, up_max), up_min);
                        gate_value = fmaxf(fminf(gate_value, gate_max), gate_min);
                    }
                    result *= ggml_cuda_op_silu_single(gate_value);
                } else {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (gate_scale) {
                            gate_value *= gate_scale[channel_x];
                        }
                    }
                    if (gate_bias) {
                        gate_value += gate_bias[bias_idx];
                    }
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                            break;
                        default:
                            result *= gate_value;
                            break;
                    }
                }
            }
        }
        if constexpr (flat_hits) {
            dst[route_idx*stride_channel_dst + row0 + threadIdx.x] = result;
        } else {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
        }
    }

    if constexpr (q8_out) {
        constexpr int warps_per_q8 = QK8_1 / c_rows_per_block;
        const uint32_t ib = (uint32_t) row0 / QK8_1;
        unsigned * count = fusion.q8_count + (size_t) channel_dst*fusion.q8_stride + ib;
        ggml_cuda_fence_release_device();
        unsigned prev = 0;
        if (threadIdx.x == 0) {
            prev = atomicAdd(count, 1u);
        }
        prev = __shfl_sync(0xffffffff, prev, 0, warp_size);
        if (prev == warps_per_q8 - 1) {
            ggml_cuda_fence_acquire_device();
            // the code of quantize_q8_1, one lane per value (same reductions, same bits)
            if (threadIdx.x < QK8_1) {
                const float xi = dst[channel_dst*stride_channel_dst + ib*QK8_1 + threadIdx.x];
                float amax = fabsf(xi);
                float sum = xi;
                amax = warp_reduce_max<QK8_1>(amax);
                sum  = warp_reduce_sum<QK8_1>(sum);
                const float  d = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                block_q8_1 * yq = (block_q8_1 *) fusion.q8_dst + (size_t) channel_dst*fusion.q8_stride + ib;
                yq->qs[threadIdx.x] = q;
                if (threadIdx.x == 0) {
                    yq->ds = make_half2(d, sum);
                    *count = 0;
                }
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_cache_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
    if constexpr (!has_clamp) {
        GGML_UNUSED_VARS(up_min, up_max, gate_min, gate_max);
    }
}

// a chunk's entry and its gate's (fusion.chunk_ent, MOE_GROUP_ENTRIES_OFF in mmvq.cuh: with the chunk, one dependent load
// less before the weights; the block's first chunk, blockIdx.y, read before the chunk count) or through its first row
struct mmvq_chunk_ent_reader {
    const uint64_t * ce;
    uint64_t first_up;
    uint64_t first_gate;
    template <bool has_gate>
    static __device__ __forceinline__ mmvq_chunk_ent_reader make(const uint64_t * chunk_ent, const int32_t * groups) {
        mmvq_chunk_ent_reader r;
        const uint64_t * ce = chunk_ent;
        // the table's own mark (an entry table that would not follow its chunk list is never read)
        r.ce = ce && groups[MOE_GROUP_WORDS] == MOE_GROUP_ENT_MAGIC ? ce : nullptr;
        r.first_up   = ce ? ce[3*blockIdx.y] : 0;
        r.first_gate = ce && has_gate ? ce[3*blockIdx.y + 1] : 0;
        return r;
    }
    template <bool has_gate>
    __device__ __forceinline__ void get(const int chunk, const uint64_t * up_entries, const uint64_t * gate_entries,
                                        const uint32_t route0, uint64_t & up, uint64_t & gate) const {
        if (ce) {
            const bool first = chunk == (int) blockIdx.y;
            up   = first ? first_up : ce[3*chunk];
            gate = has_gate ? (first ? first_gate : ce[3*chunk + 1]) : 0;
        } else {
            up   = up_entries[route0];
            gate = has_gate ? gate_entries[route0] : 0;
        }
    }
};

// a chunk's rows (MOE_GROUP_* in mmvq.cuh) in one load of its MOE_GROUP_COLS words, those past nc replaced by its first:
// a load per row, each awaited before the next (the index depended on nc), lengthened the chain before the weights
template <int c_ncols>
static __device__ __forceinline__ void mmvq_chunk_routes(const int32_t * __restrict__ groups, const int chunk, const int nc,
                                                         uint32_t (&routes)[c_ncols]) {
    static_assert(c_ncols == 4, "one 16-byte load");
    int4 r;
    memcpy(&r, groups + 1 + MOE_GROUP_MAX_ROWS + c_ncols*chunk, sizeof(r));
    const int32_t rr[4] = { r.x, r.y, r.z, r.w };
#pragma unroll
    for (int j = 0; j < c_ncols; ++j) {
        routes[j] = (uint32_t) (j < nc ? rr[j] : rr[0]);
    }
}

// the dot products of mul_mat_vec_q_moe_grouped for nc columns (nc fixed: no test between them), warp-reduced
template <ggml_type type, int c_rows_per_block, int c_ncols, int nc, bool has_gate, bool flat_k, int pf = 0>
static __device__ __forceinline__ void mmvq_grouped_dots(
        const void * vx, const void * vgate, const block_q8_1 * const (&y)[c_ncols], const int row0, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t ncols_x,
        float (&tmp)[c_ncols][c_rows_per_block], float (&tmp_gate)[c_ncols][c_rows_per_block]) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    const int kbx_offset = row0*stride_row_x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    if constexpr (flat_k && pf != 0 && type == GGML_TYPE_IQ3_KS) {
        // the same (row, chunk) pairs and dot products, the weight words of the next pair loaded before the dot products
        // of this one: their latency (the weights are read cold) overlaps this pair's work instead of following it
        constexpr int lanes_per_block = qi/vdr;
        const int per_row   = blocks_per_row_x * lanes_per_block;
        const int rows_here = min(c_rows_per_block, (int) nrows_x - row0);
        int r = 0;
        int c = threadIdx.x;
        while (c >= per_row) {
            c -= per_row;
            ++r;
        }
        iq3_ks_words wu = {};
        iq3_ks_words wg = {};
        if (r < rows_here) {
            const int kbx = c / lanes_per_block;
            const int kqs = vdr * (c % lanes_per_block);
            wu = iq3_ks_load(vx, kbx_offset + r*stride_row_x + kbx, kqs);
            if constexpr (has_gate) {
                wg = iq3_ks_load(vgate, kbx_offset + r*stride_row_x + kbx, kqs);
            }
        }
        while (r < rows_here) {
            const int kbx = c / lanes_per_block;
            const int kqs = vdr * (c % lanes_per_block);
            const int kby = kbx * (qk/QK8_1);
            int r2 = r;
            int c2 = c + warp_size;
            while (c2 >= per_row) {
                c2 -= per_row;
                ++r2;
            }
            // this pair's activation words first: the wait for them (the counter of loads is in order) then leaves the
            // next pair's weight words, loaded after them, in flight during the dot products
            iq3_ks_act a[nc];
#pragma unroll
            for (int j = 0; j < nc; ++j) {
                a[j] = iq3_ks_act_load(&y[j][kby], kqs);
            }
            iq3_ks_words nu = wu;
            iq3_ks_words ng = wg;
            if (r2 < rows_here) {
                const int kbx2 = c2 / lanes_per_block;
                const int kqs2 = vdr * (c2 % lanes_per_block);
                nu = iq3_ks_load(vx, kbx_offset + r2*stride_row_x + kbx2, kqs2);
                if constexpr (has_gate) {
                    ng = iq3_ks_load(vgate, kbx_offset + r2*stride_row_x + kbx2, kqs2);
                }
            }
            float v[nc];
            float w[nc];
#pragma unroll
            for (int j = 0; j < nc; ++j) {
                v[j] = vec_dot_iq3_ks_words_act<false>(wu, a[j], kqs);
                w[j] = has_gate ? vec_dot_iq3_ks_words_act<false>(wg, a[j], kqs) : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if (i == r) {
#pragma unroll
                    for (int j = 0; j < nc; ++j) {
                        tmp[j][i] += v[j];
                        tmp_gate[j][i] += w[j];
                    }
                }
            }
            wu = nu;
            wg = ng;
            c = c2;
            r = r2;
        }
    } else if constexpr (flat_k) {
        // the (row, chunk) pairs of the rows dealt to the lanes, as in mul_mat_vec_q_moe
        constexpr int lanes_per_block = qi/vdr;
        const int per_row   = blocks_per_row_x * lanes_per_block;
        const int rows_here = min(c_rows_per_block, (int) nrows_x - row0);
        int r = 0;
        int c = threadIdx.x;
        while (c >= per_row) {
            c -= per_row;
            ++r;
        }
        while (r < rows_here) {
            const int kbx = c / lanes_per_block;
            const int kqs = vdr * (c % lanes_per_block);
            const int kby = kbx * (qk/QK8_1);
            float v[nc];
            float w[nc];
#pragma unroll
            for (int j = 0; j < nc; ++j) {
                v[j] = vec_dot_q_cuda(vx, &y[j][kby], kbx_offset + r*stride_row_x + kbx, kqs);
                w[j] = has_gate ? vec_dot_q_cuda(vgate, &y[j][kby], kbx_offset + r*stride_row_x + kbx, kqs) : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if (i == r) {
#pragma unroll
                    for (int j = 0; j < nc; ++j) {
                        tmp[j][i] += v[j];
                        tmp_gate[j][i] += w[j];
                    }
                }
            }
            c += warp_size;
            while (c >= per_row) {
                c -= per_row;
                ++r;
            }
        }
    } else {
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                if (uint32_t(row0 + i) < nrows_x) {
#pragma unroll
                    for (int j = 0; j < nc; ++j) {
                        tmp[j][i] += vec_dot_q_cuda(vx, &y[j][kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        if constexpr (has_gate) {
                            tmp_gate[j][i] += vec_dot_q_cuda(vgate, &y[j][kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < nc; ++j) {
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_gate) {
                tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
            }
        }
    }
}

// GGML_CUDA_MOE_GU_DOWN (default on; 0: two launches): up / gate / SwiGLU and down of the grouped entries in one launch
// (mul_mat_vec_q_moe_gu_down). chunk_cnt[c]: the up / gate warps done with chunk c (its q8_1 rows for down written);
// chunk_cnt[MOE_GROUP_MAX_ROWS + c]: the down warps done with it, the last of which zeroes both (zero between launches)
static __device__ __forceinline__ void mmvq_gu_chunk_done(unsigned * chunk_cnt, const int chunk) {
    ggml_cuda_fence_release_device();   // this warp's results and q8_1 blocks before its count
    ggml_cuda_syncwarp();
    if (threadIdx.x == 0) {
        atomicAdd(chunk_cnt + chunk, 1u);
    }
}
static __device__ __forceinline__ void mmvq_down_chunk_wait(const unsigned * chunk_cnt, const int chunk, const unsigned target) {
    if (threadIdx.x == 0) {
        while (*(const volatile unsigned *) (chunk_cnt + chunk) < target) {   // a longer pause measured the same
#if defined(GGML_USE_HIP)
            __builtin_amdgcn_s_sleep(2);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#endif
        }
    }
    ggml_cuda_syncwarp();
    ggml_cuda_fence_acquire_device();
}
static __device__ __forceinline__ void mmvq_down_chunk_done(unsigned * chunk_cnt, const int chunk, const unsigned target) {
    if (threadIdx.x == 0 && atomicAdd(chunk_cnt + MOE_GROUP_MAX_ROWS + chunk, 1u) == target - 1) {
        chunk_cnt[chunk] = 0;
        chunk_cnt[MOE_GROUP_MAX_ROWS + chunk] = 0;
    }
}

// entry_ptrs grouped by expert (a verification of several tokens: an expert chosen by 2 or 3 of them has one routed row
// per token): the chunks of the plan's list (groups, MOE_GROUP_* in mmvq.cuh), each computed by one warp that decodes the
// weight blocks once for the chunk's rows. Grid rows stride over the chunks (their count is only known on the device):
// no block starts for an absent row or a row of another chunk. Same results as mul_mat_vec_q_moe (same dot products,
// same order of additions per row).
template <ggml_type type, int c_rows_per_block, bool has_gate, bool has_clamp, bool flat_k, bool q8_out, int pf, bool fused = false>
static __device__ __forceinline__ void mul_mat_vec_q_moe_grouped_body(
        const uint64_t * __restrict__ up_entries, const uint64_t * __restrict__ gate_entries, const void * __restrict__ vy,
        const int32_t * __restrict__ act_ids, const int32_t * __restrict__ groups,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const float up_min, const float up_max, const float gate_min, const float gate_max,
        const int bx, const int by, const int gy, unsigned * chunk_cnt) {
    constexpr int c_ncols = MOE_GROUP_COLS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int row0 = c_rows_per_block*(bx*blockDim.y + threadIdx.y);
    if (row0 >= (int) nrows_x) {
        return;
    }
    ggml_cuda_pdl_sync();
    // the chunks' entries from the table: -1.0 us (IQ3_KS), -0.3 (IQ2_S) per up / gate at 3 tokens; the IQ3_K kernel lost
    // 1.4 us to the code (registers, prologue) even with the table unread: through the chunks' first rows
    constexpr bool chunk_ent_type = type != GGML_TYPE_IQ3_K;
    const mmvq_chunk_ent_reader cer = mmvq_chunk_ent_reader::make<has_gate>(chunk_ent_type ? fusion.chunk_ent : nullptr, groups);
    const int n_chunks = groups[0];
    for (int chunk = by; chunk < n_chunks; chunk += gy) {
        const int nc = groups[1 + chunk];
        uint32_t routes[c_ncols];
        mmvq_chunk_routes<c_ncols>(groups, chunk, nc, routes);
        uint64_t up_entry, gate_entry;
        cer.get<has_gate>(chunk, up_entries, gate_entries, routes[0], up_entry, gate_entry);
        if (up_entry == 0) {
            if constexpr (fused) {
                mmvq_gu_chunk_done(chunk_cnt, chunk);
            }
            continue;   // grouped by their up entries, rows whose entry here (down) the cache does not hold
        }
        const void * vx = mmvq_global_ptr(up_entry);
        const void * vgate = has_gate ? mmvq_global_ptr(gate_entry) : nullptr;
        const block_q8_1 * y[c_ncols];
#pragma unroll
        for (int j = 0; j < c_ncols; ++j) {
            const uint32_t channel_y = act_ids ? act_ids[routes[j]] : fastmodulo(routes[j], nchannels_y);
            y[j] = (const block_q8_1 *) vy + channel_y*stride_channel_y;
        }
        float tmp[c_ncols][c_rows_per_block] = {{0.0f}};
        float tmp_gate[c_ncols][c_rows_per_block] = {{0.0f}};
        // the column count fixed at compile time: straight-line dot products of one weight block, whose loads and
        // decoding the compiler shares (behind a runtime test per column it re-decoded the block for each)
        switch (nc) {
            case 1:  mmvq_grouped_dots<type, c_rows_per_block, c_ncols, 1, has_gate, flat_k, pf>(vx, vgate, y, row0, nrows_x, stride_row_x, ncols_x, tmp, tmp_gate); break;
            case 2:  mmvq_grouped_dots<type, c_rows_per_block, c_ncols, 2, has_gate, flat_k, pf>(vx, vgate, y, row0, nrows_x, stride_row_x, ncols_x, tmp, tmp_gate); break;
            case 3:  mmvq_grouped_dots<type, c_rows_per_block, c_ncols, 3, has_gate, flat_k, pf>(vx, vgate, y, row0, nrows_x, stride_row_x, ncols_x, tmp, tmp_gate); break;
            default: mmvq_grouped_dots<type, c_rows_per_block, c_ncols, c_ncols, has_gate, flat_k, pf>(vx, vgate, y, row0, nrows_x, stride_row_x, ncols_x, tmp, tmp_gate); break;
        }
        if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
#pragma unroll
            for (int j = 0; j < c_ncols; ++j) {
                if (j < nc) {
                    float result = 0.0f;
                    float gate_value = 0.0f;
#pragma unroll
                    for (int i = 0; i < c_rows_per_block; ++i) {
                        if (threadIdx.x == i) {
                            result = tmp[j][i];
                            gate_value = tmp_gate[j][i];
                        }
                    }
                    if constexpr (has_gate) {
                        if constexpr (has_clamp) {
                            result = fmaxf(fminf(result, up_max), up_min);
                            gate_value = fmaxf(fminf(gate_value, gate_max), gate_min);
                        }
                        result *= ggml_cuda_op_silu_single(gate_value);
                    }
                    dst[routes[j]*stride_channel_dst + row0 + threadIdx.x] = result;
                }
            }
        }

        if constexpr (q8_out) {
            // the q8_1 of each row's result for down, as in mul_mat_vec_q_moe (a counter per block of 32 values)
            constexpr int warps_per_q8 = QK8_1 / c_rows_per_block;
            const uint32_t ib = (uint32_t) row0 / QK8_1;
            ggml_cuda_fence_release_device();
#pragma unroll
            for (int j = 0; j < c_ncols; ++j) {
                if (j < nc) {
                    unsigned * count = fusion.q8_count + (size_t) routes[j]*fusion.q8_stride + ib;
                    unsigned prev = 0;
                    if (threadIdx.x == 0) {
                        prev = atomicAdd(count, 1u);
                    }
                    prev = __shfl_sync(0xffffffff, prev, 0, warp_size);
                    if (prev == warps_per_q8 - 1) {
                        ggml_cuda_fence_acquire_device();
                        if (threadIdx.x < QK8_1) {
                            const float xi = dst[routes[j]*stride_channel_dst + ib*QK8_1 + threadIdx.x];
                            float amax = fabsf(xi);
                            float sum = xi;
                            amax = warp_reduce_max<QK8_1>(amax);
                            sum  = warp_reduce_sum<QK8_1>(sum);
                            const float  d = amax / 127.0f;
                            const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                            block_q8_1 * yq = (block_q8_1 *) fusion.q8_dst + (size_t) routes[j]*fusion.q8_stride + ib;
                            yq->qs[threadIdx.x] = q;
                            if (threadIdx.x == 0) {
                                yq->ds = make_half2(d, sum);
                                *count = 0;
                            }
                        }
                    }
                }
            }
        }
        if constexpr (fused) {
            mmvq_gu_chunk_done(chunk_cnt, chunk);
        }
    }
    ggml_cuda_pdl_lc();
    if constexpr (!has_clamp) {
        GGML_UNUSED_VARS(up_min, up_max, gate_min, gate_max);
    }
}

#define MMVQ_GROUPED_ARGS \
        const uint64_t * __restrict__ up_entries, const uint64_t * __restrict__ gate_entries, const void * __restrict__ vy, \
        const int32_t * __restrict__ act_ids, const int32_t * __restrict__ groups, \
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst, \
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x, \
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, \
        const float up_min, const float up_max, const float gate_min, const float gate_max
#define MMVQ_GROUPED_PASS up_entries, gate_entries, vy, act_ids, groups, fusion, dst, ncols_x, nchannels_y, nrows_x, \
        stride_row_x, stride_channel_y, stride_channel_dst, up_min, up_max, gate_min, gate_max, blockIdx.x, blockIdx.y, gridDim.y, nullptr

template <ggml_type type, int c_rows_per_block, bool has_gate, bool has_clamp, bool flat_k, bool q8_out, int pf = 0>
__launch_bounds__(MMVQ_ENTRY_MAX_WARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_grouped(MMVQ_GROUPED_ARGS) {
    mul_mat_vec_q_moe_grouped_body<type, c_rows_per_block, has_gate, has_clamp, flat_k, q8_out, pf>(MMVQ_GROUPED_PASS);
}


// the dot products of mul_mat_vec_q_moe_grouped_ks for nc columns: the block's nwarps warps dealt K as one wide warp
template <ggml_type type, int c_rows_per_block, int c_ncols, int nc, int nwarps, bool has_gate, bool nt_w>
static __device__ __forceinline__ void mmvq_grouped_ks_dots(
        const void * vx, const void * vgate, const block_q8_1 * const (&y)[c_ncols], const int row0, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t ncols_x,
        float (&tmp)[c_ncols][c_rows_per_block], float (&tmp_gate)[c_ncols][c_rows_per_block]) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    // nt_w: the weights read with non-temporal loads, as mul_mat_vec_q's for the main model's Q8_0 products
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = nt_w ? vec_dot_q8_0_q8_1_nt : get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;
    const int tid = threadIdx.y*warp_size + threadIdx.x;
    const int kbx_offset = row0*stride_row_x;
    const int blocks_per_row_x = ncols_x / qk;
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if (uint32_t(row0 + i) < nrows_x) {
#pragma unroll
                for (int j = 0; j < nc; ++j) {
                    tmp[j][i] += vec_dot_q_cuda(vx, &y[j][kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(vgate, &y[j][kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < nc; ++j) {
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_gate) {
                tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
            }
        }
    }
}

// mul_mat_vec_q_moe_grouped for one weight matrix read by every token (the shared expert: a single chunk would leave the
// device a warp per 2 rows, too few loads in flight): nwarps warps per c_rows_per_block rows dealt K as mul_mat_vec_q,
// their sums through shared memory, then the first warp's epilogue (the GLU, the q8_1 of the result) as there
template <ggml_type type, int c_rows_per_block, int nwarps, bool has_gate, bool q8_out, bool nt_w>
__launch_bounds__(nwarps*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_grouped_ks(
        const uint64_t * __restrict__ up_entries, const uint64_t * __restrict__ gate_entries, const void * __restrict__ vy,
        const int32_t * __restrict__ act_ids, const int32_t * __restrict__ groups,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {
    constexpr int c_ncols = MOE_GROUP_COLS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_val = has_gate ? 2 : 1;
    __shared__ float partial[nwarps > 1 ? nwarps - 1 : 1][c_ncols][c_rows_per_block][n_val];

    const int row0 = c_rows_per_block*blockIdx.x;
    volatile uint32_t * side = fusion.side;
    // down's blocks done (fusion.side): the last one marks the publication consumed and stream 1's work done
    const auto side_done = [&]() {
        if constexpr (!has_gate) {
            if (side) {
                __syncthreads();
                if (threadIdx.x == 0 && threadIdx.y == 0) {
                    __threadfence();
                    if (atomicAdd((uint32_t *) side + 4, 1u) + 1 == gridDim.x*gridDim.y) {
                        side[4] = 0;
                        __threadfence();
                        side[1] = side[2];   // the publication k_side_wait took
                        __threadfence();
                    }
                }
            }
        }
    };
    if (row0 >= (int) nrows_x) {
        side_done();
        return;
    }
    // not up / gate: its blocks would wait in every slot of the device, before the main stream's kernels that lead to the
    // publication (it starts as soon as the previous layer's down is done): a one-thread kernel waits (k_side_wait)
    ggml_cuda_pdl_sync();
    const int n_chunks = groups[0];
    for (int chunk = blockIdx.y; chunk < n_chunks; chunk += gridDim.y) {
        const int nc = groups[1 + chunk];
        uint32_t routes[c_ncols];
        mmvq_chunk_routes<c_ncols>(groups, chunk, nc, routes);
        const uint64_t up_entry = up_entries[routes[0]];
        if (up_entry == 0) {
            continue;
        }
        const void * vx = mmvq_global_ptr(up_entry);
        const void * vgate = has_gate ? mmvq_global_ptr(gate_entries[routes[0]]) : nullptr;
        const block_q8_1 * y[c_ncols];
#pragma unroll
        for (int j = 0; j < c_ncols; ++j) {
            const uint32_t channel_y = act_ids ? act_ids[routes[j]] : fastmodulo(routes[j], nchannels_y);
            y[j] = (const block_q8_1 *) vy + channel_y*stride_channel_y;
        }
        float tmp[c_ncols][c_rows_per_block] = {{0.0f}};
        float tmp_gate[c_ncols][c_rows_per_block] = {{0.0f}};
        switch (nc) {
            case 1:  mmvq_grouped_ks_dots<type, c_rows_per_block, c_ncols, 1, nwarps, has_gate, nt_w>(vx, vgate, y, row0, nrows_x, stride_row_x, ncols_x, tmp, tmp_gate); break;
            case 2:  mmvq_grouped_ks_dots<type, c_rows_per_block, c_ncols, 2, nwarps, has_gate, nt_w>(vx, vgate, y, row0, nrows_x, stride_row_x, ncols_x, tmp, tmp_gate); break;
            case 3:  mmvq_grouped_ks_dots<type, c_rows_per_block, c_ncols, 3, nwarps, has_gate, nt_w>(vx, vgate, y, row0, nrows_x, stride_row_x, ncols_x, tmp, tmp_gate); break;
            default: mmvq_grouped_ks_dots<type, c_rows_per_block, c_ncols, c_ncols, nwarps, has_gate, nt_w>(vx, vgate, y, row0, nrows_x, stride_row_x, ncols_x, tmp, tmp_gate); break;
        }
        if constexpr (nwarps > 1) {
            if (threadIdx.y > 0 && threadIdx.x == 0) {
#pragma unroll
                for (int j = 0; j < c_ncols; ++j) {
#pragma unroll
                    for (int i = 0; i < c_rows_per_block; ++i) {
                        partial[threadIdx.y - 1][j][i][0] = tmp[j][i];
                        if constexpr (has_gate) {
                            partial[threadIdx.y - 1][j][i][n_val - 1] = tmp_gate[j][i];
                        }
                    }
                }
            }
            __syncthreads();
            if (threadIdx.y == 0) {
#pragma unroll
                for (int w = 0; w < nwarps - 1; ++w) {
#pragma unroll
                    for (int j = 0; j < c_ncols; ++j) {
#pragma unroll
                        for (int i = 0; i < c_rows_per_block; ++i) {
                            tmp[j][i] += partial[w][j][i][0];
                            if constexpr (has_gate) {
                                tmp_gate[j][i] += partial[w][j][i][n_val - 1];
                            }
                        }
                    }
                }
            }
        }

        if (threadIdx.y == 0) {
            if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
#pragma unroll
                for (int j = 0; j < c_ncols; ++j) {
                    if (j < nc) {
                        float result = 0.0f;
                        float gate_value = 0.0f;
#pragma unroll
                        for (int i = 0; i < c_rows_per_block; ++i) {
                            if (threadIdx.x == i) {
                                result = tmp[j][i];
                                gate_value = tmp_gate[j][i];
                            }
                        }
                        if constexpr (has_gate) {
                            result *= ggml_cuda_op_silu_single(gate_value);
                        }
                        dst[routes[j]*stride_channel_dst + row0 + threadIdx.x] = result;
                    }
                }
            }
            if constexpr (q8_out) {
                constexpr int blocks_per_q8 = QK8_1 / c_rows_per_block;
                const uint32_t ib = (uint32_t) row0 / QK8_1;
                ggml_cuda_fence_release_device();
#pragma unroll
                for (int j = 0; j < c_ncols; ++j) {
                    if (j < nc) {
                        unsigned * count = fusion.q8_count + (size_t) routes[j]*fusion.q8_stride + ib;
                        unsigned prev = 0;
                        if (threadIdx.x == 0) {
                            prev = atomicAdd(count, 1u);
                        }
                        prev = __shfl_sync(0xffffffff, prev, 0, warp_size);
                        if (prev == blocks_per_q8 - 1) {
                            ggml_cuda_fence_acquire_device();
                            if (threadIdx.x < QK8_1) {
                                const float xi = dst[routes[j]*stride_channel_dst + ib*QK8_1 + threadIdx.x];
                                float amax = fabsf(xi);
                                float sum = xi;
                                amax = warp_reduce_max<QK8_1>(amax);
                                sum  = warp_reduce_sum<QK8_1>(sum);
                                const float  d = amax / 127.0f;
                                const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                                block_q8_1 * yq = (block_q8_1 *) fusion.q8_dst + (size_t) routes[j]*fusion.q8_stride + ib;
                                yq->qs[threadIdx.x] = q;
                                if (threadIdx.x == 0) {
                                    yq->ds = make_half2(d, sum);
                                    *count = 0;
                                }
                            }
                        }
                    }
                }
            }
        }
        if constexpr (nwarps > 1) {
            __syncthreads();   // partial is written again for the next chunk
        }
    }
    side_done();
    ggml_cuda_pdl_lc();
}

// vec_dot_iq2_s_q8_1 with the grid read from a copy (in shared memory: mul_mat_vec_q_moe_grouped_half, smem_grid)
static __device__ __forceinline__ float vec_dot_iq2_s_q8_1_grid(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs,
    const uint2 * __restrict__ grid) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;

    const int       qs_packed = get_int_b2(bq2->qs, iqs/2);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq2->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 g = grid[qs[l0/2] | ((qh << (8-l0)) & 0x300)];

        // as vec_dot_iq2_s_q8_1
        const uint32_t sb = signs_packed_8[l0/2];
        const uint32_t one0 = ((sb & 0x0F) * 0x00204081u) & 0x01010101u;
        const uint32_t one1 = ((sb >>   4) * 0x00204081u) & 0x01010101u;
        const uint32_t signs0 = (one0 << 8) - one0;
        const uint32_t signs1 = (one1 << 8) - one1;

        const int grid_l = (g.x ^ signs0) + one0;
        const int grid_h = (g.y ^ signs1) + one1;

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (__mul24(sumi0, ls0) + __mul24(sumi1, ls1) + (sumi0 + sumi1)/2)/4;

    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

// a weight block's dot product for mul_mat_vec_q_moe_grouped_half: IQ2_S with the grid in shared memory, else the type's
template <ggml_type type, bool smem_grid>
static __device__ __forceinline__ float mmvq_half_dot(const void * vx, const block_q8_1 * y, const int kbx, const int kqs,
                                                      const uint2 * grid) {
    if constexpr (smem_grid && type == GGML_TYPE_IQ2_S) {
        return vec_dot_iq2_s_q8_1_grid(vx, y, kbx, kqs, grid);
    } else {
        GGML_UNUSED(grid);
        return get_vec_dot_q_cuda(type)(vx, y, kbx, kqs);
    }
}

// the per-lane dot products of mul_mat_vec_q_moe_grouped_half for nc columns (nc fixed: shared decoding), reduced over
// the 16 lanes of the half-warp: acc for w0 (gate in split mode, else up), acc_g for w1 (gate; unused in split mode)
template <ggml_type type, int c_ncols, int nc, bool two, bool smem_grid, int lanes = 16>
static __device__ __forceinline__ void mmvq_half_dots(
        const void * w0, const void * w1, const block_q8_1 * const (&y)[c_ncols], const int row_off, const int per_row,
        const int t, const uint2 * grid, float (&acc)[c_ncols], float (&acc_g)[c_ncols]) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int lanes_per_block = qi/vdr;
    for (int c = t; c < per_row; c += lanes) {
        const int kbx = c / lanes_per_block;
        const int kqs = vdr * (c % lanes_per_block);
        const int kby = kbx * (qk/QK8_1);
#pragma unroll
        for (int j = 0; j < nc; ++j) {
            acc[j] += mmvq_half_dot<type, smem_grid>(w0, &y[j][kby], row_off + kbx, kqs, grid);
            if constexpr (two) {
                acc_g[j] += mmvq_half_dot<type, smem_grid>(w1, &y[j][kby], row_off + kbx, kqs, grid);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < nc; ++j) {
        acc[j] = warp_reduce_sum<lanes>(acc[j]);
        if constexpr (two) {
            acc_g[j] = warp_reduce_sum<lanes>(acc_g[j]);
        }
    }
}


// up / gate / SwiGLU of the grouped entries, and the q8_1 of the result for down (as mul_mat_vec_q_moe_grouped with
// q8_out), a half-warp (16 lanes) per weight row instead of a warp per 2 rows (Strata's sub-warp rows: a row of K = 2560 is
// 80 chunks, 5 per lane, no lane idle, no row selection per chunk). split_gu: the gate row in the warp's first half and the
// up row in its second, combined by a shuffle (a warp per output row, twice as many warps); else each half does gate and
// up of its own row (2 rows per warp). smem_grid: the IQ2_S grid (8 KiB) copied to shared memory by each block first.
// GGML_CUDA_MOE_GU_MODE (1: half-warp, 2: half-warp split), GGML_CUDA_MOE_SMEM_GRID=1; warp size 32.
// lanes: the lanes of a row (16, or 8 as the down's grouped_sub: 4 rows per warp, a lane over 10 chunks of a K = 2560 row)
template <ggml_type type, bool split_gu, bool smem_grid, bool has_clamp, int lanes, bool fused>
static __device__ __forceinline__ void mmvq_grouped_half_body(
        const uint64_t * __restrict__ up_entries, const uint64_t * __restrict__ gate_entries, const void * __restrict__ vy,
        const int32_t * __restrict__ act_ids, const int32_t * __restrict__ groups,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const float up_min, const float up_max, const float gate_min, const float gate_max,
        const int bx, const int by, const int gy, unsigned * chunk_cnt) {
    constexpr int c_ncols = MOE_GROUP_COLS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "a half-warp is 16 lanes");
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr bool use_grid = smem_grid && type == GGML_TYPE_IQ2_S;
    static_assert(!split_gu || lanes == 16, "split: the gate and up rows in the two halves");
    constexpr int rows_per_warp = split_gu ? 1 : warp_size / lanes;

    __shared__ uint2 s_grid[use_grid ? 1024 : 1];
    if constexpr (use_grid) {
        const int nt  = blockDim.x*blockDim.y;
        const int tid = threadIdx.y*blockDim.x + threadIdx.x;
        for (int i = tid; i < 1024; i += nt) {
            s_grid[i] = ((const uint2 *) iq2s_grid)[i];
        }
        __syncthreads();
    }

    const int warp_row0 = rows_per_warp*(bx*blockDim.y + threadIdx.y);
    if (warp_row0 >= (int) nrows_x) {
        return;
    }
    const int half = threadIdx.x / lanes;
    const int t    = threadIdx.x % lanes;
    const int row  = split_gu ? warp_row0 : warp_row0 + half;
    const bool row_ok = row < (int) nrows_x;
    const int per_row = row_ok ? (int) (ncols_x / qk) * (qi/vdr) : 0;   // the chunks of a row (none past the last row)
    ggml_cuda_pdl_sync();
    const mmvq_chunk_ent_reader cer = mmvq_chunk_ent_reader::make<true>(fusion.chunk_ent, groups);
    const int n_chunks = groups[0];
    for (int chunk = by; chunk < n_chunks; chunk += gy) {
        const int nc = groups[1 + chunk];
        uint32_t routes[c_ncols];
        mmvq_chunk_routes<c_ncols>(groups, chunk, nc, routes);
        uint64_t up_entry, gate_entry;
        cer.get<true>(chunk, up_entries, gate_entries, routes[0], up_entry, gate_entry);
        if (up_entry == 0) {
            if constexpr (fused) {
                mmvq_gu_chunk_done(chunk_cnt, chunk);
            }
            continue;
        }
        const void * vx    = mmvq_global_ptr(up_entry);
        const void * vgate = mmvq_global_ptr(gate_entry);
        const block_q8_1 * y[c_ncols];
#pragma unroll
        for (int j = 0; j < c_ncols; ++j) {
            const uint32_t channel_y = act_ids ? act_ids[routes[j]] : fastmodulo(routes[j], nchannels_y);
            y[j] = (const block_q8_1 *) vy + channel_y*stride_channel_y;
        }
        // split: the gate row in the first half, the up row in the second
        const void * w0 = split_gu ? (half == 0 ? vgate : vx) : vx;
        float acc[c_ncols]   = {0.0f};
        float acc_g[c_ncols] = {0.0f};
        const int row_off = row*stride_row_x;
        switch (nc) {
            case 1:  mmvq_half_dots<type, c_ncols, 1, !split_gu, use_grid, lanes>(w0, vgate, y, row_off, per_row, t, s_grid, acc, acc_g); break;
            case 2:  mmvq_half_dots<type, c_ncols, 2, !split_gu, use_grid, lanes>(w0, vgate, y, row_off, per_row, t, s_grid, acc, acc_g); break;
            case 3:  mmvq_half_dots<type, c_ncols, 3, !split_gu, use_grid, lanes>(w0, vgate, y, row_off, per_row, t, s_grid, acc, acc_g); break;
            default: mmvq_half_dots<type, c_ncols, c_ncols, !split_gu, use_grid, lanes>(w0, vgate, y, row_off, per_row, t, s_grid, acc, acc_g); break;
        }

#pragma unroll
        for (int j = 0; j < c_ncols; ++j) {
            if (j < nc) {
                float up_v;
                float gate_v;
                if constexpr (split_gu) {
                    gate_v = __shfl_sync(0xffffffff, acc[j], 0,  warp_size);
                    up_v   = __shfl_sync(0xffffffff, acc[j], 16, warp_size);
                } else {
                    up_v   = acc[j];
                    gate_v = acc_g[j];
                }
                if (t == 0 && (!split_gu || half == 0) && row_ok) {
                    if constexpr (has_clamp) {
                        up_v   = fmaxf(fminf(up_v, up_max), up_min);
                        gate_v = fmaxf(fminf(gate_v, gate_max), gate_min);
                    }
                    dst[routes[j]*stride_channel_dst + row] = up_v * ggml_cuda_op_silu_single(gate_v);
                }
            }
        }

        // the q8_1 of each row's result for down, as in mul_mat_vec_q_moe (a counter per block of 32 values)
        constexpr int warps_per_q8 = QK8_1 / rows_per_warp;
        const uint32_t ib = (uint32_t) warp_row0 / QK8_1;
        ggml_cuda_fence_release_device();
#pragma unroll
        for (int j = 0; j < c_ncols; ++j) {
            if (j < nc) {
                unsigned * count = fusion.q8_count + (size_t) routes[j]*fusion.q8_stride + ib;
                unsigned prev = 0;
                if (threadIdx.x == 0) {
                    prev = atomicAdd(count, 1u);
                }
                prev = __shfl_sync(0xffffffff, prev, 0, warp_size);
                if (prev == warps_per_q8 - 1) {
                    ggml_cuda_fence_acquire_device();
                    const float xi = dst[routes[j]*stride_channel_dst + ib*QK8_1 + threadIdx.x];
                    float amax = fabsf(xi);
                    float sum = xi;
                    amax = warp_reduce_max<QK8_1>(amax);
                    sum  = warp_reduce_sum<QK8_1>(sum);
                    const float  d = amax / 127.0f;
                    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                    block_q8_1 * yq = (block_q8_1 *) fusion.q8_dst + (size_t) routes[j]*fusion.q8_stride + ib;
                    yq->qs[threadIdx.x] = q;
                    if (threadIdx.x == 0) {
                        yq->ds = make_half2(d, sum);
                        *count = 0;
                    }
                }
            }
        }
        if constexpr (fused) {
            mmvq_gu_chunk_done(chunk_cnt, chunk);
        }
    }
    ggml_cuda_pdl_lc();
    if constexpr (!has_clamp) {
        GGML_UNUSED_VARS(up_min, up_max, gate_min, gate_max);
    }
}

template <ggml_type type, bool split_gu, bool smem_grid, bool has_clamp, int lanes = 16>
__launch_bounds__(MMVQ_ENTRY_MAX_WARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_grouped_half(
        const uint64_t * __restrict__ up_entries, const uint64_t * __restrict__ gate_entries, const void * __restrict__ vy,
        const int32_t * __restrict__ act_ids, const int32_t * __restrict__ groups,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const float up_min, const float up_max, const float gate_min, const float gate_max) {
    mmvq_grouped_half_body<type, split_gu, smem_grid, has_clamp, lanes, false>(up_entries, gate_entries, vy, act_ids, groups, fusion,
        dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_channel_y, stride_channel_dst, up_min, up_max, gate_min, gate_max,
        blockIdx.x, blockIdx.y, gridDim.y, nullptr);
}

// the down products of the grouped entries with `lanes` lanes per weight row (Strata's sub-warp rows: K = 640 is 40 chunks
// of IQ4_NL, 5 per lane at 8 lanes, none idle; a warp per 4 rows runs a second pass over each row with 8 of its 32 lanes
// busy). 32 / lanes rows per warp, the plan's chunk list as mul_mat_vec_q_moe_grouped. GGML_CUDA_MOE_DOWN_LANES (8 or 16).
template <ggml_type type, int lanes, bool fused>
static __device__ __forceinline__ void mmvq_grouped_sub_body(
        const uint64_t * __restrict__ entries, const void * __restrict__ vy, const int32_t * __restrict__ act_ids,
        const int32_t * __restrict__ groups, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint64_t * __restrict__ chunk_ent,
        const int bx, const int by, const int gy, unsigned * chunk_cnt, const unsigned target_gu, const unsigned target_dn) {
    constexpr int c_ncols = MOE_GROUP_COLS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32 && 32 % lanes == 0, "lanes divide a warp of 32");
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int rows_per_warp = warp_size / lanes;

    const int warp_row0 = rows_per_warp*(bx*blockDim.y + threadIdx.y);
    if (warp_row0 >= (int) nrows_x) {
        return;
    }
    const int t   = threadIdx.x % lanes;
    const int row = warp_row0 + threadIdx.x / lanes;
    const bool row_ok = row < (int) nrows_x;
    const int per_row = row_ok ? (int) (ncols_x / qk) * (qi/vdr) : 0;
    ggml_cuda_pdl_sync();
    const mmvq_chunk_ent_reader cer = mmvq_chunk_ent_reader::make<false>(chunk_ent, groups);
    const int n_chunks = groups[0];
    for (int chunk = by; chunk < n_chunks; chunk += gy) {
        if constexpr (fused) {
            mmvq_down_chunk_wait(chunk_cnt, chunk, target_gu);   // chunk's q8_1 rows written by its up / gate warps
        }
        const int nc = groups[1 + chunk];
        uint32_t routes[c_ncols];
        mmvq_chunk_routes<c_ncols>(groups, chunk, nc, routes);
        uint64_t entry, unused;
        cer.get<false>(chunk, entries, nullptr, routes[0], entry, unused);
        if (entry == 0) {
            if constexpr (fused) {
                mmvq_down_chunk_done(chunk_cnt, chunk, target_dn);
            }
            continue;   // grouped by their up entries, rows whose down entry the cache does not hold
        }
        const void * vx = mmvq_global_ptr(entry);
        const block_q8_1 * y[c_ncols];
#pragma unroll
        for (int j = 0; j < c_ncols; ++j) {
            const uint32_t channel_y = act_ids ? act_ids[routes[j]] : fastmodulo(routes[j], nchannels_y);
            y[j] = (const block_q8_1 *) vy + channel_y*stride_channel_y;
        }
        float acc[c_ncols]   = {0.0f};
        float acc_g[c_ncols] = {0.0f};
        const int row_off = row*stride_row_x;
        switch (nc) {
            case 1:  mmvq_half_dots<type, c_ncols, 1, false, false, lanes>(vx, nullptr, y, row_off, per_row, t, nullptr, acc, acc_g); break;
            case 2:  mmvq_half_dots<type, c_ncols, 2, false, false, lanes>(vx, nullptr, y, row_off, per_row, t, nullptr, acc, acc_g); break;
            case 3:  mmvq_half_dots<type, c_ncols, 3, false, false, lanes>(vx, nullptr, y, row_off, per_row, t, nullptr, acc, acc_g); break;
            default: mmvq_half_dots<type, c_ncols, c_ncols, false, false, lanes>(vx, nullptr, y, row_off, per_row, t, nullptr, acc, acc_g); break;
        }
        if (t == 0 && row_ok) {
#pragma unroll
            for (int j = 0; j < c_ncols; ++j) {
                if (j < nc) {
                    dst[routes[j]*stride_channel_dst + row] = acc[j];
                }
            }
        }
        if constexpr (fused) {
            mmvq_down_chunk_done(chunk_cnt, chunk, target_dn);
        }
    }
    ggml_cuda_pdl_lc();
}

// Citron's down shape (kazuho/citron, MIT, qwen4_ffn_down.comp): a block of 4 warps computes 8 output rows at 16 lanes a
// row for MOE_TOK_HITS consecutive routed rows (a token's experts : their entries read before any weight), the blocks
// ordered so that consecutive ones sweep one range of output rows for every group of routed rows before the next
// (VERIFY_POSITIONS). Each routed row's own output, as the grouped kernels. GGML_CUDA_MOE_DOWN_TOK=1 (TEMPORARY, off).
#define MOE_TOK_HITS 8
template <ggml_type type>
__launch_bounds__(128, 1)
static __global__ void mul_mat_vec_q_moe_tok(
        const uint64_t * __restrict__ entries, const void * __restrict__ vy, const int32_t * __restrict__ act_ids,
        float * __restrict__ dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint32_t n_hits) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    const uint32_t job  = blockIdx.y*gridDim.x + blockIdx.x;
    const uint32_t g    = job % gridDim.y;
    const uint32_t tile = job / gridDim.y;
    const int lane = threadIdx.x % 16;
    const int row  = tile*8 + threadIdx.y*2 + threadIdx.x/16;
    const bool row_ok = row < (int) nrows_x;
    const int per_row = (int) (ncols_x / qk) * (qi/vdr);
    ggml_cuda_pdl_sync();
    uint64_t ent[MOE_TOK_HITS];
    const block_q8_1 * y[MOE_TOK_HITS];
#pragma unroll
    for (int h = 0; h < MOE_TOK_HITS; ++h) {
        const uint32_t r = g*MOE_TOK_HITS + h;
        ent[h] = r < n_hits ? entries[r] : 0;
        const uint32_t channel_y = r < n_hits ? (act_ids ? act_ids[r] : fastmodulo(r, nchannels_y)) : 0;
        y[h] = (const block_q8_1 *) vy + channel_y*stride_channel_y;
    }
    float acc[MOE_TOK_HITS];
#pragma unroll
    for (int h = 0; h < MOE_TOK_HITS; ++h) {
        acc[h] = 0.0f;
        if (ent[h] != 0 && row_ok) {
            const void * vx = mmvq_global_ptr(ent[h]);
            for (int c = lane; c < per_row; c += 16) {
                const int kbx = c / (qi/vdr);
                const int kqs = vdr * (c % (qi/vdr));
                acc[h] += vec_dot_q_cuda(vx, &y[h][kbx*(qk/QK8_1)], row*stride_row_x + kbx, kqs);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < MOE_TOK_HITS; ++h) {
        const float v = warp_reduce_sum<16>(acc[h]);
        if (lane == 0 && row_ok && ent[h] != 0) {
            dst[(g*MOE_TOK_HITS + h)*stride_channel_dst + row] = v;
        }
    }
    ggml_cuda_pdl_lc();
}

template <ggml_type type, int lanes>
__launch_bounds__(MMVQ_ENTRY_MAX_WARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_grouped_sub(
        const uint64_t * __restrict__ entries, const void * __restrict__ vy, const int32_t * __restrict__ act_ids,
        const int32_t * __restrict__ groups, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint64_t * __restrict__ chunk_ent) {
    mmvq_grouped_sub_body<type, lanes, false>(entries, vy, act_ids, groups, dst, ncols_x, nchannels_y, nrows_x, stride_row_x,
        stride_channel_y, stride_channel_dst, chunk_ent, blockIdx.x, blockIdx.y, gridDim.y, nullptr, 0, 0);
}

// up / gate / SwiGLU (mmvq_grouped_half_body, or mmvq_grouped_body for a warp per 2 rows) and down (mmvq_grouped_sub_body, 4 lanes a row) of
// the grouped entries in one launch. Blocks [0, gx*gy): up / gate, as grid (gx, gy) of mul_mat_vec_q_moe_grouped_half; the
// next dx*gy: down, as grid (dx, gy) of mul_mat_vec_q_moe_grouped_sub, each chunk once its up / gate warps are done (no
// launch between them, and down's first chunks run during up / gate's last blocks). The down blocks wait only for blocks of
// lower index: dispatched before them (workgroups are dispatched in order), so running or done, and they never wait.
struct mmvq_gu_down_args {
    const uint64_t * up_entries; const uint64_t * gate_entries; const void * act; const int32_t * act_ids;
    const int32_t * groups; float * glu;
    uint32_t ncols_gu; uint3 nchannels_gu; uint32_t nrows_gu; uint32_t stride_row_gu; uint32_t stride_channel_y_gu;
    const uint64_t * down_entries; const void * mid; float * dst; const uint64_t * chunk_ent_down;
    uint32_t ncols_dn; uint3 nchannels_dn; uint32_t nrows_dn; uint32_t stride_row_dn; uint32_t stride_channel_y_dn;
    unsigned * chunk_cnt; uint32_t gx, dx, gy, target_gu, target_dn;
};

#if defined(GGML_USE_HIP)
#define MMVQ_GU_DOWN_VGPR __attribute__((amdgpu_num_vgpr(144)))   // 10 waves per SIMD, as the separate up / gate kernel
#else
#define MMVQ_GU_DOWN_VGPR
#endif
template <ggml_type gtype, ggml_type dtype, bool ghalf, bool gsmem>
__launch_bounds__(MMVQ_ENTRY_MAX_WARPS*ggml_cuda_get_physical_warp_size(), 1) MMVQ_GU_DOWN_VGPR
static __global__ void mul_mat_vec_q_moe_gu_down(const mmvq_gu_down_args a, const ggml_cuda_mm_fusion_args_device fa) {
    const uint32_t ng = a.gx*a.gy;
    if (blockIdx.x < ng) {
        // ghalf: up / gate as mul_mat_vec_q_moe_grouped_half (half-warp rows), else as mul_mat_vec_q_moe_grouped (a warp per
        // 2 rows); 2 rows per warp either way
        if constexpr (ghalf) {
            mmvq_grouped_half_body<gtype, false, gsmem, false, 16, true>(a.up_entries, a.gate_entries, a.act, a.act_ids, a.groups, fa,
                a.glu, a.ncols_gu, a.nchannels_gu, a.nrows_gu, a.stride_row_gu, a.stride_channel_y_gu, a.nrows_gu, 0.0f, 0.0f, 0.0f, 0.0f,
                blockIdx.x % a.gx, blockIdx.x / a.gx, a.gy, a.chunk_cnt);
        } else {
            mul_mat_vec_q_moe_grouped_body<gtype, 2, true, false, true, true, 0, true>(a.up_entries, a.gate_entries, a.act, a.act_ids,
                a.groups, fa, a.glu, a.ncols_gu, a.nchannels_gu, a.nrows_gu, a.stride_row_gu, a.stride_channel_y_gu, a.nrows_gu,
                0.0f, 0.0f, 0.0f, 0.0f, blockIdx.x % a.gx, blockIdx.x / a.gx, a.gy, a.chunk_cnt);
        }
        return;
    }
    const uint32_t i = blockIdx.x - ng;
    // the down at 4 lanes per row (8 rows per warp): more loads in flight per wave, for the 10 waves per SIMD the up / gate
    // body's registers leave it (16 alone); at 8 lanes the fused kernel lost 0.6 to 2.9 us to the two launches
    mmvq_grouped_sub_body<dtype, 4, true>(a.down_entries, a.mid, nullptr, a.groups, a.dst, a.ncols_dn, a.nchannels_dn, a.nrows_dn,
        a.stride_row_dn, a.stride_channel_y_dn, a.nrows_dn, a.chunk_ent_down, i % a.dx, i / a.dx, a.gy, a.chunk_cnt, a.target_gu,
        a.target_dn);
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, bool nt_w = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    // several columns too (the kernel loops over them for the gate and the biases): a dense FFN of a few tokens, e.g.
    // the shared expert of an MTP verification, in one launch instead of gate, up and the GLU
    // a SwiGLU gate by its own kernel: the generic one compiles every GLU op for every column (1823 instructions
    // against 322 unfused, Q8_0, 3 columns)
    if (has_fusion && fusion.gate != nullptr && fusion.glu_op == GGML_GLU_OP_SWIGLU &&
        fusion.x_scale == nullptr && fusion.gate_scale == nullptr) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, nt_w, true>, launch_params,
             vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
             sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
        return;
    }
    if (has_fusion) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, nt_w>, launch_params,
             vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
             sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
        return;
    }

    if constexpr (mmvq_kdec_type(type) && c_ncols_dst > 1 && !nt_w) {
        static const bool kdec_on = [] { const char * e = getenv("GGML_CUDA_MMVQ_KDEC"); return e == nullptr || atoi(e) != 0; }();
        if (kdec_on) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, nt_w, false, true>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, nt_w>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

static bool mmvq_has_existing_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
}


template <ggml_type type, bool has_fusion = false, bool has_clamp = false>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids,
        const int32_t * act_ids, const void * gate,
        const int32_t * gate_ids, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst,
        const float up_min, const float up_max, const float gate_min,
        const float gate_max, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool use_fusion = has_fusion || mmvq_has_existing_fusion(fusion);
    if (use_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true, has_clamp>, launch_params,
            vx, vy, ids, act_ids, gate, gate_ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, up_min, up_max, gate_min, gate_max);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false, false>, launch_params,
            vx, vy, ids, act_ids, gate, gate_ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, up_min, up_max, gate_min, gate_max);
    }
}

// MoE cache entries addressed directly (entry_ptrs): one routed row per block
template <ggml_type type, bool has_gate, bool has_clamp>
static void mul_mat_vec_q_moe_entries_launch(
        const uint64_t * up_entries, const uint64_t * gate_entries, const void * vy, const int32_t * act_ids,
        float * dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t n_hits, const int warp_size,
        const float up_min, const float up_max, const float gate_min, const float gate_max, cudaStream_t stream,
        void * q8_dst = nullptr, uint32_t q8_stride = 0, unsigned * q8_count = nullptr,
        const int32_t * groups = nullptr, const int max_group = 1, const bool dense = false, uint32_t * side = nullptr) {
    // dense: one weight matrix read by every token (the shared expert), K dealt to several warps per row
    // (mul_mat_vec_q_moe_grouped_ks): up / gate 2 warps a block, 1 row; down 1 warp, 1 row; weights read non-temporal
    if constexpr (type == GGML_TYPE_Q8_0 && !has_clamp) {
        if (dense && groups && warp_size == 32) {
            const uint32_t gy = std::max(1u, std::min(n_hits, 2 * n_hits / (uint32_t) std::max(2, max_group)));
            ggml_cuda_mm_fusion_args_device fa{};
            fa.q8_dst = q8_dst;
            fa.q8_stride = q8_stride;
            fa.q8_count = q8_count;
            fa.side = side;
            constexpr int W = has_gate ? 2 : 1, R = 1;
            const dim3 bn((nrows_x + R - 1) / R, gy);
            const dim3 bd(warp_size, W);
            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(bn, bd, 0, stream);
            if constexpr (has_gate) {
                if (q8_dst) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped_ks<type, R, W, true, true, true>, lp, up_entries, gate_entries, vy,
                        act_ids, groups, fa, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_channel_y, stride_channel_dst);
                } else {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped_ks<type, R, W, true, false, true>, lp, up_entries, gate_entries, vy,
                        act_ids, groups, fa, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_channel_y, stride_channel_dst);
                }
            } else {
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped_ks<type, R, W, false, false, true>, lp, up_entries, gate_entries, vy,
                    act_ids, groups, fa, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_channel_y, stride_channel_dst);
            }
            return;
        }
    }
    GGML_ASSERT(!side);   // only the dense kernel waits and signals
    // the chunks' entries written after their list (MOE_GROUP_ENTRIES_OFF): when the list follows the plan whose entries
    // these are (a hosted plan: {up, gate, down} x n_hits, then the list), the role of up_entries in it
    // (-1.0 us per up / gate for IQ3_KS, -0.3 for IQ2_S at 3 tokens, RX 7900 XT; replay -0.2 %)
    const uint64_t * chunk_ent = nullptr;
    if (groups && n_hits > 0) {
        const ptrdiff_t k = (const uint64_t *) groups - up_entries;
        const int role = k > 0 && k % (ptrdiff_t) n_hits == 0 ? 3 - (int) (k / (ptrdiff_t) n_hits) : -1;
        if (role >= 0 && role <= 2 && (!has_gate || (role == 0 && gate_entries == up_entries + n_hits))) {
            chunk_ent = (const uint64_t *) (groups + MOE_GROUP_ENTRIES_OFF) + role;
        }
    }
    // the rows of an expert chosen by several tokens computed together (mul_mat_vec_q_moe_grouped), from 2 tokens, over the
    // plan's chunk list (GGML_CUDA_MOE_GROUPED=0: a row per warp). Grid rows: two per routed expert of a token (2 n_hits /
    // max_group; GGML_CUDA_MOE_GROUP_GRID=N sets it), each striding over the chunks. Default twice the experts of a token,
    // about the distinct experts of a 3-token verification (19.5 of 30 rows): RX 7900 XT, GPU work of a layer's window
    // 198 / 136 / 130 / 129 / 129 us for 1 / 5 / 10 / 20 / 30 grid rows
    static const bool grouped_on = !getenv("GGML_CUDA_MOE_GROUPED") || atoi(getenv("GGML_CUDA_MOE_GROUPED")) != 0;
    static const int group_grid = getenv("GGML_CUDA_MOE_GROUP_GRID") ? atoi(getenv("GGML_CUDA_MOE_GROUP_GRID")) : 0;
    const bool grouped = grouped_on && groups && max_group >= 2 && n_hits <= MOE_GROUP_MAX_ROWS;
    const uint32_t grid_y = !grouped ? n_hits : std::max(1u, std::min(n_hits, group_grid > 0 ? (uint32_t) group_grid : 2 * n_hits / max_group));
    if (q8_dst) {
        // up / gate / GLU and the q8_1 of the result for down: 2 rows per warp (flat_k), as below
        // flat_k deals the (row, chunk) pairs of the 2 rows to the lanes for any K; a K of a warp pass or more per row pair
        // (Qwen4-35B-A3B, K = 2048: 8 blocks of 256, 2 passes for the 4-VDR i-quants)
        GGML_ASSERT(has_gate && nrows_x % QK8_1 == 0 && warp_size == QK8_1 && 2 * (int) (ncols_x / ggml_cuda_type_traits<type>::qk) >=
                    get_vdr_mmvq(type) * warp_size / ggml_cuda_type_traits<type>::qi);
        ggml_cuda_mm_fusion_args_device fa{};
        fa.q8_dst = q8_dst;
        fa.q8_stride = q8_stride;
        fa.q8_count = q8_count;
        fa.chunk_ent = chunk_ent;
        const int w = mmvq_entry_warps();
        const dim3 block_nums((nrows_x / 2 + w - 1) / w, grid_y);
        const dim3 block_dims(warp_size, w);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        // GGML_CUDA_MOE_GU_MODE: 1 a half-warp per row, 2 the same with gate and up as separate rows (mul_mat_vec_q_moe_grouped_half;
        // the i-quants of the experts, 32-lane warps); GGML_CUDA_MOE_SMEM_GRID=1 adds the IQ2_S grid in shared memory
        // defaults per platform, as measured: NVIDIA (RTX 4090) half-warp rows with the grid in shared memory, -1.7 % per step
        // (2 pairs); RDNA3 (one-warp blocks: the grid copied for 2 rows) a warp per 2 rows
#if defined(GGML_USE_HIP)
        // RDNA3, gubench (3 tokens, 25 experts, weights cold): half-warp rows -0.8 us for IQ3_KS, -1.1 for IQ3_K, +1.0 for
        // IQ2_S (19 Nov.); 8 lanes per row (GU_MODE=3) +3.5 us for all three
        constexpr int gu_mode_default = type == GGML_TYPE_IQ3_KS || type == GGML_TYPE_IQ3_K ? 1 : 0;
#else
        constexpr int gu_mode_default = 1;
#endif
        static const int gu_mode = getenv("GGML_CUDA_MOE_GU_MODE") ? atoi(getenv("GGML_CUDA_MOE_GU_MODE")) : gu_mode_default;
        static const bool smem_grid = getenv("GGML_CUDA_MOE_SMEM_GRID") ? atoi(getenv("GGML_CUDA_MOE_SMEM_GRID")) != 0 : gu_mode_default != 0;
        constexpr bool half_types = type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_K || type == GGML_TYPE_IQ3_KS ||
                                    type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS;
        if constexpr (half_types && has_gate) {
            if (grouped && (gu_mode == 1 || gu_mode == 2 || gu_mode == 3) && warp_size == 32) {
                const int rpw = gu_mode == 2 ? 1 : gu_mode == 3 ? 4 : 2;
                const dim3 hb((nrows_x / rpw + w - 1) / w, grid_y);
                const ggml_cuda_kernel_launch_params hp = ggml_cuda_kernel_launch_params(hb, block_dims, 0, stream);
                const auto go = [&](auto kern) {
                    ggml_cuda_kernel_launch(kern, hp, up_entries, gate_entries, vy, act_ids, groups, fa, dst, ncols_x, nchannels_y,
                        nrows_x, stride_row_x, stride_channel_y, stride_channel_dst, up_min, up_max, gate_min, gate_max);
                };
                if (gu_mode == 3) {   // 8 lanes per row (as the down's grouped_sub)
                    smem_grid ? go(mul_mat_vec_q_moe_grouped_half<type, false, true, has_clamp, 8>)
                              : go(mul_mat_vec_q_moe_grouped_half<type, false, false, has_clamp, 8>);
                } else if (gu_mode == 2) {
                    smem_grid ? go(mul_mat_vec_q_moe_grouped_half<type, true, true, has_clamp>)
                              : go(mul_mat_vec_q_moe_grouped_half<type, true, false, has_clamp>);
                } else {
                    smem_grid ? go(mul_mat_vec_q_moe_grouped_half<type, false, true, has_clamp>)
                              : go(mul_mat_vec_q_moe_grouped_half<type, false, false, has_clamp>);
                }
                return;
            }
        }
        if (grouped) {
            // IQ3_KS: the variant that loads the next weight words after the activations and before the dot products
            // (pf 1: 17 VGPR less); RDNA3 takes the half-warp rows above by default
            if constexpr (type == GGML_TYPE_IQ3_KS) {
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped<type, 2, has_gate, has_clamp, true, true, 1>, launch_params,
                    up_entries, gate_entries, vy, act_ids, groups, fa, dst, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_channel_y, stride_channel_dst, up_min, up_max, gate_min, gate_max);
                return;
            }
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped<type, 2, has_gate, has_clamp, true, true>, launch_params,
                up_entries, gate_entries, vy, act_ids, groups, fa, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_channel_y, stride_channel_dst, up_min, up_max, gate_min, gate_max);
            return;
        }
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, 2, has_gate, has_clamp, false, true, true, true>, launch_params,
            nullptr, vy, (const int32_t *) up_entries, act_ids, nullptr, (const int32_t *) gate_entries,
            fa, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, 0, 0, 0, stride_channel_y, stride_channel_dst,
            1, n_hits, up_min, up_max, gate_min, gate_max);
        return;
    }
    // GGML_CUDA_MOE_DOWN_TOK=1 (TEMPORARY): the down at Citron's shape (mul_mat_vec_q_moe_tok)
    if constexpr (!has_gate) {
        static const bool down_tok = getenv("GGML_CUDA_MOE_DOWN_TOK") && atoi(getenv("GGML_CUDA_MOE_DOWN_TOK")) != 0;
        if (down_tok && warp_size == 32 && n_hits > MOE_TOK_HITS) {   // one token: the warp per 4 rows (14.3 against 16.9 us)
            const dim3 tb((nrows_x + 7) / 8, (n_hits + MOE_TOK_HITS - 1) / MOE_TOK_HITS);
            const ggml_cuda_kernel_launch_params tp = ggml_cuda_kernel_launch_params(tb, dim3(warp_size, 4), 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_tok<type>, tp, up_entries, vy, act_ids, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_channel_y, stride_channel_dst, n_hits);
            return;
        }
    }
    // a warp per block; 4 rows per block when the warp covers a row in at most two passes of its K loop (the down of the
    // experts, K = 640: the entry address, the reduction and the write would cost as much as the dot products), else 2
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const bool short_k = (int) (ncols_x / qk) <= 2 * (vdr * warp_size / qi);
    // the others (up / gate, K = 2560) deal the (row, chunk) pairs of their 2 rows to the lanes (flat_k)
    const auto launch = [&](auto rows_tag) {
        constexpr int rows_per_block = decltype(rows_tag)::value;
        constexpr bool flat = rows_per_block == 2;
        const int w = mmvq_entry_warps();
        const dim3 block_nums(((nrows_x + rows_per_block - 1) / rows_per_block + w - 1) / w, grid_y);
        const dim3 block_dims(warp_size, w);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        // GGML_CUDA_MOE_DOWN_LANES (8, 16): the down of the grouped entries with that many lanes per row
        // (mul_mat_vec_q_moe_grouped_sub; i-quants and q2_0, 32-lane warps)
        // default 8: RX 7900 XT, GPU work of a layer's window 128.5 -> 123.4 us, replay of 3 tokens -0.4 % (2 pairs); 0: a warp per 4 rows
        static const int down_lanes = getenv("GGML_CUDA_MOE_DOWN_LANES") ? atoi(getenv("GGML_CUDA_MOE_DOWN_LANES")) : 8;
        constexpr bool sub_types = type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q2_0;
        if constexpr (sub_types && !has_gate) {
            if (grouped && (down_lanes == 8 || down_lanes == 16) && warp_size == 32) {
                const int rpw = 32 / down_lanes;
                const dim3 sb((nrows_x + rpw*w - 1) / (rpw*w), grid_y);
                const ggml_cuda_kernel_launch_params sp = ggml_cuda_kernel_launch_params(sb, block_dims, 0, stream);
                const auto go = [&](auto kern) {
                    ggml_cuda_kernel_launch(kern, sp, up_entries, vy, act_ids, groups, dst, ncols_x, nchannels_y, nrows_x,
                        stride_row_x, stride_channel_y, stride_channel_dst, chunk_ent);
                };
                down_lanes == 8 ? go(mul_mat_vec_q_moe_grouped_sub<type, 8>) : go(mul_mat_vec_q_moe_grouped_sub<type, 16>);
                return;
            }
        }
        if (grouped) {
            ggml_cuda_mm_fusion_args_device fe{};
            fe.chunk_ent = chunk_ent;
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped<type, rows_per_block, has_gate, has_clamp, flat, false>,
                launch_params, up_entries, gate_entries, vy, act_ids, groups, fe, dst, ncols_x,
                nchannels_y, nrows_x, stride_row_x, stride_channel_y, stride_channel_dst, up_min, up_max, gate_min, gate_max);
            return;
        }
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, has_gate, has_clamp, false, true, flat>, launch_params,
            nullptr, vy, (const int32_t *) up_entries, act_ids, nullptr, (const int32_t *) gate_entries,
            ggml_cuda_mm_fusion_args_device{}, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, 0, 0, 0, stride_channel_y, stride_channel_dst,
            1, n_hits, up_min, up_max, gate_min, gate_max);
    };
    if (short_k) {
        launch(std::integral_constant<int, 4>{});
    } else {
        launch(std::integral_constant<int, 2>{});
    }
}

template <ggml_type type, bool nt_w = false>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        // RDNA3 widens simple types to 8 warps for one row; a short row (qwen4exp's shared expert
        // down, K = 640 in Q8_0: 20 blocks for 64 per pass) leaves most of them idle. Giving the
        // warps a row each (rows_per_block = nwarps) measured on the RX 7900 XT: that kernel
        // ~110 GB/s before, generation +1.9 %, same log-probs.
        if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
            return use;
        }

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, nullptr, nullptr, nullptr, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst,
            0.0f, 0.0f, 0.0f, 0.0f, stream);
        return;
    }

    // 2 - 8 columns, Q8_0 on RDNA3: 4 warps a block (halve_iters) or 1, by the shape. 4 warps for few rows of K >= 2048
    // (1024 rows at most: 1-warp blocks keep too few loads in flight; the shared expert's gate / up) and, at 2 - 4
    // columns, for a long row (K >= 5120); 1 warp otherwise: a short row (the shared expert's down, K 640: a 4-warp block
    // walks 32 blocks of 32 values a trip, 12 of them idle) and many rows of K 2048 - 4096. RX 7900 XT, decode products,
    // weights read cold, us, main's table (4 warps at 2 - 4 columns, 1 at 5 - 8) -> this: 2560 x 640 at 4 columns
    // 8.2 -> 6.6, 2560 x 2560 at 2 columns 16.1 -> 13.4, 10240 x 2560 at 4 columns 49.5 -> 47.4, 640 x 2560 at 5
    // columns 7.1 -> 6.5; the LM head (248320 x 2560) loses at 2 - 3 columns (905 -> 929, 922 -> 937) and gains at 4
    // (988 -> 947): it keeps 4 warps at 2 - 3 columns (65536 rows or more).
    // 5 - 8 columns: 2 warps a block (4 below 5 columns).  Q8_0 on NVIDIA: 4 warps for a long K loop over few rows (16
    // trips or more at 2 warps, i.e. K >= 8192, and 512 rows at most: the hyper-connection down products, 10240 x 320 and
    // 8192 x 256): a grid of a few hundred 2-warp blocks, each walking a long row, waits on memory latency (RTX 5060 Ti,
    // 10240 x 320: 4 columns 12.4 us, 5 columns 17.3 with 2 warps, 13.3 with 4).  Shorter rows lose with 4 warps (K
    // 2560 - 6144: up to +12 % at 8 columns), and so do more rows (the same products grouped by the _multi path, 1280
    // rows: +1 to +13 %).  The other HIP tables (RDNA2, RDNA4, GCN) are unchanged.
    const auto launch_cols = [&](auto c_tag) {
        constexpr int c_ncols_dst = decltype(c_tag)::value;
        if constexpr (mmvq_kdec_type(type) && c_ncols_dst > 1 && !nt_w) {
            static const int kdec_mode = [] { const char * e = getenv("GGML_CUDA_MMVQ_KDEC"); return e ? atoi(e) : 2; }();
            if (kdec_mode == 2 && warp_size == 32 && !has_ids && !mmvq_has_existing_fusion(fusion) &&
                    fusion.shared_up == nullptr && nchannels_dst == 1 && nsamples_dst == 1 && ncols_x % 32 == 0) {
                // GGML_CUDA_MMVQ_K32S (default 1 on NVIDIA, 0 on HIP until measured there): the large-matrix form
#if defined(GGML_USE_HIP)
                static const bool k32s_on = getenv("GGML_CUDA_MMVQ_K32S") && atoi(getenv("GGML_CUDA_MMVQ_K32S")) != 0;
#else
                static const bool k32s_on = !getenv("GGML_CUDA_MMVQ_K32S") || atoi(getenv("GGML_CUDA_MMVQ_K32S")) != 0;
#endif // defined(GGML_USE_HIP)
                constexpr bool k32s_stage = c_ncols_dst <= 4;
                const size_t k32s_rbytes = (size_t) stride_row_x * ggml_type_size(type);
                const size_t k32s_smem = (size_t) c_ncols_dst*(ncols_x/32)*(2*sizeof(int4) + sizeof(float2)) + (k32s_stage ? 4*k32s_rbytes : 0);
                if (k32s_on && fusion.multi_n == 0 && nrows_x >= 32768 && k32s_smem <= 48*1024 && k32s_rbytes % 16 == 0 &&
                        (uintptr_t) vx % 16 == 0 && ggml_row_size(type, ncols_x) == k32s_rbytes) {
                    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
                            dim3((nrows_x + 63) / 64, 1, 1), dim3(128, 1, 1), k32s_smem, stream);
                    ggml_cuda_kernel_launch(mul_mat_vec_q_k32s<type, c_ncols_dst, k32s_stage>, launch_params, vx, (const block_q8_1 *) vy, dst,
                            (int) ncols_x, (int) nrows_x, (int) stride_row_x, (int) stride_col_y, (int) stride_col_dst);
                    return;
                }
                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
                        dim3((nrows_x + 3) / 4, 1, 1), dim3(128, 1, 1), 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_k32<type, c_ncols_dst>, launch_params, vx, (const block_q8_1 *) vy, dst,
                        ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, fusion);
                return;
            }
        }
        if constexpr (type == GGML_TYPE_Q8_0) {
            const bool wide_rdna3 = table_id == MMVQ_PARAMETERS_RDNA3_0 &&
                    ((nrows_x <= 1024 && blocks_per_row_x >= 8 * blocks_per_iter_1warp) ||
                     (c_ncols_dst <= 4 && blocks_per_row_x >= 20 * blocks_per_iter_1warp) ||
                     (c_ncols_dst <= 3 && nrows_x >= 65536));
            const bool wide_nvidia = GGML_CUDA_CC_IS_NVIDIA(cc) && table_id == MMVQ_PARAMETERS_GENERIC && c_ncols_dst >= 5 &&
                    nrows_x <= 512 && nchannels_dst == 1 && nsamples_dst == 1 &&
                    blocks_per_row_x >= 16 * calc_nwarps(type, c_ncols_dst, table_id) * blocks_per_iter_1warp;
            if (wide_rdna3 || wide_nvidia) {
                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst,
                                                                            warp_size, table_id, false, true);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, true, nt_w>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                     stride_row_x, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y,
                     stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                     dims.first, dims.second, 0, ids_stride, stream);
                return;
            }
        }
        const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size,
                                                                    table_id);
        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, false, nt_w>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
             stride_row_x, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y,
             stride_channel_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
             dims.first, dims.second, 0, ids_stride, stream);
    };

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters, nt_w>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2:
            launch_cols(std::integral_constant<int, 2>{});
            break;
        case 3:
            launch_cols(std::integral_constant<int, 3>{});
            break;
        case 4:
            launch_cols(std::integral_constant<int, 4>{});
            break;
        case 5:
            launch_cols(std::integral_constant<int, 5>{});
            break;
        case 6:
            launch_cols(std::integral_constant<int, 6>{});
            break;
        case 7:
            launch_cols(std::integral_constant<int, 7>{});
            break;
        case 8:
            launch_cols(std::integral_constant<int, 8>{});
            break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, const bool nt_weights = false) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            if (nt_weights) {
                mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0, true>
                    (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                     nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                     nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
                break;
            }
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_G:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_G>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_KF4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_KF4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_KS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_KS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// ---- GGML_CUDA_DRAFT_HEAD_SCREEN (head-screen.cuh): an MTP draft's cut LM head screened through a 2-bit copy
//
// On by default (=0: the plain mmvq). 1: the head named mtp_head_cut by the graph (qwen4exp's MTP head with d2t), Q8_0, one column, goes
// through the screen when its copy was built at load (ggml_cuda_head_screen_prepare, called by llama for a d2t head):
// the output holds mmvq's exact values for the rows rescored, -inf elsewhere. 2: mmvq's output is kept and the screen
// runs beside it, checked against it on the device (hs_check prints the mismatches and a summary every 256 calls).
// After Basalt's head_proxy (MIT). RX 7900 XT: a head pass 266 -> 85 us warm, 544 -> 306 us cold (standalone test,
// rescored values bit for bit mmvq's); replay-mtp, imposed text, 8 pairs: step 21.348 -> 21.019 ms (8 of 8), draft
// 1.982 -> 1.712 ms, 162.9 -> 157.5 accepted of 600 (2 argmax of 512 missed in the check mode), t/s +0.4 % (6 of 8)
// The copy and the candidates' scratch belong to the weight (one allocation, made before a context sizes the MoE cache
// on the free VRAM): a head used by one stream at a time, as the MTP draft's.

static int ggml_cuda_head_screen_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_DRAFT_HEAD_SCREEN");
        return env ? atoi(env) : 1;   // on by default; =0: the plain mmvq, =2: both, compared
    }();
    return mode;
}

struct ggml_cuda_head_screen_state {
    int          device;
    const void * w;        // the Q8_0 head
    int64_t      n_rows;
    int          n_in;
    int          stride_row;
    int          nwarps;   // mmvq's warps for one column (calc_nwarps): the exact rows' order
    char *       mem;      // the copy's levels and scales, the candidates, 4 counters of the check (mode 2)
    size_t       size;
};

static std::mutex                               g_head_screen_mutex;
static std::vector<ggml_cuda_head_screen_state> g_head_screen_states;

static bool ggml_cuda_head_screen_n_in_supported(const int64_t n_in) {
    return n_in == 2048 || n_in == 2560 || n_in == 4096;
}

bool ggml_cuda_head_screen_prepare(const ggml_tensor * w, const int device) {
    if (ggml_cuda_head_screen_mode() == 0) {
        return false;
    }
    if (w == nullptr || w->data == nullptr || w->type != GGML_TYPE_Q8_0 || w->ne[2] != 1 || w->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !ggml_cuda_head_screen_n_in_supported(w->ne[0]) ||
            w->ne[1] * (w->ne[0] / QK8_0) > INT_MAX) {
        GGML_LOG_WARN("%s: %s (%s, %lld x %lld) not screened: Q8_0 rows of 2048, 2560 or 4096 only\n", __func__,
                w ? w->name : "?", w ? ggml_type_name(w->type) : "?", w ? (long long) w->ne[0] : 0LL,
                w ? (long long) w->ne[1] : 0LL);
        return false;
    }
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);
    const int nwarps = calc_nwarps(GGML_TYPE_Q8_0, 1, table_id);
    // the exact rows repeat mmvq's order for one column: wave32, and not GB10's doubled block (should_halve_iters)
    if (warp_size != 32 || table_id == MMVQ_PARAMETERS_GB10 || (nwarps != 1 && nwarps != 2 && nwarps != 4 && nwarps != 8)) {
        GGML_LOG_WARN("%s: %s not screened: no exact path for this device\n", __func__, w->name);
        return false;
    }

    std::lock_guard<std::mutex> lock(g_head_screen_mutex);
    for (const ggml_cuda_head_screen_state & s : g_head_screen_states) {
        if (s.w == w->data && s.device == device) {
            return true;
        }
    }

    ggml_cuda_head_screen_state s;
    s.device     = device;
    s.w          = w->data;
    s.n_rows     = w->ne[1];
    s.n_in       = (int) w->ne[0];
    s.stride_row = (int) (w->nb[1] / ggml_type_size(GGML_TYPE_Q8_0));
    s.nwarps     = nwarps;
    s.size       = hs_levels_bytes(s.n_rows, s.n_in) + hs_scales_bytes(s.n_rows, s.n_in) + hs_cand_bytes(s.n_rows) +
                   4 * sizeof(unsigned long long);
    s.mem        = nullptr;

    ggml_cuda_set_device(device);
    const cudaError_t err = cudaMalloc((void **) &s.mem, s.size);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: %s not screened: %.1f MiB for its copy not allocated (%s)\n", __func__, w->name,
                s.size / 1048576.0, cudaGetErrorString(err));
        return false;
    }
    // the stream the buffers' uploads use (ggml_backend_cuda_buffer_set_tensor): no stream of its own
    cudaStream_t stream = cudaStreamPerThread;
    CUDA_CHECK(cudaMemsetAsync(s.mem, 0, s.size, stream));
    uint4    * wq = (uint4 *) s.mem;
    uint16_t * sc = (uint16_t *) (s.mem + hs_levels_bytes(s.n_rows, s.n_in));
    const int64_t n_groups = s.n_rows * (s.n_in / QK8_0);
    const dim3 grid((unsigned) ((n_groups + 127) / 128));
    switch (s.n_in) {
        case 2048: hs_pack_q8_0<2048><<<grid, 128, 0, stream>>>((const block_q8_0 *) s.w, s.n_rows, s.stride_row, wq, sc); break;
        case 2560: hs_pack_q8_0<2560><<<grid, 128, 0, stream>>>((const block_q8_0 *) s.w, s.n_rows, s.stride_row, wq, sc); break;
        case 4096: hs_pack_q8_0<4096><<<grid, 128, 0, stream>>>((const block_q8_0 *) s.w, s.n_rows, s.stride_row, wq, sc); break;
        default:   GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    g_head_screen_states.push_back(s);
    GGML_LOG_INFO("%s: %s (%lld rows of %d, Q8_0) screened through a 2-bit copy: %.1f MiB on CUDA%d, exact rows as "
            "mmvq's %d warps%s\n", __func__, w->name, (long long) s.n_rows, s.n_in, s.size / 1048576.0, device, nwarps,
            ggml_cuda_head_screen_mode() == 2 ? " (check mode: mmvq's output kept)" : "");
    return true;
}

void ggml_cuda_head_screen_release(const void * base, const size_t size) {
    std::lock_guard<std::mutex> lock(g_head_screen_mutex);
    for (size_t i = 0; i < g_head_screen_states.size();) {
        const ggml_cuda_head_screen_state & s = g_head_screen_states[i];
        if ((const char *) s.w >= (const char *) base && (const char *) s.w < (const char *) base + size) {
            ggml_cuda_set_device(s.device);
            CUDA_CHECK(cudaFree(s.mem));
            g_head_screen_states.erase(g_head_screen_states.begin() + i);
        } else {
            i++;
        }
    }
}

// The screen's mode for this product (0: mmvq), and the state of its weight.
static int ggml_cuda_head_screen_applies(const int device, const ggml_tensor * src0, const ggml_tensor * dst,
        ggml_cuda_head_screen_state & state) {
    const int mode = ggml_cuda_head_screen_mode();
    if (mode == 0 || src0->type != GGML_TYPE_Q8_0 || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            strcmp(dst->name, "mtp_head_cut") != 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(g_head_screen_mutex);
    for (const ggml_cuda_head_screen_state & s : g_head_screen_states) {
        if (s.w == src0->data && s.device == device && s.n_rows == src0->ne[1] && s.n_in == src0->ne[0]) {
            state = s;
            return mode;
        }
    }
    return 0;
}

template <int N_IN>
static void ggml_cuda_head_screen_launch(const ggml_cuda_head_screen_state & s, const block_q8_1 * y, float * out,
        cudaStream_t stream) {
    const int      tiles = (int) hs_tiles(s.n_rows);
    const uint4  * wq    = (const uint4 *) s.mem;
    const uint32_t * sc  = (const uint32_t *) (s.mem + hs_levels_bytes(s.n_rows, s.n_in));
    float2       * cand  = (float2 *) (s.mem + hs_levels_bytes(s.n_rows, s.n_in) + hs_scales_bytes(s.n_rows, s.n_in));
    const int      nc    = tiles * HS_PER;

    hs_score<N_IN><<<tiles, HS_SCORE_THREADS, 0, stream>>>(wq, sc, y, (int) s.n_rows, cand, out);
    switch (s.nwarps) {
        case 1: hs_final<N_IN, 1><<<1, HS_FINAL_THREADS, 0, stream>>>(s.w, s.stride_row, y, cand, nc, out); break;
        case 2: hs_final<N_IN, 2><<<1, HS_FINAL_THREADS, 0, stream>>>(s.w, s.stride_row, y, cand, nc, out); break;
        case 4: hs_final<N_IN, 4><<<1, HS_FINAL_THREADS, 0, stream>>>(s.w, s.stride_row, y, cand, nc, out); break;
        case 8: hs_final<N_IN, 8><<<1, HS_FINAL_THREADS, 0, stream>>>(s.w, s.stride_row, y, cand, nc, out); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_head_screen_run(const ggml_cuda_head_screen_state & s, const void * y_q8_1, float * out,
        cudaStream_t stream) {
    const block_q8_1 * y = (const block_q8_1 *) y_q8_1;
    switch (s.n_in) {
        case 2048: ggml_cuda_head_screen_launch<2048>(s, y, out, stream); break;
        case 2560: ggml_cuda_head_screen_launch<2560>(s, y, out, stream); break;
        case 4096: ggml_cuda_head_screen_launch<4096>(s, y, out, stream); break;
        default:   GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_head_screen_check(const ggml_cuda_head_screen_state & s, const float * exact, const float * screen,
        cudaStream_t stream) {
    unsigned long long * stats = (unsigned long long *) (s.mem + s.size - 4 * sizeof(unsigned long long));
    hs_check<<<1, 1024, 0, stream>>>(exact, screen, (int) s.n_rows, stats);
    CUDA_CHECK(cudaGetLastError());
}

// ---- GGML_CUDA_HEAD_PRUNE (head-prune.cuh): the LM head rewritten in place at load as two 4-bit planes, read whole
// (hp_full) or, when the sampler takes its k best rows, pruned
//
// 1: on (no byte more of VRAM: each row's planes take the row's own bytes; a small buffer for the candidates and the list);
// 2: the pruned output checked against hp_full's (hp_check). On by default. A product is pruned when llama
// marks it (op_params[4] = k, build_sampling: every output row sampled on the device by a greedy or a top-k).
// Every product with the head goes through the planes (ggml_cuda_mul_mat routes it here, chunks of <= 8 columns; no
// fusion); a read of its bytes (ggml_backend_tensor_get: the MTP draft's head cut from it) gets the Q8_0 rows back
// (ggml_cuda_head_prune_fix_get).

static int ggml_cuda_head_prune_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_HEAD_PRUNE");
#if defined(GGML_USE_HIP)
        return env ? atoi(env) : 1;   // RX 7900 XT, Qwen4 + MTP: the step -2.9 % (greedy), -1.5 % (top-k 20), -0.9 % (no -bs)
#else
        return env ? atoi(env) : 1;   // RTX 3090, Qwen4 IQ4_K + DFlash2: the step 7.95 -> 7.52 ms
#endif // defined(GGML_USE_HIP)
    }();
    return mode;
}

struct ggml_cuda_head_prune_state {
    int          device;
    const void * w;
    int64_t      n_rows;
    int          n_in;
    char *       mem;    // candidates, thresholds and best scores (HP_MAX_COLS each), 8 counters of the check, the list
                         // of rows computed (count, then rows)
    size_t       size;
};

static std::mutex                              g_head_prune_mutex;
static std::vector<ggml_cuda_head_prune_state> g_head_prune_states;
static std::atomic<int>                        g_head_prune_n{0};

static size_t hp_tau_offset(const ggml_cuda_head_prune_state & s) {
    return hp_cand_bytes(s.n_rows);
}

bool ggml_cuda_head_prune_prepare(const ggml_tensor * w, const int device) {
    if (ggml_cuda_head_prune_mode() == 0) {
        return false;
    }
    if (w == nullptr || w->data == nullptr || w->type != GGML_TYPE_Q8_0 || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->view_src != nullptr || !ggml_is_contiguous(w) || (w->ne[0] != 2048 && w->ne[0] != 2560) ||
            w->ne[1] < 4096 || w->ne[1] * (w->ne[0] / QK8_0) > INT_MAX) {
        GGML_LOG_WARN("%s: %s (%s, %lld x %lld) not pruned: Q8_0 rows of 2048 or 2560 only\n",
                __func__, w ? w->name : "?", w ? ggml_type_name(w->type) : "?", w ? (long long) w->ne[0] : 0LL,
                w ? (long long) w->ne[1] : 0LL);
        return false;
    }
    if (ggml_cuda_info().devices[device].warp_size != 32) {
        GGML_LOG_WARN("%s: %s not pruned: wave32 only\n", __func__, w->name);
        return false;
    }
    if (hp_tiled((int) w->ne[0]) && (w->ne[1] % 16 != 0 || !hp_score_mma_arch(device))) {
        return false;   // laid out for the tensor cores
    }
    std::lock_guard<std::mutex> lock(g_head_prune_mutex);
    for (const ggml_cuda_head_prune_state & s : g_head_prune_states) {
        if (s.w == w->data && s.device == device) {
            return true;
        }
    }
    ggml_cuda_head_prune_state s;
    s.device = device;
    s.w      = w->data;
    s.n_rows = w->ne[1];
    s.n_in   = (int) w->ne[0];
    s.size   = hp_tau_offset(s) + 2 * HP_MAX_COLS * sizeof(float) + 8 * sizeof(unsigned long long) +
               (s.n_rows + 1) * sizeof(int);
    s.mem    = nullptr;

    ggml_cuda_set_device(device);
    const cudaError_t err = cudaMalloc((void **) &s.mem, s.size);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: %s not pruned: %.1f MiB not allocated (%s)\n", __func__, w->name, s.size / 1048576.0,
                cudaGetErrorString(err));
        return false;
    }
    cudaStream_t stream = cudaStreamPerThread;
    CUDA_CHECK(cudaMemsetAsync(s.mem, 0, s.size, stream));
    // each row in place, a block per row
    hp_to_planes<<<(unsigned) s.n_rows, s.n_in / QK8_0, 0, stream>>>((char *) s.w, s.n_in / QK8_0);
    if (hp_tiled(s.n_in)) {
        hp_to_tiles<<<(unsigned) (s.n_rows / 8), 256, 0, stream>>>((char *) s.w);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    g_head_prune_states.push_back(s);
    g_head_prune_n.store((int) g_head_prune_states.size());
    GGML_LOG_INFO("%s: %s (%lld rows of %d, Q8_0) rewritten in place as 4-bit planes, pruned when the sampler takes its "
            "best rows (%.1f MiB of candidates and list on CUDA%d)%s\n", __func__, w->name, (long long) s.n_rows, s.n_in,
            s.size / 1048576.0, device, ggml_cuda_head_prune_mode() == 2 ? " (check mode: the whole head kept)" : "");
    return true;
}

void ggml_cuda_head_prune_release(const void * base, const size_t size) {
    std::lock_guard<std::mutex> lock(g_head_prune_mutex);
    for (size_t i = 0; i < g_head_prune_states.size();) {
        const ggml_cuda_head_prune_state & s = g_head_prune_states[i];
        if ((const char *) s.w >= (const char *) base && (const char *) s.w < (const char *) base + size) {
            ggml_cuda_set_device(s.device);
            CUDA_CHECK(cudaFree(s.mem));
            g_head_prune_states.erase(g_head_prune_states.begin() + i);
        } else {
            i++;
        }
    }
    g_head_prune_n.store((int) g_head_prune_states.size());
}

// the state of a head in planes holding [p, p + n) (nullptr: none)
static bool ggml_cuda_head_prune_find(const void * p, ggml_cuda_head_prune_state & state) {
    if (g_head_prune_n.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_head_prune_mutex);
    for (const ggml_cuda_head_prune_state & s : g_head_prune_states) {
        const size_t bytes = (size_t) s.n_rows * hp_row_bytes(s.n_in);
        if ((const char *) p >= (const char *) s.w && (const char *) p < (const char *) s.w + bytes) {
            state = s;
            return true;
        }
    }
    return false;
}

bool ggml_cuda_head_prune_planar(const ggml_tensor * src0) {
    ggml_cuda_head_prune_state s;
    return src0->type == GGML_TYPE_Q8_0 && ggml_cuda_head_prune_find(src0->data, s);
}

bool ggml_cuda_head_prune_planar_ptr(const void * data) {
    ggml_cuda_head_prune_state s;
    return data != nullptr && ggml_cuda_head_prune_find(data, s);
}

// A read of the head's bytes: the Q8_0 rows rebuilt from the planes of the rows it covers
void ggml_cuda_head_prune_fix_get(const ggml_tensor * t, void * data, const size_t offset, const size_t size) {
    ggml_cuda_head_prune_state s;
    if (size == 0 || !ggml_cuda_head_prune_find(t->data, s)) {
        return;
    }
    const int    ng  = s.n_in / QK8_0;
    const size_t rb  = hp_row_bytes(s.n_in);
    const size_t off = (size_t) ((const char *) t->data - (const char *) s.w) + offset;
    const size_t al  = hp_tiled(s.n_in) ? 8 : 1;    // rows that share their bytes
    const size_t r0  = off / rb / al * al;
    const size_t r1  = std::min<size_t>(((off + size + rb - 1) / rb + al - 1) / al * al, (size_t) s.n_rows);
    std::vector<uint8_t> planes((r1 - r0) * rb), rows((r1 - r0) * rb);
    ggml_cuda_set_device(s.device);
    CUDA_CHECK(cudaMemcpy(planes.data(), (const char *) s.w + r0 * rb, planes.size(), cudaMemcpyDeviceToHost));
    for (size_t r = 0; r < r1 - r0; ++r) {
        const uint8_t * rp = planes.data() + r * rb;
        block_q8_0    * rq = (block_q8_0 *) (rows.data() + r * rb);
        for (int g = 0; g < ng; ++g) {
            const uint8_t * ha = planes.data() + hp_at_a(s.n_in, r, g);
            const uint8_t * hb = rp + hp_off_b(ng) + (size_t) g * 8;
            const uint8_t * l  = rp + hp_off_l(ng) + (size_t) g * 16;
            block_q8_0 & b = rq[g];
            memcpy(&b.d, planes.data() + hp_at_d(s.n_in, r, g), sizeof(b.d));
            for (int c = 0; c < 4; ++c) {
                for (int bb = 0; bb < 4; ++bb) {
                    const int sh = 4 * (c & 1), ul = l[4 * c + bb];
                    const int a = ha[4 * (c >> 1) + bb] >> sh, e = hb[4 * (c >> 1) + bb] >> sh;
                    const int u0 = (a & 3) << 2 | (e & 3), u1 = (a & 12) | ((e >> 2) & 3);
                    b.qs[8 * c + bb]     = (int8_t) (16 * (u0 - 8) + (ul & 15));
                    b.qs[8 * c + 4 + bb] = (int8_t) (16 * (u1 - 8) + (ul >> 4));
                }
            }
        }
    }
    memcpy(data, rows.data() + (off - r0 * rb), size);
}

// GGML_CUDA_HEAD_PRUNE_BITS (2): the bits of the codes that score the rows; 4: the exact bound
static bool ggml_cuda_head_prune_wide(const int k) {
    static const int bits = getenv("GGML_CUDA_HEAD_PRUNE_BITS") ? atoi(getenv("GGML_CUDA_HEAD_PRUNE_BITS")) : 2;
    return k > 0 && k <= HP_MAX_K && bits == 2;
}

// k for a product with the head: the rows the sampler reads, 0 if it may read any or pruning does not pay
static int ggml_cuda_head_prune_k(const ggml_tensor * dst) {
    // GGML_CUDA_HEAD_PRUNE_MAX_K (20): past it the rows computed cost more than the pruning saves (RX 7900 XT, Qwen4, 4 - 5
    // columns: k 1 0.03 % of the rows, k 5 ~5 %, k 20 ~13 %, k 40 ~35 %: 490 + 20 + 150 - 770 us against mmvq's 740)
    static const int max_k = getenv("GGML_CUDA_HEAD_PRUNE_MAX_K") ? atoi(getenv("GGML_CUDA_HEAD_PRUNE_MAX_K")) : 20;
    const int k = dst->op == GGML_OP_MUL_MAT ? ggml_get_op_params_i32(dst, 4) : 0;
    return ggml_cuda_head_prune_wide(k) || (k > 0 && k <= std::min(max_k, HP_MAX_K)) ? k : 0;
}

// the product being run: its activation, and the column of the scores already made for it (-1: none; head-prune-mma.cu)
struct ggml_cuda_head_prune_x { const float * x = nullptr; int64_t ldx = 0; void * scratch = nullptr; int col = -1; };
static thread_local ggml_cuda_head_prune_x g_head_prune_x;

static int hp_grid(const ggml_cuda_head_prune_state & s) {
    static const int grid_mul = getenv("GGML_CUDA_HEAD_PRUNE_GRID") ? atoi(getenv("GGML_CUDA_HEAD_PRUNE_GRID")) : 16;
    const int tiles = (int) hp_tiles(s.n_rows);
    return std::min((tiles + HP_SCORE_WARPS - 1) / HP_SCORE_WARPS, grid_mul * ggml_cuda_info().devices[s.device].nsm);
}

template <int N_IN, int T>
static void ggml_cuda_head_prune_launch(const ggml_cuda_head_prune_state & s, const block_q8_1 * y, const int stride_col_y,
        float * out, const int stride_col_dst, const int k, cudaStream_t stream) {
    const int      tiles = (int) hp_tiles(s.n_rows);
    const char   * wp    = (const char *) s.w;
    if (k == 0) {
        static const int grid_full = getenv("GGML_CUDA_HEAD_PRUNE_GRID_FULL") ? atoi(getenv("GGML_CUDA_HEAD_PRUNE_GRID_FULL")) : 16;
        const int n_groups = (int) ((s.n_rows + HP_RU - 1) / HP_RU);
        const int grid = std::min((n_groups + HP_SCORE_WARPS - 1) / HP_SCORE_WARPS,
                grid_full * ggml_cuda_info().devices[s.device].nsm);
        static const int ru = getenv("GGML_CUDA_HEAD_PRUNE_RU") ? atoi(getenv("GGML_CUDA_HEAD_PRUNE_RU")) : 4;
        if (ru == 8) {
            hp_full<N_IN, T, 8><<<std::min(grid, (n_groups / 2 + HP_SCORE_WARPS - 1) / HP_SCORE_WARPS), HP_SCORE_WARPS * 32,
                0, stream>>>(wp, y, stride_col_y, (int) s.n_rows, out, stride_col_dst);
        } else if (ru == 2) {
            hp_full<N_IN, T, 2><<<grid, HP_SCORE_WARPS * 32, 0, stream>>>(wp, y, stride_col_y, (int) s.n_rows, out,
                stride_col_dst);
        } else {
            hp_full<N_IN, T, 4><<<grid, HP_SCORE_WARPS * 32, 0, stream>>>(wp, y, stride_col_y, (int) s.n_rows, out,
                stride_col_dst);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    float2       * cand  = (float2 *) s.mem;
    float        * tau   = (float *) (s.mem + hp_tau_offset(s));
    unsigned     * gmax  = (unsigned *) (tau + HP_MAX_COLS);
    int * list = (int *) (s.mem + hp_tau_offset(s) + 2 * HP_MAX_COLS * sizeof(float) + 8 * sizeof(unsigned long long));
    const int nsm  = ggml_cuda_info().devices[s.device].nsm;
    const bool wide = ggml_cuda_head_prune_wide(k);
    // (missed over 3,000 states of Qwen4: the best row 0 of 3,000; at k 20, 9 rows of 60,000 with 256, 1 with 512, 0 with 1024)
    const int m    = wide ? (k == 1 ? HP_WIDE : k <= 10 ? 2 * HP_WIDE : 8 * HP_WIDE) : std::min(k + HP_EXTRA, HP_LIST);

    const ggml_cuda_head_prune_x & px = g_head_prune_x;
    if (wide && px.col >= 0) {   // scored with the product's other columns
        cand += (size_t) px.col * tiles * HP_PER;
        tau  += px.col;
        gmax += px.col;
    } else if (wide && px.x != nullptr) {
        hp_score_mma(wp, N_IN, (int) s.n_rows, px.x, px.ldx, T, px.scratch, cand, gmax, out, stride_col_dst, stream);
    } else if (wide) {
        hp_score2<N_IN, T><<<hp_grid(s), HP_SCORE_WARPS * 32, 0, stream>>>(wp, y, stride_col_y, (int) s.n_rows, tiles, cand,
                gmax, out, stride_col_dst);
    } else {
        hp_score<N_IN, T><<<hp_grid(s), HP_SCORE_WARPS * 32, 0, stream>>>(wp, y, stride_col_y, (int) s.n_rows, tiles, cand,
                gmax, out, stride_col_dst);
    }
    hp_select<N_IN><<<T, HP_SEL_THREADS, 0, stream>>>(wp, y, stride_col_y, cand, tiles * HP_PER, gmax, k, m, wide, tau, list);
    hp_mark<T><<<(tiles + HP_THREADS / 32 - 1) / (HP_THREADS / 32), HP_THREADS, 0, stream>>>((int) s.n_rows, tiles, tau,
            out, stride_col_dst, list);
    hp_rows<N_IN, T><<<16 * nsm, HP_THREADS, 0, stream>>>(wp, y, stride_col_y, list, out, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
}

template <int N_IN>
static void ggml_cuda_head_prune_run_n(const ggml_cuda_head_prune_state & s, const block_q8_1 * y, const int stride_col_y,
        float * out, const int stride_col_dst, const int ncols, const int k, cudaStream_t stream) {
    switch (ncols) {
        case 1: ggml_cuda_head_prune_launch<N_IN, 1>(s, y, stride_col_y, out, stride_col_dst, k, stream); break;
        case 2: ggml_cuda_head_prune_launch<N_IN, 2>(s, y, stride_col_y, out, stride_col_dst, k, stream); break;
        case 3: ggml_cuda_head_prune_launch<N_IN, 3>(s, y, stride_col_y, out, stride_col_dst, k, stream); break;
        case 4: ggml_cuda_head_prune_launch<N_IN, 4>(s, y, stride_col_y, out, stride_col_dst, k, stream); break;
        case 5: ggml_cuda_head_prune_launch<N_IN, 5>(s, y, stride_col_y, out, stride_col_dst, k, stream); break;
        case 6: ggml_cuda_head_prune_launch<N_IN, 6>(s, y, stride_col_y, out, stride_col_dst, k, stream); break;
        case 7: ggml_cuda_head_prune_launch<N_IN, 7>(s, y, stride_col_y, out, stride_col_dst, k, stream); break;
        case 8: ggml_cuda_head_prune_launch<N_IN, 8>(s, y, stride_col_y, out, stride_col_dst, k, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// k 0: the whole head (hp_full)
static void ggml_cuda_head_prune_run(const ggml_cuda_head_prune_state & s, const void * y_q8_1, const int stride_col_y,
        float * out, const int stride_col_dst, const int ncols, const int k, cudaStream_t stream) {
    const block_q8_1 * y = (const block_q8_1 *) y_q8_1;
    switch (s.n_in) {
        case 2048: ggml_cuda_head_prune_run_n<2048>(s, y, stride_col_y, out, stride_col_dst, ncols, k, stream); break;
        case 2560: ggml_cuda_head_prune_run_n<2560>(s, y, stride_col_y, out, stride_col_dst, ncols, k, stream); break;
        default:   GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_head_prune_check(const ggml_cuda_head_prune_state & s, const float * full, const float * pruned,
        const int ncols, const int stride_col_dst, const int k, cudaStream_t stream) {
    unsigned long long * stats = (unsigned long long *) (s.mem + hp_tau_offset(s) + 2 * HP_MAX_COLS * sizeof(float));
    hp_check<<<1, 1024, 0, stream>>>(full, pruned, (int) s.n_rows, ncols, stride_col_dst,
            (const float *) (s.mem + hp_tau_offset(s)), k, ggml_cuda_head_prune_wide(k), stats);
    CUDA_CHECK(cudaGetLastError());
}

// A product with the head in planes and more than MMVQ_MAX_BATCH_SIZE columns (or another path than mmvq): mmvq's entry
// point a chunk of columns at a time, which runs it through the planes
void ggml_cuda_head_prune_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1);
    // the screen on the tensor cores reads the activation itself: the scores of 16 columns at a time, then the chunks' exact rows
    ggml_cuda_head_prune_state s{};
    const int64_t ncols = dst->ne[1];
    const int k = ggml_cuda_head_prune_k(dst);
    const bool mma = ggml_cuda_head_prune_wide(k) && src1->nb[0] == sizeof(float) && ggml_cuda_head_prune_find(src0->data, s) && hp_tiled(s.n_in) && hp_score_mma_on();
    const bool ahead = mma && ncols > MMVQ_MAX_BATCH_SIZE && ggml_cuda_head_prune_mode() != 2;
    ggml_cuda_pool_alloc<char> scratch(ctx.pool());
    if (mma) {
        scratch.alloc(hp_score_mma_scratch(s.n_in));
    }
    static_assert(HP_MMA_COLS == 2 * MMVQ_MAX_BATCH_SIZE, "two chunks");
    struct reset_x { ~reset_x() { g_head_prune_x = {}; } } reset;
    for (int64_t c0 = 0; c0 < ncols; c0 += MMVQ_MAX_BATCH_SIZE) {
        const int64_t n = std::min<int64_t>(MMVQ_MAX_BATCH_SIZE, ncols - c0);
        if (mma) {
            ggml_cuda_head_prune_x & px = g_head_prune_x;
            px.x = (const float *) ((const char *) src1->data + c0 * src1->nb[1]);
            px.ldx = (int64_t) (src1->nb[1] / sizeof(float));
            px.scratch = scratch.get();
            px.col = ahead ? (int) (c0 % HP_MMA_COLS) : -1;
            if (px.col == 0) {
                float * tau = (float *) (s.mem + hp_tau_offset(s));
                hp_score_mma(s.w, s.n_in, (int) s.n_rows, px.x, px.ldx, (int) std::min<int64_t>(HP_MMA_COLS, ncols - c0), px.scratch, s.mem, (unsigned *) (tau + HP_MAX_COLS),
                        (float *) ((char *) dst->data + c0 * dst->nb[1]), (int) (dst->nb[1] / sizeof(float)), ctx.stream());
            }
        }
        ggml_tensor s1 = *src1;
        ggml_tensor d  = *dst;
        s1.ne[1] = n;
        s1.data  = (char *) src1->data + c0 * src1->nb[1];
        s1.nb[2] = s1.nb[3] = s1.nb[1] * n;
        d.ne[1]  = n;
        d.data   = (char *) dst->data + c0 * dst->nb[1];
        d.nb[2]  = d.nb[3] = d.nb[1] * n;
        d.src[1] = &s1;
        ggml_cuda_mul_mat_vec_q(ctx, src0, &s1, nullptr, &d);
    }
}

// GGML_CUDA_MOE_IDS_GROUPED (TEMPORARY, default 0): a MUL_MAT_ID whose experts are a tensor on the device (no MoE cache)
// through the grouped kernels of the MoE cache (ggml_cuda_moe_cache_mmv / _fused). The plan they read, made on the device
// from the ids by one block (no host): entries {e0, e1, e2} x rows (the address of each routed row's expert in each matrix:
// base + id * nb02), the activation row of each, then the chunk list as moe_group_list of moe-cache.cu (the rows of an
// expert in chunks of at most MOE_GROUP_COLS, each chunk's entries after the list) from 2 tokens
static __global__ void k_mmid_plan(const int32_t * __restrict__ ids, const int ids_stride, const int n_used, const int rows,
        const int ne11, const uint64_t b0, const uint64_t b1, const uint64_t b2, const uint64_t nb02, const uint64_t nb02_down,
        uint64_t * __restrict__ plan,
        int32_t * __restrict__ act_ids, const bool list, const int ne11_down) {
    __shared__ uint64_t s_entry[MOE_GROUP_MAX_ROWS];
    __shared__ bool     s_head[MOE_GROUP_MAX_ROWS];
    const int r = threadIdx.x;
    uint64_t e = 0;
    bool head = false;
    if (r < rows) {
        const int t = r / n_used, k = r % n_used;
        const uint64_t id = (uint64_t) ids[t*ids_stride + k];
        e = b0 + id*nb02;
        plan[r] = e;
        plan[rows + r] = b1 + id*nb02;
        plan[2*rows + r] = b2 + id*nb02_down;
        act_ids[r] = t*ne11 + k % ne11;
        // the down's activation rows (its input: a row per routed expert), after the up / gate's
        act_ids[MOE_GROUP_MAX_ROWS + r] = t*ne11_down + k % ne11_down;
        s_entry[r] = e;
    }
    if (!list) {
        return;
    }
    int32_t * grp = (int32_t *) (plan + 3*rows);
    __syncthreads();
    if (r < rows) {
        int rank = 0;
        for (int j = 0; j < r; j++) {
            rank += s_entry[j] == e;
        }
        head = rank % MOE_GROUP_COLS == 0;
        s_head[r] = head;
    }
    __syncthreads();
    if (head) {
        int c = 0;
        for (int j = 0; j < r; j++) {
            c += s_head[j];
        }
        int n = 0;
        for (int j = r; j < rows && n < MOE_GROUP_COLS; j++) {
            if (s_entry[j] == e) {
                grp[1 + MOE_GROUP_MAX_ROWS + MOE_GROUP_COLS * c + n++] = j;
            }
        }
        grp[1 + c] = n;
        uint64_t * ent = (uint64_t *) (grp + MOE_GROUP_ENTRIES_OFF) + 3 * c;
        ent[0] = plan[r];
        ent[1] = plan[rows + r];
        ent[2] = plan[2*rows + r];
    }
    if (r == 0) {
        int n = 0;
        for (int j = 0; j < rows; j++) {
            n += s_head[j];
        }
        grp[0] = n;
        grp[MOE_GROUP_WORDS] = MOE_GROUP_ENT_MAGIC;
    }
}

static bool ggml_cuda_mmid_grouped_type(const ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0: case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4: case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS: case GGML_TYPE_IQ4_K: case GGML_TYPE_IQ5_K: case GGML_TYPE_IQ6_K: case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_KF4:
            return true;
        default:
            return false;
    }
}

// the down tensor of the MoE block that reads these ids (the graph's other MUL_MAT_ID on them), set per graph by ggml-cuda.cu
const ggml_tensor * ggml_cuda_mmid_down_of(const ggml_tensor * ids);

// a plan made with the up / gate of a layer for its down too (one plan a layer): on the device for good (stream order: the
// down of a layer reads it before the next layer's up writes it), one a device
struct ggml_cuda_mmid_plan_state {
    uint64_t *    buf      = nullptr;
    const void *  ids_data = nullptr;
    const void *  down     = nullptr;
    int64_t       rows     = 0;
};
static ggml_cuda_mmid_plan_state g_mmid_plan[GGML_CUDA_MAX_DEVICES];
static constexpr size_t MMID_PLAN_BYTES = 3*MOE_GROUP_MAX_ROWS*sizeof(uint64_t) + MOE_GROUP_WORDS_ALL*sizeof(int32_t) +
    2*MOE_GROUP_MAX_ROWS*sizeof(int32_t);

bool ggml_cuda_mmid_grouped_on() {
    static const bool on = getenv("GGML_CUDA_MOE_IDS_GROUPED") && atoi(getenv("GGML_CUDA_MOE_IDS_GROUPED")) != 0;
    return on;
}

// the most tokens of a MUL_MAT_ID that go to mmvq: all MMVQ_MAX_BATCH_SIZE when the grouped kernels take it
int ggml_cuda_mmid_mmvq_max(const ggml_type type, const int cc) {
    if (ggml_cuda_mmid_grouped_on() && ggml_cuda_mmid_grouped_type(type) && !GGML_CUDA_CC_IS_GCN(cc) && !GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_MAX_BATCH_SIZE;
    }
    return get_mmvq_mmid_max_batch(type, cc);
}

// the grouped kernels for a MUL_MAT_ID of experts on the device; false when it does not apply (the caller goes on)
static bool ggml_cuda_mmid_grouped(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion, const void * src1_q8_1,
        const int64_t ne10_padded) {
    if (!ggml_cuda_mmid_grouped_on() || !ids || ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return false;
    }
    const int64_t n_used = dst->ne[1], n_tok = dst->ne[2], rows = n_used*n_tok;
    if (rows > MOE_GROUP_MAX_ROWS || src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 || !ggml_is_contiguous(dst) ||
            ids->ne[0] < n_used || ids->ne[1] != n_tok || (src1->ne[1] != 1 && src1->ne[1] != n_used) ||
            !ggml_cuda_mmid_grouped_type(src0->type) || src0->nb[1] != ggml_row_size(src0->type, src0->ne[0])) {
        return false;
    }
    const bool glu = fusion != nullptr;
    if (glu && (!fusion->gate || fusion->x_bias || fusion->gate_bias || fusion->x_scale || fusion->gate_scale ||
            fusion->shared_up || fusion->q8_dst || fusion->glu_op != GGML_GLU_OP_SWIGLU || fusion->gate->type != src0->type ||
            fusion->gate->nb[2] != src0->nb[2])) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const bool list = n_tok >= 2;
    ggml_cuda_mmid_plan_state & st = g_mmid_plan[ctx.device];
    const size_t act_off = 3*rows*sizeof(uint64_t) + MOE_GROUP_WORDS_ALL*sizeof(int32_t);
    uint64_t * plan = nullptr;
    int32_t * act_ids = nullptr;
    ggml_cuda_pool_alloc<char> buf(ctx.pool());
    if (!glu && st.down == src0->data && st.ids_data == ids->data && st.rows == rows && src1->ne[1] == n_used) {
        // the plan of this layer's up / gate, with this down's entries
        plan = st.buf;
        act_ids = (int32_t *) ((char *) plan + act_off) + MOE_GROUP_MAX_ROWS;
        st.down = nullptr;
    } else {
        // with the up / gate: the down's entries too, when the graph has its down (same ids, input n_ff, same type rules)
        const ggml_tensor * down = glu ? ggml_cuda_mmid_down_of(ids) : nullptr;
        if (down && (down->ne[0] != src0->ne[1] || !ggml_cuda_mmid_grouped_type(down->type) || down->ne[3] != 1 ||
                down->nb[1] != ggml_row_size(down->type, down->ne[0]))) {
            down = nullptr;
        }
        if (down && !st.buf) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(stream, &cs));
            if (cs == cudaStreamCaptureStatusNone) {
                CUDA_CHECK(cudaMalloc((void **) &st.buf, MMID_PLAN_BYTES));
            }
        }
        if (down && st.buf) {
            plan = st.buf;
            st.down = down->data; st.ids_data = ids->data; st.rows = rows;
        } else {
            plan = (uint64_t *) buf.alloc(act_off + 2*MOE_GROUP_MAX_ROWS*sizeof(int32_t));
            st.down = nullptr;
        }
        act_ids = (int32_t *) ((char *) plan + act_off);
        const uint64_t b0 = (uint64_t) (uintptr_t) src0->data;
        const uint64_t b1 = glu ? (uint64_t) (uintptr_t) fusion->gate->data : b0;
        const uint64_t b2 = down ? (uint64_t) (uintptr_t) down->data : b0;
        k_mmid_plan<<<1, MOE_GROUP_MAX_ROWS, 0, stream>>>((const int32_t *) ids->data, (int) (ids->nb[1] / sizeof(int32_t)),
            (int) n_used, (int) rows, (int) src1->ne[1], b0, b1, b2, (uint64_t) src0->nb[2], down ? (uint64_t) down->nb[2] :
            (uint64_t) src0->nb[2], plan, act_ids, list, down ? (int) n_used : 1);
    }
    const int32_t * groups = list ? (const int32_t *) (plan + 3*rows) : nullptr;
    GGML_UNUSED(ne10_padded);
    if (glu) {
        ggml_cuda_moe_cache_mmv_fused(src0->type, (const char *) src1_q8_1, plan, plan + rows, act_ids, (float *) dst->data,
            src0->ne[0], src0->ne[1], rows, src1->ne[1]*src1->ne[2], -INFINITY, INFINITY, -INFINITY, INFINITY, stream,
            nullptr, 0, nullptr, groups, (int) n_tok, false, nullptr);
    } else {
        const uint64_t * ent = plan == st.buf && st.buf ? plan + 2*rows : plan;
        ggml_cuda_moe_cache_mmv(src0->type, (const char *) src1_q8_1, ent, act_ids, (float *) dst->data, src0->ne[0],
            src0->ne[1], rows, src1->ne[1]*src1->ne[2], stream, groups, (int) n_tok, false, nullptr);
    }
    return true;
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.
    ggml_cuda_head_tiles_guard(src0, "mul_mat_vec_q");   // GGML_CUDA_HEAD_TILES: a product that did not go through the tiles

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    // GGML_CUDA_Q4G_TILES (q4g-tiles.cuh): a Q4_G weight in tiles (and the gate of its GLU): the kernels on tiles, a bias
    // or a residual added; any other shape on the rows written back in pool memory
    if (!ids && ((int) ggml_cuda_q4g_tiles_get(ctx, src0) | (int) (fusion && fusion->gate && ggml_cuda_q4g_tiles_get(ctx, fusion->gate)) |
                (int) ggml_cuda_q4g_tiles_part(src0) | (int) (fusion && fusion->gate && ggml_cuda_q4g_tiles_part(fusion->gate)))) {
        const bool glu    = fusion && fusion->gate;
        const bool glu_ok = glu && fusion->glu_op == GGML_GLU_OP_SWIGLU && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale &&
            !fusion->gate_scale && !fusion->shared_up;
        const ggml_tensor * xb = fusion && !glu ? fusion->x_bias : nullptr;
        const bool plain_ok = !glu && (!fusion || (!fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale && !fusion->shared_up && !fusion->q8_dst)) &&
            (!xb || (xb->type == GGML_TYPE_F32 && xb->ne[0] == ne0 && xb->nb[0] == sizeof(float) && (xb->ne[1] == 1 || xb->ne[1] == ne1) &&
                     xb->ne[2] == 1 && xb->ne[3] == 1));
        const ggml_tensor * ws[2] = { glu ? fusion->gate : src0, src0 };
        float * ds[1] = { (float *) dst->data };
        const int64_t lds[1] = { (int64_t) (nb1 / ts_dst) };
        const auto rows = [&]() {
            ggml_cuda_q4g_tiles_plain p0(ctx, src0), pg(ctx, fusion ? fusion->gate : nullptr);
            if (!fusion && ne11 > ggml_cuda_q4g_tiles_tmax()) {   // a prompt that the kernel on tiles did not take
                ggml_cuda_mul_mat_q(ctx, p0.w, src1, ids, dst);
                return;
            }
            ggml_cuda_mm_fusion_args_host f2{};
            if (fusion) {
                f2 = *fusion;
                f2.gate = pg.w;
            }
            ggml_cuda_mul_mat_vec_q(ctx, p0.w, src1, ids, dst, fusion ? &f2 : nullptr);
        };
        if (ne2 == 1 && ne3 == 1 && ne12 == 1 && ne13 == 1 && (glu ? glu_ok : plain_ok)) {
            const bool check = ggml_cuda_q4g_tiles_check();
            const size_t n = (size_t) ((ne1 - 1) * lds[0] + ne0);
            std::vector<float> va, vb, vbias;
            if (check && xb) {   // the residual may be the output's memory
                vbias.resize((size_t) ggml_nelements(xb));
                CUDA_CHECK(cudaMemcpyAsync(vbias.data(), xb->data, vbias.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            if (ggml_cuda_q4g_tiles_mul(ctx, ws, ds, lds, glu ? 2 : 1, src1, glu, xb ? (const float *) xb->data : nullptr,
                        xb && xb->ne[1] > 1 ? (int64_t) (xb->nb[1] / sizeof(float)) : 0, glu && fusion->q4g_rows ? dst : nullptr)) {
                if (fusion && fusion->q8_dst) {
                    ctx.q8_1_out.valid = false;   // the kernel on tiles does not write the q8_1 of its output
                }
                if (check) {
                    va.resize(n); vb.resize(n);
                    CUDA_CHECK(cudaMemcpyAsync(va.data(), dst->data, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    if (xb) {
                        CUDA_CHECK(cudaMemcpyAsync(xb->data, vbias.data(), vbias.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    rows();
                    CUDA_CHECK(cudaMemcpyAsync(vb.data(), dst->data, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    double mx = 0, mref = 0, se = 0, sr = 0; int64_t nan = 0;
                    std::string per;
                    for (int64_t t = 0; t < ne1; t++) {
                        double se1 = 0, sr1 = 0;
                        for (int64_t r = 0; r < ne0; r++) {
                            const float u = va[t * lds[0] + r], v = vb[t * lds[0] + r];
                            nan += u != u; mx = std::max(mx, (double) fabsf(u - v)); mref = std::max(mref, (double) fabsf(v));
                            se1 += (double) (u - v) * (u - v); sr1 += (double) v * v;
                        }
                        se += se1; sr += sr1;
                        char buf[32]; snprintf(buf, sizeof(buf), " %.3g", sr1 > 0 ? sqrt(se1 / sr1) : 0.0); per += buf;
                    }
                    fprintf(stderr, "Q4G_CHECK %s%s %s K %lld rows %lld tokens %lld: max |diff| %.3g, max |ref| %.3g, rel rms %.3g, nan %lld per token%s\n",
                            glu ? "glu" : "one", xb ? "+bias" : "", dst->name, (long long) ne00, (long long) ne01, (long long) ne11, mx, mref,
                            sr > 0 ? sqrt(se / sr) : 0.0, (long long) nan, per.c_str());
                }
                return;
            }
        }
        rows();
        return;
    }

    // more columns than the kernels below take: only a weight of the tiles' class that is read by its rows (GGML_CUDA_Q4G_TILES)
    if (!ids && ne11 > MMVQ_MAX_BATCH_SIZE) {
        for (int64_t c0 = 0; c0 < ne11; c0 += MMVQ_MAX_BATCH_SIZE) {
            const auto part = [&](const ggml_tensor * t) {
                ggml_tensor v = *t;
                v.ne[1] = std::min<int64_t>(MMVQ_MAX_BATCH_SIZE, ne11 - c0);
                v.data  = (char *) t->data + c0 * t->nb[1];
                return v;
            };
            const ggml_tensor x = part(src1);
            ggml_tensor       y = part(dst), b[2];
            ggml_cuda_mm_fusion_args_host f{};
            if (fusion) {
                f = *fusion;
                f.q8_dst = nullptr;
                const ggml_tensor ** bias[2] = { &f.x_bias, &f.gate_bias };
                for (int i = 0; i < 2; ++i) {
                    if (*bias[i] && (*bias[i])->ne[1] > 1) {
                        b[i] = part(*bias[i]);
                        *bias[i] = &b[i];
                    }
                }
            }
            ggml_cuda_mul_mat_vec_q(ctx, src0, &x, ids, &y, fusion ? &f : nullptr);
        }
        return;
    }

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= ggml_cuda_mmid_mmvq_max(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] <= MMVQ_MAX_BATCH_SIZE);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
            // an ADD of the result's shape (the fused ADD of ggml_cuda_graph_evaluate, a residual): one row a column
            if (!ids && fusion->x_bias->ne[1] > 1) {
                GGML_ASSERT(fusion->x_bias->ne[1] == dst->ne[1] && fusion->x_bias->nb[0] == sizeof(float));
                fusion_local.x_bias_stride_col = fusion->x_bias->nb[1] / sizeof(float);
            }
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
            if (!ids && fusion->gate_bias->ne[1] > 1) {
                GGML_ASSERT(fusion->gate_bias->ne[1] == dst->ne[1] && fusion->gate_bias->nb[0] == sizeof(float));
                fusion_local.gate_bias_stride_col = fusion->gate_bias->nb[1] / sizeof(float);
            }
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        if (fusion->q8_dst) {
            // the generic kernel writes it (one matrix, no ids)
            GGML_ASSERT(!ids && fusion->gate && !fusion->shared_up && ne0 % QK8_1 == 0 && ne2 == 1 && ne3 == 1);
            fusion_local.q8_dst    = fusion->q8_dst;
            fusion_local.q8_stride = fusion->q8_stride;
            fusion_local.q8_count  = fusion->q8_count;
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            // contiguous, or experts at a step above their bytes (a packed layer's copy): nothing past ggml_nbytes either way
            GGML_ASSERT(ggml_is_contiguously_allocated(src0) ||
                (src0->nb[1] == ggml_row_size(src0->type, src0->ne[0]) && src0->nb[2] >= src0->nb[1]*src0->ne[1] &&
                 src0->nb[3] >= src0->nb[2]*src0->ne[2]));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1_tmp(ctx.pool());
    const void * src1_q8_1;
    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        src1_q8_1 = ggml_cuda_q8_1_out_match(ctx, src1_d, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13);
        if (!src1_q8_1) {
            src1_q8_1 = ggml_cuda_q8_1_reuse(ctx, src1_d, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        }
        if (!src1_q8_1) {
            // the scheduler's scratch when it gave one (GGML_SCHED_SCRATCH_SRC), else pool memory
            const size_t need = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
            const ggml_tensor * scratch = dst->src[GGML_SCHED_SCRATCH_SRC];
            char * buf = scratch && scratch->data && ggml_nbytes(scratch) >= need ? (char *) scratch->data : src1_q8_1_tmp.alloc(need);
            quantize_row_q8_1_cuda(src1_d, nullptr, buf, src0->type, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
            src1_q8_1 = buf;
        }
    }

    if (ggml_cuda_mmid_grouped(ctx, src0, src1, ids, dst, fusion, src1_q8_1, ne10_padded)) {
        return;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    // GGML_CUDA_HEAD_PRUNE: the LM head in planes, pruned when the sampler takes its k best rows, else whole
    {
        ggml_cuda_head_prune_state head_prune{};
        if (!ids && ggml_cuda_head_prune_find(src0->data, head_prune)) {
            GGML_ASSERT(!fusion && "a product with the head in planes is not fused");
            GGML_ASSERT(ncols_dst <= HP_MAX_COLS && ne02 == 1 && ne03 == 1);
            const int k = ggml_cuda_head_prune_k(dst);
            if (k > 0 && ggml_cuda_head_prune_mode() == 2) {
                ggml_cuda_pool_alloc<float> pruned(ctx.pool(), (size_t) ncols_dst * stride_col_dst);
                ggml_cuda_head_prune_run(head_prune, src1_q8_1, (int) stride_col_y, pruned.get(), (int) stride_col_dst,
                        (int) ncols_dst, k, stream);
                ggml_cuda_head_prune_run(head_prune, src1_q8_1, (int) stride_col_y, dst_d, (int) stride_col_dst,
                        (int) ncols_dst, 0, stream);
                ggml_cuda_head_prune_check(head_prune, dst_d, pruned.get(), (int) ncols_dst, (int) stride_col_dst, k,
                        stream);
                return;
            }
            ggml_cuda_head_prune_run(head_prune, src1_q8_1, (int) stride_col_y, dst_d, (int) stride_col_dst,
                    (int) ncols_dst, k, stream);
            return;
        }
    }

    // GGML_CUDA_DRAFT_HEAD_SCREEN: an MTP draft's cut head through its 2-bit copy, on the same q8_1 activation
    ggml_cuda_head_screen_state head_screen{};
    const int head_screen_mode = !ids && !fusion ? ggml_cuda_head_screen_applies(ctx.device, src0, dst, head_screen) : 0;
    if (head_screen_mode == 1) {
        ggml_cuda_head_screen_run(head_screen, src1_q8_1, dst_d, stream);
        return;
    }
    ggml_cuda_pool_alloc<float> head_screen_out(ctx.pool());
    if (head_screen_mode == 2) {
        ggml_cuda_head_screen_run(head_screen, src1_q8_1, head_screen_out.alloc(ne01), stream);
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream, ctx.nt_weights);

    if (head_screen_mode == 2) {
        ggml_cuda_head_screen_check(head_screen, dst_d, head_screen_out.get(), stream);
    }
}

void ggml_cuda_mul_mat_vec_q_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0, ggml_tensor * const * dst,
        int n, const ggml_tensor * src1) {
    GGML_ASSERT(n >= 2 && n <= GGML_CUDA_MMVQ_MULTI_MAX);
    cudaStream_t stream = ctx.stream();
    // GGML_CUDA_Q4G_TILES: Q, K, V and the gate in tiles in one launch; else on their rows written back
    {
        bool any = false;
        for (int m = 0; m < n; m++) {
            any |= ggml_cuda_q4g_tiles_get(ctx, src0[m]) || ggml_cuda_q4g_tiles_part(src0[m]);
        }
        if (any) {
            float * ds[GGML_CUDA_MMVQ_MULTI_MAX];
            int64_t lds[GGML_CUDA_MMVQ_MULTI_MAX];
            for (int m = 0; m < n; m++) {
                ds[m] = (float *) dst[m]->data; lds[m] = (int64_t) (dst[m]->nb[1] / sizeof(float));
            }
            std::vector<std::unique_ptr<ggml_cuda_q4g_tiles_plain>> ps;
            const ggml_tensor * s0[GGML_CUDA_MMVQ_MULTI_MAX];
            const auto rows = [&]() {
                for (int m = 0; m < n; m++) {
                    ps.emplace_back(new ggml_cuda_q4g_tiles_plain(ctx, src0[m]));
                    s0[m] = ps.back()->w;
                }
                ggml_cuda_mul_mat_vec_q_multi(ctx, s0, dst, n, src1);
                while (!ps.empty()) {   // the pool frees in the inverse order
                    ps.pop_back();
                }
            };
            if (ggml_cuda_q4g_tiles_mul(ctx, src0, ds, lds, n, src1, false, nullptr, 0)) {
                if (ggml_cuda_q4g_tiles_check()) {
                    std::vector<std::vector<float>> va(n), vb(n);
                    for (int m = 0; m < n; m++) {
                        va[m].resize((size_t) ((dst[m]->ne[1] - 1) * lds[m] + dst[m]->ne[0])); vb[m].resize(va[m].size());
                        CUDA_CHECK(cudaMemcpyAsync(va[m].data(), ds[m], va[m].size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    rows();
                    for (int m = 0; m < n; m++) {
                        CUDA_CHECK(cudaMemcpyAsync(vb[m].data(), ds[m], vb[m].size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (int m = 0; m < n; m++) {
                        double mx = 0, mref = 0, se = 0, sr = 0; int64_t nan = 0;
                        std::string per;
                        for (int64_t t = 0; t < dst[m]->ne[1]; t++) {
                            double se1 = 0, sr1 = 0;
                            for (int64_t r = 0; r < dst[m]->ne[0]; r++) {
                                const float u = va[m][t * lds[m] + r], v = vb[m][t * lds[m] + r];
                                nan += u != u; mx = std::max(mx, (double) fabsf(u - v)); mref = std::max(mref, (double) fabsf(v));
                                se1 += (double) (u - v) * (u - v); sr1 += (double) v * v;
                            }
                            se += se1; sr += sr1;
                            char buf[32]; snprintf(buf, sizeof(buf), " %.3g", sr1 > 0 ? sqrt(se1 / sr1) : 0.0); per += buf;
                        }
                        fprintf(stderr, "Q4G_CHECK multi %d/%d %s rows %lld tokens %lld: max |diff| %.3g, max |ref| %.3g, rel rms %.3g, nan %lld per token%s\n", m, n,
                                dst[m]->name, (long long) dst[m]->ne[0], (long long) dst[m]->ne[1], mx, mref, sr > 0 ? sqrt(se / sr) : 0.0, (long long) nan, per.c_str());
                    }
                }
                return;
            }
            rows();
            return;
        }
    }
    if (src1->ne[1] > MMVQ_MAX_BATCH_SIZE) {   // as in ggml_cuda_mul_mat_vec_q
        for (int m = 0; m < n; m++) {
            ggml_cuda_mul_mat_vec_q(ctx, src0[m], src1, nullptr, dst[m], nullptr);
        }
        return;
    }
    const int64_t ne00 = src0[0]->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t s11 = src1->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<char> src1_q8_1_tmp(ctx.pool());
    const void * src1_q8_1 = ggml_cuda_q8_1_reuse(ctx, (const float *) src1->data, ne10, s11, s11*ne11, s11*ne11,
                                                  ne10_padded, ne11, 1, 1, stream);
    if (!src1_q8_1) {
        src1_q8_1_tmp.alloc(ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
        quantize_row_q8_1_cuda((const float *) src1->data, nullptr, src1_q8_1_tmp.get(), src0[0]->type, ne10, s11,
                               s11*ne11, s11*ne11, ne10_padded, ne11, 1, 1, stream);
        src1_q8_1 = src1_q8_1_tmp.get();
    }

    ggml_cuda_mm_fusion_args_device fusion{};
    fusion.multi_n = n;
    uint32_t rows = 0;
    for (int m = 0; m < n; m++) {
        rows += (uint32_t) src0[m]->ne[1];
        fusion.multi_row_end[m] = rows;
        fusion.multi_x[m]       = src0[m]->data;
        fusion.multi_dst[m]     = (float *) dst[m]->data;
    }
    const int64_t s01 = src0[0]->nb[1] / ggml_type_size(src0[0]->type);
    const int64_t stride_col_y = ne10_padded / QK8_1;

    mul_mat_vec_q_switch_type(
        src0[0]->data, src0[0]->type, src1_q8_1, nullptr, fusion, (float *) dst[0]->data, ne00,
        rows,  ne11, s01, stride_col_y, dst[0]->ne[0],
        1,     1,    1,   0,            0,            0,
        1,           1,   0,            0,            0, 0, stream, ctx.nt_weights);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {
    GGML_ASSERT(src0->type != GGML_TYPE_KF4 || !ggml_cuda_moe_kf_is_tiled(src0->data));

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream, ctx.nt_weights);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

template <ggml_type type>
static void ggml_cuda_moe_cache_mmv_t(
        const char * act_q8, const uint64_t * entries_dev, const int32_t * act_ids_dev, float * dst_dev,
        int64_t n_in, int64_t n_out, int64_t n_hits, int64_t act_rows, cudaStream_t stream, const int32_t * groups, int max_group,
        bool dense, uint32_t * side) {
    const int64_t ts0 = ggml_type_size(type);
    const int64_t ne10_padded = GGML_PAD(n_in, MATRIX_ROW_PADDING);
    const int64_t s01 = ggml_row_size(type, n_in) / ts0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    mul_mat_vec_q_moe_entries_launch<type, false, false>(
        entries_dev, nullptr, act_q8, act_ids_dev, dst_dev, n_in, init_fastdiv_values(act_rows), n_out,
        s01, s11, n_out, n_hits, warp_size, 0.0f, 0.0f, 0.0f, 0.0f, stream, nullptr, 0, nullptr, groups, max_group, dense, side);
}

void ggml_cuda_moe_cache_mmv(
    ggml_type type0, const char * act_q8, const uint64_t * entries_dev, const int32_t * act_ids_dev,
    float * dst_dev, int64_t n_in, int64_t n_out, int64_t n_hits, int64_t act_rows, cudaStream_t stream, const int32_t * groups,
    int max_group, bool dense, uint32_t * side) {
#define MOE_CACHE_MMV_CASE(type_name) \
        case type_name: \
            ggml_cuda_moe_cache_mmv_t<type_name>(act_q8, entries_dev, act_ids_dev, dst_dev, n_in, n_out, \
                n_hits, act_rows, stream, groups, max_group, dense, side); \
            break
    switch (type0) {
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q1_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q2_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q4_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q4_1);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q5_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q5_1);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q8_0);
        MOE_CACHE_MMV_CASE(GGML_TYPE_MXFP4);
        MOE_CACHE_MMV_CASE(GGML_TYPE_NVFP4);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q2_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q3_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q4_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q5_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_Q6_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ2_XXS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ2_XS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ2_S);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ3_XXS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ3_S);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ3_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ3_KS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ4_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ5_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ6_K);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ1_S);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ1_M);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ4_NL);
        MOE_CACHE_MMV_CASE(GGML_TYPE_IQ4_XS);
        MOE_CACHE_MMV_CASE(GGML_TYPE_KF4);
        default:
            GGML_ABORT("unsupported MoE cache type");
    }
#undef MOE_CACHE_MMV_CASE
}

template <ggml_type type>
static void ggml_cuda_moe_cache_mmv_fused_t(
        const char * act_q8, const uint64_t * up_entries_dev, const uint64_t * gate_entries_dev,
        const int32_t * act_ids_dev, float * dst_dev, int64_t n_in, int64_t n_out,
        int64_t n_hits, int64_t act_rows, float up_min, float up_max,
        float gate_min, float gate_max, cudaStream_t stream, void * q8_dst, int64_t q8_stride, unsigned * q8_count,
        const int32_t * groups, int max_group, bool dense, uint32_t * side) {
    const int64_t ts0 = ggml_type_size(type);
    const int64_t ne10_padded = GGML_PAD(n_in, MATRIX_ROW_PADDING);
    const int64_t s01 = ggml_row_size(type, n_in) / ts0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const float inf = std::numeric_limits<float>::infinity();
    if (up_min == -inf && up_max == inf && gate_min == -inf && gate_max == inf) {
        mul_mat_vec_q_moe_entries_launch<type, true, false>(
            up_entries_dev, gate_entries_dev, act_q8, act_ids_dev, dst_dev, n_in, init_fastdiv_values(act_rows), n_out,
            s01, s11, n_out, n_hits, warp_size, up_min, up_max, gate_min, gate_max, stream, q8_dst, (uint32_t) q8_stride, q8_count, groups, max_group, dense, side);
    } else {
        mul_mat_vec_q_moe_entries_launch<type, true, true>(
            up_entries_dev, gate_entries_dev, act_q8, act_ids_dev, dst_dev, n_in, init_fastdiv_values(act_rows), n_out,
            s01, s11, n_out, n_hits, warp_size, up_min, up_max, gate_min, gate_max, stream, q8_dst, (uint32_t) q8_stride, q8_count, groups, max_group);
    }
}

void ggml_cuda_moe_cache_mmv_fused(
        ggml_type type0, const char * act_q8, const uint64_t * up_entries_dev,
        const uint64_t * gate_entries_dev, const int32_t * act_ids_dev,
        float * dst_dev, int64_t n_in, int64_t n_out, int64_t n_hits, int64_t act_rows,
        float up_min, float up_max, float gate_min, float gate_max,
        cudaStream_t stream, void * q8_dst, int64_t q8_stride, unsigned * q8_count, const int32_t * groups, int max_group,
        bool dense, uint32_t * side) {
#define MOE_CACHE_MMV_FUSED_CASE(type_name) \
        case type_name: \
            ggml_cuda_moe_cache_mmv_fused_t<type_name>(act_q8, up_entries_dev, gate_entries_dev, act_ids_dev, \
                dst_dev, n_in, n_out, n_hits, act_rows, up_min, up_max, gate_min, gate_max, stream, q8_dst, q8_stride, q8_count, \
                groups, max_group, dense, side); \
            break
    switch (type0) {
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q1_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q2_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q4_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q4_1);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q5_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q5_1);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q8_0);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_MXFP4);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q2_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q3_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q4_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q5_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_Q6_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ2_XXS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ2_XS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ2_S);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ3_XXS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ3_S);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ3_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ3_KS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ4_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ5_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ6_K);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ1_S);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ1_M);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ4_NL);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_IQ4_XS);
        MOE_CACHE_MMV_FUSED_CASE(GGML_TYPE_KF4);
        default:
            GGML_ABORT("unsupported fused MoE cache type");
    }
#undef MOE_CACHE_MMV_FUSED_CASE
}

template <ggml_type gtype, ggml_type dtype, bool ghalf, bool gsmem>
static void ggml_cuda_moe_cache_mmv_gu_down_t(const mmvq_gu_down_args & a, const ggml_cuda_mm_fusion_args_device & fa,
                                              const int w, cudaStream_t stream) {
    const dim3 block_nums((a.gx + a.dx)*a.gy);
    const dim3 block_dims(32, w);
    const ggml_cuda_kernel_launch_params lp(block_nums, block_dims, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_moe_gu_down<gtype, dtype, ghalf, gsmem>, lp, a, fa);
}

bool ggml_cuda_moe_cache_mmv_gu_down(
        ggml_type gtype, ggml_type dtype, const char * act_q8, const uint64_t * plan, const int32_t * act_ids_dev, float * glu_dev,
        int64_t n_embd, int64_t n_ff, int64_t n_hits, int64_t act_rows, void * q8_mid, int64_t q8_stride, unsigned * q8_count,
        float * dst_dev, const int32_t * groups, int max_group, unsigned * chunk_cnt, cudaStream_t stream) {
    // on by default on HIP (GGML_CUDA_MOE_GU_DOWN=0: two launches). RX 7900 XT, 19 Nov.: replay 19k T=3 (mode 4) 19.771 against
    // 19.925 ms per pass (-0.8 %, 8 pairs of 8), prefill equal; tg-bench MTP step 22.33 against 22.61 ms (4 + 4). gubench
    // (3 tokens, cold weights) -0.6 to -7.8 us per layer, 6 to 25 experts in the cache, except IQ2_S + IQ4_NL at 25 (+0.1).
    // NVIDIA: on too (Fred, 19 Nov.), not measured yet
    static const bool on = !getenv("GGML_CUDA_MOE_GU_DOWN") || atoi(getenv("GGML_CUDA_MOE_GU_DOWN")) != 0;
    if (!on || !chunk_cnt || !q8_mid || !groups || max_group < 2 || n_hits > MOE_GROUP_MAX_ROWS ||
        (const uint64_t *) groups != plan + 3*n_hits || n_ff % (2*QK8_1) != 0 ||
        ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return false;
    }
    if (getenv("GGML_CUDA_MOE_GROUPED") && atoi(getenv("GGML_CUDA_MOE_GROUPED")) == 0) {
        return false;
    }
    // up / gate as the separate launch would take it (mul_mat_vec_q_moe_entries_launch's defaults): half-warp rows (gu_mode 1,
    // grid not in shared memory) or a warp per 2 rows (gu_mode 0, no prefetch variant)
#if defined(GGML_USE_HIP)
    const int gu_mode_default = gtype == GGML_TYPE_IQ3_KS || gtype == GGML_TYPE_IQ3_K ? 1 : 0;
#else
    const int gu_mode_default = 1;
#endif
    const int gu_mode = getenv("GGML_CUDA_MOE_GU_MODE") ? atoi(getenv("GGML_CUDA_MOE_GU_MODE")) : gu_mode_default;
    const bool smem_grid = getenv("GGML_CUDA_MOE_SMEM_GRID") ? atoi(getenv("GGML_CUDA_MOE_SMEM_GRID")) != 0 : gu_mode_default != 0;
    const bool ghalf = gu_mode == 1;
    const bool gsmem = ghalf && smem_grid && gtype == GGML_TYPE_IQ2_S;   // the IQ2_S grid in shared memory (NVIDIA's default)
    const bool ggrp  = gu_mode == 0 && gtype != GGML_TYPE_IQ3_KS;   // IQ3_KS there takes its preloading variant (pf 1)
    if ((!ghalf && !ggrp) || (getenv("GGML_CUDA_MOE_DOWN_LANES") && atoi(getenv("GGML_CUDA_MOE_DOWN_LANES")) != 8)) {
        return false;
    }
    // Q4_K experts (Qwen4-35B-A3B Q4_K: gate, up and down all Q4_K): the same bodies, GGML_CUDA_MOE_GU_DOWN_Q4K=0 for the
    // two launches
    static const bool q4k_on = !getenv("GGML_CUDA_MOE_GU_DOWN_Q4K") || atoi(getenv("GGML_CUDA_MOE_GU_DOWN_Q4K")) != 0;
    const bool q4k = q4k_on && gtype == GGML_TYPE_Q4_K && dtype == GGML_TYPE_Q4_K && !ghalf;
    const bool dt = dtype == GGML_TYPE_IQ4_NL || dtype == GGML_TYPE_Q2_0 || dtype == GGML_TYPE_IQ4_XS || q4k;
    if (!dt) {
        return false;
    }
    static const int group_grid = getenv("GGML_CUDA_MOE_GROUP_GRID") ? atoi(getenv("GGML_CUDA_MOE_GROUP_GRID")) : 0;
    const uint32_t rows = (uint32_t) n_hits;
    const int w = mmvq_entry_warps();
    mmvq_gu_down_args a{};
    a.up_entries = plan; a.gate_entries = plan + n_hits; a.act = act_q8; a.act_ids = act_ids_dev; a.groups = groups; a.glu = glu_dev;
    a.ncols_gu = (uint32_t) n_embd; a.nchannels_gu = init_fastdiv_values(act_rows); a.nrows_gu = (uint32_t) n_ff;
    a.stride_row_gu = (uint32_t) (ggml_row_size(gtype, n_embd) / ggml_type_size(gtype));
    a.stride_channel_y_gu = (uint32_t) (GGML_PAD(n_embd, MATRIX_ROW_PADDING) / QK8_1);
    a.down_entries = plan + 2*n_hits; a.mid = q8_mid; a.dst = dst_dev;
    a.chunk_ent_down = (const uint64_t *) (groups + MOE_GROUP_ENTRIES_OFF) + 2;
    a.ncols_dn = (uint32_t) n_ff; a.nchannels_dn = init_fastdiv_values(n_hits); a.nrows_dn = (uint32_t) n_embd;
    a.stride_row_dn = (uint32_t) (ggml_row_size(dtype, n_ff) / ggml_type_size(dtype));
    a.stride_channel_y_dn = (uint32_t) (GGML_PAD(n_ff, MATRIX_ROW_PADDING) / QK8_1);
    GGML_ASSERT((int64_t) a.stride_channel_y_dn == q8_stride);
    a.chunk_cnt = chunk_cnt;
    a.gy = std::max(1u, std::min(rows, group_grid > 0 ? (uint32_t) group_grid : 2*rows/(uint32_t) max_group));
    a.gx = (uint32_t) ((n_ff/2 + w - 1)/w);
    const int drpw = 8;   // the down's rows per warp in the fused kernel (4 lanes a row)
    a.dx = (uint32_t) ((n_embd + drpw*w - 1)/(drpw*w));
    a.target_gu = (uint32_t) ((n_ff + 1)/2);      // the up / gate warps with rows (2 per warp)
    a.target_dn = (uint32_t) ((n_embd + drpw - 1)/drpw);    // the down warps with rows
    ggml_cuda_mm_fusion_args_device fa{};
    fa.q8_dst = q8_mid; fa.q8_stride = (uint32_t) q8_stride; fa.q8_count = q8_count;
    fa.chunk_ent = (const uint64_t *) (groups + MOE_GROUP_ENTRIES_OFF);
#define MOE_GU_DOWN_CASE(G, D, H, SM) \
    if (gtype == G && dtype == D && ghalf == H && gsmem == SM) { \
        ggml_cuda_moe_cache_mmv_gu_down_t<G, D, H, SM>(a, fa, w, stream); return true; }
#define MOE_GU_DOWN_CASES(G, H, SM) \
    MOE_GU_DOWN_CASE(G, GGML_TYPE_IQ4_NL, H, SM) MOE_GU_DOWN_CASE(G, GGML_TYPE_Q2_0, H, SM) MOE_GU_DOWN_CASE(G, GGML_TYPE_IQ4_XS, H, SM)
    // the separate launches' defaults: HIP, half-warp rows for IQ3_KS / IQ3_K and a warp per 2 rows for IQ2_S; NVIDIA,
    // half-warp rows for all three, the IQ2_S grid in shared memory
    MOE_GU_DOWN_CASES(GGML_TYPE_IQ3_KS, true, false)
    MOE_GU_DOWN_CASES(GGML_TYPE_IQ3_K,  true, false)
    MOE_GU_DOWN_CASE(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, false, false)
#if defined(GGML_USE_HIP)
    MOE_GU_DOWN_CASES(GGML_TYPE_IQ2_S,  false, false)
#else
    MOE_GU_DOWN_CASES(GGML_TYPE_IQ2_S,  true, true)
#endif
#undef MOE_GU_DOWN_CASES
#undef MOE_GU_DOWN_CASE
    return false;
}

// ---------------------------------------------------------------------------------------------------------------------
// GGML_CUDA_MOE4 (on by default; 0 turns it off): a MoE block of qwen4exp of 1 to 8 tokens (experts on the device, 2048 -> 512 x 256
// experts, 8 used, a shared expert with its sigmoid gate) in 4 kernels, transposed from Citron (kazuho/citron, MIT:
// qwen4_ffn_verify_input, qwen4_ffn_plan, qwen4_ffn_reuse_gate, qwen4_ffn_verify_down) on GGUF blocks and q8_1 activations:
// 1. the router's logits (256 + the shared gate's) and the q8_1 of the input; 2. the top-8 of each token, its weights and the
// tokens of each chosen expert (one block); 3. up / gate / SwiGLU of each expert once for all its tokens, and of the shared
// expert, into q8_1; 4. the down of each token's 8 experts, weighted, plus the gated shared expert.

#define MOE4_EMB  2048
#define MOE4_FF   512
#define MOE4_NEXP 256
#define MOE4_USED 8

// BPR (> 0): blocks_per_row known at compile time and a multiple of the blocks an iteration takes: the loop unrolled, the
// same order (16 Dec.: the down's shared Q8_0 expert, 4 iterations, was a loop)
template <ggml_type type, int W, int BPR = 0>
static __device__ __forceinline__ float moe4_dot(const void * vx, const int row, const int blocks_per_row, const block_q8_1 * y, const int lane) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t f = get_vec_dot_q_cuda(type);
    constexpr int lpb = qi/vdr;       // lanes per block
    float s = 0.0f;
    if constexpr (lpb > W) {
        // a block needs more lanes than the group has (Q6_K in the down's 16-lane rows: 32 parts of vdr 1): each lane
        // takes lpb / W parts of every block (21 Dec.)
        static_assert(lpb % W == 0, "a block's parts must split evenly over the group");
        for (int kbx = 0; kbx < blocks_per_row; kbx++) {
#pragma unroll
            for (int k = 0; k < lpb/W; k++) {
                s += f(vx, &y[kbx*(qk/QK8_1)], row*blocks_per_row + kbx, vdr*(lane + k*W));
            }
        }
        return s;
    } else {
    constexpr int bpi = W/lpb;        // blocks per iteration
    if constexpr (BPR > 0 && BPR % bpi == 0) {
#pragma unroll
        for (int i = 0; i < BPR/bpi; i++) {
            const int kbx = lane/lpb + i*bpi;
            s += f(vx, &y[kbx*(qk/QK8_1)], row*BPR + kbx, vdr*(lane % lpb));
        }
        return s;
    }
    for (int kbx = lane/lpb; kbx < blocks_per_row; kbx += bpi) {
        s += f(vx, &y[kbx*(qk/QK8_1)], row*blocks_per_row + kbx, vdr*(lane % lpb));
    }
    return s;
    }
}

static __device__ __forceinline__ void moe4_q8(const float v, block_q8_1 * dst, const int lane) {
    const float amax = warp_reduce_max<32>(fabsf(v));
    const float sum  = warp_reduce_sum<32>(v);
    const float d = amax / 127.0f;
    dst->qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if (lane == 0) {
        dst->ds = make_half2(d, sum);
    }
}

#define MOE4_TL_RING 1024   // moe-cache.cu's MOE_TL_RING and MOE_TL_W
#define MOE4_TL_W 16
static __device__ __forceinline__ unsigned long long moe4_clock() {
#if defined(GGML_USE_HIP)
    return wall_clock64();
#elif !defined(GGML_USE_MUSA)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0;
#endif
}

// grid (257 + 16, ceil(T / 4)), 128 threads: a wave a token; rows 0 - 255 the router, 256 the shared gate, the others quantize
// act8_fence (GGML_CUDA_MOE4_ACT8_FENCE): a system fence per warp after its q8_0 copy for the host (1), or none (0: the
// trial without, or the copy left to the plan, whose input passes h_act8 null)
template <bool bf16_router, int act8_fence = 1>
static __device__ __forceinline__ void moe4_input_body(const float * __restrict__ x, const void * __restrict__ router,
        const float * __restrict__ shared_router, float * __restrict__ logits, block_q8_1 * __restrict__ xq, const int T,
        block_q8_0 * __restrict__ h_act8, volatile unsigned long long * tl, const uint32_t * d_expect) {
    const int row = blockIdx.x, lane = threadIdx.x % 32, t = (blockDim.x/32)*blockIdx.y + threadIdx.x/32;
    if (tl && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 15] = moe4_clock();   // the previous hosted layer's record: the next input
    }
    if (t >= T) {
        return;
    }
    const float * xt = x + (size_t) t*MOE4_EMB;
    if (row <= MOE4_NEXP) {
        float s = 0.0f;
        if (row == MOE4_NEXP) {
#pragma unroll 8
            for (int i = lane; i < MOE4_EMB; i += 32) {
                s += shared_router[i]*xt[i];
            }
        } else if (bf16_router) {
            const uint32_t * r = (const uint32_t *) router + (size_t) row*(MOE4_EMB/2);
#pragma unroll 8
            for (int k = 0; k < MOE4_EMB/64; k++) {
                const uint32_t u = r[32*k + lane];
                const float2 xv = *(const float2 *) (xt + 64*k + 2*lane);
                s += __uint_as_float(u << 16)*xv.x + __uint_as_float(u & 0xFFFF0000u)*xv.y;
            }
        } else {
            const float * r = (const float *) router + (size_t) row*MOE4_EMB;
#pragma unroll 8
            for (int i = lane; i < MOE4_EMB; i += 32) {
                s += r[i]*xt[i];
            }
        }
        s = warp_reduce_sum<32>(s);
        if (lane == 0) {
            logits[t*(MOE4_NEXP + 1) + row] = s;
        }
    } else {
        for (int bb = 0; bb < 4; bb++) {
            const int b = 4*(row - MOE4_NEXP - 1) + bb;
            const float v = xt[32*b + lane];
            moe4_q8(v, xq + t*(MOE4_EMB/32) + b, lane);
            if (h_act8) {   // the cache's CPU rows: q8_0 as k_moe_hosted_enter writes it (same d, same rounding)
                const float amax = warp_reduce_max<32>(fabsf(v));
                const float d = amax / 127.0f;
                block_q8_0 * h = h_act8 + t*(MOE4_EMB/32) + b;
                h->qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
                if (lane == 0) {
                    h->d = __float2half(d);
                }
            }
        }
        if (h_act8 && act8_fence == 1) {
            __threadfence_system();
        }
    }
}

// one block of 256 threads, a wave a token: its top-8 (lowest index on ties), their softmax weights, then for each chosen
// expert the tokens that chose it (4 bits a token: its slot + 1), kept by the first of them (masks[t][slot], 0 for the
// others); slot 8, the shared expert, by token 0 for all
// what MOE4's top-k saw when it found no expert (moe4_bad_logits), in pinned host memory
struct moe4_diag {
    uint32_t magic;   // 0x4D4F4534 ("MOE4") once written
    int      t, k;
    float    logit[4];
};

struct moe4_plan_args {
    const char * gate; const char * up; const char * down; uint64_t gnb2, unb2, dnb2;   // experts on the device
    const uint64_t * table; uint64_t roff[3];                                           // or the cache's entries
    int32_t * h_ids; uint32_t * d_seq; uint32_t * d_expect; volatile uint32_t * mail; uint32_t slot;
    const uint8_t * fp; unsigned int * fp_bad;   // DIAGNOSTIC GGML_CUDA_MOE4_VERIFY: the entry read, checked at once
    const volatile uint32_t * defer_wait;
    // the host's plan (GGML_CUDA_MOE4 with the cache, default): the card publishes the ids as k_moe_hosted_enter does,
    // waits for hflag, then reads hplan (up, gate, down entry addresses, rows each; 0: a CPU row)
    const volatile uint64_t * hplan; const volatile uint32_t * hflag;
    // the card's address table (up, gate, down: MOE4_NEXP each; moe-cache.cu, moe_tab_want): no plan waited for. The pass's last layer
    // (n_ids: the layers) hands the host the ids of all of them. direct: no CPU row, in the host's plan either
    const uint64_t * tab; const int32_t * tab_ids; int32_t * tab_ids_h; int n_ids; bool direct; int32_t * m_ids;
    volatile unsigned long long * tl;   // DIAGNOSTIC (GGML_CUDA_MOE_TIMELINE): the hosted layers' timeline (moe-cache.cu)
    // GGML_CUDA_MOE4_ACT8_FENCE=3: the q8_0 activations for the host's CPU rows copied here from the input's q8_1 (same
    // codes, same d) before the publication's fence, instead of by the input kernel behind a fence of its own
    const block_q8_1 * xq8; block_q8_0 * h_act8;
    moe4_diag * diag;   // pinned host memory: what the top-k saw when it found no expert (moe4_bad_logits)
};

// MOE4's top-k found no expert: every logit left was NaN (a NaN router input, from an earlier layer). Without this the plan
// read its tables at 0xFFFFFFFF (an illegal address, or a fault on a wild address under HIP). No printf (HRX refuses to
// launch a kernel that has one) and no trap (HRX hangs on it, nothing reported): the record goes to pinned host memory,
// read after each synchronize of the backend (ggml_cuda_moe4_check), which aborts with it
static __device__ __noinline__ void moe4_bad_logits(moe4_diag * diag, const float * __restrict__ logits, const int t, const int k) {
    // no atomic on host memory (PCIe atomics are not everywhere): two tokens writing at once may mix their fields, the
    // abort it leads to is the same
    if (diag && ((volatile moe4_diag *) diag)->magic == 0) {
        diag->t = t;
        diag->k = k;
        for (int j = 0; j < 4; j++) {
            diag->logit[j] = logits[t*(MOE4_NEXP + 1) + j];
        }
        __threadfence_system();
        diag->magic = 0x4D4F4534u;
        __threadfence_system();
    }
}

// addr[3 r + {0, 1, 2}]: row r's (token t, its k-th expert) gate, up, down weights; 0: a row for the CPU (cache)
// plain: no cache, no host (no table, plan, mail, ids for the host, check, deferral or timeline): a smaller kernel, whose code
// comes back from VRAM sooner after the layer's weights evicted it
template <bool plain = false>
static __device__ __forceinline__ void moe4_plan_body(const float * __restrict__ logits, int32_t * __restrict__ ids,
        float * __restrict__ routing, uint32_t * __restrict__ masks, const int T, uint64_t * __restrict__ addr,
        const moe4_plan_args & pa) {
    __shared__ uint32_t slots[MOE4_NEXP];
    __shared__ uint32_t cpu_mask[2];
    const int t = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned long long tl_start = !plain && pa.tl && threadIdx.x == 0 ? moe4_clock() : 0;
    slots[threadIdx.x] = 0;
    if (threadIdx.x < 2) {
        cpu_mask[threadIdx.x] = 0;
    }
    if (!plain && pa.defer_wait && threadIdx.x == 0) {
        // the pass's first layer: the previous pass's admissions land first (their entries then in the table)
        while (*pa.defer_wait != 0) {
            ggml_cuda_poll_pause();
        }
        __threadfence_system();
    }
    __syncthreads();
    uint32_t assigned = 0;
    if (t < T) {
        float sc[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            sc[j] = logits[t*(MOE4_NEXP + 1) + 32*j + lane];
        }
        float peak = 0.0f, weight = 0.0f;
#pragma unroll
        for (int k = 0; k < MOE4_USED; k++) {
            float v = sc[0];
#pragma unroll
            for (int j = 1; j < 8; j++) {
                v = fmaxf(v, sc[j]);
            }
            const float best = warp_reduce_max<32>(v);
            uint32_t cand = 0xFFFFFFFFu;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (sc[j] == best) {
                    cand = min(cand, (uint32_t) (32*j + lane));
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                cand = min(cand, (uint32_t) __shfl_xor_sync(0xFFFFFFFF, (int) cand, o, 32));
            }
            if (k == 0) {
                peak = best;
            }
            if (lane == k) {
                assigned = cand;
                weight = expf(best - peak);
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (cand == (uint32_t) (32*j + lane)) {
                    sc[j] = -INFINITY;
                }
            }
        }
        // no expert left with a finite logit (NaN logits): cand stayed 0xFFFFFFFF. Record it for the host, which aborts at
        // its next synchronize, and give each pick a valid expert (its lane) at a weight of 0, so nothing reads past the
        // tables meanwhile. After the loop, so the loop is the same code as without the guard
        const bool bad = __any_sync(0xFFFFFFFF, lane < MOE4_USED && assigned >= MOE4_NEXP);
        if (bad) {
            if (lane == 0) {
                moe4_bad_logits(pa.diag, logits, t, 0);
            }
            assigned = lane < MOE4_USED ? lane : 0;
            weight   = 0.0f;
        }
        const float total = warp_reduce_sum<32>(weight);
        if (lane < MOE4_USED) {
            const int r = t*MOE4_USED + lane;
            ids[r] = assigned;
            routing[r] = bad ? 0.0f : weight / total;
            if (!plain && pa.h_ids) {
                pa.h_ids[r] = assigned;
            }
        }
        if (lane < MOE4_USED && (plain || !pa.hplan)) {
            const int r = t*MOE4_USED + lane;
            uint64_t ent = 1;
            if (!plain && pa.table) {
                ent = *(const volatile uint64_t *) (pa.table + assigned);
            }
            if (!plain && ent != 0 && pa.fp) {
                const uint8_t * ref = pa.fp + (size_t) assigned*2*64;
                bool same = true;
                for (int b = 0; b < 64; b++) {
                    same = same && ((const volatile uint8_t *) (ent + pa.roff[1]))[b] == ref[b];
                }
                if (!same) {
                    atomicAdd_system(pa.fp_bad + 63, 1u);   // the table gave a slot without this expert's weights
                }
            }
            if (ent != 0) {
                addr[3*r + 0] = !plain && pa.table ? ent + pa.roff[1] : (uint64_t) (uintptr_t) (pa.gate + assigned*pa.gnb2);
                addr[3*r + 1] = !plain && pa.table ? ent + pa.roff[0] : (uint64_t) (uintptr_t) (pa.up   + assigned*pa.unb2);
                addr[3*r + 2] = !plain && pa.table ? ent + pa.roff[2] : (uint64_t) (uintptr_t) (pa.down + assigned*pa.dnb2);
                atomicOr(&slots[assigned], (uint32_t) (lane + 1) << (4*t));
            } else {
                addr[3*r + 0] = addr[3*r + 1] = addr[3*r + 2] = 0;
                atomicOr(&cpu_mask[r / 32], 1u << (r % 32));
            }
        }
    }
    if (!plain && pa.h_act8 && !pa.tab) {
        // 17 halfwords a block (d, then the 32 codes): a warp writes 64 contiguous bytes
        const uint16_t * src = (const uint16_t *) pa.xq8;   // block_q8_1: ds (2 halves), then the codes
        uint16_t * dst = (uint16_t *) pa.h_act8;
        for (int j = threadIdx.x; j < T*(MOE4_EMB/32)*17; j += blockDim.x) {
            const int b = j / 17, w = j % 17;
            dst[j] = src[b*(int) (sizeof(block_q8_1)/2) + (w == 0 ? 0 : 1 + w)];
        }
    }
    if (!plain && !pa.tab && (pa.mail || pa.h_act8)) {
        __threadfence_system();   // the ids (and the activations) reach the host before the publication
    }
    __syncthreads();
    if (!plain && pa.tab) {
        if (t < T && lane < MOE4_USED) {
            const int r = t*MOE4_USED + lane;
            const uint64_t g = pa.tab[MOE4_NEXP + assigned];   // bit 0: in RAM
            addr[3*r + 0] = g & ~1ull;
            addr[3*r + 1] = pa.tab[assigned] & ~1ull;
            addr[3*r + 2] = pa.tab[2*MOE4_NEXP + assigned] & ~1ull;
            if (g & 1) {
                atomicOr(&cpu_mask[r / 32], 1u << (r % 32));
            }
        }
        __syncthreads();
        const bool ask = !pa.direct && (cpu_mask[0] | cpu_mask[1]) != 0;   // the host shares the absent experts out (moe_hosted_plan, dev 5)
        if (ask) {
            if (t < T && lane < MOE4_USED) {
                pa.m_ids[t*MOE4_USED + lane] = assigned;
            }
            const uint16_t * src = (const uint16_t *) pa.xq8;   // as above
            uint16_t * dst = (uint16_t *) pa.h_act8;
            for (int j = threadIdx.x; j < T*(MOE4_EMB/32)*17; j += blockDim.x) {
                const int b = j / 17, w = j % 17;
                dst[j] = src[b*(int) (sizeof(block_q8_1)/2) + (w == 0 ? 0 : 1 + w)];
            }
        }
        for (int i = threadIdx.x; i < pa.n_ids*64; i += blockDim.x) {
            if ((i & 63) < T*MOE4_USED) {
                pa.tab_ids_h[i] = pa.tab_ids[i];
            }
        }
        if (ask || pa.n_ids > 0) {
            __threadfence_system();
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const uint32_t value = pa.d_seq[0] + 1;
            pa.d_seq[0] = value;
            *pa.d_expect = value;
            if (ask || pa.n_ids > 0) {
                pa.mail[1] = pa.slot;
                pa.mail[2] = (uint32_t) T;
                pa.mail[3] = ask ? 5 : 4;
                pa.mail[4] = 0;
                pa.mail[5] = 0;
                __threadfence_system();
                pa.mail[0] = value;
                __threadfence_system();
            }
            while (ask && (int32_t) (*pa.hflag - value) < 0) {
                ggml_cuda_poll_pause();
            }
            __threadfence_system();
        }
        __syncthreads();
        if (t < T && lane < MOE4_USED) {
            const int rows = T*MOE4_USED, r = t*MOE4_USED + lane;
            uint64_t g = 1;
            if (ask) {
                g = pa.hplan[rows + r];
                addr[3*r + 0] = g;
                addr[3*r + 1] = pa.hplan[r];
                addr[3*r + 2] = pa.hplan[2*rows + r];
            }
            if (g != 0) {
                atomicOr(&slots[assigned], (uint32_t) (lane + 1) << (4*t));
            }
        }
        __syncthreads();
    } else if (!plain && pa.hplan) {
        // the host's plan: publication, then one thread waits for it (k_moe_hosted_enter's protocol, dev = 2)
        if (threadIdx.x == 0) {
            const uint32_t value = pa.d_seq[0] + 1;
            pa.d_seq[0] = value;
            *pa.d_expect = value;
            pa.mail[1] = pa.slot;
            pa.mail[2] = (uint32_t) T;
            pa.mail[3] = pa.direct ? 3 : 2;
            pa.mail[4] = 0;
            pa.mail[5] = 0;
            volatile unsigned long long * tl = pa.tl ? pa.tl + (value % MOE4_TL_RING)*MOE4_TL_W : nullptr;
            if (tl) {   // [5] = [6] the plan kernel's start, [7] the top-k done, [0] publication, [1] plan seen
                tl[2] = 0; tl[3] = 0; tl[4] = 0; tl[8] = 0; tl[9] = 0; tl[10] = 0;
                tl[11] = 0; tl[12] = 0; tl[13] = 0; tl[14] = 0;   // the kernels' starts: gate, split, gate again, down
                tl[15] = 0;   // the next hosted layer's input kernel start ([8]: this down kernel's end, last block)
                tl[5] = tl_start; tl[6] = tl_start; tl[7] = moe4_clock();
                tl[0] = moe4_clock();
            }
            __threadfence_system();
            pa.mail[0] = value;
            __threadfence_system();
            while ((int32_t) (*pa.hflag - value) < 0) {
                ggml_cuda_poll_pause();
            }
            __threadfence_system();
            if (tl) {
                tl[1] = moe4_clock();
            }
        }
        __syncthreads();
        if (t < T && lane < MOE4_USED) {
            const int rows = T*MOE4_USED, r = t*MOE4_USED + lane;
            const uint64_t g = pa.hplan[rows + r], u = pa.hplan[r], d = pa.hplan[2*rows + r];
            addr[3*r + 0] = g;
            addr[3*r + 1] = u;
            addr[3*r + 2] = d;
            if (g != 0) {
                atomicOr(&slots[assigned], (uint32_t) (lane + 1) << (4*t));
            }
        }
        __syncthreads();
    }
    if (t < T && lane <= MOE4_USED) {
        const uint32_t mask = lane == MOE4_USED ? 0x99999999u >> (4*(8 - T)) : slots[assigned];
        masks[t*(MOE4_USED + 1) + lane] = (__ffs(mask) - 1)/4 == t ? mask : 0;
    }
    if (!plain && pa.mail && !pa.hplan && threadIdx.x == 0) {
        // the publication k_moe_hosted_enter makes, without waiting for a plan: the host computes the CPU rows and keeps
        // its books (heat, recency, admissions) from the ids
        const uint32_t value = pa.d_seq[0] + 1;
        pa.d_seq[0] = value;
        *pa.d_expect = value;
        pa.mail[1] = pa.slot;
        pa.mail[2] = (uint32_t) T;
        pa.mail[3] = 1;
        pa.mail[4] = cpu_mask[0];
        pa.mail[5] = cpu_mask[1];
        __threadfence_system();
        pa.mail[0] = value;
        __threadfence_system();
    }
}

template <bool bf16_router, int act8_fence = 1>
static __global__ void __launch_bounds__(128) k_moe4_input(const float * __restrict__ x, const void * __restrict__ router,
        const float * __restrict__ shared_router, float * __restrict__ logits, block_q8_1 * __restrict__ xq, const int T,
        block_q8_0 * __restrict__ h_act8, volatile unsigned long long * tl, const uint32_t * d_expect) {
    moe4_input_body<bf16_router, act8_fence>(x, router, shared_router, logits, xq, T, h_act8, tl, d_expect);
}

template <ggml_type type, bool preload = false>
static __device__ __forceinline__ void moe4_project(const char * gate, const char * up, const int row, const int local_row,
        const int lane, const uint32_t mask, const block_q8_1 * __restrict__ xq, float * act);

// GGML_CUDA_MOE4_SHARED_PLAN (default 1; 0: in the gate's launch as before): the shared expert's gate and up (Q8_0, preloaded)
// by 16 more blocks of the plan's launch, one 32-row chunk each, for every token, while its block 0 runs the top-k and, with
// the cache, waits for the host's plan; the routed experts' gate then has 8 slots a token, not 9. As Basalt (MIT, Jesus Gulfo:
// the shared expert on a side branch beside the routing), without a stream: no fork, no join, no queue more under HIP
template <bool plain, bool shared = false>
static __global__ void __launch_bounds__(256) k_moe4_plan(const float * __restrict__ logits, int32_t * __restrict__ ids,
        float * __restrict__ routing, uint32_t * __restrict__ masks, const int T, uint64_t * __restrict__ addr,
        const moe4_plan_args pa, const block_q8_1 * __restrict__ xq, const char * __restrict__ sgate, const char * __restrict__ sup,
        block_q8_1 * __restrict__ mid) {
    if constexpr (shared) {
        if (blockIdx.x > 0) {
            const int chunk = blockIdx.x - 1;
            const uint32_t mask = 0x99999999u >> (4*(8 - T));   // every token, the shared slot (as the plan's masks)
            __shared__ float act[8*32];
            const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
            for (int j = wave; j < 32; j += 8) {
                moe4_project<GGML_TYPE_Q8_0, true>(sgate, sup, 32*chunk + j, j, lane, mask, xq, act);
            }
            __syncthreads();
            const int t = threadIdx.x / 32;
            if (t < T) {
                moe4_q8(act[threadIdx.x], mid + ((MOE4_USED + 1)*t + MOE4_USED)*(MOE4_FF/32) + chunk, lane);
            }
            return;
        }
    }
    moe4_plan_body<plain>(logits, ids, routing, masks, T, addr, pa);
}

// GGML_CUDA_MOE4_SHARED_STREAM=1 (trial): the shared expert's gate and up (Q8_0, preloaded) on a stream of high priority
// forked after the input (its xq) and joined before the down, as Basalt's shared_expert_multi (MIT, Jesus Gulfo): beside
// the plan and the routed experts' gate. 16 blocks of 256 threads, a 32-row chunk each, every token
static __global__ void __launch_bounds__(256) k_moe4_shared_gu(const int T, const block_q8_1 * __restrict__ xq,
        const char * __restrict__ sgate, const char * __restrict__ sup, block_q8_1 * __restrict__ mid) {
    const int chunk = blockIdx.x;
    const uint32_t mask = 0x99999999u >> (4*(8 - T));
    __shared__ float act[8*32];
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int j = wave; j < 32; j += 8) {
        moe4_project<GGML_TYPE_Q8_0, true>(sgate, sup, 32*chunk + j, j, lane, mask, xq, act);
    }
    __syncthreads();
    const int t = threadIdx.x / 32;
    if (t < T) {
        moe4_q8(act[threadIdx.x], mid + ((MOE4_USED + 1)*t + MOE4_USED)*(MOE4_FF/32) + chunk, lane);
    }
}

// GGML_CUDA_MOE4_FUSE_PLAN: the input and the plan in one launch, grid (257 + 16, 1) of 256 threads (a wave a token, T <= 8);
// the last block to finish (a counter it puts back to 0) runs the plan on the logits (one launch and its gap less a layer)
static __device__ uint32_t g_moe4_plan_cnt;

template <bool bf16_router>
static __global__ void __launch_bounds__(256) k_moe4_input_plan(const float * __restrict__ x, const void * __restrict__ router,
        const float * __restrict__ shared_router, float * __restrict__ logits, block_q8_1 * __restrict__ xq, const int T,
        block_q8_0 * __restrict__ h_act8, volatile unsigned long long * tl, const uint32_t * d_expect,
        int32_t * __restrict__ ids, float * __restrict__ routing, uint32_t * __restrict__ masks, uint64_t * __restrict__ addr,
        const moe4_plan_args pa) {
    __shared__ uint32_t s_last;
    moe4_input_body<bf16_router>(x, router, shared_router, logits, xq, T, h_act8, tl, d_expect);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t last = atomicAdd(&g_moe4_plan_cnt, 1u) == gridDim.x*gridDim.y - 1;
        if (last) {
            g_moe4_plan_cnt = 0;
        }
        s_last = last;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();
    moe4_plan_body(logits, ids, routing, masks, T, addr, pa);
}

// Citron's single decode (qwen4_ffn_reuse_gate: load_quant_block once, quant_dot per token): a lane's part of a weight
// block (the 32 values one q8_1 block of the activation meets) decoded once into bytes and its integer scales, then a dot
// per token. Same integer arithmetic as the vec_dot_*_q8_1 it splits (vecdotq.cuh), so the same bits.
struct moe4_dec {
    int   g[8];
    int   ls0, ls1;
    float d;
};

template <ggml_type type> struct moe4_has_dec { static constexpr bool value = false; };
#if defined(GGML_USE_HIP)
template <> struct moe4_has_dec<GGML_TYPE_IQ2_XXS> { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ2_XS>  { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ2_S>   { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ3_XXS> { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ1_M>   { static constexpr bool value = true; };
#endif
template <> struct moe4_has_dec<GGML_TYPE_Q8_0>    { static constexpr bool value = true; };
// all targets (22 Dec.: on CUDA the gate decoded IQ3_S and IQ4_XS again for every token, UD-Q3_K_XL's gate / up on the 3090;
// the idea of decoding once for several tokens also in Basalt, github.com/jesusgulfo/basalt, MIT)
template <> struct moe4_has_dec<GGML_TYPE_IQ3_S>   { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ4_XS>  { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_KF4>     { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ4_K>   { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ5_K>   { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ6_K>   { static constexpr bool value = true; };

template <ggml_type type>
static __device__ __forceinline__ void moe4_decode(const void * __restrict__ vbq, const int kbx, const int iqs, moe4_dec & o) {
#if defined(GGML_USE_HIP)
    if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs * b = (const block_iq2_xxs *) vbq + kbx;
        const int q2 = get_int_b2(b->qs, iqs);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(b->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 gp = ((const uint2 *) iq2xxs_grid)[aux8[k0/2]];
            const uint32_t s8 = ggml_cuda_ksigns8(aux32 >> (7*k0/2));
            o.g[k0 + 0] = ggml_cuda_neg_bytes(gp.x, s8);
            o.g[k0 + 1] = ggml_cuda_neg_bytes(gp.y, s8 >> 4);
        }
        o.ls0 = aux32 >> 27 | 1;
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs * b = (const block_iq2_xs *) vbq + kbx;
        const int2 qp = make_int2(get_int_b2(b->qs, iqs + 0), get_int_b2(b->qs, iqs + 1));
        const uint16_t * q2 = (const uint16_t *) &qp;
        o.ls0 = b->scales[iqs/2] & 0x0F;
        o.ls1 = b->scales[iqs/2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 gp = ((const uint2 *) iq2xs_grid)[q2[l0/2] & 0x1FF];
            const uint32_t s8 = ggml_cuda_ksigns8(q2[l0/2] >> 9);
            o.g[l0 + 0] = ggml_cuda_neg_bytes(gp.x, s8);
            o.g[l0 + 1] = ggml_cuda_neg_bytes(gp.y, s8 >> 4);
        }
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const block_iq2_s * b = (const block_iq2_s *) vbq + kbx;
        const int qsp = get_int_b2(b->qs, iqs/2);
        const uint8_t * qs = (const uint8_t *) &qsp;
        const int qh = b->qh[iqs/2];
        const int sp = get_int_b2(b->qs, QK_K/32 + iqs/2);
        const uint8_t * s8 = (const uint8_t *) &sp;
        o.ls0 = b->scales[iqs/2] & 0x0F;
        o.ls1 = b->scales[iqs/2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int * gp = (const int *) (iq2s_grid + (qs[l0/2] | ((qh << (8 - l0)) & 0x300)));
            const uint32_t sb = s8[l0/2];
            o.g[l0 + 0] = ggml_cuda_neg_bytes(gp[0], sb & 0x0F);
            o.g[l0 + 1] = ggml_cuda_neg_bytes(gp[1], sb >> 4);
        }
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs * b = (const block_iq3_xxs *) vbq + kbx;
        const int2 qp = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint8_t * q3 = (const uint8_t *) &qp;
        const uint32_t aux32 = get_int_b2(b->qs, QK_K/16 + iqs/2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t s8 = ggml_cuda_ksigns8(aux32 >> (7*l0/2));
            o.g[l0 + 0] = ggml_cuda_neg_bytes(iq3xxs_grid[q3[l0 + 0]], s8);
            o.g[l0 + 1] = ggml_cuda_neg_bytes(iq3xxs_grid[q3[l0 + 1]], s8 >> 4);
        }
        o.ls0 = aux32 >> 28;
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        // iqs: the group of 32 values (vdr 1); as MMQ's tiles (mmq-load-tiles.cuh): the int8 value 8 g +- 1 (exact), the
        // scale d (2s + 1) / 8 per 16 values: an integer sum per 16, no sum of the activation for the shift
        const block_iq1_m * b = (const block_iq1_m *) vbq + kbx;
        const int qsp = get_int_b2(b->qs, iqs);
        const uint8_t * qs = (const uint8_t *) &qsp;
        const int qh = b->qh[2*iqs + 0] | (b->qh[2*iqs + 1] << 8);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int h    = qh >> (4*l);
            const int grid = iq1s_grid_gpu[qs[l] | ((h & 0x07) << 8)];
            const int off  = (h & 0x08) ? 0x09090909 : 0x07070707;
            o.g[2*l + 0] = __vsub4(((grid >> 0) & 0x0F0F0F0F) << 3, off);
            o.g[2*l + 1] = __vsub4(((grid >> 4) & 0x0F0F0F0F) << 3, off);
        }
        const uint16_t * sc = (const uint16_t *) b->scales;
        const int tmp = sc[iqs/2] >> (6*(iqs % 2));
        o.ls0 = 2*((tmp >> 0) & 7) + 1;
        o.ls1 = 2*((tmp >> 3) & 7) + 1;
        const int d16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        o.d = __half2float(__ushort_as_half((unsigned short) d16)) * 0.125f;
    } else
#endif
    if constexpr (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * b = (const block_iq3_s *) vbq + kbx;
        const int qh = b->qh[iqs/2];
        const uint32_t lo = get_int_b2(b->qs, iqs + 0);
        const uint32_t hi = get_int_b2(b->qs, iqs + 1);
        const uint32_t signs = get_int_b2(b->signs, iqs/2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t pair = ((j < 2 ? lo : hi) >> (16*(j % 2))) & 0xFFFF;
            o.g[2*j + 0] = ggml_cuda_neg_bytes(iq3s_grid[(pair & 0xFF) | (((qh >> (2*j))     & 1) << 8)], (signs >> (8*j))     & 0xF);
            o.g[2*j + 1] = ggml_cuda_neg_bytes(iq3s_grid[(pair >> 8)   | (((qh >> (2*j + 1)) & 1) << 8)], (signs >> (8*j + 4)) & 0xF);
        }
        o.ls0 = 1 + 2*((b->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_KF4) {
        const block_kf4 * b = (const block_kf4 *) vbq + kbx;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16(get_int_b2(b->qs, iqs + j), kvalues_kf4);
            o.g[j] = v.x;
            o.g[4 + j] = v.y;
        }
        o.ls0 = 1;
        o.d = __half2float(b->d)*KF4_I8_SCALE;
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        // vec_dot_iq4_xs_q8_1's values: g[j] meets the activation's int j, g[4 + j] its int j + 4 (moe4_ddot)
        const block_iq4_xs * b = (const block_iq4_xs *) vbq + kbx;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16(get_int_b4(b->qs, iqs + j), kvalues_iq4nl);
            o.g[j] = v.x;
            o.g[4 + j] = v.y;
        }
        o.ls0 = (((b->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((b->scales_h >> (iqs/2)) & 0x03) << 4)) - 32;
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ4_K) {
        // iq4_k, iq5_k, iq6_k: iqs = 4 ib32 (vdr 4), the block of 32 as vec_dot_iq*_k_q8_1: its two halves of 16 (g[0..3],
        // g[4..7]) with their own grid (extra) and scale (ls0, ls1)
        const block_iq4_k * b = (const block_iq4_k *) vbq + kbx;
        const int ib32 = iqs/4;
        const int extra = b->extra >> (2*ib32);
        const int8_t * values1 = iq4k_values + ((extra & 1) << 4);
        const int8_t * values2 = iq4k_values + ((extra & 2) << 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t aux = get_int_b4(b->qs, iqs + j);
            o.g[j + 0] = iqk_lookup16(aux & 0x0f0f0f0f, values1);
            o.g[j + 4] = iqk_lookup16((aux >> 4) & 0x0f0f0f0f, values2);
        }
        const int sh = b->scales_h[ib32/2] >> 4*(ib32%2);
        o.ls0 = ((b->scales_l[ib32] & 0xf) | ((sh << 4) & 0x30)) - 32;
        o.ls1 = ((b->scales_l[ib32] >>  4) | ((sh << 2) & 0x30)) - 32;
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ5_K) {
        const block_iq5_k * b = (const block_iq5_k *) vbq + kbx;
        const int ib32 = iqs/4;
        const int ib64 = ib32/2, hi = ib32%2;
        const int extra = b->extra >> (2*ib32);
        const int8_t * values1 = iq5nl_values + ((extra & 1) << 5);
        const int8_t * values2 = iq5nl_values + ((extra & 2) << 4);
        const int * qs = (const int *) (b->qs + 32*ib64);
        const int * qh = (const int *) (b->qh + 32*(ib64/4));
        const int hshift = 2*(ib64%4) + hi;
#if defined(GGML_USE_HIP)
        // one grid for all the threads (scalar loads) + 2 per byte for the shifted one (7900 XT, 3 rows, a pass: 508 -> 479 us)
        GGML_UNUSED(values1); GGML_UNUSED(values2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t idx = (((uint32_t) qs[j] >> 4*hi) & 0x0f0f0f0f) | ((((uint32_t) qh[j] >> hshift) & 0x01010101) << 4);
            o.g[j] = ggml_cuda_add_bytes(ggml_cuda_lookup_n<32>((int) idx, iq5nl_values), ((extra >> (j/4)) & 1) * 0x02020202);
        }
#else
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t * values = j < 4 ? values1 : values2;
            const uint32_t q = ((uint32_t) qs[j] >> 4*hi) & 0x0f0f0f0f;
            const uint32_t m = (((uint32_t) qh[j] >> hshift) & 0x01010101) * 0xff;
            o.g[j] = (int) ((iqk_lookup16(q, values + 16) & m) | (iqk_lookup16(q, values) & ~m));
        }
#endif // defined(GGML_USE_HIP)
        const int ib = 2*ib32;
        o.ls0 = (((b->scales_l[ib32]     ) & 0xf) | (((b->scales_h[ib/4] >> 2*((ib+0)%4)) & 3) << 4)) - 32;
        o.ls1 = (((b->scales_l[ib32] >> 4) & 0xf) | (((b->scales_h[ib/4] >> 2*((ib+1)%4)) & 3) << 4)) - 32;
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ6_K) {
        const block_iq6_k * b = (const block_iq6_k *) vbq + kbx;
        const int ib32 = iqs/4;
        const int ib64 = ib32/2, hi = ib32%2;
        const int extra = b->extra >> (2*ib32);
        const int8_t * values1 = iq6nl_values + ((extra & 1) << 6);
        const int8_t * values2 = iq6nl_values + ((extra & 2) << 5);
        const int * qs = (const int *) (b->qs + 32*ib64);
        const int * qh = (const int *) (b->qh + 32*(ib64/2));
        const int hshift = 4*(ib64%2) + 2*hi;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t * values = j < 4 ? values1 : values2;
            const uint32_t q  = ((uint32_t) qs[j] >> 4*hi) & 0x0f0f0f0f;
            const uint32_t h  = ((uint32_t) qh[j] >> hshift);
            const uint32_t m0 = (h & 0x01010101) * 0xff;
            const uint32_t m1 = ((h >> 1) & 0x01010101) * 0xff;
            const uint32_t v01 = (iqk_lookup16(q, values + 16) & m0) | (iqk_lookup16(q, values +  0) & ~m0);
            const uint32_t v23 = (iqk_lookup16(q, values + 48) & m0) | (iqk_lookup16(q, values + 32) & ~m0);
            o.g[j] = (int) ((v23 & m1) | (v01 & ~m1));
        }
        o.ls0 = b->scales[2*ib32 + 0];
        o.ls1 = b->scales[2*ib32 + 1];
        o.d = __half2float(b->d);
    }
    if constexpr (type == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) vbq + kbx;
        o.g[0] = get_int_b2(b->qs, iqs + 0);
        o.g[1] = get_int_b2(b->qs, iqs + 1);
        o.d = __half2float(b->d);
    }
}

// the decoded part times one token's activation: y the q8_1 blocks of the weight block (y[kby] of vec_dot)
template <ggml_type type>
static __device__ __forceinline__ float moe4_ddot(const moe4_dec & o, const block_q8_1 * __restrict__ y, const int iqs) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        int sumi = ggml_cuda_dp4a(o.g[0], get_int_b4(y->qs, iqs + 0), 0);
        sumi = ggml_cuda_dp4a(o.g[1], get_int_b4(y->qs, iqs + 1), sumi);
        return o.d * __low2float(y->ds) * sumi;
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        const block_q8_1 * yb = y + iqs;
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            s0 = ggml_cuda_dp4a(o.g[k],     get_int_b4(yb->qs, k),     s0);
            s1 = ggml_cuda_dp4a(o.g[4 + k], get_int_b4(yb->qs, 4 + k), s1);
        }
        return o.d * __low2float(yb->ds) * (s0*o.ls0 + s1*o.ls1);
    } else if constexpr (type == GGML_TYPE_IQ4_K || type == GGML_TYPE_IQ5_K || type == GGML_TYPE_IQ6_K) {
        const int * q8 = (const int *) y[iqs/4].qs;
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            s0 = ggml_cuda_dp4a(o.g[k],     q8[k],     s0);
            s1 = ggml_cuda_dp4a(o.g[4 + k], q8[4 + k], s1);
        }
        return o.d * __low2float(y[iqs/4].ds) * (o.ls0*s0 + o.ls1*s1);
    } else {
        const block_q8_1 * yb = y + (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_KF4 ? iqs/4 : iqs/2);
        int u[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            u[k] = get_int_b4(yb->qs, k);
        }
        int sumi;
        if constexpr (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s0 = ggml_cuda_dp4a(o.g[k], u[k], s0);
                s1 = ggml_cuda_dp4a(o.g[4 + k], u[4 + k], s1);
            }
            sumi = (__mul24(s0, o.ls0) + __mul24(s1, o.ls1) + (s0 + s1)/2)/4;
        } else {
            sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                sumi = ggml_cuda_dp4a(o.g[k], u[k], sumi);
            }
            if constexpr (type == GGML_TYPE_IQ2_XXS) {
                sumi = sumi * o.ls0 / 8;
            } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
                sumi = (o.ls0*sumi + sumi/2)/2;
            } else {
                sumi *= o.ls0;
            }
        }
        return o.d * __low2float(yb->ds) * sumi;
    }
}

template <ggml_type type, bool preload>
static __device__ __forceinline__ void moe4_project(const char * gate, const char * up, const int row, const int local_row,
        const int lane, const uint32_t mask, const block_q8_1 * __restrict__ xq, float * act) {
    constexpr int bpr = MOE4_EMB / ggml_cuda_type_traits<type>::qk;
    if constexpr (preload && mmvq_kdec_type(type)) {
        // K-quants (21 Dec.): each weight block of the lane decoded once (mmvq_kdec_load, vec_dot's lane mapping, as k32's
        // kdec form), then a dot per token of the mask; GGML_CUDA_MOE4_PRELOAD=0: the generic dot product per token
        constexpr int qk = ggml_cuda_type_traits<type>::qk, qi = ggml_cuda_type_traits<type>::qi, vdr = get_vdr_mmvq(type);
        constexpr int lpb = qi/vdr, bpi = 32/lpb;
        float g[8], u[8];
#pragma unroll
        for (int t = 0; t < 8; t++) {
            g[t] = 0.0f; u[t] = 0.0f;
        }
        for (int kbx = lane/lpb; kbx < bpr; kbx += bpi) {
            const int iqs = vdr*(lane % lpb), kby = kbx*(qk/QK8_1);
            mmvq_kdec dg, du;
            mmvq_kdec_load<type>(gate, row*bpr + kbx, iqs, dg);
            mmvq_kdec_load<type>(up,   row*bpr + kbx, iqs, du);
#pragma unroll
            for (int t = 0; t < 8; t++) {
                if ((mask >> (4*t)) & 15) {
                    const block_q8_1 * y = xq + t*(MOE4_EMB/32) + kby;
                    g[t] += mmvq_kdec_dot<type>(dg, y, iqs);
                    u[t] += mmvq_kdec_dot<type>(du, y, iqs);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if ((mask >> (4*t)) & 15) {
                const float gs = warp_reduce_sum<32>(g[t]);
                const float us = warp_reduce_sum<32>(u[t]);
                if (lane == 0) {
                    act[32*t + local_row] = gs / (1.0f + expf(-gs)) * us;
                }
            }
        }
        return;
    } else if constexpr (moe4_has_dec<type>::value && (type != GGML_TYPE_IQ1_M || preload) &&
#if defined(GGML_USE_HIP)
            true) {
#else
            // CUDA's IQ3_S / IQ4_XS (22 Dec.): the generic dot product per token without the preload (MOE4_CHECK's reference)
            (preload || (type != GGML_TYPE_IQ3_S && type != GGML_TYPE_IQ4_XS && type != GGML_TYPE_KF4))) {
#endif // defined(GGML_USE_HIP)
        // each weight block decoded once for every token of the mask (Citron's reuse)
        constexpr int qk = ggml_cuda_type_traits<type>::qk, qi = ggml_cuda_type_traits<type>::qi, vdr = get_vdr_mmvq(type);
        constexpr int lpb = qi/vdr, bpi = 32/lpb;
        float g[8], u[8];
#pragma unroll
        for (int t = 0; t < 8; t++) {
            g[t] = 0.0f; u[t] = 0.0f;
        }
        // TEST (16 Dec.), GGML_CUDA_MOE4_PRELOAD (default 1): Citron's qwen4_ffn_reuse_gate: every weight block of the
        // lane (gate and up, 2 trips of the K loop at most) decoded first, then one token at a time its dot products, its
        // warp reduction and its activation: no accumulator per token held across the weights (Citron 96 VGPRs, 16 waves
        // a SIMD; the accumulating form 153); same additions in the same order per token
        constexpr int nit = bpr / bpi;
        if constexpr (preload && bpr % bpi == 0 && nit <= (type == GGML_TYPE_Q8_0 ? 8 : 2)) {
            const int iqs = vdr*(lane % lpb);
            moe4_dec dg[nit], du[nit];
#pragma unroll
            for (int it = 0; it < nit; it++) {
                const int kbx = lane/lpb + it*bpi;
                moe4_decode<type>(gate, row*bpr + kbx, iqs, dg[it]);
                moe4_decode<type>(up,   row*bpr + kbx, iqs, du[it]);
            }
            uint32_t mk = mask;
            while (mk != 0) {
                const int t = (__ffs(mk) - 1) / 4;
                mk &= ~(15u << (4*t));
                float gs = 0.0f, us = 0.0f;
#pragma unroll
                for (int it = 0; it < nit; it++) {
                    const block_q8_1 * y = xq + t*(MOE4_EMB/32) + (lane/lpb + it*bpi)*(qk/QK8_1);
                    gs += moe4_ddot<type>(dg[it], y, iqs);
                    us += moe4_ddot<type>(du[it], y, iqs);
                }
                gs = warp_reduce_sum<32>(gs);
                us = warp_reduce_sum<32>(us);
                if (lane == 0) {
                    act[32*t + local_row] = gs / (1.0f + expf(-gs)) * us;
                }
            }
            return;
        } else {   // (the else: the preloaded form's instances carry no code for this one)
        for (int kbx = lane/lpb; kbx < bpr; kbx += bpi) {
            const int iqs = vdr*(lane % lpb), kby = kbx*(qk/QK8_1);
            moe4_dec dg, du;
            moe4_decode<type>(gate, row*bpr + kbx, iqs, dg);
            moe4_decode<type>(up,   row*bpr + kbx, iqs, du);
#pragma unroll
            for (int t = 0; t < 8; t++) {
                if ((mask >> (4*t)) & 15) {
                    const block_q8_1 * y = xq + t*(MOE4_EMB/32) + kby;
                    g[t] += moe4_ddot<type>(dg, y, iqs);
                    u[t] += moe4_ddot<type>(du, y, iqs);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if ((mask >> (4*t)) & 15) {
                const float gs = warp_reduce_sum<32>(g[t]);
                const float us = warp_reduce_sum<32>(u[t]);
                if (lane == 0) {
                    act[32*t + local_row] = gs / (1.0f + expf(-gs)) * us;
                }
            }
        }
        return;
        }
    } else {
#pragma unroll
    for (int t = 0; t < 8; t++) {
        if ((mask >> (4*t)) & 15) {
            float g = moe4_dot<type, 32>(gate, row, bpr, xq + t*(MOE4_EMB/32), lane);
            float u = moe4_dot<type, 32>(up,   row, bpr, xq + t*(MOE4_EMB/32), lane);
            g = warp_reduce_sum<32>(g);
            u = warp_reduce_sum<32>(u);
            if (lane == 0) {
                act[32*t + local_row] = g / (1.0f + expf(-g)) * u;
            }
        }
    }
    }
}

// grid (9 * 16, T), 512 threads: block (slot, 32-row chunk) of its owner token; 16 waves, 2 rows each, for every token of the mask
// nosh: the launch has no shared expert's slot (it is in the plan's launch, grid (8 * 16, T)): the instance without its
// code. On NVIDIA the instance with it takes 81 - 103 registers whatever the routed experts' type, so one block of 512
// threads a SM where 64 registers allow two; without it <= 64 (RTX 3090, sm_86, EIATTR_REGCOUNT). Same bits.
template <ggml_type gtype, bool preload, bool spre = false, bool nosh = false>
static __global__ void __launch_bounds__(512) k_moe4_gate(const block_q8_1 * __restrict__ xq, const uint64_t * __restrict__ addr,
        const uint32_t * __restrict__ masks, const char * __restrict__ sgate, const char * __restrict__ sup, block_q8_1 * __restrict__ mid,
        volatile unsigned long long * tl, const uint32_t * d_expect, const int tl_i) {
    const int owner = blockIdx.y, slot = blockIdx.x / 16, chunk = blockIdx.x % 16;
    if (tl && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + tl_i] = moe4_clock();
    }
    const uint32_t mask = masks[owner*(MOE4_USED + 1) + slot];
    if (mask == 0) {
        return;
    }
    __shared__ float act[8*32];
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int j = wave; j < 32; j += 16) {
        const int row = 32*chunk + j;
        if constexpr (nosh) {
            const uint64_t * a = addr + 3*(owner*MOE4_USED + slot);
            moe4_project<gtype, preload>((const char *) a[0], (const char *) a[1], row, j, lane, mask, xq, act);
        } else {
            if (slot == MOE4_USED) {
                // the shared Q8_0 expert preloaded too (8 trips of the K loop; TEST 16 Dec., GGML_CUDA_MOE4_SPRE)
                moe4_project<GGML_TYPE_Q8_0, spre>(sgate, sup, row, j, lane, mask, xq, act);
            } else {
                const uint64_t * a = addr + 3*(owner*MOE4_USED + slot);
                moe4_project<gtype, preload>((const char *) a[0], (const char *) a[1], row, j, lane, mask, xq, act);
            }
        }
    }
    __syncthreads();
    const int t = threadIdx.x / 32;
    if (t < 8) {
        const uint32_t digit = (mask >> (4*t)) & 15;
        if (digit != 0) {
            moe4_q8(act[threadIdx.x], mid + ((MOE4_USED + 1)*t + digit - 1)*(MOE4_FF/32) + chunk, lane);
        }
    }
}

// a 16-lane row's sum (GGML_CUDA_MOE4_DPP16, default 1): DPP row_xmask on RDNA, in warp_reduce_sum<16>'s order (8, 4, 2,
// 1: same bits), instead of its ds_bpermute; 16 Dec.: the down at T = 5 on served routings 26.6 -> 24.6 us at the bench
// (Citron's verify down, ACO: 22.0)
template <bool dpp>
static __device__ __forceinline__ float moe4_sum16(float v) {
#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4))
    if constexpr (dpp) {
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + 8, 0xf, 0xf, false));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + 4, 0xf, 0xf, false));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + 2, 0xf, 0xf, false));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + 1, 0xf, 0xf, false));
        return v;
    }
#endif // defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4))
    return warp_reduce_sum<16>(v);
}

// grid (2048 / 8, T), 128 threads: 8 rows of 16 lanes, each row over the 8 experts of its token in order then the shared one;
// blocks ordered one range of rows for every token before the next (Citron's VERIFY_POSITIONS)
template <ggml_type dtype, bool dpp = false>
static __global__ void __launch_bounds__(128) k_moe4_down(const block_q8_1 * __restrict__ mid, const uint64_t * __restrict__ addr,
        const float * __restrict__ routing, const float * __restrict__ logits, const char * __restrict__ sdown, float * __restrict__ out,
        const volatile float * h_res, const volatile uint32_t * h_flag, const uint32_t * d_expect,
        const int32_t * __restrict__ ids, const uint8_t * fp, unsigned int * fp_bad, const uint32_t hslot,
        volatile unsigned long long * tl, const bool late_merge) {
    const int job = blockIdx.y*gridDim.x + blockIdx.x;
    const int t = job % gridDim.y, tile = job / gridDim.y;
    const int row = tile*8 + threadIdx.x/16, l16 = threadIdx.x % 16;
    constexpr int bpr = MOE4_FF / ggml_cuda_type_traits<dtype>::qk;
    if (tl && job == 0 && threadIdx.x == 0) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 14] = moe4_clock();
    }
    if (tl && threadIdx.x == 0 && blockIdx.x == gridDim.x - 1 && blockIdx.y == gridDim.y - 1) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 9] = moe4_clock();   // DIAGNOSTIC: the last dispatched block's start
    }
    float vr[MOE4_USED];
    bool cpu = false;
#pragma unroll
    for (int slot = 0; slot < MOE4_USED; slot++) {
        const char * w = (const char *) addr[3*(t*MOE4_USED + slot) + 2];
        vr[slot] = 0.0f;
        if (w) {
            float v = moe4_dot<dtype, 16>(w, row, bpr, mid + ((MOE4_USED + 1)*t + slot)*(MOE4_FF/32), l16);
            vr[slot] = moe4_sum16<dpp>(v);
        } else {
            cpu = true;
        }
    }
    if (cpu && !late_merge) {   // the rows the host computed (uniform in the block: one token), once it has written them
        if (threadIdx.x == 0) {
            const uint32_t expect = *d_expect;
            volatile unsigned long long * tle = tl ? tl + (expect % MOE4_TL_RING)*MOE4_TL_W : nullptr;
            if (tle && tle[4] == 0) {
                tle[4] = moe4_clock();   // the merge reached (the first waiting block)
            }
            while ((int32_t) (*h_flag - expect) < 0) {
                ggml_cuda_poll_pause();
            }
            __threadfence_system();
            if (tle && tle[2] == 0) {
                tle[2] = moe4_clock();   // the CPU rows' flag seen (the first waiting block to see it)
            }
        }
        __syncthreads();
#pragma unroll
        for (int slot = 0; slot < MOE4_USED; slot++) {
            if (!addr[3*(t*MOE4_USED + slot) + 2]) {
                vr[slot] = h_res[(size_t) (t*MOE4_USED + slot)*MOE4_EMB + row];
            }
        }
    }
    float routed = 0.0f;
#pragma unroll
    for (int slot = 0; slot < MOE4_USED; slot++) {
        routed += vr[slot]*routing[t*MOE4_USED + slot];
    }
    if (fp && tile == 0 && threadIdx.x < 2*MOE4_USED) {   // DIAGNOSTIC: the weights read were the expert's, after the read
        const int slot = threadIdx.x / 2, part = threadIdx.x % 2;
        const uint64_t w = addr[3*(t*MOE4_USED + slot) + 2*part];
        if (w) {
            const uint8_t * ref = fp + ((size_t) ids[t*MOE4_USED + slot]*2 + part)*64;
            bool same = true;
            for (int b = 0; b < 64; b++) {
                same = same && ((const volatile uint8_t *) w)[b] == ref[b];
            }
            if (!same) {
                atomicAdd_system(fp_bad, 1u);
                atomicAdd_system(fp_bad + 1 + min(hslot, 61u), 1u);   // per hosted layer
            }
        }
    }
    float v = moe4_dot<GGML_TYPE_Q8_0, 16, MOE4_FF/32>(sdown, row, MOE4_FF/32, mid + ((MOE4_USED + 1)*t + MOE4_USED)*(MOE4_FF/32), l16);
    v = moe4_sum16<dpp>(v);
    if (l16 == 0) {
        const float g = 1.0f / (1.0f + expf(-logits[t*(MOE4_NEXP + 1) + MOE4_NEXP]));
        out[(size_t) t*MOE4_EMB + row] = routed + g*v;
    }
    if (tl && threadIdx.x == 0 && job == gridDim.x*gridDim.y - 1) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 8] = moe4_clock();   // the last block's end, roughly
    }
}

// k_moe4_down without the wait for the host's rows (k_moe4_merge adds them), the timeline and the read check
// (GGML_CUDA_MOE4_DOWN_PLAIN, default 2): less code to fetch cold between two layers (k_moe4_down 14.6 KiB). rolled: the
// experts' loop not unrolled (one dot's code instead of 8), the routed sum in the same order
template <ggml_type dtype, bool dpp, bool rolled>
static __global__ void __launch_bounds__(128) k_moe4_down_plain(const block_q8_1 * __restrict__ mid, const uint64_t * __restrict__ addr,
        const float * __restrict__ routing, const float * __restrict__ logits, const char * __restrict__ sdown, float * __restrict__ out) {
    const int job = blockIdx.y*gridDim.x + blockIdx.x;
    const int t = job % gridDim.y, tile = job / gridDim.y;
    const int row = tile*8 + threadIdx.x/16, l16 = threadIdx.x % 16;
    constexpr int bpr = MOE4_FF / ggml_cuda_type_traits<dtype>::qk;
    float routed = 0.0f;
    if constexpr (rolled) {
#pragma unroll 1
        for (int slot = 0; slot < MOE4_USED; slot++) {
            const char * w = (const char *) addr[3*(t*MOE4_USED + slot) + 2];
            float vr = 0.0f;
            if (w) {
                vr = moe4_sum16<dpp>(moe4_dot<dtype, 16>(w, row, bpr, mid + ((MOE4_USED + 1)*t + slot)*(MOE4_FF/32), l16));
            }
            routed += vr*routing[t*MOE4_USED + slot];
        }
    } else {
        float vr[MOE4_USED];
#pragma unroll
        for (int slot = 0; slot < MOE4_USED; slot++) {
            const char * w = (const char *) addr[3*(t*MOE4_USED + slot) + 2];
            vr[slot] = 0.0f;
            if (w) {
                vr[slot] = moe4_sum16<dpp>(moe4_dot<dtype, 16>(w, row, bpr, mid + ((MOE4_USED + 1)*t + slot)*(MOE4_FF/32), l16));
            }
        }
#pragma unroll
        for (int slot = 0; slot < MOE4_USED; slot++) {
            routed += vr[slot]*routing[t*MOE4_USED + slot];
        }
    }
    float v = moe4_dot<GGML_TYPE_Q8_0, 16, MOE4_FF/32>(sdown, row, MOE4_FF/32, mid + ((MOE4_USED + 1)*t + MOE4_USED)*(MOE4_FF/32), l16);
    v = moe4_sum16<dpp>(v);
    if (l16 == 0) {
        const float g = 1.0f / (1.0f + expf(-logits[t*(MOE4_NEXP + 1) + MOE4_NEXP]));
        out[(size_t) t*MOE4_EMB + row] = routed + g*v;
    }
}

// the host's rows after the down kernel (GGML_CUDA_MOE4_MERGE, default): the down kernel computes the card's rows without
// waiting, then one block per 256 outputs of a token with CPU rows waits for them and adds them. Waiting in every block of
// the down kernel held the GPU: the blocks past what it keeps resident started after the flag only (15 Dec.: flag seen ->
// the down's end 75 us a layer under VRAM pressure)
static __global__ void __launch_bounds__(256) k_moe4_merge(const uint64_t * __restrict__ addr, const float * __restrict__ routing,
        float * __restrict__ out, const volatile float * h_res, const volatile uint32_t * h_flag, const uint32_t * d_expect,
        volatile unsigned long long * tl) {
    const int t = blockIdx.y, i = blockIdx.x*256 + threadIdx.x;
    uint32_t cpu = 0;
#pragma unroll
    for (int slot = 0; slot < MOE4_USED; slot++) {
        cpu |= addr[3*(t*MOE4_USED + slot) + 2] == 0 ? 1u << slot : 0u;
    }
    if (cpu == 0) {
        return;
    }
    if (threadIdx.x == 0) {
        const uint32_t expect = *d_expect;
        volatile unsigned long long * tle = tl ? tl + (expect % MOE4_TL_RING)*MOE4_TL_W : nullptr;
        if (tle && tle[4] == 0) {
            tle[4] = moe4_clock();
        }
        while ((int32_t) (*h_flag - expect) < 0) {
            ggml_cuda_poll_pause();
        }
        __threadfence_system();
        if (tle && tle[2] == 0) {
            tle[2] = moe4_clock();
        }
    }
    __syncthreads();
    if (i < MOE4_EMB) {
        float s = 0.0f;
#pragma unroll
        for (int slot = 0; slot < MOE4_USED; slot++) {
            if (cpu & (1u << slot)) {
                s += h_res[(size_t) (t*MOE4_USED + slot)*MOE4_EMB + i]*routing[t*MOE4_USED + slot];
            }
        }
        out[(size_t) t*MOE4_EMB + i] += s;
    }
}

// GGML_CUDA_MOE4_MERGE=2 (trial): one block a range of 8 rows for every token (grid MOE4_EMB/8, all resident: 256 blocks
// against 504 places on a 7900 XT), the host's rows awaited once per block after the card's rows of every token. With a
// block per (range, token), past one token the waiting blocks held every place and the rest of the down started after the
// flag (15 Dec.: 504 resident, 256 x T blocks; the last block started after the flag in 72 % of the layers)
template <ggml_type dtype>
static __global__ void __launch_bounds__(128) k_moe4_down_rows(const block_q8_1 * __restrict__ mid, const uint64_t * __restrict__ addr,
        const float * __restrict__ routing, const float * __restrict__ logits, const char * __restrict__ sdown, float * __restrict__ out,
        const volatile float * h_res, const volatile uint32_t * h_flag, const uint32_t * d_expect, const int T,
        const int32_t * __restrict__ ids, const uint8_t * fp, unsigned int * fp_bad, const uint32_t hslot,
        volatile unsigned long long * tl) {
    const int tile = blockIdx.x;
    const int row = tile*8 + threadIdx.x/16, l16 = threadIdx.x % 16;
    constexpr int bpr = MOE4_FF / ggml_cuda_type_traits<dtype>::qk;
    if (tl && tile == 0 && threadIdx.x == 0) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 14] = moe4_clock();
    }
    uint64_t cpu_all = 0;   // 8 bits a token: its slots the host computed
    for (int t = 0; t < T; t++) {
        float routed = 0.0f;
        uint32_t cpu = 0;
#pragma unroll
        for (int slot = 0; slot < MOE4_USED; slot++) {
            const char * w = (const char *) addr[3*(t*MOE4_USED + slot) + 2];
            if (w) {
                float v = moe4_dot<dtype, 16>(w, row, bpr, mid + ((MOE4_USED + 1)*t + slot)*(MOE4_FF/32), l16);
                routed += warp_reduce_sum<16>(v)*routing[t*MOE4_USED + slot];
            } else {
                cpu |= 1u << slot;
            }
        }
        cpu_all |= (uint64_t) cpu << (8*t);
        if (fp && tile == 0 && threadIdx.x < 2*MOE4_USED) {   // DIAGNOSTIC: the weights read were the expert's, after the read
            const int slot = threadIdx.x / 2, part = threadIdx.x % 2;
            const uint64_t w = addr[3*(t*MOE4_USED + slot) + 2*part];
            if (w) {
                const uint8_t * ref = fp + ((size_t) ids[t*MOE4_USED + slot]*2 + part)*64;
                bool same = true;
                for (int b = 0; b < 64; b++) {
                    same = same && ((const volatile uint8_t *) w)[b] == ref[b];
                }
                if (!same) {
                    atomicAdd_system(fp_bad, 1u);
                    atomicAdd_system(fp_bad + 1 + min(hslot, 61u), 1u);
                }
            }
        }
        float v = moe4_dot<GGML_TYPE_Q8_0, 16, MOE4_FF/32>(sdown, row, MOE4_FF/32, mid + ((MOE4_USED + 1)*t + MOE4_USED)*(MOE4_FF/32), l16);
        v = warp_reduce_sum<16>(v);
        if (l16 == 0) {
            const float g = 1.0f / (1.0f + expf(-logits[t*(MOE4_NEXP + 1) + MOE4_NEXP]));
            out[(size_t) t*MOE4_EMB + row] = routed + g*v;
        }
    }
    if (cpu_all != 0) {   // uniform in the block
        if (threadIdx.x == 0) {
            const uint32_t expect = *d_expect;
            volatile unsigned long long * tle = tl ? tl + (expect % MOE4_TL_RING)*MOE4_TL_W : nullptr;
            if (tle && tle[4] == 0) {
                tle[4] = moe4_clock();
            }
            while ((int32_t) (*h_flag - expect) < 0) {
                ggml_cuda_poll_pause();
            }
            __threadfence_system();
            if (tle && tle[2] == 0) {
                tle[2] = moe4_clock();
            }
        }
        __syncthreads();
        if (l16 == 0) {
            for (int t = 0; t < T; t++) {
                const uint32_t cpu = (uint32_t) (cpu_all >> (8*t)) & 0xFFu;
                if (cpu == 0) {
                    continue;
                }
                float s = 0.0f;
#pragma unroll
                for (int slot = 0; slot < MOE4_USED; slot++) {
                    if (cpu & (1u << slot)) {
                        s += h_res[(size_t) (t*MOE4_USED + slot)*MOE4_EMB + row]*routing[t*MOE4_USED + slot];
                    }
                }
                out[(size_t) t*MOE4_EMB + row] += s;
            }
        }
    }
    if (tl && threadIdx.x == 0 && tile == gridDim.x - 1) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 8] = moe4_clock();
    }
}

static bool moe4_type_ok(const ggml_type t) {
    switch (t) {
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_XS: case GGML_TYPE_KF4:
        case GGML_TYPE_IQ4_K: case GGML_TYPE_IQ5_K: case GGML_TYPE_IQ6_K:
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_moe4_supported(const ggml_type gu_type, const ggml_type down_type) {
    // IQ1_M: gate / up only (ISTA's Qwen4 IQ3_XXS, layer 1), by the generic dot product
    return (moe4_type_ok(gu_type) || gu_type == GGML_TYPE_IQ1_M) && moe4_type_ok(down_type);
}

// the guard's record (moe4_diag), allocated once, read after each synchronize of the backend (ggml_cuda_moe4_check)
static moe4_diag * g_moe4_diag = nullptr;

void ggml_cuda_moe4_check() {
    const volatile moe4_diag * d = g_moe4_diag;
    if (d && d->magic == 0x4D4F4534u) {
        GGML_ABORT("MOE4: no expert for token %d at its pick %d, its router logits not finite (first: %g %g %g %g): a NaN "
                   "reached this layer's router (GGML_CUDA_MOE4=0 to compare)", d->t, d->k,
                   d->logit[0], d->logit[1], d->logit[2], d->logit[3]);
    }
}

static moe4_diag * ggml_cuda_moe4_diag() {
    static bool tried = false;
    if (!tried) {
        tried = true;
        void * p = nullptr;
        if (cudaHostAlloc(&p, sizeof(moe4_diag), cudaHostAllocMapped) == cudaSuccess) {
            memset(p, 0, sizeof(moe4_diag));
            g_moe4_diag = (moe4_diag *) p;
        } else {
            (void) cudaGetLastError();
        }
    }
    return g_moe4_diag;
}

static void ggml_cuda_moe4_run(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a, char * keep, bool legacy = false);

// SPLIT with the host's plan: the experts the host moved to the card (h_plan2: up, gate, down entry addresses of their
// rows, rows each; 0 elsewhere) are copied once flag reaches this layer's publication; their rows take those addresses,
// and masks2 lists them alone for a second gate pass (the resident rows' gate ran meanwhile)
// skip (GGML_CUDA_MOE4_SPLIT_SKIP, default 1): every row of the layer resident (no row without an address, so no CPU row,
// and the host moves only experts of the CPU rows): no wait for the host's decision, no moved expert, masks2 empty
static __global__ void __launch_bounds__(256) k_moe4_split(const int32_t * __restrict__ ids, const int T, uint64_t * addr,
        uint32_t * __restrict__ masks2, const volatile uint64_t * plan2, const volatile uint32_t * flag,
        const uint32_t * __restrict__ d_expect, volatile unsigned long long * tl, const int skip) {
    __shared__ uint32_t slots[MOE4_NEXP];
    __shared__ int absent;
    slots[threadIdx.x] = 0;
    if (threadIdx.x == 0) {
        absent = 0;
    }
    __syncthreads();
    if (skip && threadIdx.x < T*MOE4_USED && addr[3*threadIdx.x + 0] == 0) {
        absent = 1;
    }
    __syncthreads();
    if (skip && !absent) {
        if (threadIdx.x < T*(MOE4_USED + 1)) {
            masks2[threadIdx.x] = 0;
        }
        return;
    }
    if (threadIdx.x == 0) {
        const uint32_t value = *d_expect;
        const unsigned long long t0 = tl ? moe4_clock() : 0;
        if (tl) {
            tl[(value % MOE4_TL_RING)*MOE4_TL_W + 12] = t0;
        }
        while ((int32_t) (*flag - value) < 0) {
            ggml_cuda_poll_pause();
        }
        __threadfence_system();
        if (tl) {
            tl[(value % MOE4_TL_RING)*MOE4_TL_W + 3] = moe4_clock() - t0;   // the wait for the moved experts
        }
    }
    __syncthreads();
    const int t = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t assigned = 0;
    if (t < T && lane < MOE4_USED) {
        const int rows = T*MOE4_USED, r = t*MOE4_USED + lane;
        assigned = (uint32_t) ids[r];
        const uint64_t g = plan2[rows + r];
        if (g != 0) {
            addr[3*r + 0] = g;
            addr[3*r + 1] = plan2[r];
            addr[3*r + 2] = plan2[2*rows + r];
            atomicOr(&slots[assigned], (uint32_t) (lane + 1) << (4*t));
        }
    }
    __syncthreads();
    if (t < T && lane <= MOE4_USED) {
        const uint32_t mask = lane == MOE4_USED ? 0u : slots[assigned];
        masks2[t*(MOE4_USED + 1) + lane] = mask != 0 && (__ffs(mask) - 1)/4 == t ? mask : 0;
    }
}

// TEMPORARY: GGML_CUDA_MOE4_CHECK=1 (with GGML_CUDA_DISABLE_GRAPHS=1): every block twice on separate scratch, each stage
// compared bit for bit
void ggml_cuda_moe4(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a) {
    static const bool check = getenv("GGML_CUDA_MOE4_CHECK") && atoi(getenv("GGML_CUDA_MOE4_CHECK")) != 0;
    if (!check || a.table || a.hplan) {
        ggml_cuda_moe4_run(ctx, a, nullptr);
        return;
    }
    static long calls = 0, bad = 0;
    const size_t n = (size_t) 2 << 20;
    char * k1, * k2;
    CUDA_CHECK(cudaMalloc(&k1, n)); CUDA_CHECK(cudaMalloc(&k2, n));
    CUDA_CHECK(cudaMemset(k1, 0x7F, n)); CUDA_CHECK(cudaMemset(k2, 0x7F, n));
    // both read a private copy of the input (the output may take its memory: ggml-alloc sees it dead after the router)
    float * xc; CUDA_CHECK(cudaMalloc(&xc, (size_t) a.T*MOE4_EMB*sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(xc, a.x, (size_t) a.T*MOE4_EMB*sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
    static long alias = 0;
    alias += (const void *) a.out == (const void *) a.x;
    ggml_cuda_moe4_args a1 = a; a1.x = xc;
    ggml_cuda_moe4_args b = a1;
    float * o2; CUDA_CHECK(cudaMalloc(&o2, (size_t) a.T*MOE4_EMB*sizeof(float)));
    b.out = o2;
    static const bool legacy_ref = getenv("GGML_CUDA_MOE4_CHECK") && atoi(getenv("GGML_CUDA_MOE4_CHECK")) == 2;   // 2: against the old gate
    ggml_cuda_moe4_run(ctx, a1, k1);
    ggml_cuda_moe4_run(ctx, b, k2, legacy_ref);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    std::vector<char> h1(n), h2(n);
    CUDA_CHECK(cudaMemcpy(h1.data(), k1, n, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(h2.data(), k2, n, cudaMemcpyDeviceToHost));
    std::vector<float> f1((size_t) a.T*MOE4_EMB), f2(f1.size());
    CUDA_CHECK(cudaMemcpy(f1.data(), a.out, f1.size()*4, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(f2.data(), o2, f2.size()*4, cudaMemcpyDeviceToHost));
    const int T = a.T;
    const size_t sz[6] = { (size_t) T*(MOE4_NEXP + 1)*4, (size_t) T*(MOE4_EMB/32)*sizeof(block_q8_1), (size_t) T*MOE4_USED*4,
        (size_t) T*MOE4_USED*4, (size_t) T*(MOE4_USED + 1)*4, (size_t) T*(MOE4_USED + 1)*(MOE4_FF/32)*sizeof(block_q8_1) };
    const char * nm[6] = { "logits", "xq", "ids", "routing", "masks", "mid" };
    size_t off = 0;
    std::string diff;
    for (int k = 0; k < 6; k++) {
        if (memcmp(h1.data() + off, h2.data() + off, sz[k]) != 0) {
            size_t first = 0; while (h1[off + first] == h2[off + first]) first++;
            diff += std::string(" ") + nm[k] + "@" + std::to_string(first);
        }
        off += GGML_PAD(sz[k], 256);
    }
    if (memcmp(f1.data(), f2.data(), f1.size()*4) != 0) diff += " out";
    calls++;
    if (!diff.empty()) {
        bad++;
        if (bad <= 20) fprintf(stderr, "MOE4_CHECK T=%d types %d/%d differs:%s\n", T, (int) a.gu_type, (int) a.down_type, diff.c_str());
    }
    if (calls % 2000 == 0) fprintf(stderr, "MOE4_CHECK %ld calls, %ld differ, out on the input %ld\n", calls, bad, alias);
    CUDA_CHECK(cudaFree(xc));
    CUDA_CHECK(cudaFree(k1)); CUDA_CHECK(cudaFree(k2)); CUDA_CHECK(cudaFree(o2));
}

// legacy (MOE4_CHECK's second run): the gate as before 22 Dec. (generic dot product of the routed experts, the shared one in the
// gate's launch)
static void ggml_cuda_moe4_run(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a, char * keep, const bool legacy) {
    cudaStream_t stream = ctx.stream();
    const int T = a.T;
    const size_t s_logits = GGML_PAD((size_t) T*(MOE4_NEXP + 1)*sizeof(float), 256);
    const size_t s_xq     = GGML_PAD((size_t) T*(MOE4_EMB/32)*sizeof(block_q8_1), 256);
    const size_t s_ids    = GGML_PAD((size_t) T*MOE4_USED*sizeof(int32_t), 256);
    const size_t s_rout   = GGML_PAD((size_t) T*MOE4_USED*sizeof(float), 256);
    const size_t s_masks  = GGML_PAD((size_t) T*(MOE4_USED + 1)*sizeof(uint32_t), 256);
    const size_t s_mid    = GGML_PAD((size_t) T*(MOE4_USED + 1)*(MOE4_FF/32)*sizeof(block_q8_1), 256);
    const size_t s_addr   = GGML_PAD((size_t) T*MOE4_USED*3*sizeof(uint64_t), 256);
    ggml_cuda_pool_alloc<char> buf(ctx.pool());
    char * p = keep ? keep : buf.alloc(s_logits + s_xq + s_ids + s_rout + s_masks + s_mid + s_addr + s_masks);
    float      * logits  = (float *)      p; p += s_logits;
    block_q8_1 * xq      = (block_q8_1 *) p; p += s_xq;
    int32_t    * ids     = (int32_t *)    p; p += s_ids;
    float      * routing = (float *)      p; p += s_rout;
    uint32_t   * masks   = (uint32_t *)   p; p += s_masks;
    block_q8_1 * mid     = (block_q8_1 *) p; p += s_mid;
    uint64_t   * addr    = (uint64_t *)   p; p += s_addr;
    uint32_t   * masks2  = (uint32_t *)   p;

    const dim3 g1(MOE4_NEXP + 1 + MOE4_EMB/32/4, (T + 3)/4);
    // GGML_CUDA_MOE4_FUSE_PLAN: default under HIP (RX 7900 XT, Qwen4 IQ4K + MTP n-max 4 at a fixed draft length, the
    // same binary, 3 pairs: a short step 15.16 - 15.23 -> 15.08 - 15.16 ms, a launch and its gap less a layer), off on
    // NVIDIA (RTX 3090 equal; it would set aside ACT8_FENCE=3 and the shared expert in the plan's launch)
#if defined(GGML_USE_HIP)
    constexpr bool fuse_plan_default = true;
#else
    constexpr bool fuse_plan_default = false;
#endif // defined(GGML_USE_HIP)
    static const bool fuse_plan = [] { const char * e = getenv("GGML_CUDA_MOE4_FUSE_PLAN"); return e ? atoi(e) != 0 : fuse_plan_default; }();
    // GGML_CUDA_MOE4_ACT8_FENCE: the q8_0 activations for the host's CPU rows. 3 (default on NVIDIA) copied by the plan's block 0
    // before the system fence it makes for the ids (each thread fences its own writes, then the publication); 1 by the
    // input kernel, a system fence per warp (before); 0 no fence (trial, not ordered by the memory model). RTX 3090,
    // UD-Q3_K_XL, DFlash2 tg 512 tokens: 1 330.5 t/s, 3 341.3, 0 338.2 (a fence per block measured as one per warp): the
    // input kernel waited for its writes' round trip over PCIe, 6 -> 28 us a layer at T > 4. HIP keeps 1: RX 7900 XT,
    // Qwen4 IQ4K, tg-bench MTP, the same binary, 5 pairs: 1 11.85 - 11.90 ms a short step, 3 11.95 - 12.02 (the plan's
    // block writing the copy before its publication is on the critical path, the input's fence is cheap there)
#if defined(GGML_USE_HIP)
    constexpr int act8_fence_default = 1;
#else
    constexpr int act8_fence_default = 3;
#endif // defined(GGML_USE_HIP)
    static const int act8_fence = getenv("GGML_CUDA_MOE4_ACT8_FENCE") ? atoi(getenv("GGML_CUDA_MOE4_ACT8_FENCE")) : act8_fence_default;
    const bool act8_in_plan  = act8_fence == 3 && !fuse_plan && a.h_act8 != nullptr;
    const bool act8_on_ask   = a.tab && a.h_act8;   // by the plan, for a layer that asks the host
    const bool act8_in_input = !act8_in_plan && !act8_on_ask;
    static const bool moe4_preload = [] { const char * e = getenv("GGML_CUDA_MOE4_PRELOAD"); return e == nullptr || atoi(e) != 0; }();
    static const bool moe4_spre = [] { const char * e = getenv("GGML_CUDA_MOE4_SPRE"); return e == nullptr || atoi(e) != 0; }();
    // GGML_CUDA_MOE4_SHARED_PLAN: 1 the shared expert in the plan's launch, 0 in the gate's; unset: HIP 1; NVIDIA 1 when
    // the plan may wait for the host (expert cache: the shared expert's 16 blocks run during that wait), 0 when every
    // expert is on the card: its 16 blocks beside a plan that waits for nothing are the step's tail there, bounded by
    // their own latency (16 blocks of 256 threads on 82 SMs), where the gate's grid spreads them. RTX 3090, Qwen4
    // UD-Q3_K_XL on the card, the same binary, ABBA, same texts (md5): DFlash2 6 rows a step 12.082 -> 11.630 ms (code),
    // 12.165 -> 11.707 (prose); no draft 5.928 -> 5.817. With the cache (partial pool): nothing readable either way.
    static const int shared_plan_env = [] { const char * e = getenv("GGML_CUDA_MOE4_SHARED_PLAN"); return e == nullptr ? -1 : atoi(e) != 0 ? 1 : 0; }();
#if defined(GGML_USE_HIP)
    const bool shared_plan_want = shared_plan_env != 0;
#else
    const bool host_plan = a.table || a.hplan || a.mail || a.h_ids || a.fp || a.defer_wait || a.h_act8;
    const bool shared_plan_want = shared_plan_env < 0 ? host_plan : shared_plan_env != 0;
#endif // defined(GGML_USE_HIP)
#if !defined(GGML_USE_HIP)
    static const bool shared_stream_env = getenv("GGML_CUDA_MOE4_SHARED_STREAM") && atoi(getenv("GGML_CUDA_MOE4_SHARED_STREAM")) != 0;
#else
    static const bool shared_stream_env = false;   // a queue more under HIP
#endif // !defined(GGML_USE_HIP)
    const bool shared_stream = shared_stream_env && moe4_spre && moe4_preload && !legacy;
    // the shared expert in the plan's launch (k_moe4_plan): its preloaded form only, the plan launched apart
    const bool shared_plan = !shared_stream && shared_plan_want && !fuse_plan && moe4_spre && moe4_preload && !legacy;
    static cudaStream_t s_side[GGML_CUDA_MAX_DEVICES] = {};
    static cudaEvent_t s_fork[GGML_CUDA_MAX_DEVICES] = {}, s_join[GGML_CUDA_MAX_DEVICES] = {};
    if (shared_stream) {
        const int dev = ctx.device;
        if (!s_side[dev]) {
            int least = 0, greatest = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
            CUDA_CHECK(cudaStreamCreateWithPriority(&s_side[dev], cudaStreamNonBlocking, greatest));
            CUDA_CHECK(cudaEventCreateWithFlags(&s_fork[dev], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&s_join[dev], cudaEventDisableTiming));
        }
    }
    if (fuse_plan) {
        // launched below with the plan's arguments
    } else if (act8_fence == 0 || act8_fence == 3) {
        if (a.router_bf16) {
            k_moe4_input<true, 0><<<g1, 128, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq);
        } else {
            k_moe4_input<false, 0><<<g1, 128, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq);
        }
    } else if (a.router_bf16) {
        k_moe4_input<true><<<g1, 128, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq);
    } else {
        k_moe4_input<false><<<g1, 128, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq);
    }
    if (shared_stream && !fuse_plan) {
        const int dev = ctx.device;
        CUDA_CHECK(cudaEventRecord(s_fork[dev], stream));
        CUDA_CHECK(cudaStreamWaitEvent(s_side[dev], s_fork[dev], 0));
        k_moe4_shared_gu<<<MOE4_FF/32, 256, 0, s_side[dev]>>>(T, xq, (const char *) a.sgate, (const char *) a.sup, mid);
        CUDA_CHECK(cudaEventRecord(s_join[dev], s_side[dev]));
    }
    moe4_plan_args pa = {};
    pa.diag = ggml_cuda_moe4_diag();
    pa.gate = (const char *) a.gate; pa.up = (const char *) a.up; pa.down = (const char *) a.down;
    pa.gnb2 = a.gate_nb2; pa.unb2 = a.up_nb2; pa.dnb2 = a.down_nb2;
    pa.table = a.table; pa.roff[0] = a.roff[0]; pa.roff[1] = a.roff[1]; pa.roff[2] = a.roff[2];
    pa.h_ids = a.h_ids; pa.d_seq = a.d_seq; pa.d_expect = a.d_expect; pa.mail = a.mail; pa.slot = a.slot;
    pa.fp = a.fp; pa.fp_bad = a.fp_bad; pa.defer_wait = a.defer_wait;
    pa.hplan = a.hplan; pa.hflag = a.hflag; pa.tl = a.tab ? nullptr : a.tl;
    pa.tab = a.tab; pa.tab_ids = a.tab_ids; pa.tab_ids_h = a.tab_ids_h; pa.n_ids = a.tab ? a.tab_last : 0; pa.direct = a.direct; pa.m_ids = a.m_ids;
    if (act8_in_plan || act8_on_ask) {
        pa.xq8 = xq; pa.h_act8 = (block_q8_0 *) a.h_act8;
    }
    if (fuse_plan) {
        GGML_ASSERT(T <= 8);
        static bool said = false;
        if (!said) {
            said = true;
            GGML_LOG_INFO("%s: the MoE block's input and plan in one launch (GGML_CUDA_MOE4_FUSE_PLAN)\n", __func__);
        }
        const dim3 gf(MOE4_NEXP + 1 + MOE4_EMB/32/4, 1);
        if (a.router_bf16) {
            k_moe4_input_plan<true><<<gf, 256, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq,
                ids, routing, masks, addr, pa);
        } else {
            k_moe4_input_plan<false><<<gf, 256, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq,
                ids, routing, masks, addr, pa);
        }
    } else {
        static const bool plain_ok = [] { const char * e = getenv("GGML_CUDA_MOE4_PLAN_PLAIN"); return e == nullptr || atoi(e) != 0; }();
        const bool plain = plain_ok && !pa.table && !pa.hplan && !pa.mail && !pa.h_ids && !pa.fp && !pa.defer_wait && !pa.tl && !pa.h_act8;
        if (shared_plan) {
            if (plain) {
                k_moe4_plan<true, true><<<1 + MOE4_FF/32, 256, 0, stream>>>(logits, ids, routing, masks, T, addr, pa, xq,
                    (const char *) a.sgate, (const char *) a.sup, mid);
            } else {
                k_moe4_plan<false, true><<<1 + MOE4_FF/32, 256, 0, stream>>>(logits, ids, routing, masks, T, addr, pa, xq,
                    (const char *) a.sgate, (const char *) a.sup, mid);
            }
        } else if (plain) {
            k_moe4_plan<true><<<1, 256, 0, stream>>>(logits, ids, routing, masks, T, addr, pa, nullptr, nullptr, nullptr, nullptr);
        } else {
            k_moe4_plan<false><<<1, 256, 0, stream>>>(logits, ids, routing, masks, T, addr, pa, nullptr, nullptr, nullptr, nullptr);
        }
    }
    const bool shared_apart = shared_plan || (shared_stream && !fuse_plan);
    const dim3 g3((shared_apart ? MOE4_USED : MOE4_USED + 1)*(MOE4_FF/32), T);
#if defined(GGML_USE_HIP)
    constexpr bool nosh_gate = false;   // not measured on RDNA (the registers' thresholds differ)
#else
    // the gate's instance without the shared expert's code when its slot is not in this grid (k_moe4_gate's nosh)
    const bool nosh_gate = shared_apart && moe4_spre && moe4_preload && !legacy;
#endif // defined(GGML_USE_HIP)
    for (int pass = 0; pass < (a.split_flag ? 2 : 1); pass++) {
        const uint32_t * m = masks;
        if (pass == 1) {
            static const int split_skip = !getenv("GGML_CUDA_MOE4_SPLIT_SKIP") || atoi(getenv("GGML_CUDA_MOE4_SPLIT_SKIP")) != 0;
            k_moe4_split<<<1, 256, 0, stream>>>(ids, T, addr, masks2, a.hplan2, a.split_flag, a.d_expect, a.tl, split_skip);
            m = masks2;
        }
        static const bool moe4_iq1m_dec = !getenv("GGML_CUDA_MOE4_IQ1M_DEC") || atoi(getenv("GGML_CUDA_MOE4_IQ1M_DEC")) != 0;
        switch (a.gu_type) {
#define MOE4_G(tt) case tt: if (legacy) k_moe4_gate<tt, false, true><<<g3, 512, 0, stream>>>(xq, addr, m, \
            (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13); \
            else if (nosh_gate) k_moe4_gate<tt, true, true, true><<<g3, 512, 0, stream>>>(xq, addr, m, \
            (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13); \
            else if (moe4_spre && moe4_preload) k_moe4_gate<tt, true, true><<<g3, 512, 0, stream>>>(xq, addr, m, \
            (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13); \
            else if (moe4_preload) k_moe4_gate<tt, true><<<g3, 512, 0, stream>>>(xq, addr, m, \
            (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13); \
            else k_moe4_gate<tt, false><<<g3, 512, 0, stream>>>(xq, addr, m, \
            (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13); break;
            case GGML_TYPE_IQ1_M:   // GGML_CUDA_MOE4_IQ1M_DEC (trial, default 1): 0 the generic dot product
                // (the routed experts' preload is the decode; the shared expert's, spre, as for the other types)
                if (moe4_iq1m_dec && moe4_preload) {
                    if (moe4_spre) k_moe4_gate<GGML_TYPE_IQ1_M, true, true><<<g3, 512, 0, stream>>>(xq, addr, m,
                        (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13);
                    else k_moe4_gate<GGML_TYPE_IQ1_M, true><<<g3, 512, 0, stream>>>(xq, addr, m,
                        (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13);
                } else if (moe4_spre && moe4_preload) k_moe4_gate<GGML_TYPE_IQ1_M, false, true><<<g3, 512, 0, stream>>>(xq, addr, m,
                    (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13);
                else k_moe4_gate<GGML_TYPE_IQ1_M, false><<<g3, 512, 0, stream>>>(xq, addr, m,
                    (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13);
                break;
            MOE4_G(GGML_TYPE_IQ2_XXS) MOE4_G(GGML_TYPE_IQ2_XS) MOE4_G(GGML_TYPE_IQ2_S) MOE4_G(GGML_TYPE_IQ3_XXS)
            MOE4_G(GGML_TYPE_IQ3_S) MOE4_G(GGML_TYPE_Q8_0) MOE4_G(GGML_TYPE_Q4_K) MOE4_G(GGML_TYPE_Q5_K) MOE4_G(GGML_TYPE_Q6_K)
            MOE4_G(GGML_TYPE_IQ4_XS) MOE4_G(GGML_TYPE_IQ4_K) MOE4_G(GGML_TYPE_IQ5_K) MOE4_G(GGML_TYPE_IQ6_K)
            MOE4_G(GGML_TYPE_KF4)
#undef MOE4_G
            default: GGML_ABORT("moe4: gate type");
        }
    }
    if (shared_stream && !fuse_plan) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, s_join[ctx.device], 0));
    }
    // 1 (default): k_moe4_merge; 0: every down block waits; 2: k_moe4_down_rows (trial)
    static const int merge_mode = getenv("GGML_CUDA_MOE4_MERGE") ? atoi(getenv("GGML_CUDA_MOE4_MERGE")) : 1;
    static const bool moe4_dpp16 = [] { const char * e = getenv("GGML_CUDA_MOE4_DPP16"); return e == nullptr || atoi(e) != 0; }();
    static const bool late_merge = merge_mode == 1;
    if (a.tl) {   // DIAGNOSTIC: the down kernel's blocks the card keeps resident, against its grid
        static bool logged = false;
        if (!logged) {
            logged = true;
            int occ = 0, dev = 0, cu = 0;
            (void) cudaGetDevice(&dev);
            cu = ggml_cuda_info().devices[dev].nsm;
            switch (a.down_type) {
#define MOE4_O(tt) case tt: (void) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_moe4_down<tt>, 128, 0); break;
                MOE4_O(GGML_TYPE_IQ2_XXS) MOE4_O(GGML_TYPE_IQ2_XS) MOE4_O(GGML_TYPE_IQ2_S) MOE4_O(GGML_TYPE_IQ3_XXS)
                MOE4_O(GGML_TYPE_IQ3_S) MOE4_O(GGML_TYPE_Q8_0) MOE4_O(GGML_TYPE_Q4_K) MOE4_O(GGML_TYPE_Q5_K) MOE4_O(GGML_TYPE_Q6_K)
                MOE4_O(GGML_TYPE_IQ4_XS) MOE4_O(GGML_TYPE_IQ4_K) MOE4_O(GGML_TYPE_IQ5_K) MOE4_O(GGML_TYPE_IQ6_K)
                MOE4_O(GGML_TYPE_KF4)
#undef MOE4_O
                default: break;
            }
            GGML_LOG_INFO("moe4: down kernel (type %d): %d blocks resident per CU x %d CUs = %d, grid %d blocks a token\n",
                          (int) a.down_type, occ, cu, occ*cu, MOE4_EMB/8);
        }
    }
    const bool merge = late_merge && a.h_flag;   // the host's rows (with the cache)
    const dim3 g4(MOE4_EMB/8, T);
    if (merge_mode == 2 && a.h_flag) {
        switch (a.down_type) {
#define MOE4_R(tt) case tt: k_moe4_down_rows<tt><<<MOE4_EMB/8, 128, 0, stream>>>(mid, addr, routing, logits, \
            (const char *) a.sdown, a.out, a.h_res, a.h_flag, a.d_expect, T, ids, a.fp, a.fp_bad, a.slot, a.tl); break;
            MOE4_R(GGML_TYPE_IQ2_XXS) MOE4_R(GGML_TYPE_IQ2_XS) MOE4_R(GGML_TYPE_IQ2_S) MOE4_R(GGML_TYPE_IQ3_XXS)
            MOE4_R(GGML_TYPE_IQ3_S) MOE4_R(GGML_TYPE_Q8_0) MOE4_R(GGML_TYPE_Q4_K) MOE4_R(GGML_TYPE_Q5_K) MOE4_R(GGML_TYPE_Q6_K)
            MOE4_R(GGML_TYPE_IQ4_XS) MOE4_R(GGML_TYPE_IQ4_K) MOE4_R(GGML_TYPE_IQ5_K) MOE4_R(GGML_TYPE_IQ6_K)
            MOE4_R(GGML_TYPE_KF4)
#undef MOE4_R
            default: GGML_ABORT("moe4: down type");
        }
        return;
    }
    // GGML_CUDA_MOE4_DOWN_PLAIN: 2 (default, Fred 18 Dec.) k_moe4_down_plain rolled, 1 unrolled, 0 k_moe4_down; only without
    // a wait in the down kernel (no host rows, or k_moe4_merge), the timeline and the read check. ISTA IQ3_XXS under HRX,
    // DFlash2, 2 runs each: the step -0.11 (english) / -0.15 ms (code), unrolled equal; same texts to the bit
    static const int down_plain = getenv("GGML_CUDA_MOE4_DOWN_PLAIN") ? atoi(getenv("GGML_CUDA_MOE4_DOWN_PLAIN")) : 2;
    if (down_plain && moe4_dpp16 && (!a.h_flag || merge) && !a.tl && !a.fp) {
        switch (a.down_type) {
#define MOE4_P(tt) case tt: if (down_plain == 2) k_moe4_down_plain<tt, true, true><<<g4, 128, 0, stream>>>(mid, addr, routing, logits, \
            (const char *) a.sdown, a.out); else k_moe4_down_plain<tt, true, false><<<g4, 128, 0, stream>>>(mid, addr, routing, logits, \
            (const char *) a.sdown, a.out); break;
            MOE4_P(GGML_TYPE_IQ2_XXS) MOE4_P(GGML_TYPE_IQ2_XS) MOE4_P(GGML_TYPE_IQ2_S) MOE4_P(GGML_TYPE_IQ3_XXS)
            MOE4_P(GGML_TYPE_IQ3_S) MOE4_P(GGML_TYPE_Q8_0) MOE4_P(GGML_TYPE_Q4_K) MOE4_P(GGML_TYPE_Q5_K) MOE4_P(GGML_TYPE_Q6_K)
            MOE4_P(GGML_TYPE_IQ4_XS) MOE4_P(GGML_TYPE_IQ4_K) MOE4_P(GGML_TYPE_IQ5_K) MOE4_P(GGML_TYPE_IQ6_K)
            MOE4_P(GGML_TYPE_KF4)
#undef MOE4_P
            default: GGML_ABORT("moe4: down type");
        }
        if (merge) {
            k_moe4_merge<<<dim3((MOE4_EMB + 255)/256, T), 256, 0, stream>>>(addr, routing, a.out, a.h_res, a.h_flag, a.d_expect, a.tl);
        }
        return;
    }
    switch (a.down_type) {
#define MOE4_D(tt) case tt: if (moe4_dpp16) k_moe4_down<tt, true><<<g4, 128, 0, stream>>>(mid, addr, routing, logits, \
            (const char *) a.sdown, a.out, a.h_res, a.h_flag, a.d_expect, ids, a.fp, a.fp_bad, a.slot, a.tl, merge); \
            else k_moe4_down<tt><<<g4, 128, 0, stream>>>(mid, addr, routing, logits, \
            (const char *) a.sdown, a.out, a.h_res, a.h_flag, a.d_expect, ids, a.fp, a.fp_bad, a.slot, a.tl, merge); break;
        MOE4_D(GGML_TYPE_IQ2_XXS) MOE4_D(GGML_TYPE_IQ2_XS) MOE4_D(GGML_TYPE_IQ2_S) MOE4_D(GGML_TYPE_IQ3_XXS)
        MOE4_D(GGML_TYPE_IQ3_S) MOE4_D(GGML_TYPE_Q8_0) MOE4_D(GGML_TYPE_Q4_K) MOE4_D(GGML_TYPE_Q5_K) MOE4_D(GGML_TYPE_Q6_K)
        MOE4_D(GGML_TYPE_IQ4_XS) MOE4_D(GGML_TYPE_IQ4_K) MOE4_D(GGML_TYPE_IQ5_K) MOE4_D(GGML_TYPE_IQ6_K)
        MOE4_D(GGML_TYPE_KF4)
#undef MOE4_D
        default: GGML_ABORT("moe4: down type");
    }
    if (merge) {
        k_moe4_merge<<<dim3((MOE4_EMB + 255)/256, T), 256, 0, stream>>>(addr, routing, a.out, a.h_res, a.h_flag, a.d_expect, a.tl);
    }
}
