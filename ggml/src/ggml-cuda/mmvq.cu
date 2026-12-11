#include "mmvq.cuh"
#include "ggml-backend-impl.h"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "head-screen.cuh"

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

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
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

// swiglu: the fused gate is a SwiGLU, known when compiled (the generic kernel holds every GLU op, chosen at run time)
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool nt_w = false,
          bool swiglu = false>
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
                        } else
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
    __builtin_memcpy(&r, groups + 1 + MOE_GROUP_MAX_ROWS + c_ncols*chunk, sizeof(r));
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

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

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

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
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
