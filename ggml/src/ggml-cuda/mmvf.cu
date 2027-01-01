#include "ggml.h"
#include "common.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "router-thin.cuh"
#include "gdn-block.cuh"
#include "mmf.cuh"
#include "convert.cuh"
#include "gdn-gates-body.cuh"

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const float * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst_arg,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    // several matrices in one launch (fusion.multi_n, ggml_cuda_mul_mat_vec_f_multi): the block's row selects the matrix
    // and its output
    const T * x_sel          = x_ptr;
    float *   dst_sel        = dst_ptr;
    int       stride_col_dst = stride_col_dst_arg;
    int       row            = blockIdx.x;
    if (fusion.multi_n > 0) {
        int m = 0;
        while (m + 1 < fusion.multi_n && (uint32_t) row >= fusion.multi_row_end[m]) {
            m++;
        }
        const int row_shift = m > 0 ? (int) fusion.multi_row_end[m - 1] : 0;
        x_sel          = (const T *) fusion.multi_x[m];
        dst_sel        = fusion.multi_dst[m];
        stride_col_dst = (int) fusion.multi_row_end[m] - row_shift;
        row           -= row_shift;
    }
    const T       * GGML_CUDA_RESTRICT x   = x_sel;
    const float   * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_sel;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + channel_x  *stride_channel_x   + row*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + channel_y  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + channel_dst*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + channel_x  *stride_channel_x   + row*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + channel_bias*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + channel_bias*stride_channel_dst;
        }
    }

    const float2 * y2 = (const float2 *) y;

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if constexpr (std::is_same_v<T, float>) {
        const float2 * x2 = (const float2 *) x;
        [[maybe_unused]] const float2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const float2 *) gate_x;
            }
        }

        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
            float2 tmpx_gate = make_float2(0.0f, 0.0f);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
    } else if constexpr (std::is_same_v<T, half>) {
        const half2 * x2 = (const half2 *) x;
        [[maybe_unused]] const half2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const half2 *) gate_x;
            }
        }

        if (std::is_same_v<type_acc, float>) {
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = __half22float2(x2[col2]);
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = __half22float2(gate_x2[col2]);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else {
#ifdef FP16_AVAILABLE
            half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
            half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const half2 tmpx = x2[col2];
                half2 tmpx_gate = make_half2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                        }
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
            }

            if constexpr (has_fusion) {
                if (use_gate) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                    }
                }
            }
#else
            NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
        }
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
        const int * x2 = (const int *) x;
        const int * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const int *) gate_x;
            }
        }
        // four values per load when the layout allows (8 bytes of weights per load, as the F32 path): with two the
        // loads in flight halve and a BF16 matrix is read hardly faster than the same matrix in F32
        bool wide = ncols2 % 2 == 0 && stride_col_y2 % 2 == 0 && (uintptr_t) x % 8 == 0 && (uintptr_t) y2 % 16 == 0;
        if constexpr (has_fusion) {
            wide = wide && !use_gate;
        }
        if (wide) {
            const int2   * x4 = (const int2 *) x;
            const float4 * y4 = (const float4 *) y2;
            for (int col4 = tid; col4 < ncols2/2; col4 += block_size) {
                const int2 tmpx = x4[col4];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float4 tmpy = y4[j*(stride_col_y2/2) + col4];
                    ggml_cuda_mad(sumf[j], ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx.x)[0]), tmpy.x);
                    ggml_cuda_mad(sumf[j], ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx.x)[1]), tmpy.y);
                    ggml_cuda_mad(sumf[j], ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx.y)[0]), tmpy.z);
                    ggml_cuda_mad(sumf[j], ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx.y)[1]), tmpy.w);
                }
            }
        }
        for (int col2 = wide ? ncols2 : tid; col2 < ncols2; col2 += block_size) {
            const int tmpx = x2[col2];
            int tmpx_gate = 0;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                        const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                        ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                    }
                }
            }
        }
#else
        const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
        [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const nv_bfloat162 *) gate_x;
            }
        }
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const nv_bfloat162 tmpx = x2[col2];
            [[maybe_unused]] nv_bfloat162 tmpx_gate;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
#endif
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            buf_iw[tid/warp_size] = sumf[j];
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid/warp_size] = sumf_gate[j];
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                default:
                    break;
            }
        }
    }

    dst[tid*stride_col_dst + row] = value;

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, glu_op, glu_limit, gate_x, x_bias, gate_bias, sumf_gate);
    }
}

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false>
void launch_mul_mat_vec_f_cuda(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T, typename type_acc>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template<typename T>
static void mul_mat_vec_f_cuda(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream) {

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_DEFAULT) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// A BF16 matrix by 5 to 8 columns on NVIDIA from Ampere on. mul_mat_vec_f takes a row a block and every thread loads y for
// each column: those loads, not the matrix, set its time from 5 columns on. Here the columns are those of a BF16 MMA
// (m16n8k16, sums in fp32): a block takes 16 rows, a warp MMVF_MMA_WARPS-th of the matrix's columns, and y is read 16
// times less. y is cut in two BF16, the nearest one and the rest (16 bits of mantissa), a product each: 3e-6 of relative
// difference with a product in double precision.
static constexpr int MMVF_MMA_WARPS = 8, MMVF_MMA_AHEAD = 1;

static __device__ __forceinline__ void mmvf_mma(float (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap();   // never launched there
#endif // __CUDA_ARCH__ >= 800
}
static __device__ __forceinline__ uint4 mmvf_load(const uint4 * p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// a and b as two BF16 in hi, what is left of them in lo
static __device__ __forceinline__ void mmvf_split(const float a, const float b, uint32_t & hi, uint32_t & lo) {
    const uint32_t ha = (__float_as_uint(a) + 0x8000u) & 0xffff0000u;
    const uint32_t hb = (__float_as_uint(b) + 0x8000u) & 0xffff0000u;
    const uint32_t la = __float_as_uint(a - __uint_as_float(ha)) + 0x8000u;
    const uint32_t lb = __float_as_uint(b - __uint_as_float(hb)) + 0x8000u;
    hi = ha >> 16 | hb;
    lo = la >> 16 | (lb & 0xffff0000u);
}
// the matrices of a launch (one, or those of ggml_cuda_mul_mat_vec_f_multi: same columns, same y, 16 rows a block in each)
struct mmvf_mma_mats {
    const char * x[GGML_CUDA_MMVQ_MULTI_MAX];
    float      * dst[GGML_CUDA_MMVQ_MULTI_MAX];
    uint32_t     row_end[GGML_CUDA_MMVQ_MULTI_MAX];   // cumulated rows
    uint32_t     dst_s1[GGML_CUDA_MMVQ_MULTI_MAX];    // floats between two columns of dst
    int          n;
    // a prompt router's companion, in a block of its own behind the others: a row of ncols FP32 by every column of y (ggml_cuda_router_few)
    const float * gate;
    float       * gate_dst;
    uint32_t      gate_block;
};
// lane: the rows g and g + 8 of the block and the column g of y (lane >> 2); 8 neighbouring columns of 32 (lane & 3)
// NG: groups of 8 columns of y, the matrix read once for all
template <int NG>   // no GGML_CUDA_RESTRICT: empty for sm_120a's pass only, which a template's stub does not take
static __global__ void __launch_bounds__(MMVF_MMA_WARPS*32) mul_mat_vec_bf16_mma(
        const mmvf_mma_mats mats, const float * y,
        const int ncols, const int ncols_dst, const int64_t stride_row, const int64_t stride_col_y) {
    __shared__ float4 part[MMVF_MMA_WARPS][32][NG];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (mats.gate && blockIdx.x == mats.gate_block) {
        for (int col = 0; col < ncols_dst; ++col) {
            float v = 0.0f;
            for (int k = threadIdx.x; k < ncols; k += MMVF_MMA_WARPS*32) {
                v += y[col*stride_col_y + k]*mats.gate[k];
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            if (lane == 0) {
                part[warp][0][0].x = v;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                for (int i = 1; i < MMVF_MMA_WARPS; ++i) {
                    v += part[i][0][0].x;
                }
                mats.gate_dst[col] = v;
            }
            __syncthreads();
        }
        return;
    }
    const uint32_t row0 = blockIdx.x*16;
    int m = 0;
    uint32_t start = 0;
#pragma unroll
    for (int i = 0; i + 1 < GGML_CUDA_MMVQ_MULTI_MAX; ++i) {
        if (i + 1 < mats.n && row0 >= mats.row_end[i]) {
            m = i + 1;
            start = mats.row_end[i];
        }
    }
    const char * x   = mats.x[m];
    float      * dst = mats.dst[m];
    const int64_t stride_col_dst = mats.dst_s1[m];
    const int64_t row = (int64_t) (row0 - start) + g;
    const uint4  * x0 = (const uint4 *) (x + row*stride_row) + t;             // stride_row in bytes
    const uint4  * x1 = (const uint4 *) (x + (row + 8)*stride_row) + t;
    const float4 * y0[NG];
#pragma unroll
    for (int j = 0; j < NG; ++j) {
        y0[j] = (const float4 *) (y + (j*8 + g < ncols_dst ? j*8 + g : 0)*stride_col_y) + 2*t;
    }
    const int nk = ncols/32, k1 = (warp + 1)*nk/MMVF_MMA_WARPS;
    int k = warp*nk/MMVF_MMA_WARPS;

    uint4 a[MMVF_MMA_AHEAD], b[MMVF_MMA_AHEAD];                               // the matrix is asked for ahead
#pragma unroll
    for (int i = 0; i < MMVF_MMA_AHEAD; ++i) {
        if (k + i < k1) {
            a[i] = mmvf_load(x0 + (k + i)*4);
            b[i] = mmvf_load(x1 + (k + i)*4);
        }
    }
    float c[NG][4] = {};
    for (; k < k1; ++k) {
        const uint4 u = a[0], v = b[0];
#pragma unroll
        for (int i = 0; i + 1 < MMVF_MMA_AHEAD; ++i) {
            a[i] = a[i + 1];
            b[i] = b[i + 1];
        }
        if (k + MMVF_MMA_AHEAD < k1) {
            a[MMVF_MMA_AHEAD - 1] = mmvf_load(x0 + (k + MMVF_MMA_AHEAD)*4);
            b[MMVF_MMA_AHEAD - 1] = mmvf_load(x1 + (k + MMVF_MMA_AHEAD)*4);
        }
#pragma unroll
        for (int j = 0; j < NG; ++j) {
            const float4 p = y0[j][k*8], q = y0[j][k*8 + 1];
            uint32_t hi[4], lo[4];
            mmvf_split(p.x, p.y, hi[0], lo[0]);
            mmvf_split(p.z, p.w, hi[1], lo[1]);
            mmvf_split(q.x, q.y, hi[2], lo[2]);
            mmvf_split(q.z, q.w, hi[3], lo[3]);
            mmvf_mma(c[j], u.x, v.x, u.y, v.y, hi[0], hi[1]);
            mmvf_mma(c[j], u.z, v.z, u.w, v.w, hi[2], hi[3]);
            mmvf_mma(c[j], u.x, v.x, u.y, v.y, lo[0], lo[1]);
            mmvf_mma(c[j], u.z, v.z, u.w, v.w, lo[2], lo[3]);
        }
    }
#pragma unroll
    for (int j = 0; j < NG; ++j) {
        part[warp][lane][j] = make_float4(c[j][0], c[j][1], c[j][2], c[j][3]);
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < NG; ++j) {
        float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int i = 0; i < MMVF_MMA_WARPS; ++i) {
            const float4 p = part[i][lane][j];
            s[0] += p.x; s[1] += p.y; s[2] += p.z; s[3] += p.w;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = j*8 + 2*t + (e & 1);
            if (col < ncols_dst) {
                dst[col*stride_col_dst + row + (e >> 1)*8] = s[e];
            }
        }
    }
}

static void mmvf_mma_launch(const int blocks, const mmvf_mma_mats & mats, const float * y, const int ncols, const int ncols_dst, const int64_t stride_row,
        const int64_t stride_col_y, cudaStream_t stream) {
    if (ncols_dst > 8) {
        mul_mat_vec_bf16_mma<2><<<blocks, MMVF_MMA_WARPS*32, 0, stream>>>(mats, y, ncols, ncols_dst, stride_row, stride_col_y);
    } else {
        mul_mat_vec_bf16_mma<1><<<blocks, MMVF_MMA_WARPS*32, 0, stream>>>(mats, y, ncols, ncols_dst, stride_row, stride_col_y);
    }
}

// a prompt's MoE router (n_rows of K values BF16) and the shared expert's gate (a row FP32) for 1 to 16 tokens: router-thin.cu takes a block's
// 64 rows over the whole K, 35 us whatever the tokens under 64 (RTX 3090)
bool ggml_cuda_router_few(const int cc, const float * x, const void * w, const int n_rows, float * y, const float * gate, float * gate_dst, const int T, const int K, cudaStream_t stream) {
    if (T < 1 || T > 16 || !GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE || n_rows % 16 != 0 || K % 32 != 0 ||
            K < 32*MMVF_MMA_WARPS || K % 4 != 0 || (uintptr_t) x % 16 != 0 || (uintptr_t) w % 16 != 0) {
        return false;
    }
    mmvf_mma_mats mats{};
    mats.n = 1; mats.x[0] = (const char *) w; mats.dst[0] = y; mats.row_end[0] = n_rows; mats.dst_s1[0] = n_rows;
    mats.gate = gate; mats.gate_dst = gate_dst; mats.gate_block = n_rows/16;
    mmvf_mma_launch(n_rows/16 + (gate ? 1 : 0), mats, x, K, T, (int64_t) K*2, (int64_t) K, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// GGML_CUDA_MMVF_MMA: the fewest columns that take the kernel above (default 5, 0: never); GGML_CUDA_MMVF_MMA_MULTI=0: not
// for the several matrices of one launch (RTX 3090, Qwen4, 6 rows: the QSA indexer's two projections, 512 + 128 rows of
// 2 048, 11.4 us a layer in mul_mat_vec_f)
static bool mul_mat_vec_bf16_mma_cuda(const ggml_tensor * const * src0, ggml_tensor * const * dst, const int n, const ggml_tensor * src1, const int cc, cudaStream_t stream) {
    static const int min_cols = getenv("GGML_CUDA_MMVF_MMA") ? atoi(getenv("GGML_CUDA_MMVF_MMA")) : 5;
    static const bool multi = getenv("GGML_CUDA_MMVF_MMA_MULTI") == nullptr || atoi(getenv("GGML_CUDA_MMVF_MMA_MULTI")) != 0;
    if (min_cols <= 0 || (n > 1 && !multi) || src1->ne[1] < min_cols || src1->ne[1] > ggml_cuda_step_rows(1) || !GGML_CUDA_CC_IS_NVIDIA(cc) ||
            ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || (uintptr_t) src1->data % 16 != 0 || src1->nb[1] % 16 != 0) {
        return false;
    }
    mmvf_mma_mats mats{};
    mats.n = n;
    uint32_t rows = 0;
    for (int m = 0; m < n; ++m) {
        const ggml_tensor * w = src0[m];
        if (w->type != GGML_TYPE_BF16 || w->ne[0] != src0[0]->ne[0] || w->nb[1] != src0[0]->nb[1] || w->ne[0] % 32 != 0 || w->ne[0] < 32*MMVF_MMA_WARPS ||
                w->ne[1] % 16 != 0 || w->ne[2] != 1 || w->ne[3] != 1 || (uintptr_t) w->data % 16 != 0 || w->nb[1] % 16 != 0 ||
                dst[m]->nb[1] % sizeof(float) != 0) {
            return false;
        }
        rows += (uint32_t) w->ne[1];
        mats.x[m]       = (const char *) w->data;
        mats.dst[m]     = (float *) dst[m]->data;
        mats.row_end[m] = rows;
        mats.dst_s1[m]  = (uint32_t) (dst[m]->nb[1]/sizeof(float));
    }
    mmvf_mma_launch(rows/16, mats, (const float *) src1->data, (int) src0[0]->ne[0], (int) src1->ne[1], (int64_t) src0[0]->nb[1],
        (int64_t) (src1->nb[1]/sizeof(float)), stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec(dst->op_params[0]) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ids && !fusion && mul_mat_vec_bf16_mma_cuda(&src0, &dst, 1, src1, cc, ctx.stream())) {
        return;
    }
#endif

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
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
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec(dst->op_params[0]) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmvf(enum ggml_type type, int cc, int warp_size, const int64_t * src0_ne, const size_t * src0_nb, int64_t ne11) {
    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type);
    if (src0_nb[0] != ts) {
        return false;
    }

    // Pointers not aligned to the size of half2/nv_bfloat162/float2 would result in a crash:
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src0_nb[i] % (2*ts) != 0) {
            return false;
        }
    }

    // NVIDIA: no cuBLAS for a batch of up to MMVF_MAX_BATCH_SIZE columns. A hosted MoE block (up to 6 tokens) leaves a
    // kernel waiting for the host to serve its mailbox, and a first cublasSgemm of a shape meanwhile loads a cuBLASLt
    // module (cuLibraryLoadData) that waits for the device while holding a driver lock, which the mailbox's server
    // thread then waits for in its cudaStreamQuery: the shared expert's gate of the 4-token graph that ends a fresh
    // server's first prompt hung on an RTX 4090 (25 - 26 Oct.). These products are tiny
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ne11 <= MMVF_MAX_BATCH_SIZE &&
            (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
        return true;
    }

    switch (type) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !ggml_cuda_should_use_mmf(type, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !ggml_cuda_should_use_mmf(type, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        default:
            return false;
    }
}

void ggml_cuda_mul_mat_vec_f_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0, ggml_tensor * const * dst,
        int n, const ggml_tensor * src1) {
    GGML_ASSERT(n >= 2 && n <= GGML_CUDA_MMVQ_MULTI_MAX);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float));
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec(dst[0]->op_params[0]) : GGML_PREC_F32;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (mul_mat_vec_bf16_mma_cuda(src0, dst, n, src1, cc, ctx.stream())) {
        return;
    }
#endif
    ggml_cuda_mm_fusion_args_device fusion{};
    fusion.multi_n = n;
    uint32_t rows = 0;
    for (int m = 0; m < n; m++) {
        rows += (uint32_t) src0[m]->ne[1];
        fusion.multi_row_end[m] = rows;
        fusion.multi_x[m]       = src0[m]->data;
        fusion.multi_dst[m]     = (float *) dst[m]->data;
    }
    const int64_t ncols = src0[0]->ne[0];
    const int64_t s01   = src0[0]->nb[1] / ggml_type_size(src0[0]->type);
    const int64_t s11   = src1->nb[1] / sizeof(float);
    const float * y = (const float *) src1->data;
    cudaStream_t stream = ctx.stream();
#define MMVF_MULTI(T) mul_mat_vec_f_cuda((const T *) src0[0]->data, y, nullptr, fusion, (float *) dst[0]->data, ncols, rows, \
        src1->ne[1], s01, s11, (int) dst[0]->ne[0], 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, prec, stream)
    switch (src0[0]->type) {
        case GGML_TYPE_F32:  MMVF_MULTI(float);         break;
        case GGML_TYPE_F16:  MMVF_MULTI(half);          break;
        case GGML_TYPE_BF16: MMVF_MULTI(nv_bfloat16);   break;
        default: GGML_ABORT("%s: unsupported type %s", __func__, ggml_type_name(src0[0]->type));
    }
#undef MMVF_MULTI
}

#if defined(GGML_USE_HIP)
// GGML_CUDA_GDN_HEAD: the gate products alpha and beta of a gated delta net (BF16, one activation, 2 to 8 columns) and
// their activations in one kernel: g = softplus(alpha + dt) * a, sigmoid(beta); a block of 256 threads a row
template <int ncols>
static __global__ void k_gdn_ab_gates(const nv_bfloat16 * __restrict__ wa, const nv_bfloat16 * __restrict__ wb,
        const float * __restrict__ x, const int64_t stride_x, const int n_in, const int H, const float * __restrict__ dt,
        const float * __restrict__ a, float * __restrict__ g, float * __restrict__ beta) {
    const bool is_b = (int) blockIdx.x >= H;
    const int  h    = is_b ? blockIdx.x - H : blockIdx.x;
    const int  tid  = threadIdx.x;
    const nv_bfloat16 * w = (is_b ? wb : wa) + (int64_t) h * n_in;
    __shared__ float part[ncols][8];
    float s[ncols] = {0.0f};
    // the loads and the order of the sums of mul_mat_vec_f (BF16, four values a load): the same bits
    const int2 * w4 = (const int2 *) w;
    for (int c4 = tid; c4 < n_in / 4; c4 += 256) {
        const int2 t = w4[c4];
#pragma unroll
        for (int j = 0; j < ncols; j++) {
            const float4 y = *(const float4 *) (x + j * stride_x + (int64_t) c4 * 4);
            ggml_cuda_mad(s[j], ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&t.x)[0]), y.x);
            ggml_cuda_mad(s[j], ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&t.x)[1]), y.y);
            ggml_cuda_mad(s[j], ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&t.y)[0]), y.z);
            ggml_cuda_mad(s[j], ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&t.y)[1]), y.w);
        }
    }
#pragma unroll
    for (int j = 0; j < ncols; j++) {
        s[j] = warp_reduce_sum(s[j]);
        if (tid % WARP_SIZE == 0) {
            part[j][tid / WARP_SIZE] = s[j];
        }
    }
    __syncthreads();
    if (tid >= WARP_SIZE) {
        return;
    }
#pragma unroll
    for (int j = 0; j < ncols; j++) {
        s[j] = warp_reduce_sum(tid < 8 ? part[j][tid] : 0.0f);
    }
    if (tid >= ncols) {   // a thread a token
        return;
    }
    const float v = s[tid];
    if (is_b) {
        beta[tid * H + h] = gdn_gates_sigmoid(v);
    } else {
        g[tid * H + h] = gdn_gates_softplus(v + dt[h]) * a[h];
    }
}

void ggml_cuda_gdn_ab_gates(ggml_backend_cuda_context & ctx, const ggml_tensor * alpha, const ggml_tensor * beta, const float * dt,
        const float * a, float * g_out, float * beta_out) {
    const ggml_tensor * x = alpha->src[1];
    const int H = (int) alpha->src[0]->ne[1];
    const ggml_cuda_kernel_launch_params lp(dim3(2 * H), dim3(256), 0, ctx.stream());
#define GABG(T) case T: ggml_cuda_kernel_launch(k_gdn_ab_gates<T>, lp, (const nv_bfloat16 *) alpha->src[0]->data, \
        (const nv_bfloat16 *) beta->src[0]->data, (const float *) x->data, (int64_t) (x->nb[1] / sizeof(float)), (int) x->ne[0], H, \
        dt, a, g_out, beta_out); break
    switch (x->ne[1]) {
        GABG(2); GABG(3); GABG(4); GABG(5); GABG(6); GABG(7); GABG(8);
        default: GGML_ABORT("%s: %d columns", __func__, (int) x->ne[1]);
    }
#undef GABG
}
#endif // defined(GGML_USE_HIP)
