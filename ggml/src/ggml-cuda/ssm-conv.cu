#include <chrono>
#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"
#include "ssm-conv-body.cuh"
#include "mk.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

// GGML_OP_SSM_CONV_DIL: out[c, t, s] = sum_k w[k, c] * x[t + k*dil, c, s]. A block: 128 channels, 32 tokens of a sequence;
// their window of the input ((d_conv - 1)*dil + 32 columns of 128 channels) staged in shared memory, then a thread per
// channel. The products are added in the order of k, each rounded (no fused multiply-add: ggml.h)
static __global__ void k_ssm_conv_dil_f32(const float * __restrict__ src0, const float * __restrict__ src1, float * __restrict__ dst,
        const int64_t src0_nb1, const int64_t src0_nb2, const int64_t src1_nb1, const int64_t dst_nb1, const int64_t dst_nb2,
        const int n_t, const int d_conv, const int dil) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr int C = 128, T = 32;
    const int tid = threadIdx.x;
    const int t0  = blockIdx.z*T;
    const int nt  = min(T, n_t - t0);
    const int nw  = (d_conv - 1)*dil + nt;   // the window's columns
    const float * x = (const float *) ((const char *) src0 + blockIdx.x*src0_nb2 + (int64_t) blockIdx.y*C*src0_nb1) + t0;
    const float * w = (const float *) ((const char *) src1 + ((int64_t) blockIdx.y*C + tid)*src1_nb1);
    float *       y = (float *) ((char *) dst + blockIdx.x*dst_nb2 + t0*dst_nb1) + (int64_t) blockIdx.y*C;
    const int64_t sx = src0_nb1 / sizeof(float), sy = dst_nb1 / sizeof(float);

    extern __shared__ float smem[];
    // the channels' columns are contiguous in the input: thread j reads elements j, j + 128, ... of the [C][nw] window
    for (int i = tid; i < C*nw; i += C) {
        const int c = i / nw, col = i - c*nw;
        smem[i] = x[c*sx + col];
    }
    __syncthreads();

    float wk[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        wk[k] = k < d_conv ? w[k] : 0.0f;
    }
    const float * s = smem + tid*nw;
    for (int i = 0; i < nt; i++) {
#if defined(__clang__)
        float sumf = s[i]*wk[0];
        for (int k = 1; k < d_conv; k++) {
            const float p = s[i + k*dil]*wk[k];
            sumf = sumf + p;
        }
#else
        float sumf = __fmul_rn(s[i], wk[0]);
        for (int k = 1; k < d_conv; k++) {
            sumf = __fadd_rn(sumf, __fmul_rn(s[i + k*dil], wk[k]));
        }
#endif
        y[i*sy + tid] = sumf;
    }
}

bool ggml_cuda_ssm_conv_dil_supported(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    const int64_t d_conv = src1->ne[0], dil = ggml_get_op_params_i32(dst, 0);
    return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[1] % 128 == 0 && d_conv >= 1 && d_conv <= 8 && (d_conv - 1)*dil <= 96 && dst->ne[1] <= INT32_MAX;
}

void ggml_cuda_op_ssm_conv_dil(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    const int64_t d_conv = src1->ne[0], nr = src0->ne[1], n_t = dst->ne[1], n_s = dst->ne[2];
    const int     dil    = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(ggml_cuda_ssm_conv_dil_supported(dst));
    GGML_ASSERT(dst->ne[0] == nr && src0->ne[0] == (d_conv - 1)*dil + n_t);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    if (n_t <= 0 || n_s <= 0) {
        return;
    }
    const dim3   blocks((unsigned) n_s, (unsigned) (nr / 128), (unsigned) ((n_t + 31) / 32));
    const size_t smem = 128*((d_conv - 1)*dil + 32)*sizeof(float);
    k_ssm_conv_dil_f32<<<blocks, 128, smem, ctx.stream()>>>((const float *) src0->data, (const float *) src1->data, (float *) dst->data,
        (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) src1->nb[1], (int64_t) dst->nb[1], (int64_t) dst->nb[2], (int) n_t, (int) d_conv, dil);
    CUDA_CHECK(cudaGetLastError());
}

// GGML_OP_PLE_MIX, first kernel: the scale of the norm of value*gate, a block a token, its streams one after the other:
// rms_norm_f32<block_size, 1, true>'s sum of a row of n_embd values (4 a thread, the same reduction), so the same bits:
// rms_norm takes blocks of 1024 threads for rows of 2049 to 4096 values, 512 for 1025 to 2048 (Qwen4-35B-A3B)
template <int block_size>
static __global__ void k_ple_mix_scale_f32(const float * __restrict__ value, const float * __restrict__ gate, float * __restrict__ scale,
        const int n_embd, const int hc, const float eps) {
    const int     tid = threadIdx.x;
    const int64_t t   = blockIdx.x;
    const int     n4  = n_embd / 4;
    __shared__ float s_sum[32];
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < n4) {
        v = ((const float4 *) (value + t*n_embd))[tid];
    }
    for (int h = 0; h < hc; h++) {
        const float g = gate[t*hc + h];
        float tmp = 0.0f;
        if (tid < n4) {
            const float4 xs = make_float4(v.x*g, v.y*g, v.z*g, v.w*g);
            tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        if (tid == 0) {
            scale[t*hc + h] = rsqrtf(tmp / n_embd + eps);
        }
        __syncthreads();   // s_sum is reused by the next stream
    }
}

// GGML_OP_PLE_MIX, second kernel. A block: 128 channels of a stream, 32 tokens; a thread a channel: its window of the
// convolution's input ((d_conv - 1)*dil + 32 columns: the state's before the batch, else (scale*(value*gate))*norm_w,
// what the norm's kernel writes) computed into shared memory, then the convolution (products added in the order of k,
// each rounded), its SiLU, and hidden + (value*gate + that) written over hidden's place or elsewhere
static __global__ void k_ple_mix_f32(const float * hidden, const float * __restrict__ value, const float * __restrict__ gate,
        const float * __restrict__ norm_w, const float * __restrict__ state, const float * __restrict__ conv_w,
        const float * __restrict__ scale, float * dst, const int n_embd, const int hc, const int n_t, const int d_conv, const int dil) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    constexpr int T = 32;
    const int tid  = threadIdx.x;
    const int c    = blockIdx.x*128 + tid;   // e + h*n_embd
    const int h    = c / n_embd, e = c - h*n_embd;
    const int t0   = blockIdx.y*T;
    const int nt   = min(T, n_t - t0);
    const int hist = (d_conv - 1)*dil;
    const int nw   = hist + nt;

    extern __shared__ float smem[];
    float * s = smem + tid*(hist + T);
    const float w_n = norm_w[c];
    for (int col = 0; col < nw; col++) {
        const int64_t tt = (int64_t) t0 - hist + col;
        float x;
        if (tt < 0) {
            x = state[(int64_t) c*hist + (hist + tt)];
        } else {
            const float gated = value[tt*n_embd + e]*gate[tt*hc + h];
            x = scale[tt*hc + h]*gated;
            x = x*w_n;
        }
        s[col] = x;
    }

    float wk[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        wk[k] = k < d_conv ? conv_w[(int64_t) c*d_conv + k] : 0.0f;
    }
    for (int i = 0; i < nt; i++) {
        float sumf = s[i]*wk[0];
        for (int k = 1; k < d_conv; k++) {
            const float p = s[i + k*dil]*wk[k];
            sumf = sumf + p;
        }
        const float   y     = ggml_cuda_op_silu_single(sumf);
        const int64_t t     = t0 + i;
        const float   gated = value[t*n_embd + e]*gate[t*hc + h];
        const float   tmp   = gated + y;
        const int64_t o     = (t*hc + h)*n_embd + e;
        dst[o] = hidden[o] + tmp;
    }
}

bool ggml_cuda_ple_mix_supported(const ggml_tensor * dst) {
    const int64_t n_embd = dst->ne[0], hc = dst->ne[1];
    const ggml_tensor * conv_w = dst->src[5];
    const int64_t d_conv = conv_w->ne[0], dil = ggml_get_op_params_i32(dst, 0);
    for (int i = 0; i < 6; i++) {
        if (dst->src[i] == nullptr || dst->src[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst->src[i])) {
            return false;
        }
    }
    return dst->type == GGML_TYPE_F32 && n_embd % 128 == 0 && n_embd > 1024 && n_embd <= 4096 && hc >= 1 && hc <= 8 &&
        d_conv >= 1 && d_conv <= 8 && (d_conv - 1)*dil <= 96 && dst->ne[2] <= INT32_MAX && dst->ne[3] == 1;
}

void ggml_cuda_op_ple_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hidden = dst->src[0], * value = dst->src[1], * gate = dst->src[2], * norm_w = dst->src[3],
                      * state  = dst->src[4], * conv_w = dst->src[5];
    const int64_t n_embd = dst->ne[0], hc = dst->ne[1], n_t = dst->ne[2], d_conv = conv_w->ne[0];
    const int     dil    = ggml_get_op_params_i32(dst, 0);
    const float   eps    = ggml_get_op_params_f32(dst, 1);
    GGML_ASSERT(ggml_cuda_ple_mix_supported(dst));
    GGML_ASSERT(state->ne[0] == (d_conv - 1)*dil && state->ne[1] == n_embd*hc);
    GGML_ASSERT(((uintptr_t) value->data & 15) == 0);
    if (n_t <= 0) {
        return;
    }
    ggml_cuda_pool_alloc<float> scale(ctx.pool(), (size_t) n_t*hc);
    if (n_embd <= 2048) {
        k_ple_mix_scale_f32<512><<<dim3((unsigned) n_t), 512, 0, ctx.stream()>>>((const float *) value->data, (const float *) gate->data,
            scale.get(), (int) n_embd, (int) hc, eps);
    } else {
        k_ple_mix_scale_f32<1024><<<dim3((unsigned) n_t), 1024, 0, ctx.stream()>>>((const float *) value->data, (const float *) gate->data,
            scale.get(), (int) n_embd, (int) hc, eps);
    }
    const dim3   blocks((unsigned) (n_embd*hc / 128), (unsigned) ((n_t + 31) / 32));
    const size_t smem = 128*((d_conv - 1)*dil + 32)*sizeof(float);
    k_ple_mix_f32<<<blocks, 128, smem, ctx.stream()>>>((const float *) hidden->data, (const float *) value->data, (const float *) gate->data,
        (const float *) norm_w->data, (const float *) state->data, (const float *) conv_w->data, scale.get(), (float *) dst->data,
        (int) n_embd, (int) hc, (int) n_t, (int) d_conv, dil);
    CUDA_CHECK(cudaGetLastError());
}

// ssm_conv with the conv state in a recurrent cache (qwen-style linear attention): the state's d_conv - 1
// columns are read from the cache row ids[seq] (or from a gathered copy, state_row = its row), the new
// tokens from x (strided), the convolution (+ silu) written to dst, and the new tail of the window
// written to every rollback slot of the cache (slot k: the tail ending k tokens earlier, from column
// tail_col[k] of the window). A thread owns a channel: it reads the state before writing the slots,
// so a slot may be the row it read (one sequence when reading the cache itself).
template <int d_conv, int max_t>
static __global__ void ssm_conv_cached_f32(const ssm_conv_cached_args a) {
    ssm_conv_cached_body<d_conv, max_t>(a, blockIdx.x, blockIdx.y, threadIdx.x);
}

// a prompt's batch: ssm_conv_cached_body over chunks of max_t tokens (the grid's z), a thread per channel; the window
// before a chunk read from x (the state for the first), the slots written by the first chunk's threads after their
// read of the state (from the state and x: x is not the output here). One sequence.
// lds_kb > 0 (GGML_CUDA_SSM_CONV_LDS_KB, a trial): that much shared memory a block, which it does not need, so that fewer
// blocks run at once
template <int d_conv, int max_t, int lds_kb = 0>
static __global__ void ssm_conv_cached_long_f32(const ssm_conv_cached_args a) {
    if (lds_kb > 0) {
        __shared__ float occ_pad[lds_kb > 0 ? lds_kb * 256 : 1];
        occ_pad[threadIdx.x] = (float) threadIdx.x;
        __syncthreads();
        if (occ_pad[(threadIdx.x + 1) & 127] < -1.0f) {
            return;
        }
    }
    const float * state = a.state; const int32_t * ids = a.ids;
    const char * x = a.x; const int64_t x_nb0 = a.x_nb0, x_nb1 = a.x_nb1;
    const float * w = a.w; float * dst = a.dst;
    const int64_t n_ch = a.n_ch, n_t = a.n_t;
    const int tid = threadIdx.x;
    const int64_t c  = (int64_t) blockIdx.x * 128 + tid;
    const int64_t t0 = (int64_t) blockIdx.z * max_t;
    const bool qk = (a.qk_out != nullptr || a.qk_inplace) && ((int64_t) blockIdx.x * 128 < a.n_qk || a.all_skip);
    if (c >= n_ch) {
        return;
    }
    __shared__ float qk_sum[32];
    const float * st = state + (ids != nullptr ? (int64_t) ids[0] : 0) * a.state_row + c * (d_conv - 1);
    // the window: input t0 - (d_conv - 1) + k at k, from the state before the batch
    const auto input = [&](int64_t g) {   // g: column of concat(state, x), 0 <= g < d_conv - 1 + n_t
        return g < d_conv - 1 ? st[g] : *(const float *) (x + (g - (d_conv - 1)) * x_nb0 + c * x_nb1);
    };
    if (qk && a.qk_side != nullptr && blockIdx.z == 0) {   // the state before the batch for the prep (GGML_CUDA_GDN_QK_FUSE)
        for (int j = 0; j < d_conv - 1; j++) {
            a.qk_side[c * (d_conv - 1) + j] = st[j];
        }
    }
    if (qk && a.qk_skip) {   // the prep of the delta rule computes these channels (GGML_CUDA_GDN_QK_FUSE)
        if (blockIdx.z == 0) {
            for (int k = 0; k < a.slots.n; k++) {
                float tail[d_conv - 1];
                for (int j = 0; j < d_conv - 1; j++) {
                    tail[j] = input(a.slots.tail_col[k] + j);
                }
                float * row = (float *) a.slots.dst[k] + c * (d_conv - 1);
                for (int j = 0; j < d_conv - 1; j++) {
                    row[j] = tail[j];
                }
            }
        }
        return;
    }
    const int64_t n = min((int64_t) max_t, n_t - t0);
    float win[d_conv - 1 + max_t];
#pragma unroll
    for (int k = 0; k < d_conv - 1 + max_t; k++) {
        win[k] = k < d_conv - 1 + n ? input(t0 + k) : 0.0f;
    }
    float wc[d_conv];
#pragma unroll
    for (int k = 0; k < d_conv; k++) {
        wc[k] = w[c * (a.w_nb1 / sizeof(float)) + k];
    }
    // FP16 output: a thread writes where another channel of its head had its input: every window read first
    if (a.out_f16) {
        __syncthreads();
    }
    const auto put = [&](float * rowp, float v, int64_t tok) {
        if (a.out_f16) {
            reinterpret_cast<half *>(rowp + (c & ~(int64_t) 127))[ggml_cuda_f16_half(tok) + (c & 127)] = __float2half(v);
        } else {
            rowp[c] = v;
        }
    };
    for (int64_t t = 0; t < n; t++) {
        float sumf = 0.0f;
#pragma unroll
        for (int k = 0; k < d_conv; k++) {
            sumf += win[t + k] * wc[k];
        }
        sumf += 0.0f;   // the bias term of ssm_conv_f32, absent here: same rounding
        const float y = a.apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        if (!(qk && a.qk_dst_unused)) {
            const int64_t row = a.row_tail ? ggml_cuda_ssm_conv_out_row(t0 + t, n_t, max_t) : t0 + t;
            put(row < n_t ? dst + row * n_ch : a.row_tail + (row - n_t) * n_ch, y, t0 + t);
        }
        if (qk) {
            float sq = block_reduce<block_reduce_method::SUM, 128>(y * y, qk_sum);
            const float scale = rsqrtf(sq / 128 + a.qk_eps);
            if (a.qk_inplace) {
                const int64_t row = ggml_cuda_ssm_conv_out_row(t0 + t, n_t, max_t);
                put(row < n_t ? dst + row * n_ch : a.row_tail + (row - n_t) * n_ch, a.qk_scale * (scale * y), t0 + t);
            } else {
                a.qk_out[(t0 + t) * a.n_qk + c] = a.qk_scale * (scale * y);
            }
            __syncthreads();   // qk_sum is reused by the next token
        }
    }
    if (blockIdx.z == 0) {
        for (int k = 0; k < a.slots.n; k++) {
            float tail[d_conv - 1];
            for (int j = 0; j < d_conv - 1; j++) {
                tail[j] = input(a.slots.tail_col[k] + j);
            }
            float * row = (float *) a.slots.dst[k] + c * (d_conv - 1);
            for (int j = 0; j < d_conv - 1; j++) {
                row[j] = tail[j];
            }
        }
    }
}

// the norm of q and k the long kernel left in the rows after the batch's (qk_inplace), moved to their tokens' rows
// once the convolution has read every input: q and k are then read as rows of dst
static __global__ void k_conv_qk_untail(float * dst, const float * row_tail, const int64_t n_ch, const int64_t n_t, const int ck,
        const int n_qk) {
    const int64_t r      = blockIdx.x;                    // a row of the tail
    const int64_t chunks = (n_t + ck - 1) / ck;
    int64_t t;
    if (r < 3 * chunks) {
        t = (r / 3) * ck + (ck - 3) + r % 3;
        if (t >= n_t - 16) {
            return;                                        // those tokens' rows are the last 16
        }
    } else {
        t = n_t - 16 + (r - 3 * chunks);
        if (t < 0 || t >= n_t) {
            return;
        }
    }
    for (int c = threadIdx.x; c < n_qk; c += blockDim.x) {
        dst[t * n_ch + c] = row_tail[r * n_ch + c];
    }
}

int ggml_cuda_ssm_conv_long_t() {
    static const int ck = [] {
        const int v = getenv("GGML_CUDA_SSM_CONV_LONG_T") ? atoi(getenv("GGML_CUDA_SSM_CONV_LONG_T")) : 16;
        return v == 24 || v == 32 || v == 64 ? v : 16;
    }();
    return ck;
}

void ggml_cuda_op_ssm_conv_cached(ggml_backend_cuda_context & ctx, const float * state, const int32_t * ids, int64_t state_row,
        const ggml_tensor * x, const ggml_tensor * w, float * dst, int64_t n_ch, int64_t n_t, int64_t n_s, bool apply_silu,
        const ggml_cuda_ssm_conv_slots & slots, float * qk_out, int64_t n_qk, float qk_eps, float qk_scale,
        bool qk_dst_unused, float * row_tail, bool qk_inplace, bool out_f16, float * qk_side, bool qk_skip, bool all_skip) {
    GGML_ASSERT(w->ne[0] == 4 && (n_t <= GGML_CUDA_SSM_CONV_CACHED_MAX_T || n_s == 1));
    GGML_ASSERT(!out_f16 || (qk_inplace && n_ch % 128 == 0));
    const int threads = 128;
    GGML_ASSERT(qk_out == nullptr || (n_qk % threads == 0 && n_qk <= n_ch));
    const dim3 grid((n_ch + threads - 1) / threads, n_s, 1);
    ssm_conv_cached_args a;
    a.state = state; a.ids = ids; a.state_row = state_row;
    a.x = (const char *) x->data; a.x_nb0 = x->nb[0]; a.x_nb1 = x->nb[1]; a.x_nb2 = x->nb[2];
    a.w = (const float *) w->data; a.w_nb1 = w->nb[1]; a.dst = dst; a.n_ch = n_ch; a.n_t = n_t; a.apply_silu = apply_silu;
    a.slots = slots; a.qk_out = qk_out; a.n_qk = n_qk; a.qk_eps = qk_eps; a.qk_scale = qk_scale; a.n_s = (int) n_s;
    a.qk_dst_unused = (qk_out != nullptr || qk_inplace) && qk_dst_unused;
    a.row_tail = row_tail;
    a.qk_inplace = qk_inplace;
    a.out_f16    = out_f16;
    a.qk_skip    = qk_side != nullptr && qk_skip;
    a.qk_side    = qk_side;
    a.all_skip   = a.qk_skip && all_skip;
    GGML_ASSERT(qk_side == nullptr || (n_t > GGML_CUDA_SSM_CONV_CACHED_MAX_T && n_s == 1 && qk_out != nullptr && !qk_inplace &&
                                       row_tail == nullptr && !out_f16 && n_qk % threads == 0));
    GGML_ASSERT(!qk_inplace || (row_tail != nullptr && qk_out == nullptr && qk_dst_unused && n_qk % threads == 0 && n_qk <= n_ch));
    GGML_ASSERT(row_tail == nullptr || n_t > GGML_CUDA_SSM_CONV_CACHED_MAX_T);
    if (n_t > GGML_CUDA_SSM_CONV_CACHED_MAX_T) {
        ggml_cuda_mk_direct(ctx.mk, ctx.stream());
        const int ck = ggml_cuda_ssm_conv_long_t();
        const dim3 grid_long((n_ch + threads - 1) / threads, 1, (n_t + ck - 1) / ck);
        {   // GGML_CUDA_SSM_CONV_REGS=1: the kernel's registers at this chunk size, once
            static bool said = false;
            if (!said && getenv("GGML_CUDA_SSM_CONV_REGS")) {
                said = true;
#ifdef GGML_USE_HIP
                hipFuncAttributes fa{};
                const void * f = ck == 24 ? (const void *) ssm_conv_cached_long_f32<4, 24> : ck == 64 ? (const void *) ssm_conv_cached_long_f32<4, 64> : ck == 32 ? (const void *) ssm_conv_cached_long_f32<4, 32>
                                                                                                    : (const void *) ssm_conv_cached_long_f32<4, 16>;
                (void) hipFuncGetAttributes(&fa, f);
                GGML_LOG_INFO("ssm_conv_cached_long_f32, chunks of %d tokens: %d registers, %d B of shared memory, %d B of private (stack) memory\n",
                    ck, fa.numRegs, (int) fa.sharedSizeBytes, (int) fa.localSizeBytes);
#endif
            }
        }
        static const int  lds_kb = getenv("GGML_CUDA_SSM_CONV_LDS_KB") ? atoi(getenv("GGML_CUDA_SSM_CONV_LDS_KB")) : 0;
        // GGML_CUDA_SSM_CONV_TIME=1 (diagnostic, synchronizes; with GGML_CUDA_DISABLE_GRAPHS=1): the kernel's time
        static const bool timed  = getenv("GGML_CUDA_SSM_CONV_TIME") != nullptr;
        std::chrono::steady_clock::time_point t_start;
        if (timed) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            t_start = std::chrono::steady_clock::now();
        }
        switch (ck) {
            case 64: ssm_conv_cached_long_f32<4, 64><<<grid_long, threads, 0, ctx.stream()>>>(a); break;
            case 32: ssm_conv_cached_long_f32<4, 32><<<grid_long, threads, 0, ctx.stream()>>>(a); break;
            case 24: ssm_conv_cached_long_f32<4, 24><<<grid_long, threads, 0, ctx.stream()>>>(a); break;
            default:
                if (lds_kb == 16) {
                    ssm_conv_cached_long_f32<4, 16, 16><<<grid_long, threads, 0, ctx.stream()>>>(a);
                } else if (lds_kb == 12) {
                    ssm_conv_cached_long_f32<4, 16, 12><<<grid_long, threads, 0, ctx.stream()>>>(a);
                } else {
                    ssm_conv_cached_long_f32<4, 16><<<grid_long, threads, 0, ctx.stream()>>>(a);
                }
                break;
        }
        if (qk_inplace && !out_f16) {   // FP16: the chunked kernels read q and k through the row tail, as v
            k_conv_qk_untail<<<(unsigned) ggml_cuda_ssm_conv_tail_rows(n_t, ck), 256, 0, ctx.stream()>>>(dst, row_tail, n_ch, n_t, ck, (int) n_qk);
        }
        if (timed) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            static double sum = 0.0; static int n = 0;
            sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count() * 32768.0 / (double) n_t;
            if (++n % 36 == 0) {
                GGML_LOG_INFO("SSM_CONV_TIME lds %d KiB, %lld tokens: %.3f ms a launch of 32768 tokens (mean of 36)\n", lds_kb, (long long) n_t, sum / 36);
                sum = 0.0;
            }
        }
        return;
    }
    if (ctx.mk && ggml_cuda_mk_add_ssm_conv(ctx.mk, a)) {   // the multi-task kernel takes it (mk.cuh)
        return;
    }
    ggml_cuda_mk_direct(ctx.mk, ctx.stream());
    ssm_conv_cached_f32<4, GGML_CUDA_SSM_CONV_CACHED_MAX_T><<<grid, threads, 0, ctx.stream()>>>(a);
}


// The per-layer embedding of a few tokens in two kernels (the shape of QEngine's k_ple_gate and k_ple_conv, bpx03, MIT,
// licenses/LICENSE-qengine), in place of 25 launches of the separate nodes.
// First: a block a (stream, token): the norms of the key and the query, their product, its gate, and the norm of the gated value
static __device__ __forceinline__ float ple_block_sum(float v, float * sh) {   // 256 threads
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o, 32);
    }
    if ((threadIdx.x & 31) == 0) {
        sh[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    v = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v += sh[i];
    }
    __syncthreads();
    return v;
}
static __global__ void __launch_bounds__(256) k_ple_dec_gate(const ggml_cuda_ple_args a) {
    __shared__ float sh[8];
    const int i = blockIdx.x, t = blockIdx.y, E = a.E;
    const size_t o = ((size_t) t*a.hc + i)*E;
    const float * k = a.key + o, * r = a.hidden + o, * wk = a.w_key + (size_t) i*E, * wq = a.w_query + (size_t) i*E, * v = a.value + (size_t) t*E;
    float sk = 0.0f, sq = 0.0f, dot = 0.0f, sv = 0.0f;
    for (int d = threadIdx.x; d < E; d += 256) {
        const float x = k[d], y = r[d], z = v[d];
        sk += x*x; sq += y*y; sv += z*z;
        dot += (x*wk[d])*(y*wq[d]);
    }
    sk = ple_block_sum(sk, sh); sq = ple_block_sum(sq, sh); sv = ple_block_sum(sv, sh); dot = ple_block_sum(dot, sh);
    if (threadIdx.x == 0) {
        const float s = dot*rsqrtf(sk/E + a.eps)*rsqrtf(sq/E + a.eps)*a.score_scale;
        const float m = sqrtf(fmaxf(fabsf(s), a.clamp_min));
        const float g = 1.0f/(1.0f + expf(-(s > 0.0f ? m : s < 0.0f ? -m : 0.0f)));
        a.sc[2*((size_t) t*a.hc + i)]     = g;
        a.sc[2*((size_t) t*a.hc + i) + 1] = g*rsqrtf(g*g*sv/E + a.eps);
    }
}
// Second: a thread a channel: its window (the state, then the normed gated values), the dilated convolution, the output, and the
// window's tail in every rollback slot. Every read of hidden precedes the write of its place
static constexpr int PLE_DEC_HIST = 9;
template <int TM>   // tokens at most
static __global__ void __launch_bounds__(256) k_ple_dec_conv(const ggml_cuda_ple_args a) {
    const int c = blockIdx.x*256 + threadIdx.x, E = a.E, T = a.T, h = c / E, e = c - h*E;
    if (c >= a.hc*E) {
        return;
    }
    float x[PLE_DEC_HIST + TM], v[TM], w[4];
#pragma unroll
    for (int j = 0; j < PLE_DEC_HIST; ++j) {
        x[j] = a.state[(size_t) c*PLE_DEC_HIST + j];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const size_t o = (size_t) c*4 + k;
        w[k] = a.conv_type == GGML_TYPE_BF16 ? __uint_as_float((uint32_t) ((const uint16_t *) a.conv_w)[o] << 16) :
               a.conv_type == GGML_TYPE_F16  ? __half2float(((const __half *) a.conv_w)[o]) : ((const float *) a.conv_w)[o];
    }
    const float wn = a.w_conv[c];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        v[t] = t < T ? a.value[(size_t) t*E + e] : 0.0f;
        x[PLE_DEC_HIST + t] = t < T ? v[t]*a.sc[2*((size_t) t*a.hc + h) + 1]*wn : 0.0f;
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < T) {
            const float y = w[0]*x[t] + w[1]*x[t + 3] + w[2]*x[t + 6] + w[3]*x[t + 9];
            const size_t o = ((size_t) t*a.hc + h)*E + e;
            a.out[o] = a.hidden[o] + (v[t]*a.sc[2*((size_t) t*a.hc + h)] + y/(1.0f + expf(-y)));
        }
    }
    for (int s = 0; s < a.n_slots; ++s) {
        const int c0 = a.slot_col[s];   // 0 .. T
        float * d = a.slot[s] + (size_t) c*PLE_DEC_HIST;
#pragma unroll
        for (int j = 0; j < PLE_DEC_HIST; ++j) {
            d[j] = x[c0 + j];
        }
    }
}

void ggml_cuda_ple_gate(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_args & a) {
    k_ple_dec_gate<<<dim3(a.hc, a.T), 256, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
void ggml_cuda_ple_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_args & a) {
    GGML_ASSERT(a.kern == 4 && a.dil == 3 && a.T <= 16);
    if (a.T <= 8) {
        k_ple_dec_conv<8><<<(a.hc*a.E + 255)/256, 256, 0, ctx.stream()>>>(a);
    } else {
        k_ple_dec_conv<16><<<(a.hc*a.E + 255)/256, 256, 0, ctx.stream()>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}
