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
template <int d_conv, int max_t>
static __global__ void ssm_conv_cached_long_f32(const ssm_conv_cached_args a) {
    const float * state = a.state; const int32_t * ids = a.ids;
    const char * x = a.x; const int64_t x_nb0 = a.x_nb0, x_nb1 = a.x_nb1;
    const float * w = a.w; float * dst = a.dst;
    const int64_t n_ch = a.n_ch, n_t = a.n_t;
    const int tid = threadIdx.x;
    const int64_t c  = (int64_t) blockIdx.x * 128 + tid;
    const int64_t t0 = (int64_t) blockIdx.z * max_t;
    const bool qk = a.qk_out != nullptr && (int64_t) blockIdx.x * 128 < a.n_qk;
    if (c >= n_ch) {
        return;
    }
    __shared__ float qk_sum[32];
    const float * st = state + (ids != nullptr ? (int64_t) ids[0] : 0) * a.state_row + c * (d_conv - 1);
    // the window: input t0 - (d_conv - 1) + k at k, from the state before the batch
    const auto input = [&](int64_t g) {   // g: column of concat(state, x), 0 <= g < d_conv - 1 + n_t
        return g < d_conv - 1 ? st[g] : *(const float *) (x + (g - (d_conv - 1)) * x_nb0 + c * x_nb1);
    };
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
    for (int64_t t = 0; t < n; t++) {
        float sumf = 0.0f;
#pragma unroll
        for (int k = 0; k < d_conv; k++) {
            sumf += win[t + k] * wc[k];
        }
        sumf += 0.0f;   // the bias term of ssm_conv_f32, absent here: same rounding
        const float y = a.apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        if (!(qk && a.qk_dst_unused)) {
            dst[(t0 + t) * n_ch + c] = y;
        }
        if (qk) {
            float sq = block_reduce<block_reduce_method::SUM, 128>(y * y, qk_sum);
            const float scale = rsqrtf(sq / 128 + a.qk_eps);
            a.qk_out[(t0 + t) * a.n_qk + c] = a.qk_scale * (scale * y);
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

void ggml_cuda_op_ssm_conv_cached(ggml_backend_cuda_context & ctx, const float * state, const int32_t * ids, int64_t state_row,
        const ggml_tensor * x, const ggml_tensor * w, float * dst, int64_t n_ch, int64_t n_t, int64_t n_s, bool apply_silu,
        const ggml_cuda_ssm_conv_slots & slots, float * qk_out, int64_t n_qk, float qk_eps, float qk_scale,
        bool qk_dst_unused) {
    GGML_ASSERT(w->ne[0] == 4 && (n_t <= GGML_CUDA_SSM_CONV_CACHED_MAX_T || n_s == 1));
    const int threads = 128;
    GGML_ASSERT(qk_out == nullptr || (n_qk % threads == 0 && n_qk <= n_ch));
    const dim3 grid((n_ch + threads - 1) / threads, n_s, 1);
    ssm_conv_cached_args a;
    a.state = state; a.ids = ids; a.state_row = state_row;
    a.x = (const char *) x->data; a.x_nb0 = x->nb[0]; a.x_nb1 = x->nb[1]; a.x_nb2 = x->nb[2];
    a.w = (const float *) w->data; a.w_nb1 = w->nb[1]; a.dst = dst; a.n_ch = n_ch; a.n_t = n_t; a.apply_silu = apply_silu;
    a.slots = slots; a.qk_out = qk_out; a.n_qk = n_qk; a.qk_eps = qk_eps; a.qk_scale = qk_scale; a.n_s = (int) n_s;
    a.qk_dst_unused = qk_out != nullptr && qk_dst_unused;
    if (n_t > GGML_CUDA_SSM_CONV_CACHED_MAX_T) {
        const dim3 grid_long((n_ch + threads - 1) / threads, 1,
                             (n_t + GGML_CUDA_SSM_CONV_CACHED_MAX_T - 1) / GGML_CUDA_SSM_CONV_CACHED_MAX_T);
        ggml_cuda_mk_direct(ctx.mk, ctx.stream());
        ssm_conv_cached_long_f32<4, GGML_CUDA_SSM_CONV_CACHED_MAX_T><<<grid_long, threads, 0, ctx.stream()>>>(a);
        return;
    }
    if (ctx.mk && ggml_cuda_mk_add_ssm_conv(ctx.mk, a)) {   // the multi-task kernel takes it (mk.cuh)
        return;
    }
    ggml_cuda_mk_direct(ctx.mk, ctx.stream());
    ssm_conv_cached_f32<4, GGML_CUDA_SSM_CONV_CACHED_MAX_T><<<grid, threads, 0, ctx.stream()>>>(a);
}
