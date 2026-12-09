#include "moe-weighted-reduction.cuh"

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used,
                                                  const float * __restrict__ sh,
                                                  const float * __restrict__ sh_logit) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    // weights null: one expert's row as it is (ggml_mul_mat_id_sum's output, its weighting done)
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * (weights ? weights[first_row] : 1.0f);

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    if (sh != nullptr) {
        // the shared expert, gated by sigmoid of its gate's logit
        sum += sh[token * n_embd + col] / (1.0f + expf(-sh_logit[token]));
    }
    dst[token * n_embd + col] = sum;
}

// the same sums, 4 columns per thread with 16-byte loads and stores (a prefill ubatch of 1 928 tokens: 142 MB per layer
// through 4-byte loads, 58 ms of the 40 launches). Same operations in the same order per column: the same bits.
static __global__ void moe_weighted_reduction_f32x4(const float * __restrict__ experts,
                                                    const float * __restrict__ expert_scale,
                                                    const float * __restrict__ weights,
                                                    float * __restrict__ dst,
                                                    const int64_t n_embd,
                                                    const int     n_expert_used,
                                                    const float * __restrict__ sh,
                                                    const float * __restrict__ sh_logit) {
    const int64_t token = blockIdx.x;
    const int64_t col   = 4 * ((int64_t) blockIdx.y * blockDim.x + threadIdx.x);
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    const float    first_w     = weights ? weights[first_row] : 1.0f;
    const float4   e0          = *(const float4 *) (experts + first_row * n_embd + col);
    float sum[4] = { (e0.x * first_scale) * first_w, (e0.y * first_scale) * first_w,
                     (e0.z * first_scale) * first_w, (e0.w * first_scale) * first_w };

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float    w     = weights[row];
        const float4   e     = *(const float4 *) (experts + row * n_embd + col);
        sum[0] += (e.x * scale) * w;
        sum[1] += (e.y * scale) * w;
        sum[2] += (e.z * scale) * w;
        sum[3] += (e.w * scale) * w;
    }
    if (sh != nullptr) {
        // the shared expert, gated by sigmoid of its gate's logit
        const float  g = 1.0f + expf(-sh_logit[token]);
        const float4 s = *(const float4 *) (sh + token * n_embd + col);
        sum[0] += s.x / g;
        sum[1] += s.y / g;
        sum[2] += s.z / g;
        sum[3] += s.w / g;
    }
    *(float4 *) (dst + token * n_embd + col) = make_float4(sum[0], sum[1], sum[2], sum[3]);
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          const float * sh,
                                          const float * sh_logit,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    // GGML_CUDA_MOE_WRED_X4=0: a column per thread
    static const bool x4_on = !getenv("GGML_CUDA_MOE_WRED_X4") || atoi(getenv("GGML_CUDA_MOE_WRED_X4")) != 0;
    if (x4_on && n_embd % 4 == 0 && ((uintptr_t) experts | (uintptr_t) dst | (uintptr_t) sh) % 16 == 0) {
        const dim3 blocks4(n_tokens, (n_embd / 4 + threads - 1) / threads, 1);
        moe_weighted_reduction_f32x4
            <<<blocks4, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, sh, sh_logit);
        return;
    }
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, sh, sh_logit);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         const ggml_tensor *         sh,
                                         const ggml_tensor *         sh_logit) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights == nullptr || weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(weights == nullptr || ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  weights ? (const float *) weights->data : nullptr,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used,
                                  sh ? (const float *) sh->data : nullptr, sh_logit ? (const float *) sh_logit->data : nullptr, stream);
    CUDA_CHECK(cudaGetLastError());
}
