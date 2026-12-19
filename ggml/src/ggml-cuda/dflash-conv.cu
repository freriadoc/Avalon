#include "dflash-conv.cuh"

// A thread per (channel, token). The operations and their order are those of build_dflash2_conv's nodes (repeat + add,
// then per tap a product, the taps added in order), each rounded on its own (dfc_mul / dfc_add: no contraction):
// the same bits. Before: ~9 launches per call (cont, repeat, add, per tap cont + mul, pad, add), 20 calls per drafted
// block of the Qwen4 DFlash2 drafter
// a product and a sum each rounded, never contracted into an fma: HIP's __fmul_rn / __fadd_rn are plain operations that
// carry the header's contract flag (v_fmac in the ISA even under a pragma here); this file's own, under the pragma, do not
#if defined(GGML_USE_HIP)
#pragma clang fp contract(off)
static __device__ __forceinline__ float dfc_mul(const float a, const float b) { return a * b; }
static __device__ __forceinline__ float dfc_add(const float a, const float b) { return a + b; }
#else
static __device__ __forceinline__ float dfc_mul(const float a, const float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ float dfc_add(const float a, const float b) { return __fadd_rn(a, b); }
#endif // defined(GGML_USE_HIP)

static __global__ void k_dflash_conv(const float * __restrict__ hidden, const float * __restrict__ dynamic,
        const float * __restrict__ base, float * __restrict__ dst, const int n_embd, const int dyn_ne0,
        const int n_groups, const int gsize, const int kernel, const int bs, const int n_taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= n_embd) {
        return;
    }
    const int pos = t % bs;
    const float * dt = dynamic + (size_t) t * dyn_ne0 + c / gsize;
    float r = 0.0f;
    for (int k = 0; k < n_taps; k++) {
        const float w = dfc_add(dt[k * n_groups], base[k * n_embd + c]);
        const float v = pos >= k ? hidden[(size_t) (t - k) * n_embd + c] : 0.0f;
        const float term = dfc_mul(w, v);
        r = k == 0 ? term : dfc_add(r, term);
    }
    dst[(size_t) t * n_embd + c] = r;
}

void ggml_cuda_op_dflash_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hidden  = dst->src[0];
    const ggml_tensor * dynamic = dst->src[1];
    const ggml_tensor * base    = dst->src[2];

    const int n_embd   = (int) dst->ne[0];
    const int n_tokens = (int) dst->ne[1];
    const int kernel   = (int) base->ne[1];
    const int n_groups = (int) (dynamic->ne[0] / (2 * kernel));
    const int side     = ggml_get_op_params_i32(dst, 0);
    const int bs       = ggml_get_op_params_i32(dst, 1);

    const float * dyn = (const float *) dynamic->data + (size_t) side * n_groups * kernel;
    const float * bd  = (const float *) base->data + (size_t) side * n_embd * kernel;

    const dim3 grid((n_embd + 255) / 256, n_tokens);
    k_dflash_conv<<<grid, 256, 0, ctx.stream()>>>((const float *) hidden->data, dyn, bd, (float *) dst->data,
            n_embd, (int) dynamic->ne[0], n_groups, n_embd / n_groups, kernel, bs, std::min(kernel, bs));
    CUDA_CHECK(cudaGetLastError());
}
