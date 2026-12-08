// The gated delta net's gate products of a prompt batch (Qwen4-35B-A3B's ssm_beta and ssm_alpha, BF16 [K][32] each) in one
// kernel on RDNA3: the kernel and the measurements in gdn-ab-kernel.cuh.

#include "gdn-ab.cuh"

#if defined(GGML_USE_HIP)
#include "gdn-ab-kernel.cuh"
#endif

bool ggml_cuda_gdn_ab_applies(const int cc, const ggml_tensor * mm) {
#if defined(GGML_USE_HIP)
    // GGML_CUDA_GDN_AB=0: the two products as before (hipBLASLt)
    static const bool on = !getenv("GGML_CUDA_GDN_AB") || atoi(getenv("GGML_CUDA_GDN_AB")) != 0;
    if (!on || !GGML_CUDA_CC_IS_RDNA3(cc) || mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    const int64_t K = w->ne[0];
    return w->type == GGML_TYPE_BF16 && w->ne[1] == gdn_ab::ROWS && w->ne[2] == 1 && w->ne[3] == 1 &&
        w->nb[0] == sizeof(uint16_t) && w->nb[1] == (size_t) K*sizeof(uint16_t) && (uintptr_t) w->data % 16 == 0 &&
        K % (gdn_ab::KC*gdn_ab::PD) == 0 &&
        x->type == GGML_TYPE_F32 && x->ne[0] == K && x->ne[1] >= 512 && x->ne[1] < (1 << 30) && x->ne[2] == 1 && x->ne[3] == 1 &&
        x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && (uintptr_t) x->data % 16 == 0 &&
        mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm);
#else
    GGML_UNUSED_VARS(cc, mm);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_gdn_ab(ggml_backend_cuda_context & ctx, ggml_tensor * beta, ggml_tensor * alpha) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * x = beta->src[1];
    GGML_ASSERT(alpha->src[1] == x);
    const int64_t K = x->ne[0], T = x->ne[1];
    const unsigned grid = (unsigned) ((T + gdn_ab::BT - 1)/gdn_ab::BT);
    gdn_ab::k_gdn_ab<<<grid, gdn_ab::NT, 0, ctx.stream()>>>((const char *) x->data, x->nb[1],
        (const uint16_t *) beta->src[0]->data, (const uint16_t *) alpha->src[0]->data, (float *) beta->data, (float *) alpha->data,
        beta->nb[1]/sizeof(float), alpha->nb[1]/sizeof(float), (int) T, (int) K);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, beta, alpha);
    GGML_ABORT("gdn_ab: HIP only");
#endif // defined(GGML_USE_HIP)
}
