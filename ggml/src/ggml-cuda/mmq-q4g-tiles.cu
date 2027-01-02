// MMQ over a Q4_G matrix in tiles of 16 rows with fp16 heads (GGML_CUDA_Q4G_TILES, q4g-tiles.cuh): mul_mat_q's Q4_G kernels
// whose load reads the tiles (ggml_cuda_mmq_load_tiles_kt), hence the same grid as on the rows, which a prompt batch does
// not write back. Modelled on mmq-hct.cu. NVIDIA from Ampere on.
#include "mmq.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <bool fallback>
static bool mmq_q4g_tiles_launch(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.J_best) {
#define MMQ_KT_J(J) case J: launch_mul_mat_q_impl<GGML_TYPE_Q4_G, J, fallback, GGML_PREC_Q8, false, 3>(ctx, args, stream); return true
        MMQ_KT_J(8); MMQ_KT_J(16); MMQ_KT_J(32); MMQ_KT_J(64); MMQ_KT_J(128);
        default: break;
    }
    if constexpr (!fallback) {
        switch (args.J_best) {
            MMQ_KT_J(24); MMQ_KT_J(40); MMQ_KT_J(48); MMQ_KT_J(80); MMQ_KT_J(96); MMQ_KT_J(112);
#undef MMQ_KT_J
            default: break;
        }
    }
    return false;
}

void ggml_cuda_mul_mat_q_q4g_tiles(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    const bool fallback = ggml_cuda_mmq_needs_fallback(args.nrows_x);
    GGML_ASSERT(args.type_x == GGML_TYPE_Q4_G && args.nsamples_x == 1 && args.nchannels_x == 1 && !args.ids_dst && !args.x_experts && !args.pair);
    GGML_ASSERT(args.nrows_x % 16 == 0 && args.ncols_x % 256 == 0);
    const bool ok = fallback ? mmq_q4g_tiles_launch<true>(ctx, args, stream) : mmq_q4g_tiles_launch<false>(ctx, args, stream);
    GGML_ASSERT(ok && "no MMQ kernel over Q4_G tiles for this shape");
}
#else
void ggml_cuda_mul_mat_q_q4g_tiles(ggml_backend_cuda_context &, const mmq_args &, cudaStream_t) { GGML_ABORT("Q4_G tiles are NVIDIA's"); }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
