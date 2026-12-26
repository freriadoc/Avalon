// MMQ over a hyper-connection matrix in tiles (GGML_CUDA_HC_TILES, hc-tiles.cuh): mul_mat_q's Q8_0 kernels whose load reads the
// tiles (ggml_cuda_mmq_load_tiles_hct), hence the same grid, sums and bits as on the matrix's rows, which a prompt batch no
// longer writes back first. A file of its own: the instances on rows (mmq-instance-q8_0.cu) hold nothing more. The tiles are
// NVIDIA's from Ampere on.
#include "mmq.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int hct, bool fallback>
static bool mmq_hct_launch(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.J_best) {
#define MMQ_HCT_J(J) case J: launch_mul_mat_q_impl<GGML_TYPE_Q8_0, J, fallback, GGML_PREC_Q8, false, hct>(ctx, args, stream); return true
        MMQ_HCT_J(8); MMQ_HCT_J(16); MMQ_HCT_J(32); MMQ_HCT_J(64); MMQ_HCT_J(128);
        default: break;
    }
    if constexpr (!fallback) {
        switch (args.J_best) {
            MMQ_HCT_J(24); MMQ_HCT_J(40); MMQ_HCT_J(48); MMQ_HCT_J(80); MMQ_HCT_J(96); MMQ_HCT_J(112);
#undef MMQ_HCT_J
            default: break;
        }
    }
    return false;
}

void ggml_cuda_mul_mat_q_hct(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const int hct) {
    const bool fallback = ggml_cuda_mmq_needs_fallback(args.nrows_x);
    GGML_ASSERT(args.type_x == GGML_TYPE_Q8_0 && args.nsamples_x == 1 && (hct == 1 || args.nchannels_x == 1) && !args.ids_dst && !args.x_experts && !args.pair);
    // down: 16 rows a tile, whole MMQ tiles of columns; up: whole MMQ tiles of rows in each of the 4 streams (2048 or 2560 channels)
    GGML_ASSERT(hct == 1 ? args.nrows_x % 16 == 0 && args.ncols_x % 256 == 0 : args.nrows_x % (4*128) == 0);
    const bool ok = hct == 2 ? mmq_hct_launch<2, false>(ctx, args, stream) :
        fallback ? mmq_hct_launch<1, true>(ctx, args, stream) : mmq_hct_launch<1, false>(ctx, args, stream);
    GGML_ASSERT(ok);
}
#else
void ggml_cuda_mul_mat_q_hct(ggml_backend_cuda_context &, const mmq_args &, cudaStream_t, int) { GGML_ABORT("hyper-connection tiles are NVIDIA's"); }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
