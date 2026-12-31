#pragma once

#include "gdn-body.cuh"
#include "gdn-head.cuh"

// GGML_CUDA_GDN_BLOCK (NVIDIA), bits: 1 the gates' products on a second stream beside the in-projection, 2 QEngine's delta rule, 4 the output's gated norm in it
// the tokens a step's kernels take: 16, 8 for the parts (bits) GGML_CUDA_STEP_WIDE leaves out: 1 dense products, 2 linear attention, 4 hyper-connections, 8 the router, 16 QSA, 32 experts
static inline int ggml_cuda_step_rows(const int part) {
    static const int wide = getenv("GGML_CUDA_STEP_WIDE") ? atoi(getenv("GGML_CUDA_STEP_WIDE")) : 63;
#ifdef GGML_USE_HIP
    return 8;
#endif
    return wide & part ? 16 : 8;
}
int  ggml_cuda_gdn_block_on();
bool ggml_cuda_gdn_block_usable(int64_t H, int64_t n_tokens, int64_t n_seqs);
void ggml_cuda_gdn_block_launch(const gated_delta_net_args & a, const ggml_cuda_gdn_norm_gate & g, cudaStream_t stream);
