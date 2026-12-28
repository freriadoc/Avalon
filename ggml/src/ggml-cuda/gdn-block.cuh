#pragma once

#include "gdn-body.cuh"
#include "gdn-head.cuh"

// GGML_CUDA_GDN_BLOCK (NVIDIA), bits: 1 the gates' products on a second stream beside the in-projection, 2 QEngine's delta rule, 4 the output's gated norm in it
int  ggml_cuda_gdn_block_on();
bool ggml_cuda_gdn_block_usable(int64_t H, int64_t n_tokens, int64_t n_seqs);
void ggml_cuda_gdn_block_launch(const gated_delta_net_args & a, const ggml_cuda_gdn_norm_gate & g, cudaStream_t stream);
