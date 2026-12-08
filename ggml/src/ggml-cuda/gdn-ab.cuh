#pragma once
#include "common.cuh"

// the gated delta net's gate products of a prompt batch, ssm_beta and ssm_alpha, in one kernel (gdn-ab-kernel.cuh)
bool ggml_cuda_gdn_ab_applies(int cc, const ggml_tensor * mm);
// beta, alpha: two MUL_MAT nodes of the same activation, both ggml_cuda_gdn_ab_applies
void ggml_cuda_gdn_ab(ggml_backend_cuda_context & ctx, ggml_tensor * beta, ggml_tensor * alpha);
