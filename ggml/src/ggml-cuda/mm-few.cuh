#pragma once
#include "common.cuh"
// BF16 matrix of few, long rows (up to 512 x 8192) times up to 16 fp32 vectors, NVIDIA from Ampere on: false, not served (mm-few.cu)
bool ggml_cuda_mul_mat_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
