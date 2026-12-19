#pragma once

#include "common.cuh"

// GGML_OP_DFLASH_CONV (ggml.h): DFlash2's dynamic grouped convolution in one launch
void ggml_cuda_op_dflash_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
