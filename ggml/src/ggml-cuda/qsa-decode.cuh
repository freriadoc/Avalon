#pragma once

#include "common.cuh"

// ggml_qsa_decode (see ggml.h)
void ggml_cuda_op_qsa_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_qsa_decode_supported(const ggml_tensor * op);
// its temporary memory, in the scheduler's scratch (GGML_SCHED_SCRATCH_SRC): its buffers, the top-k's and the attention's
size_t ggml_cuda_qsa_decode_scratch_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
