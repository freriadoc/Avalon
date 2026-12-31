#include "common.cuh"

// GGML_OP_DRAW (ggml_draw): top-k, top-p, min-p, temperature and the draw of every row of logits, in one launch
void ggml_cuda_op_draw(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_draw_supported(const ggml_tensor * op);
