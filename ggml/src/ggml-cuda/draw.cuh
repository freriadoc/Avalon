#include "common.cuh"

// GGML_OP_DRAW (ggml_draw): top-k, top-p, min-p, temperature and the draw of every row of logits, in one launch
void ggml_cuda_op_draw(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_draw_supported(const ggml_tensor * op);
// NVIDIA: the same draw from lists of candidates with their exact values (dflash-screen.cu), n rows from row0 on, lists of ld; check: against the whole
// product z, capped here (cap 0: as it is)
void ggml_cuda_draw_lists(const ggml_tensor * d, const int * list, const float * val, const int * count, int ld, int n, int row0, cudaStream_t stream);
void ggml_cuda_draw_check(ggml_backend_cuda_context & ctx, const ggml_tensor * d, float * z, float s0, float s1, float cap);
