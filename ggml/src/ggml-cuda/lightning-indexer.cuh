#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
size_t ggml_cuda_lightning_indexer_scratch_size(const ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_topk_available();
