// GGML_OP_WIN_ATTN, mode 2 (ggml_draft_attn): the attention of a drafter's block in one launch per layer (draft-attn.cu)
#include "common.cuh"

#define GGML_CUDA_DRAFT_ATTN_STEP "da_step"
#define GGML_CUDA_DRAFT_ATTN_IMP  2112   // context rows a pass can take from the cache (the window and a block more)

bool ggml_cuda_draft_attn_supported(int device, const ggml_tensor * op);
void ggml_cuda_op_draft_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_draft_attn_release(const ggml_backend_cuda_context * ctx);
void ggml_cuda_draft_attn_step(int device, const int32_t * step, int count);
