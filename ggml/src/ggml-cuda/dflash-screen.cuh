#pragma once
#include "common.cuh"
// The head of DFlash2's drafts behind a screen (NVIDIA, from Ampere on), as QEngine's: a place only needs its best 16 tokens, so a product of rank 768 scores the
// vocabulary and the best tokens of a place (GGML_CUDA_DRAFT_SCREEN_PICK) get their exact logits. The draft's file brings the basis, src[2] of the head's MUL_MAT;
// the head in that basis is computed at the first pass. GGML_CUDA_DRAFT_SCREEN=0: the whole head
// match: node i is such a MUL_MAT, read by a TOP_K of at most 16; mul: the scores in dst; top_k: the ids, and their exact logits in the scores' place
bool ggml_cuda_screen_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_screen_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_screen_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_screen_free(void * screen);   // ggml_backend_cuda_context::screen
