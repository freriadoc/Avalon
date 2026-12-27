// GGML_OP_WIN_ATTN (ggml.h): Muse Glimmer's sliding-window attention of 1 to 16 consecutive tokens in one launch, by QEngine's
// k_winzero (qe/kernels/attention_zero.cuh; MIT License, Copyright (c) 2026 Krzysztof Jagus, qe/LICENSE). NVIDIA, Ampere and later.
#include "common.cuh"

// the name of the positions' input tensor of a graph with GGML_OP_WIN_ATTN: the backend builds the step's plan when it is set
#define GGML_CUDA_WIN_ATTN_POS "wz_pos"

bool ggml_cuda_win_attn_supported(int device, const ggml_tensor * op);
void ggml_cuda_op_win_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// the bf16 raw rows of op (mode 0) for the products that come right before it to write themselves, [token][q | k | v | gate], null: not for this op; the op then
// reads them and not its sources. GGML_CUDA_ATTN_RAW=0: null
void * ggml_cuda_win_attn_raw(int device, const ggml_tensor * op);
// The key tiles of a card serve one KV cache at a time: the first whose graph asks (ggml_cuda_win_attn_supported) owns them, the
// others are answered no and keep the plain path. When the backend context that ran the owner's op is freed: the tiles and every
// pointer kept (stream, cache rows) are dropped, and the next cache to ask owns new ones.
void ggml_cuda_win_attn_release(const ggml_backend_cuda_context * ctx);
// the next pass as llama.cpp sets it (host): {position of each token, parent of each token, copy to take back, its tile, tiles}, count = 2 n + 3
// words (ggml_win_attn): the plan of k_winzero for it, the copies of its branches, to the device
void ggml_cuda_win_attn_positions(int device, const int32_t * step, int count);
// imp = {first position, n, cell of each}: the rows of llama.cpp's cache to take as the keys of those positions, in every window layer
// (now for the layers whose cache the op has seen, else when it runs); imp_dev: the same words on the device
#define GGML_CUDA_WIN_ATTN_IMP "wz_imp"
void ggml_cuda_win_attn_import(int device, const int32_t * imp, const void * imp_dev);
