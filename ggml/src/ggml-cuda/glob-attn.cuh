// GGML_OP_WIN_ATTN, mode 1 (ggml_glob_attn, ggml.h): Muse Glimmer's full-attention layers for a pass of 1 to 16 tokens in one
// launch, by QEngine's k_attention (qe/kernels/attention.cuh; MIT License, Copyright (c) 2026 Krzysztof Jagus, qe/LICENSE) on
// llama.cpp's cache rows in the model's trained 4-bit format (GGML_TYPE_KV4). NVIDIA, Ampere and later.
#include "common.cuh"

// the name of the step's input tensor of a graph with the op: the backend plans the launch when it is set
#define GGML_CUDA_GLOB_ATTN_STEP "ga_step"

bool ggml_cuda_glob_attn_supported(int device, const ggml_tensor * op);
void ggml_cuda_op_glob_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_glob_attn_chain(int device, int64_t T);   // a pass of T > 16 tokens runs in one launch
void * ggml_cuda_glob_attn_raw(int device, const ggml_tensor * op);   // as ggml_cuda_win_attn_raw
void ggml_cuda_glob_attn_release(const ggml_backend_cuda_context * ctx);
// the next pass as llama.cpp sets it (host), 3 + 5 n words (ggml_glob_attn): the plan of k_attention for it, to the device
void ggml_cuda_glob_attn_step(int device, const int32_t * step, int count);

// GGML_OP_WIN_ATTN (mode 0) for more than 16 consecutive tokens, on the buffers of ggml_glob_attn: the plan for positions pos0 .. pos0 + T - 1; the layer's
// launches on the key tiles `pool` of win-attn.cu
bool ggml_cuda_win_chunk_supported(int device);
// the next pass, of 33 to 64 consecutive tokens, has the tables of both kinds of layers at fixed places: it may be captured in a CUDA graph, and replayed
bool ggml_cuda_chunk_fixed(int device, int64_t T);
void ggml_cuda_win_chunk_step(int device, int pos0, int T);
void ggml_cuda_op_win_chunk(ggml_backend_cuda_context & ctx, ggml_tensor * dst, char * pool, const float * inv);
