#pragma once
#include "common.cuh"
#include "mmvq.cuh"

// Qwen4-35B-A3B's MoE block for 1 to 8 tokens with routed experts in GGML_TYPE_KF4, by QEngine's kernels (moe-kf.cu). The experts' rows give
// their place to tiles (the same bytes), put back for every other reader. All experts on the card; NVIDIA from Ampere on.
// GGML_CUDA_MOE_KF=0: the generic kernels
bool ggml_cuda_moe_kf_ok(const ggml_cuda_moe4_args & a, int device);
bool ggml_cuda_moe_kf_iq(ggml_type gate, ggml_type down, int device);   // iq4_k, iq5_k, iq6_k experts these kernels can read (their layers' arguments may come later: the cache registers them as it goes)
// tiles (want) or rows, before the graph runs, never inside a capture; true: something was converted
bool ggml_cuda_moe_kf_tiles(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a);
bool ggml_cuda_moe_kf_rows(ggml_backend_cuda_context & ctx, const void * weight);
bool ggml_cuda_moe_kf_is_tiled(const void * weight);
// the model file holds the tiles in the place of the rows (avalon.kf4_tiles in the GGUF, or GGML_KF4_FILE_TILES=1): no conversion, and the expert cache can serve these kernels
bool ggml_cuda_moe_kf_file_tiled();
// the shared experts' records in one block, before the expert cache reads the free memory; note: a weight placed on the card, counted
void ggml_cuda_moe_kf_note(const ggml_tensor * t);
void ggml_cuda_moe_kf_expect(ggml_type experts, int device);   // before it: the routed experts' type, as the cache sees them
void ggml_cuda_moe_kf_reserve();
void ggml_cuda_moe_kf(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a);
// a prompt (T > 8), called by ggml_cuda_moe_kf; shared: the shared expert's record. GGML_CUDA_KF_PROMPT=0: rows and the generic products
bool ggml_cuda_moe_kf_prompt_on();
bool ggml_cuda_moe_kf_prompt_type(ggml_type gate, ggml_type down, int device);   // KF4, or iq4_k, iq5_k, iq6_k rows
void ggml_cuda_moe_kf_prompt(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a, const char * shared);
void ggml_cuda_moe_kf_release(const void * base, size_t size);
