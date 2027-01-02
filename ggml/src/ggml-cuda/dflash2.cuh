// dflash2.cuh - the DFlash2 drafter on the GPU (dflash2.cu), its C API; found by common through
// ggml_backend_reg_get_proc_address("ggml_backend_cuda_dflash2_<name>")
#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_cuda_dflash2;

ggml_cuda_dflash2 * ggml_backend_cuda_dflash2_init(int device, const char * pack, const void * head_rows, int64_t head_row_bytes,
                                                   const int32_t * vocab, int64_t n_vocab, const float * mask_embd, int causal, char * err, size_t err_len);
void    ggml_backend_cuda_dflash2_free(ggml_cuda_dflash2 * d);
int     ggml_backend_cuda_dflash2_taps(const ggml_cuda_dflash2 * d, int32_t * layers, int max);
int32_t ggml_backend_cuda_dflash2_mask_token(const ggml_cuda_dflash2 * d);
void    ggml_backend_cuda_dflash2_reset(ggml_cuda_dflash2 * d);
void    ggml_backend_cuda_dflash2_set_max_drafts(ggml_cuda_dflash2 * d, int n);
bool    ggml_backend_cuda_dflash2_context_host(ggml_cuda_dflash2 * d, const float * taps_host, int64_t n, int64_t pos0);
bool    ggml_backend_cuda_dflash2_draft(ggml_cuda_dflash2 * d, const float * const * layers, int n_layers, int64_t row0, const float * taps_host,
                                        int n_new, int64_t pos0, int32_t anchor, const float * anchor_embd, int32_t * drafts, float * probs);
int     ggml_backend_cuda_dflash2_debug_top(ggml_cuda_dflash2 * d, int32_t * tok, float * val);
bool    ggml_backend_cuda_dflash2_debug_rows(ggml_cuda_dflash2 * d, int stage, float * out);
