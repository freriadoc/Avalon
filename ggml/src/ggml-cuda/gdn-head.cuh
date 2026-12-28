#pragma once

#include "common.cuh"

// A gated delta net whose convolution and gates its in-projection's launch computed (GGML_CUDA_DENSE_TILES), by the SCALE node of its q / k norm: q, k (not
// normalised) and v in the conv's output. The delta rule's kernel does the norm, and writes the conv state's slots from the products x when n_slots > 0
struct ggml_cuda_gdn_head { const float * out; const float * x; const float * state; const int32_t * ids; int64_t state_row;
                            int64_t n_ch; int n_slots; float * slot[8]; int tail_col[8]; float eps, scale; };
// the context's, emptied at the start of every graph
std::unordered_map<const ggml_tensor *, ggml_cuda_gdn_head> & ggml_cuda_gdn_heads(const ggml_backend_cuda_context * ctx);
