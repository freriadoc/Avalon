#pragma once

#include "common.cuh"

// A gated delta net whose convolution and gates its in-projection's launch computed (GGML_CUDA_DENSE_TILES), by the SCALE node of its q / k norm: q, k (not
// normalised) and v in the conv's output. The delta rule's kernel does the norm, and writes the conv state's slots from the products x when n_slots > 0
// rms_norm(x) w sigmoid(gate) of the delta rule's output x, a row of 128 values a head and token: written by the delta rule's kernel when out is set
struct ggml_cuda_gdn_norm_gate { const float * w; const float * gate; float * out; int64_t sg1, sg2; float eps; bool o16;
                                 const char * pf; size_t pfb; };   // the next product's weights, asked into the L2 by the kernel's last instructions
struct ggml_cuda_gdn_head { const float * out; const float * x; const float * state; const int32_t * ids; int64_t state_row;
                            int64_t n_ch; int n_slots; float * slot[16]; int tail_col[16]; float eps, scale; ggml_cuda_gdn_norm_gate ng; const ggml_tensor * alive[3]; };
// the context's, emptied at the start of every graph
std::unordered_map<const ggml_tensor *, ggml_cuda_gdn_head> & ggml_cuda_gdn_heads(const ggml_backend_cuda_context * ctx);
