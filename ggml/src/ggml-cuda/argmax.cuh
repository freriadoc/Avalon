#include "common.cuh"

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// a softcap (SCALE, SCALE, TANH, SCALE from node i on) and the ARGMAX of its rows that follow it, one node a row (backend sampling): one pass over the logits.
// The number of nodes covered after i, 0 if the graph is not that. GGML_CUDA_SOFTCAP_ARGMAX=0: off
int ggml_cuda_softcap_argmax(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
