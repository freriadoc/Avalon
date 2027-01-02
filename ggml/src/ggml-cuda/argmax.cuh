#include "common.cuh"

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// a softcap (SCALE, SCALE, TANH, SCALE from node i on) and the ARGMAX of its rows that follow it, one node a row (backend sampling): one pass over the logits.
// The number of nodes covered after i, 0 if the graph is not that. GGML_CUDA_SOFTCAP_ARGMAX=0: off
int ggml_cuda_softcap_argmax(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
// what the pass above would do from node i on, for a product that makes the choice itself (dflash-screen.cu): v = tanh(s1 * (s0 * x)) * cap; dst: the place of a
// row's token; write: somebody reads the capped logits; covered: 0, not that graph
constexpr int GGML_CUDA_SOFTCAP_ROWS = 64;
struct ggml_cuda_softcap_dst { int32_t * p[GGML_CUDA_SOFTCAP_ROWS]; };
struct ggml_cuda_softcap_info { int covered = 0, nrows = 0; bool write = true; float s0 = 0, s1 = 0, cap = 0; ggml_cuda_softcap_dst dst = {};
    const ggml_tensor * draw = nullptr; };   // draw: a GGML_OP_DRAW of every row in the place of the greedy choices
ggml_cuda_softcap_info ggml_cuda_softcap_match(const ggml_cgraph * cgraph, int i);
