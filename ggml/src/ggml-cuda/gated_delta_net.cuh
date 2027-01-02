#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the deferred commit of a replayed node alone (its prefix), made at the start of the graph (ggml_cuda_gdn_precommit)
void ggml_cuda_op_gated_delta_net_commit(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        struct ggml_cuda_gated_delta_net_fused_cache cache);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// the GET_ROWS node behind a gated delta net's state (through reshapes) when the graph evaluation
// left that gather to the kernel, nullptr otherwise
const ggml_tensor * ggml_cuda_gdn_state_gather_of(const ggml_backend_cuda_context & ctx, const ggml_tensor * state);

// GGML_CUDA_GDN_HEAD: whether the small batch kernel of this node can take q, k and v from its in-projection's kernel
bool ggml_cuda_gdn_head_usable(const ggml_tensor * dst);

// whether the multi-task kernel takes this gated delta net (mk.cuh)
bool ggml_cuda_gdn_mk_recordable(const ggml_tensor * dst);

// the deferred commits of a speculative decoder's gated delta nets made apart, as soon as the host knows the accepted
// tokens (llama_memory_recurrent::gdn_commit_now): one kernel for all layers on a stream of its own, of normal priority
// (under HRX the primary queue, idle while serving), overlapping the draft; the next graph with a gated delta net waits
// for it (ggml_cuda_gdn_commit_join). states[l]: the sequence's state row of layer l (in place), stashes[l]: its stash.
// false when GGML_CUDA_GDN_COMMIT_ASYNC=0 or the layout does not qualify (the next graph then replays in its kernels)
bool ggml_cuda_gdn_commit_async(int device, float * const * states, float * const * stashes, int n_layers,
        int S_v, int H, int n_k_heads, int64_t row, int64_t w, int n_prefix, int half);
// the stream waits for a pending commit of its device if the graph has a gated delta net
void ggml_cuda_gdn_commit_join(int device, cudaStream_t stream, const ggml_cgraph * cgraph);
// the host waits for a pending commit (before reading or writing the states from the host)
void ggml_cuda_gdn_commit_wait(int device);
