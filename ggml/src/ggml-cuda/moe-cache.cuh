#pragma once

// MoE expert cache registration entry point, called from ggml_backend_cuda_reg().
// Populates ggml_moe_cache (see ggml-backend-moe-cache.h).

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void ggml_moe_cache_register(const void * owner);

// Surrender the device's cache VRAM under allocator pressure; returns bytes freed.
size_t ggml_moe_cache_trim(int device);

#ifdef __cplusplus
}

struct ggml_backend_cuda_context;
struct ggml_cgraph;

// MoE block (gate / up / swiglu / down) at node i whose weights are in host memory, left on the GPU
// by the scheduler (default; GGML_MOE_GPU=0 turns it off): queues the block (resident rows on the GPU, the others on
// the CPU through a host thread) and returns the nodes it covers after i (3), or -1 if node i does
// not start such a block.
int ggml_cuda_moe_hosted_block(ggml_backend_cuda_context & ctx, struct ggml_cgraph * cgraph, int i);
// GGML_CUDA_MOE_RING_PREFILL: a prompt's MoE block by groups, its absent experts through the prefill's ring; 0: not taken
int ggml_cuda_moe_ring_block(ggml_backend_cuda_context & ctx, struct ggml_cgraph * cgraph, int i);
// GGML_CUDA_MOE_RING_PREFILL: whether the MUL_MAT_ID `node` (host weights) is computed by groups, through the ring of the
// context that borrowed it (or, without a ring, its layer copied whole: more rows than a hosted block takes); else it is
// a hosted block (a context sharing the session, the MTP draft, has no ring: its prompt blocks stay hosted)
bool ggml_cuda_moe_ring_takes(ggml_backend_cuda_context & ctx, const struct ggml_tensor * node);
// a prompt's block by moe-kf-prompt.cu: each expert's gate, up and down addresses on the card: its cache entry, pinned until the
// graph's end; else a copy in the prefill ring, which the stream waits for; else (no ring, few tokens) its registered RAM. After the block's
// kernels: ggml_cuda_moe_kf_staged
bool ggml_cuda_moe_kf_stage(ggml_backend_cuda_context & ctx, const void * gate, const void * up, const void * down, size_t bytes_gu, size_t bytes_down,
                            size_t step_gu, size_t step_down, int n_expert, int n_tokens, uint64_t * at);   // step: from an expert to the next in RAM
bool ggml_cuda_moe_kf_stage_ok(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down, int n_tokens);   // every expert can have an address (registered RAM), and few to bring to the card for a short prompt
void ggml_cuda_moe_kf_staged(ggml_backend_cuda_context & ctx);

// rows a graph waits for, written by the host after the launch (see moe-cache.cu): the mapped buffer (nullptr if too large),
// the task that writes it (run by the first wait for the GPU), the node that waits for it (true: the node was launched)
void * ggml_cuda_host_rows_buffer(size_t bytes);
void ggml_cuda_host_rows_task(void (*fn)(void *), void * user);
bool ggml_cuda_host_rows_node(ggml_backend_cuda_context & ctx, struct ggml_tensor * node);

// Copies the CPU rows of the last hosted block in, if 'node' reads its output (or always, node NULL:
// end of the graph). Called before every node the graph evaluation computes.
struct ggml_tensor;
void ggml_cuda_moe_hosted_flush(ggml_backend_cuda_context & ctx, const struct ggml_tensor * node);

// Waits for the stream (or the event, if not null) like cudaStreamSynchronize / cudaEventSynchronize
// while computing the missed experts of the hosted blocks the stream publishes meanwhile. Returns
// false if no block is hosted: the caller synchronizes as usual.
// KF4 tiles: the experts' addresses that changed, to the card, before a graph (outside any capture)
void ggml_cuda_moe_tab_upload(int device, cudaStream_t stream);
void ggml_cuda_moe_tab_rewarm(int device, const ggml_cgraph * cgraph);
bool ggml_cuda_moe_hosted_wait(void * stream, void * event, int device);
// EXPERT SPLIT: the other cards' chains recorded with the hosting card's graph (owner: its ggml_cuda_graph), and launched
// with it
void ggml_cuda_moe_split_capture_begin(int device, const void * owner);
void ggml_cuda_moe_split_capture_end(int device, const void * owner);
void ggml_cuda_moe_split_graph_launch(int device, const void * owner);
// the hosted blocks recorded into a graph (owner: its ggml_cuda_graph), served by the server thread at each of its
// launches: a replay's blocks must not wait for the thread that launched it to synchronize the stream
void ggml_cuda_moe_hosted_capture_begin(const void * owner);
void ggml_cuda_moe_hosted_capture_end(const void * owner);
void ggml_cuda_moe_hosted_graph_launch(const void * owner);
// a hosted MoE block exists (its kernels may wait for the host)
bool ggml_cuda_moe_hosted_active();   // cudaStream_t, cudaEvent_t, the stream's device
#if defined(GGML_USE_HIP)
// a copy from pageable host memory by a kernel through a pinned bounce buffer (the compute engine, never
// the SDMA ring's staging, whose one lane a prefill's expert copies can hold for good): false when the
// copy stayed with cudaMemcpyAsync (small, or the source pinned)
bool ggml_cuda_host_copy_bounce(char * dst, size_t dpitch, const char * src, size_t spitch,
                                size_t width, size_t height, void * stream);
#endif

// Prefill: the table of expert addresses of a prefetched MUL_MAT_ID weight (one per expert: its entry in the cache,
// or its place in the prefetch slot), registered by the scheduler for the duration of its split; nullptr otherwise.
// MMQ then reads each expert at its address (ggml_cuda_mul_mat_q).
const uint64_t * ggml_cuda_moe_prefill_table(const void * w_data);
// the table MMQ reads for w_data's experts (nullptr: none); the scheduler's thread, around one split
void ggml_cuda_moe_prefill_table_set(const void * w_data, const uint64_t * table);
// ARENA, restoration of the prompt's experts (GGML_CUDA_MOE_ARENA_RESTORE=prompt): the device counters of the rows a
// prefill routes to each expert of the layer of the gate weight named w_name (its copy's name: "...blk.N.ffn_gate_exps"),
// nullptr when not counted; ggml_cuda_moe_count_rows adds MMQ's expert bounds (n + 1) to them on stream
int * ggml_cuda_moe_prefill_counts(const char * w_name, int n_expert);
void ggml_cuda_moe_count_rows(const int * expert_bounds, int * counts, int n_expert, void * stream);
// whether ggml_cuda_mul_mat_id computes this node with MMQ (the only path that reads such a table)
bool ggml_cuda_mul_mat_id_uses_mmq(const struct ggml_tensor * dst);
#endif
