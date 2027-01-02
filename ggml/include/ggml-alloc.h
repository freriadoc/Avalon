#pragma once

#include "ggml.h"

#ifdef  __cplusplus
extern "C" {
#endif

typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;
typedef struct      ggml_backend_buffer * ggml_backend_buffer_t;
typedef struct             ggml_backend * ggml_backend_t;

// Tensor allocator
struct ggml_tallocr {
    ggml_backend_buffer_t buffer;
    void * base;
    size_t alignment;
    size_t offset;
};

GGML_API struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer);
GGML_API enum ggml_status    ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor);

// Graph allocator
/*
  Example usage:
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());

    // optional: create a worst-case graph and reserve the buffers to avoid reallocations
    ggml_gallocr_reserve(galloc, build_graph(max_batch));

    // allocate the graph
    struct ggml_cgraph * graph = build_graph(batch);
    ggml_gallocr_alloc_graph(galloc, graph);

    printf("compute buffer size: %zu bytes\n", ggml_gallocr_get_buffer_size(galloc, 0));

    // evaluate the graph
    ggml_backend_graph_compute(backend, graph);
*/

// special tensor flags for use with the graph allocator:
//   ggml_set_input(): all input tensors are allocated at the beginning of the graph in non-overlapping addresses
//   ggml_set_output(): output tensors are never freed and never overwritten

typedef struct ggml_gallocr * ggml_gallocr_t;

GGML_API ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft);
GGML_API ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs);
GGML_API void           ggml_gallocr_free(ggml_gallocr_t galloc);

// pre-allocate buffers from a measure graph - does not allocate or modify the graph
// call with a worst-case graph to avoid buffer reallocations
// not strictly required for single buffer usage: ggml_gallocr_alloc_graph will reallocate the buffers automatically if needed
// returns false if the buffer allocation failed
// ggml_gallocr_resrve_n_size writes the buffer sizes per galloc buffer that would be allocated by ggml_gallocr_reserve_n to sizes
GGML_API bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph * graph);
GGML_API void ggml_gallocr_reserve_n_size(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    size_t * sizes);
// the same, each buffer's peak of live bytes instead (what the graph needs at most, whatever its placement in chunks)
GGML_API void ggml_gallocr_reserve_n_live(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    size_t * sizes);
GGML_API bool ggml_gallocr_reserve_n(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids);

// automatic reallocation if the topology changes when using a single buffer
// while set, a (re)reservation also shrinks buffers borrowed from a cache (ggml_moe_cache.borrows)
// when the graph needs less; set it only for graphs about to run, not for worst-case reservations
GGML_API void ggml_gallocr_set_shrink(ggml_gallocr_t galloc, bool shrink);
// a buffer that grows again takes a margin of a quarter of its need (4 MiB at most): the small graphs' allocator, whose
// growth (a draft's attention over a longer context) loses every graph kept in it (each built and captured again)
GGML_API void ggml_gallocr_set_regrow_margin(ggml_gallocr_t galloc, bool on);
// while set with shrink, a borrowed buffer is cut to what the graph needs whenever that returns 256 MiB or more, not
// only at half (the first graph after a reservation: the worst case of the ubatch, a shorter prompt needs less)
GGML_API void ggml_gallocr_set_shrink_fit(ggml_gallocr_t galloc, bool fit);
// called before a buffer of the allocator is freed or replaced by ggml_gallocr_reserve_n (NULL: the caller waited for the work that uses them)
GGML_API void ggml_gallocr_set_before_free(ggml_gallocr_t galloc, void (*fn)(void *), void * user_data);
// true if every device buffer allocated is borrowed from a MoE cache (and there is one)
GGML_API bool ggml_gallocr_borrowed(ggml_gallocr_t galloc);
// give the buffers borrowed from a cache back to it; the next graph reserves again
GGML_API void ggml_gallocr_release_borrowed(ggml_gallocr_t galloc);
// changes whenever a buffer is allocated again or freed (the tensors allocated before have moved)
GGML_API uint64_t ggml_gallocr_get_generation(ggml_gallocr_t galloc);

// returns false if using multiple buffers and a re-allocation is needed (call ggml_gallocr_reserve_n first to set the node buffers)
GGML_API bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph);

GGML_API size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id);
// the part of it borrowed from a MoE cache (its chunks allocated outside the cache left out)
GGML_API size_t ggml_gallocr_get_lent_size(ggml_gallocr_t galloc, int buffer_id);

// Utils
// Create a buffer and allocate all the tensors in a ggml_context

// returns the size of the buffer that would be allocated by ggml_backend_alloc_ctx_tensors_from_buft. returns 0 on failure
GGML_API size_t                       ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft);
// returns NULL on failure or if all tensors in ctx are already allocated or zero-sized
GGML_API struct ggml_backend_buffer * ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft);
GGML_API struct ggml_backend_buffer * ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend);

#ifdef  __cplusplus
}
#endif
