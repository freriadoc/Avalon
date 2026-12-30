#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"

#include <cstdint>
#include <cstddef>
#include <map>
#include <vector>

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

// the token the backend sampled for output i, if it left neither logits nor probabilities of it (LLAMA_TOKEN_NULL otherwise). Does not synchronize:
// for many outputs of a pass already waited for (llama_get_sampled_token_ith waits for every backend at each call, ~1 us)
LLAMA_API llama_token llama_get_sampled_token_only_ith(struct llama_context * ctx, int32_t i);

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

#include "../ggml/src/ggml-backend-moe-cache.h"

// One row of the memory composition: bytes of one kind, on one tier.
struct llama_memory_row {
    char   tier[8];    // "host", "gpu", "disk"
    char   device[32]; // the ggml device name; "file" for the disk tier
    char   kind[32];   // see the kinds in llama_context::memory_report
    size_t bytes;
};

struct llama_device_capacity {
    char   device[32];
    size_t total;
    size_t free;
};

// what the process holds by owner and device, plus the MoE expert cache's counters (all since start)
struct llama_memory_report {
    std::vector<llama_memory_row>      rows;
    std::vector<llama_device_capacity> capacity;
    size_t host_available = 0;
    bool   has_moe = false;
    struct ggml_moe_cache_stats moe = {};
};

// The memory composition and the expert-cache counters of ctx. Read-only, safe between decodes.
LLAMA_API llama_memory_report llama_get_memory_report(const struct llama_context * ctx);

// The hosted MoE blocks' work on the CPU since the start, the process's every context: rows (token x expert), the
// distinct experts of each block, and of those the ones first brought by a token past the block's first (what a longer
// batch adds). Relaxed atomic reads: cheap enough for every step. false without an expert cache.
LLAMA_API bool llama_moe_cpu_counts(uint64_t * rows, uint64_t * experts, uint64_t * later);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

// Allocate the output buffer now for up to n_outputs outputs of a batch, with the embeddings enabled
// so far, so that a decode needing no more never reallocates it (freeing pinned host memory makes
// the HIP runtime synchronize every stream of the device). Returns the outputs reserved, 0 on failure.
LLAMA_API int32_t llama_output_reserve(struct llama_context * ctx, int32_t n_outputs);

// the output buffer made for n_rows rows at least from its next growth on: it grew at the first step of each larger length,
// in the middle of an answer (pinned memory freed, taken and cleared: ~300 ms)
LLAMA_API void llama_set_output_rows_min(struct llama_context * ctx, int32_t n_rows);

// The reservation of the compute graphs that a setting asked for since the last one (a backend sampler, the nextn
// outputs), made now instead of at the next decode (a server: when it is loaded, not in its first request)
LLAMA_API void llama_reserve_pending(struct llama_context * ctx);

// The MoE expert cache of owner shared with ctx (the MTP draft): ctx's MoE blocks whose experts are in host memory are
// hosted by the GPU, their experts cached in owner's pools, owner's reserve done first if it was deferred. owner must
// outlive ctx. Returns false if owner has no cache.
LLAMA_API bool llama_share_moe_cache(struct llama_context * ctx, struct llama_context * owner);

// Select which appended NextN block the DECODER_MTP graph runs (offset past
// the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
// chain multiple trained NextN heads. Default 0 (first head).
LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

// The next decode of ctx (an MTP draft) copies its hidden-state input on the device from tgt's last decode instead of
// taking it from the batch: batch row i takes tgt's nextn row i - 1, row 0 the host row row_first (kept by the caller
// until then); that batch carries tokens only. False, nothing set, when tgt's last decode cannot serve it (several
// ubatches, nextn rows of the outputs only). Serves that one decode.
LLAMA_API bool llama_set_mtp_h_from(struct llama_context * ctx, struct llama_context * tgt, const float * row_first);
// after llama_set_mtp_h_from: the next decode's batch is the tail of the target's, its row 0 the target's row row_base
// (> 0: it takes the target's row row_base - 1, row_first is not read)
LLAMA_API void llama_set_mtp_h_window(struct llama_context * ctx, int64_t row_base);

// Pipeline stages: an MTP draft fed ubatch by ubatch during the target's decode, instead of from a host copy of the
// nextn rows of the whole batch (n_embd_out floats per token: 10 GiB of pinned RAM at a batch of 262 144 tokens).
// The target's decode of several ubatches calls cb first with rows == NULL (may this batch be consumed? tokens and pos
// of the whole batch, seq_id -1 when it holds several sequences or embeddings), then, if it said yes, once per ubatch
// after its graph ran with rows = that ubatch's nextn rows on the device (batch rows [row0, row0 + n_rows), valid
// until cb returns). A false from a ubatch fails the decode. With the cb set, the target's host buffer holds the nextn
// rows of the batches cb did not take only (grown to them), not of a whole -b. NULL unsets it
struct llama_nextn_rows {
    const llama_token * tokens;
    const llama_pos   * pos;
    llama_seq_id        seq_id;
    int64_t             row0;
    int64_t             n_rows;
    int64_t             n_total;
    const struct ggml_tensor * rows;
    ggml_backend_t      backend;
    // LLAMA_MTP_ROWS_ASYNC (one device): rows is the target's own staging copy, valid until ev_done: cb queues the
    // draft's reads behind ev_ready (llama_set_mtp_h_rows_ev), records ev_done behind them (llama_mtp_h_rows_record) and
    // returns without waiting for the draft; last_row: the ubatch's last row on the host. NULL: rows valid until cb returns
    ggml_backend_event_t ev_ready;
    ggml_backend_event_t ev_done;
    const float *        last_row;
};
typedef bool (*llama_nextn_rows_cb)(void * user, const struct llama_nextn_rows * r);
LLAMA_API void llama_set_nextn_rows_cb(struct llama_context * ctx, llama_nextn_rows_cb cb, void * user);

// The next decode of ctx (an MTP draft) copies its hidden-state input from rows (n_rows of them, on backend's device),
// as llama_set_mtp_h_from does from a target's single-ubatch decode: batch row i takes row i - 1, row 0 the host row
// row_first. False, nothing set, when ctx has no backend on that device
LLAMA_API bool llama_set_mtp_h_rows(struct llama_context * ctx, const struct ggml_tensor * rows, int64_t n_rows,
                                    ggml_backend_t backend, const float * row_first);
// The same, the draft's copies from rows queued behind ev_ready (recorded on the device of rows) instead of the caller
// having waited for rows
LLAMA_API bool llama_set_mtp_h_rows_ev(struct llama_context * ctx, const struct ggml_tensor * rows, int64_t n_rows,
                                       ggml_backend_t backend, const float * row_first, ggml_backend_event_t ev_ready);
// Records ev behind everything ctx queued on its backend on the device of backend (the draft's reads of the rows)
LLAMA_API bool llama_mtp_h_rows_record(struct llama_context * ctx, ggml_backend_t backend, ggml_backend_event_t ev);

// Marks the entries that a joint decision head (clef) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0, // not read by the head
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// A batch whose entries form a tree (several continuations of one sequence verified at once): entry idx follows the entry
// `parent` (an index in the batch, smaller than idx; -1: it follows the memory) at the position after it, and sees the
// memory, its ancestors and itself. One sequence, and the whole batch in one ubatch.
// After the decode, llama_memory_seq_keep_rows() keeps one path: the memory then holds one token a position again.
LLAMA_API bool llama_batch_ext_set_parent(struct llama_batch_ext * batch, int32_t idx, int32_t parent);
// whether the memory can hold a tree's branches (not a recurrent one: its states follow one another)
LLAMA_API bool llama_memory_can_tree(llama_memory_t mem);
// removes from the sequence the entries of the last batch, a tree, except those in rows (batch indices); no data moves
// returns false if the last batch was no tree
LLAMA_API bool llama_memory_seq_keep_rows(llama_memory_t mem, llama_seq_id seq_id, const int32_t * rows, int32_t n_rows);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

// the layer inputs of each ubatch's last n_tail rows only, the host buffers holding the batch's last n_tail rows
// (0: every row). For a DFlash draft whose attention is a sliding window of n_tail positions: it reads only those
LLAMA_API void    llama_set_embeddings_layer_inp_tail(struct llama_context * ctx, uint32_t n_tail);
// the layer inputs of a decode whose batch is one ubatch stay on the device only (read there by a DFlash draft,
// llama_set_dflash_feat_from): no copy to the host buffers, which llama_get_embeddings_layer_inp then refuses
LLAMA_API void    llama_set_embeddings_layer_inp_dev_only(struct llama_context * ctx, bool dev_only);
// the batch row of the host layer-input buffers' row 0 (0 without a tail)
LLAMA_API int32_t llama_get_embeddings_layer_inp_first(struct llama_context * ctx);
// the next decode of ctx (a DFlash draft's batch of target features) reads them on the device from tgt's last decode:
// batch row i takes tgt's batch row row0 + i of each layer of layer_ids, concatenated. False when tgt's last decode did
// not leave those rows on the device: the batch's own rows are used then
LLAMA_API bool    llama_set_dflash_feat_from(struct llama_context * ctx, struct llama_context * tgt, const int32_t * layer_ids,
                                             uint32_t n_layers, int32_t row0, int32_t n_rows);
// the window of a model whose every layer attends over a standard sliding window, 0 otherwise
LLAMA_API int32_t llama_model_swa_window_all(const struct llama_model * model);
// a model's tensor by its GGUF name (NULL: none)
LLAMA_API struct ggml_tensor * llama_model_get_tensor_by_name(const struct llama_model * model, const char * name);
// the input of layer lid of the last decode, left on the device (one ubatch holding the whole batch): its data (rows of
// n_embd floats), the batch row of its row 0 and its row count; NULL when the last decode did not leave it there
LLAMA_API const float * llama_get_layer_inp_dev(struct llama_context * ctx, uint32_t lid, int64_t * row0, int64_t * n_rows);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

//
// model/context data extraction
//

LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);
