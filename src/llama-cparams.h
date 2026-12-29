#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct ggml_tensor;
typedef struct ggml_backend * ggml_backend_t;

// the MTP draft's hidden-state input copied on the device from the target's last decode (llama_set_mtp_h_from)
// instead of passing through the batch: batch row i takes the target's row i - 1, row 0 the host row row_first
struct llama_mtp_h_src {
    const ggml_tensor * src = nullptr;   // the target's nextn rows [n_embd_out, n_rows]; NULL when unused
    int64_t       n_rows    = 0;
    const float * row_first = nullptr;
    int64_t       row0      = 0;         // batch row of the ubatch whose inputs are being set
    ggml_backend_t backend_src = nullptr; // the device copy is queued on the target's stream, the draft's waits for
    ggml_backend_t backend_dst = nullptr; // it: no synchronous copy, a hosted MoE graph may be waiting for the host
    // or the target's rows in its host output buffer (a decode of several ubatches): copied from there to the draft's
    // device on its stream, without passing through the batch; the draft's decode synchronizes before it returns
    const float * host = nullptr;
    int64_t       row_base = 0;          // the target's row of batch row 0 (llama_set_mtp_h_window: the batch is a tail)
};

// the DFlash draft's target features copied on the device from the target's last decode (llama_set_dflash_feat_from)
// instead of passing through the batch: batch row i takes row row_base + i of each target layer input, the layers
// concatenated in order. Serves the next decode only
struct llama_dflash_feat_src {
    const ggml_tensor * src[8] = {};
    int      n_src    = 0;
    int64_t  n_rows   = 0;            // rows of each src
    int64_t  row_base = 0;            // src row of batch row 0
    int64_t  row0     = 0;            // batch row of the ubatch whose inputs are being set
    ggml_backend_t backend_dst = nullptr;
    bool     reserve  = false;        // graph_reserve: the graph of features on the device, before any is known
};

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    // the lightning indexer's score slices of a prompt graph (MiB of F16 keys a slice reads; its F32 scores take half):
    // 512, or 256 when the compute buffers borrowed from the MoE cache cannot hold a full ubatch with 512
    // (llama_context::ubatch_fit)
    uint32_t li_slice_mib = 512;

    // the bytes a prompt graph may take above the line ubatch_fit counted (SIZE_MAX: no limit): qwen4exp's attention takes
    // its tiles of 16 queries (a mask of n_kv x n_tokens F16 up to qsa_query_min_kv cells, 128 MiB at 16k x 4096, the
    // first batches of a prompt) only within it, else its lists per query (llama_context::ubatch_fit)
    size_t qsa_tiles_room = SIZE_MAX;

    enum llama_moe_cache_mode moe_cache_mode;
    size_t moe_cache_budget_mib;
    size_t moe_cache_reserve_mib;
    int32_t moe_cache_expert_parallel;
    int32_t moe_cache_cpu_overlap;
    std::string moe_cache_profile_path;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool no_perf;
    bool warmup;             // TODO: remove [TAG_LLAMA_GRAPH_NO_WARMUP]
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    // the layer inputs of each ubatch's last n rows only, and the host buffers hold the batch's last n rows (0: every
    // row; llama_set_embeddings_layer_inp_tail, a DFlash draft whose attention is a sliding window of n positions)
    uint32_t embeddings_layer_inp_tail = 0;
    // a one-ubatch batch's layer inputs left on the device only (llama_set_embeddings_layer_inp_dev_only)
    bool embeddings_layer_inp_dev_only = false;

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    llama_mtp_h_src * mtp_h_src = nullptr; // the context's own, stable across the copies of these parameters
    llama_dflash_feat_src * dflash_src = nullptr; // the context's own too (llama_set_dflash_feat_from)
    bool reserving = false;       // graph_reserve builds the graph: no batch to look at

    // a stage of a prefill pipeline over several devices: layers [stage_il0, stage_il1) only. A stage before the last
    // writes its layers' output (qwen4exp: the hc-wide residual) into stage_out; a stage after the first reads its input
    // from stage_in instead of the token embeddings. Both are tensors of their own buffers, set before each ubatch
    int32_t stage_il0 = 0;
    int32_t stage_il1 = -1;   // -1: to the last layer
    struct ggml_tensor * stage_in  = nullptr;
    struct ggml_tensor * stage_out = nullptr;
};
