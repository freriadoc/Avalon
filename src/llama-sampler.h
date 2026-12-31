#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;
    // the arguments and result of the backend init: a chain shared by requests is given to its context again
    ggml_backend_buffer_type_t init_buft = nullptr;
    uint32_t init_n_outputs = 0;
    bool init_res = false;

    uint32_t n_nodes = 0;
    // the backend graph's ops and shapes (probe graph): chains of equal keys take the same scheduler memory, so a
    // request's own chain (seed, temperature) does not need a new reservation
    uint64_t shape_key = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;

    // unique to this chain for the life of the process (llama_sampler_chain_uid): graphs kept by a context are told
    // apart by it, not by the chain's address, which a chain freed then made again can take
    uint64_t uid = 0;
};

uint64_t llama_sampler_chain_uid(const llama_sampler * sampler);
uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
uint64_t llama_sampler_backend_shape_key(const llama_sampler * sampler);
// GGML_CUDA_HEAD_PRUNE: the head rows the backend chain reads (its k best), 0 if any
int32_t  llama_sampler_backend_head_k(const llama_sampler * sampler);
// the draw of all rows of logits in one node (ggml_draw), when the chain is top-k, then top-p, min-p and a temperature or none of them, then dist,
// all on a device that has the op; else null, and the chain is applied row by row
ggml_tensor * llama_sampler_backend_draw(const llama_sampler * sampler, ggml_context * ctx, ggml_tensor * logits);
void llama_sampler_backend_begin(llama_sampler * sampler);
// the next batch is a tree: depths[i] is the depth of its output i, and the output takes that draw of the generator, not
// draw i. The samples along any path then use the generator as a chain does; with a draw an output, a branch would take one
// that a later token takes again (accept() only counts the tokens kept)
void llama_sampler_backend_depths(llama_sampler * sampler, const std::vector<int32_t> & depths);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
