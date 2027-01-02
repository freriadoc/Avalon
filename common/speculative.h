#pragma once

#include "ggml-backend.h"

// DIAGNOSTIC (LLAMA_DFLASH_DUMP=1, the server sets it as the draft context's cb_eval): keeps the last DFlash noise pass's
// inp_noise_embd, l_out-N and result_norm
bool common_speculative_dflash_dump_cb(struct ggml_tensor * t, bool ask, void * user);

#include "llama.h"
#include "common.h"

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// Muse Glimmer 1.5's DFlash2 draft on an NVIDIA GPU that runs Q4_G tiles, one sequence: 23 drafts as a tree by default. To call
// before the contexts are created (their outputs are sized on draft.n_max)
void common_speculative_tree_default(common_params & params);

// the steps that time a step by the rows of its tree at load (common_speculative_draft_params::timed); 0: no tree here
int32_t common_speculative_timed_steps(const common_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple and draft-mtp sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // the server's warm-up at load: n_max drafts exactly (no length rule, no threshold), and the length rules learn
    // nothing from the step (its graphs are built and captured for the first time)
    bool fixed = false;

    // the server's timing of the steps at load, after the warm-up: a tree of the next size to time, no rule, no copy of the text
    bool timed = false;

    // set where the target can verify a tree (llama_batch_ext_set_parent): the drafter may then return one, the parent of
    // each token of result (its index there, a parent before its children, -1: id_last). Left empty: result is a chain
    std::vector<int32_t> * result_parent = nullptr;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// true if a drafter reads common_speculative_draft_params::prompt (the n-gram ones): the others draft without it, and the
// server does not copy the slot's whole context into it at each step (65k tokens: 39 us of the step's host path)
bool common_speculative_reads_prompt(common_speculative * spec);

// true if common_speculative_process() may be called as soon as the target's decode is queued, before the host waits
// for it (the ggml DFlash draft: it reads the target's features on the device behind an event; LLAMA_DFLASH_EARLY=0)
bool common_speculative_process_early(common_speculative * spec);

// the positions the draft reads: the target's last W only (every implementation a sliding window), 0 when it reads them all.
// A prompt's batch followed by W prompt tokens or more does not need common_speculative_process()
int32_t common_speculative_window(const common_speculative * spec);

// the batch is one that common_speculative_process() does not get (a prompt's batch followed by the draft's whole window): what
// the draft holds of its sequences is further back still, outside its window, and is dropped. Its memory takes consecutive
// positions only: kept, it refused the prompt's last batches after the hole
void common_speculative_skip(common_speculative * spec, const common_batch & batch);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
