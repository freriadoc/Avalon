#include "speculative.h"

#include "draft-tree.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by MTP)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"ngram-simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    // process() may be called right after the target's decode is queued, before the host waits for it
    // (common_speculative_process_early)
    virtual bool process_early() const { return false; }

    // the draft reads the target's last W positions only (common_speculative_window); 0: all of them, -1: none
    virtual int32_t window() const { return 0; }

    // rows of the sequence were left out of process(), all behind the window: what the draft holds of it goes (common_speculative_skip)
    virtual void skip(llama_seq_id /*seq_id*/) {}

    virtual int32_t timed_steps() const { return 0; }   // common_speculative_timed_steps

    // draft() reads the prompt's tokens (common_speculative_draft_params::prompt): the n-gram drafters and the copies of the text
    virtual bool reads_prompt() const { return false; }

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// LLAMA_SPEC_CONF_DEPTH="d0,d1,c": Strata's draft-length rule (spec/window_rule.hpp: the drafts kept while the product of
// their probabilities stays >= c, --draft-conf) beside our own, its threshold rising linearly from 0 at the context
// position d0 to c at d1 (tokens): our rule alone in a short context, Strata's added in a long one. Off by default
static double spec_conf_at(int64_t pos) {
    static const double * cfg = [] {
        static double v[3] = { 0.0, 0.0, 0.0 };
        if (const char * e = getenv("LLAMA_SPEC_CONF_DEPTH")) {
            if (sscanf(e, "%lf,%lf,%lf", &v[0], &v[1], &v[2]) != 3 || v[1] <= v[0]) {
                v[2] = 0.0;
            }
            LOG_INF("spec_conf_at: Strata's threshold beside our rule, 0 at %.0f to %.2f at %.0f tokens\n", v[0], v[2], v[1]);
        }
        return (const double *) v;
    }();
    if (cfg[2] <= 0.0 || pos <= cfg[0]) {
        return 0.0;
    }
    return pos >= cfg[1] ? cfg[2] : cfg[2] * (pos - cfg[0]) / (cfg[1] - cfg[0]);
}

// DFlash: block-diffusion drafting with a draft-side KV cache injection
// The variable draft length of the MTP draft (common_speculative_impl_draft_mtp, its comment says how and why) for a
// draft that computes its whole block in one pass (DFlash2): the block is paid for, only each token's verification is at
// stake. Draft j is kept while c_j >= R * dT_j, dT_j = s (G[j+1] - G[j]) + c m, c_j the product of the chances up to j
// (the selector's probability at its choice, binned as the MTP's, scaled by the request's obs / exp), R the request's
// tokens per ms; s and c by recursive least squares on (G[k], e) -> the step's duration, as the MTP's
struct draft_len_rule {
    static constexpr int KMAX = 16;
    static constexpr int WIN  = 16;
    double T[KMAX + 1];
    double scale = 1.0, cexp = 0.057;
    double P[2][2] = { { 5e-5, 0.0 }, { 0.0, 5e-7 } };
    uint64_t ce0 = 0, cl0 = 0;
    struct state {
        double c = 1.0, s = 1.0, R = 0.1;
        std::vector<float> ch;
        double obs = 0.0, exp = 0.0, tok = 0.0, ms = 0.0, m = 30.0;
        double win[WIN][6] = {};
        int    win_n = 0, win_h = 0;
        int64_t t_prev = 0;
    };
    std::vector<state> st;

    // The shape of the step measured once, then frozen (Muse Glimmer; Fred, 25 Dec.): it depends on the card (RDNA3: the mmvq
    // kernels up to 8 rows, then the MMQ tile of 16; Ampere: MMQ from 3 rows, flat up to 8). The first drafting steps of the
    // server take imposed lengths (a length learned on the steps a rule chooses is biased: 21 Nov.): 1, 2, 4, 7, 8 drafts then
    // 8, 7, 4, 2, 1, two steps kept at the first visit of a length and three at the second; the median of the five, a line
    // between two measured lengths, flat or rising beyond the last; nothing is measured afterwards. 39 steps. What the order
    // answers (RTX 3090, a log of every step):
    // - a new shape runs directly once, then captures its graph (5 to 230 ms more): its first two steps are dropped; the
    //   same two slow steps (+4 ms) come back for each shape when the context passes a multiple of 256 tokens (the graph's
    //   properties change) and a request's first step holds its prompt: at most two samples of a length, the median drops them;
    // - a step costs 1 to 2 ms less after a longer one (1 draft: 27.2 ms after 8, 29.3 after 1) and the service repeats its
    //   lengths: a length is measured after itself, the first step of a visit is dropped; the lengths in turn (1, 2, 4, 7, 8,
    //   1, ...) froze 1 draft 6.5 % under its cost in service, code -7 %;
    // - a server can run 5 to 9 % faster for its first seconds (one start in ten on a rented card): ended in the middle of
    //   one grouped pass, it bent the shape (1 draft -9 %, the others -1 to -3 %: prose -6 % for the server's life); the
    //   second visit, in the opposite order and with the majority of the samples, is the one that counts then.
    // The texts are unchanged: only the drafts' number is imposed. LLAMA_DFLASH_CALIB=0: off (the table); LLAMA_DFLASH_G: an
    // imposed shape, no measure; LLAMA_DFLASH_CALIB_LOG=1: the steps of the measure
    static constexpr int CAL_S = 5;       // samples a length: 2 at its first visit, 3 at its second
    bool   cal_on = false, cal_redo = false;
    int    cal_len[8] = {};
    int    cal_n = 0, cal_pos = 0, cal_forced = 0, cal_steps = 0;
    int    cal_cnt[8] = {};
    double cal_dt[8][CAL_S] = {};
    std::vector<std::pair<int, bool>> cal_sched;   // (index of the length, kept)
    std::string cal_log;
    void calib_init(int n_max) {
        static const int want[] = { 1, 2, 4, 7, 8 };
        cal_n = 0;
        for (int w : want) {
            if (w <= n_max && w <= KMAX) {
                cal_len[cal_n++] = w;
            }
        }
        if (cal_n > 0 && cal_len[cal_n - 1] < std::min(n_max, 8)) {
            cal_len[cal_n++] = std::min(n_max, 8);
        }
        cal_on = cal_n >= 2;
        cal_pos = cal_forced = cal_steps = 0;
        cal_redo = false;
        cal_sched.clear();
        for (int i = 0; i < cal_n; ++i) {
            cal_cnt[i] = 0;
            cal_sched.insert(cal_sched.end(), { { i, false }, { i, false }, { i, true }, { i, true } });
        }
        cal_sched.insert(cal_sched.end(), { { cal_n - 1, true }, { cal_n - 1, true }, { cal_n - 1, true } });
        for (int i = cal_n - 2; i >= 0; --i) {
            cal_sched.insert(cal_sched.end(), { { i, false }, { i, true }, { i, true }, { i, true } });
        }
    }
    // the length imposed on this step (0: none), of a block of n drafts of probabilities p
    int calib_len(int seq, const std::vector<float> & p, int n) {
        cal_forced = 0;
        if (!cal_on) {
            return 0;
        }
        const int f = std::min(cal_len[cal_sched[cal_pos].first], n);
        auto & a = st[seq];
        a.ch.clear();
        for (int j = 0; j < f && j < (int) p.size(); ++j) {
            a.ch.push_back(chance(p[j], j));
        }
        a.ch.resize(f, 1.0f);
        a.c = 1.0;
        cal_forced = f;
        return f;
    }
    // a step of the measure: its duration (0: unknown)
    void calib_step(int k, double dt, int n_accepted) {
        static const bool log_steps = getenv("LLAMA_DFLASH_CALIB_LOG") != nullptr;
        if (log_steps) {
            char b[48];
            snprintf(b, sizeof(b), " %d:%.2f/%d%s", k, dt, n_accepted, k != cal_len[cal_sched[cal_pos].first] || k != cal_forced || dt <= 0.0 ? "x" : "");
            cal_log += b;
        }
        const int ci = cal_sched[cal_pos].first;
        if (k != cal_len[ci] || k != cal_forced || dt <= 0.0) {
            cal_redo = true;    // a block shorter than the length wanted, or a request's first step: the next one follows another shape
            return;
        }
        if (cal_redo) {
            cal_redo = false;
            return;
        }
        ++cal_steps;
        if (cal_sched[cal_pos].second) {
            cal_dt[ci][cal_cnt[ci]++] = dt;
        }
        if (++cal_pos < (int) cal_sched.size()) {
            return;
        }
        double med[8];
        for (int i = 0; i < cal_n; ++i) {
            std::sort(cal_dt[i], cal_dt[i] + CAL_S);
            med[i] = cal_dt[i][CAL_S / 2];
        }
        for (int k2 = 0; k2 <= KMAX; ++k2) {
            int i = 0;
            while (i + 2 < cal_n && k2 > cal_len[i + 1]) {
                ++i;
            }
            const double slope = (med[i + 1] - med[i]) / (cal_len[i + 1] - cal_len[i]);
            T[k2] = k2 > cal_len[cal_n - 1] ? med[cal_n - 1] + std::max(0.0, slope)*(k2 - cal_len[cal_n - 1])
                                            : std::max(0.5*med[0], med[i] + slope*(k2 - cal_len[i]));
        }
        scale = 1.0;
        P[0][0] = 5e-5; P[0][1] = P[1][0] = 0.0; P[1][1] = 5e-7;
        cal_on = false;
        std::string sh;
        for (int i = 0; i < cal_n; ++i) {
            char b[48];
            snprintf(b, sizeof(b), "%s%d: %.2f", i ? ", " : "", cal_len[i], med[i]);
            sh += b;
        }
        LOG_INF("draft_len_rule: the step's shape measured over %d steps and frozen (drafts: ms) %s\n", cal_steps, sh.c_str());
        if (log_steps) {
            LOG_INF("draft_len_rule: steps of the measure (drafts:ms/accepted)%s\n", cal_log.c_str());
        }
    }

    // qwen4: the target is Qwen4-35B-A3B (qwen4exp), whose calibration is the default; otherwise the 24 Nov. one
    static bool & qwen4_cal() { static bool q = false; return q; }
    // look: the length chosen over the whole block (choose) instead of draft by draft (keep): for a step that is not
    // convex in the number of drafts (Muse Glimmer on RDNA3: +5 ms a draft from 5 to 7, then flat from 8 to 15, the tile of
    // 16 columns), where stopping at the first draft that does not pay misses the long windows
    bool look = false;
    void init(int n_seq, bool qwen4, bool glimmer = false, int n_max = 0) {
        qwen4_cal() = qwen4;
        // Muse Glimmer's rule: the choice over the whole block, on the shape of the step measured on the card (calib_init;
        // RTX 3090, imposed texts, same binary: code 97.8 -> 107.7 t/s, prose 64.9 -> 69.0, 8 mixed prompts 78.7 -> 85.2).
        // LLAMA_GLIMMER_RULE=0: the generic rule (the 24 Nov. shape, draft by draft)
        static const bool glimmer_rule = !getenv("LLAMA_GLIMMER_RULE") || atoi(getenv("LLAMA_GLIMMER_RULE")) != 0;
        glimmer = glimmer && glimmer_rule;
        LOG_INF("draft_len_rule: %s calibration\n", qwen4 ? "Qwen4-35B-A3B's (18 Dec.)" : glimmer ? "Muse Glimmer's (25 Dec.)" : "the 24 Nov.");
        st.assign(n_seq, state{});
        // LLAMA_DFLASH_LOOK=1 / 0: the choice over the whole block for any target / for none (default: Muse Glimmer only)
        look = getenv("LLAMA_DFLASH_LOOK") ? atoi(getenv("LLAMA_DFLASH_LOOK")) != 0 : glimmer;
        if (glimmer) {
            // no expert on the CPU: no CPU lines a draft from the first step (the backend's counts bring m to 0 after it)
            for (auto & a : st) {
                a.m = 0.0;
            }
        }
        // the step (ms) for 0 to 7 drafts at a fixed length, Qwen4-35B-A3B: ISTA's IQ3_XXS all on an RX 7900 XT under
        // HRX, the ggml drafter Q8_0 (18 Dec.; +12 % of the bare step a draft, the 24 Nov. shape counted +16 %). Only its
        // shape matters: s and c are fitted to the served step. Beyond 7 drafts, its last difference
        // Other targets (Qwen3.8): the 24 Nov. shape, 0 to 4 drafts, then +2.5 ms a draft
        static const double G0[] = { 7.07, 7.92, 8.77, 9.66, 10.41, 11.58, 12.73, 13.69 };
        static const double G0_38[] = { 12.70, 14.79, 16.88, 19.11, 21.58 };
        for (int k = 0; k <= KMAX; ++k) {
            T[k] = qwen4 ? (k <= 7 ? G0[k] : G0[7] + (G0[7] - G0[6])*(k - 7)) : (k <= 4 ? G0_38[k] : G0_38[4] + 2.5*(k - 4));
        }
        // LLAMA_DFLASH_G=<T0,T1,...>: another shape (ms for 0, 1, ... drafts, measured at a fixed length on the served
        // machine and model); beyond the last given, its last difference
        // Muse Glimmer 1.5 30B (INT4 as Q4_K, all on an RX 7900 XT, the ggml DFlash2 drafter, 25 Dec.): the step for 0 to 16
        // drafts at a fixed length; up to 7 drafts the mmvq kernels (8 columns), beyond the MMQ tile of 16 columns
        if (glimmer) {
            static const double G0_GL[] = { 31.7, 32.0, 33.3, 35.2, 38.5, 43.8, 47.9, 53.2, 53.3, 53.6, 53.9, 54.3, 54.4, 54.5, 54.6, 54.6, 54.6 };
            for (int k = 0; k <= KMAX; ++k) {
                T[k] = G0_GL[k];
            }
        }
        if (const char * g = getenv("LLAMA_DFLASH_G")) {
            int n = 0;
            for (const char * c = g; *c && n <= KMAX; ++n) {
                T[n] = atof(c);
                c = strchr(c, ',');
                if (!c) { ++n; break; }
                ++c;
            }
            for (int k = n; k <= KMAX; ++k) {
                T[k] = T[k - 1] + (n >= 2 ? T[n - 1] - T[n - 2] : 2.5);
            }
            LOG_INF("draft_len_rule: G from LLAMA_DFLASH_G: %d values, T[1] %.2f, T[7] %.2f ms\n", n, T[1], T[7]);
        } else if (glimmer && look && n_seq == 1 && (!getenv("LLAMA_DFLASH_CALIB") || atoi(getenv("LLAMA_DFLASH_CALIB")) != 0)) {
            calib_init(n_max);
            if (cal_on) {
                LOG_INF("draft_len_rule: the step's shape is measured on the first %d drafting steps (%d lengths imposed)\n",
                        cal_n * (CAL_S + 1), cal_n);
            }
        }
    }
    // acceptance by bin of the selector's probability, per draft position (1, 2, 3 and on): DFlash2's own, measured on
    // Qwen4-35B-A3B (ISTA's IQ3_XXS, the ggml drafter Q8_0 with the 65K list, 18 Dec.): windows of 7 fixed drafts on 4
    // short prompts (prose, code generation and rewriting), 1,300 to 1,700 a position, made non-decreasing. The table
    // measured on our hybrid IQ4_K served no better than this one (19 Dec.). LLAMA_DFLASH_CAL_FILE=<24 numbers>: another
    // table; LLAMA_DFLASH_CAL=0: the MTP's (pooled)
    static float chance(float p, int j) {
        static const float edge[] = { 0.3f,  0.5f,  0.7f,  0.8f,  0.9f,  0.95f, 0.99f };
        static const float mtp[]  = { 0.27f, 0.33f, 0.41f, 0.51f, 0.69f, 0.73f, 0.79f, 0.96f };
        static const float rate[3][8] = {
            { 0.11f, 0.28f, 0.47f, 0.52f, 0.70f, 0.71f, 0.94f, 0.98f },
            { 0.15f, 0.28f, 0.42f, 0.70f, 0.70f, 0.93f, 0.94f, 0.98f },
            { 0.13f, 0.29f, 0.44f, 0.59f, 0.69f, 0.71f, 0.92f, 0.97f },
        };
        // other targets (Qwen3.8): 1,942 windows of 4 fixed drafts (tg-bench, the essay and the code rewrite after 19k,
        // the ported drafter, the Q4_0 pack, 24 Nov.), made non-decreasing
        static const float rate_38[3][8] = {
            { 0.25f, 0.38f, 0.44f, 0.61f, 0.70f, 0.88f, 0.90f, 0.98f },
            { 0.14f, 0.37f, 0.46f, 0.55f, 0.55f, 0.65f, 0.81f, 0.96f },
            { 0.08f, 0.24f, 0.30f, 0.43f, 0.47f, 0.73f, 0.83f, 0.98f },
        };
        static const bool cal = !(getenv("LLAMA_DFLASH_CAL") && atoi(getenv("LLAMA_DFLASH_CAL")) == 0);
        // LLAMA_DFLASH_CAL_FILE=<24 numbers>: another table (positions 1, 2, 3 and on, 8 bins each)
        static const float * tab = [] {
            static float t[3][8];
            const char * f = getenv("LLAMA_DFLASH_CAL_FILE");
            FILE * fp = f ? fopen(f, "r") : nullptr;
            if (!fp) {
                return qwen4_cal() ? &rate[0][0] : &rate_38[0][0];
            }
            int n = 0;
            while (n < 24 && fscanf(fp, "%f", &t[n / 8][n % 8]) == 1) {
                ++n;
            }
            fclose(fp);
            GGML_ASSERT(n == 24 && "LLAMA_DFLASH_CAL_FILE: 24 numbers");
            LOG_INF("draft_len_rule: the acceptance table of %s\n", f);
            return (const float *) &t[0][0];
        }();
        int b = 0;
        while (b < 7 && p >= edge[b]) {
            ++b;
        }
        return cal ? tab[std::min(j, 2) * 8 + b] : mtp[b];
    }
    void begin(int seq) {
        auto & a = st[seq];
        a.c = 1.0;
        a.ch.clear();
        a.s = a.exp >= 0.5 ? std::min(1.5, std::max(0.5, a.obs / a.exp)) : 1.0;
        a.R = a.ms > 0.0 ? a.tok / a.ms : 0.1;
    }
    // draft j (0-based) of probability p: kept or not (the first always)
    bool keep(int seq, int j, float p) {
        auto & a = st[seq];
        const float  q  = chance(p, j);
        const double c  = a.c * std::min(1.0, a.s*q);
        const int    jj = std::min(j, KMAX - 2);
        const double verify_ms = std::max(0.1, scale*(T[jj + 1] - T[jj]) + cexp*a.m);
        if (j > 0 && c < a.R*verify_ms) {
            return false;
        }
        a.c = c;
        a.ch.push_back(q);
        return true;
    }
    // look: the number of drafts kept of a block of probabilities p (at least 1): the length L that maximises the expected
    // tokens minus the rate of the last steps times the step of L drafts (begin() first, as for keep)
    int choose(int seq, const std::vector<float> & p) {
        auto & a = st[seq];
        double c = 1.0, e = 1.0, best = -1e30;
        int    n = 0;
        std::vector<float> ch;
        for (int j = 0; j < (int) p.size() && j < KMAX; ++j) {
            const float q = chance(p[j], j);
            c *= std::min(1.0, a.s*q);
            e += c;
            ch.push_back(q);
            const double v = e - a.R*(scale*T[j + 1] + cexp*a.m*(j + 1));
            if (v > best) {
                best = v;
                n    = j + 1;
            }
        }
        ch.resize(n);
        a.ch = ch;
        a.c  = 1.0;
        return n;
    }
    void no_draft(int seq) {
        st[seq].ch.clear();
        st[seq].t_prev = 0;
    }
    void accept(int seq, int n_accepted) {
        auto & a = st[seq];
        const int k = (int) a.ch.size();
        if (k == 0) {
            a.t_prev = 0;
            return;
        }
        double c = 1.0, e = 0.0;
        for (float q : a.ch) {
            c *= q;
            e += c;
        }
        const int64_t t_now = ggml_time_us();
        const double dt = a.t_prev > 0 ? (t_now - a.t_prev) / 1000.0 : 0.0;
        uint64_t cr = 0, cev = 0, cl = 0;
        const bool has_cpu = llama_moe_cpu_counts(&cr, &cev, &cl);
        const double e_cpu = has_cpu ? (double) (cev - ce0) : 0.0;
        const double l = has_cpu ? (double) (cl - cl0) : 0.0;
        ce0 = cev; cl0 = cl;
        double w_tok = 0.0, w_ms = 0.0, w_l = 0.0, w_k = 0.0;
        if (cal_on) {
            // the measure: no fit of the scale on a shape that is not there yet; the rate from the real durations
            if (dt > 0.0) {
                w_tok = n_accepted + 1; w_ms = dt;
            }
            calib_step(k, dt, n_accepted);
        } else if (dt > 0.0) {
            const int    kk   = std::min(k, KMAX);
            const double x[2] = { T[kk], e_cpu };
            const double pred = scale*x[0] + cexp*x[1];
            const double obs  = std::min(1.5*pred, std::max(0.67*pred, dt));
            const double lambda = 0.995;
            const double Px[2]  = { P[0][0]*x[0] + P[0][1]*x[1], P[1][0]*x[0] + P[1][1]*x[1] };
            const double den    = lambda + x[0]*Px[0] + x[1]*Px[1];
            const double K[2]   = { Px[0]/den, Px[1]/den };
            const double err    = obs - pred;
            scale = std::min(1.5,   std::max(0.67, scale + K[0]*err));
            cexp  = std::min(0.150, std::max(0.020, cexp + K[1]*err));
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    P[i][j] = (P[i][j] - K[i]*Px[j]) / lambda;
                }
            }
            w_tok = n_accepted + 1; w_ms = obs;
            if (has_cpu) {
                w_l = l; w_k = k;
            }
        }
        double * w = a.win[a.win_h];
        w[0] = n_accepted; w[1] = e; w[2] = w_tok; w[3] = w_ms; w[4] = w_l; w[5] = w_k;
        a.win_h = (a.win_h + 1) % WIN;
        a.win_n = std::min(a.win_n + 1, WIN);
        double sum[6] = {};
        for (int i = 0; i < a.win_n; ++i) {
            for (int f = 0; f < 6; ++f) {
                sum[f] += a.win[i][f];
            }
        }
        a.obs = sum[0]; a.exp = sum[1]; a.tok = sum[2]; a.ms = sum[3];
        if (sum[5] > 0.0) {
            a.m = sum[4] / sum[5];
        }
        a.t_prev = t_now;
        a.ch.clear();
    }
};

// TEST LLAMA_DFLASH_RULE=citron (15 Dec.): Citron's draft length (lib/citron/dflash2.rb, AdaptiveWindow), for the
// comparison with draft_len_rule: until 12 rounds, the drafts before the first of probability < cutoff (0.35); then the
// count n (0 .. n_max) that maximizes E(tokens, n) / cost(n), E from hit rates per bin of p learned online ((hits + 6 p) /
// (seen + 6), decay 0.97), cost(n) the round's duration learned per n (EMA 0.2) seeded by a relative shape times a unit
struct citron_window {
    static constexpr double REL[8] = { 1.0, 1.20, 1.25, 1.31, 1.52, 1.72, 1.75, 1.69 };
    double hits[8] = {}, seen[8] = {}, cst[8] = { -1, -1, -1, -1, -1, -1, -1, -1 }, unit = -1.0;
    int rounds = 0, shortened = 0, lengthened = 0;
    std::vector<float> selected;
    int64_t t_start = 0;
    bool pending0 = false;
    double cutoff = 0.35;

    static int bucket(float p) { return std::min((int) (p*8), 7); }
    double cost(int n) const { return cst[n] >= 0.0 ? cst[n] : unit*REL[n]; }
    int choose(const std::vector<float> & conf) {
        int baseline = (int) conf.size();
        for (size_t i = 0; i < conf.size(); ++i) {
            if (conf[i] < cutoff) { baseline = (int) i; break; }
        }
        int count = baseline;
        if (rounds >= 12) {
            double survival = 1.0, expected = 1.0;
            double best = 1.0 / cost(0);
            count = 0;
            for (size_t i = 0; i < conf.size(); ++i) {
                const int b = bucket(conf[i]);
                survival *= (hits[b] + 6*conf[i]) / (seen[b] + 6);
                expected += survival;
                const double r = expected / cost((int) i + 1);
                if (r > best) { best = r; count = (int) i + 1; }
            }
        }
        shortened  += count < baseline;
        lengthened += count > baseline;
        selected.assign(conf.begin(), conf.begin() + count);
        return count;
    }
    void observe(int accepted, double ms) {
        const int n = (int) selected.size();
        const double u = ms / REL[n];
        unit = unit >= 0.0 ? 0.9*unit + 0.1*u : u;
        cst[n] = 0.8*cost(n) + 0.2*ms;
        ++rounds;
        for (int b = 0; b < 8; ++b) { hits[b] *= 0.97; seen[b] *= 0.97; }
        for (int i = 0; i < std::min(n, accepted + 1); ++i) {
            const int b = bucket(selected[i]);
            seen[b] += 1;
            hits[b] += i < accepted;
        }
        if (rounds % 100 == 0) {
            LOG_INF("citron_window: %d rounds, %d shorter, %d longer; cost %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f ms\n",
                    rounds, shortened, lengthened, cost(0), cost(1), cost(2), cost(3), cost(4), cost(5), cost(6), cost(7));
        }
    }
};

// LLAMA_DFLASH_PACK: the GPU drafter (ggml-cuda/dflash2.cu), made when the draft model is loaded
// (common_speculative_init_from_params), before the target's expert cache sizes itself on the free VRAM: the drafter's
// ~1 GiB is then left out of the cache as the weights are. The DFlash implementation, made later, takes it (g_df2_pre)
static ggml_backend_reg_t df2_reg() {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("ROCm");
    return reg ? reg : ggml_backend_reg_by_name("CUDA");
}

static void * df2_proc(const char * name) {
    ggml_backend_reg_t reg = df2_reg();
    return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

// LLAMA_DFLASH_PACK when the GPU backend has the drafter (not under HRX, nor without a CUDA / ROCm backend), null otherwise:
// the draft then stays the ggml one, on the card as -ngld asks
static const char * df2_pack_env() {
    const char * pack = getenv("LLAMA_DFLASH_PACK");
    if (!pack) {
        return nullptr;
    }
    static const bool has = df2_proc("ggml_backend_cuda_dflash2_init") != nullptr;
    if (!has) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            LOG_WRN("%s: LLAMA_DFLASH_PACK ignored: no GPU drafter in this backend or runtime (HRX), the ggml drafter instead\n", __func__);
        }
        return nullptr;
    }
    return pack;
}

// a token's row of a model's embedding table as floats
static bool df2_embd_row(const ggml_tensor * te, llama_token t, int64_t n_embd, std::vector<uint8_t> & row, float * out) {
    const size_t rb = te->nb[1];
    row.resize(rb);
    ggml_backend_tensor_get(te, row.data(), (size_t) t * rb, rb);
    if (te->type == GGML_TYPE_F32) {
        std::memcpy(out, row.data(), (size_t) n_embd * sizeof(float));
        return true;
    }
    const auto * tr = ggml_get_type_traits(te->type);
    if (!tr->to_float) {
        return false;
    }
    tr->to_float(row.data(), out, n_embd);
    return true;
}

static void * df2_native_create(const char * pack, const llama_model * model_tgt, const llama_model * model_dft) {
    typedef void * (*init_t)(int, const char *, const void *, int64_t, const int32_t *, int64_t, const float *, int, char *, size_t);
    auto init = (init_t) df2_proc("ggml_backend_cuda_dflash2_init");
    const ggml_tensor * head = llama_model_get_tensor_by_name(model_tgt, "output.weight");
    const ggml_tensor * d2t  = llama_model_get_tensor_by_name(model_dft, "d2t");
    const ggml_tensor * te   = llama_model_get_tensor_by_name(model_tgt, "token_embd.weight");
    if (!init || !head || head->type != GGML_TYPE_Q8_0 || !d2t || d2t->type != GGML_TYPE_I64 || !te) {
        LOG_ERR("%s: LLAMA_DFLASH_PACK: needs the GPU backend's drafter, the target's Q8_0 head and token table, a draft with a d2t "
                "(a reduced vocabulary, frspec-sidecar.py)\n", __func__);
        return nullptr;
    }
    std::vector<int64_t> v64(ggml_nelements(d2t));
    ggml_backend_tensor_get(d2t, v64.data(), 0, ggml_nbytes(d2t));
    std::vector<int32_t> vocab(v64.begin(), v64.end());
    const int64_t n_embd = llama_model_n_embd(model_tgt);
    std::vector<float>   mask(n_embd);
    std::vector<uint8_t> row;
    if (!df2_embd_row(te, llama_vocab_mask(llama_model_get_vocab(model_dft)), n_embd, row, mask.data())) {
        LOG_ERR("%s: LLAMA_DFLASH_PACK: the target's token table cannot be read as floats\n", __func__);
        return nullptr;
    }
    // the draft vocabulary's rows of the head, read through the backend: GGML_CUDA_HEAD_PRUNE rewrites the head in place as bit
    // planes, and only ggml_backend_tensor_get gives its Q8_0 rows back
    const size_t rb = head->nb[1];
    std::vector<uint8_t> head_rows(vocab.size() * rb), part;
    std::vector<std::vector<size_t>> by_part((head->ne[1] + 4095) / 4096);
    for (size_t i = 0; i < vocab.size(); ++i) {
        if (vocab[i] < 0 || vocab[i] >= head->ne[1]) {
            LOG_ERR("%s: LLAMA_DFLASH_PACK: token %d of the draft's vocabulary is not in the target's head\n", __func__, vocab[i]);
            return nullptr;
        }
        by_part[vocab[i] / 4096].push_back(i);
    }
    for (size_t k = 0; k < by_part.size(); ++k) {
        if (by_part[k].empty()) {
            continue;
        }
        part.resize((size_t) std::min<int64_t>(4096, head->ne[1] - (int64_t) k * 4096) * rb);
        ggml_backend_tensor_get(head, part.data(), k * 4096 * rb, part.size());
        for (const size_t i : by_part[k]) {
            std::memcpy(head_rows.data() + i * rb, part.data() + (vocab[i] - k * 4096) * rb, rb);
        }
    }
    char err[512] = {};
    // the block's rows attend causally among themselves when the drafter says so (Qwen4's: dflash.attention.causal)
    char cbuf[16] = {};
    const int causal = llama_model_meta_val_str(model_dft, "dflash.attention.causal", cbuf, sizeof(cbuf)) >= 0 && strcmp(cbuf, "true") == 0;
    void * d = init(0, pack, head_rows.data(), (int64_t) rb, vocab.data(), (int64_t) vocab.size(), mask.data(), causal, err, sizeof(err));
    if (!d) {
        LOG_ERR("%s: LLAMA_DFLASH_PACK: %s\n", __func__, err);
    }
    return d;
}

static void * g_df2_pre = nullptr;

// DIAGNOSTIC LLAMA_DFLASH_NO_TAPS=1: the target extracts no tap (the GPU drafter's rows are zeros, its drafts worthless): what
// the extraction costs the target's prompt
static bool df2_no_taps() {
    static const bool v = getenv("LLAMA_DFLASH_NO_TAPS") && atoi(getenv("LLAMA_DFLASH_NO_TAPS")) != 0;
    return v;
}

static std::map<std::string, std::vector<float>> g_df2_dump;   // the last noise pass's tensors, [rows][n_embd]

bool common_speculative_dflash_dump_cb(struct ggml_tensor * t, bool ask, void * /*user*/) {
    const char * n = t->name;
    const bool want = strcmp(n, "inp_noise_embd") == 0 || strcmp(n, "result_norm") == 0 || strncmp(n, "l_out-", 6) == 0;
    if (ask) {
        return want;
    }
    if (want && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
        auto & v = g_df2_dump[n];
        v.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    }
    return true;
}

struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection
    // LLAMA_DFLASH_ADAPT=0: the whole block always (n_max drafts); otherwise the MTP's variable length (draft_len_rule)
    bool           adapt_on = false;
    draft_len_rule adapt;
    bool           citron_on = false;   // TEST LLAMA_DFLASH_RULE=citron
    // LLAMA_DFLASH_TREE=n: n drafts as a tree over the block's places, where the target can verify one (common/draft-tree.h)
    // draft.n_copy, 0: no copies
    int            copy_n = 0;
    std::vector<common_draft_copy> copies;   // by sequence
    bool reads_prompt() const override { return copy_n > 0; }
    int            tree_n = 0;   // draft.n_tree (common_speculative_tree_default)
    // LLAMA_DFLASH_TREE_GAIN: tokens that 8 drafts past the 15th must promise to be taken (common_draft_tree::build). By default 0: always tree_n (0.22 and 0.3 were slower than 31 fixed)
    float          tree_gain = getenv("LLAMA_DFLASH_TREE_GAIN") ? (float) atof(getenv("LLAMA_DFLASH_TREE_GAIN")) : 0.0f;
    // LLAMA_DFLASH_TREE_DEEP: ns that a token of history adds to a step for one unit of rows of the tree (common_draft_tree::worth); 0: always tree_n. RTX 3090,
    // 24 rows behind 214k tokens: 6.5 ms of global attention. Below 12k tokens the whole tree (one of variable size loses 0.6 % there, 31 Dec.)
    float          tree_deep = (getenv("LLAMA_DFLASH_TREE_DEEP") ? (float) atof(getenv("LLAMA_DFLASH_TREE_DEEP")) : 15.3f)*1e-6f;
    // What a step takes by fours of rows of its tree, on this machine: timed at load by the server, then fixed. TIMED steps of each size,
    // the last two kept (a new shape's graphs are captured in the first two; after them a step repeats to 0.1 ms), once with greedy
    // samplers and once with drawn tokens, which cost more a row. A table goes stale with each kernel made faster: QEngine's, ~1.2 ms
    // above our steps, kept 13 drafts behind 240k tokens where 11 were faster. LLAMA_DFLASH_TREE_TIMED=0: the table
    static constexpr int TIMED = 4;
    struct timed_step {
        bool    known = false;
        float   ms[8] = {};
        int     seen[8] = {};
        int     next = 0, last = -1;
        int64_t t0 = 0;
    } timed[2];   // greedy, drawn
    int  timed_sizes() const { return std::min((tree_n + 1) / 4, 8); }
    int32_t timed_steps() const override {
        static const bool on = !getenv("LLAMA_DFLASH_TREE_TIMED") || atoi(getenv("LLAMA_DFLASH_TREE_TIMED")) != 0;
        return on && tree_n > 0 && tree_deep > 0.0f ? timed_sizes() * TIMED + 1 : 0;
    }
    int timed_size(timed_step & s, const char * how) {   // the drafts of the next step to time; the time since the last call is that of the step before
        const int64_t t = ggml_time_us();
        if (s.last >= 0 && ++s.seen[s.last] > TIMED - 2) {
            s.ms[s.last] += (t - s.t0) * 1e-3f / 2;
        }
        const int n = timed_sizes();
        if (s.next == n * TIMED) {
            s.known = std::all_of(s.seen, s.seen + n, [](int k) { return k == TIMED; });   // a tree short of its size: the table stays
            std::string text;
            for (int i = 0; i < n; ++i) {
                text += string_format(" %.2f", s.ms[i]);
            }
            LOG_INF("%s: a step by fours of rows of its tree, %s:%s ms%s\n", __func__, how, text.c_str(), s.known ? "" : " (incomplete, not used)");
        }
        s.t0   = t;
        s.last = -1;
        return 4 * (s.next++ / TIMED % n) + 3;
    }
    int            tree_from = getenv("LLAMA_DFLASH_TREE_FROM") ? atoi(getenv("LLAMA_DFLASH_TREE_FROM")) : 12000;   // the history from which it applies
    std::vector<char> fixed_last;      // the sequence's last draft was a fixed one (the server's warm-up)
    citron_window  cw;
    double         conf = 0.0;   // LLAMA_DFLASH_CONF: Strata's rule alone (our rule off)

    // LLAMA_DFLASH_PACK=<a Strata DF2P pack>: the round on the GPU, Strata's drafter (ggml-cuda/dflash2.cu, found through
    // ggml_backend_reg_get_proc_address): one graph holds the context update (the newly committed rows) and the block. ctx_dft
    // is not run. The ring holds committed rows only: a prompt's rows go in at once (but its last, held for the first round),
    // a verification's accepted rows with the next round (read on the target's device). One sequence
    struct native_t {
        void * d = nullptr;
        void (*free_)(void *) = nullptr;
        void (*reset)(void *) = nullptr;
        void (*set_max)(void *, int) = nullptr;
        bool (*ctx_host)(void *, const float *, int64_t, int64_t) = nullptr;
        bool (*draft)(void *, const float * const *, int, int64_t, const float *, int, int64_t, int32_t, const float *, int32_t *, float *) = nullptr;
        const ggml_tensor * tok_embd = nullptr;
        std::vector<uint8_t> row;
        std::vector<float>   embd;
        int64_t pend_pos0 = -1;    // committed rows not in the ring yet: positions pend_pos0 ..., pend_n of them
        int     pend_n    = 0;
        bool    pend_dev  = false; // in the target's last decode, on its device (else pend_host)
        std::vector<float> pend_host;
        std::vector<float> taps_buf;
        int64_t ring_hi   = 0;     // one past the highest position committed into the ring
        // LLAMA_DFLASH_STATS=<file>: a line a verified window: its drafts' count, how many were accepted, their probabilities
        FILE * stat_f = nullptr;
        std::vector<float> stat_p;
    } nat;

    // a token's row of the target's embedding table, as floats
    bool nat_embd(llama_token t, float * out) {
        return df2_embd_row(nat.tok_embd, t, n_embd_tgt, nat.row, out);
    }

    // the taps of batch rows [r0, r1) from the target's host buffers (they hold the batch's rows from row_first on)
    void nat_gather_host(int32_t r0, int32_t r1, int32_t row_first, std::vector<float> & out) {
        auto * ctx_tgt = this->params.ctx_tgt;
        const size_t tn = (size_t) target_layer_ids_n * n_embd_tgt;
        out.resize((size_t) (r1 - r0) * tn);
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = df2_no_taps() ? nullptr : llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
            if (!layer) {   // LLAMA_DFLASH_NO_TAPS (diagnostic): zeros
                for (int32_t r = r0; r < r1; ++r) {
                    std::memset(out.data() + (size_t) (r - r0) * tn + (size_t) k * n_embd_tgt, 0, (size_t) n_embd_tgt * sizeof(float));
                }
                continue;
            }
            for (int32_t r = r0; r < r1; ++r) {
                std::memcpy(out.data() + (size_t) (r - r0) * tn + (size_t) k * n_embd_tgt, layer + (size_t) (r - row_first) * n_embd_tgt,
                            (size_t) n_embd_tgt * sizeof(float));
            }
        }
    }

    void nat_init(const char * pack, const llama_model * model_tgt, const llama_model * model_dft) {
        nat.free_    = (void (*)(void *)) df2_proc("ggml_backend_cuda_dflash2_free");
        nat.reset    = (void (*)(void *)) df2_proc("ggml_backend_cuda_dflash2_reset");
        nat.set_max  = (void (*)(void *, int)) df2_proc("ggml_backend_cuda_dflash2_set_max_drafts");
        nat.ctx_host = (bool (*)(void *, const float *, int64_t, int64_t)) df2_proc("ggml_backend_cuda_dflash2_context_host");
        nat.draft    = (decltype(nat.draft)) df2_proc("ggml_backend_cuda_dflash2_draft");
        nat.tok_embd = llama_model_get_tensor_by_name(model_tgt, "token_embd.weight");
        if (!nat.draft || !nat.tok_embd) {
            return;
        }
        if (g_df2_pre) {
            nat.d = g_df2_pre;
            g_df2_pre = nullptr;
        } else {
            nat.d = df2_native_create(pack, model_tgt, model_dft);
        }
        if (!nat.d) {
            return;
        }
        nat.set_max(nat.d, this->params.n_max);
        LOG_INF("%s: - the round on the GPU (Strata's DFlash2 drafter, %s), up to %d drafts\n", __func__, pack, this->params.n_max);
    }

    bool nat_process(const common_batch & b) {
        auto * ctx_tgt = this->params.ctx_tgt;
        const int32_t n = b.size();
        if (n <= 0 || !b.has_token()) {
            return true;
        }
        const llama_pos p0 = b.tokens[0].pos[0];
        if (p0 < nat.ring_hi) {
            // a batch below what the ring holds: a new request or a rewind, every ring slot stale (a verification after a
            // rejection starts at its anchor, which the ring does not hold yet: not a rewind)
            nat.reset(nat.d);
            nat.pend_n = 0;
            nat.pend_pos0 = -1;
            nat.ring_hi = 0;
        }
        // rows still held on the host (a prompt's last, no round since): into the ring first
        if (nat.pend_n > 0 && !nat.pend_dev && nat.pend_pos0 + nat.pend_n <= p0) {
            nat.ctx_host(nat.d, nat.pend_host.data(), nat.pend_n, nat.pend_pos0);
            nat.ring_hi = std::max<int64_t>(nat.ring_hi, nat.pend_pos0 + nat.pend_n);
        }
        nat.pend_n = 0;
        const int32_t row_first = llama_get_embeddings_layer_inp_first(ctx_tgt);
        int64_t dev_row0 = 0, dev_rows = 0;
        // DIAGNOSTIC LLAMA_DFLASH_NAT_HOST=1: a verification's rows from the target's host copy, not its device rows
        static const bool host_only = getenv("LLAMA_DFLASH_NAT_HOST") && atoi(getenv("LLAMA_DFLASH_NAT_HOST")) != 0;
        if (host_only && n <= 8) {
            nat_gather_host(0, n, row_first, nat.pend_host);
            nat.pend_pos0 = p0;
            nat.pend_n    = n;
            nat.pend_dev  = false;
            return true;
        }
        const bool dev = n <= 8 && llama_get_layer_inp_dev(ctx_tgt, (uint32_t) target_layer_ids[0], &dev_row0, &dev_rows) && dev_row0 == 0 &&
                         dev_rows == n;
        if (dev) {
            // a verification: its rows are committed by the next round, those it accepted
            nat.pend_pos0 = p0;
            nat.pend_n    = n;
            nat.pend_dev  = true;
            return true;
        }
        // DIAGNOSTIC / TRAINING DATA LLAMA_DFLASH_CAPTURE=<file> (with LLAMA_DFLASH_TAIL=0): each prompt batch's tokens and
        // taps appended: int32 n, int32 pos0, int32 tokens[n], fp16 taps[n][n_taps x n_embd] (the rows the host holds)
        static const char * cap_path = getenv("LLAMA_DFLASH_CAPTURE");
        if (cap_path && n > 8) {
            static FILE * cf = fopen(cap_path, "ab");
            const int32_t a0 = std::max<int32_t>(0, row_first);
            const int32_t m  = n - a0;
            std::vector<float> rows;
            nat_gather_host(a0, n, row_first, rows);
            std::vector<ggml_fp16_t> h(rows.size());
            ggml_fp32_to_fp16_row(rows.data(), h.data(), (int64_t) rows.size());
            std::vector<int32_t> toks(m);
            for (int32_t i = 0; i < m; ++i) {
                toks[i] = b.tokens[a0 + i].id;
            }
            const int32_t hdr[2] = { m, (int32_t) b.tokens[a0].pos[0] };
            fwrite(hdr, sizeof(int32_t), 2, cf);
            fwrite(toks.data(), sizeof(int32_t), m, cf);
            fwrite(h.data(), sizeof(ggml_fp16_t), h.size(), cf);
            fflush(cf);
        }
        // a prompt's rows (its tail) into the ring, but the last: the first round's context row (LLAMA_DFLASH_NO_TAPS: none)
        const int32_t a = df2_no_taps() ? n - 1 : std::max<int32_t>(0, row_first);
        if (n - 1 > a) {
            // DIAGNOSTIC LLAMA_DFLASH_NAT_TIMING=1: the gathering of the prompt's tail taps on the host
            static const bool tm = getenv("LLAMA_DFLASH_NAT_TIMING") && atoi(getenv("LLAMA_DFLASH_NAT_TIMING")) != 0;
            const int64_t t0 = ggml_time_us();
            nat_gather_host(a, n - 1, row_first, nat.taps_buf);
            if (tm) {
                LOG_INF("dflash2 timing: gather %d rows: %.1f ms\n", n - 1 - a, (ggml_time_us() - t0) / 1e3);
            }
            nat.ctx_host(nat.d, nat.taps_buf.data(), n - 1 - a, b.tokens[a].pos[0]);
            nat.ring_hi = std::max<int64_t>(nat.ring_hi, (int64_t) b.tokens[n - 2].pos[0] + 1);
        }
        nat_gather_host(n - 1, n, row_first, nat.pend_host);
        nat.pend_pos0 = b.tokens[n - 1].pos[0];
        nat.pend_n    = 1;
        nat.pend_dev  = false;
        return true;
    }

    void nat_draft(common_speculative_draft_params_vec & dparams) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto & dp = dparams[0];
        if (!dp.drafting) {
            return;
        }
        auto & result = *dp.result;
        const int64_t apos  = dp.pos0;
        const int     n_new = (int) (apos - nat.pend_pos0);
        if (nat.pend_pos0 < 0 || n_new < 1 || n_new > 8 || n_new > nat.pend_n) {
            if (adapt_on) {
                adapt.no_draft(0);
            }
            return;
        }
        nat.embd.resize(n_embd_tgt);
        if (!nat_embd(dp.id_last, nat.embd.data())) {
            return;
        }
        int32_t drafts[7] = {};
        float   probs[7]  = {};
        bool ok;
        if (nat.pend_dev) {
            const float * layers[8] = {};
            for (uint32_t k = 0; k < target_layer_ids_n && k < 8; ++k) {
                layers[k] = llama_get_layer_inp_dev(ctx_tgt, (uint32_t) target_layer_ids[k], nullptr, nullptr);
            }
            ok = nat.draft(nat.d, layers, (int) target_layer_ids_n, 0, nullptr, n_new, nat.pend_pos0, dp.id_last, nat.embd.data(), drafts, probs);
        } else {
            ok = nat.draft(nat.d, nullptr, 0, 0, nat.pend_host.data(), n_new, nat.pend_pos0, dp.id_last, nat.embd.data(), drafts, probs);
        }
        if (ok) {
            nat.ring_hi = std::max<int64_t>(nat.ring_hi, nat.pend_pos0 + n_new);   // committed into the ring by the round
        }
        nat.pend_n    = 0;
        nat.pend_pos0 = -1;
        if (!ok) {
            return;
        }
        if (adapt_on) {
            adapt.begin(0);
        }
        nat.stat_p.clear();
        double conf_chain = 1.0;
        const double conf_j = std::max(conf, spec_conf_at(apos));
        for (int j = 0; j < this->params.n_max && j < 7; ++j) {
            // LLAMA_DFLASH_CONF=<c>: Strata's rule (spec/window_rule.hpp, --draft-conf): the drafts kept while the product
            // of their probabilities stays >= c, none if the first is below it (alone: our rule off); by depth
            // (spec_conf_at) beside our rule
            if (conf_j > 0.0 && (conf_chain *= probs[j]) < conf_j) {
                break;
            }
            if (adapt_on && !adapt.keep(0, j, probs[j])) {
                break;
            }
            result.push_back(drafts[j]);
            nat.stat_p.push_back(probs[j]);
        }
        if (result.size() < (size_t) this->params.n_min) {
            result.clear();
        }
        if (adapt_on && result.empty()) {
            adapt.no_draft(0);
        }
    }

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    bool    is_dflash2     = false;
    bool    is_mrope       = false;
    int32_t selector_top_k = 0;

    // draft-dspark: the draft carries a Markov head and uses an anchor-first block layout
    const bool is_dspark;

    // dspark speculators
    bool sample_from_anchor = true;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
        , is_dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        selector_top_k = llama_model_dflash_selector_top_k(model_dft);
        is_dflash2     = selector_top_k > 0;
        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        if (is_dspark && this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u, sample_from_anchor=%s\n", __func__,
                block_size, mask_token_id, target_layer_ids_n, sample_from_anchor ? "true" : "false");

        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most
        // block_size-1 draft tokens, anchor-first DSpark yields a full block_size draft tokens
        const int32_t n_draft_max = is_dspark && sample_from_anchor ? block_size : block_size - 1;
        tree_n = this->params.n_tree;
        const int32_t copy_most = std::min(this->params.n_max, this->params.n_copy);   // before n_max is cut to the block's places
        const int32_t n_tree = !is_dspark ? std::min(this->params.n_max, tree_n) : 0;   // a tree may hold more drafts than the block has places
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        copy_n = n_tree > 0 && copy_most > n_tree ? copy_most : 0;   // behind a chain: common_speculative_impl_copy
        copies.resize(copy_n ? n_seq : 0);
        this->n_max = std::max({ this->params.n_max, n_tree, copy_n });

        {
            const char * ad = getenv("LLAMA_DFLASH_ADAPT");
            const char * cf = getenv("LLAMA_DFLASH_CONF");
            conf = cf ? atof(cf) : 0.0;
            adapt_on = (!ad || atoi(ad) != 0) && this->params.n_max >= 2 && conf <= 0.0;
            const char * rl = getenv("LLAMA_DFLASH_RULE");
            if (rl && strcmp(rl, "citron") == 0 && adapt_on && n_seq == 1 && this->params.n_max <= 7) {
                adapt_on  = false;
                citron_on = true;
                if (const char * cc = getenv("LLAMA_DFLASH_CITRON_CUTOFF")) {
                    cw.cutoff = atof(cc);
                }
                LOG_INF("%s: - draft length by Citron's rule (adaptive window, cutoff %.2f), up to %d drafts\n", __func__,
                        cw.cutoff, this->params.n_max);
            }
            if (conf > 0.0) {
                LOG_INF("%s: - draft length by Strata's rule: the product of the drafts' probabilities >= %.2f, up to %d drafts\n",
                        __func__, conf, this->params.n_max);
            }
            if (adapt_on) {
                char arch[32] = {};
                const llama_model * mt = this->params.ctx_tgt ? llama_get_model(this->params.ctx_tgt) : nullptr;
                const bool qwen4 = mt && llama_model_meta_val_str(mt, "general.architecture", arch, sizeof(arch)) > 0 &&
                                   strcmp(arch, "qwen4exp") == 0 && llama_model_n_layer(mt) == 40;
                adapt.init(n_seq, qwen4, strcmp(arch, "muse-glimmer") == 0, this->params.n_max);
                LOG_INF("%s: - variable draft length (the MTP's rule), up to %d drafts\n", __func__, this->params.n_max);
            }
        }

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        // embd batches on an M-RoPE draft carry 4 position rows per token
        is_mrope = llama_model_rope_type(model_dft) == LLAMA_ROPE_TYPE_MROPE;

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && !is_dflash2) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings (DIAGNOSTIC LLAMA_DFLASH_NO_TAPS=1: off, the drafts
        // then worthless, to measure what the extraction costs the target)
        for (uint32_t k = 0; k < target_layer_ids_n && !df2_no_taps(); ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }
        // a draft whose every layer attends over a sliding window of W positions reads the features of the last W
        // positions only: the target extracts and sends just those (a prompt's other rows were 51 KB a token device ->
        // host -> device, and 1.6 GiB of the target's compute buffer at -ub 32768); LLAMA_DFLASH_TAIL=0 sends them all
        {
            static const bool tail_on = !(getenv("LLAMA_DFLASH_TAIL") && atoi(getenv("LLAMA_DFLASH_TAIL")) == 0);
            const int32_t window = llama_model_swa_window_all(model_dft);
            n_window = window;
            if (tail_on && window > 0) {
                llama_set_embeddings_layer_inp_tail(ctx_tgt, (uint32_t) window);
                LOG_INF("%s: - the target's features of the last %d positions only (the draft's sliding window)\n",
                        __func__, window);
            }
        }

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits.
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ !is_dflash2);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise

        if (const char * pack = df2_pack_env()) {
            if (is_dflash2 && n_seq == 1) {
                nat_init(pack, model_tgt, model_dft);
            } else {
                LOG_WRN("%s: LLAMA_DFLASH_PACK: a DFlash2 draft and one sequence only\n", __func__);
            }
        }
    }

    ~common_speculative_impl_draft_dflash() override {
        if (nat.d && nat.free_) {
            nat.free_(nat.d);
            nat.d = nullptr;
        }
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (copy_n) {
            copies[seq_id].begin();
        }
        if (citron_on) {   // Citron makes its AdaptiveWindow anew for each generation
            const double cut = cw.cutoff;
            cw = citron_window{};
            cw.cutoff = cut;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0 || nat.d) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool dev_only_set = false;   // llama_set_embeddings_layer_inp_dev_only decided (process)

    int32_t n_window = 0;

    int32_t window() const override { return nat.d ? 0 : n_window; }

    void skip(llama_seq_id seq_id) override {
        auto * mem = nat.d || seq_id < 0 || seq_id >= (llama_seq_id) n_seq ? nullptr : llama_get_memory(params.ctx_dft);
        if (mem && llama_memory_seq_pos_max(mem, seq_id) >= 0) {
            llama_memory_seq_rm(mem, seq_id, -1, -1);
        }
    }

    bool process_early() const override {
        // the ggml drafter only (the GPU drafter's own path reads the target's rows on the host)
        static const bool early = !getenv("LLAMA_DFLASH_EARLY") || atoi(getenv("LLAMA_DFLASH_EARLY")) != 0;
        static const bool cmp   = getenv("LLAMA_DFLASH_CMP") && atoi(getenv("LLAMA_DFLASH_CMP")) != 0;
        return early && !nat.d && !cmp;
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }
        // LLAMA_DFLASH_CMP=1 (diagnostic): the llama.cpp draft runs beside the GPU drafter, their drafts compared
        static const bool cmp = getenv("LLAMA_DFLASH_CMP") && atoi(getenv("LLAMA_DFLASH_CMP")) != 0;
        if (nat.d) {
            const bool ok = nat_process(batch_in);
            if (!cmp) {
                return ok;
            }
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        // from now on, a target batch of one ubatch leaves its rows on the device: this path reads them there (the ggml
        // drafter, the device path on, no diagnostic reading them on the host)
        if (!dev_only_set) {
            static const bool embd_copy_ = getenv("LLAMA_DFLASH_EMBD_COPY") && atoi(getenv("LLAMA_DFLASH_EMBD_COPY")) != 0;
            static const bool cmp_       = getenv("LLAMA_DFLASH_CMP") && atoi(getenv("LLAMA_DFLASH_CMP")) != 0;
            const bool dev_on_ = !(getenv("LLAMA_DFLASH_DEV") && atoi(getenv("LLAMA_DFLASH_DEV")) == 0);
            llama_set_embeddings_layer_inp_dev_only(this->params.ctx_tgt, dev_on_ && !embd_copy_ && !cmp_ && !nat.d &&
                    !getenv("LLAMA_DFLASH_CAPTURE") && !df2_no_taps());
            dev_only_set = true;
        }
        // the target's host buffers hold the batch's rows from row_first on (its tail, the draft's sliding window)
        const int32_t row_first = llama_get_embeddings_layer_inp_first(ctx_tgt);
        // LLAMA_DFLASH_DEV=0: the features through the host even when the target left them on the device
        static const bool dev_on = !(getenv("LLAMA_DFLASH_DEV") && atoi(getenv("LLAMA_DFLASH_DEV")) == 0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            // the rows before the tail are not held: outside the draft's window at the end of the batch
            i_batch_beg[seq_id] = std::max(i_batch_beg[seq_id], row_first);
            if (i_batch_beg[seq_id] > i_batch_end[seq_id]) {
                continue;
            }
            // nor are the rows of a batch of one ubatch read past the draft's sliding window: a draft starts after its last one
            // (one pass of 1.5 ms for each 1 024 rows on a RTX 3090). Not when positions repeat in the tail (an image).
            // LLAMA_SPEC_BATCH_TAIL=0: every row
            {
                static const bool tail_on = !(getenv("LLAMA_SPEC_BATCH_TAIL") && atoi(getenv("LLAMA_SPEC_BATCH_TAIL")) == 0);
                const int32_t end = i_batch_end[seq_id], beg = end + 1 - n_window;
                if (tail_on && n_window > 0 && beg > i_batch_beg[seq_id] &&
                        batch_in.tokens[end].pos[0] - batch_in.tokens[beg].pos[0] >= n_window - 1) {
                    i_batch_beg[seq_id] = beg;
                    skip(seq_id);   // a hole in front of the tail: the positions held, further back, are outside the window too
                }
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                // the target's rows still on its device (a verification, a prompt of one ubatch): the draft's decode
                // copies them there (llama_set_dflash_feat_from), the batch's rows are placeholders
                const bool dev = dev_on && llama_set_dflash_feat_from(ctx_dft, ctx_tgt, target_layer_ids,
                        target_layer_ids_n, i_batch_beg[seq_id] + offset, n_chunk);
                // on the device the rows are placeholders, nothing copied (llama_embd_placeholder; before, 40 KiB a row
                // copied three times on the host between the verification and the injection; LLAMA_DFLASH_EMBD_COPY=1)
                static const bool embd_copy = getenv("LLAMA_DFLASH_EMBD_COPY") && atoi(getenv("LLAMA_DFLASH_EMBD_COPY")) != 0;
                const bool placeholder = dev && !embd_copy;
                if (!placeholder) {
                    features_buf.resize((size_t) n_chunk * n_embd_enc);
                }
                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                // DIAGNOSTIC LLAMA_DFLASH_NO_TAPS=1: nothing extracted, the features are zeros (the drafts worthless)
                if (!dev && df2_no_taps()) {
                    std::fill(features_buf.begin(), features_buf.end(), 0.0f);
                }
                for (uint32_t k = 0; !dev && !df2_no_taps() && k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i - row_first) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ placeholder ? llama_embd_placeholder() : features_buf.data() + (size_t) i * n_embd_enc,
                            1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                    // the rows of a tree keep their parents: the draft's memory then drops the same rows as the target's
                    const int32_t up = batch_in.tokens[i_batch_beg[seq_id] + offset + i].parent - i_batch_beg[seq_id] - offset;
                    if (batch_in.tokens[i_batch_beg[seq_id] + offset + i].parent >= 0) {
                        GGML_ASSERT(up >= 0 && "a tree is injected whole");
                        batch_inject.tokens.back().parent = up;
                    }
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        if (citron_on) {
            const int64_t t = ggml_time_us();
            if (cw.pending0 && cw.t_start > 0) {   // a round of no draft: from its draft's start to this one's
                cw.observe(0, (t - cw.t_start) / 1000.0);
            }
            cw.pending0 = false;
            cw.t_start  = t;
        }
        static const bool cmp = getenv("LLAMA_DFLASH_CMP") && atoi(getenv("LLAMA_DFLASH_CMP")) != 0;
        if (nat.d && cmp) {
            // the llama.cpp draft first (into a copy), then the GPU drafter's: their prefix in common
            auto & dp = dparams[0];
            llama_tokens mine;
            llama_tokens * keep = dp.result;
            dp.result = &mine;
            const bool ad = adapt_on;
            adapt_on = false;
            draft_ref(dparams);
            dp.result = keep;
            adapt_on = ad;
            // the llama.cpp draft's candidates at the first position (its lattice row 1: 16 ids, then the scores)
            std::vector<int32_t> cand_ref;
            if (const float * lat = llama_get_embeddings_nextn(params.ctx_dft)) {
                for (int j = 0; j < selector_top_k; ++j) {
                    cand_ref.push_back((int32_t) lat[(size_t) 1 * n_embd_dec + j]);
                }
            }
            nat_draft(dparams);
            {
                static auto dbg = (int (*)(void *, int32_t *, float *)) df2_proc("ggml_backend_cuda_dflash2_debug_top");
                int32_t tk[7 * 16]; float tv[7 * 16];
                static int64_t n_top = 0, sum_ov = 0, n_best_in = 0;
                if (dbg && !cand_ref.empty() && dbg(nat.d, tk, tv) > 0) {
                    int ov = 0, best = 0;
                    for (int j = 0; j < 16; ++j) {
                        ov += std::find(cand_ref.begin(), cand_ref.end(), tk[j]) != cand_ref.end();
                        if (tv[j] > tv[best]) best = j;
                    }
                    n_top++; sum_ov += ov;
                    n_best_in += std::find(cand_ref.begin(), cand_ref.end(), tk[best]) != cand_ref.end();
                    if (n_top % 100 == 0) {
                        LOG_INF("dflash cmp top-16 at the first position: %.1f in common, the GPU's best logit in the reference's set %.1f %%\n",
                                (double) sum_ov / n_top, 100.0 * n_best_in / n_top);
                    }
                }
            }
            static auto dbg_rows = (bool (*)(void *, int, float *)) df2_proc("ggml_backend_cuda_dflash2_debug_rows");
            static int n_dump = 0;
            if (dbg_rows && !g_df2_dump.empty() && n_dump < 6) {
                n_dump++;
                std::vector<float> mine_rows(8 * (size_t) n_embd_dec);
                std::string line;
                for (int st = 0; st <= 6; ++st) {
                    const std::string nm = st == 0 ? "inp_noise_embd" : st == 6 ? "result_norm" : "l_out-" + std::to_string(st - 1);
                    auto it = g_df2_dump.find(nm);
                    if (it == g_df2_dump.end() || !dbg_rows(nat.d, st, mine_rows.data())) {
                        continue;
                    }
                    const int rows = (int) std::min<size_t>(8, it->second.size() / n_embd_dec);
                    line += " " + nm + ":";
                    for (int r = 0; r < rows; ++r) {
                        double e = 0, b = 0;
                        for (int k = 0; k < n_embd_dec; ++k) {
                            const double x = mine_rows[(size_t) r * n_embd_dec + k], y = it->second[(size_t) r * n_embd_dec + k];
                            e += (x - y) * (x - y); b += y * y;
                        }
                        char buf[32]; snprintf(buf, sizeof(buf), " %.3f", b > 0 ? std::sqrt(e / b) : -1.0);
                        line += buf;
                    }
                }
                LOG_INF("dflash dump round %d (rel. L2 error per row):%s\n", n_dump, line.c_str());
            }
            const auto & theirs = *dp.result;
            size_t k = 0;
            while (k < mine.size() && k < theirs.size() && mine[k] == theirs[k]) {
                ++k;
            }
            static int64_t n_cmp = 0, n_first = 0, sum_k = 0;
            n_cmp++; n_first += k > 0; sum_k += k;
            if (n_cmp % 100 == 0) {
                LOG_INF("dflash cmp: %lld rounds, first draft the same %.1f %%, %.2f drafts in common a round\n",
                        (long long) n_cmp, 100.0 * n_first / n_cmp, (double) sum_k / n_cmp);
            }
            return;
        }
        if (nat.d) {
            nat_draft(dparams);
            return;
        }
        draft_ref(dparams);
    }

    void draft_ref(common_speculative_draft_params_vec & dparams) {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode)
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<const std::vector<llama_token> *> copy(n_seq, nullptr);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            if (copy_n && dp.result_parent && dp.prompt && !dp.fixed && !dp.timed) {
                static const bool alone = !getenv("LLAMA_DFLASH_RECITE") || atoi(getenv("LLAMA_DFLASH_RECITE")) != 0;
                copy[seq_id] = &copies[seq_id].look(*dp.prompt, dp.id_last, copy_n);
                if (alone && copies[seq_id].recites() && (int) copy[seq_id]->size() >= block_size) {
                    *dp.result = *copy[seq_id];   // the copy alone, as a chain
                    nat.stat_p.clear();
                    if (adapt_on) {
                        adapt.no_draft(seq_id);
                    }
                    continue;
                }
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;

            const int32_t n_block_tokens = n_draft + (is_dspark && sample_from_anchor ? 0 : 1);
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !is_dflash2);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            if (is_dflash2) {
                const float * lattice = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

                const bool fixed = dp.fixed;
                if (fixed_last.size() < (size_t) n_seq) {
                    fixed_last.resize(n_seq, 0);
                }
                fixed_last[seq_id] = fixed;
                if (adapt_on && !fixed) {
                    adapt.begin(seq_id);
                }
                // a tree of tree_n drafts over all the places of the lattice (common/draft-tree.h) instead of the chain
                if (tree_n > 0 && dp.result_parent && !fixed) {
                    if (dp.timed) {
                        const int n = timed_size(timed[dp.temp > 0.0f], dp.temp > 0.0f ? "drawn" : "greedy");
                        common_draft_tree::build(lattice + (size_t) (beg + 1) * n_embd_dec, n_embd_dec, selector_top_k, n_block_tokens - 1, n, 24, result, *dp.result_parent);
                        timed[dp.temp > 0.0f].last = (int) result.size() == n ? n / 4 : -1;
                    } else
                    common_draft_tree::build(lattice + (size_t) (beg + 1) * n_embd_dec, n_embd_dec, selector_top_k,
                            n_block_tokens - 1, tree_n, 24, result, *dp.result_parent, tree_gain, copy[seq_id], copy_n, dp.pos0 >= tree_from ? tree_deep*std::max<float>(dp.pos0, 1.0f) : 0.0f,
                            timed[dp.temp > 0.0f].known ? timed[dp.temp > 0.0f].ms : nullptr);
                    nat.stat_p.clear();
                    if (adapt_on) {
                        adapt.no_draft(seq_id);
                    }
                    continue;
                }
                const bool want_p = !fixed && (citron_on || getenv("LLAMA_DFLASH_STATS") != nullptr);
                nat.stat_p.clear();
                int32_t predecessor = 0;
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                    const float * scores = row + selector_top_k + (size_t) predecessor * selector_top_k;

                    predecessor = (int32_t) std::distance(scores,
                            std::max_element(scores, scores + selector_top_k));
                    if (!fixed && (params.p_min > 0.0f || adapt_on || want_p)) {
                        // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                        float sum = 0.0f;
                        for (int32_t k = 0; k < selector_top_k; ++k) {
                            sum += std::exp(scores[k] - scores[predecessor]);
                        }
                        if (1.0f / sum < params.p_min) {
                            break;
                        }
                        if (adapt_on && !adapt.look && !adapt.keep(seq_id, (int) result.size(), 1.0f / sum)) {
                            break;
                        }
                        nat.stat_p.push_back(1.0f / sum);   // LLAMA_DFLASH_STATS (the ggml drafter too)
                    }
                    result.push_back((llama_token) row[predecessor]);
                }
                if (adapt_on && adapt.look && !fixed && !result.empty()) {
                    const int imposed = adapt.calib_len(seq_id, nat.stat_p, (int) result.size());
                    result.resize(imposed > 0 ? imposed : adapt.choose(seq_id, nat.stat_p));
                    nat.stat_p.resize(result.size());
                }
                if (citron_on && !fixed) {
                    result.resize(cw.choose(nat.stat_p));
                    nat.stat_p.resize(result.size());
                    cw.pending0 = result.empty();
                }

                // DIAGNOSTIC LLAMA_DFLASH_KEEP=k: the block computed at n_max + 1 rows, only its first k drafts kept (the
                // acceptance of a short window from a full block, as Strata's drafter always computes 8 rows)
                static const int keep_k = getenv("LLAMA_DFLASH_KEEP") ? atoi(getenv("LLAMA_DFLASH_KEEP")) : 0;
                if (keep_k > 0 && result.size() > (size_t) keep_k) {
                    result.resize(keep_k);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                if (adapt_on && !fixed && result.empty()) {
                    adapt.no_draft(seq_id);
                }
                continue;
            }

            if (is_dspark) {
                // DSpark: read from the first draft slot, truncate below the confidence threshold
                const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
                // bonus-anchor drafts read the mask positions only, like DFlash
                const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const int32_t idx = beg + i;

                    if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                        break;
                    }

                    common_sampler_sample(smpl, ctx_dft, idx, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }
            } else {
                // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    if (cur_p->data[0].p < params.p_min) {
                        break;
                    }

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        // a fixed draft (the server's warm-up): no statistics, the length rules learn nothing from it
        if (!is_other && seq_id >= 0 && (size_t) seq_id < fixed_last.size() && fixed_last[seq_id]) {
            fixed_last[seq_id] = 0;
            nat.stat_p.clear();
            if (citron_on) {
                cw.t_start  = 0;
                cw.pending0 = false;
            }
            if (adapt_on && seq_id < (llama_seq_id) n_seq) {
                adapt.no_draft(seq_id);
            }
            return;
        }
        if (!is_other) {
            static const char * sf = getenv("LLAMA_DFLASH_STATS");
            if (sf && !nat.stat_f) {
                nat.stat_f = fopen(sf, "a");
            }
            if (nat.stat_f && !nat.stat_p.empty()) {
                fprintf(nat.stat_f, "%zu %u", nat.stat_p.size(), (unsigned) n_accepted);
                for (float q : nat.stat_p) {
                    fprintf(nat.stat_f, " %.4f", q);
                }
                fprintf(nat.stat_f, "\n");
                fflush(nat.stat_f);
            }
            nat.stat_p.clear();
        }
        if (citron_on) {
            if (!is_other && cw.t_start > 0 && !cw.pending0) {
                cw.observe(n_accepted, (ggml_time_us() - cw.t_start) / 1000.0);
            }
            cw.t_start  = 0;
            cw.pending0 = false;
        }
        if (adapt_on && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            if (is_other) {
                adapt.no_draft(seq_id);
            } else {
                adapt.accept(seq_id, n_accepted);
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    // catch-up rows of small batches (a verification) not decoded yet, per seq: each token with the hidden row it
    // pairs with. accept() drops the rejected ones and the next draft() decodes the rest in its first pass, one
    // graph instead of two; any other process() call decodes them first
    std::vector<std::vector<llama_token>> defer_tok;
    std::vector<std::vector<llama_pos>>   defer_pos;
    std::vector<std::vector<float>>       defer_h;
    int32_t n_defer_max = 0;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    std::vector<bool> kv_hash_due;   // LLAMA_MTP_KV_HASH: a prompt batch was processed since the last draft

    // DIAGNOSTIC LLAMA_MTP_STATS=file: one line per verified draft, "n_draft n_accepted step_ms" then each draft token's
    // probability over the draft's top 10 and its logit lead over the runner-up
    FILE *                           stat_f = nullptr;
    std::vector<std::vector<float>>  stat_p;
    int64_t                          stat_t = 0;
    uint64_t                         stat_cpu_rows = 0, stat_cpu_experts = 0, stat_cpu_later = 0;   // at the last line
    int64_t                          stat_draft_us = 0;   // the last draft()'s duration

    // The draft's length chosen token by token (LLAMA_MTP_ADAPT=0: always n_max). Draft token j's probability over the
    // draft's top 10 gives its chance of acceptance (mtp_chance, recorded steps), scaled by the request's acceptance
    // against those chances (obs / exp over its last ADAPT_WIN windows, bounded to [0.5, 1.5]: code that repeats runs above
    // 1, prose below). c_j, the product of the chances up to j, is what keeping j gains on average. Draft j, computed, is
    // kept while c_j >= R * dT_j, dT_j = s (G[j+1] - G[j]) + c m - t_d: R the request's tokens per ms; a step with k
    // drafts costs s G[k] + c e, G the GPU's part (a shape fitted at fixed lengths, 21 Nov., the tail skip off: steps
    // fitted on the length and their CPU experts, R2 0.94 - 0.99), e its distinct CPU experts per MoE block
    // (llama_moe_cpu_counts), c an expert's CPU time (49 - 66 us here); m the CPU experts a draft token adds in this
    // passage (counted in the step itself: the experts a block's tokens past the first bring first, per draft verified;
    // 1.5 on an English essay, 60 on a code edit: the text sets it, not the length chosen); t_d a draft pass (computed
    // already: only its verification is at stake). The first draft is always kept (a window without one verifies nothing:
    // a low scale would stop the drafts for good); draft j+1 is not computed when even the best chance could not pay its
    // dT, its pass included. s and c by recursive least squares on (G[k], e) -> the step's duration (a prior of ~200
    // steps at s 1, c 57 us; forgetting 0.995; bounded: s 0.67 - 1.5, c 20 - 150 us), each observation bounded to
    // [0.67, 1.5] of its prediction (a slow step, a graph's capture, cannot rule a length out); t_d EMA 0.2; R, m and
    // obs / exp over the request's last ADAPT_WIN windows. Two ggml_time_us and three atomic reads per step.
    // 21 Nov., replays of 10 kinds of text (Spec-Bench's six, an essay in English and in French, a code rewrite and a code
    // edit), the tail skip off, n_max 4 against 2 fixed drafts: +5.2 % on average, the worst -0.2 % (a window of 8:
    // +4.1 / -3.1 %, 32: +4.8 / -2.8 %, an exponential decay 0.97 with a fixed cost shape: +4.0 / -6.0 %); the server
    // (the tail skip on): +4.1 % (MTP), +5.5 % (ngram-simple with MTP) on tg-bench's short answers.
    static constexpr int ADAPT_KMAX = 16;
    static constexpr int ADAPT_WIN  = 16;
    bool               adapt_on = false;
    double             adapt_T[ADAPT_KMAX + 1];   // the GPU's part of a step with k drafts (ms, at s = 1)
    double             adapt_scale = 1.0;          // s
    double             adapt_c     = 0.057;        // a CPU expert (ms)
    // the least squares' covariance of (s, c): a prior worth ~200 steps (a step's noise ~4 ms2, G ~20 ms, e ~200 experts);
    // a weaker one (0.02, 4e-4: under a step) let the first steps, s and c rising together with the length, send them to
    // their bounds (21 Nov., the code edit: c 143 us, s 0.69, a draft's cost 9 ms instead of 5, windows of one draft)
    double             adapt_P[2][2] = { { 5e-5, 0.0 }, { 0.0, 5e-7 } };
    double             adapt_td    = 0.9;          // a draft pass (ms)
    uint64_t           adapt_ce = 0, adapt_cl = 0; // the CPU counters at the last step
    int                adapt_passes = 0;           // the last draft()'s passes
    struct adapt_state {
        double c = 1.0, s = 1.0, R = 0.1;   // this window's product of chances, its scale and rate
        std::vector<float> ch;              // the chances of its drafts (unscaled)
        double obs = 0.0, exp = 0.0, tok = 0.0, ms = 0.0;   // sums over the last ADAPT_WIN windows
        double m = 30.0;                    // the CPU experts a draft token adds (per MoE block summed)
        double win[ADAPT_WIN][6] = {};      // per window: accepted, expected, tokens, ms, CPU experts brought late, drafts
        int    win_n = 0, win_h = 0;
        int64_t t_prev = 0;
    };
    std::vector<adapt_state> adapt;

    static float mtp_chance(float p) {
        // acceptance by bin of the stated probability (Basalt's bins), pooled over four positions: 1,785 steps of four
        // drafts recorded with LLAMA_MTP_STATS (tg-bench MTP: the essay and the code rewrite after 19k, 21 Nov.)
        static const float edge[] = { 0.3f,  0.5f,  0.7f,  0.8f,  0.9f,  0.95f, 0.99f };
        static const float rate[] = { 0.27f, 0.33f, 0.41f, 0.51f, 0.69f, 0.73f, 0.79f, 0.96f };
        int b = 0;
        while (b < 7 && p >= edge[b]) {
            ++b;
        }
        return rate[b];
    }

    // pipeline stages: the target's batch of several ubatches taken during its decode, ubatch by ubatch, from its rows
    // on the device (llama_set_nextn_rows_cb); process() then has nothing to replay
    bool         rows_cb_ok   = false;   // the current target batch is taken by on_rows
    llama_seq_id rows_cb_seq  = -1;
    int64_t      rows_cb_n    = 0;       // its rows taken so far
    int64_t      rows_cb_done = -1;      // the size of the batch taken whole, until process() sees it

    static bool rows_cb(void * user, const llama_nextn_rows * r) {
        return static_cast<common_speculative_impl_draft_mtp *>(user)->on_rows(*r);
    }

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        if (const char * sf = getenv("LLAMA_MTP_STATS")) {
            stat_f = fopen(sf, "a");
            stat_p.resize(n_seq);
        }
        {
            const char * ad = getenv("LLAMA_MTP_ADAPT");
            adapt_on = (!ad || atoi(ad) != 0) && this->params.n_max >= 2;
        }
        if (adapt_on) {
            adapt.assign(n_seq, adapt_state{});
            // the GPU's part fitted on 21 Nov. (RX 7900 XT, the QSA decode op, n_max 1 - 4, four texts; 0 drafts: 1 - (2 - 1)),
            // then +2.5 ms a draft
            static const double G0[] = { 12.70, 14.79, 16.88, 19.11, 21.58 };
            for (int k = 0; k <= ADAPT_KMAX; ++k) {
                adapt_T[k] = k <= 4 ? G0[k] : G0[4] + 2.5*(k - 4);
            }
            LOG_INF("%s: variable draft length, up to %d drafts\n", __func__, this->params.n_max);
        }

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        // pipeline stages (the only targets that call it): a prompt batch taken ubatch by ubatch during the target's
        // decode; its host buffer then holds no nextn rows of a whole -b (raised to the context with the stages)
        static const bool h_dev_off = getenv("LLAMA_MTP_H_DEVICE") && atoi(getenv("LLAMA_MTP_H_DEVICE")) == 0;
        static const bool rows_off  = getenv("LLAMA_MTP_ROWS_CB") && atoi(getenv("LLAMA_MTP_ROWS_CB")) == 0;
        if (!h_dev_off && !rows_off && !chain_heads && !is_mem_shared && n_mtp_layers == 1) {
            llama_set_nextn_rows_cb(ctx_tgt, rows_cb, this);
        }
        // the target's output buffer at its final size now (nextn rows of a whole batch, the outputs of
        // a verification: n_max drafted tokens + 1 per sequence), not grown at the first requests
        llama_output_reserve(ctx_tgt, (int32_t) n_seq * (this->params.n_max + 1));

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        kv_hash_due.assign(n_seq, false);
        defer_tok.assign(n_seq, {});
        defer_pos.assign(n_seq, {});
        defer_h.assign(n_seq, {});
        n_defer_max = (int32_t) n_seq * (this->params.n_max + 1);
    }

    int32_t n_deferred() const {
        int32_t n = 0;
        for (const auto & t : defer_tok) {
            n += (int32_t) t.size();
        }
        return n;
    }

    void defer_clear(llama_seq_id seq_id) {
        defer_tok[seq_id].clear();
        defer_pos[seq_id].clear();
        defer_h[seq_id].clear();
    }

    // the deferred rows of a seq are valid only right before pos: they are the positions just before the next row of
    // the seq. Rows left by another request (one slot served in turn, the other request's state reloaded from the
    // prompt cache) or by a cancelled prefill sit elsewhere and would be decoded at the head of the next batch: the
    // draft's M-RoPE check then fails (#5). Those are dropped
    void defer_keep_before(llama_seq_id seq_id, llama_pos pos) {
        while (!defer_pos[seq_id].empty() && defer_pos[seq_id].back() >= pos) {
            defer_tok[seq_id].pop_back();
            defer_pos[seq_id].pop_back();
            defer_h[seq_id].resize(defer_h[seq_id].size() - n_embd);
        }
        if (!defer_pos[seq_id].empty() && defer_pos[seq_id].back() + 1 != pos) {
            defer_clear(seq_id);
        }
    }

    // add the deferred rows of a seq to the batch (no output)
    void defer_add(llama_seq_id seq_id) {
        for (size_t r = 0; r < defer_tok[seq_id].size(); ++r) {
            const int32_t idx = batch.add(defer_tok[seq_id][r], defer_pos[seq_id][r], seq_id, false);
            batch.set_embd(idx, { defer_h[seq_id].data() + r * n_embd, 1, (size_t) n_embd });
        }
    }

    // the target's decode of a batch of several ubatches (pipeline stages): r.rows == NULL asks whether this impl takes
    // the batch; then each ubatch's rows, on the device until this returns: decoded by the draft as process() would
    // through llama_set_mtp_h_from, row 0 of each ubatch paired with the last row of the one before (pending_h)
    bool on_rows(const llama_nextn_rows & r) {
        auto * ctx_dft = this->params.ctx_dft;
        if (!r.rows) {
            rows_cb_done = -1;
            rows_cb_n    = 0;
            rows_cb_seq  = r.seq_id;
            rows_cb_ok   = r.tokens && r.seq_id >= 0 && r.seq_id < (llama_seq_id) n_seq;
            return rows_cb_ok;
        }
        const llama_seq_id seq_id = rows_cb_seq;
        if (!rows_cb_ok || r.row0 != rows_cb_n || r.rows->ne[0] != n_embd) {
            return false;
        }
        if (r.row0 == 0) {
            // as process(): the draft's own cells from the batch on are dropped, the deferred rows before it decoded first
            // on their own
            const llama_pos pos_beg = r.pos[0];
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pos_beg, -1);
            defer_keep_before(seq_id, pos_beg);
            if (n_deferred() > 0) {
                batch.clear();
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    defer_add(s);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) of the deferred rows failed rc=%d\n", (int) rc);
                    return false;
                }
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    defer_clear(s);
                }
            }
        }
        // TRIAL LLAMA_MTP_WINDOW=N (see process()): the draft decodes the last N rows of the batch only; the rows of this
        // ubatch before them are skipped, its last row still kept for the next ubatch (pending_h)
        // 32k prompts, N = 4096 (16 Nov.): -ub 32768 3109 / 3128 / 3090 / 3090 t/s -> 3173 / 3196 / 3135 / 3121, -ub 9536
        // 2568 / 2548 / 2569 / 2501 -> 2572 / 2568 / 2537 / 2573. After a 251k prompt (-b 32768, an imposed text, 8 runs
        // each, alternated): 501.4 tokens accepted of 600 against 503.5 (500 - 504 against 502 - 504), the step 29.85 ms
        // against 29.56: the generation 1.2 % slower. Off by default
        static const int mtp_window_cb = getenv("LLAMA_MTP_WINDOW") ? atoi(getenv("LLAMA_MTP_WINDOW")) : 0;
        const int64_t win0    = mtp_window_cb > 0 && r.n_total > mtp_window_cb ? r.n_total - mtp_window_cb : 0;
        const int64_t k_first = std::min<int64_t>(std::max<int64_t>(win0 - r.row0, 0), r.n_rows);
        if (k_first == r.n_rows && !r.ev_done) {
            ggml_backend_tensor_get(r.rows, pending_h[seq_id].data(), (size_t) (r.n_rows - 1) * r.rows->nb[1],
                    (size_t) n_embd * sizeof(float));
            rows_cb_n += r.n_rows;
            if (rows_cb_n == r.n_total) {
                rows_cb_done = r.n_total;
            }
            return true;
        }
        if (!llama_set_mtp_h_rows_ev(ctx_dft, r.rows, r.n_rows, r.backend, pending_h[seq_id].data(), r.ev_ready)) {
            SPC_ERR("%s", "the draft has no backend on the device of the target's rows\n");
            return false;
        }
        if (k_first > 0 && !r.ev_done) {
            llama_set_mtp_h_window(ctx_dft, k_first);
        }
        batch.clear();
        for (int64_t i = r.ev_done ? 0 : k_first; i < r.n_rows; ++i) {
            batch.add(r.tokens[i], r.pos[i], seq_id, false);
        }
        const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            SPC_ERR("llama_process(ctx_dft) of the target rows [%lld, %lld) failed rc=%d\n", (long long) r.row0,
                    (long long) (r.row0 + r.n_rows), (int) rc);
            return false;
        }
        if (r.ev_done) {
            // the target's staging copy (LLAMA_MTP_ROWS_ASYNC): its next copy waits on the GPU for these reads, the draft
            // runs beside the target's next ubatch; its own later passes are behind it on its stream
            if (!llama_mtp_h_rows_record(ctx_dft, r.backend, r.ev_done)) {
                SPC_ERR("%s", "the draft has no backend on the device of the target's rows\n");
                return false;
            }
            memcpy(pending_h[seq_id].data(), r.last_row, (size_t) n_embd * sizeof(float));
        } else {
            // its copies from the target's rows done before the target's next ubatch overwrites them
            llama_synchronize(ctx_dft);
            ggml_backend_tensor_get(r.rows, pending_h[seq_id].data(), (size_t) (r.n_rows - 1) * r.rows->nb[1],
                    (size_t) n_embd * sizeof(float));
        }
        rows_cb_n += r.n_rows;
        if (rows_cb_n == r.n_total) {
            rows_cb_done = r.n_total;
        }
        return true;
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (this->params.ctx_tgt) {
            llama_set_nextn_rows_cb(this->params.ctx_tgt, nullptr, nullptr);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        if (adapt_on) {
            adapt[seq_id] = adapt_state{};   // a request's own acceptance and rate (the cost table stays)
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // TODO: how to make it work with vision tokens?
        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();
        if (n_tokens > 64) {   // LLAMA_MTP_KV_HASH: a prompt batch
            for (int k = 0; k < n_tokens; ++k) {
                const llama_seq_id sq = batch_in.tokens[k].seq_id;
                if (sq >= 0 && sq < (llama_seq_id) n_seq) {
                    kv_hash_due[sq] = true;
                }
            }
        }

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // the batch was taken during the target's decode (on_rows): its last row is pending_h, as below for a prompt batch
        {
            const int64_t done = rows_cb_done;
            rows_cb_done = -1;
            if (done == n_tokens && rows_cb_seq >= 0 && i_batch_beg[rows_cb_seq] == 0 && i_batch_end[rows_cb_seq] == n_tokens - 1) {
                verify_h_rows[rows_cb_seq] = 1;
                verify_h[rows_cb_seq] = pending_h[rows_cb_seq];
                return true;
            }
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            // draft() wrote its own cells from the verified frontier on (the drafted positions,
            // with the draft's hidden rows): drop them before replaying the target rows there,
            // or the draft attention reads both the stale and the replayed cell of a position
            if (!chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        const llama_pos pos_beg = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                        llama_memory_seq_rm(mem_dft, seq_id, pos_beg, -1);
                        // so is a deferred row there, and one not right before this batch is stale
                        defer_keep_before(seq_id, pos_beg);
                    }
                }
            }

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);

            // a small batch (a verification) is decoded with the next draft's first pass
            if (!chain_heads && n_deferred() + n_tokens <= n_defer_max) {
                for (int k = 0; k < n_tokens; ++k) {
                    const llama_seq_id seq_id = batch_in.tokens[k].seq_id;

                    const float * h_row = k == i_batch_beg[seq_id]
                        ? pending_h[seq_id].data()
                        : h_tgt + (size_t) (k - 1) * n_embd;

                    defer_tok[seq_id].push_back(batch_in.tokens[k].id);
                    defer_pos[seq_id].push_back(batch_in.tokens[k].pos[0]);
                    defer_h[seq_id].insert(defer_h[seq_id].end(), h_row, h_row + n_embd);
                }
            } else {
                // the deferred rows and a full ubatch do not fit in one batch of the draft (n_batch): the deferred rows
                // are decoded first on their own (#7: a 9536-token ubatch after a verification aborted the process)
                if (!chain_heads && n_deferred() > 0 && n_deferred() + n_tokens > (int32_t) llama_n_batch(ctx_dft)) {
                    batch.clear();
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        defer_add(seq_id);
                    }
                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (rc != 0) {
                        SPC_ERR("llama_process(ctx_dft) of the deferred rows failed rc=%d\n", (int) rc);
                        return false;
                    }
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        defer_clear(seq_id);
                    }
                }

                batch.clear();

                // one sequence with nothing deferred before it: the target's rows stay on the device, the draft copies
                // them there (llama_set_mtp_h_from); through the batch, 335 MB per 8192 rows went device -> host ->
                // batch -> device, host time between two ubatches of the prefill
                int n_seq_in = 0;
                llama_seq_id seq_in = 0;
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        n_seq_in++;
                        seq_in = seq_id;
                    }
                }
                static const bool h_dev_off = getenv("LLAMA_MTP_H_DEVICE") && atoi(getenv("LLAMA_MTP_H_DEVICE")) == 0;
                const bool h_dev = !h_dev_off && !chain_heads && n_mtp_layers == 1 && n_seq_in == 1 && n_deferred() == 0 &&
                    llama_set_mtp_h_from(ctx_dft, ctx_tgt, pending_h[seq_in].data());

                // deferred rows first, they precede this batch
                if (!h_dev) {
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        defer_add(seq_id);
                    }
                }

                // TRIAL LLAMA_MTP_WINDOW=N: a prompt batch gives the draft its last N rows only (Strata's --mtp-window: the
                // draft layer then attends to the end of the context; its drafts are verified, so only the acceptance
                // can change)
                static const int mtp_window = getenv("LLAMA_MTP_WINDOW") ? atoi(getenv("LLAMA_MTP_WINDOW")) : 0;
                const int k_first = h_dev && mtp_window > 0 && n_tokens > mtp_window ? n_tokens - mtp_window : 0;
                if (k_first > 0) {
                    llama_set_mtp_h_window(ctx_dft, k_first);
                }

                for (int k = k_first; k < n_tokens; ++k) {
                    const llama_seq_id seq_id = batch_in.tokens[k].seq_id;

                    const int32_t idx = batch.add(batch_in.tokens[k].id, batch_in.tokens[k].pos[0], seq_id, false);
                    if (h_dev) {
                        continue;
                    }

                    const float * h_row = k == i_batch_beg[seq_id]
                        ? pending_h[seq_id].data()
                        : h_tgt + (size_t) (k - 1) * n_embd;

                    batch.set_embd(idx, { h_row, 1, (size_t) n_embd });
                }

                auto * mem_dft = llama_get_memory(ctx_dft);

                bool ok = true;
                for (int head = 0; head < n_mtp_layers; ++head) {
                    if (chain_heads) {
                        // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                            if (i_batch_beg[seq_id] < 0) {
                                continue;
                            }
                            llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                        }
                        llama_set_nextn_layer_offset(ctx_dft, head);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (rc != 0) {
                        SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                                head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                        ok = false;
                        break;
                    }
                }

                if (chain_heads) {
                    llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
                }
                if (!ok) {
                    return false;
                }
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    defer_clear(seq_id);
                }
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            // a verification keeps every row for accept(); a prompt batch only its last one (pending_h): copying
            // the 8192 rows of a prompt batch took ~50 ms of host time between two ubatches of the prefill
            const int32_t n_all  = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            const int32_t n_rows = n_all > this->params.n_max + 1 ? 1 : n_all;
            const int32_t i_beg  = i_batch_end[seq_id] - n_rows + 1;
            verify_h_rows[seq_id] = n_rows;
            verify_h[seq_id].resize((size_t) n_rows * n_embd);

            for (int32_t i = 0; i < n_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, i_beg + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        const int64_t stat_t0 = stat_f || adapt_on ? ggml_time_us() : 0;
        struct stat_scope {
            int64_t t0; int64_t & acc;
            ~stat_scope() { if (t0) { acc = ggml_time_us() - t0; } }
        } stat_sc { stat_t0, stat_draft_us };
        auto & ctx_dft = params.ctx_dft;

        // DIAGNOSTIC (LLAMA_MTP_KV_HASH=1): the draft's state of each drafting sequence at the first draft after a
        // prompt batch (its K/V of the prompt) and its deferred rows, hashed: the paths that feed it (host rows, device
        // rows per ubatch) compare on it
        {
            static const bool kv_hash = getenv("LLAMA_MTP_KV_HASH") && atoi(getenv("LLAMA_MTP_KV_HASH")) != 0;
            if (kv_hash) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (!dparams[seq_id].drafting || !kv_hash_due[seq_id]) {
                        continue;
                    }
                    kv_hash_due[seq_id] = false;
                    std::vector<uint8_t> st(llama_state_seq_get_size(ctx_dft, seq_id));
                    const size_t n = llama_state_seq_get_data(ctx_dft, st.data(), st.size(), seq_id);
                    uint64_t h = 1469598103934665603ull;
                    for (size_t i = 0; i < n; ++i) {
                        h = (h ^ st[i]) * 1099511628211ull;
                    }
                    uint64_t hd = 1469598103934665603ull;
                    for (float v : defer_h[seq_id]) {
                        uint32_t u; memcpy(&u, &v, 4);
                        hd = (hd ^ u) * 1099511628211ull;
                    }
                    if (const char * dump = getenv("LLAMA_MTP_KV_DUMP")) {   // the state itself, to compare offsets
                        static int n_dump = 0;
                        const std::string path = std::string(dump) + "." + std::to_string(n_dump++);
                        if (FILE * f = fopen(path.c_str(), "wb")) {
                            fwrite(st.data(), 1, n, f);
                            fclose(f);
                        }
                    }
                    LOG_INF("%s: MTP KV hash seq %d: state %zu bytes %016llx, pos_max %d, %zu deferred rows %016llx\n",
                            __func__, (int) seq_id, n, (unsigned long long) h,
                            (int) llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id), defer_tok[seq_id].size(),
                            (unsigned long long) hd);
                }
            }
        }

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            if (stat_f) {
                stat_p[seq_id].clear();
            }
            if (adapt_on) {
                auto & a = adapt[seq_id];
                a.c = 1.0;
                a.ch.clear();
                a.s = a.exp >= 0.5 ? std::min(1.5, std::max(0.5, a.obs / a.exp)) : 1.0;
                a.R = a.ms > 0.0 ? a.tok / a.ms : 0.1;
            }
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            // the catch-up rows process() deferred, in the same pass
            defer_keep_before(seq_id, dp.pos0);
            defer_add(seq_id);

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            if (i == 0) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        defer_clear(seq_id);
                    }
                }
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // the server's warm-up: n_max drafts, no rule, no statistics
                const bool fixed = dparams.at(seq_id).fixed;

                // only collect very high-confidence draft tokens
                if (!fixed && cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                bool adapt_last = false;   // kept, but the next draft could not be: not computed
                if (adapt_on && !fixed) {
                    auto & a = adapt[seq_id];
                    const size_t j = dparams.at(seq_id).result->size();   // drafted so far
                    const float  q = mtp_chance(cur_p->data[0].p);
                    const double c = a.c * std::min(1.0, a.s*q);
                    const int    jj = std::min<int>((int) j, ADAPT_KMAX - 2);
                    const double verify_ms = std::max(0.1, adapt_scale*(adapt_T[jj + 1] - adapt_T[jj]) + adapt_c*a.m - adapt_td);
                    if (j > 0 && c < a.R*verify_ms) {
                        drafting[seq_id] = false;
                        n_drafting--;

                        continue;
                    }
                    a.c = c;
                    a.ch.push_back(q);
                    adapt_last = (int) j + 1 < params.n_max &&
                                 c*std::min(1.0, a.s*0.96) < a.R*std::max(0.1, adapt_scale*(adapt_T[jj + 2] - adapt_T[jj + 1]) +
                                                                                adapt_c*a.m);
                }

                if (stat_f && !fixed) {
                    stat_p[seq_id].push_back(cur_p->data[0].p);
                    stat_p[seq_id].push_back(cur_p->size > 1 ? cur_p->data[0].logit - cur_p->data[1].logit : 99.0f);
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (params.n_max <= (int) result.size() || adapt_last) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }
        adapt_passes = i + 1;

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
            if (adapt_on && dp.result->empty()) {
                adapt[seq_id].ch.clear();
                adapt[seq_id].t_prev = 0;   // a step without drafts: the next one's clock starts again
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other_mtp) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (adapt_on) {
            auto & a = adapt[seq_id];
            const int k = (int) a.ch.size();
            if (is_other_mtp) {
                // another drafter's window was verified: not one of ours, its time neither
                a.ch.clear();
                a.t_prev = 0;
            } else if (k > 0) {
                double c = 1.0, e = 0.0;
                for (float q : a.ch) {
                    c *= q;
                    e += c;
                }
                const int64_t t_now = ggml_time_us();
                const double dt = a.t_prev > 0 ? (t_now - a.t_prev) / 1000.0 : 0.0;
                uint64_t cr = 0, ce = 0, cl = 0;
                const bool has_cpu = llama_moe_cpu_counts(&cr, &ce, &cl);
                const double e_cpu = has_cpu ? (double) (ce - adapt_ce) : 0.0;
                const double l = has_cpu ? (double) (cl - adapt_cl) : 0.0;
                adapt_ce = ce; adapt_cl = cl;
                double w_tok = 0.0, w_ms = 0.0, w_l = 0.0, w_k = 0.0;   // this window's entry
                // a step's own duration only (the first of a request, or one after a step without drafts, spans more)
                if (dt > 0.0) {
                    const int    kk   = std::min(k, ADAPT_KMAX);
                    const double x[2] = { adapt_T[kk], e_cpu };
                    const double pred = adapt_scale*x[0] + adapt_c*x[1];
                    const double obs  = std::min(1.5*pred, std::max(0.67*pred, dt));
                    // recursive least squares on (G[k], e) -> the step: the length's cost and the text's CPU work told
                    // apart by the experts counted, not by the lengths the rule chose (a cost per length learned from the
                    // steps it chose lost its order, 21 Nov.: T2 < T1 on a code rewrite)
                    const double lambda = 0.995;   // ~200 steps: a text of one length (the edit at 4) leaves s, c apart
                    const double Px[2]  = { adapt_P[0][0]*x[0] + adapt_P[0][1]*x[1], adapt_P[1][0]*x[0] + adapt_P[1][1]*x[1] };
                    const double den    = lambda + x[0]*Px[0] + x[1]*Px[1];
                    const double K[2]   = { Px[0]/den, Px[1]/den };
                    const double err    = obs - pred;
                    adapt_scale = std::min(1.5,   std::max(0.67, adapt_scale + K[0]*err));
                    adapt_c     = std::min(0.150, std::max(0.020, adapt_c + K[1]*err));
                    for (int i = 0; i < 2; ++i) {
                        for (int j = 0; j < 2; ++j) {
                            adapt_P[i][j] = (adapt_P[i][j] - K[i]*Px[j]) / lambda;
                        }
                    }
                    w_tok = n_accepted + 1; w_ms = obs;
                    if (has_cpu) {
                        w_l = l; w_k = k;   // the experts the k drafts brought first
                    }
                }
                // the request's acceptance, rate and CPU experts per draft over its last ADAPT_WIN windows
                double * w = a.win[a.win_h];
                w[0] = n_accepted; w[1] = e; w[2] = w_tok; w[3] = w_ms; w[4] = w_l; w[5] = w_k;
                a.win_h = (a.win_h + 1) % ADAPT_WIN;
                a.win_n = std::min(a.win_n + 1, ADAPT_WIN);
                double sum[6] = {};
                for (int i = 0; i < a.win_n; ++i) {
                    for (int f = 0; f < 6; ++f) {
                        sum[f] += a.win[i][f];
                    }
                }
                a.obs = sum[0]; a.exp = sum[1]; a.tok = sum[2]; a.ms = sum[3];
                if (sum[5] > 0.0) {
                    a.m = sum[4] / sum[5];
                }
                if (stat_draft_us > 0 && adapt_passes > 0) {
                    const double td = stat_draft_us / 1000.0 / adapt_passes;
                    adapt_td += 0.2*(std::min(3.0*adapt_td, td) - adapt_td);
                }
                // DIAGNOSTIC LLAMA_MTP_ADAPT_LOG=1: the learned costs, the rate and the scale every 100 steps
                static const bool alog = getenv("LLAMA_MTP_ADAPT_LOG") && atoi(getenv("LLAMA_MTP_ADAPT_LOG")) != 0;
                static int alog_n = 0;
                if (alog && ++alog_n % 100 == 0) {
                    LOG_INF("adapt %d: s %.3f c %.1f us m %.1f td %.2f | dT %.2f %.2f %.2f %.2f | R %.4f obs/exp %.3f\n", alog_n,
                            adapt_scale, 1000*adapt_c, a.m, adapt_td,
                            adapt_scale*(adapt_T[1] - adapt_T[0]) + adapt_c*a.m - adapt_td,
                            adapt_scale*(adapt_T[2] - adapt_T[1]) + adapt_c*a.m - adapt_td,
                            adapt_scale*(adapt_T[3] - adapt_T[2]) + adapt_c*a.m - adapt_td,
                            adapt_scale*(adapt_T[4] - adapt_T[3]) + adapt_c*a.m - adapt_td,
                            a.ms > 0 ? a.tok/a.ms : 0.0, a.exp > 0 ? a.obs/a.exp : 0.0);
                }
                a.t_prev = t_now;
                a.ch.clear();
            } else {
                a.t_prev = 0;
            }
        }
        if (stat_f && !stat_p[seq_id].empty()) {
            // the step's duration (from the previous verified draft; the first of a request is meaningless)
            const int64_t t_now = ggml_time_us();
            fprintf(stat_f, "%d %d %.3f", (int) stat_p[seq_id].size()/2, (int) n_accepted, (t_now - stat_t) / 1000.0);
            fprintf(stat_f, " d%.3f t%.3f", stat_draft_us / 1000.0, t_now / 1000.0);
            // the step's hosted MoE work on the CPU (drafts and verification): distinct experts per block, rows
            uint64_t cr = 0, ce = 0, cl = 0;
            if (llama_moe_cpu_counts(&cr, &ce, &cl)) {
                fprintf(stat_f, " e%llu r%llu l%llu", (unsigned long long) (ce - stat_cpu_experts),
                        (unsigned long long) (cr - stat_cpu_rows), (unsigned long long) (cl - stat_cpu_later));
                stat_cpu_rows = cr; stat_cpu_experts = ce; stat_cpu_later = cl;
            }
            stat_t = t_now;
            for (float v : stat_p[seq_id]) {
                fprintf(stat_f, " %.4f", v);
            }
            fputc('\n', stat_f);
            fflush(stat_f);
            stat_p[seq_id].clear();
        }
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);

        // the deferred rows of the rejected draft tokens (the last rows of the verification) are never decoded
        const size_t n_keep = defer_tok[seq_id].size() - std::min<size_t>(defer_tok[seq_id].size(), n_rows - 1 - i_h);
        defer_tok[seq_id].resize(n_keep);
        defer_pos[seq_id].resize(n_keep);
        defer_h[seq_id].resize(n_keep * n_embd);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
// The text goes on as it did after an earlier occurrence of its end (common_draft_copy), in the conversation or in those before it: a step verifies
// that copy alone, the drafter's pass left out. In front of a drafter of chains (DFlash2, MTP), one sequence. After a step that took less than half
// of its copy, no copies for 16 steps, then 32, .. 256. The rule is QEngine's (MIT, Copyright (c) Krzysztof Jagus, licenses/LICENSE-qengine)
struct common_speculative_impl_copy : public common_speculative_impl {
    common_draft_copy copy;
    int  n_short, n_long, n_use;
    bool timing;
    int  copied = 0, wait = 0, off = 16;
    bool skip = false;   // the last draft was the warm-up's or a timed one: nothing to learn from it

    // A long copy costs a longer step, worth it or not by the machine's kernels and by where the experts are: a step of each length timed at load
    // (greedy; the last two of 4, after its graph is captured), the long one kept up to 1.5 times the short one's time. RTX 3090, Qwen4, code to
    // write again: 16 rows 11.6 ms for 8 rows 8.3: +4 to +37 %; at 20.8 ms: -26 %
    static constexpr int TIMED = 4;
    float   ms[2] = {};
    int     next = 0;
    int64_t t0 = 0;

    // n_chain: the drafter's own length
    common_speculative_impl_copy(int n_chain, int n_copy, bool timed)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NONE, 1, std::max(n_chain, n_copy))
        , n_short(timed ? std::min(std::max(n_chain, 7), std::max(n_chain, n_copy)) : std::max(n_chain, n_copy))
        , n_long(std::max(n_chain, n_copy)), n_use(n_short), timing(timed && n_long > n_short) {}

    bool reads_prompt() const override { return true; }
    void begin(llama_seq_id, const llama_tokens &) override {}
    bool process(const common_batch &) override { return true; }
    bool process_early() const override { return true; }
    int32_t window() const override { return -1; }
    int32_t timed_steps() const override { return timing ? 2 * TIMED + 1 : 0; }

    int time_next() {   // the length of the next step to time; the time since the last call is that of the step before
        const int64_t t = ggml_time_us();
        const int last = next - 1;
        if (last >= 0 && last < 2 * TIMED && last % TIMED >= TIMED - 2) {
            ms[last / TIMED] += (t - t0) * 1e-3f / 2;
        }
        if (next == 2 * TIMED) {
            n_use = ms[1] <= 1.5f * ms[0] ? n_long : n_short;
            LOG_INF("%s: a step of %d copied tokens %.2f ms, of %d %.2f ms: copies of %d\n", __func__, n_short, ms[0], n_long, ms[1], n_use);
        }
        t0 = t;
        return next++ / TIMED == 1 ? n_long : n_short;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & dp = dparams[0];
        copied = 0;
        skip   = false;
        if (!dp.drafting || !dp.prompt || dp.n_max < n_short) {
            return;
        }
        if (dp.fixed || dp.timed) {
            const int n = dp.timed && timing && dp.temp <= 0.0f ? time_next() : dp.n_max >= n_long ? n_long : n_short;
            dp.result->assign(std::min(n, dp.n_max), dp.id_last);
            skip = true;
            return;
        }
        const auto & text = copy.look(*dp.prompt, dp.id_last, n_use);
        if (wait > 0) {
            --wait;
            return;
        }
        const int n = std::min((int) text.size(), (int) dp.n_max) >= n_use ? n_use : n_short;
        if ((int) text.size() >= n) {
            dp.result->assign(text.begin(), text.begin() + n);
            copied = n;
        }
    }

    void accept(llama_seq_id, uint16_t n_accepted, bool is_other) override {
        if (!is_other && !skip && copied > 0) {
            const bool half = 2 * (int) n_accepted >= copied;
            wait = half ? 0 : off;
            off  = half ? 16 : std::min(256, 2 * off);
        }
        copied = 0;
    }
};

struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    bool reads_prompt() const override { return true; }

    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    bool reads_prompt() const override { return true; }

    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    bool reads_prompt() const override { return true; }

    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    bool reads_prompt() const override { return true; }

    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram-cache";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // the Markov head distinguishes draft-dspark from draft-dflash
    const auto type = gguf_find_tensor(gguf_ctx.get(), "markov_w1.weight") >= 0
                    ? COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK
                    : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

void common_speculative_tree_default(common_params & params) {
    auto & draft = params.speculative.draft;
    const char * copy = getenv("LLAMA_DFLASH_COPY");   // the longest copy of the text, 0: none
    draft.copy_timed = false;
    if (const char * env = getenv("LLAMA_DFLASH_TREE")) {   // drafts of the tree, 0: a chain
        draft.n_tree = atoi(env);
        draft.n_copy = copy ? atoi(copy) : 0;
        return;
    }
    draft.n_tree = 0;
    draft.n_copy = 0;
    const auto & types = params.speculative.types;
    const bool dflash = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != types.end();
    const bool mtp    = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP)    != types.end();
    const bool alone  = std::all_of(types.begin(), types.end(), [&](common_speculative_type k) {
        return k == COMMON_SPECULATIVE_TYPE_NONE || k == (dflash ? COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH : COMMON_SPECULATIVE_TYPE_DRAFT_MTP); });
    if (params.n_parallel != 1 || !alone || (!dflash && !mtp)) {   // an n-gram drafter asked for: that one
        return;
    }
    draft.n_copy = copy ? atoi(copy) : 7;   // a step of 8 rows, which every card's kernels take (common_speculative_impl_copy)
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    const bool rocm = !reg;
    if (rocm) {
        reg = ggml_backend_reg_by_name("ROCm");
    }
    auto has_tiles = reg ? (bool (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_has_q4g_tiles") : nullptr;
    if (!has_tiles || !has_tiles() || (rocm && !dflash)) {   // ROCm: the tiles alone take 16 rows at the price of one, an MTP's target has none
        return;
    }
    if (!copy) {   // the kernels that take 16 rows; timed at load
        draft.n_copy     = 15;
        draft.copy_timed = true;
    }
    if (!dflash || draft.mparams.path.empty()) {
        return;
    }
    gguf_context_ptr gguf_ctx(gguf_init_from_file(draft.mparams.path.c_str(), { /* .no_alloc = */ true, /* .ctx = */ nullptr }));
    const auto u32 = [&](const char * key) -> uint32_t {
        const int64_t id = gguf_ctx ? gguf_find_key(gguf_ctx.get(), key) : -1;
        return id >= 0 && gguf_get_kv_type(gguf_ctx.get(), id) == GGUF_TYPE_UINT32 ? gguf_get_val_u32(gguf_ctx.get(), id) : 0;
    };
    const auto is_q4 = [](const gguf_context * g) {
        const int64_t id = g ? gguf_find_tensor(g, "blk.0.ffn_down.weight") : -1;
        return id >= 0 && (gguf_get_tensor_type(g, id) == GGML_TYPE_Q4_K || gguf_get_tensor_type(g, id) == GGML_TYPE_Q4_G);
    };
    gguf_context_ptr gguf_tgt(gguf_init_from_file(params.model.path.c_str(), { /* .no_alloc = */ true, /* .ctx = */ nullptr }));
    if (!is_q4(gguf_ctx.get()) || !is_q4(gguf_tgt.get()) || u32("dflash.embedding_length") != 6656 || u32("dflash.block_size") != 16 || u32("dflash.selector_top_k") == 0) {
        return;
    }
    // RTX 3090, 4 series of 48 texts on two cards: 23 drafts +0.9 to +3.3 % of tokens/s against 15; 31 no better than 15
    // RX 7900 XT: a step of 32.4 ms up to 16 rows, 38.3 from 17 on (a second block of 16 tokens a product): 15
    const int32_t n_tree = rocm ? 15 : 23;
    // LLAMA_DFLASH_COPY=n, 0: never. 32 rows: the kernels of a step stop there
    const int32_t n_copy = getenv("LLAMA_DFLASH_COPY") ? atoi(getenv("LLAMA_DFLASH_COPY")) : 63;
    if (!draft.n_max_set) {
        draft.n_max = std::max(n_tree, n_copy);   // sizes the outputs of a step too
    }
    if (draft.n_max >= 15) {   // a shorter limit asked for: the chain and its variable length
        draft.n_tree = std::min(draft.n_max, n_tree);
        draft.n_copy = std::min(draft.n_max, n_copy);
        draft.copy_timed = false;
        SPC_INF("%d drafts a step as a tree (LLAMA_DFLASH_TREE=0: a chain)\n", draft.n_tree);
    }
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                n_max = std::max({ n_max, spec->draft.n_max, spec->draft.n_copy });
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_timed_steps(const common_speculative * spec) {
    int32_t n = 0;
    for (size_t i = 0; spec != nullptr && i < spec->impls.size(); ++i) {
        n = std::max(n, spec->impls[i]->timed_steps());
    }
    return n;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        // 0: at most 1024. With the target's (32768), a draft's graph reserved up to 10 GiB, which the expert cache kept
        // free for it: the target's first prompts were read by batches of 512 (RTX 3090, 131k: 1 745 t/s against 8 182)
        result.n_ubatch              = params_spec.n_ubatch > 0 ? params_spec.n_ubatch : std::min(result.n_ubatch, 1024);
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.cache_type_k_swa = GGML_TYPE_COUNT;
    result.cache_type_v_swa = GGML_TYPE_COUNT;
    result.defer_reserve = false;
    // one MoE cache per device: a draft session would size itself on the free memory first
    // (the target reserve is deferred) and leave the target's cache nothing
    result.moe_cache.mode          = COMMON_MOE_CACHE_MODE_OFF;
    result.moe_cache.mode_explicit = true; // otherwise left to the provider, which would give the draft a session too
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    std::vector<llama_sampler *> samplers; // the MTP draft's backend samplers at creation, freed after the context
    llama_context_ptr context;

    ~impl() {
        context.reset();
        for (auto * s : samplers) {
            llama_sampler_free(s);
        }
    }
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context, and takes its batches whole
    // (process() replays each target batch): the target's batch may exceed -b (pipeline stages raise it to the context)
    cparams.n_ctx   = llama_n_ctx(ctx_tgt);
    cparams.n_batch = std::max(cparams.n_batch, llama_n_batch(ctx_tgt));

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    // the MTP draft samples on the backend with a top-k chain per sequence (common_speculative_impl_draft_mtp): the
    // context is created with chains of that shape, so its first reservations already include the sampling graph.
    // Attached only later, they made the context reserve again with a compute buffer a few KiB larger: freed and
    // allocated again (694 MiB at 256k) after the expert cache was sized, a step above the VRAM peak.
    std::vector<llama_sampler_seq_config> sampler_configs;
    if (spec_mtp && params.speculative.draft.backend_sampling) {
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) cparams.n_seq_max; ++seq_id) {
            llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));
            pimpl->samplers.push_back(chain);
            sampler_configs.push_back({ seq_id, chain });
        }
        cparams.samplers   = sampler_configs.data();
        cparams.n_samplers = sampler_configs.size();
    }

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = llama_model_load_from_file(model_path.c_str(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        if (spec_mtp && !params.speculative.draft.vocab_path.empty()) {
            const std::string & vpath = params.speculative.draft.vocab_path;
            std::ifstream vf(vpath, std::ios::binary);
            std::vector<int32_t> ids;
            if (vf) {
                vf.seekg(0, std::ios::end);
                ids.resize((size_t) vf.tellg() / sizeof(int32_t));
                vf.seekg(0);
                vf.read((char *) ids.data(), (std::streamsize) (ids.size() * sizeof(int32_t)));
            }
            if (!vf || ids.empty()) {
                LOG_ERR("%s: cannot read the draft vocabulary '%s'\n", __func__, vpath.c_str());
                return;
            }
            if (!llama_model_cut_mtp_head(model_dft, model_tgt, ids.data(), ids.size())) {
                LOG_ERR("%s: cannot cut the MTP draft head to '%s'\n", __func__, vpath.c_str());
                return;
            }
            LOG_INF("%s: MTP draft vocabulary '%s': %zu tokens\n", __func__, vpath.c_str(), ids.size());
        } else if (!params.speculative.draft.vocab_path.empty()) {
            LOG_WRN("%s: --spec-draft-vocab applies to an MTP draft only: ignored\n", __func__);
        }

        if (spec_mtp && !llama_model_share_mtp_io(model_dft, model_tgt)) {
            LOG_ERR("%s: the MTP draft model '%s' lacks tensors the target cannot provide\n", __func__, model_path.c_str());
            return;
        }

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    auto res = std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
    if (const char * pack = df2_pack_env(); pack && !g_df2_pre && res->model() && llama_model_dflash_selector_top_k(res->model()) > 0) {
        g_df2_pre = df2_native_create(pack, model_tgt, res->model());
    }
    return res;
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 11);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,    params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (params.draft.n_copy > 0 && params.draft.n_tree == 0 && n_seq == 1 && impls.size() == 1 &&
            (impls[0]->type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || impls[0]->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP)) {
        const int n_chain = impls[0]->n_max;
        impls.insert(impls.begin(), std::make_unique<common_speculative_impl_copy>(n_chain, params.draft.n_copy, params.draft.copy_timed));
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_reads_prompt(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }
    for (auto & impl : spec->impls) {
        if (impl->reads_prompt()) {
            return true;
        }
    }
    return false;
}

bool common_speculative_process_early(common_speculative * spec) {
    if (spec == nullptr || spec->impls.empty()) {
        return false;
    }
    for (auto & impl : spec->impls) {
        if (!impl->process_early()) {
            return false;
        }
    }
    return true;
}

void common_speculative_skip(common_speculative * spec, const common_batch & batch) {
    if (spec == nullptr) {
        return;
    }
    for (int32_t i = 0; i < batch.size(); ++i) {
        const llama_seq_id id = batch.tokens[i].seq_id;
        if (i > 0 && id == batch.tokens[i - 1].seq_id) {
            continue;
        }
        for (auto & impl : spec->impls) {
            impl->skip(id);
        }
    }
}

int32_t common_speculative_window(const common_speculative * spec) {
    int32_t w = 0;
    if (spec) {
        for (const auto & impl : spec->impls) {
            const int32_t cur = impl->window();
            if (cur < 0) {
                continue;
            }
            if (cur == 0) {
                return 0;
            }
            w = std::max(w, cur);
        }
    }
    return w;
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);
                        if (dp.result_parent && !dp.result_parent->empty()) {
                            dp.result_parent->resize(dp.n_max);   // parents come first: what is left is a tree
                        }

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                impl->type == COMMON_SPECULATIVE_TYPE_NONE ? "copy" : common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
