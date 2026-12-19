#include "llama-context.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama-tp.h"
#include "llama.h"

#include "../ggml/src/ggml-backend-moe-cache.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <map>
#include <unordered_map>

static std::unique_ptr<llama_model>   g_tp_rank1_model;       // rank-1 target model, owned once per process
static std::unique_ptr<llama_context> g_tp_rank1_ctx;         // rank-1 target child ctx, owned once per process
static std::unique_ptr<llama_model>   g_tp_rank1_dft_model;   // rank-1 MTP draft model
static std::unique_ptr<llama_context> g_tp_rank1_dft_ctx;     // rank-1 MTP draft child ctx

//
// llama_context
//

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ar_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_AR,
    /*.name             =*/ "fused Gated Delta Net (autoregressive)",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ch_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_CH,
    /*.name             =*/ "fused Gated Delta Net (chunked)",
    /*.n_tokens_per_seq =*/ 16,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

// the graphs of small ubatches kept, one per shape (LLAMA_GRAPH_SMALL_MAX_TOKENS, llama_context::gf_res_small)
#define LLAMA_GRAPH_SMALL_MAX_SHAPES 8

// the memory of the last stage of a pipeline over several GPUs (the default, LLAMA_STAGES=0 turns it off), paired with its first stage's: a batch
// goes to the own memory only (each stage splits and applies it itself, in its decode), every sequence and state operation
// to both, so that the two hold the same cells
struct llama_memory_stage_pair : public llama_memory_i {
    llama_memory_ptr own;
    llama_memory_i * first;

    llama_memory_stage_pair(llama_memory_ptr own, llama_memory_i * first) : own(std::move(own)), first(first) {}

    llama_memory_context_ptr init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) override {
        return own->init_batch(balloc, n_ubatch, embd_all);
    }
    llama_memory_context_ptr init_full() override { return own->init_full(); }
    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override { return own->init_update(lctx, optimize); }

    bool get_can_shift() const override { return own->get_can_shift() && first->get_can_shift(); }

    void clear(bool data) override { own->clear(data); first->clear(data); }

    void get_lendable_kv(std::vector<std::pair<const ggml_tensor *, size_t>> & out) const override { own->get_lendable_kv(out); }
    void set_kv_lent_from(uint32_t rows) override { own->set_kv_lent_from(rows); }
    void write_taken_kv_rows() override { own->write_taken_kv_rows(); }
    void sync_device(ggml_backend_sched_t sched) override { own->sync_device(sched); }

    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override {
        const bool a = own->seq_rm(seq_id, p0, p1);
        const bool b = first->seq_rm(seq_id, p0, p1);
        return a && b;
    }
    void seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override {
        own->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        first->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
    void seq_keep(llama_seq_id seq_id) override { own->seq_keep(seq_id); first->seq_keep(seq_id); }
    void seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) override {
        own->seq_add(seq_id, p0, p1, shift);
        first->seq_add(seq_id, p0, p1, shift);
    }
    void seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) override {
        own->seq_div(seq_id, p0, p1, d);
        first->seq_div(seq_id, p0, p1, d);
    }

    llama_pos seq_pos_min(llama_seq_id seq_id) const override { return own->seq_pos_min(seq_id); }
    llama_pos seq_pos_max(llama_seq_id seq_id) const override { return own->seq_pos_max(seq_id); }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override {
        auto res = own->memory_breakdown();
        for (const auto & [buft, size] : first->memory_breakdown()) {
            res[buft] += size;
        }
        return res;
    }

    void state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const override {
        own->state_write(io, seq_id, flags);
        first->state_write(io, seq_id, flags);
    }
    void state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) override {
        own->state_read(io, seq_id, flags);
        first->state_read(io, seq_id, flags);
    }
};

// pipeline stages: LLAMA_STAGES_FULL_UBATCH_FROM=N (tokens; 0 / unset: the ubatch always halved, as before)
static uint32_t llama_stage_full_ubatch_from() {
    static const uint32_t v = getenv("LLAMA_STAGES_FULL_UBATCH_FROM") ? (uint32_t) atoll(getenv("LLAMA_STAGES_FULL_UBATCH_FROM")) : 0;
    return v;
}


llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    // layers split over two GPUs (the default; LLAMA_STAGES=0: one context over both): this context becomes the last
    // stage of a pipeline (the second GPU's layers, the head, the outputs) and makes the first (the first GPU's layers,
    // the embeddings) once its own memory exists. Each stage has its device, its memory, its scheduler and its graphs;
    // prefill +27 to +45 % over the layer split at 19k to 120k, generation equal (2 x A4000)
    // tensor-parallel decode (LLAMA_TP=1): off by default; mutually exclusive with pipeline stages
    static const bool tp_on = getenv("LLAMA_TP") && atoi(getenv("LLAMA_TP")) != 0;

    const llama_context_params params_orig = params;
    int32_t stage_b = 0;
    {
        static const bool stages_on = !getenv("LLAMA_STAGES") || atoi(getenv("LLAMA_STAGES")) != 0;
        if (tp_on && params.stage_device < 0 && model.devices.size() == 2 && model.arch == LLM_ARCH_QWEN4EXP) {
            LLAMA_LOG_INFO("%s: dual-GPU layout: mode=tensor-parallel(rank2), all layers on both GPUs\n", __func__);
        }
        if (stages_on && !tp_on && params.stage_device < 0 && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
                model.devices.size() == 2 && model.arch == LLM_ARCH_QWEN4EXP) {
            for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
                if (model.dev_layer(il) == model.devices[1].dev) {
                    stage_b = (int32_t) il;
                    break;
                }
            }
            if (stage_b > 0) {
                params.stage_il0    = stage_b;
                params.stage_il1    = -1;
                params.stage_device = 1;
                // the ubatch split by the stages: with two ubatches (a 19k prompt at 9536) each GPU waits for the other a
                // third of the time (the first fills the pipeline, the second drains it); at half the ubatch, 19k
                // 1 487 - 1 504 -> 1 601 - 1 613 t/s, 60k and 120k equal (2 x A4000). Each ubatch copies the experts of
                // its stage's layers only, so the halving does not double one card's copies
                const uint32_t n_ub = params.n_ubatch == 0 ? params.n_batch : std::min(params.n_batch, params.n_ubatch);
                // LLAMA_STAGES_FULL_UBATCH_FROM=N: the requested ubatch kept (graphs reserved at it) and halved per batch
                // only for a batch of fewer than N tokens (llama_stage_ubatch): a long prompt fills the pipeline once,
                // its bubble is small, and a whole ubatch copies each GPU's experts half as often per token
                params.n_ubatch = n_ub > 512 ? std::max<uint32_t>(512, n_ub / 2) : n_ub;
                stage_ub_half = params.n_ubatch;
                stage_ub_full = n_ub;
                // a batch as large as the context: the stages overlap within one decode only, each call fills and drains
                // the pipeline. 120k at batches of 38144 (4 calls) 1 451 t/s, 65536 (2) 1 549, 131072 (1) 1 600; 60k
                // 1 649 -> 1 768 (2 x A4000)
                params.n_batch = std::max(params.n_batch, params.n_ctx == 0 ? model.hparams.n_ctx_train : params.n_ctx);
                LLAMA_LOG_INFO("%s: pipeline stages: layers [0, %d) on %s, [%d, %u) on %s, ubatch %u -> %u, batch %u\n",
                        __func__, stage_b, ggml_backend_dev_name(model.devices[0].dev), stage_b, model.hparams.n_layer(),
                        ggml_backend_dev_name(model.devices[1].dev), n_ub, params.n_ubatch, params.n_batch);
            }
        }
    }

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.warmup                  = false;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    embd_layer_inp.resize(hparams.n_layer() + 1);
    layer_inp_dev.resize(hparams.n_layer() + 1, nullptr);

    cparams.ctx_type          = params.ctx_type;

    cparams.moe_cache_mode            = params.moe_cache_mode;
    cparams.moe_cache_budget_mib      = params.moe_cache_budget_mib;
    cparams.moe_cache_reserve_mib     = params.moe_cache_reserve_mib;
    cparams.moe_cache_expert_parallel = params.moe_cache_expert_parallel;
    cparams.moe_cache_cpu_overlap     = params.moe_cache_cpu_overlap;
    cparams.moe_cache_profile_path    = params.moe_cache_profile_path ? params.moe_cache_profile_path : "";
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    cparams.stage_il0 = params.stage_device >= 0 ? params.stage_il0 : 0;
    cparams.stage_il1 = params.stage_device >= 0 ? params.stage_il1 : -1;
    cparams.mtp_h_src = &mtp_h_src;
    cparams.dflash_src = &dflash_src;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = false;

    cparams.fused_lid = true;
    cparams.auto_flid = false;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // A batch and a ubatch of 4096 tokens or more take LLAMA_UBATCH_SLACK (128) tokens more than asked: a prompt a little
    // above a multiple of the ubatch went in one ubatch more, each paying a full ubatch's fixed cost (the dense weights
    // and the experts read again): 32 814 tokens at -ub 32768, 16 405 + 16 405 instead of one ubatch, +0.25 s (Qwen4-35B-A3B,
    // RX 7900 XT). With the slack the server's equal cut (server-context.cpp) takes up to 32 896 in one ubatch; ~10 MiB
    // more compute buffer, lent by the expert cache. Not with pipeline stages (their own ubatch). 0: as asked
    {
        static const uint32_t slack = getenv("LLAMA_UBATCH_SLACK") ? (uint32_t) std::max(0, atoi(getenv("LLAMA_UBATCH_SLACK"))) : 128;
        const uint32_t n_ub_req = params.n_ubatch == 0 ? params.n_batch : params.n_ubatch;
        if (slack > 0 && stage_ub_half == 0 && params.n_batch >= 4096) {
            if (n_ub_req >= 4096 && n_ub_req <= params.n_batch) {
                params.n_ubatch = n_ub_req + slack;
            }
            params.n_batch += slack;
        }
    }

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload = params.op_offload;
    cparams.kv_unified = params.kv_unified;

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends (a pipeline stage: its device only)
        for (size_t i = 0; i < model.devices.size(); ++i) {
            const auto & dev = model.devices[i];
            if (params.stage_device >= 0 && (int32_t) i != params.stage_device) {
                continue;
            }
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
                // a model's large matrices are read once per token while decoding; an MTP draft reads its small ones
                // again for every piece of a prefill, they must stay in the caches
                auto set_weights_read_once_fn = (void (*)(ggml_backend_t, bool)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_weights_read_once");
                if (set_weights_read_once_fn) {
                    set_weights_read_once_fn(backend.get(), cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
        };

        memory.reset(model.create_memory(params_mem, cparams));

        if (stage_b > 0) {
            llama_context_params pf = params_orig;
            pf.n_batch      = params.n_batch;
            pf.n_ubatch     = params.n_ubatch; // both stages split a batch the same way
            pf.stage_il0    = 0;
            pf.stage_il1    = stage_b;
            pf.stage_device = 0;
            pf.samplers     = nullptr;
            pf.n_samplers   = 0;
            pf.embeddings   = false;
            pf.ctx_other    = nullptr;
            stage_first.reset(new llama_context(model, pf));
            stage_first->stage_ub_half = stage_ub_half;
            stage_first->stage_ub_full = stage_ub_full;
            memory.reset(new llama_memory_stage_pair(std::move(memory), stage_first->memory.get()));

            // the buffers between the stages are made by each decode for its ubatches (stage_buffers): none during the
            // reservation of the graphs, which reads a placeholder input
            for (int i = 0; i < 2; ++i) {
                stage_ev_read[i] = ggml_backend_event_new(model.devices[1].dev);
                if (!stage_ev_read[i]) {
                    throw std::runtime_error("failed to create the pipeline stage events");
                }
            }
        }
        // tensor-parallel decode: rank 1 is a child context over all layers on the second device,
        // run in lockstep by decode().
        if (tp_on) {
            llama_tp_set_rank(0);   // this thread builds rank 0's graphs
        }
        const bool tp_is_mtp = (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && llama_tp_draft_on() &&
                                llama_tp_draft_model_path() && llama_tp_draft_model_path()[0] != '\0');
        if (tp_on && model.arch == LLM_ARCH_QWEN4EXP && !model.hparams.no_alloc && params.tp_child == 0 && stage_b == 0 && params.stage_device < 0 &&
                (params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT || tp_is_mtp)) {
            llama_context_params pr = params_orig;
            pr.tp_child     = 1;
            pr.n_batch      = params.n_batch;
            pr.n_ubatch     = params.n_ubatch;
            pr.stage_il0    = 0;
            pr.stage_il1    = -1;
            pr.stage_device = -1;
            pr.samplers     = nullptr;
            pr.n_samplers   = 0;
            pr.embeddings   = false;
            pr.ctx_other    = (tp_is_mtp && params_orig.ctx_other) ? params_orig.ctx_other->tp_rank1 : nullptr;
            LLAMA_LOG_INFO("%s: tensor-parallel (%s): rank 1 loads its own sliced model on the second GPU\n",
                           __func__, tp_is_mtp ? "MTP draft" : "target");
            ggml_backend_dev_t dev0 = model.devices.empty() ? nullptr : model.devices[0].dev;
            ggml_backend_dev_t dev1 = nullptr;
            if (dev0) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev0);
                size_t gpu_seen = 0;
                for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
                    ggml_backend_dev_t d = ggml_backend_reg_dev_get(reg, i);
                    if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                        continue;
                    }
                    if (d == dev0) {
                        continue;
                    }
                    // skip any GPU already claimed by this model
                    bool claimed = false;
                    for (const auto & md : model.devices) {
                        if (md.dev == d) {
                            claimed = true;
                            break;
                        }
                    }
                    if (claimed) {
                        continue;
                    }
                    if (gpu_seen++ == 0) {
                        dev1 = d;
                        break;
                    }
                }
            }
            if (!dev1) {
                LLAMA_LOG_ERROR("%s: tensor-parallel: no second GPU found\n", __func__);
            } else {
                llama_model_params mp1 = llama_model_default_params();
                static ggml_backend_dev_t tp_devs[2];
                tp_devs[0] = dev1;
                tp_devs[1] = nullptr;
                mp1.devices   = tp_devs;
                mp1.tensor_buft_overrides = tp_is_mtp ? llama_tp_draft_buft_overrides() : llama_tp_buft_overrides();
                mp1.load_mtp  = tp_is_mtp;
                mp1.tp_rank   = 1;
                mp1.tp_nranks = 2;
                auto & r1_model = tp_is_mtp ? g_tp_rank1_dft_model : g_tp_rank1_model;
                auto & r1_ctx   = tp_is_mtp ? g_tp_rank1_dft_ctx   : g_tp_rank1_ctx;
                const char * r1_path = tp_is_mtp ? llama_tp_draft_model_path() : llama_tp_model_path();
                if (!r1_model) {
                    try {
                        r1_model.reset(llama_model_load_from_file(r1_path, mp1));
                        if (tp_is_mtp && r1_model && g_tp_rank1_model) {
                            if (!llama_model_share_mtp_io(r1_model.get(), g_tp_rank1_model.get())) {
                                LLAMA_LOG_ERROR("%s: tensor-parallel MTP: llama_model_share_mtp_io failed on rank 1\n", __func__);
                                r1_model.reset();
                            }
                        }
                    } catch (const std::exception & ex) {
                        LLAMA_LOG_ERROR("%s: tensor-parallel: rank 1 model load threw: %s\n", __func__, ex.what());
                    }
                }
                tp_model1 = r1_model.get();
                // rank 1's model load ran post_load on THIS thread; restore the main
                // thread's builder rank so rank 0's graphs stamp self_idx = 0
                llama_tp_set_rank(0);
                if (!tp_model1) {
                    LLAMA_LOG_ERROR("%s: tensor-parallel: rank 1 model load failed\n", __func__);
                } else {
                    // the child's graph reservation runs on THIS thread: stamp the builder
                    // as rank 1 so the cached graphs carry self_idx = 1
                    if (!r1_ctx) {
                        llama_tp_set_rank(1);
                        r1_ctx.reset(new llama_context(*tp_model1, pr));
                        llama_tp_set_rank(0);
                    }
                    tp_rank1 = r1_ctx.get();
                    if (tp_is_mtp && model.d2t && model.d2t->type == GGML_TYPE_I64 && model.d2t->ne[0] > 0) {
                        std::vector<int64_t> tmp((size_t) model.d2t->ne[0]);
                        ggml_backend_tensor_get(model.d2t, tmp.data(), 0, tmp.size() * sizeof(int64_t));
                        vtopk.d2t.resize(tmp.size());
                        for (size_t di = 0; di < tmp.size(); ++di) {
                            vtopk.d2t[di] = (llama_token) tmp[di];
                        }
                        LLAMA_LOG_INFO("%s: tensor-parallel MTP: cached %zu d2t entries for TP vtopk\n", __func__, vtopk.d2t.size());
                    }
                    // slot reuse edits the cache (seq_rm / seq_add) through this context's memory.
                    // rank 1 has its own cache; without the same edits its cells drift and a later
                    // batch fails to prepare (llama_memory_stage_pair forwards every sequence op)
                    if (tp_rank1->get_memory()) {
                        memory.reset(new llama_memory_stage_pair(std::move(memory), tp_rank1->get_memory()));
                    }
                }
            }
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        // the GPUs this context computes on (a pipeline stage: one of the model's devices only, llama_context_params::
        // stage_device); with the model's count, a stage took the pipeline path, which keeps one graph per output kind:
        // each verification of a different size (1 to 4 tokens) rebuilt and recaptured its graphs
        int n_gpu_backends = 0;
        for (auto & backend : backends) {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend.get())) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                n_gpu_backends++;
            }
        }
        // and the GPUs holding the model's weights: the MTP draft (one layer, on the target's last GPU) took the pipeline
        // path over the target's two devices, which costs its passes the small-graph cache (draft +12 % per step)
        std::set<ggml_backend_dev_t> weight_gpus;
        for (const auto & [buft, size] : model.memory_breakdown()) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            if (size > 0 && dev && !ggml_backend_buft_is_host(buft) && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                weight_gpus.insert(dev);
            }
        }
        bool pipeline_parallel =
            model.n_devices() > 1 && n_gpu_backends > 1 && weight_gpus.size() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            // with the experts in host memory (--cpu-moe) a layer split overlaps nothing: prefill at 19k to 120k equal
            // with and without it (2 x A4000), generation -6.5 % with it; the pipeline stages do that overlap
            !model.has_tensor_overrides();

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // deferred: the first decode reserves (sched_need_reserve is still set); the flash
        // attention check below needs an explicit choice, which auto FA only makes at reserve.
        // A measuring context (no_alloc, --fit) reserves now: it reports its compute buffer sizes and creates no cache
        if (!params.defer_reserve || cparams.auto_fa || model.hparams.no_alloc) {
            sched_reserve();
        } else {
            LLAMA_LOG_INFO("%s: graph reserve deferred to the first decode\n", __func__);
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    if (tp_thread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(tp_mtx);
            tp_quit = true;
        }
        tp_cv.notify_all();
        tp_thread.join();
    }
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // the nextn staging buffer is borrowed from the MoE cache session: given back before it goes, once the draft read it
    h_stage_release();
    if (h_stage_ready) { ggml_backend_event_free(h_stage_ready); h_stage_ready = nullptr; }
    if (h_stage_done)  { ggml_backend_event_free(h_stage_done);  h_stage_done  = nullptr; }
    if (dflash_ev) {
        if (dflash_tgt && dflash_tgt->dflash_wait_ev == dflash_ev) {
            dflash_tgt->dflash_wait_ev = nullptr;
        }
        ggml_backend_event_free(dflash_ev);
        dflash_ev = nullptr;
    }

    // the first pipeline stage goes first: its copies land in this context's buffers. The boundary buffers before it:
    // they are borrowed from its MoE cache session and from this context's, both destroyed with their schedulers, and
    // freed with the members they handed their bytes back to destroyed sessions (a segfault at shutdown)
    if (stage_first) {
        stage_first->synchronize();
        for (int i = 0; i < 2; i++) {
            stage_buf_out[i].reset();
            stage_buf_in [i].reset();
        }
        stage_first.reset();
    }
    for (auto & ev : stage_ev_read) {
        if (ev) {
            ggml_backend_event_free(ev);
            ev = nullptr;
        }
    }
    if (tp_rank1) {
        // Tear down rank-1 child context and model before rank-0 model teardown and before
        // process exit (avoids ROCm/CUDA static-destruction hangs during atexit).
        memory.reset();
        if (tp_rank1 == g_tp_rank1_dft_ctx.get()) {
            g_tp_rank1_dft_ctx.reset();
            g_tp_rank1_dft_model.reset();
        } else if (tp_rank1 == g_tp_rank1_ctx.get()) {
            g_tp_rank1_dft_ctx.reset();
            g_tp_rank1_dft_model.reset();
            g_tp_rank1_ctx.reset();
            g_tp_rank1_model.reset();
        }
        tp_rank1  = nullptr;
        tp_model1 = nullptr;
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    // no scheduler: the reserve was deferred and no decode ran (a draft model that failed to load)
    if (!model.hparams.no_alloc && !opt_ctx && sched) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);

    // the scheduler before the backends: 'backends' is declared after 'sched', so the members'
    // destruction would free the backends first, and freeing the compute buffers borrowed from
    // the MoE cache hands their backend back to the cache (use after free: an intermittent
    // segfault at shutdown)
    sched.reset();
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", func);
        resolve(llm_fused_op_gdn_ar_probe, cparams.fused_gdn_ar);
        resolve(llm_fused_op_gdn_ch_probe, cparams.fused_gdn_ch);
        cparams.auto_fgdn = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

static bool llama_model_has_cacheable_moe_weights(
        const llama_model & model, llama_moe_cache_mode mode, size_t budget_mib,
        const std::vector<ggml_backend_t> & backends) {
    if (mode == LLAMA_MOE_CACHE_MODE_OFF ||
        !ggml_moe_cache.query_config || !ggml_moe_cache.query_device ||
        !ggml_moe_cache.query_shape) {
        return false;
    }

    ggml_moe_cache_config config = {};
    const int automatic = mode == LLAMA_MOE_CACHE_MODE_UNSPECIFIED
        ? -1 : mode == LLAMA_MOE_CACHE_MODE_AUTO;
    if (!ggml_moe_cache.query_config(automatic, budget_mib, &config)) {
        return false;
    }

    std::vector<int32_t> physical_devices;
    size_t min_expert_bytes = 0;
    for (ggml_backend_t backend : backends) {
        ggml_backend_dev_t device = backend ? ggml_backend_get_device(backend) : nullptr;
        if (!device) {
            continue;
        }
        ggml_moe_cache_device_caps caps = {};
        if (!ggml_moe_cache.query_device(device, &config, &caps) ||
            std::find(physical_devices.begin(), physical_devices.end(),
                    caps.physical_device) != physical_devices.end()) {
            continue;
        }
        physical_devices.push_back(caps.physical_device);
        min_expert_bytes = std::max(min_expert_bytes, caps.min_expert_bytes);
    }
    if ((int) physical_devices.size() < config.min_devices) {
        return false;
    }

    for (const auto & entry : model.tensors_by_name) {
        const std::string & name = entry.first;
        const ggml_tensor * tensor = entry.second;
        if (!tensor || (name.find("_exps") == std::string::npos &&
                        name.find("_chexps") == std::string::npos) ||
            ggml_n_dims(tensor) != 3 || tensor->ne[0] <= 0 ||
            tensor->ne[1] <= 0 || tensor->ne[2] <= 0 ||
            tensor->nb[2] < ggml_moe_cache_effective_min_expert_bytes(tensor->type,
                config.min_expert_explicit, min_expert_bytes)) {
            continue;
        }

        ggml_backend_buffer_t buffer = tensor->view_src
            ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !ggml_backend_buffer_is_host(buffer) ||
            ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }

        ggml_moe_cache_shape_caps shape = {};
        if (ggml_moe_cache.query_shape(
                    tensor->type, tensor->ne[0], tensor->ne[1], tensor->ne[2],
                    tensor->nb[2], &shape)) {
            const size_t slab_bytes = std::max(
                    shape.pool_bytes, config.minimum_slab_bytes);
            if (config.budget_bytes > 0 &&
                (shape.scratch_bytes > config.budget_bytes ||
                 slab_bytes > config.budget_bytes - shape.scratch_bytes)) {
                continue;
            }
            return true;
        }
    }
    return false;
}

// the model's expert tensors in host memory (all layers, whichever GPU computes them): their page-rounded ranges merged
// (a packed layer's three tensors share one), for the MoE cache's host RAM decision (ggml_moe_cache.host_experts)
static size_t llama_model_host_expert_bytes(const llama_model & model) {
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    for (const auto & entry : model.tensors_by_name) {
        const std::string & name = entry.first;
        const ggml_tensor * tensor = entry.second;
        if (!tensor || !tensor->data || (name.find("_exps") == std::string::npos && name.find("_chexps") == std::string::npos) ||
            ggml_n_dims(tensor) != 3) {
            continue;
        }
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !ggml_backend_buffer_is_host(buffer) ||
            ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }
        const uintptr_t b = (uintptr_t) tensor->data;
        ranges.push_back({b & ~(uintptr_t) 4095, (b + ggml_nbytes(tensor) + 4095) & ~(uintptr_t) 4095});
    }
    std::sort(ranges.begin(), ranges.end());
    size_t bytes = 0;
    uintptr_t end = 0;
    for (const auto & r : ranges) {
        const uintptr_t b = std::max(r.first, end);
        bytes += r.second > b ? r.second - b : 0;
        end = std::max(end, r.second);
    }
    return bytes;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    uint32_t n_tokens = std::min(cparams.n_ctx, ubatch_reserved());

    const size_t max_nodes = this->graph_max_nodes(n_tokens);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    // the graph capacity: the kept scheduler's while it holds the new worst case, else the worst case with room for a few
    // more nodes (a change of sampler chain); the graph results of that capacity are kept and cleared, not made again (each
    // holds ggml_tensor_overhead() x nodes of metadata, ~140 MiB at -ub 9536, ~100 ms to free and fill again)
    const size_t cap_nodes = sched && sched_max_nodes >= max_nodes ? sched_max_nodes : max_nodes + 1024;
    for (auto & res : gf_res_prev) {
        if (res && (size_t) res->get_max_nodes() == cap_nodes) {
            res->reset();
        } else {
            res.reset();
        }
    }
    gf_res_small.clear();
    if (gf_res_reserve && (size_t) gf_res_reserve->get_max_nodes() == cap_nodes) {
        gf_res_reserve->reset();
    } else {
        gf_res_reserve.reset(new llm_graph_result(cap_nodes));
    }
    sampling.samplers_reserved = sampling.samplers;
    gf_res_prev_active = nullptr;

    const bool moe_cache_eligible = llama_model_has_cacheable_moe_weights(
            model, cparams.moe_cache_mode, cparams.moe_cache_budget_mib, backend_ptrs);
    const ggml_moe_cache_mode moe_cache_mode = moe_cache_eligible
        ? (ggml_moe_cache_mode) cparams.moe_cache_mode : GGML_MOE_CACHE_MODE_OFF;
    const char * moe_cache_requested = "provider";
    switch (cparams.moe_cache_mode) {
        case LLAMA_MOE_CACHE_MODE_OFF:  moe_cache_requested = "off";  break;
        case LLAMA_MOE_CACHE_MODE_AUTO: moe_cache_requested = "auto"; break;
        case LLAMA_MOE_CACHE_MODE_ON:   moe_cache_requested = "on";   break;
        case LLAMA_MOE_CACHE_MODE_UNSPECIFIED: break;
    }
    LLAMA_LOG_INFO("%s: MoE cache requested=%s resolved=%s reserve=%zu MiB\n",
            __func__, moe_cache_requested, moe_cache_eligible ? moe_cache_requested : "off", cparams.moe_cache_reserve_mib);

    const auto set_moe_cache = [&]() {
        ggml_backend_sched_set_moe_cache(
                sched.get(), moe_cache_mode,
                cparams.moe_cache_budget_mib,
                cparams.moe_cache_reserve_mib,
                cparams.moe_cache_expert_parallel,
                cparams.moe_cache_cpu_overlap,
                cparams.moe_cache_profile_path.empty() ? nullptr : cparams.moe_cache_profile_path.c_str());
        // the experts' host RAM is decided once for every card of the session: their total and the GPUs, known here only
        // (a pipeline stage's scheduler sees its own layers)
        int n_gpus = 0;
        for (const auto & d : model.devices) {
            n_gpus += !d.is_meta && ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU;
        }
        ggml_backend_sched_moe_cache_host_experts(sched.get(), llama_model_host_expert_bytes(model), n_gpus);
        // the end of the KV cache lent to the new session (GGML_CUDA_MOE_CACHE_KV_LEND=1): its tensors registered
        // before the pools are built; a tensor shared by two caches once
        if (memory) {
            std::vector<std::pair<const ggml_tensor *, size_t>> kv;
            memory->get_lendable_kv(kv);
            std::vector<const void *> seen;
            for (const auto & [t, row_bytes] : kv) {
                if (std::find(seen.begin(), seen.end(), t->data) == seen.end()) {
                    seen.push_back(t->data);
                    ggml_backend_sched_moe_cache_kv_register(sched.get(), t, row_bytes);
                }
            }
        }
    };

    // a scheduler kept whose compute buffers are borrowed from the MoE cache measures the new worst case without
    // allocating it (a change of sampler chain, of a pipeline stage's ubatch): allocated, it took the reservation's whole
    // ubatch from the cache, evicting experts, and the next prompt kept it all when shorter (as Strata, which lays out its
    // buffers for each prompt's chunk only); the next graph takes what it needs. LLAMA_RESERVE_MEASURE=0: allocated
    static const bool reserve_measure = !getenv("LLAMA_RESERVE_MEASURE") || atoi(getenv("LLAMA_RESERVE_MEASURE")) != 0;
    // not for a context on another's cache (the MTP draft): its reservation sizes one buffer for all of its batch shapes,
    // whose graphs are replayed as captured
    const bool measure_kept = reserve_measure && !moe_cache_shared && sched && sched_max_nodes >= max_nodes &&
        ggml_backend_sched_compute_borrowed(sched.get());
    if (measure_kept) {
        LLAMA_LOG_INFO("%s: compute buffers borrowed: no worst case reserved, the next graph takes what it needs\n", __func__);
    }

    // a scheduler of the same size is kept: its compute buffers are reused if the new worst case fits (a new one
    // freed them and allocated buffers of the same size, both counted for a moment by the driver: a 694 MiB step
    // above the VRAM peak when the MTP draft re-reserves for its backend sampler)
    // kept while its graph capacity holds the new worst case: a sampler chain changes it by a few nodes (381 443 to 381 449
    // at -ub 9536), and a scheduler made again at each change of chain took the reservation's whole worst case from the
    // cache again; a new one is made with room for such changes
    if (sched && sched_max_nodes >= max_nodes) {
        ggml_backend_sched_reset(sched.get());
    } else {
        // a new scheduler: its MoE cache session carries over (contents kept, not resized on a free-memory
        // figure that lags behind the frees of the old scheduler)
        void * moe_cache_kept = sched ? ggml_backend_sched_detach_moe_cache(sched.get()) : nullptr;
        sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), cap_nodes, cparams.pipeline_parallel, cparams.op_offload));
        sched_max_nodes = cap_nodes;
        if (!moe_cache_guest_weights.empty()) {
            ggml_backend_sched_set_moe_guest_weights(sched.get(), moe_cache_guest_weights.data(), (int) moe_cache_guest_weights.size());
        }
        if (moe_cache_shared) {
            ggml_backend_sched_share_moe_cache(sched.get(), moe_cache_shared);
        } else if (moe_cache_kept) {
            ggml_backend_sched_attach_moe_cache(sched.get(), moe_cache_kept);
        } else {
            set_moe_cache();
        }
    }

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // the fused ops were checked against the placement when this scheduler first reserved: it has not changed
    if (!measure_kept) {
        resolve_fused_ops(mctx.get(), n_seqs);
    }

    // reserve worst-case graph
    const bool split_only = model.hparams.no_alloc || sched_measure_only || measure_kept;
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // compute buffers borrowed and the scheduler kept: no worst-case graph is built at all (~130 ms at -ub 9536 for a
    // change of sampler chain), the next graph is split and allocated when it runs
    if (!measure_kept) {
    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                split_only, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), cap_nodes, false, cparams.op_offload));
                sched_max_nodes = cap_nodes;
                set_moe_cache();
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            // A batch's tensors grow with it: on a small card no pool of the MoE cache may hold one of them in one
            // piece (the routed experts' outputs before their weighted sum, n_embd x n_expert_used x n_ubatch: 931 MiB
            // at 9536 on a 12 GB card), and nothing else has room. The batch is halved until the graph fits;
            // the prompt is then split into more batches (slower prefill), generation is unchanged.
            // pipeline stages reserved for their whole ubatch: back at the half they split a short batch into first
            if (!gf && n_tokens > cparams.n_ubatch) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, pipeline stages kept at ubatch %u\n", __func__, cparams.n_ubatch);
                stage_ub_full = stage_ub_half;
                n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
                gf = graph_reserve(n_tokens, n_seqs, std::min(n_tokens, cparams.n_outputs_max), mctx.get());
            }
            while (!gf && cparams.n_ubatch > 512) {
                cparams.n_ubatch = std::max<uint32_t>(512, cparams.n_ubatch / 2 / 256 * 256);
                n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying with n_ubatch = %u\n", __func__, cparams.n_ubatch);
                gf = graph_reserve(n_tokens, n_seqs, std::min(n_tokens, cparams.n_outputs_max), mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        // the device compute buffer of a full ubatch (ubatch_fit's deferred line)
        if (!model.hparams.no_alloc) {
            size_t b = 0;
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                if (!ggml_backend_buft_is_host(backend_buft[i])) {
                    b = std::max(b, ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]));
                }
            }
            ub_cb_full_bytes = b;
        }
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), split_only);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    LLAMA_LOG_INFO("%s: graph nodes: prompt %d (%u tokens), generation %d; capacity %zu (%u tensors)\n", __func__, n_nodes_pp, n_tokens, n_nodes_tg,
            cap_nodes, (unsigned) model.n_tensors());
    // the device compute buffer of a prompt ubatch as a + b x tokens (ubatch_fit, ub_line_measure)
    if (!model.hparams.no_alloc && ub_cb_per_token == 0.0 && n_tokens >= 2048 && cparams.causal_attn &&
            ggml_backend_sched_compute_borrowed(sched.get())) {
        // measured now only if the cache cannot lend a full ubatch now (the bytes allocated for it at the first
        // reservation, which hold more than its live peak, with ubatch_fit's margin); else at the first ubatch_fit that
        // finds it short (ub_line_measure): never on a card where a full ubatch always fits (72 ms at -ub 4096, 127 at
        // -ub 32768 of the server's start, Qwen4-35B-A3B)
        ub_line_tokens = n_tokens;
        ub_line_seqs   = n_seqs;
        const size_t room = ggml_backend_sched_compute_room(sched.get());
        if (ub_cb_full_bytes == 0 || room == SIZE_MAX || (double) room < ub_fit_need((double) ub_cb_full_bytes)) {
            ub_line_measure(mctx.get(), n_tokens, n_seqs);
        } else {
            LLAMA_LOG_INFO("%s: prompt compute buffer line deferred: the cache can lend %.0f MiB, a full ubatch takes %.0f MiB\n",
                    __func__, room / 1048576.0, ub_cb_full_bytes / 1048576.0);
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), split_only);
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), split_only);
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }

        // A single-sequence ubatch can build a larger graph than a multi-sequence one:
        // some models only take their sparse-selection path when every token belongs to
        // one sequence (qwen4exp QSA: its per-cell score and mask tensors grow with n_kv).
        // Reserve that case too, so the compute buffer never has to grow during a long
        // prompt; the allocator keeps the largest of the reservations.
        if (n_seqs > 1 && model.arch != LLM_ARCH_MINIMAX_01) {
            gf = graph_reserve(n_tokens, 1, n_outputs_pp, mctx.get(), split_only);
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers (single sequence)");
            }
        }
    }

    } // !measure_kept

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    if (!measure_kept) {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    kv_lent_from_update();

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());
    if (tp_rank1) {
        tp_rank1->synchronize();
        llama_tp_check();
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        reset_graph_results();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (gf && n_seqs > 1 && model.arch != LLM_ARCH_MINIMAX_01) {
            // same single-sequence worst case as at context creation
            gf = graph_reserve(n_tokens, 1, std::min(n_outputs_max, n_tokens), mctx.get());
        }
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    vtopk_materialize();
    output_reorder();

    return logits.data;
}

// the full rows of a decode whose outputs were summarized (vocab top-k): copied now from each device's copy of its half
void llama_context::vtopk_materialize() {
    if (!vtopk.active || vtopk.full) {
        return;
    }
    synchronize();
    const int64_t n_vocab = model.vocab.n_tokens();
    GGML_ASSERT(logits.data && (int64_t) logits.size >= vtopk.n_rows * n_vocab);
    if (!vtopk.d2t.empty()) {
        const int64_t n_raw = (int64_t) vtopk.d2t.size();
        std::vector<float> raw((size_t) vtopk.n_rows * (size_t) n_raw);
        GGML_ASSERT(llama_tp_vtopk_fetch(vtopk.backend[0], vtopk.n_rows, vtopk.half_v, raw.data(), n_raw));
        GGML_ASSERT(llama_tp_vtopk_fetch(vtopk.backend[1], vtopk.n_rows, vtopk.half_v, raw.data() + vtopk.half_v, n_raw));
        ggml_backend_synchronize(vtopk.backend[0]);
        ggml_backend_synchronize(vtopk.backend[1]);
        std::fill(logits.data, logits.data + (size_t) vtopk.n_rows * (size_t) n_vocab, -INFINITY);
        for (int r = 0; r < vtopk.n_rows; ++r) {
            float * dst_r = logits.data + (int64_t) r * n_vocab;
            const float * src_r = raw.data() + (int64_t) r * n_raw;
            for (int64_t c = 0; c < n_raw; ++c) {
                const llama_token tid = vtopk.d2t[(size_t) c];
                if (tid >= 0 && tid < n_vocab) {
                    dst_r[tid] = src_r[c];
                }
            }
        }
    } else {
        GGML_ASSERT(llama_tp_vtopk_fetch(vtopk.backend[0], vtopk.n_rows, vtopk.half_v, logits.data, n_vocab));
        GGML_ASSERT(llama_tp_vtopk_fetch(vtopk.backend[1], vtopk.n_rows, vtopk.half_v, logits.data + vtopk.half_v, n_vocab));
        ggml_backend_synchronize(vtopk.backend[0]);
        ggml_backend_synchronize(vtopk.backend[1]);
    }
    vtopk.full    = true;
    vtopk.n_full += vtopk.n_rows;
}

// the two ranks' summaries of each row as one: the candidates of both (sorted by logit, then id), every other token at
// or below the larger of the two K-th values; the maximum, first argmax and log-sum-exp of the whole row
void llama_context::vtopk_merge() {
    if (vtopk.merged) {
        return;
    }
    const int R  = vtopk.n_rows;
    const int K2 = 2 * GGML_CUDA_VTOPK_K;
    vtopk.ids.resize((size_t) R * K2);
    vtopk.vals.resize((size_t) R * K2);
    vtopk.n.resize(R);
    vtopk.thresh.resize(R);
    vtopk.maxv.resize(R);
    vtopk.lse.resize(R);
    vtopk.argmax.resize(R);
    const auto * a = (const ggml_cuda_vtopk_row *) vtopk.h[0];
    const auto * b = (const ggml_cuda_vtopk_row *) vtopk.h[1];
    for (int r = 0; r < R; ++r) {
        const ggml_cuda_vtopk_row & x = a[r];
        const ggml_cuda_vtopk_row & y = b[r];
        llama_token * ids = vtopk.ids.data()  + (size_t) r * K2;
        float       * val = vtopk.vals.data() + (size_t) r * K2;
        const auto map_id = [&](int32_t raw_id) -> llama_token {
            if (raw_id < 0) {
                return LLAMA_TOKEN_NULL;
            }
            if (!vtopk.d2t.empty()) {
                return (size_t) raw_id < vtopk.d2t.size() ? vtopk.d2t[(size_t) raw_id] : LLAMA_TOKEN_NULL;
            }
            return (llama_token) raw_id;
        };
        int i = 0, j = 0, k = 0;
        while (i < x.n || j < y.n) {
            const bool take_x = j >= y.n || (i < x.n && (x.logits[i] > y.logits[j] ||
                                (x.logits[i] == y.logits[j] && map_id(x.ids[i]) <= map_id(y.ids[j]))));
            if (take_x) {
                ids[k] = map_id(x.ids[i]);
                val[k] = x.logits[i];
                ++i;
            } else {
                ids[k] = map_id(y.ids[j]);
                val[k] = y.logits[j];
                ++j;
            }
            ++k;
        }
        vtopk.n[r] = k;
        float t = std::max(x.kth, y.kth);
        if (std::isnan(x.kth) || std::isnan(y.kth)) {
            t = INFINITY;   // nothing can be decided from the list
        }
        vtopk.thresh[r] = t;
        const llama_token ax = map_id(x.argmax);
        const llama_token ay = map_id(y.argmax);
        if (ax == LLAMA_TOKEN_NULL && ay == LLAMA_TOKEN_NULL) {
            vtopk.argmax[r] = LLAMA_TOKEN_NULL;
            vtopk.maxv[r]   = -INFINITY;
        } else if (ay == LLAMA_TOKEN_NULL || (ax != LLAMA_TOKEN_NULL &&
                   (x.max_logit > y.max_logit || (x.max_logit == y.max_logit && ax <= ay)))) {
            vtopk.argmax[r] = ax;
            vtopk.maxv[r]   = x.max_logit;
        } else {
            vtopk.argmax[r] = ay;
            vtopk.maxv[r]   = y.max_logit;
        }
        const float M = std::max(x.lse, y.lse);
        vtopk.lse[r] = M == -INFINITY ? -INFINITY : M + std::log(std::exp(x.lse - M) + std::exp(y.lse - M));
    }
    vtopk.merged = true;
    static const bool stats = getenv("LLAMA_TP_VOCAB_TOPK_STATS") && atoi(getenv("LLAMA_TP_VOCAB_TOPK_STATS")) != 0;
    static uint64_t next_report = 1;
    if (stats && vtopk.n_fast >= next_report) {
        next_report = vtopk.n_fast < 4096 ? vtopk.n_fast * 4 : vtopk.n_fast + 4096;
        LLAMA_LOG_INFO("%s: vtopk (d2t=%zu): %llu rows summarized, %llu copied in full\n", __func__,
                vtopk.d2t.size(), (unsigned long long) vtopk.n_fast, (unsigned long long) vtopk.n_full);
    }
}

bool llama_context::get_logits_topk_ith(int32_t i, const llama_token ** ids, const float ** vals, int32_t * n, float * thresh,
                                        llama_token * argmax, float * max_logit, float * lse) {
    if (!vtopk.active) {
        return false;
    }
    output_reorder();   // (a reordering materializes and drops the summaries)
    if (!vtopk.active) {
        return false;
    }
    int64_t j = -1;
    try {
        j = output_resolve_row(i);
    } catch (const std::exception &) {
        return false;
    }
    if (j < 0 || j >= vtopk.n_rows) {
        return false;
    }
    vtopk_merge();
    const size_t off = (size_t) j * 2 * GGML_CUDA_VTOPK_K;
    if (ids)       { *ids       = vtopk.ids.data() + off; }
    if (vals)      { *vals      = vtopk.vals.data() + off; }
    if (n)         { *n         = vtopk.n[j]; }
    if (thresh)    { *thresh    = vtopk.thresh[j]; }
    if (argmax)    { *argmax    = vtopk.argmax[j]; }
    if (max_logit) { *max_logit = vtopk.maxv[j]; }
    if (lse)       { *lse       = vtopk.lse[j]; }
    return true;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    vtopk_materialize();
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value;

    // TODO: not sure yet if we want to reserve here
    //sched_need_reserve = true;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;
    if (tp_rank1) {
        tp_rank1->set_embeddings_nextn(value, masked);
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;
}

void llama_context::set_embeddings_layer_inp_tail(uint32_t n_tail) {
    cparams.embeddings_layer_inp_tail = n_tail;
    sched_need_reserve = true;
}

bool llama_context::set_dflash_feat_from(llama_context & tgt, const int32_t * layer_ids, uint32_t n_layers, int64_t row0,
                                         int64_t n_rows) {
    dflash_src = {};
    if (!layer_ids || n_layers == 0 || n_layers > 8 || !tgt.layer_inp_dev_backend || n_rows <= 0) {
        return false;
    }
    // the rows asked for, all on the device
    if (row0 < tgt.layer_inp_dev_row0 || row0 + n_rows > tgt.layer_inp_dev_row0 + tgt.layer_inp_dev_rows) {
        return false;
    }
    for (uint32_t k = 0; k < n_layers; ++k) {
        const int32_t lid = layer_ids[k];
        if (lid < 0 || (size_t) lid >= tgt.layer_inp_dev.size() || !tgt.layer_inp_dev[lid]) {
            dflash_src = {};
            return false;
        }
        dflash_src.src[k] = tgt.layer_inp_dev[lid];
    }
    // this context's backend on the device of the target's rows
    ggml_backend_dev_t dev = ggml_backend_get_device(tgt.layer_inp_dev_backend);
    ggml_backend_t dst = nullptr;
    for (auto & b : backends) {
        if (ggml_backend_get_device(b.get()) == dev) {
            dst = b.get();
        }
    }
    if (!dst) {
        dflash_src = {};
        return false;
    }
    // the target's graph done before the draft's stream copies its rows
    tgt.synchronize();
    dflash_tgt = &tgt;
    static bool logged = false;
    if (!logged) {
        logged = true;
        LLAMA_LOG_INFO("%s: the DFlash draft reads the target's features on the device (%u layers, %lld rows)\n",
                __func__, n_layers, (long long) tgt.layer_inp_dev_rows);
    }
    dflash_src.n_src       = (int) n_layers;
    dflash_src.n_rows      = tgt.layer_inp_dev_rows;
    dflash_src.row_base    = row0 - tgt.layer_inp_dev_row0;
    dflash_src.backend_dst = dst;
    return true;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

bool llama_context::set_mtp_h_from(llama_context & tgt, const float * row_first) {
    if (!row_first) {
        return false;
    }
    if (!tgt.h_nextn_dev) {
        // the rows in the target's host output buffer, in batch order: copied to this context's GPU (where the
        // graph's callback puts its input, mtp_h_input_dev)
        if (tgt.h_nextn_host_rows <= 0 || !tgt.embd_nextn.data) {
            return false;
        }
        ggml_backend_t dst = nullptr;
        for (auto & b : backends) {
            if (ggml_backend_dev_type(ggml_backend_get_device(b.get())) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                dst = b.get();
                break;
            }
        }
        if (!dst) {
            return false;
        }
        tgt.synchronize();
        static bool logged = false;
        if (!logged) {
            logged = true;
            LLAMA_LOG_INFO("%s: the draft reads the target's hidden rows from its host output buffer (%lld rows)\n",
                    __func__, (long long) tgt.h_nextn_host_rows);
        }
        mtp_h_src = {};
        mtp_h_src.n_rows      = tgt.h_nextn_host_rows;
        mtp_h_src.row_first   = row_first;
        mtp_h_src.backend_dst = dst;
        mtp_h_src.host        = tgt.embd_nextn.data;
        if (tp_rank1) {
            ggml_backend_t dst1 = nullptr;
            for (auto & b : tp_rank1->backends) {
                if (ggml_backend_dev_type(ggml_backend_get_device(b.get())) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    dst1 = b.get();
                    break;
                }
            }
            if (dst1) {
                tp_rank1->mtp_h_src = mtp_h_src;
                tp_rank1->mtp_h_src.backend_dst = dst1;
            }
        }
        return true;
    }
    // this context's backend on the device of the target's rows
    ggml_backend_dev_t dev = ggml_backend_get_device(tgt.h_nextn_backend);
    ggml_backend_t dst = nullptr;
    for (auto & b : backends) {
        if (ggml_backend_get_device(b.get()) == dev) {
            dst = b.get();
        }
    }
    if (!dst) {
        return false;
    }
    tgt.synchronize();
    mtp_h_src = { tgt.h_nextn_dev, tgt.h_nextn_dev_rows, row_first, 0, tgt.h_nextn_backend, dst };
    if (tp_rank1) {
        ggml_backend_t dst1 = nullptr;
        for (auto & b : tp_rank1->backends) {
            if (ggml_backend_dev_type(ggml_backend_get_device(b.get())) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                dst1 = b.get();
                break;
            }
        }
        if (dst1) {
            tp_rank1->mtp_h_src = { tgt.h_nextn_dev, tgt.h_nextn_dev_rows, row_first, 0, tgt.h_nextn_backend, dst1 };
        }
    }
    return true;
}

// one device too, the MTP draft takes the nextn rows of a batch of several ubatches ubatch by ubatch on the device
// (nextn_cb), as the pipeline stages do, instead of their round trip through the host output buffer (the target's 390 MB
// per 9536-token ubatch down, the draft's whole batch back up after the batch); LLAMA_MTP_ROWS_CB_SINGLE=0 restores the
// round trip. LLAMA_MTP_ROWS_ASYNC=1 implies it (the draft then reads a staging copy of the rows, without the target
// waiting for it)
static bool llama_mtp_rows_cb_single() {
    static const bool on = !(getenv("LLAMA_MTP_ROWS_CB_SINGLE") && atoi(getenv("LLAMA_MTP_ROWS_CB_SINGLE")) == 0) ||
                           (getenv("LLAMA_MTP_ROWS_ASYNC")      && atoi(getenv("LLAMA_MTP_ROWS_ASYNC"))     != 0);
    return on;
}

void llama_context::set_nextn_rows_cb(llama_nextn_rows_cb cb, void * user) {
    nextn_cb      = cb;
    nextn_cb_user = user;
    // with the stages, the host buffer holds the rows of one ubatch (a batch the cb does not take grows it at decode)
    nextn_rows_want = cb && (stage_first || llama_mtp_rows_cb_single()) ? (int64_t) cparams.n_ubatch : -1;
}

bool llama_context::set_mtp_h_rows(const ggml_tensor * rows, int64_t n_rows, ggml_backend_t backend, const float * row_first) {
    if (!rows || !backend || !row_first || n_rows <= 0 || !ggml_is_contiguous(rows)) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_t dst = nullptr;
    for (auto & b : backends) {
        if (ggml_backend_get_device(b.get()) == dev) {
            dst = b.get();
        }
    }
    if (!dst) {
        return false;
    }
    mtp_h_src = { rows, n_rows, row_first, 0, backend, dst };
    if (tp_rank1) {
        ggml_backend_t dst1 = nullptr;
        for (auto & b : tp_rank1->backends) {
            if (ggml_backend_dev_type(ggml_backend_get_device(b.get())) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                dst1 = b.get();
                break;
            }
        }
        if (dst1) {
            tp_rank1->mtp_h_src = { rows, n_rows, row_first, 0, backend, dst1 };
        }
    }
    return true;
}

bool llama_context::set_mtp_h_rows_ev(const ggml_tensor * rows, int64_t n_rows, ggml_backend_t backend, const float * row_first,
        ggml_backend_event_t ev_ready) {
    if (!set_mtp_h_rows(rows, n_rows, backend, row_first)) {
        return false;
    }
    if (ev_ready) {
        if (tp_rank1) {
            // cross-GPU sync once per prefill ubatch so rank 1's copy sees the staged rows
            ggml_backend_event_synchronize(ev_ready);
        } else {
            // the draft's copies go on its stream (llm_graph_input_embd::set_input): behind the target's staging copy
            ggml_backend_event_wait(mtp_h_src.backend_dst, ev_ready);
        }
    }
    return true;
}

bool llama_context::mtp_h_rows_record(ggml_backend_t backend, ggml_backend_event_t ev) {
    if (!backend || !ev) {
        return false;
    }
    if (tp_rank1) {
        tp_rank1->synchronize();
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    for (auto & b : backends) {
        if (ggml_backend_get_device(b.get()) == dev) {
            ggml_backend_event_record(ev, b.get());
            return true;
        }
    }
    return false;
}

void llama_context::h_stage_release() {
    if (h_stage_busy && h_stage_done) {
        ggml_backend_event_synchronize(h_stage_done);
    }
    h_stage_busy = false;
    h_stage = nullptr;
    h_stage_buf.reset();
    h_stage_ctx.reset();
    h_stage_backend = nullptr;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph
    //sched_need_reserve = true;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    // the sampler this sequence already has: the reservation and the graphs stand
    if (sampler) {
        const auto it = sampling.samplers.find(seq_id);
        if (it != sampling.samplers.end() && it->second == sampler) {
            return true;
        }
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        // the reservation made with this very sampler still holds (a server slot gives its shared greedy chain back at
        // each request, having taken it off at the previous one's release)
        const auto it = sampling.samplers_reserved.find(seq_id);
        if (it == sampling.samplers_reserved.end() || it->second != sampler) {
            sched_need_reserve = true;
        }

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    // no reservation to take a sampler off: the graph without it is smaller than the one reserved (its own graphs are
    // rebuilt, their sampler maps differ)

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

// the row from which the KV cache's tensors are lent to the MoE expert cache, once the pools exist: the cache's own
// writes (clear, shift) stop below it
void llama_context::kv_lent_from_update() {
    if (memory && sched) {
        memory->set_kv_lent_from((uint32_t) ggml_backend_sched_moe_cache_kv_first_lent_row(sched.get()));
    }
}

// every KV tail lent to a MoE expert cache session goes back to the KV before a state restore writes into it. In a
// pipeline the first stage owns a second session, and under tensor parallel rank 1's child context owns a second
// session (each with its own scheduler and lent tail), and llama_memory_stage_pair::state_read / TP state restore
// writes their KV too: without this the restore tramples live expert entries, and the next ubatch's take evacuates
// the trampled bytes as experts and zeroes the restored rows
void llama_context::kv_release_all() {
    ggml_backend_sched_moe_cache_kv_set_rows(sched.get(), INT64_MAX / 2);
    if (stage_first && stage_first->sched) {
        ggml_backend_sched_moe_cache_kv_set_rows(stage_first->sched.get(), INT64_MAX / 2);
    }
    if (tp_rank1 && tp_rank1->sched) {
        ggml_backend_sched_moe_cache_kv_set_rows(tp_rank1->sched.get(), INT64_MAX / 2);
    }
}

// DIAGNOSTIC (LLAMA_UBATCH_TIMING=1): the host's phases of each ubatch of more than 1024 tokens (memory, graph build,
// allocation, inputs, KV lending, launch, the wait for the GPU and the outputs' extraction after it), in ms
static bool llama_ubatch_timing() {
    static const bool on = getenv("LLAMA_UBATCH_TIMING") && atoi(getenv("LLAMA_UBATCH_TIMING")) != 0;
    return on;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret, bool launch) {
    const bool ut = llama_ubatch_timing() && ubatch.n_tokens > 1024;
    int64_t ut_t[8] = {};
    if (ut) { ut_t[0] = ggml_time_us(); }
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }


    const bool small = !cparams.pipeline_parallel && ubatch.n_tokens <= LLAMA_GRAPH_SMALL_MAX_TOKENS;
    auto * res = small ? get_gf_res_small(ubatch) : get_gf_res_prev();
    ggml_backend_sched_set_small(sched.get(), small);
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    bool reuse = !graph_reuse_disable && res->can_reuse(gparams);
    // a pipeline stage's graph reads or writes the buffers between the stages through views: kept only for the same ones
    if (reuse && (cparams.stage_in || cparams.stage_out)) {
        const auto it = stage_graph_bufs.find(res);
        reuse = it != stage_graph_bufs.end() && it->second.first == cparams.stage_in && it->second.second == cparams.stage_out;
    }
    if (reuse && gf_res_prev_active != res) {
        // the graph of another shape ran since: its kept split and allocation, if the buffers have not moved
        reuse = small && ggml_backend_sched_plan_use(sched.get(), gf);
        if (reuse) {
            gf_res_prev_active = res;
        }
    }

    if (reuse) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        ggml_backend_sched_plan_forget(sched.get(), gf);
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        if (ut) { ut_t[1] = ggml_time_us(); }
        gf = model.build_graph(gparams);
        if (ut) { ut_t[2] = ggml_time_us(); }

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        stage_graph_bufs[res] = { cparams.stage_in, cparams.stage_out };

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
        if (small) {
            ggml_backend_sched_plan_set(sched.get(), gf);
        }

        gf_res_prev_active = res;
    }

    if (ut) { ut_t[3] = ggml_time_us(); }
    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }
    if (memory) {
        memory->sync_device(sched.get());
    }

    // the KV rows this graph reads leave the MoE expert cache first (only when a step boundary is crossed; the cache
    // zeroes them), the rows past the step above them go back to it. After the allocation: the pools may have been
    // built by it, with the KV tail lent from the first step. The rows the decode call's later ubatches will read are
    // taken now too: taking them synchronizes every device, and with a step (~10k rows) close to the ubatch size,
    // almost every prefill ubatch crossed one, so the host waited for the last card to finish the previous ubatch
    // before it queued the next and the cards of a pipeline computed in turn
    if (ut) { ut_t[4] = ggml_time_us(); }
    if (mctx && mctx->get_kv_rows() > 0) {
        kv_lent_from_update();
        ggml_backend_sched_moe_cache_kv_set_rows(sched.get(), (int64_t) mctx->get_kv_rows() + std::max<int64_t>(0, kv_rows_ahead));
        if (memory) {
            memory->write_taken_kv_rows();
        }
    }
    if (ut) { ut_t[5] = ggml_time_us(); }

    ret = launch ? process_ubatch_launch(res, ubatch) : GGML_STATUS_SUCCESS;
    if (ut) {
        ut_t[6] = ggml_time_us();
        // the GPU's end of this graph, to tell the launch from the wait for the device
        ggml_backend_sched_synchronize(sched.get());
        ut_t[7] = ggml_time_us();
        const auto ms = [&](int a, int b) { return ut_t[a] && ut_t[b] ? (ut_t[b] - ut_t[a]) / 1e3 : 0.0; };
        LLAMA_LOG_INFO("%s: ubatch timing (%u tokens%s): since the previous one's end %.1f, apply %.1f, build %.1f, alloc %.1f, "
                "inputs %.1f, kv %.1f, launch %.1f, gpu wait %.1f ms\n",
                __func__, ubatch.n_tokens, ut_t[1] ? "" : ", graph reused", ut_after_us ? (ut_t[0] - ut_after_us) / 1e3 : 0.0,
                ut_t[1] ? ms(0, 1) : ms(0, 3), ms(1, 2), ms(2, 3), ms(3, 4), ms(4, 5), ms(5, 6), ms(6, 7));
        ut_after_us = ut_t[7];
        // DIAGNOSTIC LLAMA_UBATCH_TIMING=2: the graph's nodes by op (count, output MiB), to compare two configurations
        if (atoi(getenv("LLAMA_UBATCH_TIMING")) == 2) {
            ggml_cgraph * g = res->get_gf();
            std::map<std::string, std::pair<int, double>> h;
            for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
                const ggml_tensor * t = ggml_graph_node(g, i);
                auto & e = h[ggml_op_desc(t)];
                e.first++;
                e.second += ggml_nbytes(t) / 1048576.0;
            }
            std::string line;
            for (const auto & [k, v] : h) {
                line += " " + k + "=" + std::to_string(v.first) + "/" + std::to_string((int) v.second);
            }
            LLAMA_LOG_INFO("%s: ubatch graph (%u tokens): %d nodes:%s\n", __func__, ubatch.n_tokens, ggml_graph_n_nodes(g), line.c_str());
        }
    }

    return ret == GGML_STATUS_SUCCESS ? res : nullptr;
}

ggml_status llama_context::process_ubatch_launch(llm_graph_result * res, const llama_ubatch & ubatch) {
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
    }
    return status;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always output all tokens and skip position continuity checks (output_all=true)
    if (!balloc->init(batch_inp, model.vocab, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_tokens*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_tokens*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::stage_begin(const llama_batch_ext & batch_inp, const std::vector<int32_t> & breaks, bool embd_all) {
    GGML_ASSERT(memory && cparams.stage_il1 >= 0);
    // the batch carries the memory of the context it was made for (the last stage's): the positions are checked against
    // this stage's own. Against the last stage's, the check raced with it: when it had already placed the ubatch, the
    // positions looked stale (the warm-up run failed when this ran in the first stage's thread)
    if (!balloc->init(batch_inp, model.vocab, false, memory.get())) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }
    balloc->set_breaks(std::vector<int32_t>(breaks));
    stage_n_left = balloc->get_n_tokens();

    stage_ubatch_for(balloc->get_n_tokens());
    sched_reserve();
    memory_update(false);

    stage_mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
    if (!stage_mctx || stage_mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: the first stage could not place the batch (status %d)\n", __func__,
                stage_mctx ? (int) stage_mctx->get_status() : -1);
        stage_mctx.reset();
        return -2;
    }
    stage_more = true;
    return 0;
}

// pipeline stages, LLAMA_STAGES_FULL_UBATCH_FROM=N: the graphs are reserved once for the requested ubatch (the largest a
// batch takes, so the scheduler and its sizes never change), and each batch is split at half the requested ubatch below
// N tokens, at the whole one from N on. A change of size reserves nothing (as Strata's relayout, which only lays its
// buffers out again for the chunk of each prompt): the compute buffers borrowed from the cache follow the graph that
// runs (reallocated at each change of phase, cut to the first graph after a reservation), the stage buffers too
void llama_context::stage_ubatch_for(uint32_t n_tokens) {
    const uint32_t from = llama_stage_full_ubatch_from();
    if (!from || !stage_ub_full || stage_ub_full == stage_ub_half) {
        return;
    }
    const uint32_t want = n_tokens >= from ? stage_ub_full : stage_ub_half;
    if (cparams.n_ubatch != want) {
        LLAMA_LOG_INFO("%s: pipeline stage ubatch %u -> %u (a batch of %u tokens)\n", __func__, cparams.n_ubatch, want, n_tokens);
        cparams.n_ubatch = want;
    }
}

// ubatch_fit's margin over a compute buffer of 'bytes': LLAMA_UBATCH_FIT_MARGIN (MiB, 64) + LLAMA_UBATCH_FIT_PCT (%, 5).
// 256 MiB + 10 % before 6 Dec.: 8 GiB of VRAM, Qwen4-35B-A3B, the prefill ring's lone zone, a 19k prompt: ubatch 2304 /
// 1536, 1957 / 1460 t/s; now 4096, 3094 / 3084 t/s, the same peak (20 304 MiB), no loan refused
static void ub_fit_margin(double & mib, double & pct) {
    static const double m = getenv("LLAMA_UBATCH_FIT_MARGIN") ? atof(getenv("LLAMA_UBATCH_FIT_MARGIN")) : 64.0;
    static const double p = getenv("LLAMA_UBATCH_FIT_PCT")    ? atof(getenv("LLAMA_UBATCH_FIT_PCT"))    : 5.0;
    mib = m;
    pct = p;
}

double llama_context::ub_fit_need(double bytes) const {
    double mib, pct;
    ub_fit_margin(mib, pct);
    return bytes * (1.0 + pct / 100.0) + mib * 1048576.0;
}

// the device compute buffer of a prompt ubatch as a + b x tokens (ubatch_fit): the graph planned (nothing allocated)
// at the ubatch and at its half, each point the peak of its live bytes, two points of a line. Once: the layout of the
// graph does not change after that. Not the sizes of the chunks: they depend on the room the cache had then (8 GiB of
// VRAM, Qwen4-35B-A3B: 511 + 132 MiB placed for 536 MiB needed at 4096 tokens, a line of 153 MiB + 122.7 KiB per token
// instead of 261 MiB + 68.7 KiB); the placement is the margin's part (ubatch_fit). False if not measured
bool llama_context::ub_line_measure(const llama_memory_context_i * mctx, uint32_t n_tokens, uint32_t n_seqs) {
    auto device_bytes = [&](const size_t * sz) {
        size_t b = 0;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (!ggml_backend_buft_is_host(backend_buft[i])) {
                b = std::max(b, sz ? sz[i] : ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]));
            }
        }
        return b;
    };
    const uint32_t n_half = n_tokens / 2 / 256 * 256;
    std::vector<size_t> sz_full(backend_ptrs.size(), 0), sz(backend_ptrs.size(), 0);
    reserve_live = true;
    const bool ok = n_half >= 256 &&
        graph_reserve(n_tokens, n_seqs, std::min(n_tokens, cparams.n_outputs_max), mctx, true, sz_full.data()) &&
        graph_reserve(n_half,   n_seqs, std::min(n_half,   cparams.n_outputs_max), mctx, true, sz.data());
    reserve_live = false;
    const size_t full = ok ? device_bytes(sz_full.data()) : 0;
    if (full > 0) {
        const size_t half = device_bytes(sz.data());
        if (half > 0 && half < full) {
            ub_cb_per_token = (double) (full - half) / (double) (n_tokens - n_half);
            ub_cb_fixed     = std::max(0.0, (double) full - ub_cb_per_token * n_tokens);
            LLAMA_LOG_INFO("%s: prompt compute buffer: %.1f MiB at %u tokens, %.1f MiB at %u: %.1f MiB + %.1f KiB per token\n",
                    __func__, full / 1048576.0, n_tokens, half / 1048576.0, n_half, ub_cb_fixed / 1048576.0, ub_cb_per_token / 1024.0);
        }
    }
    // the line with the indexer's slices halved: kept if smaller at the ubatch (a model without the indexer: equal).
    // Where the indexer's top-k is fused (ggml_moe_cache.indexer_topk: HIP) and one stream holds the cells (its
    // positions mode), qwen4exp's prompt batches have no slices to halve: the two reservations are skipped there.
    // Elsewhere (NVIDIA, RDNA2) the halved slices let a larger ubatch fit when VRAM is short: 8 GiB, a 250k prompt,
    // RDNA3 without the fused top-k: 4096 tokens instead of 2816, 2704 t/s against 2078; at an equal ubatch (2816)
    // 2259 / 2258 t/s against 2071 / 2068. LLAMA_LI_SLICE_HALF=0 never halves them
    static const bool li_half_env = !getenv("LLAMA_LI_SLICE_HALF") || atoi(getenv("LLAMA_LI_SLICE_HALF")) != 0;
    const bool li_fused = (!getenv("LLAMA_LI_TOPK") || atoi(getenv("LLAMA_LI_TOPK")) != 0) &&   // as qwen4exp
                          ggml_moe_cache.indexer_topk && ggml_moe_cache.indexer_topk() &&
                          (cparams.kv_unified || cparams.n_seq_max == 1);
    if (ub_cb_per_token > 0.0 && li_half_env && !li_fused) {
        std::fill(sz_full.begin(), sz_full.end(), 0);
        std::fill(sz.begin(), sz.end(), 0);
        cparams.li_slice_mib = 256;
        reserve_live = true;
        const bool ok_h =
            graph_reserve(n_tokens, n_seqs, std::min(n_tokens, cparams.n_outputs_max), mctx, true, sz_full.data()) &&
            graph_reserve(n_half,   n_seqs, std::min(n_half,   cparams.n_outputs_max), mctx, true, sz.data());
        reserve_live = false;
        cparams.li_slice_mib = 512;
        const size_t full_h = ok_h ? device_bytes(sz_full.data()) : 0;
        const size_t half_h = ok_h ? device_bytes(sz.data()) : 0;
        if (full_h > 0 && half_h > 0 && half_h < full_h && full_h + ((size_t) 1 << 20) < full) {
            ub_cb_per_token_half = (double) (full_h - half_h) / (double) (n_tokens - n_half);
            ub_cb_fixed_half     = std::max(0.0, (double) full_h - ub_cb_per_token_half * n_tokens);
            LLAMA_LOG_INFO("%s: prompt compute buffer, indexer slices halved: %.1f MiB at %u tokens, %.1f MiB at %u: %.1f MiB + %.1f KiB per token\n",
                    __func__, full_h / 1048576.0, n_tokens, half_h / 1048576.0, n_half, ub_cb_fixed_half / 1048576.0, ub_cb_per_token_half / 1024.0);
        }
    }
    ub_line_tokens = 0;   // measured (or failed): never again
    return ub_cb_per_token > 0.0;
}

// Strata's prompt chunk (src/program/generate.cpp, plan_lend and the serve path's lend; MIT): the largest chunk whose
// buffers the expert cache can lend, each request lending only what its own chunk needs. Here the compute buffers of a
// prompt ubatch are borrowed from the cache and planned for each graph, so a request needs only its ubatch: the largest
// on the 256-token grid, up to n_ubatch, whose compute buffer (a + b x tokens, measured at the reservation) fits in
// what the cache can lend now (its free room above the floor and under the prefetch zones, with what the buffers
// already hold), with a margin of 64 MiB + 5 % (the placement into chunks; the line measured at n_ubatch and its half
// underestimates small ubatches: 1 025 MiB for 1 330 at 4096, qwen4exp); the prompt then goes in equal parts of at most
// that (llama_batch_allocr::break_cap). Bookkeeping already kept, nothing measured. LLAMA_UBATCH_FIT=0: n_ubatch always
uint32_t llama_context::ubatch_fit(uint32_t n_tokens) {
    static const bool on = !getenv("LLAMA_UBATCH_FIT") || atoi(getenv("LLAMA_UBATCH_FIT")) != 0;
    const uint32_t n_max = cparams.n_ubatch;
    cparams.li_slice_mib = 512;
    cparams.qsa_tiles_room = SIZE_MAX;
    if (!on || n_tokens <= 512 || (ub_cb_per_token <= 0.0 && ub_line_tokens == 0) || !sched || !cparams.causal_attn) {
        return n_max;
    }
    const size_t room = ggml_backend_sched_compute_room(sched.get());
    if (room == SIZE_MAX) {
        return n_max;   // no borrowed compute buffers: no limit
    }
    double margin_mib, margin_pct;
    ub_fit_margin(margin_mib, margin_pct);
    // the line deferred at the reservation (sched_reserve): not needed while the cache can lend a full ubatch, else
    // measured now, once (the graph reserved between two graphs, as sched_reserve's)
    if (ub_cb_per_token <= 0.0) {
        if ((double) room >= ub_fit_need((double) ub_cb_full_bytes)) {
            const double left = ((double) room - margin_mib * 1048576.0) / (1.0 + margin_pct / 100.0) - (double) ub_cb_full_bytes;
            cparams.qsa_tiles_room = left > 0.0 ? (size_t) left : 0;
            return n_max;
        }
        const auto mctx = memory ? memory->init_full() : nullptr;
        LLAMA_LOG_INFO("%s: the cache can lend %.0f MiB, a full ubatch takes %.0f MiB: the prompt compute buffer's line measured now\n",
                __func__, room / 1048576.0, ub_cb_full_bytes / 1048576.0);
        if (!mctx || !ub_line_measure(mctx.get(), ub_line_tokens, ub_line_seqs)) {
            return n_max;
        }
    }
    const double margin = margin_mib * 1048576.0;
    auto fit_of = [&](double fixed, double per_token) -> uint32_t {
        const double avail = ((double) room - margin) / (1.0 + margin_pct / 100.0) - fixed;
        const double fit   = avail > 0.0 ? avail / per_token : 0.0;
        const uint32_t n   = fit >= (double) n_max ? n_max : std::max<uint32_t>(512, (uint32_t) fit / 256 * 256);
        return std::min(n, n_max);
    };
    uint32_t n_ub = fit_of(ub_cb_fixed, ub_cb_per_token);
    // the indexer's slices halved when that gives a larger ubatch (twice its launches, half its scores' bytes)
    bool li_half = false;
    if (n_ub < n_max && ub_cb_per_token_half > 0.0) {
        const uint32_t n_h = fit_of(ub_cb_fixed_half, ub_cb_per_token_half);
        if (n_h > n_ub) {
            n_ub    = n_h;
            li_half = true;
        }
    }
    cparams.li_slice_mib = li_half ? 256 : 512;
    // what the line leaves of the room at this ubatch (the attention's tiles of the first batches take it, or lists)
    {
        const double fixed = li_half ? ub_cb_fixed_half : ub_cb_fixed, per_token = li_half ? ub_cb_per_token_half : ub_cb_per_token;
        const double left  = ((double) room - margin) / (1.0 + margin_pct / 100.0) - fixed - per_token * (double) std::min(n_ub, n_tokens);
        cparams.qsa_tiles_room = left > 0.0 ? (size_t) left : 0;
    }
    if ((n_ub != ub_fit_last || li_half != ub_fit_li_half) && n_tokens > n_ub) {
        LLAMA_LOG_INFO("%s: prompt ubatch %u (n_ubatch %u): the cache can lend %.0f MiB, a ubatch takes %.0f MiB + %.1f KiB per token%s\n",
                __func__, n_ub, n_max, room / 1048576.0, (li_half ? ub_cb_fixed_half : ub_cb_fixed) / 1048576.0,
                (li_half ? ub_cb_per_token_half : ub_cb_per_token) / 1024.0, li_half ? " (indexer slices halved)" : "");
        ub_fit_last    = n_ub;
        ub_fit_li_half = li_half;
    }
    return n_ub;
}

uint32_t llama_context::ubatch_reserved() const {
    return llama_stage_full_ubatch_from() && stage_ub_full > cparams.n_ubatch ? stage_ub_full : cparams.n_ubatch;
}

bool llama_context::stage_buffers(uint32_t n_rows) {
    // a prefill's: the whole ubatch, taken from the MoE caches (the compute buffers' types: borrowed while a cache lends
    // them); else a few rows. Each is 2 x 372 MiB at -ub 9536: kept for good, it took that much from each device's cache,
    // and the generation (4 rows at most) lost ~11 % of the experts the second device's cache held
    constexpr uint32_t n_small = 64;
    const uint32_t want = n_rows > n_small ? cparams.n_ubatch : n_small;
    if (want == stage_rows) {
        return true;
    }
    // nothing of either stage may still read or write them
    synchronize();
    stage_first->synchronize();
    cparams.stage_in = nullptr;
    for (int i = 0; i < 2; ++i) {
        stage_buf_out[i].reset();
        stage_buf_in [i].reset();
        stage_out[i] = stage_in[i] = nullptr;
    }
    stage_rows = 0;
    const int64_t n_row = (int64_t) model.hparams.n_embd * model.hparams.dsv4_hc_mult;
    ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
    stage_ctx.reset(ggml_init(ip));
    ggml_backend_t be_first = stage_first->backends[0].get();
    ggml_backend_t be_last  = backends[0].get();
    ggml_backend_buffer_type_t buft_first = stage_first->sched ?
        ggml_backend_sched_get_buffer_type(stage_first->sched.get(), be_first) : ggml_backend_get_default_buffer_type(be_first);
    ggml_backend_buffer_type_t buft_last  = sched ?
        ggml_backend_sched_get_buffer_type(sched.get(), be_last) : ggml_backend_get_default_buffer_type(be_last);
    for (int i = 0; i < 2; ++i) {
        stage_out[i] = ggml_new_tensor_2d(stage_ctx.get(), GGML_TYPE_F32, n_row, want);
        stage_in [i] = ggml_new_tensor_2d(stage_ctx.get(), GGML_TYPE_F32, n_row, want);
        const size_t size = ggml_nbytes(stage_out[i]);
        stage_buf_out[i].reset(ggml_backend_buft_alloc_buffer(buft_first, size));
        stage_buf_in [i].reset(ggml_backend_buft_alloc_buffer(buft_last,  size));
        if (!stage_buf_out[i] || !stage_buf_in[i]) {
            LLAMA_LOG_ERROR("%s: failed to allocate the pipeline stage buffers (%u rows)\n", __func__, want);
            return false;
        }
        ggml_backend_tensor_alloc(stage_buf_out[i].get(), stage_out[i], ggml_backend_buffer_get_base(stage_buf_out[i].get()));
        ggml_backend_tensor_alloc(stage_buf_in [i].get(), stage_in [i], ggml_backend_buffer_get_base(stage_buf_in [i].get()));
    }
    stage_rows = want;
    LLAMA_LOG_DEBUG("%s: pipeline stage buffers: 2 x %.1f MiB on each device (%u rows)\n", __func__,
            ggml_nbytes(stage_out[0])/1048576.0, want);
    return true;
}

bool llama_context::stage_step(ggml_tensor * out, uint32_t & n_tokens) {
    if (!stage_more) {
        return false;
    }
    const auto & ubatch = stage_mctx->get_ubatch();
    n_tokens = ubatch.n_tokens;
    n_outputs = 0;
    stage_n_left -= ubatch.n_tokens;
    kv_rows_ahead = stage_n_left;
    cparams.stage_out = out;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_DECODER, stage_mctx.get(), status);
    cparams.stage_out = nullptr;
    kv_rows_ahead = 0;
    if (!res) {
        LLAMA_LOG_ERROR("%s: the first stage failed (status %d)\n", __func__, (int) status);
        // stage_more stays set: a failure is not a clean end, and its caller reports one as failed
        // (stage_first_step) instead of the pipeline's batches simply ending
        return false;
    }
    stage_more = stage_mctx->next();
    return true;
}

void llama_context::stage_end() {
    stage_mctx.reset();
    stage_more = false;
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    // a hidden-state source set by llama_set_mtp_h_from serves this decode only
    // the copies from the target's host rows must be done before the target's next decode writes them again
    struct mtp_h_clear {
        llama_context & c;
        ~mtp_h_clear() {
            if (c.mtp_h_src.host) {
                c.synchronize();
            }
            c.mtp_h_src = {};
            if (c.tp_rank1) {
                c.tp_rank1->mtp_h_src = {};
            }
        }
    } mtp_h_guard { *this };

    // a DFlash feature source serves this decode only; its copies read the target's compute buffer, done before the
    // target's next decode writes it again
    // the target waits on the GPU for this decode's copies before its next decode writes its compute buffer again (an event
    // on the draft's stream, no host synchronization; LLAMA_DFLASH_SYNC=1: the host waits, as before)
    struct dflash_clear {
        llama_context & c;
        ~dflash_clear() {
            if (c.dflash_src.n_src > 0) {
                static const bool host_sync = getenv("LLAMA_DFLASH_SYNC") && atoi(getenv("LLAMA_DFLASH_SYNC")) != 0;
                if (!c.dflash_ev && !host_sync) {
                    c.dflash_ev = ggml_backend_event_new(ggml_backend_get_device(c.dflash_src.backend_dst));
                }
                if (c.dflash_ev && c.dflash_tgt) {
                    ggml_backend_event_record(c.dflash_ev, c.dflash_src.backend_dst);
                    c.dflash_tgt->dflash_wait_ev = c.dflash_ev;
                } else {
                    c.synchronize();
                }
            }
            c.dflash_src = {};
        }
    } dflash_guard { *this };
    // a DFlash draft may still copy this context's last layer inputs: its event, waited for on the GPU
    if (dflash_wait_ev) {
        if (layer_inp_dev_backend) {
            ggml_backend_event_wait(layer_inp_dev_backend, dflash_wait_ev);
        } else {
            ggml_backend_event_synchronize(dflash_wait_ev);
        }
        dflash_wait_ev = nullptr;
    }
    if (dflash_src.n_src > 0 && (int64_t) batch_inp.tokens.size() > dflash_src.n_rows - dflash_src.row_base) {
        LLAMA_LOG_ERROR("%s: a DFlash device feature source holds %lld rows from row %lld, the batch has %zu\n", __func__,
                (long long) dflash_src.n_rows, (long long) dflash_src.row_base, batch_inp.tokens.size());
        return -1;
    }
    std::fill(layer_inp_dev.begin(), layer_inp_dev.end(), nullptr);
    layer_inp_dev_backend = nullptr;
    layer_inp_dev_row0    = 0;
    layer_inp_dev_rows    = 0;
    if ((mtp_h_src.src || mtp_h_src.host) && (batch_inp.n_embd > 0 || (int64_t) batch_inp.tokens.size() > mtp_h_src.n_rows + 1)) {
        LLAMA_LOG_ERROR("%s: a device hidden-state source needs a batch of tokens only, of at most %lld rows\n",
                __func__, (long long) mtp_h_src.n_rows + 1);
        return -1;
    }
    h_nextn_dev = nullptr;
    h_rows = nullptr;
    h_rows_buf.reset();
    h_rows_ctx.reset();
    h_rows_backend = nullptr;
    h_rows_n  = 0;
    // the rows gathered on the device only on request (LLAMA_MTP_H_ROWS_DEV=1): borrowed from the cache, the buffer did
    // not always find room there (2 x A4000: allocated past the cache, then a cuBLAS handle could not be created); the
    // draft reads the host rows instead (h_nextn_host_rows)
    static const bool h_rows_dev = getenv("LLAMA_MTP_H_ROWS_DEV") && atoi(getenv("LLAMA_MTP_H_ROWS_DEV")) != 0;
    h_rows_ok = h_rows_dev;
    h_nextn_host_rows = 0;
    h_host_n  = 0;
    h_host_ok = true;

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    // a ubatch ends before each requested snapshot (llama_set_seq_snapshots)
    std::vector<int32_t> breaks;
    if (!snaps.empty()) {
        const llama_batch & b = balloc->get_batch();
        for (int32_t i = 0; i < b.n_tokens; i++) {
            if (b.n_seq_id[i] != 1 || b.seq_id[i][0] != snap_seq) {
                continue;
            }
            for (const auto & sn : snaps) {
                if (b.pos[i] == sn.pos && i > 0) {
                    breaks.push_back(i);
                }
            }
        }
        balloc->set_breaks(std::vector<int32_t>(breaks));
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();
    // the summaries of the last decode's rows go with its logits (their device copies are overwritten by this one)
    vtopk.active = false;
    vtopk.full   = true;
    vtopk.merged = false;

    if (stage_first) {
        stage_ubatch_for(n_tokens_all);
    }
    sched_reserve();
    if (tp_rank1 && tp_rank1->sched_need_reserve) {
        llama_tp_set_rank(1);
        tp_rank1->sched_reserve();
        llama_tp_set_rank(0);
    }

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // a prompt batch in ubatches the MoE cache can lend (pipeline stages: their own choice, stage_ubatch_for)
    const uint32_t n_ubatch_cur = stage_first ? cparams.n_ubatch : ubatch_fit(n_tokens_all);
    balloc->set_equal_parts(n_ubatch_cur < cparams.n_ubatch);

    while (true) {
        mctx = memory->init_batch(*balloc, n_ubatch_cur, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    llama_memory_context_ptr tp_mctx1;
    if (tp_rank1) {
        tp_rank1->memory_update(false);
        tp_mctx1 = tp_rank1->memory->init_batch(*balloc, n_ubatch_cur, embd_all);
        if (!tp_mctx1 || llama_memory_status_is_fail(tp_mctx1->get_status())) {
            LLAMA_LOG_ERROR("%s: tensor-parallel: rank 1 memory context failed\n", __func__);
            return -4;
        }
    }

    // pipeline stages, a prompt batch: the MTP draft takes its nextn rows ubatch by ubatch (nextn_cb), the
    // host buffer none of them; otherwise it holds them all (grown to the batch)
    llama_nextn_rows final_q = {};
    bool final_q_set = false;
    nextn_cb_on = false;
    if (nextn_cb && (stage_first || llama_mtp_rows_cb_single())) {
        // a prompt batch that fits one ubatch too (over 64 tokens; LLAMA_MTP_ROWS_CB_MIN=N: over N, 0: only a batch of
        // several ubatches): its rows were also copied to the host buffer (320 MB for 32764 tokens), which the draft,
        // reading them on the device, waited for (92 ms of a 32k prompt at -ub 32768: 3037 / 3044 / 3039 / 3065 t/s ->
        // 3070 / 3075 / 3067 / 3088)
        static const int64_t cb_min = getenv("LLAMA_MTP_ROWS_CB_MIN") ? atoll(getenv("LLAMA_MTP_ROWS_CB_MIN")) : 64;
        if (cparams.embeddings_nextn && !cparams.embeddings_nextn_masked && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE &&
            (n_tokens_all > cparams.n_ubatch || (cb_min > 0 && (int64_t) n_tokens_all > cb_min))) {
            const llama_batch & b = balloc->get_batch();
            llama_seq_id seq = b.token && !b.embd ? b.seq_id[0][0] : -1;
            for (uint32_t i = 0; seq >= 0 && i < n_tokens_all; i++) {
                seq = b.n_seq_id[i] == 1 && b.seq_id[i][0] == seq ? seq : -1;
            }
            const llama_nextn_rows q = { b.token, b.pos, seq, 0, 0, (int64_t) n_tokens_all, nullptr, nullptr, nullptr, nullptr, nullptr };
            nextn_cb_on = seq >= 0 && nextn_cb(nextn_cb_user, &q);
        }
        nextn_rows_want = std::max<int64_t>(cparams.n_ubatch, nextn_cb_on ? 0 : (int64_t) n_tokens_all);
    }
    if (!nextn_cb_on && h_stage && !(h_stage_keep && ggml_backend_sched_moe_cache_rewarm_active(sched.get()))) {
        h_stage_keep = false;
        h_stage_release();
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    // a pipeline over several GPUs: the first stage splits the batch the same way and runs in its own thread, at most two
    // ubatches ahead (the two buffers). For ubatch k it queues its graph, then on its GPU the copy of its output to this
    // GPU's stage_in[k % 2] (behind this stage's graph that read that buffer for ubatch k - 2), and tells it k is queued:
    // the only point where the two threads meet
    struct stage_run {
        std::mutex              mu;
        std::condition_variable cv;
        int64_t  queued   = 0;      // ubatches the first stage has queued, its copy included
        int64_t  consumed = 0;      // ubatches whose graph this stage has queued (stage_ev_read recorded behind it)
        bool     failed   = false;  // either side
        bool     ended    = false;  // the first stage has no more ubatches
        std::vector<uint32_t> n_tokens;
        std::thread worker;
        llama_context * first = nullptr;
        ~stage_run() {
            {
                std::lock_guard<std::mutex> lock(mu);
                failed = failed || !ended;   // this stage stopped early: the first stops too
            }
            cv.notify_all();
            if (worker.joinable()) {
                worker.join();
            }
            if (first) {
                first->stage_end();
            }
        }
    } stage_r;
    // no view of a stage buffer survives this decode, whatever way it returns (a reservation would build on it)
    struct stage_in_clear {
        llama_cparams & c;
        ~stage_in_clear() { c.stage_in = nullptr; }
    } stage_in_g { cparams };
    if (stage_first) {
        if (!stage_buffers(std::min<uint32_t>(n_tokens_all, cparams.n_ubatch))) {
            return -2;
        }
        stage_r.first = stage_first.get();
    }
    // one ubatch of the first stage: its graph, then on its GPU the copy of its output to this GPU (behind this stage's
    // graph that read that buffer for ubatch k - 2); 1: queued, 0: no more ubatches, -1: failed
    const auto stage_first_step = [this, &stage_r](int64_t k) -> int {
        const int slot = (int) (k % 2);
        uint32_t n = 0;
        if (!stage_first->stage_step(stage_out[slot], n)) {
            std::lock_guard<std::mutex> lock(stage_r.mu);
            stage_r.ended  = true;
            stage_r.failed = stage_r.failed || stage_first->stage_more;
            stage_r.cv.notify_all();
            return stage_r.failed ? -1 : 0;
        }
        ggml_backend_t be_first = stage_first->backends[0].get();
        ggml_backend_t be_last  = backends[0].get();
        if (k >= 2) {
            ggml_backend_event_wait(be_first, stage_ev_read[slot]);
        }
        ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr vctx(ggml_init(ip));
        const int64_t ne = stage_out[slot]->ne[0]*n;
        ggml_tensor * src = ggml_view_1d(vctx.get(), stage_out[slot], ne, 0);
        ggml_tensor * dst = ggml_view_1d(vctx.get(), stage_in [slot], ne, 0);
        ggml_backend_view_init(src);
        ggml_backend_view_init(dst);
        ggml_backend_tensor_copy_async(be_first, be_last, src, dst);
        std::lock_guard<std::mutex> lock(stage_r.mu);
        stage_r.n_tokens.push_back(n);
        stage_r.queued = k + 1;
        stage_r.ended  = !stage_first->stage_more;
        stage_r.cv.notify_all();
        return 1;
    };
    // a prefill: the first stage in its own thread, ahead of this one (the ubatches overlap). Otherwise (generation, a
    // few tokens) the stages cannot overlap, the second waits for the first: it runs in this thread, so that the experts
    // missing on both GPUs are computed by one OpenMP team (two teams pinned to the same cores spin while the other works:
    // the verification pass took 6.5 ms more, -18 % of the generation speed)
    // with the hosted MoE served by one thread (GGML_CUDA_MOE_HOSTED_SERVER=1), the first stage runs in its own thread for
    // a few tokens too: this one prepares its ubatch meanwhile, and one OpenMP team computes both devices' missing experts
    static const bool hosted_server = getenv("GGML_CUDA_MOE_HOSTED_SERVER") && atoi(getenv("GGML_CUDA_MOE_HOSTED_SERVER")) != 0;
    const bool stage_threaded = stage_first && (n_tokens_all > 64 || hosted_server);
    if (stage_first && !stage_threaded) {
        if (stage_first->stage_begin(batch_inp, breaks, embd_all) != 0) {
            return -2;
        }
    }
    if (stage_threaded) {
        // the first stage prepares its batch (split, memory placement) in its thread, while this one prepares its own
        stage_r.worker = std::thread([this, &stage_r, &batch_inp, &breaks, embd_all, stage_first_step]() {
            if (stage_first->stage_begin(batch_inp, breaks, embd_all) != 0) {
                std::lock_guard<std::mutex> lock(stage_r.mu);
                stage_r.ended  = true;
                stage_r.failed = true;
                stage_r.cv.notify_all();
                return;
            }
            for (int64_t k = 0; ; ++k) {
                {
                    std::unique_lock<std::mutex> lock(stage_r.mu);
                    stage_r.cv.wait(lock, [&] { return stage_r.consumed >= k - 1 || stage_r.failed; });
                    if (stage_r.failed) {
                        return;
                    }
                }
                if (stage_first_step(k) <= 0 || stage_r.ended) {
                    return;
                }
            }
        });
    }
    int64_t stage_k = 0;

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        mtp_h_src.row0 = n_tokens_prev;
        if (tp_rank1) {
            tp_rank1->mtp_h_src.row0 = n_tokens_prev;
        }
        dflash_src.row0 = n_tokens_prev;
        kv_rows_ahead  = (int64_t) n_tokens_all - n_tokens_prev - ubatch.n_tokens;

        llm_graph_result * res = nullptr;
        if (stage_first) {
            // this stage prepares its ubatch first (memory, graph, allocation, inputs: none of it reads the first stage's
            // output, only the address of the buffer it lands in), then the first stage runs it, then this graph is
            // launched: the preparation no longer waits for the first stage's GPU (~2.7 ms of each generation step)
            const int64_t k = stage_k;
            cparams.stage_in = stage_in[k % 2];
            res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status, /*launch =*/ false);
            if (res) {
                if (!stage_threaded) {
                    stage_first_step(k);
                }
                // the first stage has queued this ubatch and the copy of its output to this device
                uint32_t n_first = 0;
                {
                    std::unique_lock<std::mutex> lock(stage_r.mu);
                    stage_r.cv.wait(lock, [&] { return stage_r.queued > k || stage_r.failed || stage_r.ended; });
                    if (stage_r.queued > k) {
                        n_first = stage_r.n_tokens[k];
                    }
                }
                if (n_first != ubatch.n_tokens) {
                    LLAMA_LOG_ERROR("%s: the pipeline stages split the batch differently (%u against %u tokens)\n",
                            __func__, n_first, ubatch.n_tokens);
                    return -3;
                }
                status = process_ubatch_launch(res, ubatch);
                if (status != GGML_STATUS_SUCCESS) {
                    res = nullptr;
                }
            }
        } else {
            if (tp_rank1) {
                // tensor-parallel: rank 1 runs the same ubatch concurrently on the second GPU;
                // the exchange kernels rendezvous mid-graph, so enqueue rank 1 first
                if (!tp_thread.joinable()) {
                    tp_thread = std::thread([this]() {
                        llama_tp_set_rank(1);   // thread_local rank for the exchange wraps
                        if (ggml_moe_cache.cpu_team_passive) {
                            ggml_moe_cache.cpu_team_passive();
                        }
                        while (true) {
                            std::unique_lock<std::mutex> lk(tp_mtx);
                            tp_cv.wait(lk, [this]() { return tp_have || tp_quit; });
                            if (tp_quit) {
                                return;
                            }
                            const llama_ubatch ub = *tp_ub;
                            llama_memory_context_i * m1 = tp_m1_worker;
                            float * ldst   = tp_logits_dst;
                            int64_t lvoc   = tp_logits_vocab;
                            int32_t lnout  = tp_logits_nout;
                            const bool ltopk = tp_logits_topk;
                            tp_have = false;
                            lk.unlock();
                            const void *   vh1 = nullptr;
                            ggml_backend_t vb1 = nullptr;
                            int64_t        vn1 = 0;
                            ggml_status st1 = GGML_STATUS_SUCCESS;
                            const auto * res1 = tp_rank1->process_ubatch(ub, ctx_type_to_graph_type(cparams.ctx_type), m1, st1);
                            const bool ok = (res1 != nullptr);
                            if (ok && ldst && lnout > 0) {
                                auto * tl1 = res1->get_logits();
                                if (tl1 && tl1->ne[0] * 2 == lvoc) {
                                    const int64_t half_v = tl1->ne[0];
                                    static bool logged_vsplit = false;
                                    if (!logged_vsplit) {
                                        LLAMA_LOG_INFO("%s: tp: rank 1 vocab-split logits active (%lld floats/row)\n", __func__, (long long) half_v);
                                        logged_vsplit = true;
                                    }
                                    ggml_backend_t b1 = ggml_backend_sched_get_tensor_backend(tp_rank1->sched.get(), tl1);
                                    GGML_ASSERT(b1 != nullptr);
                                    // the summary of rank 1's half instead of its rows (rank 0 merges); the copy below if not
                                    if (ltopk) {
                                        vh1 = llama_tp_vtopk_async(b1, tl1, lnout, (int32_t) half_v);
                                        if (vh1) {
                                            vb1 = b1;
                                            vn1 = half_v;
                                        }
                                    }
                                    for (int32_t r = 0; r < lnout && !vh1; ++r) {
                                        ggml_backend_tensor_get_async(b1, tl1,
                                            ldst + (int64_t) r * lvoc + half_v,
                                            (size_t) r * half_v * sizeof(float),
                                            (size_t) half_v * sizeof(float));
                                    }
                                } else {
                                    static bool logged_vsplit_miss = false;
                                    if (!logged_vsplit_miss) {
                                        LLAMA_LOG_WARN("%s: tp: rank 1 vocab-split logits inactive (tl1=%p ne0=%lld lvoc=%lld)\n",
                                                __func__, (const void *) tl1, tl1 ? (long long) tl1->ne[0] : -1LL, (long long) lvoc);
                                        logged_vsplit_miss = true;
                                    }
                                }
                            }
                            lk.lock();
                            tp_vtopk_h1     = vh1;
                            tp_vtopk_b1     = vb1;
                            tp_vtopk_ncols1 = vn1;
                            tp_ok       = ok;
                            tp_finished = true;
                            tp_cv.notify_all();
                        }
                    });
                }
                if (tp_first) {
                    llama_tp_slots_reset();
                    tp_first = false;
                }
                if (!sampling.samplers.empty() && model.output && model.output->ne[1] != n_vocab) {
                    LLAMA_LOG_ERROR("%s: LLAMA_TP_VOCAB_SPLIT=0 is required when backend sampling is enabled (output ne[1]=%" PRId64 ", n_vocab=%" PRId64 ")\n",
                                    __func__, model.output->ne[1], (int64_t) n_vocab);
                    throw std::runtime_error("LLAMA_TP_VOCAB_SPLIT=0 is required when backend sampling is enabled");
                }
                const int64_t n_raw_vocab = !vtopk.d2t.empty() ? (int64_t) vtopk.d2t.size() : n_vocab;
                const bool tp_vsplit = llama_tp_vocab_split_on() && logits.data && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers);
                // vocab top-k (LLAMA_TP_VOCAB_TOPK=0 turns it off): every output of the batch in this one
                // ubatch, at most GGML_CUDA_VTOPK_MAX_ROWS of them (a verify step, the last ubatch of a prompt)
                bool tp_topk = false;
                if (tp_vsplit) {
                    static const bool topk_on = !getenv("LLAMA_TP_VOCAB_TOPK") || atoi(getenv("LLAMA_TP_VOCAB_TOPK")) != 0;
                    if (topk_on && !vtopk.reserved) {
                        // once, before any graph of this context or of rank 1 runs (no capture is open)
                        vtopk.reserved = true;
                        ggml_backend_t g0 = nullptr;
                        ggml_backend_t g1 = nullptr;
                        for (auto & b : backends) {
                            if (ggml_backend_dev_type(ggml_backend_get_device(b.get())) == GGML_BACKEND_DEVICE_TYPE_GPU) { g0 = b.get(); break; }
                        }
                        for (auto & b : tp_rank1->backends) {
                            if (ggml_backend_dev_type(ggml_backend_get_device(b.get())) == GGML_BACKEND_DEVICE_TYPE_GPU) { g1 = b.get(); break; }
                        }
                        const int64_t half_v = n_raw_vocab / 2;
                        vtopk.ok = g0 && g1 && g0 != g1 && n_raw_vocab % 2 == 0 &&
                                   llama_tp_vtopk_reserve(g0, half_v) && llama_tp_vtopk_reserve(g1, half_v);
                        LLAMA_LOG_INFO("%s: tensor-parallel vocab top-k (K = %d, raw_vocab = %lld) %s\n", __func__, GGML_CUDA_VTOPK_K,
                                (long long) n_raw_vocab, vtopk.ok ? "on" : "off (full logit copies)");
                    }
                    tp_topk = topk_on && vtopk.ok && n_outputs_prev == 0 && n_outputs == n_outputs_all &&
                              n_outputs <= GGML_CUDA_VTOPK_MAX_ROWS;
                }
                {
                    std::lock_guard<std::mutex> lk(tp_mtx);
                    tp_ub           = &ubatch;
                    tp_m1_worker    = tp_mctx1.get();
                    // rank 1 never runs decode(), which sets n_outputs: without it rank 1 crops the last layer to zero
                    // rows and skips that layer's FFN exchange, which rank 0 then waits for
                    tp_rank1->n_outputs = n_outputs;
                    tp_logits_dst   = tp_vsplit ? (logits.data + (int64_t) n_outputs_prev * n_vocab) : nullptr;
                    tp_logits_vocab = n_raw_vocab;
                    tp_logits_nout  = tp_vsplit ? n_outputs : 0;
                    tp_logits_topk  = tp_topk;
                    tp_vtopk_h1     = nullptr;
                    tp_vtopk_b1     = nullptr;
                    tp_vtopk_ncols1 = 0;
                    tp_have       = true;
                    tp_finished   = false;
                    tp_ok         = false;
                }
                tp_cv.notify_all();
            }

            res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

            if (tp_rank1) {
                std::unique_lock<std::mutex> lk(tp_mtx);
                tp_cv.wait(lk, [this]() { return tp_finished; });
                if (!tp_ok) {
                    LLAMA_LOG_ERROR("%s: tensor-parallel rank 1 failed\n", __func__);
                    return -4;
                }
            }
        }

        // the stage buffers may move before the next graph is built (stage_buffers, a reservation): no stale view
        cparams.stage_in = nullptr;

        if (stage_first) {
            // stage_in[k % 2] is free once this graph has run: the first stage may copy ubatch k + 2 there
            ggml_backend_event_record(stage_ev_read[stage_k % 2], backends[0].get());
            std::lock_guard<std::mutex> lock(stage_r.mu);
            stage_r.consumed = ++stage_k;
            stage_r.cv.notify_all();
        }

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                const int64_t n_raw_vocab = !vtopk.d2t.empty() ? (int64_t) vtopk.d2t.size() : n_vocab;
                if (tp_rank1 && t_logits->ne[0] * 2 == n_raw_vocab) {
                    const int64_t half_v = t_logits->ne[0];
                    // vocab top-k: both halves summarized (rank 1's by its thread, which has returned); a half that
                    // was summarized while the other was not is copied from its device copy
                    const void * h0 = tp_logits_topk ? llama_tp_vtopk_async(backend_res, t_logits, n_outputs, 0) : nullptr;
                    if (h0 && tp_vtopk_h1 && tp_vtopk_ncols1 == half_v) {
                        vtopk.active     = true;
                        vtopk.full       = false;
                        vtopk.merged     = false;
                        vtopk.n_rows     = n_outputs;
                        vtopk.half_v     = half_v;
                        vtopk.h[0]       = h0;
                        vtopk.h[1]       = tp_vtopk_h1;
                        vtopk.backend[0] = backend_res;
                        vtopk.backend[1] = tp_vtopk_b1;
                        vtopk.n_fast    += n_outputs;
                    } else {
                        if (h0) {
                            GGML_ASSERT(llama_tp_vtopk_fetch(backend_res, n_outputs, half_v, logits_out, n_vocab));
                        } else {
                            for (uint32_t r = 0; r < n_outputs; ++r) {
                                ggml_backend_tensor_get_async(backend_res, t_logits,
                                    logits_out + (int64_t) r * n_vocab,
                                    (size_t) r * half_v * sizeof(float),
                                    (size_t) half_v * sizeof(float));
                            }
                        }
                        if (tp_vtopk_h1) {
                            GGML_ASSERT(llama_tp_vtopk_fetch(tp_vtopk_b1, n_outputs, tp_vtopk_ncols1, logits_out + half_v, n_vocab));
                        }
                        if (tp_logits_topk) {
                            static bool warned = false;
                            if (!warned) {
                                warned = true;
                                LLAMA_LOG_WARN("%s: vocab top-k not done on %s: full logit copies for this batch\n", __func__,
                                        h0 ? "rank 1" : "rank 0");
                            }
                        }
                    }
                } else {
                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                }
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, ubatch, n_tokens_prev, ubatch.n_tokens, n_tokens_all);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            if (nextn_cb_on && t_h_nextn && n_rows > 0) {
                // the MTP draft takes this ubatch's rows on the device, once its graph ran (they are overwritten by the
                // next ubatch's); nothing goes to the host
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                bool seq = backend_h && n_tokens_prev + n_rows <= (int64_t) n_tokens_all && (int64_t) ubatch.n_tokens == n_rows &&
                    ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens && ggml_is_contiguous(t_h_nextn) && ubatch.token;
                for (uint32_t i = 0; seq && i < ubatch.n_tokens; ++i) {
                    seq = ubatch.data->batch_idxs[i] == (int32_t) (n_tokens_prev + i);
                }
                if (!seq) {
                    LLAMA_LOG_ERROR("%s: the MTP draft takes the nextn rows in batch order only\n", __func__);
                    return -3;
                }
                ggml_backend_sched_synchronize(sched.get());
                llama_nextn_rows q = { ubatch.token, ubatch.pos, ubatch.seq_id[0][0], n_tokens_prev, n_rows,
                    (int64_t) n_tokens_all, t_h_nextn, backend_h, nullptr, nullptr, nullptr };
                // LLAMA_MTP_ROWS_ASYNC=1, one device: the rows go to the staging buffer on the target's stream and the
                // draft reads them there while the target goes on (no wait for the draft's pass here)
                static const bool rows_async = getenv("LLAMA_MTP_ROWS_ASYNC") && atoi(getenv("LLAMA_MTP_ROWS_ASYNC")) != 0;
                // The last ubatch of a prompt's last large batch (no output, shorter than n_batch: the server keeps the
                // prompt's last tokens for a batch of their own): its rows (10 KB each, 320 MiB for 32764 of them) go to
                // the staging buffer too, taken from the cache's free memory; the compute buffer borrowed from the cache
                // (7 GiB at 32768 tokens) is then given back and the cache's restoration started before the draft's pass
                // and the server's checkpoint, not after them: the batch of the last tokens and the first generated ones
                // find the most demanded experts back. The staging buffer goes back once the restoration is over: free
                // entries, which the answer's admissions take. TRIAL, off by default (LLAMA_MTP_FINAL_STAGE=1): the rows are
                // the 4 streams (40 KB a token, 1280 MiB for 32764 tokens, not 320), and the draft's own loan stops the
                // restoration just started (moe_cache_borrow), whose list of evicted entries is then lost: no gain yet
                static const bool final_stage_on = getenv("LLAMA_MTP_FINAL_STAGE") && atoi(getenv("LLAMA_MTP_FINAL_STAGE")) != 0;
                const bool final_stage = final_stage_on && !stage_first && !moe_cache_shared && n_outputs_all == 0 &&
                    n_tokens_all < cparams.n_batch && n_tokens_prev + n_rows == (int64_t) n_tokens_all &&
                    ggml_backend_sched_compute_borrowed(sched.get());
                if ((rows_async || final_stage) && !stage_first) {
                    const int64_t n_embd_h = t_h_nextn->ne[0];
                    if (h_stage && (h_stage_backend != backend_h || h_stage->ne[0] != n_embd_h || h_stage->ne[1] < n_rows)) {
                        h_stage_release();
                    }
                    if (!h_stage) {
                        ggml_init_params params = {
                            /*.mem_size   =*/ 4*ggml_tensor_overhead(),
                            /*.mem_buffer =*/ NULL,
                            /*.no_alloc   =*/ true,
                        };
                        h_stage_ctx.reset(ggml_init(params));
                        h_stage = ggml_new_tensor_2d(h_stage_ctx.get(), GGML_TYPE_F32, n_embd_h,
                                std::max<int64_t>(n_rows, (int64_t) cparams.n_ubatch));
                        h_stage_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(h_stage_ctx.get(),
                                ggml_backend_sched_get_buffer_type(sched.get(), backend_h)));
                        if (!h_stage_buf) {
                            h_stage = nullptr;
                            h_stage_ctx.reset();
                        } else {
                            h_stage_backend = backend_h;
                            LLAMA_LOG_INFO("%s: MTP nextn staging buffer %.1f MiB (%s)\n", __func__,
                                    ggml_backend_buffer_get_size(h_stage_buf.get()) / 1048576.0,
                                    ggml_backend_buffer_name(h_stage_buf.get()));
                        }
                        if (h_stage && !h_stage_ready) {
                            h_stage_ready = ggml_backend_event_new(ggml_backend_get_device(backend_h));
                            h_stage_done  = ggml_backend_event_new(ggml_backend_get_device(backend_h));
                        }
                    }
                    if (h_stage && h_stage_ready && h_stage_done && t_h_nextn->type == GGML_TYPE_F32) {
                        // the draft's reads of the previous rows (queued a ubatch ago, done long since in general)
                        if (h_stage_busy) {
                            ggml_backend_event_wait(backend_h, h_stage_done);
                        }
                        ggml_tensor s = *t_h_nextn;
                        ggml_tensor d = *h_stage;
                        d.ne[1] = s.ne[1] = n_rows;
                        s.nb[2] = s.nb[3] = d.nb[2] = d.nb[3] = n_rows*d.nb[1];
                        s.view_src = d.view_src = nullptr;
                        ggml_backend_tensor_copy_async(backend_h, backend_h, &s, &d);
                        ggml_backend_event_record(h_stage_ready, backend_h);
                        h_stage_last.resize(n_embd_h);
                        ggml_backend_tensor_get(t_h_nextn, h_stage_last.data(), (size_t) (n_rows - 1)*t_h_nextn->nb[1],
                                (size_t) n_embd_h*sizeof(float));
                        q.rows     = h_stage;
                        q.ev_ready = h_stage_ready;
                        q.ev_done  = h_stage_done;
                        q.last_row = h_stage_last.data();
                    }
                }
                if (final_stage && q.ev_done != nullptr) {
                    // the draft takes them once the loan is back (after the loop: nothing of this graph is read then)
                    final_q     = q;
                    final_q_set = true;
                } else {
                    if (!nextn_cb(nextn_cb_user, &q)) {
                        LLAMA_LOG_ERROR("%s: the MTP draft failed on the nextn rows [%lld, %lld)\n", __func__,
                                (long long) n_tokens_prev, (long long) (n_tokens_prev + n_rows));
                        return -3;
                    }
                    h_stage_busy = h_stage_busy || q.ev_done != nullptr;
                }
                h_host_ok = false;
            } else if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
                // the whole batch in one ubatch, its rows in batch order
                bool whole = !masked && n_tokens_prev == 0 && (int64_t) ubatch.n_tokens == n_tokens_all &&
                    ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens && ggml_is_contiguous(t_h_nextn);
                for (uint32_t i = 0; whole && i < ubatch.n_tokens; ++i) {
                    whole = ubatch.data->batch_idxs[i] == (int32_t) i;
                }
                // the host rows in batch order (a single sequence split in order)
                {
                    bool seq = !masked && n_tokens_prev == h_host_n && (int64_t) ubatch.n_tokens == n_rows &&
                        ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens;
                    for (uint32_t i = 0; seq && i < ubatch.n_tokens; ++i) {
                        seq = ubatch.data->batch_idxs[i] == (int32_t) (n_tokens_prev + i);
                    }
                    h_host_ok = h_host_ok && seq;
                    h_host_n += n_rows;
                }
                if (whole) {
                    h_nextn_dev      = t_h_nextn;
                    h_nextn_backend  = backend_h;
                    h_nextn_dev_rows = n_rows;
                } else if (h_rows_ok) {
                    // one ubatch of several: its rows, in batch order, copied after the previous ones on the device
                    bool seq = !masked && n_tokens_prev == h_rows_n && (int64_t) ubatch.n_tokens == n_rows &&
                        ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens && ggml_is_contiguous(t_h_nextn) &&
                        (!h_rows_backend || h_rows_backend == backend_h);
                    for (uint32_t i = 0; seq && i < ubatch.n_tokens; ++i) {
                        seq = ubatch.data->batch_idxs[i] == (int32_t) (n_tokens_prev + i);
                    }
                    if (seq && !h_rows) {
                        ggml_init_params params = {
                            /*.mem_size   =*/ 1024*ggml_tensor_overhead(),
                            /*.mem_buffer =*/ NULL,
                            /*.no_alloc   =*/ true,
                        };
                        h_rows_ctx.reset(ggml_init(params));
                        h_rows = ggml_new_tensor_2d(h_rows_ctx.get(), GGML_TYPE_F32, n_embd, n_tokens_all);
                        h_rows_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(h_rows_ctx.get(),
                                ggml_backend_sched_get_buffer_type(sched.get(), backend_h)));
                        if (!h_rows_buf) {
                            h_rows = nullptr;
                            seq = false;
                        }
                        h_rows_backend = backend_h;
                    }
                    if (seq && ggml_get_mem_size(h_rows_ctx.get()) - ggml_used_mem(h_rows_ctx.get()) > 2*ggml_tensor_overhead()) {
                        ggml_tensor * dst = ggml_view_2d(h_rows_ctx.get(), h_rows, n_embd, n_rows, h_rows->nb[1], h_rows_n*h_rows->nb[1]);
                        ggml_backend_view_init(dst);
                        ggml_backend_tensor_copy_async(backend_h, backend_h, t_h_nextn, dst);
                        h_rows_n += n_rows;
                    } else {
                        h_rows_ok = false;
                    }
                }
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;

        if (!snaps.empty()) {
            seq_snapshots_capture(ubatch);
        }
        if (tp_mctx1) {
            tp_mctx1->next();
        }
    } while (mctx->next());
    kv_rows_ahead = 0;
    if (final_q_set) {
        // the rows are in the staging buffer (the copy is queued on the target's stream): the loan back, the restoration
        // started, then the draft's pass
        ggml_backend_sched_release_borrowed(sched.get());   // synchronizes
        gf_res_prev_active = nullptr;
        ggml_backend_sched_moe_cache_rewarm_now(sched.get());
        h_stage_keep = true;
        if (!nextn_cb(nextn_cb_user, &final_q)) {
            LLAMA_LOG_ERROR("%s: the MTP draft failed on the nextn rows [%lld, %lld)\n", __func__,
                    (long long) final_q.row0, (long long) (final_q.row0 + final_q.n_rows));
            return -3;
        }
        h_stage_busy = true;
    }
    // a guest of another context's MoE cache (the MTP draft) that only stored a prompt batch: its compute buffer goes back
    // to the cache now, before the owner's next ubatch borrows its own (a draft's loan of 1.1 GiB left there, -ubd 4096,
    // made the owner's 7.6 GiB fail at 131k); LLAMA_GUEST_RELEASE=0 keeps it. Only after a batch of over 128 tokens: the
    // draft's catch-up on the tokens accepted from an n-gram draft (store only; 48 to 64 drafted tokens by default) keeps
    // its buffer, else it gave it back and rebuilt its graph at every such step (ngram + MTP code edits -5 %, Avalon#62)
    {
        static const bool keep = getenv("LLAMA_GUEST_RELEASE") && atoi(getenv("LLAMA_GUEST_RELEASE")) == 0;
        if (!keep && moe_cache_shared && n_outputs_all == 0 && n_tokens_all > 128 && ggml_backend_sched_compute_borrowed(sched.get())) {
            ggml_backend_sched_release_borrowed(sched.get());
            gf_res_prev_active = nullptr;
            if (tp_rank1 && tp_rank1->moe_cache_shared && ggml_backend_sched_compute_borrowed(tp_rank1->sched.get())) {
                ggml_backend_sched_release_borrowed(tp_rank1->sched.get());
                tp_rank1->gf_res_prev_active = nullptr;
            }
        }
    }
    // every row gathered on the device: the MTP draft reads them there
    if (h_rows && h_rows_ok && h_rows_n == (int64_t) n_tokens_all) {
        h_nextn_dev      = h_rows;
        h_nextn_backend  = h_rows_backend;
        h_nextn_dev_rows = h_rows_n;
    }
    if (!h_nextn_dev && h_host_ok && h_host_n == (int64_t) n_tokens_all) {
        h_nextn_host_rows = h_host_n;
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = true;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        // With the stages and an MTP draft fed per ubatch (nextn_cb), one ubatch (a single-ubatch batch, a
        // verification), more only for a batch the cb does not take: the buffer grows to it, never shrinks
        embd_nextn.size = (size_t) n_embd_out * (nextn_rows_want < 0 ? (int64_t) n_batch : std::max<int64_t>(nextn_rows_want, n_outputs_max));
    }

    // with a tail, the batch's last rows only
    const size_t n_layer_inp_rows = cparams.embeddings_layer_inp_tail > 0 ?
        std::min<size_t>(n_batch, cparams.embeddings_layer_inp_tail) : (size_t) n_batch;
    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * n_layer_inp_rows;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_layer_inp_rows};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, const llama_ubatch & ubatch, size_t token_offset,
                                         size_t n_tokens, size_t n_tokens_all) {
    // LLAMA_DFLASH_TAIL=0 (with llama_set_embeddings_layer_inp_tail): every row, as without a tail
    const int64_t tail  = cparams.embeddings_layer_inp_tail;
    const int64_t first = tail > 0 ? std::max<int64_t>(0, (int64_t) n_tokens_all - tail) : 0;
    if (token_offset == 0) {
        embd_layer_inp_first = first;
    }
    // ubatch row j is batch row token_offset + j (a single sequence split in order)
    bool in_order = ubatch.data && ubatch.data->batch_idxs.size() == n_tokens;
    for (size_t i = 0; in_order && i < n_tokens; ++i) {
        in_order = ubatch.data->batch_idxs[i] == (int32_t) (token_offset + i);
    }
    const bool whole = token_offset == 0 && n_tokens == n_tokens_all && in_order;

    bool extracted = false;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        const size_t row_floats = model.hparams.n_embd;
        GGML_ASSERT(nfloats % row_floats == 0);
        // with a tail, the graph may give the ubatch's last rows only
        const int64_t rows_t = (int64_t) (nfloats / row_floats);
        GGML_ASSERT(rows_t > 0 && rows_t <= (int64_t) n_tokens && (tail > 0 || rows_t == (int64_t) n_tokens));
        const int64_t j0 = (int64_t) n_tokens - rows_t;   // ubatch row of t's row 0

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        const size_t row_bytes = row_floats * sizeof(float);
        if (tail == 0) {
            const size_t dst_offset = token_offset * row_floats;
            GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);
            // Tensor-split backends require a zero source offset.
            ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        } else if (in_order) {
            // the rows of the batch's tail, placed at their batch row - first
            const int64_t g0 = (int64_t) token_offset + j0;
            const int64_t g1 = (int64_t) (token_offset + n_tokens);
            const int64_t a  = std::max(g0, first);
            if (a < g1) {
                GGML_ASSERT((size_t) (g1 - first) * row_floats <= embd_layer_inp[il].size);
                ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + (a - first) * row_floats,
                        (a - g0) * row_bytes, (g1 - a) * row_bytes);
            }
        } else {
            // rows out of order (several sequences): one by one at their batch row
            for (int64_t j = 0; j < rows_t; ++j) {
                const int64_t g = ubatch.data && (size_t) (j0 + j) < ubatch.data->batch_idxs.size() ?
                    ubatch.data->batch_idxs[j0 + j] : (int64_t) token_offset + j0 + j;
                if (g >= first) {
                    GGML_ASSERT((size_t) (g - first + 1) * row_floats <= embd_layer_inp[il].size);
                    ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + (g - first) * row_floats,
                            j * row_bytes, row_bytes);
                }
            }
        }
        // the whole batch in one ubatch: its rows stay on the device for a DFlash draft (llama_set_dflash_feat_from)
        if (whole && ggml_is_contiguous(t) && il < layer_inp_dev.size()) {
            layer_inp_dev[il]     = t;
            layer_inp_dev_backend = backend;
            layer_inp_dev_row0    = j0;
            layer_inp_dev_rows    = rows_t;
        }
        extracted = true;
    }
    // with a tail the rows are already in batch order: no reordering of them (output_reorder)
    return extracted && tail == 0;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    // the summaries are by row as the devices wrote them: the full rows first, then no summaries
    if (!output_swaps.empty() && vtopk.active) {
        vtopk_materialize();
        vtopk.active = false;
    }

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data() && cparams.embeddings_layer_inp_tail == 0) {   // with a tail: placed in batch order
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res;
    if (model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_GLM5_NEXT) {
        // the n_tokens*40 budget below is exhausted at ubatch 3840
        res = std::max<uint32_t>(n_tokens * 160, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_HRM_TEXT) {
        // the 128-slot looped graph needs roughly one stack per token budget
        res = std::max<uint32_t>(n_tokens * 80, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN4EXP && !getenv("LLAMA_QSA_ATT_SLICE")) {
        // its graph grows with the batch by the attention's slices of 4096 queries only: 8 818 nodes at 9536 tokens,
        // 14 338 at 32768 (0.24 a token), 6 947 for a generated token (1 224 tensors). The scheduler sizes its tables
        // by this bound (60 tensors of metadata a node, 25 GiB of address space at 40 nodes a token and 32768 tokens)
        // and clears part of them at each graph: 3.4 GiB of RAM more at -ub 32768 than at 9536. Another slice size
        // (LLAMA_QSA_ATT_SLICE) keeps the bound below
        res = 32u * model.n_tensors() + n_tokens * 2;
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_CLEF ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0) ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_HY_V4) {
        res = std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_rank > 0) {
        // DFlash2's convolutions and selector are shape work rather than matmuls,
        // so they cost ~8.6 nodes per tensor against ~5.9 for a plain DFlash draft
        res = std::max<uint32_t>(1024u, 12u*model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_small(const llama_ubatch & ubatch) {
    // the exact output count: a verification of 4 tokens (4 outputs) and a prompt's last 4 tokens (1 output) shared a
    // place, each rebuilding (and recapturing) the other at every request
    // and the kind of input: a DFlash draft's KV injection (embeddings, from the host or the device) and its block (tokens),
    // of the same size and without outputs, rebuilt each other's graph at every step
    const uint32_t kind = (ubatch.embd ? 1u : 0u) + (dflash_src.n_src > 0 ? 2u : 0u);
    const uint32_t key = (ubatch.n_tokens * (LLAMA_GRAPH_SMALL_MAX_TOKENS + 1) + (uint32_t) std::min<int64_t>(n_outputs, LLAMA_GRAPH_SMALL_MAX_TOKENS)) * 4 + kind;
    for (size_t i = 0; i < gf_res_small.size(); i++) {
        if (gf_res_small[i].first == key) {
            std::rotate(gf_res_small.begin(), gf_res_small.begin() + i, gf_res_small.begin() + i + 1);
            return gf_res_small[0].second.get();
        }
    }
    if (gf_res_small.size() >= LLAMA_GRAPH_SMALL_MAX_SHAPES) {
        auto & last = gf_res_small.back();
        ggml_backend_sched_plan_forget(sched.get(), last.second->get_gf());
        if (gf_res_prev_active == last.second.get()) {
            gf_res_prev_active = nullptr;
        }
        gf_res_small.pop_back();
    }
    gf_res_small.insert(gf_res_small.begin(), { key, llm_graph_result_ptr(new llm_graph_result(gf_res_reserve->get_max_nodes())) });
    return gf_res_small[0].second.get();
}

void llama_context::reset_graph_results() {
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    for (auto & e : gf_res_small) {
        e.second->reset();
    }
    gf_res_prev_active = nullptr;
    if (sched) {
        ggml_backend_sched_plan_clear(sched.get());
    }
}

llm_graph_result * llama_context::get_gf_res_prev() {
    auto & res = gf_res_prev[n_outputs > 0];
    if (!res) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    reset_graph_results();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            (reserve_live ? ggml_backend_sched_reserve_live : ggml_backend_sched_reserve_size)(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.prec_policy =*/ &model.prec_policy,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // the QSA pool tables built from the cells' positions (qwen4exp, kpool_layout_on_device): their inputs live in
        // host memory, which would put them on the CPU (a loop over every cell, then an upload) in a context whose
        // layers are not offloaded the same way (the MTP draft): they belong on the GPU that runs the attention
        // and the MTP draft's hidden-state input: copied there from the target's rows on the device (llama_set_mtp_h_from); as
        // a host input it went device -> host, then back with the scheduler's copy (2 x 10 MB a 256-token pass)
        if (strcmp(name, "qsa_pool_layout") == 0 || strcmp(name, "mtp_h_input_dev") == 0 ||
                strcmp(name, "dflash_feat_dev") == 0) {
            for (const auto & backend : backends) {
                if (ggml_backend_dev_type(ggml_backend_get_device(backend.get())) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                        ggml_backend_supports_op(backend.get(), cur)) {
                    ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                    break;
                }
            }
            return;
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        // TODO: add backend support to batch tensor_get? or some other way to speed this up
        for (const auto & winfo : winfos) {
            ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        // flush the reads
        for (const auto & rinfo : rinfos) {
            ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
        }
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            const int64_t n = winfo.size/ggml_element_size(winfo.tensor);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.org[i], mbuf_cur.cpy[i]);
            }
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            const int64_t n = rinfo.size/ggml_element_size(rinfo.tensor);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_tensor_copy(mbuf_cur.cpy[i], mbuf.org[i]);
                    }
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                const size_t   el   = ggml_element_size(src_t);
                const int64_t n_el = (int64_t) (n_copy / el);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                ggml_backend_tensor_copy(src_v, dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

// the serialized state written straight into pinned host memory, the tensors' bytes by copies queued on the stream of
// the backend that holds them (a snapshot inside a decode: ordered after the ubatch that wrote them, before the next)
class llama_io_write_snapshot : public llama_io_write_i {
public:
    llama_io_write_snapshot(uint8_t * p, size_t len, const std::vector<ggml_backend_t> & backends) :
        ptr(p), buf_size(len), backends(backends) {}

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        ggml_backend_t backend = nullptr;
        if (buf && !ggml_backend_buffer_is_host(buf)) {
            for (ggml_backend_t b : backends) {
                if (ggml_backend_get_default_buffer_type(b) == ggml_backend_buffer_get_type(buf)) {
                    backend = b;
                    break;
                }
            }
        }
        if (backend) {
            ggml_backend_tensor_get_async(backend, tensor, ptr, offset, size);
        } else {
            ggml_backend_tensor_get(tensor, ptr, offset, size);
        }
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
    const std::vector<ggml_backend_t> & backends;
};

void llama_context::set_seq_snapshots(llama_seq_id seq_id, const llama_pos * pos, int32_t n_pos, llama_state_seq_flags flags) {
    // the pinned buffers seq_snapshots_capture outgrew, freed here between two decodes, after a synchronize: the server
    // does not synchronize a batch without outputs, and freeing a pinned buffer waits for every stream (#106)
    if (!snap_bufs_outgrown.empty()) {
        synchronize();
        snap_bufs_outgrown.clear();
    }
    // the pinned buffers are kept for the next requests, also through a clear (n_pos = 0, after each prompt batch):
    // allocating one costs ~0.6 ms per MiB (112.6 MiB: 64 - 72 ms per prompt on the main thread, GPU idle)
    std::vector<ggml_backend_buffer_ptr> & bufs = snap_bufs;
    for (auto & sn : snaps) {
        if (sn.buf) {
            bufs.push_back(std::move(sn.buf));
        }
    }
    snaps.clear();
    snap_seq   = seq_id;
    snap_flags = flags;
    for (int32_t i = 0; i < n_pos; i++) {
        seq_snapshot sn;
        sn.pos = pos[i];
        if (!bufs.empty()) {
            sn.buf = std::move(bufs.back());
            bufs.pop_back();
        }
        snaps.push_back(std::move(sn));
    }
}

void llama_context::seq_snapshots_capture(const llama_ubatch & ubatch) {
    llama_pos last = -1;
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
            if (ubatch.seq_id[i][s] == snap_seq) {
                last = std::max(last, ubatch.pos[i]);
            }
        }
    }
    if (last < 0) {
        return;
    }
    for (auto & sn : snaps) {
        if (sn.taken || sn.pos != last + 1) {
            continue;
        }
        const size_t size = state_seq_get_size(snap_seq, snap_flags);
        if (size == 0) {
            continue;
        }
        const bool force_realloc = getenv("LLAMA_SNAP_FORCE_REALLOC") != nullptr;
        if (getenv("LLAMA_SNAP_DEBUG")) {
            LLAMA_LOG_ERROR("%s: [snapdbg] capture pos=%d size=%zu MiB buf=%s\n", __func__, (int) sn.pos, size >> 20, sn.buf ? "have" : "none");
        }
        if (!sn.buf || force_realloc || ggml_backend_buffer_get_size(sn.buf.get()) < size) {
            ggml_backend_buffer_type_t buft = nullptr;
            for (const auto & b : backends) {
                ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
                if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && (buft = ggml_backend_dev_host_buffer_type(dev))) {
                    break;
                }
            }
            // never freed here, inside the decode: hipHostFree waits for every stream, and the ubatch just queued may
            // wait for this very thread (the hosted MoE), the server then hangs with the request never started (#106).
            // Kept until the next set_seq_snapshots; the new one with room, as state_seq_capture's
            if (sn.buf) {
                snap_bufs_outgrown.push_back(std::move(sn.buf));
            }
            sn.buf.reset(ggml_backend_buft_alloc_buffer(buft ? buft : ggml_backend_cpu_buffer_type(), size + size / 16));
            if (!sn.buf) {
                continue;
            }
        }
        // Include child/peer backends (TP rank 1, pipeline stage 0) so their device tensors also use
        // stream-ordered async D2H copies instead of racing on ggml_cuda_once_stream while compute is in flight.
        std::vector<ggml_backend_t> snap_backends;
        snap_backends.reserve(backends.size() + (tp_rank1 ? tp_rank1->backends.size() : 0) + (stage_first ? stage_first->backends.size() : 0));
        for (const auto & b : backends) { snap_backends.push_back(b.get()); }
        if (tp_rank1)    { for (const auto & b : tp_rank1->backends)    { snap_backends.push_back(b.get()); } }
        if (stage_first) { for (const auto & b : stage_first->backends) { snap_backends.push_back(b.get()); } }
        llama_io_write_snapshot io((uint8_t *) ggml_backend_buffer_get_base(sn.buf.get()), size, snap_backends);
        try {
            io.write(&io_magic, sizeof(io_magic));
            io.write(&snap_seq, sizeof(snap_seq));
            state_seq_write_data(io, snap_seq, snap_flags);
            sn.size  = io.n_bytes();
            sn.taken = true;
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: error capturing the state before pos %d: %s\n", __func__, sn.pos, err.what());
        }
    }
}

size_t llama_context::state_seq_capture(llama_seq_id seq_id, llama_state_seq_flags flags) {
    capture_size = 0;
    const size_t size = state_seq_get_size(seq_id, flags);
    if (size == 0) {
        return 0;
    }
    if (!capture_buf || ggml_backend_buffer_get_size(capture_buf.get()) < size) {
        ggml_backend_buffer_type_t buft = nullptr;
        for (const auto & b : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && (buft = ggml_backend_dev_host_buffer_type(dev))) {
                break;
            }
        }
        // a state grows by a few MiB from a request to the next: room for it, so that the pinned buffer is allocated
        // once (freeing one synchronizes every stream); when it is outgrown, the work queued is waited for first, so
        // that the free never waits on a ubatch that waits for this thread (#106)
        if (capture_buf) {
            synchronize();
        }
        capture_buf.reset();
        capture_buf.reset(ggml_backend_buft_alloc_buffer(buft ? buft : ggml_backend_cpu_buffer_type(), size + size / 16));
        if (!capture_buf) {
            return 0;
        }
    }
    // Include child/peer backends (TP rank 1, pipeline stage 0) so their device tensors also use
    // stream-ordered async D2H copies instead of racing on ggml_cuda_once_stream while compute is in flight.
    std::vector<ggml_backend_t> cap_backends;
    cap_backends.reserve(backends.size() + (tp_rank1 ? tp_rank1->backends.size() : 0) + (stage_first ? stage_first->backends.size() : 0));
    for (const auto & b : backends) { cap_backends.push_back(b.get()); }
    if (tp_rank1)    { for (const auto & b : tp_rank1->backends)    { cap_backends.push_back(b.get()); } }
    if (stage_first) { for (const auto & b : stage_first->backends) { cap_backends.push_back(b.get()); } }
    llama_io_write_snapshot io((uint8_t *) ggml_backend_buffer_get_base(capture_buf.get()), size, cap_backends);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));
        state_seq_write_data(io, seq_id, flags);
        capture_size = io.n_bytes();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error capturing the state: %s\n", __func__, err.what());
        synchronize();   // whatever was queued is done before the buffer is used again
        return 0;
    }
    return capture_size;
}

size_t llama_context::state_seq_capture_data(uint8_t * dst, size_t size) {
    if (capture_size == 0 || !capture_buf || !dst || size < capture_size) {
        return 0;
    }
    synchronize();
    memcpy(dst, ggml_backend_buffer_get_base(capture_buf.get()), capture_size);
    return capture_size;
}

size_t llama_context::get_seq_snapshot(llama_seq_id seq_id, llama_pos pos, uint8_t * dst, size_t size) {
    if (seq_id != snap_seq) {
        return 0;
    }
    for (const auto & sn : snaps) {
        if (sn.pos != pos || !sn.taken) {
            continue;
        }
        if (dst) {
            synchronize();
            if (size < sn.size) {
                return 0;
            }
            memcpy(dst, ggml_backend_buffer_get_base(sn.buf.get()), sn.size);
        }
        return sn.size;
    }
    return 0;
}

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // the restored cells may sit anywhere in the KV cache: the whole of it taken back from the MoE expert cache first
    // (the next ubatch gives back what it does not read)
    kv_release_all();

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // a partial restoration of a hybrid memory reads the recurrent state only (llama_memory_hybrid::state_read): it writes
    // no cell of the KV cache, whose rows lent to the MoE expert cache stay lent (a server restores a checkpoint this
    // way before every request: ~2 000 entries moved and ~2 100 evicted each time, 34 ms, with a context of 409 600
    // cells of which 90 000 in use). LLAMA_STATE_PARTIAL_KEEP_LENT=0: taken back as for a full restoration
    static const bool keep_lent = !getenv("LLAMA_STATE_PARTIAL_KEEP_LENT") || atoi(getenv("LLAMA_STATE_PARTIAL_KEEP_LENT")) != 0;
    const bool recr_only = keep_lent && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0 &&
                           dynamic_cast<llama_memory_hybrid *>(memory.get()) != nullptr;
    if (!recr_only) {
        kv_release_all();   // see state_read_data
    }
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (sched) {   // none before a deferred reserve (a draft model that failed to load: the report on exit)
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

// who holds what, by device and owner, plus the expert cache's own counters (llama_get_memory_report)
llama_memory_report llama_context::memory_report() const {
    llama_memory_report report;

    const auto set_name = [](char * dst, size_t n, const std::string & s) {
        const size_t len = std::min(n - 1, s.size());
        memcpy(dst, s.c_str(), len);
        dst[len] = 0;
    };

    std::string host_name = "cpu";
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        host_name = ggml_backend_dev_name(cpu);
    }

    // one entry per (tier, device, kind); rows are emitted once everything is summed
    std::map<std::string, size_t> acc;
    const auto add = [&](const char * tier, const std::string & device, const char * kind, size_t bytes) {
        acc[std::string(tier) + '\n' + device + '\n' + kind] += bytes;
    };
    // the tier and name of a buffer type: is_host, else the owning device's type (a CPU buffer type shared between
    // backends stays under host); legacy host types have no device
    const auto buft_name = [&](ggml_backend_buffer_type_t buft, const char ** tier) {
        const bool host = buft ? ggml_backend_buft_is_host(buft) : false;
        ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        if (host || (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU)) {
            *tier = "host";
            return host_name;
        }
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            *tier = "gpu";
            return std::string(ggml_backend_dev_name(dev));
        }
        *tier = "meta";
        return std::string("meta");
    };

    const auto add_capacity = [&](ggml_backend_dev_t dev) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        llama_device_capacity cap{};
        set_name(cap.device, sizeof(cap.device), ggml_backend_dev_name(dev));
        cap.total = total;
        cap.free  = free;
        report.capacity.push_back(cap);
    };

    for (int i = 0; i < llama_model_n_devices(&model); i++) {
        ggml_backend_dev_t dev = llama_model_get_device(&model, i);
        if (dev && !model.devices[i].is_meta) {
            add_capacity(dev);
        }
    }
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        bool listed = false;
        for (int i = 0; i < llama_model_n_devices(&model); i++) {
            listed |= llama_model_get_device(&model, i) == cpu;
        }
        if (!listed) {
            add_capacity(cpu);
        }
    }
    const size_t room = llama_host_room_bytes();   // SIZE_MAX when unknown (not Linux)
    report.host_available = room == SIZE_MAX ? 0 : room;

    // the weights, by tensor: experts are the 3-D _exps / _chexps tensors (llama_model_host_expert_bytes' test)
    for (const auto & entry : model.tensors_by_name) {
        const std::string & name = entry.first;
        const ggml_tensor * t = entry.second;
        if (!t) {
            continue;
        }
        const bool expert = (name.find("_exps") != std::string::npos ||
                             name.find("_chexps") != std::string::npos) && ggml_n_dims(t) == 3;
        ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;
        if (!buffer || ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;   // a no_alloc model has no buffers: its weights show up as compute only
        }
        const size_t bytes = ggml_nbytes(t);
        if (ggml_backend_buffer_is_host(buffer)) {
            if (!expert) {
                add("host", host_name, "dense_weights", bytes);
            }
            continue;
        }
        const char * tier = nullptr;
        const std::string dev = buft_name(ggml_backend_buffer_get_type(buffer), &tier);
        add(tier, dev, expert ? "expert_weights" : "dense_weights", bytes);
    }

    if (memory) {
        for (const auto & entry : memory->memory_breakdown()) {
            const char * tier = nullptr;
            const std::string dev = buft_name(entry.first, &tier);
            add(tier, dev, "kv_cache", entry.second);
        }
        // the KV's rows below the step boundary are the KV's, the ones past it are the cache's (ranges it lends to its pools)
        // kv_lent_from 0 means nothing is lent (see llama_kv_cache's clear/shift guards)
        std::vector<std::pair<const ggml_tensor *, size_t>> lendable;
        memory->get_lendable_kv(lendable);
        const uint32_t lent_from = memory->get_kv_lent_from();
        for (const auto & entry : lendable) {
            const ggml_tensor * t = entry.first;
            if (!t || !t->buffer) {
                continue;
            }
            const char * tier = nullptr;
            const std::string dev = buft_name(ggml_backend_buffer_get_type(t->buffer), &tier);
            const uint64_t rows      = t->ne[1];
            const uint64_t lent_rows = lent_from > 0 && rows > lent_from ? rows - lent_from : 0;
            if (rows > lent_rows) {
                add(tier, dev, "kv_cache_hosted", entry.second * (rows - lent_rows));
            }
            if (lent_rows > 0) {
                add(tier, dev, "kv_cache_lent", entry.second * lent_rows);
            }
        }
    }

    if (sched.get()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            const char * tier = nullptr;
            const std::string dev = buft_name(buft, &tier);
            const size_t bytes = model.hparams.no_alloc ? backend_buf_exp_size[i] :
                ggml_backend_sched_get_buffer_size(sched.get(), backend);
            add(tier, dev, "compute", bytes);
        }
    }

    report.has_moe = ggml_backend_sched_moe_cache_stats(sched.get(), &report.moe);
    if (report.has_moe) {
        // the cache's devices are the CUDA ones, in the order ggml-cuda registers them
        const auto gpu_name = [&](int logical) {
            int n = 0;
            for (int i = 0; i < llama_model_n_devices(&model); i++) {
                ggml_backend_dev_t dev = llama_model_get_device(&model, i);
                if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                    continue;
                }
                if (n++ == logical) {
                    return std::string(ggml_backend_dev_name(dev));
                }
            }
            return std::string("gpu") + std::to_string(logical);
        };
        for (int i = 0; i < report.moe.n_devices; i++) {
            const struct ggml_moe_cache_device_stats & ds = report.moe.devices[i];
            const std::string name = gpu_name(ds.logical);
            add("gpu", name, "experts_pool",  ds.pool_bytes);
            add("gpu", name, "experts_zones", ds.zone_bytes);
            add("gpu", name, "experts_loans", ds.loan_bytes);
            if (ds.host_shared) {
                continue;   // EXPERT SPLIT: another card holds this card's host memory
            }
            // every card maps its own arena, so the host rows are per card
            add("host", name, "experts_arena",      ds.arena_bytes);
            add("host", name, "experts_arena_used", ds.arena_used_bytes);
        }
    }

    const size_t file_bytes = model.size();
    // a packed layer's expert tensors alias one host range, so take the dedup'd extent, not the sum of their nbytes
    const size_t expert_bytes = llama_model_host_expert_bytes(model);
    add("disk", "file", "expert_weights", expert_bytes);
    add("disk", "file", "dense_weights", expert_bytes < file_bytes ? file_bytes - expert_bytes : 0);

    for (const auto & entry : acc) {
        const std::string & key = entry.first;
        const size_t p0 = key.find('\n');
        const size_t p1 = key.find('\n', p0 + 1);
        llama_memory_row row{};
        set_name(row.tier,   sizeof(row.tier),   key.substr(0, p0));
        set_name(row.device, sizeof(row.device), key.substr(p0 + 1, p1 - p0 - 1));
        set_name(row.kind,   sizeof(row.kind),   key.substr(p1 + 1));
        row.bytes = entry.second;
        report.rows.push_back(row);
    }

    return report;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        // TODO: use llama_batch_ext here
        {
            llama_batch_compat compat(this, batch);
            if (!balloc->init(*compat.batch_ext, model.vocab, true)) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            reset_graph_results();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            memory->sync_device(sched.get());
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_mode              =*/ LLAMA_MOE_CACHE_MODE_UNSPECIFIED,
        /*.moe_cache_budget_mib        =*/ 0,
        /*.moe_cache_reserve_mib       =*/ 0,
        /*.moe_cache_expert_parallel   =*/ 0,
        /*.moe_cache_cpu_overlap       =*/ -2,
        /*.moe_cache_profile_path      =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.defer_reserve               =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.stage_il0                   =*/ 0,
        /*.stage_il1                   =*/ -1,
        /*.stage_device                =*/ -1,
        /*.tp_child                    =*/ 0,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_ubatch_fit(llama_context * ctx, uint32_t n_tokens) {
    return ctx->ubatch_fit(n_tokens);
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

bool llama_get_logits_topk_ith(llama_context * ctx, int32_t i, const llama_token ** ids, const float ** logits, int32_t * n,
                               float * thresh, llama_token * argmax, float * max_logit, float * lse) {
    ctx->synchronize();

    return ctx->get_logits_topk_ith(i, ids, logits, n, thresh, argmax, max_logit, lse);
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

int32_t llama_output_reserve(llama_context * ctx, int32_t n_outputs) {
    return (int32_t) ctx->reserve_outputs(n_outputs);
}

void llama_reserve_pending(llama_context * ctx) {
    ctx->sched_reserve();
}

bool llama_context::share_moe_cache(llama_context & owner) {
    // a context whose reserve was deferred (to borrow its compute buffers) measures its graphs first, allocating
    // nothing: its kernels' needs (the flash attention's queue scratch) are known when the owner primes the queues and
    // sizes the cache, instead of being allocated over the cache's reserve afterwards (46.6 MiB)
    if (!sched) {
        sched_measure_only = true;
        sched_reserve();
        sched_measure_only = false;
        sched_need_reserve = true;
    }
    // this context's expert weights in host memory, shown to the cache with the owner's when the owner's reserve creates
    // it: the pools' shares of the budget count them (a shape's pool otherwise took them in on top of its own share)
    owner.moe_cache_guest_weights.clear();
    for (const auto & [name, t] : model.tensors_by_name) {
        if (name.find("_exps") != std::string::npos && t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
            owner.moe_cache_guest_weights.push_back(t);
        }
    }
    if (owner.sched && !owner.moe_cache_guest_weights.empty()) {
        ggml_backend_sched_set_moe_guest_weights(owner.sched.get(), owner.moe_cache_guest_weights.data(),
                (int) owner.moe_cache_guest_weights.size());
    }
    // a deferred reserve of the owner creates its cache now
    owner.sched_reserve();
    void * session = ggml_backend_sched_get_moe_cache(owner.sched.get());
    if (!session) {
        return false;
    }
    moe_cache_shared = session;
    // a context whose reserve was deferred has no scheduler yet: the reserve below creates it with the session
    if (sched) {
        ggml_backend_sched_share_moe_cache(sched.get(), session);
    }
    // reserved again with the session: the scheduler shows its expert tensors to the cache (registered in place
    // before any graph of this context runs) and its MoE blocks go to the GPU
    sched_need_reserve = true;
    sched_reserve();
    LLAMA_LOG_INFO("%s: MoE cache shared with the context %p\n", __func__, (void *) &owner);
    if (tp_rank1 && owner.tp_rank1) {
        llama_tp_set_rank(1);
        const bool ok1 = tp_rank1->share_moe_cache(*owner.tp_rank1);
        llama_tp_set_rank(0);
        if (!ok1) {
            LLAMA_LOG_ERROR("%s: tensor-parallel MTP: share_moe_cache failed on rank 1\n", __func__);
            return false;
        }
    }
    return true;
}

bool llama_share_moe_cache(llama_context * ctx, llama_context * owner) {
    return ctx && owner && ctx->share_moe_cache(*owner);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

const float * llama_get_layer_inp_dev(llama_context * ctx, uint32_t lid, int64_t * row0, int64_t * n_rows) {
    ctx->synchronize();
    return ctx->get_layer_inp_dev(lid, row0, n_rows);
}

void llama_set_embeddings_layer_inp_tail(llama_context * ctx, uint32_t n_tail) {
    ctx->set_embeddings_layer_inp_tail(n_tail);
}

int32_t llama_get_embeddings_layer_inp_first(llama_context * ctx) {
    ctx->synchronize();
    return ctx->get_embeddings_layer_inp_first();
}

bool llama_set_dflash_feat_from(llama_context * ctx, llama_context * tgt, const int32_t * layer_ids, uint32_t n_layers,
                                int32_t row0, int32_t n_rows) {
    return ctx && tgt && ctx->set_dflash_feat_from(*tgt, layer_ids, n_layers, row0, n_rows);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

bool llama_set_mtp_h_from(llama_context * ctx, llama_context * tgt, const float * row_first) {
    return ctx->set_mtp_h_from(*tgt, row_first);
}

void llama_set_mtp_h_window(llama_context * ctx, int64_t row_base) {
    ctx->set_mtp_h_window(row_base);
}

void llama_set_nextn_rows_cb(llama_context * ctx, llama_nextn_rows_cb cb, void * user) {
    ctx->set_nextn_rows_cb(cb, user);
}

bool llama_set_mtp_h_rows(llama_context * ctx, const ggml_tensor * rows, int64_t n_rows, ggml_backend_t backend,
                          const float * row_first) {
    return ctx->set_mtp_h_rows(rows, n_rows, backend, row_first);
}

bool llama_set_mtp_h_rows_ev(llama_context * ctx, const ggml_tensor * rows, int64_t n_rows, ggml_backend_t backend,
                             const float * row_first, ggml_backend_event_t ev_ready) {
    return ctx->set_mtp_h_rows_ev(rows, n_rows, backend, row_first, ev_ready);
}

bool llama_mtp_h_rows_record(llama_context * ctx, ggml_backend_t backend, ggml_backend_event_t ev) {
    return ctx->mtp_h_rows_record(backend, ev);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
void llama_set_seq_snapshots(llama_context * ctx, llama_seq_id seq_id, const llama_pos * pos, int32_t n_pos, llama_state_seq_flags flags) {
    ctx->set_seq_snapshots(seq_id, pos, n_pos, flags);
}

size_t llama_get_seq_snapshot(llama_context * ctx, llama_seq_id seq_id, llama_pos pos, uint8_t * dst, size_t size) {
    return ctx->get_seq_snapshot(seq_id, pos, dst, size);
}

size_t llama_state_seq_capture(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_capture(seq_id, flags);
}

size_t llama_state_seq_capture_data(llama_context * ctx, uint8_t * dst, size_t size) {
    return ctx->state_seq_capture_data(dst, size);
}

size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

bool llama_moe_cpu_counts(uint64_t * rows, uint64_t * experts, uint64_t * later) {
    return ggml_backend_moe_cache_cpu_counts(rows, experts, later);
}

llama_memory_report llama_get_memory_report(const struct llama_context * ctx) {
    return ctx->memory_report();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
