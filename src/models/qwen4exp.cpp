#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "../../ggml/src/ggml-backend-moe-cache.h"

#include <algorithm>
#include <cstdlib>
#include <cinttypes>

// Small token batches (generation, an MTP verification): the token embedding rows gathered and dequantized by the host
// into an f32 input instead of a get_rows node of the CPU backend (the table stays in RAM), and the PLE rows read by the
// host after the graph's launch (Strata's way), while the GPU computes the layers before the PLE layer, which waits for
// them (ggml-cuda's host rows): no CPU split, one GPU graph, and the PLE reads (~48 random rows of a 36 GiB table, ~0.2 ms)
// off the critical path. The same values (the CPU get_rows dequantizes the same rows with the same function).
// LLAMA_HOST_EMBD=0: both get_rows at the start of the graph.
static constexpr int64_t QWEN4EXP_HOST_EMBD_MAX_TOKENS = 8;

static void qwen4exp_gather_rows(const ggml_tensor * table, const int32_t * idx, int64_t n, std::vector<float> & buf,
                                 ggml_tensor * dst) {
    const int64_t ne0 = table->ne[0];
    buf.resize((size_t) n * ne0);
    const auto * tt = ggml_get_type_traits(table->type);
    for (int64_t i = 0; i < n; ++i) {
        GGML_ASSERT(idx[i] >= 0 && idx[i] < table->ne[1]);
        const char * row = (const char *) table->data + (size_t) idx[i] * table->nb[1];
        if (table->type == GGML_TYPE_F32) {
            memcpy(buf.data() + i * ne0, row, ne0 * sizeof(float));
        } else {
            tt->to_float(row, buf.data() + i * ne0, ne0);
        }
    }
    ggml_backend_tensor_set(dst, buf.data(), 0, buf.size() * sizeof(float));
}

static bool qwen4exp_host_table(const ggml_tensor * t) {
    return t && t->data && t->buffer && ggml_backend_buffer_is_host(t->buffer) && ggml_is_matrix(t) &&
           (t->type == GGML_TYPE_F32 || ggml_get_type_traits(t->type)->to_float != nullptr);
}

// the GPU backend's rows written after the launch (ggml-cuda: ggml_cuda_host_rows_*): the mapped buffer and the task
struct qwen4exp_host_rows_procs {
    void * (*buffer)(size_t) = nullptr;
    void (*task)(void (*)(void *), void *) = nullptr;
};
static const qwen4exp_host_rows_procs & qwen4exp_host_rows() {
    static const qwen4exp_host_rows_procs procs = [] {
        qwen4exp_host_rows_procs p;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || !reg) {
                continue;
            }
            p.buffer = (void * (*)(size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_rows_buffer");
            p.task   = (void (*)(void (*)(void *), void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_rows_task");
            if (p.buffer && p.task) {
                break;
            }
            p = {};
        }
        return p;
    }();
    return procs;
}

// the rows written by the host are waited for by a node of the GPU backend, which computes it only if the layers that read
// the rows are on the GPU: with them on the CPU (-ngl 0, or --fit leaving them there on a 16 GB card), the CPU computed the
// node from a buffer nobody wrote, the GPU never read a slot, and the host waited forever for a free slot 16 batches later
// (#110: the first request never answered)
static bool qwen4exp_ple_on_device(const llama_model & model) {
    for (const auto & layer : model.layers) {
        if (layer.ple_value && (!layer.ple_value->buffer || ggml_backend_buffer_is_host(layer.ple_value->buffer))) {
            return false;
        }
    }
    return true;
}

// the token embeddings of a host-gathered batch (see above)
class llm_graph_input_qwen4exp_tok_host : public llm_graph_input_i {
public:
    explicit llm_graph_input_qwen4exp_tok_host(const llama_model & model) : model(model) {}
    virtual ~llm_graph_input_qwen4exp_tok_host() = default;

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch->token && !ubatch->embd);
        qwen4exp_gather_rows(model.tok_embd, ubatch->token, ubatch->n_tokens, buf, embd);
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.token && !params.ubatch.embd && embd->ne[1] == (int64_t) params.ubatch.n_tokens;
    }

    ggml_tensor * embd = nullptr;   // F32 [n_embd, n_tokens]

    const llama_model & model;

    std::vector<float> buf;
};

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // the MTP block is a QSA layer like the last trunk one, but some MTP files (Unsloth's) give it no compress ratio:
    // it takes the last QSA layer's, as in ik_llama.cpp (#2369); with 0, its indexer input would be built but unused
    const uint32_t n_trunk = hparams.n_layer_all - hparams.n_layer_nextn;
    for (uint32_t il = n_trunk; il < hparams.n_layer_all; ++il) {
        if (hparams.dsv4_compress_ratios[il] != 0) {
            continue;
        }
        for (uint32_t j = n_trunk; j-- > 0;) {
            if (hparams.dsv4_compress_ratios[j] != 0) {
                hparams.dsv4_compress_ratios[il] = hparams.dsv4_compress_ratios[j];
                LLAMA_LOG_INFO("%s: MTP layer %u takes the compress ratio %u of layer %u\n", __func__, il, hparams.dsv4_compress_ratios[j], j);
                break;
            }
        }
    }

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 48: type = LLM_TYPE_A3B; break;
        case 40: type = LLM_TYPE_35B_A3B; break; // Qwen4-35B-A3B
        default: type = LLM_TYPE_UNKNOWN;
    }

    // Qwen4-35B-A3B: the expert cache's tail skip (missed experts routed only at the lowest ranks left out of a decode
    // step, GGML_CUDA_MOE_TAIL_SKIP) is off by default: every token computes all its experts. A value set by the user
    // is kept (GGML_CUDA_MOE_TAIL_SKIP=7 turns it on)
    // (said at each load: --fit reads the hyperparameters once before, without logging)
    static bool set_here = false;
    if (type == LLM_TYPE_35B_A3B && (set_here || !getenv("GGML_CUDA_MOE_TAIL_SKIP"))) {
        if (!set_here) {
#ifdef _WIN32
            _putenv_s("GGML_CUDA_MOE_TAIL_SKIP", "0");
#else
            setenv("GGML_CUDA_MOE_TAIL_SKIP", "0", 0);
#endif
            set_here = true;
        }
        LLAMA_LOG_INFO("%s: Qwen4-35B-A3B: expert tail skip off (GGML_CUDA_MOE_TAIL_SKIP=7 turns it on)\n", __func__);
    }
    // Qwen4-35B-A3B: the side group (GGML_CUDA_SIDE: a layer's small products and the indexer's chain on a second stream
    // beside its big products; under HRX only, ggml-cuda) on by default; not for Qwen3.8 (a replay hung). A value set by the
    // user is kept (GGML_CUDA_SIDE=0 turns it off)
    static bool side_here = false;
    if (type == LLM_TYPE_35B_A3B && (side_here || !getenv("GGML_CUDA_SIDE"))) {
        if (!side_here) {
#ifdef _WIN32
            _putenv_s("GGML_CUDA_SIDE", "1");
#else
            setenv("GGML_CUDA_SIDE", "1", 0);
#endif
            side_here = true;
        }
        LLAMA_LOG_INFO("%s: Qwen4-35B-A3B: side group on, used only if the HRX runtime is loaded (GGML_CUDA_SIDE=0 turns it off)\n", __func__);
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;
    // an MTP-only file carries the MTP block, and maybe the embeddings and the LM head, but no trunk
    const bool mtp_only   = nf.trunk == TENSOR_NOT_REQUIRED;
    // TRIAL LLAMA_MTP_TOP_K=N: the draft's QSA budget (cells its attention reads, a multiple of the block size) instead of
    // the file's (2048), for the MTP-only file alone: the draft's precision against its cost
    if (mtp_only && getenv("LLAMA_MTP_TOP_K") && hparams.indexer_kpool > 0) {
        const uint32_t k = (uint32_t) atoi(getenv("LLAMA_MTP_TOP_K"));
        if (k >= hparams.indexer_kpool && k % hparams.indexer_kpool == 0) {
            LLAMA_LOG_INFO("%s: MTP file: indexer top_k %u instead of %u (LLAMA_MTP_TOP_K)\n", __func__, k, hparams.indexer_top_k);
            hparams.indexer_top_k = k;
        }
    }

    // a "shared" MTP-only file may lack the embeddings and the LM head: it takes the target's (llama_model_share_mtp_io)
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, mtp_only ? TENSOR_NOT_REQUIRED : 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    // an MTP draft head may carry its own LM head cut to its most frequent tokens (FR-Spec):
    // d2t maps its rows to target token ids, as for EAGLE3 and DFlash
    int64_t n_vocab_out = n_vocab;
    if (mtp_only && ml.get_tensor_meta("d2t")) {
        n_vocab_out = ml.get_tensor_meta("d2t")->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_out }, 0);
        LLAMA_LOG_INFO("%s: MTP draft head over %lld of %lld tokens (d2t)\n", __func__, (long long) n_vocab_out, (long long) n_vocab);
    }

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, d2t ? 0 : TENSOR_NOT_REQUIRED);
    // the LM head is not tied to the embeddings: an MTP-only file without one takes the target's, not its embeddings
    if (output == NULL && !mtp_only) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_down   = create_tensor(tn(LLM_TENSOR_HC_ATTN_DOWN,   "weight", il), { hc_dim, hc_lr }, flags);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        layer.hc_attn_inject = create_tensor(tn(LLM_TENSOR_HC_ATTN_INJECT, "weight", il), { hc_dim, hc }, flags);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_down    = create_tensor(tn(LLM_TENSOR_HC_FFN_DOWN,    "weight", il), { hc_dim, hc_lr }, flags);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        layer.hc_ffn_inject  = create_tensor(tn(LLM_TENSOR_HC_FFN_INJECT,  "weight", il), { hc_dim, hc }, flags);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            layer.wqkv       = create_tensor(tn(LLM_TENSOR_ATTN_QKV,   "weight", il), { n_embd, key_dim * 2 + value_dim }, flags);
            layer.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,  "weight", il), { n_embd, value_dim }, flags);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,   "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,  "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, hc_dim }, flags);
        }

        // the router is stored as F32 but holds the BF16 values of the original model: loaded as BF16, half the bytes
        // read at every layer (the router's product and the next layer's pre-gating)
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags | TENSOR_BF16_IF_EXACT);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // RMS per hc stream of the trunk residual, so the gammas load as [n_embd, hc] like the mixer norms
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// Returns the mixed [n_embd, T] stream; `inject` gets the [hc, T] scatter weights.
ggml_tensor * llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor ** inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    // named "norm": the layer's device runs it (llama_context's callback), not the device of the previous layer's
    // output, so a layer split over GPUs copies the streams once at the boundary instead of the streams and their norm
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    // the scatter weights read the same normalized streams as the low-rank gate: build them here,
    // next to it, rather than where the combine consumes them
    // while decoding, xn (n_embd*hc = 10240 per token) may be converted to f16 for the down and inject products
    // rather than quantized: far more precise and, read by every row, half the f32 size; larger batches keep
    // the backend's batched product (see the gate below)
    const auto allow_f16 = [nt](ggml_tensor * mm) {
        if (mm->op == GGML_OP_MUL_MAT && nt <= 16) {
            ggml_prec_set_src(mm, GGML_PREC_F16, 1);
        }
    };
    if (inject) {
        *inject = build_lora_mm(w_inject, xn);
        allow_f16(*inject);
        cb(*inject, "hc_inject", il);
        ggml_build_forward_expand(gf, *inject);
    }

    ggml_tensor * lo = build_lora_mm(w_down, xn);
    allow_f16(lo);
    lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    if (gate->op == GGML_OP_MUL_MAT && nt <= 16) {
        // lo (n_lo = 320 per token) not quantized for this product while decoding: more precise, and as fast
        // (the weights' bandwidth is the cost). Not for larger batches: a backend whose batched product
        // only quantizes would fall back to a slower one (prefill -1.2 % with hipBLAS in F32)
        ggml_prec_set_src(gate, GGML_PREC_F32, 1);
    }
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        if (il >= 0) {
            res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
        }
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    return mixed;
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, ggml_scale(ctx0, inject, 1.0f / (float) hc));
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    // small token batches: the embedding rows gathered by the host (llm_graph_input_qwen4exp_tok_host)
    static const bool host_embd_on = !getenv("LLAMA_HOST_EMBD") || atoi(getenv("LLAMA_HOST_EMBD")) != 0;
    bool embd_has_lora = false;
    for (const auto & lora : *loras) {
        if ((model.tok_embd && lora.first->get_weight(model.tok_embd) != nullptr) ||
            (model.per_layer_tok_embd && lora.first->get_weight(model.per_layer_tok_embd) != nullptr)) {
            embd_has_lora = true;
            break;
        }
    }
    const bool host_embd = host_embd_on && ubatch.token && !ubatch.embd && n_tokens <= QWEN4EXP_HOST_EMBD_MAX_TOKENS &&
                           !embd_has_lora && hparams.n_embd_inp() == n_embd && hparams.f_embedding_scale == 0.0f &&
                           qwen4exp_host_table(model.tok_embd) && hparams.ple_n_heads > 0 &&
                           qwen4exp_host_table(model.per_layer_tok_embd) &&
                           // the GPU backend waits for the rows, the hosted MoE serves its mailboxes (at most 64 routed rows)
                           qwen4exp_host_rows().buffer && n_tokens * hparams.n_expert_used() <= 64 &&
                           qwen4exp_ple_on_device(model) &&
                           qwen4exp_host_rows().buffer((size_t) hparams.ple_head_dim * hparams.ple_n_heads * n_tokens * sizeof(float));

    // a stage of a prefill pipeline (llama_cparams::stage_il0 / stage_il1): only the layers [il0, il1)
    const int il0 = cparams.stage_il0;
    const int il1 = cparams.stage_il1 < 0 ? (int) n_layer : cparams.stage_il1;
    const bool stage_first = il0 == 0;
    const bool stage_last  = il1 == (int) n_layer;
    bool stage_ple = false;
    bool stage_qsa = false;
    for (int il = il0; il < il1; ++il) {
        stage_ple = stage_ple || hparams.is_ple(il);
        stage_qsa = stage_qsa || !hparams.is_recr(il);
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0 && stage_ple) {
        ple_emb = build_inp_ple(mctx_hyb, host_embd);
        if (!host_embd) {
            // make sure ple_emb and build_inp_embd are in the same graph split
            // a prompt's batch whose rows are gathered quantized (llama_embd_raw_rows): only the gather is queued here, the
            // conversion to F32 follows at the PLE layer, among the GPU's nodes. Queued here, between two gathers of the
            // CPU, the scheduler gave it to the CPU and the GPU got the F32 rows as an input, alive from the start of the
            // graph to the PLE layer (10 KiB a token, over the first layer's blocks: the reservation stayed 195 MiB above
            // the live maximum at 32768 tokens) instead of the quantized ones (1 920 bytes a token in Q5_1).
            // LLAMA_PLE_CAST_LATE=0: the conversion queued here
            // (2, a diagnostic: the conversion on the GPU but queued right after the first residual, alive as before)
            static const bool cast_late = !getenv("LLAMA_PLE_CAST_LATE") || atoi(getenv("LLAMA_PLE_CAST_LATE")) != 0;
            ggml_tensor * first = ple_emb;
            if (cast_late && n_tokens > 256) {
                ggml_tensor * cast = ple_emb->op == GGML_OP_RESHAPE ? ple_emb->src[0] : ple_emb;
                if (cast && cast->op == GGML_OP_CPY && cast->src[0] && ggml_is_quantized(cast->src[0]->type)) {
                    first = cast->src[0];
                }
            }
            ggml_build_forward_expand(gf, first);
        }
        // else the PLE rows are read by the host after the launch while the GPU computes the layers before the PLE layer,
        // which waits for them (Strata reads them after its graph's launch the same way)
    }

    ggml_tensor * inpL = nullptr;
    if (!stage_first) {
        // the residual the previous stage wrote, in this device's buffer: read in place
    } else if (host_embd) {
        auto inp = std::make_unique<llm_graph_input_qwen4exp_tok_host>(model);
        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->embd);
        inpL = inp->embd;
        res->add_input(std::move(inp));
        res->t_inp_embd = inpL;
    } else {
        inpL = build_inp_embd(model.tok_embd);
    }
    if (inpL) {
        cb(inpL, "model.input_embed", -1);
        ggml_build_forward_expand(gf, inpL);
    }

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0 && stage_qsa) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = stage_last ? build_inp_out_ids() : nullptr;

    ggml_tensor * res_hc = nullptr;
    if (stage_first) {
        // the wide residual starts as hc identical copies of the embedding. A prompt's batch: a view that reads the
        // embedding hc times (ggml_view_bcast_3d) instead of the copies, 30 KiB a token alive through the first
        // half-layer (the peak of a prompt's compute buffer once the PLE layer's is lower); its two readers, the norm of
        // the first mix and the first combine, read their source by its strides. LLAMA_HC_INIT_VIEW=0: the copies
        static const bool init_view = !getenv("LLAMA_HC_INIT_VIEW") || atoi(getenv("LLAMA_HC_INIT_VIEW")) != 0;
        const bool layer_inp0 = (size_t) il0 < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il0];
        if (init_view && n_tokens > 256 && cparams.fused_dsv4_hc_pre && cparams.fused_dsv4_hc_post && !layer_inp0 &&
                !hparams.is_ple(il0) && inpL->type == GGML_TYPE_F32 && ggml_is_matrix(inpL) && ggml_is_contiguous(inpL)) {
            res_hc = ggml_view_bcast_3d(ctx0, inpL, hc);
        } else {
            res_hc = ggml_repeat_4d(ctx0,
                    ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
                    n_embd, hc, n_tokens, 1);
        }
        cb(res_hc, "hc_init", -1);
    } else if (cparams.stage_in) {
        GGML_ASSERT(ggml_nelements(cparams.stage_in) >= n_embd*hc*n_tokens);
        res_hc = ggml_view_3d(ctx0, cparams.stage_in, n_embd, hc, n_tokens,
                n_embd*ggml_element_size(cparams.stage_in), n_embd*hc*ggml_element_size(cparams.stage_in), 0);
        cb(res_hc, "stage_in", -1);
    } else {
        // the reservation of the graphs (no buffer from the previous stage yet): an input of the same shape
        res_hc = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_input(res_hc);
        cb(res_hc, "stage_in_reserve", -1);
    }
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);
    if (ple_emb && !host_embd && getenv("LLAMA_PLE_CAST_LATE") && atoi(getenv("LLAMA_PLE_CAST_LATE")) == 2) {
        ggml_build_forward_expand(gf, ple_emb);
    }

    // a DFlash tap of Qwen4-35B-A3B is the layer's attention input after its hc mix (SGLang PR #38642), what RadixArk's
    // drafter was trained on: +13 to +22 % of generation against the plain mean of the streams (PR #45142, glm5_next),
    // EN, FR and GSM8K. Qwen3.8 keeps the mean. LLAMA_DFLASH_TAP=mix or =mean forces one or the other
    static const char * tap_env = getenv("LLAMA_DFLASH_TAP");
    const bool tap_mix = tap_env && strcmp(tap_env, "mix")  == 0 ? true
                       : tap_env && strcmp(tap_env, "mean") == 0 ? false
                       : model.type == LLM_TYPE_35B_A3B;
    for (int il = il0; il < il1; ++il) {
        const bool tap = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        if (tap && !tap_mix) {
            // with a tail (a DFlash draft over a sliding window), the ubatch's last rows only: the others are neither
            // computed nor kept (5 layers x 2560 floats a token: 1.6 GiB at -ub 32768, alive to the graph's end)
            ggml_tensor * src = res_hc;
            const int64_t tail = cparams.embeddings_layer_inp_tail;
            if (tail > 0 && tail < res_hc->ne[2]) {
                src = ggml_view_3d(ctx0, res_hc, res_hc->ne[0], res_hc->ne[1], tail, res_hc->nb[1], res_hc->nb[2],
                        (res_hc->ne[2] - tail)*res_hc->nb[2]);
            }
            res->t_layer_inp[il] = hc_stream_mean(ctx0, src);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            // the layer before ends first, at every batch size. The walk of the PLE's gate reaches the key before the residual: the key
            // (40 KiB a token) was computed while the residual of before the last combine was still alive next to the new one, and its
            // product stood inside the experts' nodes of the layer before, which kept them from being fused (65 to 256 tokens until 29 Dec.)
            ggml_build_forward_expand(gf, res_hc);
            if (host_embd) {
                ggml_build_forward_expand(gf, ple_emb);
            }
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                &inject, il);

        ggml_build_forward_expand(gf, cur);
        if (tap && tap_mix) {
            const int64_t tail = cparams.embeddings_layer_inp_tail;
            ggml_tensor * src = cur;
            if (tail > 0 && tail < cur->ne[1]) {
                src = ggml_view_2d(ctx0, cur, cur->ne[0], tail, cur->nb[1], (cur->ne[1] - tail)*cur->nb[1]);
            }
            res->t_layer_inp[il] = ggml_cont(ctx0, src);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        // the last layer: the residual's output rows taken before the attention, so that the whole residual (128 MiB in F32
        // at 4096 tokens) dies with its mix instead of living through the indexer's scores (the plan's peak). The rows of
        // the attention's output and of the inject are taken after it, as below
        const bool crop_last = il == n_layer - 1 && crop_before_nextn(inp_out_ids);
        if (crop_last) {
            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
            ggml_build_forward_expand(gf, res_hc);
        }

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, sections, il);
        }

        if (crop_last) {
            // everything below is per token, so drop the rows that produce no output
            cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
            inject = ggml_get_rows(ctx0, inject, inp_out_ids);
        }

        res_hc = build_hc_combine(res_hc, cur, inject, il);
        // LLAMA_HC0_F16=1 (quality test): layer 0's streams after the attention rounded to FP16
        if (il == 0 && n_tokens > 256 && getenv("LLAMA_HC0_F16") && atoi(getenv("LLAMA_HC0_F16")) != 0) {
            res_hc = ggml_cast(ctx0, ggml_cast(ctx0, res_hc, GGML_TYPE_F16), GGML_TYPE_F32);
        }

        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                &inject, il);

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        // the cvec hook, where the Strata engine's cvec kernel documents this graph's placement: after the layer's
        // FFN write (the second build_hc_combine), every hc stream of every token gets the control vector applied
        // (add: h <- h + d, project: h <- h - s (h . v) v, --cvec-mode); tensor_for returns nullptr without a
        // loaded vector or outside --control-vector-layer-range, so this is a no-op with no vector in use
        res_hc = build_cvec(res_hc, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    // "layer n_layer's input": the last layer's output, before the final mixer (a DFlash tap on the final state)
    if (stage_last && (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        res->t_layer_inp[n_layer] = hc_stream_mean(ctx0, res_hc);
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
    }

    if (!stage_last) {
        // the next stage reads the residual from its own copy of stage_out (none yet when the first stage reserves its
        // graphs, inside its constructor: the output is then left in the compute buffer)
        if (!cparams.stage_out) {
            ggml_build_forward_expand(gf, res_hc);
            return;
        }
        if (ggml_nelements(cparams.stage_out) < ggml_nelements(res_hc)) {
            fprintf(stderr, "%s: stage_out %" PRId64 " elems (%" PRId64 " rows) < res_hc %" PRId64 " elems (ubatch %" PRId64 " tokens, n_ubatch %u, hc %" PRId64 ")\n",
                    __func__, ggml_nelements(cparams.stage_out), cparams.stage_out->ne[1],
                    ggml_nelements(res_hc), n_tokens, cparams.n_ubatch, hc);
        }
        GGML_ASSERT(ggml_nelements(cparams.stage_out) >= ggml_nelements(res_hc));
        ggml_tensor * out = ggml_view_3d(ctx0, cparams.stage_out, n_embd, hc, n_tokens,
                n_embd*ggml_element_size(cparams.stage_out), n_embd*hc*ggml_element_size(cparams.stage_out), 0);
        out = ggml_cpy(ctx0, res_hc, out);
        cb(out, "stage_out", -1);
        ggml_build_forward_expand(gf, out);
        return;
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params) :
    graph(model, params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_out(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_out(), n_tokens);
    ggml_set_input(inp->h);
    inp->h_src = cparams.mtp_h_src;
    // copied from the target's rows on the device: on the GPU (graph_get_cb); filled by the host otherwise, in host memory
    // where the scheduler's input copies order its writes after the previous pass
    inp->h_dev = inp->h_src && (inp->h_src->src || inp->h_src->host);
    if (inp->h_dev) {
        cb(inp->h, "mtp_h_input_dev", -1);
    } else {
        ggml_set_name(inp->h, "mtp_h_input");
    }

    // LLAMA_MTP_PF (bits, 3 by default; 0: the previous graph): the draft's prompt batches (over 8 tokens: the prompt's K/V pass, -ubd
    // rows a graph). RX 7900 XT, 19k prompt (rocprof, -ubd 1024): 4.0 ms a 1024-row graph, of which 0.76 ms of GPU idle
    // on the CPU split's input copy (the f32 token rows, 10 MB at PCIe 3.0 speed), and 1.43 + 0.26 + 0.07 ms for
    // eh_proj, its concat and the repeat of e_norm.
    //  1: the token rows gathered in their type on the host and dequantized by the GPU (llama_embd_raw_rows, as
    //     build_inp_embd does): 2720 bytes a token cross instead of 10240. The same values
    //  2: eh_proj = [W_e | W_h] as two products: W_e e_norm, the same for the hc streams, once a token (n_tokens
    //     columns) instead of hc times, W_h h_norm over hc x n_tokens columns, their sum broadcast over the streams:
    //     107 -> 67 GFLOP a 1024-row graph, no repeat and no concat (120 KB a token). The halves are views of the
    //     weight's rows (the products take a row stride). Not bit for bit: two FP32 sums added
    // 19k prompt (rocprof): the draft's stream 82 -> 64 ms of kernels, besides the copies
    static const int mtp_pf = getenv("LLAMA_MTP_PF") ? atoi(getenv("LLAMA_MTP_PF")) : 3;

    // a shared head without its own embeddings or LM head is built alone only for --fit to measure it, before the target
    // exists (llama_model_share_mtp_io): what the target's tensors would produce stands in, as inputs of the same shape
    ggml_tensor * tok_embd;
    if (model.tok_embd && (mtp_pf & 1) && n_tokens > 8 && llama_embd_raw_rows(model.tok_embd)) {
        ggml_tensor * rows = ggml_get_rows_raw(ctx0, model.tok_embd, inp->tokens);
        ggml_build_forward_expand(gf, rows);
        tok_embd = ggml_cast(ctx0, rows, GGML_TYPE_F32);
    } else if (model.tok_embd) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(tok_embd);
    }
    cb(tok_embd, "mtp_tok_embd", il);
    // first in the graph: the lookup runs on the CPU (token embeddings in RAM), before the GPU part, which then makes a
    // single split (otherwise the GPU ops built first, the QSA pool layout, made a split of their own before it)
    ggml_build_forward_expand(gf, tok_embd);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    // a prompt batch with no output (process()): only the layer's cache writes are read later, by the draft's own passes
    // (Strata's draft_kv): no query, no attention, nothing after; LLAMA_MTP_KV_ONLY=0 builds the whole layer
    static const bool kv_only_off = getenv("LLAMA_MTP_KV_ONLY") && atoi(getenv("LLAMA_MTP_KV_ONLY")) == 0;
    const bool kv_only = !kv_only_off && n_outputs == 0 && n_tokens > 8;

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb, kv_only);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = kv_only ? nullptr : build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * eh_w = layer.nextn.eh_proj;
    const bool eh_split = (mtp_pf & 2) && n_tokens > 8 && ggml_is_matrix(eh_w) && eh_w->ne[0] == 2*n_embd &&
        eh_w->ne[1] == n_embd && n_embd % ggml_blck_size(eh_w->type) == 0;

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    if (!eh_split) {
        e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    }
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * res_hc;
    if (eh_split) {
        // LLAMA_MTP_PF & 2 (above): [W_e | W_h] [e ; h_s] = W_e e + W_h h_s for each stream s
        ggml_tensor * w_e = ggml_view_2d(ctx0, eh_w, n_embd, n_embd, eh_w->nb[1], 0);
        ggml_tensor * w_h = ggml_view_2d(ctx0, eh_w, n_embd, n_embd, eh_w->nb[1], ggml_row_size(eh_w->type, n_embd));
        ggml_tensor * p_e = ggml_mul_mat(ctx0, w_e, e_norm);                                              // [n_embd, n_tokens]
        ggml_tensor * p_h = ggml_mul_mat(ctx0, w_h, ggml_reshape_2d(ctx0, h_norm, n_embd, hc*n_tokens));  // [n_embd, hc*n_tokens]
        cb(p_e, "mtp_eh_proj_e", il);
        cb(p_h, "mtp_eh_proj_h", il);
        res_hc = ggml_add(ctx0, ggml_reshape_3d(ctx0, p_h, n_embd, hc, n_tokens), ggml_reshape_3d(ctx0, p_e, n_embd, 1, n_tokens));
    } else if (n_tokens > 8) {
        // a prompt batch: one product over hc x n_tokens columns, the weights read once (as [.., hc, n_tokens] it was
        // n_tokens products of hc columns, each reading the 14 MB of eh_proj: 2.9 ms a 256-token pass on an RX 7900 XT)
        ggml_tensor * eh_in = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
        res_hc = ggml_reshape_3d(ctx0, build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens)),
                                 n_embd, hc, n_tokens);
    } else {
        ggml_tensor * eh_in = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
        res_hc = build_lora_mm(layer.nextn.eh_proj, eh_in); // [n_embd, hc, n_tokens]
    }
    cb(res_hc, "mtp_eh_proj", il);

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, &inject, il);

    if (kv_only) {
        build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, sections, il, true);
        return;
    }

    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, sections, il);
    res_hc = build_hc_combine(res_hc, cur, inject, il);

    // only the output rows go through the FFN when nothing reads the others (the attention above has
    // written every token's KV): a catch-up decode with no output (process()) then skips the MoE
    const bool out_early = inp_out_ids && (cparams.embeddings_nextn_masked || !cparams.embeddings_nextn);
    if (out_early) {
        const int64_t n_out = inp_out_ids->ne[0];
        res_hc = ggml_reshape_3d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens), inp_out_ids),
                n_embd, hc, n_out);
    }

    cur    = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, &inject, il);
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    ggml_tensor * flat_out = inp_out_ids && !out_early ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    cur = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.output) {
        cur = build_lora_mm(model.output, cur, model.output_s);
        if (model.d2t && cur->op == GGML_OP_MUL_MAT) {
            // the cut head's product, found by this name by GGML_CUDA_DRAFT_HEAD_SCREEN (ggml-cuda, head-screen.cuh)
            ggml_set_name(cur, "mtp_head_cut");
        }
    } else {
        cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, (int64_t) model.vocab.n_tokens(), cur->ne[1]);
        ggml_set_input(cur);
    }

    if (model.d2t) {
        // cut head: scatter its logits to the target vocabulary, -inf elsewhere
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab       = (int64_t) model.vocab.n_tokens();

        GGML_ASSERT(model.d2t->type == GGML_TYPE_I64);
        GGML_ASSERT(model.d2t->ne[0] == n_draft_vocab);

        ggml_tensor * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab, n_outputs);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = gdn_nt > 0 ? gdn_nt : ubatch.n_seq_tokens;

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
static bool qsa_decode_on() {
    static const bool on = !getenv("LLAMA_QSA_DECODE") || atoi(getenv("LLAMA_QSA_DECODE")) != 0;
    return on;
}

class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, false, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos, pool_end, cell_pos, tok_pos, tok_rank, layout_meta, store_only,
                              tok_pos_rank);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        if (store_only) {
            // the key writes only: nothing depends on n_kv, a graph serves every pass of a prompt
            res &= k_idxs->ne[0] == params.ubatch.n_tokens;
            res &= n_new         == mctx->get_n_kpool_new();
            res &= cache_safe    == mctx->get_kpool_cache_safe();
            return res;
        }

        res &= fixed == (params.cparams.flash_attn && mctx->kpool_fixed(params.ubatch));
        res &= all == (fixed && qsa_decode_on() && mctx->kpool_all_selected());
        if (fixed) {
            // every size is the cache's, the live counts are read on the device (layout_meta)
            res &= k_idxs->ne[0]    == params.ubatch.n_tokens;
            res &= tok_pos->ne[0]   == params.ubatch.n_tokens;
            res &= tok_pos_rank != nullptr && tok_pos_rank->ne[0] == params.ubatch.n_tokens;
            res &= tail_idxs->ne[1] == params.ubatch.n_tokens;
            res &= n_new            == mctx->get_n_kpool_new();
            res &= cache_safe       == mctx->get_kpool_cache_safe();
            return res;
        }

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pos_mode          == mctx->kpool_pos_mode(params.ubatch);
        res &= (layout_meta != nullptr) == (pos_mode && mctx->kpool_layout_on_device(params.ubatch));
        res &= pos_mode ? tok_pos->ne[0] == params.ubatch.n_tokens && cell_pos->ne[0] == idx->get_n_kv()
                        : pool_mask->ne[1] == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= cache_safe        == mctx->get_kpool_cache_safe();

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // its [kpool*n_new] view, one for every layer (each view of a graph
                                           // input is copied to the device on its own)
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    // masks from positions (one sequence, position order): pool_mask is then null, see kpool_pos_mode
    bool          pos_mode = false;
    ggml_tensor * pool_end = nullptr; // I32 [n_pool]   position of each block's last member, -1 for padding
    ggml_tensor * cell_pos = nullptr; // I32 [n_kv]     position of each cell of the sequence, -1 otherwise
    ggml_tensor * tok_pos  = nullptr; // I32 [n_tokens] position of each token
    ggml_tensor * tok_rank = nullptr; // I32 [n_tokens] what pool_end is compared with (rank or position)
    ggml_tensor * tok_pos_rank = nullptr; // I32 [n_tokens, 2] row 0 = tok_pos, row 1 = tok_rank (ggml_qsa_decode)
    // pool_cells, pool_idxs and pool_end built on the device from cell_pos (kpool_layout_on_device): then not inputs
    ggml_tensor * layout_meta = nullptr; // I32 [4]

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    bool all = false;   // a fixed graph whose live blocks are all selected (kpool_all_selected): it changes once, at the top-k
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    bool cache_safe = true;
    // sized for the whole cache, independent of the context length (llama_memory_hybrid_idx_context::kpool_fixed)
    bool fixed = false;
    // k_idxs and the blocks to re-pool only (build_inp_kpool)
    bool store_only = false;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(
        const llama_memory_hybrid_idx_context * mctx_hyb, bool store_only) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const bool     fixed  = !store_only && cparams.flash_attn && mctx_hyb->kpool_fixed(ubatch);
    const uint32_t n_pool = fixed ? mctx_hyb->get_n_kpool_fixed() : mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);
    inp->fixed      = fixed;
    inp->store_only = store_only;

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    if (store_only) {
        add_new_pool_inputs(inp.get(), mctx_hyb, kpool);
        return (llm_graph_input_kpool *) res->add_input(std::move(inp));
    }
    // the top blocks plus the tail, padded to the K/V tile of the flash attention (256 cells): a gathered
    // attention over a multiple of it may group the heads of a K/V head (2051 -> 2304 cells, the extra slots
    // empty: RDNA3 tile kernel 28.8 -> 16.9 us per QSA layer while decoding)
    const uint32_t n_sel_live = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;
    inp->n_sel      = GGML_PAD(n_sel_live, 256);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1 + (inp->n_sel - n_sel_live), n_tokens);
    ggml_set_input(inp->tail_idxs);

    // the masks from positions when possible: the dense KQ mask ([n_kv, n_tokens], 4 GiB at 256k with
    // 8192-token ubatches, filled on the host) and the pool mask are then neither built nor uploaded
    inp->pos_mode = mctx_hyb->kpool_pos_mode(ubatch);
    const bool layout_on_device = inp->pos_mode && mctx_hyb->kpool_layout_on_device(ubatch);
    if (inp->pos_mode) {
        // the cells' positions: read from their copy on the device when one sequence fills the cache (as the layout on
        // the device requires), uploaded otherwise
        ggml_tensor * cell_pos_dev = layout_on_device ? mctx_hyb->get_cell_pos_dev() : nullptr;
        if (cell_pos_dev) {
            inp->cell_pos = ggml_view_1d(ctx0, cell_pos_dev, fixed ? cell_pos_dev->ne[0] : mctx_idx->get_n_kv(), 0);
        } else {
            inp->cell_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, mctx_idx->get_n_kv());
            ggml_set_input(inp->cell_pos);
        }
        inp->tok_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        inp->tok_rank = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tok_pos);
        ggml_set_input(inp->tok_rank);
        if (fixed) {
            inp->tok_pos_rank = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, 2);
            ggml_set_input(inp->tok_pos_rank);
        }
    } else {
        inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
        ggml_set_input(inp->pool_mask);
    }
    // the pool tables: from the cells' positions on the device when the layout allows it (they are rebuilt and
    // uploaded every graph otherwise: ~1.5 MiB and ~0.5 ms of host time per graph at 250k)
    if (layout_on_device) {
        inp->layout_meta = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4);
        ggml_set_input(inp->layout_meta);
        inp->pool_idxs  = ggml_qsa_pool_layout(ctx0, inp->cell_pos, inp->layout_meta, (int32_t) kpool, n_pool, GGML_QSA_SELECT_POOL_MEMBERS);
        inp->pool_cells = ggml_qsa_pool_layout(ctx0, inp->cell_pos, inp->layout_meta, (int32_t) kpool, n_pool, GGML_QSA_SELECT_POOL_REP);
        inp->pool_end   = ggml_qsa_pool_layout(ctx0, inp->cell_pos, inp->layout_meta, (int32_t) kpool, n_pool, GGML_QSA_SELECT_POOL_END);
        for (ggml_tensor * t : { inp->pool_idxs, inp->pool_cells, inp->pool_end }) {
            cb(t, "qsa_pool_layout", -1);   // on the GPU, see llama_context::graph_get_cb
        }
    } else {
        inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
        inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
        ggml_set_input(inp->pool_cells);
        ggml_set_input(inp->pool_idxs);
        if (inp->pos_mode) {
            inp->pool_end = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
            ggml_set_input(inp->pool_end);
        }
    }

    // set_input fills them all, so keep them allocated even when no op reads them
    for (ggml_tensor * t : { inp->pool_cells, inp->pool_idxs, inp->pool_mask, inp->tail_idxs, inp->pool_end, inp->cell_pos, inp->tok_pos, inp->tok_rank, inp->tok_pos_rank, inp->layout_meta }) {
        if (t) {
            ggml_build_forward_expand(gf, t);
        }
    }

    inp->n_kv       = fixed ? (uint32_t) inp->cell_pos->ne[0] : mctx_idx->get_n_kv();
    inp->all        = fixed && qsa_decode_on() && mctx_hyb->kpool_all_selected();
    add_new_pool_inputs(inp.get(), mctx_hyb, kpool);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// the queries per tile of the QSA tile mask. Up to 32768 cells: 16, the kernel computes each query against the union of
// its tile's selections, small there (1.84 selections at 9.7k cells). Beyond: 1, a list per query, its heads on the
// kernel's columns and nothing computed for a cell it did not choose (the union of 16: 4.3 selections from 57k cells
// on). RTX 4090, 9536 queries of 2048 cells: 5.3 / 13.5 ms (16 / 1) at 9.7k cells, 8.6 / 13.6 at 32k, 12.2 / 13.5 at
// 65k, where the int8 kernel (ggml-cuda, qattn-i8.cu) takes 10.9; at 262k 17.5 (q8_0 / q4_0 gathered) / 12.2 (int8).
// LLAMA_QSA_TILE_COLS=16 / 8 / 1 forces one, LLAMA_QSA_QUERY_MIN_KV moves the limit.
// the backend's own limit when it has one (RDNA3's FP16 kernel of a list per query: 16384 cells, RDNA2's list: 8192)
static int64_t qsa_query_min_kv() {
    static const int64_t min_kv = [] {
        const char * e = getenv("LLAMA_QSA_QUERY_MIN_KV");
        const int64_t be = ggml_moe_cache.qsa_query_min_kv ? ggml_moe_cache.qsa_query_min_kv() : 0;
        return e ? (int64_t) atoll(e) : be > 0 ? be : (int64_t) 32768;
    }();
    return min_kv;
}

static int32_t qsa_tile_cols_forced() {
    static const int32_t forced = [] { const char * e = getenv("LLAMA_QSA_TILE_COLS"); const int v = e ? atoi(e) : 0; return v == 16 || v == 8 || v == 1 ? v : 0; }();
    return forced;
}

static int32_t qsa_tile_cols(int64_t n_kv) {
    return qsa_tile_cols_forced() ? qsa_tile_cols_forced() : n_kv > qsa_query_min_kv() ? 1 : 16;
}

// the blocks this ubatch completes or regroups, re-pooled into the cache
void llama_model_qwen4exp::graph::add_new_pool_inputs(llm_graph_input_kpool * inp, const llama_memory_hybrid_idx_context * mctx_hyb,
                                                      uint32_t kpool) {
    inp->n_new      = mctx_hyb->get_n_kpool_new();
    inp->cache_safe = mctx_hyb->get_kpool_cache_safe();

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    if (inp->cache_safe) {
        inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
        ggml_set_input(inp->new_pool_rep);
    }
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
llama_model_qwen4exp::graph::qsa_sel llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        int *                                   sections,
        int                                     il,
        bool                                    store_only) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = store_only ? 0 : inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);
    // the query's projection next to the key's when the selection needs it (below): a backend can run the two products of
    // the same input in one launch
    ggml_tensor * q_proj = nullptr;
    const bool all = !store_only && inp_kpool->all && inp_kpool->cache_safe && inp_kpool->pos_mode;   // no scores, no top-k
    if (!store_only && !all && !(std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool) == n_pool && !inp_kpool->fixed)) {
        q_proj = build_lora_mm(model.layers[il].index_q_proj, cur);
        ggml_build_forward_expand(gf, k_raw);
        ggml_build_forward_expand(gf, q_proj);
    }

    // the zeros take their shape from the raw key: a node, placed at this layer. A tensor of their own was a leaf, which
    // ggml-alloc places at the start of the graph: one a QSA layer alive from there to its layer (12 x 0.5 KiB a token in a
    // prompt's compute buffer), for zeros a backend that fuses them with the concat and the store never writes
    GGML_ASSERT(k_raw->ne[0] == idx_dim && k_raw->ne[1] == n_tokens && k_raw->type == GGML_TYPE_F32 && ggml_is_contiguous(k_raw));
    // LLAMA_QSA_PZERO_LEAF=1: the leaf
    static const bool pzero_leaf = getenv("LLAMA_QSA_PZERO_LEAF") && atoi(getenv("LLAMA_QSA_PZERO_LEAF")) != 0;
    ggml_tensor * pzero  = ggml_fill(ctx0, pzero_leaf ? ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens) : k_raw, 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    // shaped for the rotation before the norm: norm, weight and rotation adjacent, a backend can fuse them
    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);
    pooled_new = ggml_rope_multi(ctx0, pooled_new, inp_kpool->new_pool_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    ggml_tensor * pooled = nullptr;
    if (inp_kpool->cache_safe) {
        // write before the pool gather
        ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
        if (store_only) {
            return {};
        }
        pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    } else if (store_only) {
        return {};   // shared cells re-pool every pool: nothing stored
    } else {
        // shared cells re-pool every pool, in layout order
        GGML_ASSERT(n_new < n_pool);
        ggml_tensor * pad = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_pool - n_new), 0.0f);
        pooled = ggml_concat(ctx0, pooled_new, pad, 1);
    }
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    // every block selected (short contexts): the selection keeps every visible cell, which is the plain
    // causal attention; the pooled keys above are still written for when the context grows
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    if (n_top_pool == n_pool && !inp_kpool->fixed) {
        qsa_sel res_all;
        if (inp_kpool->pos_mode) {
            // no dense KQ mask in this mode: the causal mask from the positions
            res_all.dense = ggml_qsa_select(ctx0, nullptr, nullptr, inp_kpool->cell_pos, inp_kpool->tok_pos, (int32_t) kpool,
                                            GGML_QSA_SELECT_CAUSAL);
        } else {
            res_all.all = true;
        }
        return res_all;
    }

    ggml_tensor * q = nullptr;
    if (!all) {
        q = q_proj ? q_proj : build_lora_mm(model.layers[il].index_q_proj, cur);
        q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
        q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
        q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        cb(q, "indexer_q", il);
    }

    const int64_t n_kv     = inp_kpool->n_kv;
    const int64_t n_sel    = inp_kpool->n_sel;
    const bool    pos_mode = inp_kpool->pos_mode;

    // the indexer with the top-k fused where the backend has it (ggml_moe_cache.indexer_topk: RDNA3): no [n_pool, n_t]
    // scores (256 MiB a slice of 1024 queries at 256k cells, the peak of the QSA layers' prompt batches), no slices;
    // the same selection. LLAMA_LI_TOPK=0: the scores and ggml_top_k
    static const bool li_topk_env = !getenv("LLAMA_LI_TOPK") || atoi(getenv("LLAMA_LI_TOPK")) != 0;
    const bool li_topk = li_topk_env && pos_mode && !inp_kpool->fixed && n_tokens >= 64 && n_top_pool < n_pool &&
        ggml_moe_cache.indexer_topk && ggml_moe_cache.indexer_topk();

    // the selection of the queries [t0, t0 + n_t): their top blocks then the incomplete tail (n_kv for
    // missing cells), and the score of each selected block
    struct slice_sel {
        ggml_tensor * sel_idx;   // I32 [n_sel, n_t]
        ggml_tensor * top_score; // F32 [n_top_pool, n_t]
    };
    const auto select = [=, this](int64_t t0, int64_t n_t) -> slice_sel {
        ggml_tensor * q_t = n_t == n_tokens ? q : ggml_view_3d(ctx0, q, idx_dim, n_idx_h, n_t, q->nb[1], q->nb[2], t0*q->nb[2]);

        // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
        // which is the lightning indexer with every head weight set to that scale
        ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_t), 1.0f/sqrtf((float) idx_dim));
        // positions: the indexer masks the blocks itself from the blocks' ends and the tokens' ranks (the causal mask
        // of QSA_SELECT, F16 [n_pool, n_t], is never built: 128 MiB and a launch less per slice at 256k)
        ggml_tensor * tok_rank_t = !pos_mode ? nullptr :
            n_t == n_tokens ? inp_kpool->tok_rank : ggml_view_1d(ctx0, inp_kpool->tok_rank, n_t, t0*sizeof(int32_t));
        ggml_tensor * score = nullptr; // [n_pool, n_t]
        ggml_tensor * top_k = nullptr; // [n_top_pool, n_t], unordered
        ggml_tensor * top_score_f = nullptr;
        if (li_topk) {
            // [n_top_pool, n_t, 2] I32: the pools, then their scores' F32 bits (a view of that plane typed F32)
            ggml_tensor * li = ggml_lightning_indexer_pos_topk(ctx0, q_t, pooled, weights, inp_kpool->pool_end, tok_rank_t, (int) n_top_pool);
            if (inp_kpool->cache_safe) {
                li->src[4] = inp_kpool->pool_cells;
            }
            res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, li, il});
            cb(li, "indexer_topk", il);
            top_k = ggml_view_2d(ctx0, li, n_top_pool, n_t, li->nb[1], 0);
            cb(top_k, "indexer_top_k", il);
            top_score_f = ggml_view_2d(ctx0, li, n_top_pool, n_t, li->nb[1], li->nb[2]);
            top_score_f->type = GGML_TYPE_F32;
        } else if (pos_mode) {
            score = ggml_lightning_indexer_pos(ctx0, q_t, pooled, weights, inp_kpool->pool_end, tok_rank_t);
        } else {
            ggml_tensor * pool_mask = n_t == n_tokens ? inp_kpool->pool_mask : inp_view(inp_kpool->pool_mask, t0, n_t, [&] {
                return ggml_view_2d(ctx0, inp_kpool->pool_mask, n_pool, n_t, inp_kpool->pool_mask->nb[1], t0*inp_kpool->pool_mask->nb[1]); });
            score = ggml_lightning_indexer(ctx0, q_t, pooled, weights, pool_mask);
        }
        if (!li_topk) {
            // a backend's indexer may read the pooled keys in their cache rows through pool_cells (ggml-cuda for small
            // batches, ggml_cuda_indexer_absorbs_gather): an extra source keeps the indices alive until it ran
            if (inp_kpool->cache_safe) {
                score->src[4] = inp_kpool->pool_cells;
            }
            res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
            cb(score, "indexer_score", il);

            top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_t], unordered
            cb(top_k, "indexer_top_k", il);
            // a fixed graph has a block for every pool the cache can hold: the live ones are the first layout_meta[1]
            // (complete pools), read on the device; the others score -inf (their pool_end is -1)
            if (inp_kpool->fixed) {
                ggml_set_live_count(score, inp_kpool->layout_meta, 1);
                ggml_set_live_count(top_k, inp_kpool->layout_meta, 1);
            }
        }

        ggml_tensor * tail = n_t == n_tokens ? inp_kpool->tail_idxs : inp_view(inp_kpool->tail_idxs, t0, n_t, [&] {
            return ggml_view_2d(ctx0, inp_kpool->tail_idxs, inp_kpool->tail_idxs->ne[0], n_t, inp_kpool->tail_idxs->nb[1], t0*inp_kpool->tail_idxs->nb[1]); });
        ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
                ggml_reshape_1d(ctx0, top_k, n_top_pool*n_t)); // [kpool, n_top_pool*n_t]
        sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_t);
        sel_idx = ggml_concat(ctx0, sel_idx, tail, 0);
        GGML_ASSERT(sel_idx->ne[0] == n_sel);

        if (li_topk) {
            return { sel_idx, top_score_f };
        }
        ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_t), top_k);
        top_score = ggml_reshape_2d(ctx0, top_score, n_top_pool, n_t);
        return { sel_idx, top_score };
    };

    // the visibility of a cell: from the positions, or the dense KQ mask
    const auto vis_of = [=, this](int64_t t0, int64_t n_t) -> std::pair<ggml_tensor *, ggml_tensor *> {
        if (pos_mode) {
            return { inp_kpool->cell_pos,
                     n_t == n_tokens ? inp_kpool->tok_pos : ggml_view_1d(ctx0, inp_kpool->tok_pos, n_t, t0*sizeof(int32_t)) };
        }
        ggml_tensor * kq_2d = inp_view(kq_mask, 0, n_tokens, [&] { return ggml_reshape_2d(ctx0, kq_mask, kq_mask->ne[0], n_tokens); });
        return { n_t == n_tokens ? kq_2d :
                 inp_view(kq_mask, t0, n_t, [&] { return ggml_view_2d(ctx0, kq_2d, n_kv, n_t, kq_2d->nb[1], t0*kq_2d->nb[1]); }),
                 nullptr };
    };

    // a fixed graph's selection and attention in one op (ggml_qsa_decode; LLAMA_QSA_DECODE=0: the nodes below), every
    // size the cache's and the live counts read on the device: the indexer, top-k, gathers, mask and flash attention
    // nodes of the selection below in one, each step working on the live pools and cells only
    if (qsa_decode_on() && cparams.flash_attn && inp_kpool->fixed && inp_kpool->cache_safe && pos_mode) {
        qsa_sel res_d;
        res_d.decode    = true;
        res_d.all_cells = true;
        res_d.idx_q     = q;
        res_d.idx_k     = kpool_cache.pooled_rows();
        res_d.members   = inp_kpool->pool_idxs;
        res_d.tail      = inp_kpool->tail_idxs;
        res_d.cell_pos  = inp_kpool->cell_pos;
        res_d.tok_pos   = inp_kpool->tok_pos_rank;
        res_d.meta      = inp_kpool->layout_meta;
        res_d.n_top     = (int32_t) n_top_pool;
        return res_d;
    }

    // few queries (generation, drafts): the attention gathers the selected cells; a dense scan reads the
    // n_kv cells once for all queries, a gather moves n_sel cells per query (margin of 4 for its
    // scattered reads). One op gives the rows, one the mask (visibility at live slots, -inf at dead ones).
    // a fixed graph always gathers: a dense scan would cover every cell of the cache
    if (cparams.flash_attn && kq_mask->ne[2]*kq_mask->ne[3] == 1 && (inp_kpool->fixed || 4*n_tokens*n_sel < n_kv)) {
        const slice_sel ss  = select(0, n_tokens);
        const auto      vis = vis_of(0, n_tokens);
        qsa_sel res_g;
        res_g.rows     = ggml_qsa_select(ctx0, ss.sel_idx, ss.top_score, vis.first, vis.second, (int32_t) kpool, GGML_QSA_SELECT_ROWS);
        res_g.mask_sel = ggml_qsa_select(ctx0, ss.sel_idx, ss.top_score, vis.first, vis.second, (int32_t) kpool, GGML_QSA_SELECT_MASK);
        res_g.all_cells = inp_kpool->fixed;
        cb(res_g.rows, "indexer_rows", il);
        cb(res_g.mask_sel, "indexer_sel", il);
        // the mask right after the rows, before the gathers that read them: ggml-alloc then cannot place it over the
        // rows, and ggml-cuda computes the selection's nodes in one kernel with the top-k (ggml_cuda_try_fuse_qsa_select_rows)
        ggml_build_forward_expand(gf, res_g.rows);
        ggml_build_forward_expand(gf, res_g.mask_sel);
        return res_g;
    }

    // the dense mask: the visibility at the cells of the live slots, -inf elsewhere (one op for the fill,
    // the dead-slot handling and the scatter). Its [n_kv, n_t] F16, and the [n_pool, n_t] F32 scores, grow
    // with the context times the ubatch (4 GiB at 256k with 8192 tokens): the queries go by slices
    // keeping that mask under 512 MiB (one sequence)
    GGML_ASSERT(kq_mask->ne[0] == n_kv && kq_mask->ne[1]*kq_mask->ne[2]*kq_mask->ne[3] == n_tokens);
    const auto dense = [=, this](int64_t t0, int64_t n_t) {
        const slice_sel ss  = select(t0, n_t);
        const auto      vis = vis_of(t0, n_t);
        ggml_tensor * sel = ggml_qsa_select(ctx0, ss.sel_idx, ss.top_score, vis.first, vis.second, (int32_t) kpool, GGML_QSA_SELECT_DENSE);
        // ggml-cuda computes the mask from the top-k, the scores, the pools' cells and the tail in one kernel
        // (qsa-select.cu, GET_ROWS + CONCAT + GET_ROWS + QSA_SELECT), which reads them while it writes the mask: as extra
        // sources they stay alive until the mask is computed, so that the allocator never gives the mask their memory and
        // the fusion is never refused (with a tighter placement it was, at every QSA layer: 2 x 9 ms of GET_ROWS each)
        {
            const auto base = [](ggml_tensor * t) {
                while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0]) {
                    t = t->src[0];
                }
                return t;
            };
            ggml_tensor * scores = base(ss.top_score);            // the scores' GET_ROWS
            ggml_tensor * cells  = base(ss.sel_idx->src[0]);       // the pools' cells' GET_ROWS
            if (scores && scores->op == GGML_OP_GET_ROWS && cells && cells->op == GGML_OP_GET_ROWS) {
                sel->src[4] = scores->src[1];                      // top-k
                sel->src[5] = base(scores->src[0]);                // scores
                sel->src[6] = base(cells->src[0]);                 // the pools' cells
                sel->src[7] = ss.sel_idx->src[1];                  // tail
            }
        }
        cb(sel, "indexer_sel", il);
        return sel;
    };
    // the draft's indexer by slices of half as many queries: its scores (F32 [n_kv/kpool, n_t], 256 MiB a slice of 1024
    // queries at 256k cells) are its compute buffer's peak, and its prompt batches (-ubd 1024) then take two launches
    // instead of one (-128 MiB); the target's batches already run several slices there (4 at -ub 4096), each one more
    // would cost a launch per 1024 queries
    const size_t  slice_bytes = (size_t) (mtp_graph ? 256 : cparams.li_slice_mib) << 20;
    // the fused top-k has no scores to slice: one selection for the batch (or for an attention slice)
    const int64_t n_slice     = li_topk ? n_tokens : std::max<int64_t>(1, (int64_t) (slice_bytes / (n_kv*ggml_type_size(GGML_TYPE_F16))));
    qsa_sel res_d;
    // the tile mask: the indexer's scores still by slices (its [n_pool, n_t] F32 grows like the dense mask), their
    // selections joined, then one mask by tiles of 16 queries for one flash attention (ggml-cuda's sparse kernel reads
    // it with its lists, no dense mask); LLAMA_QSA_TILES=0 keeps the dense slices
    // Only where a GPU kernel reads the tile mask (ggml_moe_cache.qsa_tiles: RDNA3 / RDNA4, NVIDIA from Ampere's
    // instances): on an RX 6800 XT (gfx1030) the attention of every prompt batch ran on the CPU (133 - 165 t/s
    // against ~790) and a short last batch aborted in the multi-task kernel (#46). LLAMA_QSA_TILES=1 forces them.
    static const bool qsa_tiles_be = [] {
        const char * e = getenv("LLAMA_QSA_TILES");
        return e ? atoi(e) != 0 : !ggml_moe_cache.qsa_tiles || ggml_moe_cache.qsa_tiles();
    }();
    // no kernel for the tiles (RDNA2): a list per query where the backend has that attention (ggml_moe_cache.qsa_list,
    // null: none), past the cells from which it beats the dense slices and for more than 64 queries (fewer run in the
    // multi-task kernel's graphs, #46). LLAMA_QSA_TILES=0 keeps the dense slices there too, as LLAMA_QSA_TILE_COLS=16 or 8
    // (tiles that no kernel reads there); LLAMA_QSA_TILES=1 forces the tiles: on the CPU there
    static const bool qsa_list_env = [] { const char * e = getenv("LLAMA_QSA_TILES"); return !e || atoi(e) != 0; }();
    const bool qsa_list = !qsa_tiles_be && qsa_list_env && (qsa_tile_cols_forced() == 0 || qsa_tile_cols_forced() == 1) &&
        n_tokens > 64 && n_kv > qsa_query_min_kv() && ggml_moe_cache.qsa_list &&
        ggml_moe_cache.qsa_list(mctx_hyb->get_attn()->type_k(), mctx_hyb->get_attn()->type_v(), (int) hparams.n_embd_head_k(),
            (int) n_head, (int) n_head_kv);
    const bool    qsa_tiles = qsa_tiles_be || qsa_list;
    // a q8_0 K and V on NVIDIA: the queries by pairs over their own lists (ggml-cuda, k_qsa_pairs), ahead of the tiles from 16384 cells (RTX
    // 3090, batches of 4000: 90 ms against 134 for the 20 layers at 40k cells)
    const bool qsa_pairs = qsa_tiles_be && ggml_moe_cache.qsa_list &&
        ggml_moe_cache.qsa_list(mctx_hyb->get_attn()->type_k(), mctx_hyb->get_attn()->type_v(), (int) hparams.n_embd_head_k(),
            (int) n_head, (int) n_head_kv);
    static const bool min_kv_env = getenv("LLAMA_QSA_QUERY_MIN_KV") != nullptr;
    int32_t qsa_cols = qsa_list || (qsa_pairs && qsa_tile_cols_forced() == 0 && !min_kv_env && n_kv > 16384) ? 1 : qsa_tile_cols(n_kv);
    // tiles of 16 queries (a mask of n_kv x n_tokens F16 while n_kv is under qsa_query_min_kv: the first batches of a prompt)
    // only within the room ubatch_fit left above its line, measured at a full context, where the attention takes lists:
    // else lists here too (a ubatch of 4096 at 12k - 16k cells took 545 MiB against the 424 of all the others, which the
    // cache at 8 GiB could not lend)
    if (qsa_cols == 16 && !qsa_tile_cols_forced() && cparams.qsa_tiles_room != SIZE_MAX) {
        const auto mask_bytes = [&](int64_t cols) {
            const int64_t n_tiles = (n_tokens + cols - 1)/cols;
            const int64_t n_list  = GGML_PAD(std::min<int64_t>(n_kv, cols*n_sel), 256);
            return (double) n_list*n_tiles*sizeof(int32_t) + (double) n_list*cols*n_tiles*sizeof(ggml_fp16_t);
        };
        if (mask_bytes(16) - mask_bytes(1) > (double) cparams.qsa_tiles_room) {
            qsa_cols = 1;
        }
    }
    // the tile mask also for a batch that fits one slice (the first batches of a prompt, n_kv up to ~28k cells at 9536
    // tokens), which otherwise runs the dense masked flash attention over every cell; LLAMA_QSA_TILES_ALL=0 keeps that
    static const bool qsa_tiles_all = [] { const char * e = getenv("LLAMA_QSA_TILES_ALL"); return !e || atoi(e) != 0; }();
    // LLAMA_QSA_ATT_SLICE=S (queries, a multiple of 16; 4096 by default, 0: off): the attention by slices of S queries, each
    // with the tile mask of its own queries (their selections by the indexer's slices inside it); build_layer_attn then
    // runs the query projection, the attention, its gate and the output projection slice by slice
    static const int64_t att_slice = [] { const char * e = getenv("LLAMA_QSA_ATT_SLICE"); return e ? (int64_t) atoll(e) & ~(int64_t) 15 : (int64_t) 4096; }();
    res_d.kv_pairs = qsa_pairs && qsa_cols == 1;
    // (a batch a little over a slice is not cut: -ub 4096 takes up to 4224 tokens, two halves cost more than they save)
    if (qsa_tiles && att_slice > 0 && att_slice + att_slice/4 < n_tokens && pos_mode && cparams.flash_attn) {
        res_d.tiles_slice = [=, this](int64_t t0, int64_t n) {
            ggml_tensor * sel_s   = nullptr;
            ggml_tensor * score_s = nullptr;
            for (int64_t u0 = t0; u0 < t0 + n; u0 += n_slice) {
                const slice_sel ss = select(u0, std::min(n_slice, t0 + n - u0));
                sel_s   = sel_s   ? ggml_concat(ctx0, sel_s,   ss.sel_idx,   1) : ss.sel_idx;
                score_s = score_s ? ggml_concat(ctx0, score_s, ss.top_score, 1) : ss.top_score;
                ggml_build_forward_expand(gf, sel_s);
                ggml_build_forward_expand(gf, score_s);
            }
            ggml_tensor * tok_pos = ggml_view_1d(ctx0, inp_kpool->tok_pos, n, t0*sizeof(int32_t));
            ggml_tensor * tiles = ggml_qsa_select_tiles(ctx0, sel_s, score_s, inp_kpool->cell_pos, tok_pos, (int32_t) kpool, qsa_cols);
            cb(tiles, "indexer_sel_tiles", il);
            return tiles;
        };
        // slices of equal size (multiples of 16, the tiles): 9536 queries by 4096 -> 3 x 3184 rather than 4096, 4096, 1344
        const int64_t n_sl = (n_tokens + att_slice - 1) / att_slice;
        res_d.n_att_slice = GGML_PAD((n_tokens + n_sl - 1) / n_sl, 16);
        return res_d;
    }
    if (qsa_tiles && (n_slice < n_tokens || qsa_tiles_all) && pos_mode && cparams.flash_attn && n_tokens > 8) {
        ggml_tensor * sel_all   = nullptr;
        ggml_tensor * score_all = nullptr;
        for (int64_t t0 = 0; t0 < n_tokens; t0 += n_slice) {
            const slice_sel ss = select(t0, std::min(n_slice, n_tokens - t0));
            sel_all   = sel_all   ? ggml_concat(ctx0, sel_all,   ss.sel_idx,   1) : ss.sel_idx;
            score_all = score_all ? ggml_concat(ctx0, score_all, ss.top_score, 1) : ss.top_score;
            // queued now, so that the next slice can reuse this one's scores
            ggml_build_forward_expand(gf, sel_all);
            ggml_build_forward_expand(gf, score_all);
        }
        res_d.tiles = ggml_qsa_select_tiles(ctx0, sel_all, score_all, inp_kpool->cell_pos, inp_kpool->tok_pos, (int32_t) kpool, qsa_cols);
        cb(res_d.tiles, "indexer_sel_tiles", il);
        return res_d;
    }
    if (n_slice < n_tokens && (pos_mode || kq_mask->ne[2]*kq_mask->ne[3] == 1)) {
        res_d.dense_slice = dense;
        res_d.n_slice     = n_slice;
        return res_d;
    }
    res_d.dense = ggml_reshape_4d(ctx0, dense(0, n_tokens), n_kv, kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);
    return res_d;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        const qsa_sel &           sel,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->mctx->layer_rot(inp->self_k_rot, il));
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->mctx->layer_rot(inp->self_k_rot, il));
    }

    if (inp->self_v_rot) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->mctx->layer_rot(inp->self_v_rot, il));
    }

    const auto * mctx_cur = inp->mctx;

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // each of v and k right before its store to the KV cache, so that a backend can fuse the store with the rope
    // (k) or the rotation (v) that produces the rows
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, q_cur);
        ggml_build_forward_expand(gf, v_cur);
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
        ggml_build_forward_expand(gf, k_cur);
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    ggml_tensor * q = q_cur;
    // a fixed graph gathers from every cell (its rows index cells past n_kv's step as the context grows)
    ggml_tensor * k = sel.all_cells ? mctx_cur->get_k_all(ctx0, il) : mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = sel.all_cells ? mctx_cur->get_v_all(ctx0, il) : mctx_cur->get_v(ctx0, il);

    if (sel.decode) {
        ggml_tensor * cur = ggml_qsa_decode(ctx0, q, sel.idx_q, sel.idx_k, sel.members, sel.tail, sel.cell_pos, sel.tok_pos,
                sel.meta, k, v, kq_scale, 1.0f/sqrtf((float) hparams.indexer_head_size), sel.n_top);
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[3]);
        cb(cur, "kqv_out", il);

        if (inp->self_v_rot) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->mctx->layer_rot(inp->self_v_rot, il));
        }
        return cur;
    }

    if (sel.rows) {
        // each query attends its gathered cells; all heads of a cell are adjacent, so a gathered row
        // is one whole cell
        const int64_t n_q = sel.rows->ne[1];
        ggml_tensor * idx   = ggml_reshape_1d(ctx0, sel.rows, n_sel*n_q);
        ggml_tensor * k_sel = ggml_get_rows(ctx0, ggml_view_2d(ctx0, k, k->ne[0]*k->ne[1], k->ne[2], k->nb[2], 0), idx);
        // get_rows gives f32 and flash attention reads f16: converted right after the gather, so a backend can gather
        // to f16 at once (ggml-cuda fuses the two: no f32 copy, written then read again)
        k_sel = ggml_cast(ctx0, k_sel, GGML_TYPE_F16);
        ggml_tensor * v_sel = ggml_get_rows(ctx0, ggml_view_2d(ctx0, v, v->ne[0]*v->ne[1], v->ne[2], v->nb[2], 0), idx);
        v_sel = ggml_cast(ctx0, v_sel, GGML_TYPE_F16);
        k_sel = ggml_reshape_4d(ctx0, k_sel, k->ne[0], k->ne[1], n_sel, n_q);
        v_sel = ggml_reshape_4d(ctx0, v_sel, v->ne[0], v->ne[1], n_sel, n_q);
        cb(k_sel, "qsa_k_sel", il);
        cb(v_sel, "qsa_v_sel", il);

        ggml_tensor * mask = ggml_reshape_4d(ctx0, sel.mask_sel, n_sel, 1, 1, n_q);

        // K/V carry one stream per query: build_attn_mha splits the queries to match
        ggml_tensor * cur = build_attn_mha(q, k_sel, v_sel, nullptr, mask, nullptr, nullptr, 0, kq_scale, il);
        cb(cur, "kqv_out", il);

        if (inp->self_v_rot) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->mctx->layer_rot(inp->self_v_rot, il));
        }
        return cur;
    }

    if (sel.tiles) {
        // one flash attention for all the queries, by the tile mask; a q8_0 K and a q4_0 or q8_0 V (the MTP draft's) stay
        // as they are: ggml-cuda gathers them quantized from 64k cells (no f16 copy), below converts them once in the
        // flash attention's node
        const bool kv_direct = k->type == GGML_TYPE_Q8_0 && (v->type == GGML_TYPE_Q4_0 || v->type == GGML_TYPE_Q8_0);
        if (ggml_is_quantized(k->type) && !kv_direct) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }
        if (ggml_is_quantized(v->type) && !kv_direct) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }
        ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, sel.tiles, nullptr, nullptr, n_sel, kq_scale, il);
        cb(cur, "kqv_out", il);

        if (inp->self_v_rot) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->mctx->layer_rot(inp->self_v_rot, il));
        }
        return cur;
    }

    if (sel.dense_slice) {
        // the queries by slices, each with its own dense mask (see build_qsa_sel). Flash attention
        // converts a quantized K/V to f16 into a buffer counted in its node, once per launch (512 MiB at
        // 256k): convert them once for the layer, every slice reads the copies. From 64k cells a q8_0 K and a
        // q4_0 V stay as they are: ggml-cuda's sparse gather reads them directly (no copy: 512 MiB at 256k)
        const bool kv_direct = k->type == GGML_TYPE_Q8_0 && (v->type == GGML_TYPE_Q4_0 || v->type == GGML_TYPE_Q8_0) &&
            k->ne[2] >= 65536;
        if (ggml_is_quantized(k->type) && !kv_direct) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }
        if (ggml_is_quantized(v->type) && !kv_direct) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }
        const int64_t n_tok = q->ne[2];
        ggml_tensor * cur = nullptr;
        for (int64_t t0 = 0; t0 < n_tok; t0 += sel.n_slice) {
            const int64_t n = std::min(sel.n_slice, n_tok - t0);
            ggml_tensor * q_s    = ggml_view_3d(ctx0, q, q->ne[0], q->ne[1], n, q->nb[1], q->nb[2], t0*q->nb[2]);
            ggml_tensor * mask_s = ggml_reshape_4d(ctx0, sel.dense_slice(t0, n), k->ne[2], n, 1, 1);
            ggml_tensor * out_s  = build_attn_mha(q_s, k, v, nullptr, mask_s, nullptr, nullptr, n_sel, kq_scale, il);
            // queued now, so that the next slice can reuse this one's memory
            ggml_build_forward_expand(gf, out_s);
            cur = cur ? ggml_concat(ctx0, cur, out_s, 1) : out_s;
        }
        cb(cur, "kqv_out", il);

        if (inp->self_v_rot) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->mctx->layer_rot(inp->self_v_rot, il));
        }
        return cur;
    }

    // the selection mask already carries the causal mask
    ggml_tensor * kq_mask = inp->get_kq_mask();
    ggml_tensor * mask    = ggml_reshape_4d(ctx0, sel.dense, kq_mask->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);
    cb(mask, "kq_mask_qsa", il);

    ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, mask, nullptr, nullptr, n_sel, kq_scale, il);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->mctx->layer_rot(inp->self_v_rot, il));
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il,
        bool                      kv_only) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    qsa_sel sel;
    if (qsa) {
        sel = build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, inp->get_kq_mask(), sections, il, kv_only);
    }

    if (kv_only) {
        // the cache writes of build_attn_qsa / build_attn, in the same order (the rotations and quantization into the
        // cache fuse with them), without the query, the attention and the output
        ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
        cb(Kcur, "Kcur", il);
        ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
        cb(Vcur, "Vcur", il);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
        cb(Kcur, "Kcur_normed", il);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = ggml_rope_multi(
                ctx0, Kcur, inp_pos, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow
                );
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        if (inp->self_k_rot) {
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->mctx->layer_rot(inp->self_k_rot, il));
        }
        if (inp->self_v_rot) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->mctx->layer_rot(inp->self_v_rot, il));
        }
        const auto * mctx_cur = inp->mctx;
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
        return nullptr;
    }

    if (qsa && sel.tiles_slice) {
        return build_layer_attn_qsa_sliced(inp, cur, inp_pos, sections, sel, inp_kpool->n_sel, il);
    }

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);
    // Q, K and V are queued next to each other: a backend can run the three products of the same
    // input in one launch
    ggml_build_forward_expand(gf, Qcur_full);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);
    ggml_build_forward_expand(gf, Kcur);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);
    ggml_build_forward_expand(gf, Vcur);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (qsa && !sel.all) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

// The QSA layer of a prompt batch by slices of queries (qsa_sel::tiles_slice, LLAMA_QSA_ATT_SLICE): K and V of the whole
// batch into the cache first, then for each slice of queries its part of the query projection, its norm and rope, its
// tile mask, the flash attention, the gate and the output projection; the slices' outputs joined at the end (by pairs).
// The same arithmetic as build_layer_attn + build_attn_qsa per query: only what is alive at once changes (the query
// projection [12288, n], the tile mask [n_list, 16, n/16] and the attention's output are those of one slice).
ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_qsa_sliced(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        const qsa_sel &           sel,
        int64_t                   n_sel,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const auto *  mctx_cur    = inp->mctx;

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);
    ggml_build_forward_expand(gf, Kcur);
    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);
    ggml_build_forward_expand(gf, Vcur);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);
    if (inp->self_k_rot) {
        Kcur = llama_mul_mat_hadamard(ctx0, Kcur, mctx_cur->layer_rot(inp->self_k_rot, il));
    }
    if (inp->self_v_rot) {
        Vcur = llama_mul_mat_hadamard(ctx0, Vcur, mctx_cur->layer_rot(inp->self_v_rot, il));
    }
    // as build_attn_qsa: v and k each right before its store, every store before the first attention reads the cache
    ggml_build_forward_expand(gf, Vcur);
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);
    const bool kv_direct = k->type == GGML_TYPE_Q8_0 && (v->type == GGML_TYPE_Q4_0 || (v->type == GGML_TYPE_Q8_0 && sel.kv_pairs));
    if (ggml_is_quantized(k->type) && !kv_direct) {
        k = ggml_cast(ctx0, k, GGML_TYPE_F16);
    }
    if (ggml_is_quantized(v->type) && !kv_direct) {
        v = ggml_cast(ctx0, v, GGML_TYPE_F16);
    }

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
    // the positions of a slice: each of the n_pos sections of inp_pos ([n_tokens] each) cut to the slice
    const int64_t n_pos = inp_pos->ne[0] / n_tokens;
    const auto pos_of = [&](int64_t t0, int64_t n) {
        ggml_tensor * p = ggml_view_2d(ctx0, inp_pos, n, n_pos, n_tokens*ggml_element_size(inp_pos), t0*ggml_element_size(inp_pos));
        return ggml_reshape_1d(ctx0, ggml_cont(ctx0, p), n*n_pos);
    };

    // the slices' outputs: the first one padded to the whole length, the others copied in place into it (each output
    // copied once, the pad's zeros written once; joined by pairs, the outputs were copied log2(slices) times)
    ggml_tensor * out = nullptr;
    for (int64_t t0 = 0; t0 < n_tokens; t0 += sel.n_att_slice) {
        const int64_t n   = std::min(sel.n_att_slice, n_tokens - t0);
        ggml_tensor * cur_s = ggml_view_2d(ctx0, cur, cur->ne[0], n, cur->nb[1], t0*cur->nb[1]);
        ggml_tensor * Qf = build_lora_mm(model.layers[il].wq, cur_s, model.layers[il].wq_s); // [n_embd_head * 2 * n_head, n]
        cb(Qf, "Qcur_full", il);
        // the norm, the rope and the rotation of Q next to each other in the graph (the positions before, the gate
        // after): a backend fuses them into one pass over Q
        ggml_tensor * pos_s = pos_of(t0, n);
        ggml_build_forward_expand(gf, pos_s);
        ggml_tensor * Q = ggml_view_3d(ctx0, Qf, n_embd_head, n_head, n,
            ggml_element_size(Qf) * n_embd_head * 2, ggml_element_size(Qf) * n_embd_head * 2 * n_head, 0);
        Q = build_norm(Q, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
        cb(Q, "Qcur_normed", il);
        Q = ggml_rope_multi(ctx0, Q, pos_s, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        cb(Q, "Qcur", il);
        if (inp->self_k_rot) {
            Q = llama_mul_mat_hadamard(ctx0, Q, mctx_cur->layer_rot(inp->self_k_rot, il));
        }
        ggml_build_forward_expand(gf, Q);
        ggml_tensor * gate = ggml_view_3d(ctx0, Qf, n_embd_head, n_head, n,
            ggml_element_size(Qf) * n_embd_head * 2, ggml_element_size(Qf) * n_embd_head * 2 * n_head,
            ggml_element_size(Qf) * n_embd_head);
        gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n);
        cb(gate, "gate_reshaped", il);
        ggml_tensor * tiles = sel.tiles_slice(t0, n);
        ggml_tensor * o = build_attn_mha(Q, k, v, nullptr, tiles, nullptr, nullptr, n_sel, kq_scale, il);
        cb(o, "kqv_out", il);
        if (inp->self_v_rot) {
            o = llama_mul_mat_hadamard(ctx0, o, mctx_cur->layer_rot(inp->self_v_rot, il));
        }
        cb(o, "attn_pregate", il);
        ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
        cb(gate_sigmoid, "gate_sigmoid", il);
        o = ggml_mul(ctx0, o, gate_sigmoid);
        cb(o, "attn_gated", il);
        o = build_lora_mm(model.layers[il].wo, o, model.layers[il].wo_s);
        cb(o, "attn_output", il);
        // queued now: the next slice reuses this one's memory
        ggml_build_forward_expand(gf, o);
        if (out == nullptr) {
            out = n < n_tokens ? ggml_pad(ctx0, o, 0, (int) (n_tokens - n), 0, 0) : o;
        } else {
            out = ggml_set_2d_inplace(ctx0, out, o, out->nb[1], t0*out->nb[1]);
        }
        ggml_build_forward_expand(gf, out);
    }
    return out;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    // A prompt's batch at the layer of the PLE: the block over two halves of the tokens, one after the other. The
    // residual leaves the PLE's mix as F32 there (the other layers hold it as FP16 on a GPU), 40 KiB a token alive next
    // to this block's own tensors: the peak of the compute buffer. Its products, its convolution, its delta rule and
    // its norms then take half their memory; the first half leaves its convolution's window in the cache and its
    // delta-rule state in a tensor for the second. The same operations on the same values.
    // LLAMA_GDN_SLICES=1: one pass; =N: N slices; LLAMA_GDN_SLICES_ALL=1: every such layer (to measure)
    static const int  n_slices_env = getenv("LLAMA_GDN_SLICES") ? atoi(getenv("LLAMA_GDN_SLICES")) : 2;
    static const bool every_layer  = getenv("LLAMA_GDN_SLICES_ALL") && atoi(getenv("LLAMA_GDN_SLICES_ALL")) != 0;
    const int64_t n_all    = ubatch.n_seq_tokens;
    const int64_t n_slices = std::min<int64_t>(std::max(n_slices_env, 1), 8);
    // (LLAMA_GDN_SLICES_MIN: the fewest tokens of a slice, to test on small batches)
    static const int64_t slice_min = getenv("LLAMA_GDN_SLICES_MIN") ? std::max(256, atoi(getenv("LLAMA_GDN_SLICES_MIN"))) : 4096;
    if (n_slices > 1 && (every_layer || hparams.is_ple(il)) && ubatch.n_seqs == 1 && n_all >= slice_min * n_slices &&
            cur->ne[1] == n_all && ggml_is_contiguous(cur)) {
        ggml_tensor * out   = nullptr;
        ggml_tensor * state = nullptr;
        int64_t t0 = 0;
        for (int64_t s = 0; s < n_slices; s++) {
            const int64_t nt = s + 1 < n_slices ? (n_all / n_slices) / 256 * 256 : n_all - t0;
            ggml_tensor * x = ggml_view_2d(ctx0, cur, cur->ne[0], nt, cur->nb[1], t0 * cur->nb[1]);
            gdn_nt       = nt;
            gdn_first    = s == 0;
            gdn_last     = s + 1 == n_slices;
            gdn_state_in = state;
            ggml_tensor * part = build_layer_attn_linear_part(inp, x, il);
            ggml_build_forward_expand(gf, part);   // the whole slice before the next one is queued
            state = gdn_state_out;
            out   = out ? ggml_concat(ctx0, out, part, 1) : part;
            t0 += nt;
        }
        gdn_nt        = 0;
        gdn_first     = gdn_last = true;
        gdn_state_in  = gdn_state_out = nullptr;
        cb(out, "linear_attn_out", il);
        return out;
    }
    return build_layer_attn_linear_part(inp, cur, il);
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear_part(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = gdn_nt > 0 ? gdn_nt : ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(gdn_nt > 0 || ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;
    // qkv and z are queued here, with the block's other input products (beta, alpha below): the four
    // products of the same input follow each other (one launch for a backend), and the gated norm at
    // the end of the block (rms_norm, mul, sigmoid(z), mul) follows itself, one kernel for a backend
    ggml_build_forward_expand(gf, qkv_mixed);
    // a prompt's batch: z is only read by the gated norm, after the delta rule. Queued there, it is not alive at the
    // block's memory peak (768 MiB at 32768 tokens; its input, 320 MiB, lives until then instead).
    // LLAMA_GDN_Z_LATE=0: queued here whatever the batch
    static const bool z_late_on = !getenv("LLAMA_GDN_Z_LATE") || atoi(getenv("LLAMA_GDN_Z_LATE")) != 0;
    const bool z_late = z_late_on && n_seq_tokens > 256;
    if (!z_late) {
        ggml_build_forward_expand(gf, z);
    }

    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);
    // the alpha and beta products are queued here, so that their activations (add, softplus, mul,
    // sigmoid) follow each other in the graph and a backend can compute them in one kernel
    ggml_build_forward_expand(gf, beta);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);
    ggml_build_forward_expand(gf, alpha);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il, !gdn_first);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);
    // queued right after the conv state's copies: window, copies and convolution follow each other in
    // the graph (one kernel for a backend), before the recurrent state's gather
    ggml_build_forward_expand(gf, conv_output_silu);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    // q and k are neighbours in the conv output with the same head size: one normalization of the
    // view that spans both, then q and k as views of it (one kernel instead of two)
    {
        ggml_tensor * qk_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, 2 * num_k_heads, n_seq_tokens, n_seqs,
                ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);
        ggml_tensor * qk_norm = build_gdn_l2_norm(ctx0, qk_conv, eps_norm);
        q_conv = ggml_view_4d(ctx0, qk_norm, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                qk_norm->nb[1], qk_norm->nb[2], qk_norm->nb[3], 0);
        k_conv = ggml_view_4d(ctx0, qk_norm, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                qk_norm->nb[1], qk_norm->nb[2], qk_norm->nb[3], num_k_heads * qk_norm->nb[1]);
        // queued right after the convolution, before the recurrent state's gather: a backend can compute the
        // norm inside the convolution's kernel
        ggml_build_forward_expand(gf, qk_norm);
    }

    // with the deferred commit (gdn_ctl), S has no rollback planes: its rows are the cells themselves
    ggml_tensor * state = !gdn_first ? gdn_state_in : inp->gdn_ctl ?
        build_rs(ssm_states_all, inp->s_copy_s_main, inp->s_copy_s_extra, hparams.n_embd_s(), n_seqs,
                 inp->mctx->get_n_rs(), inp->mctx->get_head(), inp->mctx->get_size(), inp->mctx->get_rs_z()) :
        build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    // repeat to match shapes when head keys != value keys; unneeded with the fused GDN
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (gdn_last) {
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else {
        // a slice before the last: its state goes to the next slice, a copy (the delta net's output dies at the norm)
        auto attn_out = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state, il);
        output        = attn_out.first;
        gdn_state_out = ggml_cont(ctx0, attn_out.second);
        ggml_build_forward_expand(gf, gdn_state_out);
    }

    if (z_late) {   // after the delta rule and before the gated norm's nodes, which then still follow each other
        ggml_build_forward_expand(gf, output);
        ggml_build_forward_expand(gf, z);
    }
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

    // shared experts, as in the Qwen3Next reference; built first but queued by build_moe_ffn right
    // after the routed experts' down projection (moe_interleave): when the GPU hosts the MoE block
    // (resident experts on the GPU, the others on the CPU), it computes the shared expert while the
    // CPU works. Order only, same arithmetic.
    ggml_tensor * ffn_shexp = nullptr;
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);
    }

    moe_interleave = ffn_shexp;
    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps,
            model.layers[il].ffn_up_exps_s,
            model.layers[il].ffn_gate_exps_s,
            model.layers[il].ffn_down_exps_s);
    moe_interleave = nullptr;
    cb(moe_out, "ffn_moe_out", il);

    if (ffn_shexp) {
        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        if (host_out) {
            return params.ubatch.token && !params.ubatch.embd && host_out->ne[1] == (int64_t) params.ubatch.n_tokens;
        }
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    // the rows read by the host after the launch: written by the task into host_buf, waited for by the GPU (host_out)
    static void host_task(void * user);

    ggml_tensor * rows = nullptr;       // I32 [ple_n_heads * n_tokens]
    ggml_tensor * host_out = nullptr;   // F32 [ple_head_dim * ple_n_heads, n_tokens], in place of rows
    float * host_buf = nullptr;
    std::vector<int32_t> host_idx;

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    std::vector<int64_t> ctx(n_gram);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    if (host_out) {
        host_idx = idx;
        qwen4exp_host_rows().task(host_task, this);
        return;
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        // Linux, a prompt batch: the gather's threads advise their own rows before they copy them (ggml-cpu's
        // ggml_get_rows_advise; GGML_CPU_GET_ROWS_ADVISE=0: the hint for every row here, before the launch)
#if defined(__linux__)
        static const bool by_threads = !getenv("GGML_CPU_GET_ROWS_ADVISE") || atoi(getenv("GGML_CPU_GET_ROWS_ADVISE")) != 0;
#else
        static const bool by_threads = false;
#endif
        const bool prefetch = model.can_prefetch.count(ple) && !(by_threads && idx.size() >= 65536);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

void llm_graph_input_qwen4exp_ple::host_task(void * user) {
    auto * self = (llm_graph_input_qwen4exp_ple *) user;
    const ggml_tensor * ple = self->model.per_layer_tok_embd;
    if (self->model.can_prefetch.count(ple)) {
        llama_prefetch_rows(ple, self->host_idx.data(), self->host_idx.size());
    }
    const auto * tt = ggml_get_type_traits(ple->type);
    const int64_t ne0 = ple->ne[0];
    for (size_t i = 0; i < self->host_idx.size(); ++i) {
        const char * row = (const char *) ple->data + (size_t) self->host_idx[i] * ple->nb[1];
        if (ple->type == GGML_TYPE_F32) {
            memcpy(self->host_buf + i * ne0, row, ne0 * sizeof(float));
        } else {
            tt->to_float(row, self->host_buf + i * ne0, ne0);
        }
    }
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il,
        bool                 from_slot0) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    ggml_tensor * rows = nullptr;
    if (from_slot0) {
        // a later slice of the batch: the history the previous slice left in the cache (slot 0, its last columns),
        // copied before this slice's own copies write there
        rows = ggml_cont(ctx0, ggml_view_2d(ctx0, conv_states_all, row_total, n_seqs, conv_states_all->nb[1],
                    kv_head * ggml_row_size(conv_states_all->type, row_total)));
    } else {
        auto it = rs_rows.find(conv_states_all);
        if (it == rs_rows.end()) {
            it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
        }
        rows = it->second;
    }

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // [TAG_RECURRENT_ROLLBACK_SPLITS] keep the last state_cols columns once per rollback slot,
    // slot s ending s tokens earlier so a rollback of s tokens reads a history that never saw them
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);
    const uint32_t mem_size = mctx_cur->get_size();

    // only the slots that a rollback of this ubatch can reach, see build_conv_state()
    const int64_t n_slots = std::min<int64_t>((int64_t) cparams.n_rs_seq + 1, conv_input->ne[0] - state_cols + 1);

    for (int64_t slot = 0; slot < n_slots; ++slot) {
        const int64_t s_idx = std::max<int64_t>(0, conv_input->ne[0] - state_cols - slot);

        ggml_tensor * tail = ggml_view_3d(ctx0, conv_input,
                state_cols, channels, n_seqs,
                conv_input->nb[1], conv_input->nb[2],
                ggml_row_size(conv_input->type, s_idx));

        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                (slot * mem_size + kv_head) * row_size);

        // the copy reads the strided tail itself (a ggml_cont first cost a kernel per slot and layer)
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));
    }

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb, bool host) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    if (host) {
        // the rows read by the host after the launch: a node the GPU backend computes by waiting for them (its source,
        // a leaf of the same shape, is not read)
        const int64_t dim = hparams.ple_head_dim * n_heads;
        ple_inp->host_buf = (float *) qwen4exp_host_rows().buffer((size_t) dim * n_tokens * sizeof(float));
        GGML_ASSERT(ple_inp->host_buf);
        ple_inp->host_out = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, dim, n_tokens);
        ggml_tensor * emb = ggml_scale(ctx0, ple_inp->host_out, 1.0f);
        ggml_set_name(emb, "ple_host_wait");
        res->add_input(std::move(ple_inp));
        return emb;
    }

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb;
    if (llama_embd_raw_rows(model.per_layer_tok_embd)) {
        // the rows sent quantized and dequantized on the GPU (Q5_1: 1 920 bytes per token instead of 10 240)
        emb = ggml_cast(ctx0, ggml_get_rows_raw(ctx0, model.per_layer_tok_embd, rows), GGML_TYPE_F32);
    } else {
        emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);
    if (n_tokens <= 8) {   // before the gate's nodes: ggml-cuda then computes all that follows in two kernels (ggml_cuda_ple_match)
        ggml_build_forward_expand(gf, value);
    }

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w, int64_t nt = -1) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, nt < 0 ? n_tokens : nt);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    // per-stream dot product of the normalized key and query, [1, hc, tokens]
    // (a prompt's batch on the GPU: the key's norm takes the key's memory, ggml-cuda's GGML_CUDA_NORM_ALIAS)
    auto score = [&](ggml_tensor * e, ggml_tensor * h, int64_t nt) {
        ggml_tensor * key   = grouped_norm(build_lora_mm(model.layers[il].ple_key, e), model.layers[il].ple_norm_key, nt);
        ggml_tensor * query = grouped_norm(h, model.layers[il].ple_norm_query, nt);
        return ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    };

    // A prompt's batch: the score over two halves of the tokens, one after the other. The key and the query's norm, of
    // the residual's size each (40 KiB a token), are alive next to the residual that left the layer before as F32: the
    // peak of the compute buffer. A token's score reads its own column alone: the same operations on the same values.
    // From 2 048 tokens on (slices of 1 024 at least): the plateau of a 4 096-token ubatch at 256k with 8 GiB of VRAM
    // (the residual, the key and the query's norm, 128 MiB each). LLAMA_PLE_GATE_SLICES=1: one pass; =N: N slices
    // (LLAMA_PLE_SLICES_MIN: the fewest tokens of a slice)
    ggml_tensor * s = nullptr;
    {
        static const int     n_slices_env = getenv("LLAMA_PLE_GATE_SLICES") ? atoi(getenv("LLAMA_PLE_GATE_SLICES")) : 2;
        static const int64_t slice_min    = getenv("LLAMA_PLE_SLICES_MIN") ? std::max(256, atoi(getenv("LLAMA_PLE_SLICES_MIN"))) : 1024;
        const int64_t n_slices = std::min<int64_t>(std::max(n_slices_env, 1), 8);
        if (n_slices > 1 && ubatch.n_seqs == 1 && n_tokens >= slice_min * n_slices && emb->ne[1] == n_tokens && emb->ne[2] == 1 &&
                emb->type == GGML_TYPE_F32 && ggml_is_contiguous(emb) && hidden->type == GGML_TYPE_F32 && ggml_is_contiguous(hidden) &&
                ggml_nelements(hidden) == hc_dim * n_tokens) {
            ggml_tensor * hid2 = ggml_reshape_2d(ctx0, hidden, hc_dim, n_tokens);
            int64_t t0 = 0;
            for (int64_t i = 0; i < n_slices; i++) {
                const int64_t nt = i + 1 < n_slices ? (n_tokens / n_slices) / 256 * 256 : n_tokens - t0;
                ggml_tensor * e = ggml_view_2d(ctx0, emb,  emb->ne[0], nt, emb->nb[1],  t0 * emb->nb[1]);
                ggml_tensor * h = ggml_view_2d(ctx0, hid2, hc_dim,     nt, hid2->nb[1], t0 * hid2->nb[1]);
                ggml_tensor * part = score(e, h, nt);
                ggml_build_forward_expand(gf, part);   // the whole slice before the next one is queued
                s = s ? ggml_concat(ctx0, s, part, 2) : part;
                t0 += nt;
            }
        } else {
            s = score(emb, hidden, n_tokens);
        }
    }
    // then a signed square root before the sigmoid
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // the gate is queued here, before the value is broadcast: the walk of the graph would otherwise place the broadcast
    // (40 KiB a token) first, alive for nothing while the key and the query are (the peak of a prompt's compute buffer
    // once its MoE block's is lower). LLAMA_PLE_GATE_FIRST=0: the walk's order
    static const bool gate_first = !getenv("LLAMA_PLE_GATE_FIRST") || atoi(getenv("LLAMA_PLE_GATE_FIRST")) != 0;
    if (gate_first) {
        ggml_build_forward_expand(gf, gate);
    }

    // a prompt's batch of one sequence: the rest of the mix in one node (ggml_ple_mix), which writes neither the gated
    // value, nor its norm, nor the convolution's window and output: four tensors of the residual's size (40 KiB a token
    // each) that made this layer the peak of a prompt's compute buffer. The same operations in the same order.
    // LLAMA_PLE_MIX=0: the separate nodes
    {
        static const bool mix_on = !getenv("LLAMA_PLE_MIX") || atoi(getenv("LLAMA_PLE_MIX")) != 0;
        const int64_t kern_m  = hparams.ple_conv_kernel;
        const int64_t dil_m   = hparams.ple_ngram_size;
        const int64_t hist_m  = (kern_m - 1) * dil_m;
        const int64_t n_slots = (int64_t) cparams.n_rs_seq + 1;
        const int64_t n_tail  = hist_m + n_slots - 1;   // the tokens whose norm the rollback slots keep
        ggml_tensor * norm_w  = model.layers[il].ple_norm_conv;
        if (mix_on && ubatch.n_seqs == 1 && n_tokens > 256 && n_tokens >= n_tail && n_embd % 128 == 0 && n_embd > 1024 &&
                n_embd <= 4096 && hc <= 8 && kern_m <= 8 && hist_m <= 96 && norm_w->type == GGML_TYPE_F32 &&
                norm_w->ne[0] == n_embd && norm_w->ne[1] == hc && ggml_is_contiguous(value) && ggml_is_contiguous(gate)) {
            ggml_tensor * conv_states_all = inp->mctx->get_p_l(il);
            const auto *  mctx_cur        = inp->mctx;
            const int64_t row_total       = conv_states_all->ne[0];
            GGML_ASSERT(hist_m * hc_dim == row_total);
            auto it = rs_rows.find(conv_states_all);
            if (it == rs_rows.end()) {
                it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, 1)).first;
            }
            ggml_tensor * state = ggml_reshape_2d(ctx0, it->second, hist_m, hc_dim);
            cb(state, "conv_state_at", il);

            ggml_tensor * wconv = model.layers[il].ple_conv1d;   // [kern, hc_dim]
            if (wconv->type != GGML_TYPE_F32) {
                wconv = ggml_cast(ctx0, wconv, GGML_TYPE_F32);
            }
            ggml_tensor * mixed = ggml_ple_mix(ctx0, hidden, value, gate, norm_w, state, wconv, (int) dil_m, hparams.f_norm_rms_eps);
            cb(mixed, "ple_mix", il);
            ggml_build_forward_expand(gf, mixed);   // it reads the state before the slots below are written
            // LLAMA_PLE_OUT_F16=1 (quality test): the mixed streams rounded to FP16, as a mix written at half precision
            // in the first half of its input's memory would leave them
            if (getenv("LLAMA_PLE_OUT_F16") && atoi(getenv("LLAMA_PLE_OUT_F16")) != 0) {
                mixed = ggml_cast(ctx0, ggml_cast(ctx0, mixed, GGML_TYPE_F16), GGML_TYPE_F32);
                ggml_build_forward_expand(gf, mixed);
            }

            // the convolution's state after the batch: the norm of the last tokens, by the separate nodes over them alone
            ggml_tensor * vt = ggml_view_2d(ctx0, value, n_embd, n_tail, value->nb[1], (n_tokens - n_tail) * value->nb[1]);
            ggml_tensor * gt = ggml_view_3d(ctx0, gate, 1, hc, n_tail, gate->nb[1], gate->nb[2], (n_tokens - n_tail) * gate->nb[2]);
            ggml_tensor * v3t = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, vt, n_embd, 1, n_tail), n_embd, hc, n_tail, 1);
            ggml_tensor * nt  = ggml_mul(ctx0, ggml_rms_norm(ctx0, ggml_mul(ctx0, v3t, gt), hparams.f_norm_rms_eps), norm_w);
            ggml_tensor * win = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, nt, hc_dim, n_tail)));   // [n_tail, hc_dim]

            const size_t   row_size = ggml_row_size(conv_states_all->type, row_total);
            const uint32_t mem_size = mctx_cur->get_size();
            const auto     kv_head  = mctx_cur->get_head();
            for (int64_t slot = 0; slot < n_slots; ++slot) {
                ggml_tensor * tail = ggml_view_3d(ctx0, win, hist_m, hc_dim, 1, win->nb[1], win->nb[1] * hc_dim,
                        ggml_row_size(win->type, n_tail - hist_m - slot));
                ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all, hist_m * hc_dim, 1, conv_states_all->nb[1],
                        (slot * mem_size + kv_head) * row_size);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));
            }
            return mixed;
        }
    }

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    // one node (ggml_ssm_conv_dil: the same products added in the same order, the same bits) instead of the shifted
    // copies below, each of the batch's size: the copies, their products and the running sum made this layer the peak
    // of a prompt's compute buffer (docs: 2 x 40 KiB a token less alive here). LLAMA_PLE_CONV_NODE=0: the copies
    static const bool conv_node = !getenv("LLAMA_PLE_CONV_NODE") || atoi(getenv("LLAMA_PLE_CONV_NODE")) != 0;
    ggml_tensor * conv_out = nullptr;
    if (conv_node && hc_dim % 128 == 0 && kern <= 8 && hist <= 96) {
        ggml_tensor * wconv = model.layers[il].ple_conv1d;   // [kern, hc_dim]
        if (wconv->type != GGML_TYPE_F32) {
            wconv = ggml_cast(ctx0, wconv, GGML_TYPE_F32);
        }
        conv_out = ggml_ssm_conv_dil(ctx0, padded, wconv, (int) dil);   // [hc_dim, n_seq_tokens, n_seqs]
    }
    for (int64_t k = 0; k < kern && !(conv_node && hc_dim % 128 == 0 && kern <= 8 && hist <= 96); ++k) {
        // tap k reads (kern-1-k)*dilation positions back
        const int64_t start = hist - (kern - 1 - k) * dil;

        ggml_tensor * shifted = ggml_cont(ctx0,
                ggml_transpose(ctx0,
                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                                padded->nb[1], padded->nb[2],
                                ggml_row_size(padded->type, start))));

        // column k of the [kern, hc_dim] kernel is one weight per channel
        ggml_tensor * wk = ggml_cont(ctx0,
                ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                        model.layers[il].ple_conv1d->nb[1],
                        k * model.layers[il].ple_conv1d->nb[0]));
        // this kernel keeps the file type, so cast it before it multiplies an f32 activation
        wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        }

        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    conv_out = ggml_silu(ctx0, conv_out);
    // already contiguous (the convolution's output, the SiLU over it): no copy of the batch's size (LLAMA_PLE_CONT=1: the
    // ggml_cont that was here)
    static const bool ple_cont = getenv("LLAMA_PLE_CONT") && atoi(getenv("LLAMA_PLE_CONT")) != 0;
    conv_out = ggml_reshape_3d(ctx0, ple_cont || !ggml_is_contiguous(conv_out) ? ggml_cont(ctx0, conv_out) : conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
