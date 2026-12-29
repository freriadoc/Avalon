#include <cstdlib>
#include "models.h"
#include "llama-kv-cache-iswa.h"

#include <mutex>

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;   // (the full-attention layers have no RoPE: a context shift leaves their keys as they are)

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

const std::vector<float> & llama_model_muse_glimmer::wz_q_scales() const {
    std::call_once(wz_q_once, [this]() {
        const int64_t n = hparams.n_embd_head_k();
        std::vector<float> w(n), wk(n);
        wz_q.assign(layers.size(), 0.0f);
        for (size_t il = 0; il < layers.size(); ++il) {
            const ggml_tensor * tq = layers[il].attn_q_norm, * tk = layers[il].attn_k_norm;
            if (!tq || !tk || !tq->data || !tk->data || tq->type != GGML_TYPE_F32 || tk->type != GGML_TYPE_F32 ||
                    ggml_nelements(tq) != n || ggml_nelements(tk) != n) {
                continue;
            }
            ggml_backend_tensor_get(tq, w.data(),  0, n*sizeof(float));
            ggml_backend_tensor_get(tk, wk.data(), 0, n*sizeof(float));
            bool one = true;
            for (int64_t i = 0; i < n; ++i) {
                one = one && w[i] == w[0] && wk[i] == 1.0f;
            }
            wz_q[il] = one ? w[0] : 0.0f;
        }
    });
    return wz_q;
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // Pre/post-attention norms (Muse Glimmer's `weight + 1` applied at conversion time).
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Q/K/V/O projections.
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // QK-norm. Weights are synthesized at conversion time to absorb `qk_scale_factor`.
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        // Attention output gate: sigmoid(gate) * attn_out before o_proj (same as afmoe).
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // Pre/post-FFN norms (FFN_PRE_NORM is aliased to LLM_TENSOR_FFN_NORM).
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Dense FFN (unlike afmoe, no MoE branches).
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
    }
}

llama_model_muse_glimmer::graph::graph(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    // The window layers' attention in one launch each (GGML_OP_WIN_ATTN, after QEngine's k_winzero): for a pass of a few
    // tokens of the one sequence, F16 KV rows, everything on a card that takes the op. The backend keeps the window's
    // keys in a form of its own beside the cache (llm_graph_input_wz).
    llm_graph_input_wz * inp_wz = nullptr;
    const auto * mctx_iswa = static_cast<const llama_kv_cache_iswa_context *>(mctx);
    ggml_backend_t wz_backend = ggml_backend_sched_get_n_backends(sched) == 2 ? ggml_backend_sched_get_backend(sched, 0) : nullptr;
    bool wz_try = wz_backend != nullptr && cparams.n_seq_max == 1 && cparams.flash_attn && cparams.causal_attn &&
        hparams.n_swa == 2048 && n_embd_head == 128 && n_head == 32 && n_head_kv == 2 &&
        mctx_iswa->get_swa()->type_k() == GGML_TYPE_F16 && mctx_iswa->get_swa()->type_v() == GGML_TYPE_F16 &&
        inp_attn->self_k_rot_swa == nullptr && inp_attn->self_v_rot_swa == nullptr && inp_attn->get_k_idxs_swa() != nullptr;
    if (wz_try && !mctx_iswa->get_swa()->wz_ok(ubatch)) {
        // rows that do not follow one another, or a hole in the window (llama_kv_cache::wz_ok): the plain path, in a graph of
        // its own that is left as soon as a ubatch is taken again
        auto inp = std::make_unique<llm_graph_input_wz>(mctx_iswa);
        inp->off = true;
        res->add_input(std::move(inp));
        wz_try = false;
    }
    // The full-attention layers likewise (ggml_glob_attn, after QEngine's k_attention), on cache rows in the model's trained
    // 4-bit format (GGML_TYPE_KV4, llama-context.cpp): the op stores the pass's K and V rows itself and reads on the card how
    // many cells are in use, so these graphs do not depend on it.
    llm_graph_input_ga * inp_ga = nullptr;
    // LLAMA_GLIMMER_GA=0: the 4-bit rows kept, read by flash attention after a conversion (the format's own error, in a control)
    static const bool ga_on = !getenv("LLAMA_GLIMMER_GA") || atoi(getenv("LLAMA_GLIMMER_GA")) != 0;
    bool ga_try = ga_on && wz_backend != nullptr && cparams.n_seq_max == 1 && cparams.flash_attn && cparams.causal_attn &&
        n_embd_head == 128 && n_head == 32 && n_head_kv == 2 &&
        mctx_iswa->get_base()->type_k() == GGML_TYPE_KV4 && mctx_iswa->get_base()->type_v() == GGML_TYPE_KV4 &&
        inp_attn->self_k_rot == nullptr && inp_attn->self_v_rot == nullptr;
    // (reserved as taken: the plain path's mask is 1 GiB of VRAM, and as much of RAM, for 256K of context at -ub 2048, and a pass this one
    // refuses, more than 128 holes in the cache or positions that do not follow, asks for it then. LLAMA_GLIMMER_GA_RESERVE=0: the plain path's)
    static const bool ga_reserve = !getenv("LLAMA_GLIMMER_GA_RESERVE") || atoi(getenv("LLAMA_GLIMMER_GA_RESERVE")) != 0;
    if (ga_try && !(cparams.reserving && ga_reserve) && !mctx_iswa->get_base()->ga_ok(ubatch)) {
        auto inp = std::make_unique<llm_graph_input_ga>(mctx_iswa);
        inp->off = true;
        res->add_input(std::move(inp));
        ga_try = false;
    }
    int il_swa = 0, il_glob = 0;

    for (int il = 0; il < n_layer; ++il) {
        // expose per-layer residual for speculative drafts (see LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;

        const float freq_base_l  = model.get_rope_freq_base (cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        ggml_tensor * inpSA = inpL;

        // RoPE runs on the SWA layers, NoPE on full ones.
        const bool use_rope = hparams.is_swa(il);

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention: attention output gate around SDPA (afmoe.cpp:147-191)
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation
            bool stored = false;

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // gate = wqkv_gate @ attn_inp (from pre-attn hidden state)
            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
            cb(gate, "attn_gate_proj", il);
            // Q/K/V and the gate products in a row in the graph, so that the CUDA backend runs the four products of
            // attn_inp as one launch (ggml_cuda_mul_mat_vec_q_multi, up to 8 tokens); left alone it is placed
            // after the attention, where sigmoid * attn_out first takes it. LLAMA_GLIMMER_GATE_LATE=1: as before
            static const bool gate_late = getenv("LLAMA_GLIMMER_GATE_LATE") && atoi(getenv("LLAMA_GLIMMER_GATE_LATE")) != 0;
            // the last layer of a prompt's batch without outputs: its K and V are stored, nothing else is worked out (LLAMA_GLIMMER_KV_ONLY=0: the whole layer)
            static const bool kv_only_on = !getenv("LLAMA_GLIMMER_KV_ONLY") || atoi(getenv("LLAMA_GLIMMER_KV_ONLY")) != 0;
            const bool kv_only = kv_only_on && il == n_layer - 1 && n_outputs == 0 && inp_out_ids && n_tokens > 32 && ga_try && !use_rope && inp_ga;
            if (kv_only) {
                ggml_tensor * op = ggml_glob_attn(ctx0, nullptr, Kcur, Vcur, nullptr, inp_ga->step,
                        mctx_iswa->get_base()->get_k_all(ctx0, il), mctx_iswa->get_base()->get_v_all(ctx0, il), il_glob, 0.0f);
                if (ggml_backend_supports_op(wz_backend, op)) {
                    cb(op, "kv_store", il);
                    ggml_build_forward_expand(gf, op);
                    stored = true;
                }
            }
            if (!gate_late && !stored) {
                ggml_build_forward_expand(gf, Qcur);
                ggml_build_forward_expand(gf, Kcur);
                ggml_build_forward_expand(gf, Vcur);
                ggml_build_forward_expand(gf, gate);
            }

            ggml_tensor * fused = nullptr;
            const auto loaded = [](const ggml_tensor * t) { return t && t->data != nullptr && (t->view_src ? t->view_src->buffer : t->buffer) != nullptr; };
            if (wz_try && use_rope && freq_scale_l == 1.0f && il_swa < 39 &&
                    loaded(model.layers[il].attn_q_norm) && loaded(model.layers[il].attn_k_norm) &&   // (not the graphs sized before the load)
                    ggml_backend_get_device(wz_backend) == model.dev_layer(il)) {
                const float q_scale = static_cast<const llama_model_muse_glimmer &>(model).wz_q_scales()[il];
                if (q_scale != 0.0f) {
                    if (!inp_wz) {
                        auto inp = std::make_unique<llm_graph_input_wz>(mctx_iswa);
                        inp->pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 2*n_tokens + 3);
                        // (both also flagged outputs: they are written on the card when the inputs are set, outside the stream, while
                        // the pass before may still run; ggml-alloc gave their memory to the temporaries of the layers after the last
                        // window layer, which those writes then changed: wrong tokens, found by a device synchronization that repaired them)
                        ggml_set_input(inp->pos);
                        ggml_set_output(inp->pos);
                        cb(inp->pos, "wz_pos", -1);   // (llama-context.cpp keeps both on the card: the backend acts when they are set)
                        inp->imp = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 2 + hparams.n_swa);
                        ggml_set_input(inp->imp);
                        ggml_set_output(inp->imp);
                        cb(inp->imp, "wz_imp", -1);
                        inp_wz = (llm_graph_input_wz *) res->add_input(std::move(inp));
                    }
                    fused = ggml_win_attn(ctx0, Qcur, Kcur, Vcur, gate, inp_wz->pos,
                            mctx_iswa->get_swa()->get_k_all(ctx0, il), mctx_iswa->get_swa()->get_v_all(ctx0, il),
                            inp_attn->get_k_idxs_swa(), il_swa, q_scale, freq_base_l);
                    fused->src[8] = inp_wz->imp;
                    if (!ggml_backend_supports_op(wz_backend, fused)) {
                        fused  = nullptr;
                        wz_try = false;
                    }
                    static bool said = false;
                    if (!said) {
                        said = true;
                        LLAMA_LOG_INFO("%s: window layers' attention in one launch: %s (%d tokens)\n", __func__, fused ? "on" : "not taken by the backend", (int) n_tokens);
                    }
                }
            }
            if (!stored && ga_try && !use_rope && il_glob < 13 &&
                    loaded(model.layers[il].attn_q_norm) && loaded(model.layers[il].attn_k_norm) &&
                    ggml_backend_get_device(wz_backend) == model.dev_layer(il)) {
                const float q_scale = static_cast<const llama_model_muse_glimmer &>(model).wz_q_scales()[il];
                if (q_scale != 0.0f) {
                    if (!inp_ga) {
                        auto inp = std::make_unique<llm_graph_input_ga>(mctx_iswa);
                        inp->step = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, GGML_GLOB_ATTN_STEP_WORDS(n_tokens));
                        ggml_set_input(inp->step);    // (flagged an output too, and kept on the card: as wz_pos above)
                        ggml_set_output(inp->step);
                        cb(inp->step, "ga_step", -1);
                        inp_ga = (llm_graph_input_ga *) res->add_input(std::move(inp));
                    }
                    fused = ggml_glob_attn(ctx0, Qcur, Kcur, Vcur, gate, inp_ga->step,
                            mctx_iswa->get_base()->get_k_all(ctx0, il), mctx_iswa->get_base()->get_v_all(ctx0, il), il_glob, q_scale);
                    if (!ggml_backend_supports_op(wz_backend, fused)) {
                        fused  = nullptr;
                        ga_try = false;
                    }
                    static bool said = false;
                    if (!said) {
                        said = true;
                        LLAMA_LOG_INFO("%s: full-attention layers in one launch on 4-bit cache rows: %s (%d tokens)\n", __func__, fused ? "on" : "not taken by the backend", (int) n_tokens);
                    }
                }
            }
            il_swa  += use_rope ? 1 : 0;
            il_glob += use_rope ? 0 : 1;

            if (stored) {
                cur = inpSA;   // no row of it is taken
            } else if (fused) {
                cur = fused;
                cb(cur, "attn_gated", il);
            } else {
            // QK-norm. attn_q_norm weight was synthesized at conversion to broadcast
            // qk_scale_factor across head_dim; attn_k_norm is identity (ones).
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            if (use_rope) {
                Qcur = ggml_rope_ext(
                        ctx0, Qcur, inp_pos, nullptr,
                        n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor, attn_factor, beta_fast, beta_slow);
                cb(Qcur, "Qcur_rope", il);

                Kcur = ggml_rope_ext(
                        ctx0, Kcur, inp_pos, nullptr,
                        n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor, attn_factor, beta_fast, beta_slow);
                cb(Kcur, "Kcur_rope", il);
            }

            // SDPA. wo is deferred; the gate goes between attn_out and o_proj.
            cur = build_attn(inp_attn,
                    NULL, NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);
            }

            if (!stored) {
                cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
                cb(cur, "attn_o_proj", il);
            }
        }

        const bool crop = il == n_layer - 1 && inp_out_ids;
        if (crop && n_outputs == 0) {   // before the norm: no row is left for it
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        if (crop && n_outputs != 0) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // SwiGLU dense FFN
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL, NULL,
                model.layers[il].ffn_gate, NULL, NULL,
                model.layers[il].ffn_down, NULL, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head, followed by output multiplier
    cur = build_lora_mm(model.output, cur, model.output_s);
    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);

    // Final logit tanh softcap (from gemma3.cpp).
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}
