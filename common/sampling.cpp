#include "sampling.h"

#include <mutex>

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define COMMON_ARGMAX_SSE2 1
#endif

// the first index in [i0, i1) of the largest logit and that logit (-INFINITY, i1 when every value there is -inf or NaN):
// what a scan with `logits[i] > best` from best = -INFINITY keeps, in two passes: the maximum by SSE2 over 16 values a
// step (maxps keeps its second operand on a NaN, the running maximum, so NaN is skipped as the scan's `>` skips it), then
// the first position equal to it (+0 and -0 compare equal, as the scan's `>` leaves the first of them)
static float common_argmax_range(const float * x, int64_t i0, int64_t i1, int64_t & idx) {
    float m = -INFINITY;
    int64_t i = i0;
#ifdef COMMON_ARGMAX_SSE2
    __m128 m0 = _mm_set1_ps(-INFINITY), m1 = m0, m2 = m0, m3 = m0;
    for (; i + 16 <= i1; i += 16) {
        m0 = _mm_max_ps(_mm_loadu_ps(x + i +  0), m0);
        m1 = _mm_max_ps(_mm_loadu_ps(x + i +  4), m1);
        m2 = _mm_max_ps(_mm_loadu_ps(x + i +  8), m2);
        m3 = _mm_max_ps(_mm_loadu_ps(x + i + 12), m3);
    }
    m0 = _mm_max_ps(_mm_max_ps(m0, m1), _mm_max_ps(m2, m3));
    float lanes[4];
    _mm_storeu_ps(lanes, m0);
    for (int l = 0; l < 4; ++l) {
        m = lanes[l] > m ? lanes[l] : m;
    }
#endif
    for (; i < i1; ++i) {
        m = x[i] > m ? x[i] : m;
    }
    idx = i1;
    if (m == -INFINITY) {
        return m;
    }
    i = i0;
#ifdef COMMON_ARGMAX_SSE2
    const __m128 mv = _mm_set1_ps(m);
    for (; i + 16 <= i1; i += 16) {
        const int k =
             _mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(x + i +  0), mv))       |
            (_mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(x + i +  4), mv)) << 4) |
            (_mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(x + i +  8), mv)) << 8) |
            (_mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(x + i + 12), mv)) << 12);
        if (k != 0) {
            break;
        }
    }
#endif
    for (; i < i1; ++i) {
        if (x[i] == m) {
            idx = i;
            break;
        }
    }
    return m;
}

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    // allow_topk: the candidates may be the context's summary of the row (vocab top-k), when the chain's result depends
    // only on the logits listed there (topk_chain_k)
    void set_logits(struct llama_context * ctx, int idx, bool allow_topk = false) {
        const bool rbudget_forcing = rbudget && common_reasoning_budget_get_state(rbudget) == REASONING_BUDGET_FORCING;
        if (allow_topk && !rbudget_forcing && vtopk_gate != VTOPK_GATE_NONE && set_logits_topk(ctx, idx)) {
            return;
        }

        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;

    // greedy chain whose only change to the logits is a sparse bias (user biases, ignore_eos, suppressed tokens):
    // sampling is the argmax of the biased logits, scanned once (buun, 3a6c97465); biases sorted by token, summed
    bool greedy_argmax = false;
    std::vector<llama_logit_bias> greedy_bias;

    // tensor-parallel vocab top-k (LLAMA_TP_VOCAB_TOPK): exact summary fast-path when the chain begins (after optional
    // sparse logit_bias, monotone non-increasing penalties, and/or temperature > 0) with a truncating gate (top_k <= 128,
    // min_p, or top_p) whose exact surviving candidate set is provably contained in the 2*K summary.
    enum vtopk_gate_kind {
        VTOPK_GATE_NONE  = 0,
        VTOPK_GATE_TOP_K = 1,
        VTOPK_GATE_MIN_P = 2,
        VTOPK_GATE_TOP_P = 3,
    };
    int32_t         topk_chain_k    = 0;
    vtopk_gate_kind vtopk_gate      = VTOPK_GATE_NONE;
    float           vtopk_p         = 0.0f;
    float           vtopk_temp      = 1.0f;
    int32_t         vtopk_min_keep  = 1;
    bool            vtopk_penalties = false;
    int32_t         vtopk_n_vocab   = 0;
    std::vector<llama_logit_bias> chain_bias;   // the chain's biases, by token (one entry a token)

    static float bias_of(const std::vector<llama_logit_bias> & bias, llama_token id) {
        auto it = std::lower_bound(bias.begin(), bias.end(), id, [](const llama_logit_bias & b, llama_token t) {
            return b.token < t;
        });
        return it != bias.end() && it->token == id ? it->bias : 0.0f;
    }

    // the largest positive bias of a biased token not among the candidates (its logit is at most the summary's bound)
    static float bias_out_max(const std::vector<llama_logit_bias> & bias, const llama_token * ids, int32_t n) {
        float m = 0.0f;
        for (const auto & b : bias) {
            if (b.bias <= m) {
                continue;
            }
            bool in = false;
            for (int32_t k = 0; k < n && !in; ++k) {
                in = ids[k] == b.token;
            }
            if (!in) {
                m = b.bias;
            }
        }
        return m;
    }

    bool set_logits_topk(struct llama_context * ctx, int idx);
    void verify_topk(struct llama_context * ctx, int idx);

    // the chain the backend runs (backend sampling), when it differs from chain: greedy alone where greedy_argmax holds
    // without biases (the chain's top-k of 40 then ran on the GPU before its argmax: a radix top-k of the 248k logits,
    // ~36 us a row on RDNA3); shared by the requests with the same biases unless owned
    struct llama_sampler * chain_backend = nullptr;
    bool chain_backend_owned = false;
};

// LLAMA_TP_VOCAB_TOPK_VERIFY=1: every sampling that used the summary is done again from the full row and compared
static bool common_vtopk_verify() {
    static const bool on = getenv("LLAMA_TP_VOCAB_TOPK_VERIFY") && atoi(getenv("LLAMA_TP_VOCAB_TOPK_VERIFY")) != 0;
    return on;
}

static void common_vtopk_verify_report(bool same, const char * what, llama_token a, llama_token b) {
    static std::atomic<uint64_t> n_checks{0};
    static std::atomic<uint64_t> n_diff{0};
    const uint64_t c = ++n_checks;
    const uint64_t d = same ? n_diff.load() : ++n_diff;
    if (!same && d <= 32) {
        LOG_WRN("vocab top-k verify: %s MISMATCH (summary %d, full row %d), %llu of %llu\n", what, a, b,
                (unsigned long long) d, (unsigned long long) c);
    }
    if ((c & (c - 1)) == 0 || c % 4096 == 0) {
        LOG_INF("vocab top-k verify: %llu checks, %llu mismatches\n", (unsigned long long) c, (unsigned long long) d);
    }
}

static float common_vtopk_apply_penalty(float e, int count, const common_params_sampling & params) {
    if (count <= 0) {
        return e;
    }
    if (e <= 0.0f) {
        e *= params.penalty_repeat;
    } else {
        e /= params.penalty_repeat;
    }
    e -= float(count) * params.penalty_freq + params.penalty_present;
    return e;
}

bool common_sampler::set_logits_topk(struct llama_context * ctx, int idx) {
    const llama_token * ids  = nullptr;
    const float       * vals = nullptr;
    int32_t n      = 0;
    float   thresh = INFINITY;
    float   maxv   = -INFINITY;
    float   lse    = -INFINITY;
    if (!llama_get_logits_topk_ith(ctx, idx, &ids, &vals, &n, &thresh, nullptr, &maxv, &lse)) {
        return false;
    }
    if (n <= 0 || std::isnan(thresh) || thresh == INFINITY) {
        return false;
    }
    // Every unseen token has logit <= thresh, bias <= bias_out_max, and (under monotone non-increasing penalties)
    // post-penalty logit <= thresh + bias_out_max. When thresh == -INFINITY (e.g. sparse head-screen output),
    // the entire finite support is already in ids[0..n-1].
    const float bmax  = bias_out_max(chain_bias, ids, n);
    const float bound = (thresh == -INFINITY && bmax < INFINITY) ? -INFINITY : (thresh + bmax);
    if (std::isnan(bound) || bound == INFINITY) {
        return false;
    }

    // Gather sparse token counts from prev ring if penalties are active before the gate.
    std::vector<std::pair<llama_token, int>> pen_counts;
    if (vtopk_penalties && params.penalty_last_n > 0 && prev.size() > 0) {
        const size_t n_last = std::min<size_t>(prev.size(), (size_t) params.penalty_last_n);
        pen_counts.reserve(n_last);
        for (size_t j = 0; j < n_last; ++j) {
            const llama_token t = prev.rat(j);
            bool found = false;
            for (auto & kv : pen_counts) {
                if (kv.first == t) {
                    kv.second++;
                    found = true;
                    break;
                }
            }
            if (!found) {
                pen_counts.push_back({ t, 1 });
            }
        }
    }
    auto pen_count_of = [&](llama_token t) -> int {
        for (const auto & kv : pen_counts) {
            if (kv.first == t) {
                return kv.second;
            }
        }
        return 0;
    };

    std::vector<float> eff(n);
    int32_t above = 0;
    float eff_max = -INFINITY;
    for (int32_t k = 0; k < n; ++k) {
        float e = vals[k] + bias_of(chain_bias, ids[k]);
        if (vtopk_penalties) {
            e = common_vtopk_apply_penalty(e, pen_count_of(ids[k]), params);
        }
        eff[k] = e;
        if (e > bound) {
            ++above;
        }
        if (e > eff_max) {
            eff_max = e;
        }
    }

    const int32_t min_keep = std::max<int32_t>(1, vtopk_min_keep);
    bool pass = false;
    if (bound == -INFINITY) {
        // Every unseen token has logit -INFINITY: the entire finite support is already in ids[0..n-1].
        pass = above >= 1;
    } else if (vtopk_gate == VTOPK_GATE_TOP_K) {
        pass = above >= topk_chain_k;
    } else if (vtopk_gate == VTOPK_GATE_MIN_P) {
        const float cutoff = eff_max + vtopk_temp * logf(vtopk_p);
        pass = above >= min_keep && eff_max > bound && bound < cutoff - 1e-5f;
    } else if (vtopk_gate == VTOPK_GATE_TOP_P) {
        if (above >= min_keep && eff_max > bound && std::isfinite(eff_max)) {
            std::vector<float> s_eff = eff;
            std::sort(s_eff.begin(), s_eff.end(), std::greater<float>());
            const double T = (double) vtopk_temp;
            double z_seen = 0.0;
            for (int32_t k = 0; k < n; ++k) {
                if (std::isfinite(s_eff[k])) {
                    z_seen += std::exp(((double) s_eff[k] - (double) eff_max) / T);
                }
            }
            double z_unseen_hi = (double) std::max<int32_t>(0, vtopk_n_vocab - n) *
                                 std::exp(((double) bound - (double) eff_max) / T);
            if (T == 1.0 && chain_bias.empty() && std::isfinite(lse)) {
                // Exact full-vocab Z before monotone penalties: unseen tail mass cannot exceed (Z_orig_full - Z_orig_seen).
                const double z_orig_full = std::exp((double) lse - (double) eff_max);
                double z_orig_seen = 0.0;
                for (int32_t k = 0; k < n; ++k) {
                    z_orig_seen += std::exp((double) vals[k] - (double) eff_max);
                }
                const double z_lse_tail = std::max(0.0, z_orig_full - z_orig_seen) + 1e-5 * z_orig_full;
                z_unseen_hi = std::min(z_unseen_hi, z_lse_tail);
            }
            if (z_seen > 0.0 && std::isfinite(z_seen) && std::isfinite(z_unseen_hi)) {
                const double thr_lo = ((double) vtopk_p - 1e-5) * z_seen;
                const double thr_hi = ((double) vtopk_p + 1e-5) * (z_seen + z_unseen_hi);
                int32_t m_lo = n + 1;
                int32_t m_hi = n + 1;
                double cum = 0.0;
                for (int32_t k = 0; k < above; ++k) {
                    cum += std::exp(((double) s_eff[k] - (double) eff_max) / T);
                    if (k + 1 >= min_keep) {
                        if (m_lo > n && cum >= thr_lo) {
                            m_lo = k + 1;
                        }
                        if (m_hi > n && cum >= thr_hi) {
                            m_hi = k + 1;
                            break;
                        }
                    }
                }
                // Exactness: surviving top-p set [0..m-1] is provably identical to full-vocab top-p iff m_lo == m_hi <= above.
                pass = m_hi <= above && m_lo == m_hi;
            }
        }
    }

    if (!pass) {
        return false;
    }
    cur.resize(n);
    for (int32_t k = 0; k < n; ++k) {
        cur[k] = llama_token_data{ ids[k], vals[k], 0.0f };
    }
    cur_p = { cur.data(), cur.size(), -1, false };
    if (common_vtopk_verify()) {
        verify_topk(ctx, idx);
    }
    return true;
}

// Verify the gate's exact surviving candidates from the summary against the full 248K row
void common_sampler::verify_topk(struct llama_context * ctx, int idx) {
    std::vector<std::pair<llama_token, int>> pen_counts;
    if (vtopk_penalties && params.penalty_last_n > 0 && prev.size() > 0) {
        const size_t n_last = std::min<size_t>(prev.size(), (size_t) params.penalty_last_n);
        for (size_t j = 0; j < n_last; ++j) {
            const llama_token t = prev.rat(j);
            bool found = false;
            for (auto & kv : pen_counts) {
                if (kv.first == t) { kv.second++; found = true; break; }
            }
            if (!found) pen_counts.push_back({ t, 1 });
        }
    }
    auto pen_count_of = [&](llama_token t) -> int {
        for (const auto & kv : pen_counts) {
            if (kv.first == t) return kv.second;
        }
        return 0;
    };

    std::vector<std::pair<float, llama_token>> a;
    a.reserve(cur.size());
    for (const auto & c : cur) {
        float e = c.logit + bias_of(chain_bias, c.id);
        if (vtopk_penalties) e = common_vtopk_apply_penalty(e, pen_count_of(c.id), params);
        a.push_back({ e, c.id });
    }
    const float * lg = llama_get_logits_ith(ctx, idx);   // copies the full rows
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    std::vector<std::pair<float, llama_token>> b(n_vocab);
    for (int32_t t = 0; t < n_vocab; ++t) {
        b[t] = { lg[t], t };
    }
    for (const auto & x : chain_bias) {
        b[x.token].first += x.bias;
    }
    if (vtopk_penalties) {
        for (const auto & kv : pen_counts) {
            if (kv.first >= 0 && kv.first < n_vocab) {
                b[kv.first].first = common_vtopk_apply_penalty(b[kv.first].first, kv.second, params);
            }
        }
    }
    const auto desc = [](const std::pair<float, llama_token> & x, const std::pair<float, llama_token> & y) {
        return x.first > y.first || (x.first == y.first && x.second < y.second);
    };

    bool same = true;
    llama_token da = LLAMA_TOKEN_NULL, db = LLAMA_TOKEN_NULL;
    const char * what = "chain top-k";
    if (vtopk_gate == VTOPK_GATE_TOP_K) {
        const int32_t k = topk_chain_k;
        std::partial_sort(a.begin(), a.begin() + k, a.end(), desc);
        std::partial_sort(b.begin(), b.begin() + k, b.end(), desc);
        for (int32_t i = 0; i < k && same; ++i) {
            same = a[i].second == b[i].second && a[i].first == b[i].first;
            da = a[i].second; db = b[i].second;
        }
    } else if (vtopk_gate == VTOPK_GATE_MIN_P) {
        what = "chain min-p";
        std::sort(a.begin(), a.end(), desc);
        std::sort(b.begin(), b.end(), desc);
        const float cut_a = a[0].first + vtopk_temp * logf(vtopk_p);
        const float cut_b = b[0].first + vtopk_temp * logf(vtopk_p);
        const int32_t mk = std::max<int32_t>(1, vtopk_min_keep);
        size_t na = 1, nb = 1;
        while (na < a.size() && (a[na].first >= cut_a || (int32_t) na < mk)) ++na;
        while (nb < b.size() && (b[nb].first >= cut_b || (int32_t) nb < mk)) ++nb;
        same = (na == nb);
        for (size_t i = 0; i < std::min(na, nb) && same; ++i) {
            same = a[i].second == b[i].second && a[i].first == b[i].first;
            da = a[i].second; db = b[i].second;
        }
    } else if (vtopk_gate == VTOPK_GATE_TOP_P) {
        what = "chain top-p";
        std::sort(a.begin(), a.end(), desc);
        std::sort(b.begin(), b.end(), desc);
        auto cutoff_p = [&](const std::vector<std::pair<float, llama_token>> & v) -> size_t {
            const float mx = v[0].first;
            double z = 0.0;
            for (const auto & kv : v) if (std::isfinite(kv.first)) z += std::exp((double)(kv.first - mx) / (double) vtopk_temp);
            double cum = 0.0;
            const size_t mk = (size_t) std::max<int32_t>(1, vtopk_min_keep);
            for (size_t i = 0; i < v.size(); ++i) {
                cum += std::exp((double)(v[i].first - mx) / (double) vtopk_temp);
                if (cum / z >= (double) vtopk_p && i + 1 >= mk) return i + 1;
            }
            return v.size();
        };
        const size_t na = cutoff_p(a), nb = cutoff_p(b);
        same = (na == nb);
        for (size_t i = 0; i < std::min(na, nb) && same; ++i) {
            same = a[i].second == b[i].second && a[i].first == b[i].first;
            da = a[i].second; db = b[i].second;
        }
    }
    common_vtopk_verify_report(same, what, da, db);
}

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    GGML_ASSERT(false && "unknown trigger type");
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    std::vector<llama_logit_bias> merged = params.logit_bias;
    {
        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    // a reasoning budget keeps backend sampling: common_sampler_sample returns the token it forces itself

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
    };

    // vocab top-k (F3.1): enable exact summary fast-path when the chain hits a truncating gate
    // (top_k <= 128, min_p in (0, 1), or top_p in (0, 1)) preceded only by sparse logit_bias,
    // optional monotone non-increasing penalties, optional temperature > 0, and no-op samplers.
    if (params.mirostat == 0) {
        bool ok = true;
        common_sampler::vtopk_gate_kind gate = common_sampler::VTOPK_GATE_NONE;
        int32_t k = 0;
        float   gate_p = 0.0f;
        float   gate_temp = 1.0f;
        bool    has_penalties = false;
        for (const auto cnstr : params.samplers) {
            if (gate != common_sampler::VTOPK_GATE_NONE) {
                // after the truncating gate every sampler sees only its candidates; these two are not plain candidate filters
                if (cnstr == COMMON_SAMPLER_TYPE_ADAPTIVE_P || cnstr == COMMON_SAMPLER_TYPE_INFILL) {
                    ok = false;
                }
                continue;
            }
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_TOP_K:
                    if (params.top_k > 0 && params.top_k <= 128) {
                        gate = common_sampler::VTOPK_GATE_TOP_K;
                        k = params.top_k;
                    } else if (params.top_k <= 0) {
                        // top_k disabled (OpenAI API default): continue looking for min_p / top_p gate
                    } else {
                        ok = false;
                    }
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    if (params.penalty_last_n == 0 ||
                        (params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f)) {
                        // no-op
                    } else if (gate_temp == 1.0f && params.penalty_last_n > 0 &&
                               params.penalty_last_n <= (int32_t) result->prev.capacity &&
                               params.penalty_repeat >= 1.0f && params.penalty_freq >= 0.0f && params.penalty_present >= 0.0f) {
                        has_penalties = true;
                    } else {
                        ok = false;
                    }
                    break;
                case COMMON_SAMPLER_TYPE_DRY:
                    ok = ok && (params.dry_multiplier == 0.0f || params.dry_penalty_last_n == 0);
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    ok = ok && params.top_n_sigma < 0.0f;
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    ok = ok && params.typ_p >= 1.0f;
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    ok = ok && params.xtc_probability <= 0.0f;
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    if (params.top_p >= 1.0f) {
                        // no-op
                    } else if (params.top_p > 0.0f) {
                        gate = common_sampler::VTOPK_GATE_TOP_P;
                        gate_p = params.top_p;
                    } else {
                        ok = false;
                    }
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    if (params.min_p <= 0.0f) {
                        // no-op
                    } else if (params.min_p < 1.0f) {
                        gate = common_sampler::VTOPK_GATE_MIN_P;
                        gate_p = params.min_p;
                    } else {
                        ok = false;
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    if (params.temp > 0.0f && params.dynatemp_range == 0.0f) {
                        gate_temp *= params.temp;
                    } else {
                        ok = false;
                    }
                    break;
                default:
                    ok = false;
                    break;
            }
            if (!ok) {
                break;
            }
        }
        // the chain's bias sampler applies each entry; one entry a token keeps the check's sum the same
        std::vector<llama_logit_bias> cb;
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        for (const auto & b : merged) {
            if (b.token < 0 || b.token >= n_vocab) {
                continue;   // the bias sampler ignores it too
            }
            cb.push_back(b);
        }
        std::sort(cb.begin(), cb.end(), [](const llama_logit_bias & a, const llama_logit_bias & b) {
            return a.token < b.token;
        });
        for (size_t i = 1; i < cb.size(); ++i) {
            if (cb[i].token == cb[i - 1].token) {
                ok = false;
            }
        }
        if (ok && gate != common_sampler::VTOPK_GATE_NONE) {
            result->topk_chain_k    = k;
            result->vtopk_gate      = gate;
            result->vtopk_p         = gate_p;
            result->vtopk_temp      = gate_temp;
            result->vtopk_min_keep  = (int32_t) std::max<size_t>(1, params.min_keep);
            result->vtopk_penalties = has_penalties;
            result->vtopk_n_vocab   = n_vocab;
            result->chain_bias      = std::move(cb);
        }
    }

    // the other samplers of the chain leave the argmax in place at these settings; a temperature <= 0 keeps it alone
    if (grmr == nullptr && params.mirostat == 0 && params.n_probs == 0 &&
        params.temp <= 0.0f && params.dynatemp_range == 0.0f &&
        params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f &&
        params.dry_multiplier == 0.0f && params.xtc_probability == 0.0f && params.typ_p >= 1.0f &&
        params.top_n_sigma < 0.0f) {
        bool has_temperature = false;
        bool supported = true;
        for (const auto cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    has_temperature = true;
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                case COMMON_SAMPLER_TYPE_DRY:
                case COMMON_SAMPLER_TYPE_TOP_K:
                case COMMON_SAMPLER_TYPE_TOP_P:
                case COMMON_SAMPLER_TYPE_MIN_P:
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                case COMMON_SAMPLER_TYPE_XTC:
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    break;
                default:
                    supported = false;
                    break;
            }
        }
        result->greedy_argmax = supported && has_temperature;
        if (result->greedy_argmax) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            auto & bias = result->greedy_bias;
            for (const auto & b : merged) {
                if (b.token >= 0 && b.token < n_vocab) {
                    bias.push_back(b);
                }
            }
            std::sort(bias.begin(), bias.end(), [](const llama_logit_bias & a, const llama_logit_bias & b) {
                return a.token < b.token;
            });
            size_t n = 0;
            for (const auto & b : bias) {
                if (n > 0 && bias[n - 1].token == b.token) {
                    bias[n - 1].bias += b.bias;
                } else {
                    bias[n++] = b;
                }
            }
            bias.resize(n);
        }
        if (result->greedy_argmax) {
            // greedy on the backend (after the sparse biases, if any), one chain per set of biases shared by all
            // requests (greedy keeps no state; the bias sampler's inputs are its biases): a context given the sampler
            // it already has neither reserves its scheduler again nor rebuilds its graphs (a new chain each request
            // cost ~0.3 s before its first token: the worst-case reservation, then every small graph rebuilt). Past
            // 16 sets, a chain of the request's own.
            static std::mutex mtx;
            static std::vector<std::pair<std::vector<llama_logit_bias>, llama_sampler *>> shared;
            const auto & bias = result->greedy_bias;
            const auto same = [&](const std::vector<llama_logit_bias> & b) {
                if (b.size() != bias.size()) {
                    return false;
                }
                for (size_t i = 0; i < b.size(); i++) {
                    if (b[i].token != bias[i].token || b[i].bias != bias[i].bias) {
                        return false;
                    }
                }
                return true;
            };
            const auto make = [&]() {
                llama_sampler * c = llama_sampler_chain_init(llama_sampler_chain_default_params());
                if (!bias.empty()) {
                    llama_sampler_chain_add(c, llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), (int32_t) bias.size(), bias.data()));
                }
                llama_sampler_chain_add(c, llama_sampler_init_greedy());
                return c;
            };
            std::lock_guard<std::mutex> lock(mtx);
            for (const auto & e : shared) {
                if (same(e.first)) {
                    result->chain_backend = e.second;
                    break;
                }
            }
            if (!result->chain_backend && shared.size() < 16) {
                shared.push_back({ bias, make() });
                result->chain_backend = shared.back().second;
            }
            if (!result->chain_backend) {
                result->chain_backend       = make();
                result->chain_backend_owned = true;
            }
        }
    }

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);
    if (gsmpl->chain_backend_owned) {
        llama_sampler_free(gsmpl->chain_backend);
    }

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    return new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
        /* .t_total_us    = */ 0,
        /* .greedy_argmax = */ gsmpl->greedy_argmax,
        /* .greedy_bias   = */ gsmpl->greedy_bias,
        /* .topk_chain_k    = */ gsmpl->topk_chain_k,
        /* .vtopk_gate      = */ gsmpl->vtopk_gate,
        /* .vtopk_p         = */ gsmpl->vtopk_p,
        /* .vtopk_temp      = */ gsmpl->vtopk_temp,
        /* .vtopk_min_keep  = */ gsmpl->vtopk_min_keep,
        /* .vtopk_penalties = */ gsmpl->vtopk_penalties,
        /* .vtopk_n_vocab   = */ gsmpl->vtopk_n_vocab,
        /* .chain_bias      = */ gsmpl->chain_bias,
        /* .chain_backend = */ gsmpl->chain_backend_owned ? llama_sampler_clone(gsmpl->chain_backend) : gsmpl->chain_backend,
        /* .chain_backend_owned = */ gsmpl->chain_backend_owned,
    };
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->t_total_us = src->t_total_us;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

struct llama_sampler * common_sampler_get_backend(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain_backend ? gsmpl->chain_backend : gsmpl->chain;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    // the reasoning budget forcing its message and end tag: that token, whatever was sampled
    if (const llama_token forced = common_reasoning_budget_forced_token(gsmpl->rbudget); forced != LLAMA_TOKEN_NULL) {
        gsmpl->cur.resize(1);
        gsmpl->cur[0] = llama_token_data{forced, 0.0f, 1.0f};
        gsmpl->cur_p  = { gsmpl->cur.data(), 1, 0, true };
        return forced;
    }

    // greedy: one scan of the (sparsely biased) logits, in index order, instead of a candidate per vocabulary entry
    // run through the chain
    if (gsmpl->greedy_argmax && llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL &&
        llama_get_sampled_logits_ith(ctx, idx) == nullptr && llama_get_sampled_probs_ith(ctx, idx) == nullptr) {
        // vocab top-k (tensor-parallel vocab split): the argmax the devices found, or the best biased candidate when it
        // is above anything not listed; else the scan of the full row below
        llama_token id_tk   = LLAMA_TOKEN_NULL;
        float       best_tk = -INFINITY;
        {
            const llama_token * ids  = nullptr;
            const float       * vals = nullptr;
            int32_t     n      = 0;
            float       thresh = INFINITY;
            llama_token am     = LLAMA_TOKEN_NULL;
            float       mx     = -INFINITY;
            if (llama_get_logits_topk_ith(ctx, idx, &ids, &vals, &n, &thresh, &am, &mx, nullptr) && am != LLAMA_TOKEN_NULL) {
                const auto & bias = gsmpl->greedy_bias;
                if (bias.empty()) {
                    id_tk   = am;
                    best_tk = mx;
                } else {
                    llama_token id = LLAMA_TOKEN_NULL;
                    float best = -INFINITY;
                    for (int32_t k = 0; k < n; ++k) {
                        const float v = vals[k] + common_sampler::bias_of(bias, ids[k]);
                        // the first index of the largest, as the scan
                        if (v > best || (v == best && id != LLAMA_TOKEN_NULL && ids[k] < id)) {
                            best = v;
                            id   = ids[k];
                        }
                    }
                    if (id != LLAMA_TOKEN_NULL && best > thresh + common_sampler::bias_out_max(bias, ids, n)) {
                        id_tk   = id;
                        best_tk = best;
                    }
                }
            }
        }
        if (id_tk != LLAMA_TOKEN_NULL && !common_vtopk_verify()) {
            gsmpl->cur.resize(1);
            gsmpl->cur[0] = llama_token_data{id_tk, best_tk, 1.0f};
            gsmpl->cur_p  = { gsmpl->cur.data(), 1, 0, true };
            return id_tk;
        }

        const float * logits = llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(logits != nullptr);
        const llama_token n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));

        llama_token id   = LLAMA_TOKEN_NULL;
        float       best = -INFINITY;
        llama_token next = 0;
        // the same scan in two vector passes (common_argmax_range), the same token (LLAMA_ARGMAX_SIMD=0: the scalar loop,
        // ~0.12 ms a row of 248,320 logits): the host's sampling of an MTP step 0.21 -> 0.09 ms, with the GPU idle
        static const bool argmax_simd = !getenv("LLAMA_ARGMAX_SIMD") || atoi(getenv("LLAMA_ARGMAX_SIMD")) != 0;
        const auto scan = [&](llama_token end) {
            if (argmax_simd) {
                int64_t j = end;
                const float m = common_argmax_range(logits, next, end, j);
                if (m > best) {
                    best = logits[j];   // the scan's value (the sign of a zero maximum as it read it)
                    id   = (llama_token) j;
                }
                return;
            }
            for (llama_token i = next; i < end; ++i) {
                if (logits[i] > best) {
                    best = logits[i];
                    id   = i;
                }
            }
        };
        for (const auto & b : gsmpl->greedy_bias) {
            scan(b.token);
            if (logits[b.token] + b.bias > best) {
                best = logits[b.token] + b.bias;
                id   = b.token;
            }
            next = b.token + 1;
        }
        scan(n_vocab);

        if (id_tk != LLAMA_TOKEN_NULL) {
            common_vtopk_verify_report(id_tk == id && (best_tk == best || (std::isnan(best_tk) && std::isnan(best))),
                    "greedy argmax", id_tk, id);
        }

        if (id != LLAMA_TOKEN_NULL) {   // every candidate at -inf: left to the chain
            gsmpl->cur.resize(1);
            gsmpl->cur[0] = llama_token_data{id, best, 1.0f};
            gsmpl->cur_p  = { gsmpl->cur.data(), 1, 0, true };
            return id;
        }
    }

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // the summary of the row is enough unless a grammar masks the candidates before the chain (the resampling below,
    // after a token the grammar rejects, takes the full row)
    gsmpl->set_logits(ctx, idx, !(grammar_first && grammar_should_apply(gsmpl)));

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    gsmpl->set_logits(ctx, idx);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
