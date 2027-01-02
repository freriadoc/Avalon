// Fragment-level tokenization cache identity and eviction tests.
//
// All corpora are synthetic (fixed seed). No model weights: vocab-only gguf files.
//   usage: test-tokenizer-cache <ggml-vocab-qwen35.gguf> [ggml-vocab-gpt-2.gguf] [ggml-vocab-llama-spm.gguf]
// The second and third vocab are optional; derived from the first path's directory when absent.
//
// Environment is read at vocab init, so each configuration loads its own vocab-only model.

#include "llama.h"
#include "../src/llama-vocab.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
// Cache observability: internal llama_vocab members declared in
// src/llama-vocab.h. These methods are unavailable in Windows DLL builds.
// ============================================================================
using tc_stats = llama_tokenize_cache_stats;

// counters of the cache of the vocab owned by `model` (all zero when it has no cache)
static tc_stats tc_get_stats(const llama_model * model) {
    return llama_model_get_vocab(model)->get_tokenize_cache_stats();
}

// install a hash function (text -> 64-bit) used instead of the real hash, to force collisions;
// true when installed (the vocab has a cache)
static bool tc_set_hash_override(const llama_model * model, uint64_t (*fn)(const std::string &)) {
    return llama_model_get_vocab(model)->set_tokenize_cache_hash(fn);
}

// number of fragments the cache handed to llm_tokenizer_bpe_session::tokenize since load;
// UINT64_MAX means "counter absent" (the vocab has no cache)
static constexpr uint64_t TC_COUNTER_ABSENT = UINT64_MAX;
static uint64_t tc_session_tokenize_calls(const llama_model * model) {
    const tc_stats s = tc_get_stats(model);
    return s.budget_bytes == 0 ? TC_COUNTER_ABSENT : s.session_calls;
}
// ============================================================================

// ---------------------------------------------------------------- harness
static int g_failures = 0;
static int g_checks   = 0;

#define CHECK(cond, ...)                                                           \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            ++g_failures;                                                          \
            fprintf(stderr, "  FAIL %s:%d: %s\n    ", __FILE__, __LINE__, #cond);  \
            fprintf(stderr, __VA_ARGS__);                                          \
            fprintf(stderr, "\n");                                                 \
        }                                                                          \
    } while (0)

static std::mutex                g_log_mutex;
static std::vector<std::string>  g_cache_log;         // only lines mentioning tokenize_cache
static std::vector<ggml_log_level> g_cache_log_level; // the raw level each of those lines was emitted at

// llama_log_set callbacks see the raw ggml level; common_log (llama-server) filters by common_log_get_verbosity
static void log_cb(ggml_log_level level, const char * text, void *) {
    if (text && strstr(text, "tokenize_cache")) {
        std::lock_guard<std::mutex> lk(g_log_mutex);
        g_cache_log.emplace_back(text);
        g_cache_log_level.push_back(level);
    }
}

static void clear_cache_log() {
    std::lock_guard<std::mutex> lk(g_log_mutex);
    g_cache_log.clear();
    g_cache_log_level.clear();
}

struct env_cfg {
    const char * mb       = nullptr;  // nullptr => unset
    const char * min_b    = nullptr;
    const char * stats    = nullptr;
};

static void set_or_unset(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
}

struct vocab_h {
    llama_model *       model = nullptr;
    const llama_vocab * vocab = nullptr;
    vocab_h() = default;
    vocab_h(const vocab_h &) = delete;
    vocab_h & operator=(const vocab_h &) = delete;
    ~vocab_h() { reset(); }
    void reset() {
        if (model) { llama_model_free(model); model = nullptr; vocab = nullptr; }
    }
    bool load(const std::string & path, const env_cfg & e) {
        reset();
        set_or_unset("LLAMA_TOKENIZE_CACHE_MB",        e.mb);
        set_or_unset("LLAMA_TOKENIZE_CACHE_MIN_BYTES", e.min_b);
        set_or_unset("LLAMA_TOKENIZE_CACHE_STATS",     e.stats);
        auto mp = llama_model_default_params();
        mp.vocab_only = true;
        model = llama_model_load_from_file(path.c_str(), mp);
        if (!model) { fprintf(stderr, "failed to load vocab %s\n", path.c_str()); return false; }
        vocab = llama_model_get_vocab(model);
        return true;
    }
};

static std::vector<llama_token> tok(const llama_vocab * v, const std::string & s, bool add, bool parse) {
    std::vector<llama_token> out(s.size() + 16);
    int32_t n = llama_tokenize(v, s.data(), (int32_t) s.size(), out.data(), (int32_t) out.size(), add, parse);
    if (n < 0) {
        out.resize((size_t) -n);
        n = llama_tokenize(v, s.data(), (int32_t) s.size(), out.data(), (int32_t) out.size(), add, parse);
    }
    out.resize(n < 0 ? 0 : (size_t) n);
    return out;
}

static const env_cfg CFG_DISABLED = { "0",      nullptr, nullptr };
static const env_cfg CFG_ENABLED  = { "32",     nullptr, nullptr };

static std::string g_qwen, g_gpt2, g_spm;

// ---------------------------------------------------------------- synthetic corpora
static void put_utf8(std::string & s, uint32_t cp) {
    if (cp < 0x80)         { s += (char) cp; }
    else if (cp < 0x800)   { s += (char) (0xC0 | (cp >> 6));  s += (char) (0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { s += (char) (0xE0 | (cp >> 12)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
    else                   { s += (char) (0xF0 | (cp >> 18)); s += (char) (0x80 | ((cp >> 12) & 0x3F)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
}

static std::string rand_unicode(std::mt19937_64 & r, size_t target_bytes) {
    std::string s;
    while (s.size() < target_bytes) {
        switch (r() % 6) {
            case 0: put_utf8(s, 0x20 + r() % 0x5F); break;                 // ascii
            case 1: put_utf8(s, 0xA0 + r() % 0x500); break;                // latin/greek/cyrillic
            case 2: put_utf8(s, 0x4E00 + r() % 0x5000); break;             // CJK
            case 3: put_utf8(s, 0x1F300 + r() % 0x300); break;             // astral (emoji)
            case 4: put_utf8(s, 0x10000 + r() % 0x1000); break;            // astral (SMP)
            default: s += " \n\t"[r() % 3]; break;
        }
    }
    return s;
}

static std::string rand_invalid_utf8(std::mt19937_64 & r, size_t n) {
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s += (char) (r() % 4 == 0 ? (0x80 + r() % 0x80) : (0x20 + r() % 0x5F));
    }
    return s;
}

static std::string rand_code(std::mt19937_64 & r, size_t lines) {
    static const char * kw[] = {"int", "static", "return", "if", "for", "while", "struct", "const", "auto", "void"};
    std::string s;
    for (size_t i = 0; i < lines; ++i) {
        s += std::string(4 * (r() % 4), ' ');
        s += kw[r() % 10];
        s += " v" + std::to_string(r() % 1000) + " = f" + std::to_string(r() % 50) + "(a[" + std::to_string(r() % 64) + "], \"s" + std::to_string(r() % 9) + "\");  // note " + std::to_string(r() % 100000) + "\n";
    }
    return s;
}

static std::string rand_tool_json(std::mt19937_64 & r, size_t n) {
    std::string s = "[";
    for (size_t i = 0; i < n; ++i) {
        if (i) s += ",";
        s += "{\"name\":\"fn_" + std::to_string(r() % 40) + "\",\"arguments\":{\"path\":\"/srv/proj" + std::to_string(r() % 30) +
             "/src/mod" + std::to_string(r() % 99) + ".py\",\"limit\":" + std::to_string(r() % 5000) + ",\"flag\":" + (r() % 2 ? "true" : "false") + "}}";
    }
    return s + "]";
}

struct corpus_item { std::string name; std::string text; };

static std::vector<corpus_item> build_corpus(uint64_t seed, size_t long_bytes) {
    std::mt19937_64 r(seed);
    std::vector<corpus_item> c;
    c.push_back({"empty", ""});
    c.push_back({"newline", "\n"});
    c.push_back({"spaces", " "});
    c.push_back({"ws200", std::string(200, ' ')});
    c.push_back({"ws_mixed", " \t\n \r\n\t  \n\n\n   \t" + std::string(90, '\n')});
    for (int i = 0; i < 6; ++i)  c.push_back({"unicode" + std::to_string(i), rand_unicode(r, 64 + r() % 500)});
    for (int i = 0; i < 3; ++i)  c.push_back({"invalid_utf8_" + std::to_string(i), rand_invalid_utf8(r, 64 + r() % 300)});
    for (int i = 0; i < 4; ++i)  c.push_back({"code" + std::to_string(i), rand_code(r, 3 + r() % 20)});
    for (int i = 0; i < 4; ++i)  c.push_back({"toolcall" + std::to_string(i), rand_tool_json(r, 1 + r() % 6)});
    {
        std::string f = rand_code(r, 4);
        c.push_back({"repeated_once", f});
        std::string rep;
        for (int i = 0; i < 20; ++i) rep += f;
        c.push_back({"repeated_x20", rep});
    }
    c.push_back({"special_in_text",
        "<|im_start|>system\n" + rand_code(r, 5) + "<|im_end|>\n<|im_start|>user\n" + rand_unicode(r, 200) +
        "<|im_end|>\n<|im_start|>assistant\n<think>\n" + rand_tool_json(r, 3) + "\n</think>\n"});
    c.push_back({"special_only", "<|im_start|><|im_end|>"});
    {
        std::string chat;
        for (int m = 0; m < 12; ++m) {
            chat += std::string("<|im_start|>") + (m % 2 ? "assistant" : "user") + "\n";
            chat += (m % 3 == 0) ? rand_code(r, 6) : (m % 3 == 1 ? rand_tool_json(r, 2) : rand_unicode(r, 150));
            chat += "<|im_end|>\n";
        }
        c.push_back({"chat_shaped_12_msgs", chat});
    }
    {
        std::string big;
        while (big.size() < long_bytes) big += rand_code(r, 20);
        c.push_back({"very_long_fragment", big});
    }
    return c;
}

static const bool kFlags[2] = {false, true};

// ---------------------------------------------------------------- tests

static void run_identity(const char * label, const env_cfg & cfg, size_t long_bytes, bool expect_hits) {
    vocab_h ref, cut;
    CHECK(ref.load(g_qwen, CFG_DISABLED) && cut.load(g_qwen, cfg), "%s: load", label);
    if (!ref.model || !cut.model) return;
    const auto corpus = build_corpus(0x5EC0020ull, long_bytes);
    size_t mism = 0;
    for (const auto & it : corpus) {
        for (bool add : kFlags) for (bool parse : kFlags) {
            const auto want = tok(ref.vocab, it.text, add, parse);
            const auto cold = tok(cut.vocab, it.text, add, parse);
            const auto warm = tok(cut.vocab, it.text, add, parse);
            const auto warm2 = tok(cut.vocab, it.text, add, parse);
            if (cold != want || warm != want || warm2 != want) {
                ++mism;
                CHECK(false, "%s: item=%s add=%d parse=%d cold/warm differs from uncached (want %zu ids, cold %zu, warm %zu)",
                      label, it.name.c_str(), add, parse, want.size(), cold.size(), warm.size());
            }
        }
    }
    CHECK(mism == 0, "%s: %zu mismatches", label, mism);
    const tc_stats s = tc_get_stats(cut.model);
    const tc_stats d = tc_get_stats(ref.model);
    CHECK(d.hits == 0 && d.misses == 0 && d.bypass == 0 && d.entries == 0, "%s: disabled vocab counters must stay zero", label);
    if (expect_hits) {
        CHECK(s.misses > 0, "%s: cache never saw a miss (misses=%llu): cache not engaged", label, (unsigned long long) s.misses);
        CHECK(s.hits   > 0, "%s: warm passes produced no hits (hits=%llu): cache not engaged", label, (unsigned long long) s.hits);
    }
}

static void test_identical_cold_warm_disabled() {
    // explicit 32 MiB budget: cache engaged, fragments hit on warm passes
    run_identity("identical_cold_warm_disabled/enabled", CFG_ENABLED, 300 * 1024, true);
    // tiny budget (0.05 MB): the long fragment is larger than the cache (bypass), evictions occur
    env_cfg tiny = { "0.05", nullptr, nullptr };
    run_identity("identical_cold_warm_disabled/tiny_budget", tiny, 300 * 1024, true);
    // MIN_BYTES=1: even "\n" and " " go through the cache path
    env_cfg min1 = { "32", "1", nullptr };
    run_identity("identical_cold_warm_disabled/min_bytes_1", min1, 20 * 1024, true);
}

static uint64_t const_hash(const std::string &) { return 42; }

static void test_forced_hash_collision() {
    vocab_h ref;
    CHECK(ref.load(g_qwen, CFG_DISABLED), "load ref");
    if (!ref.model) return;
    std::mt19937_64 r(2002);
    // same length so (hash64, size) key is fully equal; distinct bytes
    std::string a = rand_code(r, 6), b = rand_code(r, 6);
    const size_t n = std::min(a.size(), b.size());
    a.resize(n); b.resize(n);
    a[0] = 'A'; b[0] = 'B';
    CHECK(a != b && a.size() == b.size() && n >= 64, "collision fragments must be distinct, same length, >= MIN_BYTES (n=%zu)", n);
    const auto wa = tok(ref.vocab, a, false, false);
    const auto wb = tok(ref.vocab, b, false, false);
    CHECK(wa != wb, "fragments must tokenize differently for the test to be meaningful");

    for (int order = 0; order < 2; ++order) {
        vocab_h v;
        CHECK(v.load(g_qwen, CFG_ENABLED), "load cached");
        if (!v.model) return;
        const bool installed = tc_set_hash_override(v.model, &const_hash);
        CHECK(installed, "hash override seam not installed: cannot force a collision");
        const std::string & x = order == 0 ? a : b;
        const std::string & y = order == 0 ? b : a;
        const auto & wx = order == 0 ? wa : wb;
        const auto & wy = order == 0 ? wb : wa;
        CHECK(tok(v.vocab, x, false, false) == wx, "order %d cold x", order);
        CHECK(tok(v.vocab, y, false, false) == wy, "order %d cold y (collides with x)", order);
        const tc_stats cold = tc_get_stats(v.model);
        CHECK(cold.misses == 2 && cold.hits == 0, "order %d: colliding distinct fragments must both miss (misses=%llu hits=%llu)",
              order, (unsigned long long) cold.misses, (unsigned long long) cold.hits);
        CHECK(tok(v.vocab, y, false, false) == wy, "order %d warm y", order);
        CHECK(tok(v.vocab, x, false, false) == wx, "order %d warm x", order);
        const tc_stats warm = tc_get_stats(v.model);
        CHECK(warm.hits + warm.misses == 4, "order %d: every fragment lookup must be counted (hits+misses=%llu)",
              order, (unsigned long long) (warm.hits + warm.misses));
    }
}

static void test_special_tokens_and_bos() {
    vocab_h ref, v;
    CHECK(ref.load(g_qwen, CFG_DISABLED) && v.load(g_qwen, CFG_ENABLED), "load");
    if (!ref.model || !v.model) return;
    std::mt19937_64 r(2003);
    const std::string body1 = rand_code(r, 6), body2 = rand_tool_json(r, 3);
    const std::string texts[] = {
        "<|im_start|>user\n" + body1 + "<|im_end|>\n<|im_start|>assistant\n<think>\n" + body2 + "\n</think>\n",
        "<|im_start|>" + body1 + "  <|im_end|>  \n\n<think>" + body2,   // neighbouring whitespace next to specials
        "<think>" + body1 + "<think>" + body2 + "<think>",
    };
    for (const auto & t : texts) for (bool add : kFlags) for (bool parse : kFlags) {
        const auto want = tok(ref.vocab, t, add, parse);
        CHECK(tok(v.vocab, t, add, parse) == want, "cold add=%d parse=%d", add, parse);
        CHECK(tok(v.vocab, t, add, parse) == want, "warm add=%d parse=%d", add, parse);
    }
    const tc_stats s = tc_get_stats(v.model);
    CHECK(s.hits > 0, "raw-text fragments around specials must be cached (hits=%llu)", (unsigned long long) s.hits);

    // token fragments are never looked up: a text of specials only touches no counter
    const tc_stats b = tc_get_stats(v.model);
    tok(v.vocab, "<|im_start|><|im_end|><|im_start|>", true, true);
    const tc_stats a = tc_get_stats(v.model);
    CHECK(a.hits == b.hits && a.misses == b.misses && a.bypass == b.bypass,
          "special-token fragments must not be looked up or counted");
    // parse_special=true and false on the same text must not share a wrong entry: the raw text between specials
    // is identical, but the unparsed variant has different fragments
    const std::string s1 = "<|im_end|>" + body1;
    CHECK(tok(v.vocab, s1, false, true)  == tok(ref.vocab, s1, false, true),  "parse=true after warm");
    CHECK(tok(v.vocab, s1, false, false) == tok(ref.vocab, s1, false, false), "parse=false after warm");
}

static void test_eight_thread_stress() {
    vocab_h ref, v;
    env_cfg small = { "0.02", nullptr, nullptr };   // ~21 KB: forces concurrent eviction
    CHECK(ref.load(g_qwen, CFG_DISABLED) && v.load(g_qwen, small), "load");
    if (!ref.model || !v.model) return;
    std::mt19937_64 r(2004);
    std::vector<std::string> shared;
    for (int i = 0; i < 24; ++i) shared.push_back(i % 2 ? rand_code(r, 4 + i % 5) : rand_unicode(r, 100 + r() % 400));
    std::vector<std::vector<llama_token>> shared_want;
    for (auto & s : shared) shared_want.push_back(tok(ref.vocab, s, false, true));

    const int NT = 8, ITER = 150;
    std::atomic<int> bad{0};
    std::atomic<uint64_t> over_budget{0};
    const size_t budget = tc_get_stats(v.model).budget_bytes;
    std::vector<std::thread> th;
    for (int t = 0; t < NT; ++t) {
        th.emplace_back([&, t]() {
            std::mt19937_64 lr(9000 + t);
            for (int i = 0; i < ITER; ++i) {
                const size_t k = lr() % shared.size();
                if (tok(v.vocab, shared[k], false, true) != shared_want[k]) ++bad;
                const std::string u = rand_code(lr, 3 + lr() % 3) + std::to_string(t) + "/" + std::to_string(i);  // thread-unique
                if (tok(v.vocab, u, false, true) != tok(ref.vocab, u, false, true)) ++bad;
                const tc_stats s = tc_get_stats(v.model);
                if (budget && s.bytes > budget) ++over_budget;
            }
        });
    }
    for (auto & x : th) x.join();
    CHECK(bad.load() == 0, "%d thread results differ from the uncached result", bad.load());
    CHECK(over_budget.load() == 0, "resident bytes exceeded the budget %llu times", (unsigned long long) over_budget.load());
    const tc_stats s = tc_get_stats(v.model);
    CHECK(s.hits > 0 && s.evictions > 0, "stress must exercise hits and evictions (hits=%llu evictions=%llu)",
          (unsigned long long) s.hits, (unsigned long long) s.evictions);

    // forced collisions under concurrency: every fragment shares one hash, so writers keep replacing the one
    // resident entry (thread-unique texts) while readers look it up
    {
        vocab_h c;
        CHECK(c.load(g_qwen, CFG_ENABLED), "load collision vocab");
        if (!c.model) return;
        CHECK(tc_set_hash_override(c.model, &const_hash), "hash override installed");
        std::atomic<int> cbad{0};
        std::vector<std::thread> ct;
        for (int t = 0; t < NT; ++t) {
            ct.emplace_back([&, t]() {
                std::mt19937_64 lr(9100 + t);
                for (int i = 0; i < ITER; ++i) {
                    const size_t k = lr() % shared.size();
                    if (tok(c.vocab, shared[k], false, true) != shared_want[k]) ++cbad;
                    if (t % 2 == 0) {   // writers: distinct texts under the same hash
                        const std::string u = rand_code(lr, 3) + "c" + std::to_string(t) + "/" + std::to_string(i);
                        if (tok(c.vocab, u, false, true) != tok(ref.vocab, u, false, true)) ++cbad;
                    }
                }
            });
        }
        for (auto & x : ct) x.join();
        const tc_stats cs = tc_get_stats(c.model);
        CHECK(cbad.load() == 0, "%d results differ from uncached under forced concurrent collisions", cbad.load());
        CHECK(cs.entries == 1, "one hash => at most one resident entry (entries=%zu)", cs.entries);
        CHECK(cs.misses > (uint64_t) NT, "colliding traffic must miss (misses=%llu)", (unsigned long long) cs.misses);
    }

    // the hash function swapped live (test hook) while others tokenize: results stay exact
    {
        vocab_h w;
        CHECK(w.load(g_qwen, CFG_ENABLED), "load swap vocab");
        if (!w.model) return;
        std::atomic<bool> stop{false};
        std::atomic<int>  wbad{0};
        std::thread swapper([&]() {
            for (int i = 0; !stop.load(); ++i) {
                tc_set_hash_override(w.model, i % 2 ? &const_hash : nullptr);
                std::this_thread::yield();
            }
        });
        std::vector<std::thread> wt;
        for (int t = 0; t < NT - 1; ++t) {
            wt.emplace_back([&, t]() {
                std::mt19937_64 lr(9200 + t);
                for (int i = 0; i < ITER; ++i) {
                    const size_t k = lr() % shared.size();
                    if (tok(w.vocab, shared[k], false, true) != shared_want[k]) ++wbad;
                }
            });
        }
        for (auto & x : wt) x.join();
        stop = true;
        swapper.join();
        const tc_stats ws = tc_get_stats(w.model);
        CHECK(wbad.load() == 0, "%d results differ from uncached while the hash was swapped", wbad.load());
        CHECK(ws.hits > 0 && ws.misses > 0, "swap run must hit and miss (hits=%llu misses=%llu)",
              (unsigned long long) ws.hits, (unsigned long long) ws.misses);
    }
}

static void test_budget_never_exceeded() {
    vocab_h ref, v;
    env_cfg small = { "0.01", nullptr, nullptr };   // 10485 bytes, per-fragment cap B/4 = 2621
    CHECK(ref.load(g_qwen, CFG_DISABLED) && v.load(g_qwen, small), "load");
    if (!ref.model || !v.model) return;
    const size_t B = tc_get_stats(v.model).budget_bytes;
    CHECK(B > 0 && B <= (size_t) (0.0101 * 1024 * 1024) && B >= (size_t) (0.0099 * 1024 * 1024),
          "budget_bytes must be ~0.01 MB (got %zu)", B);
    std::mt19937_64 r(2005);
    size_t max_resident = 0;
    for (int i = 0; i < 400; ++i) {
        const std::string f = rand_code(r, 6) + std::to_string(i);                      // unique, ~400 B
        CHECK(tok(v.vocab, f, false, true) == tok(ref.vocab, f, false, true), "unique fragment %d", i);
        max_resident = std::max(max_resident, tc_get_stats(v.model).bytes);
        if (max_resident > B && B > 0) { CHECK(false, "resident %zu > budget %zu after insert %d", max_resident, B, i); break; }
    }
    tc_stats s = tc_get_stats(v.model);
    CHECK(s.evictions > 20, "many evictions expected (evictions=%llu)", (unsigned long long) s.evictions);
    CHECK(s.bytes > 0 && s.entries > 0, "cache must hold some entries (bytes=%zu entries=%zu)", s.bytes, s.entries);

    // LRU: touch a fragment repeatedly while streaming unique ones; it must stay resident
    const std::string keep = rand_code(r, 6) + "KEEP";
    tok(v.vocab, keep, false, true);
    for (int i = 0; i < 100; ++i) {
        tok(v.vocab, keep, false, true);
        tok(v.vocab, rand_code(r, 6) + "u" + std::to_string(i), false, true);
    }
    const tc_stats b0 = tc_get_stats(v.model);
    tok(v.vocab, keep, false, true);
    const tc_stats b1 = tc_get_stats(v.model);
    CHECK(b1.hits == b0.hits + 1, "recently-used fragment must survive LRU eviction");

    // oversize (> B/4): bypass, ids exact, resident bytes and entries unchanged, others not evicted
    std::string big;
    while (big.size() < 4000) big += rand_code(r, 4);
    const tc_stats pre = tc_get_stats(v.model);
    CHECK(tok(v.vocab, big, false, true) == tok(ref.vocab, big, false, true), "oversize ids");
    const tc_stats post = tc_get_stats(v.model);
    CHECK(post.bypass == pre.bypass + 1, "oversize fragment must count as bypass (%llu -> %llu)",
          (unsigned long long) pre.bypass, (unsigned long long) post.bypass);
    CHECK(post.bytes == pre.bytes && post.entries == pre.entries && post.evictions == pre.evictions,
          "oversize fragment must not store or evict");

    // MIN_BYTES floor: short fragment bypasses
    const tc_stats p2 = tc_get_stats(v.model);
    tok(v.vocab, "short fragment", false, true);
    const tc_stats q2 = tc_get_stats(v.model);
    CHECK(q2.bypass == p2.bypass + 1 && q2.entries == p2.entries, "fragment below MIN_BYTES (64) must bypass");
}

static void test_env_zero_disables() {
    std::mt19937_64 r(2006);
    const std::string t = rand_code(r, 12);
    // disabled: zero, negative (incl. -0), empty, non-numeric, trailing junk, hex, inf, nan
    const char * values[] = { "0", "-1", "abc", "", "0.0", "-0", "8abc", "0x20", "inf", "nan", "   " };
    vocab_h ctl;   // control: the same traffic with an explicit budget must engage the cache
    CHECK(ctl.load(g_qwen, CFG_ENABLED), "load control");
    if (ctl.model) {
        tok(ctl.vocab, t, false, true); tok(ctl.vocab, t, false, true);
        CHECK(tc_get_stats(ctl.model).hits > 0, "control (32 MiB) must hit; otherwise the kill-switch test proves nothing");
    }
    for (const char * val : values) {
#ifdef _WIN32
        if (!*val) {
            continue; // _putenv_s removes the variable for an empty value
        }
#endif
        vocab_h v;
        env_cfg e = { val, nullptr, nullptr };
        CHECK(v.load(g_qwen, e), "load MB='%s'", val);
        if (!v.model) continue;
        const auto a = tok(v.vocab, t, false, true);
        const auto b = tok(v.vocab, t, false, true);
        CHECK(a == b, "MB='%s' ids stable", val);
        const tc_stats s = tc_get_stats(v.model);
        CHECK(s.hits == 0 && s.misses == 0 && s.bypass == 0 && s.evictions == 0 && s.bytes == 0 && s.entries == 0 && s.budget_bytes == 0,
              "MB='%s': disabled cache must allocate nothing and count nothing (hits=%llu misses=%llu budget=%zu)",
              val, (unsigned long long) s.hits, (unsigned long long) s.misses, s.budget_bytes);
    }
}

static void test_env_unset_default() {
    struct row { const char * mb; size_t want; const char * what; };
    const size_t MB = 1024 * 1024;
    const row rows[] = {
        { nullptr, 0,         "unset => disabled" },
        { "32",    32 * MB,   "32 => 32 MiB" },
        { "8",     8 * MB,    "8 => 8 MB" },
        { "0.5",   MB / 2,    "fraction 0.5 MB" },
        { "2000",  1024 * MB, "values above 1024 clamp to 1024" },
        { " 8",    8 * MB,    "leading whitespace is trimmed" },
        { "8 ",    8 * MB,    "trailing whitespace is trimmed" },
        { "1e1",   10 * MB,   "exponent notation (C locale)" },
    };
    for (const auto & rw : rows) {
        vocab_h v;
        env_cfg e = { rw.mb, nullptr, nullptr };
        CHECK(v.load(g_qwen, e), "load");
        if (!v.model) continue;
        const tc_stats s = tc_get_stats(v.model);
        if (!rw.mb) {
            const std::string text(128, 'a');
            tok(v.vocab, text, false, false);
            tok(v.vocab, text, false, false);
            const auto stats = tc_get_stats(v.model);
            CHECK(stats.entries == 0 && stats.hits == 0 && stats.misses == 0, "unset must not retain fragments");
        }
        CHECK(s.budget_bytes == rw.want, "%s: budget_bytes=%zu want %zu", rw.what, s.budget_bytes, rw.want);
    }
}

static void test_two_vocabs_isolated() {
    std::mt19937_64 r(2007);
    const std::string t = rand_code(r, 10) + " plain ascii text shared by both vocabs, long enough to be cached";
    vocab_h refq, refg, q, g;
    CHECK(refq.load(g_qwen, CFG_DISABLED) && refg.load(g_gpt2, CFG_DISABLED), "load refs");
    CHECK(q.load(g_qwen, CFG_ENABLED) && g.load(g_gpt2, CFG_ENABLED), "load cached pair");
    if (!refq.model || !refg.model || !q.model || !g.model) return;
    const auto wq = tok(refq.vocab, t, false, true), wg = tok(refg.vocab, t, false, true);
    CHECK(wq != wg, "vocabs must disagree on this text for isolation to be observable");
    CHECK(tok(q.vocab, t, false, true) == wq, "qwen cold");
    const tc_stats gs0 = tc_get_stats(g.model);
    CHECK(gs0.hits == 0 && gs0.misses == 0 && gs0.entries == 0, "gpt2 cache untouched by qwen traffic");
    CHECK(tok(g.vocab, t, false, true) == wg, "gpt2 same text: own ids, never qwen's");
    const tc_stats gs1 = tc_get_stats(g.model);
    CHECK(gs1.misses == 1 && gs1.hits == 0, "gpt2 first sight is a miss in its own cache (misses=%llu hits=%llu)",
          (unsigned long long) gs1.misses, (unsigned long long) gs1.hits);
    CHECK(tok(q.vocab, t, false, true) == wq && tok(g.vocab, t, false, true) == wg, "warm both");
    // reload starts cold
    q.reset();
    CHECK(q.load(g_qwen, CFG_ENABLED), "reload");
    if (q.model) {
        const tc_stats z = tc_get_stats(q.model);
        CHECK(z.entries == 0 && z.hits == 0 && z.misses == 0, "reloaded vocab starts empty");
        CHECK(tok(q.vocab, t, false, true) == wq, "reload ids");
        const tc_stats z1 = tc_get_stats(q.model);
        CHECK(z1.misses == 1 && z1.hits == 0, "reloaded vocab: first sight is a miss (misses=%llu)", (unsigned long long) z1.misses);
    }
}

// SPM bypass control: behaviour unchanged, cache never involved
static void test_spm_bypass() {
    vocab_h ref, v;
    CHECK(ref.load(g_spm, CFG_DISABLED) && v.load(g_spm, CFG_ENABLED), "load spm");
    if (!ref.model || !v.model) return;
    std::mt19937_64 r(2008);
    const std::string t = rand_code(r, 10);
    for (bool add : kFlags) {
        const auto want = tok(ref.vocab, t, add, true);
        CHECK(tok(v.vocab, t, add, true) == want && tok(v.vocab, t, add, true) == want, "spm ids unchanged");
    }
    const tc_stats s = tc_get_stats(v.model);
    CHECK(s.hits == 0 && s.misses == 0 && s.bypass == 0 && s.entries == 0, "SPM must bypass the cache entirely");
}

static void test_stats_line_has_no_payload() {
    const std::string marker = "ZQXSECRETMARKERZQX";
    std::mt19937_64 r(2009);
    const std::string t = marker + " " + rand_code(r, 8);
    static const std::regex line_re(
        R"(^tokenize_cache: hits=\d+ misses=\d+ bypass=\d+ evictions=\d+ bytes=\d+/\d+ entries=\d+\s*$)");
    {   // STATS=1: at least the destruction line, payload free
        clear_cache_log();
        {
            vocab_h v;
            env_cfg e = { "32", nullptr, "1" };
            CHECK(v.load(g_qwen, e), "load");
            if (!v.model) return;
            tok(v.vocab, t, false, true); tok(v.vocab, t, false, true);
        }   // vocab destroyed here
        std::lock_guard<std::mutex> lk(g_log_mutex);
        CHECK(!g_cache_log.empty(), "STATS=1 must log a tokenize_cache line at vocab destruction");
        for (size_t i = 0; i < g_cache_log.size(); ++i) {
            const std::string & l = g_cache_log[i];
            const ggml_log_level lvl = g_cache_log_level[i];
            CHECK(lvl == GGML_LOG_LEVEL_WARN, "stats line must be emitted at WARN (got level %d)", (int) lvl);
            CHECK(common_log_get_verbosity(lvl) <= LOG_DEFAULT_LLAMA,
                  "stats line must pass llama-server's default common_log threshold (verbosity %d > %d)",
                  common_log_get_verbosity(lvl), LOG_DEFAULT_LLAMA);
            std::string line = l;
            const size_t p = line.find("tokenize_cache:");
            line = p == std::string::npos ? line : line.substr(p);
            CHECK(std::regex_match(line, line_re), "log line must match the payload-free format exactly: '%s'", line.c_str());
            CHECK(l.find(marker) == std::string::npos, "fragment text leaked into a log line");
        }
        if (!g_cache_log.empty()) {
            CHECK(g_cache_log.back().find("hits=1") != std::string::npos,
                  "final line must show the one warm hit: '%s'", g_cache_log.back().c_str());
        }
    }
    {   // STATS unset: nothing logged
        clear_cache_log();
        {
            vocab_h v;
            CHECK(v.load(g_qwen, CFG_ENABLED), "load");
            if (!v.model) return;
            tok(v.vocab, t, false, true); tok(v.vocab, t, false, true);
        }
        std::lock_guard<std::mutex> lk(g_log_mutex);
        CHECK(g_cache_log.empty(), "STATS unset: no tokenize_cache line may be logged (got %zu)", g_cache_log.size());
    }
}

static void test_hit_skips_session_tokenize() {
    vocab_h ref, v;
    CHECK(ref.load(g_qwen, CFG_DISABLED) && v.load(g_qwen, CFG_ENABLED), "load");
    if (!ref.model || !v.model) return;
    std::mt19937_64 r(2010);
    const std::string f = rand_code(r, 10);
    CHECK(f.size() >= 64, "fragment must be cacheable");
    const auto want = tok(ref.vocab, f, false, false);
    CHECK(tok(v.vocab, f, false, false) == want, "cold");
    const uint64_t c0 = tc_session_tokenize_calls(v.model);
    const tc_stats s0 = tc_get_stats(v.model);
    CHECK(c0 != TC_COUNTER_ABSENT, "session-tokenize counter absent");
    CHECK(c0 == 1, "cold call must run the BPE session exactly once (calls=%llu)", (unsigned long long) c0);
    CHECK(tok(v.vocab, f, false, false) == want, "warm ids identical");
    const uint64_t c1 = tc_session_tokenize_calls(v.model);
    const tc_stats s1 = tc_get_stats(v.model);
    CHECK(c1 == c0, "a hit must not run the pre-tokenizer/BPE session (calls %llu -> %llu)", (unsigned long long) c0, (unsigned long long) c1);
    CHECK(s1.hits == s0.hits + 1 && s1.misses == s0.misses, "hit counter must advance by one, misses unchanged (hits=%llu)", (unsigned long long) s1.hits);
    // a two-fragment text: only the new fragment pays
    const std::string g = rand_tool_json(r, 4);
    const std::string both = f + "<|im_end|>" + g;
    tok(v.vocab, both, false, true);
    const uint64_t c2 = tc_session_tokenize_calls(v.model);
    CHECK(c2 == c1 + 1, "turn N+1: only the new fragment is tokenized (calls %llu -> %llu)", (unsigned long long) c1, (unsigned long long) c2);

    // Qwen's parallel tokenizer can split a long fragment at newline boundaries.
    std::string long_text;
    while (long_text.size() < 100000) {
        long_text += "row " + std::to_string(long_text.size()) + " with a known boundary\n";
    }
    const auto ids = tok(ref.vocab, long_text, false, false);
    CHECK(tok(v.vocab, long_text, false, false) == ids, "long cold ids");
    const auto cold = tc_get_stats(v.model);
    CHECK(tok(v.vocab, long_text, false, false) == ids, "long warm ids");
    const auto warm = tc_get_stats(v.model);
    CHECK(warm.hits > cold.hits && warm.session_calls == cold.session_calls, "long text must reuse cached pieces");
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <ggml-vocab-qwen35.gguf> [ggml-vocab-gpt-2.gguf] [ggml-vocab-llama-spm.gguf]\n", argv[0]);
        return 2;
    }
    g_qwen = argv[1];
    const std::string dir = g_qwen.substr(0, g_qwen.find_last_of('/') + 1);
    g_gpt2 = argc > 2 ? argv[2] : dir + "ggml-vocab-gpt-2.gguf";
    g_spm  = argc > 3 ? argv[3] : dir + "ggml-vocab-llama-spm.gguf";

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    struct tc { const char * name; void (*fn)(); };
    const tc tests[] = {
        { "identical_cold_warm_disabled", test_identical_cold_warm_disabled },
        { "forced_hash_collision",        test_forced_hash_collision },
        { "special_tokens_and_bos",       test_special_tokens_and_bos },
        { "eight_thread_stress_tsan",     test_eight_thread_stress },
        { "budget_never_exceeded",        test_budget_never_exceeded },
        { "env_zero_disables",            test_env_zero_disables },
        { "env_unset_default",            test_env_unset_default },
        { "two_vocabs_isolated",          test_two_vocabs_isolated },
        { "spm_bypass",                   test_spm_bypass },
        { "stats_line_has_no_payload",    test_stats_line_has_no_payload },
        { "hit_skips_session_tokenize",   test_hit_skips_session_tokenize },
    };
    int failed_tests = 0;
    for (const auto & t : tests) {
        const int before = g_failures;
        fprintf(stderr, "[ RUN  ] %s\n", t.name);
        t.fn();
        const bool ok = g_failures == before;
        failed_tests += ok ? 0 : 1;
        fprintf(stderr, "[ %s ] %s\n", ok ? " OK " : "FAIL", t.name);
    }
    llama_backend_free();
    fprintf(stderr, "\n%d checks, %d failed assertions, %d/%zu tests failed\n", g_checks, g_failures, failed_tests, sizeof(tests) / sizeof(tests[0]));
    return g_failures ? 1 : 0;
}
