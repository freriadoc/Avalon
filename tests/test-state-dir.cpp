#include <cstdlib>
// [Avalon] llama_state_seq_save_dir / llama_state_seq_load_dir: the state loaded back from a folder must be
// byte-identical to llama_state_seq_get_data_ext, for full saves, appends, truncate+append and fallbacks, and damaged
// folders must fail to load cleanly.
//
// usage: test-state-dir <model.gguf> [<model.gguf> ...]   (e.g. the random models of test-llama-archs -o <dir>)
//        LLAMA_STATE_DIR_SAMPLED=1 runs with the sampled check production uses instead of comparing every kept row

#include "common.h"
#include "llama.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <functional>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

static int n_fail = 0;

// the manifest's trailing FNV-1a, as in src/llama-state-dir.cpp: a test can damage the payload and re-stamp the checksum
// so the load has to fail on a length check rather than on the checksum
static uint64_t fnv1a(const char * p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) { h ^= (uint8_t) p[i]; h *= 0x100000001b3ull; }
    return h;
}

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++n_fail; } } while (0)

static bool decode(llama_context * ctx, const std::vector<llama_token> & toks, int pos0) {
    // one batch per call: the same call pattern gives bit-identical KV rows
    common_batch batch(ctx);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.add(toks[i], pos0 + (int) i, 0, i + 1 == toks.size());
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

static std::vector<uint8_t> blob(llama_context * ctx) {
    std::vector<uint8_t> b(llama_state_seq_get_size_ext(ctx, 0, 0));
    const size_t n = llama_state_seq_get_data_ext(ctx, b.data(), b.size(), 0, 0);
    b.resize(n);
    return b;
}

static void clear(llama_context * ctx) {
    llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
}

static const char * mode_str(int m) {
    return m == LLAMA_STATE_DIR_FULL ? "full" : m == LLAMA_STATE_DIR_APPEND ? "append" : "truncate+append";
}

static size_t save(llama_context * ctx, const std::string & dir, const std::vector<llama_token> & toks, llama_state_dir_stats & st, bool with_tokens = true) {
    const size_t n = llama_state_seq_save_dir(ctx, 0, dir.c_str(), with_tokens ? toks.data() : nullptr, with_tokens ? toks.size() : 0, 0, &st);
    printf("    save %5zu tokens: %-15s wrote %8zu of %8zu bytes (whole %8zu)%s%s\n", toks.size(), mode_str(st.mode), st.bytes_written, st.bytes_total, st.bytes_whole,
            st.reason[0] ? ", reason: " : "", st.reason);
    return n;
}

// An incremental save writes the rows after the kept prefix, plus the part of the state that is not stored as rows
// (recurrent state, for instance) and the manifest - those go out in full every save. That part is a larger share on a
// model with recurrent state, so the bound goes on the row part: at most a quarter of it may be written. A save that
// rewrote every row fails that on any model.
//
// rows == 0 means nothing in the state is stored as rows, which cannot be an append: a segment only counts as kept
// when it is stored as rows, and a save with nothing kept reports LLAMA_STATE_DIR_FULL. So the caller's check on the
// mode is the one that fails first for a model without attention layers (no fixture here is one).
static void check_incremental(const llama_state_dir_stats & st, const char * what) {
    const size_t rows = st.bytes_total > st.bytes_whole ? st.bytes_total - st.bytes_whole : 0;
    CHECK(rows > 0, "%s: nothing is stored as rows (%zu of %zu bytes rewritten in full)", what, st.bytes_whole, st.bytes_total);
    CHECK(st.bytes_written <= st.bytes_whole + rows / 4,
            "%s: wrote %zu of %zu bytes, %zu rewritten in full", what, st.bytes_written, st.bytes_total, st.bytes_whole);
}

// load the folder into a cleared ctx and compare with the expected blob
static bool load_equal(llama_context * ctx, const std::string & dir, const std::vector<uint8_t> & expected) {
    clear(ctx);
    const size_t n = llama_state_seq_load_dir(ctx, 0, dir.c_str(), 0);
    if (n != expected.size()) {
        printf("    load: returned %zu, expected %zu\n", n, expected.size());
        return false;
    }
    const auto got = blob(ctx);
    const bool eq = got == expected;
    printf("    load: %zu bytes, %s\n", n, eq ? "identical" : "DIFFERENT");
    return eq;
}

static std::vector<llama_token> rand_tokens(std::mt19937 & rng, int n, int n_vocab) {
    std::vector<llama_token> t(n);
    for (auto & x : t) {
        x = rng() % n_vocab;
    }
    return t;
}

static void cat(std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    a.insert(a.end(), b.begin(), b.end());
}

static void test_model(const std::string & path, bool q8_fa) {
    printf("model %s%s\n", path.c_str(), q8_fa ? " (q8_0 K/V, flash attention)" : "");

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model, "cannot load model");
    if (!model) {
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 512;
    cp.n_batch   = 512;
    cp.n_ubatch  = 512;
    cp.n_seq_max = 1;
    if (q8_fa) {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    llama_context * ctx1 = llama_init_from_model(model, cp);
    llama_context * ctx2 = llama_init_from_model(model, cp);
    CHECK(ctx1 && ctx2, "cannot create contexts");

    const std::string dir = (std::filesystem::temp_directory_path() / ("test-state-dir-" + std::to_string(getpid()))).string();
    std::filesystem::remove_all(dir);

    std::mt19937 rng(42);
    const auto c1 = rand_tokens(rng, 100, n_vocab); // [0, 100)
    const auto c2 = rand_tokens(rng, 60,  n_vocab); // [100, 160)
    const auto c3 = rand_tokens(rng, 40,  n_vocab); // [160, 200)
    const auto u  = rand_tokens(rng, 30,  n_vocab); // edit at 100
    const auto v  = rand_tokens(rng, 50,  n_vocab); // unrelated

    llama_state_dir_stats st;

    // 1. full save
    printf("  full save + load\n");
    std::vector<llama_token> t = c1;
    cat(t, c2);
    CHECK(decode(ctx1, c1, 0) && decode(ctx1, c2, 100), "decode");
    auto b1 = blob(ctx1);
    CHECK(save(ctx1, dir, t, st) == b1.size(), "save size");
    CHECK(st.mode == LLAMA_STATE_DIR_FULL, "mode %d", st.mode);
    CHECK(load_equal(ctx2, dir, b1), "round trip");

    // 2. append
    printf("  append\n");
    CHECK(decode(ctx1, c3, 160), "decode");
    cat(t, c3);
    auto b2 = blob(ctx1);
    CHECK(save(ctx1, dir, t, st) == b2.size(), "save size");
    CHECK(st.mode == LLAMA_STATE_DIR_APPEND, "mode %d", st.mode);
    check_incremental(st, "append");
    CHECK(load_equal(ctx2, dir, b2), "append round trip");

    // a torn append (bytes past the valid length of a segment) is ignored
    {
        std::ofstream f(dir + "/s0.bin", std::ios::binary | std::ios::app);
        f << "garbage after the valid rows";
    }
    CHECK(load_equal(ctx2, dir, b2), "load with torn tail");

    // 3. truncate + append: same first chunk, then different tokens
    printf("  truncate + append\n");
    clear(ctx1);
    std::vector<llama_token> t3 = c1;
    cat(t3, u);
    CHECK(decode(ctx1, c1, 0) && decode(ctx1, u, 100), "decode");
    auto b3 = blob(ctx1);
    CHECK(save(ctx1, dir, t3, st) == b3.size(), "save size");
    CHECK(st.mode == LLAMA_STATE_DIR_TRUNCATE_APPEND, "mode %d", st.mode);
    CHECK(load_equal(ctx2, dir, b3), "truncate round trip");

    // 4. extend again after the truncation, written from a state that was itself loaded from the folder
    printf("  append from a loaded state\n");
    clear(ctx1);
    CHECK(llama_state_seq_load_dir(ctx1, 0, dir.c_str(), 0) == b3.size(), "load");
    CHECK(decode(ctx1, c3, 130), "decode");
    cat(t3, c3);
    auto b4 = blob(ctx1);
    CHECK(save(ctx1, dir, t3, st) == b4.size(), "save size");
    CHECK(st.mode == LLAMA_STATE_DIR_APPEND, "mode %d", st.mode);
    CHECK(load_equal(ctx2, dir, b4), "append-after-load round trip");

    // 5. unrelated tokens: full rewrite
    printf("  mismatch fallback\n");
    clear(ctx1);
    CHECK(decode(ctx1, v, 0), "decode");
    auto b5 = blob(ctx1);
    CHECK(save(ctx1, dir, v, st) == b5.size(), "save size");
    CHECK(st.mode == LLAMA_STATE_DIR_FULL && st.reason[0], "mode %d", st.mode);
    CHECK(load_equal(ctx2, dir, b5), "fallback round trip");

    // 6. same tokens but rows that differ (a stale/lying token list): the row check forces a full rewrite
    printf("  token list that does not match the rows\n");
    {
        std::vector<llama_token> fake = v;
        fake.push_back(1);
        clear(ctx1);
        auto w = v;
        // rows differ from the first one on, the token list claims they do not (a change further in may go unnoticed:
        // the row check samples a few rows only, the token list is what the reuse relies on)
        w[0] = (w[0] + 1) % n_vocab;
        CHECK(decode(ctx1, w, 0), "decode");
        auto b6 = blob(ctx1);
        std::vector<llama_token> claimed = v; // claims tokens v
        CHECK(save(ctx1, dir, claimed, st) == b6.size(), "save size");
        CHECK(st.mode == LLAMA_STATE_DIR_FULL, "mode %d (rows differ, must not append)", st.mode);
        CHECK(load_equal(ctx2, dir, b6), "row-check round trip");
        // restore a consistent folder for the next steps
        clear(ctx1);
        CHECK(decode(ctx1, v, 0), "decode");
        CHECK(save(ctx1, dir, v, st, false) == b5.size(), "save size");
        CHECK(st.mode == LLAMA_STATE_DIR_FULL, "no tokens: full");
    }

    // 7. damaged folders fail cleanly
    printf("  damaged folders\n");
    {
        std::vector<char> m;
        {
            std::ifstream f(dir + "/manifest", std::ios::binary);
            m.assign(std::istreambuf_iterator<char>(f), {});
        }
        auto m2 = m;
        m2[m2.size()/2] ^= 0x5a;
        { std::ofstream f(dir + "/manifest", std::ios::binary | std::ios::trunc); f.write(m2.data(), m2.size()); }
        clear(ctx2);
        CHECK(llama_state_seq_load_dir(ctx2, 0, dir.c_str(), 0) == 0, "corrupt manifest must fail");

        // payload cut short with a valid checksum: the length checks in the decoder have to catch this, not the checksum
        {
            auto m3 = m;
            m3.resize(m3.size() - 8 - 5);
            const uint64_t h = fnv1a(m3.data(), m3.size());
            m3.resize(m3.size() + 8);
            memcpy(m3.data() + m3.size() - 8, &h, sizeof(h));
            std::ofstream f(dir + "/manifest", std::ios::binary | std::ios::trunc);
            f.write(m3.data(), m3.size());
        }
        CHECK(llama_state_seq_load_dir(ctx2, 0, dir.c_str(), 0) == 0, "truncated manifest with a valid checksum must fail");

        { std::ofstream f(dir + "/manifest", std::ios::binary | std::ios::trunc); f.write(m.data(), m.size()); }
        CHECK(load_equal(ctx2, dir, b5), "restored manifest loads");

        std::filesystem::resize_file(dir + "/s0.bin", std::filesystem::file_size(dir + "/s0.bin") / 2);
        clear(ctx2);
        CHECK(llama_state_seq_load_dir(ctx2, 0, dir.c_str(), 0) == 0, "short segment must fail");

        // a save over a damaged folder is a full rewrite and repairs it
        CHECK(save(ctx1, dir, v, st) == b5.size(), "save size");
        CHECK(load_equal(ctx2, dir, b5), "repaired folder loads");

        std::filesystem::remove(dir + "/manifest");
        CHECK(llama_state_seq_load_dir(ctx2, 0, dir.c_str(), 0) == 0, "missing manifest must fail");
        CHECK(save(ctx1, dir, v, st) == b5.size() && st.mode == LLAMA_STATE_DIR_FULL, "save without manifest is full");
    }

    // 6. spill: the same folder built from the state as it sits in RAM, with no save run on a context. This is what the
    //    server does when the RAM cache evicts an entry that belongs on disk. Last, because it leaves rows in ctx1
    //    and the tests above run as a chain on one context.
    printf("  spill from the state in RAM\n");
    {
        clear(ctx1);
        std::vector<llama_token> ts = c1;
        cat(ts, c2);
        CHECK(decode(ctx1, c1, 0) && decode(ctx1, c2, 100), "decode");
        const auto b1s = blob(ctx1);
        CHECK(b1s == b1, "the same state twice is not the same blob");

        const size_t need = llama_state_dir_capture(ctx1, 0, 0, nullptr, 0);
        CHECK(need > 0, "capture size");
        std::vector<uint8_t> cap(need);
        CHECK(llama_state_dir_capture(ctx1, 0, 0, cap.data(), cap.size()) == need, "capture");

        const std::string sdir = dir + "/spill";
        std::filesystem::remove_all(sdir);
        CHECK(llama_state_dir_spill(sdir.c_str(), ts.data(), ts.size(), b1s.data(), b1s.size(), cap.data(), cap.size()) == b1s.size(),
                "spill size");
        CHECK(load_equal(ctx2, sdir, b1s), "spill round trip");

        // the folder is a normal one: after a reload the next save appends instead of rewriting every row
        clear(ctx1);   // the load goes into an empty sequence, as it does in the server
        CHECK(llama_state_seq_load_dir(ctx1, 0, sdir.c_str(), 0) == b1s.size(), "reload the spill");
        CHECK(decode(ctx1, c3, 160), "decode");
        cat(ts, c3);
        const auto b2s = blob(ctx1);
        CHECK(save(ctx1, sdir, ts, st) == b2s.size(), "save after a spill");
        CHECK(st.mode == LLAMA_STATE_DIR_APPEND, "append after a spill: mode %d", st.mode);
        check_incremental(st, "append after a spill");
        CHECK(load_equal(ctx2, sdir, b2s), "append after a spill round trip");

        // a state that does not match the capture is refused: the ops have to tile it exactly
        std::filesystem::remove_all(sdir);
        CHECK(llama_state_dir_spill(sdir.c_str(), ts.data(), ts.size(), b1s.data(), b1s.size() - 16, cap.data(), cap.size()) == 0,
                "a short state was accepted");
        CHECK(!std::filesystem::exists(sdir + "/manifest"), "a refused spill left a manifest behind");
    }

    std::filesystem::remove_all(dir);
    llama_free(ctx1);
    llama_free(ctx2);
    llama_model_free(model);
}

// ---- several sequences in one context (server with --parallel N), with and without a unified KV cache ----

static bool decode_seq(llama_context * ctx, const std::vector<llama_token> & toks, int pos0, llama_seq_id seq) {
    common_batch batch(ctx);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.add(toks[i], pos0 + (int) i, seq, i + 1 == toks.size());
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

static std::vector<uint8_t> blob_seq(llama_context * ctx, llama_seq_id seq) {
    std::vector<uint8_t> b(llama_state_seq_get_size_ext(ctx, seq, 0));
    const size_t n = llama_state_seq_get_data_ext(ctx, b.data(), b.size(), seq, 0);
    b.resize(n);
    return b;
}

static size_t save_seq(llama_context * ctx, llama_seq_id seq, const std::string & dir, const std::vector<llama_token> & toks, llama_state_dir_stats & st) {
    const size_t n = llama_state_seq_save_dir(ctx, seq, dir.c_str(), toks.data(), toks.size(), 0, &st);
    printf("    save seq %d %5zu tokens: %-15s wrote %8zu of %8zu bytes (whole %8zu)%s%s\n", seq, toks.size(), mode_str(st.mode), st.bytes_written,
            st.bytes_total, st.bytes_whole, st.reason[0] ? ", reason: " : "", st.reason);
    return n;
}

// load a folder into seq and compare with what llama's own blob restore (llama_state_seq_set_data_ext) gives for the
// same sequence: the blob records the stream it came from, so a load into another sequence is not byte-equal to the
// source blob, but it must be equal to the stock restore
static bool load_equal_seq(llama_context * ctx, llama_seq_id seq, const std::string & dir, const std::vector<uint8_t> & src) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, seq, -1, -1);
    llama_state_seq_set_data_ext(ctx, src.data(), src.size(), seq, 0);
    const auto ref = blob_seq(ctx, seq);

    llama_memory_seq_rm(mem, seq, -1, -1);
    const size_t n = llama_state_seq_load_dir(ctx, seq, dir.c_str(), 0);
    if (n != src.size()) {
        printf("    load seq %d: returned %zu, expected %zu\n", seq, n, src.size());
        return false;
    }
    const bool eq = blob_seq(ctx, seq) == ref;
    printf("    load seq %d: %zu bytes, %s\n", seq, n, eq ? "same as stock restore" : "DIFFERENT from stock restore");
    return eq;
}

static std::vector<float> last_logits(llama_context * ctx) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * l = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(l, l + n_vocab);
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

static void test_multi_seq(const std::string & path, bool q8_fa, bool unified) {
    printf("model %s, 4 sequences, %s KV%s\n", path.c_str(), unified ? "unified" : "per-sequence", q8_fa ? ", q8_0 K/V, flash attention" : "");

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model, "cannot load model");
    if (!model) {
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = 4*512;   // 3 sequences with per-sequence caches trip an unrelated graph assert (also on the old build)
    cp.n_batch    = 512;
    cp.n_ubatch   = 512;
    cp.n_seq_max  = 4;
    cp.kv_unified = unified;
    if (q8_fa) {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    llama_context * ctx1 = llama_init_from_model(model, cp);
    llama_context * ctx2 = llama_init_from_model(model, cp);
    CHECK(ctx1 && ctx2, "cannot create contexts");

    const std::string base = (std::filesystem::temp_directory_path() / ("test-state-dir-ms-" + std::to_string(getpid()))).string();
    const std::string dA = base + "/a", dB = base + "/b";
    std::filesystem::remove_all(base);

    std::mt19937 rng(7);
    const auto a1 = rand_tokens(rng, 80, n_vocab), a2 = rand_tokens(rng, 40, n_vocab), a3 = rand_tokens(rng, 30, n_vocab);
    const auto b1 = rand_tokens(rng, 70, n_vocab), b2 = rand_tokens(rng, 50, n_vocab), b3 = rand_tokens(rng, 20, n_vocab);
    llama_state_dir_stats st;

    // interleaved decoding: with a unified cache the cells of seq 0 and seq 1 alternate in the one stream
    printf("  interleaved full saves\n");
    CHECK(decode_seq(ctx1, a1, 0, 0) && decode_seq(ctx1, b1, 0, 1) && decode_seq(ctx1, a2, 80, 0) && decode_seq(ctx1, b2, 70, 1), "decode");
    std::vector<llama_token> tA = a1; cat(tA, a2);
    std::vector<llama_token> tB = b1; cat(tB, b2);
    auto bA = blob_seq(ctx1, 0), bB = blob_seq(ctx1, 1);
    CHECK(save_seq(ctx1, 0, dA, tA, st) == bA.size(), "save A");
    CHECK(save_seq(ctx1, 1, dB, tB, st) == bB.size(), "save B");

    // load into the same and into other sequence ids, in another context
    CHECK(load_equal_seq(ctx2, 0, dA, bA), "A -> seq 0");
    CHECK(load_equal_seq(ctx2, 2, dB, bB), "B -> seq 2");
    {
        // loading one sequence leaves the others alone
        const auto s0 = blob_seq(ctx2, 0), s2 = blob_seq(ctx2, 2);
        CHECK(load_equal_seq(ctx2, 1, dA, bA), "A -> seq 1");
        CHECK(blob_seq(ctx2, 0) == s0 && blob_seq(ctx2, 2) == s2, "other sequences changed by a load");
    }

    // more interleaved turns, then incremental saves: append if the layout allows, else a full rewrite; always exact
    printf("  interleaved incremental saves\n");
    CHECK(decode_seq(ctx1, b3, 120, 1) && decode_seq(ctx1, a3, 120, 0), "decode");
    cat(tA, a3); cat(tB, b3);
    bA = blob_seq(ctx1, 0); bB = blob_seq(ctx1, 1);
    CHECK(save_seq(ctx1, 0, dA, tA, st) == bA.size(), "save A2");
    if (!unified) {
        CHECK(st.mode == LLAMA_STATE_DIR_APPEND, "per-sequence cache: expected append, got %s", mode_str(st.mode));
    }
    CHECK(save_seq(ctx1, 1, dB, tB, st) == bB.size(), "save B2");
    CHECK(load_equal_seq(ctx2, 1, dA, bA), "A2 -> seq 1");
    CHECK(load_equal_seq(ctx2, 0, dB, bB), "B2 -> seq 0");

    // a sequence loaded from a folder, extended, and saved back to the same folder (the server's slot flow)
    printf("  load, extend, save back\n");
    const auto a4 = rand_tokens(rng, 25, n_vocab);
    CHECK(load_equal_seq(ctx2, 2, dA, bA), "A2 -> seq 2");
    CHECK(decode_seq(ctx2, a4, (int) tA.size(), 2), "decode");
    {
        // the loaded sequence behaves like the original: same next-token logits as continuing seq 0 in ctx1
        const auto l2 = last_logits(ctx2);
        CHECK(decode_seq(ctx1, a4, (int) tA.size(), 0), "decode");
        const float d = max_abs_diff(l2, last_logits(ctx1));
        printf("    logits after load into another sequence: max |diff| = %g\n", d);
        CHECK(d < 1e-3f, "logits differ by %g", d);
        llama_memory_seq_rm(llama_get_memory(ctx1), 0, (int) tA.size(), -1);
    }
    std::vector<llama_token> tA4 = tA; cat(tA4, a4);
    const auto bA4 = blob_seq(ctx2, 2);
    CHECK(save_seq(ctx2, 2, dA, tA4, st) == bA4.size(), "save A4");
    // the rows came from seq 0 and are saved under seq 2: same positions and ext, so they are reused
    CHECK(st.mode == LLAMA_STATE_DIR_APPEND, "loaded sequence saved under another id: expected append, got %s (%s)", mode_str(st.mode), st.reason);
    CHECK(load_equal_seq(ctx1, 1, dA, bA4), "A4 -> seq 1 of ctx1");

    // a sequence that does not start at position 0 rows-in-order (seq cleared and re-decoded elsewhere) still round-trips
    printf("  cleared and re-decoded sequence\n");
    llama_memory_seq_rm(llama_get_memory(ctx1), 0, -1, -1);
    CHECK(decode_seq(ctx1, b1, 0, 0), "decode");
    const auto bR = blob_seq(ctx1, 0);
    CHECK(save_seq(ctx1, 0, dA, b1, st) == bR.size(), "save R");
    CHECK(st.mode == LLAMA_STATE_DIR_FULL, "unrelated tokens must be a full write, got %s", mode_str(st.mode));
    CHECK(load_equal_seq(ctx2, 0, dA, bR), "R -> seq 0");

    std::filesystem::remove_all(base);
    llama_free(ctx1);
    llama_free(ctx2);
    llama_model_free(model);
}

// ---- rows with repeated positions: M-RoPE gives every image token of one picture the same position ----

static bool decode_pos(llama_context * ctx, const std::vector<llama_token> & toks, const std::vector<int> & pos) {
    common_batch batch(ctx);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.add(toks[i], pos[i], 0, i + 1 == toks.size());
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

// n_before text tokens at 0..n_before-1, then n_img tokens sharing position n_before, then n_after text tokens
static std::vector<int> img_positions(int n_before, int n_img, int n_after) {
    std::vector<int> p;
    for (int i = 0; i < n_before; ++i) p.push_back(i);
    for (int i = 0; i < n_img;    ++i) p.push_back(n_before);
    for (int i = 0; i < n_after;  ++i) p.push_back(n_before + 1 + i);
    return p;
}

static uint64_t fnv1a(const std::vector<char> & b) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (char c : b) {
        h ^= (uint8_t) c;
        h *= 0x100000001b3ull;
    }
    return h;
}

// rewrite the manifest body (without its checksum) and fix the checksum, so only the edit is wrong
static void manifest_edit(const std::string & path, const std::function<void(std::vector<char> &)> & f) {
    std::vector<char> m;
    {
        std::ifstream in(path, std::ios::binary);
        m.assign(std::istreambuf_iterator<char>(in), {});
    }
    m.resize(m.size() - 8);
    f(m);
    const uint64_t sum = fnv1a(m);
    m.insert(m.end(), (const char *) &sum, (const char *) &sum + 8);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(m.data(), m.size());
}

// A sliding-window cache that has wrapped holds rows from a position past 0, so the row index no longer tells which
// token a row holds: a save of n tokens into a window of w starts at position n - w. Fill the window, change one token
// in the middle of the conversation and save again - the rows that survive have to be ones the change cannot be seen
// from, and the state loaded back has to match the context.
static void test_swa_wrap(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model, "cannot load model");
    if (!model) {
        return;
    }
    const int32_t n_swa = llama_model_n_swa(model);
    if (n_swa < 64) {
        printf("model %s: no sliding window to wrap (n_swa %d), skipped\n", path.c_str(), n_swa);
        llama_model_free(model);
        return;
    }
    printf("model %s, sliding window wrap (n_swa %d)\n", path.c_str(), n_swa);

    // n_swa/8 over the window: rows start at position n_full - n_swa, the edit lands inside the window the cache still
    // holds, and the rows that have to be rewritten are n_swa/8 of n_full, a fixed eighth of the state on any window
    const int n_full = n_swa + n_swa / 8;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = n_full + 512;   // sized from the prompt, not the window: a window over 8192 makes the prompt longer
    cp.n_batch   = 512;
    cp.n_ubatch  = 512;
    cp.n_seq_max = 1;
    cp.swa_full  = false;   // with a full-size cache the SWA layers never wrap
    llama_context * ctx1 = llama_init_from_model(model, cp);
    llama_context * ctx2 = llama_init_from_model(model, cp);
    CHECK(ctx1 && ctx2, "cannot create contexts");
    if (!ctx1 || !ctx2) {
        llama_model_free(model);
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    const std::string dir = (std::filesystem::temp_directory_path() / ("test-state-dir-swa-" + std::to_string(getpid()))).string();
    std::filesystem::remove_all(dir);

    std::mt19937 rng(1);
    std::vector<llama_token> v = rand_tokens(rng, n_full, n_vocab);

    // decode in n_batch chunks; one call for the whole prompt would need n_batch = n_full
    auto decode_all = [&](llama_context * ctx, const std::vector<llama_token> & t) {
        for (size_t i = 0; i < t.size(); i += 512) {
            const size_t e = std::min(t.size(), i + 512);
            std::vector<llama_token> c(t.begin() + i, t.begin() + e);
            if (!decode(ctx, c, (int) i)) {
                return false;
            }
        }
        return true;
    };

    CHECK(decode_all(ctx1, v), "decode %d tokens", n_full);
    llama_state_dir_stats st;
    CHECK(save(ctx1, dir, v, st) == blob(ctx1).size(), "save size");
    CHECK(st.mode == LLAMA_STATE_DIR_FULL, "first save is full");

    // the same conversation with one token changed in the middle of it: everything from that row on has to be recomputed
    const int edit = n_full - n_swa / 8;
    std::vector<llama_token> w = v;
    w[edit] = (w[edit] + 1) % n_vocab;
    clear(ctx1);
    CHECK(decode_all(ctx1, w), "decode the edited prompt");
    const auto b2 = blob(ctx1);

    CHECK(save(ctx1, dir, w, st) == b2.size(), "save size after the edit");
    // the rows below the edit hold tokens the change cannot reach, so they can be kept: a save that falls back to full
    // here is reading the token prefix off the row index, which stops being the token's position once the window wraps
    CHECK(st.mode != LLAMA_STATE_DIR_FULL, "a wrapped save still keeps the rows below the edit (reason: %s)", st.reason);
    // the bound is what gives this teeth under the exhaustive check: there, a save that keeps rows it should not still
    // loads correctly because every kept row is compared, but it writes most of the state to do it. the rows from the
    // edit on are n_full - edit of n_full, so a save that also rewrote the rows below it does not fit under a quarter
    check_incremental(st, "wrapped window after a mid-prompt edit");
    CHECK(load_equal(ctx2, dir, b2), "state after a mid-prompt edit in a wrapped window");

    std::filesystem::remove_all(dir);
    llama_free(ctx1);
    llama_free(ctx2);
    llama_model_free(model);
}

static void test_repeated_positions(const std::string & path) {
    printf("model %s, rows with repeated positions (image-like runs)\n", path.c_str());

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model, "cannot load model");
    if (!model) {
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 512;
    cp.n_batch   = 512;
    cp.n_ubatch  = 512;
    cp.n_seq_max = 1;
    llama_context * ctx1 = llama_init_from_model(model, cp);
    llama_context * ctx2 = llama_init_from_model(model, cp);
    CHECK(ctx1 && ctx2, "cannot create contexts");

    const std::string dir = (std::filesystem::temp_directory_path() / ("test-state-dir-pos-" + std::to_string(getpid()))).string();
    std::filesystem::remove_all(dir);

    std::mt19937 rng(9);
    const auto text1 = rand_tokens(rng, 40, n_vocab);
    const auto img   = rand_tokens(rng, 16, n_vocab); // one picture: 16 rows at position 40
    const auto text2 = rand_tokens(rng, 20, n_vocab);
    const auto text3 = rand_tokens(rng, 10, n_vocab);
    std::vector<llama_token> t1 = text1;
    cat(t1, img);
    cat(t1, text2);
    const auto p1 = img_positions(40, 16, 20); // 0..39, 40 x16, 41..60
    const std::vector<int> p3 = { 61, 62, 63, 64, 65, 66, 67, 68, 69, 70 };

    llama_state_dir_stats st;
    auto fresh = [&](const std::vector<llama_token> & toks, const std::vector<int> & pos) {
        std::filesystem::remove_all(dir);
        clear(ctx1);
        CHECK(decode_pos(ctx1, toks, pos), "decode");
        const auto b = blob(ctx1);
        CHECK(save(ctx1, dir, toks, st) == b.size(), "save size");
        CHECK(st.mode == LLAMA_STATE_DIR_FULL, "mode %d", st.mode);
        return b;
    };

    // 1. append after an image run: the rows of the run keep their metadata and are not rewritten
    printf("  append after an image run (equal positions)\n");
    fresh(t1, p1);
    std::vector<llama_token> t2 = t1;
    cat(t2, text3);
    CHECK(decode_pos(ctx1, text3, p3), "decode");
    const auto b2 = blob(ctx1);
    CHECK(save(ctx1, dir, t2, st) == b2.size(), "save size");
    CHECK(st.mode == LLAMA_STATE_DIR_APPEND, "mode %d, reason: %s", st.mode, st.reason);
    // only the 10 new rows (plus manifest) may be written: the 86-row state is about 90% kept
    check_incremental(st, "append after image run");
    CHECK(load_equal(ctx2, dir, b2), "append after image run round trip");

    // 2. same tokens, positions of the image run differ from row 21 on: rows 0..20 kept, the rest rewritten
    printf("  same tokens, positions diverge at row 21\n");
    const auto b3 = fresh(t1, p1);
    clear(ctx1);
    const auto p3alt = img_positions(20, 36, 20); // 0..19, 20 x36, 21..40
    CHECK(decode_pos(ctx1, t1, p3alt), "decode");
    const auto b4 = blob(ctx1);
    CHECK(b4 != b3, "test setup: the two states must differ");
    CHECK(save(ctx1, dir, t1, st) == b4.size(), "save size");
    CHECK(st.mode == LLAMA_STATE_DIR_APPEND, "mode %d, reason: %s", st.mode, st.reason);
    CHECK(load_equal(ctx2, dir, b4), "diverging positions round trip");

    // 3. an edit in the middle of the conversation: token 30 changed, the 29 rows before it are kept
    printf("  edit at token 30\n");
    auto edited = t1;
    edited[30] = (edited[30] + 1) % n_vocab;
    fresh(t1, p1);
    clear(ctx1);
    CHECK(decode_pos(ctx1, edited, p1), "decode");
    const auto b5 = blob(ctx1);
    CHECK(save(ctx1, dir, edited, st) == b5.size(), "save size");
    CHECK(st.mode == LLAMA_STATE_DIR_TRUNCATE_APPEND, "mode %d, reason: %s", st.mode, st.reason);
    CHECK(load_equal(ctx2, dir, b5), "edit in the middle round trip");

    // 4. a damaged image-run folder: an older manifest version, and a manifest cut short with a valid checksum
    printf("  older manifest version, cut manifest\n");
    fresh(t1, p1);
    manifest_edit(dir + "/manifest", [](std::vector<char> & m) {
        const uint32_t v = 1;
        memcpy(m.data() + 4, &v, sizeof(v));
    });
    clear(ctx2);
    CHECK(llama_state_seq_load_dir(ctx2, 0, dir.c_str(), 0) == 0, "version 1 manifest must not load");
    clear(ctx1);
    CHECK(decode_pos(ctx1, t2, [&] { auto p = p1; p.insert(p.end(), p3.begin(), p3.end()); return p; }()), "decode");
    const auto b6 = blob(ctx1);
    CHECK(save(ctx1, dir, t2, st) == b6.size(), "save size");
    CHECK(st.mode == LLAMA_STATE_DIR_FULL && st.reason[0], "older version must be a full rewrite, mode %d", st.mode);
    CHECK(load_equal(ctx2, dir, b6), "version 1 fallback round trip");

    manifest_edit(dir + "/manifest", [](std::vector<char> & m) { m.resize(m.size() * 2 / 3); });
    clear(ctx2);
    CHECK(llama_state_seq_load_dir(ctx2, 0, dir.c_str(), 0) == 0, "cut manifest must not load");

    std::filesystem::remove_all(dir);
    llama_free(ctx1);
    llama_free(ctx2);
    llama_model_free(model);
}

// A media position is reported as a NULL token: two different images of the same size share the placeholder, the
// position and the ext, so none of the three bounds tells them apart. A prefix that runs through one of them proves
// nothing about the rows below it, so the shared prefix has to stop at the placeholder - in the same place, and no
// further, as a token that simply differs. The rows before it are still kept.
static void test_media_placeholder(const std::string & path) {
    printf("model %s: media placeholder\n", path.c_str());

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model, "cannot load model");
    if (!model) {
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 512;
    cp.n_batch   = 512;
    cp.n_ubatch  = 512;
    cp.n_seq_max = 1;
    llama_context * ctx1 = llama_init_from_model(model, cp);
    CHECK(ctx1, "cannot create context");

    const std::string dir = (std::filesystem::temp_directory_path() / ("test-state-dir-ph-" + std::to_string(getpid()))).string();
    std::filesystem::remove_all(dir);

    std::mt19937 rng(7);
    const auto head = rand_tokens(rng, 8, n_vocab);
    const auto tail = rand_tokens(rng, 8, n_vocab);

    // what the caller reports: text, a media position in the middle, then more text
    std::vector<llama_token> reported = head;
    reported[5] = LLAMA_TOKEN_NULL;
    reported.insert(reported.end(), tail.begin(), tail.end());

    // and the same list with a text token at that place instead, one that differs from the saved one
    std::vector<llama_token> reported_text = reported;
    reported_text[5] = (reported[5] + 1) % n_vocab;
    CHECK(reported_text[5] != head[5], "the control token must differ from the saved one");

    std::vector<llama_token> toks = head;
    toks.insert(toks.end(), tail.begin(), tail.end());

    llama_state_dir_stats st;

    CHECK(decode(ctx1, toks, 0), "decode");
    CHECK(save(ctx1, dir, reported, st) > 0, "first save");
    CHECK(st.mode == LLAMA_STATE_DIR_FULL, "the first save is full");

    // the same prompt again: the shared prefix ends at the placeholder, so the rows before it are kept and the rest
    // is written again
    clear(ctx1);
    CHECK(decode(ctx1, toks, 0), "decode");
    CHECK(save(ctx1, dir, reported, st) > 0, "save with the placeholder");
    CHECK(st.mode != LLAMA_STATE_DIR_FULL, "the rows before the placeholder were not kept (%s)", st.reason);
    const size_t written_ph = st.bytes_written;

    // the control: a token at that place that differs stops the prefix in the same spot, so the two saves have to
    // write the same amount. Without the placeholder rule the prefix runs past the NULL and more rows are kept.
    clear(ctx1);
    CHECK(decode(ctx1, toks, 0), "decode");
    CHECK(save(ctx1, dir, reported_text, st) > 0, "save with a differing token");
    CHECK(st.bytes_written == written_ph,
            "a placeholder stopped the prefix in a different place than a differing token: %zu bytes written vs %zu",
            st.bytes_written, written_ph);

    std::filesystem::remove_all(dir);
    llama_free(ctx1);
    llama_model_free(model);
}

// A load that fails after the cells are in the sequence index but before their data is committed has to leave the
// sequence empty: the next decode would otherwise read whatever those tensors happen to hold. The manifest is made
// to claim one byte more than the state holds, which is the check that fires just after the cells are inserted.
static void test_failed_load_empties_the_seq(const std::string & path) {
    printf("model %s: failed load empties the sequence\n", path.c_str());

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model, "cannot load model");
    if (!model) {
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 512;
    cp.n_batch   = 512;
    cp.n_ubatch  = 512;
    cp.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx, "cannot create context");

    const std::string dir = (std::filesystem::temp_directory_path() / ("test-state-dir-fl-" + std::to_string(getpid()))).string();
    std::filesystem::remove_all(dir);

    std::mt19937 rng(11);
    const auto t = rand_tokens(rng, 20, n_vocab);
    CHECK(decode(ctx, t, 0), "decode");

    llama_state_dir_stats st;
    CHECK(save(ctx, dir, t, st) > 0, "save");

    // one op more than the state holds: the load reads the state, finds a byte short of what the manifest promises
    // and fails after the cells are already in the index
    const std::string manifest = dir + "/manifest";
    manifest_edit(manifest, [](std::vector<char> & m) {
        // the ops are the last thing in the manifest: a count, then 21 bytes each. Find the count by checking that
        // what follows it is exactly the ops.
        // an op is kind u8, seg u32, off u64, size u64 - 21 bytes, and the ops are the last thing in the manifest
        for (size_t p = 0; p + 8 <= m.size(); ++p) {
            uint64_t n = 0;
            memcpy(&n, m.data() + p, sizeof(n));
            if (n == 0 || p + 8 + n * 21 != m.size()) {
                continue;
            }
            // One more op, a header op of a single byte at offset 0. A header op is the only kind that does not
            // have to be accounted for against a segment file, so the manifest still parses; it just makes the
            // manifest promise one byte the state does not hold.
            std::vector<char> extra(21, 0);
            extra[0] = 0; // OP_HDR
            uint64_t one = 1;
            memcpy(extra.data() + 13, &one, sizeof(one)); // the op's size field: kind 1, seg 4, off 8, size 8
            n += 1;
            memcpy(m.data() + p, &n, sizeof(n));
            m.insert(m.end(), extra.begin(), extra.end());
            return;
        }
        CHECK(false, "no ops table found in the manifest");
    });

    CHECK(llama_state_seq_load_dir(ctx, 0, dir.c_str(), 0) == 0, "a manifest that over-promises must fail");

    const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
    CHECK(pos_max == -1, "the sequence is left holding cells whose data was never committed (pos_max = %d)", (int) pos_max);

    std::filesystem::remove_all(dir);
    llama_free(ctx);
    llama_model_free(model);
}

int main(int argc, char ** argv) {
    // the tests compare every kept row; LLAMA_STATE_DIR_SAMPLED=1 keeps production's 8-row check instead, which is the
    // configuration where the keep rule alone decides whether a folder loads back right (see test_swa_wrap)
    if (!getenv("LLAMA_STATE_DIR_SAMPLED")) {
#ifdef _WIN32
        _putenv_s("LLAMA_STATE_DIR_EXHAUSTIVE_CHECK", "1");
#else
        setenv("LLAMA_STATE_DIR_EXHAUSTIVE_CHECK", "1", 1);
#endif
    }
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [...]\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            fputs(text, stderr);
        }
    }, nullptr);
    for (int i = 1; i < argc; ++i) {
        test_swa_wrap(argv[i]);
        test_media_placeholder(argv[i]);
        test_failed_load_empties_the_seq(argv[i]);
        test_repeated_positions(argv[i]);
        test_model(argv[i], false);
        test_model(argv[i], true);
        for (bool unified : {false, true}) {
            test_multi_seq(argv[i], false, unified);
            test_multi_seq(argv[i], true,  unified);
        }
    }
    llama_backend_free();
    printf("%s (%d failures)\n", n_fail ? "FAILED" : "OK", n_fail);
    return n_fail ? 1 : 0;
}
