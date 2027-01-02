// A tree of tokens verified in one batch (llama_batch_ext_set_parent) against chains, on a real model:
//   1. a tree that is one chain gives the chain's logits, bit for bit;
//   2. a tree with false branches beside an imposed text: each path gives the logits of that path decoded alone (up to the
//      rounding of another cell layout), and after llama_memory_seq_keep_rows() the text goes on as after the chain.
// usage: test-batch-tree MODEL TEXT [prompt tokens] [steps]
#include "llama.h"
#include "../src/llama-ext.h"
#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

static int n_vocab = 0;

struct row { llama_token tok; int parent; int depth; };   // depth: position after the memory

static std::vector<float> decode(llama_context * ctx, const std::vector<row> & rows, llama_pos p0, bool tree) {
    common_batch b(ctx);
    for (const auto & r : rows) {
        const int32_t i = b.add(r.tok, p0 + r.depth, 0, true);
        if (tree) {
            b.tokens[i].parent = r.parent;
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
        fprintf(stderr, "decode failed\n");
        exit(1);
    }
    std::vector<float> out(rows.size() * (size_t) n_vocab);
    for (size_t i = 0; i < rows.size(); ++i) {
        memcpy(out.data() + i * n_vocab, llama_get_logits_ith(ctx, (int32_t) i), n_vocab * sizeof(float));
    }
    return out;
}

struct diff { double max = 0, sum = 0; int n = 0, top = 0, bits = 0; };

static void add(diff & d, const float * a, const float * b) {
    double m = 0;
    for (int i = 0; i < n_vocab; ++i) {
        m = std::max(m, (double) std::fabs(a[i] - b[i]));
    }
    d.max = std::max(d.max, m);
    d.sum += m;
    d.n++;
    d.top  += std::max_element(a, a + n_vocab) - a == std::max_element(b, b + n_vocab) - b;
    d.bits += memcmp(a, b, n_vocab * sizeof(float)) == 0;
}

static void show(const char * name, const diff & d) {
    printf("%-52s rows %5d  same bits %5d  same top-1 %5d  largest gap: mean %.4f max %.4f\n", name, d.n, d.bits, d.top, d.n ? d.sum / d.n : 0, d.max);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL TEXT [prompt tokens] [steps]\n", argv[0]);
        return 1;
    }
    const int n_prompt = argc > 3 ? atoi(argv[3]) : 600;
    const int n_steps  = argc > 4 ? atoi(argv[4]) : 12;

    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = 2048; cp.n_ubatch = 2048; cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = model ? llama_init_from_model(model, cp) : nullptr;
    if (!ctx) {
        return 1;
    }
    n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(ctx);
    if (!llama_memory_can_tree(mem)) {
        printf("this memory holds no tree: skipped\n");
        return 0;
    }

    std::ifstream f(argv[2]);
    std::stringstream ss;
    ss << f.rdbuf();
    const llama_tokens text = common_tokenize(ctx, ss.str(), true, true);
    if ((int) text.size() < n_prompt + 16 * (n_steps + 1)) {
        fprintf(stderr, "text too short: %zu tokens\n", text.size());
        return 1;
    }

    {
        common_batch b(ctx);
        for (int i = 0; i < n_prompt; ++i) {
            b.add(text[i], i, 0, i == n_prompt - 1);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            return 1;
        }
    }

    std::mt19937 rng(1);
    diff twice, parts, chain, path, branch, wrong, next, cells;
    bool ok = true;
    llama_pos p = n_prompt;

    for (int s = 0; s < n_steps; ++s) {
        // the chain: 16 tokens of the text
        std::vector<row> c;
        for (int i = 0; i < 16; ++i) {
            c.push_back({ text[p + i], i - 1, i });
        }
        const auto ref = decode(ctx, c, p, false);
        llama_memory_seq_rm(mem, 0, p, -1);
        const auto ref2 = decode(ctx, c, p, false);
        llama_memory_seq_rm(mem, 0, p, -1);
        // another cut of the same chain: 5 tokens, then 11
        std::vector<row> c0(c.begin(), c.begin() + 5), c1(c.begin() + 5, c.end());
        for (auto & x : c1) { x.depth -= 5; }
        auto cut = decode(ctx, c0, p, false);
        const auto cut1 = decode(ctx, c1, p + 5, false);
        cut.insert(cut.end(), cut1.begin(), cut1.end());
        llama_memory_seq_rm(mem, 0, p, -1);
        const auto one = decode(ctx, c, p, true);
        const std::vector<int32_t> all = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        ok &= llama_memory_seq_keep_rows(mem, 0, all.data(), 16);
        ok &= llama_memory_seq_pos_max(mem, 0) == p + 15;
        ok &= !llama_memory_seq_keep_rows(mem, 0, all.data(), 16);   // once only
        llama_memory_seq_rm(mem, 0, p, -1);
        for (int i = 0; i < 16; ++i) {
            add(twice, &ref[(size_t) i * n_vocab], &ref2[(size_t) i * n_vocab]);
            add(parts, &ref[(size_t) i * n_vocab], &cut [(size_t) i * n_vocab]);
            add(chain, &ref[(size_t) i * n_vocab], &one [(size_t) i * n_vocab]);
        }

        // the tree: a false first chain of 1 to 5, the text as a branch of it, then false rows anywhere
        std::vector<row> t = { c[0] };
        std::vector<int> good = { 0 };                       // rows of the text's path
        const int fork = rng() % 3;                          // text rows in the first chain
        for (int i = 1; i <= fork; ++i) {
            t.push_back({ text[p + i], (int) t.size() - 1, i });
            good.push_back((int) t.size() - 1);
        }
        const int n_false = 1 + rng() % 5;
        for (int i = 0; i < n_false; ++i) {
            const int par = i == 0 ? good.back() : (int) t.size() - 1;
            t.push_back({ (llama_token) (text[(rng() % n_prompt)]), par, t[par].depth + 1 });
        }
        const int depth = 3 + rng() % 4;
        while ((int) good.size() <= depth) {
            const int d = (int) good.size();
            t.push_back({ text[p + d], good.back(), d });
            good.push_back((int) t.size() - 1);
        }
        while (t.size() < 16) {
            const int par = rng() % t.size();
            t.push_back({ (llama_token) (text[(rng() % n_prompt)]), par, t[par].depth + 1 });
        }
        const auto lt = decode(ctx, t, p, true);
        ok &= llama_memory_seq_keep_rows(mem, 0, good.data(), (int32_t) good.size());
        ok &= llama_memory_seq_pos_max(mem, 0) == p + (int) good.size() - 1;
        for (size_t d = 0; d < good.size(); ++d) {
            add(path, &ref[d * n_vocab], &lt[(size_t) good[d] * n_vocab]);
        }
        // the text goes on after the path kept, against the chain's rows
        const int n_kept = (int) good.size();
        std::vector<row> rest;
        for (int i = n_kept; i < 16; ++i) {
            rest.push_back({ text[p + i], i - n_kept - 1, i - n_kept });
        }
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
        state.resize(llama_state_seq_get_data(ctx, state.data(), state.size(), 0));
        const auto lr = decode(ctx, rest, p + n_kept, false);
        // the rounding of the cells' order alone: the same K and V put back without the holes, then the same chain
        llama_memory_seq_rm(mem, 0, -1, -1);
        ok &= llama_state_seq_set_data(ctx, state.data(), state.size(), 0) == state.size();
        const auto lh = decode(ctx, rest, p + n_kept, false);
        for (size_t i = 0; i < rest.size(); ++i) {
            add(cells, &lr[i * n_vocab], &lh[i * n_vocab]);
        }
        for (int i = n_kept; i < 16; ++i) {
            add(next, &ref[(size_t) i * n_vocab], &lr[(size_t) (i - n_kept) * n_vocab]);
        }
        // every false row against its own path decoded alone
        for (size_t i = 0; i < t.size() && s < 4; ++i) {
            if (std::find(good.begin(), good.end(), (int) i) != good.end()) {
                continue;
            }
            std::vector<row> own;
            for (int q = (int) i; q >= 0; q = t[q].parent) {
                own.insert(own.begin(), t[q]);
            }
            llama_memory_seq_rm(mem, 0, p, -1);
            const auto lo = decode(ctx, own, p, false);
            add(branch, &lo[(own.size() - 1) * n_vocab], &lt[i * n_vocab]);
            add(wrong,  &ref[(own.size() - 1) * n_vocab], &lt[i * n_vocab]);   // what a wrong path costs
        }
        // on along the text
        llama_memory_seq_rm(mem, 0, p, -1);
        decode(ctx, c, p, false);
        p += 16;
    }

    show("the chain decoded twice", twice);
    show("the chain in two batches (5 + 11)", parts);
    show("a tree of one chain, against the chain", chain);
    show("the text's path in a tree, against the chain", path);
    show("the text after the path kept, against the chain", next);
    show("the same K and V in another order of the cells", cells);
    show("a false row, against its path decoded alone", branch);
    show("(scale: a false row against the text's row)", wrong);
    ok &= chain.bits >= twice.bits;
    printf("%s\n", ok ? "OK" : "FAIL");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
