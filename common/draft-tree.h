#pragma once

// The drafts of a step as a tree, grown best first from DFlash2's lattice: a place's candidates have a score behind every
// candidate of the place before, so any path has a probability. The drafts only decide how many tokens a step yields.
//
// Derived from QEngine's DraftTree (src/models/glimmer/drafter_tree.h, commit aaaec5e; MIT, Copyright (c) 2026 Krzysztof
// Jagus, licenses/LICENSE-qengine): its scale of the scores (0.7, fitted on replies), its cap (0.98), its order of the rows
// (the first chain, then the branches in the order taken), its copies behind the last place. Without its noise of the draw to
// come. common_draft_copy: its lkb::Hist (src/common/lookup_host.h, same license).

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

// a text whose ends of G tokens are chained by hash, newest first
struct common_draft_text {
    common_draft_text(int G, int bits) : G(G), bits(bits), head(1u << bits, -1) {}

    const int G, bits;
    std::vector<llama_token> text;
    std::vector<int32_t> prev, head;   // prev: of the ends that are indexed, all but the last token

    uint32_t bucket(const llama_token * end) const {   // of the G tokens up to end
        uint64_t h = 0x9e3779b97f4a7c15ull;
        for (const llama_token * p = end - G + 1; p <= end; ++p) {
            h = (h ^ (uint32_t) *p) * 0xff51afd7ed558ccdull;
            h ^= h >> 29;
        }
        return (uint32_t) (h >> (64 - bits));
    }

    void add(const llama_token * tokens, size_t n) {
        text.insert(text.end(), tokens, tokens + n);
        for (int j = (int) prev.size(); j + 1 < (int) text.size(); ++j) {
            prev.push_back(-1);
            if (j >= G - 1) {
                int32_t & h = head[bucket(&text[j])];
                prev[j] = h;
                h = j;
            }
        }
    }

    void cut(size_t n) {   // the newest ends leave their chains first
        for (int j = (int) prev.size() - 1; j >= 0 && j + 1 >= (int) n; --j) {
            if (j >= G - 1) {
                head[bucket(&text[j])] = prev[j];
            }
            prev.pop_back();
        }
        text.resize(std::min(n, text.size()));
    }

    // the longest match (32 tokens at most, the newest of equals) of the end of t, longer than best: its last token's place in end
    void find(const std::vector<llama_token> & t, int & best, int & end) const {
        const int n = (int) t.size();
        for (int j = n > G ? head[bucket(&t[n - 1])] : -1, c = 0; j >= 0 && c < 64 && best < 32; j = prev[j], ++c) {
            int len = 0;
            while (len < 32 && j >= len && len < n && text[j - len] == t[n - 1 - len]) {
                ++len;
            }
            if (len > best) {
                best = len;
                end  = j;
            }
        }
    }
};

// what would follow if the text went on as it did after the longest earlier occurrence of its end: in the conversation, or in those
// before it (QEngine's FLASH_CORPUS, which keeps the replies written last)
struct common_draft_copy {
    // tokens behind the longest earlier match (16 to 32 tokens) of the end of prompt + last, at most n_most; empty: no match, or
    // fewer than 8 tokens behind it. Shorter matches are chance in a new text: a longer step now and then, and its graph to capture
    // again (+0.7 % of time on 48 texts, 3090)
    const std::vector<llama_token> & look(const std::vector<llama_token> & prompt, llama_token last, int n_most) {
        // what is left of the text of the call before: all of it as a rule, less when a reply was cut or another one starts
        // The last 64 tokens tell: a wrong guess costs a bad copy, reading the whole text 0.1 ms a step at 250k tokens
        const auto & text = now.text;
        const size_t old = text.size(), tail = std::min<size_t>(old, 64);
        const bool on = prompt.size() >= old && std::equal(text.end() - tail, text.end(), prompt.begin() + (old - tail));
        const size_t same = on ? old : std::mismatch(text.begin(), text.begin() + std::min(old, prompt.size()), prompt.begin()).first - text.begin();
        if (old - same >= 32) {
            keep(same);
        }
        now.cut(same);
        now.add(prompt.data() + same, prompt.size() - same);
        now.add(&last, 1);
        const int n = (int) text.size();
        follow(same == old ? (int) old : n);
        out.clear();
        int best = 0, end = -1;
        now.find(text, best, end);
        const int near = best;
        before.find(text, best, end);
        const auto & from = best > near ? before.text : text;
        const int n_from = (int) from.size();
        if (best >= 16 && n_from - 1 - end >= 8) {
            out.assign(from.begin() + end + 1, from.begin() + std::min(n_from, end + 1 + n_most));
            out.erase(std::find(out.begin(), out.end(), LLAMA_TOKEN_NULL), out.end());
            if ((int) out.size() < std::min(8, n_most)) {
                out.clear();
            }
        }
        return out;
    }

    // the text has been the copy for 64 tokens: it goes on nearly always, the drafter's pass can wait until it leaves it. Not
    // again in a reply that has left one: in an edit such a guess is wrong one time in seven (QEngine's rule and figures)
    bool recites() const { return run >= 64 && !left; }
    void begin() { run = 0; left = false; }

private:
    static constexpr size_t MOST = 1u << 20;   // tokens of the conversations before this one, 9 MB at most (LLAMA_DRAFT_CORPUS=0: none)
    int  run  = 0;      // tokens that were the copy, up to now
    bool left = false;

    common_draft_text now = { 4, 16 }, before = { 8, 18 };
    std::vector<llama_token> out;

    void keep(size_t from) {   // the end of the text, about to be replaced by another one
        static const bool on = !getenv("LLAMA_DRAFT_CORPUS") || atoi(getenv("LLAMA_DRAFT_CORPUS")) != 0;
        if (!on) {
            return;
        }
        from = std::max(from, now.text.size() - std::min(now.text.size(), MOST/2));
        const size_t n = now.text.size() - from;
        if (before.text.size() + n + 1 > MOST) {   // the older half goes
            std::vector<llama_token> last(before.text.end() - std::min(before.text.size(), MOST/2 - 1), before.text.end());
            before.cut(0);
            before.add(last.data(), last.size());
        }
        const llama_token none = LLAMA_TOKEN_NULL;
        before.add(now.text.data() + from, n);
        before.add(&none, 1);
    }

    void follow(int old) {   // text from old on: is it what the last copy said?
        const auto & text = now.text;
        const int a = (int) text.size() - old;
        int same = 0;
        while (same < std::min(a, (int) out.size()) && text[old + same] == out[same]) {
            ++same;
        }
        const bool all = same > 0 && (same == a || (same == (int) out.size() && a == same + 1));   // a step's last token may lie behind the copy
        left |= !all && run + same >= 32;
        run   = all ? run + a : 0;
    }
};

struct common_draft_tree {
    // lattice: n_places rows of `stride` floats: K token ids, then K scores for each of the K candidates of the place before
    // (place 0: the first K scores). At most n_nodes drafts in n_branches chains.
    // tokens: the drafts, a parent before its children; parents: the index of each one's parent in tokens, -1: the last token
    static void build(const float * lattice, size_t stride, int K, int n_places, int n_nodes, int n_branches,
            std::vector<llama_token> & tokens, std::vector<int32_t> & parents, float gain = 0.0f,
            const std::vector<llama_token> * copy = nullptr, int n_copy = 0, float deep = 0.0f, const float * step = nullptr) {
        common_draft_tree t(lattice, stride, K, n_places, n_branches);
        t.copy = copy;
        t.open(-1);
        t.pick();
        while ((int) t.nodes.size() < n_nodes && t.best >= 0) {
            t.take();
        }
        // copy: the tokens that would follow. The drafter sees them itself, a copied token it doubts is nearly never right: they go
        // on behind its last place, on the path that has been the copy so far, and the tree then holds n_copy drafts
        if (t.copied) {
            while ((int) t.nodes.size() < n_copy && t.best >= 0) {
                t.take();
            }
        }
        // past 15 drafts, 8 more only where the tokens expected of them (the sum of their probabilities) reach gain: sizes 15, 23 and 31
        for (size_t n = 15; gain > 0.0f && !t.copied && n < t.nodes.size(); n += 8) {
            float sum = 0.0f;
            for (size_t i = n; i < std::min(n + 8, t.nodes.size()); ++i) {
                sum += t.nodes[i].p;
            }
            if (sum < gain) {
                t.nodes.resize(n);
            }
        }
        if (deep > 0.0f && !t.copied) {
            t.nodes.resize(t.worth(deep, step));
        }
        t.rows(tokens, parents);
    }

private:
    common_draft_tree(const float * lattice, size_t stride, int K, int n_places, int n_branches)
        : lattice(lattice), stride(stride), K(K), n_places(n_places), left(n_branches) {}

    struct node { int parent, depth, cand; float p; llama_token tok; bool same; };   // p: the probability that the text takes this path; same: it is the copy so far
    struct kids {                                         // the candidates behind a node, by probability
        int node, depth, taken;
        float p;
        std::vector<float> q;
        std::vector<int>   order;
        float next() const { return taken < (int) order.size() ? p * q[order[taken]] : 0.0f; }
    };

    const float * lattice;
    size_t stride;
    int K, n_places, left;
    std::vector<node> nodes;
    std::vector<kids> open_;
    int best = -1;
    const std::vector<llama_token> * copy = nullptr;
    bool copied = false;                                  // a node behind the last place was taken

    // How many of the nodes to keep behind a long history: the most tokens per ms (QEngine's grow_trees), at whole fours of rows. deep: ms of
    // the global layers' attention for one full unit (12 row tiles) over that history. By fours of rows: the rest of the step (QEngine's
    // STEP_PRICE, RTX 3090, with the draft's pass) and the units its plan makes of them (tile_cost, qe/attention_plan.h: the kernel is the same)
    // measured: the rest of the step as this machine makes it, by fours of rows, where the server timed it at load (nullptr: the table)
    size_t worth(float deep, const float * measured) const {
        static constexpr float table[8] = { 20.75f, 20.95f, 21.4f, 21.6f, 22.5f, 22.8f, 23.9f, 23.9f }, unit[8] = { 0.55f, 0.7f, 1.0f, 1.4f, 1.9f, 2.0f, 2.55f, 2.7f };
        const float * step = measured ? measured : table;
        // LLAMA_DFLASH_TREE_RATE: the tokens that the time of a step of 16 rows is worth. A row more must bring its share of them, on an easy step as
        // on a hard one; the best tokens per ms of the step alone (0: that rule) kept too many rows where the text is hard to guess. Imposed texts,
        // RTX 3090, 31 Dec.: 3.3, 4.1, 4.9, 6.2 and 8.2 tried at 14k; 4.9: +0.4 % at 14k, +0.5 to +2.2 % from 42k to 240k, -0.6 % on short texts
        static const float worth_16 = getenv("LLAMA_DFLASH_TREE_RATE") ? (float) atof(getenv("LLAMA_DFLASH_TREE_RATE")) : 4.9f;
        const float rate = worth_16/step[std::clamp((int) (nodes.size() + 1)/4 - 1, 0, 3)];
        size_t keep = nodes.size();
        float e = 1.0f, best_v = 0.0f;
        for (size_t n = 1; n <= nodes.size() && n < 32; ++n) {   // n + 1 rows
            e += nodes[n - 1].p;
            if ((n + 1) % 4 == 0 || n == nodes.size()) {
                const float ms = step[n/4] + deep*unit[n/4];
                const float v  = rate > 0.0f ? e - rate*ms + 100.0f : e/ms;
                if (v > best_v) { best_v = v; keep = n; }
            }
        }
        return keep;
    }

    void open(int n) {
        kids k { n, n < 0 ? 0 : nodes[n].depth + 1, 0, n < 0 ? 1.0f : nodes[n].p, std::vector<float>(K), std::vector<int>(K) };
        if (k.depth >= n_places) {
            if (copy && k.depth < (int) copy->size() && nodes[n].same) {
                k.q.assign(1, 0.985f);
                k.order.assign(1, 0);
                open_.push_back(std::move(k));
            }
            return;
        }
        const float * s = lattice + k.depth * stride + K + (n < 0 ? 0 : (size_t) nodes[n].cand * K);
        float m = -1e38f, sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            k.q[i] = 0.7f * s[i];
            m = std::max(m, k.q[i]);
            k.order[i] = i;
        }
        for (float & x : k.q) { x = std::exp(x - m); sum += x; }
        for (float & x : k.q) { x = std::min(0.98f, x / sum); }
        std::sort(k.order.begin(), k.order.end(), [&](int a, int b) { return k.q[a] > k.q[b] || (k.q[a] == k.q[b] && a < b); });
        open_.push_back(std::move(k));
    }

    void pick() {   // the best node that is not taken, -1: none
        best = -1;
        float b = 0.0f;
        for (int i = 0; i < (int) open_.size(); ++i) {
            if ((!open_[i].taken || left > 0) && open_[i].next() > b) {
                best = i;
                b = open_[i].next();
            }
        }
    }

    void take() {
        kids & k = open_[best];
        const int i = k.order[k.taken++], n = (int) nodes.size();
        left -= k.taken > 1 || n == 0;                    // the first chain, or not the first one behind its parent: a branch
        copied |= k.depth >= n_places;
        const llama_token tok = k.depth < n_places ? (llama_token) lattice[k.depth * stride + i] : (*copy)[k.depth];
        const bool same = (k.node < 0 || nodes[k.node].same) && copy && k.depth < (int) copy->size() && (*copy)[k.depth] == tok;
        nodes.push_back({ k.node, k.depth, i, k.p * k.q[i], tok, same });
        open(n);
        pick();
    }

    void rows(std::vector<llama_token> & tokens, std::vector<int32_t> & parents) const {
        tokens.clear();
        parents.clear();
        std::vector<int> row(nodes.size()), first(nodes.size() + 1, -1), start;   // first[node + 1]: its first child
        for (int i = 0; i < (int) nodes.size(); ++i) {
            int & f = first[nodes[i].parent + 1];
            if (f < 0) { f = i; } else { start.push_back(i); }
        }
        auto chain = [&](int i) {
            for (; i >= 0; i = first[i + 1]) {
                row[i] = (int) tokens.size();
                parents.push_back(nodes[i].parent < 0 ? -1 : row[nodes[i].parent]);
                tokens.push_back(nodes[i].tok);
            }
        };
        chain(first[0]);
        for (int i : start) {
            chain(i);
        }
    }
};
