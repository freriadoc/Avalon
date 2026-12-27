#pragma once

// The drafts of a step as a tree, grown best first from DFlash2's lattice: a place's candidates have a score behind every
// candidate of the place before, so any path has a probability. The drafts only decide how many tokens a step yields.
//
// Derived from QEngine's DraftTree (src/models/glimmer/drafter_tree.h, commit aaaec5e; MIT, Copyright (c) 2026 Krzysztof
// Jagus, licenses/LICENSE-qengine): its scale of the scores (0.7, fitted on replies), its cap (0.98), its order of the rows
// (the first chain, then the branches in the order taken). Without its noise of the draw to come and its copies.

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct common_draft_tree {
    // lattice: n_places rows of `stride` floats: K token ids, then K scores for each of the K candidates of the place before
    // (place 0: the first K scores). At most n_nodes drafts in n_branches chains.
    // tokens: the drafts, a parent before its children; parents: the index of each one's parent in tokens, -1: the last token
    static void build(const float * lattice, size_t stride, int K, int n_places, int n_nodes, int n_branches,
            std::vector<llama_token> & tokens, std::vector<int32_t> & parents, float gain = 0.0f) {
        common_draft_tree t(lattice, stride, K, n_places, n_branches);
        t.open(-1);
        t.pick();
        while ((int) t.nodes.size() < n_nodes && t.best >= 0) {
            t.take();
        }
        // past 15 drafts, 8 more only where the tokens expected of them (the sum of their probabilities) reach gain: sizes 15, 23 and 31
        for (size_t n = 15; gain > 0.0f && n < t.nodes.size(); n += 8) {
            float sum = 0.0f;
            for (size_t i = n; i < std::min(n + 8, t.nodes.size()); ++i) {
                sum += t.nodes[i].p;
            }
            if (sum < gain) {
                t.nodes.resize(n);
            }
        }
        t.rows(tokens, parents);
    }

private:
    common_draft_tree(const float * lattice, size_t stride, int K, int n_places, int n_branches)
        : lattice(lattice), stride(stride), K(K), n_places(n_places), left(n_branches) {}

    struct node { int parent, depth, cand; float p; };   // p: the probability that the text takes this path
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

    void open(int n) {
        kids k { n, n < 0 ? 0 : nodes[n].depth + 1, 0, n < 0 ? 1.0f : nodes[n].p, std::vector<float>(K), std::vector<int>(K) };
        if (k.depth >= n_places) {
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
        nodes.push_back({ k.node, k.depth, i, k.p * k.q[i] });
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
                tokens.push_back((llama_token) lattice[nodes[i].depth * stride + nodes[i].cand]);
            }
        };
        chain(first[0]);
        for (int i : start) {
            chain(i);
        }
    }
};
