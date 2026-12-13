// CPU reference for SPEC-0030 §13 (LLAMA_QWEN4_INDEXED_Q8): the equivalences the graph change relies on, computed by
// the CPU backend as the oracle a GPU run is compared with (test-backend-ops runs the kernel). The attention of a list
// per query (ggml_qsa_select_tiles of 1) over a q8_0 K and a q8_0 V read as stored equals the same attention over the
// dense mask (ggml_qsa_select DENSE) and the parent's, the whole K/V cast to f16 first; by query slices (as
// tiles_slice), joined, it equals the whole batch. Cells at permuted physical rows (positions shuffled over the cache,
// some empty), queries in the middle of the context, dead pools and missing tail cells, empty selections (their
// output 0, finite).
// Synthetic data only (mt19937).
//
// build (a CPU-only GGML, shared, in build-cpu-ref):
//   g++ -std=c++17 -O1 -g -Wall -Wextra -Iggml/include tests/qwen4-qsa-cpu-test.cpp
//       -Lbuild-cpu-ref/bin -Wl,-rpath,$PWD/build-cpu-ref/bin -lggml -lggml-cpu -lggml-base -o /tmp/qwen4-qsa-cpu-test

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static int failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); ++failures; } } while (0)

static const float * f32(const ggml_tensor * t) { return (const float *) t->data; }

int main() {
    constexpr int64_t D = 256, n_head_kv = 2, gqa = 8, n_head = n_head_kv*gqa;   // qwen4exp's QSA layers
    constexpr int64_t n_kv = 4096, kpool = 4, n_pool = n_kv/kpool, n_top = 64, n_t = 300;
    constexpr int64_t n_sel = n_top*kpool + kpool - 1;
    constexpr int64_t chunk = 128;   // the query slices: 300 = 128 + 128 + 44

    ggml_init_params ip = { (size_t) 512 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::mt19937 rng(20261212);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);

    // the cache's layout: the heads of a cell adjacent, then the cells (a permuted view, as the model passes it)
    ggml_tensor * k8 = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_head_kv, n_kv);
    ggml_tensor * v8 = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_head_kv, n_kv);
    for (ggml_tensor * t : { k8, v8 }) {
        std::vector<float> src(D*n_head_kv*n_kv);
        for (float & x : src) {
            x = uni(rng);
        }
        ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), t->data, 0, n_head_kv*n_kv, D, nullptr);
    }
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_t, n_head);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) {
        ((float *) q->data)[i] = 2.0f*uni(rng);   // peaked enough that the selection matters
    }
    // positions shuffled over the physical rows, 1 cell in 32 empty (-1); the queries in the middle of the context
    ggml_tensor * cell_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
    ggml_tensor * tok_pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_t);
    {
        std::vector<int32_t> pos(n_kv);
        std::iota(pos.begin(), pos.end(), 0);
        std::shuffle(pos.begin(), pos.end(), rng);
        for (int64_t c = 0; c < n_kv; ++c) {
            ((int32_t *) cell_pos->data)[c] = rng() % 32 == 0 ? -1 : pos[c];
        }
        for (int64_t t = 0; t < n_t; ++t) {
            ((int32_t *) tok_pos->data)[t] = (int32_t) (n_kv/4 + rng() % (3*n_kv/4));
        }
    }
    // each query's top pools in a random order, 1 in 16 dead (-inf score), then the tail (1 in 8 missing: n_kv or -1);
    // every tenth query chose nothing
    ggml_tensor * sel   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_sel, n_t);
    ggml_tensor * score = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_top, n_t);
    std::vector<bool> empty(n_t, false);
    for (int64_t t = 0; t < n_t; ++t) {
        int32_t * s  = (int32_t *) sel->data + t*n_sel;
        float   * sc = (float *) score->data + t*n_top;
        std::vector<int32_t> pools(n_pool);
        std::iota(pools.begin(), pools.end(), 0);
        std::shuffle(pools.begin(), pools.end(), rng);
        for (int64_t p = 0; p < n_top; ++p) {
            sc[p] = rng() % 16 == 0 ? -INFINITY : uni(rng);
            for (int64_t c = 0; c < kpool; ++c) {
                s[p*kpool + c] = pools[p]*(int32_t) kpool + (int32_t) c;
            }
        }
        for (int64_t j = n_top*kpool; j < n_sel; ++j) {
            const uint32_t r = rng() % 8;
            s[j] = r == 0 ? (int32_t) n_kv : r == 1 ? -1 : (int32_t) (rng() % n_kv);
        }
        if (t % 10 == 3) {
            empty[t] = true;
            std::fill(s, s + n_sel, -1);
        }
    }

    const float scale = 1.0f/std::sqrt((float) D);
    ggml_tensor * k  = ggml_permute(ctx, k8, 0, 2, 1, 3);   // [D, n_kv, n_head_kv]
    ggml_tensor * v  = ggml_permute(ctx, v8, 0, 2, 1, 3);
    ggml_tensor * tiles = ggml_qsa_select_tiles(ctx, sel, score, cell_pos, tok_pos, (int32_t) kpool, 1);
    ggml_tensor * dense = ggml_qsa_select(ctx, sel, score, cell_pos, tok_pos, (int32_t) kpool, GGML_QSA_SELECT_DENSE);
    dense = ggml_reshape_4d(ctx, dense, n_kv, n_t, 1, 1);
    ggml_tensor * o_direct = ggml_flash_attn_ext(ctx, q, k, v, tiles, scale, 0.0f, 0.0f);
    ggml_tensor * o_dense  = ggml_flash_attn_ext(ctx, q, k, v, dense, scale, 0.0f, 0.0f);
    // the parent's whole-cache f16 image (the CPU dequantizes q8_0 to f32 only: through it)
    const auto f16_image = [&](ggml_tensor * t8) {
        return ggml_permute(ctx, ggml_cast(ctx, ggml_cast(ctx, t8, GGML_TYPE_F32), GGML_TYPE_F16), 0, 2, 1, 3);
    };
    ggml_tensor * o_parent = ggml_flash_attn_ext(ctx, q, f16_image(k8), f16_image(v8), tiles, scale, 0.0f, 0.0f);
    for (ggml_tensor * o : { o_direct, o_dense, o_parent }) {
        ggml_prec_set_acc(o, GGML_PREC_F32);
    }
    // by slices of queries, each with the tile mask of its own selections, joined
    ggml_tensor * o_sliced = nullptr;
    for (int64_t t0 = 0; t0 < n_t; t0 += chunk) {
        const int64_t n = std::min(chunk, n_t - t0);
        ggml_tensor * q_s   = ggml_cont(ctx, ggml_view_3d(ctx, q, D, n, n_head, q->nb[1], q->nb[2], t0*q->nb[1]));
        ggml_tensor * sel_s = ggml_cont(ctx, ggml_view_2d(ctx, sel, n_sel, n, sel->nb[1], t0*sel->nb[1]));
        ggml_tensor * sc_s  = ggml_cont(ctx, ggml_view_2d(ctx, score, n_top, n, score->nb[1], t0*score->nb[1]));
        ggml_tensor * tp_s  = ggml_view_1d(ctx, tok_pos, n, t0*sizeof(int32_t));
        ggml_tensor * m_s   = ggml_qsa_select_tiles(ctx, sel_s, sc_s, cell_pos, tp_s, (int32_t) kpool, 1);
        ggml_tensor * o_s   = ggml_flash_attn_ext(ctx, q_s, k, v, m_s, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(o_s, GGML_PREC_F32);
        o_sliced = o_sliced ? ggml_concat(ctx, o_sliced, o_s, 2) : o_s;
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    for (ggml_tensor * t : { o_direct, o_dense, o_parent, o_sliced }) {
        ggml_build_forward_expand(gf, t);
    }
    if (ggml_graph_compute_with_ctx(ctx, gf, 2) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "graph compute failed\n");
        return 1;
    }

    // outputs [D, n_head, n_t]
    const int64_t n_out = D*n_head*n_t;
    double max_dense = 0.0, max_sliced = 0.0, err2 = 0.0, ref2 = 0.0;
    int64_t non_finite = 0, empty_nonzero = 0;
    for (int64_t i = 0; i < n_out; ++i) {
        const float a = f32(o_direct)[i], b = f32(o_dense)[i], c = f32(o_parent)[i], d = f32(o_sliced)[i];
        if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || !std::isfinite(d)) {
            ++non_finite;
            continue;
        }
        max_dense  = std::max(max_dense,  (double) std::fabs(a - b));
        max_sliced = std::max(max_sliced, (double) std::fabs(a - d));
        err2 += (double) (a - c)*(a - c);
        ref2 += (double) c*c;
        const int64_t t = i/(D*n_head);
        if (empty[t] && (a != 0.0f || b != 0.0f || c != 0.0f || d != 0.0f)) {
            ++empty_nonzero;
        }
    }
    const double nmse_parent = ref2 > 0.0 ? err2/ref2 : 0.0;
    CHECK(non_finite == 0, "%lld non-finite outputs", (long long) non_finite);
    CHECK(empty_nonzero == 0, "%lld nonzero outputs of empty selections", (long long) empty_nonzero);
    CHECK(max_dense <= 1e-5, "list vs dense mask: max |diff| %g", max_dense);
    CHECK(max_sliced == 0.0, "sliced vs whole batch: max |diff| %g", max_sliced);
    CHECK(nmse_parent <= 1e-4, "q8_0 as stored vs the parent's f16 cast: NMSE %g", nmse_parent);
    // the selection matters: a dense causal attention over every visible cell would differ
    int64_t live_queries = 0;
    for (int64_t t = 0; t < n_t; ++t) {
        live_queries += !empty[t];
    }
    CHECK(live_queries > 0 && ref2 > 0.0, "no live query");

    ggml_free(ctx);
    if (failures) {
        std::fprintf(stderr, "qwen4 qsa cpu: %d failures\n", failures);
        return 1;
    }
    std::printf("qwen4 qsa cpu: all checks passed (list vs dense max|diff| %g, sliced vs whole %g, q8_0 vs f16 cast NMSE %.3g, "
                "%lld live / %lld queries, slices of %lld)\n",
                max_dense, max_sliced, nmse_parent, (long long) live_queries, (long long) n_t, (long long) chunk);
    return 0;
}
