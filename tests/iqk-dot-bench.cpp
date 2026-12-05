// IQ4_K / IQ5_K / IQ6_K dot products of ggml-cpu: correctness and timing per row (one thread).
//  1. ggml_vec_dot_iq{4,5,6}_k_q8_K (AVX2) against its _generic version (q8_K activations);
//  2. ggml_vec_dot_iq{4,5,6}_k_q8_0_multi (the hosted experts' kernels) for nc = 1 .. 8 against the dequantized row
//     times the dequantized q8_0 activations (double), and every column against nc = 1 (bit for bit);
//  3. ns per row (n = 2048: gate / up of Qwen4-35B-A3B, 512: its down), IQ3_K and IQ4_XS for comparison.
// Weights: real expert rows (quant-err/blk.7.ffn_gate_exps.f32 + .imat, 2560 per row, truncated to n) when given,
// else random rows with outliers; activations random with per-channel scales and outliers.
//
// build (against build-cpu):
//   clang++ -O2 -std=c++17 -I ggml/include tests/iqk-dot-bench.cpp -L build-cpu/bin -lggml -lggml-base -lggml-cpu \
//       -Wl,-rpath,$PWD/build-cpu/bin -o /tmp/iqk-dot-bench
// ASan + UBSan, the kernels compiled in (they take precedence over the library's):
//   clang -c -O1 -g -fsanitize=address,undefined -march=native -mno-sse4a -std=c11 -D_GNU_SOURCE -DGGML_USE_OPENMP=0 \
//       -I ggml/include -I ggml/src -I ggml/src/ggml-cpu ggml/src/ggml-cpu/quants.c ggml/src/ggml-cpu/arch/x86/quants.c
//   clang++ -O1 -g -fsanitize=address,undefined -std=c++17 -I ggml/include tests/iqk-dot-bench.cpp quants.o \
//       ... (the same libraries)
// run: iqk-dot-bench [~/prefetch-experts/quant-err/blk.7.ffn_gate_exps.f32] [bench]

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" {
typedef void (*vec_dot_t)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
typedef void (*multi_t)(int, float *, const void *, const void * const *, int);
void ggml_vec_dot_iq3_k_q8_K (int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_iq4_xs_q8_K(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_iq4_k_q8_K (int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_iq5_k_q8_K (int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_iq6_k_q8_K (int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_iq4_k_q8_K_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_iq5_k_q8_K_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_iq6_k_q8_K_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_iq3_k_q8_0_multi (int, float *, const void *, const void * const *, int);
void ggml_vec_dot_iq4_xs_q8_0_multi(int, float *, const void *, const void * const *, int);
void ggml_vec_dot_iq4_k_q8_0_multi (int, float *, const void *, const void * const *, int);
void ggml_vec_dot_iq5_k_q8_0_multi (int, float *, const void *, const void * const *, int);
void ggml_vec_dot_iq6_k_q8_0_multi (int, float *, const void *, const void * const *, int);
void quantize_row_q8_K(const float *, void *, int64_t);
void quantize_row_q8_0_gpu(const float *, void *, int64_t);
}

struct kind {
    const char * name;
    ggml_type    type;
    vec_dot_t    dot;
    vec_dot_t    dot_generic;   // null: no generic to compare with
    multi_t      multi;
};

static const kind kinds[] = {
    { "iq3_k",  GGML_TYPE_IQ3_K,  ggml_vec_dot_iq3_k_q8_K,  nullptr,                         ggml_vec_dot_iq3_k_q8_0_multi  },
    { "iq4_xs", GGML_TYPE_IQ4_XS, ggml_vec_dot_iq4_xs_q8_K, nullptr,                         ggml_vec_dot_iq4_xs_q8_0_multi },
    { "iq4_k",  GGML_TYPE_IQ4_K,  ggml_vec_dot_iq4_k_q8_K,  ggml_vec_dot_iq4_k_q8_K_generic, ggml_vec_dot_iq4_k_q8_0_multi  },
    { "iq5_k",  GGML_TYPE_IQ5_K,  ggml_vec_dot_iq5_k_q8_K,  ggml_vec_dot_iq5_k_q8_K_generic, ggml_vec_dot_iq5_k_q8_0_multi  },
    { "iq6_k",  GGML_TYPE_IQ6_K,  ggml_vec_dot_iq6_k_q8_K,  ggml_vec_dot_iq6_k_q8_K_generic, ggml_vec_dot_iq6_k_q8_0_multi  },
};

struct q8_0_block { uint16_t d; int8_t qs[32]; };
static_assert(sizeof(q8_0_block) == 34, "q8_0");

static std::vector<float> read_f32(const std::string & path) {
    std::vector<float> v;
    FILE * fp = fopen(path.c_str(), "rb");
    if (!fp) return v;
    fseek(fp, 0, SEEK_END);
    v.resize(ftell(fp) / sizeof(float));
    fseek(fp, 0, SEEK_SET);
    if (fread(v.data(), sizeof(float), v.size(), fp) != v.size()) v.clear();
    fclose(fp);
    return v;
}

// rows of n weights: real (the first n of each 2560-row, its expert's imatrix) or random
struct weights {
    std::vector<float> w, imat;   // imat: one per row (empty: none)
};
static weights make_weights(const std::vector<float> & real, const std::vector<float> & real_im, int n, int rows, std::mt19937 & rng) {
    weights r;
    r.w.resize((size_t) n * rows);
    if (!real.empty()) {
        const int64_t nrow = (int64_t) real.size() / 2560;
        std::uniform_int_distribution<int64_t> pick(0, nrow - 1);
        r.imat.resize((size_t) n * rows);
        for (int i = 0; i < rows; i++) {
            const int64_t k = pick(rng), e = k / 640;
            memcpy(&r.w[(size_t) i * n], &real[(size_t) k * 2560], n * sizeof(float));
            if (!real_im.empty()) memcpy(&r.imat[(size_t) i * n], &real_im[(size_t) e * 2560], n * sizeof(float));
            else std::fill(r.imat.begin() + (size_t) i * n, r.imat.begin() + (size_t) (i + 1) * n, 1.0f);
        }
        return r;
    }
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (int i = 0; i < rows; i++) {
        const float sr = 0.005f + 0.03f * u(rng);
        for (int j = 0; j < n; j++) {
            float v = sr * g(rng);
            if (u(rng) < 0.002f) v *= 8.0f;   // outliers
            r.w[(size_t) i * n + j] = v;
        }
    }
    return r;
}

static std::vector<float> make_act(int n, int cols, std::mt19937 & rng) {
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<float> ch(n), a((size_t) n * cols);
    for (int j = 0; j < n; j++) ch[j] = u(rng) < 0.01f ? 20.0f * u(rng) : 0.3f + u(rng);   // a few massive channels
    for (int c = 0; c < cols; c++) {
        const float sc = 0.1f + 3.0f * u(rng);
        for (int j = 0; j < n; j++) a[(size_t) c * n + j] = sc * ch[j] * g(rng);
    }
    return a;
}

static float fp16(uint16_t h) {
    return ggml_fp16_to_fp32(h);
}

static bool check(const kind & k, int n, const std::vector<float> & real, const std::vector<float> & real_im, std::mt19937 & rng) {
    const int rows = 192, cols = 8;
    const weights W = make_weights(real, real_im, n, rows, rng);
    const size_t rs = ggml_row_size(k.type, n);
    std::vector<uint8_t> q(rs * rows);
    for (int i = 0; i < rows; i++) {
        ggml_quantize_chunk(k.type, &W.w[(size_t) i * n], q.data() + (size_t) i * rs, 0, 1, n, W.imat.empty() ? nullptr : &W.imat[(size_t) i * n]);
    }
    const auto * tr = ggml_get_type_traits(k.type);
    // the share of blocks of 16 on the shifted grid (iq*_k: extra at offset 2 of each block of 256)
    long ext = 0, nblk = 0;
    if (k.type == GGML_TYPE_IQ4_K || k.type == GGML_TYPE_IQ5_K || k.type == GGML_TYPE_IQ6_K) {
        const size_t bsz = rs / (n / 256);
        for (size_t o = 0; o < q.size(); o += bsz) {
            uint16_t e; memcpy(&e, &q[o + 2], 2);
            ext += __builtin_popcount(e); nblk += 16;
        }
    }
    const std::vector<float> A = make_act(n, cols, rng);
    std::vector<uint8_t> a8k((size_t) cols * ggml_row_size(GGML_TYPE_Q8_K, n)), a80((size_t) cols * (n / 32) * sizeof(q8_0_block));
    const size_t rk = ggml_row_size(GGML_TYPE_Q8_K, n), r0 = (size_t) (n / 32) * sizeof(q8_0_block);
    for (int c = 0; c < cols; c++) {
        quantize_row_q8_K(&A[(size_t) c * n], a8k.data() + c * rk, n);
        quantize_row_q8_0_gpu(&A[(size_t) c * n], a80.data() + c * r0, n);
    }
    // the dequantized q8_0 activations
    std::vector<double> ad((size_t) cols * n);
    for (int c = 0; c < cols; c++) {
        const q8_0_block * b = (const q8_0_block *) (a80.data() + c * r0);
        for (int j = 0; j < n; j++) ad[(size_t) c * n + j] = (double) fp16(b[j / 32].d) * b[j / 32].qs[j % 32];
    }
    std::vector<float> wd(n);
    double e_k = 0, e_m = 0;            // max |diff| / sum |w x|
    long   not_exact = 0, n_m = 0;
    for (int i = 0; i < rows; i++) {
        const void * wr = q.data() + (size_t) i * rs;
        tr->to_float(wr, wd.data(), n);
        // 1. AVX2 against generic, q8_K
        if (k.dot_generic) {
            for (int c = 0; c < cols; c++) {
                float sa, sg;
                k.dot(n, &sa, 0, wr, 0, a8k.data() + c * rk, 0, 1);
                k.dot_generic(n, &sg, 0, wr, 0, a8k.data() + c * rk, 0, 1);
                double mag = 0;
                for (int j = 0; j < n; j++) mag += fabs((double) wd[j] * A[(size_t) c * n + j]);
                e_k = std::max(e_k, fabs((double) sa - sg) / (mag > 0 ? mag : 1));
            }
        }
        // 2. multi q8_0, nc = 1 .. 8, against the dequantized product; each column against nc = 1
        float one[8];
        for (int c = 0; c < cols; c++) {
            const void * y = a80.data() + c * r0;
            k.multi(n, &one[c], wr, &y, 1);
        }
        for (int nc = 1; nc <= cols; nc++) {
            const void * ys[8];
            int idx[8];
            for (int c = 0; c < nc; c++) {
                idx[c] = (c * 3 + nc) % cols;   // other orders than 0, 1, ..
                ys[c] = a80.data() + idx[c] * r0;
            }
            float res[8];
            k.multi(n, res, wr, ys, nc);
            for (int c = 0; c < nc; c++) {
                double ref = 0, mag = 0;
                for (int j = 0; j < n; j++) {
                    ref += (double) wd[j] * ad[(size_t) idx[c] * n + j];
                    mag += fabs((double) wd[j] * ad[(size_t) idx[c] * n + j]);
                }
                e_m = std::max(e_m, fabs(res[c] - ref) / (mag > 0 ? mag : 1));
                not_exact += memcmp(&res[c], &one[idx[c]], sizeof(float)) != 0;
                n_m++;
            }
        }
    }
    const bool ok = e_k < 1e-5 && e_m < 1e-5 && not_exact == 0;
    printf("%-6s n=%4d %s: AVX2 vs generic (q8_K) max err %.2e%s | multi q8_0 nc=1..8 vs dequant max err %.2e, columns != nc=1: %ld / %ld, shifted grid %4.1f %%  %s\n",
           k.name, n, real.empty() ? "random" : "real  ", e_k, k.dot_generic ? "" : " (n/a)", e_m, not_exact, n_m,
           nblk ? 100.0 * ext / nblk : 0.0, ok ? "OK" : "FAIL");
    return ok;
}

static double now_ns() {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void bench(const kind & k, int n, std::mt19937 & rng) {
    // an expert's matrix: 512 rows of 2048 (gate / up) or 2048 rows of 512 (down)
    const int rows = n == 2048 ? 512 : 2048;
    const weights W = make_weights({}, {}, n, rows, rng);
    const size_t rs = ggml_row_size(k.type, n);
    std::vector<uint8_t> q(rs * rows);
    ggml_quantize_chunk(k.type, W.w.data(), q.data(), 0, rows, n, nullptr);
    const std::vector<float> A = make_act(n, 4, rng);
    const size_t rk = ggml_row_size(GGML_TYPE_Q8_K, n), r0 = (size_t) (n / 32) * sizeof(q8_0_block);
    std::vector<uint8_t> a8k(4 * rk), a80(4 * r0);
    for (int c = 0; c < 4; c++) {
        quantize_row_q8_K(&A[(size_t) c * n], a8k.data() + c * rk, n);
        quantize_row_q8_0_gpu(&A[(size_t) c * n], a80.data() + c * r0, n);
    }
    std::vector<float> out((size_t) rows * 4);
    volatile float sink = 0;
    auto time_it = [&](auto && body) {
        double best = 1e30;
        for (int rep = 0; rep < 15; rep++) {
            const int iters = 20;
            const double t0 = now_ns();
            for (int it = 0; it < iters; it++) body();
            best = std::min(best, (now_ns() - t0) / (iters * (double) rows));
        }
        sink = sink + out[0];
        return best;
    };
    const double t_k = time_it([&] {
        for (int i = 0; i < rows; i++) k.dot(n, &out[i], 0, q.data() + (size_t) i * rs, 0, a8k.data(), 0, 1);
    });
    double t_m[3];
    const int ncs[3] = {1, 2, 4};
    for (int m = 0; m < 3; m++) {
        const void * ys[4] = { a80.data(), a80.data() + r0, a80.data() + 2 * r0, a80.data() + 3 * r0 };
        t_m[m] = time_it([&] {
            for (int i = 0; i < rows; i++) k.multi(n, &out[(size_t) i * 4], q.data() + (size_t) i * rs, ys, ncs[m]);
        });
    }
    printf("%-6s n=%4d (%4d rows, %6.1f KiB): q8_K %6.1f ns/row | multi q8_0 nc=1 %6.1f  nc=2 %6.1f (%5.1f /col)  nc=4 %6.1f (%5.1f /col)\n",
           k.name, n, rows, rs * rows / 1024.0, t_k, t_m[0], t_m[1], t_m[1] / 2, t_m[2], t_m[2] / 4);
}

int main(int argc, char ** argv) {
    { ggml_init_params ip = {16 * 1024, nullptr, false}; ggml_free(ggml_init(ip)); }
    ggml_cpu_init();
    std::vector<float> real, real_im;
    bool do_bench = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "bench")) { do_bench = true; continue; }
        real = read_f32(argv[i]);
        std::string p = argv[i];
        real_im = read_f32(p.substr(0, p.size() - 4) + ".imat");
        if (real.empty()) { fprintf(stderr, "cannot read %s\n", argv[i]); return 1; }
    }
    std::mt19937 rng(1234);
    bool ok = true;
    for (const kind & k : kinds) {
        for (int n : {512, 2048, 2560}) {
            ok &= check(k, n, {}, {}, rng);
            if (!real.empty()) ok &= check(k, n, real, real_im, rng);
        }
    }
    printf("%s\n", ok ? "all OK" : "FAILURES");
    if (do_bench) {
        for (int n : {2048, 512}) {
            for (const kind & k : kinds) bench(k, n, rng);
        }
    }
    return ok ? 0 : 1;
}
