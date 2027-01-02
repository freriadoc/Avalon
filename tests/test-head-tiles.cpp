// test-head-tiles: GGML_CUDA_HEAD_TILES, the readers of a head held in tiles get q6_K rows (26 Dec.). A q6_K weight of random blocks, its
// products and reads before and after ggml_backend_cuda_head_tiles_prepare: the tensor, a view at a non zero offset, host reads
// (whole, odd pieces, through the view), host writes through the view, GET_ROWS, a product on the view, graphs run 3 times.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } else { printf("ok:   " __VA_ARGS__); printf("\n"); } } while (0)

int main() {
    const int K = 512, N = 32768, T = 6, V0 = 1600, VN = 1600;
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!be) { printf("no GPU backend\n"); return 2; }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    auto * prepare = (bool (*)(const ggml_tensor *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_head_tiles_prepare");
    if (!prepare) { printf("no ggml_backend_cuda_head_tiles_prepare\n"); return 2; }

    ggml_init_params ip = { 64*ggml_tensor_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(cw, GGML_TYPE_Q6_K, K, N);
    ggml_set_name(w, "output.weight");
    ggml_tensor * x = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, T);
    ggml_tensor * ids = ggml_new_tensor_1d(cw, GGML_TYPE_I32, 5);
    const size_t rb = w->nb[1];
    ggml_tensor * v = ggml_view_2d(cw, w, K, VN, rb, (size_t) V0*rb);
    ggml_set_name(v, "head.view");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, be);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::mt19937 rng(1234);
    const size_t nb = ggml_nbytes(w);
    std::vector<uint8_t> bytes(nb);
    for (size_t b = 0; b < nb / 210; b++) {
        uint8_t * p = bytes.data() + b*210;
        for (int i = 0; i < 208; i++) p[i] = (uint8_t) rng();
        const ggml_fp16_t d = ggml_fp32_to_fp16(1e-3f*(0.5f + (rng() % 1000)/1000.0f));
        memcpy(p + 208, &d, 2);
    }
    ggml_backend_tensor_set(w, bytes.data(), 0, nb);
    std::vector<float> xs(K*T);
    for (float & f : xs) f = (float) ((int) (rng() % 2001) - 1000) / 500.0f;
    ggml_backend_tensor_set(x, xs.data(), 0, xs.size()*sizeof(float));
    const int32_t idv[5] = { 0, 17, V0 + 3, N - 1, 4097 };
    ggml_backend_tensor_set(ids, idv, 0, sizeof(idv));

    ggml_init_params gp = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cg = ggml_init(gp);
    ggml_tensor * y  = ggml_mul_mat(cg, w, x);
    ggml_tensor * yv = ggml_mul_mat(cg, v, x);
    ggml_tensor * gr = ggml_backend_supports_op(be, ggml_get_rows(cg, w, ids)) ? ggml_get_rows(cg, w, ids) : nullptr;
    ggml_cgraph * gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, y);
    ggml_build_forward_expand(gf, yv);
    if (gr) ggml_build_forward_expand(gf, gr);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(ga, gf);

    auto run = [&](std::vector<float> & oy, std::vector<float> & ov, std::vector<float> & og) {
        for (int i = 0; i < 3; i++) {
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); exit(3); }
        }
        oy.resize((size_t) N*T); ov.resize((size_t) VN*T);
        ggml_backend_tensor_get(y, oy.data(), 0, oy.size()*4);
        ggml_backend_tensor_get(yv, ov.data(), 0, ov.size()*4);
        if (gr) { og.resize((size_t) K*5); ggml_backend_tensor_get(gr, og.data(), 0, og.size()*4); }
    };
    auto maxrel = [](const std::vector<float> & a, const std::vector<float> & b) {
        double m = 0, s = 0;
        for (size_t i = 0; i < a.size(); i++) { if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return (double) INFINITY; m = std::fmax(m, std::fabs((double) a[i] - b[i])); s = std::fmax(s, std::fabs((double) a[i])); }
        return m / s;
    };
    // the CPU's product of the same bytes: the reference of both GPU paths
    std::vector<float> yc((size_t) N*T);
    {
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_context * cc = ggml_init(ip);
        ggml_tensor * wc = ggml_new_tensor_2d(cc, GGML_TYPE_Q6_K, K, N);
        ggml_tensor * xc = ggml_new_tensor_2d(cc, GGML_TYPE_F32, K, T);
        ggml_backend_buffer_t bc = ggml_backend_alloc_ctx_tensors(cc, cpu);
        ggml_backend_tensor_set(wc, bytes.data(), 0, nb);
        ggml_backend_tensor_set(xc, xs.data(), 0, xs.size()*sizeof(float));
        ggml_context * cgc = ggml_init(gp);
        ggml_tensor * ycp = ggml_mul_mat(cgc, wc, xc);
        ggml_cgraph * gc = ggml_new_graph(cgc);
        ggml_build_forward_expand(gc, ycp);
        ggml_gallocr_t gac = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        ggml_gallocr_alloc_graph(gac, gc);
        ggml_backend_graph_compute(cpu, gc);
        ggml_backend_tensor_get(ycp, yc.data(), 0, yc.size()*4);
        ggml_gallocr_free(gac); ggml_free(cgc); ggml_backend_buffer_free(bc); ggml_free(cc); ggml_backend_free(cpu);
    }
    std::vector<float> y0, v0, g0, y1, v1, g1, y2, v2, g2;
    run(y0, v0, g0);
    CHECK(maxrel(yc, y0) < 1e-2, "whole product before against the CPU: max |diff| / max |y| = %.2e", maxrel(yc, y0));
    printf("samples: cpu %g %g %g | before %g %g %g\n", yc[0], yc[1], yc[N + 5], y0[0], y0[1], y0[N + 5]);
    bool sub = true;
    for (int t = 0; t < T && sub; t++) sub = memcmp(&v0[(size_t) t*VN], &y0[(size_t) t*N + V0], VN*4) == 0;
    printf("before: the view's product %s the rows %d .. of the whole product (information)\n", sub ? "equals" : "differs in bits from", V0);

    const bool placed = prepare(w);
    printf("prepare: %d (0: the tiles are off or do not apply here; the checks below then test nothing new)\n", (int) placed);

    {
        std::vector<float> xr(xs.size());
        ggml_backend_tensor_get(x, xr.data(), 0, xr.size()*sizeof(float));
        CHECK(memcmp(xr.data(), xs.data(), xr.size()*sizeof(float)) == 0, "the activation beside the weight in its buffer is untouched (offset of x after w: %lld bytes, w %zu bytes)",
            (long long) ((const char *) x->data - (const char *) w->data), nb);
    }
    std::vector<uint8_t> rd(nb);
    ggml_backend_tensor_get(w, rd.data(), 0, nb);
    CHECK(memcmp(rd.data(), bytes.data(), nb) == 0, "whole tensor read by the host = the bytes written");
    ggml_backend_tensor_get(v, rd.data(), 0, (size_t) VN*rb);
    CHECK(memcmp(rd.data(), bytes.data() + (size_t) V0*rb, (size_t) VN*rb) == 0, "view (rows %d .. %d) read by the host = its bytes", V0, V0 + VN - 1);
    bool odd = true;
    for (int i = 0; i < 200; i++) {
        const size_t o = rng() % (nb - 70000), n = 1 + rng() % 69999;
        ggml_backend_tensor_get(w, rd.data(), o, n);
        odd = odd && memcmp(rd.data(), bytes.data() + o, n) == 0;
        const size_t ov_ = rng() % ((size_t) VN*rb - 5000), nv = 1 + rng() % 4999;
        ggml_backend_tensor_get(v, rd.data(), ov_, nv);
        odd = odd && memcmp(rd.data(), bytes.data() + (size_t) V0*rb + ov_, nv) == 0;
    }
    CHECK(odd, "200 odd pieces of the tensor and 200 of the view = their bytes");

    run(y1, v1, g1);
    CHECK(maxrel(yc, y1) < 1e-2, "whole product after against the CPU: max |diff| / max |y| = %.2e (against before: %.2e)", maxrel(yc, y1), maxrel(y0, y1));
    printf("samples: after %g %g %g | view before %g %g, after %g %g\n", y1[0], y1[1], y1[N + 5], v0[0], v0[1], v1[0], v1[1]);
    CHECK(memcmp(v0.data(), v1.data(), v0.size()*4) == 0, "view's product after = before, same bits (max rel %.2e)", maxrel(v0, v1));
    if (gr) CHECK(memcmp(g0.data(), g1.data(), g0.size()*4) == 0, "GET_ROWS after = before, same bits");
    else printf("GET_ROWS of q6_K: not supported by the backend, not tested\n");

    // a write by the host through the view: 37 rows from the view's row 5, then everything read back, products again
    std::vector<uint8_t> nw((size_t) 37*rb);
    for (size_t b = 0; b < nw.size() / 210; b++) {
        for (int i = 0; i < 208; i++) nw[b*210 + i] = (uint8_t) rng();
        memcpy(&nw[b*210 + 208], &bytes[208], 2);
    }
    ggml_backend_tensor_set(v, nw.data(), (size_t) 5*rb, nw.size());
    memcpy(bytes.data() + (size_t) (V0 + 5)*rb, nw.data(), nw.size());
    ggml_backend_tensor_get(w, rd.data(), 0, nb);
    CHECK(memcmp(rd.data(), bytes.data(), nb) == 0, "after a host write through the view: whole tensor = the bytes");
    run(y2, v2, g2);
    bool same_out = true, in_changed = false;
    for (int t = 0; t < T; t++) for (int r = 0; r < N; r++) {
        const bool in = r >= V0 + 5 && r < V0 + 42;
        const float a = y1[(size_t) t*N + r], b = y2[(size_t) t*N + r];
        if (in) in_changed = in_changed || a != b; else same_out = same_out && a == b;
    }
    CHECK(same_out && in_changed, "product after the write: the 37 written rows changed, every other row has the same bits");
    bool vsub = true;
    for (int t = 0; t < T; t++) for (int r = 0; r < VN; r++) {
        vsub = vsub && std::fabs(v2[(size_t) t*VN + r] - y2[(size_t) t*N + V0 + r]) <= 2e-3*std::fabs(y2[(size_t) t*N + V0 + r]) + 1e-3;
    }
    CHECK(vsub, "view's product after the write = the same rows of the whole product (2e-3)");
    // the asynchronous accesses and the copies between buffers: rows, never tiles
    std::fill(rd.begin(), rd.end(), 0);
    ggml_backend_tensor_get_async(be, w, rd.data(), 0, nb);
    ggml_backend_synchronize(be);
    CHECK(memcmp(rd.data(), bytes.data(), nb) == 0, "asynchronous read of the whole tensor = the bytes");
    ggml_backend_tensor_get_async(be, v, rd.data(), (size_t) 3*rb + 7, (size_t) 900*rb);
    ggml_backend_synchronize(be);
    CHECK(memcmp(rd.data(), bytes.data() + (size_t) (V0 + 3)*rb + 7, (size_t) 900*rb) == 0, "asynchronous read of a piece of the view = its bytes");
    std::vector<uint8_t> nw2((size_t) 11*rb);
    for (size_t b = 0; b < nw2.size() / 210; b++) {
        for (int i = 0; i < 208; i++) nw2[b*210 + i] = (uint8_t) rng();
        memcpy(&nw2[b*210 + 208], &bytes[208], 2);
    }
    ggml_backend_tensor_set_async(be, w, nw2.data(), (size_t) 100*rb, nw2.size());
    ggml_backend_synchronize(be);
    memcpy(bytes.data() + (size_t) 100*rb, nw2.data(), nw2.size());
    ggml_backend_tensor_get(w, rd.data(), 0, nb);
    CHECK(memcmp(rd.data(), bytes.data(), nb) == 0, "after an asynchronous write of 11 rows: whole tensor = the bytes");
    {
        std::vector<float> y3, v3, g3;
        run(y3, v3, g3);
        bool out3 = true, in3 = false;
        for (int t = 0; t < T; t++) for (int r = 0; r < N; r++) {
            const bool in = r >= 100 && r < 111;
            const float a = y2[(size_t) t*N + r], b = y3[(size_t) t*N + r];
            if (in) in3 = in3 || a != b; else out3 = out3 && a == b;
        }
        CHECK(out3 && in3, "product after the asynchronous write: the 11 written rows changed, every other row has the same bits");
        // a second tensor in another buffer of the same backend: copies out of the tiles and into them
        ggml_context * c2 = ggml_init(ip);
        ggml_tensor * w2 = ggml_new_tensor_2d(c2, GGML_TYPE_Q6_K, K, N);
        ggml_backend_buffer_t b2 = ggml_backend_alloc_ctx_tensors(c2, be);
        ggml_backend_tensor_copy(w, w2);
        ggml_backend_tensor_get(w2, rd.data(), 0, nb);
        CHECK(memcmp(rd.data(), bytes.data(), nb) == 0, "copy of the tensor into another buffer = the bytes (rows)");
        std::vector<uint8_t> z(nb, 0);
        ggml_backend_tensor_set(w2, z.data(), 0, nb);
        ggml_backend_tensor_copy_async(be, be, w, w2);
        ggml_backend_synchronize(be);
        ggml_backend_tensor_get(w2, rd.data(), 0, nb);
        CHECK(memcmp(rd.data(), bytes.data(), nb) == 0, "asynchronous copy of the tensor into another buffer = the bytes (rows)");
        // back into the tiles: w2 with 9 other rows, copied over w, then w read and multiplied
        ggml_backend_tensor_set(w2, nw2.data(), (size_t) 2000*rb, (size_t) 9*rb);
        memcpy(bytes.data() + (size_t) 2000*rb, nw2.data(), (size_t) 9*rb);
        ggml_backend_tensor_copy(w2, w);
        ggml_backend_tensor_get(w, rd.data(), 0, nb);
        CHECK(memcmp(rd.data(), bytes.data(), nb) == 0, "copy from another buffer over the tensor: whole tensor = the bytes");
        std::vector<float> y4, v4, g4;
        run(y4, v4, g4);
        bool out4 = true, in4 = false;
        for (int t = 0; t < T; t++) for (int r = 0; r < N; r++) {
            const bool in = r >= 2000 && r < 2009;
            const float a = y3[(size_t) t*N + r], b = y4[(size_t) t*N + r];
            if (in) in4 = in4 || a != b; else out4 = out4 && a == b;
        }
        CHECK(out4 && in4, "product after the copy: the 9 copied rows changed, every other row has the same bits");
        ggml_backend_buffer_free(b2); ggml_free(c2);
    }
    printf("%s (%d failed), prepare %d\n", fails ? "HTTEST FAILED" : "HTTEST PASSED", fails, (int) placed);
    return fails != 0;
}
