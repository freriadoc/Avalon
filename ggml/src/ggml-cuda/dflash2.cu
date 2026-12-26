// dflash2.cu - the DFlash2 drafter on the GPU (Qwen3.8-Flash-Next's, Qwen4-35B-A3B's), one HIP / CUDA graph a round. Ported from Strata (MIT
// License, Copyright (c) 2026 Niko1221 and the Strata contributors, https://github.com/Niko1221/Strata,
// engine/src/core/dflash2.cpp and engine/include/strata/core/dflash2.hpp at d46f5f2, 24 Nov. 2026), trimmed to one drafter
// on one card: no ring log or stash, no batch slots, no forked branch, no profile.
//
//   context  taps (5 x N a committed row; N 2560 Flash-Next, 2048 Qwen4) -> fc (5N -> N) -> hidden_norm -> per layer K (norm + rope) and V -> ring
//            slot pos % 2064 (the 2048 window and slack), tagged (epoch << 32 | pos)
//   block    8 rows: the anchor's embedding, the mask's x 7; per layer rms -> dynamic 2-tap conv -> q, k, v -> q/k norm + rope ->
//            attention over the ring + the block's own keys -> o -> conv + residual -> rms -> conv -> gate/up -> swiglu -> down
//            -> conv + residual
//   selector final norm -> head over the draft vocabulary (rows 1..7) -> top-16 -> the selector's walk -> 7 drafts, their p
//
// The ring holds committed rows only (a window's accepted rows come with the next round), the block's keys stay out of it:
// a rejected draft leaves nothing to roll back. One graph a context-row count n = 1..8 holds the context update and the block.
// Changes from Strata: the head is the target's Q8_0 rows of the draft vocabulary, tiled and run by the drafter's own GEMM
// (Strata: its native MMVQ on the target's head); the block's embeddings (the anchor's row, the mask's) come from the host
// through mapped memory (Strata: a gather from the target's table on the device).
#include "dflash2-strata.cuh"

#include <chrono>

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-value"   // (the copies and frees whose status, as in Strata, is not checked)
#endif
#include "dflash2.cuh"

bool ggml_cuda_head_prune_planar_ptr(const void * data);

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels;

__global__ void df2_copy_i32_kernel(const int32_t * __restrict__ src, int32_t * __restrict__ dst, int n) {
    const int i = threadIdx.x;
    if (i < n) {
        dst[i] = ((const volatile int32_t *) src)[i];
    }
}

__global__ void df2_copy_f32_kernel(const float * __restrict__ src, float * __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        dst[i] = ((const volatile float *) src)[i];
    }
}

__global__ void df2_gather_rows_kernel(const uint8_t * __restrict__ src, int64_t row_bytes, const int32_t * __restrict__ ids, int64_t n,
                                       uint8_t * __restrict__ dst) {
    const int64_t r = blockIdx.x;
    if (r >= n) {
        return;
    }
    const uint8_t * s = src + (int64_t) ids[r] * row_bytes;
    uint8_t * d = dst + r * row_bytes;
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) {
        d[i] = s[i];
    }
}

// inverse of hp_to_planes (head-prune.cuh): gather selected rows of a planar LM head back into Q8_0 blocks
__global__ void df2_gather_planar_rows_kernel(const uint8_t * __restrict__ src, int64_t row_bytes, int ng,
                                              const int32_t * __restrict__ ids, int64_t n, uint8_t * __restrict__ dst) {
    const int64_t r = blockIdx.x;
    if (r >= n) {
        return;
    }
    const uint8_t * rp = src + (int64_t) ids[r] * row_bytes;
    uint8_t * dq = dst + r * row_bytes;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        const uint8_t * h  = rp + (size_t) g * 16;
        const uint8_t * l  = rp + (size_t) (ng + g) * 16;
        const uint8_t * sc = rp + (size_t) ng * 32 + (size_t) g * 2;
        uint8_t * b = dq + (size_t) g * 34;
        b[0] = sc[0];
        b[1] = sc[1];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                const int uh = h[4 * c + bb];
                const int ul = l[4 * c + bb];
                b[2 + 8 * c + bb]     = (uint8_t) (int8_t) (16 * ((uh & 15) - 8) + (ul & 15));
                b[2 + 8 * c + 4 + bb] = (uint8_t) (int8_t) (16 * ((uh >> 4) - 8) + (ul >> 4));
            }
        }
    }
}

bool mapped(size_t bytes, void ** h, void ** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) {
        return false;
    }
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

} // namespace

struct ggml_cuda_dflash2 {
    static constexpr int kRows   = 8;
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kRing   = 2064;

    struct Tensor { std::string name, dtype; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };

    int device = -1;
    cudaStream_t cs = nullptr;
    std::vector<Tensor> tensors;
    uint8_t * blob = nullptr;
    uint64_t vram = 0;
    bool q4 = false;
    int N = 2560, L = 5, NH = 32, NKV = 8, HD = 128, I = 7680, window = 2048, group = 16, rank = 256, mask_token = 0;
    float theta = 10000.0f, eps = 1e-6f;
    std::vector<int> taps;
    bool causal = false;   // the block's rows see the block's earlier keys only (Qwen4's drafter: is_causal)
    int conv_stride() const { return 4 * (N / group); }   // two convolutions of two taps each (Flash-Next: 640)

    // the head: the draft vocabulary's rows of the target's Q8_0 head, tiled
    uint8_t * dhead = nullptr;
    int64_t n_dvocab = 0;
    int32_t * dvocab = nullptr;
    bool bound = false;

    int32_t * d_meta = nullptr;   // [0..7] context positions, [8..15] block positions, [16] anchor, [17] anchor position, [18] epoch
    int32_t * h_meta = nullptr, * m_meta = nullptr;
    float * h_embd = nullptr, * m_embd = nullptr;   // mapped [8][N]: the block's embeddings (row 0 the anchor's, rows 1..7 the mask's)
    int32_t * h_out = nullptr;
    int32_t * out_tok = nullptr;
    float * out_prob = nullptr;
    float * kring[8] = {}, * vring[8] = {};
    float * rt_ctx = nullptr, * rt_blk = nullptr;
    double * rope_inv = nullptr;
    uint8_t * xqp = nullptr; float * xdp = nullptr;
    // the fused GEMM + elementwise launches (df2_gemm_conv_quant, df2_gemm_qkv_norm_rope, df2_gemm_kv_ring): LLAMA_DFLASH_FUSE
    // bits, 1 akp / mkp + conv, 2 q / k / v + norm / rope, 8 the context's k / v + ring (default 11; 0: off); a fused launch
    // reads xqp and writes xqp2 (other blocks still read xqp); fcnt: their unit counters ([0, 256) the block's, [256, 512) the context's)
    int fmask = 0;
    uint8_t * xqp2 = nullptr; float * xdp2 = nullptr;
    uint32_t * fcnt = nullptr;
    uint8_t * xqc = nullptr; float * xdc = nullptr;
    float * fcy = nullptr, * kc = nullptr, * vc = nullptr;
    float * h = nullptr, * xn = nullptr, * dyn = nullptr, * q = nullptr, * qn = nullptr, * k = nullptr, * v = nullptr, * kblk = nullptr;
    float * o = nullptr, * gate = nullptr, * up = nullptr, * mlp = nullptr, * part = nullptr, * fn = nullptr;
    float * logits = nullptr, * topval = nullptr, * hsel = nullptr;
    int32_t * toptok = nullptr;
    uint32_t * topscratch = nullptr;
    float * landing = nullptr;    // [8][taps x N]: the round's context rows (the graphs are captured on it)
    float * ctx_taps = nullptr;   // [64][taps x N]: a prompt's rows, a chunk at a time
    int32_t * ctx_pos = nullptr;  // [64]: their positions
    int64_t * tag = nullptr;
    int32_t epoch = 0;
    cudaGraphExec_t exec[kRows + 1] = {};
    int ndraft = kDrafts;
    int64_t rounds = 0;
    // DIAGNOSTIC (ggml_backend_cuda_dflash2_debug_rows): an eager round's residual stream [stage][8][N], stage 0 the
    // block's embeddings, 1..L after each layer, L + 1 the final norm
    float * dbg = nullptr;
    bool    dbg_on = false;
    void dbg_save(int stage, const float * src) {
        if (dbg_on && dbg) {
            cudaMemcpyAsync(dbg + (size_t) stage * kRows * N, src, (size_t) kRows * N * 4, cudaMemcpyDeviceToDevice, cs);
        }
    }

    const Tensor & find(const std::string & name) const {
        for (const auto & t : tensors) {
            if (t.name == name) {
                return t;
            }
        }
        throw std::runtime_error("dflash2: the pack has no " + name);
    }
    const float * f32(const std::string & name) const { return reinterpret_cast<const float *>(blob + find(name).off); }

    void gemm(std::initializer_list<const char *> names, std::initializer_list<float *> outs, int ncols, const uint8_t * xq, const float * xd) {
        Df2Mat mats[3];
        int n = 0, n_in = 0;
        auto it = outs.begin();
        for (const char * name : names) {
            const Tensor & t = find(name);
            mats[n] = Df2Mat{ blob + t.off, *it++, (int) t.rows, t.dtype == "q4_0" };
            if (n == 0) {
                n_in = (int) t.cols;
            }
            ++n;
        }
        df2_gemm(mats, n, xq, xd, n_in, ncols, cs);
    }

    ~ggml_cuda_dflash2() {
        if (device < 0) {
            return;
        }
        cudaSetDevice(device);
        if (cs) {
            cudaStreamSynchronize(cs);
        }
        for (auto & e : exec) {
            if (e) {
                cudaGraphExecDestroy(e);
            }
        }
        auto fr = [](void * p) { if (p) { cudaFree(p); } };
        fr(blob); fr(dhead); fr(dvocab); fr(d_meta); fr(rt_ctx); fr(rope_inv); fr(xqp); fr(xdp); fr(xqc); fr(xdc); fr(xqp2); fr(xdp2); fr(fcnt);
        for (int l = 0; l < 8; ++l) { fr(kring[l]); fr(vring[l]); }
        fr(fcy); fr(kc); fr(vc); fr(h); fr(xn); fr(dyn); fr(q); fr(qn); fr(k); fr(v); fr(kblk); fr(o); fr(gate); fr(up); fr(mlp);
        fr(part); fr(fn); fr(logits); fr(topval); fr(hsel); fr(toptok); fr(topscratch); fr(landing); fr(ctx_taps); fr(ctx_pos); fr(tag);
        if (h_meta) { cudaFreeHost(h_meta); }
        if (h_embd) { cudaFreeHost(h_embd); }
        if (h_out)  { cudaFreeHost(h_out); }
        if (cs) { cudaStreamDestroy(cs); }
    }

    bool load(const std::string & path, int dev, std::string & err) {
        device = dev;
        cudaSetDevice(device);
        std::FILE * f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "dflash2: cannot open " + path; return false; }
        struct Closer { std::FILE * f; ~Closer() { std::fclose(f); } } closer{ f };
        uint32_t hdr[3];
        if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "dflash2: " + path + " is not a DF2P v1 pack"; return false; }
        std::string index(hdr[2], ' ');
        if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
        const long data_off = 12 + (long) hdr[2];
        uint64_t total = 0;
        for (size_t i = 0; i < index.size();) {
            const size_t j = index.find('\n', i);
            if (j == std::string::npos) {
                break;
            }
            const std::string line = index.substr(i, j - i);
            i = j + 1;
            char a[256], b[64], c[256];
            long long v1, v2, v3, v4;
            if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
                const std::string key = b;
                if (key == "hidden") N = std::atoi(c);
                else if (key == "layers") L = std::atoi(c);
                else if (key == "heads") NH = std::atoi(c);
                else if (key == "kv_heads") NKV = std::atoi(c);
                else if (key == "head_dim") HD = std::atoi(c);
                else if (key == "inter") I = std::atoi(c);
                else if (key == "window") window = std::atoi(c);
                else if (key == "rope_theta") theta = (float) std::atof(c);
                else if (key == "eps") eps = (float) std::atof(c);
                else if (key == "conv_group") group = std::atoi(c);
                else if (key == "rank") rank = std::atoi(c);
                else if (key == "mask_token") mask_token = std::atoi(c);
                else if (key == "taps") {
                    taps.clear();
                    for (const char * p = c; *p;) {
                        taps.push_back(std::atoi(p));
                        while (*p && *p != ',') ++p;
                        if (*p == ',') ++p;
                    }
                }
            } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
                Tensor t;
                t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
                tensors.push_back(t);
                total = std::max(total, t.off + t.bytes);
            }
        }
        // Strata's geometry check (core/dflash2.cpp, be0c008): 4 query heads a tile, 512-wide GEMM tiles
        if (tensors.empty() || taps.empty() || L < 1 || L > 8 || HD != kDf2Hd || NH < 4 || NH % 4 || NKV < 1 || (NH / 4) % NKV ||
                N < 512 || N > 3072 || N % 512 || I % 512 || group <= 0 || N % group || conv_stride() % 16 || rank != 256 ||
                window + 16 > kRing) {
            err = "dflash2: unsupported DF2P geometry (attention heads, 512-wide GEMM tiles, convolution, window or selector)";
            return false;
        }
        if (cudaMalloc((void **) &blob, total) != cudaSuccess) { err = "dflash2: the pack does not fit in VRAM"; return false; }
        vram += total;
        uint64_t max_bytes = 0;
        for (const auto & t : tensors) {
            max_bytes = std::max(max_bytes, t.bytes);
        }
        std::vector<uint8_t> stage(max_bytes);
        uint8_t * tmp = nullptr;
        if (cudaMalloc((void **) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
        struct TmpFree { uint8_t * p; ~TmpFree() { cudaFree(p); } } tmp_free{ tmp };
        for (const auto & t : tensors) {
#ifdef _WIN32
            _fseeki64(f, (__int64) (data_off + t.off), SEEK_SET);   // no fseeko on Windows (and off_t is 32-bit there)
#else
            fseeko(f, data_off + (off_t) t.off, SEEK_SET);
#endif
            if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "dflash2: the pack is shorter than its index"; return false; }
            if (t.dtype == "q8_0") {
                cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice);
                df2_q8_tile(tmp, blob + t.off, blob + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
            } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {
                cudaMemcpy(blob + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice);
            } else if (t.dtype == "q4_0") {
                cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice);
                df2_q4_tile(tmp, blob + t.off, blob + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
                q4 = true;
            } else {
                cudaMemcpy(blob + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice);
            }
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
        }
        if (ggml_cuda_stream_create(&cs, cudaStreamNonBlocking) != cudaSuccess) { err = "dflash2: stream"; return false; }
        return alloc(err);
    }

    bool alloc(std::string & err) {
        auto dev = [&](auto ** p, size_t n) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            if (cudaMalloc((void **) p, n * sizeof(T)) != cudaSuccess) {
                return false;
            }
            vram += n * sizeof(T);
            return true;
        };
        const size_t B = kRows;
        const size_t tap_n = std::max<size_t>(taps.size(), 1) * (size_t) N;
        bool ok = dev(&d_meta, 32) && dev(&xqp, (size_t) 5 * N * 8 + 4096) && dev(&xdp, (size_t) 5 * N / 32 * 8 + 64) &&
                  dev(&xqc, (size_t) 64 * tap_n + 4096) && dev(&xdc, (size_t) 64 * (tap_n / 32) + 64) && dev(&rt_ctx, (size_t) 64 * 128 + B * 128) &&
                  dev(&rope_inv, 64) && dev(&fcy, 64 * (size_t) N) && dev(&kc, 64 * (size_t) NKV * HD) && dev(&vc, 64 * (size_t) NKV * HD) &&
                  dev(&h, B * N) && dev(&xn, B * N) && dev(&dyn, B * (size_t) conv_stride()) && dev(&q, B * NH * HD) && dev(&qn, B * NH * HD) &&
                  dev(&k, B * NKV * HD) && dev(&v, B * NKV * HD) && dev(&kblk, B * NKV * HD) && dev(&o, B * N) && dev(&gate, B * I) &&
                  dev(&up, B * I) && dev(&mlp, B * N) && dev(&part, (size_t) kDf2MaxChunks * (NH / 4) * 32 * 130) && dev(&fn, B * N) &&
                  dev(&topval, kDrafts * 16) && dev(&toptok, kDrafts * 16) && dev(&hsel, (size_t) kDrafts * rank) &&
                  dev(&topscratch, (size_t) kDrafts * kDf2TopBlocks * kDf2TopK * 2) && dev(&landing, B * tap_n) && dev(&ctx_taps, 64 * tap_n) && dev(&ctx_pos, 64);
        for (int l = 0; ok && l < L; ++l) {
            ok = dev(&kring[l], (size_t) kRing * NKV * HD) && dev(&vring[l], (size_t) kRing * NKV * HD);
        }
        {
            const char * fe = getenv("LLAMA_DFLASH_FUSE");
            fmask = fe && fe[0] ? atoi(fe) : 11;
            if (!df2_fused_supported(N, N, group) || (NH * HD) % 512 != 0 || NH + NKV > 256) {
                fmask = 0;
            }
            if (ok && fmask != 0) {
                ok = dev(&xqp2, (size_t) 5 * N * 8 + 4096) && dev(&xdp2, (size_t) 5 * N / 32 * 8 + 64) && dev(&fcnt, 512);
                if (ok) {
                    cudaMemset(xqp2, 0, (size_t) 5 * N * 8 + 4096);
                    cudaMemset(xdp2, 0, ((size_t) 5 * N / 32 * 8 + 64) * 4);
                    cudaMemset(fcnt, 0, 512 * 4);
                }
            }
        }
        if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
        void * hd = nullptr, * dd = nullptr;
        if (!mapped(32 * 4, &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
        h_meta = (int32_t *) hd; m_meta = (int32_t *) dd;
        if (!mapped((size_t) B * N * 4, &hd, &dd)) { err = "dflash2: mapped embeddings"; return false; }
        h_embd = (float *) hd; m_embd = (float *) dd;
        if (!mapped(64 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
        h_out = (int32_t *) hd; out_tok = (int32_t *) dd; out_prob = (float *) dd + 16;
        rt_blk = rt_ctx + B * 128;   // a round's table: rows 0..7 its context rows, 8..15 its block's (one launch)
        cudaMemset(rt_ctx, 0, ((size_t) 64 * 128 + B * 128) * 4);
        df2_rope_inv(theta, rope_inv, nullptr);
        if (cudaMalloc((void **) &tag, (size_t) kRing * 8) != cudaSuccess) { err = "dflash2: ring tags"; return false; }
        vram += (uint64_t) kRing * 8;
        cudaMemset(tag, 0xff, (size_t) kRing * 8);
        cudaMemset(xqp, 0, (size_t) 5 * N * 8 + 4096);
        cudaMemset(xdp, 0, ((size_t) 5 * N / 32 * 8 + 64) * 4);
        for (int l = 0; l < L; ++l) {
            cudaMemset(kring[l], 0, (size_t) kRing * NKV * HD * 4);
            cudaMemset(vring[l], 0, (size_t) kRing * NKV * HD * 4);
        }
        return cudaDeviceSynchronize() == cudaSuccess;
    }

    // the target's head (Q8_0 rows on the device) restricted to the draft vocabulary `ids` (target token ids), tiled for df2_gemm;
    // the mask token's embedding row (host, N floats)
    bool bind(const void * head_w, int64_t row_bytes, const int32_t * ids, int64_t n, const float * mask_embd, std::string & err) {
        cudaSetDevice(device);
        if (row_bytes != (int64_t) N / 32 * 34) { err = "dflash2: the target's head is not Q8_0 rows of the drafter's width"; return false; }
        if (n % 16 != 0 || (n + kDf2TopBlocks - 1) / kDf2TopBlocks > 4096) { err = "dflash2: the draft vocabulary's size does not suit the head"; return false; }
        n_dvocab = n;
        uint8_t * rows = nullptr;
        if (cudaMalloc((void **) &dvocab, (size_t) n * 4) != cudaSuccess || cudaMalloc((void **) &rows, (size_t) n * row_bytes) != cudaSuccess ||
            cudaMalloc((void **) &dhead, (size_t) n * row_bytes) != cudaSuccess) {
            if (rows) { cudaFree(rows); }
            err = "dflash2: the draft head does not fit";
            return false;
        }
        cudaMemcpy(dvocab, ids, (size_t) n * 4, cudaMemcpyHostToDevice);
        if (ggml_cuda_head_prune_planar_ptr(head_w)) {
            df2_gather_planar_rows_kernel<<<(unsigned) n, 256>>>((const uint8_t *) head_w, row_bytes, N / 32, dvocab, n, rows);
        } else {
            df2_gather_rows_kernel<<<(unsigned) n, 256>>>((const uint8_t *) head_w, row_bytes, dvocab, n, rows);
        }
        df2_q8_tile(rows, dhead, dhead + (uint64_t) n * N, N, n * N / 32, nullptr);
        const bool ok = cudaDeviceSynchronize() == cudaSuccess;
        cudaFree(rows);
        if (!ok) { err = "dflash2: the draft head's gather failed"; return false; }
        vram += (uint64_t) n * row_bytes + (uint64_t) n * 4;
        if (cudaMalloc((void **) &logits, (size_t) kDrafts * (size_t) n * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
        vram += (uint64_t) kDrafts * (uint64_t) n * 4;
        for (int r = 1; r < kRows; ++r) {
            std::memcpy(h_embd + (size_t) r * N, mask_embd, (size_t) N * 4);
        }
        bound = true;
        return true;
    }

    Df2Mat mat(const std::string & name, float * out) const {
        const Tensor & t = find(name);
        return Df2Mat{ blob + t.off, out, (int) t.rows, t.dtype == "q4_0" };
    }

    void record_kv(int n, const uint8_t * xq, const float * xd, const int32_t * pos, const float * rt) {
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            if ((fmask & 8) && n <= 8) {
                df2_gemm_kv_ring(mat(p + "self_attn.k_proj.weight", kc), mat(p + "self_attn.v_proj.weight", vc), xq, xd, N, n,
                                 f32(p + "self_attn.k_norm.weight"), pos, rt, kring[l], vring[l], kRing, eps, tag, d_meta + 18, fcnt + 256, cs);
                continue;
            }
            gemm({ (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() }, { kc, vc }, n, xq, xd);
            df2_kv_ring(kc, vc, f32(p + "self_attn.k_norm.weight"), pos, rt, kring[l], vring[l], kRing, n, NKV, eps, cs, tag, d_meta + 18);
        }
    }

    // n rows of taps (device [n][taps x N]) at the positions d_meta[0..n) (rope table rt_ctx already made)
    void record_context(const float * t, int n) {
        const int tap_n = (int) taps.size() * N;
        df2_quant_rows(t, tap_n, n, xqc, xdc, cs);
        gemm({ "fc.weight" }, { fcy }, n, xqc, xdc);
        df2_rms_quant(fcy, f32("hidden_norm.weight"), nullptr, n, N, eps, xqc, xdc, cs);
        record_kv(n, xqc, xdc, d_meta + 0, rt_ctx);
    }

    void record_block() {
        const int B = kRows;
        df2_copy_f32_kernel<<<40, 256, 0, cs>>>(m_embd, h, B * N);
        dbg_save(0, h);
        df2_rms_quant(h, f32("layers.0.input_layernorm.weight"), xn, B, N, eps, xqp, xdp, cs);
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float * base_a = f32(p + "attention_conv.base_kernel");
            const float * base_m = f32(p + "mlp_conv.base_kernel");
            // fused: the convolution's output to xqp2 (its GEMM reads xqp), read by the q / k / v GEMM
            uint8_t * cq = xqp; float * cd = xdp;
            if (fmask & 1) {
                df2_gemm_conv_quant(mat(p + "attention_conv.kernel_projection.weight", dyn), xqp, xdp, N, xn, base_a, N, group, xqp2, xdp2, cs);
                cq = xqp2; cd = xdp2;
            } else {
                gemm({ (p + "attention_conv.kernel_projection.weight").c_str() }, { dyn }, B, xqp, xdp);
                df2_conv_quant(xn, dyn, conv_stride(), base_a, B, N, group, xqp, xdp, cs);
            }
            if (fmask & 2) {
                df2_gemm_qkv_norm_rope(mat(p + "self_attn.q_proj.weight", q), mat(p + "self_attn.k_proj.weight", k), mat(p + "self_attn.v_proj.weight", v),
                                       cq, cd, N, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk, qn, kblk, eps, fcnt, cs);
            } else {
                gemm({ (p + "self_attn.q_proj.weight").c_str(), (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() },
                     { q, k, v }, B, cq, cd);
                df2_norm_rope_qk(q, k, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk, qn, kblk, B, NH, NKV, eps, cs);
            }
            df2_attention(qn, kring[l], vring[l], kblk, v, d_meta + 17, kRing, window, NH, NKV, part, xqp, xdp, cs, tag, d_meta + 18, causal);
            gemm({ (p + "self_attn.o_proj.weight").c_str() }, { o }, B, xqp, xdp);
            df2_conv_rms_quant(o, dyn + conv_stride() / 2, conv_stride(), base_a + 2 * N, h, f32(p + "post_attention_layernorm.weight"), xn, B, N, group, eps, xqp, xdp, cs);
            if (fmask & 1) {
                df2_gemm_conv_quant(mat(p + "mlp_conv.kernel_projection.weight", dyn), xqp, xdp, N, xn, base_m, N, group, xqp2, xdp2, cs);
                gemm({ (p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str() }, { gate, up }, B, xqp2, xdp2);
            } else {
                gemm({ (p + "mlp_conv.kernel_projection.weight").c_str() }, { dyn }, B, xqp, xdp);
                df2_conv_quant(xn, dyn, conv_stride(), base_m, B, N, group, xqp, xdp, cs);
                gemm({ (p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str() }, { gate, up }, B, xqp, xdp);
            }
            df2_swiglu_quant(gate, up, B, I, xqp, xdp, cs);
            gemm({ (p + "mlp.down_proj.weight").c_str() }, { mlp }, B, xqp, xdp);
            const std::string next_gamma = l + 1 < L ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            df2_conv_rms_quant(mlp, dyn + conv_stride() / 2, conv_stride(), base_m + 2 * N, h, f32(next_gamma), l + 1 < L ? xn : fn, B, N, group, eps, xqp, xdp, cs);
            dbg_save(l + 1, h);
        }
        dbg_save(L + 1, fn);
        // rows 1..ndraft: the head (the drafter's GEMM on the tiled draft-vocabulary rows), the top-16, the selector
        df2_quant_rows(fn + N, N, ndraft, xqp, xdp, cs);
        {
            Df2Mat m{ dhead, logits, (int) n_dvocab, false };
            df2_gemm(&m, 1, xqp, xdp, N, ndraft, cs);
        }
        df2_topk(logits, (int) n_dvocab, dvocab, ndraft, topscratch, topval, toptok, cs);
        gemm({ "candidate_selector.hidden_projection.weight" }, { hsel }, ndraft, xqp, xdp);
        const Tensor & pc = find("candidate_selector.predecessor_codebook");
        df2_select(hsel, topval, toptok, reinterpret_cast<const uint16_t *>(blob + pc.off),
                   reinterpret_cast<const uint16_t *>(blob + find("candidate_selector.successor_codebook").off), rank, ndraft, d_meta + 16,
                   out_tok, out_prob, cs, pc.dtype == "q4_0");
    }

    bool capture(int n, std::string & err) {
        if (exec[n]) {
            return true;
        }
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture"; return false; }
        bool ok = true;
        try {
            df2_copy_i32_kernel<<<1, 32, 0, cs>>>(m_meta, d_meta, 32);
            df2_rope_table_inv(d_meta, 16, rope_inv, rt_ctx, cs);   // the context rows' (0..7) and the block rows' (8..15) tables
            record_context(landing, n);
            record_block();
        } catch (const std::exception & e) {
            err = e.what();
            ok = false;
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) { cudaGraphDestroy(graph); }
            return false;
        }
        #if defined(GGML_USE_HIP)
        const cudaError_t ie = cudaGraphInstantiate(&exec[n], graph, nullptr, nullptr, 0);
#else
        const cudaError_t ie = cudaGraphInstantiate(&exec[n], graph, 0);
#endif
        if (ce != cudaSuccess || ie != cudaSuccess) {
            if (graph) { cudaGraphDestroy(graph); }
            err = std::string("dflash2: capture: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec[n], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    // the rope table of the context rows in a context() chunk: rt_ctx's first 64 rows (a round's graph uses rows 0..7 and its
    // block table at +64 rows: rt_blk)
    bool context_chunk(const float * t, int n, int64_t pos0, std::string & err) {
        for (int i = 0; i < n; ++i) {
            h_meta[i] = 0;
        }
        h_meta[18] = epoch;
        std::vector<int32_t> pos(n);
        for (int i = 0; i < n; ++i) {
            pos[i] = (int32_t) (pos0 + i);
        }
        try {
            // the positions in d_meta's slots 0..7 are a round's: a chunk's own in ctx_pos
            int32_t * dpos = ctx_pos;
            cudaMemcpyAsync(dpos, pos.data(), (size_t) n * 4, cudaMemcpyHostToDevice, cs);
            df2_copy_i32_kernel<<<1, 32, 0, cs>>>(m_meta, d_meta, 32);
            df2_rope_table_inv(dpos, n, rope_inv, rt_ctx, cs);
            const int tap_n = (int) taps.size() * N;
            df2_quant_rows(t, tap_n, n, xqc, xdc, cs);
            gemm({ "fc.weight" }, { fcy }, n, xqc, xdc);
            df2_rms_quant(fcy, f32("hidden_norm.weight"), nullptr, n, N, eps, xqc, xdc, cs);
            record_kv(n, xqc, xdc, dpos, rt_ctx);
        } catch (const std::exception & e) {
            err = e.what();
            return false;
        }
        if (cudaStreamSynchronize(cs) != cudaSuccess) { err = std::string("dflash2 context: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        return true;
    }
};

// ---- C API (ggml_backend_reg_get_proc_address: "ggml_backend_cuda_dflash2_*")

ggml_cuda_dflash2 * ggml_backend_cuda_dflash2_init(int device, const char * pack, const void * head_w, int64_t head_row_bytes,
                                                   const int32_t * vocab, int64_t n_vocab, const float * mask_embd, int causal, char * err, size_t err_len) {
    auto * d = new ggml_cuda_dflash2();
    d->causal = causal != 0;
    std::string e;
    if (!d->load(pack, device, e) || !d->bind(head_w, head_row_bytes, vocab, n_vocab, mask_embd, e)) {
        if (err && err_len) {
            std::snprintf(err, err_len, "%s", e.c_str());
        }
        delete d;
        return nullptr;
    }
    std::fprintf(stderr, "dflash2: the drafter on the GPU (Strata's round): %lld-token head, %.0f MiB of VRAM, %s weights, taps",
                 (long long) n_vocab, (double) d->vram / 1048576.0, d->q4 ? "Q4_0" : "Q8_0");
    for (int t : d->taps) {
        std::fprintf(stderr, " %d", t);
    }
    std::fprintf(stderr, ", mask %d\n", d->mask_token);
    return d;
}

void ggml_backend_cuda_dflash2_free(ggml_cuda_dflash2 * d) {
    delete d;
}

// the pack's tap layers (target layer inputs, in order) and the mask token
int ggml_backend_cuda_dflash2_taps(const ggml_cuda_dflash2 * d, int32_t * layers, int max) {
    const int n = std::min<int>((int) d->taps.size(), max);
    for (int i = 0; i < n; ++i) {
        layers[i] = d->taps[i];
    }
    return n;
}

int32_t ggml_backend_cuda_dflash2_mask_token(const ggml_cuda_dflash2 * d) {
    return d->mask_token;
}

// a new request: every ring slot stale
void ggml_backend_cuda_dflash2_reset(ggml_cuda_dflash2 * d) {
    ++d->epoch;
}

// the most drafts a round makes (1..7): the head, the top-k and the selector run for that many rows
void ggml_backend_cuda_dflash2_set_max_drafts(ggml_cuda_dflash2 * d, int n) {
    n = std::max(1, std::min(n, (int) ggml_cuda_dflash2::kDrafts));
    if (n == d->ndraft) {
        return;
    }
    cudaSetDevice(d->device);
    cudaStreamSynchronize(d->cs);
    for (auto & e : d->exec) {
        if (e) {
            cudaGraphExecDestroy(e);
            e = nullptr;
        }
    }
    d->ndraft = n;
}

// committed context rows without a draft (a prompt): host taps [n][taps x N] at positions pos0 ...
bool ggml_backend_cuda_dflash2_context_host(ggml_cuda_dflash2 * d, const float * taps_host, int64_t n, int64_t pos0) {
    cudaSetDevice(d->device);
    const size_t tap_n = d->taps.size() * (size_t) d->N;
    std::string err;
    // DIAGNOSTIC LLAMA_DFLASH_NAT_TIMING=1: the call's duration, the drafter's stream synchronized at its end
    static const bool tm = getenv("LLAMA_DFLASH_NAT_TIMING") && atoi(getenv("LLAMA_DFLASH_NAT_TIMING")) != 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t r0 = 0; r0 < n; r0 += 64) {
        const int m = (int) std::min<int64_t>(64, n - r0);
        cudaMemcpyAsync(d->ctx_taps, taps_host + (size_t) r0 * tap_n, (size_t) m * tap_n * 4, cudaMemcpyHostToDevice, d->cs);
        if (!d->context_chunk(d->ctx_taps, m, pos0 + r0, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
    }
    if (tm) {
        const double t_launch = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        cudaStreamSynchronize(d->cs);
        const double t_all = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "dflash2 timing: context_host %lld rows: launched %.1f ms, done %.1f ms\n", (long long) n, t_launch, t_all);
    }
    return true;
}

// one round: n_new committed rows (1..8) at positions pos0 ..., then the block for `anchor` (at pos0 + n_new, its embedding row
// anchor_embd, host). The rows' taps: `layers` (n_layers device tensors of [N] floats a row, row stride N), their rows row0 ...,
// or taps_host [n_new][taps x N] when layers is null. Writes ndraft drafts and their probabilities
bool ggml_backend_cuda_dflash2_draft(ggml_cuda_dflash2 * d, const float * const * layers, int n_layers, int64_t row0, const float * taps_host,
                                     int n_new, int64_t pos0, int32_t anchor, const float * anchor_embd, int32_t * drafts, float * probs) {
    if (!d->bound || n_new < 1 || n_new > ggml_cuda_dflash2::kRows) {
        return false;
    }
    cudaSetDevice(d->device);
    const int N = d->N;
    const size_t tap_n = d->taps.size() * (size_t) N;
    if (layers) {
        if (n_layers != (int) d->taps.size()) {
            return false;
        }
        for (int t = 0; t < n_layers; ++t) {
            cudaMemcpy2DAsync(d->landing + (size_t) t * N, tap_n * 4, layers[t] + (size_t) row0 * N, (size_t) N * 4, (size_t) N * 4, (size_t) n_new,
                              cudaMemcpyDeviceToDevice, d->cs);
        }
    } else {
        cudaMemcpyAsync(d->landing, taps_host, (size_t) n_new * tap_n * 4, cudaMemcpyHostToDevice, d->cs);
    }
    std::string err;
    if (!d->exec[n_new]) {
        for (int i = 0; i < 8; ++i) {
            d->h_meta[i] = (int32_t) (pos0 + i);
        }
        if (!d->capture(n_new, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
    }
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < 8; ++i) {
        d->h_meta[i]     = (int32_t) (pos0 + std::min(i, n_new - 1));
        d->h_meta[8 + i] = (int32_t) (s + i);
    }
    d->h_meta[16] = anchor;
    d->h_meta[17] = (int32_t) s;
    d->h_meta[18] = d->epoch;
    std::memcpy(d->h_embd, anchor_embd, (size_t) N * 4);
    for (int i = 0; i < ggml_cuda_dflash2::kDrafts; ++i) {
        ((volatile int32_t *) d->h_out)[i] = -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    static const bool dbg_env = getenv("LLAMA_DFLASH_NAT_DBG") && atoi(getenv("LLAMA_DFLASH_NAT_DBG")) != 0;
    if (dbg_env) {
        // the same round without its graph, the residual stream copied at each stage
        if (!d->dbg) {
            cudaMalloc((void **) &d->dbg, (size_t) (d->L + 2) * ggml_cuda_dflash2::kRows * N * 4);
        }
        d->dbg_on = true;
        df2_copy_i32_kernel<<<1, 32, 0, d->cs>>>(d->m_meta, d->d_meta, 32);
        df2_rope_table_inv(d->d_meta, 16, d->rope_inv, d->rt_ctx, d->cs);
        d->record_context(d->landing, n_new);
        d->record_block();
        d->dbg_on = false;
        if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
            return false;
        }
    } else {
        // DIAGNOSTIC LLAMA_DFLASH_ROUND_TIMING=1: the round's graph on the GPU (events around its launch), mean every 200 rounds
        static const bool rt = getenv("LLAMA_DFLASH_ROUND_TIMING") && atoi(getenv("LLAMA_DFLASH_ROUND_TIMING")) != 0;
        static cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (rt && !ev0) {
            cudaEventCreateWithFlags(&ev0, 0);
            cudaEventCreateWithFlags(&ev1, 0);
        }
        if (rt) {
            cudaEventRecord(ev0, d->cs);
        }
        if (cudaGraphLaunch(d->exec[n_new], d->cs) != cudaSuccess) {
            std::fprintf(stderr, "dflash2 draft: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        if (rt) {
            cudaEventRecord(ev1, d->cs);
        }
        if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
            std::fprintf(stderr, "dflash2 draft: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        if (rt) {
            static double sum = 0.0;
            static int64_t cnt = 0;
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            sum += ms;
            if (++cnt % 200 == 0) {
                std::fprintf(stderr, "dflash2 round timing: %lld rounds, %.4f ms a round on the GPU (fuse %d)\n", (long long) cnt, sum / cnt, d->fmask);
            }
        }
    }
    // DIAGNOSTIC LLAMA_DFLASH_FUSE_CHECK=1: the round again without its graph, unfused then fused (the context rows' ring
    // slots rewritten by each, the fused last as the graph left them), the final norm rows and the top-16 compared bit for bit
    static const bool fchk = getenv("LLAMA_DFLASH_FUSE_CHECK") && atoi(getenv("LLAMA_DFLASH_FUSE_CHECK")) != 0;
    if (fchk && d->fmask != 0) {
        const size_t nf = (size_t) ggml_cuda_dflash2::kRows * N, nt = (size_t) d->ndraft * 16;
        std::vector<float> fn[2], tv[2];
        std::vector<int32_t> tt[2];
        const int keep = d->fmask;
        for (int pass = 0; pass < 2; ++pass) {
            d->fmask = pass == 0 ? 0 : keep;
            df2_copy_i32_kernel<<<1, 32, 0, d->cs>>>(d->m_meta, d->d_meta, 32);
            df2_rope_table_inv(d->d_meta, 16, d->rope_inv, d->rt_ctx, d->cs);
            d->record_context(d->landing, n_new);
            d->record_block();
            fn[pass].resize(nf); tv[pass].resize(nt); tt[pass].resize(nt);
            cudaMemcpyAsync(fn[pass].data(), d->fn, nf * 4, cudaMemcpyDeviceToHost, d->cs);
            cudaMemcpyAsync(tv[pass].data(), d->topval, nt * 4, cudaMemcpyDeviceToHost, d->cs);
            cudaMemcpyAsync(tt[pass].data(), d->toptok, nt * 4, cudaMemcpyDeviceToHost, d->cs);
            cudaStreamSynchronize(d->cs);
        }
        d->fmask = keep;
        static int64_t n_chk = 0, n_fn_diff = 0, n_top_diff = 0;
        double maxrel = 0.0;
        size_t nd = 0;
        for (size_t i = 0; i < nf; ++i) {
            if (memcmp(&fn[0][i], &fn[1][i], 4) != 0) {
                nd++;
                maxrel = std::max(maxrel, (double) fabsf(fn[0][i] - fn[1][i]) / std::max(1e-6, (double) fabsf(fn[0][i])));
            }
        }
        n_chk++;
        n_fn_diff += nd != 0;
        n_top_diff += memcmp(tt[0].data(), tt[1].data(), nt * 4) != 0 || memcmp(tv[0].data(), tv[1].data(), nt * 4) != 0;
        if (nd != 0 || n_chk % 50 == 0) {
            std::fprintf(stderr, "dflash2 fuse check: round %lld, %zu of %zu final-norm values differ (max rel %.3g); rounds with a "
                         "difference: final norm %lld, top-16 %lld of %lld\n", (long long) n_chk, nd, nf, maxrel, (long long) n_fn_diff,
                         (long long) n_top_diff, (long long) n_chk);
        }
    }
    for (int i = 0; i < ggml_cuda_dflash2::kDrafts; ++i) {
        const bool made = i < d->ndraft;
        drafts[i] = made ? ((volatile int32_t *) d->h_out)[i] : 0;
        probs[i]  = made ? ((volatile float *) d->h_out)[16 + i] : 0.0f;
    }
    d->rounds++;
    return true;
}

// diagnostic: the last round's top-16 candidates (target ids) and their logits, rows 0..ndraft-1 (drafts 1..)
int ggml_backend_cuda_dflash2_debug_top(ggml_cuda_dflash2 * d, int32_t * tok, float * val) {
    cudaSetDevice(d->device);
    cudaStreamSynchronize(d->cs);
    cudaMemcpy(tok, d->toptok, (size_t) d->ndraft * 16 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(val, d->topval, (size_t) d->ndraft * 16 * 4, cudaMemcpyDeviceToHost);
    return d->ndraft;
}

// diagnostic: an eager round's (LLAMA_DFLASH_NAT_DBG=1) residual stream at stage s (0 embeddings, 1..L after each layer,
// L + 1 the final norm): out [8][N]; false without one
bool ggml_backend_cuda_dflash2_debug_rows(ggml_cuda_dflash2 * d, int stage, float * out) {
    if (!d->dbg || stage < 0 || stage > d->L + 1) {
        return false;
    }
    cudaSetDevice(d->device);
    cudaMemcpy(out, d->dbg + (size_t) stage * ggml_cuda_dflash2::kRows * d->N, (size_t) ggml_cuda_dflash2::kRows * d->N * 4, cudaMemcpyDeviceToHost);
    return true;
}
