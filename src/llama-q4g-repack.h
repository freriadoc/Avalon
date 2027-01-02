#pragma once

// q4_K -> q4_g at load (LLAMA_Q4K_AS_Q4G=1): a q4_K block whose 8 sub-block scales are all 1 and whose 8 mins are
// equal is a q4_g block (one scale and one min per 256 weights, ggml-common.h), d = d and m = dmin * min, the min
// exact in fp32 (11 + 6 bits), with the same dequantized values (dequantize_row_q4_K: d1 = d * 1, m1 = dmin * min).
// quantize_block: a q4_g block from floats, for the layers of a draft (LLAMA_DRAFT_AS_Q4G).
// Header-only so that the loader and tests/test-q4g-repack.cpp share it.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace llama_q4g {

constexpr int QK = 256;

struct block_q4_K_raw {   // ggml-common.h block_q4_K
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[QK/2];
};
static_assert(sizeof(block_q4_K_raw) == 144, "q4_K block");

struct block_q4_g_raw {   // ggml-common.h block_q4_g
    float   d;
    float   m;
    uint8_t qs[QK/2];
};
static_assert(sizeof(block_q4_g_raw) == 136, "q4_g block");

// ggml-quants.c get_scale_min_k4
inline void scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j    ] >> 6) << 4);
    }
}

// whether every block is of the form above
inline bool repackable(const void * src, int64_t nblocks) {
    const block_q4_K_raw * x = (const block_q4_K_raw *) src;
    for (int64_t i = 0; i < nblocks; ++i) {
        uint8_t sc0, m0;
        scale_min_k4(0, x[i].scales, sc0, m0);
        if (sc0 != 1) {
            return false;
        }
        for (int j = 1; j < 8; ++j) {
            uint8_t sc, m;
            scale_min_k4(j, x[i].scales, sc, m);
            if (sc != 1 || m != m0) {
                return false;
            }
        }
    }
    return true;
}

// src: nblocks q4_K blocks of the form above (repackable), dst: nblocks q4_g blocks
inline void repack(const void * src, void * dst, int64_t nblocks) {
    const block_q4_K_raw * x = (const block_q4_K_raw *) src;
    block_q4_g_raw       * y = (block_q4_g_raw       *) dst;
    for (int64_t i = 0; i < nblocks; ++i) {
        uint8_t sc0, m0;
        scale_min_k4(0, x[i].scales, sc0, m0);
        ggml_fp16_t d, dmin;
        memcpy(&d,    &x[i].d,    sizeof(d));
        memcpy(&dmin, &x[i].dmin, sizeof(dmin));
        y[i].d = ggml_fp16_to_fp32(d);
        y[i].m = ggml_fp16_to_fp32(dmin) * (float) m0;
        memcpy(y[i].qs, x[i].qs, QK/2);
    }
}

// One block from 256 floats: x ~ d (q + o) from 85 % of the range, then four least-squares passes, the least squared error kept (10.4 % of the
// weights' norm on Qwen4's draft, 11.3 from [min, max], 10.1 from 26 starts in 12 times the time).
// d and o are fp16 values and m = fp16(-d o), the form the CUDA tiles take (vtiles.cuh, head16 at km = 1): any other pair keeps its rows there
inline void quantize_block(const float * x, void * dst) {
    const auto fp16 = [](const float v) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)); };
    constexpr float RND = 12582912.0f;   // 1.5 * 2^23: v + RND - RND is v rounded to the nearest
    float mn = x[0], mx = x[0], sx = 0.0f;
    for (int i = 0; i < QK; ++i) {
        mn = std::min(mn, x[i]); mx = std::max(mx, x[i]); sx += x[i];
    }
    const float mean = sx / QK;
    float best = INFINITY, bd = 0.0f, bo = 0.0f;
    float d = 0.85f * (mx - mn) / 15.0f, o = 0.85f * mn / d;
    for (int it = 0; it < 5 && mx > mn; ++it) {
        d = fp16(d);
        if (!(d > 0.0f) || !std::isfinite(d)) {
            break;
        }
        o = fp16(o);
        const float id = 1.0f / d;
        float err = 0.0f, sq = 0.0f, sqq = 0.0f, sqx = 0.0f;
        float q[QK];
        for (int i = 0; i < QK; ++i) {
            q[i] = std::min(15.0f, std::max(0.0f, x[i] * id - o)) + RND;
        }
        for (int i = 0; i < QK; ++i) {
            q[i] -= RND;
        }
        float e8[8] = {}, q8[8] = {}, qq8[8] = {}, qx8[8] = {};
        for (int i = 0; i < QK; i += 8) {
            for (int j = 0; j < 8; ++j) {
                const float r = d * (q[i + j] + o) - x[i + j];
                e8[j] += r * r; q8[j] += q[i + j]; qq8[j] += q[i + j] * q[i + j]; qx8[j] += q[i + j] * (x[i + j] - mean);
            }
        }
        for (int j = 0; j < 8; ++j) {
            err += e8[j]; sq += q8[j]; sqq += qq8[j]; sqx += qx8[j];
        }
        if (err < best) {
            best = err; bd = d; bo = o;
        }
        const float var = sqq - sq * sq / QK;
        if (!(var > 0.0f) || !(sqx > 0.0f)) {
            break;
        }
        d = sqx / var;
        o = mean / d - sq / QK;
    }
    if (mx == mn && mn != 0.0f) {   // one value: q = 0
        bd = fp16(std::fabs(mn)); bo = mn > 0.0f ? 1.0f : -1.0f;
    }
    block_q4_g_raw * y = (block_q4_g_raw *) dst;
    y->d = bd;
    y->m = fp16(-(bd * bo));
    uint8_t c[QK];
    for (int i = 0; i < QK; ++i) {
        c[i] = bd > 0.0f ? (uint8_t) (int) (std::min(15.0f, std::max(0.0f, x[i] / bd - bo)) + 0.5f) : 0;
    }
    for (int j = 0; j < QK/64; ++j) {
        for (int l = 0; l < 32; ++l) {
            y->qs[32*j + l] = (uint8_t) (c[64*j + l] | (c[64*j + 32 + l] << 4));
        }
    }
}

} // namespace llama_q4g
