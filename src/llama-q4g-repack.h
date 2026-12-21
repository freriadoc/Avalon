#pragma once

// q4_K -> q4_g at load (LLAMA_Q4K_AS_Q4G=1): a q4_K block whose 8 sub-block scales are all 1 and whose 8 mins are
// equal is a q4_g block (one scale and one min per 256 weights, ggml-common.h), d = d and m = dmin * min, the min
// exact in fp32 (11 + 6 bits), with the same dequantized values (dequantize_row_q4_K: d1 = d * 1, m1 = dmin * min).
// Header-only so that the loader and tests/test-q4g-repack.cpp share it.

#include "ggml.h"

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

} // namespace llama_q4g
