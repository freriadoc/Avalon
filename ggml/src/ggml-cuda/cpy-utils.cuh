#pragma once

#include "ggml-common.h"
#include "convert.cuh"

static __device__ __forceinline__ int best_index_int8(int n, const int8_t * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static __device__ void quantize_f32_q4_0_block(const float * __restrict__ x, block_q4_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK4_0/2 + j]*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q4_1_block(const float * __restrict__ x, block_q4_1 * __restrict__ y) {
    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK4_1; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = vmin;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (x[0       + j] - vmin)*id;
        const float x1 = (x[QK4_1/2 + j] - vmin)*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 0.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q5_0_block(const float * __restrict__ x, block_q5_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK5_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK5_0/2 + j]*id;

        const uint8_t xi0 = min(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = min(31, (int8_t)(x1 + 16.5f));

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q5_1_block(const float * __restrict__ x, block_q5_1 * __restrict__ y) {
    float min = x[0];
    float max = x[0];

    for (int j = 1; j < QK5_1; ++j) {
        const float v = x[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (x[0       + j] - min)*id;
        const float x1 = (x[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

// GGML_TYPE_KV4 (ggml-quants.h, quantize_row_kv4_ref): every step rounded once, whatever the compiler may fuse or reorder elsewhere
static __device__ void quantize_f32_kv4_block(const float * __restrict__ x, block_kv4 * __restrict__ y) {
    for (int j = 0; j < 64; j++) {
        y->qs[j] = 0;
    }
    float sc[4], of[4], big = 0.0f;
    for (int G = 0; G < 4; G++) {
        const float * v = x + 32*G;
        float hi = v[0], lo = v[0];
        for (int i = 1; i < 32; i++) {
            hi = fmaxf(hi, v[i]);
            lo = fminf(lo, v[i]);
        }
        const float d     = __fsub_rn(hi, lo);
        const float span  = d > 0.0f ? d : fabsf(hi);
        const half  hs    = __float2half_rn(fmaxf(__fdiv_rn(span, 15.0f), 0x1p-24f));
        const float scale = __half2float(hs);
        const half  ho    = __float2half_rn(__fdiv_rn(lo, scale));
        const float off   = __half2float(ho);
        sc[G] = scale;
        of[G] = off;
        for (int i = 0; i < 32; i++) {
            const int c = max(0, min(15, __float2int_rn(__fsub_rn(__fdiv_rn(v[i], scale), off))));
            y->qs[((i >> 2) & 3)*16 + G*4 + (i & 3)] |= (uint8_t) (c << (i & 16 ? 4 : 0));
        }
        big = fmaxf(big, fmaxf(fabsf(__fmul_rn(off, scale)), fabsf(__fmul_rn(__fadd_rn(off, 15.0f), scale))));
    }
    const float    S  = __uint_as_float((__float_as_uint(fmaxf(fmaxf(__fmul_rn(big, 1.0f/127.0f), 0x1p-14f), 1e-30f)) + 0x0007ffffu) & 0xfff80000u);
    const float    z  = __fdiv_rn(256.0f, S);
    const uint32_t sb = __float_as_uint(S) >> 19;
    for (int G = 0; G < 4; G++) {
        const uint32_t m = (uint32_t) __float2int_rn(__fmul_rn(sc[G], z)), c = (uint32_t) (__float2int_rn(__fmul_rn(__fmul_rn(of[G], sc[G]), z)) + 128);
        const uint32_t r = m | (sb >> (3*G) & 7) << 13 | c << 16;
        ((uint32_t *) y->hd)[G] = r;
    }
}

static __device__ void quantize_f32_q8_0_block(const float * __restrict__ x, block_q8_0 * __restrict__ y) {
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = x[j];
        amax = fmaxf(amax, fabsf(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = x[j]*id;
        y->qs[j] = roundf(x0);
    }
}

// One block per warp (32 lanes, lane j holds value j), the same bytes as quantize_f32_q8_0_block / _q4_0_block: for
// a kernel whose warp holds a register index per block (rows rotated by a fast Walsh-Hadamard transform).
// Q8_0: N blocks at once (lane j holds value j of each, blocks i >= n not written), the N reductions interleaved
template <int N>
static __device__ __forceinline__ void quantize_warp_q8_0_n(const float * v, block_q8_0 * __restrict__ y, const int lane,
        const int n) {
    static_assert(QK8_0 == WARP_SIZE, "a lane per value");
    float amax[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        amax[i] = fabsf(v[i]);
    }
#pragma unroll
    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            amax[i] = fmaxf(amax[i], __shfl_xor_sync(0xffffffff, amax[i], o, WARP_SIZE));
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (i < n) {
            const float d  = amax[i] / ((1 << 7) - 1);
            const float id = d ? 1.0f/d : 0.0f;
            y[i].qs[lane] = roundf(v[i]*id);
            if (lane == 0) {
                y[i].d = d;
            }
        }
    }
}

static __device__ __forceinline__ void quantize_warp_q4_0(const float v, block_q4_0 * __restrict__ y, const int lane) {
    static_assert(QK4_0 == WARP_SIZE, "a lane per value");
    // the value of largest magnitude, the first one on a tie (the block version's strict <), +0 if all are zero
    float a  = fabsf(v);
    float vm = v;
    int   j  = lane;
#pragma unroll
    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
        const float a2 = __shfl_xor_sync(0xffffffff, a,  o, WARP_SIZE);
        const float v2 = __shfl_xor_sync(0xffffffff, vm, o, WARP_SIZE);
        const int   j2 = __shfl_xor_sync(0xffffffff, j,  o, WARP_SIZE);
        if (a2 > a || (a2 == a && j2 < j)) {
            a  = a2;
            vm = v2;
            j  = j2;
        }
    }
    const float vmax = a > 0.0f ? vm : 0.0f;
    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;
    const int xi  = min(15, (int8_t)(v*id + 8.5f));
    const int xi1 = __shfl_sync(0xffffffff, xi, (lane + QK4_0/2) % WARP_SIZE, WARP_SIZE);
    if (lane < QK4_0/2) {
        y->qs[lane] = (uint8_t) xi | ((uint8_t) xi1 << 4);
    }
    if (lane == 0) {
        y->d = d;
    }
}

static __device__ void quantize_f32_iq4_nl_block(const float * __restrict__ x, block_iq4_nl * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_NL; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = x[0        + j]*id;
        const float x1 = x[QK4_NL/2 + j]*id;
        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl, x1);
        y->qs[j] = xi0 | (xi1 << 4);
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = x[0        + j]*x[0        + j];
        const float w1 = x[QK4_NL/2 + j]*x[QK4_NL/2 + j];
        sumqx += w0*v0*x[j] + w1*v1*x[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    y->d = sumq2 > 0 ? sumqx/sumq2 : d;
}

// Wrapper functions for cpy.cu compatibility
static __device__ void cpy_blck_f32_q4_0(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_block((const float *)cxi, (block_q4_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q4_1(const char * cxi, char * cdsti) {
    quantize_f32_q4_1_block((const float *)cxi, (block_q4_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_0(const char * cxi, char * cdsti) {
    quantize_f32_q5_0_block((const float *)cxi, (block_q5_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_1(const char * cxi, char * cdsti) {
    quantize_f32_q5_1_block((const float *)cxi, (block_q5_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q8_0(const char * cxi, char * cdsti) {
    quantize_f32_q8_0_block((const float *)cxi, (block_q8_0 *)cdsti);
}

static __device__ void cpy_blck_f32_iq4_nl(const char * cxi, char * cdsti) {
    quantize_f32_iq4_nl_block((const float *)cxi, (block_iq4_nl *)cdsti);
}

template<typename src_t, typename dst_t>
static __device__ void cpy_1_scalar(const char * cxi, char * cdsti) {
    *(dst_t *) cdsti = ggml_cuda_cast<dst_t>(*(const src_t *) cxi);
}
