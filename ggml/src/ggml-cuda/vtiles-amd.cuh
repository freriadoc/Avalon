// Products of a pass on Q4_G weights kept in tiles, on RDNA3: INT8 WMMA. The counterpart of vtiles.cuh (NVIDIA), with its names, so that q4g-tiles.cu drives both.
// The idea of the tiles, the rows' scale a token, the residual launch and the conversions come from QEngine (MIT License, Copyright (c) 2026 Krzysztof Jagus, text below).
//
// WEIGHTS: a tile holds 16 rows, G groups of 256 columns in G x 132 uint4: G x 16 heads {scale, offset} fp16 (row after row), then G x 4 x 32 uint4 of codes:
//   uint4 [c][16 h + row]: the bytes 16 (2 c + h) .. + 15 of the row's 128 (the order of Q4_K: columns 64 c' + 0 .. 31 in the low nibbles, + 32 .. 63 in the high ones).
//   A wave of 32 loads 512 bytes at once; v_wmma wants the rows of both halves of a wave alike on RDNA3, which a permlanex16 gives
// ACTIVATIONS: INT8 at one scale a token, q [token][K] in the natural order; xs [K / 256][ldt tokens]: the sums; the scales just before, at xs - ldt
// A v_wmma_i32_16x16x16_iu8: 16 rows x 16 tokens over 16 columns; element (row, token) in register row / 2, lane token + 16 (row % 2)
//
// MIT License
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the
// Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
// LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.
#pragma once
#include <cstdint>
#define VT_DI __device__ __forceinline__
struct __nv_bfloat16 { uint16_t x; };                          // the bits alone: HIP's own type has another name
namespace vt {
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
VT_DI uint16_t bf16(float v) {                               // to nearest, ties to even, as __float2bfloat16
    const uint32_t u = __float_as_uint(v);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
constexpr int64_t scales_len(int K, int ldt) { return ((int64_t) K / 256 + 1) * ldt; }   // floats: [ldt] scales, then the sums [K / 256][ldt]
constexpr uint32_t MAGIC_BITS = 0x4B400000u;                 // 1.5 x 2^23: an integer added to these bits is a float once MAGIC is taken away, without a conversion
constexpr float MAGIC = 12582912.f;
VT_DI void put(__nv_bfloat16 * p, float v) { p->x = bf16(v); }
VT_DI float as_out(const float *, float v) { return v; }
VT_DI float as_out(const __nv_bfloat16 *, float v) { return __uint_as_float((uint32_t) bf16(v) << 16); }
VT_DI void put(float * p, float v) { *p = v; }               // an output type of its own: an overload before this header and O
struct Part { const uint4 * w; void * dst; int64_t ld; int tiles; const float * bias; int64_t ldb; };                              // a matrix: tiles of 16 rows, rows of O (fp32) out, ld elements apart; bias: rows added to the output, ldb apart (0: one row), or null
struct Args { Part p[4]; int np, K, T, ldt; const int8_t * q; bool glu;      // glu: p[0] gate, p[1] up, the output in p[0].dst
    const float * xs;                                        // the sums of the codes [K / 256][ldt], the scales before them
    float * amax;                                            // a GLU in bf16: [T] the largest |value| of each token's row, raised by the launch (0 before it)
    int64_t ldq;                                             // vt_chunk: bytes from a row of q to the next one (the others: K)
    int groups; };                                           // K / 256, for the loop's bound at NT = 2: a value the compiler cannot tie to the strides made from K. 193 -> 167 us at 16 tokens (3090, gate + up of 19968 rows)
VT_DI float tok_scale(float peak) { return __half2float(__float2half_rn(fmaxf(peak / 127.f, 0x1p-24f))); }   // of a row's largest |value|, the training's rounding
VT_DI float silu(float x) { return x / (1.f + __expf(-x)); }
struct BlkG { float d, m; uint8_t qs[128]; };
VT_DI float ggml_min(float s, float o, int km) {                       // the first m0 with the least |fp16(y / m0) m0 - y|, y = -s o
#pragma clang fp contract(off)                                 // clang fuses a product and a sum by default: not the file's rounding
    const float y = -__fmul_rn(s, o), a = fabsf(y); float best = INFINITY, m = 0.f;
#pragma unroll 1
    for (int k = 1; k <= km; ++k) { const float v = __fmul_rn(__half2float(__float2half_rn(a / (float) k)), (float) k), e = fabsf(__fsub_rn(v, a)); if (e < best) best = e, m = v; }
    return copysignf(m, y);
}
VT_DI bool head16(float d, float m, int km, uint32_t & h) {
#pragma clang fp contract(off)                                 // clang fuses a product and a sum by default: not the file's rounding
    const float o = d != 0.f ? -m / d : 0.f; const uint32_t dh = __half_as_ushort(__float2half_rn(d)), oh = __half_as_ushort(__float2half_rn(o));
    const float d1 = __half2float(__ushort_as_half((uint16_t) dh)); h = dh | oh << 16;
    if (__float_as_uint(d1) != __float_as_uint(d)) return false;
#pragma unroll 1
    for (int i = 0; i < 3; ++i) {                              // the nearest offset, the next one, the one before
        const uint32_t c = i == 0 ? oh : i == 1 ? oh + 1 : oh - 1;
        if ((c & 0x7c00u) != 0x7c00u && __float_as_uint(ggml_min(d1, __half2float(__ushort_as_half((uint16_t) c)), km)) == __float_as_uint(m)) { h = dh | (c & 0xffffu) << 16; return true; }
    }
    return false;
}
__global__ inline void __launch_bounds__(32) vt_pack16(const BlkG * __restrict__ x, int64_t G, uint4 * __restrict__ w, uint32_t * __restrict__ bad, int km) {
    const int lane = threadIdx.x, r = lane & 15, h = lane >> 4; const int64_t row = (int64_t) blockIdx.x * 16 + r; uint32_t nb = 0;
    for (int64_t i = 0; i < G; ++i) {
        const BlkG & a = x[row * G + i]; uint4 * tile = w + blockIdx.x * G * 132, * o = tile + G * 4 + i * 128;
        if (h == 0) { uint32_t u; nb += !head16(a.d, a.m, km, u); reinterpret_cast<uint32_t *>(tile + i * 4)[r] = u; }
#pragma unroll
        for (int c = 0; c < 4; ++c) { const uint32_t * p = reinterpret_cast<const uint32_t *>(a.qs) + (2 * c + h) * 4; o[c * 32 + lane] = make_uint4(p[0], p[1], p[2], p[3]); }
    }
    if (nb) atomicAdd(bad, nb);
}
__global__ inline void __launch_bounds__(32) vt_unpack16(const uint4 * __restrict__ w, int64_t G, BlkG * __restrict__ x, int km) {
    const int lane = threadIdx.x, r = lane & 15, h = lane >> 4; const int64_t row = (int64_t) blockIdx.x * 16 + r;
    for (int64_t i = 0; i < G; ++i) {
        BlkG & a = x[row * G + i]; const uint4 * tile = w + blockIdx.x * G * 132, * o = tile + G * 4 + i * 128;
        if (h == 0) { const float2 u = __half22float2(reinterpret_cast<const __half2 *>(tile + i * 4)[r]); a.d = u.x; a.m = ggml_min(u.x, u.y, km); }
#pragma unroll
        for (int c = 0; c < 4; ++c) { uint32_t * p = reinterpret_cast<uint32_t *>(a.qs) + (2 * c + h) * 4; const uint4 v = o[c * 32 + lane]; p[0] = v.x, p[1] = v.y, p[2] = v.z, p[3] = v.w; }
    }
}
VT_DI void ld16f(const float * p, float (&u)[16]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float4 v = reinterpret_cast<const float4 *>(p)[i]; u[4 * i] = v.x, u[4 * i + 1] = v.y, u[4 * i + 2] = v.z, u[4 * i + 3] = v.w; }
}
VT_DI void put_tok(const float (&x)[16], float inv, int j, int8_t * q, float * xs, int64_t ldt, int row) {
    int sum = 0; uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) { const int c = max(-127, min(127, __float2int_rn(x[4 * i + b] * inv))); sum += c, w[i] |= (uint32_t) (c & 255) << 8 * b; }
    }
    *reinterpret_cast<uint4 *>(q + j * 16) = make_uint4(w[0], w[1], w[2], w[3]);   // in their natural order
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o, 32);
    if (!(j & 15)) xs[(j >> 4) * ldt + row] = (float) sum;
}
VT_DI uint32_t other_half(uint32_t v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false); }
VT_DI v8i wmma(const v4i & a, const v4i & b, const v8i & c) {  // codes 0 .. 15 by INT8
#if defined(RDNA3)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a, true, b, c, false);
#else
    (void) a; (void) b; return c;                            // never launched (ggml_cuda_q4g_tiles_class)
#endif
}
// NB blocks of 16 tokens from token 16 NB blockIdx.y on, a tile a block, NW waves on it (every NW-th group each); GLU: NW more on the up's tile
template <int NB, int NW, bool GLU, class O = float> __global__ void __launch_bounds__(NW * (GLU ? 64 : 32)) vt_small(const Args a) {
    constexpr int NS = GLU ? 2 : 1;
    __shared__ float part[NS * NW][NB][8][32];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, half = lane >> 4, t = lane & 15, side = GLU ? wave / NW : 0, G = a.K / 256, t0 = 16 * NB * blockIdx.y;
    int tile = blockIdx.x, pi = side;
    if (!GLU) while (tile >= a.p[pi].tiles) tile -= a.p[pi++].tiles;
    const uint4 * tp = a.p[pi].w + (int64_t) tile * G * 132, * codes = tp + G * 4;
    const int8_t * qr[NB];
#pragma unroll
    for (int n = 0; n < NB; ++n) { const int tok = t0 + 16 * n + t; qr[n] = a.q + (int64_t) (tok < a.T ? tok : 0) * a.ldq; }
    float f[NB][8];
#pragma unroll
    for (int n = 0; n < NB; ++n)
#pragma unroll
        for (int r = 0; r < 8; ++r) f[n][r] = 0.f;
    for (int g = wave % NW; g < G; g += NW) {
        v8i c[NB];
#pragma unroll
        for (int n = 0; n < NB; ++n) c[n] = 0;
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = codes[g * 128 + i * 32 + lane];
        const __half2 * hd = reinterpret_cast<const __half2 *>(tp + g * 4) + half;
        float2 h[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) h[r] = __half22float2(hd[2 * r]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {                          // 16 bytes of each row: the columns 64 (i / 2) + 16 (i % 2) in the low nibbles, + 32 in the high ones
            const uint4 & v = w[i >> 1];
            uint32_t u[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) { const uint32_t s = other_half(u[j]); u[j] = half == (i & 1) ? u[j] : s; }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                v4i x;
#pragma unroll
                for (int j = 0; j < 4; ++j) x[j] = (int) ((u[j] >> 4 * k) & 0x0F0F0F0Fu);
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    const int4 q = *reinterpret_cast<const int4 *>(qr[n] + g * 256 + (i >> 1) * 64 + (i & 1) * 16 + k * 32);
                    const v4i y = { q.x, q.y, q.z, q.w };
                    c[n] = wmma(x, y, c[n]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < NB; ++n) {
            const int tok = t0 + 16 * n + t;
            const float sm = a.xs[(int64_t) g * a.ldt + (tok < a.T ? tok : 0)];
#pragma unroll
            for (int r = 0; r < 8; ++r) f[n][r] += h[r].x * ((float) c[n][r] + h[r].y * sm);
        }
    }
    if (NS * NW > 1) {
#pragma unroll
        for (int n = 0; n < NB; ++n)
#pragma unroll
            for (int r = 0; r < 8; ++r) part[wave][n][r][lane] = f[n][r];
        __syncthreads();
        if (wave) return;
    }
#pragma unroll
    for (int n = 0; n < NB; ++n) {
        const int tok = t0 + 16 * n + t;
        const bool in = tok < a.T;
        const float z = in ? a.xs[tok - a.ldt] : 0.f;
        float peak = 0.f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float o[NS];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                o[s] = 0.f;
#pragma unroll
                for (int k = 0; k < NW; ++k) o[s] += NS * NW > 1 ? part[s * NW + k][n][r][lane] : f[n][r];
                o[s] *= z;
            }
            const int64_t row = tile * 16 + 2 * r + half;
            const float v = (GLU ? silu(o[0]) * o[NS - 1] : o[0]) + (in && a.p[pi].bias ? a.p[pi].bias[tok * a.p[pi].ldb + row] : 0.f);
            if (in) put(static_cast<O *>(a.p[pi].dst) + tok * a.p[pi].ld + row, v);
            peak = fmaxf(peak, fabsf(as_out((const O *) nullptr, v)));
        }
        if (GLU && a.amax && in) atomicMax(reinterpret_cast<int *>(a.amax + tok), __float_as_int(peak));
    }
}
VT_DI float row_max(float m, float * sm) {                   // over a block; sm: a float a warp
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o, 32));
    __syncthreads();
    if (!(threadIdx.x & 31)) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) m = fmaxf(m, sm[w]);
    __syncthreads();
    return m;
}
__global__ inline void vt_quant_row(const float * __restrict__ x, int64_t ldx, int K, int8_t * __restrict__ q, int64_t ldq, float * __restrict__ xs, int ldt) {
    __shared__ float sm[32];
    const int row = blockIdx.x; float u[16], m = 0.f;
    for (int j = threadIdx.x; j < K / 16; j += blockDim.x) {
        ld16f(x + row * ldx + j * 16, u);
#pragma unroll
        for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(u[i]));
    }
    m = row_max(m, sm);
    if (threadIdx.x == 0) xs[row - ldt] = tok_scale(m);
    const float inv = 1.f / tok_scale(m);
    for (int j = threadIdx.x; j < K / 16; j += blockDim.x) { if (K / 16 > (int) blockDim.x) ld16f(x + row * ldx + j * 16, u); put_tok(u, inv, j, q + (int64_t) row * ldq, xs, ldt, row); }
}
// bf16 rows of a GLU, their largest values known: 512 columns of a row a warp, whole warps. grid T x K / (16 TH), TH threads
template <int TH = 32> __global__ void __launch_bounds__(TH) vt_quant_cols(const __nv_bfloat16 * __restrict__ x, int64_t ldx, int K, int8_t * __restrict__ q, float * __restrict__ xs, const float * __restrict__ peak, int ldt) {
    const int row = blockIdx.x, j = blockIdx.y * TH + threadIdx.x; float u[16]; const float s = tok_scale(peak[row]);
    if (j == 0) xs[row - ldt] = s;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 v = reinterpret_cast<const uint4 *>(x + row * ldx + j * 16)[i]; const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int b = 0; b < 4; ++b) u[8 * i + 2 * b] = __uint_as_float(w[b] << 16), u[8 * i + 2 * b + 1] = __uint_as_float(w[b] & 0xffff0000u);
    }
    put_tok(u, 1.f / s, j, q + (int64_t) row * K, xs, ldt, row);
}
// T rows of K columns -> q, xs (the sums; the scales before them)
inline void vt_quantize(const float * x, int64_t ldx, int K, int T, int8_t * q, float * xs, int ldt, cudaStream_t st) {
    const int n = K / 16; int th = 32;
    for (int c = 64; c <= 512; c += 32) if (n % c == 0) th = c;
    vt_quant_row<<<T, th, 0, st>>>(x, ldx, K, q, K, xs, ldt);
}
}  // namespace vt
