// Products of a verification pass (1 to 16 tokens) on Q4_G weights kept in tiles, on NVIDIA GPUs from Ampere on.
//
// Derived from QEngine's k_verify_t and k_prefill (src/common/kernels, commit aaaec5e): MIT License, Copyright (c) 2026 Krzysztof Jagus, text below.
//
// WEIGHTS: a tile holds 16 rows, G groups of 256 columns (G even, so that the codes stay on lines of 128 bytes) in G x 132 uint4 (2112 bytes a group, against 2176 in rows):
//   G x 4 uint4 of heads, group after group: {scale, offset} fp16 of rows g and g + 8, 8 bytes, for g = 0 .. 7 (min = scale x offset)
//   G x 4 x 32 uint4 of codes: [group][pair of 64 columns][lane], the fragments of m16n8k32, sub-block 2 pair in the low nibbles, 2 pair + 1 in the high ones
//   vt_pack16 writes them from the rows and counts the blocks that they would not give back bit for bit (keep the rows of such a tensor); vt_unpack16 gives the rows again
// ACTIVATIONS: INT8 with a scale a block of 32 columns ({scale, sum} at xs, VT_TOK false: what ggml-cuda uses), or with a scale a token (VT_TOK true), as Muse Glimmer's INT4 was trained, by vt_quant_row (or vt_quant_cols when the row's largest absolute value is known):
//   q [token][K], in a group of 64 columns word [k % 4][k / 4] at k; xs [group][ldt tokens] the sums of the codes; peak [token] the largest absolute value. ldt: tokens rounded up to 8
// OUTPUTS fp32 rows, a bias added. Up to 4 matrices on the same activations in one launch (Q, K, V, gate), or gate and up with silu(gate) * up as the output.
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
#include <cuda_fp16.h>
#define VT_DI __device__ __forceinline__
namespace vt {
#ifndef VT_TOK
#define VT_TOK true
#endif
constexpr bool SCALE_TOK = VT_TOK;                         // the scale of the activations: a token (true), or 32 columns of a token (false); the products and vt_quantize follow, xs has scales_len floats
constexpr int64_t scales_len(int K, int ldt, bool tok = SCALE_TOK) { return tok ? (int64_t) K / 256 * ldt : (int64_t) K / 32 * ldt * 2; }
constexpr uint32_t MAGIC_BITS = 0x4B400000u;                 // 1.5 x 2^23: an integer added to these bits is a float once MAGIC is taken away, without a conversion
constexpr float MAGIC = 12582912.f;
VT_DI void put(float * p, float v) { *p = v; }               // an output type of its own: an overload before this header and O
struct Part { const uint4 * w; void * dst; int64_t ld; int tiles; const float * bias; int64_t ldb; };                              // a matrix: tiles of 16 rows, rows of O (fp32) out, ld elements apart; bias: rows added to the output, ldb apart (0: one row), or null
struct Args { Part p[4]; int np, K, T, ldt; const int8_t * q; bool glu;      // glu: p[0] gate, p[1] up, the output in p[0].dst
    const float * xs, * peak; float * amax; int g0, gn; };                                                    // the sums of the codes [K / 256][ldt] (TOK false: {scale, sum} [K / 32][ldt]), the rows' largest absolute values (TOK); GLU: those of the output, raised (zero before). g0, gn: the groups of 256 columns taken (gn 0: all)
VT_DI float tok_scale(float peak) { return __half2float(__float2half_rn(fmaxf(__fdiv_rn(peak, 127.f), 0x1p-24f))); }   // the training's
VT_DI float silu(float x) { return x / (1.f + __expf(-x)); }
VT_DI uint4 ld_stream(const uint4 * p) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800           // these kernels run from Ampere on (m16n8k32): older targets only have to compile
    v = *p;
#else
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
    return v;
}
VT_DI uint2 ld_stream2(const uint2 * p) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    v = *p;
#else
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
#endif
    return v;
}
VT_DI void mma(uint32_t (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, const uint4 & m) {     // the sums start at m, a register quad
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    c[0] = c[1] = c[2] = c[3] = a0 + a1 + a2 + a3 + b0 + b1 + m.x + m.y + m.z + m.w; __trap();
#else
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(m.x), "r"(m.y), "r"(m.z), "r"(m.w));
#endif
}
VT_DI void mma_on(uint32_t (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    c[0] += a0 + a1 + a2 + a3 + b0 + b1; __trap();
#else
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
VT_DI void add_tok(float (&f)[4], const uint32_t (&c)[4], const float2 & r0, const float2 & r1, const float2 & u) {   // a group: f += a sum of products + o sum
    auto v = [&](int j) { return __uint_as_float(c[j]) - MAGIC; };
    f[0] = fmaf(v(0), r0.x, fmaf(u.x, r0.y, f[0])), f[1] = fmaf(v(1), r0.x, fmaf(u.y, r0.y, f[1])), f[2] = fmaf(v(2), r1.x, fmaf(u.x, r1.y, f[2])), f[3] = fmaf(v(3), r1.x, fmaf(u.y, r1.y, f[3]));
}
VT_DI uint4 magic4() { return make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS); }
// tokens 2 t and 2 t + 1 of 8 (e = {d, sum} of both), rows g and g + 8: f += d (a sum of products + o sum)
VT_DI void add(float (&f)[4], const uint32_t (&c)[4], const float2 & r0, const float2 & r1, const float4 & e) {
    auto v = [&](int j) { return __uint_as_float(c[j]) - MAGIC; };
    f[0] = fmaf(fmaf(v(0), r0.x, e.y * r0.y), e.x, f[0]), f[1] = fmaf(fmaf(v(1), r0.x, e.w * r0.y), e.z, f[1]);
    f[2] = fmaf(fmaf(v(2), r1.x, e.y * r1.y), e.x, f[2]), f[3] = fmaf(fmaf(v(3), r1.x, e.w * r1.y), e.z, f[3]);
}
constexpr uint32_t NIB = 0x0F0F0F0Fu;
struct Head {                                                // {scale, offset} fp16 -> the scale of a code, the offset of a unit of the activations' sum
    float d, m;
    VT_DI void set(uint32_t v) { const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&v)); d = f.x, m = f.x * f.y; }
    VT_DI float2 at() const { return make_float2(d, m); }
};
VT_DI int tiles_of(const Args & a) { int n = a.p[0].tiles; if (a.glu) return n; for (int i = 1; i < a.np; ++i) n += a.p[i].tiles; return n; }

VT_DI void raise(float * amax, float v, int tok, int T) {      // the largest over the 8 lanes of a token, by a whole warp: values >= 0 order as integers
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (threadIdx.x % 32 < 4 && tok < T) atomicMax(reinterpret_cast<int *>(amax + tok), __float_as_int(v));
}
// 1 to 16 tokens (NT x 8), NW warps a tile. A block is a tile of 16 rows; with GLU 2 x NW warps, half of them on the gate's tile, half on the up's
// SPAN: a warp takes neighbouring groups (QEngine's way) instead of every NW-th
template <int NT, int NW, bool GLU, bool SPAN, class O = float, bool TOK = SCALE_TOK> __global__ void __launch_bounds__(NW * (GLU ? 64 : 32)) vt_small(const __grid_constant__ Args a) {
    constexpr int NB = GLU ? 2 * NW : NW;
    __shared__ float4 part[NB][NT][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, G = a.K / 256, side = GLU ? warp / NW : 0, wi = GLU ? warp % NW : warp;
    int tile = blockIdx.x, pi = side;
    if (!GLU) while (tile >= a.p[pi].tiles) tile -= a.p[pi++].tiles;
    const uint4 * tp = a.p[pi].w + (int64_t) tile * G * 132;
    const uint4 * xr[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) xr[n] = reinterpret_cast<const uint4 *>(a.q + (int64_t) (8 * n + g < a.T ? 8 * n + g : 0) * a.K) + t;
    float f[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0.f;
    struct Grp { uint2 h; uint4 w[4]; } nx;
    auto load = [&](int i) {
        Grp r; const uint4 * p = tp + G * 4 + (int64_t) i * 128;
        r.h = ld_stream2(reinterpret_cast<const uint2 *>(tp + i * 4) + g);   // these 8 bytes alone: choosing half of a uint4 here waits for the load just asked, the group ahead is lost
#pragma unroll
        for (int c = 0; c < 4; ++c) r.w[c] = ld_stream(p + c * 32 + lane);
        return r;
    };
    const uint4 mq = magic4();
    const int gn = a.gn ? a.gn : G, gb = a.g0 + (SPAN ? wi * gn / NW : wi), ge = a.g0 + (SPAN ? (wi + 1) * gn / NW : gn), st = SPAN ? 1 : NW;
    if (gb < ge) nx = load(gb);
    for (int i = gb; i < ge; i += st) {
        const Grp u = nx;
        if (i + st < ge) nx = load(i + st);                   // a group ahead
        Head r0, r1; r0.set(u.h.x), r1.set(u.h.y);
        uint32_t cc[NT][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 v[NT];
#pragma unroll
            for (int n = 0; n < NT; ++n) v[n] = xr[n][i * 16 + c * 4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 & w = u.w[c];
                const uint32_t a0 = w.x >> 4 * h & NIB, a1 = w.y >> 4 * h & NIB, a2 = w.z >> 4 * h & NIB, a3 = w.w >> 4 * h & NIB;
#pragma unroll
                for (int n = 0; n < NT; ++n)
                    if (!TOK) {
                        uint32_t s[4]; mma(s, a0, a1, a2, a3, h ? v[n].z : v[n].x, h ? v[n].w : v[n].y, mq);
                        add(f[n], s, r0.at(), r1.at(), *reinterpret_cast<const float4 *>(reinterpret_cast<const float2 *>(a.xs) + ((int64_t) i * 8 + 2 * c + h) * a.ldt + 2 * t + n * 8));
                    } else if (c + h) mma_on(cc[n], a0, a1, a2, a3, h ? v[n].z : v[n].x, h ? v[n].w : v[n].y); else mma(cc[n], a0, a1, a2, a3, v[n].x, v[n].y, mq);
            }
        }
        if (TOK)
#pragma unroll
        for (int n = 0; n < NT; ++n) add_tok(f[n], cc[n], r0.at(), r1.at(), *reinterpret_cast<const float2 *>(a.xs + (int64_t) i * a.ldt + 2 * t + n * 8));
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) part[warp][n][lane] = make_float4(f[n][0], f[n][1], f[n][2], f[n][3]);
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        float o[GLU ? 2 : 1][4];
#pragma unroll
        for (int s = 0; s < (GLU ? 2 : 1); ++s) {
            o[s][0] = o[s][1] = o[s][2] = o[s][3] = 0.f;
#pragma unroll
            for (int w = 0; w < NW; ++w) { const float4 p = part[s * NW + w][n][lane]; o[s][0] += p.x, o[s][1] += p.y, o[s][2] += p.z, o[s][3] += p.w; }
        }
        float mv[2] = {0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tok = 8 * n + 2 * t + (j & 1);
            if (tok < a.T) { const float z = TOK ? tok_scale(a.peak[tok]) : 1.f; o[0][j] *= z; if (GLU) o[GLU ? 1 : 0][j] *= z; if (GLU && TOK) mv[j & 1] = fmaxf(mv[j & 1], fabsf(silu(o[0][j]) * o[GLU ? 1 : 0][j])); }
            if (tok < a.T) { const int64_t row = tile * 16 + g + (j >> 1) * 8; put(static_cast<O *>(a.p[pi].dst) + tok * a.p[pi].ld + row, (GLU ? silu(o[0][j]) * o[GLU ? 1 : 0][j] : o[0][j]) + (a.p[pi].bias ? a.p[pi].bias[tok * a.p[pi].ldb + row] : 0.f)); }
        }
        if (GLU && TOK && a.amax)
#pragma unroll
            for (int e = 0; e < 2; ++e) raise(a.amax, mv[e], 8 * n + 2 * t + e, a.T);
    }
}

// ggml's rows of Q4_G (x = d q - m) <-> tiles with fp16 heads. grid N / 16, 32 threads; w: N / 16 x G x 132 uint4.
// Muse Glimmer's checkpoint stores {scale, offset} in fp16; its GGUF (Q4_K, "losslessly") stores min = scale x offset rounded to dmin (fp16) x m0: ggml_min is that rounding,
// m0 the best of 1 .. km: 63 for the model, 1 for its DFlash draft (one km for a whole tensor).
// bad: the blocks for which {fp16(d), fp16(-m / d) or a neighbour of it} does not give d and m back bit for bit through it. 0 in a whole tensor: the pair is what the file was made from, and vt_unpack16 gives
// the file's bytes again; the products take scale x offset itself, the checkpoint's. Not 0: keep the tiles with fp32 heads
// What this lets through: the rows are read back without an error, but a product takes scale x offset with an offset within 0.0078 of a code step (an fp16 ulp) of the checkpoint's, 0.0047 of
// the file's. An ordinary Q4_G is refused statistically, not by construction: a scale that is not an fp16 is refused, but a block of random fp16 d and m passes 9 times in 10, so that only the
// number of blocks (all of them must pass) refuses its tensor.
struct BlkG { float d, m; uint8_t qs[128]; };
VT_DI float ggml_min(float s, float o, int km) {                       // the first m0 with the least |fp16(y / m0) m0 - y|, y = -s o
    const float y = -__fmul_rn(s, o), a = fabsf(y); float best = INFINITY, m = 0.f;
#pragma unroll 1
    for (int k = 1; k <= km; ++k) { const float v = __fmul_rn(__half2float(__float2half_rn(__fdiv_rn(a, (float) k))), (float) k), e = fabsf(__fsub_rn(v, a)); if (e < best) best = e, m = v; }
    return copysignf(m, y);
}
VT_DI bool head16(float d, float m, int km, uint32_t & h) {
    const float o = d != 0.f ? __fdiv_rn(-m, d) : 0.f; const uint32_t dh = __half_as_ushort(__float2half_rn(d)), oh = __half_as_ushort(__float2half_rn(o));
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
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3; const int64_t row = (int64_t) blockIdx.x * 16 + g; uint32_t nb = 0;
    for (int64_t i = 0; i < G; ++i) {
        const BlkG & a = x[row * G + i], & b = x[(row + 8) * G + i]; uint4 * tile = w + blockIdx.x * G * 132, * o = tile + G * 4 + i * 128;
        if (t == 0) { uint2 h; nb += !head16(a.d, a.m, km, h.x); nb += !head16(b.d, b.m, km, h.y); reinterpret_cast<uint2 *>(tile + i * 4)[g] = h; }
        const uint32_t * p = reinterpret_cast<const uint32_t *>(a.qs) + t, * q = reinterpret_cast<const uint32_t *>(b.qs) + t;
#pragma unroll
        for (int c = 0; c < 4; ++c) o[c * 32 + lane] = make_uint4(p[8 * c], q[8 * c], p[8 * c + 4], q[8 * c + 4]);
    }
    if (nb) atomicAdd(bad, nb);
}
__global__ inline void __launch_bounds__(32) vt_unpack16(const uint4 * __restrict__ w, int64_t G, BlkG * __restrict__ x, int km) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3; const int64_t row = (int64_t) blockIdx.x * 16 + g;
    for (int64_t i = 0; i < G; ++i) {
        BlkG & a = x[row * G + i], & b = x[(row + 8) * G + i]; const uint4 * tile = w + blockIdx.x * G * 132, * o = tile + G * 4 + i * 128;
        if (t == 0) {
            const uint2 h = reinterpret_cast<const uint2 *>(tile + i * 4)[g]; const float2 u = __half22float2(*reinterpret_cast<const __half2 *>(&h.x)), v = __half22float2(*reinterpret_cast<const __half2 *>(&h.y));
            a.d = u.x, a.m = ggml_min(u.x, u.y, km), b.d = v.x, b.m = ggml_min(v.x, v.y, km);
        }
        uint32_t * p = reinterpret_cast<uint32_t *>(a.qs) + t, * q = reinterpret_cast<uint32_t *>(b.qs) + t;
#pragma unroll
        for (int c = 0; c < 4; ++c) { const uint4 v = o[c * 32 + lane]; p[8 * c] = v.x, q[8 * c] = v.y, p[8 * c + 4] = v.z, q[8 * c + 4] = v.w; }
    }
}
VT_DI void words(int8_t * q, int j, const uint32_t (&w)[4]) {      // thread j's 16 INT8 columns of a row, in the order of a fragment, by a whole warp
    const int t = threadIdx.x & 3; const bool a = t & 1, b = t & 2;           // the four words of four threads transposed, a store of 16 bytes a thread
    const uint32_t y0 = __shfl_xor_sync(0xffffffffu, a ? w[0] : w[1], 1), y1 = __shfl_xor_sync(0xffffffffu, a ? w[2] : w[3], 1);
    const uint32_t p0 = a ? y0 : w[0], p1 = a ? w[1] : y0, p2 = a ? y1 : w[2], p3 = a ? w[3] : y1;
    const uint32_t c0 = __shfl_xor_sync(0xffffffffu, b ? p0 : p2, 2), c1 = __shfl_xor_sync(0xffffffffu, b ? p1 : p3, 2);
    reinterpret_cast<uint4 *>(q + (j >> 2) * 64)[t] = b ? make_uint4(c0, c1, p2, p3) : make_uint4(p0, p1, c0, c1);
}
// A scale a token, the training's rounding: q = nearest even of x / scale in -127 .. 127, scale = tok_scale(largest absolute value of the row).
// thread j's 16 columns (j x 16 on), by a whole warp, inv = 1 / tok_scale(peak); xs [256 columns][ldt] the sums of the codes
VT_DI void put_tok(const float (&x)[16], float inv, int j, int8_t * q, float * xs, int64_t ldt, int row) {
    int sum = 0; uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) { const int c = max(-127, min(127, __float2int_rn(x[4 * i + b] * inv))); sum += c, w[i] |= (uint32_t) (c & 255) << 8 * b; }
    }
    words(q, j, w);
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (!(j & 15)) xs[(j >> 4) * ldt + row] = (float) sum;
}
VT_DI float row_max(float m, float * sm) {                   // over a block; sm: a float a warp
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    if (!(threadIdx.x & 31)) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) m = fmaxf(m, sm[w]);
    __syncthreads();
    return m;
}
VT_DI void ld16f(const float * p, float (&u)[16]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float4 v = reinterpret_cast<const float4 *>(p)[i]; u[4 * i] = v.x, u[4 * i + 1] = v.y, u[4 * i + 2] = v.z, u[4 * i + 3] = v.w; }
}
// a row a block (ldq: from a row of q to the next), its largest value found on the way: K / 16 threads a pass, threads a multiple of 32 that divides K / 16 (4096: 256; 6656: 416; 19968: 416, 3 passes). grid T
__global__ inline void vt_quant_row(const float * __restrict__ x, int64_t ldx, int K, int8_t * __restrict__ q, int64_t ldq, float * __restrict__ xs, float * __restrict__ peak, int ldt) {
    __shared__ float sm[32];
    const int row = blockIdx.x; float u[16], m = 0.f;
    for (int j = threadIdx.x; j < K / 16; j += blockDim.x) {
        ld16f(x + row * ldx + j * 16, u);
#pragma unroll
        for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(u[i]));
    }
    m = row_max(m, sm);
    if (threadIdx.x == 0) peak[row] = m;
    const float inv = 1.f / tok_scale(m);
    for (int j = threadIdx.x; j < K / 16; j += blockDim.x) { if (K / 16 > (int) blockDim.x) ld16f(x + row * ldx + j * 16, u); put_tok(u, inv, j, q + (int64_t) row * ldq, xs, ldt, row); }
}
// the largest value known already (vt_small / vt_ring with GLU leave it in Args::amax): 512 columns of a row a warp. grid T x K / 512, 32 threads
__global__ inline void __launch_bounds__(32) vt_quant_cols(const float * __restrict__ x, int64_t ldx, int K, int8_t * __restrict__ q, float * __restrict__ xs, const float * __restrict__ peak, int ldt) {
    const int row = blockIdx.x, j = blockIdx.y * 32 + threadIdx.x; float u[16];
    ld16f(x + row * ldx + j * 16, u);
    put_tok(u, 1.f / tok_scale(peak[row]), j, q + (int64_t) row * K, xs, ldt, row);
}
// TOK false: a scale a 32 columns, {scale, sum} at xs
VT_DI void vt_put(const float (&x)[16], int j, int8_t * q, float2 * ds, int64_t ldt, int row) {          // thread j's 16 columns from j x 16 on, by a whole warp
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(x[i]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    const float d = m * (1.f / 127.f), inv = d > 0.f ? 1.f / d : 0.f;
    int sum = 0; uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) { const int c = max(-127, min(127, __float2int_rn(x[4 * i + b] * inv))); sum += c, w[i] |= (uint32_t) (c & 255) << 8 * b; }
    }
    // word i of thread 4 a + b goes to word 4 i + b of the 64 columns: a store of 16 bytes a thread
    words(q, j, w);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if (!(j & 1)) ds[(j >> 1) * ldt + row] = make_float2(d, (float) sum);
}
__global__ inline void __launch_bounds__(32) vt_quant_32(const float * __restrict__ x, int64_t ldx, int K, int8_t * __restrict__ q, float * __restrict__ xs, int ldt) {
    const int row = blockIdx.x, j = blockIdx.y * 32 + threadIdx.x; float u[16];
    ld16f(x + row * ldx + j * 16, u);
    vt_put(u, j, q + (int64_t) row * K, reinterpret_cast<float2 *>(xs), ldt, row);
}
// T rows of K columns -> q, xs [scales_len] and peak [T] (TOK) for vt_small. K a multiple of 512. known: peak holds the largest absolute values already
template <bool TOK = SCALE_TOK> inline void vt_quantize(const float * x, int64_t ldx, int K, int T, int8_t * q, float * xs, float * peak, int ldt, bool known, cudaStream_t st) {
    if (!TOK) { vt_quant_32<<<dim3(T, K / 512), 32, 0, st>>>(x, ldx, K, q, xs, ldt); return; }
    if (known) { vt_quant_cols<<<dim3(T, K / 512), 32, 0, st>>>(x, ldx, K, q, xs, peak, ldt); return; }
    const int n = K / 16; int th = 32;                       // the most threads a pass that divide the row
    for (int c = 64; c <= 512; c += 32) if (n % c == 0) th = c;
    vt_quant_row<<<T, th, 0, st>>>(x, ldx, K, q, K, xs, peak, ldt);
}
}  // namespace vt
