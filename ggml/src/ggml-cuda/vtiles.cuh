// Products of a verification pass (1 to 16 tokens) on Q4_G weights kept in tiles, on NVIDIA GPUs from Ampere on.
//
// Derived from QEngine's k_verify_t and k_prefill (src/common/kernels, commit aaaec5e): MIT License, Copyright (c) 2026 Krzysztof Jagus, text below.
//
// WEIGHTS: a tile holds 16 rows, G groups of 256 columns (G even, so that the codes stay on lines of 128 bytes) in G x 132 uint4 (2112 bytes a group, against 2176 in rows):
//   G x 4 uint4 of heads, group after group: {scale, offset} fp16 of rows g and g + 8, 8 bytes, for g = 0 .. 7 (min = scale x offset)
//   G x 4 x 32 uint4 of codes: [group][pair of 64 columns][lane], the fragments of m16n8k32, sub-block 2 pair in the low nibbles, 2 pair + 1 in the high ones
//   vt_pack16 writes them from the rows and counts the blocks that they would not give back bit for bit (keep the rows of such a tensor); vt_unpack16 gives the rows again
// ACTIVATIONS: INT8 at one scale a token, the largest |value| of the row / 127 rounded to fp16, which is how the checkpoint was trained (QEngine's a8_scale):
//   q [token][K], in a group of 64 columns word [k % 4][k / 4] at k; xs [K / 256][ldt tokens]: the sums of the codes; the scales [ldt tokens] lie just before, at xs - ldt.
//   ldt: tokens rounded up to 8. The products sum integers over a group of 256 columns, and take the scale once, at the end
// OUTPUTS fp32 rows, a bias added. Up to 4 matrices on the same activations in one launch (Q, K, V, gate), or gate and up with silu(gate) * up as the output.
//   A GLU that products on tiles alone read is left in bf16 with the largest |value| of each row (Args::amax), so that vt_quant_cols need not read the rows first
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
#include <cuda_bf16.h>
#define VT_DI __device__ __forceinline__
namespace vt {
constexpr int64_t scales_len(int K, int ldt) { return ((int64_t) K / 256 + 1) * ldt; }   // floats: [ldt] scales, then the sums [K / 256][ldt]
constexpr uint32_t MAGIC_BITS = 0x4B400000u;                 // 1.5 x 2^23: an integer added to these bits is a float once MAGIC is taken away, without a conversion
constexpr float MAGIC = 12582912.f;
VT_DI void put(__nv_bfloat16 * p, float v) { *p = __float2bfloat16(v); }
VT_DI float as_out(const float *, float v) { return v; }
VT_DI float as_out(const __nv_bfloat16 *, float v) { return __bfloat162float(__float2bfloat16(v)); }
VT_DI void put(float * p, float v) { *p = v; }               // an output type of its own: an overload before this header and O
struct Part { const uint4 * w; void * dst; int64_t ld; int tiles; const float * bias; int64_t ldb; };                              // a matrix: tiles of 16 rows, rows of O (fp32) out, ld elements apart; bias: rows added to the output, ldb apart (0: one row), or null
struct Args { Part p[4]; int np, K, T, ldt; const int8_t * q; bool glu;      // glu: p[0] gate, p[1] up, the output in p[0].dst
    const float * xs;                                        // the sums of the codes [K / 256][ldt], the scales before them
    float * amax;                                            // a GLU in bf16: [T] the largest |value| of each token's row, raised by the launch (0 before it)
    int64_t ldq;                                             // vt_chunk: bytes from a row of q to the next one (the others: K)
    int groups; };                                           // K / 256, for the loop's bound at NT = 2: a value the compiler cannot tie to the strides made from K. 193 -> 167 us at 16 tokens (3090, gate + up of 19968 rows)
VT_DI float tok_scale(float peak) { return __half2float(__float2half_rn(fmaxf(__fdiv_rn(peak, 127.f), 0x1p-24f))); }   // of a row's largest |value|, the training's rounding
VT_DI void raise(float * amax, float v, int tok, int T) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (threadIdx.x % 32 < 4 && tok < T) atomicMax(reinterpret_cast<int *>(amax + tok), __float_as_int(v));
}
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
__host__ VT_DI uint4 magic4() { return make_uint4(MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS); }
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

// a row's place in its token: as it is, or, for bf16 rows that an attention reads (not a GLU) with ldb set, in heads of 128 whose dims 2 j and 2 j + 1 go to
// j and 64 + j (llama.cpp's RoPE pairs, QEngine's)
template <bool GLU, class O> VT_DI int64_t raw_dim(const int64_t row, const Part & p) {
    return !GLU && sizeof(O) == 2 && p.ldb ? (row & ~127ll) + ((row & 127) >> 1) + (row & 1) * 64 : row;
}
// 1 to 16 tokens (NT x 8), NW warps a tile. A block is a tile of 16 rows; with GLU 2 x NW warps, half of them on the gate's tile, half on the up's
// SPAN: a warp takes neighbouring groups (QEngine's way) instead of every NW-th. The 1 in the launch bounds lets the compiler take
// 124 registers instead of 80 (blocks of an SM do not matter here): 83.7 -> 81.9 us for 416 tiles of 19,968 columns, 0.13 ms a step (3090, 16 rows)
template <int NT, int NW, bool GLU, bool SPAN, class O = float> __global__ void __launch_bounds__(NW * (GLU ? 64 : 32), 1) vt_small(const __grid_constant__ Args a) {
    constexpr int NB = GLU ? 2 * NW : NW;
    constexpr bool PEAK = GLU && sizeof(O) == 2;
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
    const int ng = NT > 1 ? a.groups : G;                    // at NT = 1 the other form is the fast one: 172 -> 162 us at 8 tokens
    const int gb = SPAN ? wi * ng / NW : wi, ge = SPAN ? (wi + 1) * ng / NW : ng, st = SPAN ? 1 : NW;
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
                for (int n = 0; n < NT; ++n) {
                    if (c + h) mma_on(cc[n], a0, a1, a2, a3, h ? v[n].z : v[n].x, h ? v[n].w : v[n].y); else mma(cc[n], a0, a1, a2, a3, v[n].x, v[n].y, mq);
                }
            }
        }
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
            if (tok < a.T) { const float z = a.xs[tok - a.ldt]; o[0][j] *= z; if (GLU) o[GLU ? 1 : 0][j] *= z; if (PEAK) mv[j & 1] = fmaxf(mv[j & 1], fabsf(as_out((const O *) nullptr, silu(o[0][j]) * o[GLU ? 1 : 0][j]))); }
            if (tok < a.T) { const int64_t row = tile * 16 + g + (j >> 1) * 8; put(static_cast<O *>(a.p[pi].dst) + tok * a.p[pi].ld + raw_dim<GLU, O>(row, a.p[pi]), (GLU ? silu(o[0][j]) * o[GLU ? 1 : 0][j] : o[0][j]) + (a.p[pi].bias ? a.p[pi].bias[tok * a.p[pi].ldb + row] : 0.f)); }
        }
        if (PEAK)
#pragma unroll
            for (int e = 0; e < 2; ++e) raise(a.amax, mv[e], 8 * n + 2 * t + e, a.T);
    }
}

// 9 to 32 tokens: a ring of stages of 64 columns in shared memory, filled by cp.async, a barrier a stage. RW warps of MR tiles by TW warps of NT x 8 tokens.
// Units of work are taken from a counter; the last ones are cut along K so that the blocks end together. ctr: 1 + units uint32 at zero before the first launch, ws: partial sums
VT_DI unsigned sma(const void * p) { return (unsigned) __cvta_generic_to_shared(p); }
VT_DI void cp16(unsigned s, const void * g, bool ok = true) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(g), "r"(ok ? 16 : 0) : "memory"); }
VT_DI uint4 lds4(unsigned s) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(s) : "memory"); return v; }
struct Plan { int grid, full, parts, total, rgrp; };
template <int MR, int NT, int RW, int TW> struct Ring {
    static constexpr int VT = RW * MR, TOK = TW * NT * 8, TH = RW * TW * 32, W = RW * TW, WB = VT * 512, ST = WB + TOK * 64;      // a stage: 64 columns of the tiles and the tokens
    static constexpr int HB = 64, HR = VT * HB, RB = HR + TOK * 4, TAIL = 4 * RB + 16 + 16 * 8;                      // a record: a group's heads and {d, sum}; 4 of them
    // above 32 tokens: 4 stages, and at 64 the next one is asked for before the products (1; 2: the slot alone given back before), 3090: Q, K, V and the gate
    // 61.7 -> 55.1 us, down 122.5 -> 115.5, gate + up 196.3 -> 193.7, o 37.9 -> 35.6; at 48 tokens 0 to -4.5 % with 4 stages, nothing more with EARLY
    static constexpr int SMAX = TOK > 32 ? 4 : 7, EARLY = TOK != 64 ? 0 : MR == 1 ? 2 : 1;
    static constexpr int S = (101376 - TAIL) / ST > SMAX ? SMAX : (101376 - TAIL) / ST, SMEM = S * ST + TAIL, PART = TH * MR * NT;
    static_assert(S >= 4, "at least four stages");
};
VT_DI void ld16f(const float * p, float (&u)[16]);
template <int MR, int NT, int RW, int TW, bool GLU, class O = float> __global__ void __launch_bounds__(RW * TW * 32, 1) vt_ring(const __grid_constant__ Args a, const __grid_constant__ Plan pl, unsigned * __restrict__ ctr, uint4 * __restrict__ ws) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800           // as mma
    __trap();
#else
    using R = Ring<MR, NT, RW, TW>;
    constexpr bool PEAK = GLU && sizeof(O) == 2;
    static_assert(!GLU || MR % 2 == 0, "gate and up side by side");
    extern __shared__ __align__(128) char sm[];
    __shared__ int s_u, s_last;
    constexpr int S = R::S, TH = R::TH, NX = (R::TOK * 4 + TH - 1) / TH, NW = (R::VT * 32 + TH - 1) / TH, NRW = R::HR / 16, NR = NRW + R::TOK / 4, H = 4;
    const unsigned s0 = sma(sm), r0 = s0 + S * R::ST, q0 = r0 + 4 * R::RB, b0 = q0 + 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rw = warp / TW, tw = warp % TW;
    const int G = a.K / 256, nvt = GLU ? 2 * a.p[0].tiles : tiles_of(a), nrb = (nvt + R::VT - 1) / R::VT, ntb = (a.T + R::TOK - 1) / R::TOK;
    auto loc = [&](int v, int & pi) { if (GLU) { pi = v & 1; return v >> 1; } pi = 0; while (pi + 1 < a.np && v >= a.p[pi].tiles) v -= a.p[pi++].tiles; return v; };
    if (tid == 0) {
        *reinterpret_cast<uint4 *>(sm + S * R::ST + 4 * R::RB) = magic4();
        for (int i = 0; i < S; ++i) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(b0 + i * 8), "r"(TH) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(b0 + (S + i) * 8), "r"(R::W) : "memory");
        }
    }
    auto wait = [&](unsigned bar, unsigned parity) {
        uint32_t ok;
        do { asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); } while (!ok);
    };
    const unsigned wl = s0 + (rw * MR * 32 + lane) * 16, xl = s0 + R::WB + ((tw * NT * 8 + g) * 4 + t) * 16, hl = r0 + rw * MR * R::HB + g * (R::HB / 8), dl = r0 + R::HR + (tw * NT * 8 + 2 * t) * 4;
    int ii = 0, is = 0, ci = 0, cs = 0;
    for (;;) {
        if (tid == 0) s_u = (int) atomicInc(ctr, pl.total + pl.grid - 1);        // a launch takes total + grid tickets: back at 0 by itself
        __syncthreads();
        const int u = s_u;
        if (u >= pl.total) break;
        const bool whole = u < pl.full;
        const int piece = whole ? 0 : (u - pl.full) % pl.parts, unit = whole ? u : pl.full + (u - pl.full) / pl.parts;
        const int gb = whole ? 0 : piece * G / pl.parts, ge = whole ? G : (piece + 1) * G / pl.parts, NK = (ge - gb) * 4;
        const int grp = unit / (pl.rgrp * ntb), gsz = min(pl.rgrp, nrb - grp * pl.rgrp), ix = unit - grp * pl.rgrp * ntb;
        const int v0 = (grp * pl.rgrp + ix % gsz) * R::VT, tok0 = ix / gsz * R::TOK, nt = min(R::TOK, a.T - tok0), nv = min(R::VT, nvt - v0);
        auto tileof = [&](int k) { int pi; const int tl = loc(v0 + (k < nv ? k : 0), pi); return a.p[pi].w + (int64_t) tl * G * 132; };
        const uint4 * wg[NW]; const int8_t * xg[NX]; bool wok[NW], xok[NX];
#pragma unroll
        for (int i = 0; i < NW; ++i) { const int p = tid + i * TH; wok[i] = (p >> 5) < nv; wg[i] = tileof(p >> 5) + G * 4 + (int64_t) gb * 128 + (p & 31); }
#pragma unroll
        for (int i = 0; i < NX; ++i) { const int p = tid + i * TH; xok[i] = (p >> 2) < nt; xg[i] = a.q + (int64_t) (tok0 + (xok[i] ? p >> 2 : 0)) * a.K + gb * 256 + (p & 3) * 16; }
        const uint4 * hg = tid < NRW ? tileof(tid / H) + tid % H : nullptr;      // (all the heads in the first pass of TH threads, or the rest below)
        auto records = [&](int gr) {
            const unsigned d = r0 + (gr & 3) * R::RB;
#pragma unroll
            for (int i0 = 0; i0 < NR; i0 += TH) {
                const int i = i0 + tid;
                if (i < NRW) cp16(d + i * 16, (i0 ? tileof(i / H) + i % H : hg) + (int64_t) gr * 4);
                else if (i < NR) { const int p = (i - NRW) * 4; cp16(d + i * 16, a.xs + (int64_t) gr * a.ldt + tok0 + (p < nt ? p : 0)); }
            }
        };
        int kg = 0;                                          // the stage's place in its group: 4 stages of weights, then the next group's heads
        auto issue = [&](int k) {
            if (is) wait(b0 + (S + ii) * 8, (is - 1) & 1);
            const unsigned d = s0 + ii * R::ST;
#pragma unroll
            for (int i = 0; i < NW; ++i) { if (NW * TH == R::VT * 32 || tid + i * TH < R::VT * 32) cp16(d + (tid + i * TH) * 16, wg[i], wok[i]); wg[i] += 32; }
#pragma unroll
            for (int i = 0; i < NX; ++i) { if (NX * TH == R::TOK * 4 || tid + i * TH < R::TOK * 4) cp16(d + R::WB + (tid + i * TH) * 16, xg[i], xok[i]); xg[i] += 64; }
            if (k == 0) records(gb);
            if (kg == 3 && k + 1 < NK) records(gb + (k >> 2) + 1);
            kg = (kg + 1) & 3;
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(b0 + ii * 8) : "memory");
            if (++ii == S) ii = 0, ++is;
        };
#pragma unroll 1
        for (int k = 0; k < S - 1 && k < NK; ++k) issue(k);
        float f[MR][NT][4];
#pragma unroll
        for (int r = 0; r < MR; ++r)
#pragma unroll
            for (int n = 0; n < NT; ++n) f[r][n][0] = f[r][n][1] = f[r][n][2] = f[r][n][3] = 0.f;
        const uint4 mq = lds4(q0);
#pragma unroll 1
        for (int gr = gb; gr < ge; ++gr) {
            const unsigned ro = (gr & 3) * R::RB;
            Head hd[MR][2]; uint32_t cc[MR][NT][4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int k = (gr - gb) * 4 + h;
                wait(b0 + ci * 8, cs & 1);
                if (h == 0)
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        uint2 x; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(x.x), "=r"(x.y) : "r"(hl + ro + r * R::HB) : "memory");
                        hd[r][0].set(x.x), hd[r][1].set(x.y);
                    }
                const unsigned so = ci * R::ST;
                uint4 w[MR], v[NT];
#pragma unroll
                for (int r = 0; r < MR; ++r) w[r] = lds4(wl + so + r * 512);
#pragma unroll
                for (int n = 0; n < NT; ++n) v[n] = lds4(xl + so + n * 512);
                float2 u[NT];
                if (h == 3)
#pragma unroll
                    for (int n = 0; n < NT; ++n) asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(u[n].x), "=f"(u[n].y) : "r"(dl + ro + n * 32) : "memory");
                auto back = [&]() {
                    if (lane == 0) { unsigned long long z; asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(z) : "r"(b0 + (S + ci) * 8) : "memory"); }
                    if (++ci == S) ci = 0, ++cs;
                };
                if (R::EARLY) back();
                if (R::EARLY == 1 && k + S - 1 < NK) issue(k + S - 1);
#pragma unroll
                for (int b = 0; b < 2; ++b) {
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        const uint32_t a0 = w[r].x >> 4 * b & NIB, a1 = w[r].y >> 4 * b & NIB, a2 = w[r].z >> 4 * b & NIB, a3 = w[r].w >> 4 * b & NIB;
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            if (h + b) mma_on(cc[r][n], a0, a1, a2, a3, b ? v[n].z : v[n].x, b ? v[n].w : v[n].y); else mma(cc[r][n], a0, a1, a2, a3, v[n].x, v[n].y, mq);
                        }
                    }
                }
                if (h == 3)
#pragma unroll
                    for (int n = 0; n < NT; ++n)
#pragma unroll
                        for (int r = 0; r < MR; ++r) add_tok(f[r][n], cc[r][n], hd[r][0].at(), hd[r][1].at(), u[n]);
                if (!R::EARLY) back();
                if (R::EARLY != 1 && k + S - 1 < NK) issue(k + S - 1);
            }
        }
        if (!whole && pl.parts > 1) {                        // a piece: its sums wait in ws, the last to come adds them in their order (the result does not depend on who is last)
            const int j = unit - pl.full;
            float4 * p = reinterpret_cast<float4 *>(ws) + ((int64_t) j * pl.parts + piece) * R::PART + tid * MR * NT;
#pragma unroll
            for (int r = 0; r < MR; ++r)
#pragma unroll
                for (int n = 0; n < NT; ++n) p[r * NT + n] = make_float4(f[r][n][0], f[r][n][1], f[r][n][2], f[r][n][3]);
            __threadfence();
            __syncthreads();
            if (tid == 0) { s_last = (int) atomicInc(ctr + 1 + j, pl.parts - 1); __threadfence(); }
            __syncthreads();
            if (s_last != pl.parts - 1) continue;
#pragma unroll
            for (int r = 0; r < MR; ++r)
#pragma unroll
                for (int n = 0; n < NT; ++n) f[r][n][0] = f[r][n][1] = f[r][n][2] = f[r][n][3] = 0.f;
#pragma unroll 1
            for (int q = 0; q < pl.parts; ++q)
#pragma unroll
                for (int r = 0; r < MR; ++r)
#pragma unroll
                    for (int n = 0; n < NT; ++n) { const uint4 v = __ldcg(ws + ((int64_t) j * pl.parts + q) * R::PART + tid * MR * NT + r * NT + n); f[r][n][0] += __uint_as_float(v.x), f[r][n][1] += __uint_as_float(v.y), f[r][n][2] += __uint_as_float(v.z), f[r][n][3] += __uint_as_float(v.w); }
        }
#pragma unroll
        for (int r = 0; r < MR; r += GLU ? 2 : 1) {
            const int k = rw * MR + r;
            if (k >= nv) continue;
            int pi; const int tl = loc(v0 + k, pi);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                float mv[2] = {0.f, 0.f};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int tk = tok0 + (tw * NT + n) * 8 + 2 * t + (j & 1), row = tl * 16 + g + (j >> 1) * 8; const Part & p = a.p[pi];
                    if (tk - tok0 < nt) { const float z = a.xs[tk - a.ldt]; f[r][n][j] *= z; if (GLU) f[GLU ? r + 1 : r][n][j] *= z; if (PEAK) mv[j & 1] = fmaxf(mv[j & 1], fabsf(as_out((const O *) nullptr, silu(f[r][n][j]) * f[GLU ? r + 1 : r][n][j]))); }
                    if (tk - tok0 < nt) put(static_cast<O *>(p.dst) + tk * p.ld + raw_dim<GLU, O>(row, p), (GLU ? silu(f[r][n][j]) * f[GLU ? r + 1 : r][n][j] : f[r][n][j]) + (p.bias ? p.bias[tk * p.ldb + row] : 0.f));
                }
                if (PEAK)
#pragma unroll
                    for (int e = 0; e < 2; ++e) raise(a.amax, mv[e], tok0 + (tw * NT + n) * 8 + 2 * t + e, a.T);
            }
        }
    }
#endif
}
// 17 to 32 tokens, up to 8 tiles an SM: QEngine's round of a step (its k_round with 256 columns a stage). A block owns a range of the tiles and takes them through all the
// columns, W tiles by TW warps each, a warp NE of the row tiles; the loads of a stage come before its products. HW: with one round, the warps that no tile is left for
// copy the rows' bytes and the groups' records of every stage. No tickets, no partial sums
constexpr int RD_SMAX = 10, RD_REC = 8;                      // RD_REC: groups whose heads and sums are in shared memory
template <int NT, int W, int TW> struct Round {
    static constexpr int TOK = NT * 8, TH = W * TW * 32, WB = W * 2048, ST = WB + TOK * 256, HB = W * 64, RB = HB + TOK * 4, TAIL = RD_REC * RB + 16 + 2 * RD_SMAX * 8;
    static constexpr int FIT = (100352 - TAIL) / ST, S = FIT > RD_SMAX ? RD_SMAX : FIT, SMEM = S * ST + TAIL;
    static_assert(S >= 3, "at least three stages");
};
template <int NT, int W, int TW, bool HW, class O = float> __global__ void __launch_bounds__(W * TW * 32, 1) vt_round(const __grid_constant__ Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800           // as mma
    __trap();
#else
    using P = Round<NT, W, TW>;
    constexpr int NE = (NT + TW - 1) / TW, S = P::S, DEPTH = 2;
    extern __shared__ __align__(128) char sm[];
    const unsigned s0 = sma(sm), r0 = s0 + S * P::ST, q0 = r0 + RD_REC * P::RB, b0 = q0 + 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, G = a.K / 256, nb = gridDim.x, b = blockIdx.x, all = tiles_of(a), nt = a.T;
    const int t0 = (int) ((int64_t) all * b / nb), t1 = (int) ((int64_t) all * (b + 1) / nb), n = t1 - t0, nr = (n + W - 1) / W, most = nr ? (n + nr - 1) / nr : 0, na = TW * most, A = na * 32;
    if (!nr) return;
    const int nhw = HW && nr == 1 ? W * TW - na : 0, ts = warp / TW, tw = warp % TW, e0 = tw * NE;
    auto wait = [&](unsigned bar, unsigned parity) {
        uint32_t ok;
        do { asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); } while (!ok);
    };
    if (tid == 0) {
        *reinterpret_cast<uint4 *>(sm + S * P::ST + RD_REC * P::RB) = magic4();
        for (int i = 0; i < S; ++i) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(b0 + i * 8), "r"(A + nhw * 32) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(b0 + (S + i) * 8), "r"(na) : "memory");
        }
    }
    __syncthreads();
    auto part_of = [&](int v, int & pi) { pi = 0; while (pi + 1 < a.np && v >= a.p[pi].tiles) v -= a.p[pi++].tiles; return v; };
    auto tile_at = [&](int v) { int pi; const int tl = part_of(v, pi); return a.p[pi].w + (int64_t) tl * G * 132; };
    if (warp >= na) {
        if (nhw) {                                           // a helper: as far ahead as the ring has room
            const int hq = (warp - na) * 32 + lane, HT = nhw * 32, nrw = n * 4;
            int hi = 0, hs = 0;
#pragma unroll 1
            for (int k = 0; k < G; ++k) {
                if (hs) wait(b0 + (S + hi) * 8, (hs - 1) & 1);
                const unsigned d = s0 + hi * P::ST;
#pragma unroll 1
                for (int q = hq; q < P::TOK * 16; q += HT) {
                    const int c = q / (P::TOK * 4), z = q % (P::TOK * 4), row = z >> 2;
                    cp16(d + P::WB + c * P::TOK * 64 + z * 16, a.q + (int64_t) (row < nt ? row : 0) * a.K + (z & 3) * 16 + (int64_t) (k * 4 + c) * 64, row < nt);
                }
#pragma unroll 1
                for (int w = 0; w < 2; ++w) {
                    const int j = w == 0 ? (k == 0 ? 0 : -1) : (k + 1 < G ? k + 1 : -1);
                    if (j < 0) continue;
                    const unsigned e = r0 + (j & (RD_REC - 1)) * P::RB;
#pragma unroll 1
                    for (int q = hq; q < nrw + P::TOK / 4; q += HT) {
                        if (q < nrw) cp16(e + q * 16, tile_at(t0 + (q >> 2)) + j * 4 + (q & 3));
                        else { const int v = (q - nrw) * 4; cp16(e + P::HB + v * 4, a.xs + (int64_t) j * a.ldt + (v < nt ? v : 0)); }
                    }
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(b0 + hi * 8) : "memory");
                if (++hi == S) hi = 0, ++hs;
            }
        }
        return;
    }
    const unsigned wl = s0 + (ts * 32 + lane) * 16, xl = s0 + P::WB + (g * 4 + t) * 16 + e0 * 512, scl = r0 + (ts * 8 + g) * 8, xsl = r0 + P::HB + 2 * t * 4 + e0 * 32;   // (a row tile past NT: bytes nobody uses)
    const int NRW = most * 4;
    const uint4 mq = lds4(q0);
    int ii = 0, is = 0, ci = 0, cs = 0;
#pragma unroll 1
    for (int r = 0; r < nr; ++r) {
        const int tile0 = t0 + (int) ((int64_t) n * r / nr), ntile = t0 + (int) ((int64_t) n * (r + 1) / nr) - tile0;
        const bool wok = ts < ntile;
        int pi; const int tl = part_of(tile0 + (wok ? ts : 0), pi);
        const uint4 * const wg = a.p[pi].w + (int64_t) tl * G * 132 + G * 4 + lane;
        const uint4 * const hg = tid < NRW ? tile_at(tile0 + ((tid >> 2) < ntile ? tid >> 2 : 0)) + (tid & 3) : nullptr;
        const int8_t * xg[NT]; bool xok[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) { const int q = tid + i * A; xok[i] = (q >> 2) < nt; xg[i] = a.q + (int64_t) (xok[i] ? q >> 2 : 0) * a.K + (q & 3) * 16; }
        auto records = [&](int j) {
            const unsigned d = r0 + (j & (RD_REC - 1)) * P::RB;
            if (tid < NRW) cp16(d + tid * 16, hg + j * 4);
            else if (tid - NRW < P::TOK / 4) { const int q = (tid - NRW) * 4; cp16(d + P::HB + q * 4, a.xs + (int64_t) j * a.ldt + (q < nt ? q : 0)); }
        };
        auto issue = [&](int k) {
            if (is) wait(b0 + (S + ii) * 8, (is - 1) & 1);
            const unsigned d = s0 + ii * P::ST;
#pragma unroll
            for (int c = 0; c < 4; ++c) if (c % TW == tw) cp16(d + c * (P::WB / 4) + (ts * 32 + lane) * 16, wg + (k * 4 + c) * 32, wok);
            if (!nhw) {
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                    for (int c = 0; c < 4; ++c) if (tid + i * A < P::TOK * 4) cp16(d + P::WB + c * P::TOK * 64 + (tid + i * A) * 16, xg[i] + (k * 4 + c) * 64, xok[i]);
                if (k == 0) records(0);
                if (k + 1 < G) records(k + 1);
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(b0 + ii * 8) : "memory");
            if (++ii == S) ii = 0, ++is;
        };
#pragma unroll 1
        for (int k = 0; k < DEPTH && k < G; ++k) issue(k);
        float f[NE][4];
#pragma unroll
        for (int e = 0; e < NE; ++e) f[e][0] = f[e][1] = f[e][2] = f[e][3] = 0.f;
#pragma unroll 1
        for (int gr = 0; gr < G; ++gr) {
            wait(b0 + ci * 8, cs & 1);
            uint4 w[4], v[4][NE]; uint32_t cc[NE][4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                w[c] = lds4(wl + ci * P::ST + c * (P::WB / 4));
#pragma unroll
                for (int e = 0; e < NE; ++e) v[c][e] = lds4(xl + ci * P::ST + c * P::TOK * 64 + e * 512);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t a0 = w[c].x >> 4 * h & NIB, a1 = w[c].y >> 4 * h & NIB, a2 = w[c].z >> 4 * h & NIB, a3 = w[c].w >> 4 * h & NIB;
#pragma unroll
                    for (int e = 0; e < NE; ++e) {
                        if (c + h) mma_on(cc[e], a0, a1, a2, a3, h ? v[c][e].z : v[c][e].x, h ? v[c][e].w : v[c][e].y); else mma(cc[e], a0, a1, a2, a3, v[c][e].x, v[c][e].y, mq);
                    }
                }
            const unsigned ro = (gr & (RD_REC - 1)) * P::RB;
            uint2 z; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(z.x), "=r"(z.y) : "r"(scl + ro) : "memory");
            Head h0, h1; h0.set(z.x), h1.set(z.y);
#pragma unroll
            for (int e = 0; e < NE; ++e) {
                float2 u; asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(u.x), "=f"(u.y) : "r"(xsl + ro + e * 32) : "memory");
                add_tok(f[e], cc[e], h0.at(), h1.at(), u);
            }
            if (lane == 0) { unsigned long long y; asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(y) : "r"(b0 + (S + ci) * 8) : "memory"); }   // after the records too
            if (++ci == S) ci = 0, ++cs;
            if (gr + DEPTH < G) issue(gr + DEPTH);
        }
        if (!wok) continue;
        const Part & p = a.p[pi];
#pragma unroll
        for (int e = 0; e < NE; ++e)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tk = (e0 + e) * 8 + 2 * t + (j & 1);
                if (tk < nt) { const int64_t row = tl * 16 + g + (j >> 1) * 8; put(static_cast<O *>(p.dst) + tk * p.ld + raw_dim<false, O>(row, p), f[e][j] * a.xs[tk - a.ldt]); }
            }
    }
#endif
}
// units of work of a product and how the last round is cut: a piece costs its groups and about 12 more (QEngine's pf_plan); cut: the most pieces x units whose sums fit ws
template <class R> inline Plan vt_plan(int vtiles, int G, int T, int grid, int rgrp, size_t ws_bytes) {
    const int units = (vtiles + R::VT - 1) / R::VT * ((T + R::TOK - 1) / R::TOK), rem = units % grid;
    Plan p{grid, units - rem, 1, 0, rgrp < 1 ? 1 : rgrp};
    double best = 1e30;
    for (int q = 1; rem && (q == 1 || (q <= 24 && q <= G / 2 && (size_t) rem * q * R::PART * 16 <= ws_bytes)); ++q) {
        const double t = (rem * q + grid - 1) / grid * ((double) G / q + 12.);
        if (t < 0.99 * best) best = t, p.parts = q;
    }
    p.total = p.full + rem * p.parts;
    return p;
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
