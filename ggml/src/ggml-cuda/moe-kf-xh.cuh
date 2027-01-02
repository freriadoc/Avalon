#pragma once
// QEngine's FP16 products (xh_*: src/models/qfn/kernels/gemv_h16.cuh, moe.cuh; MIT, Copyright (c) Krzysztof Jagus, licenses/LICENSE-qengine): activations
// over XH_SCALE in FP16, 16 rows by 8 tokens an MMA, the sums of 64 columns in FP16, then in FP32. Shared by moe-kf.cu and moe-kf-prompt.cu
#ifndef GGML_USE_HIP
namespace kfx {
constexpr float XH_SCALE = 16.0f, XH_CLAMP = 2047.0f;
__device__ __forceinline__ int xh_pos(int k) { return (k & ~63) | (k & 1) | ((k >> 2) & 14) | ((k & 6) << 3); }
__device__ __forceinline__ void store_xh(__half * row, int k, float v) {
    row[xh_pos(k)] = __float2half_rn(fminf(fmaxf(v, -XH_CLAMP), XH_CLAMP)*(1.0f/XH_SCALE));
}
__device__ __forceinline__ float kf_silu(float x) { return x/(1.0f + __expf(-x)); }
__device__ __forceinline__ void xh_mma(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void xh_mma_f32(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {   // the same with FP32 sums: no flush every 64 columns where the scale holds for 256
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ uint32_t kf_prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
constexpr uint32_t kKfLo0 = 0x7a9978e3u, kKfLo1 = 0x0010bb54u, kKfHi0 = 0x413f3c35u, kKfHi1 = 0x48464443u;
__device__ __forceinline__ void xh_dequant_kf(uint32_t q, uint32_t a[4]) {
    const uint32_t s0 = q & 0x7777u, s1 = (q >> 16) & 0x7777u;
    const uint32_t lo0 = kf_prmt(kKfLo0, kKfLo1, s0), hi0 = kf_prmt(kKfHi0, kKfHi1, s0) | (q & 0x80808080u);
    const uint32_t lo1 = kf_prmt(kKfLo0, kKfLo1, s1), hi1 = kf_prmt(kKfHi0, kKfHi1, s1) | ((q << 4) & 0x80808080u);
    a[0] = kf_prmt(lo0, hi0, 0x5140u);
    a[1] = kf_prmt(lo0, hi0, 0x7362u);
    a[2] = kf_prmt(lo1, hi1, 0x5140u);
    a[3] = kf_prmt(lo1, hi1, 0x7362u);
}
__device__ __forceinline__ uint32_t s8x2_h16(uint32_t t) {
    uint32_t v = ((t ^ 0x00800080u) & 0x00FF00FFu) | 0x64006400u;
    const __half2 h = __hfma2(*reinterpret_cast<__half2 *>(&v), __float2half2_rn(0.0625f), __float2half2_rn(-72.f));
    return *reinterpret_cast<const uint32_t *>(&h);
}
__device__ __forceinline__ void xh_dequant_w8(uint32_t lo, uint32_t hi, uint32_t a[4]) {
    a[0] = s8x2_h16(__byte_perm(lo, 0, 0x4140));
    a[1] = s8x2_h16(__byte_perm(lo, 0, 0x4342));
    a[2] = s8x2_h16(__byte_perm(hi, 0, 0x4140));
    a[3] = s8x2_h16(__byte_perm(hi, 0, 0x4342));
}
__device__ __forceinline__ void xh_flush(float acc[4], uint32_t h[2], float sg, float sg8) {
    const float2 lo = __half22float2(*reinterpret_cast<__half2 *>(&h[0]));
    const float2 hi = __half22float2(*reinterpret_cast<__half2 *>(&h[1]));
    acc[0] = __fmaf_rn(lo.x, sg, acc[0]);
    acc[1] = __fmaf_rn(lo.y, sg, acc[1]);
    acc[2] = __fmaf_rn(hi.x, sg8, acc[2]);
    acc[3] = __fmaf_rn(hi.y, sg8, acc[3]);
}

// ---- rows of IQ4_K, IQ5_K, IQ6_K read as they are (moe-kf.cu)
template <int B> constexpr size_t IQ_ROW = (size_t) (B == 4 ? 144 : B == 5 ? 176 : 212);   // 256 weights
constexpr float IQU = 1.0f/2048.0f;
__device__ __forceinline__ uint32_t iq_sel4(const uint32_t q16) {     // 4 codes (nibbles) -> 4 bytes, value + 128
    const uint32_t s = q16 & 0x7777u, h = q16 & 0x8888u;
    const uint32_t lo = kf_prmt(0x3f2d1801u, 0x766a5d4fu, s), hi = kf_prmt(0xa6998d81u, 0xf1d9c5b5u, s);
    const uint32_t m = kf_prmt(0u, 0x80808080u, h | (h >> 1));
    return (lo & ~m) | (hi & m);
}
__device__ __forceinline__ uint32_t h2u(const __half2 h) { return *reinterpret_cast<const uint32_t *>(&h); }
__device__ __forceinline__ __half2 u2h(const uint32_t u) { return *reinterpret_cast<const __half2 *>(&u); }
template <int B> struct iqp;
template <> struct iqp<5> { static constexpr float S = 0.31201171875f, O = -359.75f, A = 2.279296875f, Bc = 0.00363922119140625f, C = 0.0006160736083984375f; };
template <> struct iqp<6> { static constexpr float S = 0.045623779296875f, O = -52.71875f, A = 15.109375f, Bc = 0.1773681640625f, C = 0.1988525390625f; };
template <int B> __device__ __forceinline__ uint32_t iq_poly(const uint32_t raw, const __half2 mg, const __half2 ls, const __half2 of) {
    const __half2 t = __hfma2(u2h(raw), __float2half2_rn(iqp<B>::S), __float2half2_rn(iqp<B>::O));
    __half2 h = __hfma2(t, __float2half2_rn(iqp<B>::C), __float2half2_rn(iqp<B>::Bc));
    h = __hfma2(h, t, __float2half2_rn(iqp<B>::A));
    return h2u(__hfma2(__hfma2(h, t, mg), ls, of));
}
__device__ __forceinline__ uint32_t iq_sh(const uint32_t v, const int l) { return l >= 0 ? v << l : v >> -l; }
template <int B> __host__ __device__ __forceinline__ int iqr_pos(const int k) {   // a column's place among the activations
    const int c = k & 255; int u, w, n, h;
    if (B == 4) { u = c >> 5; h = (c >> 4) & 1; w = (c >> 2) & 3; n = c & 3; }
    else        { u = 2*(c >> 6) + ((c >> 4) & 1); h = (c >> 5) & 1; w = (c >> 2) & 3; n = c & 3; }
    const int i = 8*(u >> 2) + 2*w + h, s = (n >> 1) + 2*(n & 1);   // bytes 0, 2 : the fragment's first word; 1, 3 : its second
    return (k & ~255) + 64*(i >> 2) + 16*(u & 3) + 4*(i & 3) + s;
}
template <int B> constexpr int IQR_BB = B == 4 ? 144 : B == 5 ? 176 : 212;
template <int B> struct iqr_row { uint32_t d, s; uint4 q[2]; uint4 h[2]; };   // d: the block's scale, then the extra bits, the lane's first; s: piece t's two scales then t + 4's, a byte each (iq4: their low nibbles, then the high bits). Two words: with five, iq5's gate + up spilled
__device__ __forceinline__ uint4 ld4(const char * p) { const uint32_t * u = (const uint32_t *) p; return make_uint4(__ldg(u), __ldg(u + 1), __ldg(u + 2), __ldg(u + 3)); }
__device__ __forceinline__ uint4 sr4(const uint4 v, const int n) { return make_uint4(v.x >> n, v.y >> n, v.z >> n, v.w >> n); }
template <int B> __device__ __forceinline__ void iqr_load(const char * b, const int t, iqr_row<B> & r) {
    if (B == 6) {
        const uint32_t d = __ldg((const uint32_t *) b); r.d = (d & 0xffffu) | ((d >> (4*(t >> 1) + (t & 1))) & 0xffff0000u);
        const uint32_t * s = (const uint32_t *) (b + 4) + (t >> 1); r.s = kf_prmt(__ldg(s) >> (8*(t & 1)), __ldg(s + 2) >> (8*(t & 1)), 0x6420u);
        r.q[0] = ld4(b + 20 + 16*t); r.q[1] = ld4(b + 84 + 16*t);
        r.h[0] = sr4(ld4(b + 148 + 16*(t & 1)), 4*(t >> 1)); r.h[1] = sr4(ld4(b + 180 + 16*(t & 1)), 4*(t >> 1));
    } else {
        const uint4 v = __ldg((const uint4 *) b);
        const int i0 = B == 4 ? 2*t : 4*(t >> 1) + (t & 1);   // the piece's first scale
        r.d = (v.x & 0xffffu) | ((v.x >> i0) & 0xffff0000u);
        const uint32_t x = v.z >> (4*i0), y = v.w >> (4*i0), z = v.y >> (2*i0);   // the low 4 bits of the scales, the high 2
        r.s = B == 4 ? (x & 0xffu) | ((y & 0xffu) << 16) | ((z & 0x000f000fu) << 8)
                     : (x & 0x0f0fu) | ((y & 0x0f0fu) << 16) | ((z & 0x00030003u) << 4) | ((z & 0x00300030u) << 8);
        r.q[0] = __ldg((const uint4 *) (b + 16 + 16*t)); r.q[1] = __ldg((const uint4 *) (b + 80 + 16*t));
        if (B == 5) {   // half of these bits are the lane's: two words in one
            const uint4 u = sr4(__ldg((const uint4 *) (b + 144 + 16*(t & 1))), 2*(t >> 1));
            r.h[0].x = (u.x & 0x33333333u) | ((u.y & 0x33333333u) << 2); r.h[0].y = (u.z & 0x33333333u) | ((u.w & 0x33333333u) << 2);
        }
    }
}
__device__ __forceinline__ uint32_t w4(const uint4 & v, const int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// the two fragment words (bytes 0, 2 and 1, 3) of a row for piece e, word w, nibble h
template <int B> __device__ __forceinline__ void iqr_dequant(const iqr_row<B> & r, const int t, const int e, const int w, const int h, uint32_t & a0, uint32_t & a1) {
    constexpr float U = B == 6 ? 1.0f/8192.0f : 1.0f/2048.0f;
    const uint32_t q = w4(r.q[e], w);
    constexpr int HS = B == 4 ? 1 : 2;   // from nibble 0's scale to nibble 1's
    const uint32_t ex = (r.d >> (16 + 8*e + HS*h)) & 1u;
    const uint32_t s = B == 4 ? ((r.s >> (16*e + 4*h)) & 15u) | (((r.s >> (16*e + 8 + 2*h)) & 3u) << 4) : (r.s >> (16*e + 8*h)) & 0xffu;
    __half2 ls;
    if (B == 6) {
        ls = __hfma2(u2h((s ^ 0x80u)*0x00010001u | 0x64006400u), __float2half2_rn(U), __float2half2_rn(-1152.0f*U));
    } else {
        ls = __hfma2(u2h(s*0x00010001u | 0x64006400u), __float2half2_rn(U), __float2half2_rn(-1056.0f*U));
    }
    if (B == 4) {
        const __half2 of = __hmul2(ls, __float2half2_rn(-1152.0f));
        const uint32_t v0 = iq_sel4(q), v1 = iq_sel4(q >> 16);               // bytes: columns n, n + 16, n + 1, n + 17
        const uint32_t lo = kf_prmt(v0, v1, h ? 0x7351u : 0x6240u) + ex*0x04040404u;   // the nibble's four columns: n = 0, 2, 1, 3
        a0 = h2u(__hfma2(u2h(kf_prmt(lo, 0x64646464u, 0x4140u)), ls, of));
        a1 = h2u(__hfma2(u2h(kf_prmt(lo, 0x64646464u, 0x4342u)), ls, of));
    } else {
        const __half2 of = __hmul2(ls, __float2half2_rn(-1536.0f)), mg = u2h(0x66006600u + ex*(B == 5 ? 0x00020002u : 0x00010001u));
        uint32_t raw[2];
#pragma unroll
        for (int o = 0; o < 2; o++) {
            if (B == 5) raw[o] = (iq_sh(q, 3 - 4*h - 8*o) & 0x00780078u) | 0x64006400u | (iq_sh((w >> 1) ? r.h[0].y : r.h[0].x, 7 - (4*e + h + 8*o) - 2*(w & 1)) & 0x00800080u);
            else        raw[o] = (iq_sh(q, 2 - 4*h - 8*o) & 0x003c003cu) | 0x64006400u | (iq_sh(w4(r.h[e], w), 6 - (2*h + 8*o)) & 0x00c000c0u);
        }
        a0 = iq_poly<B == 6 ? 6 : 5>(raw[0], mg, ls, of);
        a1 = iq_poly<B == 6 ? 6 : 5>(raw[1], mg, ls, of);
    }
}
template <int B> __device__ __forceinline__ void iqr_sum(float acc[4], const float fs[4], const iqr_row<B> & a, const iqr_row<B> & b) {   // the sums of 256 columns times the two rows' scales
    constexpr float U = XH_SCALE*(B == 6 ? 8192.0f : 2048.0f);
    const float da = __half2float(__low2half(u2h(a.d)))*U, db = __half2float(__low2half(u2h(b.d)))*U;
    acc[0] = __fmaf_rn(fs[0], da, acc[0]);
    acc[1] = __fmaf_rn(fs[1], da, acc[1]);
    acc[2] = __fmaf_rn(fs[2], db, acc[2]);
    acc[3] = __fmaf_rn(fs[3], db, acc[3]);
}
} // namespace kfx
#endif
