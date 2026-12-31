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
} // namespace kfx
#endif
