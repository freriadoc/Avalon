// The MoE block of a verification pass as QEngine runs it (k_moe_gu<1, 5>, k_moe_dn<1, false, false, 5>, xh_*: kernels/moe.cuh and
// gemv_h16.cuh; MIT, Copyright (c) Krzysztof Jagus, licenses/LICENSE-qengine): the union of the tokens' experts in groups of 128 of the
// intermediate rows, a job a group, the tokens the 8 columns of an FP16 MMA, a job's activations weighted by the routing before one down over all
// jobs. Here: our router and top-k, our tensors' places, the shared expert re-quantized with a scale per 128 (INT8, a copy: 3.2 MB a layer).
#include "block-wait.cuh"
#include "hc-tiles.cuh"
#include "moe-kf.cuh"
#include <mutex>
#include <vector>

#ifndef GGML_USE_HIP

namespace {

constexpr int KH = 2048, KF = 512, KE = 256, KU = 8, KG = 128, KNG = KF/KG, KT = 8;
constexpr size_t GU_Q = (size_t) 2*KG*KH/2, GU_S = (size_t) 2*KG*(KH/128)*2, GU_B = GU_Q + GU_S;   // a group of gate + up: 256 rows of 2048
constexpr size_t DN_Q = (size_t) KH*KG/2,   DN_S = (size_t) KH*2,            DN_B = DN_Q + DN_S;     // a group of down: 2048 rows of 128
constexpr size_t SGU_Q = 2*GU_Q, SGU_B = SGU_Q + GU_S, SDN_Q = 2*DN_Q, SDN_B = SDN_Q + DN_S;          // the shared expert's, INT8
constexpr size_t EXP_B = (size_t) KF*(KH/128)*sizeof(block_kf4);                                     // an expert's gate, up or down
static_assert(2*GU_B == EXP_B && KNG*DN_B == EXP_B, "the tiles take the rows' place");
constexpr float XH_SCALE = 16.0f, XH_CLAMP = 2047.0f;

struct kf_job { const uint4 * gq; const __half * gs; const uint4 * dq; const __half * ds; };   // gq's bit 0: the shared expert (INT8, bf16 scales)
struct kf_base { const char * gate, * up, * down, * sgu, * sdn; size_t gu_step, dn_step; };   // step: from an expert to the next (iq rows; more than its size when packed)
template <int B> constexpr size_t IQ_ROW = (size_t) (B == 4 ? 144 : B == 5 ? 176 : 212);   // 256 weights
// iq rows: gq, gs the group's 128 rows of gate and of up, dq the expert's down
template <int BG, int BD> __device__ __forceinline__ kf_job kf_job_rows(const char * gate, const char * up, const char * down, const int g) {
    const size_t o = (size_t) g*KG*(KH/256)*IQ_ROW<BG>;
    return { (const uint4 *) (gate + o), (const __half *) (up + o), (const uint4 *) down, nullptr };
}
// job j: the group j % 4 of the plan's expert j / 4 (KE: the shared one)
__device__ __forceinline__ kf_job kf_job_of(const int e, const int g, const kf_base & b) {
    if (e == KE) {
        const char * gu = b.sgu + (size_t) g*SGU_B, * dn = b.sdn + (size_t) g*SDN_B;
        return { (const uint4 *) ((uintptr_t) gu | 1), (const __half *) (gu + SGU_Q), (const uint4 *) dn, (const __half *) (dn + SDN_Q) };
    }
    const char * gu = (g < 2 ? b.gate : b.up) + (size_t) e*EXP_B + (size_t) (g & 1)*GU_B, * dn = b.down + (size_t) e*EXP_B + (size_t) g*DN_B;
    return { (const uint4 *) gu, (const __half *) (gu + GU_Q), (const uint4 *) dn, (const __half *) (dn + DN_Q) };
}
__device__ __forceinline__ kf_job kf_job_at(const int * ex, const int j, const kf_base & b) { return kf_job_of(ex[j >> 2], j & 3, b); }
// the expert cache: the plan's rows (token x 8 + rank) handed to the host, which answers with their addresses (up, gate, down: moe_hosted_plan)
struct kf_host { const uint64_t * hplan; const uint32_t * hflag; uint32_t * d_seq, * d_expect, * mail; int32_t * h_ids; uint32_t slot;
    const uint64_t * tab; const int32_t * ids; int32_t * ids_h; int n_ids;
    // iq rows: an expert with bit 0 on its gate's address is in RAM only; direct: read there. Else the host is asked (moe_hosted_plan, dev 5) and computes it: ask, cpu
    bool direct; int32_t * m_ids; void * h_act8; const float * x; struct kf_cpu * cpu; };
struct kf_cpu { int n; uint32_t expect, ready; int32_t r[64]; float w[64]; };   // the rows (token x 8 + rank) the CPU computes, their weights   // tab: every expert's three addresses, kept by the host (moe_cache_tab_set): no wait for its plan

// ---- QEngine's helpers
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

// ---- the routed experts in IQ4_K, IQ5_K, IQ6_K (block_iq4_k ...), read from the GGUF's own rows: nothing to convert, the CPU, the expert cache and the
// prompt's kernels read the same bytes. A product takes its columns in any order, the activations in the same one (kf_pos). The grids: iq4's 16 values by
// two PRMT; iq5's and iq6's are cubics of the code rounded, exact for every code of both grids in FP16. Same products as KF4's (QEngine's form)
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
template <int B> struct iqr_row { uint32_t de, d; uint4 hd; uint4 q[2]; uint4 h[2]; };   // de: d, extra; hd: iq4, iq5 the block's first 16 bytes, iq6 the scales
__device__ __forceinline__ uint4 ld4(const char * p) { const uint32_t * u = (const uint32_t *) p; return make_uint4(__ldg(u), __ldg(u + 1), __ldg(u + 2), __ldg(u + 3)); }
__device__ __forceinline__ uint4 sr4(const uint4 v, const int n) { return make_uint4(v.x >> n, v.y >> n, v.z >> n, v.w >> n); }
// hd afterwards: x, y the scales of pieces t and t + 4 (iq4, iq5: a nibble or a byte apart; iq6: bytes), z their high bits; de: extra, the lane's bits first
template <int B> __device__ __forceinline__ void iqr_load(const char * b, const int t, iqr_row<B> & r) {
    uint4 hd;
    if (B == 6) {
        r.d = __ldg((const uint32_t *) b); r.de = r.d >> (16 + 4*(t >> 1) + (t & 1));
        const uint32_t * s = (const uint32_t *) (b + 4) + (t >> 1); hd.x = __ldg(s) >> (8*(t & 1)); hd.y = __ldg(s + 2) >> (8*(t & 1)); hd.z = hd.w = 0;
        r.q[0] = ld4(b + 20 + 16*t); r.q[1] = ld4(b + 84 + 16*t);
        r.h[0] = sr4(ld4(b + 148 + 16*(t & 1)), 4*(t >> 1)); r.h[1] = sr4(ld4(b + 180 + 16*(t & 1)), 4*(t >> 1));
    } else {
        const uint4 v = __ldg((const uint4 *) b); r.d = v.x;
        const int i0 = B == 4 ? 2*t : 4*(t >> 1) + (t & 1);   // the piece's first scale
        r.de = v.x >> (16 + i0); hd.x = v.z >> (4*i0); hd.y = v.w >> (4*i0); hd.z = v.y >> (2*i0); hd.w = 0;
        r.q[0] = __ldg((const uint4 *) (b + 16 + 16*t)); r.q[1] = __ldg((const uint4 *) (b + 80 + 16*t));
        if (B == 5) r.h[0] = sr4(__ldg((const uint4 *) (b + 144 + 16*(t & 1))), 2*(t >> 1));
    }
    r.hd = hd;
}
__device__ __forceinline__ uint32_t w4(const uint4 & v, const int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// the two fragment words (bytes 0, 2 and 1, 3) of a row for piece e, word w, nibble h
template <int B> __device__ __forceinline__ void iqr_dequant(const iqr_row<B> & r, const int t, const int e, const int w, const int h, uint32_t & a0, uint32_t & a1) {
    constexpr float U = B == 6 ? 1.0f/8192.0f : 1.0f/2048.0f;
    const uint32_t q = w4(r.q[e], w);
    constexpr int HS = B == 4 ? 1 : 2;   // from nibble 0's scale to nibble 1's
    const uint32_t ex = (r.de >> (8*e + HS*h)) & 1u;
    __half2 ls;
    if (B == 6) {
        const uint32_t s = ((e ? r.hd.y : r.hd.x) >> (16*h)) & 0xffu;
        ls = __hfma2(u2h((s ^ 0x80u)*0x00010001u | 0x64006400u), __float2half2_rn(U), __float2half2_rn(-1152.0f*U));
    } else {
        const uint32_t s = (((e ? r.hd.y : r.hd.x) >> (4*HS*h)) & 15u) | (((r.hd.z >> (16*e + 2*HS*h)) & 3u) << 4);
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
            if (B == 5) raw[o] = (iq_sh(q, 3 - 4*h - 8*o) & 0x00780078u) | 0x64006400u | (iq_sh(w4(r.h[0], w), 7 - (4*e + h + 8*o)) & 0x00800080u);
            else        raw[o] = (iq_sh(q, 2 - 4*h - 8*o) & 0x003c003cu) | 0x64006400u | (iq_sh(w4(r.h[e], w), 6 - (2*h + 8*o)) & 0x00c000c0u);
        }
        a0 = iq_poly<B == 6 ? 6 : 5>(raw[0], mg, ls, of);
        a1 = iq_poly<B == 6 ? 6 : 5>(raw[1], mg, ls, of);
    }
}
template <int O> __device__ __forceinline__ int kf_pos(const int k) {   // column k's place: O 0 KF4's tiles, 4 iq4's rows, 5 iq5's and iq6's
    if constexpr (O == 0) { return xh_pos(k); } else { return iqr_pos<O>(k); }
}
template <int O> __device__ __forceinline__ int kf_col(const int p) {   // the column at place p
    const int b = p & ~255, i = 4*((p >> 6) & 3) + ((p >> 2) & 3), t = (p >> 4) & 3, s = p & 3;
    if constexpr (O == 0) { return (p & ~63) + 16*(i & 3) + 8*(s >> 1) + 2*t + (s & 1); }
    const int e = i >> 3, w = (i >> 1) & 3, h = i & 1, n = 2*(s & 1) + (s >> 1), u = t + 4*e;
    if constexpr (O == 4) { return b + 32*u + 16*h + 4*w + n; }
    return b + 64*(u >> 1) + 32*h + 16*(u & 1) + 4*w + n;
}
template <int B> constexpr int KF_O = B == 6 ? 5 : B;   // the order of a format's columns
__device__ __forceinline__ void store_at(__half * row, const int p, const float v) { row[p] = __float2half_rn(fminf(fmaxf(v, -XH_CLAMP), XH_CLAMP)*(1.0f/XH_SCALE)); }
__device__ __forceinline__ float bf(const uint16_t v) { return __uint_as_float((uint32_t) v << 16); }
__device__ __forceinline__ bool job_s8(const uint4 * p) { return ((uintptr_t) p & 1) != 0; }

// ---- the tiles: 16 rows (row g and g + 8 of an MMA fragment), 64 columns a chunk, a uint4 a lane
// slot n of a word: row half n & 1, columns + 8 ((n >> 1) & 1) + (n >> 2)
__device__ __forceinline__ uint32_t row_code(const block_kf4 * row, int k) {
    const int j = k & 127;
    return (row[k >> 7].qs[16*(j >> 5) + (j & 15)] >> (4*((j >> 4) & 1))) & 15u;
}
__device__ __forceinline__ uint32_t kf_put(uint32_t c, int n) {   // k_kf_order: codes ascending -> sign and magnitude index
    const uint32_t neg = c < 8, m = neg ? 7u - c : c - 8u;
    const int kg = (n >> 1) & 1, kk = 2*(n & 1) + (n >> 2);
    return (m << (16*kg + 4*kk)) | (neg << (8*kk + (kg ? 3 : 7)));
}
__device__ __forceinline__ uint32_t kf_get(uint32_t w, int n) {
    const int kg = (n >> 1) & 1, kk = 2*(n & 1) + (n >> 2);
    const uint32_t m = (w >> (16*kg + 4*kk)) & 7u, neg = (w >> (8*kk + (kg ? 3 : 7))) & 1u;
    return neg ? 7u - m : m + 8u;
}
__device__ __forceinline__ char * gu_group(char * gate, char * up, int e, int g) { return (g < 2 ? gate : up) + (size_t) e*EXP_B + (size_t) (g & 1)*GU_B; }
__device__ __forceinline__ char * dn_group(char * down, int e, int g) { return down + (size_t) e*EXP_B + (size_t) g*DN_B; }

// n experts from the copies of their rows; block (expert, i): 512 threads
template <bool down>
__global__ void k_kf_pack(const char * __restrict__ s0, const char * __restrict__ s1, char * d0, char * d1) {
    const int e = blockIdx.y, u = blockIdx.x*512 + threadIdx.x;
    constexpr int W = down ? KH*KF/8 : 2*KF*KH/8, WG = W/KNG, chunks = down ? 2 : KH/64, S = down ? KH*KNG : 2*KF*(KH/128), SG = S/KNG;
    const auto row = [&](int g, int r, int half, int gl) -> const block_kf4 * {
        const char * b = down ? s0 : half ? s1 : s0;
        const int i = down ? 16*r + 8*half + gl : KG*g + 8*r + gl;
        return (const block_kf4 *) (b + (size_t) e*EXP_B) + (size_t) i*(down ? KF/128 : KH/128) + (down ? g : 0);
    };
    if (u < W) {
        const int g = u / WG, i = u % WG, j = i & 3, lane = (i >> 2) & 31, rc = i >> 7, r = rc / chunks, c = rc % chunks;
        uint32_t w = 0;
        for (int n = 0; n < 8; n++) {
            w |= kf_put(row_code(row(g, r, n & 1, lane >> 2), 64*c + 16*j + 2*(lane & 3) + 8*((n >> 1) & 1) + (n >> 2)), n);
        }
        ((uint32_t *) (down ? dn_group(d0, e, g) : gu_group(d0, d1, e, g)))[i] = w;
    } else if (u < W + S) {
        const int g = (u - W) / SG, i = (u - W) % SG, x = i & 15, rg = i >> 4, gc = down ? 1 : KH/128;
        const block_kf4 * b = row(g, rg / gc, x >> 3, x & 7) + rg % gc;
        ((ggml_half *) ((down ? dn_group(d0, e, g) + DN_Q : gu_group(d0, d1, e, g) + GU_Q)))[i] = *(const ggml_half *) b;
    }
}
// the rows again, from copies of the tiles; a thread 4 bytes of codes
template <bool down>
__global__ void k_kf_unpack(char * s0, char * s1, char * __restrict__ d0, char * __restrict__ d1) {
    const int e = blockIdx.y, u = blockIdx.x*512 + threadIdx.x, nb = down ? KF/128 : KH/128, rows = down ? KH : KF;
    const int which = u / (rows*nb*16), v = u % (rows*nb*16), q4 = v % 16, bk = (v / 16) % nb, row = v / 16 / nb;
    if (which >= (down ? 1 : 2)) {
        return;
    }
    const int g = down ? bk : row / KG, r = down ? row / 16 : (row % KG) / 8, half = down ? (row >> 3) & 1 : which, gl = row & 7, chunks = down ? 2 : KH/64;
    char * t = down ? dn_group(s0, e, g) : gu_group(s0, s1, e, g);
    block_kf4 * o = (block_kf4 *) ((which ? d1 : d0) + (size_t) e*EXP_B) + (size_t) row*nb + bk;
    for (int i = 4*q4; i < 4*q4 + 4; i++) {
        uint32_t byte = 0;
        for (int h = 0; h < 2; h++) {
            const int k = (down ? 0 : 128*bk) + 32*(i >> 4) + (i & 15) + 16*h, x = k & 15;
            const uint32_t w = ((const uint32_t *) t)[128*(r*chunks + (k >> 6)) + 4*(4*gl + ((x & 7) >> 1)) + ((k >> 4) & 3)];
            byte |= kf_get(w, half + 2*(x >> 3) + 4*(x & 1)) << (4*h);
        }
        o->qs[i] = (uint8_t) byte;
    }
    if (q4 == 0) {
        *(ggml_half *) o = ((const ggml_half *) (t + (down ? DN_Q : GU_Q)))[(down ? r : r*(KH/128) + bk)*16 + 8*half + gl];
    }
}

// the shared expert's record from its Q8_0 rows: a bf16 scale per 128, words lo / hi of an MMA fragment (row g: bytes 0 1, row g + 8: 2 3)
template <bool down, int O>
__global__ void k_kf_shared(const char * __restrict__ s0, const char * __restrict__ s1, char * __restrict__ dst) {   // a block (group, tile, 128 columns): 32 threads x 16 words
    constexpr int cols = down ? 1 : KH/128, tiles = down ? KH/16 : 2*KG/16, nb = (down ? KF : KH)/32;
    const int g = blockIdx.y, r = blockIdx.x / cols, c = blockIdx.x % cols;
    __shared__ int8_t v[16][128];
    __shared__ float amax[16];
    const int row = threadIdx.x / 32, l = threadIdx.x % 32, half = row >> 3, gl = row & 7;
    const block_q8_0 * b = (const block_q8_0 *) (down || !half ? s0 : s1) + (size_t) (down ? 16*r + row : KG*g + 8*r + gl)*nb;
    float w[4], m = 0.0f;
    for (int i = 0; i < 4; i++) {
        const int col = kf_col<O>(128*(down ? g : c) + 32*i + l);   // v by place
        w[i] = (float) b[col >> 5].d*b[col >> 5].qs[col & 31];
        m = fmaxf(m, fabsf(w[i]));
    }
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, o, 32));
    }
    const uint32_t sb = (__float_as_uint(m/127.0f) + 0xFFFFu) >> 16;   // rounded up: no code past 127
    const float s = bf((uint16_t) sb), is = s > 0.0f ? 1.0f/s : 0.0f;
    for (int i = 0; i < 4; i++) {
        v[row][32*i + l] = (int8_t) max(-127, min(127, (int) rintf(w[i]*is)));
    }
    char * t = dst + (size_t) g*(down ? SDN_B : SGU_B);
    if (l == 0) {
        ((uint16_t *) (t + (down ? SDN_Q : SGU_Q)))[(r*cols + c)*16 + row] = (uint16_t) sb;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wd = threadIdx.x >> 5, step = wd >> 1, hi = wd & 1, k = 64*(step >> 2) + 16*(lane & 3) + 4*(step & 3) + 2*hi;   // 16 words a lane: 8 steps of 16 columns
    uint32_t o = 0;
    for (int i = 0; i < 4; i++) {
        o |= (uint32_t) (uint8_t) v[(lane >> 2) + 8*(i >> 1)][k + (i & 1)] << (8*i);
    }
    ((uint32_t *) t)[((size_t) (r*cols + c)*4 + (wd >> 2))*128 + 4*lane + (wd & 3)] = o;
}

// ---- the pass
// grid (257 + 16, ceil(T / 4)), 128 threads: k_moe4_input's router; the other blocks write the activations as FP16 in XH order
template <bool bf16_router, int O>
__device__ __forceinline__ void kf_input_body(const float * __restrict__ x, const void * __restrict__ router, const float * __restrict__ shared_router,
        float * __restrict__ logits, __half * __restrict__ xh, const int T, const int row, const int t) {
    const int lane = threadIdx.x % 32;
    if (t >= T) {
        return;
    }
    const float * xt = x + (size_t) t*KH;
    if (row > KE) {
        for (int i = 128*(row - KE - 1) + lane; i < 128*(row - KE); i += 32) {
            store_at(xh + (size_t) t*KH, kf_pos<O>(i), xt[i]);
        }
        return;
    }
    float s = 0.0f;
    if (row == KE || !bf16_router) {
        const float * r = row == KE ? shared_router : (const float *) router + (size_t) row*KH;
#pragma unroll 8
        for (int i = lane; i < KH; i += 32) {
            s += r[i]*xt[i];
        }
    } else {
        const uint32_t * r = (const uint32_t *) router + (size_t) row*(KH/2);
#pragma unroll 8
        for (int k = 0; k < KH/64; k++) {
            const uint32_t u = r[32*k + lane];
            const float2 xv = *(const float2 *) (xt + 64*k + 2*lane);
            s += __uint_as_float(u << 16)*xv.x + __uint_as_float(u & 0xFFFF0000u)*xv.y;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFF, s, o, 32);
    }
    if (lane == 0) {
        logits[t*(KE + 1) + row] = s;
    }
}

template <bool bf16_router>
__global__ void __launch_bounds__(128) k_kf_input(const float * __restrict__ x, const void * __restrict__ router, const float * __restrict__ shared_router,
        float * __restrict__ logits, __half * __restrict__ xh, const int T) {
    kf_input_body<bf16_router, 0>(x, router, shared_router, logits, xh, T, blockIdx.x, 4*blockIdx.y + threadIdx.x/32);
}

// one block, a warp a token: top-8 (lowest index on ties) and softmax as moe4_plan_body, then the jobs: the experts any token chose in ascending
// order, their 4 groups each, the shared expert's groups last (k_moe_dn reads the list's tail as INT8)
template <bool HOST, int BG, int BD>   // BG, BD: gate and up's, down's bits (iq rows), 0 KF4's tiles
__device__ __forceinline__ void kf_plan_body(const float * __restrict__ logits, int * __restrict__ ex, float * __restrict__ jw, int * __restrict__ njobs, const int T,
        const kf_base base, kf_job * __restrict__ jobs, const kf_host & h) {
    __shared__ uint32_t slots[KE];   // expert e: 4 bits a token, 1 + its rank among the token's (as moe4_plan_body's)
    __shared__ float wgt[KT][KU];
    __shared__ int   cnt[8];
    __shared__ uint64_t ad[3][HOST ? KT*KU : 1];
    constexpr bool ASK = HOST && BG != 0;
    __shared__ uint8_t gone[ASK ? KE : 1];   // the experts the CPU computes: no job
    __shared__ int n_ram;
    bool ask = false;
    const int e = threadIdx.x, warp = e / 32, lane = e % 32;
    slots[e] = 0;
    __syncthreads();
    if (warp < T) {
        float sc[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            sc[j] = logits[warp*(KE + 1) + 32*j + lane];
        }
        float peak = 0.0f, weight = 0.0f;
        int   mine = 0;
#pragma unroll
        for (int k = 0; k < KU; k++) {
            float v = sc[0];
#pragma unroll
            for (int j = 1; j < 8; j++) {
                v = fmaxf(v, sc[j]);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFF, v, o, 32));
            }
            uint32_t cand = 0xFFFFFFFFu;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (sc[j] == v) {
                    cand = min(cand, (uint32_t) (32*j + lane));
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                cand = min(cand, (uint32_t) __shfl_xor_sync(0xFFFFFFFF, (int) cand, o, 32));
            }
            if (k == 0) {
                peak = v;
            }
            if (lane == k) {
                mine   = cand < KE ? (int) cand : k;        // NaN logits: a valid expert, a NaN weight: the output says so
                weight = cand < KE ? __expf(v - peak) : NAN;
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (cand == (uint32_t) (32*j + lane)) {
                    sc[j] = -INFINITY;
                }
            }
        }
        float total = weight;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFF, total, o, 32);
        }
        if (lane < KU) {
            atomicOr(&slots[mine], (uint32_t) (lane + 1) << (4*warp));
            wgt[warp][lane] = weight/total;
            if (HOST) {
                h.h_ids[warp*KU + lane] = mine;
            }
        }
    }
    if (HOST && !h.tab) {
        __threadfence_system();   // the ids before the publication
    }
    __syncthreads();
    if (HOST && h.tab && h.n_ids > 0) {   // the pass's last layer: the ids of all of them, in one go
        for (int i = e; i < h.n_ids*64; i += 256) {
            if ((i & 63) < T*KU) {
                h.ids_h[i] = h.ids[i];
            }
        }
        __threadfence_system();
        __syncthreads();
    }
    uint32_t value = 0;
    if (ASK) {
        gone[e] = 0;
        if (e == 0) {
            n_ram = 0;
            h.cpu->n = 0;
        }
        __syncthreads();
        if (!h.direct && slots[e] != 0 && (h.tab[KE + e] & 1)) {
            atomicAdd(&n_ram, 1);
        }
        __syncthreads();
        ask = n_ram > 0;
        if (ask) {   // the ids and the activations in Q8_0
            if (warp < T && lane < KU) {
                h.m_ids[warp*KU + lane] = h.h_ids[warp*KU + lane];
            }
            uint16_t * d8 = (uint16_t *) h.h_act8;
            for (int j = e; j < T*(KH/32); j += 256) {
                const float * v = h.x + 32*j;
                float m = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(v[i]));
                const float d = m/127.0f, id = d > 0.0f ? 1.0f/d : 0.0f;
                const __half dh = __float2half(d);
                d8[17*j] = *(const uint16_t *) &dh;
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    d8[17*j + 1 + i] = (uint16_t) (((uint32_t) (int) roundf(v[2*i]*id) & 0xffu) | (((uint32_t) (int) roundf(v[2*i + 1]*id) & 0xffu) << 8));
                }
            }
            __threadfence_system();
        }
        __syncthreads();
    }
    if (HOST && e == 0) {   // moe4_plan_body's protocol, dev = 3: an address for every row
        value = h.d_seq[0] + 1;
        h.d_seq[0] = value;
        *h.d_expect = value;
        if (!h.tab || h.n_ids > 0 || ask) {
            h.mail[1] = h.slot;
            h.mail[2] = (uint32_t) T;
            h.mail[3] = ask ? 5 : h.tab ? 4 : 3;   // 4: nothing waits for the host
            h.mail[4] = 0;
            h.mail[5] = 0;
            __threadfence_system();
            h.mail[0] = value;
            __threadfence_system();
        }
    }
    if (ASK && ask) {
        if (e == 0) {
            while ((int32_t) (*(const volatile uint32_t *) h.hflag - value) < 0) {
                ggml_cuda_poll_pause();
            }
            __threadfence_system();
        }
        __syncthreads();
        if (warp < T && lane < KU) {
            const int r = warp*KU + lane, id = h.h_ids[r];
#pragma unroll
            for (int k = 0; k < 3; k++) {
                ad[k][r] = *(const volatile uint64_t *) (h.hplan + (size_t) k*KU*T + r);
            }
            if (ad[1][r] == 0) {
                gone[id] = 1;
                const int i = atomicAdd(&h.cpu->n, 1);
                h.cpu->r[i] = r;
                h.cpu->w[i] = wgt[warp][lane];
            }
        }
        if (e == 0) {
            h.cpu->expect = value;
            h.cpu->ready = value - 1;
        }
        __syncthreads();
    }
    const uint32_t mark = slots[e];
    const bool hit = mark != 0 && !(ASK && gone[e]);
    const uint32_t bits = __ballot_sync(0xFFFFFFFF, hit);
    if (lane == 0) {
        cnt[warp] = __popc(bits);
    }
    __syncthreads();
    int first = 0, total = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        first += i < warp ? cnt[i] : 0;
        total += cnt[i];
    }
    const int rank = first + __popc(bits & ((1u << lane) - 1));
    if (hit) {
        const int j = rank;
        ex[j] = e;
        for (int t = 0; t < T; t++) {
            const uint32_t k = (mark >> (4*t)) & 15;
            jw[j*KT + t] = k ? wgt[t][k - 1] : 0.0f;
        }
    }
    if (e < T) {
        jw[total*KT + e] = 1.0f/(1.0f + __expf(-logits[e*(KE + 1) + KE]));
    }
    if (e == 0) {
        ex[total] = KE;
        *njobs = KNG*(total + 1);
    }
    // the jobs' addresses ready for k_kf_gate_up: worked out there, they cost it registers it does not have (4 stores and 6 loads of spills)
    if (HOST) {
        if (e == 0 && !h.tab) {
            while ((int32_t) (*(const volatile uint32_t *) h.hflag - value) < 0) {
                ggml_cuda_poll_pause();
            }
            __threadfence_system();
        }
        __syncthreads();
        if (warp < T && lane < KU && !h.tab) {
            const int r = warp*KU + lane;
#pragma unroll
            for (int k = 0; k < 3; k++) {
                ad[k][r] = *(const volatile uint64_t *) (h.hplan + (size_t) k*KU*T + r);
            }
        }
        __syncthreads();
        if (hit) {
            const int t = (__ffs((int) mark) - 1) >> 2, r = t*KU + (int) ((mark >> (4*t)) & 15) - 1;
            uint64_t at[3];
#pragma unroll
            for (int k = 0; k < 3; k++) {
                at[k] = h.tab && !(ASK && ask) ? *(const volatile uint64_t *) (h.tab + (size_t) k*KE + e) & ~(uint64_t) (BG != 0) : ad[k][r];
            }
            for (int g = 0; g < KNG; g++) {
                if constexpr (BG != 0) {
                    jobs[KNG*rank + g] = kf_job_rows<BG, BD>((const char *) (uintptr_t) at[1], (const char *) (uintptr_t) at[0], (const char *) (uintptr_t) at[2], g);
                    continue;
                }
                const char * gu = (const char *) (uintptr_t) at[g < 2 ? 1 : 0] + (size_t) (g & 1)*GU_B, * dn = (const char *) (uintptr_t) at[2] + (size_t) g*DN_B;
                jobs[KNG*rank + g] = { (const uint4 *) gu, (const __half *) (gu + GU_Q), (const uint4 *) dn, (const __half *) (dn + DN_Q) };
            }
        }
    } else if (hit) {
        for (int g = 0; g < KNG; g++) {
            if constexpr (BG != 0) {
                jobs[KNG*rank + g] = kf_job_rows<BG, BD>(base.gate + e*base.gu_step, base.up + e*base.gu_step, base.down + e*base.dn_step, g);
            } else {
                jobs[KNG*rank + g] = kf_job_of(e, g, base);
            }
        }
    }
    if (e < KNG) {
        jobs[KNG*total + e] = kf_job_of(KE, e, base);
    }
}

template <bool HOST>
__global__ void __launch_bounds__(256) k_kf_plan(const float * __restrict__ logits, int * __restrict__ ex, float * __restrict__ jw, int * __restrict__ njobs, const int T,
        const kf_base base, kf_job * __restrict__ jobs, const kf_host h) {
    kf_plan_body<HOST, 0, 0>(logits, ex, jw, njobs, T, base, jobs, h);
}

// k_kf_input and k_kf_plan in one launch, two of k_kf_input's blocks in one of 256 threads; the last block is the plan's and waits for the others
// (as hc-tiles.cu's hct_down_mid)
__device__ unsigned g_kf_cnt[GGML_CUDA_WAIT_SLOTS][32];
// SHARED: the shared expert's gate and up too, over the router's time and the plan's: its weights asked for at once, the activations' blocks waited
// for, then the router's for its weight. Its rows go to the places after the longest list of jobs. The order: activations, router, shared, plan
template <bool bf16_router, bool SHARED, bool HOST, int BG = 0, int BD = 0>
__global__ void __launch_bounds__(256) k_kf_route(const float * __restrict__ x, const void * __restrict__ router, const float * __restrict__ shared_router,
        float * __restrict__ logits, __half * __restrict__ xh, int * __restrict__ ex, float * __restrict__ jw, int * __restrict__ njobs, const int T,
        const kf_base base, kf_job * __restrict__ jobs, __half * __restrict__ acth, const int slot, const kf_host h) {
    constexpr int NS = SHARED ? KNG*(2*KG/16)/2 : 0;   // two tiles a block
    unsigned * cnt_x = g_kf_cnt[slot], * cnt_r = cnt_x + 8;
    const int G = (T + 3)/4, nx = KH/128*G/2, nr = ((KE + 1)*G + 1)/2, b = blockIdx.x, half_ = threadIdx.x/128, w4 = (threadIdx.x % 128)/32;
    if (b < nx) {
        const int u = 2*b + half_;
        kf_input_body<bf16_router, KF_O<BG>>(x, router, shared_router, logits, xh, T, KE + 1 + u % (KH/128), 4*(u/(KH/128)) + w4);
        if (SHARED) {
            block_signal(cnt_x);
        }
        return;
    }
    if (b < nx + nr) {
        const int u = 2*(b - nx) + half_;
        if (u < (KE + 1)*G) {
            kf_input_body<bf16_router, KF_O<BG>>(x, router, shared_router, logits, xh, T, u % (KE + 1), 4*(u/(KE + 1)) + w4);
        }
        block_signal(cnt_r);
        return;
    }
    if (b == nx + nr + NS) {
        block_wait(cnt_r, nr, NS + 1);
        kf_plan_body<HOST, BG, BD>(logits, ex, jw, njobs, T, base, jobs, h);
        return;
    }
    if constexpr (SHARED) {
        const int u = 2*(b - nx - nr) + half_, r = u % (2*KG/16), gr = u/(2*KG/16), lane = threadIdx.x % 32, g = lane >> 2, t4 = lane & 3;
        constexpr int GW = (KH >> 7)/4;
        const char * gu = base.sgu + (size_t) gr*SGU_B;
        const uint4 * q8 = (const uint4 *) gu + (size_t) r*(KH/32)*32 + lane;
        const uint16_t * s8 = (const uint16_t *) (gu + SGU_Q) + (size_t) r*(KH >> 7)*16;
        uint4 wv[GW][4];
        float sg[GW][2];
#pragma unroll
        for (int i = 0; i < GW; i++) {
            const int gi = w4*GW + i;
#pragma unroll
            for (int k = 0; k < 4; k++) wv[i][k] = __ldg(q8 + (size_t) (4*gi + k)*32);
            sg[i][0] = bf(s8[gi*16 + g])*(16.f*XH_SCALE);
            sg[i][1] = bf(s8[gi*16 + g + 8])*(16.f*XH_SCALE);
        }
        block_wait(cnt_x, nx, NS);
        const uint4 * xr = (const uint4 *) (xh + (size_t) (g < T ? g : 0)*KH + t4*16);
        float acc[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
        for (int i = 0; i < GW; i++) {
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2*(w4*GW + i) + c;
                const uint4 wa = wv[i][2*c], wb = wv[i][2*c + 1], b0 = ld_cg(xr + (size_t) ch*8), b1 = ld_cg(xr + (size_t) ch*8 + 1);
                uint32_t h[2] = { 0u, 0u };
                const uint32_t w8[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2*q], w8[2*q + 1], a);
                    const uint4 & bb = (q >> 1) ? b1 : b0;
                    xh_mma(h, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
                xh_flush(acc, h, sg[i][0], sg[i][1]);
            }
        }
        __shared__ float red[2][4][32][4];
#pragma unroll
        for (int i = 0; i < 4; i++) red[half_][w4][lane][i] = acc[i];
        block_wait(cnt_r, nr, NS + 1);
        if (w4 != 0) {
            return;
        }
        for (int w2 = 1; w2 < 4; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[i] += red[half_][w2][lane][i];
        const int at = kf_pos<KF_O<BD>>(gr*KG + r*8 + g), col = at & (KG - 1), n0 = 2*t4, n1 = n0 + 1;
        __half * ab = acth + (size_t) (KNG*KU*T + at/KG)*KT*KG;
        if (n0 < T) store_at(ab + (size_t) n0*KG, col, kf_silu(acc[0])*acc[2]/(1.0f + __expf(-ld_cg(logits + n0*(KE + 1) + KE))));
        if (n1 < T) store_at(ab + (size_t) n1*KG, col, kf_silu(acc[1])*acc[3]/(1.0f + __expf(-ld_cg(logits + n1*(KE + 1) + KE))));
    }
}

// k_moe_gu<1, 5>: a block (16-row tile of the group, job), 4 warps split the 2048 columns; silu(gate) up weight -> acth[job][t][128]
// jb from the table, qp and sp worked out before the branch, gb and ge as products: with the three, ptxas (13.0, sm_86) keeps the kernel in its
// 61 registers; without one of them, 3 or 4 stores and 2 to 6 loads of spills (moe-kf.cu.o, cuobjdump: STL, LDL)
template <bool SHARED>   // the shared expert's jobs too, the list's last KNG
__global__ void __launch_bounds__(128, 8) k_kf_gate_up(const kf_job * __restrict__ jobs, const int * __restrict__ njobs, const float * __restrict__ jw,
        const __half * __restrict__ x, __half * __restrict__ acth, const int m) {
    const int job = blockIdx.y;
    if (job >= *njobs - (SHARED ? 0 : KNG)) {
        return;
    }
    const kf_job jb = jobs[job];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    constexpr int nwarps = 4, groups = KH >> 7, chunks = KH >> 6, GW = groups/nwarps;
    const int gb = warp*groups/nwarps, ge = (warp + 1)*groups/nwarps;
    const uint4 * qp = jb.gq + (size_t) r*chunks*32 + lane;
    const __half * sp = jb.gs + (size_t) r*groups*16;
    const uint4 * xr = (const uint4 *) (x + (size_t) (g < m ? g : 0)*KH + t4*16);
    float acc[4] = { 0.f, 0.f, 0.f, 0.f };
    if (SHARED && job_s8(jb.gq)) {
        const uint4 * q8 = (const uint4 *) ((uintptr_t) jb.gq & ~(uintptr_t) 1) + (size_t) r*(KH/32)*32 + lane;
        const uint16_t * s8 = (const uint16_t *) jb.gs + (size_t) r*groups*16;
        uint4 nw[4];
#pragma unroll
        for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t) (4*gb + i)*32);
        uint16_t ns0 = s8[gb*16 + g], ns8 = s8[gb*16 + g + 8];
        for (int gi = gb; gi < ge; gi++) {
            const uint4 cw[4] = { nw[0], nw[1], nw[2], nw[3] };
            const float sg = bf(ns0)*(16.f*XH_SCALE), sg8 = bf(ns8)*(16.f*XH_SCALE);
            if (gi + 1 < ge) {
#pragma unroll
                for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t) (4*(gi + 1) + i)*32);
                ns0 = s8[(gi + 1)*16 + g]; ns8 = s8[(gi + 1)*16 + g + 8];
            }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2*gi + c;
                const uint4 wa = cw[2*c], wb = cw[2*c + 1], b0 = xr[(size_t) ch*8], b1 = xr[(size_t) ch*8 + 1];
                uint32_t h[2] = { 0u, 0u };
                const uint32_t w8[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2*q], w8[2*q + 1], a);
                    const uint4 & bb = (q >> 1) ? b1 : b0;
                    xh_mma(h, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
                xh_flush(acc, h, sg, sg8);
            }
        }
    } else {
        // all of the warp's weights and scales first: one round trip to the memory
        uint4 wv[GW][2];
        float sgv[GW][2];
#pragma unroll
        for (int i = 0; i < GW; i++) {
            const int gi = gb + i;
            wv[i][0] = __ldg(qp + (size_t) (2*gi)*32);
            wv[i][1] = __ldg(qp + (size_t) (2*gi + 1)*32);
            sgv[i][0] = __half2float(sp[gi*16 + g])*XH_SCALE;
            sgv[i][1] = __half2float(sp[gi*16 + g + 8])*XH_SCALE;
        }
#pragma unroll
        for (int i = 0; i < GW; i++) {
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2*(gb + i) + c;
                const uint4 wc = wv[i][c], b0 = xr[(size_t) ch*8], b1 = xr[(size_t) ch*8 + 1];
                uint32_t h[2] = { 0u, 0u };
                const uint32_t words[4] = { wc.x, wc.y, wc.z, wc.w };
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_kf(words[q], a);
                    const uint4 & bb = (q >> 1) ? b1 : b0;
                    xh_mma(h, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
                xh_flush(acc, h, sgv[i][0], sgv[i][1]);
            }
        }
    }
    __shared__ float red[4][32][4];
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][lane][i] = acc[i];
    __syncthreads();
    if (warp != 0) {
        return;
    }
    for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += red[w2][lane][i];
    __half * ab = acth + (size_t) job*KT*KG;
    const int col = r*8 + g, n0 = 2*t4, n1 = n0 + 1;
    if (n0 < m) store_xh(ab + (size_t) n0*KG, col, kf_silu(acc[0])*acc[2]*jw[(job >> 2)*KT + n0]);
    if (n1 < m) store_xh(ab + (size_t) n1*KG, col, kf_silu(acc[1])*acc[3]*jw[(job >> 2)*KT + n1]);
}

// k_moe_dn<1, false, false, 5>: one product over all jobs, a block a 16-row tile, 8 warps split the jobs
template <bool TAB>   // TAB: the experts' addresses from the plan's table (the expert cache)
__global__ void __launch_bounds__(256, 2) k_kf_down(const int * __restrict__ ex, const kf_base base, const int * __restrict__ njobs, const __half * __restrict__ acth,
        float * __restrict__ out, const int m, const int shared_at, const kf_job * __restrict__ jobs) {   // shared_at: the shared expert's rows, -1: at its jobs' places
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, nj = *njobs;
    constexpr int nwarps = 8;
    const int jb0 = warp*nj/nwarps, jb1 = (warp + 1)*nj/nwarps, tok = g < m ? g : 0;
    float acc[4] = { 0.f, 0.f, 0.f, 0.f };
    int rs = jb1;
    while (rs > jb0 && ex[(rs - 1) >> 2] == KE) rs--;
    uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = nw0;
    float ns0 = 0.f, ns8 = 0.f;
    if (jb0 < rs) {
        const kf_job jb = TAB ? jobs[jb0] : kf_job_at(ex, jb0, base);
        const uint4 * qp = jb.dq + (size_t) r*2*32 + lane;
        nw0 = __ldg(qp); nw1 = __ldg(qp + 32);
        ns0 = __half2float(jb.ds[r*16 + g])*XH_SCALE; ns8 = __half2float(jb.ds[r*16 + g + 8])*XH_SCALE;
    }
    for (int jj = jb0; jj < rs; jj++) {
        const uint4 w0 = nw0, w1 = nw1;
        const float sg = ns0, sg8 = ns8;
        if (jj + 1 < rs) {
            const kf_job jn = TAB ? jobs[jj + 1] : kf_job_at(ex, jj + 1, base);
            const uint4 * qn = jn.dq + (size_t) r*2*32 + lane;
            nw0 = __ldg(qn); nw1 = __ldg(qn + 32);
            ns0 = __half2float(jn.ds[r*16 + g])*XH_SCALE; ns8 = __half2float(jn.ds[r*16 + g + 8])*XH_SCALE;
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wc = c ? w1 : w0;
            const uint4 * xr = (const uint4 *) (acth + ((size_t) jj*KT + tok)*KG + t4*16);
            uint32_t h[2] = { 0u, 0u };
            const uint4 b0 = xr[c*8], b1 = xr[c*8 + 1];
            const uint32_t words[4] = { wc.x, wc.y, wc.z, wc.w };
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_kf(words[q], a);
                const uint4 & bb = (q >> 1) ? b1 : b0;
                xh_mma(h, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
            }
            xh_flush(acc, h, sg, sg8);
        }
    }
    for (int jj = rs; jj < jb1; jj++) {
        const kf_job jr = TAB ? jobs[jj] : kf_job_at(ex, jj, base);
        const uint4 * q8 = jr.dq + (size_t) r*4*32 + lane;
        const uint4 cw[4] = { __ldg(q8), __ldg(q8 + 32), __ldg(q8 + 64), __ldg(q8 + 96) };
        const uint16_t * s8 = (const uint16_t *) jr.ds;
        const float tg = bf(s8[r*16 + g])*(16.f*XH_SCALE), tg8 = bf(s8[r*16 + g + 8])*(16.f*XH_SCALE);
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wa = cw[2*c], wb = cw[2*c + 1];
            const uint4 * xr = (const uint4 *) (acth + ((size_t) (shared_at < 0 ? jj : shared_at + (jj & 3))*KT + tok)*KG + t4*16);
            uint32_t h[2] = { 0u, 0u };
            const uint4 b0 = xr[c*8], b1 = xr[c*8 + 1];
            const uint32_t w8[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_w8(w8[2*q], w8[2*q + 1], a);
                const uint4 & bb = (q >> 1) ? b1 : b0;
                xh_mma(h, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
            }
            xh_flush(acc, h, tg, tg8);
        }
    }
    __shared__ float red[8][32][4];
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][lane][i] = acc[i];
    __syncthreads();
    if (warp != 0) {
        return;
    }
    for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += red[w2][lane][i];
    const int n0 = 2*t4, n1 = n0 + 1, row = r*16 + g;
    if (n0 < m) { out[(size_t) n0*KH + row] = acc[0]; out[(size_t) n0*KH + row + 8] = acc[2]; }
    if (n1 < m) { out[(size_t) n1*KH + row] = acc[1]; out[(size_t) n1*KH + row + 8] = acc[3]; }
}

// gate + up from the GGUF's rows: a block a 16-row tile (8 of gate, 8 of up) of a group, a warp 256 columns; a warp more than that spills
template <int B, int BD>
__global__ void __launch_bounds__(256, 4) k_iq_gate_up(const kf_job * __restrict__ jobs, const int * __restrict__ njobs, const float * __restrict__ jw,
        const __half * __restrict__ x, __half * __restrict__ acth, const int m) {
    const int job = blockIdx.y;
    if (job >= *njobs - KNG) return;
    const kf_job jb = jobs[job];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    constexpr int nwarps = 8, SB = KH/256/nwarps; constexpr size_t RB = (size_t) KH/256*IQ_ROW<B>;
    const uint4 * xr = (const uint4 *) (x + (size_t) (g < m ? g : 0)*KH + t4*16);
    float acc[4] = { 0.f, 0.f, 0.f, 0.f };
    iqr_row<B> ra[SB], rb[SB];
#pragma unroll
    for (int i = 0; i < SB; i++) { const size_t o = (size_t) (r*8 + g)*RB + (size_t) (warp*SB + i)*IQ_ROW<B>; iqr_load<B>((const char *) jb.gq + o, t4, ra[i]); iqr_load<B>((const char *) jb.gs + o, t4, rb[i]); }
#pragma unroll
    for (int i = 0; i < SB; i++) {
        const float da = __half2float(__low2half(u2h(ra[i].d)))*(XH_SCALE*(B == 6 ? 8192.0f : 2048.0f)), db = __half2float(__low2half(u2h(rb[i].d)))*(XH_SCALE*(B == 6 ? 8192.0f : 2048.0f));
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const int ch = 4*(warp*SB + i) + c;
            const uint4 b0 = xr[(size_t) ch*8], b1 = xr[(size_t) ch*8 + 1];
            uint32_t h[2] = { 0u, 0u };
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int ii = 4*c + q; uint32_t a[4];
                iqr_dequant<B>(ra[i], t4, ii >> 3, (ii >> 1) & 3, ii & 1, a[0], a[2]);
                iqr_dequant<B>(rb[i], t4, ii >> 3, (ii >> 1) & 3, ii & 1, a[1], a[3]);
                const uint4 & bb = (q >> 1) ? b1 : b0;
                xh_mma(h, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
            }
            xh_flush(acc, h, da, db);
        }
    }
    __shared__ float red[8][32][4];
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][lane][i] = acc[i];
    __syncthreads();
    if (warp != 0) return;
    for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += red[w2][lane][i];
    const int at = kf_pos<KF_O<BD>>((job & 3)*KG + r*8 + g), col = at & (KG - 1), n0 = 2*t4, n1 = n0 + 1;
    __half * ab = acth + ((size_t) (job & ~3) + at/KG)*KT*KG;
    if (n0 < m) store_at(ab + (size_t) n0*KG, col, kf_silu(acc[0])*acc[2]*jw[(job >> 2)*KT + n0]);
    if (n1 < m) store_at(ab + (size_t) n1*KG, col, kf_silu(acc[1])*acc[3]*jw[(job >> 2)*KT + n1]);
}

// down: a job a block of 256 columns of an expert, 8 warps split them; then the shared expert's 4 groups (INT8 tiles), a warp each; then the CPU's rows
template <int B>
__global__ void __launch_bounds__(256, 2) k_iq_down(const kf_job * __restrict__ jobs, const int * __restrict__ njobs, const __half * __restrict__ acth, float * __restrict__ out, const int m,
        const int shared_at, kf_cpu * cpu, const float * h_res, const uint32_t * h_flag) {
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, nj = (*njobs - KNG)/2;
    constexpr int nwarps = 8; constexpr size_t RB = (size_t) 2*IQ_ROW<B>;
    const int jb0 = warp*nj/nwarps, jb1 = (warp + 1)*nj/nwarps, tok = g < m ? g : 0;
    float acc[4] = { 0.f, 0.f, 0.f, 0.f };
    const auto load = [&](const int jj, iqr_row<B> & a, iqr_row<B> & b) {
        const char * p = (const char *) jobs[4*(jj >> 1)].dq + (size_t) (r*16 + g)*RB + (jj & 1)*IQ_ROW<B>;
        iqr_load<B>(p, t4, a); iqr_load<B>(p + 8*RB, t4, b);
    };
    for (int jj = jb0; jj < jb1; jj++) {   // the next job's weights asked for ahead: slower (3 rows: 17.5 -> 19.1 us in iq4, 20.1 -> 23.2 in iq5), registers
        iqr_row<B> a_, b_;
        load(jj, a_, b_);
        const float da = __half2float(__low2half(u2h(a_.d)))*(XH_SCALE*(B == 6 ? 8192.0f : 2048.0f)), db = __half2float(__low2half(u2h(b_.d)))*(XH_SCALE*(B == 6 ? 8192.0f : 2048.0f));
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const uint4 * xr = (const uint4 *) (acth + ((size_t) (2*jj + (c >> 1))*KT + tok)*KG + t4*16);
            const uint4 b0 = xr[(c & 1)*8], b1 = xr[(c & 1)*8 + 1];
            uint32_t h[2] = { 0u, 0u };
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int ii = 4*c + q; uint32_t a[4];
                iqr_dequant<B>(a_, t4, ii >> 3, (ii >> 1) & 3, ii & 1, a[0], a[2]);
                iqr_dequant<B>(b_, t4, ii >> 3, (ii >> 1) & 3, ii & 1, a[1], a[3]);
                const uint4 & bb = (q >> 1) ? b1 : b0;
                xh_mma(h, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
            }
            xh_flush(acc, h, da, db);
        }
    }
    for (int jj = 0; warp >= 4 && jj < 1; jj++) {
        const kf_job jr = jobs[2*nj + warp - 4];
        const uint4 * q8 = jr.dq + (size_t) r*4*32 + lane;
        const uint4 cw[4] = { __ldg(q8), __ldg(q8 + 32), __ldg(q8 + 64), __ldg(q8 + 96) };
        const uint16_t * s8 = (const uint16_t *) jr.ds;
        const float tg = bf(s8[r*16 + g])*(16.f*XH_SCALE), tg8 = bf(s8[r*16 + g + 8])*(16.f*XH_SCALE);
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wa = cw[2*c], wb = cw[2*c + 1];
            const uint4 * xr = (const uint4 *) (acth + ((size_t) (shared_at + warp - 4)*KT + tok)*KG + t4*16);
            uint32_t h[2] = { 0u, 0u };
            const uint4 b0 = xr[c*8], b1 = xr[c*8 + 1];
            const uint32_t w8[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_w8(w8[2*q], w8[2*q + 1], a);
                const uint4 & bb = (q >> 1) ? b1 : b0;
                xh_mma(h, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
            }
            xh_flush(acc, h, tg, tg8);
        }
    }
    const int n0 = 2*t4, n1 = n0 + 1, row = r*16 + g;
    if (cpu && cpu->n > 0) {   // the CPU's rows, a warp every eighth. One block polls the host, the others its word on the card
        if (threadIdx.x == 0) {
            const uint32_t want = cpu->expect;
            if (r == 0) {
                while ((int32_t) (*(const volatile uint32_t *) h_flag - want) < 0) {
                    ggml_cuda_poll_pause();
                }
                __threadfence_system();
                *(volatile uint32_t *) &cpu->ready = want;
            } else {
                while (*(const volatile uint32_t *) &cpu->ready != want) {
                    ggml_cuda_poll_pause();
                }
                __threadfence_system();
            }
        }
        __syncthreads();
        for (int i = warp; i < cpu->n; i += nwarps) {
            const int t = cpu->r[i]/KU;
            if (t == n0 || t == n1) {
                const volatile float * v = h_res + (size_t) cpu->r[i]*KH + row;
                const float v0 = v[0], v8 = v[8];
                acc[t - n0]     += cpu->w[i]*v0;
                acc[t - n0 + 2] += cpu->w[i]*v8;
            }
        }
    }
    __shared__ float red[8][32][4];
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][lane][i] = acc[i];
    __syncthreads();
    if (warp != 0) return;
    for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += red[w2][lane][i];
    if (n0 < m) { out[(size_t) n0*KH + row] = acc[0]; out[(size_t) n0*KH + row + 8] = acc[2]; }
    if (n1 < m) { out[(size_t) n1*KH + row] = acc[1]; out[(size_t) n1*KH + row + 8] = acc[3]; }
}

struct kf_layer { char * gate, * up, * down; const void * sgate; char * shared; bool tiled; };
std::mutex g_mu;
std::vector<kf_layer> g_layers;
constexpr size_t SHARED_B = KNG*(SGU_B + SDN_B);
char * g_slab = nullptr;   // ggml_cuda_moe_kf_reserve
int g_slab_n = 0, g_slab_used = 0, g_shared_n = 0;
bool g_iq = false;   // iq4_k, iq5_k, iq6_k experts in the expert cache

kf_layer * kf_find(const void * w) {
    for (kf_layer & l : g_layers) {
        if (l.gate == w || l.up == w || l.down == w) return &l;
    }
    return nullptr;
}

constexpr int KCH = 32;   // experts converted at a time, through a copy

void kf_convert(ggml_backend_cuda_context & ctx, kf_layer & l, const bool tiles) {
    cudaStream_t st = ctx.stream();
    ggml_cuda_pool_alloc<char> tmp(ctx.pool(), 2*KCH*EXP_B);
    char * c0 = tmp.get(), * c1 = c0 + KCH*EXP_B;
    for (int e = 0; e < KE; e += KCH) {
        const size_t o = (size_t) e*EXP_B, n = KCH*EXP_B;
        CUDA_CHECK(cudaMemcpyAsync(c0, l.gate + o, n, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(c1, l.up   + o, n, cudaMemcpyDeviceToDevice, st));
        if (tiles) k_kf_pack<false><<<dim3((2*KF*KH/8 + 2*KF*(KH/128) + 511)/512, KCH), 512, 0, st>>>(c0, c1, l.gate + o, l.up + o);
        else       k_kf_unpack<false><<<dim3(2*KF*(KH/128)*16/512, KCH), 512, 0, st>>>(c0, c1, l.gate + o, l.up + o);
        CUDA_CHECK(cudaMemcpyAsync(c0, l.down + o, n, cudaMemcpyDeviceToDevice, st));
        if (tiles) k_kf_pack<true><<<dim3((KH*KF/8 + KH*KNG + 511)/512, KCH), 512, 0, st>>>(c0, nullptr, l.down + o, nullptr);
        else       k_kf_unpack<true><<<dim3(KH*(KF/128)*16/512, KCH), 512, 0, st>>>(c0, nullptr, l.down + o, nullptr);
    }
    l.tiled = tiles;
}

} // namespace

namespace {
int iq_bits(const ggml_type t) { return t == GGML_TYPE_IQ4_K ? 4 : t == GGML_TYPE_IQ5_K ? 5 : t == GGML_TYPE_IQ6_K ? 6 : 0; }

// GGML_CUDA_MOE_IQ_ROWS=0: iq4_k, iq5_k, iq6_k by the generic MoE kernels (mmvq.cu)
bool iq_types(const ggml_type gate, const ggml_type down, const int cc) {
    static const bool on = !getenv("GGML_CUDA_MOE_IQ_ROWS") || atoi(getenv("GGML_CUDA_MOE_IQ_ROWS")) != 0;
    static const int join = getenv("GGML_CUDA_KF_JOIN") ? atoi(getenv("GGML_CUDA_KF_JOIN")) : 2;
    const int g = iq_bits(gate), d = iq_bits(down);
    return on && join == 2 && g && d && (g != 6 || d == 6) && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

bool iq_ok(const ggml_cuda_moe4_args & a, const int cc) {
    const int g = iq_bits(a.gu_type), d = iq_bits(a.down_type);
    const auto size = [](const int b) { return (size_t) KF*(KH/256)*(b == 4 ? 144 : b == 5 ? 176 : 212); };
    return iq_types(a.gu_type, a.down_type, cc) && (a.T <= KT || (ggml_cuda_moe_kf_prompt_on() && a.router_bf16)) && !a.table && (!a.hplan || a.tab) &&
        a.gate_nb2 >= size(g) && a.up_nb2 == a.gate_nb2 && a.down_nb2 >= size(d) &&
        (((uintptr_t) a.gate | (uintptr_t) a.up | (uintptr_t) a.down | a.gate_nb2 | a.down_nb2) & 15) == 0;
}

typedef void (*iq_route_fn)(const float *, const void *, const float *, float *, __half *, int *, float *, int *, const int, const kf_base, kf_job *, __half *, const int, const kf_host);
typedef void (*iq_gu_fn)(const kf_job *, const int *, const float *, const __half *, __half *, const int);
typedef void (*iq_dn_fn)(const kf_job *, const int *, const __half *, float *, const int, const int, kf_cpu *, const float *, const uint32_t *);
struct iq_fns { iq_route_fn route[2][2]; iq_gu_fn gu; iq_dn_fn dn; };
template <int G, int D> iq_fns iq_of() { return { { { k_kf_route<false, true, false, G, D>, k_kf_route<false, true, true, G, D> }, { k_kf_route<true, true, false, G, D>, k_kf_route<true, true, true, G, D> } }, k_iq_gate_up<G, D>, k_iq_down<D> }; }
iq_fns iq_pick(const int g, const int d) {
    switch (10*g + d) {
        case 44: return iq_of<4, 4>();
        case 45: return iq_of<4, 5>();
        case 46: return iq_of<4, 6>();
        case 54: return iq_of<5, 4>();
        case 55: return iq_of<5, 5>();
        case 56: return iq_of<5, 6>();
        default: return iq_of<6, 6>();
    }
}
} // namespace

bool ggml_cuda_moe_kf_iq(const ggml_type gate, const ggml_type down, const int device) { return iq_types(gate, down, ggml_cuda_info().devices[device].cc); }

bool ggml_cuda_moe_kf_ok(const ggml_cuda_moe4_args & a, const int device) {
    static const bool on = !getenv("GGML_CUDA_MOE_KF") || atoi(getenv("GGML_CUDA_MOE_KF")) != 0;
    const int cc = ggml_cuda_info().devices[device].cc;
    if (iq_bits(a.gu_type)) {
        return iq_ok(a, cc);
    }
    return on && a.gu_type == GGML_TYPE_KF4 && a.down_type == GGML_TYPE_KF4 && !a.table && (!a.hplan || a.direct) && (a.T <= KT || (ggml_cuda_moe_kf_prompt_on() && a.router_bf16)) && GGML_CUDA_CC_IS_NVIDIA(cc) &&
        ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE && a.gate_nb2 == EXP_B && a.up_nb2 == EXP_B && a.down_nb2 == EXP_B &&
        (((uintptr_t) a.gate | (uintptr_t) a.up | (uintptr_t) a.down) & 15) == 0;
}

bool ggml_cuda_moe_kf_prompt_type(const ggml_type gate, const ggml_type down, const int device) {
    return ggml_cuda_moe_kf_prompt_on() && (gate == GGML_TYPE_KF4 || iq_types(gate, down, ggml_cuda_info().devices[device].cc));
}

bool ggml_cuda_moe_kf_prompt_on() {
    static const bool on = !getenv("GGML_CUDA_KF_PROMPT") || atoi(getenv("GGML_CUDA_KF_PROMPT")) != 0;
    return on;
}

bool ggml_cuda_moe_kf_file_tiled() {
    static const bool on = getenv("GGML_KF4_FILE_TILES") && atoi(getenv("GGML_KF4_FILE_TILES")) != 0;
    return on;
}

void ggml_cuda_moe_kf_note(const ggml_tensor * t) {
    if (t->type == GGML_TYPE_Q8_0 && t->ne[0] == KH && t->ne[1] == KF && strstr(t->name, ".ffn_gate_shexp.weight")) {
        std::lock_guard<std::mutex> lock(g_mu);
        g_shared_n++;
    }
}

void ggml_cuda_moe_kf_expect(const ggml_type experts, const int device) {
    if (iq_types(experts, experts, ggml_cuda_info().devices[device].cc)) {
        std::lock_guard<std::mutex> lock(g_mu);
        g_iq = true;
    }
}

// taken before the cache sizes its pools: later there is no room left, and the captured graphs went without (a step twice as long)
void ggml_cuda_moe_kf_reserve() {
    std::lock_guard<std::mutex> lock(g_mu);
    if (!g_slab && g_shared_n > 0 && (g_iq || ggml_cuda_moe_kf_file_tiled())) {
        CUDA_CHECK(cudaMalloc((void **) &g_slab, g_shared_n*SHARED_B));
        g_slab_n = g_shared_n;
        GGML_LOG_INFO("%s: %.1f MiB for %d shared experts in tiles\n", __func__, g_slab_n*SHARED_B/1048576.0, g_slab_n);
    }
}

bool ggml_cuda_moe_kf_is_tiled(const void * weight) {
    std::lock_guard<std::mutex> lock(g_mu);
    const kf_layer * l = kf_find(weight);
    return l && l->tiled;
}

bool ggml_cuda_moe_kf_tiles(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a) {
    std::lock_guard<std::mutex> lock(g_mu);
    kf_layer * l = kf_find(a.gate);
    const int bg = iq_bits(a.gu_type), bd = iq_bits(a.down_type);   // iq rows: the shared expert's record only
    if (l && (l->tiled || bg)) {
        return false;
    }
    cudaStream_t st = ctx.stream();
    if (!l) {
        char * sh = nullptr;
        if (g_slab_used < g_slab_n) {
            sh = g_slab + (size_t) g_slab_used++*SHARED_B;
        } else {
            CUDA_CHECK(cudaMalloc((void **) &sh, SHARED_B));
        }
        (bg == 0 ? k_kf_shared<false, 0> : bg == 4 ? k_kf_shared<false, 4> : k_kf_shared<false, 5>)
            <<<dim3(2*KG/16*(KH/128), KNG), 512, 0, st>>>((const char *) a.sgate, (const char *) a.sup, sh);
        (bd == 0 ? k_kf_shared<true, 0> : bd == 4 ? k_kf_shared<true, 4> : k_kf_shared<true, 5>)<<<dim3(KH/16, KNG), 512, 0, st>>>((const char *) a.sdown, nullptr, sh + KNG*SGU_B);
        g_layers.push_back({ (char *) a.gate, (char *) a.up, (char *) a.down, a.sgate, sh, false });
        l = &g_layers.back();
        if (g_layers.size() == 1) {
            GGML_LOG_INFO("%s: routed experts %s (QEngine's MoE kernels)\n", __func__, bg ? "read from their rows" : "in KF4 tiles");
        }
    }
    if (bg) {
        return true;
    }
    if (ggml_cuda_moe_kf_file_tiled()) {
        l->tiled = true;
        return true;
    }
    kf_convert(ctx, *l, true);
    return true;
}

bool ggml_cuda_moe_kf_rows(ggml_backend_cuda_context & ctx, const void * weight) {
    std::lock_guard<std::mutex> lock(g_mu);
    GGML_ASSERT(!ggml_cuda_moe_kf_file_tiled() && "a KF4 file in tiles: a MoE block the tiles' kernels do not take");
    kf_layer * l = kf_find(weight);
    if (!l || !l->tiled) {
        return false;
    }
    kf_convert(ctx, *l, false);
    return true;
}

void ggml_cuda_moe_kf(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a) {
    const char * sh = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const kf_layer * l = kf_find(a.gate);
        GGML_ASSERT(iq_bits(a.gu_type) || (l && l->tiled));
        sh = l ? l->shared : nullptr;
    }
    if (!sh && a.T <= KT) {   // iq rows, the first graphs: ggml_cuda_moe_kf_prepare came before the cache's registration
        ggml_cuda_moe4(ctx, a);
        return;
    }
    if (a.T > KT) {
        if (!sh) {   // the experts came to the card after ggml_cuda_moe_kf_prepare
            ggml_cuda_moe_kf_tiles(ctx, a);
            std::lock_guard<std::mutex> lock(g_mu);
            sh = kf_find(a.gate)->shared;
        }
        ggml_cuda_moe_kf_prompt(ctx, a, sh);
        return;
    }
    const int T = a.T, maxj = KNG*(T*KU + 1);
    cudaStream_t st = ctx.stream();
    const size_t n_xh = GGML_PAD((size_t) T*KH*2, 256), n_act = GGML_PAD((size_t) maxj*KT*KG*2, 256), n_jobs = GGML_PAD((size_t) maxj/KNG*sizeof(int), 256),
        n_jw = GGML_PAD((size_t) maxj/KNG*KT*4, 256), n_lg = GGML_PAD((size_t) T*(KE + 1)*4, 256),
        n_tab = GGML_PAD((size_t) maxj*sizeof(kf_job), 256);
    const int bg = iq_bits(a.gu_type);
    const size_t n_cpu = bg && a.hplan ? GGML_PAD(sizeof(kf_cpu), 256) : 0;
    ggml_cuda_pool_alloc<char> mem(ctx.pool(), n_xh + n_act + n_jobs + n_jw + n_lg + n_tab + 256 + n_cpu);
    char * p = mem.get();
    __half * xh = (__half *) p; p += n_xh;
    __half * act = (__half *) p; p += n_act;
    int * ex = (int *) p; p += n_jobs;
    float * jw = (float *) p; p += n_jw;
    float * lg = (float *) p; p += n_lg;
    kf_job * jobs = (kf_job *) p; p += n_tab;
    int * nj = (int *) p; p += 256;
    kf_cpu * cpu = n_cpu ? (kf_cpu *) p : nullptr;
    const kf_base base = { (const char *) a.gate, (const char *) a.up, (const char *) a.down, sh, sh + KNG*SGU_B, (size_t) a.gate_nb2, (size_t) a.down_nb2 };
    const kf_host host = { a.hplan, a.hflag, a.d_seq, a.d_expect, a.mail, a.h_ids, a.slot, a.tab, a.tab_ids, a.tab_ids_h, a.tab_last,
        a.direct, a.m_ids, a.h_act8, a.x, cpu };
    const dim3 g1(KE + 1 + KH/128, (T + 3)/4);
    static const int join = getenv("GGML_CUDA_KF_JOIN") ? atoi(getenv("GGML_CUDA_KF_JOIN")) : 2;
    const int slot = join > 0 ? ggml_cuda_wait_slot(&ctx) : -1;
    if (bg) {
        if (slot < 0) {
            ggml_cuda_moe4(ctx, a);   // the same rows by the generic kernels
            return;
        }
        const iq_fns f = iq_pick(bg, iq_bits(a.down_type));
        const int G = (T + 3)/4, nb = KH/128*G/2 + ((KE + 1)*G + 1)/2 + KNG*(2*KG/16)/2 + 1;
        f.route[a.router_bf16][a.hplan != nullptr]<<<nb, 256, 0, st>>>(a.x, a.router, a.shared_router, lg, xh, ex, jw, nj, T, base, jobs, act, slot, host);
        f.gu<<<dim3(2*KG/16, maxj - KNG), 256, 0, st>>>(jobs, nj, jw, xh, act, T);
        f.dn<<<KH/16, 256, 0, st>>>(jobs, nj, act, a.out, T, KNG*KU*T, a.direct ? nullptr : cpu, a.h_res, a.h_flag);
        return;
    }
    if (slot >= 0) {
        const int G = (T + 3)/4, nb = KH/128*G/2 + ((KE + 1)*G + 1)/2 + (join == 2 ? KNG*(2*KG/16)/2 : 0) + 1;
        const auto route = a.direct ? (join == 2 ? (a.router_bf16 ? k_kf_route<true, true, true> : k_kf_route<false, true, true>) : (a.router_bf16 ? k_kf_route<true, false, true> : k_kf_route<false, false, true>)) :
                                      (join == 2 ? (a.router_bf16 ? k_kf_route<true, true, false> : k_kf_route<false, true, false>) : (a.router_bf16 ? k_kf_route<true, false, false> : k_kf_route<false, false, false>));
        route<<<nb, 256, 0, st>>>(a.x, a.router, a.shared_router, lg, xh, ex, jw, nj, T, base, jobs, act, slot, host);
    } else {
    if (a.router_bf16) k_kf_input<true><<<g1, 128, 0, st>>>(a.x, a.router, a.shared_router, lg, xh, T);
    else               k_kf_input<false><<<g1, 128, 0, st>>>(a.x, a.router, a.shared_router, lg, xh, T);
    (a.direct ? k_kf_plan<true> : k_kf_plan<false>)<<<1, 256, 0, st>>>(lg, ex, jw, nj, T, base, jobs, host);
    }
    const bool ahead = slot >= 0 && join == 2;   // the shared expert's gate and up are done
    (ahead ? k_kf_gate_up<false> : k_kf_gate_up<true>)<<<dim3(2*KG/16, ahead ? maxj - KNG : maxj), 128, 0, st>>>(jobs, nj, jw, xh, act, T);
    (a.direct ? k_kf_down<true> : k_kf_down<false>)<<<KH/16, 256, 0, st>>>(ex, base, nj, act, a.out, T, ahead ? KNG*KU*T : -1, jobs);
}

void ggml_cuda_moe_kf_release(const void * base, const size_t size) {
    std::lock_guard<std::mutex> lock(g_mu);
    for (size_t i = 0; i < g_layers.size();) {
        const char * w = g_layers[i].gate, * s = (const char *) g_layers[i].sgate;   // the cache: the routed experts in RAM, the shared one on the card
        if ((w >= (const char *) base && w < (const char *) base + size) || (s >= (const char *) base && s < (const char *) base + size)) {
            const char * sh = g_layers[i].shared;
            if (!g_slab || sh < g_slab || sh >= g_slab + (size_t) g_slab_n*SHARED_B) {
                CUDA_CHECK(cudaFree(g_layers[i].shared));
            }
            g_layers.erase(g_layers.begin() + i);
            g_slab_used = g_layers.empty() ? 0 : g_slab_used;
        } else {
            i++;
        }
    }
}

#else

bool ggml_cuda_moe_kf_ok(const ggml_cuda_moe4_args &, int) { return false; }
bool ggml_cuda_moe_kf_iq(ggml_type, ggml_type, int) { return false; }
bool ggml_cuda_moe_kf_tiles(ggml_backend_cuda_context &, const ggml_cuda_moe4_args &) { return false; }
bool ggml_cuda_moe_kf_rows(ggml_backend_cuda_context &, const void *) { return false; }
bool ggml_cuda_moe_kf_is_tiled(const void *) { return false; }
bool ggml_cuda_moe_kf_file_tiled() { return false; }
void ggml_cuda_moe_kf_note(const ggml_tensor *) {}
void ggml_cuda_moe_kf_expect(ggml_type, int) {}
void ggml_cuda_moe_kf_reserve() {}
bool ggml_cuda_moe_kf_prompt_on() { return false; }
bool ggml_cuda_moe_kf_prompt_type(ggml_type, ggml_type, int) { return false; }
void ggml_cuda_moe_kf(ggml_backend_cuda_context &, const ggml_cuda_moe4_args &) { GGML_ABORT("moe-kf"); }
void ggml_cuda_moe_kf_release(const void *, size_t) {}

#endif // GGML_USE_HIP
