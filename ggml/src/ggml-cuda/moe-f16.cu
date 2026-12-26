// The routed experts of a prompt on the RDNA3 matrix cores, in FP16 accumulated in FP32 (GGML_CUDA_MOE_F16=0: off), in place
// of the MMQ products of the grouped MoE block (mmq.cu, moe_block_grouped_impl): gate and up with their SwiGLU written as
// FP16 rows, then down from those rows (plain or weighted into its token's row, ggml_mul_mat_id_sum).
//
// The weights are decoded to FP16 with their scale, the activation is FP16: the products accumulate straight into FP32,
// with no epilogue per block of 32 values (MMQ's int8 products pay one, on the unit the matrix cores share). An item is
// 128 weight rows (gate/up: the 64 gate and 64 up rows of 64 features, interleaved; down: 128 output rows) against up
// to 128 routed rows of one expert; the blocks walk the items. Per stage of 64 values: the 256 threads decode the rows'
// two blocks of 32 and stage the activation in shared memory, the raw bits of the next stage read into registers
// meanwhile; the waves are 4 along the weight rows x 2 along the tokens (6 fragment loads for 8 products), a wave's
// token columns past the item's rows skipped.
//
// The structure, the int8-to-FP16 conversion by byte permutes, Q2_0's and the codebook formats' fast decode are
// Strata-rdna3's native_h11p_kernel (src/prefill/moe_fused_iq.cu, MIT, nicejunjie and the Strata contributors), itself
// after gufo's RoutedF16GEMMKernel (MIT, the gufo contributors). IQ3_K and IQ3_KS are decoded as MMQ's load tiles do.
// IQ4_XS is IQ4_NL's decode with the 6-bit scale of each 32 values (a block of 256: 8 units). IQ4_K, IQ5_K, IQ6_K (gate/up):
// their tables of 16, 32, 64 values by byte permutes, a scale and a grid bit per 16 values.
//
// RX 7900 XT, 512 experts, 10 a token, 9536 tokens (standalone bench): gate/up + SwiGLU 12.5 - 13.6 ms (46 - 50 TFLOPS;
// MMQ: ~19.3 ms and its SwiGLU and quantization), down 6.2 - 6.5 ms (MMQ ~9.1); at 32768 tokens 53 - 54 TFLOPS.

#include "common.cuh"
#include "convert.cuh"
#include "moe-f16.cuh"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

struct moe_f16_tile { int e, row0, n; };   // up to 128 routed rows of expert e, from row0

static constexpr int T_IQ4_NL = GGML_TYPE_IQ4_NL, T_IQ2_S = GGML_TYPE_IQ2_S, T_Q2_0 = GGML_TYPE_Q2_0, T_IQ3_K = GGML_TYPE_IQ3_K, T_IQ3_KS = GGML_TYPE_IQ3_KS, T_IQ4_XS = GGML_TYPE_IQ4_XS;
static constexpr int T_IQ4_K = GGML_TYPE_IQ4_K, T_IQ5_K = GGML_TYPE_IQ5_K, T_IQ6_K = GGML_TYPE_IQ6_K;
static constexpr int T_Q8_0 = GGML_TYPE_Q8_0, T_Q2_K = GGML_TYPE_Q2_K, T_Q3_K = GGML_TYPE_Q3_K, T_Q4_K = GGML_TYPE_Q4_K, T_Q5_K = GGML_TYPE_Q5_K, T_Q6_K = GGML_TYPE_Q6_K;
static __host__ __device__ constexpr int block_bytes(int t) {
    return t == T_IQ2_S ? 82 : t == T_IQ3_K ? 110 : t == T_IQ3_KS ? 104 : t == T_IQ4_XS ? 136 : t == T_IQ4_K ? 144 : t == T_IQ5_K ? 176 : t == T_IQ6_K ? 212 :
           t == T_Q8_0 ? 34 : t == T_Q2_K ? 84 : t == T_Q3_K ? 110 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q6_K ? 210 : 18;
}
static __host__ __device__ constexpr int block_vals(int t)  { return t == T_IQ4_NL || t == T_Q8_0 ? 32 : t == T_Q2_0 ? 64 : 256; }
static __host__ __device__ constexpr int raw_words(int t)   {
    return t == T_IQ4_NL || t == T_IQ4_XS || t == T_IQ4_K ? 5 : t == T_IQ5_K || t == T_Q8_0 || t == T_Q3_K || t == T_Q6_K ? 9 :
           t == T_IQ3_K || t == T_IQ3_KS || t == T_IQ6_K || t == T_Q2_K || t == T_Q4_K || t == T_Q5_K ? 10 : 3;
}

// MOE_F16_KSCALE_F32 (1): IQ4_K, IQ5_K, IQ6_K decoded with their sub-block scale d x ls in FP32, each value rounded once
// to FP16 (0: the scale in FP16, then the product, two roundings)
// DIAGNOSTIC MOE_F16_PL_ALWAYS=1: IQ5_K and IQ6_K read their qh bit planes at every stage (no state kept in pl)
#ifndef MOE_F16_PL_ALWAYS
#define MOE_F16_PL_ALWAYS 0
#endif
#ifndef MOE_F16_KSCALE_F32
#define MOE_F16_KSCALE_F32 1
#endif

// the host pass sees the kernels too; only the RDNA3 device pass has the FP16 WMMA
#if defined(GGML_USE_HIP)
#define MOE_F16_HIP 1
#if defined(RDNA3)
#define MOE_F16_DEVICE 1
#endif

namespace {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float    v8f  __attribute__((ext_vector_type(8)));




typedef _Float16 h2 __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ v8f wmma(const v16h a, const v16h b, const v8f c) {
#if defined(MOE_F16_DEVICE)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    GGML_UNUSED_VARS(a, b);
    return c;
#endif // defined(MOE_F16_HIP)
}
struct u4 { uint32_t x, y, z, w; };
constexpr int HLD = 72;   // halves per LDS row: 64 values + 8 (no bank conflicts between the rows of a fragment)
static __device__ __forceinline__ uint32_t ld16(const uint8_t * p) { return *(const uint16_t *) p; }
static __device__ __forceinline__ uint32_t ld32(const uint8_t * p) { return ld16(p) | (ld16(p + 2) << 16); }
static __device__ __forceinline__ v16h ldf(const _Float16 * p) {   // 16 halves, 32-byte aligned
    const u4 * q = (const u4 *) p;
    struct { u4 a, b; } t{q[0], q[1]};
    return __builtin_bit_cast(v16h, t);
}


struct u2 { uint32_t x, y; };

// 4 nibbles (0..15, one per byte) through a 16-entry int8 table held in 4 words (Strata's table16_one)
static __device__ __forceinline__ uint32_t table16_one(const uint32_t x, const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t1, t0, p), b = __builtin_amdgcn_perm(t3, t2, p);
    return __builtin_amdgcn_perm(b, a, ((x >> 1) & 0x04040404u) | 0x03020100u);
}
// 4 indices (0..31) through a 32-entry int8 table held in 8 words; 0..63 through 64 entries in 16 words
static __device__ __forceinline__ uint32_t table32_one(const uint32_t x, const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3,
        const uint32_t t4, const uint32_t t5, const uint32_t t6, const uint32_t t7) {
    const uint32_t a = table16_one(x, t0, t1, t2, t3), b = table16_one(x, t4, t5, t6, t7);
    return __builtin_amdgcn_perm(b, a, ((x >> 2) & 0x04040404u) | 0x03020100u);
}
static __device__ __forceinline__ uint32_t table64_iq6(const uint32_t x) {   // iq6nl_values' first 64 entries
    const uint32_t a = table32_one(x, 0x938D8781u, 0xA8A39E98u, 0xBAB6B1ACu, 0xCAC6C2BEu, 0xD8D4D1CDu, 0xE4E1DEDBu, 0xF0EDEAE7u, 0xFBF8F5F3u);
    const uint32_t b = table32_one(x, 0x060300FEu, 0x110E0C09u, 0x1E1B1714u, 0x2C282421u, 0x3B37332Fu, 0x4D48443Fu, 0x625C5752u, 0x79736D67u);
    return __builtin_amdgcn_perm(b, a, ((x >> 3) & 0x04040404u) | 0x03020100u);
}
// 4 int8 times a scale as 4 FP16 (two words): a code c as the half 1024 + (c ^ 128), minus 1152, times the scale.
// conv4o: plus a small integer shift folded into the offset (exact: c + shift, then the scale)
static __device__ __forceinline__ void conv4o(const uint32_t q, const h2 sc, const h2 off, uint32_t & w0, uint32_t & w1) {
    const uint32_t u = q ^ 0x80808080u;
    w0 = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u)) + off)*sc);
    w1 = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u)) + off)*sc);
}
// conv4f: the same in FP32, rounded once to FP16: (c + shift) x sc as fma(c + 128, sc, (shift - 128) sc), sc in FP32
static __device__ __forceinline__ void conv4f(const uint32_t q, const float sc, const float osc, uint32_t & w0, uint32_t & w1) {
    const uint32_t u = q ^ 0x80808080u;
    const h2 a = {(_Float16) fmaf((float) (u & 255), sc, osc), (_Float16) fmaf((float) ((u >> 8) & 255), sc, osc)};
    const h2 b = {(_Float16) fmaf((float) ((u >> 16) & 255), sc, osc), (_Float16) fmaf((float) (u >> 24), sc, osc)};
    w0 = __builtin_bit_cast(uint32_t, a);
    w1 = __builtin_bit_cast(uint32_t, b);
}
static __device__ __forceinline__ void conv4(const uint32_t q, const h2 sc, uint32_t & w0, uint32_t & w1) {
    const h2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
    const uint32_t u = q ^ 0x80808080u;
    w0 = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u)) + off)*sc);
    w1 = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u)) + off)*sc);
}

// the raw bits of the 32 values `uj` of stage s (64 values) of a weight row
// pl (IQ3_K, IQ3_KS): the block's bit planes kept from a stage to the next ones that read them: the 2-bit plane of
// 4 units (two stages of a thread), the high-bit plane of the block's 8 units (four stages)
template <int WT> static __device__ __forceinline__ void load_unit(const uint8_t * wrow, const int s, const int uj, uint32_t (& raw)[raw_words(WT)], uint32_t (& pl)[16]) {
    if constexpr (WT == T_IQ4_NL) {
        const uint8_t * bp = wrow + (2*s + uj)*18;
#pragma unroll
        for (int k = 0; k < 4; k++) raw[k] = ld32(bp + 2 + 4*k);
        raw[4] = ld16(bp);
    } else if constexpr (WT == T_IQ4_XS) {   // IQ4_NL's values, 8 units a block of 256 with a 6-bit scale each
        const uint8_t * bp = wrow + (s >> 2)*136;
        const int ib = 2*(s & 3) + uj;
#pragma unroll
        for (int k = 0; k < 4; k++) raw[k] = ld32(bp + 8 + 16*ib + 4*k);
        const uint32_t ls = (((uint32_t) bp[4 + ib/2] >> (4*(ib % 2))) & 15) | (((ld16(bp + 2) >> (2*ib)) & 3) << 4);
        raw[4] = ld16(bp) | (ls << 16);
    } else if constexpr (WT == T_Q2_0) {
        const uint8_t * bp = wrow + s*18;
        raw[0] = ld32(bp + 2 + 8*uj); raw[1] = ld32(bp + 6 + 8*uj); raw[2] = ld16(bp);
    } else if constexpr (WT == T_IQ2_S) {
        const uint8_t * bp = wrow + (s >> 2)*82;
        const int ib = 2*(s & 3) + uj;
        raw[0] = ld32(bp + 2 + 4*ib);
        raw[1] = ld32(bp + 34 + 4*ib);
        raw[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) bp[74 + ib] << 24);
    } else if constexpr (WT == T_Q8_0) {   // a block of 32 int8 a unit
        const uint8_t * bp = wrow + (2*s + uj)*34;
#pragma unroll
        for (int m = 0; m < 8; m++) raw[m] = ld32(bp + 2 + 4*m);
        raw[8] = ld16(bp);
    } else if constexpr (WT == T_Q4_K || WT == T_Q5_K) {
        // the 32 values of unit ib: nibble uj of 32 bytes (Q5_K: and bit ib of qh), its 6-bit scale and min (the
        // block's 12 bytes as get_scale_min_k4), d and dmin
        constexpr bool K5 = WT == T_Q5_K;
        const uint8_t * bp = wrow + (s >> 2)*block_bytes(WT);
        const int ib = 2*(s & 3) + uj;
        const uint8_t * qs = bp + (K5 ? 48 : 16) + 32*(s & 3), * sc = bp + 4;
        if constexpr (K5) {
            if (MOE_F16_PL_ALWAYS || (s & 3) == 0) {
#pragma unroll
                for (int m = 0; m < 8; m++) pl[8 + m] = ld32(bp + 16 + 4*m);
            }
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            raw[m] = (ld32(qs + 4*m) >> (4*uj)) & 0x0f0f0f0fu;
            if constexpr (K5) {
                raw[m] |= ((pl[8 + m] >> ib) & 0x01010101u) << 4;
            }
        }
        const uint32_t d6 = ib < 4 ? sc[ib] & 63 : (sc[ib + 4] & 15) | ((sc[ib - 4] >> 6) << 4);
        const uint32_t m6 = ib < 4 ? sc[ib + 4] & 63 : (sc[ib + 4] >> 4) | ((sc[ib] >> 6) << 4);
        raw[8] = ld32(bp);   // d, dmin
        raw[9] = d6 | (m6 << 8);
    } else if constexpr (WT == T_Q2_K || WT == T_Q3_K) {
        // unit ib: the 2-bit field j = ib % 4 of 32 bytes of half n = ib / 4 (Q3_K: and bit 4 n + j of hmask, kept in
        // pl for the block), the 4-bit scales and mins (Q2_K) or 6-bit scales (Q3_K) of its two blocks of 16
        constexpr bool K3 = WT == T_Q3_K;
        const uint8_t * bp = wrow + (s >> 2)*block_bytes(WT);
        const int ib = 2*(s & 3) + uj, n = ib >> 2, j = ib & 3;
        const uint8_t * qs = bp + (K3 ? 32 : 16) + 32*n;
        if constexpr (K3) {
            if (MOE_F16_PL_ALWAYS || (s & 3) == 0) {
#pragma unroll
                for (int m = 0; m < 8; m++) pl[8 + m] = ld32(bp + 4*m);
            }
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            raw[m] = (ld32(qs + 4*m) >> (2*j)) & 0x03030303u;
            if constexpr (K3) {
                raw[m] |= ((pl[8 + m] >> (4*n + j)) & 0x01010101u) << 2;   // the value + 4 when the bit is set
            }
        }
        if constexpr (K3) {
            const uint8_t * sc = bp + 96;
            uint32_t v[2];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int i = 8*n + 2*j + h;
                const uint32_t lo = i < 8 ? sc[i] & 15 : sc[i - 8] >> 4;
                v[h] = lo | (((uint32_t) (sc[8 + (i & 3)] >> (2*(i >> 2))) & 3) << 4);
            }
            raw[8] = ld16(bp + 108) | (v[0] << 16) | (v[1] << 24);   // d, the two 6-bit scales (+ 32)
        } else {
            raw[8] = ld32(bp + 80);   // d, dmin
            raw[9] = ld16(bp + 8*n + 2*j);   // the two blocks' scale | min << 4
        }
    } else if constexpr (WT == T_Q6_K) {
        // unit ib of half n = ib / 4, r = ib % 4: nibble r / 2 of 32 bytes of ql at 64 n + 32 (r % 2), bits 2 r of
        // qh (32 bytes of the half, kept in pl), the int8 scales of its two blocks of 16
        const uint8_t * bp = wrow + (s >> 2)*210;
        const int ib = 2*(s & 3) + uj, n = ib >> 2, r = ib & 3;
        const uint8_t * ql = bp + 64*n + 32*(r & 1);
        if (MOE_F16_PL_ALWAYS || (s & 1) == 0) {
#pragma unroll
            for (int m = 0; m < 8; m++) pl[8 + m] = ld32(bp + 128 + 32*n + 4*m);
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            raw[m] = ((ld32(ql + 4*m) >> (4*(r >> 1))) & 0x0f0f0f0fu) | (((pl[8 + m] >> (2*r)) & 0x03030303u) << 4);
        }
        raw[8] = ld16(bp + 208) | (ld16(bp + 192 + 8*n + 2*r) << 16);   // d, the int8 scales of the two blocks of 16
    } else if constexpr (WT == T_IQ4_K) {   // 16 bytes a block of 32: low nibbles its values 0..15, high ones 16..31
        const uint8_t * bp = wrow + (s >> 2)*144;
        const int ib = 2*(s & 3) + uj;
#pragma unroll
        for (int k = 0; k < 4; k++) raw[k] = ld32(bp + 16 + 16*ib + 4*k);
        // d, the scales' low nibbles, their high bits, the grid bits of the two blocks of 16
        raw[4] = ld16(bp) | ((uint32_t) bp[8 + ib] << 16) | ((((uint32_t) bp[4 + ib/2] >> (4*(ib % 2))) & 15) << 24) |
                 (((ld16(bp + 2) >> (2*ib)) & 3) << 28);
    } else if constexpr (WT == T_IQ5_K) {   // the 5-bit indices: nibble uj of 32 bytes a block of 64, bit ib of qh
        const uint8_t * bp = wrow + (s >> 2)*176;
        const int ib = 2*(s & 3) + uj;
        const uint8_t * qs = bp + 16 + 32*(s & 3);
        if (MOE_F16_PL_ALWAYS || (s & 3) == 0) {
#pragma unroll
            for (int m = 0; m < 8; m++) pl[8 + m] = ld32(bp + 144 + 4*m);
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            raw[m] = ((ld32(qs + 4*m) >> (4*uj)) & 0x0f0f0f0fu) | (((pl[8 + m] >> ib) & 0x01010101u) << 4);
        }
        raw[8] = ld16(bp) | ((uint32_t) bp[8 + ib] << 16) | ((((uint32_t) bp[4 + ib/2] >> (4*(ib % 2))) & 15) << 24) |
                 (((ld16(bp + 2) >> (2*ib)) & 3) << 28);
    } else if constexpr (WT == T_IQ6_K) {   // the 6-bit indices: nibble uj of 32 bytes a block of 64, 2 bits of qh
        const uint8_t * bp = wrow + (s >> 2)*212;
        const int ib64 = s & 3, ib = 2*ib64 + uj;
        const uint8_t * qs = bp + 20 + 32*ib64;
        if (MOE_F16_PL_ALWAYS || (s & 1) == 0) {   // 32 bytes of qh a block of 128
#pragma unroll
            for (int m = 0; m < 8; m++) pl[8 + m] = ld32(bp + 148 + 32*(ib64/2) + 4*m);
        }
        const int sh = 4*(ib64 & 1) + 2*uj;
#pragma unroll
        for (int m = 0; m < 8; m++) {
            raw[m] = ((ld32(qs + 4*m) >> (4*uj)) & 0x0f0f0f0fu) | (((pl[8 + m] >> sh) & 0x03030303u) << 4);
        }
        raw[8] = ld16(bp) | (ld16(bp + 4 + 2*ib) << 16);   // d, the int8 scales of the two blocks of 16
        raw[9] = (ld16(bp + 2) >> (2*ib)) & 3;             // their grid bits
    } else {   // IQ3_K, IQ3_KS: the 3-bit indices of the 32 values, a byte each, with their grid bit
        constexpr bool KS = WT == T_IQ3_KS;
        const uint8_t * bp = wrow + (s >> 2)*block_bytes(WT);
        const int ib = 2*(s & 3) + uj;
        const uint8_t * qs = bp + (KS ? 8 : 14) + 32*(ib/4), * qh = bp + (KS ? 72 : 78);
        const uint32_t extra = ld16(bp + 2);
        const uint32_t g0 = KS ? ((extra >> (8 + ib)) & 1)*0x08080808u : ((extra >> (2*ib)) & 1)*0x08080808u;
        const uint32_t g1 = KS ? g0 : ((extra >> (2*ib + 1)) & 1)*0x08080808u;
        if ((s & 1) == 0) {
#pragma unroll
            for (int m = 0; m < 8; m++) pl[m] = ld32(qs + 4*m);
        }
        if ((s & 3) == 0) {
#pragma unroll
            for (int m = 0; m < 8; m++) pl[8 + m] = ld32(qh + 4*m);
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            raw[m] = ((pl[m] >> (2*(ib % 4))) & 0x03030303u) | (((pl[8 + m] >> ib) & 0x01010101u) << 2) | (m < 4 ? g0 : g1);
        }
        raw[8] = ld16(bp);
        raw[9] = KS ? (((uint32_t) bp[4 + ib % 4] >> (4*(ib/4))) & 15) | (((extra >> ib) & 1) << 4)
                    : (uint32_t) bp[6 + ib] | (((ld16(bp + 4) >> (2*ib)) & 3) << 8);
    }
}

// the unit as 32 FP16 with their scale, into 4 x 16 bytes of LDS
template <int WT> static __device__ __forceinline__ void put_unit(const uint32_t (& raw)[raw_words(WT)], u4 * wdst, const uint8_t * sgrid, const u2 * ssign) {
    uint32_t hw[16];
    if constexpr (WT == T_IQ4_NL || WT == T_IQ4_XS) {
        _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) raw[4]);
        if constexpr (WT == T_IQ4_XS) {
            d = (_Float16) ((float) d*(float) ((int) (raw[4] >> 16) - 32));
        }
        const h2 sc = {d, d};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            conv4(table16_one(raw[k],      0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u), sc, hw[2*k],     hw[2*k + 1]);
            conv4(table16_one(raw[k] >> 4, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u), sc, hw[2*k + 8], hw[2*k + 9]);
        }
    } else if constexpr (WT == T_Q8_0) {   // c x d: c exact in FP16, the product rounded once
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) raw[8]);
        const h2 sc = {d, d};
#pragma unroll
        for (int m = 0; m < 8; m++) conv4(raw[m], sc, hw[2*m], hw[2*m + 1]);
    } else if constexpr (WT == T_Q4_K || WT == T_Q5_K || WT == T_Q2_K || WT == T_Q3_K || WT == T_Q6_K) {
        // the K-quants: q x (d sc) - dmin m (Q2_K, Q4_K, Q5_K) or (q - 32) x d sc (Q6_K), (q - 4) x d sc (Q3_K, q with its
        // hmask bit as + 4), the scale in FP32 and each value rounded once to FP16 (conv4f: fma(q + 128, sc, osc))
        float sc0, osc0, sc1, osc1;
        if constexpr (WT == T_Q4_K || WT == T_Q5_K) {
            const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) raw[8]), dm = (float) __builtin_bit_cast(_Float16, (uint16_t) (raw[8] >> 16));
            sc0 = sc1 = d*(float) (raw[9] & 255);
            osc0 = osc1 = -128.0f*sc0 - dm*(float) (raw[9] >> 8);
        } else if constexpr (WT == T_Q2_K) {
            const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) raw[8]), dm = (float) __builtin_bit_cast(_Float16, (uint16_t) (raw[8] >> 16));
            sc0 = d*(float) (raw[9] & 15);        osc0 = -128.0f*sc0 - dm*(float) ((raw[9] >> 4) & 15);
            sc1 = d*(float) ((raw[9] >> 8) & 15); osc1 = -128.0f*sc1 - dm*(float) ((raw[9] >> 12) & 15);
        } else {
            constexpr float bias = WT == T_Q6_K ? 32.0f : 4.0f;
            const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) raw[8]);
            if constexpr (WT == T_Q6_K) {
                sc0 = d*(float) (int8_t) (raw[8] >> 16); sc1 = d*(float) (int8_t) (raw[8] >> 24);
            } else {
                sc0 = d*(float) ((int) ((raw[8] >> 16) & 255) - 32); sc1 = d*(float) ((int) (raw[8] >> 24) - 32);
            }
            osc0 = (-128.0f - bias)*sc0; osc1 = (-128.0f - bias)*sc1;
        }
#pragma unroll
        for (int m = 0; m < 8; m++) conv4f(raw[m], m < 4 ? sc0 : sc1, m < 4 ? osc0 : osc1, hw[2*m], hw[2*m + 1]);
    } else if constexpr (WT == T_Q2_0) {   // a code c as the half 1024 + 256 c, / 256 - 5 = c - 1 (Strata's Q2FAST)
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) raw[2]);
        const h2 sc = {d, d}, k256 = {(_Float16) 0.00390625f, (_Float16) 0.00390625f}, m5 = {(_Float16) -5.0f, (_Float16) -5.0f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint32_t x = raw[h];
            const uint32_t A = (x & 0x03030303u) | 0x64646464u, B = ((x >> 2) & 0x03030303u) | 0x64646464u;
            const uint32_t C = ((x >> 4) & 0x03030303u) | 0x64646464u, D = ((x >> 6) & 0x03030303u) | 0x64646464u;
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const uint32_t sel = 0x0Cu | ((uint32_t) b << 8) | (0x0Cu << 16) | ((uint32_t) (4 + b) << 24);
                const h2 p0 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(B, A, sel)), p1 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(D, C, sel));
                hw[8*h + 2*b]     = __builtin_bit_cast(uint32_t, (p0*k256 + m5)*sc);
                hw[8*h + 2*b + 1] = __builtin_bit_cast(uint32_t, (p1*k256 + m5)*sc);
            }
        }
    } else if constexpr (WT == T_IQ2_S) {
        const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) raw[2]);
        const uint32_t qh = (raw[2] >> 16) & 255, sc = raw[2] >> 24;
        const _Float16 sa = (_Float16) (d*(0.5f + (float) (sc & 15))*0.25f), sb = (_Float16) (d*(0.5f + (float) (sc >> 4))*0.25f);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t idx = ((raw[0] >> (8*l)) & 255) | (((qh >> (2*l)) & 3) << 8);
            const u4 g = ((const u4 *) sgrid)[idx];
            const uint32_t sg = (raw[1] >> (8*l)) & 255;
            const u2 ma = ssign[sg & 15], mb = ssign[sg >> 4];
            const h2 scl = l >= 2 ? h2{sb, sb} : h2{sa, sa};
            hw[4*l]     = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g.x ^ ma.x)*scl);
            hw[4*l + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g.y ^ ma.y)*scl);
            hw[4*l + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g.z ^ mb.x)*scl);
            hw[4*l + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g.w ^ mb.y)*scl);
        }
    } else if constexpr (WT == T_IQ4_K || WT == T_IQ5_K || WT == T_IQ6_K) {
        // the shifted grid (a bit of 'extra' per block of 16) is the base grid + 4 (IQ4_K), + 2 (IQ5_K), + 1 (IQ6_K)
        // at every entry of the tables: the shift is folded into conv4o's offset, the value is the table's
        constexpr int RW = raw_words(WT);
        const uint32_t sw = raw[RW == 10 ? 8 : RW - 1];
        const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) sw);
        int ls0, ls1;
        uint32_t g;
        if constexpr (WT == T_IQ6_K) {
            ls0 = (int8_t) (sw >> 16); ls1 = (int8_t) (sw >> 24);
            g = raw[9];
        } else {
            const uint32_t sl = (sw >> 16) & 255, sh = (sw >> 24) & 15;
            ls0 = (int) ((sl & 15) | ((sh & 3) << 4)) - 32;
            ls1 = (int) ((sl >> 4) | ((sh >> 2) << 4)) - 32;
            g = sw >> 28;
        }
        constexpr float step = WT == T_IQ4_K ? 4.0f : WT == T_IQ5_K ? 2.0f : 1.0f;
#if MOE_F16_KSCALE_F32
        // the sub-block scale d x ls kept in FP32 and each value rounded once (FP16 d x ls, then x c: twice)
        const float sc0 = d*(float) ls0, sc1 = d*(float) ls1;
        const float osc0 = (-128.0f + step*(float) (g & 1))*sc0, osc1 = (-128.0f + step*(float) ((g >> 1) & 1))*sc1;
        if constexpr (WT == T_IQ4_K) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                conv4f(table16_one(raw[k],      0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u), sc0, osc0, hw[2*k],     hw[2*k + 1]);
                conv4f(table16_one(raw[k] >> 4, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u), sc1, osc1, hw[2*k + 8], hw[2*k + 9]);
            }
        } else {
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const uint32_t q = WT == T_IQ5_K
                    ? table32_one(raw[m], 0xA4998E82u, 0xC7BFB6ADu, 0xE2DCD5CEu, 0xFAF4EEE8u, 0x110B05FFu, 0x2B241D17u, 0x4D443B33u, 0x796D6157u)
                    : table64_iq6(raw[m]);
                conv4f(q, m < 4 ? sc0 : sc1, m < 4 ? osc0 : osc1, hw[2*m], hw[2*m + 1]);
            }
        }
#else
        const _Float16 o0 = (_Float16) (-1152.0f + step*(float) (g & 1)), o1 = (_Float16) (-1152.0f + step*(float) ((g >> 1) & 1));
        const h2 s0 = {(_Float16) (d*ls0), (_Float16) (d*ls0)}, s1 = {(_Float16) (d*ls1), (_Float16) (d*ls1)};
        const h2 f0 = {o0, o0}, f1 = {o1, o1};
        if constexpr (WT == T_IQ4_K) {   // iq4k_values' base grid is IQ4_NL's
#pragma unroll
            for (int k = 0; k < 4; k++) {
                conv4o(table16_one(raw[k],      0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u), s0, f0, hw[2*k],     hw[2*k + 1]);
                conv4o(table16_one(raw[k] >> 4, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u), s1, f1, hw[2*k + 8], hw[2*k + 9]);
            }
        } else {
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const uint32_t q = WT == T_IQ5_K
                    ? table32_one(raw[m], 0xA4998E82u, 0xC7BFB6ADu, 0xE2DCD5CEu, 0xFAF4EEE8u, 0x110B05FFu, 0x2B241D17u, 0x4D443B33u, 0x796D6157u)
                    : table64_iq6(raw[m]);
                conv4o(q, m < 4 ? s0 : s1, m < 4 ? f0 : f1, hw[2*m], hw[2*m + 1]);
            }
        }
#endif // MOE_F16_KSCALE_F32
    } else {
        const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) raw[8]);
        float d0, d1;
        if constexpr (WT == T_IQ3_KS) {
            d0 = d1 = d*(float) ((int) raw[9] - 16);
        } else {
            const uint32_t sl = raw[9] & 255, sh = raw[9] >> 8;
            d0 = d*(float) ((int) (2*(sl & 15) + 1)*((sh & 1) ? -1 : 1));
            d1 = d*(float) ((int) (2*(sl >> 4) + 1)*((sh & 2) ? -1 : 1));
        }
        const h2 s0 = {(_Float16) d0, (_Float16) d0}, s1 = {(_Float16) d1, (_Float16) d1};
#pragma unroll
        for (int m = 0; m < 8; m++) {
            conv4(table16_one(raw[m], 0xF6E9D8C1u, 0x2F1C0D01u, 0xFAEDDCC5u, 0x33201105u), m < 4 ? s0 : s1, hw[2*m], hw[2*m + 1]);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; k++) wdst[k] = u4{hw[4*k], hw[4*k + 1], hw[4*k + 2], hw[4*k + 3]};
}

struct exp_args {
    const uint64_t * xw0, * xw1;   // each expert's rows (GU: gate, up; down: xw0), of row_bytes each
    int row_bytes;
    const _Float16 * X;       // GU: the activation [n_tok][E]; down: H [rows][F]
    const int32_t * ids;      // each routed row's token*n_used + slot
    int n_used;
    _Float16 * out16;         // GU: H [rows][F]
    float * out;              // down summed: [n_tok] rows
    float * outp[5];          // down, not summed: its rows at ids; piece i holds the rows from out_row0[i] on
    int out_row0[5];
    bool rows16;              // down, not summed: its rows as FP16
    int64_t out_stride;       // floats between two rows
    const float * sum_w;      // summed: the routing weight of each (token, slot)
    const moe_f16_tile * tiles; int n_tiles;
    // IQ2_S: the codebook as FP16 values [1024][8] in global memory (ggml_cuda_moe_f16_iq2s_grid). In shared memory its
    // 16 KB left room for two blocks a WGP only, and the compiler took 254 registers: 152 and three blocks without it.
    // 81 920 rows of 128 experts, random weights (standalone bench): gate/up 10.87 -> 9.00 ms
    const uint8_t * grid16;
};
// DEVN's arguments: the tile count written on the device (n_tiles: its bound, the grid's). A type of its own so that the
// other instances keep exp_args' size (their hidden arguments' offset, their code)
struct exp_args_dev : exp_args {
    const int * n_tiles_dev;
};
template <bool DEVN> using exp_args_t = std::conditional_t<DEVN, exp_args_dev, exp_args>;

// the IQ2_S codebook (bytes) as FP16 values
static __global__ void k_iq2s_grid16(uint8_t * out) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < 2048; i += gridDim.x*blockDim.x) {
        const uint32_t g = ((const uint32_t *) iq2s_grid)[i];
        const h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
        const h2 hh = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
        ((u2 *) out)[i] = u2{__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hh)};
    }
}

// a barrier after LDS stores that other waves read: their wait made explicit. ROCm 10.2's clang drops the
// s_waitcnt lgkmcnt(0) of __syncthreads' release fence on the loop's back edge when the weights come by flat loads
// (IQ3_K / IQ3_KS / IQ5_K / IQ6_K: only vmcnt(0) before s_barrier); in WGP mode another wave then reads the stage's
// tiles before the stores land: wrong, varying results (bit-for-bit runs differ). MOE_F16_LDS_WAIT=0 to compare
#ifndef MOE_F16_LDS_WAIT
#define MOE_F16_LDS_WAIT 1
#endif
static __device__ __forceinline__ void lds_barrier() {
#if MOE_F16_LDS_WAIT
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
    __syncthreads();
}

// GU: gate and up of 64 features (128 weight rows, interleaved) with their SwiGLU, written as FP16 rows; else down, 128
// output rows, SUM: weighted into its token's row
// at least 6 waves a SIMD (240 registers at most), which leaves room for a third block a WGP: the compiler took 246
// (down Q2_0), 247 (down IQ4_NL) and 256 (gate/up IQ4_NL), a choice and not a need: 238, 147 and 152 with the bound
// (Strata-rdna3's STRATA_NH_WPE does the same for its Q2_0 down). Standalone bench, 81 920 rows of 128 experts: gate/up
// IQ4_NL 8.75 -> 7.93 ms, down IQ4_NL 4.98 -> 4.30. IQ2_S gate/up keeps its 254 (two blocks a WGP by its shared memory)
// E, F: the layer's sizes (n_embd, an expert's n_ff): Qwen3.8-Flash-Next 2560 / 640, Qwen4-35B-A3B 2048 / 512
// TOK, DEVN (SINGLE, ggml_cuda_moe_f16_single: one gate or up product, down's shape with E its rows, F its K): the
// activation row of a routed row is its token's (as GU), the tile count is read on the device
template <int WT, bool GU, bool SUM, int E, int F, bool TOK = false, bool DEVN = false>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6))) k_exp_f16(const exp_args_t<DEVN> a) {
    static_assert(E % 128 == 0 && F % 64 == 0, "the tiles: 64 features of gate/up, 128 output rows of down, stages of 64");
    static_assert(!TOK || (!GU && !SUM), "SINGLE: one product written at its rows, not gate/up's H or a sum");
    constexpr int K = GU ? E : F, NS = K/64, NFB = (GU ? F : E) / (GU ? 64 : 128);
    constexpr bool HG = WT == T_IQ2_S;
    __shared__ __attribute__((aligned(32))) _Float16 smem[(128 + 128)*HLD];
    const uint8_t * sgrid = a.grid16;
    __shared__ u2 ssign[16];
    __shared__ int srow[128];
    _Float16 (* wt)[HLD] = (_Float16 (*)[HLD]) smem;
    _Float16 (* bt)[HLD] = (_Float16 (*)[HLD]) (smem + 128*HLD);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    const int ur = tid >> 1, uj = tid & 1;
    if constexpr (HG) {   // a sign nibble as the FP16 sign bits of its 4 values
        if (tid < 16) {
            ssign[tid] = u2{(tid & 1)*0x8000u | ((tid >> 1) & 1)*0x80000000u, ((tid >> 2) & 1)*0x8000u | ((tid >> 3) & 1)*0x80000000u};
        }
    }
    int n_tiles = a.n_tiles;
    if constexpr (DEVN) {
        n_tiles = *a.n_tiles_dev;   // the grid is sized for the bound: the blocks past the count exit at once
    }
    const int nwork = n_tiles*NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const moe_f16_tile t = a.tiles[w / NFB];
        const int fb = w % NFB, nrows = t.n;
        const uint8_t * wrow = GU ? (const uint8_t *) (uintptr_t) ((ur & 1) ? a.xw1 : a.xw0)[t.e] + (int64_t) (fb*64 + (ur >> 1))*a.row_bytes
                                  : (const uint8_t *) (uintptr_t) a.xw0[t.e] + (int64_t) (fb*128 + ur)*a.row_bytes;
        u4 * bdst = (u4 *) &bt[ur][32*uj];
        u4 * wdst = (u4 *) &wt[ur][32*uj];
        uint32_t raw[raw_words(WT)];
        uint32_t pl[16];
        lds_barrier();   // the previous item is done with the buffers (and the tables are written)
        if (tid < 128) {
            const int r = t.row0 + min(tid, nrows - 1);   // rows past the item's end repeat its last one
            if constexpr (TOK) {
                srow[tid] = a.ids[r] / a.n_used;
            } else {
                srow[tid] = GU ? a.ids[r] / a.n_used : r;
            }
        }
        load_unit<WT>(wrow, 0, uj, raw, pl);
        lds_barrier();
        const u4 * bsrc = (const u4 *) (a.X + (int64_t) srow[ur]*K + 32*uj);
        u4 b0 = bsrc[0], b1 = bsrc[1], b2 = bsrc[2], b3 = bsrc[3];
        put_unit<WT>(raw, wdst, sgrid, ssign);
        bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
        load_unit<WT>(wrow, 1, uj, raw, pl);
        b0 = bsrc[8]; b1 = bsrc[9]; b2 = bsrc[10]; b3 = bsrc[11];
        const bool on = 64*wn < nrows;
        const int ncol = min(4, (nrows - 64*wn + 15) >> 4);
        v8f acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++) acc[mt][nt] = (v8f) 0.0f;
#pragma unroll 1
        for (int s = 0; s < NS; s++) {
            lds_barrier();   // stage s is in LDS
            if (on) {
                if (ncol == 4) {
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const v16h B0 = ldf(&bt[64*wn + l16][16*q]), B1 = ldf(&bt[64*wn + 16 + l16][16*q]);
                        const v16h B2 = ldf(&bt[64*wn + 32 + l16][16*q]), B3 = ldf(&bt[64*wn + 48 + l16][16*q]);
                        const v16h A0 = ldf(&wt[32*wm + l16][16*q]), A1 = ldf(&wt[32*wm + 16 + l16][16*q]);
                        acc[0][0] = wmma(A0, B0, acc[0][0]);
                        acc[0][1] = wmma(A0, B1, acc[0][1]);
                        acc[0][2] = wmma(A0, B2, acc[0][2]);
                        acc[0][3] = wmma(A0, B3, acc[0][3]);
                        acc[1][0] = wmma(A1, B0, acc[1][0]);
                        acc[1][1] = wmma(A1, B1, acc[1][1]);
                        acc[1][2] = wmma(A1, B2, acc[1][2]);
                        acc[1][3] = wmma(A1, B3, acc[1][3]);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const v16h A0 = ldf(&wt[32*wm + l16][16*q]), A1 = ldf(&wt[32*wm + 16 + l16][16*q]);
#pragma unroll
                        for (int nt = 0; nt < 3; nt++) {
                            if (nt < ncol) {
                                const v16h Bn = ldf(&bt[64*wn + 16*nt + l16][16*q]);
                                acc[0][nt] = wmma(A0, Bn, acc[0][nt]);
                                acc[1][nt] = wmma(A1, Bn, acc[1][nt]);
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                lds_barrier();   // every wave is done with stage s
                put_unit<WT>(raw, wdst, sgrid, ssign);
                bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
                if (s + 2 < NS) {
                    load_unit<WT>(wrow, s + 2, uj, raw, pl);
                    b0 = bsrc[8*(s + 2)]; b1 = bsrc[8*(s + 2) + 1]; b2 = bsrc[8*(s + 2) + 2]; b3 = bsrc[8*(s + 2) + 3];
                }
            }
        }
        if (!on) {
            continue;
        }
        if constexpr (GU) {
            // lane l < 16: for token column l, the gate of features 16 wm + 8 mt + i; their up rows in lane l + 16
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    float hv[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const float up = __shfl_xor(acc[mt][nt][i], 16);
                        const float gt = acc[mt][nt][i];
                        hv[i] = gt / (1.0f + __expf(-gt)) * up;
                    }
                    const int r = 64*wn + 16*nt + l16;
                    if (hi == 0 && r < nrows) {
                        uint32_t hw[4];
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const h2 v = {(_Float16) fminf(fmaxf(hv[2*j], -65504.0f), 65504.0f), (_Float16) fminf(fmaxf(hv[2*j + 1], -65504.0f), 65504.0f)};
                            hw[j] = __builtin_bit_cast(uint32_t, v);
                        }
                        *(u4 *) (a.out16 + (int64_t) (t.row0 + r)*F + fb*64 + 16*wm + 8*mt) = u4{hw[0], hw[1], hw[2], hw[3]};
                    }
                }
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    const int r = 64*wn + 16*nt + l16;
                    if (r < nrows) {
                        const int idx = a.ids[t.row0 + r];
                        if constexpr (SUM) {   // weighted into its token's row; the adds' order varies
                            float * d = a.out + (int64_t) (idx / a.n_used)*a.out_stride + fb*128 + 32*wm + 16*mt + hi;
                            const float wgt = a.sum_w[idx];
#pragma unroll
                            for (int i = 0; i < 8; i++) unsafeAtomicAdd(d + 2*i, wgt*acc[mt][nt][i]);
                        } else {
                            const int pc = (idx >= a.out_row0[1]) + (idx >= a.out_row0[2]) + (idx >= a.out_row0[3]) + (idx >= a.out_row0[4]);
                            const int64_t at = (int64_t) (idx - a.out_row0[pc])*a.out_stride + fb*128 + 32*wm + 16*mt + hi;
                            if (a.rows16) {
                                _Float16 * d = (_Float16 *) a.outp[pc] + at;
#pragma unroll
                                for (int i = 0; i < 8; i++) d[2*i] = (_Float16) fminf(fmaxf(acc[mt][nt][i], -65504.0f), 65504.0f);
                            } else {
                                float * d = a.outp[pc] + at;
#pragma unroll
                                for (int i = 0; i < 8; i++) d[2*i] = acc[mt][nt][i];
                            }
                        }
                    }
                }
        }
    }
}

// the activation of a prompt batch as FP16 rows
__global__ void k_moe_f16_act(const float * __restrict__ x, const int64_t x_stride, _Float16 * __restrict__ y, const int64_t n_embd) {
    const float * xs = x + (int64_t) blockIdx.x*x_stride;
    _Float16 * ys = y + (int64_t) blockIdx.x*n_embd;
    for (int64_t i = threadIdx.x; i < n_embd/2; i += blockDim.x) {
        const float2 v = ((const float2 *) xs)[i];
        const h2 h = {(_Float16) fminf(fmaxf(v.x, -65504.0f), 65504.0f), (_Float16) fminf(fmaxf(v.y, -65504.0f), 65504.0f)};
        ((uint32_t *) ys)[i] = __builtin_bit_cast(uint32_t, h);
    }
}

// n_tiles: the work items are each tile's feature blocks (gate/up: F/64 of them, down: E/128); DEVN: the tiles' bound
template <int WT, bool GU, bool SUM, int E, int F, bool TOK = false, bool DEVN = false> void launch(const exp_args_t<DEVN> & a, const int n_tiles, cudaStream_t stream) {
    const int n_items = n_tiles * (GU ? F/64 : E/128);
    // a block an item: the items are of unequal work (an expert's last tile has fewer rows), which blocks walking a fixed
    // share of them (504, GGML_CUDA_MOE_F16_BLOCKS=504) do not balance. 81 920 rows of 128 experts (standalone bench on
    // Strata-rdna3's pf_f16_bench data): gate/up IQ3_KS 9.41 -> 8.70 ms, IQ3_K 9.14 -> 8.56, IQ4_NL 9.09 -> 8.79, IQ2_S
    // 10.11 -> 9.99; down IQ4_NL 4.63 -> 4.34, Q2_0 4.60 -> 4.35
    static const int blocks = getenv("GGML_CUDA_MOE_F16_BLOCKS") ? atoi(getenv("GGML_CUDA_MOE_F16_BLOCKS")) : 0;
    const unsigned grid = (unsigned) (blocks > 0 ? std::min(n_items, blocks) : n_items);
    {   // GGML_CUDA_MOE_F16_REGS=1: each instance's registers and shared memory, once (WARN: the server drops INFO lines)
        static bool said = false;
        if (!said && getenv("GGML_CUDA_MOE_F16_REGS")) {
            said = true;
            hipFuncAttributes fa{};
            (void) hipFuncGetAttributes(&fa, (const void *) k_exp_f16<WT, GU, SUM, E, F, TOK, DEVN>);
            GGML_LOG_WARN("k_exp_f16 type %d %s%s%s E %d F %d: %d registers, %d B of shared memory, %d B of private memory (spills), grid %d for %d items\n",
                WT, GU ? "gate/up" : "down", SUM ? " summed" : "", TOK ? " single" : "", E, F, fa.numRegs, (int) fa.sharedSizeBytes, (int) fa.localSizeBytes, (int) grid, n_items);
        }
    }
    k_exp_f16<WT, GU, SUM, E, F, TOK, DEVN><<<grid, 256, 0, stream>>>(a);
}

// DIAGNOSTIC (ggml_cuda_moe_f16_decode_rows): the rows as the kernels see them, through load_unit and put_unit, a thread
// a (row, half of a stage), its stages in order (the bit planes kept in pl), into out [n_rows][K] as FP16
template <int WT>
__global__ void k_moe_f16_decode(const uint8_t * w, const int64_t row_bytes, const int n_rows, const int K, _Float16 * out) {
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= 2*n_rows) {
        return;
    }
    const int row = t >> 1, uj = t & 1;
    const uint8_t * wrow = w + (int64_t) row*row_bytes;
    uint32_t raw[raw_words(WT)];
    uint32_t pl[16] = {};
    for (int s = 0; s < K/64; s++) {
        load_unit<WT>(wrow, s, uj, raw, pl);
        u4 v[4];
        put_unit<WT>(raw, v, nullptr, nullptr);
        u4 * o = (u4 *) (out + (int64_t) row*K + 64*s + 32*uj);
        for (int k = 0; k < 4; k++) o[k] = v[k];
    }
}

} // namespace
#endif // defined(GGML_USE_HIP)

// DIAGNOSTIC: n_rows rows of K values of a type the FP16 kernels decode (not IQ2_S), from device memory, into out (device,
// FP16) as the kernels decode them; synchronous. Returns false for a type it does not decode
bool ggml_cuda_moe_f16_decode_rows(const int type, const void * w, const int64_t row_bytes, const int64_t n_rows, const int64_t K, void * out) {
#if defined(MOE_F16_HIP)
    const unsigned grid = (unsigned) ((2*n_rows + 255)/256);
    const uint8_t * wp = (const uint8_t *) w;
    _Float16 * op = (_Float16 *) out;
    switch (type) {
        case GGML_TYPE_IQ4_NL: k_moe_f16_decode<T_IQ4_NL><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ4_XS: k_moe_f16_decode<T_IQ4_XS><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ4_K:  k_moe_f16_decode<T_IQ4_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ5_K:  k_moe_f16_decode<T_IQ5_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ6_K:  k_moe_f16_decode<T_IQ6_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ3_K:  k_moe_f16_decode<T_IQ3_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ3_KS: k_moe_f16_decode<T_IQ3_KS><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_Q2_0:   k_moe_f16_decode<T_Q2_0><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_Q8_0:   k_moe_f16_decode<T_Q8_0><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_Q2_K:   k_moe_f16_decode<T_Q2_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_Q3_K:   k_moe_f16_decode<T_Q3_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_Q4_K:   k_moe_f16_decode<T_Q4_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_Q5_K:   k_moe_f16_decode<T_Q5_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_Q6_K:   k_moe_f16_decode<T_Q6_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return true;
#else
    GGML_UNUSED_VARS(type, w, row_bytes, n_rows, K, out);
    return false;
#endif // defined(MOE_F16_HIP)
}

#if defined(MOE_F16_HIP)
// down's separate rows (row t n_used + k: the k-th expert of token t; piece i holds the rows from row0[i] on) weighted
// and summed into the tokens' rows, 4 values a thread
struct moe_f16_pieces {
    const float * p[5];
    int row0[5];
};

static __global__ void k_moe_f16_combine(const moe_f16_pieces D, const float * __restrict__ w, float * __restrict__ out,
        const int64_t out_stride, const int n_used, const int n) {
    const int t = blockIdx.x;
    float wk[16];
    const float4 * rk[16];
#pragma unroll
    for (int k = 0; k < 16; k++) {
        const int r  = t*n_used + min(k, n_used - 1);
        const int pc = (r >= D.row0[1]) + (r >= D.row0[2]) + (r >= D.row0[3]) + (r >= D.row0[4]);
        wk[k] = k < n_used ? w[t*n_used + k] : 0.0f;
        rk[k] = (const float4 *) (D.p[pc] + (int64_t) (r - D.row0[pc])*n);
    }
    for (int c = threadIdx.x; c < n/4; c += blockDim.x) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < n_used; k++) {
            const float4 v = rk[k][c];
            s.x += wk[k]*v.x; s.y += wk[k]*v.y; s.z += wk[k]*v.z; s.w += wk[k]*v.w;
        }
        float * o = out + t*out_stride + 4*c;
        o[0] = s.x; o[1] = s.y; o[2] = s.z; o[3] = s.w;
    }
}

// the same from FP16 rows
static __global__ void k_moe_f16_combine16(const moe_f16_pieces D, const float * __restrict__ w, float * __restrict__ out,
        const int64_t out_stride, const int n_used, const int n) {
    const int t = blockIdx.x;
    float wk[16];
    const uint64_t * rk[16];
#pragma unroll
    for (int k = 0; k < 16; k++) {
        const int r  = t*n_used + min(k, n_used - 1);
        const int pc = (r >= D.row0[1]) + (r >= D.row0[2]) + (r >= D.row0[3]) + (r >= D.row0[4]);
        wk[k] = k < n_used ? w[t*n_used + k] : 0.0f;
        rk[k] = (const uint64_t *) ((const _Float16 *) D.p[pc] + (int64_t) (r - D.row0[pc])*n);
    }
    for (int c = threadIdx.x; c < n/4; c += blockDim.x) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < n_used; k++) {
            struct h4 { _Float16 x, y, z, w; };
            const h4 v = __builtin_bit_cast(h4, rk[k][c]);
            s.x += wk[k]*(float) v.x; s.y += wk[k]*(float) v.y; s.z += wk[k]*(float) v.z; s.w += wk[k]*(float) v.w;
        }
        float * o = out + t*out_stride + 4*c;
        o[0] = s.x; o[1] = s.y; o[2] = s.z; o[3] = s.w;
    }
}

#endif // defined(MOE_F16_HIP)

#if defined(MOE_F16_HIP)
// down's rows of one pass (the rows lo .. hi - 1 of the order by expert, row r at r - lo in the pieces), weighted and
// summed into the tokens' rows: written by the first pass, added by the next ones. inv: the row of each (token, slot).
// A token's rows are summed in the order of its slots within a pass, the passes in their order
template <bool H16>
static __global__ void k_moe_f16_combine_part(const moe_f16_pieces D, const float * __restrict__ w, const int32_t * __restrict__ inv,
        const int lo, const int hi, const bool first, float * __restrict__ out, const int64_t out_stride, const int n_used, const int n) {
    const int t = blockIdx.x;
    float wk[16];
    const char * rk[16];
    int m = 0;
    for (int k = 0; k < n_used; k++) {
        const int r = inv[t*n_used + k];
        if (r >= lo && r < hi) {
            const int rr = r - lo;
            const int pc = (rr >= D.row0[1]) + (rr >= D.row0[2]) + (rr >= D.row0[3]) + (rr >= D.row0[4]);
            wk[m] = w[t*n_used + k];
            rk[m] = (const char *) D.p[pc] + (int64_t) (rr - D.row0[pc])*n*(H16 ? 2 : 4);
            m++;
        }
    }
    for (int c = threadIdx.x; c < n/4; c += blockDim.x) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < m; k++) {
            if constexpr (H16) {
                struct h4 { _Float16 x, y, z, w; };
                const h4 v = __builtin_bit_cast(h4, ((const uint64_t *) rk[k])[c]);
                s.x += wk[k]*(float) v.x; s.y += wk[k]*(float) v.y; s.z += wk[k]*(float) v.z; s.w += wk[k]*(float) v.w;
            } else {
                const float4 v = ((const float4 *) rk[k])[c];
                s.x += wk[k]*v.x; s.y += wk[k]*v.y; s.z += wk[k]*v.z; s.w += wk[k]*v.w;
            }
        }
        float * o = out + t*out_stride + 4*c;
        if (first) {
            o[0] = s.x; o[1] = s.y; o[2] = s.z; o[3] = s.w;
        } else {
            o[0] += s.x; o[1] += s.y; o[2] += s.z; o[3] += s.w;
        }
    }
}

// each row's index in its pass: r - the last start at or before r
struct moe_f16_pass_starts {
    int n;
    int start[16];
};
static __global__ void k_moe_f16_pass_rows(int32_t * __restrict__ idx, const int rows, const moe_f16_pass_starts P) {
    for (int r = blockIdx.x*blockDim.x + threadIdx.x; r < rows; r += gridDim.x*blockDim.x) {
        int base = 0;
        for (int i = 1; i < P.n; i++) {
            base = r >= P.start[i] ? P.start[i] : base;
        }
        idx[r] = r - base;
    }
}
#endif // defined(MOE_F16_HIP)

// GGML_CUDA_MOE_DOWN_PASSES=N (2): down's separate rows are combined in N passes over the experts, each expert launched
// once: the block holds the rows of a pass (1 / N of them and a group's margin) and not all of them. 1: one pass
int ggml_cuda_moe_f16_down_passes() {
    static const int n = getenv("GGML_CUDA_MOE_DOWN_PASSES") ? std::min(std::max(atoi(getenv("GGML_CUDA_MOE_DOWN_PASSES")), 1), 16) : 2;
    return n;
}

void ggml_cuda_moe_f16_pass_rows(int32_t * idx, const int64_t rows, const int32_t * starts, const int n_starts, cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    GGML_ASSERT(n_starts >= 1 && n_starts <= 16 && rows <= INT32_MAX);
    moe_f16_pass_starts P = {};
    P.n = n_starts;
    for (int i = 0; i < n_starts; i++) {
        P.start[i] = starts[i];
    }
    k_moe_f16_pass_rows<<<(unsigned) std::min<int64_t>((rows + 255)/256, 1024), 256, 0, stream>>>(idx, (int) rows, P);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(idx, rows, starts, n_starts, stream);
#endif // defined(MOE_F16_HIP)
}

// the rows lo .. hi - 1 (by expert) of down, held from row 0 of the pieces, into out: written (first) or added
void ggml_cuda_moe_f16_combine_part(float * const * pieces, const int64_t * piece_rows, const float * w, const int32_t * inv, const int64_t lo,
        const int64_t hi, const bool first, const int64_t n_tok, const int n_used, const int64_t n, float * out, const int64_t out_stride,
        cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    GGML_ASSERT(n_used >= 1 && n_used <= 16 && n % 4 == 0 && n_tok*n_used <= INT32_MAX);
    moe_f16_pieces D;
    int64_t row0 = 0;
    for (int i = 0; i < 5; i++) {
        GGML_ASSERT((uintptr_t) pieces[i] % 16 == 0);
        D.p[i]    = pieces[i];
        D.row0[i] = (int) std::min<int64_t>(row0, INT32_MAX);
        row0 += piece_rows[i];
    }
    GGML_ASSERT(row0 >= hi - lo);
    if (ggml_cuda_moe_f16_rows16()) {
        k_moe_f16_combine_part<true><<<(unsigned) n_tok, 256, 0, stream>>>(D, w, inv, (int) lo, (int) hi, first, out, out_stride, n_used, (int) n);
    } else {
        k_moe_f16_combine_part<false><<<(unsigned) n_tok, 256, 0, stream>>>(D, w, inv, (int) lo, (int) hi, first, out, out_stride, n_used, (int) n);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(pieces, piece_rows, w, inv, lo, hi, first, n_tok, n_used, n, out, out_stride, stream);
#endif // defined(MOE_F16_HIP)
}

bool ggml_cuda_moe_f16_rows16() {
    static const bool on = !getenv("GGML_CUDA_MOE_DOWN_ROWS16") || atoi(getenv("GGML_CUDA_MOE_DOWN_ROWS16")) != 0;
    return on;
}

// down's separate rows [n_tok n_used][n] in 5 pieces of memory (16-byte aligned, piece_rows[i] rows in pieces[i], in
// order) into out[n_tok] rows of out_stride floats, weighted by w
void ggml_cuda_moe_f16_combine(float * const * pieces, const int64_t * piece_rows, const float * w, const int64_t n_tok, const int n_used,
        const int64_t n, float * out, const int64_t out_stride, cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    GGML_ASSERT(n_used >= 1 && n_used <= 16 && n % 4 == 0 && n_tok*n_used <= INT32_MAX);
    moe_f16_pieces D;
    int64_t row0 = 0;
    for (int i = 0; i < 5; i++) {
        GGML_ASSERT((uintptr_t) pieces[i] % 16 == 0);
        D.p[i]    = pieces[i];
        D.row0[i] = (int) std::min<int64_t>(row0, INT32_MAX);
        row0 += piece_rows[i];
    }
    GGML_ASSERT(row0 >= n_tok*n_used);
    if (ggml_cuda_moe_f16_rows16()) {
        k_moe_f16_combine16<<<(unsigned) n_tok, 256, 0, stream>>>(D, w, out, out_stride, n_used, (int) n);
    } else {
        k_moe_f16_combine<<<(unsigned) n_tok, 256, 0, stream>>>(D, w, out, out_stride, n_used, (int) n);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(pieces, piece_rows, w, n_tok, n_used, n, out, out_stride, stream);
#endif // defined(MOE_F16_HIP)
}

// the grouped MoE block of a prompt by these kernels, for the types they decode at the model's sizes, on RDNA3
// (GGML_CUDA_MOE_F16=0: MMQ)
bool ggml_cuda_moe_f16_applies(const int cc, const ggml_tensor * wg, const ggml_tensor * wd) {
#if defined(MOE_F16_HIP)
    static const bool on = !getenv("GGML_CUDA_MOE_F16") || atoi(getenv("GGML_CUDA_MOE_F16")) != 0;
    // the layer's sizes the kernels are built for (k_exp_f16's E, F): Qwen3.8-Flash-Next and Qwen4-35B-A3B
    const int64_t E = wg->ne[0], F = wg->ne[1];
    const bool shape_ok = (E == 2560 && F == 640) || (E == 2048 && F == 512);
    // the K-quants and Q8_0 (Unsloth's UD quants: Q4_K, Q5_K, Q6_K, Q8_0 experts; Q2_K, Q3_K in the smaller ones), decoded
    // as ggml's dequantize_row (23 Dec.); GGML_CUDA_MOE_F16_KQUANTS=0: MMQ for them as before
    static const bool kq_on = !getenv("GGML_CUDA_MOE_F16_KQUANTS") || atoi(getenv("GGML_CUDA_MOE_F16_KQUANTS")) != 0;
    const auto kq_ok = [](ggml_type t) { return kq_on && (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K ||
                                                          t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K); };
    // the types of 256 values a block for down only when its rows (F values) are a whole number of them (Qwen4's 512,
    // not Qwen3.8's 640)
    const auto gu_ok = [&](ggml_type t) { return t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_K || t == GGML_TYPE_IQ3_KS || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_IQ4_XS ||
                                                t == GGML_TYPE_IQ4_K || t == GGML_TYPE_IQ5_K || t == GGML_TYPE_IQ6_K || kq_ok(t); };
    const auto d_ok  = [&](ggml_type t) { return t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q2_0 || (kq_ok(t) && t == GGML_TYPE_Q8_0) ||
                                                 (F % 256 == 0 && (t == GGML_TYPE_IQ4_K || t == GGML_TYPE_IQ5_K || t == GGML_TYPE_IQ6_K || kq_ok(t))); };
    // DIAGNOSTIC GGML_CUDA_MOE_F16_ONLY_GU=T / _ONLY_D=T: only the layers whose gate/up (down) is of ggml type T
    static const int only_gu = getenv("GGML_CUDA_MOE_F16_ONLY_GU") ? atoi(getenv("GGML_CUDA_MOE_F16_ONLY_GU")) : -1;
    static const int only_d  = getenv("GGML_CUDA_MOE_F16_ONLY_D")  ? atoi(getenv("GGML_CUDA_MOE_F16_ONLY_D"))  : -1;
    // DIAGNOSTIC GGML_CUDA_MOE_F16_NO_GU=T: not the layers whose gate/up is of ggml type T
    static const int no_gu = getenv("GGML_CUDA_MOE_F16_NO_GU") ? atoi(getenv("GGML_CUDA_MOE_F16_NO_GU")) : -1;
    if ((only_gu >= 0 && (int) wg->type != only_gu) || (only_d >= 0 && (int) wd->type != only_d) || (int) wg->type == no_gu) {
        return false;
    }
    return on && GGML_CUDA_CC_IS_RDNA3(cc) && shape_ok && gu_ok(wg->type) && d_ok(wd->type) &&
        wd->ne[0] == F && wd->ne[1] == E &&
        wg->nb[1] == (size_t) (E/block_vals(wg->type)*block_bytes(wg->type)) &&
        wd->nb[1] == (size_t) (F/block_vals(wd->type)*block_bytes(wd->type));
#else
    GGML_UNUSED_VARS(cc, wg, wd);
    return false;
#endif // defined(MOE_F16_HIP)
}

// the rows of H the buffers hold: H is written by a group's gate / up launch and read by its down launch, so the rows
// of one launch are enough, an eighth of them all and never less than one expert's (n_tok at most); a larger group is
// launched by parts (ggml_cuda_moe_f16_group's h_row0). GGML_CUDA_MOE_F16_H_GROUP=0: all the rows
int64_t ggml_cuda_moe_f16_h_rows(const int64_t n_tok, const int64_t rows) {
    static const bool on = !getenv("GGML_CUDA_MOE_F16_H_GROUP") || atoi(getenv("GGML_CUDA_MOE_F16_H_GROUP")) != 0;
    return on ? std::min(rows, std::max(rows/8 + 1, n_tok)) : rows;
}

// the bytes its buffers take: the activation [n_tok][n_embd] and H [ggml_cuda_moe_f16_h_rows][n_ff] as FP16, the tiles, a tail
size_t ggml_cuda_moe_f16_bytes(const int64_t n_tok, const int64_t rows, const int64_t n_expert, const int64_t n_embd, const int64_t n_ff) {
    return (size_t) n_tok*n_embd*2 + (size_t) ggml_cuda_moe_f16_h_rows(n_tok, rows)*n_ff*2 +
        (size_t) (rows/128 + n_expert + 1)*sizeof(moe_f16_tile) + 256;
}

// the layer's tiles from the rows' bounds by expert (tile_first: n_expert + 1), and the activation as FP16.
// buf: ggml_cuda_moe_f16_bytes, aligned to 64 bytes
// skip: the experts the CPU computes (the prefill ring's CPU share), without tiles
void ggml_cuda_moe_f16_begin(char * buf, const float * x, const int64_t x_stride, const int64_t n_tok, const int64_t rows,
        const std::vector<int32_t> & bounds, std::vector<int32_t> & tile_first, cudaStream_t stream,
        const std::vector<uint8_t> * skip, const int64_t n_embd, const int64_t n_ff) {
#if defined(MOE_F16_HIP)
    const int64_t n_expert = (int64_t) bounds.size() - 1;
    std::vector<moe_f16_tile> tiles;
    tile_first.assign(n_expert + 1, 0);
    for (int64_t e = 0; e < n_expert; e++) {
        tile_first[e] = (int32_t) tiles.size();
        if (skip && (*skip)[e]) {
            continue;
        }
        for (int r = bounds[e]; r < bounds[e + 1]; r += 128) {
            tiles.push_back({(int) e, r, std::min(128, bounds[e + 1] - r)});
        }
    }
    tile_first[n_expert] = (int32_t) tiles.size();
    char * tl = buf + (size_t) n_tok*n_embd*2 + (size_t) ggml_cuda_moe_f16_h_rows(n_tok, rows)*n_ff*2;
    if (!tiles.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(tl, tiles.data(), tiles.size()*sizeof(moe_f16_tile), cudaMemcpyHostToDevice, stream));
    }
    k_moe_f16_act<<<(unsigned) n_tok, 256, 0, stream>>>(x, x_stride, (_Float16 *) buf, n_embd);
#else
    GGML_UNUSED_VARS(buf, x, x_stride, n_tok, rows, bounds, tile_first, stream, skip, n_embd, n_ff);
#endif // defined(MOE_F16_HIP)
}

#if defined(MOE_F16_HIP)
// the prefill ring's CPU share: row j of src (FP16, n values, host memory the device reads) into down's row idx[j] of the
// pieces (their FP16 rows)
static __global__ void k_moe_f16_rows_in(const moe_f16_pieces D, const uint4 * __restrict__ src, const int32_t * __restrict__ idx,
        const int n) {
    const int r  = idx[blockIdx.x];
    const int pc = (r >= D.row0[1]) + (r >= D.row0[2]) + (r >= D.row0[3]) + (r >= D.row0[4]);
    uint4 * d = (uint4 *) ((_Float16 *) D.p[pc] + (int64_t) (r - D.row0[pc])*n);
    const uint4 * s = src + (int64_t) blockIdx.x*(n/8);
    for (int c = threadIdx.x; c < n/8; c += blockDim.x) {
        d[c] = s[c];
    }
}
#endif // defined(MOE_F16_HIP)

// the prefill ring's CPU share: n_rows rows of n FP16 values (src, idx: device addresses of host memory) into down's
// rows idx[j] of the pieces (ggml_cuda_moe_f16_combine's layout, FP16 rows)
void ggml_cuda_moe_f16_rows_in(float * const * pieces, const int64_t * piece_rows, const void * src, const int32_t * idx,
        const int n_rows, const int64_t n, cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    GGML_ASSERT(n % 8 == 0 && ggml_cuda_moe_f16_rows16());
    if (n_rows <= 0) {
        return;
    }
    moe_f16_pieces D;
    int64_t row0 = 0;
    for (int i = 0; i < 5; i++) {
        D.p[i]    = pieces[i];
        D.row0[i] = (int) std::min<int64_t>(row0, INT32_MAX);
        row0 += piece_rows[i];
    }
    k_moe_f16_rows_in<<<(unsigned) n_rows, 256, 0, stream>>>(D, (const uint4 *) src, idx, (int) n);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(pieces, piece_rows, src, idx, n_rows, n, stream);
#endif // defined(MOE_F16_HIP)
}

// the IQ2_S codebook as FP16 values on the current device (16 KB, made once and kept), ready for the kernels launched on
// `stream` after this call
const uint8_t * ggml_cuda_moe_f16_iq2s_grid(cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    static std::mutex mutex;
    static uint8_t * grids[GGML_CUDA_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lock(mutex);
    const int device = ggml_cuda_get_device();
    if (grids[device] == nullptr) {
        CUDA_CHECK(cudaMalloc(&grids[device], 1024*16));
        k_iq2s_grid16<<<8, 256, 0, stream>>>(grids[device]);
        CUDA_CHECK(cudaGetLastError());
        // the kernels of any stream read it from now on
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return grids[device];
#else
    GGML_UNUSED(stream);
    return nullptr;
#endif // defined(MOE_F16_HIP)
}

#if defined(MOE_F16_HIP)
template <int E, int F>
static void moe_f16_group_impl(char * buf, const int64_t n_tok, const int64_t rows, const int64_t n_expert, const std::vector<int32_t> & tile_first,
        const int64_t e0, const int64_t e1, const ggml_type type_gu, const ggml_type type_d, const uint64_t * xe, const size_t row_gu,
        const size_t row_d, const int32_t * ids, const int n_used, float * down, const int64_t down_stride, const float * sum_w,
        cudaStream_t stream, float * const * down_pieces, const int64_t * down_piece_rows, const int32_t * down_piece_ids, const int64_t h_row0) {
    const int n_tiles = tile_first[e1] - tile_first[e0];
    if (n_tiles <= 0) {
        return;
    }
    // H holds the rows from h_row0 on (the first row of e0 or before): the kernels address it by the row
    _Float16 * x16 = (_Float16 *) buf;
    _Float16 * h16 = (_Float16 *) ((uintptr_t) (x16 + (size_t) n_tok*E) - (uintptr_t) h_row0*F*sizeof(_Float16));
    const moe_f16_tile * tiles = (const moe_f16_tile *) (buf + (size_t) n_tok*E*2 + (size_t) ggml_cuda_moe_f16_h_rows(n_tok, rows)*F*2) + tile_first[e0];
    exp_args a = {};
    a.ids = ids; a.n_used = n_used; a.tiles = tiles; a.n_tiles = n_tiles;
    a.grid16 = type_gu == GGML_TYPE_IQ2_S ? ggml_cuda_moe_f16_iq2s_grid(stream) : nullptr;
    a.xw0 = xe; a.xw1 = xe + n_expert; a.row_bytes = (int) row_gu; a.X = x16; a.out16 = h16;
    switch (type_gu) {
        case GGML_TYPE_IQ2_S:  launch<T_IQ2_S, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ3_K:  launch<T_IQ3_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ3_KS: launch<T_IQ3_KS, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ4_NL: launch<T_IQ4_NL, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ4_XS: launch<T_IQ4_XS, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ4_K:  launch<T_IQ4_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ5_K:  launch<T_IQ5_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ6_K:  launch<T_IQ6_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q8_0:   launch<T_Q8_0, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q2_K:   launch<T_Q2_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q3_K:   launch<T_Q3_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q4_K:   launch<T_Q4_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q5_K:   launch<T_Q5_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q6_K:   launch<T_Q6_K, true, false, E, F>(a, n_tiles, stream); break;
        default: GGML_ABORT("fatal error");
    }
    a.xw0 = xe + 2*n_expert; a.xw1 = nullptr; a.row_bytes = (int) row_d; a.X = h16; a.out16 = nullptr;
    a.out = down; a.out_stride = down_stride; a.sum_w = sum_w;
    a.rows16 = down_pieces && ggml_cuda_moe_f16_rows16();
    if (down_pieces && down_piece_ids) {
        a.ids = down_piece_ids;   // the passes: a row goes to its index in its pass
    }
    int64_t row0 = 0;
    for (int i = 0; i < 5; i++) {
        a.outp[i]     = down_pieces ? down_pieces[i] : down;
        a.out_row0[i] = down_pieces ? (int) std::min<int64_t>(row0, INT32_MAX) : (i == 0 ? 0 : INT32_MAX);
        row0 += down_pieces ? down_piece_rows[i] : 0;
    }
    if (type_d == GGML_TYPE_IQ4_NL) {
        if (sum_w) launch<T_IQ4_NL, false, true, E, F>(a, n_tiles, stream); else launch<T_IQ4_NL, false, false, E, F>(a, n_tiles, stream);
    } else if (type_d == GGML_TYPE_Q2_0) {
        if (sum_w) launch<T_Q2_0, false, true, E, F>(a, n_tiles, stream); else launch<T_Q2_0, false, false, E, F>(a, n_tiles, stream);
    } else if (type_d == GGML_TYPE_Q8_0) {
        if (sum_w) launch<T_Q8_0, false, true, E, F>(a, n_tiles, stream); else launch<T_Q8_0, false, false, E, F>(a, n_tiles, stream);
    } else if constexpr (F % 256 == 0) {   // the types of 256 values a block (Qwen4's rows of 512)
        switch (type_d) {
            case GGML_TYPE_IQ4_K: if (sum_w) launch<T_IQ4_K, false, true, E, F>(a, n_tiles, stream); else launch<T_IQ4_K, false, false, E, F>(a, n_tiles, stream); break;
            case GGML_TYPE_IQ5_K: if (sum_w) launch<T_IQ5_K, false, true, E, F>(a, n_tiles, stream); else launch<T_IQ5_K, false, false, E, F>(a, n_tiles, stream); break;
            case GGML_TYPE_IQ6_K: if (sum_w) launch<T_IQ6_K, false, true, E, F>(a, n_tiles, stream); else launch<T_IQ6_K, false, false, E, F>(a, n_tiles, stream); break;
            case GGML_TYPE_Q2_K:  if (sum_w) launch<T_Q2_K, false, true, E, F>(a, n_tiles, stream); else launch<T_Q2_K, false, false, E, F>(a, n_tiles, stream); break;
            case GGML_TYPE_Q3_K:  if (sum_w) launch<T_Q3_K, false, true, E, F>(a, n_tiles, stream); else launch<T_Q3_K, false, false, E, F>(a, n_tiles, stream); break;
            case GGML_TYPE_Q4_K:  if (sum_w) launch<T_Q4_K, false, true, E, F>(a, n_tiles, stream); else launch<T_Q4_K, false, false, E, F>(a, n_tiles, stream); break;
            case GGML_TYPE_Q5_K:  if (sum_w) launch<T_Q5_K, false, true, E, F>(a, n_tiles, stream); else launch<T_Q5_K, false, false, E, F>(a, n_tiles, stream); break;
            case GGML_TYPE_Q6_K:  if (sum_w) launch<T_Q6_K, false, true, E, F>(a, n_tiles, stream); else launch<T_Q6_K, false, false, E, F>(a, n_tiles, stream); break;
            default: GGML_ABORT("fatal error");
        }
    } else {
        GGML_ABORT("fatal error");
    }
}
#endif // defined(MOE_F16_HIP)

// the experts e0 .. e1 - 1 (their weights on the device): gate, up and SwiGLU into H, then down.
// xe: each expert's gate, up and down rows (3 x n_expert addresses, on the device); ids: each row's token*n_used + slot;
// sum_w: ggml_mul_mat_id_sum's weights (down then holds a row per token, zeroed before the first group), else nullptr;
// down_pieces: down's rows, not summed, in 5 pieces of memory of down_piece_rows[i] rows, else in down
// down_piece_ids: each row's index in the pieces (the passes), else ids
// h_row0: the first row H holds for this launch (its rows up to e1's end: ggml_cuda_moe_f16_h_rows at most)
void ggml_cuda_moe_f16_group(char * buf, const int64_t n_tok, const int64_t rows, const int64_t n_expert, const std::vector<int32_t> & tile_first,
        const int64_t e0, const int64_t e1, const ggml_type type_gu, const ggml_type type_d, const uint64_t * xe, const size_t row_gu,
        const size_t row_d, const int32_t * ids, const int n_used, float * down, const int64_t down_stride, const float * sum_w,
        cudaStream_t stream, float * const * down_pieces, const int64_t * down_piece_rows, const int32_t * down_piece_ids, const int64_t h_row0, const int64_t n_embd, const int64_t n_ff) {
#if defined(MOE_F16_HIP)
    if (n_embd == 2560 && n_ff == 640) {
        moe_f16_group_impl<2560, 640>(buf, n_tok, rows, n_expert, tile_first, e0, e1, type_gu, type_d, xe, row_gu, row_d, ids, n_used, down, down_stride, sum_w, stream, down_pieces, down_piece_rows, down_piece_ids, h_row0);
    } else if (n_embd == 2048 && n_ff == 512) {
        moe_f16_group_impl<2048, 512>(buf, n_tok, rows, n_expert, tile_first, e0, e1, type_gu, type_d, xe, row_gu, row_d, ids, n_used, down, down_stride, sum_w, stream, down_pieces, down_piece_rows, down_piece_ids, h_row0);
    } else {
        GGML_ABORT("%s: no kernels for a layer of %lld / %lld", __func__, (long long) n_embd, (long long) n_ff);
    }
#else
    GGML_UNUSED_VARS(buf, n_tok, rows, n_expert, tile_first, e0, e1, type_gu, type_d, xe, row_gu, row_d, ids, n_used, down, down_stride, sum_w, stream, down_pieces, down_piece_rows, down_piece_ids, h_row0, n_embd, n_ff);
#endif // defined(MOE_F16_HIP)
}

// SINGLE (GGML_CUDA_MOE_F16_SINGLE=1): one Q4_K gate or up product of a prompt on the FP16 matrix cores, where
// the prefill computes it: inside ggml_cuda_mul_mat_q's MUL_MAT_ID branch (the prefetch splits, one weight and its table
// of expert addresses each, keep it out of the grouped block). Each product is decided alone: down (Q5_K, Q6_K) and every
// other type stay on MMQ. k_exp_f16 in down's shape (E: the 512 rows, F: K = 2048) with TOK and DEVN: a routed row reads
// its token's activation and is written at ids_dst as MMQ writes it. The tiles are built on the device from mm_ids_helper's
// bounds (no readback: graph-safe), the activation as FP16 rows, the tiles and the expert addresses in the place of the
// quantized activation (src1_q8_1), which then holds nothing a next product could reuse (the caller drops the scratch).
// _MIN_ROWS=N (128): from N routed rows an expert on average. _VERIFY=1: MMQ's product first, then this one, compared on
// _VERIFY_ROWS (2048) rows; and on a tensor's first product _VERIFY_EXPERTS (2: expert 0, the most routed) experts decoded
// against the reference dequantizer. WARN lines Q4WMMA_VERIFY / Q4WMMA_DECODE, printed once their copies have landed
// (polled at the next MUL_MAT_ID product, no synchronization: the hosted MoE must keep being served)

#if defined(MOE_F16_HIP)
static constexpr int SINGLE_E = 512, SINGLE_K = 2048;   // Qwen4-35B-A3B gate / up: 512 rows of 2048 values an expert

static int moe_f16_single_env(const char * name, const int def) {
    const char * v = getenv(name);
    return v ? atoi(v) : def;
}

// the buffer's parts, from its start aligned to 64 bytes: the FP16 activation [n_tok][K], the tiles, their count, each
// expert's address; size: with the alignment's margin
struct moe_f16_single_layout {
    size_t  tiles, count, xe, size;
    int64_t cap;   // the tiles' bound (ggml_cuda_moe_f16_bytes's)
};

static moe_f16_single_layout moe_f16_single_get_layout(const int64_t n_tok, const int64_t rows, const int64_t n_expert) {
    moe_f16_single_layout l;
    l.cap   = rows/128 + n_expert + 1;
    l.tiles = GGML_PAD((size_t) n_tok*SINGLE_K*2, 64);
    l.count = l.tiles + GGML_PAD((size_t) l.cap*sizeof(moe_f16_tile), 64);
    l.xe    = l.count + 64;
    l.size  = l.xe + (size_t) n_expert*sizeof(uint64_t) + 64;
    return l;
}

// VERIFY's sums, accumulated on the device, copied to pinned host memory; done last, by a copy of its own
struct moe_f16_single_stats {
    double   se, sr;                  // the squared differences to MMQ, MMQ's squares
    uint32_t max_abs, max_ref;        // as float bits (>= 0: ordered as unsigned)
    uint32_t nonfinite, clamp, odd;   // non-finite outputs, activation values past FP16's range, odd expert addresses
    uint32_t dec_mism, dec_max_ulp, dec_max_abs;   // decoder: values not the reference's FP16, the largest distance
    double   se_s, se_m, st;          // against the F32 truth (reference dequantization x F32 activation): this product's,
                                      // MMQ's squared differences, the truth's squares
    uint32_t done;
};

static __device__ __forceinline__ uint32_t moe_f16_umax(const uint32_t a, const uint32_t b) { return a > b ? a : b; }

static __device__ float moe_f16_sum256(float v, float * sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            sh[threadIdx.x] += sh[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

static __device__ uint32_t moe_f16_max256(uint32_t v, uint32_t * sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            sh[threadIdx.x] = moe_f16_umax(sh[threadIdx.x], sh[threadIdx.x + s]);
        }
        __syncthreads();
    }
    const uint32_t r = sh[0];
    __syncthreads();
    return r;
}

static __device__ uint32_t moe_f16_sumu256(uint32_t v, uint32_t * sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            sh[threadIdx.x] += sh[threadIdx.x + s];
        }
        __syncthreads();
    }
    const uint32_t r = sh[0];
    __syncthreads();
    return r;
}

// the tiles of up to 128 rows of each expert from the bounds (n_expert + 1), their count, each expert's address (the
// prefill table's, else in place); one block of 256 threads, n_expert + 1 ints of shared memory
static __global__ void k_moe_f16_single_tiles(const int32_t * __restrict__ bounds, const int n_expert, const uint64_t * __restrict__ xtab,
        const char * xbase, const int64_t xstride, moe_f16_tile * __restrict__ tiles, int * __restrict__ n_tiles, uint64_t * __restrict__ xe,
        moe_f16_single_stats * st) {
    extern __shared__ int sfirst[];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        sfirst[e] = (bounds[e + 1] - bounds[e] + 127) / 128;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = 0;
        for (int e = 0; e < n_expert; e++) {
            const int c = sfirst[e];
            sfirst[e] = t;
            t += c;
        }
        sfirst[n_expert] = t;
        *n_tiles = t;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        const int b0 = bounds[e], b1 = bounds[e + 1];
        const uint64_t addr = xtab ? xtab[e] : (uint64_t) (uintptr_t) (xbase + (int64_t) e*xstride);
        xe[e] = addr;
        if (st && b1 > b0 && (addr & 1)) {   // VERIFY: a table's address the host cannot see (the kernels read 16 bits)
            atomicAdd(&st->odd, 1u);
        }
        for (int r = b0, k = sfirst[e]; r < b1; r += 128, k++) {
            tiles[k] = moe_f16_tile{e, r, min(128, b1 - r)};
        }
    }
}

// VERIFY: the rows of n_s compact rows evenly spaced (their places at ids_dst) into out [n_s][E]
static __global__ void k_moe_f16_single_gather(const float * __restrict__ dst, const int32_t * __restrict__ ids_dst, const int64_t rows,
        const int n_s, const int64_t stride, float * __restrict__ out) {
    const int64_t j = (int64_t) blockIdx.x*rows/n_s;
    const float * src = dst + (int64_t) ids_dst[j]*stride;
    for (int c = threadIdx.x; c < SINGLE_E; c += blockDim.x) {
        out[(int64_t) blockIdx.x*SINGLE_E + c] = src[c];
    }
}

// VERIFY: the same rows of this product against MMQ's (ref)
static __global__ void k_moe_f16_single_cmp(const float * __restrict__ dst, const int32_t * __restrict__ ids_dst, const int64_t rows,
        const int n_s, const int64_t stride, const float * __restrict__ ref, moe_f16_single_stats * st) {
    __shared__ float    shf[256];
    __shared__ uint32_t shu[256];
    const int64_t j = (int64_t) blockIdx.x*rows/n_s;
    const float * a = dst + (int64_t) ids_dst[j]*stride;
    const float * b = ref + (int64_t) blockIdx.x*SINGLE_E;
    float se = 0.0f, sr = 0.0f;
    uint32_t ma = 0, mr = 0, nf = 0;
    for (int c = threadIdx.x; c < SINGLE_E; c += blockDim.x) {
        const float v = a[c], r = b[c];
        if (!isfinite(v)) {
            nf++;
        } else {
            const float d = v - r;
            se += d*d;
            ma  = moe_f16_umax(ma, __float_as_uint(fabsf(d)));
        }
        sr += r*r;
        mr  = moe_f16_umax(mr, __float_as_uint(fabsf(r)));
    }
    se = moe_f16_sum256(se, shf);
    sr = moe_f16_sum256(sr, shf);
    ma = moe_f16_max256(ma, shu);
    mr = moe_f16_max256(mr, shu);
    nf = moe_f16_sumu256(nf, shu);
    if (threadIdx.x == 0) {
        atomicAdd(&st->se, (double) se);
        atomicAdd(&st->sr, (double) sr);
        atomicMax(&st->max_abs, ma);
        atomicMax(&st->max_ref, mr);
        atomicAdd(&st->nonfinite, nf);
    }
}

// VERIFY: the F32 truth of the sampled rows (the reference Q4_K dequantization, get_scale_min_k4, times the F32
// activation, summed in F32), against which this product (dst) and MMQ's (ref) are measured; a row a block
static __global__ void k_moe_f16_single_truth(const float * __restrict__ dst, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ bounds, const int n_expert, const uint64_t * __restrict__ xe, const int64_t row_bytes,
        const float * __restrict__ x, const int64_t x_stride, const int n_used, const int64_t rows, const int n_s, const int64_t stride,
        const float * __restrict__ ref, moe_f16_single_stats * st) {
    __shared__ float xs[SINGLE_K];
    __shared__ float shf[256];
    __shared__ int   se;
    const int64_t j = (int64_t) blockIdx.x*rows/n_s;
    const int idx = ids_dst[j];
    if (threadIdx.x == 0) {   // the expert of compact row j: the last e with bounds[e] <= j
        int lo = 0, hi = n_expert - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (bounds[mid] <= j) lo = mid; else hi = mid - 1;
        }
        se = lo;
    }
    const float * xt = x + (int64_t) (idx / n_used)*x_stride;
    for (int k = threadIdx.x; k < SINGLE_K; k += blockDim.x) xs[k] = xt[k];
    __syncthreads();
    const uint8_t * w = (const uint8_t *) (uintptr_t) xe[se];
    const float * a = dst + (int64_t) idx*stride;
    const float * b = ref + (int64_t) blockIdx.x*SINGLE_E;
    float es = 0.0f, em = 0.0f, tt = 0.0f;
    for (int c = threadIdx.x; c < SINGLE_E; c += blockDim.x) {
        const uint8_t * wr = w + (int64_t) c*row_bytes;
        float sum = 0.0f;
        for (int ib = 0; ib < SINGLE_K/256; ib++) {
            const uint8_t * bp = wr + ib*144, * q = bp + 4, * qs = bp + 16;
            const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) (bp[0] | (bp[1] << 8)));
            const float dmin = (float) __builtin_bit_cast(_Float16, (uint16_t) (bp[2] | (bp[3] << 8)));
            for (int g = 0; g < 4; g++) {
                for (int h = 0; h < 2; h++) {
                    const int is = 2*g + h;
                    int sc, mn;
                    if (is < 4) { sc = q[is] & 63; mn = q[is + 4] & 63; }
                    else { sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4); mn = (q[is + 4] >> 4) | ((q[is] >> 6) << 4); }
                    const float d1 = d*(float) sc, m1 = dmin*(float) mn;
                    const float * xv = xs + ib*256 + 64*g + 32*h;
                    for (int l = 0; l < 32; l++) {
                        sum += (d1*(float) ((qs[32*g + l] >> (4*h)) & 15) - m1)*xv[l];
                    }
                }
            }
        }
        es += (a[c] - sum)*(a[c] - sum);
        em += (b[c] - sum)*(b[c] - sum);
        tt += sum*sum;
    }
    es = moe_f16_sum256(es, shf);
    em = moe_f16_sum256(em, shf);
    tt = moe_f16_sum256(tt, shf);
    if (threadIdx.x == 0) {
        atomicAdd(&st->se_s, (double) es);
        atomicAdd(&st->se_m, (double) em);
        atomicAdd(&st->st, (double) tt);
    }
}

// VERIFY: the activation's values FP16 clamps (k_moe_f16_act), a token a block
static __global__ void k_moe_f16_single_clamp(const float * __restrict__ x, const int64_t x_stride, const int n, moe_f16_single_stats * st) {
    __shared__ uint32_t shu[256];
    const float * xs = x + (int64_t) blockIdx.x*x_stride;
    uint32_t c = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        c += fabsf(xs[i]) > 65504.0f;
    }
    c = moe_f16_sumu256(c, shu);
    if (threadIdx.x == 0 && c) {
        atomicAdd(&st->clamp, c);
    }
}

// VERIFY: the bytes of one expert (pick; < 0: the most routed one) copied from its address, for the reference
// dequantizer, which takes a contiguous tensor (the bytes as they are: the decode of the copy is the decode in place)
static __global__ void k_moe_f16_single_expert(const uint64_t * __restrict__ xe, const int32_t * __restrict__ bounds, const int n_expert,
        const int pick, const int64_t bytes, uint8_t * __restrict__ out) {
    __shared__ int se;
    if (threadIdx.x == 0) {
        int e = pick, best = -1;
        for (int i = 0; pick < 0 && i < n_expert; i++) {
            const int n = bounds[i + 1] - bounds[i];
            if (n > best) {
                best = n;
                e = i;
            }
        }
        se = e;
    }
    __syncthreads();
    const uint8_t * src = (const uint8_t *) (uintptr_t) xe[se];
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < bytes; i += (int64_t) gridDim.x*blockDim.x) {
        out[i] = src[i];
    }
}

// VERIFY: the decoder's FP16 values against the reference's F32 rounded to FP16: the values that differ, the largest
// distance in FP16 steps (ulps) and the largest absolute difference to the F32 value
static __global__ void k_moe_f16_single_dec_cmp(const _Float16 * __restrict__ dec, const float * __restrict__ ref, const int64_t n,
        moe_f16_single_stats * st) {
    __shared__ uint32_t shu[256];
    uint32_t mism = 0, mu = 0, ma = 0;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        const _Float16 r16 = (_Float16) ref[i];
        const uint32_t ba = __builtin_bit_cast(uint16_t, dec[i]), bb = __builtin_bit_cast(uint16_t, r16);
        const int oa = (ba & 0x8000u) ? -(int) (ba & 0x7fffu) : (int) (ba & 0x7fffu);
        const int ob = (bb & 0x8000u) ? -(int) (bb & 0x7fffu) : (int) (bb & 0x7fffu);
        const uint32_t u = (uint32_t) abs(oa - ob);
        mism += u != 0;
        mu    = moe_f16_umax(mu, u);
        ma    = moe_f16_umax(ma, __float_as_uint(fabsf((float) dec[i] - ref[i])));
    }
    mism = moe_f16_sumu256(mism, shu);
    mu   = moe_f16_max256(mu, shu);
    ma   = moe_f16_max256(ma, shu);
    if (threadIdx.x == 0) {
        atomicAdd(&st->dec_mism, mism);
        atomicMax(&st->dec_max_ulp, mu);
        atomicMax(&st->dec_max_abs, ma);
    }
}

static __global__ void k_moe_f16_single_done(moe_f16_single_stats * st, const uint32_t seq) {
    st->done = seq;
}

// the comparisons in flight: a ring of pinned slots, each printed once its done reads its sequence number
struct moe_f16_single_pending {
    moe_f16_single_stats * h = nullptr;
    uint32_t    seq  = 0;
    bool        busy = false;
    std::string name;
    int         rows = 0, dec_experts = 0;
    int64_t     dec_n = 0;
};
static constexpr int moe_f16_single_ring_n = 64;
static std::mutex             moe_f16_single_mutex;
static moe_f16_single_pending moe_f16_single_ring[moe_f16_single_ring_n];
static moe_f16_single_stats * moe_f16_single_host = nullptr;
static uint32_t               moe_f16_single_seq   = 0;
static std::set<std::string>  moe_f16_single_decoded;   // the tensors whose experts were decoded

static void moe_f16_single_poll_locked() {
    for (moe_f16_single_pending & p : moe_f16_single_ring) {
        if (!p.busy || __atomic_load_n(&p.h->done, __ATOMIC_ACQUIRE) != p.seq) {
            continue;
        }
        const moe_f16_single_stats s = *p.h;
        const double rel_l2 = s.sr > 0.0 ? sqrt(s.se/s.sr) : (s.se > 0.0 ? INFINITY : 0.0);
        auto f = [](const uint32_t u) { float v; memcpy(&v, &u, sizeof(v)); return (double) v; };
        const double rs = s.st > 0.0 ? sqrt(s.se_s/s.st) : 0.0, rm = s.st > 0.0 ? sqrt(s.se_m/s.st) : 0.0;
        GGML_LOG_WARN("Q4WMMA_VERIFY %s rows=%d rel_l2=%.6f max_abs=%g max_ref=%g nonfinite=%u clamp=%u odd=%u f32ref_single=%.6f f32ref_mmq=%.6f\n",
            p.name.c_str(), p.rows, rel_l2, f(s.max_abs), f(s.max_ref), s.nonfinite, s.clamp, s.odd, rs, rm);
        if (p.dec_n > 0) {
            GGML_LOG_WARN("Q4WMMA_DECODE %s n=%lld mism=%u max_ulp=%u max_abs=%g experts=%d\n",
                p.name.c_str(), (long long) p.dec_n, s.dec_mism, s.dec_max_ulp, f(s.dec_max_abs), p.dec_experts);
        }
        p.busy = false;
    }
}

static moe_f16_single_pending * moe_f16_single_slot_locked() {
    if (!moe_f16_single_host) {
        CUDA_CHECK(cudaMallocHost((void **) &moe_f16_single_host, moe_f16_single_ring_n*sizeof(moe_f16_single_stats)));
        for (int i = 0; i < moe_f16_single_ring_n; i++) {
            moe_f16_single_ring[i].h = moe_f16_single_host + i;
        }
    }
    for (moe_f16_single_pending & p : moe_f16_single_ring) {
        if (!p.busy) {
            return &p;
        }
    }
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_WARN("%s: every verification slot in flight: products computed but not compared until one lands\n", __func__);
    }
    return nullptr;
}
#endif // defined(MOE_F16_HIP)

// 0: MMQ; 1: SINGLE; 2: VERIFY (MMQ, then SINGLE compared with it). Off unless GGML_CUDA_MOE_F16_SINGLE=1.
// xtab: the prefill table of src0's experts (ggml_cuda_moe_prefill_table), nullptr when read in place;
// scratch_reuse: the quantized activation found in the scratch (its producer may have written nothing else: MMQ);
// buf_bytes: the quantized activation's bytes, the room the product takes
int ggml_cuda_moe_f16_single_applies(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, const uint64_t * xtab, const bool scratch_reuse, const size_t buf_bytes, cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    static const bool on = moe_f16_single_env("GGML_CUDA_MOE_F16_SINGLE", 0) != 0;
    if (!on) {
        return 0;
    }
    static const bool    verify   = moe_f16_single_env("GGML_CUDA_MOE_F16_SINGLE_VERIFY", 0) != 0;
    static const int64_t min_rows = moe_f16_single_env("GGML_CUDA_MOE_F16_SINGLE_MIN_ROWS", 128);
    if (verify) {   // the comparisons of the products before, once landed
        std::lock_guard<std::mutex> lock(moe_f16_single_mutex);
        moe_f16_single_poll_locked();
    }
    const int64_t n_tok = src1->ne[2], n_used = ids->ne[0], n_expert = src0->ne[2];
    const char * reason = nullptr;
    // Grouped checking reruns gate and up through this entry point for a bitwise MMQ reference.
    static const bool grouped_check = moe_f16_single_env("GGML_CUDA_MOE_GROUPED_CHECK", 0) != 0;
    if (grouped_check) {
        reason = "grouped check";
    } else if (!GGML_CUDA_CC_IS_RDNA3(cc)) {
        reason = "not RDNA3";
    } else if (src0->type != GGML_TYPE_Q4_K) {
        reason = "type";
    } else if (src0->ne[0] != SINGLE_K || src0->ne[1] != SINGLE_E || src0->ne[3] != 1 ||
               src0->nb[1] != (size_t) (SINGLE_K/block_vals(T_Q4_K)*block_bytes(T_Q4_K))) {
        reason = "shape";
    } else if (src1->ne[1] != 1 || src1->ne[3] != 1 || src1->nb[0] != sizeof(float) || src1->nb[2] % (2*sizeof(float)) != 0 ||
               (uintptr_t) src1->data % (2*sizeof(float)) != 0) {
        reason = "activation";
    } else if (dst->ne[0] != SINGLE_E || dst->ne[1] != n_used || dst->nb[1] % sizeof(float) != 0 || dst->nb[2] != dst->nb[1]*dst->ne[1]) {
        reason = "dst";
    } else if (n_expert > 1024 || n_tok*n_used > INT32_MAX) {
        reason = "experts";
    } else if (n_tok*n_used < min_rows*n_expert) {
        reason = "rows";
    } else if (!xtab && (((uintptr_t) src0->data | (uintptr_t) src0->nb[2]) & 1)) {
        reason = "odd address";
    } else if (scratch_reuse) {
        reason = "reuse";
    } else if (moe_f16_single_get_layout(n_tok, n_tok*n_used, n_expert).size > buf_bytes) {
        reason = "scratch";
    }
    int mode = reason ? 0 : verify ? 2 : 1;
    if (mode == 2) {   // VERIFY reads its sums back: not inside a graph capture
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            mode   = 1;
            reason = "verify skipped: capture";
        }
    }
    static const bool log_on = getenv("GGML_CUDA_MOE_F16_LOG") != nullptr;
    static int said = 0;
    if (log_on && said < 256) {   // a ubatch of Qwen4: 3 x 41 products
        said++;
        GGML_LOG_WARN("%s: %s: SINGLE %d type %s reason %s\n", __func__, src0->name, (int) (mode != 0), ggml_type_name(src0->type),
            reason ? reason : mode == 2 ? "verify" : "on");
    }
    return mode;
#else
    GGML_UNUSED_VARS(cc, src0, src1, ids, dst, xtab, scratch_reuse, buf_bytes, stream);
    return 0;
#endif // defined(MOE_F16_HIP)
}

// the product (ggml_cuda_moe_f16_single_applies != 0) into dst's rows at ids_dst, in buf (buf_bytes, the quantized
// activation's place). verify: dst holds MMQ's product, compared with this one, which dst keeps
void ggml_cuda_moe_f16_single(ggml_cuda_pool & pool, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const uint64_t * xtab, const int32_t * ids_dst, const int32_t * expert_bounds, ggml_tensor * dst, char * buf, const size_t buf_bytes,
        const bool verify, cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    const int64_t n_tok = src1->ne[2], n_used = ids->ne[0], rows = n_tok*n_used, n_expert = src0->ne[2];
    const moe_f16_single_layout l = moe_f16_single_get_layout(n_tok, rows, n_expert);
    GGML_ASSERT(l.size <= buf_bytes);
    char * base = (char *) (((uintptr_t) buf + 63) & ~(uintptr_t) 63);
    _Float16     * x16     = (_Float16 *) base;
    moe_f16_tile * tiles   = (moe_f16_tile *) (base + l.tiles);
    int          * n_tiles = (int *) (base + l.count);
    uint64_t     * xe      = (uint64_t *) (base + l.xe);
    float        * dst_d   = (float *) dst->data;
    const int64_t  stride   = dst->nb[1] / sizeof(float);
    const float  * x        = (const float *) src1->data;
    const int64_t  x_stride = src1->nb[2] / sizeof(float);

    std::unique_lock<std::mutex> lock(moe_f16_single_mutex, std::defer_lock);
    moe_f16_single_pending * slot = nullptr;
    if (verify) {
        lock.lock();
        moe_f16_single_poll_locked();
        slot = moe_f16_single_slot_locked();
    }
    // the pool frees in reverse order of its allocations: declared in the order they are made
    ggml_cuda_pool_alloc<char> st_p(pool), ref_p(pool), cpy_p(pool), ref32_p(pool), dec_p(pool);
    moe_f16_single_stats * st = nullptr;
    int n_s = 0;
    if (slot) {   // MMQ's rows kept before this product overwrites them
        st = (moe_f16_single_stats *) st_p.alloc(sizeof(moe_f16_single_stats));
        CUDA_CHECK(cudaMemsetAsync(st, 0, sizeof(moe_f16_single_stats), stream));
        n_s = (int) std::min<int64_t>(rows, std::max(1, moe_f16_single_env("GGML_CUDA_MOE_F16_SINGLE_VERIFY_ROWS", 2048)));
        k_moe_f16_single_gather<<<(unsigned) n_s, 256, 0, stream>>>(dst_d, ids_dst, rows, n_s, stride, (float *) ref_p.alloc((size_t) n_s*SINGLE_E*sizeof(float)));
        k_moe_f16_single_clamp<<<(unsigned) n_tok, 256, 0, stream>>>(x, x_stride, SINGLE_K, st);
    }

    k_moe_f16_single_tiles<<<1, 256, (n_expert + 1)*sizeof(int), stream>>>(expert_bounds, (int) n_expert, xtab, (const char *) src0->data,
        (int64_t) src0->nb[2], tiles, n_tiles, xe, st);
    k_moe_f16_act<<<(unsigned) n_tok, 256, 0, stream>>>(x, x_stride, x16, SINGLE_K);
    exp_args_dev a = {};
    a.xw0 = xe; a.row_bytes = (int) src0->nb[1]; a.X = x16; a.ids = ids_dst; a.n_used = (int) n_used;
    for (int i = 0; i < 5; i++) {   // one piece: dst, its rows at ids_dst
        a.outp[i]     = dst_d;
        a.out_row0[i] = i == 0 ? 0 : INT32_MAX;
    }
    a.rows16 = false; a.out_stride = stride; a.tiles = tiles; a.n_tiles = (int) l.cap; a.n_tiles_dev = n_tiles;
    launch<T_Q4_K, false, false, SINGLE_E, SINGLE_K, true, true>(a, (int) l.cap, stream);
    CUDA_CHECK(cudaGetLastError());
    if (!slot) {
        return;
    }

    k_moe_f16_single_cmp<<<(unsigned) n_s, 256, 0, stream>>>(dst_d, ids_dst, rows, n_s, stride, (const float *) ref_p.get(), st);
    k_moe_f16_single_truth<<<(unsigned) n_s, 256, 0, stream>>>(dst_d, ids_dst, expert_bounds, (int) n_expert, xe, (int64_t) src0->nb[1],
        x, x_stride, (int) n_used, rows, n_s, stride, (const float *) ref_p.get(), st);
    int n_dec = 0;
    if (moe_f16_single_decoded.insert(src0->name).second) {   // the tensor's first product: its decoder against the reference
        n_dec = std::min<int>((int) n_expert, std::max(0, moe_f16_single_env("GGML_CUDA_MOE_F16_SINGLE_VERIFY_EXPERTS", 2)));
        const int64_t ebytes = (int64_t) SINGLE_E*src0->nb[1], nv = (int64_t) SINGLE_E*SINGLE_K;
        if (n_dec > 0) {
            uint8_t  * cpy   = (uint8_t *) cpy_p.alloc(ebytes);
            float    * ref32 = (float *) ref32_p.alloc(nv*sizeof(float));
            _Float16 * dec   = (_Float16 *) dec_p.alloc(nv*sizeof(_Float16));
            const to_fp32_cuda_t to_f32 = ggml_get_to_fp32_cuda(GGML_TYPE_Q4_K);
            for (int k = 0; k < n_dec; k++) {   // expert 0, the most routed, then evenly spaced
                const int pick = k == 0 ? 0 : k == 1 ? -1 : (int) ((int64_t) k*n_expert/n_dec);
                k_moe_f16_single_expert<<<64, 256, 0, stream>>>(xe, expert_bounds, (int) n_expert, pick, ebytes, cpy);
                to_f32(cpy, ref32, nv, stream);
                k_moe_f16_decode<T_Q4_K><<<(2*SINGLE_E + 255)/256, 256, 0, stream>>>(cpy, (int64_t) src0->nb[1], SINGLE_E, SINGLE_K, dec);
                k_moe_f16_single_dec_cmp<<<256, 256, 0, stream>>>(dec, ref32, nv, st);
            }
        }
    }
    const uint32_t seq = ++moe_f16_single_seq == 0 ? ++moe_f16_single_seq : moe_f16_single_seq;
    slot->h->done    = 0;
    slot->seq        = seq;
    slot->busy       = true;
    slot->name       = src0->name;
    slot->rows       = n_s;
    slot->dec_experts = n_dec;
    slot->dec_n       = (int64_t) n_dec*SINGLE_E*SINGLE_K;
    k_moe_f16_single_done<<<1, 1, 0, stream>>>(st, seq);
    CUDA_CHECK(cudaMemcpyAsync(slot->h, st, offsetof(moe_f16_single_stats, done), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&slot->h->done, &st->done, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(pool, src0, src1, ids, xtab, ids_dst, expert_bounds, dst, buf, buf_bytes, verify, stream);
#endif // defined(MOE_F16_HIP)
}
