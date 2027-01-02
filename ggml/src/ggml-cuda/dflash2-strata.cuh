// dflash2-strata.cuh - the DFlash2 drafter's kernels' headers, ported from Strata (MIT License, Copyright (c) 2026 Niko1221 and
// the Strata contributors, https://github.com/Niko1221/Strata, engine/include/strata/kernels/{dp4a,gfx_arch,dflash2,dflash2_mask}.hpp,
// engine/include/strata/core/per_device_flag.hpp, engine/src/kernels/cuda/s26_tsum.cuh at be0c00879). Made by
// prefetch-experts/dflash2/mk-strata-cuh.py: their includes dropped, the CUDA names through ggml-cuda's vendor headers; the
// NVIDIA-only helpers the kernels name (pdl.hpp, sm120_series.hpp, nv8211.hpp) in their HIP / non-sm_120 forms.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "common.cuh"   // the vendor headers and ggml_cuda_dp4a (RDNA3: sudot4)
#if defined(GGML_USE_HIP)
#ifndef STRATA_USE_HIP
#define STRATA_USE_HIP 1
#endif
#define cudaGraphUpload hipGraphUpload
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaHostAllocDefault hipHostMallocDefault
#endif

// ---- include/strata/kernels/dp4a.hpp
// STRATA_DP4A(a, b, c): the signed four-lane byte dot product with an int32 accumulator, for device code, plus strata_spin_pause().
//
//   STRATA_DP4A(a, b, c) == c + sum over k = 0..3 of (signed byte k of a) * (signed byte k of b), modulo 2^32.
//
// Where the hardware has the instruction (CUDA compute capability >= 6.1, and HIP through hip_compat) it is __dp4a.  Below 6.1 the
// same value is formed in registers: each operand byte is sign-extended, multiplied, and the four products are added to c.  The
// operands are plain values, so a and b may be the same register and c may share a register with either of them.
//

#if defined(STRATA_HIP_GFX906)
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 610)

// Software form for sm_60 and older: four chained PTX `vmad` instructions, one per byte lane.  vmad with the .s32 types and a byte
// selector (.b0 .. .b3) sign-extends the selected bytes of both sources, multiplies, and adds the third operand modulo 2^32 (no .sat).
// Each lane is its own single-instruction asm statement, so an output register may share a register with any input without harm.
__device__ __forceinline__ int strata_dp4a(const int a, const int b, const int c) {
    int r;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    asm("vmad.s32.s32.s32 %0, %1.b1, %2.b1, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b2, %2.b2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b3, %2.b3, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    return r;
}
#define STRATA_DP4A(a, b, c) strata_dp4a((a), (b), (c))

#else

#define STRATA_DP4A(a, b, c) __dp4a((a), (b), (c))

#endif

// Yield the thread while a flag is polled.  Below compute capability 7.0 there is no sleep instruction and a plain spin is correct.
__device__ __forceinline__ void strata_spin_pause() {
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700))
#if defined(GGML_USE_HIP)
    __builtin_amdgcn_s_sleep(2);
#else
    __nanosleep(100);
#endif   // every target but CUDA below 7.0 (HIP's compat layer has __nanosleep too)
#endif
}

// ---- include/strata/kernels/gfx_arch.hpp
// include/strata/kernels/gfx_arch.hpp - which AMD architecture names the gfx11 matrix-core code (and the gfx12 native
// prompt-expert kernels) was built for.
//
// The WMMA kernels select their intrinsic with `#if defined(__gfx1100__) || ... || defined(__gfx1151__)`: a gfx11 part
// outside that list (gfx1152, ...) gets an empty or trapping body.  The runtime gates therefore match the SAME
// list, not the "gfx11" prefix, so such a part falls back to hipBLASLt / the portable kernels instead of launching code
// that is not there.  Pure string matching (no HIP headers), usable from host code of any build.

namespace strata::kernels {

/// `gcn` is hipDeviceProp_t::gcnArchName ("gfx1151", or "gfx1151:sramecc-:xnack-"): true when it is exactly `name`.
inline bool gfx_arch_is(const char* gcn, const char* name) {
    if (gcn == nullptr) return false;
    const std::size_t n = std::strlen(name);
    return std::strncmp(gcn, name, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
}

/// Discrete RDNA3 desktop / workstation GPUs (RX 7900 XTX / XT / GRE / W7900 = gfx1100,
/// RX 7800 XT / 7700 XT = gfx1101, RX 7600 / 7600 XT = gfx1102).
inline bool gfx_arch_is_discrete_rdna3(const char* gcn) {
    return gfx_arch_is(gcn, "gfx1100") || gfx_arch_is(gcn, "gfx1101") || gfx_arch_is(gcn, "gfx1102");
}

/// The gfx11 targets the matrix-core kernels (prompt GEMM / attention / scorer / fused experts) are compiled for.
inline bool gfx_arch_is_gfx11_wmma(const char* gcn) {
    return gfx_arch_is(gcn, "gfx1100") || gfx_arch_is(gcn, "gfx1101") || gfx_arch_is(gcn, "gfx1102") || gfx_arch_is(gcn, "gfx1103") ||
           gfx_arch_is(gcn, "gfx1150") || gfx_arch_is(gcn, "gfx1151");
}

/// The gfx12 (RDNA4) targets the gfx12 matrix-core kernels are compiled for (`#if defined(__gfx1200__) ||
/// defined(__gfx1201__)`): the R9700 / 9070 (XT) are gfx1201, the 9060 (XT) gfx1200.
inline bool gfx_arch_is_gfx12_wmma(const char* gcn) { return gfx_arch_is(gcn, "gfx1200") || gfx_arch_is(gcn, "gfx1201"); }

/// Strix Halo (Ryzen AI Max, RDNA3.5): the part the gfx1151 defaults (docs/STRIX_HALO.md) are measured on.
inline bool gfx_arch_is_gfx1151(const char* gcn) { return gfx_arch_is(gcn, "gfx1151"); }

/// RDNA4 (Radeon AI PRO R9700 = gfx1201, RX 9070 / 9070 XT = gfx1201, RX 9060 = gfx1200).
inline bool gfx_arch_is_gfx12(const char* gcn) { return gfx_arch_is(gcn, "gfx1200") || gfx_arch_is(gcn, "gfx1201"); }

}  // namespace strata::kernels

// ---- include/strata/core/per_device_flag.hpp
// include/strata/core/per_device_flag.hpp - a yes / no answer that depends on the card, remembered per device.
//
// A layer split can run its stages on cards of two architectures (an RX 7900 XTX gfx1100 beside an RX 9070 XT gfx1201, #4431).  A choice of kernel that was
// made with `static const bool x = [] { ...the current device's arch... }();` is made once, by whichever stage reaches it first, and every other card gets
// that answer: a gfx11 matrix-core kernel launched on the gfx12 card, which has no code for it ("no kernel image is available for execution on the device",
// reported late by the next error check: gr_mix_r).  This asks the probe once per device ordinal instead.  Header only, no GPU: the probe is the caller's.

namespace strata::core {

template <int N = 64>
class PerDeviceFlag {
public:
    /// The answer for device `dev`: `probe(dev)` is called the first time (a few threads asking at once may all call it; the answer is the same), later calls
    /// read the stored one.  A device ordinal outside 0..N-1 is not remembered: the probe runs every time.
    template <class Probe>
    bool get(int dev, Probe&& probe) {
        if (dev < 0 || dev >= N) return probe(dev);
        signed char v = v_[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            v = probe(dev) ? 2 : 1;
            v_[dev].store(v, std::memory_order_relaxed);
        }
        return v == 2;
    }

private:
    std::atomic<signed char> v_[N] = {};   // 0 not asked yet, 1 no, 2 yes
};

}  // namespace strata::core

// ---- src/kernels/cuda/s26_tsum.cuh
// S26: several warp sums at once (P per-lane values -> P sums), bitwise equal to P separate xor-butterfly warp sums
// (`for (o = 16; o > 0; o >>= 1) v += shfl_xor(v, o)`).  At offset 16 a lane keeps half of its P values and adds the
// partner's copy of that half, at 8 half again, ... until one value is left, then plain xor steps for the remaining
// offsets.  Every level adds the same pair of values as the butterfly does (fp add commutes, so x + y == y + x
// bitwise), only each lane carries fewer of them: P - 1 + (5 - log2 P) cross-lane moves instead of 5 P.  Value j's sum
// ends in the lanes whose bits 4, 3, .. (MSB first) spell j: tsum_lane<P>(j) is one of them.  On AMD the moves are
// DPP row_xmask / permlanex16 instead of ds_bpermute.

namespace strata::kernels::s26ts {

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && !defined(__gfx906__)   // (permlanex16 / DPP row_xmask: gfx10+ only; gfx906 usa el fallback __shfl_xor_sync)
__device__ __forceinline__ float xmov16(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u,
                                                       false, false));
}
template <int O>
__device__ __forceinline__ float xmov(float v) {
    if constexpr (O == 16) return xmov16(v);
    else return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + O, 0xf, 0xf, false));
}
#else
template <int O>
__device__ __forceinline__ float xmov(float v) { return __shfl_xor_sync(0xffffffffu, v, O, 32); }
#endif

__host__ __device__ constexpr int pow2_ceil(int t) { return t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : t <= 8 ? 8 : t <= 16 ? 16 : 32; }
__host__ __device__ constexpr int log2c(int p) { return p <= 1 ? 0 : p == 2 ? 1 : p == 4 ? 2 : p == 8 ? 3 : p == 16 ? 4 : 5; }

template <int O>
__device__ __forceinline__ float tplain(float x) {
    if constexpr (O >= 1) { x += xmov<O>(x); return tplain<O / 2>(x); }
    else return x;
}
// v[0..CNT) (CNT a power of two <= 32): this lane's values; returns the sum of value tsum_token<CNT>(lane)
template <int CNT, int O = 16>
__device__ __forceinline__ float tsum(float* v, int lane) {
    if constexpr (CNT > 1) {
        constexpr int H = CNT / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float send = hi ? v[j] : v[j + H];
            const float keep = hi ? v[j + H] : v[j];
            v[j] = keep + xmov<O>(send);
        }
        return tsum<H, O / 2>(v, lane);
    } else {
        return tplain<O>(v[0]);
    }
}
template <int P>
__device__ __forceinline__ int tsum_token(int lane) {
    constexpr int L = log2c(P);
    int k = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) k = (k << 1) | ((lane >> (4 - b)) & 1);
    return k;
}
template <int P>
__device__ __forceinline__ int tsum_lane(int k) {
    constexpr int L = log2c(P);
    int lane = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) lane |= ((k >> (L - 1 - b)) & 1) << (4 - b);
    return lane;
}

}  // namespace strata::kernels::s26ts

// ---- include/strata/kernels/dflash2.hpp
// include/strata/kernels/dflash2.hpp - the small kernels of the DFlash2 drafter (core/dflash2.hpp).
//
// The drafter's matrices run through the engine's multi-column MMVQ (native_q8_0_mmvq); what is here is everything between
// them: the grouped dynamic 2-tap convolution, the per-head RMS norm + rotary rotation, the windowed non-causal attention over a
// K/V ring, the top-16 selection over the head's logits and the selector's left-to-right walk.  All launches are asynchronous on
// the given stream, allocate nothing and are graph-capturable.  Layouts are row-major f32 unless noted.

namespace strata::kernels {

constexpr int kDf2Rows = 8;            ///< block rows (the anchor + 7 masks) and the most context rows one update takes
constexpr int kDf2Kv = 8;              ///< Flash-Next K/V heads
constexpr int kDf2Gqa = 4;             ///< Flash-Next query heads per K/V head
constexpr int kDf2Hd = 128;            ///< head dim
constexpr int kDf2Chunk = 128;         ///< keys per attention block
constexpr int kDf2MaxChunks = 17;      ///< ceil((2047 context keys + 8 block keys) / kDf2Chunk)
constexpr int kDf2PartChunks = 33;     ///< SYCL: the attention partials hold up to 33 chunks of 64 keys (part: kDf2PartChunks x 8 x 32 x 130 floats)
constexpr int kDf2TopK = 16;
constexpr int kDf2TopBlocks = 64;      ///< partial top-k blocks per row (a block holds at most 4096 logits)

/// out[b][c] = sum_{o < 2, b - o >= 0} (base[o][c] + dyn[b * dyn_stride + o * groups + c / group]) * x[(b - o) * H + c]  (+ resid[b][c] when
/// resid != null; out may equal resid).  x is [rows][H]; base is [2][H]; `dyn` points at this convolution's [2][groups] slice of row 0.
void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H,
              int group, void* stream);

/// table[r][0][i], table[r][1][i] = cos, sin of pos[r] * theta^(-2 i / 128) for i < 64 (the angle reduced in double first, so a large
/// position keeps its precision under fast math).  table: [rows][2][64].
void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream);

/// Per (row, head): out = rope(rmsnorm(in) * gamma).  `in` rows are `in_stride` floats apart (heads * 128 contiguous per row).  The
/// rotation is the neox/rotate_half one over the whole head dim with row r's entry of `rope_table` (null: the norm only).  The result of row r goes to
/// out + slot(r) * heads * 128 with slot(r) = (slot_mod > 0 ? pos[r] % slot_mod : r).  `rope` false: the norm only.
void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream);

/// out[slot(r)][c] = in[r][c], slot as above (the value half of the ring write).
void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream);

/// Eight block rows attend over a head-major KV ring [kv_heads][ring_slots][128] and the block's own
/// keys and values [8][kv_heads][128]. Row i sees context j when anchor + i - j < window; `causal` masks later block keys on CUDA/HIP.
/// Four contiguous query heads share each tile. Partials are [kDf2MaxChunks][q_heads / 4][32][130].
/// q and the planar-quantized output both have row width q_heads * 128.
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false);
/// Flash-Next geometry (also used by the SYCL backend; SYCL rejects causal mode).
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false);
/// True when the active device runs the CUDA sm_80+ BF16 TC attention path (so a BF16 KV ring is bit-exact and halves KV ring traffic).
bool df2_bf16_ring_supported();
/// BF16 KV ring variant of df2_attention (kring/vring hold uint16_t bf16 bits [kv_heads][ring_slots][128]; kblk/vblk stay float).
void df2_attention_bf16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false);

/// The Q8 GEMM the drafter's matrices run on.  A weight matrix is TILED (see the layout note in dflash2.cu; df2_q8_tile makes it from GGUF Q8_0 blocks):
/// the int8 plane at `w` (n_out * n_in bytes) then the fp16 scale plane.  Activations are planar (df2_quant_rows and the fused quantizers below):
/// xq is int8 [col][n_in] (8 columns of n_in bytes), xd float [col][n_in / 32].  Up to 3 matrices that share the input run in one launch; y (matrix i)
/// is [ncols][n_out].  n_in a multiple of 512, n_out of 16, ncols 1..8 (the other columns of xq are read and dropped).
/// Bench only: pick a GEMM kernel variant (0 = the default).
/// df2_rope_table with the inverse frequencies computed once (df2_rope_inv: the same double-precision pow per i), so a round pays no pow: the same table, bitwise.
void df2_rope_inv(float theta, double* inv, void* stream);
void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream);
/// Fill pos[i] = pos0 + i for i in 0..rows-1 on the device (async batched context updates without host sync).
void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream);
/// The same table computed on the host (double precision, bitwise the CUDA kernel up to sincosf): table [rows][2][64].  The SYCL port uses this one: a kernel with FP64 operations on an Arc Alchemist (IGC DP emulation) slows every later kernel of the process by 2x or more, so the drafter has no device FP64.
void df2_rope_table_cpu(const int32_t* pos, int rows, float theta, float* table);
void df2_gemm_variant(int v);
/// Bench only: attention variants (bit 0 skips Q K^T, bit 1 skips P V).
void df2_attention_variant(int v);
/// Bench only (SYCL): keys per attention work-group, 64 or 128 (0 = the default).
void df2_attention_chunk(int ck);
/// q4: the weights are the Q4_0 nibble plane (n_out * n_in / 2 bytes, see gemm4_kernel in dflash2.cu) then the fp16 scale plane (df2_q4_tile); all matrices of a launch share the format.
/// prefer_tc: on CUDA sm_80+, run ncols <= 8 through the INT8 Tensor Core path (gemm_tc_kernel) so results are bitwise identical to ncols > 8 (gemm_batch_tc_kernel) across prefill, decode, and ring rebuild.
struct Df2Mat { const void* w; float* y; int n_out; bool q4 = false; };
void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc = false);
/// Planar quantization of rows x[ncols][K].
void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream);
/// RMS norm (weights gamma) of `rows` rows of N, written to xn (optional) and quantized.
void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream);
/// df2_conv without residual, then quantized.
void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream);
/// silu(gate) * up of `rows` rows of I, quantized.
void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream);
/// GGUF Q8_0 blocks (34 bytes) of a matrix with rows of n_in -> the tiled qs plane and the tiled d plane (count = rows * n_in / 32 blocks).
void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);
/// ggml Q4_0 blocks (18 bytes) of a matrix with rows of n_in -> the tiled nibble plane (n_out * n_in / 2 bytes) and the tiled d plane (Df2Mat::q4).
void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);

/// h += conv(x) (the finish convolution with the residual), then the RMS norm of the new h (weights gamma) -> xn (optional) and the planar quantization.
/// rows <= 8, H <= 3072 (H a multiple of 32).
void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream);
/// The block's q (q_heads x 128) and k (k_heads x 128) per row: RMS norm and rope with the table of the block's positions -> qo, ko (row-major).
void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream);
/// The context update's write: K (norm + rope) and V of `rows` rows into the head-major rings at slot pos[r] % slots.  With `tag` (int64 per slot) the slot is
/// stamped (*epoch << 32 | pos) and the attention (same tag / epoch) ignores a slot whose stamp is not the position it expects.
/// The drafter's GEMMs fused with the elementwise step after them (one launch each, after Strata-rdna3's q4dfuse, 25c78ed):
/// the GEMM reads xq_in / xd_in (8 planar columns unless noted), the step's quantized output must not overlap them; `cnt`:
/// launch-private counters, zero before the launch and after it (a word a head).
bool df2_fused_supported(int n_in, int H, int group);
/// akp / mkp -> m.y, then df2_conv_quant(x, m.y, 4 H / group, base, 8 rows, H, group) -> xq / xd.
void df2_gemm_conv_quant(const Df2Mat& m, const void* xq_in, const float* xd_in, int n_in, const float* x, const float* base, int H, int group, void* xq,
                         float* xd, void* stream);
/// q, k, v -> their y, then df2_norm_rope_qk(q.y, k.y, gq, gk, table, qo, ko, 8 rows, q heads, k heads).  cnt: q heads + k heads words.
void df2_gemm_qkv_norm_rope(const Df2Mat& q, const Df2Mat& k, const Df2Mat& v, const void* xq_in, const float* xd_in, int n_in, const float* gq, const float* gk,
                            const float* table, float* qo, float* ko, float eps, uint32_t* cnt, void* stream);
/// The context's k, v (ncols <= 8 columns) -> their y, then df2_kv_ring(k.y, v.y, ...).  cnt: heads words.
void df2_gemm_kv_ring(const Df2Mat& k, const Df2Mat& v, const void* xq_in, const float* xd_in, int n_in, int ncols, const float* gk, const int32_t* pos,
                      const float* table, float* kring, float* vring, int slots, float eps, int64_t* tag, const int32_t* epoch, uint32_t* cnt, void* stream);
void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);
/// BF16 ring variant of df2_kv_ring (writes round-to-nearest-even bf16 bits matching attn_part_tc_kernel bit-for-bit).
void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                      int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);

/// Top-16 per row of logits [rows][n] (value-descending; ties to the lower index).  idx_map (optional) maps a column to a token id.
/// scratch: rows * kDf2TopBlocks * 16 * 2 words.  Outputs val[rows][16] and tok[rows][16].  n <= 4096 * kDf2TopBlocks.
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream);

/// The candidate selector's walk: for row i = 0..rows-1 the 16 candidates' scores are unary[i][j] + dot(succ[tok[i][j]],
/// pred[prev] * hp[i]) over `rank` values (codebooks are bf16 rows of `rank`), the pick is the argmax, prev = the pick.  Writes
/// out_tok[i] and out_prob[i] (the softmax probability of the pick among the 16).  `prev0` is read from *anchor_tok on the device.
/// `cb_q4`: the codebooks are ggml Q4_0 rows in block order (rank / 32 blocks of 18 bytes a row: fp16 d, 16 bytes, value i in the low nibble of byte i,
/// value i + 16 in the high nibble; NOT tiled like the matrices), dequantized to fp32 ((q - 8) * d) before the same dot; default: bf16 rows.
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4 = false);
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch);

/// The verify window's tap: out[r][d] = mean over the hc streams c of (R[r][c][d] + bo[r][d] * 2 * sigmoid(inject[r][c] / hc)) - the layer output with
/// its pending FFN write (gr_write) applied, averaged over the streams.  R rows are `R_stride` floats apart, bo rows `bo_stride`, inject rows
/// `inj_stride`, out rows `out_stride`.
void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream);

/// out[r][:n_embd] = the mean of the hc streams of row r of R ([rows][hc][n_embd]) written to out + r * out_stride (a tap slot).
void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream);

}  // namespace strata::kernels

// ---- include/strata/kernels/dflash2_mask.hpp
// Visibility of a key in the speculative block (context masking is separate).

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_DF2_MASK_HD __host__ __device__
#else
#define STRATA_DF2_MASK_HD
#endif
namespace strata::kernels {
STRATA_DF2_MASK_HD constexpr bool df2_block_key_visible(bool causal, int query_row, int key_row) {
    return !causal || key_row <= query_row;
}
}  // namespace strata::kernels
#undef STRATA_DF2_MASK_HD

// ---- include/strata/kernels/pdl.hpp (HIP: no programmatic dependent launch, plain launches)
namespace strata::kernels {
inline constexpr bool kPdlPrefetch = false;
__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_trigger() {}
template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args&&... args) {
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
}
}  // namespace strata::kernels

// ---- include/strata/core/{sm120_series,nv8211}.hpp: the sm_120 / #8211 dispatch, never taken here
namespace strata {
inline bool qwen_defaults_026() { return false; }
inline bool sm120_series() { return false; }
inline bool is_sm120(int, int) { return false; }
inline bool nv8211_device(int) { return false; }
}  // namespace strata

// the byte dot product: ggml's (per architecture), not __dp4a
#undef STRATA_DP4A
#define STRATA_DP4A(a, b, c) ggml_cuda_dp4a((a), (b), (c))
