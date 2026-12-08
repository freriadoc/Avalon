#pragma once

#include "common.cuh"

// Fused hyper-connection boundary (combine + grouped norm, down/inject, up + gated mean) for
// batches of up to 8 tokens. Returns the number of nodes to skip, 0 if nothing was fused.
// check_ranges is ggml-cuda's fusion memory-range check.
int ggml_cuda_try_fuse_qwen4_hc(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int));

// Q8_0 x f32 product of at most 8 columns without quantizing the activation (src[1] that may not be
// converted below F32, ggml_prec_set_src: qwen4exp's hyper-connection gate); the fused up/pre kernel
// computes the same way
bool ggml_cuda_mul_mat_q8_0_f32_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_mul_mat_q8_0_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Q8_0 x f32 product of at most 8 columns with the activation converted to f16 (src[1] that may be converted
// down to F16, ggml_prec_set_src: qwen4exp's hyper-connection down and inject); the fused down/inject kernel
// computes the same way
bool ggml_cuda_mul_mat_q8_0_f16_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_mul_mat_q8_0_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// The up / pre fusion (K3) reads lo while writing pre: lo kept alive until pre (ggml-alloc would otherwise give pre
// the memory of lo, dead once the unfused product read it, and the fused kernel would have to copy lo first)
void ggml_cuda_qwen4_hc_alloc_deps(const ggml_cgraph * cgraph, void (*add)(void *, ggml_tensor *, ggml_tensor *), void * user);

// Whether nodes i .. i + 5 are the combine + grouped norm run that ggml_cuda_try_fuse_qwen4_hc fuses (K1)
bool ggml_cuda_qwen4_hc_k1_at(const ggml_cgraph * cgraph, int i);

// Tier 3.1 (GGML_TP_FUSE_K1=1): the decode exchange at node i (GGML_OP_TP_ADD_PEER) run by the K1 + K2 kernel of
// the combine that reads it. Returns the nodes to skip after i, 0 if not fused (the exchange then runs alone).
int ggml_cuda_qwen4_hc_fuse_tp_k1(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int));

// The weighted reduction of a MoE block (nodes start .. k1 - 1, its last node the block output) computed by the K1
// that reads it at k1: one kernel. Returns the nodes to skip after start, 0 if not fused.
int ggml_cuda_qwen4_hc_fuse_reduction_k1(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int start, int k1,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int),
        const ggml_tensor * experts, const ggml_tensor * expert_scale, const ggml_tensor * weights,
        const ggml_tensor * sh, const ggml_tensor * sh_logit);

// F2.2 (GGML_CUDA_QWEN4_HC_REPACK, default 1 on HIP): in-place zero-VRAM coalesced Q8_0 repack for HC K2 (down/inject)
// and K3 (up). Prefill / unfused readers decode via ggml_cuda_hc_dequant_rows_f16.
enum ggml_cuda_hc_repack_kind : uint8_t {
    GGML_CUDA_HC_REPACK_NONE = 0,
    GGML_CUDA_HC_REPACK_K2   = 1, // [ne1][nb][32B qs] + [ne1][nb][half d]
    GGML_CUDA_HC_REPACK_K3   = 2, // [n_embd/32][hc][nb][2][32 x int4 qs] + [n_embd/32][hc][nb][32 x half d]
};

struct ggml_cuda_hc_repack_info {
    ggml_cuda_hc_repack_kind kind = GGML_CUDA_HC_REPACK_NONE;
    int ne0    = 0;
    int ne1    = 0;
    int n_embd = 0;
    int hc     = 0;
};

bool ggml_cuda_hc_repack_lookup(int device, const void * ptr, ggml_cuda_hc_repack_info * out);
void ggml_cuda_hc_dequant_rows_f16(const void * data, const ggml_cuda_hc_repack_info & ri,
        int64_t r0, int64_t n_rows, void * out_f16, cudaStream_t stream,
        const float * wn = nullptr, float wn_gain = 1.0f);
void ggml_cuda_qwen4_hc_prepare_repack(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
// whether the weight w of a hyper-connection's down is (or will be, at the first small batch) repacked: MMQ cannot read
// it then, so no product of it reads a q8_1 image of its activation
bool ggml_cuda_qwen4_hc_may_repack(const ggml_tensor * w);
void ggml_cuda_qwen4_hc_repack_release(int device, const void * base, size_t size);
