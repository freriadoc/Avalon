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

// The weighted reduction of a MoE block (nodes start .. k1 - 1, its last node the block output) computed by the K1
// that reads it at k1: one kernel. Returns the nodes to skip after start, 0 if not fused.
int ggml_cuda_qwen4_hc_fuse_reduction_k1(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int start, int k1,
        bool (*check_ranges)(const ggml_cgraph *, int, int, const int *, int),
        const ggml_tensor * experts, const ggml_tensor * expert_scale, const ggml_tensor * weights,
        const ggml_tensor * sh, const ggml_tensor * sh_logit);

// GGML_CUDA_HC_CHAIN: at the end of a graph's nodes, lowers the flag of a K1K2 whose chained K3 was not launched
void ggml_cuda_qwen4_hc_chain_end();
