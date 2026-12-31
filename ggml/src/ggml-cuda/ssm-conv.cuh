#pragma once

#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// GGML_OP_SSM_CONV_DIL: d_inner a multiple of 128, d_conv up to 8, a window of (d_conv - 1)*dilation of 96 columns at most
bool ggml_cuda_ssm_conv_dil_supported(const ggml_tensor * dst);
void ggml_cuda_op_ssm_conv_dil(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// GGML_OP_PLE_MIX (ggml.h): n_embd a multiple of 128 in (2048, 4096] (the norm's sum in the order of rms_norm_f32<1024, 1>),
// 8 streams at most, d_conv up to 8, a window of 96 columns at most
bool ggml_cuda_ple_mix_supported(const ggml_tensor * dst);
void ggml_cuda_op_ple_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the per-layer embedding of a few tokens (qwen4exp's build_ple, separate nodes) in two kernels, as QEngine's k_ple_gate and k_ple_conv
struct ggml_cuda_ple_args {
    const float * key, * value, * hidden, * state;     // [T][hc][E], [T][E], [T][hc][E], [hc*E][hist]
    const float * w_key, * w_query, * w_conv;          // [hc][E]
    const void * conv_w; int conv_type;                // [hc*E][kern]
    float * out;                                       // hidden's place exactly, or elsewhere
    float * slot[8]; int slot_col[8]; int n_slots;     // the rollback slots of the state and the window's column each starts from
    float * sc;                                        // [T*hc][2], set by the first launch
    float eps, score_scale, clamp_min;
    int E, hc, T, kern, dil;
};
void ggml_cuda_ple_gate(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_args & a);
void ggml_cuda_ple_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_args & a);

#define GGML_CUDA_SSM_CONV_CACHED_MAX_T     16
#ifdef GGML_USE_HIP
#define GGML_CUDA_SSM_CONV_CACHED_MAX_SLOTS 8    // n_rs_seq + 1: up to 7 drafts (4: the fused conv refused past 3)
#else
#define GGML_CUDA_SSM_CONV_CACHED_MAX_SLOTS 16   // copies of 15 tokens
#endif

// rollback slots of a conv state in a recurrent cache: slot k's rows start at dst[k] (one row per
// sequence, nb1[k] bytes apart) and take the window's columns from tail_col[k]
struct ggml_cuda_ssm_conv_slots {
    int     n = 0;
    char *  dst[GGML_CUDA_SSM_CONV_CACHED_MAX_SLOTS]      = {nullptr};
    int64_t nb1[GGML_CUDA_SSM_CONV_CACHED_MAX_SLOTS]      = {0};
    int     tail_col[GGML_CUDA_SSM_CONV_CACHED_MAX_SLOTS] = {0};
};

// ssm_conv (d_conv 4, at most GGML_CUDA_SSM_CONV_CACHED_MAX_T tokens) whose window is the conv state
// (rows of state_row floats, row ids[s], or row s when ids is null) followed by x [n_t, n_ch, n_s]
// (strided), optionally followed by silu, writing the new tails into the cache slots
// qk_out (optional): the l2 norm of the first n_qk output channels, heads of 128 (rms_norm with eps qk_eps, then
// scale qk_scale), [n_qk, n_t, n_s], computed as rms_norm_f32 does (the same bytes); qk_dst_unused: dst's first n_qk
// channels are read by nothing else, a prompt batch's kernel leaves them unwritten
void ggml_cuda_op_ssm_conv_cached(ggml_backend_cuda_context & ctx, const float * state, const int32_t * ids, int64_t state_row,
        const ggml_tensor * x, const ggml_tensor * w, float * dst, int64_t n_ch, int64_t n_t, int64_t n_s, bool apply_silu,
        const ggml_cuda_ssm_conv_slots & slots,
        float * qk_out = nullptr, int64_t n_qk = 0, float qk_eps = 0.0f, float qk_scale = 1.0f,
        bool qk_dst_unused = false, float * row_tail = nullptr, bool qk_inplace = false, bool out_f16 = false,
        float * qk_side = nullptr, bool qk_skip = true, bool all_skip = false);

// FP16 conv output (GGML_CUDA_GDN_F16): a head's 128 FP16 values take the first half of its 512-byte FP32 place for an
// even token, the second half for an odd one (halves). Always the first half left every second 256-byte block unread:
// the reads and writes camped on part of the memory channels (the chunked GDN's scan 16.3 against 11.9 us a chunk at
// 32k tokens, the conv 291 against 245 ms over Qwen3.8's two 32k prefills; by head parity instead: 14.3 us)
static __host__ __device__ inline int ggml_cuda_f16_half(const int64_t t) {
    return (int) (t & 1) * 128;
}

// the chunks of the prompt kernel (ssm_conv_cached_long_f32), tokens: a thread keeps a chunk and the 3 tokens before it
// in registers. 16 as since 31 Oct.; TRIAL GGML_CUDA_SSM_CONV_LONG_T=32 or 64
int ggml_cuda_ssm_conv_long_t();

// A prompt batch's output written over its input (GGML_TENSOR_FLAG_ROW_TAIL): a chunk of ck tokens reads the 3 tokens
// before it, which the previous chunk must then not write, and the first chunk reads the batch's last tokens for the
// rollback slots after every chunk has written. The outputs of those tokens (the last 3 of every chunk, the batch's
// last 16) go to rows after the batch's own instead, with no copy: token t's row is ggml_cuda_ssm_conv_out_row(t, n_t,
// ck), the rows from n_t on in a block of ggml_cuda_ssm_conv_tail_rows(n_t, ck) rows apart from the tensor
static __host__ __device__ inline int64_t ggml_cuda_ssm_conv_tail_rows(const int64_t n_t, const int64_t ck) {
    return 3 * ((n_t + ck - 1) / ck) + 16;
}
static __host__ __device__ inline int64_t ggml_cuda_ssm_conv_out_row(const int64_t t, const int64_t n_t, const int64_t ck) {
    const int64_t p = t % ck;
    return t >= n_t - 16 ? n_t + 3 * ((n_t + ck - 1) / ck) + (t - (n_t - 16))
         : p >= ck - 3   ? n_t + 3 * (t / ck) + (p - (ck - 3))
         : t;
}
