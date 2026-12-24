#pragma once

#include "common.cuh"

// The prompt's gated delta rule in chunks of 16 tokens on the RDNA3 matrix cores (the WY form; Strata's gfx11
// kernels, src/prefill/kernels.cu, MIT, Niko1221 and the Strata contributors). FP16 operands, FP32 accumulation.
struct ggml_cuda_gdn_wmma_args {
    const float * q;      // [S, H_k] rows of token t at q + t*sq2 + head*sq1 (floats)
    const float * k;
    const float * v;      // [S, H] rows at v + t*sv2 + head*sv1
    const float * g;      // log decay, g[t*sb2 + head*sb1]
    const float * beta;
    const float * state;  // [H][col][i] (the transposed state), the sequence's row at state + state_off
    float *       dst;    // [S, H, T] output, scaled by 1/sqrt(S)
    float *       state_out;
    void *        scratch;   // ggml_cuda_gdn_wmma_scratch_size(T, hv) bytes
    int64_t T;
    int64_t sq1, sq2, sv1, sv2, sb1, sb2;
    const int32_t * state_ids;   // the state read in the cache: row state_ids[0] of state_row_stride floats
    int64_t         state_row_stride;
    // v is a conv output with a row tail (GGML_TENSOR_FLAG_ROW_TAIL): token t's row is ggml_cuda_ssm_conv_out_row(t,
    // v_tail_T), v_tail_T the batch's tokens; 0: row t
    int64_t         v_tail_T;
    int64_t         v_tail_ck;   // the conv's chunks, tokens (ggml_cuda_ssm_conv_long_t)
    const float *   v_tail;      // v's row v_tail_T (the rows past the batch's are in a block apart)
    int             hv = 48;     // value heads: 48 (Qwen3.8) or 32 (Qwen4-35B-A3B: HIP, or CUDA TC2 on sm_80 and later)
    // q, k and v in FP16 (the conv's output, ggml_cuda_gdn_f16): a head's values in a half of its FP32 place, by token
    // (ggml_cuda_f16_half), the pointers and strides above unchanged (floats)
    bool            f16 = false;
    // with f16: q and k also read through the row tail (the conv leaves their rows there, no k_conv_qk_untail)
    const float *   q_tail = nullptr;
    const float *   k_tail = nullptr;
    int             tail_sh  = 0;   // with f16: log2 of v_tail_ck (a power of 2)
    int             tail_l16 = 0;   // with f16: row - t of the batch's last 16 tokens, 3 * chunks + 16
    bool            o16 = false;    // with f16: dst's rows (a value head of a token) in FP16, compact (the first half of dst)
    // CUDA TC2, GGML_CUDA_GDN_QK_FUSE: the prep computes q and k from the conv's input (the cached conv of 4 taps, SiLU,
    // the l2 norm of a head and its scale), q and k unused (the conv leaves their channels: ggml_cuda_op_ssm_conv_cached)
    const float *   qk_x    = nullptr;   // the conv's new tokens: token t's channel c at qk_x[t * qk_xs + c]
    int64_t         qk_xs   = 0;
    const float *   qk_w    = nullptr;   // channel c's 4 taps at qk_w + c * qk_ws
    int64_t         qk_ws   = 0;
    const float *   qk_side = nullptr;   // the conv state before the batch, 3 floats a channel (the q and k channels)
    int64_t         qk_q0   = 0;         // channel of q's head 0, value 0 (its head h at qk_q0 + h * sq1)
    int64_t         qk_k0   = 0;
    float           qk_eps  = 0.0f;
    float           qk_scale = 1.0f;
    bool            qk_slide = false;   // GGML_CUDA_GDN_PREP_SLIDE: a warp of the prep takes 4 consecutive tokens (7 input rows for 16)
    // GGML_CUDA_GDN_V_FUSE (with the above, TC2): the scan's stage computes v from the conv's input (conv
    // of 4 taps, SiLU, as ssm_conv_cached_long_f32), the conv leaves every channel; qk_side then holds every channel's state
    bool            v_fuse  = false;
    int64_t         v_c0    = 0;         // channel of v's head 0, value 0 (its head h at v_c0 + h * sv1)
    bool            v_silu  = true;
};

// the scratch the chunked kernels need for a prompt batch of T tokens (T and P of every chunk and value head, hv of them)
size_t ggml_cuda_gdn_wmma_scratch_size(int64_t T, int64_t hv);
// whether the chunked kernels take this node (RDNA3, the Qwen3.8 or Qwen4-35B-A3B shape, a long batch of one sequence)
bool   ggml_cuda_gdn_wmma_usable(const ggml_tensor * dst);
// whether a conv output read only by the chunked kernels may be written in FP16 for them (chunks of 64, GGML_CUDA_GDN_F16)
// whether the launch takes TC2 (NVIDIA, sm_80 and later): the kernels that know v_fuse and, there, o16
bool   ggml_cuda_gdn_tc2(int hv);
bool   ggml_cuda_gdn_f16();
void   ggml_cuda_gdn_wmma_launch(const ggml_cuda_gdn_wmma_args & a, cudaStream_t stream);
