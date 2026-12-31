#pragma once
#include "common.cuh"

// GGML_CUDA_ROUTER_THIN (NVIDIA Ampere and newer, on by default): a prompt's MoE router (BF16 weights, N <= 1024 rows)
// and the shared expert's gate (one row, F32 or BF16 weights, the same activation) in one thin BF16 product that reads the
// F32 activation itself (router-thin.cu). Ported from Basalt's thin_kernel (MIT, licenses/LICENSE-basalt).
//   x [K, T] F32 (row stride ldx floats), w [K, N] BF16 contiguous, y [N, T] F32 (row stride ldy floats);
//   gw [K] F32 (gw_bf16: BF16) or nullptr, gy [1, T] F32 (stride ldg floats).
// Returns false (nothing launched) when the operands do not fit: K % 64, 16-byte alignment, N > 1024, no Ampere MMA.
bool ggml_cuda_router_thin_launch(int cc, const float * x, int64_t ldx, const void * w, int N, float * y, int64_t ldy,
        const void * gw, bool gw_bf16, float * gy, int64_t ldg, int T, int K, cudaStream_t stream);

// the same for 1 to 16 tokens on the decode product's kernel (mmvf.cu); y [n_rows, T] contiguous, gate F32 or nullptr. false: not taken
bool ggml_cuda_router_few(int cc, const float * x, const void * w, int n_rows, float * y, const float * gate, float * gate_dst, int T, int K, cudaStream_t stream);
