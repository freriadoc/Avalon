#pragma once

#include "common.cuh"

// a prompt batch's 2D Q8_0 product on planes (dense-kx.cu, NVIDIA sm_80 and later; ggml_cuda_mul_mat_q, GGML_CUDA_DENSE_KX)

// the slice of the weight's planes taken (once a context); false: no memory
bool   ggml_cuda_dense_kx_ready(ggml_backend_cuda_context & ctx);
// whether rows of K columns fit the slice
bool   ggml_cuda_dense_kx_fits(int64_t K);
// the bytes of the activation's planes
size_t ggml_cuda_dense_kx_act_bytes(int64_t K, int64_t T);
void   ggml_cuda_dense_kx_quantize(const float * x, int64_t s01, char * planes, int64_t K, int64_t T, cudaStream_t stream);
// tiles: x is a hyper-connection down matrix in tiles (hc-tiles.cuh), its rows contiguous
void   ggml_cuda_dense_kx(ggml_backend_cuda_context & ctx, const char * x, int64_t row_blocks, const char * planes, float * dst,
        int64_t K, int64_t rows, int64_t T, int64_t dst_ld, cudaStream_t stream, bool tiles = false);
// whether the producer of mm's activation writes planes for it (mmq.cu, GGML_CUDA_DENSE_KX_IMG)
bool   ggml_cuda_dense_kx_image_ok(ggml_backend_cuda_context & ctx, const ggml_tensor * mm);
// the leading dimension of the planes' scales for T tokens
int64_t ggml_cuda_dense_kx_act_ld(int64_t T);
