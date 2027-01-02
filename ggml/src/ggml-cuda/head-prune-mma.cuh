#pragma once

#include "common.cuh"

// The 2-bit screen of a Q8_0 head in planes on the FP16 tensor cores, rows of 2048 (hp_tiled); GGML_CUDA_HEAD_PRUNE_MMA=0: hp_score2
constexpr int HP_MMA_COLS = 16;
bool   hp_score_mma_arch(int device);
bool   hp_score_mma_on();
size_t hp_score_mma_scratch(int n_in);
// the scores of T <= HP_MMA_COLS tokens, activations x (rows of ldx floats): what hp_score2 writes
void   hp_score_mma(const void * w, int n_in, int n_rows, const float * x, int64_t ldx, int T, void * scratch, void * cand, unsigned * gmax, float * out,
        int stride_col_dst, cudaStream_t stream);
