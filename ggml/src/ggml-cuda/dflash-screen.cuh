#pragma once
#include "common.cuh"
// The head of DFlash2's drafts behind a screen (NVIDIA, from Ampere on), as QEngine's: a place only needs its best 16 tokens, so a product of rank 768 scores the
// vocabulary and the best tokens of a place (GGML_CUDA_DRAFT_SCREEN_PICK) get their exact logits. The draft's file brings the basis, src[2] of the head's MUL_MAT;
// the head in that basis is computed at the first pass. GGML_CUDA_DRAFT_SCREEN=0: the whole head
// match: node i is such a MUL_MAT, read by a TOP_K of at most 16; mul: the scores in dst; top_k: the ids, and their exact logits in the scores' place
bool ggml_cuda_screen_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_screen_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_screen_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_screen_free(void * screen);   // ggml_backend_cuda_context::screen
// The verification's head (NVIDIA from Ampere on, Muse Glimmer's 6,656 columns, Q4_G in tiles) when the samplers want each row's best token only: the codes of its tiles
// lie in two planes, their two high bits then their two low ones, as many bytes as before. The high plane alone (half the bytes) scores the vocabulary, the best tokens of a
// row (128 and those as near) get their exact logits from both planes. On 51,366 positions of varied texts the best token was never beyond the 47th of the high plane.
// GGML_CUDA_HEAD_PLANES: 0 off, 1 on (default), more: how many tokens a row
bool ggml_cuda_head_planes_is(const ggml_tensor * w);
bool ggml_cuda_head_planes_make(ggml_backend_cuda_context & ctx, const ggml_tensor * w);
void ggml_cuda_head_planes_split(const uint4 * tiles, uint4 * planes, int n, cudaStream_t stream);
void ggml_cuda_head_planes_join(const uint4 * planes, uint4 * tiles, int n, cudaStream_t stream);
// node i is such a head's MUL_MAT, a softcap and a greedy choice of every row behind it: all of it launched, the nodes covered after i; 0: not that graph
int  ggml_cuda_head_planes_choose(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
// the whole product by a head in planes, any number of rows
void ggml_cuda_head_planes_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * src1, ggml_tensor * dst);
// the best rows of n (<= 32) score rows z of N tokens, all of the wanted ones and those as near: list [n][GGML_CUDA_PICK_LD], count [n]. gmx: scratch,
// n x GGML_CUDA_PICK_GROUPS. N: a multiple of 64
constexpr int GGML_CUDA_PICK_LD = 1024, GGML_CUDA_PICK_GROUPS = 3880;
void ggml_cuda_pick_lists(const float * z, float * gmx, int N, int n, int most, int * list, int * count, cudaStream_t stream);
