#pragma once

#include "common.cuh"

// GGML_CUDA_HEAD_TILES (on by default on NVIDIA, Ampere or later; =0 off): the LM head (a large 2D q6_K weight) rewritten in
// place as tiles of 16 rows in the order of the int8 MMA fragment when the model is loaded (head-tiles.cu).
// prepare: called by llama once the model is loaded, for a head that is not tied to the token embeddings.
// mul_mat: true when the product was done on the tiles. placed: the memory of t (the tensor or a view of it) holds tiles.
// get: the host reads q6_K rows out of the tiles (false: not in tiles). guard: aborts if t's memory holds tiles (a reader
// that was not given the rows). release: a buffer goes away
bool ggml_cuda_head_tiles_prepare(const ggml_tensor * w, int device);
bool ggml_cuda_head_tiles_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// GGML_CUDA_HEAD_SCREEN: the product cgraph->nodes[i] of a head in tiles and the greedy choices of all its rows, through the high
// bits of its tiles (a screen, then its best rows computed on all their bits). The number of nodes covered after i, 0: not done
int ggml_cuda_head_tiles_choose(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
bool ggml_cuda_head_tiles_placed(const ggml_tensor * t);
bool ggml_cuda_head_tiles_get(const ggml_tensor * t, void * data, size_t offset, size_t size);
void ggml_cuda_head_tiles_guard(const ggml_tensor * t, const char * who);
void ggml_cuda_head_tiles_release(const void * base, size_t size);
// counts the weights put in tiles: a backend context whose captured graphs are older captures them again
uint64_t ggml_cuda_head_tiles_epoch();

// w for a reader of a graph that knows q6_K rows only: w itself, or its rows written in the pool by a kernel on the stream
// (the whole weight: ~0.4 GiB for a 248320 x 2048 head), for the life of this object
struct ggml_cuda_head_tiles_plain {
    ggml_cuda_head_tiles_plain(ggml_backend_cuda_context & ctx, const ggml_tensor * w);
    const ggml_tensor * w;
private:
    ggml_cuda_pool_alloc<char> mem;
    ggml_tensor t;
};

// a write by the host in t's memory: the rows back in place for the life of this object, in tiles again after (it synchronizes)
struct ggml_cuda_head_tiles_write {
    explicit ggml_cuda_head_tiles_write(const ggml_tensor * t);
    ~ggml_cuda_head_tiles_write();
private:
    const char * base = nullptr;
};
