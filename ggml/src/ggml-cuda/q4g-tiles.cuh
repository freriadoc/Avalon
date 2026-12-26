#pragma once
#include "common.cuh"
// GGML_CUDA_Q4G_TILES (default 1; 0: off; NVIDIA from Ampere on, one card; Muse Glimmer INT4 as Q4_G): a dense Q4_G weight of 16
// to 262,144 rows (an LM head included; a multiple of 16; K a multiple of 512) whose blocks all hold an fp16 pair {scale, offset}, what the INT4
// checkpoints of a model trained with a scale a token are made of, gives the place of its rows to its tiles of 16 rows with
// that pair as heads (2112 bytes for 16 rows and 256 columns instead of 2176; the rows come back bit for bit), at its first
// product, never under a graph capture (then it keeps its rows). Any other Q4_G weight keeps its rows and today's products.
// Readers: the products of 1 to 8 tokens by vtiles.cuh's kernels (Q, K, V and the gate in one launch, gate and up with the
// GLU in one launch, a bias or residual added); MMQ by a loader of tiles (mmq-load-tiles.cuh). Both with INT8 activations
// at one scale a block of 32 columns, llama.cpp's q8_1 (GGML_CUDA_Q4G_TILES_TOK = false; true: one scale a token, as these
// models were trained and as QEngine does: steps 0.07 to 0.35 ms shorter, prefill 1 % slower, perplexity +2.2 % on code).
// Any other shape of product, a view, and any other operation that reads the weight (get_rows of a tied head: all its rows
// at each call): through the rows written back in pool memory. get_tensor, set_tensor (synchronous or not) and copies go through the rows.
// The order of the tiles is the one of QEngine's k_verify_t (MIT, Copyright (c) 2026 Krzysztof Jagus), see vtiles.cuh.
// GGML_CUDA_Q4G_TILES_NW="multi,glu,one,span": warps a tile. GGML_CUDA_Q4G_TILES_CHECK=1 (diagnostic, synchronizes): each product
// again on the rows, the readers of the buffer on the first weights.

// whether a weight of this type and shape is taken
bool ggml_cuda_q4g_tiles_class(ggml_type type, int cc, int64_t ne00, int64_t ne01);
// w is in tiles, written now if it is its first product; false: w keeps its rows
bool ggml_cuda_q4g_tiles_get(ggml_backend_cuda_context & ctx, const ggml_tensor * w);
bool ggml_cuda_q4g_tiles_is(const ggml_tensor * w);
// w kept its rows for good (not fp16 pairs, a capture under way, no memory): today's products and thresholds
bool ggml_cuda_q4g_tiles_refused(const ggml_tensor * w);
// w lies in a weight in tiles without being the whole of it (a view): its readers take ggml_cuda_q4g_tiles_plain
bool ggml_cuda_q4g_tiles_part(const ggml_tensor * w);
void ggml_cuda_q4g_tiles_release(const void * base, size_t size);
// the number of weights placed so far: a captured graph older than the last one is captured again
uint64_t ggml_cuda_q4g_tiles_epoch();
// the buffer's readers and writers. any: t (or the tensor it views) is in tiles; read: its rows, as get_tensor (n_copies > 1: 2d);
// write: the rows in place for the life of the object, the tiles again after
bool ggml_cuda_q4g_tiles_any(const ggml_tensor * t);
void ggml_cuda_q4g_tiles_read(const ggml_tensor * t, void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
struct ggml_cuda_q4g_tiles_write {
    explicit ggml_cuda_q4g_tiles_write(const ggml_tensor * t);
    ~ggml_cuda_q4g_tiles_write();
    ggml_cuda_q4g_tiles_write(const ggml_cuda_q4g_tiles_write &) = delete;
private:
    const ggml_tensor * b;
};
int  ggml_cuda_q4g_tiles_tmax();
// w for a reader of rows: w itself, or its rows written back in the pool for the life of this object (w in tiles, or a view
// of a weight in tiles)
struct ggml_cuda_q4g_tiles_plain {
    ggml_cuda_q4g_tiles_plain(ggml_backend_cuda_context & ctx, const ggml_tensor * w);
    ~ggml_cuda_q4g_tiles_plain();
    ggml_cuda_q4g_tiles_plain(const ggml_cuda_q4g_tiles_plain &) = delete;
    const ggml_tensor * w;
private:
    ggml_cuda_pool_alloc<char> mem;
    ggml_tensor t;
};
// n (1 to 4) products of src1 (T tokens) by weights in tiles in one launch; glu: w[0] the gate, w[1] the up, one output
// silu(gate) * up in dst[0]. bias: rows added to dst[0] (ldb floats apart, 0: one row), or nullptr. false: not this shape
// (nothing done)
bool ggml_cuda_q4g_tiles_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, float * const * dst, const int64_t * ld,
        int n, const ggml_tensor * src1, bool glu, const float * bias, int64_t ldb);
bool ggml_cuda_q4g_tiles_check();
// The scale of the INT8 activations: one a token (true: what these models were trained with, QEngine's) or one a block of 32
// columns (false: llama.cpp's q8_1). The kernels, the residual and the MMQ loader have both
constexpr bool GGML_CUDA_Q4G_TILES_TOK = false;
static inline bool ggml_cuda_q4g_tiles_tok() { return GGML_CUDA_Q4G_TILES_TOK; }
// In one launch for 1 to 8 tokens: res = rms_norm(y) * wpost + add, h = rms_norm(res) * wpre, and h's INT8 rows, kept in the
// context for the products of h that come next (ggml_cuda_q4g_tiles_mul), the values and their order those of the launches it
// replaces. next: the first weight h is multiplied by. false: not this shape (nothing done). GGML_CUDA_Q4G_RESIDUAL=0: never
bool ggml_cuda_q4g_tiles_residual(ggml_backend_cuda_context & ctx, const ggml_tensor * norm1, const ggml_tensor * mul1, ggml_tensor * res,
        const ggml_tensor * norm2, ggml_tensor * h, const ggml_tensor * next);
void ggml_cuda_q4g_tiles_residual_prepare(ggml_backend_cuda_context & ctx);   // before each graph
// the parts of src1 that each take a scale of their own (the equal tensors concatenated into it), 1: the whole row
int  ggml_cuda_q4g_tiles_parts(const ggml_tensor * src1);
// the largest magnitude of each part of each of the T rows of x (ldx floats apart, K columns): peak [row * parts + part]
void ggml_cuda_q4g_tiles_peaks(const float * x, int64_t ldx, int64_t K, int64_t T, int parts, float * peak, cudaStream_t stream);
