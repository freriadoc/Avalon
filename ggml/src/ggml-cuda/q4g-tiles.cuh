#pragma once
#include "common.cuh"
// GGML_CUDA_Q4G_TILES (default 1; 0: off; NVIDIA from Ampere on, one card; Muse Glimmer INT4 as Q4_G): a dense Q4_G weight of 16
// to 262,144 rows (an LM head included; a multiple of 16; K a multiple of 512) whose blocks all hold an fp16 pair {scale, offset}, what the INT4
// checkpoints of a model trained with a scale a token are made of, gives the place of its rows to its tiles of 16 rows with
// that pair as heads (2112 bytes for 16 rows and 256 columns instead of 2176; the rows come back bit for bit), at its first
// product, never under a graph capture (then it keeps its rows). Any other Q4_G weight keeps its rows and today's products.
// Readers: the products of 1 to 16 tokens by vtiles.cuh's kernels (Q, K, V and the gate in one launch, gate and up with the
// GLU in one launch, a bias or residual added); MMQ by a loader of tiles (mmq-load-tiles.cuh). Both with INT8 activations
// at one scale a token, the row's largest value / 127 rounded to fp16, as these models were trained and as QEngine does
// (scales of 32 columns, the q8_1 of MMQ and of today's other products: 0.9 ms a step longer, 3090, 16 rows).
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
// a prompt's product, 65 tokens and more (vchunk.cuh): whether the kernel on tiles takes T tokens by a weight of these sizes. GGML_CUDA_Q4G_CHUNK=0: never (MMQ)
bool ggml_cuda_q4g_tiles_chunk(const ggml_tensor * w, int64_t T);
// the SwiGLU of gate x src1 and up x src1 at such a T in one launch, fp32 rows; rows_only (its only readers are products by weights in tiles): bf16 rows in their place.
// false: not this shape (nothing done)
bool ggml_cuda_q4g_tiles_chunk_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu, bool rows_only);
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
// (nothing done). glu_rows: the GLU's tensor if its only readers are products by weights in tiles: the kernel may then write its INT8
// rows, kept in the context for them, and not the tensor
bool ggml_cuda_q4g_tiles_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, float * const * dst, const int64_t * ld,
        int n, const ggml_tensor * src1, bool glu, const float * bias, int64_t ldb, const ggml_tensor * glu_rows = nullptr);
// n (2 to 4) products of src1 (at most ggml_cuda_q4g_tiles_tmax() tokens) in one launch, as the bf16 raw rows an attention in one launch reads: product m at
// raw + at[m] of each token, ld values from a token to the next; perm[m]: the RoPE pairs (2 j, 2 j + 1) of its heads of 128 at (j, 64 + j). false: nothing done
bool ggml_cuda_q4g_tiles_mul_raw(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, int n, const ggml_tensor * src1, void * raw, const int * at,
        const bool * perm, int64_t ld);
bool ggml_cuda_q4g_tiles_check();
// In one launch for 1 to 16 tokens: res = rms_norm(y) * wpost + add, h = rms_norm(res) * wpre, and h's INT8 rows, kept in the
// context for the products of h that come next (ggml_cuda_q4g_tiles_mul), the values and their order those of the launches it
// replaces. next: the first weight h is multiplied by. rows_only: h itself is not written (its readers take the INT8 rows). false: not this shape (nothing done). GGML_CUDA_Q4G_RESIDUAL=0: never
bool ggml_cuda_q4g_tiles_residual(ggml_backend_cuda_context & ctx, const ggml_tensor * norm1, const ggml_tensor * mul1, ggml_tensor * res,
        const ggml_tensor * norm2, ggml_tensor * h, const ggml_tensor * const * nexts, int n_next, bool rows_only);
// The same after a DFlash2 convolution (GGML_OP_DFLASH_CONV): res = conv + add, h = rms_norm(res) * wpre and h's INT8 rows; res and norm nullptr:
// h is conv itself, with its INT8 rows. GGML_CUDA_Q4G_CONV=0: never
bool ggml_cuda_q4g_tiles_conv(ggml_backend_cuda_context & ctx, const ggml_tensor * conv, ggml_tensor * res, const ggml_tensor * norm, ggml_tensor * h,
        const ggml_tensor * next, bool rows_only);
// The buffer of the INT8 rows for another writer than ggml_cuda_q4g_tiles_residual (GGML_OP_WIN_ATTN): T rows of K columns and their scales as vt_quant_row
// writes them. The writer sets ctx.q4g_act to the tensor once they are launched
bool ggml_cuda_q4g_tiles_act(ggml_backend_cuda_context & ctx, int64_t K, int64_t T, int8_t ** q, float ** xs, int * ldt);
// y, a prompt's product that the residual launch alone reads, comes next: its rows may be written in bf16 (ctx.q4g_half), half the bytes left in the L2 and read back.
// _restore: rows the residual did not take, back in fp32
bool ggml_cuda_q4g_half_plan(ggml_backend_cuda_context & ctx, const ggml_tensor * y);
// sigmoid(g) x and the INT8 rows of the product by next that reads it in one launch; rows_only: nobody reads the fp32 rows. GGML_CUDA_Q4G_GATED=0: apart
bool ggml_cuda_q4g_tiles_gated(ggml_backend_cuda_context & ctx, const ggml_tensor * sig, ggml_tensor * mul, const ggml_tensor * next, bool rows_only);
bool ggml_cuda_q4g_pack4();   // NVIDIA
void ggml_cuda_q4g_half_restore(ggml_backend_cuda_context & ctx);
// The INT8 rows of cat, n matrices of as many columns side by side, from the matrices: cat itself is not written (every reader a product by a weight in
// tiles). GGML_CUDA_Q4G_PARTS=0: never
bool ggml_cuda_q4g_tiles_parts(ggml_backend_cuda_context & ctx, const ggml_tensor * const * x, int n, const ggml_tensor * cat);
void ggml_cuda_q4g_tiles_residual_prepare(ggml_backend_cuda_context & ctx);   // before each graph
