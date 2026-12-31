#pragma once

#include "common.cuh"

// The hyper-connection boundary of a verification window (up to 8 tokens) on the FP16 tensor cores, over the Q8_0 weights in
// tiles (hc-tiles.cu, after QEngine). GGML_CUDA_HC_TILES: 0 off (the weights keep their rows), n: these kernels from windows of
// n tokens on (at least 2; the default is in ggml_cuda_hc_tiles_min). The tiles take the place of the down and up matrices: the
// same bytes in another order, read by every reader below. NVIDIA from Ampere on; 4 streams, n_embd 2048 / rank 256
// (Qwen4-35B-A3B) or 2560 / 320 (Qwen3.8-Flash-Next).
struct ggml_cuda_hc_tiles_args {
    const float * residual = nullptr;      // [T][4][n_embd]
    const float * block = nullptr;         // [T][n_embd] the block output, or nullptr: computed here from the reduction
    // the weighted reduction of the routed experts plus the gated shared expert (qwen4_hc_reduction)
    const float * experts = nullptr, * expert_scale = nullptr, * weights = nullptr, * sh = nullptr, * sh_logit = nullptr;
    int n_used = 0;
    const float * inject = nullptr;        // [T][4] the previous inject
    const float * gamma = nullptr;         // [4][n_embd]
    float s1 = 0, b1 = 0, s2 = 0, b2 = 0, eps = 0;   // combine: sigmoid(inject s1 + b1) s2 + b2
    float lo_s = 0, lo_b = 0, pre_scale = 0;         // lo = silu(z lo_s + lo_b); mixed = pre_scale sum
    const ggml_tensor * w_inject = nullptr /* none: the last mixer, inject_out too */, * w_down = nullptr, * w_up = nullptr;
    float * res_out = nullptr, * inject_out = nullptr, * mixed = nullptr;
    void * mixed_q8_1 = nullptr;           // block_q8_1, or nullptr
    int T = 0, n_embd = 0, hc = 0;
    const char * pf = nullptr; size_t pfb = 0;   // the next product's weights, to the L2 at the end
};

// smallest window taken, 0: off
static constexpr int GGML_CUDA_WAIT_SLOTS = 32;
int ggml_cuda_wait_slot(const ggml_backend_cuda_context * ctx);   // hc-tiles.cu
int ggml_cuda_hc_tiles_min();

// whether the copies of these weights exist and the kernels take this window
bool ggml_cuda_hc_tiles_ready(int device, const ggml_cuda_hc_tiles_args & a);
void ggml_cuda_hc_tiles_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_tiles_args & a);

// the tiles: a weight noted when its buffer is allocated, the VRAM they add (the inject matrices' tiles) taken before the MoE cache reads the free memory, written before the first graph (never inside a capture), freed
// with the weights' buffer. weight_bytes: what a weight adds, for --fit
size_t ggml_cuda_hc_tiles_weight_bytes(const ggml_tensor * t, int device);
void   ggml_cuda_hc_tiles_note(const ggml_tensor * t, const void * buffer, int device);
void   ggml_cuda_hc_tiles_reserve(int device);
void   ggml_cuda_hc_tiles_prepare(int device, cudaStream_t stream);
void   ggml_cuda_hc_tiles_release(const void * buffer);

// ---- the readers of a matrix whose rows gave their place to its tiles

// 0: t is in its own format (or a view), 1: a down matrix in tiles, 2: an up matrix
int ggml_cuda_hc_tiles_kind(const ggml_tensor * t);   // 4: a dense matrix with a scale per 128 columns, that only hc-tiles.cu reads
// t, or the matrix it is a view of
bool ggml_cuda_hc_tiles_any(const ggml_tensor * t);
// the tile of the inject matrix w_inject beside the down matrix w_down in tiles; nullptr: none, or another inject
const void * ggml_cuda_hc_tiles_inject(const ggml_tensor * w_down, const ggml_tensor * w_inject);

// w for a reader that knows its own format only: w itself, or its Q8_0 rows written back in the pool by a kernel on the
// stream (~5 us), for the life of this object
struct ggml_cuda_hc_tiles_plain {
    ggml_cuda_hc_tiles_plain(ggml_backend_cuda_context & ctx, const ggml_tensor * w);
    const ggml_tensor * w;
private:
    ggml_cuda_pool_alloc<char> mem;
    ggml_tensor t;
};
// w's rows as FP16 values, the conversion of cuBLAS's path (w: kind != 0)
void ggml_cuda_hc_tiles_to_f16(const ggml_tensor * w, half * out, cudaStream_t stream);

// the host's accesses (they synchronize). read: bytes of the rows of t; open: t's matrix back in rows, close: in tiles again
void ggml_cuda_hc_tiles_read(const ggml_tensor * t, void * data, size_t offset, size_t size, size_t n_copies, size_t stride_t, size_t stride_data);
void ggml_cuda_hc_tiles_open(const ggml_tensor * t);
void ggml_cuda_hc_tiles_close(const ggml_tensor * t);
bool ggml_cuda_hc_tiles_tracks(const ggml_tensor * t);   // ggml_cuda_hc_tiles_any, or an inject matrix that has its tile
struct ggml_cuda_hc_tiles_write {   // around a write of t's bytes
    explicit ggml_cuda_hc_tiles_write(const ggml_tensor * t) : t(ggml_cuda_hc_tiles_tracks(t) ? t : nullptr) { if (this->t) { ggml_cuda_hc_tiles_open(t); } }
    ~ggml_cuda_hc_tiles_write() { if (t) { ggml_cuda_hc_tiles_close(t); } }
    const ggml_tensor * t;
};

// ---- dense Q8_0 matrices in the same tiles (GGML_CUDA_DENSE_TILES: 0 off, 1 the linear attentions' in-projections, 2 the attentions' out-projections)
int  ggml_cuda_dense_tiles_on();
// a prompt's product (more tokens than HCT_MAX_T), dense-prompt.cu. GGML_CUDA_DENSE_PROMPT=0: off
bool ggml_cuda_dense_prompt(ggml_backend_cuda_context & ctx, const uint4 * q, const void * s, int K, int N, const float * x, int ldx, float * y, int ldy, int m, const ggml_tensor * scratch);
inline size_t ggml_cuda_dense_prompt_codes(int64_t K, int64_t m) { return GGML_PAD((size_t) m*K, 256); }   // then a float per 128 columns of each token
inline size_t ggml_cuda_dense_prompt_bytes(int64_t K, int64_t m) { return ggml_cuda_dense_prompt_codes(K, m) + (size_t) m*(K/128)*sizeof(float); }
bool ggml_cuda_dense_prompt_ok(int device, int64_t K, int64_t N);
bool ggml_cuda_dense_prompt_takes(int device, const ggml_tensor * mm);   // before the tiles exist too: no image of its activation
bool ggml_cuda_dense_tiles_noted(const ggml_tensor * w);   // w (or what it is a view of) will be in these tiles, or is: for graph_optimize, before the first graph
// dst = w x for 1 to 8 tokens; false: not a dense matrix in tiles, or not this product
// the product mm would be served by the tiles
bool ggml_cuda_dense_tiles_ready(const ggml_backend_cuda_context & ctx, const ggml_tensor * mm);
const char * ggml_cuda_dense_tiles_codes(const ggml_backend_cuda_context & ctx, const ggml_tensor * w, size_t & bytes);   // its codes, nullptr when not in tiles
bool ggml_cuda_dense_tiles_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * dst);
bool ggml_cuda_dense_tiles_mul_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, ggml_tensor * const * dst, int n, const ggml_tensor * x);
// a linear attention's four products of one activation, the causal convolution (silu, its state's slots written too) and the gates, in one launch
struct ggml_cuda_dense_tiles_gdn_args {
    const ggml_tensor * qkv, * z, * alpha, * beta;             // the products' nodes; qkv's own output is not written
    const float * state; const int32_t * ids; int64_t state_row; const float * w; float * out;
    int n_slots; float * slot[16]; int tail_col[16];
    const float * dt, * a; float * g, * beta_out;
};
bool ggml_cuda_dense_tiles_gdn(ggml_backend_cuda_context & ctx, const ggml_cuda_dense_tiles_gdn_args & a);

// Line j (0 - 15) of tile r of a matrix in tiles: n_rows rows (a multiple of 16) of nb blocks of 32 codes, the codes
// [r][block][32] uint4 then the scales [r][block][16]. codes(i, p): the codes 2p and 2p + 1 of block i (p 0 - 15) in the
// low half of the word; a block's sixteen pairs are in four neighbouring uint4 (q4)
struct ggml_cuda_hc_tile_line {
    const uint4 * q; const half * s; int sh;
    __device__ __forceinline__ ggml_cuda_hc_tile_line(const void * base, const int n_rows, const int nb, const int r, const int j) :
        q((const uint4 *) base + (size_t) r*nb*32 + (j & 7)*4),
        s((const half *) ((const char *) base + (size_t) n_rows*nb*32) + (size_t) r*nb*16 + j), sh((j >> 3)*16) {}
    __device__ __forceinline__ float scale(const int i) const { return __half2float(s[(size_t) i*16]); }
    __device__ __forceinline__ uint32_t codes(const int i, const int p) const {
        return ((const uint32_t *) &q[(size_t) i*32 + (p & 3)])[p >> 2] >> sh;
    }
    // block i's 32 codes as eight words, in order, for this line (j < 8) and for line j + 8, whose codes share its words
    __device__ __forceinline__ void block2(const int i, uint32_t (& lo)[8], uint32_t (& hi)[8]) const {
        uint32_t v[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint4 x = q[(size_t) i*32 + t];
            v[t][0] = x.x; v[t][1] = x.y; v[t][2] = x.z; v[t][3] = x.w;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t a = v[(2*k) & 3][k >> 1], b = v[(2*k + 1) & 3][k >> 1];
            lo[k] = (a & 0xffffu) | (b << 16);
            hi[k] = (a >> 16) | (b & 0xffff0000u);
        }
    }
    // block i's 32 codes as eight words, in order
    __device__ __forceinline__ void block(const int i, uint32_t (& u)[8]) const {
        uint32_t v[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint4 x = q[(size_t) i*32 + t];
            v[t][0] = x.x; v[t][1] = x.y; v[t][2] = x.z; v[t][3] = x.w;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t a = v[(2*k) & 3][k >> 1] >> sh, b = v[(2*k + 1) & 3][k >> 1] >> sh;
            u[k] = (a & 0xffffu) | (b << 16);
        }
    }
};
