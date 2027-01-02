#include "moe-kf.cuh"
#include "common.cuh"
#include "mmq.cuh"

// each expert's first column tile of width J in the compact MUL_MAT_ID grid (prefix[e]: tiles of the experts before e,
// prefix[n]: all of them), from mm_ids_helper's row bounds; one thread: 512 experts in a few microseconds
static __global__ void k_mmq_tile_prefix(const int32_t * __restrict__ bounds, const int n, const int J, int32_t * __restrict__ prefix) {
    if (threadIdx.x != 0) {
        return;
    }
    int t = 0;
    for (int e = 0; e < n; ++e) {
        prefix[e] = t;
        t += (bounds[e + 1] - bounds[e] + J - 1) / J;
    }
    prefix[n] = t;
}

void ggml_cuda_mmq_tile_prefix(const int32_t * expert_bounds, int n_experts, int J, int32_t * prefix, cudaStream_t stream) {
    k_mmq_tile_prefix<<<1, 32, 0, stream>>>(expert_bounds, n_experts, J, prefix);
}

// the prefixes of every group of G experts at once (block g: group g; prefix + (2*g + k)*(G + 1) for J[k], k = 0, 1),
// each relative to its group as k_mmq_tile_prefix's of bounds + g*G: the grouped MoE block's launches in one
static __global__ void k_mmq_tile_prefix_groups(const int32_t * __restrict__ bounds, const int G, const int J0, const int J1,
        int32_t * __restrict__ prefix) {
    const int g = blockIdx.x, k = threadIdx.x;
    if (k > 1) {
        return;
    }
    const int J = k == 0 ? J0 : J1;
    const int32_t * b = bounds + (int64_t) g*G;
    int32_t * p = prefix + (int64_t) (2*g + k)*(G + 1);
    int t = 0;
    for (int e = 0; e < G; ++e) {
        p[e] = t;
        t += (b[e + 1] - b[e] + J - 1) / J;
    }
    p[G] = t;
}
#include "quantize.cuh"
#include "mmid.cuh"
#include "unary.cuh"
#include "moe-cache.cuh"
#include "moe-f16.cuh"
#include "ggml-backend-impl.h"

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <cstring>
#include "dense-kx.cuh"
#include "head-tiles.cuh"
#include "q4g-tiles.cuh"
#include "hc-tiles.cuh"

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_G:
            mul_mat_q_case<GGML_TYPE_Q4_G, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_q_case<GGML_TYPE_IQ1_M, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_K:
            mul_mat_q_case<GGML_TYPE_IQ3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_K:
            mul_mat_q_case<GGML_TYPE_IQ4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ5_K:
            mul_mat_q_case<GGML_TYPE_IQ5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ6_K:
            mul_mat_q_case<GGML_TYPE_IQ6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_KS:
            mul_mat_q_case<GGML_TYPE_IQ3_KS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_KF4:
            mul_mat_q_case<GGML_TYPE_KF4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
static ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_tensor * src0, const ggml_tensor * dst, const int cc) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();

    ggml_prec prec = prec_env;
    if (prec == GGML_PREC_UNDEFINED) {
        prec = (ggml_prec) ggml_get_op_params_i32(dst, 3);
    }

    // Q4 only for the FP4 types on Blackwell
    GGML_ASSERT(prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4);
    const bool can_use_q4 = (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// The scratch of a MUL_MAT(_ID) node: the expert ids helper's outputs first (fixed sizes), then the
// quantized activation, whose tail (padding read by the kernels) depends on the weight type.
static constexpr size_t mmq_scratch_align = 256;

// a tile of J columns may read up to J - 1 past the end of the quantized activation and of ids_dst (#29953), in loads
// of nthreads ints; every config has J <= 128 and nthreads <= 512 (static_asserts of mmq.cuh): the bounds of both
static constexpr int    mmq_J_bound       = 128;
static constexpr size_t mmq_src1_tail     = GGML_PAD(mmq_J_bound*sizeof(block_q8_1_mmq), 512*sizeof(int));

struct mmq_scratch_layout {
    size_t ids_src1      = 0;
    size_t ids_dst       = 0;
    size_t expert_bounds = 0;
    size_t src1_q8_1     = 0;
    size_t size          = 0;
};

static mmq_scratch_layout mmq_scratch_get_layout(const ggml_tensor * dst, int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr;

    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const bool    fallback    = src0->ne[1] % 128 != 0;
    // MUL_MAT_ID: the tokens are src1->ne[2] (#29941: J_max of the tokens, not of the experts per token)
    const int64_t j_max       = mmq_J_bound;
    const size_t  q8_1_tail   = mmq_src1_tail;

    mmq_scratch_layout l;
    size_t off = 0;
    if (ids) {
        const int64_t ne_get_rows = src1->ne[2] * ids->ne[0];
        l.ids_src1      = off; off += GGML_PAD(ne_get_rows*sizeof(int32_t), mmq_scratch_align);
        l.ids_dst       = off; off += GGML_PAD((ne_get_rows + j_max - 1)*sizeof(int32_t), mmq_scratch_align); // read up to J - 1 past the end (#29953)
        l.expert_bounds = off; off += GGML_PAD((src0->ne[2] + 1)*sizeof(int32_t), mmq_scratch_align);
        l.src1_q8_1     = off; off += ne_get_rows*ne10_padded * sizeof(block_q8_1_mmq)/QK8_1_MMQ + q8_1_tail;
    } else {
        l.src1_q8_1     = off;
        off += src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1_mmq)/QK8_1_MMQ + q8_1_tail;
    }
    l.size = off;
    return l;
}

bool ggml_cuda_moe_f16_applies(int cc, const ggml_tensor * wg, const ggml_tensor * wd);
size_t ggml_cuda_moe_f16_bytes(int64_t n_tok, int64_t rows, int64_t n_expert, int64_t n_embd, int64_t n_ff);
int64_t ggml_cuda_moe_f16_h_rows(int64_t n_tok, int64_t rows);
void ggml_cuda_elided_rescue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);   // ggml-cuda.cu
bool ggml_cuda_elided_rescued(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * node);
int ggml_cuda_moe_f16_down_passes();
void ggml_cuda_moe_f16_pass_rows(int32_t * idx, int64_t rows, const int32_t * starts, int n_starts, cudaStream_t stream);
void ggml_cuda_moe_f16_combine_part(float * const * pieces, const int64_t * piece_rows, const float * w, const int32_t * inv, int64_t lo,
        int64_t hi, bool first, int64_t n_tok, int n_used, int64_t n, float * out, int64_t out_stride, cudaStream_t stream);
void ggml_cuda_moe_f16_combine(float * const * pieces, const int64_t * piece_rows, const float * w, int64_t n_tok, int n_used, int64_t n,
        float * out, int64_t out_stride, cudaStream_t stream);
int ggml_cuda_moe_f16_single_applies(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        const uint64_t * xtab, bool scratch_reuse, size_t buf_bytes, cudaStream_t stream);
void ggml_cuda_moe_f16_single(ggml_cuda_pool & pool, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const uint64_t * xtab, const int32_t * ids_dst, const int32_t * expert_bounds, ggml_tensor * dst, char * buf, size_t buf_bytes,
        bool verify, cudaStream_t stream);

// GGML_CUDA_MOE_DOWN_ROWS=0: the summed down adds into the tokens' rows (atomic)
static bool ggml_cuda_moe_down_rows_on() {
    static const bool on = !getenv("GGML_CUDA_MOE_DOWN_ROWS") || atoi(getenv("GGML_CUDA_MOE_DOWN_ROWS")) != 0;
    return on;
}

// the bytes of a summed down's separate rows, 0 when the block does not take them: the down of a gate / up / SwiGLU
// block of a prompt batch on the FP16 kernels
// rows_off: the same block whether its rows are computed apart or not (GGML_CUDA_MOE_DOWN_ROWS=0)
static size_t ggml_cuda_moe_down_rows_bytes(const ggml_tensor * down, int cc, bool rows_off = false) {
    if ((!rows_off && !ggml_cuda_moe_down_rows_on()) || down->op != GGML_OP_MUL_MAT_ID || !ggml_mul_mat_id_is_sum(down)) {
        return 0;
    }
    const ggml_tensor * glu = down->src[1];
    const ggml_tensor * ids = down->src[2];
    if (!glu || glu->op != GGML_OP_GLU || !ids) {
        return 0;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (!gate || !up || gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || ids->ne[1] < 512 || ids->ne[0] > 16 ||
            !ggml_cuda_moe_f16_applies(cc, gate->src[0], down->src[0])) {
        return 0;
    }
    return (size_t) ids->ne[0]*ids->ne[1]*down->src[0]->ne[1]*sizeof(float);
}

// GGML_CUDA_MOE_OUT_ELIDE (0: off): the gate, up and SwiGLU outputs of such a block, which the FP16 kernels never write,
// are not allocated (GGML_TENSOR_FLAG_ELIDED, set by graph_optimize) when the rows do not need their memory: as FP16
// (GGML_CUDA_MOE_DOWN_ROWS16=1), held by gate's scratch and down's alone, or not computed apart at all
// (GGML_CUDA_MOE_DOWN_ROWS=0: added in place, atomic)
bool ggml_cuda_moe_block_outputs_elided(const ggml_tensor * down, int cc) {
    static const bool on = !getenv("GGML_CUDA_MOE_OUT_ELIDE") || atoi(getenv("GGML_CUDA_MOE_OUT_ELIDE")) != 0;
    return on && (ggml_cuda_moe_f16_rows16() || !ggml_cuda_moe_down_rows_on()) && ggml_cuda_moe_down_rows_bytes(down, cc, true) > 0;
}

// what gate's scratch must hold for them, 0 when `down` is not such a down of `gate`'s block: the FP16 kernels' buffers
// in the place of gate's quantized activation, then the rows that the gate, up and SwiGLU outputs (never written by
// those kernels) and down's own scratch (not used by them either) do not hold. In gate's scratch and not in a larger
// scratch for down: qwen4exp's prompt graph at 32768 tokens then keeps its 7 029 MiB, against 7 156 to 7 349
size_t ggml_cuda_moe_down_rows_gate_scratch(const ggml_tensor * gate, const ggml_tensor * down, int cc) {
    if (down->op != GGML_OP_MUL_MAT_ID || !down->src[1] || down->src[1]->op != GGML_OP_GLU || down->src[1]->src[0] != gate) {
        return 0;
    }
    const size_t rows_bytes = ggml_cuda_moe_down_rows_bytes(down, cc);
    if (rows_bytes == 0) {
        return 0;
    }
    const ggml_tensor * glu = down->src[1];
    const size_t  row   = (size_t) down->src[0]->ne[1]*(ggml_cuda_moe_f16_rows16() ? sizeof(float)/2 : sizeof(float));
    const int64_t rows  = (int64_t) (rows_bytes / ((size_t) down->src[0]->ne[1]*sizeof(float)));
    const int64_t n_tok = down->src[2]->ne[1];
    const int64_t held  = (ggml_cuda_moe_block_outputs_elided(down, cc) ? 0 :
        (int64_t) (ggml_nbytes(glu->src[0]) / row) + (int64_t) (ggml_nbytes(glu->src[1]) / row) + (int64_t) (ggml_nbytes(glu) / row)) +
        (int64_t) (mmq_scratch_get_layout(down, cc).size / row);
    // in passes (ggml_cuda_moe_f16_down_passes): the rows of a pass, with the margin of half a group of twice the mean
    // size, and each row's index in its pass
    const int     passes = ggml_cuda_moe_f16_down_passes();
    const int64_t cap    = passes > 1 ? std::min<int64_t>(rows, rows / passes + rows / 16 + 1) : rows;
    const size_t  idx    = passes > 1 ? GGML_PAD((size_t) rows*sizeof(int32_t), 64) + 64 : 0;
    return mmq_scratch_get_layout(gate, cc).src1_q8_1 + 64 + ggml_cuda_moe_f16_bytes(n_tok, rows, gate->src[0]->ne[2], gate->src[0]->ne[0], gate->src[0]->ne[1]) + 64 + idx +
        (size_t) std::max<int64_t>(cap - held, 0)*row;
}

bool ggml_cuda_dense_f16_applies(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

size_t ggml_cuda_mmq_scratch_size(const ggml_tensor * dst, int cc, int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY]) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr;

    // the native FP4 path also needs per-row scales: it keeps the pool
    if (ggml_cuda_mmq_get_prec_src1(src0, dst, cc) != GGML_PREC_Q8) {
        return 0;
    }

    // the quantized activation depends on the activation, on the weight type only through the layout of
    // the block scales, and for MUL_MAT_ID on the ids (the activation is scattered to the experts' rows)
    for (int i = 0; i < GGML_CUDA_MMQ_SCRATCH_KEY; i++) {
        key[i] = 0;
    }
    key[0] = (int64_t) (intptr_t) src1;
    key[1] = (int64_t) (intptr_t) ids;
    key[2] = (int64_t) mmq_get_q8_1_ds_layout(src0->type);
    for (int i = 0; i < 4; i++) {
        key[3 + i] = src1->ne[i];
    }
    if (ids) {
        key[7] = ids->ne[0];
        key[8] = ids->ne[1];
        key[9] = src0->ne[2];
    }
    const size_t act = mmq_scratch_get_layout(dst, cc).size;
    // the FP16 product decodes the whole weight into the scratch in place of the quantized activation: one launch
    // instead of slices of rows (the QSA layer's Q of a slice of 3.8k queries, 12288 rows, went by 6 of 2048; RX 7900 XT,
    // a prompt of 19k: its products 330 -> 320 ms, the compute buffer unchanged)
    // That product never quantizes the activation (it reads the F32 rows, and no producer writes an image for it:
    // ggml_cuda_f16_image_kind): its weight alone, where the quantized activation's bytes were reserved and left
    // unwritten (GGML_CUDA_BLOCK_AUDIT, a batch of 22 260 tokens: the 146.7 MiB of the gated delta net's output
    // projection written at 20 %, the 24.5 MiB of the shared expert's at 13 %). A product of the same key that stays
    // on MMQ asks for the activation's bytes itself, and the group takes the largest.
    // GGML_CUDA_DENSE_F16_SCRATCH_ACT=1: both, as before
    if (!ids && ggml_cuda_dense_f16_applies(cc, src0, src1, dst)) {
        static const bool with_act = getenv("GGML_CUDA_DENSE_F16_SCRATCH_ACT") && atoi(getenv("GGML_CUDA_DENSE_F16_SCRATCH_ACT")) != 0;
        const size_t w16 = (size_t) src0->ne[0]*src0->ne[1]*sizeof(half);
        return with_act ? std::max(act, w16) : w16;
    }
    return act;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// GGML_CUDA_MMQ_KSPLIT (NVIDIA, 0: off; 1, the default: as many slices as fill the card; n > 1: at most n): a 2D Q8_0
// product with a long K and few rows (the hyper-connections' down: 8192 x 256) has very few tiles, 2 blocks up to 128
// tokens for the 82 SMs of an RTX 3090. K cut in slices, given to the same kernel as channels, one block per tile and
// slice, then the slices' sums added in their order: the same sums from run to run, in another order than the uncut one
static int64_t mmq_ksplit(const int64_t K, const int64_t ntiles, const int nsm) {
    static const int env = getenv("GGML_CUDA_MMQ_KSPLIT") ? atoi(getenv("GGML_CUDA_MMQ_KSPLIT")) : 1;
    const int mode = env;
    if (mode <= 0 || K < 8192) {
        return 1;
    }
    // mul_mat_q reads 256 values of K an iteration: a slice is a multiple of that (8192: 32 at most, 10240: 40)
    const int64_t n = K % 256 == 0 ? K/256 : 1;
    for (int64_t c = std::min(n, nsm/ntiles); c > 1; --c) {
        if (n % c == 0 && (mode == 1 || c <= mode)) {
            return c;
        }
    }
    return 1;
}
static __global__ void k_mmq_ksplit_sum(const float * __restrict__ part, float * __restrict__ dst, const int64_t n, const int c) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        float s = part[i];
        for (int k = 1; k < c; ++k) {
            s += part[k*n + i];
        }
        dst[i] = s;
    }
}

static int64_t mmq_kx_min() {
    static const int64_t v = getenv("GGML_CUDA_DENSE_KX") ? atoll(getenv("GGML_CUDA_DENSE_KX")) : 4000;
    return v;
}

// GGML_CUDA_DENSE_KX_IMG (on by default, 0: off): whether the producer of mm's activation writes its image as dense-kx.cu's
// planes and not as q8_1 blocks: the tests of ggml_cuda_mul_mat_q for a product that finds its planes in the scratch
// (the same shapes, addresses and bytes; nothing there depends on the activation's own memory)
bool ggml_cuda_dense_kx_image_ok(ggml_backend_cuda_context & ctx, const ggml_tensor * mm) {
    static const bool on = !getenv("GGML_CUDA_DENSE_KX_IMG") || atoi(getenv("GGML_CUDA_DENSE_KX_IMG")) != 0;
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    const int64_t kx_min = mmq_kx_min();
    if (!on || mm->op != GGML_OP_MUL_MAT || kx_min <= 0 || src1->ne[1] < kx_min || src0->type != GGML_TYPE_Q8_0 ||
            !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || smpbo < 100000 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src0->ne[0] % 128 != 0 || src0->ne[0] != src1->ne[0] || src1->ne[0] % MATRIX_ROW_PADDING != 0 ||
            ggml_cuda_mmq_get_prec_src1(src0, mm, cc) != GGML_PREC_Q8) {
        return false;
    }
    int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY];
    const size_t        need      = ggml_cuda_mmq_scratch_size(mm, cc, key);
    const ggml_tensor * scratch_t = mm->src[GGML_SCHED_SCRATCH_SRC];
    if (need == 0 || !scratch_t || !scratch_t->data || ggml_nbytes(scratch_t) < need) {
        return false;
    }
    const char * src1_q8_1 = (const char *) scratch_t->data + mmq_scratch_get_layout(mm, cc).src1_q8_1;
    const size_t nbytes    = src1->ne[1]*src1->ne[0] * sizeof(block_q8_1_mmq)/QK8_1_MMQ + mmq_src1_tail;
    return (uintptr_t) src1_q8_1 % 16 == 0 && src1_q8_1 == (const char *) scratch_t->data && ggml_cuda_dense_kx_fits(src0->ne[0]) &&
        ggml_cuda_dense_kx_act_bytes(src0->ne[0], src1->ne[1]) <= nbytes && ggml_cuda_dense_kx_ready(ctx);
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

size_t ggml_cuda_dense_f16_min_bytes(const ggml_tensor * src0);
void ggml_cuda_dense_f16(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, char * w16, size_t w16_bytes,
        cudaStream_t stream, const void * x16 = nullptr, const ggml_cuda_dense_f16_res * res = nullptr);

// ggml_cuda_mmq_set_glu: the SwiGLU of gate and up that the next MUL_MAT_ID quantizes in place of its src1 (glu, never
// written); consumed by that quantization only
static struct {
    const void  * glu = nullptr;
    const float * gate = nullptr, * up = nullptr;
    int64_t s_gate = 0, s_up = 0;
    bool consumed = false;
} g_mmq_glu;

void ggml_cuda_mmq_set_glu(const void * glu, const float * gate, const float * up, int64_t s_gate, int64_t s_up) {
    g_mmq_glu.glu = glu; g_mmq_glu.gate = gate; g_mmq_glu.up = up; g_mmq_glu.s_gate = s_gate; g_mmq_glu.s_up = s_up;
    g_mmq_glu.consumed = false;
}

bool ggml_cuda_mmq_glu_consumed() {
    const bool c = g_mmq_glu.consumed;
    g_mmq_glu = {};
    return c;
}

// ggml_cuda_mul_mat_q_summed: the routing weights and n_used of the MUL_MAT_ID it runs (nullptr: none)
static const float * g_mmq_sum_w = nullptr;
static int           g_mmq_sum_n_used = 0;

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(src0->type != GGML_TYPE_KF4 || !ggml_cuda_moe_kf_is_tiled(src0->data));
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.
    ggml_cuda_head_tiles_guard(src0, "mul_mat_q");   // GGML_CUDA_HEAD_TILES: a product that did not go through the tiles

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 is a temporary compute buffer, clear any potential padding. Not for the prefetch ring's chunk (its table
    // at src0->data, GGML_SCHED_PREFETCH_RING_MB): its experts sit at the table's addresses, each with its pad
    const uint64_t * ring_table = ggml_cuda_moe_prefill_table(src0->data);
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            !(ring_table && (const void *) ring_table == src0->data)) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            // contiguous, or experts at a step above their bytes (a packed layer's copy): nothing past ggml_nbytes either way
            GGML_ASSERT(ggml_is_contiguously_allocated(src0) ||
                (src0->nb[1] == ggml_row_size(src0->type, src0->ne[0]) && src0->nb[2] >= src0->nb[1]*src0->ne[1] &&
                 src0->nb[3] >= src0->nb[2]*src0->ne[2]));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0, dst, cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    // a dense matrix in tiles with a scale per 128: its rows back (~5 us). Before the scratch is noted as holding this activation
    if (!ids && ggml_cuda_hc_tiles_kind(src0) == 4) {
        const ggml_cuda_hc_tiles_plain w0(ctx, src0);
        ggml_cuda_mul_mat_q(ctx, w0.w, src1, ids, dst);
        return;
    }

    // the scratch the scheduler placed in the compute buffer (GGML_SCHED_SCRATCH_SRC), else pool memory;
    // a node sharing the previous node's scratch and key finds its quantized activation (and ids) there
    int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY] = {0};
    const size_t        scratch_need = ggml_cuda_mmq_scratch_size(dst, cc, key);
    const ggml_tensor * scratch_t    = dst->src[GGML_SCHED_SCRATCH_SRC];
    char * scratch = scratch_need > 0 && scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= scratch_need ?
        (char *) scratch_t->data : nullptr;
    const bool scratch_reuse = scratch && ctx.mmq_scratch_last == scratch_t &&
        memcmp(ctx.mmq_scratch_key, key, sizeof(key)) == 0 && !(ids && ctx.kx_planes == scratch_t);
    if (ids) {
        ctx.kx_planes = nullptr;
    }
    ctx.mmq_scratch_last = scratch ? scratch_t : nullptr;
    memcpy(ctx.mmq_scratch_key, key, sizeof(key));
    const mmq_scratch_layout scratch_l = scratch ? mmq_scratch_get_layout(dst, cc) : mmq_scratch_layout();

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            // On RDNA3 and RDNA4 it is faster to pick the tile size against this value instead of ne12.
            if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) {
                ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            }
        }

        int ntiles_J_best = INT_MAX;

        for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
            const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1);
            if (config.type == GGML_TYPE_COUNT) {
                continue;
            }

            if (mmq_get_nbytes_shared(config, cc) > smpbo) {
                continue;
            }

            const int ntiles_x = (ncols_opt + config.J - 1) / config.J;

            if (ntiles_x < ntiles_J_best) {
                J_best = J;
                nthreads_best = config.nthreads;
                ntiles_J_best = ntiles_x;
            }
        }
    }
    GGML_ASSERT(J_best > 0);

    // GGML_CUDA_Q4G_TILES (q4g-tiles.cuh): a Q4_G weight in tiles, the activations at a scale a block of 32 columns. Up to 16 tokens: the kernel on
    // tiles (those tokens come through mmvq's entries, where the fusions are); more: MMQ's kernel with a loader of tiles
    bool q4g_tiles = false;
    const ggml_cuda_q4g_tiles_plain q4g_rows(ctx, !ids && !ggml_cuda_q4g_tiles_get(ctx, src0) ? src0 : nullptr);   // a view of tiles: its rows
    if (q4g_rows.w && q4g_rows.w != src0) {
        ggml_cuda_mul_mat_q(ctx, q4g_rows.w, src1, ids, dst);
        return;
    }
    if (!ids && ggml_cuda_q4g_tiles_get(ctx, src0)) {
        const int64_t ld = dst->nb[1] / ts_dst;
        float * d = (float *) dst->data;
        if ((ne11 <= ggml_cuda_q4g_tiles_tmax() || (GGML_CUDA_CC_IS_AMD(cc) && ggml_cuda_q4g_tiles_chunk(src0, ne11))) && ne12 == 1 && ne13 == 1 && ggml_cuda_q4g_tiles_mul(ctx, &src0, &d, &ld, 1, src1, false, nullptr, 0)) {
            ggml_cuda_f16_image_lost(dst, src1);
            ctx.mmq_scratch_last = nullptr;
            ctx.kx_planes = nullptr;
            return;
        }
        GGML_ASSERT(ne02 == 1 && ne03 == 1);
        q4g_tiles = true;
    }

    // RDNA3, a prompt batch against a 2D Q8_0 weight: the FP16 product (dense-f16.cu), its FP16 weight in the scratch in
    // place of the quantized activation, which a next product of the group would then quantize again. Not when the
    // quantized activation is already there: it costs nothing more, and its producer may have written nothing else
    // (the normalized streams of the hyper-connections, ggml_cuda_hc_xn_lazy_ok)
    const int hct = ids ? 0 : ggml_cuda_hc_tiles_kind(src0);   // GGML_CUDA_HC_TILES: a matrix in tiles (0 out of NVIDIA)
    if (!ids && !scratch_reuse && !hct && ggml_cuda_dense_f16_applies(cc, src0, src1, dst)) {
        const size_t w16_min = ggml_cuda_dense_f16_min_bytes(src0);
        const bool   in_scratch = scratch && ggml_nbytes(scratch_t) >= w16_min && (uintptr_t) scratch % 16 == 0;
        ggml_cuda_pool_alloc<char> w16_pool(ctx.pool());
        const size_t w16_bytes = in_scratch ? ggml_nbytes(scratch_t) : (size_t) ne01*ne00*sizeof(half);
        char * w16 = in_scratch ? scratch : w16_pool.alloc(w16_bytes);
        ctx.mmq_scratch_last = nullptr;
        ggml_cuda_dense_f16(src0, src1, dst, w16, w16_bytes, stream);
        return;
    }

    if (!ids) {
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block +
            mmq_src1_tail;
        ggml_cuda_pool_alloc<char> src1_q8_1_pool(ctx.pool());
        char * src1_q8_1 = scratch ? scratch + scratch_l.src1_q8_1 : src1_q8_1_pool.alloc(nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11);
        }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        // GGML_CUDA_DENSE_KX=N (NVIDIA sm_80 and later; 4000 by default, 0: off): from N tokens on, a 2D Q8_0 product by dense-kx.cu
        // (the same bits), its activation quantized to planes in the place of the q8_1 blocks (no byte more) and found there by
        // the group's next product; the former kernel when the blocks are already there (a producer's image), when the
        // planes do not fit or without memory for the weight's slice
        static const int64_t kx_min = mmq_kx_min();
        const bool planes_there = scratch_reuse && ctx.kx_planes == scratch_t;
        // the planes written by the activation's producer (GGML_CUDA_DENSE_KX_IMG, ggml_cuda_dense_kx_image_ok): nothing read of src1
        const bool kx = kx_min > 0 && ne11 >= kx_min && (!scratch_reuse || planes_there) && src0->type == GGML_TYPE_Q8_0 && !use_native_fp4 &&
            GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && smpbo >= 100000 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            ne00 % 128 == 0 && ne00 == ne10 && ne00 == ne10_padded && (uintptr_t) src1_q8_1 % 16 == 0 &&
            (planes_there || ((uintptr_t) src1_d % 16 == 0 && src1->nb[1] % 16 == 0)) &&
            ggml_cuda_dense_kx_fits(ne00) && ggml_cuda_dense_kx_act_bytes(ne00, ne11) <= nbytes_src1_q8_1 &&
            ggml_cuda_dense_kx_ready(ctx);
        if (kx) {
            if (!planes_there) {
                ggml_cuda_f16_image_lost(dst, src1);
                ggml_cuda_dense_kx_quantize(src1_d, src1->nb[1] / ts_src1, src1_q8_1, ne00, ne11, stream);
            }
            ctx.kx_planes = scratch ? scratch_t : nullptr;
            if (hct == 2) {   // an up matrix, whose mix was not fused (ggml_cuda_hc_upmix): its rows back
                const ggml_cuda_hc_tiles_plain w0(ctx, src0);
                ggml_cuda_dense_kx(ctx, (const char *) w0.w->data, s01, src1_q8_1, dst_d, ne00, ne01, ne11, s1, stream);
                return;
            }
            ggml_cuda_dense_kx(ctx, src0_d, s01, src1_q8_1, dst_d, ne00, ne01, ne11, s1, stream, hct == 1);
            return;
        }
        const bool q_reuse = scratch_reuse && !planes_there;   // the q8_1 blocks are there
        if (!q_reuse) {
            ctx.kx_planes = nullptr;
        }
#else
        const bool q_reuse = scratch_reuse;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (!q_reuse) {
            ggml_cuda_f16_image_lost(dst, src1);
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1_d, nullptr, src1_q8_1, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1_d, nullptr, src1_q8_1, src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        // GGML_CUDA_F16_IMAGE_CHECK=1 (diagnostic, synchronizes: with GGML_CUDA_DISABLE_GRAPHS=1): a quantized src1 found
        // in the scratch (left by the group's previous product or written by the producer, ggml_cuda_f16_image_target)
        // compared with a quantization made now
        static const bool img_check = getenv("GGML_CUDA_F16_IMAGE_CHECK") != nullptr;
        if (img_check && q_reuse && !use_native_fp4) {
            const size_t n = nbytes_src1_q8_1 - mmq_src1_tail;
            ggml_cuda_pool_alloc<char> ref(ctx.pool(), nbytes_src1_q8_1);
            quantize_mmq_q8_1_cuda(src1_d, nullptr, ref.get(), src0->type, ne10, src1->nb[1] / ts_src1, src1->nb[2] / ts_src1,
                                   src1->nb[3] / ts_src1, ne10_padded, ne11, ne12, ne13, stream);
            std::vector<uint8_t> a(n), b(n);
            CUDA_CHECK(cudaMemcpyAsync(a.data(), src1_q8_1, n, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(b.data(), ref.get(), n, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            int64_t bad = 0;
            for (size_t k = 0; k < n; k++) {
                bad += a[k] != b[k];
            }
            static int64_t n_checked = 0, n_bad = 0;
            n_checked++; n_bad += bad != 0;
            fprintf(stderr, "Q8_IMAGE_CHECK %s (%s): %lld / %lld bytes differ; products %lld, with differences %lld\n", dst->name,
                    src1->name, (long long) bad, (long long) n, (long long) n_checked, (long long) n_bad);
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1, nullptr, nullptr, dst_d,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ne1, J_best};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int64_t kc = src0->type == GGML_TYPE_Q8_0 && hct != 2 && ne02*ne03*ne12*ne13 == 1 && ne00 == ne10_padded && GGML_CUDA_CC_IS_NVIDIA(cc) &&
                cc >= GGML_CUDA_CC_AMPERE && s1 == ne01 ?
            mmq_ksplit(ne00, ((ne01 + 127)/128) * ((ne11 + J_best - 1)/J_best), ggml_cuda_info().devices[ggml_cuda_get_device()].nsm) : 1;
        if (kc > 1) {
            const int64_t n = ne01*ne11, k = ne00/kc;
            ggml_cuda_pool_alloc<float> part(ctx.pool(), n*kc);
            mmq_args a = args;
            a.dst = part.get();
            a.ncols_x = k;
            a.nchannels_x = a.nchannels_y = kc;
            a.stride_channel_x   = k/ggml_blck_size(src0->type);
            a.stride_channel_y   = ne11*k*sizeof(block_q8_1)/(QK8_1*sizeof(int));
            a.stride_channel_dst = n;
            if (hct) {
                ggml_cuda_mul_mat_q_hct(ctx, a, stream, hct);
            } else {
                ggml_cuda_mul_mat_q_switch_type(ctx, a, stream, prec_src1);
            }
            k_mmq_ksplit_sum<<<(unsigned) std::min<int64_t>((n + 255)/256, 4096), 256, 0, stream>>>(part.get(), dst_d, n, (int) kc);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (q4g_tiles) {
            ggml_cuda_mul_mat_q_q4g_tiles(ctx, args, stream);
            return;
        }
        if (hct) {
            ggml_cuda_mul_mat_q_hct(ctx, args, stream, hct);
            return;
        }
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1_pool(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> ids_dst_pool(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> expert_bounds_pool(ctx.pool());
    int32_t * ids_src1      = scratch ? (int32_t *) (scratch + scratch_l.ids_src1)      : ids_src1_pool.alloc(ne_get_rows);
    int32_t * ids_dst       = scratch ? (int32_t *) (scratch + scratch_l.ids_dst)       : ids_dst_pool.alloc(ne_get_rows + J_best - 1);
    int32_t * expert_bounds = scratch ? (int32_t *) (scratch + scratch_l.expert_bounds) : expert_bounds_pool.alloc(ne02 + 1);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    // a prompt's rows sorted by expert in one pass over the ids (ggml_cuda_mm_ids_sorted, as the grouped block) in place of
    // mm_ids_helper's scan of every token per expert (3090, UD-Q3_K_XL 19k tokens: 410 us, twice a layer); the same tables
    // (GGML_CUDA_MM_IDS_SORTED=N: from N tokens on; 0: never)
    static const int64_t ids_sorted_min = getenv("GGML_CUDA_MM_IDS_SORTED") ? atoll(getenv("GGML_CUDA_MM_IDS_SORTED")) : 4096;
    ggml_cuda_pool_alloc<int32_t> ids_sorted_scratch(ctx.pool());
    if (!scratch_reuse) {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        if (ids_sorted_min > 0 && ne12 >= ids_sorted_min && ne02 <= 4096) {
            ids_sorted_scratch.alloc(ggml_cuda_mm_ids_sorted_scratch((int) ne02, (int) ne12));
            ggml_cuda_mm_ids_sorted((const int32_t *) ids->data, ids_src1, ids_dst, expert_bounds, ids_sorted_scratch.get(),
                (int) ne02, (int) ne12, (int) n_expert_used, si1, stream, (int) ne11, sis1, dedup_bcast);
        } else {
            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1, ids_dst, expert_bounds,
                ne02, ne12, n_expert_used, ne11, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        if (int * counts = ggml_cuda_moe_prefill_counts(src0->name, (int) ne02)) {
            ggml_cuda_moe_count_rows(expert_bounds, counts, (int) ne02, stream);
        }
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block +
        mmq_src1_tail;
    ggml_cuda_pool_alloc<char> src1_q8_1_pool(ctx.pool());
    char * src1_q8_1 = scratch ? scratch + scratch_l.src1_q8_1 : src1_q8_1_pool.alloc(nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used);
    }

    // GGML_CUDA_MOE_F16_SINGLE=1 (RDNA3, moe-f16.cu): a prompt's Q4_K gate or up product on the FP16 matrix
    // cores, its FP16 activation and tiles where the quantized activation goes; _VERIFY=1: MMQ's product, then compared
    const int f16_single = ggml_cuda_moe_f16_single_applies(cc, src0, src1, ids, dst, ring_table, scratch_reuse, nbytes_src1_q8_1, stream);
    const auto f16_single_run = [&]() {
        ctx.mmq_scratch_last = nullptr;   // the scratch no longer holds the quantized activation a next product could reuse
        ggml_cuda_moe_f16_single(ctx.pool(), src0, src1, ids, ring_table, ids_dst, expert_bounds, dst, src1_q8_1, nbytes_src1_q8_1,
            f16_single == 2, stream);
    };
    if (f16_single == 1) {
        f16_single_run();
        return;
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    if (!scratch_reuse) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1_d, ids_src1, src1_q8_1, src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1_d, ids_src1, src1_q8_1, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1, src1_q8_1, src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else if (g_mmq_glu.glu && g_mmq_glu.glu == src1->data && s12 == s11*ne11) {
            // ggml_cuda_mmq_set_glu: the rows' SwiGLU computed here from gate and up (row i01 at i01*s_gate, i01*s_up)
            quantize_mmq_q8_1_rows_glu_cuda(g_mmq_glu.gate, g_mmq_glu.up, ids_src1, src1_q8_1, src0->type, ne10,
                g_mmq_glu.s_gate, g_mmq_glu.s_up, ne10_padded, 0, (int) ne11_flat, (int) ne11_flat, stream);
            g_mmq_glu.consumed = true;
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1, src1_q8_1, src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1, ids_dst, expert_bounds, dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ne12, J_best, ggml_cuda_moe_prefill_table(src0->data)};

    // the grid over the tiles that hold rows (mmq_tile_remap): each expert's first column tile for J_best, from the
    // bounds mm_ids_helper wrote. GGML_CUDA_MMQ_COMPACT=0: every expert times the batch's tiles, as before
    static const bool compact = !getenv("GGML_CUDA_MMQ_COMPACT") || atoi(getenv("GGML_CUDA_MMQ_COMPACT")) != 0;
    ggml_cuda_pool_alloc<int32_t> tile_prefix(ctx.pool());
    mmq_args args_c = args;
    // GGML_CUDA_MMQ_EXPERT_GROUP=G (experiment, the prefill's MoE by groups of experts): the experts in groups of G, one
    // launch each over its experts' rows (the bounds, the addresses and the weights from expert g0 on); the same tiles,
    // the same sums: the result is the ungrouped one bit for bit. The grid of a group is sized for every row (its rows
    // are known on the device only): the tiles past its own exit at once
    static const int expert_group = getenv("GGML_CUDA_MMQ_EXPERT_GROUP") ? atoi(getenv("GGML_CUDA_MMQ_EXPERT_GROUP")) : 0;
    if (compact && expert_group > 0 && expert_group < ne02 && ne02 % expert_group == 0) {
        const int G = expert_group;
        tile_prefix.alloc(G + 1);
        for (int64_t g0 = 0; g0 < ne02; g0 += G) {
            mmq_args a = args;
            a.x             = args.x_experts ? args.x : args.x + g0*src0->nb[2];
            a.x_experts     = args.x_experts ? args.x_experts + g0 : nullptr;
            a.expert_bounds = expert_bounds + g0;
            a.nchannels_x   = G;
            a.nchannels_y   = G;
            ggml_cuda_mmq_tile_prefix(expert_bounds + g0, G, J_best, tile_prefix.get(), stream);
            a.tile_prefix = tile_prefix.get();
            ggml_cuda_mul_mat_q_switch_type(ctx, a, stream, prec_src1);
        }
        if (f16_single == 2) {
            f16_single_run();
        }
        return;
    }
    if (compact) {
        tile_prefix.alloc(ne02 + 1);
        ggml_cuda_mmq_tile_prefix(expert_bounds, (int) ne02, J_best, tile_prefix.get(), stream);
        args_c.tile_prefix = tile_prefix.get();
    }
    if (g_mmq_sum_w) {   // ggml_cuda_mul_mat_q_summed: each row's product, weighted, added into its token's row of dst
        GGML_ASSERT(compact && !use_native_fp4 && g_mmq_sum_n_used == n_expert_used);
        args_c.sum_w      = g_mmq_sum_w;
        args_c.sum_n_used = g_mmq_sum_n_used;
    }

    ggml_cuda_mul_mat_q_switch_type(ctx, args_c, stream, prec_src1);
    if (f16_single == 2) {
        f16_single_run();
    }
}

bool ggml_cuda_mul_mat_q_summed_ok(const ggml_tensor * src0, const ggml_tensor * dst, int cc) {
    static const int expert_group = getenv("GGML_CUDA_MMQ_EXPERT_GROUP") ? atoi(getenv("GGML_CUDA_MMQ_EXPERT_GROUP")) : 0;
    static const bool compact = !getenv("GGML_CUDA_MMQ_COMPACT") || atoi(getenv("GGML_CUDA_MMQ_COMPACT")) != 0;
    bool type_ok = false;
    switch (src0->type) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_KF4: case GGML_TYPE_IQ4_K: case GGML_TYPE_IQ5_K: case GGML_TYPE_IQ6_K:
            type_ok = ggml_cuda_mmq_summed_type(src0->type);
            break;
        default:
            break;
    }
    return type_ok && compact && expert_group == 0 && ggml_cuda_mmq_get_prec_src1(src0, dst, cc) != GGML_PREC_Q4;
}

void ggml_cuda_mul_mat_q_summed(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const float * w, int n_used) {
    g_mmq_sum_w = w;
    g_mmq_sum_n_used = n_used;
    ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
    g_mmq_sum_w = nullptr;
    g_mmq_sum_n_used = 0;
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q4_G:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_KF4:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q4_G || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

// ---------------------------------------------------------------------------------------------------------------------
// GGML_CUDA_MOE_GROUPED=G (experiment, off by default): a prompt's MoE block, gate MUL_MAT_ID, up MUL_MAT_ID, SWIGLU and
// down MUL_MAT_ID, computed by groups of G experts: per group gate, up, their swiglu, the down's activation quantized and
// down, over that group's rows only (the condition of an expert ring smaller than a layer: a group's experts are done
// with once its down is). The rows of every expert are read back to the host once per block (a 2 KB copy and a stream
// synchronization), so that each launch has the grid of its own rows. The same kernels, the same tiles, the same sums,
// the swiglu row by row as unary_gated_op_kernel: the result is the ungrouped one bit for bit.

// out[row] = silu(gate[row]) * up[row] for the compact rows r0 .. r1 - 1 (ids_dst: compact row -> row of the outputs)
static __global__ void k_moe_grouped_swiglu(const float * __restrict__ gate, const float * __restrict__ up, float * __restrict__ out,
        const int32_t * __restrict__ ids_dst, const int r0, const int64_t n, const int64_t sg, const int64_t su, const int64_t so) {
    // the rows along x: a grid's y stops at 65535, and a group of a ubatch of 35k tokens held more rows than that
    const int64_t row = ids_dst[r0 + blockIdx.x];
    for (int64_t j = (int64_t) blockIdx.y*blockDim.x + threadIdx.x; j < n; j += (int64_t) gridDim.y*blockDim.x) {
        const float g = gate[row*sg + j];
        out[row*so + j] = (g / (1.0f + expf(-g))) * up[row*su + j];
    }
}

// ggml_mul_mat_id_sum's down by groups in order on one stream: each token's product in its first group (the lowest
// group of its experts, groups of G experts) is stored, its others added (mmq_args::sum_first), so that the output needs
// no zeroing. A token with two or more experts in that group (they run in one launch: a store could land after the
// other's add) has all of its products added, its row of the output zeroed instead (~28 % of the tokens at 10 experts
// of 512 in groups of 32). By token (a block): its first group (-1: none), the zeroing
static __global__ void k_moe_sum_first_token(const int32_t * __restrict__ ids, const int64_t ids_stride, const int n_used,
        const int G, int * __restrict__ tok_first, float * __restrict__ out, const int64_t out_stride, const int64_t n_embd) {
    __shared__ int g_first;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        int lo = INT_MAX, n_lo = 0;
        for (int s = 0; s < n_used; s++) {
            lo = min(lo, ids[t*ids_stride + s] / G);
        }
        for (int s = 0; s < n_used; s++) {
            n_lo += ids[t*ids_stride + s] / G == lo;
        }
        g_first = n_lo == 1 ? lo : -1;
        tok_first[t] = g_first;
    }
    __syncthreads();
    if (g_first < 0) {
        for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
            out[t*out_stride + i] = 0.0f;
        }
    }
}

// by compact row (the order the tiles read, ids_dst: compact row -> token*n_used + slot): 1, the token's first product
static __global__ void k_moe_sum_first_rows(const int32_t * __restrict__ ids, const int64_t ids_stride, const int n_used,
        const int G, const int32_t * __restrict__ ids_dst, const int * __restrict__ tok_first, uint8_t * __restrict__ first,
        const int64_t rows) {
    const int64_t c = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= rows) {
        return;
    }
    const int idx = ids_dst[c];
    const int t = idx / n_used;
    first[c] = ids[t*ids_stride + idx % n_used] / G == tok_first[t];
}

static int mmq_pick_J(ggml_type type, int64_t ncols_opt, bool fallback, int cc, size_t smpbo, ggml_prec prec_src1,
        bool summed = false) {
    int J_best = 0, ntiles_J_best = INT_MAX;
    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(config, cc, summed) > smpbo) {
            continue;
        }
        const int ntiles_x = (ncols_opt + config.J - 1) / config.J;
        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

// the block's group size: GGML_CUDA_MOE_GROUPED=G, else, when the prompt's experts come through the ring path, 256 on
// NVIDIA (12 Dec., RTX 5090, Qwen4 prefill with MOE_GLU_Q8: +1.5 %) and 32 on HIP
static int moe_grouped_size() {
#if defined(GGML_USE_HIP)
    constexpr int G_ring = 32;
#else
    constexpr int G_ring = 256;
#endif // defined(GGML_USE_HIP)
    static const int G = getenv("GGML_CUDA_MOE_GROUPED") ? atoi(getenv("GGML_CUDA_MOE_GROUPED")) :
                         getenv("GGML_CUDA_MOE_RING_PREFILL") && atoi(getenv("GGML_CUDA_MOE_RING_PREFILL")) > 0 ? G_ring : 0;
    return G;
}

// xe_host: per role (gate, up, down), each expert's address (a packed layer: its stride is no whole number of
// blocks, MMQ then reads the experts by address, as the prefill's in-place reads)
struct moe_grouped_hooks {
    int G = 0;                                     // the group size (0: moe_grouped_size())
    std::function<void(int64_t)> * before = nullptr, * after = nullptr;   // around each group (empty ones too)
    std::function<void()> * synced = nullptr;      // once the stream is synchronized (the rows read back)
    std::vector<int32_t> * bounds = nullptr;       // the rows' bounds by expert, read back (n_expert + 1)
    cudaStream_t * group_stream = nullptr;         // set to the group's stream before before() and after()
    // the prefill ring's CPU share (moe-cache.cu, GGML_CUDA_MOE_RING_CPU): once the bounds are read back and before
    // any group, plan gets them, each row's token x n_used + slot (row_dst, host memory, the rows by expert), the rows
    // where down's passes start (empty: one pass, a row then held at its row_dst; else at its row less its pass's start)
    // and whether the CPU may take experts here (the FP16 kernels, down's FP16 rows kept apart); it plans the ring's
    // copies (xe_host changes: uploaded again after it) and marks the experts the CPU computes (cpu[e] != 0, true when
    // there is one), whose tiles are then not launched. Before the rows lo .. hi - 1 are combined, cpu_rows writes the
    // CPU's rows among them into the pieces (by a kernel on the stream)
    std::function<bool(const std::vector<int32_t> & bounds, const int32_t * row_dst, const std::vector<int32_t> & pass_starts,
        bool split_ok, std::vector<uint8_t> & cpu)> * plan = nullptr;
    std::function<void(float * const * pieces, const int64_t * piece_rows, int64_t lo, int64_t hi, cudaStream_t stream)> * cpu_rows = nullptr;
    // while the bounds are on their way back: called again and again until they are there or it returns false (no more
    // to do), instead of a blocking synchronization (the ring's copies before the routing)
    std::function<bool()> * waiting = nullptr;
    // each FP16 group's GPU time (the ring's measure of its GPU model, once): when set, its n_expert / G pairs of events
    // (created, with timing) recorded around each group's launches, from the end of its copies' wait; an empty group's
    // one after the other
    std::vector<std::array<cudaEvent_t, 2>> * group_ev = nullptr;
};

int ggml_cuda_moe_grouped_streams() {
    static const int n = getenv("GGML_CUDA_MOE_GROUPED_STREAMS") && atoi(getenv("GGML_CUDA_MOE_GROUPED_STREAMS")) == 2 ? 2 : 1;
    return n;
}

static int moe_block_grouped_impl(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_tensor * wg_dev, const ggml_tensor * wu_dev, const ggml_tensor * wd_dev, const std::vector<uint64_t> * xe_host,
        const moe_grouped_hooks * hooks = nullptr);

// moe-f16.cu: the block's products in FP16 on the RDNA3 matrix cores (GGML_CUDA_MOE_F16=1)
void ggml_cuda_moe_f16_begin(char * buf, const float * x, int64_t x_stride, int64_t n_tok, int64_t rows,
        const std::vector<int32_t> & bounds, std::vector<int32_t> & tile_first, cudaStream_t stream,
        const std::vector<uint8_t> * skip, int64_t n_embd, int64_t n_ff);
void ggml_cuda_moe_f16_group(char * buf, int64_t n_tok, int64_t rows, int64_t n_expert, const std::vector<int32_t> & tile_first,
        int64_t e0, int64_t e1, ggml_type type_gu, ggml_type type_d, const uint64_t * xe, size_t row_gu, size_t row_d,
        const int32_t * ids, int n_used, float * down, int64_t down_stride, const float * sum_w, cudaStream_t stream, float * const * down_pieces, const int64_t * down_piece_rows,
        const int32_t * down_piece_ids, int64_t h_row0, int64_t n_embd, int64_t n_ff);

int ggml_cuda_moe_block_grouped(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    return moe_block_grouped_impl(ctx, cgraph, i, nullptr, nullptr, nullptr, nullptr);
}

int ggml_cuda_moe_block_grouped_xe(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int G,
        const std::vector<uint64_t> * xe, std::function<void(int64_t)> * before, std::function<void(int64_t)> * after,
        std::function<void()> * synced, std::vector<int32_t> * bounds, cudaStream_t * group_stream,
        std::function<bool(const std::vector<int32_t> &, const int32_t *, const std::vector<int32_t> &, bool, std::vector<uint8_t> &)> * plan,
        std::function<void(float * const *, const int64_t *, int64_t, int64_t, cudaStream_t)> * cpu_rows,
        std::function<bool()> * waiting, std::vector<std::array<cudaEvent_t, 2>> * group_ev) {
    const ggml_tensor * gate = cgraph->nodes[i], * up = cgraph->nodes[i + 1], * down = cgraph->nodes[i + 3];
    moe_grouped_hooks h;
    h.G = G; h.before = before; h.after = after; h.synced = synced; h.bounds = bounds; h.group_stream = group_stream;
    h.plan = plan; h.cpu_rows = cpu_rows; h.waiting = waiting; h.group_ev = group_ev;
    return moe_block_grouped_impl(ctx, cgraph, i, gate->src[0], up->src[0], down->src[0], xe, &h);
}

// GGML_CUDA_MOE_RING_PREFILL (step 1, the expert ring to come): a prompt's MoE block with its experts in host memory
// (the scheduler hosts it: no split, no prefetch), its layer copied whole to the device (one copy when its three
// tensors are one packed range, else three), then computed by groups. The copy is pool memory: run with a larger
// GGML_CUDA_MOE_CACHE_RESERVE_MB (a layer is ~1.1 GiB) until the ring takes its place
int ggml_cuda_moe_block_grouped_host(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (moe_grouped_size() <= 0 || i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * gate = cgraph->nodes[i], * up = cgraph->nodes[i + 1], * down = cgraph->nodes[i + 3];
    if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || down->op != GGML_OP_MUL_MAT_ID) {
        return 0;
    }
    const ggml_tensor * w[3] = { gate->src[0], up->src[0], down->src[0] };
    const char * lo = nullptr, * hi = nullptr;
    size_t sum = 0;
    for (const ggml_tensor * t : w) {
        if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) || t->view_src) {
            return 0;
        }
        const char * a = (const char *) t->data, * b = a + ggml_nbytes(t);
        lo = lo ? std::min(lo, a) : a;
        hi = hi ? std::max(hi, b) : b;
        sum += ggml_nbytes(t);
    }
    cudaStream_t stream = ctx.stream();
    const bool one_range = (size_t) (hi - lo) <= sum + sum / 16;   // a packed layer: its tensors interleaved per expert
    // MMQ reads a little past an expert's last row (up to 512 values): a zeroed tail after the copy
    constexpr size_t tail = 64*1024;
    const size_t span = one_range ? (size_t) (hi - lo) : sum + 2*tail;
    ggml_cuda_pool_alloc<char> buf(ctx.pool(), span + tail);
    CUDA_CHECK(cudaMemsetAsync(buf.get() + span, 0, tail, stream));
    ggml_tensor dw[3];
    size_t off = 0;
    for (int k = 0; k < 3; k++) {
        dw[k] = *w[k];   // its host buffer kept (weights: MMQ clears no padding past it); its data the device copy's
        if (one_range) {
            dw[k].data = buf.get() + ((const char *) w[k]->data - lo);
        } else {
            dw[k].data = buf.get() + off;
            CUDA_CHECK(cudaMemcpyAsync(dw[k].data, w[k]->data, ggml_nbytes(w[k]), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync((char *) dw[k].data + ggml_nbytes(w[k]), 0, tail, stream));
            off += ggml_nbytes(w[k]) + tail;
        }
    }
    if (one_range) {
        CUDA_CHECK(cudaMemcpyAsync(buf.get(), lo, (size_t) (hi - lo), cudaMemcpyHostToDevice, stream));
    }
    std::vector<uint64_t> xe[3];
    for (int k = 0; k < 3; k++) {
        xe[k].resize(w[k]->ne[2]);
        for (int64_t e = 0; e < w[k]->ne[2]; e++) {
            xe[k][e] = (uint64_t) (uintptr_t) ((const char *) dw[k].data + e*w[k]->nb[2]);
        }
    }
    const int covered = moe_block_grouped_impl(ctx, cgraph, i, &dw[0], &dw[1], &dw[2], xe);
    GGML_ASSERT(covered > 0 && "a hosted prompt MoE block the grouped path does not take");
    return covered;
}

static int moe_block_grouped_impl(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_tensor * wg_dev, const ggml_tensor * wu_dev, const ggml_tensor * wd_dev, const std::vector<uint64_t> * xe_host,
        const moe_grouped_hooks * hooks) {
    const int G = hooks && hooks->G > 0 ? hooks->G : moe_grouped_size();
    if (G <= 0 || i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * gate = cgraph->nodes[i], * up = cgraph->nodes[i + 1], * glu = cgraph->nodes[i + 2], * down = cgraph->nodes[i + 3];
    if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
            down->op != GGML_OP_MUL_MAT_ID || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
            glu->src[0] != gate || glu->src[1] != up || down->src[1] != glu) {
        return 0;
    }
    const ggml_tensor * x = gate->src[1], * ids = gate->src[2];
    // ggml_mul_mat_id_sum: the down weighted and summed into [n_embd, 1, n_tokens], group by group
    const bool dsum = ggml_mul_mat_id_is_sum(down);
    const ggml_tensor * wr = dsum ? down->src[3] : nullptr;
    const bool host_w = wg_dev != nullptr;   // the weights copied to the device (ggml_cuda_moe_block_grouped_host)
    const ggml_tensor * wg = host_w ? wg_dev : gate->src[0], * wu = host_w ? wu_dev : up->src[0], * wd = host_w ? wd_dev : down->src[0];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int64_t n_expert = wg->ne[2], n_used = ids->ne[0], n_tok = ids->ne[1];
    // one sequence of a prompt, the activation broadcast to the experts (ne11 == 1), every tensor on the device, MMQ
    // types, contiguous outputs, the experts dividing into groups, no prefill table (weights read in place)
    if (up->src[1] != x || up->src[2] != ids || down->src[2] != ids || x->ne[1] != 1 || x->type != GGML_TYPE_F32 ||
            n_expert % G != 0 || G >= n_expert || n_tok < 128 || wg->ne[3] != 1 ||
            !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_is_contiguous(glu) || !ggml_is_contiguous(down) ||
            !ggml_is_contiguous(x) || wg->type != wu->type || wg->ne[1] != wu->ne[1] ||
            ggml_cuda_moe_prefill_table(wg->data) || ggml_cuda_moe_prefill_table(wu->data) || ggml_cuda_moe_prefill_table(wd->data)) {
        return 0;
    }
    if (dsum && (n_used > 16 || down->ne[0] != wd->ne[1] || down->ne[1] != 1 || down->ne[2] != n_tok ||
            wr->ne[1] != n_used || wr->ne[2] != n_tok || !ggml_is_contiguous(wr) || !ggml_cuda_mmq_summed_type(wd->type))) {
        return 0;
    }
    // the experts read by address (the prefill ring, xe_host) or copied from the host (host_w) have no other path than
    // MMQ: its preference by batch size does not apply (Volta prefers cuBLAS from 64 columns, and the ring's blocks of
    // 128 tokens and more then aborted, #158); a type MMQ does not support is still refused
    const int64_t mmq_cols = xe_host || host_w ? 1 : n_tok;
    for (const ggml_tensor * w : { wg, wu, wd }) {
        if ((!host_w && (!w->buffer || ggml_backend_buffer_is_host(w->buffer))) ||
                !ggml_cuda_should_use_mmq(w->type, cc, mmq_cols, n_expert) || w->type == GGML_TYPE_NVFP4 || w->type == GGML_TYPE_MXFP4 ||
                ggml_cuda_mmq_get_prec_src1(w, w == wd ? down : gate, cc) != GGML_PREC_Q8) {
            return 0;
        }
    }
    // by groups, gate, up and the swiglu stay live until the last group's down: the allocator, which sees them dead
    // once the swiglu (down) has read them, may have placed a later output over them. The swiglu over its inputs is
    // fine (row by row); anything else over them: the ungrouped way
    // gate, up and the SwiGLU not allocated (GGML_TENSOR_FLAG_ELIDED: the FP16 kernels never write them): no memory to
    // check; should the block run on MMQ after all, they take memory of their own first (ggml_cuda_elided_rescue)
    bool elided = (gate->flags & GGML_TENSOR_FLAG_ELIDED) && !ggml_cuda_elided_rescued(&ctx, gate);
    auto overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        if (elided && (a == gate || a == up || a == glu || b == gate || b == up || b == glu)) {
            return false;
        }
        const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    if (overlap(down, gate) || overlap(down, up) || overlap(down, glu) || overlap(down, x) || overlap(gate, up) ||
            overlap(glu, x) || overlap(gate, x) || overlap(up, x)) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: %s: outputs over the block's live tensors, computed ungrouped\n", __func__, down->name);
        }
        return 0;
    }
    cudaStream_t stream = ctx.stream();
    {
        // the bounds are read back to the host: not inside a graph capture (the block is then computed ungrouped)
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return 0;
        }
    }
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    const int64_t rows = n_tok * n_used;
    const int64_t n_embd = x->ne[0], n_ff = gate->ne[0];
    const int64_t ne10p_gu = GGML_PAD(n_embd, MATRIX_ROW_PADDING), ne10p_d = GGML_PAD(n_ff, MATRIX_ROW_PADDING);
    const bool fb_gu = ggml_cuda_mmq_needs_fallback(wg->ne[1]), fb_d = ggml_cuda_mmq_needs_fallback(wd->ne[1]);
    int64_t ncols_opt = n_tok;
    // the tiles' width picked for an expert's mean rows instead of the batch's tokens: RDNA3 and RDNA4, and RDNA2 (J = 64
    // from 65 tokens on, when an expert of a 500-token batch has 16 rows; RX 6800 XT, Qwen4 35B Q4_K: -6.5 % of the
    // prefill of prompts of 290 - 1500 tokens). GGML_CUDA_MOE_GROUPED_TILE_ROWS=k: k times that mean on any card, 0:
    // the batch's tokens
    static const int tile_rows = getenv("GGML_CUDA_MOE_GROUPED_TILE_ROWS") ? atoi(getenv("GGML_CUDA_MOE_GROUPED_TILE_ROWS")) : -1;
    if (tile_rows < 0 ? GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc) : tile_rows > 0) {
        ncols_opt = std::min<int64_t>(n_tok, std::max(tile_rows, 1) * ((rows + n_expert - 1) / n_expert));
    }
    const int J_gu = mmq_pick_J(wg->type, ncols_opt, fb_gu, cc, smpbo, GGML_PREC_Q8);
    const int J_d  = mmq_pick_J(wd->type, ncols_opt, fb_d,  cc, smpbo, GGML_PREC_Q8, dsum);
    GGML_ASSERT(J_gu > 0 && J_d > 0);

    // the scratch the scheduler placed in the compute buffer for gate (its ids and its quantized activation, shared with
    // up) and for down (its quantized activation), as the ungrouped products use it; else pool memory
    const mmq_scratch_layout lg = mmq_scratch_get_layout(gate, cc), ld = mmq_scratch_get_layout(down, cc);
    const ggml_tensor * sg_t = gate->src[GGML_SCHED_SCRATCH_SRC], * sd_t = down->src[GGML_SCHED_SCRATCH_SRC];
    char * sg = sg_t && sg_t->data && ggml_nbytes(sg_t) >= lg.size ? (char *) sg_t->data : nullptr;
    char * sd = sd_t && sd_t->data && ggml_nbytes(sd_t) >= ld.size ? (char *) sd_t->data : nullptr;
    if (sg && sd && sg == sd) {
        sd = nullptr;   // one scratch for both: down's activation apart
    }
    // by groups the scratch must outlive every output of the block, which the allocator may have placed over it (it
    // sees gate's scratch dead after up, down's before down): then pool memory
    auto over = [&](const char * p, size_t n) {
        for (const ggml_tensor * t : { (const ggml_tensor *) gate, (const ggml_tensor *) up, (const ggml_tensor *) glu,
                                       (const ggml_tensor *) down, x, ids }) {
            if (elided && (t == gate || t == up || t == glu)) {
                continue;
            }
            const char * t0 = (const char *) t->data;
            if (t0 < p + n && p < t0 + ggml_nbytes(t)) {
                return true;
            }
        }
        return false;
    };
    if (sg && over(sg, lg.size)) {
        sg = nullptr;
    }
    if (sd && over(sd, ld.size)) {
        sd = nullptr;
    }
    ctx.mmq_scratch_last = nullptr;   // what the scratch holds is no longer what a next product would expect
    const size_t q8_gu_bytes = rows*ne10p_gu*sizeof(block_q8_1_mmq)/QK8_1_MMQ + mmq_src1_tail;
    const size_t q8_d_bytes  = rows*ne10p_d *sizeof(block_q8_1_mmq)/QK8_1_MMQ + mmq_src1_tail;
    ggml_cuda_pool_alloc<int32_t> ids_src1_p(ctx.pool()), ids_dst_p(ctx.pool()), bounds_p(ctx.pool());
    ggml_cuda_pool_alloc<char> q8_gu_p(ctx.pool()), q8_d_p(ctx.pool());
    struct ptr_i32 { int32_t * p; int32_t * get() const { return p; } };
    struct ptr_c { char * p; char * get() const { return p; } };
    const ptr_i32 ids_src1 { sg ? (int32_t *) (sg + lg.ids_src1)      : ids_src1_p.alloc(rows) };
    const ptr_i32 ids_dst  { sg ? (int32_t *) (sg + lg.ids_dst)       : ids_dst_p.alloc(rows + std::max(J_gu, J_d) - 1) };
    const ptr_i32 bounds   { sg ? (int32_t *) (sg + lg.expert_bounds) : bounds_p.alloc(n_expert + 1) };
    const ptr_c   q8_gu    { sg ? sg + lg.src1_q8_1 : q8_gu_p.alloc(q8_gu_bytes) };
    const ptr_c   q8_d     { sd ? sd + ld.src1_q8_1 : q8_d_p.alloc(q8_d_bytes) };
    // the pool frees in reverse order of its allocations (VMM pool: asserted): allocated after the ones above, which
    // their declarations precede
    ggml_cuda_pool_alloc<int32_t> prefix(ctx.pool(), 2*(n_expert / G)*(G + 1));   // GGML_CUDA_MOE_GROUPED_PREFIX: all groups'

    // the rows by expert (the inverse map for the broadcast activation), the activation quantized once for gate and up
    // one pass over the ids from 4096 tokens on (GGML_CUDA_MM_IDS_SORTED=N: from N tokens on; 0: never, a scan of the
    // tokens per expert as below it)
    static const int64_t ids_sorted_min = getenv("GGML_CUDA_MM_IDS_SORTED") ? atoll(getenv("GGML_CUDA_MM_IDS_SORTED")) : 4096;
    ggml_cuda_pool_alloc<int32_t> ids_scratch(ctx.pool());
    if (ids_sorted_min > 0 && n_tok >= ids_sorted_min && n_expert <= 4096) {
        ids_scratch.alloc(ggml_cuda_mm_ids_sorted_scratch((int) n_expert, (int) n_tok));
        ggml_cuda_mm_ids_sorted((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), bounds.get(), ids_scratch.get(),
            (int) n_expert, (int) n_tok, (int) n_used, (int) (ids->nb[1] / ggml_element_size(ids)), stream);
    } else {
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), bounds.get(), n_expert, n_tok,
            n_used, 1, ids->nb[1] / ggml_element_size(ids), x->nb[2] / x->nb[1], /*write_inverse =*/ true, stream);
    }
    // GGML_CUDA_MOE_F16=1 (RDNA3, moe-f16.cu): the block's products in FP16, its activation and H as FP16 rows in the
    // place of gate's quantized activation; gate, up and the swiglu are then not written (down reads H)
    std::vector<uint64_t> xe_own[3];
    bool f16 = ggml_cuda_moe_f16_applies(cc, wg, wd) && wg->nb[1] == wu->nb[1] && ggml_cuda_moe_grouped_streams() != 2 &&
        ggml_cuda_moe_f16_bytes(n_tok, rows, n_expert, wg->ne[0], wg->ne[1]) + 64 <= q8_gu_bytes && x->nb[2] % (2*sizeof(float)) == 0;
    if (f16) {
        const ggml_tensor * w3[3] = { wg, wu, wd };
        for (int k = 0; k < 3; k++) {
            xe_own[k].resize(n_expert);
            for (int64_t e = 0; e < n_expert; e++) {
                xe_own[k][e] = xe_host ? xe_host[k][e] : (uint64_t) (uintptr_t) ((const char *) w3[k]->data + e*w3[k]->nb[2]);
                f16 = f16 && xe_own[k][e] % 2 == 0;   // its blocks are read by 16-bit loads
            }
        }
    }
    char * f16_buf = f16 ? (char *) (((uintptr_t) q8_gu.get() + 63) & ~(uintptr_t) 63) : nullptr;
    if (elided && !f16) {
        // MMQ after all: it writes the three outputs
        for (int k = 0; k < 3; k++) {
            ggml_cuda_elided_rescue(&ctx, const_cast<ggml_cgraph *>(cgraph), i + k);
        }
        elided = false;
    }
    {
        static int f16_said = 0;
        if (getenv("GGML_CUDA_MOE_F16_LOG") && f16_said < 60) {
            f16_said++;
            GGML_LOG_INFO("%s: %s: FP16 %d (applies %d, types %s / %s, nb1 %zu / %zu / %zu, bytes %zu of %zu, x nb2 %zu, xe %d, addr %llx)\n", __func__, down->name,
                (int) f16, (int) ggml_cuda_moe_f16_applies(cc, wg, wd), ggml_type_name(wg->type), ggml_type_name(wd->type), wg->nb[1], wu->nb[1], wd->nb[1],
                ggml_cuda_moe_f16_bytes(n_tok, rows, n_expert, wg->ne[0], wg->ne[1]), q8_gu_bytes, x->nb[2], (int) (xe_host != nullptr),
                (unsigned long long) (xe_host ? xe_host[0][0] : 0));
        }
    }
    if (!f16) {
        quantize_scatter_mmq_q8_1_cuda((const float *) x->data, ids_src1.get(), q8_gu.get(), wg->type, n_embd,
            x->nb[2] / sizeof(float), ne10p_gu, n_tok, rows, (int) n_used, stream);
    }
    ggml_cuda_pool_alloc<uint64_t> xe_dev(ctx.pool(), xe_host || f16 ? 3*n_expert : 1);
    // pageable host memory makes the runtime stage these copies on the SDMA ring, whose one lane a prefill's expert
    // copies can hold for good: the host then blocks inside the copy call (seen with the bounds, a ring block's graph)
    static std::mutex pin_mu[GGML_CUDA_MAX_DEVICES];
    static char * pin_buf[GGML_CUDA_MAX_DEVICES] = {};
    static size_t pin_bytes_dev[GGML_CUDA_MAX_DEVICES] = {};
    static cudaEvent_t pin_ev[GGML_CUDA_MAX_DEVICES] = {};
    static bool pin_ev_pending[GGML_CUDA_MAX_DEVICES] = {};
    const int dev = ctx.device;
    GGML_ASSERT(dev >= 0 && dev < GGML_CUDA_MAX_DEVICES);
    char * & pin = pin_buf[dev];
    size_t & pin_bytes = pin_bytes_dev[dev];
    const size_t xe_bytes = (xe_host || f16) ? 3*n_expert*sizeof(uint64_t) : 0;
    const size_t dst_bytes = hooks && hooks->plan ? (size_t) rows*sizeof(int32_t) : 0;   // each row's token x n_used + slot
    const size_t pin_need = xe_bytes + (n_expert + 1)*sizeof(int32_t) + dst_bytes;
    std::lock_guard<std::mutex> pin_lock(pin_mu[dev]);
    if (pin_ev_pending[dev]) {
        CUDA_CHECK(cudaEventSynchronize(pin_ev[dev]));
        pin_ev_pending[dev] = false;
    }
    if (pin_bytes < pin_need) {
        if (pin) {
            CUDA_CHECK(cudaFreeHost(pin));
            pin = nullptr;
            pin_bytes = 0;
        }
        if (cudaMallocHost((void **) &pin, pin_need) == cudaSuccess) {
            pin_bytes = pin_need;
        } else {
            (void) cudaGetLastError();
        }
    }
    if ((xe_host || f16) && !(hooks && hooks->plan && xe_host)) {
        for (int k = 0; k < 3; k++) {
            const void * xe_src = f16 ? (const void *) xe_own[k].data() : (const void *) xe_host[k].data();
            if (pin) {
                memcpy(pin + k*n_expert*sizeof(uint64_t), xe_src, n_expert*sizeof(uint64_t));
                xe_src = pin + k*n_expert*sizeof(uint64_t);
            }
            CUDA_CHECK(cudaMemcpyAsync(xe_dev.get() + k*n_expert, xe_src, n_expert*sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        }
    }
    std::vector<int32_t> hb(n_expert + 1);
    CUDA_CHECK(cudaMemcpyAsync(pin ? (int32_t *) (pin + xe_bytes) : hb.data(), bounds.get(), (n_expert + 1)*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    std::vector<int32_t> row_dst_own;
    const int32_t * row_dst = nullptr;
    if (dst_bytes) {
        int32_t * h = pin ? (int32_t *) (pin + xe_bytes + (n_expert + 1)*sizeof(int32_t)) : (row_dst_own.resize(rows), row_dst_own.data());
        CUDA_CHECK(cudaMemcpyAsync(h, ids_dst.get(), dst_bytes, cudaMemcpyDeviceToHost, stream));
        row_dst = h;
    }
    // GGML_CUDA_MOE_GROUPED_TIMING=1: the host's wait in this synchronization, and the stream's idle time after it (the
    // time to queue the first group), every 48 blocks
    static const bool timing = getenv("GGML_CUDA_MOE_GROUPED_TIMING") && atoi(getenv("GGML_CUDA_MOE_GROUPED_TIMING")) != 0;
    const int64_t t_sync0 = timing ? ggml_time_us() : 0;
    if (hooks && hooks->waiting) {
        static thread_local cudaEvent_t back = nullptr;
        if (!back) {
            CUDA_CHECK(cudaEventCreateWithFlags(&back, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(back, stream));
        while (true) {
            const cudaError_t q = cudaEventQuery(back);
            if (q == cudaSuccess) {
                break;
            }
            GGML_ASSERT(q == cudaErrorNotReady);
            (void) cudaGetLastError();
            if (!(*hooks->waiting)()) {
                break;
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    static int64_t t_wait = 0, n_blocks = 0, t_gap = 0;
    const int64_t t_sync1 = timing ? ggml_time_us() : 0;

    if (pin) {
        memcpy(hb.data(), pin + xe_bytes, (n_expert + 1)*sizeof(int32_t));
    }
    if (hooks && hooks->bounds) {
        *hooks->bounds = hb;
    }
    if (hooks && hooks->synced) {
        (*hooks->synced)();
    }

    // every group's tile prefixes in one launch (instead of one before each product) and each launch's grid of its exact
    // tiles (from the bounds read back), not a bound of them: the same tiles, the same sums (GGML_CUDA_MOE_GROUPED_PREFIX=0:
    // one prefix launch before each product)
    // GGML_CUDA_MOE_GROUPED_STREAMS=2: the groups alternate between this stream and a second one, so that a group's
    // launches fill the last waves of the other's and its small kernels (swiglu, the down's quantization) overlap them;
    // the groups write disjoint rows (their own compact rows and outputs), every prefix of the layer is computed first
    const bool two = ggml_cuda_moe_grouped_streams() == 2;
    static const bool prefix_env = !getenv("GGML_CUDA_MOE_GROUPED_PREFIX") || atoi(getenv("GGML_CUDA_MOE_GROUPED_PREFIX")) != 0;
    const bool prefix_once = prefix_env || two;
    // gate and up in one launch (twice the row tiles; the upper ones read up's experts and write up's output): the same
    // tiles and sums as their two launches, half the launches and their last waves' idle SMs (one 254-register block per
    // SM on an RTX 4090: ~17 % of gate/up's time by groups of 32, 9.5 % fused); GGML_CUDA_MOE_FUSE_GU=0: two launches
    static const bool fuse_gu = !getenv("GGML_CUDA_MOE_FUSE_GU") || atoi(getenv("GGML_CUDA_MOE_FUSE_GU")) != 0;
    const bool pair_ok = fuse_gu && wg->nb[1] == wu->nb[1] && wg->nb[2] == wu->nb[2] && gate->nb[1] == up->nb[1] &&
        gate->nb[2] == up->nb[2] && ((const char *) up->data - (const char *) gate->data) % sizeof(float) == 0;
    // ggml_mul_mat_id_sum: down's summed variant adds each row's product, weighted, into its token's row of the output
    // (mmq_args::sum_w). One stream: each token's first product stored, the output not zeroed (k_moe_sum_first); two: zeroed, all added
    ggml_cuda_pool_alloc<uint8_t> sum_first(ctx.pool());
    ggml_cuda_pool_alloc<int> tok_first(ctx.pool());
    // the summed down's rows apart, then combined (no atomic adds), in memory of the block the FP16 kernels leave unused:
    // the gate, up and SwiGLU outputs, down's scratch and the end of gate's (ggml_cuda_moe_down_rows_gate_scratch sized
    // it), a whole number of rows each. GGML_CUDA_MOE_DOWN_ROWS=0, or pieces that do not hold them all or lie over each
    // other or over what the block reads: added in place
    float * drows[5] = { nullptr, nullptr, nullptr, nullptr, nullptr };
    int64_t drows_n[5] = { 0, 0, 0, 0, 0 };
    bool drows_cap = false;
    // GGML_CUDA_MOE_DOWN_PASSES: the rows of a pass over the experts only (drows_idx: each row's index in its pass; pass p
    // holds the rows from pass_row[p] on and starts at the group pass_g[p]), combined before the next pass's first group
    int32_t * drows_idx = nullptr;
    std::vector<int32_t> pass_row;
    std::vector<int64_t> pass_g;
    if (f16 && dsum && ggml_cuda_moe_down_rows_bytes(down, cc) > 0) {
        const size_t row = (size_t) down->ne[0]*(ggml_cuda_moe_f16_rows16() ? sizeof(float)/2 : sizeof(float));
        struct piece { char * p; size_t n; };
        std::vector<piece> pc;
        const auto add = [&](char * p, size_t n) {
            char * q = (char *) (((uintptr_t) p + 15) & ~(uintptr_t) 15);
            if (p && n >= (size_t) (q - p) + row) {
                pc.push_back({ q, (n - (size_t) (q - p)) / row * row });
            }
        };
        if (!elided) {
            add((char *) gate->data, ggml_nbytes(gate));
            add((char *) up->data,   ggml_nbytes(up));
            add((char *) glu->data,  ggml_nbytes(glu));
        }
        if (sd_t && sd_t->data && (!sg_t || sd_t->data != sg_t->data)) {
            add((char *) sd_t->data, ggml_nbytes(sd_t));
        }
        if (sg) {
            char * tail = f16_buf + ggml_cuda_moe_f16_bytes(n_tok, rows, n_expert, wg->ne[0], wg->ne[1]);
            char * end  = (char *) sg_t->data + ggml_nbytes(sg_t);
            if (ggml_cuda_moe_f16_down_passes() > 1) {   // each row's index in its pass, before the rows
                char * q = (char *) (((uintptr_t) tail + 63) & ~(uintptr_t) 63);
                if (q + GGML_PAD((size_t) rows*sizeof(int32_t), 64) <= end) {
                    drows_idx = (int32_t *) q;
                    tail = q + GGML_PAD((size_t) rows*sizeof(int32_t), 64);
                }
            }
            if (tail < end) {
                add(tail, (size_t) (end - tail));
            }
        }
        int64_t held = 0;
        bool ok = !pc.empty() && pc.size() <= 5;
        while (ok && pc.size() < 5) {
            pc.push_back({ pc[0].p, 0 });   // no rows: never addressed
        }
        for (size_t a = 0; a < pc.size() && ok; a++) {
            held += (int64_t) (pc[a].n / row);
            for (size_t b = a + 1; b < pc.size(); b++) {
                ok = ok && (pc[a].n == 0 || pc[b].n == 0 || !(pc[a].p < pc[b].p + pc[b].n && pc[b].p < pc[a].p + pc[a].n));
            }
            for (const ggml_tensor * t : { (const ggml_tensor *) down, x, ids, (const ggml_tensor *) wr }) {
                const char * t0 = (const char *) t->data;
                ok = ok && !(t0 < pc[a].p + pc[a].n && pc[a].p < t0 + ggml_nbytes(t));
            }
        }
        // the passes: cut between two groups, as even as the groups allow, never over what the pieces hold
        bool passes_ok = ok && drows_idx != nullptr && held > 0;
        if (passes_ok) {
            pass_row.assign(1, 0);
            pass_g.assign(1, 0);
            int64_t base  = 0;
            int64_t left  = std::max<int64_t>((rows + held - 1) / held, 1);
            double  ideal = (double) rows / (double) left;
            for (int64_t g = 0; g < n_expert && passes_ok; g += G) {
                const int64_t a = hb[g] - base, b = hb[g + G] - base;
                if (b > held || (left > 1 && a > 0 && (double) b - ideal > ideal - (double) a)) {
                    passes_ok = a > 0 && hb[g + G] - hb[g] <= held && pass_row.size() < 16;
                    pass_row.push_back(hb[g]);
                    pass_g.push_back(g);
                    base  = hb[g];
                    left  = std::max<int64_t>(left - 1, 1);
                    ideal = (double) (rows - base) / (double) left;
                }
            }
        }
        if (passes_ok || (ok && held >= rows && drows_idx == nullptr)) {
            for (int a = 0; a < 5; a++) {
                drows[a]   = (float *) pc[a].p;
                drows_n[a] = (int64_t) (pc[a].n / row);
            }
            drows_cap = true;
            static int passes_said = 0;
            if (passes_ok && getenv("GGML_CUDA_MOE_DOWN_PASSES_LOG") && passes_said < 100) {
                passes_said++;
                std::string cuts;
                for (size_t a = 0; a < pass_row.size(); a++) {
                    cuts += " " + std::to_string(pass_row[a]);
                }
                fprintf(stderr, "%s: %s: down's rows in %d passes, %lld rows held of %lld, passes from the rows%s\n", __func__, down->name,
                    (int) pass_row.size(), (long long) held, (long long) rows, cuts.c_str());
            }
        } else {
            drows_idx = nullptr;
            static bool said = false;
            if (!said) {
                said = true;
                GGML_LOG_INFO("%s: %s: down's rows added in place (%d pieces holding %lld of %lld rows%s)\n", __func__, down->name,
                    (int) pc.size(), (long long) held, (long long) rows, ok ? "" : ", or over live memory");
            }
        }
    }
    // the prefill ring's CPU share: the ring plans its copies now (the routing known), maybe the CPU's experts
    std::vector<uint8_t> cpu_e;
    bool cpu_split = false;
    if (hooks && hooks->plan) {
        const bool split_ok = f16 && dsum && drows_cap && ggml_cuda_moe_f16_rows16() && hooks->cpu_rows && row_dst;
        static const std::vector<int32_t> one_pass;
        cpu_split = (*hooks->plan)(hb, row_dst, drows_idx ? pass_row : one_pass, split_ok, cpu_e) && split_ok &&
            (int64_t) cpu_e.size() == n_expert;
        if (xe_host) {   // the addresses the copies were given: uploaded again (the pinned copy's DMA is done: synchronized)
            for (int k = 0; k < 3; k++) {
                if (f16) {
                    xe_own[k] = xe_host[k];
                }
                for (int64_t e = 0; e < n_expert; e++) {
                    GGML_ASSERT(xe_host[k][e] % 2 == 0);
                }
                const void * xe_src = xe_host[k].data();
                if (pin) {
                    memcpy(pin + k*n_expert*sizeof(uint64_t), xe_src, n_expert*sizeof(uint64_t));
                    xe_src = pin + k*n_expert*sizeof(uint64_t);
                }
                CUDA_CHECK(cudaMemcpyAsync(xe_dev.get() + k*n_expert, xe_src, n_expert*sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            }
            if (!pin_ev[dev]) {
                CUDA_CHECK(cudaEventCreateWithFlags(&pin_ev[dev], cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventRecord(pin_ev[dev], stream));
            if (pin) {
                pin_ev_pending[dev] = true;
            } else {
                CUDA_CHECK(cudaEventSynchronize(pin_ev[dev]));
            }
        }
    }
    if (drows_cap) {
        // every row is written apart, then the combine writes every token's row
    } else if (dsum && (two || f16)) {
        CUDA_CHECK(cudaMemsetAsync(down->data, 0, ggml_nbytes(down), stream));
    } else if (dsum) {
        const int64_t ids_stride = (int64_t) (ids->nb[1]/sizeof(int32_t));
        sum_first.alloc(rows);
        tok_first.alloc(n_tok);
        k_moe_sum_first_token<<<(unsigned) n_tok, 64, 0, stream>>>((const int32_t *) ids->data, ids_stride, (int) n_used, G,
            tok_first.get(), (float *) down->data, (int64_t) (down->nb[2]/sizeof(float)), down->ne[0]);
        k_moe_sum_first_rows<<<(unsigned) ((rows + 255) / 256), 256, 0, stream>>>((const int32_t *) ids->data, ids_stride,
            (int) n_used, G, ids_dst.get(), tok_first.get(), sum_first.get(), rows);
    }
    if (prefix_once && !f16) {
        k_mmq_tile_prefix_groups<<<(unsigned) (n_expert / G), 32, 0, stream>>>(bounds.get(), G, J_gu, J_d, prefix.get());
    }
    std::vector<int32_t> f16_tile_first;
    if (f16) {
        ggml_cuda_moe_f16_begin(f16_buf, (const float *) x->data, x->nb[2] / sizeof(float), n_tok, rows, hb, f16_tile_first, stream,
            cpu_split ? &cpu_e : nullptr, wg->ne[0], wg->ne[1]);
    }
    size_t pass_cur = 0;
    if (drows_cap && drows_idx) {
        ggml_cuda_moe_f16_pass_rows(drows_idx, rows, pass_row.data(), (int) pass_row.size(), stream);
    }
    static cudaEvent_t ev_fork[GGML_CUDA_MAX_DEVICES] = {}, ev_join[GGML_CUDA_MAX_DEVICES] = {};
    cudaStream_t gs[2] = { stream, stream };
    if (two) {
        if (!ev_fork[ctx.device]) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork[ctx.device], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_join[ctx.device], cudaEventDisableTiming));
        }
        gs[1] = ctx.stream(ctx.device, GGML_CUDA_MAX_STREAMS - 1);
        CUDA_CHECK(cudaEventRecord(ev_fork[ctx.device], stream));
        CUDA_CHECK(cudaStreamWaitEvent(gs[1], ev_fork[ctx.device], 0));
    }
    auto exact_tiles = [&](int64_t g0, int J) {
        int64_t t = 0;
        for (int64_t e = g0; e < g0 + G; e++) {
            t += (hb[e + 1] - hb[e] + J - 1) / J;
        }
        return t;
    };
    auto launch = [&](const ggml_tensor * w, ggml_tensor * dst, const char * q8, int64_t ne10p, int64_t ne11, int J, bool fallback,
                      int64_t g0, int r0, int r1, int role, cudaStream_t ls, bool summed = false) {
        const size_t ts = ggml_type_size(w->type);
        mmq_args a = {
            (const char *) w->data + g0*w->nb[2], w->type, (const int *) q8, ids_dst.get(), bounds.get() + g0,
            (float *) dst->data,
            nullptr,
            w->ne[0], w->ne[1], rows, (int64_t) (w->nb[1]/ts), rows, (int64_t) (dst->nb[1]/sizeof(float)),
            G, G, (int64_t) (w->nb[2]/ts), (int64_t) (ne11*ne10p*sizeof(block_q8_1)/(QK8_1*sizeof(int))), (int64_t) (dst->nb[2]/sizeof(float)),
            1, 1, (int64_t) (w->nb[3]/ts), 0, (int64_t) (dst->nb[3]/sizeof(float)),
            n_tok, J};
        if (xe_host) {
            a.x_experts = xe_dev.get() + role*n_expert + g0;
        }
        // the grid of the group's own rows (the compact grid bound for them)
        a.ncols_dst = r1 - r0;
        if (summed) {   // ggml_mul_mat_id_sum's down: each row's product, weighted, into its token's row
            a.sum_w = (const float *) wr->data;
            a.sum_n_used = (int) n_used;
            a.sum_first = sum_first.get();
        }
        if (prefix_once) {
            a.tile_prefix = prefix.get() + (2*(g0/G) + (role == 2 ? 1 : 0))*(G + 1);
            a.ntiles_x = exact_tiles(g0, J);
        } else {
            ggml_cuda_mmq_tile_prefix(bounds.get() + g0, G, J, prefix.get(), ls);
            a.tile_prefix = prefix.get();
        }
        if (role == 0 && pair_ok) {   // gate with up (role 1) in the same launch
            a.pair = true;
            a.x2_off = (const char *) wu->data - (const char *) wg->data;
            a.dst2_off = ((const char *) up->data - (const char *) gate->data) / (int64_t) sizeof(float);
            if (xe_host) {
                a.x_experts2 = xe_dev.get() + n_expert + g0;
            }
        }
        GGML_UNUSED(fallback);
        ggml_cuda_mul_mat_q_switch_type(ctx, a, ls, GGML_PREC_Q8);
    };
    bool first_launch = true;
    // DIAGNOSTIC GGML_CUDA_MOE_GROUP_TIMING=FILE (synchronizes each block): each FP16 group's GPU time, from the end of
    // its copies' wait to its last launch, with its experts' rows, a line each: name, tokens, group, us, the G rows
    static const char * gt_path = getenv("GGML_CUDA_MOE_GROUP_TIMING");
    std::vector<std::array<cudaEvent_t, 2>> gt_ev(gt_path && f16 ? (size_t) (n_expert / G) : 0, std::array<cudaEvent_t, 2>{ nullptr, nullptr });
    for (int64_t g0 = 0; g0 < n_expert; g0 += G) {
        const int r0 = hb[g0], r1 = hb[g0 + G];
        cudaStream_t sg = gs[(g0 / G) & 1];
        if (drows_cap && drows_idx && pass_cur + 1 < pass_g.size() && g0 == pass_g[pass_cur + 1]) {
            // the pass ends here: its rows into the output, their memory to the next pass
            if (cpu_split) {   // the CPU's rows of the pass among them
                (*hooks->cpu_rows)(drows, drows_n, pass_row[pass_cur], pass_row[pass_cur + 1], stream);
            }
            ggml_cuda_moe_f16_combine_part(drows, drows_n, (const float *) wr->data, ids_src1.get(), pass_row[pass_cur], pass_row[pass_cur + 1],
                pass_cur == 0, n_tok, (int) n_used, down->ne[0], (float *) down->data, (int64_t) (down->nb[2] / sizeof(float)), stream);
            pass_cur++;
        }
        if (hooks && hooks->group_stream) {
            *hooks->group_stream = sg;
        }
        if (timing && first_launch && r1 > r0) {
            // the stream idles from the synchronization to the first group's launch
            t_gap += ggml_time_us() - t_sync1;
            first_launch = false;
        }
        if (hooks && hooks->before) {
            (*hooks->before)(g0 / G);
        }
        std::array<cudaEvent_t, 2> * gev = hooks && hooks->group_ev && f16 ? &(*hooks->group_ev)[g0 / G] : nullptr;
        if (r1 <= r0) {
            if (gev) {
                CUDA_CHECK(cudaEventRecord((*gev)[0], sg));
                CUDA_CHECK(cudaEventRecord((*gev)[1], sg));
            }
            if (hooks && hooks->after) {
                (*hooks->after)(g0 / G);
            }
            continue;
        }
        if (f16) {
            if (!gt_ev.empty()) {
                for (auto & ev : gt_ev[g0 / G]) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&ev, 0));
                }
                CUDA_CHECK(cudaEventRecord(gt_ev[g0 / G][0], sg));
            }
            if (gev) {
                CUDA_CHECK(cudaEventRecord((*gev)[0], sg));
            }
            // by parts when the group's rows are more than H holds (an expert's alone always fit)
            const int64_t h_cap = ggml_cuda_moe_f16_h_rows(n_tok, rows);
            for (int64_t e0 = g0; e0 < g0 + G; ) {
                int64_t e1 = e0 + 1;
                while (e1 < g0 + G && hb[e1 + 1] - hb[e0] <= h_cap) {
                    e1++;
                }
                GGML_ASSERT(hb[e1] - hb[e0] <= h_cap);
                ggml_cuda_moe_f16_group(f16_buf, n_tok, rows, n_expert, f16_tile_first, e0, e1, wg->type, wd->type, xe_dev.get(),
                    wg->nb[1], wd->nb[1], ids_dst.get(), (int) n_used, (float *) down->data,
                    drows_cap ? down->ne[0] : (int64_t) ((dsum ? down->nb[2] : down->nb[1]) / sizeof(float)),
                    dsum && !drows_cap ? (const float *) wr->data : nullptr, sg, drows_cap ? drows : nullptr, drows_cap ? drows_n : nullptr,
                    drows_cap ? drows_idx : nullptr, hb[e0], wg->ne[0], wg->ne[1]);
                e0 = e1;
            }
            if (!gt_ev.empty()) {
                CUDA_CHECK(cudaEventRecord(gt_ev[g0 / G][1], sg));
            }
            if (gev) {
                CUDA_CHECK(cudaEventRecord((*gev)[1], sg));
            }
            if (hooks && hooks->after) {
                (*hooks->after)(g0 / G);
            }
            continue;
        }
        launch(wg, gate, q8_gu.get(), ne10p_gu, 1, J_gu, fb_gu, g0, r0, r1, 0, sg);
        if (!pair_ok) {
            launch(wu, up,   q8_gu.get(), ne10p_gu, 1, J_gu, fb_gu, g0, r0, r1, 1, sg);
        }
        // GGML_CUDA_MOE_GLU_Q8 (NVIDIA, on by default; 0: off): the SwiGLU computed by down's quantization from gate and up, its
        // output never written nor read (the same bits); q8_1 activations, no per-expert scales only
#if !defined(GGML_USE_HIP)
        static const bool glu_q8_env = !getenv("GGML_CUDA_MOE_GLU_Q8") || atoi(getenv("GGML_CUDA_MOE_GLU_Q8")) != 0;
        const bool glu_q8 = glu_q8_env && gate->nb[1] % 16 == 0 && up->nb[1] % 16 == 0 &&
            (uintptr_t) gate->data % 16 == 0 && (uintptr_t) up->data % 16 == 0;
#else
        const bool glu_q8 = false;
#endif // !defined(GGML_USE_HIP)
        if (!glu_q8) {
            const dim3 grid((unsigned) (r1 - r0), (unsigned) std::min<int64_t>((n_ff + 255)/256, 8));
            k_moe_grouped_swiglu<<<grid, 256, 0, sg>>>((const float *) gate->data, (const float *) up->data, (float *) glu->data,
                ids_dst.get(), r0, n_ff, gate->nb[1]/sizeof(float), up->nb[1]/sizeof(float), glu->nb[1]/sizeof(float));
        }
        if (glu_q8) {
            quantize_mmq_q8_1_rows_glu_cuda((const float *) gate->data, (const float *) up->data, ids_dst.get(), q8_d.get(), wd->type,
                n_ff, gate->nb[1]/sizeof(float), up->nb[1]/sizeof(float), ne10p_d, r0, r1 - r0, (int) rows, sg);
        } else {
            quantize_mmq_q8_1_rows_cuda((const float *) glu->data, ids_dst.get(), q8_d.get(), wd->type, n_ff,
                glu->nb[1]/sizeof(float), ne10p_d, r0, r1 - r0, (int) rows, sg);
        }
        launch(wd, down, q8_d.get(), ne10p_d, n_used, J_d, fb_d, g0, r0, r1, 2, sg, dsum);
        if (hooks && hooks->after) {
            (*hooks->after)(g0 / G);
        }
    }
    if (drows_cap && drows_idx) {
        if (cpu_split) {
            (*hooks->cpu_rows)(drows, drows_n, pass_row[pass_cur], rows, stream);
        }
        ggml_cuda_moe_f16_combine_part(drows, drows_n, (const float *) wr->data, ids_src1.get(), pass_row[pass_cur], rows, pass_cur == 0,
            n_tok, (int) n_used, down->ne[0], (float *) down->data, (int64_t) (down->nb[2] / sizeof(float)), stream);
    } else if (drows_cap) {
        if (cpu_split) {   // the CPU's rows among the others
            (*hooks->cpu_rows)(drows, drows_n, 0, rows, stream);
        }
        ggml_cuda_moe_f16_combine(drows, drows_n, (const float *) wr->data, n_tok, (int) n_used, down->ne[0], (float *) down->data,
            (int64_t) (down->nb[2] / sizeof(float)), stream);
    }
    if (!gt_ev.empty()) {
        static FILE * gt_f = fopen(gt_path, "a");
        for (size_t g = 0; g < gt_ev.size(); g++) {
            if (!gt_ev[g][0]) {
                continue;
            }
            CUDA_CHECK(cudaEventSynchronize(gt_ev[g][1]));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, gt_ev[g][0], gt_ev[g][1]));
            if (gt_f) {
                fprintf(gt_f, "%s %lld %zu %.1f", down->name, (long long) n_tok, g, ms * 1000.0f);
                for (int64_t e = (int64_t) g*G; e < (int64_t) (g + 1)*G; e++) {
                    fprintf(gt_f, " %d", hb[e + 1] - hb[e]);
                }
                fprintf(gt_f, "\n");
            }
            CUDA_CHECK(cudaEventDestroy(gt_ev[g][0]));
            CUDA_CHECK(cudaEventDestroy(gt_ev[g][1]));
        }
        if (gt_f) {
            fflush(gt_f);
        }
    }
    // DIAGNOSTIC GGML_CUDA_MOE_DOWN_DUMP=dir (synchronizes): the block's output written to dir/<name>.bin, the first time
    // a name is seen with 4096 tokens or more
    if (const char * dump_dir = getenv("GGML_CUDA_MOE_DOWN_DUMP")) {
        static std::set<std::string> dumped;
        if (n_tok >= 4096 && dumped.insert(down->name).second) {
            std::vector<char> d(ggml_nbytes(down));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(d.data(), down->data, d.size(), cudaMemcpyDeviceToHost));
            const std::string path = std::string(dump_dir) + "/" + down->name + ".bin";
            if (FILE * f = fopen(path.c_str(), "wb")) {
                fwrite(d.data(), 1, d.size(), f);
                fclose(f);
            }
        }
    }
    // DIAGNOSTIC GGML_CUDA_MOE_F16_DEBUG=1 (synchronizes): the FP16 activation, H and the down read back, their
    // largest magnitude and non-finite values
    if (f16 && getenv("GGML_CUDA_MOE_F16_DEBUG")) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto scan16 = [&](const char * what, const char * p, size_t n) {
            std::vector<uint16_t> h(n);
            CUDA_CHECK(cudaMemcpy(h.data(), p, n*2, cudaMemcpyDeviceToHost));
            size_t bad = 0, first = (size_t) -1; double mx = 0.0;
            for (size_t k = 0; k < n; k++) {
                const float v = ggml_fp16_to_fp32(h[k]);
                if (!std::isfinite(v)) { bad++; first = first == (size_t) -1 ? k : first; } else { mx = std::max(mx, (double) fabsf(v)); }
            }
            GGML_LOG_INFO("f16 debug %s: %zu values, %zu non-finite (first at %zu), max |v| %g\n", what, n, bad, first, mx);
        };
        scan16("x16", f16_buf, (size_t) n_tok*wg->ne[0]);
        scan16("h16 (the last launch's rows and older ones)", f16_buf + (size_t) n_tok*wg->ne[0]*2, (size_t) ggml_cuda_moe_f16_h_rows(n_tok, rows)*wg->ne[1]);
        {
            const size_t n = ggml_nbytes(down)/sizeof(float);
            std::vector<float> d(n);
            CUDA_CHECK(cudaMemcpy(d.data(), down->data, n*sizeof(float), cudaMemcpyDeviceToHost));
            size_t bad = 0; double mx = 0.0;
            for (float v : d) { if (!std::isfinite(v)) bad++; else mx = std::max(mx, (double) fabsf(v)); }
            GGML_LOG_INFO("f16 debug down: %zu values, %zu non-finite, max |v| %g\n", n, bad, mx);
        }
    }
    if (two) {   // the second stream's groups joined into the block's stream
        CUDA_CHECK(cudaEventRecord(ev_join[ctx.device], gs[1]));
        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join[ctx.device], 0));
    }
    if (hooks && hooks->group_stream) {
        *hooks->group_stream = stream;
    }
    CUDA_CHECK(cudaGetLastError());
    if (timing) {
        t_wait += t_sync1 - t_sync0;
        if (++n_blocks % 48 == 0) {
            GGML_LOG_INFO("%s: %lld blocks: host wait in the synchronizations %.1f ms, stream idle after them %.2f ms (%.1f us a block)\n",
                    __func__, (long long) n_blocks, t_wait / 1e3, t_gap / 1e3, (double) t_gap / n_blocks);
        }
    }

    // GGML_CUDA_MOE_GROUPED_CHECK=1: the block again the ungrouped way into copies of its outputs, compared bit for bit
    static const bool check = getenv("GGML_CUDA_MOE_GROUPED_CHECK") && atoi(getenv("GGML_CUDA_MOE_GROUPED_CHECK")) != 0;
    if (check && !f16) {
        ggml_tensor tg = *gate, tu = *up, th = *glu, td = *down;
        if (dsum) {   // the reference's down: every (token, slot) product, summed below in the order of the slots
            td.ne[1] = n_used; td.nb[1] = td.ne[0]*sizeof(float); td.nb[2] = td.nb[1]*n_used; td.nb[3] = td.nb[2]*td.ne[2];
            td.src[3] = nullptr; td.op_params[GGML_MUL_MAT_ID_SUM_PARAM] = 0;
        }
        ggml_cuda_pool_alloc<char> bg(ctx.pool(), ggml_nbytes(gate)), bu(ctx.pool(), ggml_nbytes(up)),
            bh(ctx.pool(), ggml_nbytes(glu)), bd(ctx.pool(), ggml_nbytes(&td));
        tg.data = bg.get(); tu.data = bu.get(); th.data = bh.get(); td.data = bd.get();
        tg.src[GGML_SCHED_SCRATCH_SRC] = tu.src[GGML_SCHED_SCRATCH_SRC] = td.src[GGML_SCHED_SCRATCH_SRC] = nullptr;
        th.src[0] = &tg; th.src[1] = &tu; td.src[1] = &th;
        auto table = [&](const ggml_tensor * w, int role) {
            ggml_cuda_moe_prefill_table_set(xe_host ? w->data : nullptr, xe_host ? xe_dev.get() + role*n_expert : nullptr);
        };
        table(wg, 0); ggml_cuda_mul_mat_q(ctx, wg, x, ids, &tg);
        table(wu, 1); ggml_cuda_mul_mat_q(ctx, wu, x, ids, &tu);
        ggml_cuda_op_swiglu(ctx, &th);
        table(wd, 2); ggml_cuda_mul_mat_q(ctx, wd, &th, ids, &td);
        ggml_cuda_moe_prefill_table_set(nullptr, nullptr);
        std::vector<char> ga(ggml_nbytes(gate)), gb(ggml_nbytes(gate)), ua(ggml_nbytes(up)), ub(ggml_nbytes(up));
        CUDA_CHECK(cudaMemcpyAsync(ga.data(), gate->data, ga.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(gb.data(), tg.data,    gb.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(ua.data(), up->data,   ua.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(ub.data(), tu.data,    ub.size(), cudaMemcpyDeviceToHost, stream));
        std::vector<char> a(ggml_nbytes(down)), b(ggml_nbytes(&td)), c(ggml_nbytes(glu)), d(ggml_nbytes(glu));
        std::vector<float> wh(dsum ? ggml_nelements(wr) : 0);
        if (dsum) {
            CUDA_CHECK(cudaMemcpyAsync(wh.data(), wr->data, wh.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(a.data(), down->data, a.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(b.data(), td.data,    b.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(c.data(), glu->data,  c.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(d.data(), th.data,    d.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        static int n_checked = 0, n_diff = 0;
        n_checked++;
        // the summed down: against the products weighted and summed in the order of the slots (the graph's own order),
        // which the groups' order changes: the largest difference relative to the row's largest value
        double sum_rel = 0.0, sum_abs = 0.0;
        if (dsum) {
            const float * pr = (const float *) b.data();
            std::vector<char> bs(a.size());
            float * ref = (float *) bs.data();
            const int64_t ne0 = down->ne[0];
            for (int64_t t = 0; t < n_tok; t++) {
                float amax = 0.0f;
                for (int64_t k = 0; k < ne0; k++) {
                    float acc = pr[(t*n_used)*ne0 + k]*wh[t*n_used];
                    for (int64_t s = 1; s < n_used; s++) {
                        acc += pr[(t*n_used + s)*ne0 + k]*wh[t*n_used + s];
                    }
                    ref[t*ne0 + k] = acc;
                    amax = std::max(amax, fabsf(acc));
                }
                for (int64_t k = 0; k < ne0; k++) {
                    const double dd = fabs((double) ((const float *) a.data())[t*ne0 + k] - ref[t*ne0 + k]);
                    sum_abs = std::max(sum_abs, dd);
                    sum_rel = std::max(sum_rel, amax > 0 ? dd/amax : 0.0);
                }
            }
            static double worst_rel = 0.0;
            worst_rel = std::max(worst_rel, sum_rel);
            if (n_checked <= 2 || n_checked % 48 == 0) {
                GGML_LOG_INFO("%s: %s: summed down against the slots' order: max |diff| %.3g, relative to the row's max %.3g "
                        "(worst so far %.3g)\n", __func__, down->name, sum_abs, sum_rel, worst_rel);
            }
            b.swap(bs);
        }
        const bool same_d = dsum ? sum_rel < 1e-5 : memcmp(a.data(), b.data(), a.size()) == 0;
        const bool same_h = memcmp(c.data(), d.data(), c.size()) == 0;
        if (!same_d || !same_h) {
            n_diff++;
        }
        if (!same_d || !same_h || n_checked <= 2 || n_checked % 48 == 0) {
            const bool same_g = memcmp(ga.data(), gb.data(), ga.size()) == 0, same_u = memcmp(ua.data(), ub.data(), ua.size()) == 0;
            size_t ndiff = 0; double maxd = 0.0;
            for (size_t k = 0; k < ga.size()/4; k++) {
                const float p0 = ((const float *) ga.data())[k], p1 = ((const float *) gb.data())[k];
                if (p0 != p1) { ndiff++; maxd = std::max(maxd, (double) fabsf(p0 - p1)); }
            }
            GGML_LOG_INFO("%s: %s: %d blocks checked, %d differ (gate %s: %zu values, max %.3g; up %s, swiglu %s, down %s)\n", __func__,
                    down->name, n_checked, n_diff, same_g ? "identical" : "DIFFERS", ndiff, maxd, same_u ? "identical" : "DIFFERS",
                    same_h ? "identical" : "DIFFERS", same_d ? "identical" : "DIFFERS");
        }
    }
    return 3;
}
