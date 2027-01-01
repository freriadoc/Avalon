#pragma once

#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

// ne01: the weight's rows when the caller knows them (Ampere's threshold for q4_K is measured on large matrices only)
// w: the weight, when the caller has it (GGML_CUDA_Q4G_TILES)
bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11, int64_t ne01 = 0, const ggml_tensor * w = nullptr);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

// GGML_CUDA_DRAFT_HEAD_SCREEN (head-screen.cuh): the 2-bit copy of an MTP draft's cut LM head w (Q8_0, on device),
// built now (when the model is loaded, before a context sizes the MoE cache); false when off or not applicable. The
// products named mtp_head_cut by the graph then go through the screen. release: the copies of the weights in
// [base, base + size), when their buffer is freed.
bool ggml_cuda_head_screen_prepare(const ggml_tensor * w, int device);
void ggml_cuda_head_screen_release(const void * base, size_t size);
// GGML_CUDA_HEAD_PRUNE (head-prune.cuh): the 4-bit copy of an LM head, built at load; released with its buffer
bool ggml_cuda_head_prune_prepare(const ggml_tensor * w, int device);
void ggml_cuda_head_prune_release(const void * base, size_t size);
bool ggml_cuda_head_prune_planar(const ggml_tensor * src0);
bool ggml_cuda_head_prune_planar_ptr(const void * data);
void ggml_cuda_head_prune_fix_get(const ggml_tensor * t, void * data, size_t offset, size_t size);
void ggml_cuda_head_prune_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// n (2 to GGML_CUDA_MMVQ_MULTI_MAX) products of the activation src1 by matrices of one type and width,
// in one launch; the rows of every matrix but the last must be a multiple of 8 (a block never spans two)
void ggml_cuda_mul_mat_vec_q_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0, ggml_tensor * const * dst,
        int n, const ggml_tensor * src1);

// HIP only. GGML_CUDA_GDN_HEAD: the products qkv and z of an activation (Q8_0, 2 to 8 columns), a row of qkv convolved (d_conv 4,
// state: 3 floats a channel, row ids[0] or 0) by the warp that computed it, and SiLU, into conv_out; the products
// themselves are written too
bool ggml_cuda_mul_mat_vec_q_conv_supported(const ggml_tensor * qkv, const ggml_tensor * z);
void ggml_cuda_mul_mat_vec_q_conv(ggml_backend_cuda_context & ctx, const ggml_tensor * qkv, const ggml_tensor * z,
        const float * state, const int32_t * ids, int64_t state_row, const float * w, float * conv_out);

int ggml_cuda_head_prune_choose(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
// MoE cache: one batched matvec over cached experts given by their entry addresses on the device (64 bits each, 0 for a
// row the cache does not hold: left untouched). Output row c is W[entries[c]] times activation row act_ids[c] (row c
// modulo act_rows without act_ids). act_q8 uses the padded q8_1 layout of quantize_row_q8_1_cuda. groups (optional, from
// 2 tokens: max_group, the most rows an entry can have): the routed rows of each entry in chunks of at most
// MOE_GROUP_COLS (moe_group_list), each chunk computed by one warp that decodes the weights once for its rows.
// GGML_CUDA_MOE4 (on by default; 0 turns it off): qwen4exp's MoE block of 1 to 8 tokens in 4 kernels (Citron's), experts on the device
struct ggml_cuda_moe4_args {
    const float * x; const void * router; bool router_bf16; const float * shared_router;
    const void * gate; const void * up; ggml_type gu_type; uint64_t gate_nb2, up_nb2;
    const void * down; ggml_type down_type; uint64_t down_nb2;
    const void * sgate; const void * sup; const void * sdown;
    float * out; int T; int n_used;
    char * scratch[4]; size_t scratch_size[4];   // a prompt (T > 8, moe-kf-prompt.cu): the outputs of gate, up, down and the activation, apart from each other (nullptr: not), which nothing writes or reads
    // with the expert cache (moe-cache.cu, ggml_cuda_moe4_cache_args): the card plans from the entries the host publishes
    // (table[expert]: the entry's address, 0 when not resident; role offsets up, gate, down), hands the host the ids and
    // its CPU rows (mail words: seq, slot, n_tokens, dev, mask lo, mask hi) and adds the rows the host computed (res)
    const uint64_t * table; uint64_t roff[3];
    void * h_act8; int32_t * h_ids; const float * h_res; const uint32_t * h_flag;
    uint32_t * d_seq; uint32_t * d_expect; uint32_t * mail; uint32_t slot;
    // DIAGNOSTIC GGML_CUDA_MOE4_VERIFY=1: each expert's first 64 bytes of gate and down (fp[e][2][64]), compared with the
    // weights the card read, after it read them; mismatches counted in fp_bad
    const uint8_t * fp; unsigned int * fp_bad;
    const uint32_t * defer_wait;
    const uint64_t * hplan; const uint32_t * hflag;   // the host's plan (cache, default)
    const uint64_t * tab;   // the address of every expert's up, gate and down (256 each), on the card, brought up to date between passes: no plan is waited for
    int32_t * m_ids;        // the layer's ids for the host, when it is asked for a plan all the same
    int32_t * tab_ids, * tab_ids_h; int tab_last;   // with it: the layers' ids (64 each) on the card, and on the host, where the pass's last layer (tab_last: how many they are) puts them all
    bool direct;   // with the card's address table: the host's plan gives every row an address (the cache's entry, or the expert's registered RAM), no CPU row
    bool staged;   // a prompt (T > 8) with the cache: the experts' addresses from ggml_cuda_moe_kf_stage
    const uint64_t * hplan2; const uint32_t * split_flag;   // SPLIT with the host's plan (2 tokens or more)
    unsigned long long * tl;   // DIAGNOSTIC: GGML_CUDA_MOE_TIMELINE's stamps (host plan only)   // the pass's first layer (cache): the previous pass's admissions landed when 0
};
bool ggml_cuda_moe4_supported(int64_t n_embd, int64_t n_ff, int64_t n_expert, int64_t n_used, ggml_type gu_type, ggml_type down_type);
void ggml_cuda_moe4(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a);
// the cache's part of the arguments for these expert tensors (host weights); false when the cache cannot serve them
bool ggml_cuda_moe4_cache_args(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                               const ggml_tensor * down, int n_tokens, ggml_cuda_moe4_args & a);

// GGML_CUDA_MOE_IDS_GROUPED (temporary): the most tokens of a MUL_MAT_ID sent to mmvq
int ggml_cuda_mmid_mmvq_max(ggml_type type, int cc);
bool ggml_cuda_mmid_grouped_on();

void ggml_cuda_moe_cache_mmv(
    ggml_type type0, const char * act_q8, const uint64_t * entries_dev, const int32_t * act_ids_dev,
    float * dst_dev, int64_t n_in, int64_t n_out, int64_t n_hits, int64_t act_rows, cudaStream_t stream,
    const int32_t * groups = nullptr, int max_group = 1, bool dense = false, uint32_t * side = nullptr);

// up * GLU(gate) for rows whose up and gate experts (two cache entries) are both resident.
void ggml_cuda_moe_cache_mmv_fused(
    ggml_type type0, const char * act_q8, const uint64_t * up_entries_dev,
    const uint64_t * gate_entries_dev, const int32_t * act_ids_dev,
    float * dst_dev, int64_t n_in, int64_t n_out, int64_t n_hits, int64_t act_rows,
    float up_min, float up_max, float gate_min, float gate_max,
    cudaStream_t stream, void * q8_dst = nullptr, int64_t q8_stride = 0, unsigned * q8_count = nullptr,
    const int32_t * groups = nullptr, int max_group = 1, bool dense = false, uint32_t * side = nullptr);

// GGML_CUDA_MOE_GU_DOWN (default on with HIP; 0: off): up / gate / SwiGLU, the q8_1 of the result and down of a hosted plan
// (entries {up, gate, down} x n_hits, then its chunk list at plan + 3 n_hits) in one launch; false when it does not apply
// (the caller launches the two kernels). chunk_cnt: 2 MOE_GROUP_MAX_ROWS words, zero.
bool ggml_cuda_moe_cache_mmv_gu_down(
    ggml_type gtype, ggml_type dtype, const char * act_q8, const uint64_t * plan, const int32_t * act_ids_dev, float * glu_dev,
    int64_t n_embd, int64_t n_ff, int64_t n_hits, int64_t act_rows, void * q8_mid, int64_t q8_stride, unsigned * q8_count,
    float * dst_dev, const int32_t * groups, int max_group, unsigned * chunk_cnt, cudaStream_t stream);

// The chunk list of a hosted MoE plan (written by the kernel that copies the plan to the device, read by the grouped
// kernels): [0] the chunk count, [1 + c] chunk c's row count (1 to MOE_GROUP_COLS), [1 + MOE_GROUP_MAX_ROWS +
// MOE_GROUP_COLS * c + k] its rows, increasing. A chunk is up to MOE_GROUP_COLS rows of one entry (the tokens routed to
// one expert), in order of their first row.
#define MOE_GROUP_MAX_ROWS 64
#define MOE_GROUP_COLS     4
#define MOE_GROUP_WORDS    (1 + MOE_GROUP_MAX_ROWS + MOE_GROUP_COLS * MOE_GROUP_MAX_ROWS)
// after the chunk list of a plan (8-byte aligned, in 32-bit words from its start): each chunk's entries {up, gate, down}
// (the plan's entries of its first row), written with the list: the kernels read a chunk's entry with the chunk, not
// after it (one dependent load less before the weights)
#define MOE_GROUP_ENTRIES_OFF ((MOE_GROUP_WORDS + 1) & ~1)
#define MOE_GROUP_WORDS_ALL   (MOE_GROUP_ENTRIES_OFF + 6 * MOE_GROUP_MAX_ROWS)
// written by moe_group_list in the padding word MOE_GROUP_WORDS when the entries follow the list
#define MOE_GROUP_ENT_MAGIC   0x544e45   // "ENT\0"
