#pragma once

// tensor-parallel decode: post-load slicing of the rank-local weight families
// for qwen4exp. The pack loads unmodified; this runs after load_all_data.

#include <cstddef>
#include <cstdint>
#include <string>

struct ggml_backend;
struct ggml_context;
struct ggml_tensor;
struct ggml_cuda_vtopk_row;
struct llama_model_base;
struct llama_model_loader;

// slices the loaded tensors down to `rank` of `nranks` (pointer surgery for contiguous
// row slices, gather into a private buffer for multi-segment and column families) and
// then localizes the model hparams. call right after load_all_data, before ctx creation
bool llama_tp_post_load(llama_model_base & model, llama_model_loader & ml,
                        int rank, int nranks, std::string & err);
// when LLAMA_TP_VOCAB_SPLIT slices rank 0's output.weight to half the vocabulary, remember the shard file path
// and offset of the full tensor so llama_model::cut_mtp_head() can still cut any target vocab id at load time
bool llama_tp_get_output_source(const struct ggml_tensor * output, std::string & path, size_t & offs,
                                int64_t & full_rows, int & type, size_t & row_bytes);
void llama_tp_erase_output_source(const struct ggml_tensor * output);
// wraps a rank's partial hidden state with GGML_OP_TP_ADD_PEER when the rank pair is active: every batch exchanges,
// in rounds of up to 1024 rows
struct ggml_tensor * llama_tp_wrap(struct ggml_context * ctx, struct ggml_tensor * cur, int64_t n_tokens);

#ifdef __cplusplus
extern "C" {
#endif
void llama_tp_set_rank(int r);
void llama_tp_check(void);
void llama_tp_share_ple_set(void * data, size_t bytes);
void * llama_tp_share_ple_get(size_t bytes);
bool llama_tp_expert_split_on(void);
bool llama_tp_vocab_split_on(void);
bool llama_tp_draft_on(void);

// Backend-agnostic proc wrappers resolved via ggml_backend_reg_get_proc_address so libllama
// stays decoupled from libggml-cuda (CPU-only, Metal, Vulkan, and dynamic backend builds).
bool llama_tp_vtopk_reserve(struct ggml_backend * backend, int64_t ncols);
const struct ggml_cuda_vtopk_row * llama_tp_vtopk_async(struct ggml_backend * backend, const struct ggml_tensor * t,
                                                        int32_t n_rows, int32_t id_off);
bool llama_tp_vtopk_fetch(struct ggml_backend * backend, int32_t n_rows, int64_t ncols, float * dst,
                          int64_t dst_stride);
void llama_h2d_batch_begin(void);
void llama_h2d_batch_end(void);
#ifdef __cplusplus
}
#endif
