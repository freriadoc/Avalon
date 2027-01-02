#pragma once

#include <array>

#include "common.h"
#include "llama.h"

#include "../../src/llama-ext.h" // llama_memory_report

#include <string>
#include <unordered_set>
#include <list>
#include <map>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <atomic>

// TODO: prevent including the whole server-common.h as we only use server_tokens
#include "server-common.h"
#include "file-lock.h" // unique_ptr member needs the complete type wherever server-task.h is used


enum server_task_type {
    SERVER_TASK_TYPE_COMPLETION,
    SERVER_TASK_TYPE_EMBEDDING,
    SERVER_TASK_TYPE_RERANK,
    SERVER_TASK_TYPE_DECISION,
    SERVER_TASK_TYPE_INFILL,
    SERVER_TASK_TYPE_CANCEL,
    SERVER_TASK_TYPE_CONTROL,
    SERVER_TASK_TYPE_NEXT_RESPONSE,
    SERVER_TASK_TYPE_METRICS,
    SERVER_TASK_TYPE_SLOT_GET,
    SERVER_TASK_TYPE_SLOT_SAVE,
    SERVER_TASK_TYPE_SLOT_RESTORE,
    SERVER_TASK_TYPE_SLOT_ERASE,
    SERVER_TASK_TYPE_GET_LORA,
    SERVER_TASK_TYPE_SET_LORA,
};

// TODO: change this to more generic "response_format" to replace the "format_response_*" in server-common
enum task_response_type {
    TASK_RESPONSE_TYPE_NONE, // llama.cpp native format
    TASK_RESPONSE_TYPE_OAI_CHAT,
    TASK_RESPONSE_TYPE_OAI_CMPL,
    TASK_RESPONSE_TYPE_OAI_RESP,
    TASK_RESPONSE_TYPE_OAI_ASR, // transcriptions API
    TASK_RESPONSE_TYPE_OAI_EMBD,
    TASK_RESPONSE_TYPE_ANTHROPIC,
};

enum stop_type {
    STOP_TYPE_NONE,
    STOP_TYPE_EOS,
    STOP_TYPE_WORD,
    STOP_TYPE_LIMIT,
};

struct task_params {
    bool stream          = false;
    bool include_usage   = false;
    bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
    bool return_tokens   = false;
    bool return_progress = false;

    int32_t sse_ping_interval = 30; // seconds between SSE comment pings while the stream stays silent, -1 disables

    int32_t n_keep    =  0; // number of tokens to keep from initial prompt
    int32_t n_discard =  0; // number of tokens after n_keep that may be discarded when shifting context, 0 defaults to half
    int32_t n_predict = -1; // new tokens to predict
    int32_t n_indent  =  0; // minimum line indentation for the generated text in number of whitespace characters
    int32_t n_cmpl    =  1; // number of completions to generate from this prompt

    int32_t n_cache_reuse = 0; // min chunk size to attempt reusing from the cache via KV shifting (0 = disabled)

    int64_t t_max_prompt_ms  = -1; // TODO: implement
    int64_t t_max_predict_ms = -1; // if positive, limit the generation phase to this time limit

    std::map<int, float> lora; // mapping adapter ID -> scale

    std::vector<std::string> antiprompt;
    std::vector<std::string> response_fields;

    bool timings_per_token   = false;
    bool post_sampling_probs = false;

    struct common_params_sampling sampling;
    struct common_params_speculative speculative;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;

    // realtime control (SERVER_TASK_TYPE_CONTROL)
    std::string        control_action;
    std::string        control_cmpl_id;

    // reported in generation_settings, parsing itself is owned by the chat session
    common_chat_format      chat_format      = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    common_reasoning_format reasoning_format = COMMON_REASONING_FORMAT_NONE;

    // message spans for checkpointing
    common_chat_msg_spans message_spans;

    // Embeddings
    int32_t embd_normalize = 2; // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    json format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const;
    json to_json(bool only_metrics = false) const;
};

// struct for tracking the state of a task (e.g., for streaming)
struct task_result_state {
    // tracking diffs for partial tool calls
    std::vector<common_chat_msg_diff> diffs;
    common_chat_session chat_session; // owns all parsing for this generation
    common_chat_msg chat_msg;
    std::vector<std::string> generated_tool_call_ids;
    std::unordered_set<size_t> sent_tool_call_names;

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    bool thinking_block_started = false;
    bool text_block_started = false;

    // for OpenAI Responses streaming API
    bool oai_resp_created = false;
    const std::string oai_resp_id;
    const std::string oai_resp_reasoning_id;
    const std::string oai_resp_message_id;
    std::string oai_resp_fc_id; // function call ID for current args delta

    task_result_state(common_chat_session session = {});

    // parse partial tool calls and update the internal state
    common_chat_msg update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls = false);
};

struct server_task {
    int id = -1; // to be filled by server_queue

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // used when there are multiple prompts (batch request)

    // used by SERVER_TASK_TYPE_CANCEL
    int id_target = -1;
    int id_slot   = -1;

    // used by parallel sampling (multiple completions from same prompt)
    int id_parent  = -1;
    // temporary store of child tasks for scheduling
    // note: accessing to elements is invalid after the task is moved to server_slot
    std::vector<server_task> child_tasks;
    // if set on a parent, the children have their own prompt and only share its first n_tokens_shared tokens
    int32_t n_tokens_shared = 0;

    // used by SERVER_TASK_TYPE_INFERENCE
    task_params   params;
    server_tokens tokens;

    // only used by CLI, this allow tokenizing CLI inputs on server side
    // we need this because mtmd_context and vocab are not accessible outside of server_context
    bool                    cli = false;

    // the server's warm-up at load (post_spec_warmup): every draft length once, all accepted; no one reads its result
    bool spec_warm = false;
    // after it: the steps that time a step by the rows of its tree (common_speculative_timed_steps)
    bool spec_timed = false;
    std::string             cli_prompt;
    std::vector<raw_buffer> cli_files;

    server_task_type type;

    // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE
    struct slot_action {
        int id_slot;
        std::string filename;
        std::string filepath;
    };
    slot_action slot_action;

    // used by SERVER_TASK_TYPE_METRICS
    bool metrics_reset_bucket = false;

    // used by SERVER_TASK_TYPE_DECISION
    // where to read the model output of each option, exactly one of the two lists is used
    struct decision {
        std::vector<llama_token> labels;       // logits of these tokens, at the last prompt token
        std::vector<int32_t>     label_groups; // if set, number of labels per output, the output is their max
        std::vector<int32_t>     markers;      // embeddings[column] at these prompt positions
        int32_t                  column = 0;
        // if set, embeddings is [q | k], and the output is instead the scaled dot product of q[pointer] and k[marker]
        int32_t                  pointer = -1;

        // first prompt position that is read, -1 if none
        int32_t pos_first() const {
            int32_t pos = pointer;
            for (const int32_t marker : markers) {
                pos = pos < 0 ? marker : std::min(pos, marker);
            }
            return pos;
        }

        // for a joint head: one value per prompt token, see llama_batch_ext_set_decision_order()
        // the scores are the first n_scores rows of the embeddings
        std::vector<int32_t> order;
        int32_t              n_scores = 0;
    };
    decision decision;

    // used by SERVER_TASK_TYPE_SET_LORA
    std::map<int, float> set_lora; // mapping adapter ID -> scale

    server_task() = default;

    server_task(server_task_type type) : type(type) {}

    int32_t n_tokens() const {
        return tokens.size();
    }

    bool need_embd() const {
        switch (type) {
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.markers.empty() || !decision.order.empty();
            default:
                return false;
        }
    }

    bool need_logits() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                return true;
            case SERVER_TASK_TYPE_DECISION:
                return !decision.labels.empty();
            default:
                return false;
        }
    }

    bool need_sampling() const {
        switch (type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                return true;
            default:
                return false;
        }
    }

    // utility function
    static std::unordered_set<int> get_list_id(const std::vector<server_task> & tasks) {
        std::unordered_set<int> ids(tasks.size());
        for (size_t i = 0; i < tasks.size(); i++) {
            ids.insert(tasks[i].id);
            for (auto & child : tasks[i].child_tasks) {
                ids.insert(child.id);
            }
        }
        return ids;
    }

    void apply_chat_session(const common_chat_session & session) {
        if (!session.has_template()) {
            return;
        }

        session.apply_sampling(params.sampling);
        params.chat_format = session.format();
        params.antiprompt.insert(params.antiprompt.end(), session.additional_stops().begin(), session.additional_stops().end());
        params.message_spans = tokens.find_message_spans(session.message_delimiters());
    }

    void add_child(int id_parent, int id_child) {
        server_task copy;

        copy.id        = id_child;
        copy.id_parent = id_parent;
        copy.params    = params;
        copy.type      = type;
        copy.tokens    = tokens.clone();
        copy.id_slot   = -1; // child tasks cannot specify slot

        // use different sampling seed for each child
        // note: https://github.com/ggml-org/llama.cpp/pull/18700#discussion_r2675115723
        if (copy.params.sampling.seed != LLAMA_DEFAULT_SEED) {
            copy.params.sampling.seed += (uint32_t)child_tasks.size() + 1;
        }

        child_tasks.push_back(std::move(copy));
    }

    bool is_parent() const {
        return child_tasks.size() > 0;
    }

    bool is_child() const {
        return id_parent != -1;
    }
};

struct result_prompt_progress {
    int32_t total = 0;
    int32_t cache = 0;
    int32_t processed = 0;
    int64_t time_ms = 0;

    json to_json() const;
};

struct server_task_result {
    int id           = -1;
    int id_slot      = -1;

    // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
    size_t index = 0; // to be used for batched tasks

    virtual bool is_error() {
        // only used by server_task_result_error
        return false;
    }
    virtual bool is_stop() {
        // only used by server_task_result_cmpl_*
        return true;
    }
    virtual void update(task_result_state &) {
        // only used by server_task_result_cmpl_*
    }
    virtual json to_json() = 0;
    virtual ~server_task_result() = default;
    virtual server_task_result * clone() const {
        GGML_ABORT("not implemented for this task type");
    }
};

// using shared_ptr for polymorphism of server_task_result
using server_task_result_ptr = std::unique_ptr<server_task_result>;

struct completion_token_output {
    llama_token tok;
    float prob;
    std::string text_to_send;
    struct prob_info {
        llama_token tok;
        std::string txt;
        float prob;
    };
    std::vector<prob_info> probs;

    json to_json(bool post_sampling_probs) const;

    static json probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs);

    static float logarithm(float x);

    static std::vector<unsigned char> str_to_bytes(const std::string & str);

};

struct server_task_result_cmpl_final : server_task_result {
    common_chat_input content;
    llama_tokens tokens;

    bool stream;
    bool include_usage;
    server_slot_stats stats;
    std::string prompt;

    bool truncated;
    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;
    int32_t n_tokens_cached;
    bool has_new_line;
    std::string stopping_word;
    stop_type stop = STOP_TYPE_NONE;

    bool post_sampling_probs;
    std::vector<completion_token_output> probs_output;
    std::vector<std::string>  response_fields;

    task_params generation_params;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    common_chat_msg    oaicompat_msg; // to be populated by update()

    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // for OpenAI Responses API
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;

    virtual bool is_stop() override {
        return true; // in stream mode, final responses are considered stop
    }

    virtual json to_json() override;

    virtual void update(task_result_state & state) override {
        is_updated = true;
        oaicompat_msg = state.update_chat_msg(content, false, oaicompat_msg_diffs);

        oai_resp_id = state.oai_resp_id;
        oai_resp_reasoning_id = state.oai_resp_reasoning_id;
        oai_resp_message_id = state.oai_resp_message_id;
    }

    json to_json_non_oaicompat();

    json usage_json_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_chat_stream();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_resp_stream();

    json to_json_oaicompat_asr();

    json to_json_anthropic();

    json to_json_anthropic_stream();
};

struct server_task_result_cmpl_partial : server_task_result {
    common_chat_input content;
    llama_tokens      tokens;

    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;

    bool post_sampling_probs;
    bool is_progress = false;
    bool is_begin = false; // whether to send 200 status to HTTP client (begin of SSE stream)
                           // ref: https://github.com/ggml-org/llama.cpp/pull/23884
    completion_token_output prob_output;
    server_slot_stats stats;
    result_prompt_progress progress;

    // response formatting
    bool               verbose  = false;
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    std::vector<common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // Streaming state copied from task_result_state for this chunk
    bool thinking_block_started = false;
    bool text_block_started     = false;

    // for OpenAI Responses API
    bool oai_resp_created = false;
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;
    std::string oai_resp_fc_id;

    // for Anthropic API: track if any reasoning content has been generated
    bool anthropic_has_reasoning = false;

    virtual bool is_stop() override {
        return false; // in stream mode, partial responses are not considered stop
    }

    virtual void update(task_result_state & state) override;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();

    json to_json_oaicompat_chat();

    json to_json_oaicompat_resp();

    json to_json_oaicompat_asr();

    json to_json_anthropic();
};

struct server_task_result_embd : server_task_result {
    std::vector<std::vector<float>> embedding;

    int32_t n_tokens;

    // response formatting
    task_response_type res_type = TASK_RESPONSE_TYPE_NONE;

    virtual json to_json() override;

    json to_json_non_oaicompat();

    json to_json_oaicompat();
};

struct server_task_result_rerank : server_task_result {
    float score = -1e6;

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_decision : server_task_result {
    std::vector<float> scores; // one raw model output per option

    int32_t n_tokens;

    virtual json to_json() override;
};

struct server_task_result_error : server_task_result {
    error_type err_type = ERROR_TYPE_SERVER;
    std::string err_msg;

    // for ERROR_TYPE_EXCEED_CONTEXT_SIZE
    int32_t n_prompt_tokens = 0;
    int32_t n_ctx           = 0;

    virtual bool is_error() override {
        return true;
    }

    virtual json to_json() override;
};

// used by /metrics API
struct server_task_result_metrics : server_task_result {
    // these are immediate stats, not accumulated (server_metrics is cumulative)
    int n_processing_slots = 0;
    int n_tasks_deferred = 0;

    server_metrics metrics;

    // the memory composition and the expert cache's counters, taken when the request was served
    llama_memory_report report;

    virtual json to_json() override;

    struct metric_item {
        std::string name;
        std::string description;
        double value; // prometheus values are always float64
    };
    std::string to_metrics();
};

// used by /slots API
struct server_task_result_slots : server_task_result {
    int n_idle_slots = 0;

    // while we can also use std::vector<server_slot> this requires copying the slot object which can be quite messy
    // therefore, we use json to temporarily store the slot.to_json() result
    json slots_data = json::array();

    virtual json to_json() override;
};

struct server_task_result_slot_save_load : server_task_result {
    std::string filename;
    bool is_save; // true = save, false = load

    size_t n_tokens;
    size_t n_bytes;
    double t_ms;

    virtual json to_json() override;
};

struct server_task_result_slot_erase : server_task_result {
    size_t n_erased;

    virtual json to_json() override;
};

struct server_task_result_control : server_task_result {
    bool        success = false;
    std::string message; // optional detail when success is false

    virtual json to_json() override {
        json out = json { { "success", success } };
        if (!message.empty()) {
            out["message"] = message;
        }
        return out;
    }
};

struct server_task_result_get_lora : server_task_result {
    struct lora {
        common_adapter_lora_info info;
        std::string  alora_invocation_string;
        llama_tokens alora_invocation_tokens;
    };
    std::vector<lora> loras;

    virtual json to_json() override;
};

struct server_task_result_apply_lora : server_task_result {
    virtual json to_json() override;
};

struct server_prompt {
    server_tokens tokens;

    std::list<common_prompt_checkpoint> checkpoints;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
        };
    }
};

struct server_prompt_data {
    std::vector<uint8_t> main;
    std::vector<uint8_t> drft;

    // bytes in RAM
    size_t size() const {
        return main.size() + drft.size();
    }
};

// a slot's link to the write-through disk entry its state was loaded from or last saved to (--cache-disk-min-mib)
struct server_disk_ref {
    uint64_t id  = 0; // 0 = none
    uint64_t gen = 0; // the entry's generation at that time: a later update by another slot makes the link stale

    void clear() { id = 0; gen = 0; }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // a disk entry: the state lives in the folder disk_dir - {tgt,dft} written by llama_state_seq_save_dir, or by
    // llama_state_dir_spill out of this entry's own buffers - with the checkpoints as
    // ckpt_<pos_max>_{tgt,dft,spec}.bin. It got there because the state was too big for the RAM cache, because the RAM
    // cache evicted it, or, under --cache-disk-all, as soon as it was saved. Only that last kind also holds the state
    // and the checkpoints' data in RAM; a folder that holds no state in RAM holds nothing and the checkpoint sizes
    // are in disk_ckpt_sizes. Losing a state from RAM under memory pressure deletes nothing on disk
    std::string disk_dir{};
    uint64_t    disk_id    = 0;
    // folder taken over from the entry this state replaces (alloc): the spill below appends to it instead of
    // writing a new one in full
    bool        disk_append = false;
    uint64_t    disk_gen   = 0;
    size_t      disk_bytes = 0;
    bool        disk_dft   = false;
    std::vector<std::array<size_t, 3>> disk_ckpt_sizes{};

    // what a handed-over folder holds, as save_disk sees it: the checkpoint table of the replaced entry (in
    // disk_ckpt_sizes order) and the token count of the state the folder covers. the spill extending that folder
    // keeps a checkpoint file only if it matches one of these, the same rule save_disk has. the spill consumes
    // them: afterwards the folder matches this entry's own table
    struct disk_ckpt_desc {
        llama_pos pos_min  = 0;
        llama_pos pos_max  = 0;
        int64_t   n_tokens = 0;
    };
    std::vector<disk_ckpt_desc> disk_ckpt_descs{};
    size_t disk_ckpt_tokens = 0;

    // --cache-media-throwaway: this state came from a prompt containing media that has not been seen often enough to
    // be worth keeping. It holds RAM, it is the first thing evicted, and it never gets a folder: under pressure it is
    // dropped instead of spilled. Set where the state is saved, see media_admit
    bool throwaway = false;

    // the layout a folder save would write for this RAM state (llama_state_dir_capture), so that eviction can spill
    // it to disk without a context: [0] = target, [1] = draft. Set when the state was saved while --cache-disk-dir
    // was on; empty when there is no disk tier, when the state has no draft, or when the capture failed
    std::array<std::vector<uint8_t>, 2> dir_cap{};

    bool on_disk() const {
        return !disk_dir.empty();
    }

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt.size();
        }

        return res;
    }
};

// the prompt cache's staging: ordinary memory, or pinned host memory when a buffer type is given (set_pinned)
struct server_stage_buffer {
    server_stage_buffer() = default;
    server_stage_buffer(const server_stage_buffer &) = delete;
    server_stage_buffer & operator=(const server_stage_buffer &) = delete;
    ~server_stage_buffer() { clear(); }

    uint8_t * data()  const { return ptr; }
    size_t    size()  const { return n; }
    bool      empty() const { return n == 0; }

    void clear();
    void alloc(size_t size, ggml_backend_buffer_type_t buft);   // the former content is lost; throws std::bad_alloc
    void swap(server_stage_buffer & other);

private:
    std::vector<uint8_t>  mem;
    ggml_backend_buffer_t buf = nullptr;
    uint8_t *             ptr = nullptr;
    size_t                n   = 0;
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
        spill_thread = std::thread(&server_prompt_cache::spill_worker_main, this);
    }

    // the worker finishes the spills it has queued (their folders are complete on disk, and are adopted or reclaimed
    // by the next start like any other) and exits
    ~server_prompt_cache() {
        if (copy_thread.joinable()) {
            copy_thread.join();
        }
        if (grow_thread.joinable()) {
            grow_thread.join();
        }
        {
            std::lock_guard<std::mutex> lk(spill_mu);
            spill_stop = true;
        }
        spill_cv.notify_all();
        if (spill_thread.joinable()) {
            spill_thread.join();
        }
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // write evicted entries to dir instead of dropping them; limit_disk_mib = 0 means no disk limit
    // persist: keep the e<id> folders (they are adopted by adopt_disk) instead of deleting them
    void set_disk(const std::string & dir, int32_t limit_disk_mib, bool persist = false);

    // --cache-disk-persist: adopt the folders of an earlier run whose side-car metadata matches fingerprint, and
    // write the metadata of every folder saved from now on. has_mtmd: the server has an mmproj loaded
    void adopt_disk(const json & fingerprint, bool has_mtmd);

    // prompts shorter than this many tokens are not saved; 0 = save all
    size_t min_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // A save off the slot's path (save_begin, save_end; after abb327587 of nv-defaults, 12 Dec.): the state read into
    // staging buffers kept from one save to the next (their pages exist: a fresh zeroed vector of a 19k prompt's 278 MiB
    // cost 153 ms of zeroing and page faults before the prompt on an RTX 3090 host), the checkpoints the slot loses moved
    // into the entry (their copy: 47 ms for 73 MiB), and the entry's memory allocated and copied from the staging by a
    // thread of its own while the slot computes. The thread touches the pending entry's data only; the server's thread
    // waits for it (finish_pending) before the staging is written again, before a load that could take the pending
    // entry, before alloc and before the cache is destroyed; no timer. Without a disk tier only (--cache-disk-dir: the
    // former save). LLAMA_PROMPT_CACHE_SYNC=1: the former save (alloc, checkpoints copied), to compare
    static bool sync_mode();

    // the slot's state to be read into stage_main / stage_drft (sizes as given), then save_end: 1; nothing to save: 0;
    // -1: to be saved by alloc (a disk tier, or the staging would not fit in the cache's limit next to the entry: the
    // staging counts in the cache's size, and is freed). n_keep: the slot keeps its first n_keep tokens (the prefix
    // shared with its next prompt): its checkpoints over more tokens move into the entry, the others are copied
    int  save_begin(server_prompt & prompt, int n_keep, size_t size_main, size_t size_drft, bool throwaway);
    void save_end();

    // the pending entry copied and in the cache
    void finish_pending();

    // tokens is a prefix of an entry, the pending one included (the save would be skipped: make_room)
    bool has(const server_tokens & tokens) const;

    // drop entries that match the tokens or contain them as a prefix (erased slot)
    void erase(const server_tokens & tokens);

    // when a slot is released: the staging grown to its state's size (an eighth more) by a thread of its own, its pages
    // touched while the server answers or idles, so that the next save does not zero them before its prompt (19k:
    // 278 MiB, ~190 ms on an RTX 3090 host); taken by the next save_begin (finish_grow). Nothing when the staging is
    // large enough, under the sync mode, with a disk tier, or when the entry and the staging would not fit the limit
    void stage_reserve(size_t size_main, size_t size_drft);
    void finish_grow();

    // pinned host memory for the staging on NVIDIA cards: the state's read is one DMA per tensor instead of the driver's
    // copy through its own pinned buffer. Not on HIP (KFD's limit on registered memory, which the experts fill).
    // LLAMA_STAGE_PINNED=0: ordinary memory
    static ggml_backend_buffer_type_t stage_pinned_buft();
    ggml_backend_buffer_type_t stage_buft = stage_pinned_buft();

    server_stage_buffer stage_main;
    server_stage_buffer stage_drft;

    server_prompt_cache_state pending;
    bool    pending_on    = false;
    bool    pending_ok    = false;
    size_t  pending_main  = 0;
    size_t  pending_drft  = 0;
    size_t  pending_bytes = 0;
    int64_t pending_us    = 0;
    int     pending_cpus  = 0;
    std::thread copy_thread;
    std::atomic<bool> copy_done{false};   // set by copy_thread at its end

    server_stage_buffer grow_main;   // written by grow_thread only until finish_grow
    server_stage_buffer grow_drft;
    size_t      grow_bytes = 0;       // their planned size (counted in size())
    std::thread grow_thread;

    // longest common prefix of tokens with any cached prompt (0 if none)
    size_t best_lcp(const server_tokens & tokens, int lcp_slot, size_t slot_size) const;

    bool load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot,
              server_disk_ref * ref = nullptr);

    // the smallest state worth keeping on disk (needs disk_dir): an over-RAM state goes straight to a folder instead
    // of RAM, and an evicted RAM state below this is dropped rather than spilled. 0 = every state
    size_t disk_min_bytes = 0;

    bool use_disk(size_t state_size) const {
        // a threshold of 0 means no threshold, as it does for --cache-disk-max-mib (0 - no cap) and
        // --cache-min-tokens (0 - keep all). The tier is off when no folder is named.
        return !disk_dir.empty() && state_size >= disk_min_bytes;
    }

    // too big for the RAM cache and worth keeping: this state goes to a folder as soon as it is saved, with no RAM
    // copy. Anything that fits the RAM cache stays there and reaches disk only if it is evicted
    bool needs_disk(size_t state_size) const {
        return use_disk(state_size) && limit_size > 0 && state_size > limit_size;
    }

    // write-through save of the slot's state to a folder entry, updating the entry of ref in place when possible
    bool save_disk(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, server_disk_ref & ref);

    // --cache-disk-all: gives the folder entry just saved by save_disk (ref) room for its state in RAM, sized here
    // and filled by the caller from the context; nullptr if there is no such entry or it is over the RAM budget
    server_prompt_cache_state * keep_ram(const server_disk_ref & ref, const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft);

    // --cache-disk-all: a state worth a folder gets one as soon as it is saved, and keeps its RAM as well
    bool disk_all = false;
    bool async_save = true;  // states too big for RAM go through the spill worker (default); --cache-disk-sync-save turns it off
    bool write_yield_on = false; // --cache-disk-write-yield: background disk-cache writes wait while a load reads a folder

    // --cache-media-throwaway N: 0 = off. A prompt containing media is saved as throwaway until the same media prefix
    // has been seen N distinct times. Returns true when this save is throwaway, and records the sighting either way
    size_t media_throwaway = 0;
    bool media_admit(const server_prompt & prompt);
    bool extends_kept_entry(const server_prompt & prompt) const;

    void update();

    // hands a just-filled entry to the spill worker (see spill_to_disk)
    void   spill_entry(server_prompt_cache_state * cur);
    void   forget(server_prompt_cache_state * cur);     // drops an entry alloc() just made, unwritable from RAM

    // shutdown with --cache-disk-persist: hand every RAM entry to disk. Each step gives up one entry's
    // RAM, spilling it to a folder when it is worth one; throwaway and below-min-mib entries are dropped,
    // they must not or need not survive the restart anyway
    void spill_all();

    std::string disk_dir;
    // lock on <disk_dir>/.lock, held while this folder set is ours. the folder set is locked for the whole
    // run, so the lock goes with the cache: router mode loads and unloads models
    std::unique_ptr<common_file_lock> disk_lock;
    size_t      limit_disk = 0; // bytes, 0 = no limit
    size_t      disk_seq  = 0;

    // written into every e<id> folder as soon as it is created and before any state goes into it, so that a folder
    // left by a save that died half way is still recognisable as ours and gets reclaimed rather than leaked
    static constexpr const char * disk_marker = ".prompt-cache";

private:
    size_t disk_size() const;
    // free one entry's RAM; returns the prompt tokens removed from the RAM token count, 0 if nothing held RAM
    size_t free_ram_one();
    // the RAM cache is dropping this entry and it belongs on disk: write its folder from the buffers it holds, using
    // the layout captured when the state was saved, then give up the RAM. Anything that cannot be written is dropped
    void   spill_to_disk(std::list<server_prompt_cache_state>::iterator it);
    // async spill: the folder write runs on spill_thread; the entry is out of states until commit_spills() rejoins it
    struct spill_job {
        server_prompt_cache_state st;   // owns the state's RAM until the write ends
        size_t ram_bytes = 0;
        bool   ok        = false;
        int64_t yield_us = 0;           // time this job has spent yielding to loads, bounded below
    };
    void   spill_write(spill_job & job);      // worker thread: touches only the job, never the cache's lists
    void   spill_yield(spill_job & job);      // worker thread: wait while a load reads a folder
    void   spill_worker_main();
    void   commit_spills();                   // caller holds the cache lock: applies the finished spills
    void   drain_spills();                    // caller holds the cache lock: waits for all queued spills, then commits
    bool   make_folder_dir(server_prompt_cache_state & st);
    std::thread                spill_thread;
    std::mutex                 spill_mu;
    std::condition_variable    spill_cv;      // wakes the worker
    std::condition_variable    spill_done_cv; // wakes drain_spills

    // write yield (--cache-disk-write-yield, off by default): a load reads its folder on the request path, a
    // spill writes in the background, and the volume does about half the rate for each when both run at once.
    // while a load runs (load_busy > 0, kept by load_disk for its whole body) the worker pauses between the
    // writes it controls
    std::mutex                   load_mtx;
    std::condition_variable      load_cv;       // wakes the worker when the last load finishes
    int32_t                      load_busy = 0; // loads in flight, guarded by load_mtx
    std::deque<std::unique_ptr<spill_job>> spill_queue;     // waiting for the worker
    std::deque<std::unique_ptr<spill_job>> spill_finished;  // written, waiting for commit_spills
    size_t spill_pending = 0;                 // queued or being written
    size_t spill_ram     = 0;                 // RAM held by spills not yet written (guarded by spill_mu)
    bool   spill_stop    = false;
    // make this entry's e<id> folder and put the ownership marker down before any state;
    // false if the folder or the marker could not be written (reason already logged)
    bool   new_folder(server_prompt_cache_state & st);
    bool   has_ram_entry() const;
    bool   load_disk(server_prompt_cache_state & st, server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);
    bool   over_disk_limit(const server_prompt_cache_state & st) const;
    void   enforce_disk_limit(const server_prompt_cache_state * keep);
    void   write_disk_meta(const server_prompt_cache_state & st, const llama_tokens & tokens) const;
    bool   adopt_one(const std::string & dir, const json & fingerprint, bool has_mtmd);
    json     disk_fingerprint; // null unless --cache-disk-persist
    void   evict_oldest();
    std::list<server_prompt_cache_state>::iterator drop(std::list<server_prompt_cache_state>::iterator it);

    // the part of a prompt the cache could reuse again - everything up to and including its last media chunk, each
    // chunk keyed by its id (see tokens_for_save_dir), so the same media matches and different media does not.
    // 0 means the prompt has no media
    static uint64_t media_key(const server_prompt & prompt);

    // sightings of media prefixes, newest at media_cur. Fixed size so a busy server cannot grow it: forgetting a
    // prefix costs a continuing conversation one turn of caching, and nothing else. size is the prompt length of
    // the last sighting, so saving the very same prompt again does not count as a new one
    struct media_sighting {
        uint64_t key  = 0;
        uint32_t n    = 0;
        uint32_t size = 0;
    };

    std::vector<media_sighting> media_ring = std::vector<media_sighting>(1u << 16);
    size_t media_cur = 0;
};

// used exclusively by router mode
struct server_task_result_router : server_task_result {
    json data;
    virtual json to_json() override { return data; }
    virtual server_task_result * clone() const override {
        return new server_task_result_router(*this);
    }
};
