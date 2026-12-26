#include "server-task.h"

#ifdef __linux__
#include <sched.h>
#endif

#include <algorithm>
#include <atomic>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <cinttypes>
#include <unordered_set>

#include <sys/stat.h>
#include <cerrno>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "build-info.h"
#include "server-chat.h"
#include "chat.h"
#include "common.h"
#include "file-lock.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "server-common.h"

#include <cmath>
#include <cstdio>
#include <set>
#include <sstream>

//
// task_params
//

json task_params::format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const {
    json data = json::array();
    for (const auto & lb : logit_bias) {
        data.push_back(json{
            {"bias", lb.bias},
            {"token", lb.token},
        });
    }
    return data;
}

json task_params::to_json(bool only_metrics) const {
    std::vector<std::string> samplers;
    samplers.reserve(sampling.samplers.size());
    for (const auto & sampler : sampling.samplers) {
        samplers.emplace_back(common_sampler_type_to_str(sampler));
    }

    json lora = json::array();
    for (auto & it : this->lora) {
        lora.push_back({{"id", it.first}, {"scale", it.second}});
    }

    if (only_metrics) {
        return json {
            {"seed",                      sampling.seed},
            {"temperature",               sampling.temp},
            {"dynatemp_range",            sampling.dynatemp_range},
            {"dynatemp_exponent",         sampling.dynatemp_exponent},
            {"top_k",                     sampling.top_k},
            {"top_p",                     sampling.top_p},
            {"min_p",                     sampling.min_p},
            {"top_n_sigma",               sampling.top_n_sigma},
            {"xtc_probability",           sampling.xtc_probability},
            {"xtc_threshold",             sampling.xtc_threshold},
            {"typical_p",                 sampling.typ_p},
            {"repeat_last_n",             sampling.penalty_last_n},
            {"repeat_penalty",            sampling.penalty_repeat},
            {"presence_penalty",          sampling.penalty_present},
            {"frequency_penalty",         sampling.penalty_freq},
            {"dry_multiplier",            sampling.dry_multiplier},
            {"dry_base",                  sampling.dry_base},
            {"dry_allowed_length",        sampling.dry_allowed_length},
            {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
            {"mirostat",                  sampling.mirostat},
            {"mirostat_tau",              sampling.mirostat_tau},
            {"mirostat_eta",              sampling.mirostat_eta},
            {"adaptive_target",           sampling.adaptive_target},
            {"adaptive_decay",            sampling.adaptive_decay},
            {"max_tokens",                n_predict},
            {"n_predict",                 n_predict}, // TODO: deduplicate?
            {"n_keep",                    n_keep},
            {"n_discard",                 n_discard},
            {"ignore_eos",                sampling.ignore_eos},
            {"stream",                    stream},
            {"n_probs",                   sampling.n_probs},
            {"min_keep",                  sampling.min_keep},
            {"chat_format",               common_chat_format_name(chat_format)},
            {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
            {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
            {"generation_prompt",         sampling.generation_prompt},
            {"samplers",                  samplers},
            {"speculative.types",         common_speculative_type_name_str(speculative.types)},
            {"timings_per_token",         timings_per_token},
            {"post_sampling_probs",       post_sampling_probs},
            {"backend_sampling",          sampling.backend_sampling},
            {"lora",                      lora},
        };
    }

    auto grammar_triggers = json::array();
    for (const auto & trigger : sampling.grammar_triggers) {
        server_grammar_trigger ct(trigger);
        grammar_triggers.push_back(ct.to_json());
    }

    return json {
        {"seed",                      sampling.seed},
        {"temperature",               sampling.temp},
        {"dynatemp_range",            sampling.dynatemp_range},
        {"dynatemp_exponent",         sampling.dynatemp_exponent},
        {"top_k",                     sampling.top_k},
        {"top_p",                     sampling.top_p},
        {"min_p",                     sampling.min_p},
        {"top_n_sigma",               sampling.top_n_sigma},
        {"xtc_probability",           sampling.xtc_probability},
        {"xtc_threshold",             sampling.xtc_threshold},
        {"typical_p",                 sampling.typ_p},
        {"repeat_last_n",             sampling.penalty_last_n},
        {"repeat_penalty",            sampling.penalty_repeat},
        {"presence_penalty",          sampling.penalty_present},
        {"frequency_penalty",         sampling.penalty_freq},
        {"dry_multiplier",            sampling.dry_multiplier},
        {"dry_base",                  sampling.dry_base},
        {"dry_allowed_length",        sampling.dry_allowed_length},
        {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
        {"dry_sequence_breakers",     sampling.dry_sequence_breakers},
        {"mirostat",                  sampling.mirostat},
        {"mirostat_tau",              sampling.mirostat_tau},
        {"mirostat_eta",              sampling.mirostat_eta},
        {"adaptive_target",           sampling.adaptive_target},
        {"adaptive_decay",            sampling.adaptive_decay},
        {"stop",                      antiprompt},
        {"max_tokens",                n_predict},
        {"n_predict",                 n_predict}, // TODO: deduplicate?
        {"n_keep",                    n_keep},
        {"n_discard",                 n_discard},
        {"ignore_eos",                sampling.ignore_eos},
        {"stream",                    stream},
        {"logit_bias",                format_logit_bias(sampling.logit_bias)},
        {"n_probs",                   sampling.n_probs},
        {"min_keep",                  sampling.min_keep},
        {"grammar",                   common_grammar_value(sampling.grammar)},
        {"grammar_lazy",              sampling.grammar_lazy},
        {"grammar_triggers",          grammar_triggers},
        {"preserved_tokens",          sampling.preserved_tokens},
        {"chat_format",               common_chat_format_name(chat_format)},
        {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
        {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
        {"generation_prompt",         sampling.generation_prompt},
        {"samplers",                  samplers},
        {"speculative.types",         common_speculative_type_name_str(speculative.types)},
        {"timings_per_token",         timings_per_token},
        {"post_sampling_probs",       post_sampling_probs},
        {"backend_sampling",          sampling.backend_sampling},
        {"lora",                      lora},
    };
}

//
// task_result_state
//
task_result_state::task_result_state(common_chat_session session)
    : chat_session(std::move(session))
    , chat_msg(chat_session.msg())
    , oai_resp_id("resp_" + random_string())
    , oai_resp_reasoning_id("rs_" + random_string())
    , oai_resp_message_id("msg_" + random_string()) {
}

common_chat_msg task_result_state::update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls) {
    auto msg_prv_copy = chat_msg;
    auto new_msg = is_partial ? chat_session.feed(added) : chat_session.finish(added);
    if (!new_msg.empty()) {
        new_msg.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
        chat_msg = new_msg;
        auto all_diffs = common_chat_msg_diff::compute_diffs(msg_prv_copy, chat_msg);

        if (!filter_tool_calls) {
            diffs = std::move(all_diffs);
        } else {
            for (auto & d : all_diffs) {
                // If this is a new type of delta, flush all currently pending tool call names
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (sent_tool_call_names.count(i) || chat_msg.tool_calls[i].name.empty()) {
                        continue;
                    }
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }

                if (d.tool_call_index == std::string::npos) {
                    diffs.push_back(std::move(d));
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tool_call_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id   = "";
                            diffs.push_back(std::move(d));
                        }
                    } else {
                        // Not sent yet.
                        if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                            d.tool_call_delta.name = chat_msg.tool_calls[i].name;
                            d.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                            diffs.push_back(std::move(d));
                            sent_tool_call_names.insert(i);
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (!sent_tool_call_names.count(i) && !chat_msg.tool_calls[i].name.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }
            }
        }
    }
    return chat_msg;
}

//
// result_prompt_progress
//
json result_prompt_progress::to_json() const {
    return json {
        {"total",     total},
        {"cache",     cache},
        {"processed", processed},
        {"time_ms",   time_ms},
    };
}

static inline std::string stop_type_to_str(stop_type type) {
    switch (type) {
        case STOP_TYPE_EOS:   return "eos";
        case STOP_TYPE_WORD:  return "word";
        case STOP_TYPE_LIMIT: return "limit";
        default:              return "none";
    }
}

//
// completion_token_output
//

json completion_token_output::to_json(bool post_sampling_probs) const {
    json probs_for_token = json::array();
    for (const auto & p : probs) {
        std::string txt(p.txt);
        txt.resize(validate_utf8(txt));
        probs_for_token.push_back(json {
            {"id",      p.tok},
            {"token",   txt},
            {"bytes",   str_to_bytes(p.txt)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
        });
    }
    return probs_for_token;
}

json completion_token_output::probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs) {
    json out = json::array();
    for (const auto & p : probs) {
        std::string txt(p.text_to_send);
        txt.resize(validate_utf8(txt));
        out.push_back(json {
            {"id",           p.tok},
            {"token",        txt},
            {"bytes",        str_to_bytes(p.text_to_send)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
            {
                post_sampling_probs ? "top_probs" : "top_logprobs",
                p.to_json(post_sampling_probs)
            },
        });
    }
    return out;
}

float completion_token_output::logarithm(float x) {
    // the JSON library converts -inf to null, so we need to prevent that
    return x == 0.0f ? std::numeric_limits<float>::lowest() : std::log(x);
}

std::vector<unsigned char> completion_token_output::str_to_bytes(const std::string & str) {
    std::vector<unsigned char> bytes;
    for (unsigned char c : str) {
        bytes.push_back(c);
    }
    return bytes;
}

//
// server_task_result_cmpl_final
//
json server_task_result_cmpl_final::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return stream ? to_json_oaicompat_chat_stream() : to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return stream ? to_json_oaicompat_resp_stream() : to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return stream ? to_json_anthropic_stream() : to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_final::to_json_non_oaicompat() {
    json res = json {
        {"index",               index},
        {"content",             content.text},
        {"tokens",              tokens},
        {"id_slot",             id_slot},
        {"stop",                true},
        {"model",               oaicompat_model},
        {"tokens_predicted",    n_decoded},
        {"tokens_evaluated",    n_prompt_tokens},
        {"generation_settings", generation_params.to_json()},
        {"prompt",              prompt},
        {"has_new_line",        has_new_line},
        {"truncated",           truncated},
        {"stop_type",           stop_type_to_str(stop)},
        {"stopping_word",       stopping_word},
        {"tokens_cached",       n_tokens_cached},
        {"timings",             stats.to_json()},
    };
    if (!stream && !probs_output.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs);
    }
    return response_fields.empty() ? res : json_get_nested_values(response_fields, res);
}

json server_task_result_cmpl_final::usage_json_oaicompat() {
    return json {
        {"completion_tokens", n_decoded},
        {"prompt_tokens",     n_prompt_tokens},
        {"total_tokens",      n_decoded + n_prompt_tokens},
        {"prompt_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
    };
}

json server_task_result_cmpl_final::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (!stream && probs_output.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }
    json finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = "stop";
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", finish_reason},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat() {
    std::string finish_reason = "length";
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json choice {
        {"finish_reason", finish_reason},
        {"index", index},
        {"message", msg.to_json_oaicompat()},
    };

    if (!stream && probs_output.size() > 0) {
        choice["logprobs"] = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }

    std::time_t t = std::time(0);

    json res = json {
        {"choices",            json::array({choice})},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat_stream() {
    std::time_t t = std::time(0);
    std::string finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = oaicompat_msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json deltas = json::array();
    for (const auto & diff : oaicompat_msg_diffs) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", server_chat_msg_diff_to_json_oaicompat(diff)},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    }

    deltas.push_back({
        {"choices", json::array({
            json {
                {"finish_reason", finish_reason},
                {"index", index},
                {"delta", json::object()},
            },
        })},
        {"created",            t},
        {"id",                 oaicompat_cmpl_id},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion.chunk"},
    });

    if (include_usage) {
        // OpenAI API spec for chat.completion.chunks specifies an empty `choices` array for the last chunk when including usage
        // https://platform.openai.com/docs/api-reference/chat_streaming/streaming#chat_streaming/streaming-choices
        deltas.push_back({
            {"choices", json::array()},
            {"created",            t},
            {"id",                 oaicompat_cmpl_id},
            {"model",              oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object",             "chat.completion.chunk"},
            {"usage",              usage_json_oaicompat()},
        });
    }

    if (stats.is_set()) {
        deltas.back()["timings"] = stats.to_json();
    }

    // extra fields for debugging purposes
    if (verbose && !deltas.empty()) {
        deltas.front()["__verbose"] = to_json_non_oaicompat();
    }

    return deltas;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp() {
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    std::vector<json> output;

    if (msg.reasoning_content != "") {
        output.push_back(json {
            {"id",      "rs_" + random_string()},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            "completed"},
        });
    }

    if (msg.content != "") {
        output.push_back(json {
            {"content", json::array({ json {
                {"type",        "output_text"},
                {"annotations", json::array()},
                {"logprobs",    json::array()},
                {"text",        msg.content},
            }})},
            {"id",     "msg_" + random_string()},
            {"role",   msg.role},
            {"status", "completed"},
            {"type",   "message"},
        });
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        output.push_back(json {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name},
        });
    }

    std::time_t t = std::time(0);
    json res = {
        {"completed_at", t},
        {"created_at",   t},
        {"id",           oai_resp_id},
        {"model",        oaicompat_model},
        {"object",       "response"},
        {"output",       output},
        {"status",       "completed"},
        {"usage",        json {
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp_stream() {
    std::vector<json> server_sent_events;
    std::vector<json> output;
    size_t output_index = 0;

    if (oaicompat_msg.reasoning_content != "") {
        const size_t item_output_index = output_index++;
        const json output_item = json {
            {"id",      oai_resp_reasoning_id},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", oaicompat_msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    if (oaicompat_msg.content != "") {
        const size_t item_output_index = output_index++;
        server_sent_events.push_back(json {
            {"event", "response.output_text.done"},
            {"data", json {
                {"type",    "response.output_text.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"text",    oaicompat_msg.content}
            }}
        });

        const json content_part = {
            {"type",        "output_text"},
            {"annotations", json::array()},
            {"logprobs",    json::array()},
            {"text",        oaicompat_msg.content}
        };

        server_sent_events.push_back(json {
            {"event", "response.content_part.done"},
            {"data", json {
                {"type",    "response.content_part.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"part",    content_part}
            }}
        });
        const json output_item = {
            {"type",    "message"},
            {"status",  "completed"},
            {"id",      oai_resp_message_id},
            {"content", json::array({content_part})},
            {"role",    "assistant"}
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        const size_t item_output_index = output_index++;
        const json output_item = {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name}
        };
        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    std::time_t t = std::time(0);
    server_sent_events.push_back(json {
        {"event", "response.completed"},
        {"data", json {
            {"type", "response.completed"},
            {"response", json {
                {"id",         oai_resp_id},
                {"object",     "response"},
                {"created_at", t},
                {"status",     "completed"},
                {"model",      oaicompat_model},
                {"output",     output},
                {"usage",      json {
                    {"input_tokens",  n_prompt_tokens},
                    {"output_tokens", n_decoded},
                    {"total_tokens",  n_decoded + n_prompt_tokens},
                    {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
                }}
            }},
        }}
    });

    if (stats.is_set()) {
        server_sent_events.back().at("data")["timings"] = stats.to_json();
    }

    return server_sent_events;
}

json server_task_result_cmpl_final::to_json_oaicompat_asr() {
    json event = json {
        {"type",  "transcript.text.done"},
        {"text",  oaicompat_msg.content},
        {"usage", json {
            {"type",         "tokens"},
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };
    return event;
}

json server_task_result_cmpl_final::to_json_anthropic() {
    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    json content_blocks = json::array();

    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    // thinking block comes first (Anthropic extended thinking format)
    if (!msg.reasoning_content.empty()) {
        content_blocks.push_back({
            {"type", "thinking"},
            {"thinking", msg.reasoning_content},
            {"signature", ""}  // empty signature for local models (no cryptographic verification)
        });
    }

    if (!msg.content.empty()) {
        content_blocks.push_back({
            {"type", "text"},
            {"text", msg.content}
        });
    }

    for (const auto & tool_call : msg.tool_calls) {
        json tool_use_block = {
            {"type", "tool_use"},
            {"id", tool_call.id},
            {"name", tool_call.name}
        };

        try {
            tool_use_block["input"] = json::parse(tool_call.arguments);
        } catch (const std::exception &) {
            tool_use_block["input"] = json::object();
        }

        content_blocks.push_back(tool_use_block);
    }

    json res = {
        {"id", oaicompat_cmpl_id},
        {"type", "message"},
        {"role", "assistant"},
        {"content", content_blocks},
        {"model", oaicompat_model},
        {"stop_reason", stop_reason},
        {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)},
        {"usage", {
            {"cache_read_input_tokens", n_prompt_tokens_cache},
            {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
            {"output_tokens", n_decoded}
        }}
    };

    return res;
}

json server_task_result_cmpl_final::to_json_anthropic_stream() {
    json events = json::array();

    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    bool has_thinking = !oaicompat_msg.reasoning_content.empty();
    bool has_text     = !oaicompat_msg.content.empty();
    size_t num_tool_calls = oaicompat_msg.tool_calls.size();

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    size_t text_block_index     = has_thinking ? 1 : 0;

    bool thinking_block_started = false;
    bool text_block_started     = false;
    std::unordered_set<size_t> tool_calls_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + diff.tool_call_index;

            if (tool_calls_started.find(diff.tool_call_index) == tool_calls_started.end()) {
                const auto & full_tool_call = oaicompat_msg.tool_calls[diff.tool_call_index];

                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", full_tool_call.id},
                            {"name", full_tool_call.name}
                        }}
                    }}
                });
                tool_calls_started.insert(diff.tool_call_index);
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    // close content blocks in order
    if (has_thinking) {
        // Anthropic API requires a signature_delta before closing thinking blocks
        // We use an empty signature since we can't generate a cryptographic signature for local models
        events.push_back({
            {"event", "content_block_delta"},
            {"data", {
                {"type", "content_block_delta"},
                {"index", thinking_block_index},
                {"delta", {
                    {"type", "signature_delta"},
                    {"signature", ""}
                }}
            }}
        });
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", thinking_block_index}
            }}
        });
    }

    if (has_text) {
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", text_block_index}
            }}
        });
    }

    for (size_t i = 0; i < num_tool_calls; i++) {
        size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + i;
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", content_block_index}
            }}
        });
    }

    events.push_back({
        {"event", "message_delta"},
        {"data", {
            {"type", "message_delta"},
            {"delta", {
                {"stop_reason", stop_reason},
                {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)}
            }},
            {"usage", {
                {"output_tokens", n_decoded}
            }}
        }}
    });

    events.push_back({
        {"event", "message_stop"},
        {"data", {
            {"type", "message_stop"}
        }}
    });

    return events;
}

//
// server_task_result_cmpl_partial
//
void server_task_result_cmpl_partial::update(task_result_state & state) {
    is_updated = true;
    if (is_begin) {
        return; // begin marker only flushes headers, skip parsing
    }
    state.update_chat_msg(content, true, oaicompat_msg_diffs);

    // Copy current state for use in to_json_*() (reflects state BEFORE this chunk)
    thinking_block_started = state.thinking_block_started;
    text_block_started     = state.text_block_started;

    oai_resp_created       = state.oai_resp_created;
    oai_resp_id            = state.oai_resp_id;
    oai_resp_reasoning_id  = state.oai_resp_reasoning_id;
    oai_resp_message_id    = state.oai_resp_message_id;
    oai_resp_fc_id         = state.oai_resp_fc_id;

    // track if the accumulated message has any reasoning content
    anthropic_has_reasoning = !state.chat_msg.reasoning_content.empty();

    if (res_type == TASK_RESPONSE_TYPE_OAI_RESP && !state.oai_resp_created && (is_progress || n_decoded == 1)) {
        state.oai_resp_created = true;
    }

    // Pre-compute state updates based on diffs (for next chunk)
    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty() && !state.thinking_block_started) {
            state.thinking_block_started = true;
        }
        if (!diff.content_delta.empty() && !state.text_block_started) {
            state.text_block_started = true;
        }
        if (!diff.tool_call_delta.name.empty()) {
            state.oai_resp_fc_id = diff.tool_call_delta.id;
        }
    }
}

json server_task_result_cmpl_partial::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    if (is_begin) {
        return nullptr; // simply signal to HTTP handler to send the headers and status code
    }
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_partial::to_json_non_oaicompat() {
    // non-OAI-compat JSON
    json res = json {
        {"index",            index},
        {"content",          content.text},
        {"tokens",           tokens},
        {"stop",             false},
        {"id_slot",          id_slot},
        {"tokens_predicted", n_decoded},
        {"tokens_evaluated", n_prompt_tokens},
    };
    // populate the timings object when needed (usually for the last response or with timings_per_token enabled)
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }
    if (!prob_output.probs.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs);
    }
    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (prob_output.probs.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
        };
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", nullptr},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"id",                 oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }

    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat_chat() {
    bool first = n_decoded == 1;
    std::time_t t = std::time(0);
    json choices;

    std::vector<json> deltas;
    auto add_delta = [&](const json & delta) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", delta},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    };
    // We have to send an initial update to conform to openai behavior
    if (first || is_progress) {
        add_delta({
            {"role", "assistant"},
            {"content", nullptr},
        });
    }

    for (const auto & diff : oaicompat_msg_diffs) {
        add_delta(server_chat_msg_diff_to_json_oaicompat(diff));
    }

    if (!deltas.empty()) {
        auto & last_json = deltas[deltas.size() - 1];
        GGML_ASSERT(last_json.at("choices").size() >= 1);

        if (prob_output.probs.size() > 0) {
            last_json.at("choices").at(0)["logprobs"] = json {
                {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
            };
        }

        if (stats.is_set()) {
            last_json["timings"] = stats.to_json();
        }
        if (is_progress) {
            last_json["prompt_progress"] = progress.to_json();
        }
    }

    return deltas;
}

json server_task_result_cmpl_partial::to_json_oaicompat_resp() {
    std::vector<json> events;

    if (!oai_resp_created) {
        events.push_back(json {
            {"event", "response.created"},
            {"data", json {
                {"type", "response.created"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    } else if (is_progress) {
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    }

    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"output_index", 0},
                        {"item", json {
                            {"id",                oai_resp_reasoning_id},
                            {"summary",           json::array()},
                            {"type",              "reasoning"},
                            {"content",           json::array()},
                            {"encrypted_content", ""},
                            {"status",            "in_progress"},
                        }},
                    }},
                });
                thinking_block_started = true;
            }
            events.push_back(json {
                {"event", "response.reasoning_text.delta"},
                {"data", json {
                    {"type",    "response.reasoning_text.delta"},
                    {"output_index", 0},
                    {"content_index", 0},
                    {"delta",   diff.reasoning_content_delta},
                    {"item_id", oai_resp_reasoning_id},
                }},
            });
        }

        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"item", json {
                            {"content", json::array()},
                            {"id",      oai_resp_message_id},
                            {"role",    "assistant"},
                            {"status",  "in_progress"},
                            {"type",    "message"},
                        }},
                    }},
                });
                events.push_back(json {
                    {"event", "response.content_part.added"},
                    {"data", json {
                        {"type",    "response.content_part.added"},
                        {"item_id", oai_resp_message_id},
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"content_index", 0},
                        {"part", json {
                            {"type", "output_text"},
                            {"text", ""},
                        }},
                    }},
                });
                text_block_started = true;
            }
            events.push_back(json {
                {"event", "response.output_text.delta"},
                {"data", json {
                    {"type",    "response.output_text.delta"},
                    {"item_id", oai_resp_message_id},
                    {"output_index", anthropic_has_reasoning ? 1 : 0},
                    {"content_index", 0},
                    {"delta",   diff.content_delta},
                }},
            });
        }

        if (!diff.tool_call_delta.name.empty()) {
            events.push_back(json {
                {"event", "response.output_item.added"},
                {"data", json {
                    {"type",  "response.output_item.added"},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                    {"item", json {
                        {"id",        "fc_" + diff.tool_call_delta.id},
                        {"arguments", ""},
                        {"call_id",   "call_" + diff.tool_call_delta.id},
                        {"name",      diff.tool_call_delta.name},
                        {"type",      "function_call"},
                        {"status",    "in_progress"},
                    }},
                }},
            });
            oai_resp_fc_id = diff.tool_call_delta.id;
        }

        if (!diff.tool_call_delta.arguments.empty()) {
            events.push_back(json {
                {"event", "response.function_call_arguments.delta"},
                {"data", json {
                    {"type",    "response.function_call_arguments.delta"},
                    {"delta",   diff.tool_call_delta.arguments},
                    {"item_id", "fc_" + oai_resp_fc_id},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                }},
            });
        }
    }

    if (!events.empty()) {
        json & data = events.back().at("data");
        if (stats.is_set()) {
            data["timings"] = stats.to_json();
        }
        if (is_progress) {
            data["prompt_progress"] = progress.to_json();
        }
    }

    return events;
}

json server_task_result_cmpl_partial::to_json_oaicompat_asr() {
    json event = json {
        {"type", "transcript.text.delta"},
        {"delta", content.text},
    };
    return event;
}

json server_task_result_cmpl_partial::to_json_anthropic() {
    json events = json::array();
    bool first = (n_decoded == 1);
    // use member variables to track block state across streaming calls
    // (anthropic_thinking_block_started, anthropic_text_block_started)

    if (first) {
        events.push_back({
            {"event", "message_start"},
            {"data", {
                {"type", "message_start"},
                {"message", {
                    {"id", oaicompat_cmpl_id},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"content", json::array()},
                    {"model", oaicompat_model},
                    {"stop_reason", nullptr},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"cache_read_input_tokens", n_prompt_tokens_cache},
                        {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
                        {"output_tokens", 0}
                    }}
                }}
            }}
        });
    }

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    // use anthropic_has_reasoning (set in update()) to know if ANY reasoning was generated
    size_t text_block_index     = anthropic_has_reasoning ? 1 : 0;

    // use local copies of streaming state (copied from task_result_state in update())
    // these reflect the state BEFORE this chunk was processed
    bool thinking_started = thinking_block_started;
    bool text_started     = text_block_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            // use anthropic_has_reasoning for thinking block count (persists across calls)
            size_t content_block_index = (anthropic_has_reasoning ? 1 : 0) + (text_started ? 1 : 0) + diff.tool_call_index;

            if (!diff.tool_call_delta.name.empty()) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", diff.tool_call_delta.id},
                            {"name", diff.tool_call_delta.name}
                        }}
                    }}
                });
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    return events;
}

//
// server_task_result_embd
//
json server_task_result_embd::to_json() {
    return res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? to_json_oaicompat()
        : to_json_non_oaicompat();
}

json server_task_result_embd::to_json_non_oaicompat() {
    return json {
        {"index",     index},
        {"embedding", embedding},
    };
}

json server_task_result_embd::to_json_oaicompat() {
    return json {
        {"index",            index},
        {"embedding",        embedding[0]},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_rerank
//
json server_task_result_rerank::to_json() {
    return json {
        {"index",            index},
        {"score",            score},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_decision
//
json server_task_result_decision::to_json() {
    return json {
        {"index",            index},
        {"scores",           scores},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_error
//
json server_task_result_error::to_json() {
    json res = format_error_response(err_msg, err_type);
    if (err_type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        res["n_prompt_tokens"] = n_prompt_tokens;
        res["n_ctx"]           = n_ctx;
    }
    return res;
}

//
// server_task_result_metrics
//
json server_task_result_slots::to_json() {
    return slots_data;
}

json server_task_result_metrics::to_json() {
    // not used, /metrics renders prometheus text via to_metrics()
    return json{};
}

// the expert cache's device index (the order ggml-cuda registers the GPUs) as a device name
static std::string avalon_device_name(int logical) {
    int n = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        if (n++ == logical) {
            return ggml_backend_dev_name(dev);
        }
    }
    return "gpu" + std::to_string(logical);
}

static const char * avalon_tier(const char * name) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
    return dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ? "host" : "gpu";
}

// one sample, with the family's HELP and TYPE printed once (seen holds the families of this render)
static void add_avalon(std::stringstream & ss, std::set<std::string> & seen, const char * type, const char * name,
                       const char * help, const std::string & labels, double value) {
    if (seen.insert(name).second) {
        ss << "# HELP avalon:" << name << " " << help << "\n"
           << "# TYPE avalon:" << name << " " << type << "\n";
    }
    char val[32];
    if (std::isfinite(value) && value == std::floor(value) && std::fabs(value) < 1e15) {
        snprintf(val, sizeof(val), "%.0f", value); // bytes and counts keep all their digits
    } else {
        snprintf(val, sizeof(val), "%g", value);
    }
    ss << "avalon:" << name << labels << " " << val << "\n";
}

// one device of a miss-latency histogram, in the cumulative form (skipped when nothing was measured)
static void add_avalon_histogram(std::stringstream & ss, std::set<std::string> & seen, const char * name,
                                 const char * help, const char * device, const struct ggml_moe_cache_latency & lat) {
    if (lat.n == 0) {
        return;
    }
    if (seen.insert(name).second) {
        ss << "# HELP avalon:" << name << " " << help << "\n"
           << "# TYPE avalon:" << name << " histogram\n";
    }
    char le[32];
    const uint64_t * grid = lat.io ? ggml_moe_lat_bucket_us_io : ggml_moe_lat_bucket_us;
    uint64_t cum = 0;
    for (int i = 0; i < GGML_MOE_LAT_BUCKETS; i++) {
        cum += lat.bucket[i];
        snprintf(le, sizeof(le), "%g", (double) grid[i] / 1e6);
        ss << "avalon:" << name << "_bucket{device=\"" << device << "\",le=\"" << le << "\"} " << cum << "\n";
    }
    cum += lat.bucket[GGML_MOE_LAT_BUCKETS];
    ss << "avalon:" << name << "_bucket{device=\"" << device << "\",le=\"+Inf\"} " << cum << "\n"
       << "avalon:" << name << "_sum{device=\""   << device << "\"} " << (double) lat.sum_us / 1e6 << "\n"
       << "avalon:" << name << "_count{device=\"" << device << "\"} " << lat.n << "\n";
}


// metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
std::string server_task_result_metrics::to_metrics() {
    const std::vector<metric_item> counters = {
        {
            "prompt_tokens_total",
            "Number of prompt tokens processed, excluding cached tokens",
            (double) metrics.prompt.count
        }, {
            "prompt_tokens_cached_total",
            "Number of prompt tokens reused from the cache",
            (double) metrics.n_prompt_cached
        }, {
            "prompt_seconds_total",
            "Total time spent processing prompts",
            metrics.prompt.time / 1.e6
        }, {
            "tokens_predicted_total",
            "Number of generation tokens processed",
            (double) metrics.predict.count
        }, {
            "tokens_predicted_seconds_total",
            "Total time spent generating tokens",
            metrics.predict.time / 1.e6
        }, {
            "n_decode_total",
            "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding",
            (double) metrics.n_decode
        }, {
            "n_tokens_max",
            "Largest observed sequence length (prompt + generation)",
            (double) metrics.n_tokens_max
        }, {
            "spec_decode_num_draft_tokens_total",
            "Speculative: Total draft tokens generated",
            (double) metrics.n_draft_tokens
        }, {
            "spec_decode_num_accepted_tokens_total",
            "Speculative: Total draft tokens accepted by the target model",
            (double) metrics.n_draft_accepted
        }, {
            "spec_decode_num_drafts_total",
            "Speculative: Total speculative decoding verification steps",
            (double) metrics.n_draft_verif_steps
        },
    };

    const std::vector<metric_item> gauges = {
        {
            "prompt_tokens_seconds",
            "Average prompt throughput in tokens/s",
            metrics.prompt_bucket.n_per_second()
        }, {
            "predicted_tokens_seconds",
            "Average generation throughput in tokens/s",
            metrics.predict_bucket.n_per_second()
        }, {
            "requests_processing",
            "Number of requests processing",
            (double) n_processing_slots
        }, {
            "requests_deferred",
            "Number of requests deferred",
            (double) n_tasks_deferred
        }, {
            "n_busy_slots_per_decode",
            "Average number of busy slots per llama_decode() call",
            (double) metrics.n_busy_slots / std::max((double) metrics.n_decode, 1.0)
        },
    };

    std::stringstream prometheus;

    auto add_items = [&prometheus](const char * type, const std::vector<metric_item> & items) {
        for (const auto & item : items) {
            prometheus << "# HELP llamacpp:" << item.name << " " << item.description << "\n"
                       << "# TYPE llamacpp:" << item.name << " " << type             << "\n"
                       << "llamacpp:"        << item.name << " " << item.value       << "\n";
        }
    };

    add_items("counter", counters);
    add_items("gauge",   gauges);

    // labeled counter: one time series per draft position
    if (!metrics.n_accepted_per_pos.empty()) {
        prometheus << "# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total"
                      " Accepted tokens per draft position\n"
                   << "# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n";
        for (size_t i = 0; i < metrics.n_accepted_per_pos.size(); i++) {
            prometheus << "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\""
                       << i << "\"} " << metrics.n_accepted_per_pos[i] << "\n";
        }
    }

    // the memory composition and the expert cache: absent when neither reports anything
    if (report.has_moe || !report.rows.empty()) {
        std::stringstream        & ss   = prometheus;
        std::set<std::string>      seen;
        char                       labels[192];

        for (const auto & row : report.rows) {
            snprintf(labels, sizeof(labels), "{tier=\"%s\",device=\"%s\",kind=\"%s\"}", row.tier, row.device, row.kind);
            add_avalon(ss, seen, "gauge", "memory_bytes",
                    "Memory held by each part of the model and the expert cache, in bytes", labels, (double) row.bytes);
        }

        for (const auto & cap : report.capacity) {
            const std::string tier = avalon_tier(cap.device);
            if (tier == "host") {
                continue;   // ggml-cpu reports free == total; host RAM is host_memory_available_bytes
            }
            snprintf(labels, sizeof(labels), "{tier=\"%s\",device=\"%s\",state=\"total\"}", tier.c_str(), cap.device);
            add_avalon(ss, seen, "gauge", "device_memory_bytes",
                    "Total and free memory of a device, in bytes", labels, (double) cap.total);
            snprintf(labels, sizeof(labels), "{tier=\"%s\",device=\"%s\",state=\"free\"}", tier.c_str(), cap.device);
            add_avalon(ss, seen, "gauge", "device_memory_bytes",
                    "Total and free memory of a device, in bytes", labels, (double) cap.free);
        }

        add_avalon(ss, seen, "gauge", "host_memory_available_bytes",
                "Host RAM available to the process (MemAvailable or the cgroup limit)", "", (double) report.host_available);

        const double n_prompt_all = (double) metrics.n_prompt_cached + (double) metrics.prompt.count;
        add_avalon(ss, seen, "gauge", "prompt_cache_hit_ratio",
                "Prompt tokens reused from the cache, over all prompt tokens", "",
                n_prompt_all > 0.0 ? (double) metrics.n_prompt_cached / n_prompt_all : 0.0);

        for (int i = 0; i < report.moe.n_devices; i++) {
            const struct ggml_moe_cache_device_stats & ds  = report.moe.devices[i];
            const std::string                          dev = avalon_device_name(ds.logical);
            const std::string                          dl  = "{device=\"" + dev + "\"}";

            const auto gauge = [&](const char * name, const char * help, double v) {
                add_avalon(ss, seen, "gauge", name, help, dl, v);
            };
            const auto counter = [&](const char * name, const char * help, uint64_t v) {
                add_avalon(ss, seen, "counter", name, help, dl, (double) v);
            };
            const auto labeled = [&](const char * name, const char * help, const char * key, const char * value, uint64_t v) {
                add_avalon(ss, seen, "counter", name, help, "{device=\"" + dev + "\"," + key + "=\"" + value + "\"}", (double) v);
            };
            const auto labeled_gauge = [&](const char * name, const char * help, const char * key, const char * value, uint64_t v) {
                add_avalon(ss, seen, "gauge", name, help, "{device=\"" + dev + "\"," + key + "=\"" + value + "\"}", (double) v);
            };

            labeled_gauge("moe_pool_experts", "Expert slots of the GPU expert cache", "state", "used",  ds.pool_used_slots);
            labeled_gauge("moe_pool_experts", "Expert slots of the GPU expert cache", "state", "total", ds.pool_slots);

            labeled("moe_probes_total", "Expert lookups in the GPU expert cache, by result", "result", "hit",  ds.hits);
            labeled("moe_probes_total", "Expert lookups in the GPU expert cache, by result", "result", "miss", ds.misses);

            gauge("moe_hit_ratio", "Share of expert lookups served from the GPU expert cache since start",
                    ds.hits + ds.misses > 0 ? (double) ds.hits / (double) (ds.hits + ds.misses) : 0.0);

            counter("moe_fills_total",               "Experts copied into the GPU expert cache", ds.fills);
            counter("moe_fill_failures_total",       "Expert copies that failed", ds.fill_failures);
            counter("moe_evictions_total",           "Experts evicted from the GPU expert cache", ds.evictions);
            counter("moe_insert_skips_total",        "Expert admissions skipped because the entry vanished", ds.insert_skips);
            counter("moe_admission_skips_total",     "Expert admissions skipped by the admission policy", ds.admission_skips);
            counter("moe_dispatch_failures_total",   "Expert dispatches that failed", ds.dispatch_failures);
            counter("moe_collect_failures_total",    "Expert results that could not be collected", ds.collect_failures);

            labeled("moe_kv_rows_total", "KV row ranges taken, moved or evicted by the expert cache", "event", "take",   ds.kv_takes);
            labeled("moe_kv_rows_total", "KV row ranges taken, moved or evicted by the expert cache", "event", "move",   ds.kv_moves);
            labeled("moe_kv_rows_total", "KV row ranges taken, moved or evicted by the expert cache", "event", "evict",  ds.kv_evictions);

            gauge("moe_queue_bytes", "Bytes queued for the expert cache's fill worker", (double) ds.queue_bytes);
            gauge("moe_queue_jobs",  "Expert fill jobs queued",                         (double) ds.queue_jobs);

            labeled("arena_reads_path_total", "Arena reads by path (CPU experts, prefill)", "path", "cpu",     ds.arena_reads_cpu);
            labeled("arena_reads_path_total", "Arena reads by path (CPU experts, prefill)", "path", "prefill", ds.arena_reads_prefill);
            counter("arena_read_failures_total", "Arena reads that failed", ds.arena_read_failures);
            counter("arena_cpu_hits_total",      "CPU expert computations served from the expert arena", ds.arena_cpu_hits);
            counter("arena_evictions_total",     "Arena slots evicted", ds.arena_evictions);
            counter("arena_refused_total",       "Experts refused because they are not in the arena", ds.arena_refused);
            counter("arena_zone_full_total",     "Arena reads attempted while the prefill zone was full", ds.arena_zone_full);
            gauge("arena_usage_bytes", "Bytes of the expert arena holding an expert", (double) ds.arena_used_bytes);

            add_avalon_histogram(ss, seen, "moe_miss_fill_seconds", "Time to copy a missed expert into the GPU expert cache",
                    dev.c_str(), ds.fill);
            add_avalon_histogram(ss, seen, "moe_miss_wait_seconds", "Time a missed expert spent queued before its copy started",
                    dev.c_str(), ds.wait);
            add_avalon_histogram(ss, seen, "moe_disk_read_seconds", "Time to read one expert from the model file into the arena",
                    dev.c_str(), ds.disk);
            counter("moe_miss_fill_bytes_total", "Bytes of experts copied into the GPU expert cache", ds.fill.bytes);
            counter("moe_disk_read_bytes_total", "Bytes of experts read from the model file",         ds.disk.bytes);
        }
    }

    return prometheus.str();
}

//
// server_task_result_slot_save_load
//
json server_task_result_slot_save_load::to_json() {
    if (is_save) {
        return json {
            { "id_slot",   id_slot },
            { "filename",  filename },
            { "n_saved",   n_tokens },
            { "n_written", n_bytes },
            { "timings", {
                { "save_ms", t_ms }
            }},
        };
    }

    return json {
        { "id_slot",    id_slot },
        { "filename",   filename },
        { "n_restored", n_tokens },
        { "n_read",     n_bytes },
        { "timings", {
            { "restore_ms", t_ms }
        }},
    };
}

//
// server_task_result_slot_erase
//
json server_task_result_slot_erase::to_json() {
    return json {
        { "id_slot",  id_slot },
        { "n_erased", n_erased },
    };
}

//
// server_task_result_get_lora
//

json server_task_result_get_lora::to_json() {
    json result = json::array();
    for (size_t i = 0; i < loras.size(); ++i) {
        auto & lora = loras[i];
        json entry = {
            {"id",            i},
            {"path",          lora.info.path},
            {"scale",         lora.info.scale},
            {"task_name",     lora.info.task_name},
            {"prompt_prefix", lora.info.prompt_prefix},
        };
        if (!lora.alora_invocation_tokens.empty()) {
            entry["alora_invocation_string"] = lora.alora_invocation_string;
            entry["alora_invocation_tokens"] = lora.alora_invocation_tokens;
        }
        result.push_back(std::move(entry));
    }
    return result;
}

//
// server_task_result_apply_lora
//

json server_task_result_apply_lora::to_json() {
    return json {{ "success", true }};
}

//
// server_prompt_cache
//
size_t server_prompt_cache::size() const {
    // the staging and the pending entry count: the limit holds for all the memory the cache keeps
    size_t res = (pending_on ? pending_bytes : 0) + stage_main.size() + stage_drft.size() + grow_bytes;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = pending_on ? pending.prompt.tokens.size() : 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

// ---- prompt states on disk (--cache-disk-dir) ----

// the fields that identify a checkpoint, minus its data buffers: an entry that gave up its RAM,
// and a folder's metadata, hold only these
static common_prompt_checkpoint ckpt_meta(const common_prompt_checkpoint & c) {
    common_prompt_checkpoint m;
    m.n_tokens = c.n_tokens;
    m.id_task  = c.id_task;
    m.pos_min  = c.pos_min;
    m.pos_max  = c.pos_max;
    return m;
}

// every buffer of an entry, in a fixed order: main, drft, then each checkpoint's tgt, dft and spec data
template <class F>
static void for_each_buffer(server_prompt_cache_state & st, F && f) {
    f(st.data.main);
    f(st.data.drft);
    for (auto & ckpt : st.prompt.checkpoints) {
        f(ckpt.data_tgt);
        f(ckpt.data_dft);
        f(ckpt.data_spec);
    }
}

// an e<id> folder name: 'e' and 1..19 digits. A longer name is not counted, because strtoull would
// saturate and the next id would wrap back onto a folder that is still there
static bool parse_e_id(const std::string & name, uint64_t & id) {
    if (name.size() < 2 || name.size() > 20 || name[0] != 'e' ||
        name.find_first_not_of("0123456789", 1) != std::string::npos) {
        return false;
    }
    id = std::strtoull(name.c_str() + 1, nullptr, 10);
    return true;
}

void server_prompt_cache::set_disk(const std::string & dir, int32_t limit_disk_mib, bool persist) {
    disk_dir  = dir;
    limit_disk = limit_disk_mib > 0 ? 1024ull*1024ull*limit_disk_mib : 0;

    std::error_code ec;
    std::filesystem::create_directories(disk_dir, ec);
    if (ec) {
        SRV_ERR("cannot create prompt cache disk dir %s: %s, writing to disk disabled\n", disk_dir.c_str(), ec.message().c_str());
        disk_dir.clear();
        return;
    }

    // one server per folder set: two processes pointed at the same directory read the same highest id at startup,
    // so the second would delete the first's live folders and then write its own state into the same place, and a
    // manifest that only holds sizes cannot tell the two states apart later. common_file_lock is flock on POSIX and
    // LockFileEx on Windows, opened O_CLOEXEC / _O_NOINHERIT so a tool subprocess the server starts cannot inherit
    // it. The lock file sits NEXT TO the folder set, not inside it: a janitor that removes the directory would take
    // a lock inside it with it, and a second server would then lock a fresh file and share the namespace. Outside it,
    // the lock survives the directory and keeps the second server out.
    {
        std::filesystem::path dir_path = std::filesystem::path(disk_dir).lexically_normal();
        // a trailing slash leaves no file name: the lock would then sit inside the folder set again
        if (!dir_path.has_filename()) {
            dir_path = dir_path.parent_path();
        }
        disk_lock = std::make_unique<common_file_lock>((dir_path.parent_path() / (dir_path.filename().string() + ".lock")).string());
    }
    bool lock_unavailable = false;
    if (!disk_lock->try_acquire(lock_unavailable)) {
        if (lock_unavailable) {
            // a filesystem that cannot lock (some NFS setups) is not a second server, and saying so saves the search
            SRV_ERR("prompt cache disk dir %s: cannot lock it, writing to disk disabled\n", disk_dir.c_str());
        } else {
            SRV_ERR("prompt cache disk dir %s is held by another server, writing to disk disabled\n", disk_dir.c_str());
        }
        disk_lock.reset();
        disk_dir.clear();
        return;
    }

    // folders from an earlier run are not in the cache index, so without --cache-disk-persist they can go. The
    // directory may hold other things, so a name that only looks like ours is not enough: an e<id> folder goes
    // only if it holds the marker this code writes. Anything else, and every *.bin, is left alone.
    // stepping by hand (like dir_disk_usage) so one unreadable entry mid-scan cannot throw and take the
    // whole startup down with it; the per-entry checks use their own error codes so they cannot poison
    // the loop's
    for (auto it = std::filesystem::directory_iterator(disk_dir, ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
        std::error_code fec;
        const std::string name = it->path().filename().string();

        // a name too long to parse is not counted: strtoull would saturate and the next id would wrap back to e1
        uint64_t id = 0;
        const bool e_folder = it->is_directory(fec) && !fec && parse_e_id(name, id);

        // the marker proves the folder is ours: save_disk and spill_to_disk both write it before any state
        std::error_code mec;
        const bool ours = e_folder && std::filesystem::exists(it->path() / disk_marker, mec);

        if (!persist && ours) {
            std::filesystem::remove_all(it->path(), mec);
        }

        // every e<id> name counts, kept or deleted, so a new entry never takes the id of a folder still
        // there. adopt_disk does not count again: this scan already saw every name in the directory
        if (e_folder) {
            disk_seq = std::max<uint64_t>(disk_seq, id);
        }
    }

    SRV_INF("prompt disk cache enabled: dir %s, disk limit %zu MiB (0 = none)\n", disk_dir.c_str(), limit_disk / (1024*1024));
}

size_t server_prompt_cache::disk_size() const {
    size_t res = 0;
    for (const auto & st : states) {
        res += st.disk_bytes;
    }
    return res;
}

// over the disk limit: the oldest folder entries go, except keep
// one entry larger than the whole disk limit: it would take every other entry with it when the limit is enforced,
// and could never be read back, so it does not stay. size() is 0 for a folder that holds no state in RAM: the
// folder's own usage is what counts here
bool server_prompt_cache::over_disk_limit(const server_prompt_cache_state & st) const {
    if (limit_disk == 0 || st.disk_bytes <= limit_disk) {
        return false;
    }
    SRV_WRN(" - prompt state e%" PRIu64 " (%.3f MiB) is larger than the disk limit (%.3f MiB), dropping it\n",
            st.disk_id, st.disk_bytes / (1024.0 * 1024.0), limit_disk / (1024.0 * 1024.0));
    return true;
}

void server_prompt_cache::enforce_disk_limit(const server_prompt_cache_state * keep) {
    if (limit_disk == 0) {
        return;
    }
    // states is oldest first, so one walk from the front removes the oldest folders on disk until the set fits;
    // the running total saves a full rescan per removal
    size_t total = disk_size();
    for (auto it = states.begin(); it != states.end() && total > limit_disk; ) {
        if (&*it == keep || !it->on_disk()) {
            ++it;
            continue;
        }
        SRV_WRN(" - prompt disk folder limit reached, removing the oldest entry on disk (%.3f MiB)\n",
                it->disk_bytes / (1024.0 * 1024.0));
        total -= it->disk_bytes;
        it = drop(it);
    }
}


// remove an entry, and its disk folder if it has one; returns the next entry
std::list<server_prompt_cache_state>::iterator server_prompt_cache::drop(std::list<server_prompt_cache_state>::iterator it) {
    std::error_code ec;
    if (it->on_disk()) {
        std::filesystem::remove_all(it->disk_dir, ec);
    }
    return states.erase(it);
}

// memory pressure: free one entry's RAM, and report the prompt tokens that left the RAM token count with it (0 if
// nothing held RAM). A write-through entry keeps its folder and loses only its state in RAM; below
// --cache-disk-min-mib there is no folder, and nothing about such an entry goes to disk, so it is dropped. A
// throwaway media entry is dropped first whether or not a disk tier is set; with neither, the caller drops the
// oldest entry quietly
size_t server_prompt_cache::free_ram_one() {
    // --cache-media-throwaway: a media state that has not been repeated is the first thing to go - it is not worth
    // the room a continuing conversation needs, and that is just as true with no folder set to spill anything to
    auto it = std::find_if(states.begin(), states.end(), [](const server_prompt_cache_state & st) {
        return st.size() > 0 && st.throwaway;
    });

    if (it != states.end()) {
        // the one kind of entry that is never written: no folder was ever made for it, so the state goes and so does it
        SRV_WRN(" - throwaway prompt state (%.3f MiB) left the RAM cache, dropping the entry\n",
                it->size() / (1024.0 * 1024.0));
        const size_t freed = it->prompt.n_tokens();
        drop(it);
        return freed;
    }

    if (disk_dir.empty()) {
        return 0;
    }

    it = std::find_if(states.begin(), states.end(), [](const server_prompt_cache_state & st) {
        return st.size() > 0;
    });

    if (it == states.end()) {
        return 0;
    }

    if (it->on_disk()) {
        // the folder already holds the state (and stays updatable): only the RAM state goes, nothing is written
        SRV_WRN(" - disk entry e%" PRIu64 " left the RAM cache (%.3f MiB), its folder is kept\n", it->disk_id,
                it->size() / (1024.0 * 1024.0));
        for_each_buffer(*it, [](std::vector<uint8_t> & b) {
            std::vector<uint8_t>().swap(b);
        });
        return it->prompt.n_tokens();
    }

    if (use_disk(it->size())) {
        // the entry leaves the RAM cache and belongs on disk: its folder is written from the buffers it holds, and
        // only then does the RAM go. the token count is read before the spill because a failed
        // write drops the entry: it would be dangling afterwards
        const size_t freed = it->prompt.n_tokens();
        spill_to_disk(it);
        return freed;
    }

    // the only way an entry is thrown away rather than kept: --cache-disk-min-mib is above its size
    SRV_WRN(" - prompt state (%.3f MiB) is below --cache-disk-min-mib, dropping the entry\n",
            it->size() / (1024.0 * 1024.0));
    const size_t freed = it->prompt.n_tokens();
    drop(it);

    return freed;
}

void server_prompt_cache::spill_all() {
    finish_pending();
    while (has_ram_entry() && free_ram_one()) {}
    drain_spills();
}

    // true if any entry still holds its state in RAM (a folder with no state in RAM holds none)
bool server_prompt_cache::has_ram_entry() const {
    return std::any_of(states.begin(), states.end(), [](const server_prompt_cache_state & st) {
        return st.size() > 0;
    });
}

// memory pressure: free one entry's RAM; if nothing holds RAM any more, the oldest entry goes entirely
void server_prompt_cache::evict_oldest() {
    if (free_ram_one()) {
        return;
    }

    // nothing left that holds RAM, so the oldest entry is deleted even though it may still hold a folder
    const auto & oldest = states.front();
    if (oldest.on_disk()) {
        SRV_WRN(" - --cache-ram is too small: deleting a prompt folder (%.3f MiB on disk)\n",
                oldest.disk_bytes / (1024.0 * 1024.0));
    }
    drop(states.begin());
}

// the staging's pages touched by up to 8 threads before the vector's own zero-fill: the first save of a 40k-token
// prompt grew it to 562 MiB in ~167 ms of page faults on one thread (RTX 3090 pod), and the next request waited for it
// (stage_reserve's thread had not finished when the next prompt came). LLAMA_STAGE_TOUCH_THREADS=1: one thread (before)
static void stage_resize(std::vector<uint8_t> & v, size_t n) {
    static const unsigned n_thr = [] {
        const char * e = getenv("LLAMA_STAGE_TOUCH_THREADS");
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        return e ? (unsigned) std::max(1, atoi(e)) : std::min(8u, hw);
    }();
    const size_t chunk = (size_t) 32 << 20;
    if (n_thr > 1 && n > v.size() && n - v.size() >= 4*chunk) {
        v.reserve(n);
        uint8_t * p = v.data();
        const size_t from = v.size();
        std::atomic<size_t> next{from};
        auto touch = [&]() {
            for (;;) {
                const size_t o = next.fetch_add(chunk);
                if (o >= n) {
                    break;
                }
                memset(p + o, 0, std::min(chunk, n - o));
            }
        };
        std::vector<std::thread> th;
        try {
            for (unsigned i = 1; i < n_thr; i++) {
                th.emplace_back(touch);
            }
        } catch (const std::system_error &) {
        }
        touch();
        for (auto & t : th) {
            t.join();
        }
    }
    v.resize(n);
}

void server_stage_buffer::clear() {
    if (buf) {
        ggml_backend_buffer_free(buf);
        buf = nullptr;
    }
    mem = std::vector<uint8_t>();
    ptr = nullptr;
    n   = 0;
}

void server_stage_buffer::alloc(size_t size, ggml_backend_buffer_type_t buft) {
    clear();
    if (buft && size <= ggml_backend_buft_get_max_size(buft)) {
        // (falls back to ordinary memory by itself when pinning is refused)
        buf = ggml_backend_buft_alloc_buffer(buft, size);
        if (buf) {
            ptr = (uint8_t *) ggml_backend_buffer_get_base(buf);
            n   = size;
            return;
        }
    }
    stage_resize(mem, size);
    ptr = mem.data();
    n   = size;
}

void server_stage_buffer::swap(server_stage_buffer & other) {
    mem.swap(other.mem);   // the data's address does not change
    std::swap(buf, other.buf);
    std::swap(ptr, other.ptr);
    std::swap(n,   other.n);
}

ggml_backend_buffer_type_t server_prompt_cache::stage_pinned_buft() {
    if (getenv("LLAMA_STAGE_PINNED") && atoi(getenv("LLAMA_STAGE_PINNED")) == 0) {
        return nullptr;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0) {
            return ggml_backend_dev_host_buffer_type(dev);
        }
    }
    return nullptr;
}

bool server_prompt_cache::sync_mode() {
    static const bool sync = getenv("LLAMA_PROMPT_CACHE_SYNC") && atoi(getenv("LLAMA_PROMPT_CACHE_SYNC")) != 0;
    return sync;
}

void server_prompt_cache::stage_reserve(size_t size_main, size_t size_drft) {
    if (sync_mode() || !disk_dir.empty() || grow_thread.joinable() || (copy_thread.joinable() && !copy_done.load())) {
        return;   // the last save's copy still runs (a short prompt after a long one): the next save grows the staging
    }
    // the last save's copy (done) joined first: the thread reads the staging
    finish_pending();
    const size_t want_main = stage_main.size() < size_main ? size_main + size_main/8 : 0;
    const size_t want_drft = stage_drft.size() < size_drft ? size_drft + size_drft/8 : 0;
    if (want_main == 0 && want_drft == 0) {
        return;
    }
    const size_t stage_new = (want_main ? want_main : stage_main.size()) + (want_drft ? want_drft : stage_drft.size());
    if (limit_size > 0 && size_main + size_drft + stage_new > limit_size) {
        return;
    }
    grow_bytes = want_main + want_drft;
    // the former buffer goes with the thread, which frees it: 10 to 33 ms of the next request's time otherwise (finish_grow)
    if (want_main) {
        grow_main.swap(stage_main);
    }
    if (want_drft) {
        grow_drft.swap(stage_drft);
    }
    auto grow = [this, want_main, want_drft]() {
        try {
            if (want_main) {
                grow_main.alloc(want_main, stage_buft);
            }
            if (want_drft) {
                grow_drft.alloc(want_drft, stage_buft);
            }
        } catch (const std::bad_alloc &) {
            grow_main.clear();
            grow_drft.clear();
        }
    };
    try {
        grow_thread = std::thread(grow);
    } catch (const std::system_error &) {
        grow_bytes = 0;
    }
}

void server_prompt_cache::finish_grow() {
    if (!grow_thread.joinable()) {
        return;
    }
    grow_thread.join();
    if (!grow_main.empty()) {
        stage_main.swap(grow_main);
    }
    if (!grow_drft.empty()) {
        stage_drft.swap(grow_drft);
    }
    grow_main.clear();
    grow_drft.clear();
    grow_bytes = 0;
}

int server_prompt_cache::save_begin(server_prompt & prompt, int n_keep, size_t size_main, size_t size_drft, bool throwaway) {
    finish_pending();
    finish_grow();

    if (!disk_dir.empty()) {
        return -1;
    }

    // first check if the current state is contained fully in the cache
    for (const auto & st : states) {
        if (st.prompt.tokens.get_common_prefix(prompt.tokens) == (int) prompt.tokens.size()) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return 0;
        }
    }

    size_t ckpt_bytes = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        ckpt_bytes += ckpt.size();
    }
    const size_t state_size_new = size_main + size_drft + ckpt_bytes;

    // the staging grows only (an eighth more, for a conversation that grows): its pages are touched once
    const size_t stage_main_new = stage_main.size() < size_main ? size_main + size_main/8 : stage_main.size();
    const size_t stage_drft_new = stage_drft.size() < size_drft ? size_drft + size_drft/8 : stage_drft.size();
    if (limit_size > 0 && state_size_new + stage_main_new + stage_drft_new > limit_size) {
        stage_main.clear();
        stage_drft.clear();
        return -1;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        if (it->prompt.tokens.get_common_prefix(prompt.tokens) == (int) it->prompt.tokens.size()) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", (int) it->prompt.tokens.size());
            it = drop(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room for the entry and the staging's growth before allocating
        const size_t extra = stage_main_new + stage_drft_new - stage_main.size() - stage_drft.size();
        while (!states.empty() && size() + state_size_new + extra > limit_size) {
            if (!has_ram_entry()) {
                break;
            }
            SRV_TRC("%s", " - making room for prompt cache entry\n");
            evict_oldest();
        }
    }

    try {
        if (stage_main.size() < size_main) {
            stage_main.alloc(stage_main_new, stage_buft);
        }
        if (stage_drft.size() < size_drft) {
            stage_drft.alloc(stage_drft_new, stage_buft);
        }
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache staging: %s\n", e.what());
        stage_main.clear();
        stage_drft.clear();
        return 0;
    }

    pending = server_prompt_cache_state();
    pending.prompt.tokens = prompt.tokens.clone();
    pending.throwaway     = throwaway;
    // the checkpoints the slot loses (over more than n_keep tokens: never restored for its next prompt, erased at its
    // launch) moved, the others copied; the order kept on both sides
    for (auto it = prompt.checkpoints.begin(); it != prompt.checkpoints.end();) {
        if (it->n_tokens > n_keep) {
            auto next = std::next(it);
            pending.prompt.checkpoints.splice(pending.prompt.checkpoints.end(), prompt.checkpoints, it);
            it = next;
        } else {
            pending.prompt.checkpoints.push_back(*it);
            ++it;
        }
    }

    pending_main  = size_main;
    pending_drft  = size_drft;
    pending_bytes = state_size_new;
    pending_ok    = false;
    pending_us    = 0;
    pending_on    = true;

    return 1;
}

void server_prompt_cache::save_end() {
    GGML_ASSERT(pending_on && !copy_thread.joinable());

    // the entry's memory allocated and copied from the staging (no zeroing: the copy writes each page once); the thread
    // writes the pending entry's data and pending_ok / pending_us only
    auto copy = [this]() {
        const int64_t t0 = ggml_time_us();
#ifdef __linux__
        if (getenv("LLAMA_SAVE_TIMING")) {
            cpu_set_t m; CPU_ZERO(&m); sched_getaffinity(0, sizeof(m), &m);
            pending_cpus = CPU_COUNT(&m);
        }
#endif
        try {
            pending.data.main.assign(stage_main.data(), stage_main.data() + pending_main);
            pending.data.drft.assign(stage_drft.data(), stage_drft.data() + pending_drft);
            pending_ok = true;
        } catch (const std::bad_alloc &) {
            pending.data.main = std::vector<uint8_t>();
            pending.data.drft = std::vector<uint8_t>();
            pending_ok = false;
        }
        pending_us = ggml_time_us() - t0;
        copy_done.store(true);
    };
    copy_done.store(false);

    try {
        copy_thread = std::thread(copy);
    } catch (const std::system_error &) {
        copy();
    }
}

bool server_prompt_cache::has(const server_tokens & tokens) const {
    if (pending_on && pending.prompt.tokens.get_common_prefix(tokens) == tokens.size()) {
        return true;
    }
    for (const auto & state : states) {
        if (state.prompt.tokens.get_common_prefix(tokens) == tokens.size()) {
            return true;
        }
    }
    return false;
}

void server_prompt_cache::erase(const server_tokens & tokens) {
    if (tokens.size() == 0) {
        return;
    }
    finish_pending();
    drain_spills();
    bool removed = false;
    for (auto it = states.begin(); it != states.end();) {
        const size_t lcp = it->prompt.tokens.get_common_prefix(tokens);
        if (lcp == it->prompt.tokens.size() || lcp == tokens.size()) {
            SRV_TRC(" - erasing cached prompt of %d tokens\n", (int) it->prompt.tokens.size());
            it = drop(it);
            removed = true;
        } else {
            ++it;
        }
    }
    if (removed) {
        update();
    }
}

void server_prompt_cache::finish_pending() {
    if (!pending_on) {
        return;
    }
    const int64_t tj0 = ggml_time_us();
    if (copy_thread.joinable()) {
        copy_thread.join();
    }
    pending_on = false;
    if (getenv("LLAMA_SAVE_TIMING")) {
        SRV_INF("SAVET finish_pending: copy %.2f ms (thread on %d cpus), join wait %.2f ms\n", pending_us / 1e3, pending_cpus, (ggml_time_us() - tj0) / 1e3);
    }

    if (pending_ok) {
        SRV_TRC(" - prompt cache entry of %d tokens copied by its thread in %.2f ms\n",
                pending.prompt.n_tokens(), pending_us / 1000.0);
        states.push_back(std::move(pending));
    } else {
        SRV_ERR("failed to allocate memory for prompt cache state of %.3f MiB\n", pending_bytes / (1024.0 * 1024.0));

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));
    }
    pending = server_prompt_cache_state();
    pending_bytes = 0;

    update();
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    finish_pending();
    commit_spills();

    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size()) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt.size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // over-limit entries reach disk only if they are large enough for a folder (--cache-disk-min-mib). Admitting
    // one that is not would put it in RAM with nowhere else to go, so the test is use_disk(), not "a dir is set"
    if (limit_size > 0 && state_size_new > limit_size) {
        if (!use_disk(state_size_new)) {
            SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                    state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
            return nullptr;
        }
        SRV_TRC(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, will be written to disk\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
    }

    // a state too big for RAM that goes to a folder is spilled right after it is filled (spill_entry), so it never
    // needs the room: evicting the other entries for it would empty the RAM cache for nothing
    const bool to_folder = use_disk(state_size_new) && state_size_new > limit_size;

    // a continuing conversation: the new state replaces a contained entry, and when that entry has a folder it
    // becomes the base the new entry's spill appends to (spill_write) instead of the folder being deleted and the
    // whole state written again. the longest contained folder entry is the previous turn
    server_prompt_cache_state * base = nullptr;
    if (to_folder) {
        for (auto & st : states) {
            const int len = st.prompt.tokens.get_common_prefix(prompt.tokens);
            if (len == (int) st.prompt.tokens.size() && st.on_disk() &&
                    (!base || base->prompt.tokens.size() < st.prompt.tokens.size())) {
                base = &st;
            }
        }
    }
    std::string base_dir;
    uint64_t base_id = 0, base_gen = 0;
    std::vector<server_prompt_cache_state::disk_ckpt_desc> base_descs;
    std::vector<std::array<size_t, 3>> base_sizes;
    size_t base_tokens = 0;

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size()) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            if (&*it == base) {
                // hand the folder over instead of deleting it: drop() removes folders of entries that still name one
                SRV_TRC(" - folder %s handed to the new entry\n", it->disk_dir.c_str());
                base_dir = it->disk_dir;
                base_id  = it->disk_id;
                base_gen = it->disk_gen;
                // the folder is the replaced entry's last save: take its checkpoint table with the folder, so
                // the spill that extends it can keep files with the same rule save_disk has. adoption
                // reconstructs the same table from meta.json, so adopted folders carry it too. the table only
                // describes the folder when the entry is not itself waiting to extend another one
                GGML_ASSERT(!it->disk_append);
                for (const auto & c : it->prompt.checkpoints) {
                    base_descs.push_back({ c.pos_min, c.pos_max, c.n_tokens });
                }
                base_sizes  = it->disk_ckpt_sizes;
                base_tokens = it->prompt.tokens.size();
                it->disk_dir.clear();
            }

            it = drop(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!to_folder && !states.empty() && size() + state_size_new > limit_size) {
            // nothing left that holds RAM: stop here, folder entries are kept. A state over the RAM limit gets
            // this far only when use_disk() accepts it above, and update() writes its folder
            if (!has_ram_entry()) {
                break;
            }

            SRV_TRC("%s", " - making room for prompt cache entry\n");

            evict_oldest();
        }
    }

    std::vector<uint8_t> state_data_tgt;
    std::vector<uint8_t> state_data_dft;
    const int64_t at0 = ggml_time_us();

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        if (!base_dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(base_dir, ec);   // nobody owns the handed-over folder any more
        }
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    const int64_t at1 = ggml_time_us();
    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });
    if (getenv("LLAMA_SAVE_TIMING")) {
        SRV_INF("SAVET alloc: resize %.2f push (tokens + checkpoints copy) %.2f ms, %zu states\n", (at1 - at0) / 1e3, (ggml_time_us() - at1) / 1e3, states.size());
    }

    if (!base_dir.empty()) {
        auto & nw = states.back();
        nw.disk_dir         = std::move(base_dir);
        nw.disk_id          = base_id;
        nw.disk_gen         = base_gen;
        nw.disk_append      = true;
        nw.disk_ckpt_descs  = std::move(base_descs);
        nw.disk_ckpt_sizes  = std::move(base_sizes);
        nw.disk_ckpt_tokens = base_tokens;
    }

    return &states.back();
}

size_t server_prompt_cache::best_lcp(const server_tokens & tokens, int lcp_slot, size_t slot_size) const {
    if (tokens.size() == 0) {
        return 0;
    }

    // mirror load()'s selection rules: an entry that load() would refuse must not ask for the swap
    // either, or the slot saves its whole state, load() declines the entry, and every such request
    // pays a full copy and leaves a duplicate behind that the cache then evicts
    const float f_keep_best = slot_size > 0 ? float(lcp_slot) / slot_size : -1.0f; // empty slot: any cache entry wins
    const float f_sim_best  = float(lcp_slot) / tokens.size();

    size_t best = 0;
    for (const auto & st : states) {
        const int lcp_cur = st.prompt.tokens.get_common_prefix(tokens);

        const float f_keep_cur = float(lcp_cur) / st.prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens.size();

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            best = std::max<size_t>(best, (size_t) lcp_cur);
        }
    }
    return best;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, server_disk_ref * ref) {
    commit_spills();

    const int lcp_best = prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = prompt.tokens.size() > 0 ? float(lcp_best) / prompt.tokens.size() : -1.0f; // empty slot: any cache entry wins
    float f_sim_best  = float(lcp_best) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    // the pending entry (save_begin) waited for only if it can be taken (the slot's own save, just made, cannot: same
    // tokens as the base)
    if (pending_on) {
        const int   lcp_p    = pending.prompt.tokens.get_common_prefix(tokens_new);
        const float f_keep_p = pending.prompt.tokens.size() > 0 ? float(lcp_p) / pending.prompt.tokens.size() : 0.0f;
        const float f_sim_p  = float(lcp_p) / tokens_new.size();
        if (f_keep_p >= 0.25f && f_keep_best < f_keep_p && f_sim_best < f_sim_p) {
            finish_pending();
        }
    }

    auto it_best = states.end();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;

            it_best = it;
        }
    }

    if (it_best != states.end()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

        if (it_best->on_disk() && it_best->size() > 0) {
            // folder entry that still holds its state in RAM: restore from RAM; the folder stays the entry's state, so the slot keeps its link
            auto & st = *it_best;
            const size_t n_tgt = llama_state_seq_set_data_ext(ctx_tgt, st.data.main.data(), st.data.main.size(), id_slot, 0);
            if (n_tgt != st.data.main.size()) {
                SRV_ERR("failed to restore state with size %zu\n", st.data.main.size());
                return false;
            }
            if (!st.data.drft.empty()) {
                GGML_ASSERT(ctx_dft);
                const size_t n_dft = llama_state_seq_set_data_ext(ctx_dft, st.data.drft.data(), st.data.drft.size(), id_slot, 0);
                if (n_dft != st.data.drft.size()) {
                    SRV_WRN("failed to restore state with size %zu\n", st.data.drft.size());
                    return false;
                }
            }

            prompt.tokens      = st.prompt.tokens.clone();
            prompt.checkpoints = std::move(st.prompt.checkpoints);

            // its RAM state goes: the entry keeps the checkpoints' metadata only, as in the folder
            st.prompt.checkpoints.clear();
            for (const auto & c : prompt.checkpoints) {
                st.prompt.checkpoints.push_back(ckpt_meta(c));
            }
            for_each_buffer(st, [](std::vector<uint8_t> & b) {
                std::vector<uint8_t>().swap(b);
            });

            SRV_INF(" - disk entry e%" PRIu64 " loaded from RAM, not from its folder\n", st.disk_id);

            if (ref) {
                ref->id  = st.disk_id;
                ref->gen = st.disk_gen;
            }
            states.splice(states.end(), states, it_best);
            return true;
        }

        if (it_best->on_disk()) {
            const bool ok = load_disk(*it_best, prompt, ctx_tgt, ctx_dft, id_slot);
            if (!ok) {
                drop(it_best);
                if (ref) {
                    ref->clear();
                }
                return false;
            }
            if (ref) {
                ref->id  = it_best->disk_id;
                ref->gen = it_best->disk_gen;
            }
            // the entry stays (its folder is the slot's state now), as the most recent one
            states.splice(states.end(), states, it_best);
            return true;
        }

        if (ref) {
            ref->clear();
        }

        {
            auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }

            data.clear();
            data.shrink_to_fit();
        }

        {
            auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }

                data.clear();
                data.shrink_to_fit();
            }
        }

        prompt = std::move(it_best->prompt);

        drop(it_best);
    }

    return true;
}

// ---- write-through disk entries (--cache-disk-min-mib) ----

// bytes actually used on disk by the files below dir
static size_t dir_disk_usage(const std::string & dir) {
    size_t res = 0;
    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(dir, ec); !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
#ifdef _WIN32
        // shortcut: no st_blocks on Windows, so the limit bounds apparent size there; sparse or
        // transparently compressed folders would count differently. Upgrade if the disk tier ships
        // for Windows in earnest
        // file_size reports a directory as an error: it must not share the loop's own error code, or
        // the walk stops at the first subfolder and the big segment files inside never get counted
        std::error_code fec;
        if (it->is_regular_file(fec) && !fec) {
            const auto sz = std::filesystem::file_size(it->path(), fec);
            if (!fec) {
                res += (size_t) sz;
            }
        }
#else
        struct stat sb;
        if (::stat(it->path().c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) {
            res += (size_t) sb.st_blocks * 512;
        }
#endif
    }
    return res;
}

// a folder's entry in its parent has to reach the disk as well as its contents, or a crash can leave the folder
// holding state with nothing in it that says who wrote it: no later start would adopt it or reclaim it
static void fsync_dir(const std::string & dir) {
#ifdef _WIN32
    // GENERIC_WRITE: FlushFileBuffers fails with ERROR_ACCESS_DENIED on a lesser handle
    HANDLE h = CreateFileA(dir.c_str(), GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        FlushFileBuffers(h);
        CloseHandle(h);
    }
#else
    int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd >= 0) {
        fsync(fd);
        ::close(fd);
    }
#endif
}

static bool write_bin(const std::string & path, const std::vector<uint8_t> & b) {
#ifdef _WIN32
    FILE * f = std::fopen(path.c_str(), "wb");  // Windows handles are not inherited by default
#else
    FILE * f = std::fopen(path.c_str(), "wbe"); // O_CLOEXEC: a spawned tool must not hold the file open
#endif
    if (!f) {
        return false;
    }
    bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    // the bytes have to be on the disk before the folder says they are: fclose alone leaves them in the OS cache,
    // and a power loss can then leave a file of the right size holding nothing
    ok = (std::fflush(f) == 0) && ok;
#ifdef _WIN32
    if (ok) {
        ok = (_commit(_fileno(f)) == 0);
    }
#else
    if (ok) {
        ok = (fsync(fileno(f)) == 0);
    }
#endif
    ok = (std::fclose(f) == 0) && ok;
    return ok;
}

static bool read_bin(const std::string & path, size_t size, std::vector<uint8_t> & b) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    b.resize(size);
    bool ok = true;
    for (size_t off = 0; ok && off < size; ) {
        const size_t n = std::min<size_t>(size - off, 32 * 1024 * 1024);
        ok = std::fread(b.data() + off, 1, n, f) == n;
#if defined(__linux__)
        // a buffered read leaves the bytes it read in the page cache; parking GiB of read-once
        // checkpoint state there makes the kernel reclaim other data to make room, so the load
        // spends its time evicting instead of reading. dropping each chunk's pages as soon as
        // they are read keeps the cache footprint at one chunk plus the readahead window.
        // fadvise only ever drops clean pages (these just are), cannot fail a read and cannot
        // change a byte
        posix_fadvise(fileno(f), (off_t) off, (off_t) n, POSIX_FADV_DONTNEED);
#endif
        off += n;
    }
    // the file must hold exactly size bytes
    ok = ok && std::fgetc(f) == EOF;
    std::fclose(f);
    return ok;
}

static std::string ckpt_path(const std::string & dir, const common_prompt_checkpoint & c, const char * part) {
    return dir + "/ckpt_" + std::to_string(c.pos_max) + "_" + part + ".bin";
}

static const char * dir_mode_str(int32_t mode) {
    switch (mode) {
        case LLAMA_STATE_DIR_APPEND:          return "append";
        case LLAMA_STATE_DIR_TRUNCATE_APPEND: return "truncate+append";
        default:                              return "full";
    }
}

// walk the media chunks of a prompt in order: f(chunk, first token index, length) for each one. The same
// find_chunk + n_tokens + skip walk appears wherever the server reads a prompt's media, and those walks
// must not drift apart. f returning false stops the walk
// shortcut: f re-derives the raw tokens if it needs them; a walk that also edited the token vector in
// place would have to pass it through - only tokens_for_save_dir does, and it captures its own copy
template<typename F>
static bool for_each_media_chunk(const server_tokens & t, F && f) {
    const llama_tokens raw = t.get_raw_tokens();
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] != LLAMA_TOKEN_NULL) {
            continue;
        }
        const auto & chunk = t.find_chunk(i);
        const size_t n = std::max<size_t>(1, mtmd_input_chunk_get_n_tokens(chunk.get()));
        if (!f(chunk.get(), i, n)) {
            return false;
        }
        i += n - 1;
    }
    return true;
}

// the tokens for llama_state_seq_save_dir, which only compares them with the previous save's: the positions of a media
// chunk (LLAMA_TOKEN_NULL) get negative keys hashed from the chunk id, so equal media compare equal, as in
// server_tokens::get_common_prefix, and the save can be incremental. A token holds 32 bits, so the 64-bit FNV-1a hash
// of the id is split over the first two positions of the chunk (30 bits each).
static llama_tokens tokens_for_save_dir(const server_tokens & t) {
    llama_tokens v = t.get_raw_tokens();
    for_each_media_chunk(t, [&v](auto chunk, size_t i, size_t n) {
        const std::string id = mtmd_input_chunk_get_id(chunk);
        const uint64_t h = fnv1a(14695981039346656037ull, id.data(), id.size());
        // negative: never a vocab id, never LLAMA_TOKEN_NULL
        const llama_token key_lo = -2 - (llama_token) (h & 0x3fffffff);
        const llama_token key_hi = -2 - (llama_token) ((h >> 30) & 0x3fffffff);
        for (size_t j = i; j < i + n && j < v.size(); ++j) {
            v[j] = (j == i + 1) ? key_hi : key_lo;
        }
        return true;
    });
    return v;
}

// create the e<id> folder and write the ownership marker before any state: a save or spill
// killed half way leaves a folder that is recognisable as ours, so the next start reclaims it
// instead of leaking it outside --cache-disk-max-mib forever
bool server_prompt_cache::new_folder(server_prompt_cache_state & st) {
    st.disk_id  = ++disk_seq;
    st.disk_dir = disk_dir + "/e" + std::to_string(st.disk_id);
    return make_folder_dir(st);
}

// the folder and its marker for an id already taken (the spill worker gets its id under the cache lock)
bool server_prompt_cache::make_folder_dir(server_prompt_cache_state & st) {
    std::error_code ec;
    std::filesystem::remove_all(st.disk_dir, ec);
    std::filesystem::create_directories(st.disk_dir, ec);
    if (ec) {
        SRV_ERR("cannot create %s: %s\n", st.disk_dir.c_str(), ec.message().c_str());
        return false;
    }

    std::ofstream marker(st.disk_dir + "/" + disk_marker, std::ios::binary);
    if (!marker) {
        SRV_ERR("cannot write %s/%s\n", st.disk_dir.c_str(), disk_marker);
        return false;
    }
    fsync_dir(st.disk_dir);
    return true;
}

// --cache-media-throwaway: the part of a prompt that a later request could reuse - everything up to and including its
// last media chunk - with each chunk's positions keyed by the chunk id (tokens_for_save_dir), so the same media gives
// the same key and a different photo gives a different one. 0 means the prompt has no media
uint64_t server_prompt_cache::media_key(const server_prompt & prompt) {
    size_t n_media_end = 0;
    for_each_media_chunk(prompt.tokens, [&prompt, &n_media_end](auto, size_t i, size_t n) {
        n_media_end = std::min(prompt.tokens.size(), i + n);
        return true;
    });

    if (!n_media_end) {
        return 0;
    }

    const llama_tokens v = tokens_for_save_dir(prompt.tokens);

    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n_media_end; ++i) {
        h = fnv1a(h, &v[i], sizeof(v[i]));
    }

    return h ? h : 1; // 0 is the "no media" answer, so a real hash of 0 cannot mean that
}

// does the entry's prompt agree with this prompt everywhere but a tail of plain tokens? get_common_prefix is
// chunk aware (it compares media chunk ids), so agreement runs as far as the media does; what may still differ
// is the trailing template text, which a fresh render of the chat template moves around - measured at 7 tokens
// on the test template. a chunk that reaches into the leftover tail means the media itself changed, and an
// agreement that covers no media at all is no agreement - every prompt shares the chat template header
static bool agrees_to_plain_tail(const server_tokens & entry, const server_tokens & prompt) {
    const size_t lcp = entry.get_common_prefix(prompt);
    // no early "fully contained means true": a contained entry still has to agree through its media, because
    // an agreement covering no media is no agreement. the case this closes: a text-only entry a new photo
    // prompt contains outright (the template's generation header is the same tokens as a mid-conversation
    // assistant header) - without the media check the conversation's first photo would be cached as normal

    // only a short tail may disagree: the trailing template text that a fresh render of the chat template moves
    // around, measured at 7 tokens on the test template. a longer disagreement is a fork - the same photo with a
    // different question - and a fork is a different prompt, however much of the entry it shares
    // shortcut: assumes that tail stays within 16 tokens; a template rendering a longer generation prompt would
    // read a continued conversation as a fork, costing the continuation its keeper status, not its folder
    if (entry.size() - lcp > 16) {
        return false;
    }

    bool covers_media = false;
    // a stopped walk means false, not merely "no further chunks": a chunk at or past the
    // agreement ends the agreement, and an earlier chunk must not make it true again
    const bool walk_ok = for_each_media_chunk(entry, [&lcp, &covers_media](auto, size_t i, size_t n) {
        if (i >= lcp) {
            return false; // media in the leftover tail
        }
        if (i + n > lcp) {
            return false; // a chunk reaching past the agreement - a different chunk sits at it
        }
        covers_media = true;
        return true;
    });
    return walk_ok && covers_media;
}

// one sighting of a media prefix: true when this prompt is still throwaway - it has been seen fewer than
// media_throwaway distinct times - and false once it has been seen often enough to be cached normally. The ring
// remembers the length of the last sighting so that saving the very same prompt again is not counted as a new
// one. It wraps, so the cost of forgetting an old prefix is one turn of caching for a conversation that outlived it
bool server_prompt_cache::media_admit(const server_prompt & prompt) {
    if (media_throwaway == 0) {
        return false;
    }

    const uint64_t key = media_key(prompt);
    if (!key) {
        return false;
    }

    const uint32_t size = (uint32_t) prompt.tokens.size();

    for (auto & e : media_ring) {
        if (e.key != key) {
            continue;
        }

        // the same prompt saved again is not a new sighting: prompt_save runs again when an idle slot is saved
        // as another task starts, when the same request comes back and on a flush, and the slot that holds the
        // prompt has taken its cache entry over. same prefix at the same length is that prompt; a new turn of
        // the conversation is longer, a different prompt under the same prefix has another length or key
        // shortcut: the ring keeps one length per prefix, so two live conversations of different lengths over
        // the same prefix can let a re-save of the shorter one count - promoting one sighting early; two
        // different prompts of the SAME length under one prefix count as one sighting - delaying promotion by
        // one turn. the count also stands when alloc later refuses the save (prompt already contained in a
        // cached entry): same bound, one folder a turn early
        if (e.size == size) {
            return e.n < media_throwaway;
        }

        e.size = size;
        if (e.n < media_throwaway) {
            e.n++;
        }

        return e.n < media_throwaway;
    }

    media_ring[media_cur] = { key, 1, size };
    media_cur = (media_cur + 1) % media_ring.size();

    return 1 < media_throwaway;
}

// --cache-media-throwaway: does this prompt grow out of an entry the cache already keeps as a normal one? the new
// turn may have brought another image, so its media prefix is new and would read as a first sighting, but saving it
// as throwaway would delete the folder of the entry it contains - every save drops the prompts fully contained in
// it - and demote the whole conversation back to RAM that is evicted first
bool server_prompt_cache::extends_kept_entry(const server_prompt & prompt) const {
    for (const auto & st : states) {
        if (st.throwaway || st.prompt.tokens.size() == 0) {
            continue;
        }
        if (agrees_to_plain_tail(st.prompt.tokens, prompt.tokens)) {
            return true;
        }
    }
    return false;

}

// the tokens stored in a folder's side-car: plain tokens for a text prompt, the serialized prompt (media chunks
// included, see server_tokens::serialize) when it has media, so an adopted prompt gets the same chunks back
static llama_tokens tokens_for_meta(const server_tokens & t) {
    const llama_tokens raw = t.get_raw_tokens();
    if (std::find(raw.begin(), raw.end(), LLAMA_TOKEN_NULL) == raw.end()) {
        return raw;
    }

    const std::vector<char> bytes = t.serialize();
    GGML_ASSERT(bytes.size() % sizeof(llama_token) == 0);
    llama_tokens words(bytes.size() / sizeof(llama_token));
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return words;

}

bool server_prompt_cache::save_disk(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, server_disk_ref & ref) {
    for (const auto & st : states) {
        if (st.prompt.tokens.get_common_prefix(prompt.tokens) == prompt.tokens.size()) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return false;
        }
    }

    // the entry the slot's state came from is updated in place if it is still what the slot loaded or saved, and the
    // slot's prompt still overlaps it (at least half of its tokens); otherwise a new folder is made and it stays
    auto it_ref = states.end();
    if (ref.id != 0) {
        it_ref = std::find_if(states.begin(), states.end(), [&](const server_prompt_cache_state & st) {
            return st.on_disk() && st.disk_id == ref.id && st.disk_gen == ref.gen;
        });
        if (it_ref != states.end() && 2*it_ref->prompt.tokens.get_common_prefix(prompt.tokens) < it_ref->prompt.tokens.size()) {
            SRV_INF(" - disk entry e%" PRIu64 " no longer matches the slot's prompt, saving to a new folder\n", ref.id);
            it_ref = states.end();
        }
    }

    // cached prompts fully contained in this one are obsolete
    for (auto it = states.begin(); it != states.end();) {
        if (it != it_ref && it->prompt.tokens.get_common_prefix(prompt.tokens) == it->prompt.tokens.size()) {
            SRV_TRC(" - removing obsolete cached prompt with length %zu\n", it->prompt.tokens.size());
            it = drop(it);
        } else {
            ++it;
        }
    }

    if (it_ref == states.end()) {
        states.push_back(server_prompt_cache_state{});
        if (!new_folder(states.back())) {
            // the entry is already in the list: leaving it would keep a ghost with no tokens and no state, and
            // its folder has no marker, so no later start would reclaim it either
            ref.clear();
            drop(std::prev(states.end()));
            return false;
        }
    } else {
        states.splice(states.end(), states, it_ref);
    }

    auto & st = states.back();
    const std::string & dir = st.disk_dir;

    // the metadata goes first: a folder that is being changed must not be adopted. the unlink
    // has to reach the disk before the state below it: POSIX does not promise the remove is
    // ordered against the later fsyncs, and without this a power loss could bring the old
    // meta.json back next to new state files
    if (!disk_fingerprint.is_null()) {
        std::error_code ec_meta;
        std::filesystem::remove(dir + "/meta.json", ec_meta);
        fsync_dir(dir);
    }

    const int64_t t_start = ggml_time_us();

    // a prefix shared with the folder's previous content: checkpoints within it are unchanged
    const size_t lcp_old = st.prompt.tokens.get_common_prefix(prompt.tokens);

    const llama_tokens  toks_v = tokens_for_save_dir(prompt.tokens);
    const llama_token * toks   = toks_v.data();

    llama_state_dir_stats s_tgt = {};
    llama_state_dir_stats s_dft = {};

    bool ok = llama_state_seq_save_dir(ctx_tgt, id_slot, (dir + "/tgt").c_str(), toks, prompt.tokens.size(), LLAMA_STATE_SEQ_FLAGS_NONE, &s_tgt) > 0;
    if (ok && ctx_dft) {
        ok = llama_state_seq_save_dir(ctx_dft, id_slot, (dir + "/dft").c_str(), toks, prompt.tokens.size(), LLAMA_STATE_SEQ_FLAGS_NONE, &s_dft) > 0;
    }

    // checkpoints: files of the previous save are kept for the checkpoints inside the unchanged prefix
    std::list<common_prompt_checkpoint> ckpts_meta;
    std::vector<std::array<size_t, 3>>  ckpt_sizes;
    std::unordered_set<std::string>     ckpt_files;
    size_t ckpt_written = 0;
    for (const auto & c : prompt.checkpoints) {
        if (!ok) {
            break;
        }
        const std::array<size_t, 3> sz = { c.data_tgt.size(), c.data_dft.size(), c.data_spec.size() };

        bool keep = false;
        {
            size_t i = 0;
            for (const auto & o : st.prompt.checkpoints) {
                if (o.pos_min == c.pos_min && o.pos_max == c.pos_max && o.n_tokens == c.n_tokens &&
                    (size_t) c.n_tokens <= lcp_old && i < st.disk_ckpt_sizes.size() && st.disk_ckpt_sizes[i] == sz) {
                    keep = true;
                    break;
                }
                ++i;
            }
        }

        const char * parts[3] = { "tgt", "dft", "spec" };
        const std::vector<uint8_t> * bufs[3] = { &c.data_tgt, &c.data_dft, &c.data_spec };
        for (int k = 0; k < 3 && ok; ++k) {
            const std::string path = ckpt_path(dir, c, parts[k]);
            ckpt_files.insert(std::filesystem::path(path).filename().string());
            if (!keep) {
                ok = write_bin(path, *bufs[k]);
                ckpt_written += bufs[k]->size();
            }
        }

        ckpts_meta.push_back(ckpt_meta(c));
        ckpt_sizes.push_back(sz);
    }

    if (!ok) {
        SRV_WRN("disk state save: e%" PRIu64 " failed (%s), entry dropped\n", st.disk_id,
                s_tgt.reason[0] ? s_tgt.reason : s_dft.reason[0] ? s_dft.reason : "write error");
        ref.clear();
        drop(std::prev(states.end()));
        return false;
    }

    // files of checkpoints that are gone
    {
        std::error_code ec;
        // stepped by hand like the startup scan: an entry that vanishes mid-scan (or turns unreadable)
        // must not throw out of a save
        for (auto it = std::filesystem::directory_iterator(dir, ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
            const std::string name = it->path().filename().string();
            if (name.rfind("ckpt_", 0) == 0 && ckpt_files.count(name) == 0) {
                std::error_code rec;
                std::filesystem::remove(it->path(), rec);
            }
        }
        std::error_code dec;
        if (!ctx_dft) {
            std::filesystem::remove_all(dir + "/dft", dec);
        }
    }

    // the state in RAM is stale now (--cache-disk-all makes a new one through keep_ram)
    for_each_buffer(st, [](std::vector<uint8_t> & b) {
        std::vector<uint8_t>().swap(b);
    });

    st.prompt.tokens      = prompt.tokens.clone();
    st.prompt.checkpoints = std::move(ckpts_meta);
    st.disk_ckpt_sizes    = std::move(ckpt_sizes);
    st.disk_dft           = ctx_dft != nullptr;
    st.disk_bytes         = dir_disk_usage(dir);
    st.disk_gen++;

    ref.id  = st.disk_id;
    ref.gen = st.disk_gen;

    // the side-car is written last, so a folder whose save did not finish is not adopted (its old meta.json was removed above)
    if (!disk_fingerprint.is_null()) {
        write_disk_meta(st, tokens_for_meta(st.prompt.tokens));
    }

    size_t ckpt_total = 0;
    for (const auto & sz : st.disk_ckpt_sizes) {
        ckpt_total += sz[0] + sz[1] + sz[2];
    }
    const size_t total   = s_tgt.bytes_total + s_dft.bytes_total + ckpt_total;
    const size_t written = s_tgt.bytes_written + s_dft.bytes_written + ckpt_written;

    // the mode of the target state; the draft's is shown if it differs
    std::string mode = dir_mode_str(s_tgt.mode);
    if (ctx_dft && s_dft.mode != s_tgt.mode) {
        mode += std::string(" (draft: ") + dir_mode_str(s_dft.mode) + ")";
    }
    SRV_WRN("disk state save: e%" PRIu64 " %s, wrote %.1f MiB of %.1f MiB, %.0f ms (%d tokens, %zu checkpoints)\n",
            st.disk_id, mode.c_str(), written / (1024.0 * 1024.0), total / (1024.0 * 1024.0),
            (ggml_time_us() - t_start) / 1000.0, (int) prompt.tokens.size(), st.prompt.checkpoints.size());
    if (s_tgt.mode == LLAMA_STATE_DIR_FULL && s_tgt.reason[0]) {
        SRV_INF(" - e%" PRIu64 " full save: %s\n", st.disk_id, s_tgt.reason);
    }
    if (ctx_dft && s_dft.mode == LLAMA_STATE_DIR_FULL && s_dft.reason[0] && s_tgt.mode != LLAMA_STATE_DIR_FULL) {
        SRV_INF(" - e%" PRIu64 " full save of the draft state: %s\n", st.disk_id, s_dft.reason);
    }

    if (over_disk_limit(st)) {
        drop(std::prev(states.end()));
        ref.clear();   // the save did not leave an entry behind: the caller must not hold on to this one
        return false;
    }

    enforce_disk_limit(&st);

    return true;
}

// the RAM cache is dropping this entry and it belongs on disk (--cache-disk-dir, --cache-disk-min-mib): the folder is
// written from the buffers the entry already holds, with no context, and the RAM goes once it is on disk. The layout
// comes from the capture taken when the state was saved, so this is the folder llama_state_seq_save_dir would have
// written: reloading it and saving again appends to it, it is not a second format
// A spill writes a whole state to its folder: seconds on a real disk. Done inline, it stalled the request that
// admitted the new prompt. So the entry leaves the cache at once, a worker thread writes it, and commit_spills()
// rejoins it to the cache (under the cache lock) when the write is done. While its spill is in flight the entry is
// out of the cache, so a request for that conversation re-prefills it. The RAM a spill holds is not counted against
// --cache-ram; past that budget the caller waits for the spills in flight to be written, so a burst can stall the
// request that evicts. shortcut: that wait is the one visible cost of the async spill; upgrade if it shows in the logs.
// The --cache-disk-max-mib cap counts the folders already committed; the spills in flight join it at commit.
void server_prompt_cache::spill_to_disk(std::list<server_prompt_cache_state>::iterator it) {
    // every part of the state that is held needs a layout of its own; without one there is no way to lay the folder
    // out without a context, so the entry goes
    if (it->dir_cap[0].empty() || (!it->data.drft.empty() != !it->dir_cap[1].empty())) {
        SRV_WRN(" - prompt state (%.3f MiB) has no captured folder layout, dropping the entry\n",
                it->size() / (1024.0 * 1024.0));
        drop(it);
        return;
    }

    const size_t ram = it->size();
    {
        // backpressure: past the RAM budget, a burst of evictions waits for the spills in flight to be written. Dropping
        // the entry instead would lose it: the shutdown flush queues every entry at once and must keep them all. The
        // wait cannot deadlock: the worker never takes the cache lock. An entry larger than the budget on its own goes
        // through once nothing else is in flight
        std::unique_lock<std::mutex> lk(spill_mu);
        spill_done_cv.wait(lk, [this, ram] {
            return limit_size == 0 || spill_ram == 0 || spill_ram + ram <= limit_size;
        });
        spill_ram += ram;
    }

    auto job = std::make_unique<spill_job>();
    job->st        = std::move(*it);
    job->ram_bytes = ram;
    states.erase(it);

    // the id is taken here, under the cache lock, so two spills never share a folder; the worker creates the folder.
    // an entry that took over the folder of the entry it replaces keeps that folder, and the spill extends it
    if (!job->st.disk_append) {
        job->st.disk_id  = ++disk_seq;
        job->st.disk_dir = disk_dir + "/e" + std::to_string(job->st.disk_id);
    }
    {
        std::lock_guard<std::mutex> lk(spill_mu);
        spill_queue.push_back(std::move(job));
        spill_pending++;
    }
    spill_cv.notify_one();
}

// drops the entry alloc() just made, when it turns out it cannot be written from RAM
void server_prompt_cache::forget(server_prompt_cache_state * cur) {
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (&*it == cur) {
            drop(it);
            return;
        }
    }
}

// the entry alloc() just made for a state too big for RAM goes to its folder now, from the spill worker
void server_prompt_cache::spill_entry(server_prompt_cache_state * cur) {
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (&*it == cur) {
            spill_to_disk(it);
            return;
        }
    }
}

void server_prompt_cache::spill_worker_main() {
    for (;;) {
        std::unique_ptr<spill_job> job;
        {
            std::unique_lock<std::mutex> lk(spill_mu);
            spill_cv.wait(lk, [this] { return spill_stop || !spill_queue.empty(); });
            if (spill_queue.empty()) {
                return;
            }
            job = std::move(spill_queue.front());
            spill_queue.pop_front();
        }

        // a throw here would end the thread, and with it the process: the job counts as failed, as a failed write does
        try {
            spill_write(*job);
        } catch (const std::exception & e) {
            SRV_ERR("spill of e%" PRIu64 " failed: %s\n", job->st.disk_id, e.what());
            std::error_code ec;
            std::filesystem::remove_all(job->st.disk_dir, ec);
        } catch (...) {
            SRV_ERR("spill of e%" PRIu64 " failed\n", job->st.disk_id);
            std::error_code ec;
            std::filesystem::remove_all(job->st.disk_dir, ec);
        }

        std::lock_guard<std::mutex> lk(spill_mu);
        spill_ram -= job->ram_bytes;
        spill_pending--;
        spill_finished.push_back(std::move(job));
        spill_done_cv.notify_all();
    }
}

// the worker's pause points. a single wait is capped so a wedged load cannot hold up spills (or shutdown)
// forever; the loads it yields to finish in seconds. the job yields up to a fixed total before writing
// regardless: on a server with several slots and a constant stream of loads, each spill's delay stays bounded
void server_prompt_cache::spill_yield(spill_job & job) {
    std::unique_lock<std::mutex> lk(load_mtx);
    if (!write_yield_on || load_busy == 0 || job.yield_us >= 60 * 1000 * 1000) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    load_cv.wait_for(lk, std::chrono::seconds(30), [this] { return load_busy == 0; });
    job.yield_us += ggml_time_us() - t0;
}

// the folder write itself: runs on the worker, owns the job's state, reads the cache's settings and nothing else
void server_prompt_cache::spill_write(spill_job & job) {
    const int64_t t_start = ggml_time_us();
    server_prompt_cache_state & st = job.st;

    // a folder handed over from the entry this state replaces stays as it is: the spill below extends it, keeping
    // the rows the two states agree on. every other spill writes a fresh folder
    const bool append_base = st.disk_append;
    st.disk_append = false;
    SRV_TRC(" - spill of e%" PRIu64 " %s\n", st.disk_id, append_base ? "extends its folder" : "writes a new folder");

    if (append_base) {
        // the old side-car must not survive to vouch for a half-written extension, as in save_disk
        if (!disk_fingerprint.is_null()) {
            std::error_code ec_meta;
            std::filesystem::remove(st.disk_dir + "/meta.json", ec_meta);
            fsync_dir(st.disk_dir);
        }

        // checkpoint files of the replaced turn that the new state no longer lists would pile up in the reused
        // folder, and the disk limit counts every byte in it
        std::vector<std::string> keep_ckpt;
        for (const auto & c : st.prompt.checkpoints) {
            for (const char * part : { "tgt", "dft", "spec" }) {
                keep_ckpt.push_back(ckpt_path(st.disk_dir, c, part));
            }
        }
        std::error_code ec_dir;
        for (const auto & e : std::filesystem::directory_iterator(st.disk_dir, ec_dir)) {
            const std::string p = e.path().string();
            if (!ec_dir && p.find("/ckpt_") != std::string::npos
                    && std::find(keep_ckpt.begin(), keep_ckpt.end(), p) == keep_ckpt.end()) {
                std::error_code ec_rm;
                std::filesystem::remove(p, ec_rm);
            }
        }
    } else if (!make_folder_dir(st)) {
        std::error_code ec;
        std::filesystem::remove_all(st.disk_dir, ec);
        return;
    }

    const llama_tokens toks = tokens_for_save_dir(st.prompt.tokens);

    llama_state_dir_stats s_tgt, s_dft;
    memset(&s_tgt, 0, sizeof(s_tgt));
    memset(&s_dft, 0, sizeof(s_dft));

    spill_yield(job);

    bool ok = llama_state_dir_spill_append((st.disk_dir + "/tgt").c_str(), toks.data(), st.prompt.tokens.size(),
            st.data.main.data(), st.data.main.size(), st.dir_cap[0].data(), st.dir_cap[0].size(), &s_tgt) > 0;
    if (ok && !st.data.drft.empty()) {
        spill_yield(job);
        ok = llama_state_dir_spill_append((st.disk_dir + "/dft").c_str(), toks.data(), st.prompt.tokens.size(),
                st.data.drft.data(), st.data.drft.size(), st.dir_cap[1].data(), st.dir_cap[1].size(), &s_dft) > 0;
    }

    // checkpoints: the same files a save writes, from the data the entry holds
    std::vector<std::array<size_t, 3>> ckpt_sizes;
    for (auto & c : st.prompt.checkpoints) {
        if (!ok) {
            break;
        }
        const std::array<size_t, 3> sz = { c.data_tgt.size(), c.data_dft.size(), c.data_spec.size() };

        // the keep rule save_disk has: the handed-over folder holds this exact checkpoint already (same range,
        // same token count, same recorded sizes) and the checkpoint lies within the tokens the folder covers.
        // without the keep, every spill rewrites (and re-fsyncs) every checkpoint of the conversation
        bool keep = false;
        {
            size_t i = 0;
            for (const auto & o : st.disk_ckpt_descs) {
                if (o.pos_min == c.pos_min && o.pos_max == c.pos_max && o.n_tokens == c.n_tokens &&
                        (size_t) c.n_tokens <= st.disk_ckpt_tokens &&
                        i < st.disk_ckpt_sizes.size() && st.disk_ckpt_sizes[i] == sz) {
                    keep = true;
                    break;
                }
                ++i;
            }
        }

        const char * parts[3] = { "tgt", "dft", "spec" };
        const std::vector<uint8_t> * bufs[3] = { &c.data_tgt, &c.data_dft, &c.data_spec };
        ckpt_sizes.push_back(sz);
        for (int k = 0; k < 3 && ok; ++k) {
            const std::string path = ckpt_path(st.disk_dir, c, parts[k]);
            // the record is trusted only as far as the file confirms it: a kept checkpoint must really be there
            // at the recorded size, anything else is written
            bool here = false;
            if (keep) {
                std::error_code ec;
                const auto have = std::filesystem::file_size(path, ec);
                here = !ec && (size_t) have == bufs[k]->size();
            }
            if (!here) {
                spill_yield(job);
                ok = write_bin(path, *bufs[k]);
            }
        }
    }

    if (!ok) {
        std::error_code ec;
        std::filesystem::remove_all(st.disk_dir, ec);
        return;
    }

    st.disk_dft        = !st.data.drft.empty();
    st.disk_ckpt_sizes = std::move(ckpt_sizes);
    // the hand-over table is consumed: the folder now matches this entry's own checkpoints, and its tokens
    st.disk_ckpt_descs.clear();
    st.disk_ckpt_tokens = 0;
    st.disk_bytes       = dir_disk_usage(st.disk_dir);
    st.disk_gen++;

    // the RAM goes, and the layout with it: the folder holds the state now, and a later save of this entry goes
    // through a context and rewrites the folder itself
    for_each_buffer(st, [](std::vector<uint8_t> & b) {
        std::vector<uint8_t>().swap(b);
    });
    for (int k = 0; k < 2; ++k) {
        std::vector<uint8_t>().swap(st.dir_cap[k]);
    }

    // the side-car goes last, so a folder whose spill did not finish is not adopted
    if (!disk_fingerprint.is_null()) {
        write_disk_meta(st, tokens_for_meta(st.prompt.tokens));
    }

    job.ok = true;
    if (s_tgt.mode == LLAMA_STATE_DIR_FULL) {
        SRV_WRN(" - spilled e%" PRIu64 " to disk: full, %.3f MiB, %.0f ms (%d tokens, %zu checkpoints)\n", st.disk_id,
                st.disk_bytes / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0,
                (int) st.prompt.tokens.size(), st.prompt.checkpoints.size());
    } else {
        SRV_WRN(" - spilled e%" PRIu64 " to disk: appended, wrote %.3f MiB of %.3f MiB, %.0f ms (%d tokens, %zu checkpoints)\n",
                st.disk_id, (s_tgt.bytes_written + s_dft.bytes_written) / (1024.0 * 1024.0),
                st.disk_bytes / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0,
                (int) st.prompt.tokens.size(), st.prompt.checkpoints.size());
    }
}

// caller holds the cache lock: the finished spills rejoin the cache, oldest first, the same as the entries they were
void server_prompt_cache::commit_spills() {
    std::deque<std::unique_ptr<spill_job>> done;
    {
        std::lock_guard<std::mutex> lk(spill_mu);
        done.swap(spill_finished);
    }

    // done is in the order the spills were queued, oldest first; pushing each to the front in reverse keeps that order
    // shortcut: a spill lands at the front, ahead of older disk-only entries; keeping its old place needs its neighbour
    // kept, upgrade if the disk cap ends up removing freshly spilled folders before stale ones
    for (auto rit = done.rbegin(); rit != done.rend(); ++rit) {
        spill_job & job = **rit;
        server_prompt_cache_state & st = job.st;
        if (!job.ok) {
            SRV_WRN(" - spilling e%" PRIu64 " to disk failed, dropping the entry\n", st.disk_id);
            continue;
        }
        // the same rule as before the spills were async
        if (over_disk_limit(st)) {
            std::error_code ec;
            std::filesystem::remove_all(st.disk_dir, ec);
            continue;
        }
        states.push_front(std::move(st));
        enforce_disk_limit(&states.front());
    }
}

// caller holds the cache lock: wait for every queued spill to be written (the worker never takes the cache lock), then commit
void server_prompt_cache::drain_spills() {
    {
        std::unique_lock<std::mutex> lk(spill_mu);
        spill_done_cv.wait(lk, [this] { return spill_pending == 0; });
    }
    commit_spills();
}

server_prompt_cache_state * server_prompt_cache::keep_ram(const server_disk_ref & ref, const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt.size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    if (limit_size > 0) {
        // an entry that cannot fit on its own is not taken into RAM: evicting others for it would not make it fit
        if (state_size_new > limit_size) {
            SRV_WRN(" - no room in the RAM cache for disk entry e%" PRIu64 " (%.1f MiB): larger than --cache-ram budget (%.1f MiB)\n",
                    ref.id, state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
            return nullptr;
        }

        // make room before the state is taken, as alloc() does; this entry holds no RAM of its own yet, so the
        // loop can only free RAM held by other entries
        while (size() + state_size_new > limit_size && has_ram_entry()) {
            evict_oldest();
        }
    }

    // eviction may have erased entries, so the entry is looked up again
    auto it = std::find_if(states.begin(), states.end(), [&](const server_prompt_cache_state & st) {
        return st.on_disk() && st.disk_id == ref.id && st.disk_gen == ref.gen;
    });
    if (it == states.end()) {
        return nullptr;
    }

    try {
        it->data.main.resize(state_size_tgt);
        it->data.drft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_WRN(" - no room in RAM for disk entry e%" PRIu64 ": %s\n", it->disk_id, e.what());
        std::vector<uint8_t>().swap(it->data.main);
        std::vector<uint8_t>().swap(it->data.drft);
        return nullptr;
    }

    // the checkpoints' data is kept too, so a RAM load needs nothing from the folder
    it->prompt.checkpoints = prompt.checkpoints;

    SRV_INF(" - disk entry e%" PRIu64 " also kept in RAM (%.3f MiB)\n", it->disk_id, it->size() / (1024.0 * 1024.0));

    return &*it;
}

bool server_prompt_cache::load_disk(server_prompt_cache_state & st, server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    const int64_t t_start = ggml_time_us();

    // the load owns the volume while it runs: the spill worker waits between its writes for the last load to
    // finish. held for the whole body, every path out of load_disk releases it
    struct load_guard {
        server_prompt_cache * pc;
        load_guard(server_prompt_cache * p) : pc(p) {
            const std::lock_guard<std::mutex> lk(pc->load_mtx);
            pc->load_busy++;
        }
        ~load_guard() {
            {
                const std::lock_guard<std::mutex> lk(pc->load_mtx);
                pc->load_busy--;
            }
            pc->load_cv.notify_all();
        }
    } guard(this);

    // checkpoints first: nothing in the context is touched if one is missing
    std::list<common_prompt_checkpoint> ckpts;
    {
        size_t i = 0;
        for (const auto & m : st.prompt.checkpoints) {
            common_prompt_checkpoint c;
            c.n_tokens = m.n_tokens;
            c.id_task  = m.id_task;
            c.pos_min  = m.pos_min;
            c.pos_max  = m.pos_max;
            const auto & sz = st.disk_ckpt_sizes.at(i++);
            if (!read_bin(ckpt_path(st.disk_dir, c, "tgt"),  sz[0], c.data_tgt) ||
                !read_bin(ckpt_path(st.disk_dir, c, "dft"),  sz[1], c.data_dft) ||
                !read_bin(ckpt_path(st.disk_dir, c, "spec"), sz[2], c.data_spec)) {
                SRV_WRN("disk state load: e%" PRIu64 " checkpoint at pos %d unreadable, entry dropped\n", st.disk_id, (int) c.pos_max);
                return false;
            }
            ckpts.push_back(std::move(c));
        }
    }

    const size_t n_tgt = llama_state_seq_load_dir(ctx_tgt, id_slot, (st.disk_dir + "/tgt").c_str(), LLAMA_STATE_SEQ_FLAGS_NONE);
    if (n_tgt == 0) {
        SRV_WRN("disk state load: e%" PRIu64 " failed (target state), entry dropped, prompt is processed again\n", st.disk_id);
        return false;
    }

    size_t n_dft = 0;
    if (ctx_dft) {
        if (!st.disk_dft) {
            SRV_WRN("disk state load: e%" PRIu64 " has no draft state, entry dropped\n", st.disk_id);
            return false;
        }
        n_dft = llama_state_seq_load_dir(ctx_dft, id_slot, (st.disk_dir + "/dft").c_str(), LLAMA_STATE_SEQ_FLAGS_NONE);
        if (n_dft == 0) {
            SRV_WRN("disk state load: e%" PRIu64 " failed (draft state), entry dropped, prompt is processed again\n", st.disk_id);
            return false;
        }
    }

    prompt.tokens      = st.prompt.tokens.clone();
    prompt.checkpoints = std::move(ckpts);

    SRV_WRN("disk state load: e%" PRIu64 " %.1f MiB, %.0f ms (%d tokens, %zu checkpoints)\n", st.disk_id,
            (n_tgt + n_dft) / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0, prompt.n_tokens(), prompt.checkpoints.size());

    return true;
}

// side-car metadata of a folder (--cache-disk-persist): the fingerprint, the tokens and the checkpoint table
// the format of meta.json; adoption refuses anything else, so a folder written by another version is never read
// with the wrong assumptions (the folder format inside is versioned and checked by the library itself)
static constexpr int disk_meta_version = 1;

void server_prompt_cache::write_disk_meta(const server_prompt_cache_state & st, const llama_tokens & tokens) const {
    json ckpts = json::array();
    size_t i = 0;
    for (const auto & c : st.prompt.checkpoints) {
        const auto & sz = st.disk_ckpt_sizes[i++];
        ckpts.push_back({
            {"n_tokens", c.n_tokens},
            {"id_task",  c.id_task},
            {"pos_min",  c.pos_min},
            {"pos_max",  c.pos_max},
            {"sizes",    std::vector<size_t>(sz.begin(), sz.end())},
        });
    }

    const json meta = {
        {"v",           disk_meta_version},
        {"fingerprint", disk_fingerprint},
        {"gen",         st.disk_gen},
        {"dft",         st.disk_dft},
        {"tokens",      tokens},
        {"checkpoints", ckpts},
    };

    const std::string path = st.disk_dir + "/meta.json";
    std::ofstream out(path + ".tmp", std::ios::binary);
    out << meta.dump();
    out.close();

    std::error_code ec;
    if (!out) {
        SRV_WRN("disk state save: cannot write %s, the folder will not be adopted after a restart\n", path.c_str());
        std::filesystem::remove(path + ".tmp", ec);
        return;
    }
    // meta.json is the folder's claim that everything in it is complete, so it has to be the last thing that
    // reaches the disk: the state and the checkpoints are written by write_bin, which fsyncs them here
#ifdef _WIN32
    {
        int fd = _open((path + ".tmp").c_str(), _O_WRONLY | _O_BINARY);
        if (fd >= 0) {
            _commit(fd);
            _close(fd);
        }
    }
#else
    {
        int fd = ::open((path + ".tmp").c_str(), O_WRONLY);
        if (fd >= 0) {
            fsync(fd);
            ::close(fd);
        }
    }
#endif
    std::filesystem::rename(path + ".tmp", path, ec);
    // the rename itself has to survive too, as in write_manifest
    fsync_dir(st.disk_dir);
}

// --cache-disk-persist: a folder is adopted only if its metadata matches the fingerprint, its checkpoint files have the
// recorded sizes and its target state is there; anything else is deleted when the folder is ours and left alone
// otherwise. Nothing is added before every check passed.
bool server_prompt_cache::adopt_one(const std::string & dir, const json & fingerprint, bool has_mtmd) {
    // A meta.json is not proof that this code made the folder, and --cache-disk-dir may point at a directory that
    // holds other things. Only the marker says the folder is ours, so only then may it be deleted; anything else
    // that fails a check is left alone, as in the no-metadata path of adopt_disk().
    std::error_code ec_ours;
    const bool ours = std::filesystem::exists(dir + "/" + disk_marker, ec_ours);

    auto discard = [&](const std::string & why) {
        if (!ours) {
            SRV_WRN("prompt cache disk: %s not adopted (%s), left alone\n", dir.c_str(), why.c_str());
            return false;
        }
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        if (ec) {
            // saying "deleted" when the folder is still there would send the operator looking in the wrong place
            SRV_WRN("prompt cache disk: %s not adopted (%s), could not delete: %s\n", dir.c_str(), why.c_str(), ec.message().c_str());
        } else {
            SRV_WRN("prompt cache disk: %s not adopted (%s), deleted\n", dir.c_str(), why.c_str());
        }
        return false;
    };

    try {
        // read and closed at once: Windows does not delete a folder that holds an open file (discard below)
        const json meta = [&] {
            std::ifstream in(dir + "/meta.json", std::ios::binary);
            return json::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
        }();

        const int v = meta.contains("v") ? meta.at("v").get<int>() : 0;
        if (v != disk_meta_version) {
            return discard("meta version " + std::to_string(v));
        }

        const json & fp = meta.at("fingerprint");
        if (fp != fingerprint) {
            std::string keys;
            for (const auto & item : fingerprint.items()) {
                if (!fp.contains(item.key()) || fp[item.key()] != item.value()) {
                    keys += (keys.empty() ? "" : ", ") + item.key();
                }
            }
            return discard("settings differ: " + keys);
        }

        const std::string name = std::filesystem::path(dir).filename().string();
        const uint64_t id  = std::strtoull(name.c_str() + 1, nullptr, 10);
        const uint64_t gen = meta.at("gen").get<uint64_t>();
        const bool     dft = meta.at("dft").get<bool>();
        const llama_tokens tokens = meta.at("tokens").get<llama_tokens>();

        std::error_code ec;
        if (id == 0 || tokens.empty()) {
            return discard("no tokens");
        }
        if (!std::filesystem::exists(dir + "/tgt/manifest", ec)) {
            return discard("no target state");
        }
        if (dft && !std::filesystem::exists(dir + "/dft/manifest", ec)) {
            return discard("no draft state");
        }

        server_prompt_cache_state st;
        st.prompt.tokens = server_tokens::deserialize(tokens, has_mtmd);

        const char * parts[3] = { "tgt", "dft", "spec" };
        for (const auto & m : meta.at("checkpoints")) {
            common_prompt_checkpoint c;
            c.n_tokens = m.at("n_tokens").get<int64_t>();
            c.id_task  = m.at("id_task").get<int>();
            c.pos_min  = m.at("pos_min").get<llama_pos>();
            c.pos_max  = m.at("pos_max").get<llama_pos>();
            const auto sz = m.at("sizes").get<std::vector<size_t>>();
            if (sz.size() != 3) {
                return discard("bad checkpoint table");
            }
            for (int k = 0; k < 3; ++k) {
                const auto n = std::filesystem::file_size(ckpt_path(dir, c, parts[k]), ec);
                if (ec || n != sz[k]) {
                    return discard("checkpoint file missing or short");
                }
            }
            st.prompt.checkpoints.push_back(std::move(c));
            st.disk_ckpt_sizes.push_back({ sz[0], sz[1], sz[2] });
        }

        st.disk_dir   = dir;
        st.disk_id    = id;
        st.disk_gen   = gen;
        st.disk_dft   = dft;
        st.disk_bytes = dir_disk_usage(dir);

        SRV_INF("prompt cache disk: adopted e%" PRIu64 " (%d tokens, %zu checkpoints, %.1f MiB)\n", id,
                (int) tokens.size(), st.prompt.checkpoints.size(), st.disk_bytes / (1024.0 * 1024.0));
        states.push_back(std::move(st));
        return true;
    } catch (const std::exception & e) {
        return discard(e.what());
    }
}

// --cache-disk-persist: adopt the folders of an earlier run, oldest first so the list keeps the age order
void server_prompt_cache::adopt_disk(const json & fingerprint, bool has_mtmd) {
    if (disk_dir.empty()) {
        return;
    }

    disk_fingerprint = fingerprint;

    std::vector<std::pair<std::filesystem::file_time_type, std::string>> found;
    std::error_code ec;
    for (const auto & f : std::filesystem::directory_iterator(disk_dir, ec)) {
        const std::string name = f.path().filename().string();
        uint64_t id = 0;
        if (!f.is_directory(ec) || !parse_e_id(name, id)) {
            continue;
        }
        // no disk_seq bump here: set_disk counted every name in this directory when it ran

        std::error_code ec_time;
        const auto t = std::filesystem::last_write_time(f.path() / "meta.json", ec_time);
        if (ec_time) {
            // a save that did not finish has no side-car, and goes; the marker says the folder is ours even when the
            // save died before it wrote any state, so such a folder is reclaimed rather than leaked for ever
            std::error_code ec_marker;
            if (std::filesystem::exists(f.path() / disk_marker, ec_marker)) {
                std::filesystem::remove_all(f.path(), ec_time);
                if (ec_time) {
                    SRV_WRN("prompt cache disk: %s has no metadata, could not delete: %s\n", f.path().string().c_str(), ec_time.message().c_str());
                } else {
                    SRV_WRN("prompt cache disk: %s has no metadata, deleted\n", f.path().string().c_str());
                }
            } else {
                SRV_WRN("prompt cache disk: %s is not a prompt cache folder, left alone\n", f.path().string().c_str());
            }
            continue;
        }
        found.push_back({ t, f.path().string() });
    }

    std::sort(found.begin(), found.end());
    for (const auto & d : found) {
        adopt_one(d.second, fingerprint, has_mtmd);
    }

    enforce_disk_limit(nullptr);
}

void server_prompt_cache::update() {
    commit_spills();

    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_TRC("%s", " - cache size limit reached\n");

            evict_oldest();
        }
    }

    // An entry that holds no RAM keeps its tokens but costs nothing here, and --cache-disk-max-mib is what bounds
    // those. Counting them would make the RAM token limit evict the disk tier, one entry at a time. "Holds RAM"
    // is the test has_ram_entry() uses: a write-through folder that holds no state in RAM holds neither.
    const auto holds_ram = [](const server_prompt_cache_state & st) {
        return st.size() > 0;
    };

    // average size per token, over the entries that hold RAM. Dividing by n_tokens() would count the tokens of
    // entries that live on disk and hold no bytes, which makes the average small and the limit below it too loose
    size_t n_ram_tok = 0;
    size_t n_ram_bytes = 0;
    for (const auto & st : states) {
        if (holds_ram(st)) {
            n_ram_tok   += st.prompt.n_tokens();
            n_ram_bytes += st.size();
        }
    }

    const float size_per_token = std::max<float>(1.0f, float(n_ram_bytes) / std::max<size_t>(1, n_ram_tok));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (true) {
            // recount every step: a spill's enforce_disk_limit can drop folder entries that still
            // hold RAM, so a count taken before the loop can already be wrong after the first step
            size_t n_ram_tokens = 0;
            for (const auto & st : states) {
                if (holds_ram(st)) {
                    n_ram_tokens += st.prompt.n_tokens();
                }
            }
            if (n_ram_tokens <= limit_tokens_cur) {
                break;
            }

            auto it = std::find_if(states.begin(), states.end(), holds_ram);
            if (it == states.end()) {
                break;
            }

            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, it->size() / (1024.0 * 1024.0));

            // write it to disk if there is a disk folder; dropping an entry that could have gone there
            // throws the conversation away. it is used only when nothing was freed, which leaves it valid
            if (!free_ram_one()) {
                drop(it);
            }
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}
