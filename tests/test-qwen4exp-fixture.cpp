// fixture regression tests for qwen4exp on the sliced model: runs the real graph builder,
// allocator and scheduler end to end. skipped unless AVALON_FIXTURE_MODEL points at a slice
// made by scripts/slice-qwen4exp.py. each case runs in a child process so an abort is reported
// as a failure instead of killing the suite.
//
// what this catches: load-path bugs (this caught the CPU mmap load of packed expert layers
// aborting when CPU_REPACK split the mapping range), hparams/tensor-table mismatches, and
// decode-shape regressions (host embeddings, big ubatches, q5_0 KV).
//
// case 5 is the #89 gate and needs a device boundary: a host-embedding batch over 256 tokens
// with every layer on the device must not abort in ggml_backend_sched_split_graph. on main
// before PR #88 the child aborts at the ggml.c view size assert, #89's stack (verified on
// gfx1030); with the copies gate PR #88 (alealexpro100) adds, it decodes.

#include "llama.h"
#include "download.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifndef _WIN32
#  include <sys/wait.h>
#  include <unistd.h>
#endif

static int run_case(const char * model_path, int case_no) {
    // cases 1-4 pin every tensor to the CPU and only mean something in a CPU build: with a device
    // present the scheduler still ping-pongs nodes across devices at -ngl 0 (observed: 130 splits,
    // the hc_init view crosses one, aborting without PR #88). case 5 is the device-boundary case
    // (#89's shape) and needs the GPU. exit 3 = skip for the wrong device setup, never a false pass
    bool gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
    if (case_no == 5 ? !gpu : gpu) {
        return 3;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.n_gpu_layers = (case_no == 5) ? 99 : 0;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "fixture: failed to load %s\n", model_path);
        return 1;
    }

    const int64_t n_embd = llama_model_n_embd(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 4096;
    cparams.n_seq_max = 1;
    cparams.n_batch   = 4096;
    cparams.n_ubatch  = 512;
    if (case_no == 3) {
        cparams.type_k = GGML_TYPE_Q5_0;   // #58: q5_0 KV with a > 2k-token prompt
        cparams.type_v = GGML_TYPE_Q5_0;
    }
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "fixture: context init failed\n");
        llama_model_free(model);
        return 1;
    }

    int n_tokens = 300;
    bool host_embd = false;
    if (case_no == 1) {
        host_embd = true;              // #89: the image-chunk entry point
    } else if (case_no == 2) {
        host_embd = false;             // text only: the hc_init view path must stay alive
    } else if (case_no == 3) {
        n_tokens = 2100;               // #58: past the ~2k abort
    } else if (case_no == 4) {
        n_tokens = 1200;               // #85 shape: several ubatches of text
    } else if (case_no == 5) {
        host_embd = true;              // #89 with the split boundary: the true before/after for PR #88
    }

    llama_batch batch = llama_batch_init(n_tokens, host_embd ? (int) n_embd : 0, 1);
    std::vector<float> embd;
    if (host_embd) {
        embd.resize((size_t) n_embd * n_tokens);
        for (size_t i = 0; i < embd.size(); i++) {
            embd[i] = (float) ((i % 97) - 48) * 0.01f;
        }
        memcpy(batch.embd, embd.data(), embd.size() * sizeof(float));
    }
    for (int i = 0; i < n_tokens; i++) {
        if (!host_embd) {
            batch.token[i] = 100 + (i % 200);
        }
        batch.pos[i]     = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]  = (i == n_tokens - 1);
    }
    batch.n_tokens = n_tokens;

    int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);

    // a second small decode proves the context survived (the #85 warmup class wedges the ctx)
    if (rc == 0) {
        llama_batch b2 = llama_batch_init(8, 0, 1);
        for (int i = 0; i < 8; i++) {
            b2.token[i] = 100 + i;
            b2.pos[i]   = n_tokens + i;
            b2.n_seq_id[i] = 1;
            b2.seq_id[i][0] = 0;
            b2.logits[i] = (i == 7);
        }
        b2.n_tokens = 8;
        rc = llama_decode(ctx, b2);
        llama_batch_free(b2);
    }

    llama_free(ctx);
    llama_model_free(model);
    return rc == 0 ? 0 : 2;
}

static const char * case_name(int c) {
    switch (c) {
        case 1: return "host-embd batch >256 tokens (image-chunk shape)";
        case 2: return "text-only batch >256 tokens (hc_init view path)";
        case 3: return "q5_0 KV with a 2100-token prompt (#58 shape)";
        case 4: return "text-only 1200 tokens across ubatches (#85 shape)";
        case 5: return "host-embd >256 tokens, all layers on device (the #89 gate, fixed by PR #88)";
    }
    return "?";
}

// expected-failures: open bugs modeled as cases so a fix is noticed (the suite fails when the
// case starts passing, prompting a promotion to a regular case).
static const char * xfail_reason(int c) {
    switch (c) {
        case 3: return "#58 open (Q5_0 -> F16 dup unsupported in ggml-cpu)";
        case 5: return "#89 #87 open, fix pending in PR #88 (alealexpro100)";
    }
    return nullptr;
}

// AVALON_FIXTURE_MODEL: a local path, or an https URL (fetched with the same downloader as -hf:
// etag-cached across runs, lock-protected); AVALON_FIXTURE_DIR picks the cache dir
static std::string resolve_model_path(const char * spec) {
    std::string s(spec);
    if (s.rfind("http://", 0) != 0 && s.rfind("https://", 0) != 0) {
        return s;
    }
    std::string name = s.substr(s.find_last_of('/') + 1);
    auto q = name.find_first_of("?#");
    if (q != std::string::npos) {
        name = name.substr(0, q);
    }
    const char * dir_env = getenv("AVALON_FIXTURE_DIR");
    std::filesystem::path dir = dir_env ? dir_env : std::filesystem::current_path() / "models";
    std::filesystem::create_directories(dir);
    std::string path = (dir / name).string();
    int status = common_download_file_single(s, path);
    if (status != 200 && status != 206 && status != 304) {
        fprintf(stderr, "test-qwen4exp-fixture: failed to fetch %s (http %d)\n", s.c_str(), status);
        return "";
    }
    return path;
}

int main(int argc, char ** argv) {
    const char * model_spec = getenv("AVALON_FIXTURE_MODEL");
    if (!model_spec) {
        printf("test-qwen4exp-fixture: skipped (set AVALON_FIXTURE_MODEL to a scripts/slice-qwen4exp.py output or an https GGUF URL)\n");
        return 0;
    }
    std::string model_path = resolve_model_path(model_spec);
    if (model_path.empty()) {
        return 1;
    }
    if (argc > 1 && !strcmp(argv[1], "--case")) {
        fflush(nullptr);
        return run_case(model_path.c_str(), atoi(argv[2]));   // child mode, may abort on unfixed code
    }
    int failures = 0;
#ifdef _WIN32
    for (int c = 1; c <= 5; c++) {
        printf("case %d: %s ... (no fork on windows, run --case %d separately)\n", c, case_name(c), c);
    }
    return 0;
#else
    // run all children first, evaluate after: probing for a GPU device (in xfail_reason) would
    // initialize HIP in the parent, and a later fork() would hand the child that state and break
    // its GPU context
    int statuses[6] = {0};
    for (int c = 1; c <= 5; c++) {
        fflush(nullptr);
        pid_t pid = fork();
        if (pid == 0) {
            return run_case(model_path.c_str(), c);
        }
        waitpid(pid, &statuses[c], 0);
    }
    for (int c = 1; c <= 5; c++) {
        int status = statuses[c];
        if (WIFEXITED(status) && WEXITSTATUS(status) == 3) {
            printf("case %d: %s ... skipped (wrong device setup: 1-4 CPU builds, 5 needs a GPU)\n", c, case_name(c));
            continue;
        }
        bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
        const char * xf = xfail_reason(c);
        if (xf) {
            if (ok) {
                printf("case %d: %s ... now PASSES: promote it out of xfail (%s is fixed)\n", c, case_name(c), xf);
                failures++;
            } else {
                printf("case %d: %s ... xfail as expected (%s)\n", c, case_name(c), xf);
            }
        } else {
            printf("case %d: %s ... %s\n", c, case_name(c), ok ? "ok" : "FAIL");
            if (!ok) {
                failures++;
            }
        }
    }
    if (failures) {
        printf("%d fixture case(s) failed\n", failures);
        return 1;
    }
    printf("all fixture cases ok\n");
    return 0;
#endif
}
