// fixture regression tests for qwen4exp on the sliced model: runs the real graph builder,
// allocator and scheduler end to end. skipped unless AVALON_FIXTURE_MODEL points at a slice
// made by scripts/slice-qwen4exp.py. each case runs in a child process so an abort is reported
// as a failure instead of killing the suite.
//
// what this catches: load-path bugs (this caught the CPU mmap load of packed expert layers
// aborting when CPU_REPACK split the mapping range), the packed-requires-mmap contract (NONE and
// DIRECT_IO must be rejected), hparams/tensor-table mismatches, and decode-shape regressions
// (host embeddings, big ubatches, quantized KV). xfail cases double as issue tripwires: #58
// (quantized KV dup on CPU; the q8_0 cell was fixed by b48f0d84f and promoted, case 12)
// and #79 (check_tensors on packed views, as its own unreported bug).
//
// case 5 is the #89 #87 gate and needs a device boundary: a host-embedding batch over 256
// tokens with every layer on the device must not abort in ggml_backend_sched_split_graph.
// before the split-dependency fix (4bc34577f, PR #90) it aborted at the ggml.c view size
// assert, #89's stack; verified passing on gfx1030 before and after the merge.

#include "llama.h"
#include "download.h"

#include <chrono>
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

// per-case cap: a slow runner stays under this, a hung case dies alone at its cap and gets
// named in the output, instead of one child burning the whole ctest budget
static const unsigned CASE_ALARM_S = 240;

// collect tensor names from the loader's per-tensor rejections:
//   load_all_data: tensor 'NAME' has invalid data
static std::vector<std::string> invalid_data_names(const std::string & path) {
    std::vector<std::string> names;
    FILE * fp = fopen(path.c_str(), "rb");
    if (!fp) {
        return names;
    }
    char line[512];
    while (fgets(line, sizeof(line), fp)) {
        const char * t = strstr(line, "tensor '");
        const char * e = t ? strstr(t + 8, "' has invalid data") : nullptr;
        if (t && e) {
            names.push_back(std::string(t + 8, e));
        }
    }
    fclose(fp);
    return names;
}

static int run_case(const char * model_path, int case_no, const char * out_path) {
    // cases 1-4 and 6-15 pin every tensor to the CPU and only mean something in a CPU build: with a
    // device present the scheduler still ping-pongs nodes across devices at -ngl 0 (observed: 130
    // splits, the hc_init view crosses one, aborting before PR #90 landed). case 5 is the device-boundary
    // case (#89's shape) and needs the GPU. exit 3 = skip for the wrong device setup, never a
    // false pass
    bool gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
    if (case_no == 5 ? !gpu : gpu) {
        return 3;
    }
#ifndef _WIN32
    alarm(CASE_ALARM_S);
#endif

    llama_model_params mparams = llama_model_default_params();
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.n_gpu_layers = (case_no == 5) ? 99 : 0;
    switch (case_no) {
        case 6:  mparams.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;  break;
        case 7:  mparams.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK; break;
        case 8:  mparams.load_mode = LLAMA_LOAD_MODE_NONE;       break;
        case 9:  mparams.check_tensors   = true;                 break;
        case 10: mparams.use_extra_bufts = false;                break;
        default: break;
    }
    // packed expert layers must be memory mapped: the loader rejects the non-mmap modes
    // (DIRECT_IO and NONE) with "packed expert layers need the model to be memory mapped"
    bool negative_load = case_no == 6 || case_no == 8;
    // case 9: capture the loader's stderr to assert the failure signature. while #79's
    // packed-view bug lives the rejection list must be exactly the *_exps views: an
    // xfail for some other reason (crash, truncated file, a new unrelated abort) must
    // not hide behind "xfail as expected". the corruption-rejection half of
    // check_tensors cannot live here: every data region in this fixture is a
    // size-only-validated type (f32/f16/q8_0/q5_1/bf16, and the packed parents are raw
    // i8), so on promotion re-verify rejection of corrupt data some other way (the
    // #79 pattern: quantize rows, then ggml_validate_row_data)
    int stderr_fd = -1;
    std::string err_path;
#ifndef _WIN32
    if (case_no == 9) {
        err_path = (std::filesystem::temp_directory_path() / "avalon-fixture-c9-err.log").string();
        fflush(stderr);
        stderr_fd = dup(2);
        if (stderr_fd >= 0) {
            freopen(err_path.c_str(), "wb", stderr);
        }
    }
#endif
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (case_no == 9) {
#ifndef _WIN32
        if (stderr_fd >= 0) {
            fflush(stderr);
            dup2(stderr_fd, 2);
            close(stderr_fd);
            if (!model) {
                auto names = invalid_data_names(err_path);
                std::error_code ec;
                std::filesystem::remove(err_path, ec);
                bool sig = !names.empty();
                for (const auto & n : names) {
                    if (n.size() < 12 || n.compare(n.size() - 12, 12, "_exps.weight") != 0) {
                        sig = false;
                    }
                }
                if (sig) {
                    return 42;  // expected-failure signature confirmed
                }
                printf("case 9: load failed but not with the expected packed-view rejection (invalid-data rejections: %zu)\n", names.size());
                return 43;
            }
        }
#endif
    }
    if (!model) {
        if (negative_load) {
            return 0;
        }
        fprintf(stderr, "fixture: failed to load %s\n", model_path);
        return 1;
    }
    if (negative_load) {
        fprintf(stderr, "fixture: %s load of a packed-expert model should have been rejected\n",
                case_no == 6 ? "DIRECT_IO" : "NONE");
        llama_model_free(model);
        return 2;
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
    } else if (case_no == 11) {
        cparams.type_k = GGML_TYPE_Q4_0;   // #58 matrix: q4_0 was reported fine
        cparams.type_v = GGML_TYPE_Q4_0;
    } else if (case_no == 12) {
        cparams.type_k = GGML_TYPE_Q8_0;   // #58 matrix: q8_0
        cparams.type_v = GGML_TYPE_Q8_0;
    } else if (case_no == 13) {
        cparams.n_threads = 4;             // determinism: identical thread count in both children
    } else if (case_no == 14) {
        cparams.type_k = GGML_TYPE_Q5_1;   // #58 matrix: the title names q5_1 too
        cparams.type_v = GGML_TYPE_Q5_1;
    } else if (case_no == 15) {
        cparams.n_ubatch = 4096;           // one ubatch at the cap: the #70 shape
        cparams.n_ctx    = 8192;           // room for the continuation decode afterwards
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
        host_embd = true;              // #89 with the split boundary: the pre-4bc34577f abort shape
    } else if (case_no == 11 || case_no == 12 || case_no == 14) {
        n_tokens = 2100;               // same prompt length as case 3: the KV dup path runs at >2k
    } else if (case_no == 15) {
        n_tokens = 4096;               // one ubatch, exactly at the cap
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

    if (case_no == 13) {
        // determinism producer: dump the final-position logits; the parent compares two children
        // byte for byte. the logits row is the deepest output the pipeline produces: a split
        // placement change, a repack difference or a batch-slot bug all perturb it
        const float * logits = llama_get_logits(ctx);
        FILE * fp = out_path ? fopen(out_path, "wb") : nullptr;
        if (!logits || !fp) {
            rc = 2;
        } else {
            size_t n = (size_t) llama_vocab_n_tokens(llama_model_get_vocab(model)) * sizeof(float);
            if (fwrite(logits, 1, n, fp) != n) {
                rc = 2;
            }
            fclose(fp);
        }
        llama_free(ctx);
        llama_model_free(model);
        return rc == 0 ? 0 : 2;
    }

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
        case 5: return "host-embd >256 tokens, all layers on device (the #89 #87 gate, fixed by 4bc34577f)";
        case 6: return "DIRECT_IO load of packed experts is rejected (negative)";
        case 7: return "mmap+mlock load, decode survives";
        case 8: return "NONE load of packed experts is rejected (negative)";
        case 9: return "load with check_tensors (validates packed row data, #79 path)";
        case 10: return "load without extra buft types (CPU_REPACK off, mapping stays whole)";
        case 11: return "q4_0 KV with a 2100-token prompt (#58 matrix)";
        case 12: return "q8_0 KV with a 2100-token prompt (fixed by b48f0d84f: sparse attention reads a q8_0 V directly, no F16 dup)";
        case 13: return "greedy logits identical across two processes (determinism)";
        case 14: return "q5_1 KV with a 2100-token prompt (#58 matrix, completes the title)";
        case 15: return "4096 tokens in a single ubatch at the n_ubatch cap (#70 shape)";
    }
    return "?";
}

// expected-failures: open bugs modeled as cases so a fix is noticed (the suite fails when the
// case starts passing, prompting a promotion to a regular case).
static const char * xfail_reason(int c) {
    switch (c) {
        case 3: return "#58 open (Q5_0 -> F16 dup unsupported in ggml-cpu)";
        case 9: return "separate unreported bug, not the fixed #79: packed views (iq2_s over an i8 parent) fail the size check, --check-tensors unusable on packed models";
        case 11: return "#58 is broader than reported: q4_0 KV aborts at the same ggml-cpu/ops.cpp:571 on CPU";
        case 14: return "#58 as titled: q5_1 KV aborts at the same ggml-cpu/ops.cpp:571 on CPU";
    }
    return nullptr;
}

static bool files_identical(const std::string & a, const std::string & b) {
    FILE * fa = fopen(a.c_str(), "rb");
    FILE * fb = fopen(b.c_str(), "rb");
    if (!fa || !fb) {
        if (fa) fclose(fa);
        if (fb) fclose(fb);
        return false;
    }
    fseek(fa, 0, SEEK_END); fseek(fb, 0, SEEK_END);
    long sa = ftell(fa), sb = ftell(fb);
    rewind(fa); rewind(fb);
    bool same = sa == sb && sa > 0;
    std::vector<char> ba(1 << 16), bb(1 << 16);
    while (same) {
        size_t ra = fread(ba.data(), 1, ba.size(), fa);
        size_t rb = fread(bb.data(), 1, bb.size(), fb);
        if (ra != rb || memcmp(ba.data(), bb.data(), ra) != 0) {
            same = false;
            break;
        }
        if (ra == 0) {
            break;
        }
    }
    fclose(fa);
    fclose(fb);
    return same;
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
#ifndef _WIN32
    // several cases end in GGML_ABORT on purpose; ggml_print_backtrace() then forks a gdb to
    // attach to the aborting process and blocks on it. on a runner where ptrace works that
    // attach can hang (seen on the nightly: the frozen child held the inherited stdout open,
    // so ctest reported Timeout even though the suite's own ledger had finished). the stacks
    // add nothing here: the ledger records the aborts by case name and exit status
    setenv("GGML_NO_BACKTRACE", "1", 1);
#endif
    if (argc > 1 && !strcmp(argv[1], "--case")) {
        fflush(nullptr);
        return run_case(model_path.c_str(), atoi(argv[2]), argc > 3 ? argv[3] : nullptr);
    }
    int failures = 0;
#ifdef _WIN32
    for (int c = 1; c <= 15; c++) {
        printf("case %d: %s ... (no fork on windows, run --case %d separately)\n", c, case_name(c), c);
    }
    return 0;
#else
    // children run one at a time (the parent must not touch GPU APIs between forks: probing a
    // device would initialize HIP in the parent and break the next child's context), so results
    // print as each one lands: on a ctest timeout the captured log is then a per-case time
    // ledger, and the case with no line is the one that was running
    const auto t_start = std::chrono::steady_clock::now();
    for (int c = 1; c <= 15; c++) {
        if (c == 13) {
            continue;  // two children, compared by the parent below
        }
        fflush(nullptr);
        const auto t0 = std::chrono::steady_clock::now();
        pid_t pid = fork();
        if (pid == 0) {
            return run_case(model_path.c_str(), c, nullptr);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM) {
            printf("case %d: %s ... FAIL (timeout: hit the %d s per-case alarm)\n", c, case_name(c), CASE_ALARM_S);
            failures++;
            continue;
        }
        if (WIFEXITED(status) && WEXITSTATUS(status) == 3) {
            printf("case %d: %s ... skipped (wrong device setup: CPU cases 1-4 6-15, 5 needs a GPU)\n", c, case_name(c));
            continue;
        }
        bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
        const char * xf = xfail_reason(c);
        if (c == 9 && xf && !ok) {
            if (WIFEXITED(status) && WEXITSTATUS(status) == 42) {
                printf("case %d: %s ... xfail as expected (%s) (%.1f s)\n", c, case_name(c), xf, dt);
            } else {
                printf("case %d: %s ... FAIL (unexpected failure mode, not the packed-view signature) (%.1f s)\n", c, case_name(c), dt);
                failures++;
            }
            continue;
        }
        if (xf) {
            if (ok) {
                printf("case %d: %s ... now PASSES: promote it out of xfail (%s is fixed) (%.1f s)\n", c, case_name(c), xf, dt);
                failures++;
            } else {
                printf("case %d: %s ... xfail as expected (%s) (%.1f s)\n", c, case_name(c), xf, dt);
            }
        } else {
            printf("case %d: %s ... %s (%.1f s)\n", c, case_name(c), ok ? "ok" : "FAIL", dt);
            if (!ok) {
                failures++;
            }
        }
    }
    // case 13: two children must produce identical logits; compare their output files
    {
        auto tmp = std::filesystem::temp_directory_path();
        std::string fa = (tmp / "avalon-fixture-det-a.bin").string();
        std::string fb = (tmp / "avalon-fixture-det-b.bin").string();
        bool det_ok = false;
        bool skipped = false;
        int s1 = 0, s2 = 0;
        const auto t13 = std::chrono::steady_clock::now();
        fflush(nullptr);
        pid_t p1 = fork();
        if (p1 == 0) {
            return run_case(model_path.c_str(), 13, fa.c_str());
        }
        waitpid(p1, &s1, 0);
        if (WIFEXITED(s1) && WEXITSTATUS(s1) == 3) {
            skipped = true;
        } else if (WIFEXITED(s1) && WEXITSTATUS(s1) == 0) {
            fflush(nullptr);
            pid_t p2 = fork();
            if (p2 == 0) {
                return run_case(model_path.c_str(), 13, fb.c_str());
            }
            waitpid(p2, &s2, 0);
            det_ok = WIFEXITED(s2) && WEXITSTATUS(s2) == 0 && files_identical(fa, fb);
        }
        std::error_code ec;
        std::filesystem::remove(fa, ec);
        std::filesystem::remove(fb, ec);
        double dt13 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t13).count();
        if (skipped) {
            printf("case 13: %s ... skipped (wrong device setup: CPU cases 1-4 6-15, 5 needs a GPU)\n", case_name(13));
        } else {
            bool t13 = (WIFSIGNALED(s1) && WTERMSIG(s1) == SIGALRM) || (WIFSIGNALED(s2) && WTERMSIG(s2) == SIGALRM);
            printf("case 13: %s ... %s (%.1f s)\n", case_name(13), t13 ? "FAIL (a child hit the per-case alarm)" : (det_ok ? "ok" : "FAIL"), dt13);
            if (!det_ok) {
                failures++;
            }
        }
    }
    double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (failures) {
        printf("%d fixture case(s) failed (%.1f s total)\n", failures, total);
        return 1;
    }
    printf("all fixture cases ok (%.1f s total)\n", total);
    return 0;
#endif
}
