// test-q4g-repack <model.gguf> [...]: for every Q4_K tensor of the files, whether the load-time repack to Q4_G
// (LLAMA_Q4K_AS_Q4G, src/llama-q4g-repack.h) applies, and whether ggml's CPU dequantization of the Q4_G blocks
// (dequantize_row_q4_g) gives bit for bit the floats of the Q4_K blocks (dequantize_row_q4_K). CPU only.

#include "ggml.h"
#include "gguf.h"
#include "../src/llama-q4g-repack.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#    define q4g_fseek _fseeki64
#else
#    define q4g_fseek fseeko
#endif

static int check_file(const char * path, int64_t & n_tensors, int64_t & n_blocks) {
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(path, params);
    if (!ctx) {
        fprintf(stderr, "%s: cannot read\n", path);
        return 1;
    }
    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "%s: cannot open\n", path);
        gguf_free(ctx);
        return 1;
    }

    const auto * tr_k = ggml_get_type_traits(GGML_TYPE_Q4_K);
    const auto * tr_g = ggml_get_type_traits(GGML_TYPE_Q4_G);
    if (tr_g->type_size != sizeof(llama_q4g::block_q4_g_raw) || tr_k->type_size != sizeof(llama_q4g::block_q4_K_raw)) {
        fprintf(stderr, "block sizes differ from ggml's\n");
        return 1;
    }

    const size_t  data_offs = gguf_get_data_offset(ctx);
    const int64_t n = gguf_get_n_tensors(ctx);
    int errors = 0, n_q4k = 0, n_other = 0;

    constexpr int64_t chunk = 16384;   // blocks a read: 2.4 MB of q4_K
    std::vector<uint8_t> raw(chunk * sizeof(llama_q4g::block_q4_K_raw));
    std::vector<uint8_t> packed(chunk * sizeof(llama_q4g::block_q4_g_raw));
    std::vector<float>   yk(chunk * llama_q4g::QK), yg(chunk * llama_q4g::QK);

    for (int64_t t = 0; t < n; ++t) {
        if (gguf_get_tensor_type(ctx, t) != GGML_TYPE_Q4_K) {
            n_other++;
            continue;
        }
        n_q4k++;
        const char * name = gguf_get_tensor_name(ctx, t);
        const size_t nbytes = gguf_get_tensor_size(ctx, t);
        const int64_t nb = nbytes / sizeof(llama_q4g::block_q4_K_raw);
        const size_t offs = data_offs + gguf_get_tensor_offset(ctx, t);

        bool repackable = true, same = true;
        int64_t first_bad = -1;
        for (int64_t b0 = 0; b0 < nb; b0 += chunk) {
            const int64_t m = std::min(chunk, nb - b0);
            if (q4g_fseek(f, (offs + b0 * sizeof(llama_q4g::block_q4_K_raw)), SEEK_SET) != 0 ||
                    fread(raw.data(), sizeof(llama_q4g::block_q4_K_raw), m, f) != (size_t) m) {
                fprintf(stderr, "%s: read error\n", name);
                return 1;
            }
            if (!llama_q4g::repackable(raw.data(), m)) {
                repackable = false;
                break;
            }
            llama_q4g::repack(raw.data(), packed.data(), m);
            tr_k->to_float(raw.data(),    yk.data(), m * llama_q4g::QK);
            tr_g->to_float(packed.data(), yg.data(), m * llama_q4g::QK);
            if (memcmp(yk.data(), yg.data(), m * llama_q4g::QK * sizeof(float)) != 0) {
                for (int64_t i = 0; i < m * llama_q4g::QK; ++i) {
                    uint32_t a, b;
                    memcpy(&a, &yk[i], 4);
                    memcpy(&b, &yg[i], 4);
                    if (a != b) {
                        first_bad = b0 * llama_q4g::QK + i;
                        break;
                    }
                }
                same = false;
                break;
            }
        }
        if (!repackable || !same) {
            errors++;
            fprintf(stderr, "%-40s %s (value %lld)\n", name, !repackable ? "NOT REPACKABLE" : "VALUES DIFFER", (long long) first_bad);
        } else {
            n_blocks += nb;
        }
    }
    n_tensors += n_q4k - errors;
    printf("%s: %d Q4_K tensors, %d bit-identical after the repack, %d failed; %d tensors of other types\n",
        path, n_q4k, n_q4k - errors, errors, n_other);
    fclose(f);
    gguf_free(ctx);
    return errors != 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [...]\n", argv[0]);
        return 2;
    }
    int rc = 0;
    int64_t n_tensors = 0, n_blocks = 0;
    for (int i = 1; i < argc; ++i) {
        rc |= check_file(argv[i], n_tensors, n_blocks);
    }
    printf("%s: %lld tensors, %lld blocks (%lld values) bit-identical\n", rc ? "FAIL" : "OK",
        (long long) n_tensors, (long long) n_blocks, (long long) n_blocks * llama_q4g::QK);
    return rc;
}
