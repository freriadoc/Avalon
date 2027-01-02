#include <algorithm>
#include "mk.cuh"
#include "ggml-backend-impl.h"
#include "grid-barrier.cuh"

// the multi-task kernel: a block finds its task, then runs the original kernel's body for its virtual block
__launch_bounds__(GGML_CUDA_MK_THREADS, 1)
static __global__ void k_mk(const ggml_cuda_mk_tasks T) {
    int i = 0;
    while (i + 1 < T.n && (int) blockIdx.x >= T.t[i + 1].first_block) {
        i++;
    }
    const ggml_cuda_mk_task & t = T.t[i];
    const int vb = blockIdx.x - t.first_block;
    switch (t.kind) {
        case GGML_CUDA_MK_ROPE:
        case GGML_CUDA_MK_ROPE_FF: {
            const rms_norm_mul_rope_args & a = t.p.rope;
            const int row     = vb % a.n_rows;
            const int channel = (vb / a.n_rows) % a.n_channels;
            const int sample  = vb / (a.n_rows * a.n_channels);
            if (t.kind == GGML_CUDA_MK_ROPE) {
                rms_norm_mul_rope_f32_body<GGML_CUDA_MK_THREADS, false, float>(a, row, channel, sample);
            } else {
                rms_norm_mul_rope_f32_body<GGML_CUDA_MK_THREADS, true, float>(a, row, channel, sample);
            }
        } break;
        case GGML_CUDA_MK_FWHT_SR: {
            const fwht_set_rows_args & a = t.p.fwht;
            const int64_t r = (int64_t) vb * (GGML_CUDA_MK_THREADS / WARP_SIZE) + threadIdx.x / WARP_SIZE;
            if (a.q4_0) {
                fwht_set_rows_body<64, block_q4_0>(a, r, threadIdx.x % WARP_SIZE);
            } else {
                fwht_set_rows_body<64, block_q8_0>(a, r, threadIdx.x % WARP_SIZE);
            }
        } break;
        case GGML_CUDA_MK_QSA_SEL: {
            const qsa_select_args & a = t.p.sel;
            const int bx = (int) ((a.n_sel + GGML_CUDA_MK_THREADS - 1) / GGML_CUDA_MK_THREADS);
            const int64_t j = (int64_t) (vb % bx) * GGML_CUDA_MK_THREADS + threadIdx.x;
            const int64_t q = vb / bx;
#define MK_SEL(M) (a.by_pos ? k_qsa_select_body<M, true>(a, j, q) : k_qsa_select_body<M, false>(a, j, q))
            switch (a.mode) {
                case GGML_QSA_SELECT_ROWS: MK_SEL(GGML_QSA_SELECT_ROWS); break;
                case GGML_QSA_SELECT_MASK: MK_SEL(GGML_QSA_SELECT_MASK); break;
                default:                   MK_SEL(GGML_QSA_SELECT_CAUSAL); break;
            }
#undef MK_SEL
        } break;
        case GGML_CUDA_MK_SSM_CONV: {
            // blocks of 128 threads: the other half of the block leaves (the original kernel's threads past the
            // channels leave before its barriers too)
            if (threadIdx.x >= 128) {
                return;
            }
            const ssm_conv_cached_args & a = t.p.conv;
            const int bx = (int) ((a.n_ch + 127) / 128);
            ssm_conv_cached_body<4, GGML_CUDA_SSM_CONV_CACHED_MAX_T>(a, vb % bx, vb / bx, threadIdx.x);
        } break;
        case GGML_CUDA_MK_GDN_GATES:
            gdn_gates_body(t.p.gates, (int64_t) vb * GGML_CUDA_MK_THREADS + threadIdx.x);
            break;
        case GGML_CUDA_MK_GATHER:
            get_rows_q_body(t.p.gather, vb, threadIdx.x);
            break;
        case GGML_CUDA_MK_FILL: {
            const int64_t j = (int64_t) vb * GGML_CUDA_MK_THREADS + threadIdx.x;
            if (j < t.p.fill.n) {
                t.p.fill.dst[j] = t.p.fill.value;
            }
        } break;
        case GGML_CUDA_MK_SR_Q8:
            set_rows_q8_body(t.p.sr_q8, (int64_t) vb * GGML_CUDA_MK_THREADS + threadIdx.x);
            break;
        case GGML_CUDA_MK_GR_MEAN:
            get_rows_mean_body(t.p.gr_mean, (int64_t) vb * GGML_CUDA_MK_THREADS + threadIdx.x);
            break;
    }
}

// task classes: the generic kernel's blocks of 256 threads (A), the chain kernel's of 128 (B), either (C)
static bool mk_class_a(int k) {
    return k == GGML_CUDA_MK_ROPE || k == GGML_CUDA_MK_ROPE_FF || k == GGML_CUDA_MK_FWHT_SR || k == GGML_CUDA_MK_QSA_SEL ||
           k == GGML_CUDA_MK_GATHER || k == GGML_CUDA_MK_FILL || k == GGML_CUDA_MK_SR_Q8 || k == GGML_CUDA_MK_GR_MEAN ||
           k == GGML_CUDA_MK_ROPE_H || k == GGML_CUDA_MK_SR_F16;
}
// the kinds k_mk_qkv alone runs: they join, and are joined by, the tasks it takes only
static bool mk_class_qkv(int k) {
    return k == GGML_CUDA_MK_ROPE_H || k == GGML_CUDA_MK_SR_F16;
}
static bool mk_qkv_takes(const ggml_cuda_mk_task & t);
static bool mk_class_b(int k) {
    return k == GGML_CUDA_MK_GDN || k == GGML_CUDA_MK_NORM_GATE;
}

// the virtual blocks of 128 threads of a task in the chain kernel
static int mk_vblocks128(const ggml_cuda_mk_task & t) {
    switch (t.kind) {
        case GGML_CUDA_MK_SSM_CONV:  return (int) ((t.p.conv.n_ch + 127) / 128) * t.p.conv.n_s;
        case GGML_CUDA_MK_GDN_GATES: return (int) ((t.p.gates.n + 127) / 128);
        case GGML_CUDA_MK_GDN:       return (int) (t.p.gdn.H * t.p.gdn.n_seqs) * t.p.gdn.gz;
        case GGML_CUDA_MK_NORM_GATE: return t.p.norm_gate.nrows * t.p.norm_gate.nchannels * t.p.norm_gate.nsamples;
        default:                     return 0;
    }
}

// the chain kernel's grid barrier (one chain kernel at a time on the device: the evaluation's stream)
static __device__ unsigned g_mk_bar_count = 0;
static __device__ unsigned g_mk_bar_gen   = 0;

// stages of tasks of class B or C, blocks of 128 threads looping over each task's virtual blocks, a grid barrier
// between two stages (tasks sorted by stage)
__launch_bounds__(128, 1)
static __global__ void k_mk_chain128(const ggml_cuda_mk_tasks T, const int n_stages) {
    unsigned gen = ggml_cuda_grid_barrier_start(&g_mk_bar_gen);
    const int tid = threadIdx.x;
    int i = 0;
    for (int stage = 0; stage < n_stages; stage++) {
        for (; i < T.n && T.t[i].stage == stage; i++) {
            const ggml_cuda_mk_task & t = T.t[i];
            switch (t.kind) {
                case GGML_CUDA_MK_SSM_CONV: {
                    const ssm_conv_cached_args & a = t.p.conv;
                    const int bx = (int) ((a.n_ch + 127) / 128);
                    for (int vb = blockIdx.x; vb < bx * a.n_s; vb += gridDim.x) {
                        ssm_conv_cached_body<4, GGML_CUDA_SSM_CONV_CACHED_MAX_T>(a, vb % bx, vb / bx, tid);
                    }
                } break;
                case GGML_CUDA_MK_GDN_GATES: {
                    const gdn_gates_args & a = t.p.gates;
                    for (int vb = blockIdx.x; (int64_t) vb * 128 < a.n; vb += gridDim.x) {
                        gdn_gates_body(a, (int64_t) vb * 128 + tid);
                    }
                } break;
                case GGML_CUDA_MK_GDN: {
                    const gated_delta_net_args & a = t.p.gdn;
                    const int nb = (int) (a.H * a.n_seqs) * a.gz;
                    for (int vb = blockIdx.x; vb < nb; vb += gridDim.x) {
                        const int h = vb % a.H, rest = vb / a.H;
                        gated_delta_net_body<128, false, false, gdn_cols_per_warp, false>(a, h, rest % a.n_seqs, rest / a.n_seqs,
                                                                                         tid / WARP_SIZE, 4, tid % WARP_SIZE);
                    }
                } break;
                case GGML_CUDA_MK_NORM_GATE: {
                    const rms_norm_gate_args & a = t.p.norm_gate;
                    const int nb = a.nrows * a.nchannels * a.nsamples;
                    for (int vb = blockIdx.x; vb < nb; vb += gridDim.x) {
                        rms_norm_mul_sigmoid_gate_body<128>(a, vb % a.nrows, (vb / a.nrows) % a.nchannels,
                                                            vb / (a.nrows * a.nchannels), tid);
                    }
                } break;
            }
        }
        if (stage + 1 < n_stages) {
            ggml_cuda_grid_barrier(&g_mk_bar_count, &g_mk_bar_gen, gen);
        }
    }
}

static void mk_launch_chain128(const ggml_cuda_mk_tasks & T, int n_stages, cudaStream_t stream) {
    static int cap = 0;
    if (cap == 0) {
        int per_cu = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, k_mk_chain128, 128, 32 * sizeof(float)));
        const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        // every block resident at once (else the barrier waits for ever): at most what the device holds, and under
        // the waves it dispatches whatever other queues hold (grid-barrier.cuh)
        cap = std::max(1, std::min(std::min(per_cu, 4) * nsm, ggml_cuda_grid_barrier_max_blocks(128)));
    }
    int need = 1;
    for (int i = 0; i < T.n; i++) {
        need = std::max(need, mk_vblocks128(T.t[i]));
    }
    k_mk_chain128<<<std::min(need, cap), 128, 32 * sizeof(float), stream>>>(T, n_stages);
    CUDA_CHECK(cudaGetLastError());
}

// the chain kernel of blocks of 256 threads: stages of the indexer key's tasks (mk_class_chain256), each looping over
// its virtual blocks, a grid barrier between two stages (its own pair: it never runs at the same time as k_mk_chain128)
static __device__ __align__(256) unsigned g_mk_bar256[128];   // count [0], generation [64]

// the chain kernel's grid (at most: a few blocks, all resident at once whatever runs on other queues, grid-barrier.cuh;
// at the full occupancy, 7 x 42 blocks, it waited for ever in a prefill), and the largest task it takes (a few loops
// of its blocks)
#define GGML_CUDA_MK_CHAIN256_GRID       64
#define GGML_CUDA_MK_CHAIN256_MAX_BLOCKS 256

__launch_bounds__(GGML_CUDA_MK_THREADS, 1)
static __global__ void k_mk_chain256(const ggml_cuda_mk_tasks T, const int n_stages) {
    unsigned gen = ggml_cuda_grid_barrier_start(&g_mk_bar256[64]);
    const int tid = threadIdx.x;
    int i = 0;
    for (int stage = 0; stage < n_stages; stage++) {
        for (; i < T.n && T.t[i].stage == stage; i++) {
            const ggml_cuda_mk_task & t = T.t[i];
            for (int vb = blockIdx.x; vb < t.n_blocks; vb += gridDim.x) {
                switch (t.kind) {
                    case GGML_CUDA_MK_SR_Q8:
                        set_rows_q8_body(t.p.sr_q8, (int64_t) vb * GGML_CUDA_MK_THREADS + tid);
                        break;
                    case GGML_CUDA_MK_GR_MEAN:
                        get_rows_mean_body(t.p.gr_mean, (int64_t) vb * GGML_CUDA_MK_THREADS + tid);
                        break;
                    case GGML_CUDA_MK_FILL: {
                        const int64_t j = (int64_t) vb * GGML_CUDA_MK_THREADS + tid;
                        if (j < t.p.fill.n) {
                            t.p.fill.dst[j] = t.p.fill.value;
                        }
                    } break;
                    case GGML_CUDA_MK_QSA_SEL: {
                        const qsa_select_args & a = t.p.sel;
                        const int bx = (int) ((a.n_sel + GGML_CUDA_MK_THREADS - 1) / GGML_CUDA_MK_THREADS);
                        const int64_t j = (int64_t) (vb % bx) * GGML_CUDA_MK_THREADS + tid;
                        const int64_t q = vb / bx;
#define MK_SEL(M) (a.by_pos ? k_qsa_select_body<M, true>(a, j, q) : k_qsa_select_body<M, false>(a, j, q))
                        switch (a.mode) {
                            case GGML_QSA_SELECT_ROWS: MK_SEL(GGML_QSA_SELECT_ROWS); break;
                            case GGML_QSA_SELECT_MASK: MK_SEL(GGML_QSA_SELECT_MASK); break;
                            default:                   MK_SEL(GGML_QSA_SELECT_CAUSAL); break;
                        }
#undef MK_SEL
                    } break;
                    case GGML_CUDA_MK_ROPE: {
                        const rms_norm_mul_rope_args & a = t.p.rope;
                        rms_norm_mul_rope_f32_body<GGML_CUDA_MK_THREADS, false, float>(a, vb % a.n_rows,
                            (vb / a.n_rows) % a.n_channels, vb / (a.n_rows * a.n_channels));
                        __syncthreads();   // its shared memory, before the next virtual block's
                    } break;
                }
            }
        }
        if (stage + 1 < n_stages) {
            ggml_cuda_grid_barrier(&g_mk_bar256[0], &g_mk_bar256[64], gen);
        }
    }
}

// the indexer key's chain of a few tokens (a verification) in one compact kernel: store of the raw keys (Q8_0, the
// pooled half zero), mean of each completed pool's 4 members, its norm, weight, rotation (NeoX, interleaved M-RoPE, no
// YaRN) and Q8_0 store; a wave a token, then a wave a pool, the reads that do not wait for the store issued first. The
// same arithmetic as the chain's kinds with the wave rope (rope.cu). The chain kernel took 16.9 us on 2 blocks, ~3/4 of
// it the fetch of its cold code (24 KiB; its second pass in the same launch: 3.9 us); this one 8.0 us (3.7 launched again
// right after: its code warm). Qwen4 width 5 under HRX: -90 us a verification. GGML_CUDA_IDX_POOL=0: the chain
struct idx_pool_args {
    const float * k_raw; int n_tok; int k_raw_stride;                       // the raw keys, floats between tokens
    const int64_t * k_idx; block_q8_0 * cache; int row_blocks;               // their cache rows (raw | pooled blocks)
    const int32_t * ids; int n_new; const char * members; int member_stride; // the pools' member rows (bytes)
    float * pooled; float scale, bias;                                       // the means (the gather's output)
    const float * norm; float eps;
    const int32_t * pos; uint64_t ksel; float theta_scale;                   // position section of each pair (2 bits)
    const int64_t * row_idx; block_q8_0 * dst_q8; int dst_stride;            // the pooled keys' cache rows (blocks)
};

static __device__ __forceinline__ void idx_pool_body(const idx_pool_args & a) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int w    = threadIdx.x / WARP_SIZE;
    float   raw[4];
    int64_t dst_row = 0;
    if (w < a.n_tok) {
        dst_row = a.k_idx[w];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            raw[j] = a.k_raw[w*a.k_raw_stride + j*WARP_SIZE + lane];
        }
    }
    int     mem[4];
    float   nw[4];
    int     ppos = 0;
    int64_t prow = 0;
    if (w < a.n_new) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mem[k] = a.ids[w*4 + k];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            nw[j] = a.norm[j*WARP_SIZE + lane];
        }
        ppos = a.pos[w + a.n_new*(int) ((a.ksel >> (2*lane)) & 3)];
        prow = a.row_idx[w];
    }
    if (w < a.n_tok) {
        block_q8_0 * y = a.cache + dst_row*a.row_blocks;
        quantize_warp_q8_0_n<4>(raw, y, lane, 4);
#pragma unroll
        for (int b = 4; b < 8; ++b) {
            y[b].qs[lane] = 0;
            if (lane == 0) {
                y[b].d = 0.0f;
            }
        }
    }
    __syncthreads();   // the stored rows seen by the block's other waves (workgroup-scope fences)
    if (w >= a.n_new) {
        return;
    }
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const block_q8_0 * r = (const block_q8_0 *) (a.members + (int64_t) mem[k]*a.member_stride) + j;
            const float x = r->qs[lane]*__half2float(r->d);
            sum = k == 0 ? x : sum + x;
        }
        v[j] = sum*a.scale + a.bias;
        a.pooled[w*4*WARP_SIZE + j*WARP_SIZE + lane] = v[j];
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ss += v[j]*v[j];
    }
    ss = warp_reduce_sum(ss);
    const float sc = rsqrtf(ss/(4*WARP_SIZE) + a.eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = sc*v[j]*nw[j];
    }
    float s;
    float c;
    sincosf(ppos*powf(a.theta_scale, (2*lane)/2.0f), &s, &c);
    const float x0 = v[0];
    const float x1 = v[1];
    v[0] = x0*c - x1*s;
    v[1] = x0*s + x1*c;
    quantize_warp_q8_0_n<4>(v, a.dst_q8 + prow*a.dst_stride, lane, 4);
}

static __global__ void __launch_bounds__(256, 1) k_idx_pool(const idx_pool_args a) {
    idx_pool_body(a);
}

// the chain of tasks k_idx_pool computes, read into its arguments, or false
static bool mk_idx_pool_args(const ggml_cuda_mk_tasks & T, idx_pool_args & p) {
    static const bool on = !getenv("GGML_CUDA_IDX_POOL") || atoi(getenv("GGML_CUDA_IDX_POOL")) != 0;
    if (!on || T.n != 3 || T.t[0].kind != GGML_CUDA_MK_SR_Q8 || T.t[1].kind != GGML_CUDA_MK_GR_MEAN ||
            T.t[2].kind != GGML_CUDA_MK_ROPE || T.t[0].stage != 0 || T.t[1].stage != 1 || T.t[2].stage != 2) {
        return false;
    }
    const set_rows_q8_args       & s = T.t[0].p.sr_q8;
    const get_rows_mean_args     & g = T.t[1].p.gr_mean;
    const rms_norm_mul_rope_args & r = T.t[2].p.rope;
    const int n_tok = (int) s.ne01.z;
    if (s.ne00.z != 8*QK8_0 || s.ne_valid != 4*QK8_0 || s.ne02.z != 1 || s.ne_total != 8*(int64_t) n_tok || n_tok > 8 ||
            s.s01 != 4*QK8_0 || s.s10 != 1 || !s.idx64 || s.s1 != 8*(int64_t) sizeof(block_q8_0)) {
        return false;
    }
    const int n_new = (int) g.n_out;
    if (g.type != GGML_TYPE_Q8_0 || g.ne00 != 4*QK8_0 || g.n_group != 4 || n_new < 1 || n_new > 8 || g.nb01 > INT_MAX) {
        return false;
    }
    if (r.x != g.dst || r.ncols != 4*WARP_SIZE || r.n_rows != 1 || r.n_samples != 1 || r.n_channels != n_new ||
            r.s02 != 4*WARP_SIZE || r.mul_ncols_packed.z != 4*WARP_SIZE || r.mul_nrows_packed.z != 1 ||
            r.mul_nchannels_packed.z != 1 || r.mul_nsamples_packed.z != 1 || r.n_dims != 2*WARP_SIZE || !r.is_neox ||
            r.ext_factor != 0.0f || r.freq_scale != 1.0f || r.attn_factor != 1.0f || r.freq_factors != nullptr ||
            r.fwht_scale != 0.0f || r.dst_q8 == nullptr || r.row_indices == nullptr || (r.mrope != 0 && r.mrope != 2)) {
        return false;
    }
    uint64_t ksel = 0;
    if (r.mrope == 2) {
        const int sect_dims = r.sections.v[0] + r.sections.v[1] + r.sections.v[2] + r.sections.v[3];
        for (int pr = 0; pr < WARP_SIZE; ++pr) {
            const int sector = pr % sect_dims;
            const int k = sector % 3 == 1 && sector < 3*r.sections.v[1] ? 1 :
                          sector % 3 == 2 && sector < 3*r.sections.v[2] ? 2 :
                          sector % 3 == 0 && sector < 3*r.sections.v[0] ? 0 : 3;
            ksel |= (uint64_t) k << (2*pr);
        }
    }
    p = { s.src0, n_tok, (int) s.s01, (const int64_t *) s.idx, s.dst, 8,
          g.ids, n_new, (const char *) g.src0, (int) g.nb01, g.dst, g.scale, g.bias,
          r.mul, r.eps, r.pos, ksel, r.theta_scale, r.row_indices, r.dst_q8, r.set_rows_stride };
    return true;
}

static void mk_launch_chain256(const ggml_cuda_mk_tasks & T, int n_stages, cudaStream_t stream) {
    idx_pool_args ip;
    if (mk_idx_pool_args(T, ip)) {
        k_idx_pool<<<1, 256, 0, stream>>>(ip);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const size_t smem = (32 + 256) * sizeof(float);
    static int cap = 0;
    if (cap == 0) {
        int per_cu = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, k_mk_chain256, GGML_CUDA_MK_THREADS, smem));
        cap = std::max(1, per_cu * ggml_cuda_info().devices[ggml_cuda_get_device()].nsm);
    }
    int need = 1;
    for (int i = 0; i < T.n; i++) {
        need = std::max(need, T.t[i].n_blocks);
    }
    k_mk_chain256<<<std::min(std::min(need, cap), std::min(GGML_CUDA_MK_CHAIN256_GRID, ggml_cuda_grid_barrier_max_blocks(GGML_CUDA_MK_THREADS))),
        GGML_CUDA_MK_THREADS, smem, stream>>>(T, n_stages);
    CUDA_CHECK(cudaGetLastError());
}

static bool mk_class_chain256(int k);

// Q, K and V of an attention of heads of 128 whose rope pairs neighbours: rows of 128 values, a wave each, normed and rotated (Q in F32, K into its F16
// cache) or only copied (V into its own). Lane l holds the values 4l to 4l + 3. Muse Glimmer on a 7900 XT: three launches of 13 us and two waits, one here
#define GGML_CUDA_MK_QKV_TASKS 4
struct mk_qkv_task {
    const float * x; const float * mul; const int32_t * pos; const int64_t * idx; void * dst;
    int64_t s_tok, s_row;     // of x
    int64_t d_tok, d_row;     // of dst; with idx, d_tok a row of the cache
    float eps, theta_scale, freq_scale, attn_factor;
    int n_rows, n_tok, end;   // end: its last row + 1 in the launch
};
struct mk_qkv_args {
    int n;
    mk_qkv_task t[GGML_CUDA_MK_QKV_TASKS];
};

static __global__ void __launch_bounds__(GGML_CUDA_MK_THREADS) k_mk_qkv(const mk_qkv_args A) {
    const int lane = threadIdx.x % WARP_SIZE;
    int r = blockIdx.x*(GGML_CUDA_MK_THREADS/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    int i = 0;
    while (i < A.n && r >= A.t[i].end) {
        i++;
    }
    if (i == A.n) {
        return;
    }
    const mk_qkv_task & t = A.t[i];
    r -= i == 0 ? 0 : A.t[i - 1].end;
    const int tok = r / t.n_rows, row = r % t.n_rows;
    float4 v = *(const float4 *) (t.x + tok*t.s_tok + row*t.s_row + 4*lane);
    if (t.pos) {
        const float scale = rsqrtf(warp_reduce_sum(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w)/128 + t.eps);
        const float4 m = *(const float4 *) (t.mul + 4*lane);
        v = make_float4(scale*v.x*m.x, scale*v.y*m.y, scale*v.z*m.z, scale*v.w*m.w);
        const float p = t.pos[tok];
        const float a0 = t.freq_scale*(p*powf(t.theta_scale, 2*lane)), a1 = t.freq_scale*(p*powf(t.theta_scale, 2*lane + 1));
        const float c0 = cosf(a0)*t.attn_factor, s0 = sinf(a0)*t.attn_factor, c1 = cosf(a1)*t.attn_factor, s1 = sinf(a1)*t.attn_factor;
        v = make_float4(v.x*c0 - v.y*s0, v.x*s0 + v.y*c0, v.z*c1 - v.w*s1, v.z*s1 + v.w*c1);
    }
    const int64_t d = (t.idx ? t.idx[tok] : tok)*t.d_tok + row*t.d_row + 4*lane;
    if (t.idx) {
        half * o = (half *) t.dst + d;
        o[0] = __float2half(v.x); o[1] = __float2half(v.y); o[2] = __float2half(v.z); o[3] = __float2half(v.w);
    } else {
        *(float4 *) ((float *) t.dst + d) = v;
    }
}

static bool mk_qkv_on() {
#if defined(GGML_USE_HIP)
    static const bool on = (!getenv("GGML_CUDA_MK_QKV") || atoi(getenv("GGML_CUDA_MK_QKV")) != 0) &&
        GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
    return on;
#else
    return false;
#endif
}

static bool mk_qkv_takes(const ggml_cuda_mk_task & t) {
    const auto al = [](const void * p) { return (uintptr_t) p % 16 == 0; };
    if (t.kind == GGML_CUDA_MK_SR_F16) {
        return true;   // checked before it is recorded
    }
    if (t.kind != GGML_CUDA_MK_ROPE && t.kind != GGML_CUDA_MK_ROPE_H) {
        return false;
    }
    const rms_norm_mul_rope_args & a = t.p.rope;
    return a.ncols == 128 && a.n_dims == 128 && !a.is_neox && a.mrope == 0 && a.ext_factor == 0.0f && a.freq_factors == nullptr && a.fwht_scale == 0.0f &&
        a.dst_q8 == nullptr && a.n_samples == 1 && a.mul_rows == 1 && al(a.x) && al(a.mul) && a.s01 % 4 == 0 && a.s02 % 4 == 0 && a.s1 % 4 == 0 && a.s2 % 4 == 0 &&
        (t.kind == GGML_CUDA_MK_ROPE_H ? a.set_rows_stride != 0 : a.set_rows_stride == 0 && al(a.dst));
}

static void mk_launch_qkv(const ggml_cuda_mk_tasks & T, cudaStream_t stream) {
    mk_qkv_args A = {};
    A.n = T.n;
    int rows = 0;
    for (int i = 0; i < T.n; i++) {
        mk_qkv_task & q = A.t[i];
        if (T.t[i].kind == GGML_CUDA_MK_SR_F16) {
            const set_rows_f16_args & a = T.t[i].p.sr_f16;
            q.x = a.src; q.idx = a.idx; q.dst = a.dst; q.s_tok = a.s_src; q.s_row = 128; q.d_tok = a.s_dst; q.d_row = 128;
            q.n_rows = a.n_rows; q.n_tok = a.n_tok;
        } else {
            const rms_norm_mul_rope_args & a = T.t[i].p.rope;
            q.x = a.x; q.mul = a.mul; q.pos = a.pos; q.dst = a.dst; q.s_tok = a.s02; q.s_row = a.s01; q.d_row = a.s1;
            q.idx = T.t[i].kind == GGML_CUDA_MK_ROPE_H ? a.row_indices : nullptr;
            q.d_tok = q.idx ? a.set_rows_stride : a.s2;
            q.eps = a.eps; q.theta_scale = a.theta_scale; q.freq_scale = a.freq_scale; q.attn_factor = a.attn_factor;
            q.n_rows = a.n_rows; q.n_tok = a.n_channels;
        }
        rows += q.n_rows*q.n_tok;
        q.end = rows;
    }
    const int per = GGML_CUDA_MK_THREADS/WARP_SIZE;
    k_mk_qkv<<<(rows + per - 1)/per, GGML_CUDA_MK_THREADS, 0, stream>>>(A);
    CUDA_CHECK(cudaGetLastError());
}

static bool mk_add(ggml_cuda_mk * mk, int kind, int n_blocks, size_t smem, const ggml_cuda_mk_payload & p) {
    if (mk->tasks.n >= GGML_CUDA_MK_MAX_TASKS || n_blocks <= 0) {
        return false;
    }
    for (int i = 0; i < mk->tasks.n; i++) {   // the classes do not mix (a kernel of 256 or of 128 threads)
        if ((mk_class_a(kind) && mk_class_b(mk->tasks.t[i].kind)) || (mk_class_b(kind) && mk_class_a(mk->tasks.t[i].kind))) {
            return false;
        }
    }
    bool qkv = mk_class_qkv(kind);
    for (int i = 0; i < mk->tasks.n; i++) {
        qkv = qkv || mk_class_qkv(mk->tasks.t[i].kind);
    }
    if (qkv) {
        ggml_cuda_mk_task t;
        t.kind = kind;
        t.p    = p;
        bool ok = mk->n_stages == 1 && mk->tasks.n < GGML_CUDA_MK_QKV_TASKS && mk_qkv_takes(t);
        for (int i = 0; i < mk->tasks.n; i++) {
            ok = ok && mk_qkv_takes(mk->tasks.t[i]);
        }
        if (!ok) {
            return false;
        }
    }
    // stages run in a chain kernel, which has the bodies of its own kinds only (k_mk_chain256 or k_mk_chain128)
    if (mk->n_stages > 1 && mk->tasks.n > 0 &&
            (mk_class_chain256(kind) != mk_class_chain256(mk->tasks.t[0].kind) || (!mk_class_chain256(kind) && mk_class_a(kind)))) {
        return false;
    }
    ggml_cuda_mk_task & t = mk->tasks.t[mk->tasks.n++];
    t.kind        = kind;
    t.stage       = mk->n_stages - 1;
    t.first_block = mk->n_blocks;
    t.n_blocks    = n_blocks;
    t.p           = p;
    mk->n_blocks += n_blocks;
    mk->smem      = std::max(mk->smem, smem);
    return true;
}

bool ggml_cuda_mk_add_rope_h(ggml_cuda_mk * mk, const rms_norm_mul_rope_args & a) {
    if (!mk_qkv_on()) {
        return false;
    }
    ggml_cuda_mk_payload p;
    p.rope = a;
    return mk_add(mk, GGML_CUDA_MK_ROPE_H, a.n_rows * a.n_channels * a.n_samples, 0, p);
}

bool ggml_cuda_mk_takes_set_rows_f16(const ggml_cuda_mk * mk, const ggml_tensor * t) {
    if (!mk_qkv_on() || mk->n_stages != 1 || mk->tasks.n == 0 || mk->tasks.n >= GGML_CUDA_MK_QKV_TASKS) {
        return false;
    }
    bool k = false;   // behind a K of its own kind: another model's rows keep their launch
    for (int i = 0; i < mk->tasks.n; i++) {
        k = k || mk->tasks.t[i].kind == GGML_CUDA_MK_ROPE_H;
        if (!mk_qkv_takes(mk->tasks.t[i])) {
            return false;
        }
    }
    const ggml_tensor * s = t->src[0], * idx = t->src[1];
    return k && t->type == GGML_TYPE_F16 && s->type == GGML_TYPE_F32 && idx->type == GGML_TYPE_I64 && ggml_is_contiguous(idx) && s->ne[0] % 128 == 0 &&
        s->ne[2]*s->ne[3] == 1 && t->ne[2]*t->ne[3] == 1 && idx->ne[1]*idx->ne[2]*idx->ne[3] == 1 && idx->ne[0] == s->ne[1] && s->nb[0] == sizeof(float) &&
        s->nb[1] % 16 == 0 && (uintptr_t) s->data % 16 == 0 && t->nb[0] == sizeof(half) && t->ne[0] == s->ne[0];
}

bool ggml_cuda_mk_add_set_rows_f16(ggml_cuda_mk * mk, const ggml_tensor * t) {
    if (!ggml_cuda_mk_takes_set_rows_f16(mk, t)) {
        return false;
    }
    ggml_cuda_mk_payload p;
    set_rows_f16_args a;
    a.src = (const float *) t->src[0]->data; a.idx = (const int64_t *) t->src[1]->data; a.dst = (half *) t->data;
    a.s_src = t->src[0]->nb[1]/sizeof(float); a.s_dst = t->nb[1]/sizeof(half);
    a.n_rows = (int) (t->src[0]->ne[0]/128); a.n_tok = (int) t->src[0]->ne[1];
    p.sr_f16 = a;
    return mk_add(mk, GGML_CUDA_MK_SR_F16, a.n_rows*a.n_tok, 0, p);
}

bool ggml_cuda_mk_add_rope(ggml_cuda_mk * mk, const rms_norm_mul_rope_args & a, bool has_ff) {
    ggml_cuda_mk_payload p;
    p.rope = a;
    return mk_add(mk, has_ff ? GGML_CUDA_MK_ROPE_FF : GGML_CUDA_MK_ROPE, a.n_rows * a.n_channels * a.n_samples,
                  (32 + 256) * sizeof(float), p);
}

bool ggml_cuda_mk_add_fwht_set_rows(ggml_cuda_mk * mk, const fwht_set_rows_args & a) {
    ggml_cuda_mk_payload p;
    p.fwht = a;
    const int rows_per_block = GGML_CUDA_MK_THREADS / WARP_SIZE;
    return mk_add(mk, GGML_CUDA_MK_FWHT_SR, (int) ((a.n_rows + rows_per_block - 1) / rows_per_block), 0, p);
}

bool ggml_cuda_mk_add_qsa_select(ggml_cuda_mk * mk, const qsa_select_args & a) {
    if (a.mode == GGML_QSA_SELECT_DENSE) {
        return false;
    }
    ggml_cuda_mk_payload p;
    p.sel = a;
    return mk_add(mk, GGML_CUDA_MK_QSA_SEL, (int) ((a.n_sel + GGML_CUDA_MK_THREADS - 1) / GGML_CUDA_MK_THREADS) * a.n_t, 0, p);
}

bool ggml_cuda_mk_add_ssm_conv(ggml_cuda_mk * mk, const ssm_conv_cached_args & a) {
    ggml_cuda_mk_payload p;
    p.conv = a;
    return mk_add(mk, GGML_CUDA_MK_SSM_CONV, (int) ((a.n_ch + 127) / 128) * a.n_s, 0, p);
}

bool ggml_cuda_mk_add_gdn_gates(ggml_cuda_mk * mk, const gdn_gates_args & a) {
    ggml_cuda_mk_payload p;
    p.gates = a;
    return mk_add(mk, GGML_CUDA_MK_GDN_GATES, (int) ((a.n + GGML_CUDA_MK_THREADS - 1) / GGML_CUDA_MK_THREADS), 0, p);
}

bool ggml_cuda_mk_add_gdn(ggml_cuda_mk * mk, const gated_delta_net_args & a) {
    ggml_cuda_mk_payload p;
    p.gdn = a;
    return mk_add(mk, GGML_CUDA_MK_GDN, (int) (a.H * a.n_seqs) * a.gz, 0, p);
}

bool ggml_cuda_mk_add_norm_gate(ggml_cuda_mk * mk, const rms_norm_gate_args & a) {
    ggml_cuda_mk_payload p;
    p.norm_gate = a;
    return mk_add(mk, GGML_CUDA_MK_NORM_GATE, a.nrows * a.nchannels * a.nsamples, 32 * sizeof(float), p);
}

bool ggml_cuda_mk_add_gather(ggml_cuda_mk * mk, const get_rows_q_args & a) {
    if ((a.type != GGML_TYPE_Q8_0 && a.type != GGML_TYPE_Q4_0) || a.ne00 % 32 != 0 || (uintptr_t) a.dst % 16 != 0 ||
            a.s1 % 8 != 0 || a.s2 % 8 != 0 || a.s3 % 8 != 0 || (uintptr_t) a.src0 % 2 != 0 || a.nb01 % 2 != 0 ||
            a.nb02 % 2 != 0 || a.nb03 % 2 != 0) {
        return false;
    }
    ggml_cuda_mk_payload p;
    p.gather = a;
    return mk_add(mk, GGML_CUDA_MK_GATHER, (a.n_rows + GET_ROWS_Q_ROWS_PER_BLOCK - 1) / GET_ROWS_Q_ROWS_PER_BLOCK, 0, p);
}

bool ggml_cuda_mk_add_fill(ggml_cuda_mk * mk, const mk_fill_args & a) {
    ggml_cuda_mk_payload p;
    p.fill = a;
    return mk_add(mk, GGML_CUDA_MK_FILL, (int) ((a.n + GGML_CUDA_MK_THREADS - 1) / GGML_CUDA_MK_THREADS), 0, p);
}

bool ggml_cuda_mk_add_set_rows_q8(ggml_cuda_mk * mk, const set_rows_q8_args & a) {
    ggml_cuda_mk_payload p;
    p.sr_q8 = a;
    return mk_add(mk, GGML_CUDA_MK_SR_Q8, (int) ((a.ne_total + GGML_CUDA_MK_THREADS - 1) / GGML_CUDA_MK_THREADS), 0, p);
}

bool ggml_cuda_mk_add_get_rows_mean(ggml_cuda_mk * mk, const get_rows_mean_args & a) {
    ggml_cuda_mk_payload p;
    p.gr_mean = a;
    const int64_t n = a.n_out * (a.ne00 / 2);
    return mk_add(mk, GGML_CUDA_MK_GR_MEAN, (int) ((n + GGML_CUDA_MK_THREADS - 1) / GGML_CUDA_MK_THREADS), 0, p);
}

// the kinds of k_mk_chain256
static bool mk_class_chain256(int k) {
    return k == GGML_CUDA_MK_SR_Q8 || k == GGML_CUDA_MK_GR_MEAN || k == GGML_CUDA_MK_ROPE || k == GGML_CUDA_MK_FILL ||
           k == GGML_CUDA_MK_QSA_SEL;
}

bool ggml_cuda_mk_chainable256(const ggml_cuda_mk * mk) {
    if (mk->n_stages >= GGML_CUDA_MK_MAX_STAGES || mk->tasks.n == 0 || mk->tasks.n >= GGML_CUDA_MK_MAX_TASKS) {
        return false;
    }
    // small tasks only (the generation's): a few loops of the chain kernel's grid
    for (int i = 0; i < mk->tasks.n; i++) {
        if (!mk_class_chain256(mk->tasks.t[i].kind) || mk->tasks.t[i].n_blocks > GGML_CUDA_MK_CHAIN256_MAX_BLOCKS) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_mk_chainable(const ggml_cuda_mk * mk) {
    if (mk->n_stages >= GGML_CUDA_MK_MAX_STAGES) {
        return false;
    }
    for (int i = 0; i < mk->tasks.n; i++) {
        if (mk_class_a(mk->tasks.t[i].kind)) {
            return false;
        }
        // the convolution's threads past its channels leave before its block barriers: whole blocks only
        if (mk->tasks.t[i].kind == GGML_CUDA_MK_SSM_CONV && mk->tasks.t[i].p.conv.n_ch % 128 != 0) {
            return false;
        }
    }
    return true;
}

static ggml_cuda_mk::range mk_range_of(const ggml_tensor * t) {
    const char * lo = (const char *) t->data;
    return { lo, lo + ggml_nbytes(t) };
}

// a task alone: the original kernel's configuration (block size, registers), not the multi-task kernel's
template <bool has_ff>
static __global__ void k_mk_rope(const rms_norm_mul_rope_args a) {
    rms_norm_mul_rope_f32_body<256, has_ff, float>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

template <typename B>
__launch_bounds__(4*WARP_SIZE, 1)
static __global__ void k_mk_fwht_set_rows(const fwht_set_rows_args a) {
    fwht_set_rows_body<64, B>(a, (int64_t) blockIdx.x * blockDim.y + threadIdx.y, threadIdx.x);
}

template <int mode, bool by_pos>
static __global__ void k_mk_qsa_select(const qsa_select_args a) {
    k_qsa_select_body<mode, by_pos>(a, (int64_t) blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y);
}

static __global__ void k_mk_ssm_conv(const ssm_conv_cached_args a) {
    ssm_conv_cached_body<4, GGML_CUDA_SSM_CONV_CACHED_MAX_T>(a, blockIdx.x, blockIdx.y, threadIdx.x);
}

static __global__ void k_mk_gdn_gates(const gdn_gates_args a) {
    gdn_gates_body(a, (int64_t) blockIdx.x * blockDim.x + threadIdx.x);
}

static __global__ void k_mk_gdn1(const gated_delta_net_args a) {
    gated_delta_net_body<128, false, false, gdn_cols_per_warp, false>(a, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.y,
                                                                     blockDim.y, threadIdx.x);
}

static __global__ void k_mk_sr_q8(const set_rows_q8_args a) {
    set_rows_q8_body(a, (int64_t) blockIdx.x * blockDim.x + threadIdx.x);
}

static __global__ void k_mk_gr_mean(const get_rows_mean_args a) {
    get_rows_mean_body(a, (int64_t) blockIdx.x * blockDim.x + threadIdx.x);
}

static __global__ void k_mk_fill1(const mk_fill_args a) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j < a.n) {
        a.dst[j] = a.value;
    }
}

static __global__ void k_mk_gather1(const get_rows_q_args a) {
    get_rows_q_body(a, blockIdx.x, threadIdx.x);
}

static __global__ void k_mk_norm_gate1(const rms_norm_gate_args a) {
    rms_norm_mul_sigmoid_gate_body<128>(a, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x);
}

static void mk_launch_single(const ggml_cuda_mk_task & t, cudaStream_t stream) {
    switch (t.kind) {
        case GGML_CUDA_MK_GDN: {
            const gated_delta_net_args & a = t.p.gdn;
            k_mk_gdn1<<<dim3(a.H, a.n_seqs, a.gz), dim3(WARP_SIZE, a.nwarps, 1), 0, stream>>>(a);
        } break;
        case GGML_CUDA_MK_NORM_GATE: {
            const rms_norm_gate_args & a = t.p.norm_gate;
            k_mk_norm_gate1<<<dim3(a.nrows, a.nchannels, a.nsamples), 128, 32 * sizeof(float), stream>>>(a);
        } break;
        case GGML_CUDA_MK_ROPE:
        case GGML_CUDA_MK_ROPE_FF: {
            const rms_norm_mul_rope_args & a = t.p.rope;
            const dim3 grid(a.n_rows, a.n_channels, a.n_samples);
            const size_t smem = (32 + 256) * sizeof(float);
            if (t.kind == GGML_CUDA_MK_ROPE) {
                k_mk_rope<false><<<grid, 256, smem, stream>>>(a);
            } else {
                k_mk_rope<true><<<grid, 256, smem, stream>>>(a);
            }
        } break;
        case GGML_CUDA_MK_FWHT_SR: {
            const fwht_set_rows_args & a = t.p.fwht;
            const dim3 grid((a.n_rows + 3) / 4, 1, 1), block(WARP_SIZE, 4, 1);
            if (a.q4_0) {
                k_mk_fwht_set_rows<block_q4_0><<<grid, block, 0, stream>>>(a);
            } else {
                k_mk_fwht_set_rows<block_q8_0><<<grid, block, 0, stream>>>(a);
            }
        } break;
        case GGML_CUDA_MK_QSA_SEL: {
            const qsa_select_args & a = t.p.sel;
            const dim3 grid((a.n_sel + 255) / 256, a.n_t, 1);
#define MK_SEL1(M) (a.by_pos ? k_mk_qsa_select<M, true><<<grid, 256, 0, stream>>>(a) : k_mk_qsa_select<M, false><<<grid, 256, 0, stream>>>(a))
            switch (a.mode) {
                case GGML_QSA_SELECT_ROWS: MK_SEL1(GGML_QSA_SELECT_ROWS); break;
                case GGML_QSA_SELECT_MASK: MK_SEL1(GGML_QSA_SELECT_MASK); break;
                default:                   MK_SEL1(GGML_QSA_SELECT_CAUSAL); break;
            }
#undef MK_SEL1
        } break;
        case GGML_CUDA_MK_SSM_CONV: {
            const ssm_conv_cached_args & a = t.p.conv;
            k_mk_ssm_conv<<<dim3((a.n_ch + 127) / 128, a.n_s, 1), 128, 0, stream>>>(a);
        } break;
        case GGML_CUDA_MK_GDN_GATES: {
            const gdn_gates_args & a = t.p.gates;
            k_mk_gdn_gates<<<(a.n + 255) / 256, 256, 0, stream>>>(a);
        } break;
        case GGML_CUDA_MK_FILL: {
            const mk_fill_args & a = t.p.fill;
            k_mk_fill1<<<(int) ((a.n + 255) / 256), 256, 0, stream>>>(a);
        } break;
        case GGML_CUDA_MK_SR_Q8:
            k_mk_sr_q8<<<t.n_blocks, 256, 0, stream>>>(t.p.sr_q8);
            break;
        case GGML_CUDA_MK_GR_MEAN:
            k_mk_gr_mean<<<t.n_blocks, 256, 0, stream>>>(t.p.gr_mean);
            break;
        case GGML_CUDA_MK_GATHER: {
            const get_rows_q_args & a = t.p.gather;
            k_mk_gather1<<<(a.n_rows + GET_ROWS_Q_ROWS_PER_BLOCK - 1) / GET_ROWS_Q_ROWS_PER_BLOCK, 256, 0, stream>>>(a);
        } break;
    }
    CUDA_CHECK(cudaGetLastError());
}

// the gated delta net's convolution and gates (the two independent kernels of a linear attention layer), specialised:
// blocks of 128 threads, the convolution's (its own size) first, then the gates'
static __global__ void k_mk_conv_gates(const ssm_conv_cached_args c, const gdn_gates_args g, const int conv_bx, const int conv_blocks) {
    const int b = blockIdx.x;
    if (b < conv_blocks) {
        ssm_conv_cached_body<4, GGML_CUDA_SSM_CONV_CACHED_MAX_T>(c, b % conv_bx, b / conv_bx, threadIdx.x);
    } else {
        gdn_gates_body(g, (int64_t) (b - conv_blocks) * 128 + threadIdx.x);
    }
}

// the attention layer's independent kernels before the flash attention (Q and K rope, V rotated into its cache, the
// selection of the attended cells, the indexer's weights), specialised: blocks of 256 threads, at most 4 tasks, the selection's mode fixed
struct ggml_cuda_mk_tasks4 {
    int n;
    ggml_cuda_mk_task t[4];
};

// HELD: the first block runs the indexer's key (k_idx_pool), held for this launch
template <int sel_mode, bool sel_by_pos, bool HELD>
__launch_bounds__(GGML_CUDA_MK_THREADS, 1)
static __global__ void k_mk_qsa(const ggml_cuda_mk_tasks4 T, const idx_pool_args ip) {
    const int bid = (int) blockIdx.x - (HELD ? 1 : 0);
    if constexpr (HELD) {
        if (bid < 0) {
            idx_pool_body(ip);
            return;
        }
    }
    int i = 0;
    while (i + 1 < T.n && bid >= T.t[i + 1].first_block) {
        i++;
    }
    const ggml_cuda_mk_task & t = T.t[i];
    const int vb = bid - t.first_block;
    if (t.kind == GGML_CUDA_MK_ROPE) {
        const rms_norm_mul_rope_args & a = t.p.rope;
        rms_norm_mul_rope_f32_body<GGML_CUDA_MK_THREADS, false, float>(a, vb % a.n_rows, (vb / a.n_rows) % a.n_channels,
                                                                      vb / (a.n_rows * a.n_channels));
    } else if (t.kind == GGML_CUDA_MK_FWHT_SR) {
        const fwht_set_rows_args & a = t.p.fwht;
        const int64_t r = (int64_t) vb * (GGML_CUDA_MK_THREADS / WARP_SIZE) + threadIdx.x / WARP_SIZE;
        if (a.q4_0) {
            fwht_set_rows_body<64, block_q4_0>(a, r, threadIdx.x % WARP_SIZE);
        } else {
            fwht_set_rows_body<64, block_q8_0>(a, r, threadIdx.x % WARP_SIZE);
        }
    } else if (t.kind == GGML_CUDA_MK_FILL) {
        const int64_t j = (int64_t) vb * GGML_CUDA_MK_THREADS + threadIdx.x;
        if (j < t.p.fill.n) {
            t.p.fill.dst[j] = t.p.fill.value;
        }
    } else {
        const qsa_select_args & a = t.p.sel;
        const int bx = (int) ((a.n_sel + GGML_CUDA_MK_THREADS - 1) / GGML_CUDA_MK_THREADS);
        k_qsa_select_body<sel_mode, sel_by_pos>(a, (int64_t) (vb % bx) * GGML_CUDA_MK_THREADS + threadIdx.x, vb / bx);
    }
}

// the attention's gathers of the selected K and V cells and the selection's mask (independent of each other, before the
// flash attention), specialised: blocks of 256 threads, at most 4 tasks, the selection's mode fixed
template <int sel_mode, bool sel_by_pos>
__launch_bounds__(GGML_CUDA_MK_THREADS, 1)
static __global__ void k_mk_gather(const ggml_cuda_mk_tasks4 T) {
    int i = 0;
    while (i + 1 < T.n && (int) blockIdx.x >= T.t[i + 1].first_block) {
        i++;
    }
    const ggml_cuda_mk_task & t = T.t[i];
    const int vb = blockIdx.x - t.first_block;
    if (t.kind == GGML_CUDA_MK_GATHER) {
        get_rows_q_body(t.p.gather, vb, threadIdx.x);
    } else {
        const qsa_select_args & a = t.p.sel;
        const int bx = (int) ((a.n_sel + GGML_CUDA_MK_THREADS - 1) / GGML_CUDA_MK_THREADS);
        k_qsa_select_body<sel_mode, sel_by_pos>(a, (int64_t) (vb % bx) * GGML_CUDA_MK_THREADS + threadIdx.x, vb / bx);
    }
}

// a specialised kernel for the pending tasks, if there is one for them
static bool mk_launch_special(ggml_cuda_mk * mk, const ggml_cuda_mk_tasks & T, int n, cudaStream_t stream) {
    // the attention's gathers and at most one selection (not the causal one)
    if (n <= 4) {
        int n_sel = 0, mode = -1;
        bool by_pos = false, ok = true;
        for (int i = 0; i < n && ok; i++) {
            const int k = T.t[i].kind;
            ok = k == GGML_CUDA_MK_GATHER || k == GGML_CUDA_MK_QSA_SEL;
            if (k == GGML_CUDA_MK_QSA_SEL) {
                n_sel++;
                mode = T.t[i].p.sel.mode;
                by_pos = T.t[i].p.sel.by_pos;
            }
        }
        if (ok && n_sel <= 1 && n_sel < n && (n_sel == 0 || mode == GGML_QSA_SELECT_ROWS || mode == GGML_QSA_SELECT_MASK)) {
            ggml_cuda_mk_tasks4 t4;
            t4.n = n;
            for (int i = 0; i < n; i++) {
                t4.t[i] = T.t[i];
            }
            const int n_blocks = T.t[n - 1].first_block + T.t[n - 1].n_blocks;
#define MK_GATHER(M, B) k_mk_gather<M, B><<<n_blocks, GGML_CUDA_MK_THREADS, 0, stream>>>(t4)
            if (mode == GGML_QSA_SELECT_ROWS) {
                if (by_pos) MK_GATHER(GGML_QSA_SELECT_ROWS, true); else MK_GATHER(GGML_QSA_SELECT_ROWS, false);
            } else {
                if (by_pos) MK_GATHER(GGML_QSA_SELECT_MASK, true); else MK_GATHER(GGML_QSA_SELECT_MASK, false);
            }
#undef MK_GATHER
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }
    // the attention layer's: rope (without frequency factors), rotation into a cache, at most one selection
    if (n <= 4) {
        int n_sel = 0, mode = -1;
        bool by_pos = false, ok = true;
        for (int i = 0; i < n && ok; i++) {
            const int k = T.t[i].kind;
            ok = k == GGML_CUDA_MK_ROPE || k == GGML_CUDA_MK_FWHT_SR || k == GGML_CUDA_MK_QSA_SEL || k == GGML_CUDA_MK_FILL;
            if (k == GGML_CUDA_MK_QSA_SEL) {
                n_sel++;
                mode = T.t[i].p.sel.mode;
                by_pos = T.t[i].p.sel.by_pos;
            }
        }
        if (ok && n_sel <= 1 && (n_sel == 0 || mode == GGML_QSA_SELECT_CAUSAL || mode == GGML_QSA_SELECT_ROWS ||
                                 mode == GGML_QSA_SELECT_MASK)) {
            ggml_cuda_mk_tasks4 t4;
            t4.n = n;
            for (int i = 0; i < n; i++) {
                t4.t[i] = T.t[i];
            }
            const int n_blocks = T.t[n - 1].first_block + T.t[n - 1].n_blocks;
            size_t smem = 0;
            for (int i = 0; i < n; i++) {
                smem = std::max(smem, T.t[i].kind == GGML_CUDA_MK_ROPE ? (32 + 256) * sizeof(float) : (size_t) 0);
            }
            idx_pool_args ip = {};
            const bool held = mk && mk->held;
            if (held) {
                memcpy(&ip, mk->held_args.data(), sizeof(ip));
                mk->held = false;
            }
#define MK_QSA(M, B) if (held) { k_mk_qsa<M, B, true><<<n_blocks + 1, GGML_CUDA_MK_THREADS, smem, stream>>>(t4, ip); } \
                     else { k_mk_qsa<M, B, false><<<n_blocks, GGML_CUDA_MK_THREADS, smem, stream>>>(t4, ip); }
            if (mode == GGML_QSA_SELECT_ROWS) {
                if (by_pos) { MK_QSA(GGML_QSA_SELECT_ROWS, true) } else { MK_QSA(GGML_QSA_SELECT_ROWS, false) }
            } else if (mode == GGML_QSA_SELECT_MASK) {
                if (by_pos) { MK_QSA(GGML_QSA_SELECT_MASK, true) } else { MK_QSA(GGML_QSA_SELECT_MASK, false) }
            } else {
                if (by_pos) { MK_QSA(GGML_QSA_SELECT_CAUSAL, true) } else { MK_QSA(GGML_QSA_SELECT_CAUSAL, false) }
            }
#undef MK_QSA
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }
    if (n != 2) {
        return false;
    }
    const ggml_cuda_mk_task * conv = nullptr, * gates = nullptr;
    for (int i = 0; i < 2; i++) {
        if (T.t[i].kind == GGML_CUDA_MK_SSM_CONV) conv = &T.t[i];
        if (T.t[i].kind == GGML_CUDA_MK_GDN_GATES) gates = &T.t[i];
    }
    if (!conv || !gates) {
        return false;
    }
    const ssm_conv_cached_args & c = conv->p.conv;
    const gdn_gates_args & g = gates->p.gates;
    const int conv_bx = (int) ((c.n_ch + 127) / 128);
    const int conv_blocks = conv_bx * c.n_s;
    const int gate_blocks = (int) ((g.n + 127) / 128);
    k_mk_conv_gates<<<conv_blocks + gate_blocks, 128, 0, stream>>>(c, g, conv_bx, conv_blocks);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// tasks launched: one alone with its own kernel; stages, or tasks of class B, by the chain kernel; else a specialised
// kernel if there is one, else the generic one
static void mk_launch(ggml_cuda_mk * mk, const ggml_cuda_mk_tasks & T, int n_blocks, size_t smem, cudaStream_t stream) {
    int n_stages = 1;
    bool chain = false;
    for (int i = 0; i < T.n; i++) {
        n_stages = std::max(n_stages, T.t[i].stage + 1);
        chain = chain || mk_class_b(T.t[i].kind);
    }
    bool qkv = false;
    for (int i = 0; i < T.n; i++) {
        qkv = qkv || mk_class_qkv(T.t[i].kind);
    }
    if (qkv) {
        mk_launch_qkv(T, stream);
    } else if (T.n == 1) {
        mk_launch_single(T.t[0], stream);
    } else if (n_stages > 1 && mk_class_chain256(T.t[0].kind)) {
        mk_launch_chain256(T, n_stages, stream);
    } else if (n_stages > 1 || chain) {
        mk_launch_chain128(T, n_stages, stream);
    } else if (!mk_launch_special(mk, T, T.n, stream)) {
        k_mk<<<n_blocks, GGML_CUDA_MK_THREADS, smem, stream>>>(T);
        CUDA_CHECK(cudaGetLastError());
    }
}

// the first n pending tasks launched as one kernel, the others kept (their blocks renumbered, a first stage)
static void mk_flush_first(ggml_cuda_mk * mk, int n, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }
    ggml_cuda_mk_tasks first = mk->tasks;
    first.n = n;
    const int n_blocks = n < mk->tasks.n ? mk->tasks.t[n].first_block : mk->n_blocks;
    mk_launch(mk, first, n_blocks, mk->smem, stream);
    mk->launches++;
    mk->merged += n;
    int k = 0;
    for (int i = n; i < mk->tasks.n; i++, k++) {
        mk->tasks.t[k] = mk->tasks.t[i];
        mk->tasks.t[k].first_block -= n_blocks;
        mk->tasks.t[k].stage = 0;
    }
    mk->tasks.n   = k;
    mk->n_blocks -= n_blocks;
    mk->reads.clear();
    mk->writes.clear();
    mk->stage_reads.clear();
    mk->stage_writes.clear();
    mk->n_stages = 1;
    mk->ranged = 0;
}

static bool mk_node_conflicts(const ggml_cuda_mk * mk, const ggml_tensor * node);

static bool mk_is_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

// the nodes of a unit (indices into the graph) that it writes for others: the ones read after it, marked as outputs,
// or writing into another tensor (a view: a cache row, an in-place result); the others are the intermediate results
// of a fused unit, never written
static bool mk_writes_for_others(const ggml_cuda_mk * mk, const ggml_cgraph * cgraph, const int * idx, int n, int k) {
    const ggml_tensor * t = cgraph->nodes[idx[k]];
    if (mk_is_noop(t) || !t->data) {
        return false;
    }
    if (t->view_src || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return true;
    }
    int last = idx[0];
    for (int u = 0; u < n; u++) {
        last = std::max(last, idx[u]);
    }
    const auto it = mk->last_read.find(t);
    return it != mk->last_read.end() && it->second > last;
}

void ggml_cuda_mk_begin_graph(ggml_cuda_mk * mk, const ggml_cgraph * cgraph) {
    mk->last_read.clear();
    for (int m = 0; m < cgraph->n_nodes; m++) {
        const ggml_tensor * c = cgraph->nodes[m];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            for (const ggml_tensor * s = c->src[j]; s; s = s->view_src) {
                mk->last_read[s] = m;
            }
        }
    }
}

// a unit (indices into the graph) conflicts with the pending tasks: what it writes for others against what they read
// and write, what it reads from outside itself against what they write
static bool mk_unit_conflicts_with(const ggml_cuda_mk * mk, const ggml_cgraph * cgraph, const int * idx, int n,
        const std::vector<ggml_cuda_mk::range> & reads, const std::vector<ggml_cuda_mk::range> & writes);

bool ggml_cuda_mk_unit_conflicts(const ggml_cuda_mk * mk, const ggml_cgraph * cgraph, const int * idx, int n) {
    if (mk->ranged == 0) {
        return false;
    }
    return mk_unit_conflicts_with(mk, cgraph, idx, n, mk->reads, mk->writes);
}

static bool mk_unit_conflicts_with(const ggml_cuda_mk * mk, const ggml_cgraph * cgraph, const int * idx, int n,
        const std::vector<ggml_cuda_mk::range> & reads, const std::vector<ggml_cuda_mk::range> & writes) {
    const auto overlaps = [](const ggml_cuda_mk::range & a, const ggml_cuda_mk::range & b) {
        return a.lo < b.hi && b.lo < a.hi;
    };
    const auto inside = [&](const ggml_tensor * t) {
        for (; t; t = t->view_src) {
            for (int k = 0; k < n; k++) {
                if (cgraph->nodes[idx[k]] == t) {
                    return true;
                }
            }
        }
        return false;
    };
    for (int k = 0; k < n; k++) {
        if (mk_writes_for_others(mk, cgraph, idx, n, k)) {
            const ggml_cuda_mk::range w = mk_range_of(cgraph->nodes[idx[k]]);
            for (const auto & r : reads) {
                if (overlaps(w, r)) {
                    return true;
                }
            }
            for (const auto & r : writes) {
                if (overlaps(w, r)) {
                    return true;
                }
            }
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * src = cgraph->nodes[idx[k]]->src[j];
            if (src && src->data && !inside(src)) {
                const ggml_cuda_mk::range r = mk_range_of(src);
                for (const auto & w : writes) {
                    if (overlaps(r, w)) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

bool ggml_cuda_mk_unit_done(ggml_cuda_mk * mk, const ggml_cgraph * cgraph, int first, int last, cudaStream_t stream) {

    const bool recorded = mk->ranged < mk->tasks.n;
    // the unit's nodes against the tasks pending before it (the first was checked before the unit ran)
    std::vector<int> idx;
    for (int k = first; k <= last && k < cgraph->n_nodes; k++) {
        idx.push_back(k);
    }
    bool conflict = false;
    if (recorded) {
        conflict = ggml_cuda_mk_unit_conflicts(mk, cgraph, idx.data(), (int) idx.size());
    } else {
        for (int k = first; k <= last && k < cgraph->n_nodes && !conflict; k++) {
            conflict = !mk_is_noop(cgraph->nodes[k]) && mk_node_conflicts(mk, cgraph->nodes[k]);
        }
    }
    bool new_stage = false;
    if (conflict) {
        if (!recorded) {
            return false;   // launched before the tasks it depends on
        }
        if (ggml_cuda_mk_chainable(mk) || ggml_cuda_mk_chainable256(mk)) {
            // after a grid barrier: a new stage if it depends on the last one, else in it (the barrier before the last
            // stage orders it after the earlier ones)
            new_stage = mk_unit_conflicts_with(mk, cgraph, idx.data(), (int) idx.size(), mk->stage_reads, mk->stage_writes);
        } else {
            mk_flush_first(mk, mk->ranged, stream);   // the earlier tasks first, the unit's own stay pending
        }
    }
    if (!recorded) {
        return true;
    }
    if (new_stage) {
        for (int i = mk->ranged; i < mk->tasks.n; i++) {
            mk->tasks.t[i].stage = mk->n_stages;
        }
        mk->n_stages++;
        mk->stage_reads.clear();
        mk->stage_writes.clear();
    }
    // what the unit writes for others, and what it reads from outside itself
    const auto inside = [&](const ggml_tensor * t) {
        for (; t; t = t->view_src) {
            for (int k = first; k <= last && k < cgraph->n_nodes; k++) {
                if (cgraph->nodes[k] == t) {
                    return true;
                }
            }
        }
        return false;
    };
    for (int k = 0; k < (int) idx.size(); k++) {
        if (mk_writes_for_others(mk, cgraph, idx.data(), (int) idx.size(), k)) {
            mk->writes.push_back(mk_range_of(cgraph->nodes[idx[k]]));
            mk->stage_writes.push_back(mk_range_of(cgraph->nodes[idx[k]]));
        }
        const ggml_tensor * n = cgraph->nodes[idx[k]];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * src = n->src[j];
            if (src && src->data && !inside(src)) {
                mk->reads.push_back(mk_range_of(src));
                mk->stage_reads.push_back(mk_range_of(src));
            }
        }
    }
    mk->ranged = mk->tasks.n;
    return true;
}

bool ggml_cuda_mk_conflicts(const ggml_cuda_mk * mk, const ggml_tensor * node) {
    return mk_node_conflicts(mk, node);
}

static bool mk_node_conflicts(const ggml_cuda_mk * mk, const ggml_tensor * node) {
    if (mk->ranged == 0) {
        return false;
    }
    const auto overlaps = [](const ggml_cuda_mk::range & a, const ggml_cuda_mk::range & b) {
        return a.lo < b.hi && b.lo < a.hi;
    };
    if (node->data) {
        const ggml_cuda_mk::range w = mk_range_of(node);
        for (const auto & r : mk->reads) {
            if (overlaps(w, r)) {
                return true;
            }
        }
        for (const auto & r : mk->writes) {
            if (overlaps(w, r)) {
                return true;
            }
        }
    }
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * s = node->src[j];
        if (s && s->data) {
            const ggml_cuda_mk::range r = mk_range_of(s);
            for (const auto & w : mk->writes) {
                if (overlaps(r, w)) {
                    return true;
                }
            }
        }
    }
    return false;
}

void ggml_cuda_mk_held_launch(ggml_cuda_mk * mk, cudaStream_t stream) {
    if (!mk->held) {
        return;
    }
    mk->held = false;
    idx_pool_args ip;
    memcpy(&ip, mk->held_args.data(), sizeof(ip));
    k_idx_pool<<<1, 256, 0, stream>>>(ip);
    CUDA_CHECK(cudaGetLastError());
}

// the products from node i on may be one launch (Q, K, V and the gate), and each may write its scratch (the quantized
// activation): whether any of them writes over these ranges. ggml-alloc takes the held kernel's inputs for dead
// (Qwen3.8's MTP draft, 2 sequences: its row indices read under the projection's output, an illegal address, a hang)
static bool mk_products_write_over(const ggml_cgraph * cgraph, int i, const std::vector<ggml_cuda_mk::range> & reads,
        const std::vector<ggml_cuda_mk::range> & writes) {
    const auto over = [&](const ggml_tensor * t) {
        if (t == nullptr || t->data == nullptr) {
            return false;
        }
        const ggml_cuda_mk::range w = mk_range_of(t);
        const auto hit = [&](const ggml_cuda_mk::range & r) { return w.lo < r.hi && r.lo < w.hi; };
        return std::any_of(reads.begin(), reads.end(), hit) || std::any_of(writes.begin(), writes.end(), hit);
    };
    for (; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (mk_is_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_MUL_MAT) {
            return false;
        }
        if (over(n) || over(n->src[GGML_SCHED_SCRATCH_SRC])) {
            return true;
        }
    }
    return false;
}

void ggml_cuda_mk_held_check(ggml_cuda_mk * mk, const ggml_cgraph * cgraph, const int * idx, int n, bool attn_task, cudaStream_t stream) {
    if (!mk->held) {
        return;
    }
    const bool product = !attn_task && cgraph->nodes[idx[0]]->op == GGML_OP_MUL_MAT && mk->held_products++ == 0;
    if ((!attn_task && !product) || (product && mk_products_write_over(cgraph, idx[0], mk->held_reads, mk->held_writes)) || mk_unit_conflicts_with(mk, cgraph, idx, n, mk->held_reads, mk->held_writes)) {
        ggml_cuda_mk_held_launch(mk, stream);
    }
}

void ggml_cuda_mk_flush(ggml_cuda_mk * mk, cudaStream_t stream) {
    if (mk->tasks.n == 0) {
        return;
    }
    idx_pool_args ip;
    static const bool hold = !getenv("GGML_CUDA_IDX_HOLD") || atoi(getenv("GGML_CUDA_IDX_HOLD")) != 0;
    if (hold && !mk->held && !mk->side_pending && mk->ranged == mk->tasks.n && mk->n_stages == 3 && mk_idx_pool_args(mk->tasks, ip)) {
        mk->held = true;
        mk->held_products = 0;
        mk->held_args.resize(sizeof(ip));
        memcpy(mk->held_args.data(), &ip, sizeof(ip));
        mk->held_reads  = mk->reads;
        mk->held_writes = mk->writes;
    } else {
        mk_launch(mk, mk->tasks, mk->n_blocks, mk->smem, stream);
    }
    mk->launches++;
    mk->merged += mk->tasks.n;
    mk->tasks.n  = 0;
    mk->n_blocks = 0;
    mk->smem     = 0;
    mk->ranged   = 0;
    mk->reads.clear();
    mk->writes.clear();
    mk->stage_reads.clear();
    mk->stage_writes.clear();
    mk->n_stages = 1;
}


bool ggml_cuda_side_enabled() {
    // HRX only: under ROCm the second stream shares a hardware queue (a Qwen3.8 server hung, Qwen4's step +10 %)
    static const bool on = getenv("GGML_CUDA_SIDE") && atoi(getenv("GGML_CUDA_SIDE")) != 0 && ggml_cuda_runtime_is_hrx();
    return on;
}

int ggml_cuda_side_group(const ggml_cgraph * cgraph, int i) {
    const auto small = [](const ggml_tensor * n, const ggml_tensor * x) {
        return n->op == GGML_OP_MUL_MAT && n->src[1] == x && n->ne[0] <= 512 &&
               (n->src[0]->type == GGML_TYPE_BF16 || n->src[0]->type == GGML_TYPE_F16 || n->src[0]->type == GGML_TYPE_F32);
    };
    const ggml_tensor * n = cgraph->nodes[i];
    const ggml_tensor * x = n->src[1];
    if (n->op != GGML_OP_MUL_MAT || !x || x->type != GGML_TYPE_F32 || x->ne[1] > 8 || x->ne[2] != 1 || x->ne[3] != 1 ||
            !small(n, x)) {
        return -1;
    }
    for (int k = i + 1; k < cgraph->n_nodes && k <= i + 40; k++) {
        const ggml_tensor * m = cgraph->nodes[k];
        if (m->op == GGML_OP_MUL_MAT_ID) {
            return -1;
        }
        if (m->op == GGML_OP_MUL_MAT) {
            if (m->src[1] == x && m->ne[0] >= 2048) {
                return k;
            }
            if (!small(m, x)) {
                return -1;
            }
        }
    }
    return -1;
}

void ggml_cuda_mk_side_begin(ggml_cuda_mk * mk, const ggml_cgraph * cgraph, int i, int end, cudaStream_t stream, cudaStream_t side) {
    if (!mk->side_fork) {
        CUDA_CHECK(cudaEventCreateWithFlags(&mk->side_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&mk->side_join, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(mk->side_fork, stream));
    CUDA_CHECK(cudaStreamWaitEvent(side, mk->side_fork, 0));
    mk->side_reads.clear();
    mk->side_writes.clear();
    const auto inside = [&](const ggml_tensor * t) {
        for (; t; t = t->view_src) {
            for (int k = i; k < end; k++) {
                if (cgraph->nodes[k] == t) {
                    return true;
                }
            }
        }
        return false;
    };
    for (int k = i; k < end; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (mk_is_noop(n)) {
            continue;
        }
        if (n->data) {
            mk->side_writes.push_back(mk_range_of(n));
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            if (s && s->data && !inside(s)) {
                mk->side_reads.push_back(mk_range_of(s));
            }
        }
    }
    if (mk->side_forks++ % 2000 == 0) {
        fprintf(stderr, "SIDE: forks %lld (nodes %d .. %d: %s .. %s)\n", (long long) mk->side_forks, i, end - 1,
            cgraph->nodes[i]->name, cgraph->nodes[end - 1]->name);
    }
}

void ggml_cuda_mk_side_end(ggml_cuda_mk * mk, cudaStream_t side) {
    CUDA_CHECK(cudaEventRecord(mk->side_join, side));
    mk->side_pending = true;
}

void ggml_cuda_mk_side_join(ggml_cuda_mk * mk, cudaStream_t stream) {
    if (mk->side_pending) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, mk->side_join, 0));
        mk->side_pending = false;
    }
}

void ggml_cuda_mk_side_check(ggml_cuda_mk * mk, const ggml_cgraph * cgraph, int i, cudaStream_t stream) {
    if (!mk->side_pending || mk_is_noop(cgraph->nodes[i])) {
        return;
    }
    const auto overlaps = [](const ggml_cuda_mk::range & a, const ggml_cuda_mk::range & b) {
        return a.lo < b.hi && b.lo < a.hi;
    };
    const auto conflicts = [&](const ggml_tensor * n) {
        if (n->data) {
            const ggml_cuda_mk::range w = mk_range_of(n);
            for (const auto & r : mk->side_reads)  { if (overlaps(w, r)) { return true; } }
            for (const auto & r : mk->side_writes) { if (overlaps(w, r)) { return true; } }
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            if (s && s->data) {
                const ggml_cuda_mk::range r = mk_range_of(s);
                for (const auto & w : mk->side_writes) { if (overlaps(r, w)) { return true; } }
            }
        }
        return false;
    };
    // node i and the next 8 computed nodes: a fused launch at i may cover them
    for (int k = i, seen = 0; k < cgraph->n_nodes && seen < 9; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (mk_is_noop(n)) {
            continue;
        }
        seen++;
        if (conflicts(n)) {
            ggml_cuda_mk_side_join(mk, stream);
            return;
        }
    }
}
