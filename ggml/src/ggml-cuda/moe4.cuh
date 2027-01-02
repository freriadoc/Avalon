// GGML_CUDA_MOE4 (on by default; 0 turns it off): a MoE block of qwen4exp of 1 to 8 tokens (experts on the device, 2048 -> 512 x 256
// experts, 8 used, a shared expert with its sigmoid gate) in 4 kernels, transposed from Citron (kazuho/citron, MIT:
// qwen4_ffn_verify_input, qwen4_ffn_plan, qwen4_ffn_reuse_gate, qwen4_ffn_verify_down) on GGUF blocks and q8_1 activations:
// 1. the router's logits (256 + the shared gate's) and the q8_1 of the input; 2. the top-8 of each token, its weights and the
// tokens of each chosen expert (one block); 3. up / gate / SwiGLU of each expert once for all its tokens, and of the shared
// expert, into q8_1; 4. the down of each token's 8 experts, weighted, plus the gated shared expert.

// this file is included once per set of dimensions (mmvq.cu), in a namespace of its own, with MOE4_EMB, MOE4_FF, MOE4_NEXP,
// MOE4_USED and the experts' types (MOE4_GU_TYPES, MOE4_DOWN_TYPES) defined

// BPR (> 0): blocks_per_row known at compile time and a multiple of the blocks an iteration takes: the loop unrolled, the
// same order (16 Dec.: the down's shared Q8_0 expert, 4 iterations, was a loop)
template <ggml_type type, int W, int BPR = 0>
static __device__ __forceinline__ float moe4_dot(const void * vx, const int row, const int blocks_per_row, const block_q8_1 * y, const int lane) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t f = get_vec_dot_q_cuda(type);
    constexpr int lpb = qi/vdr;       // lanes per block
    float s = 0.0f;
    if constexpr (lpb > W) {
        // a block needs more lanes than the group has (Q6_K in the down's 16-lane rows: 32 parts of vdr 1): each lane
        // takes lpb / W parts of every block (21 Dec.)
        static_assert(lpb % W == 0, "a block's parts must split evenly over the group");
        for (int kbx = 0; kbx < blocks_per_row; kbx++) {
#pragma unroll
            for (int k = 0; k < lpb/W; k++) {
                s += f(vx, &y[kbx*(qk/QK8_1)], row*blocks_per_row + kbx, vdr*(lane + k*W));
            }
        }
        return s;
    } else {
    constexpr int bpi = W/lpb;        // blocks per iteration
    if constexpr (BPR > 0 && BPR % bpi == 0) {
#pragma unroll
        for (int i = 0; i < BPR/bpi; i++) {
            const int kbx = lane/lpb + i*bpi;
            s += f(vx, &y[kbx*(qk/QK8_1)], row*BPR + kbx, vdr*(lane % lpb));
        }
        return s;
    }
    for (int kbx = lane/lpb; kbx < blocks_per_row; kbx += bpi) {
        s += f(vx, &y[kbx*(qk/QK8_1)], row*blocks_per_row + kbx, vdr*(lane % lpb));
    }
    return s;
    }
}

static __device__ __forceinline__ void moe4_q8(const float v, block_q8_1 * dst, const int lane) {
    const float amax = warp_reduce_max<32>(fabsf(v));
    const float sum  = warp_reduce_sum<32>(v);
    const float d = amax / 127.0f;
    dst->qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if (lane == 0) {
        dst->ds = make_half2(d, sum);
    }
}

#define MOE4_TL_RING 1024   // moe-cache.cu's MOE_TL_RING and MOE_TL_W
#define MOE4_TL_W 16
static __device__ __forceinline__ unsigned long long moe4_clock() {
#if defined(GGML_USE_HIP)
    return wall_clock64();
#elif !defined(GGML_USE_MUSA)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0;
#endif
}

// grid (257 + 16, ceil(T / 4)), 128 threads: a wave a token; rows 0 - 255 the router, 256 the shared gate, the others quantize
// act8_fence (GGML_CUDA_MOE4_ACT8_FENCE): a system fence per warp after its q8_0 copy for the host (1), or none (0: the
// trial without, or the copy left to the plan, whose input passes h_act8 null)
template <bool bf16_router, int act8_fence = 1>
static __device__ __forceinline__ void moe4_input_body(const float * __restrict__ x, const void * __restrict__ router,
        const float * __restrict__ shared_router, float * __restrict__ logits, block_q8_1 * __restrict__ xq, const int T,
        block_q8_0 * __restrict__ h_act8, volatile unsigned long long * tl, const uint32_t * d_expect) {
    const int row = blockIdx.x, lane = threadIdx.x % 32, t = (blockDim.x/32)*blockIdx.y + threadIdx.x/32;
    if (tl && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 15] = moe4_clock();   // the previous hosted layer's record: the next input
    }
    if (t >= T) {
        return;
    }
    const float * xt = x + (size_t) t*MOE4_EMB;
    if (row <= MOE4_NEXP) {
        float s = 0.0f;
        if (row == MOE4_NEXP) {
#pragma unroll 8
            for (int i = lane; i < MOE4_EMB; i += 32) {
                s += shared_router[i]*xt[i];
            }
        } else if (bf16_router) {
            const uint32_t * r = (const uint32_t *) router + (size_t) row*(MOE4_EMB/2);
#pragma unroll 8
            for (int k = 0; k < MOE4_EMB/64; k++) {
                const uint32_t u = r[32*k + lane];
                const float2 xv = *(const float2 *) (xt + 64*k + 2*lane);
                s += __uint_as_float(u << 16)*xv.x + __uint_as_float(u & 0xFFFF0000u)*xv.y;
            }
        } else {
            const float * r = (const float *) router + (size_t) row*MOE4_EMB;
#pragma unroll 8
            for (int i = lane; i < MOE4_EMB; i += 32) {
                s += r[i]*xt[i];
            }
        }
        s = warp_reduce_sum<32>(s);
        if (lane == 0) {
            logits[t*(MOE4_NEXP + 1) + row] = s;
        }
    } else {
        for (int bb = 0; bb < 4; bb++) {
            const int b = 4*(row - MOE4_NEXP - 1) + bb;
            const float v = xt[32*b + lane];
            moe4_q8(v, xq + t*(MOE4_EMB/32) + b, lane);
            if (h_act8) {   // the cache's CPU rows: q8_0 as k_moe_hosted_enter writes it (same d, same rounding)
                const float amax = warp_reduce_max<32>(fabsf(v));
                const float d = amax / 127.0f;
                block_q8_0 * h = h_act8 + t*(MOE4_EMB/32) + b;
                h->qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
                if (lane == 0) {
                    h->d = __float2half(d);
                }
            }
        }
        if (h_act8 && act8_fence == 1) {
            __threadfence_system();
        }
    }
}

// one block of 256 threads, a wave a token: its top-8 (lowest index on ties), their softmax weights, then for each chosen
// expert the tokens that chose it (4 bits a token: its slot + 1), kept by the first of them (masks[t][slot], 0 for the
// others); slot 8, the shared expert, by token 0 for all
// what MOE4's top-k saw when it found no expert (moe4_bad_logits), in pinned host memory
struct moe4_diag {
    uint32_t magic;   // 0x4D4F4534 ("MOE4") once written
    int      t, k;
    float    logit[4];
};

struct moe4_plan_args {
    const char * gate; const char * up; const char * down; uint64_t gnb2, unb2, dnb2;   // experts on the device
    const uint64_t * table; uint64_t roff[3];                                           // or the cache's entries
    int32_t * h_ids; uint32_t * d_seq; uint32_t * d_expect; volatile uint32_t * mail; uint32_t slot;
    const uint8_t * fp; unsigned int * fp_bad;   // DIAGNOSTIC GGML_CUDA_MOE4_VERIFY: the entry read, checked at once
    const volatile uint32_t * defer_wait;
    // the host's plan (GGML_CUDA_MOE4 with the cache, default): the card publishes the ids as k_moe_hosted_enter does,
    // waits for hflag, then reads hplan (up, gate, down entry addresses, rows each; 0: a CPU row)
    const volatile uint64_t * hplan; const volatile uint32_t * hflag;
    // the card's address table (up, gate, down: MOE4_NEXP each; moe-cache.cu, moe_tab_want): no plan waited for. The pass's last layer
    // (n_ids: the layers) hands the host the ids of all of them. direct: no CPU row, in the host's plan either
    const uint64_t * tab; const int32_t * tab_ids; int32_t * tab_ids_h; int n_ids; bool direct; int32_t * m_ids;
    volatile unsigned long long * tl;   // DIAGNOSTIC (GGML_CUDA_MOE_TIMELINE): the hosted layers' timeline (moe-cache.cu)
    // GGML_CUDA_MOE4_ACT8_FENCE=3: the q8_0 activations for the host's CPU rows copied here from the input's q8_1 (same
    // codes, same d) before the publication's fence, instead of by the input kernel behind a fence of its own
    const block_q8_1 * xq8; block_q8_0 * h_act8;
    moe4_diag * diag;   // pinned host memory: what the top-k saw when it found no expert (moe4_bad_logits)
};

// MOE4's top-k found no expert: every logit left was NaN (a NaN router input, from an earlier layer). Without this the plan
// read its tables at 0xFFFFFFFF (an illegal address, or a fault on a wild address under HIP). No printf (HRX refuses to
// launch a kernel that has one) and no trap (HRX hangs on it, nothing reported): the record goes to pinned host memory,
// read after each synchronize of the backend (ggml_cuda_moe4_check), which aborts with it
static __device__ __noinline__ void moe4_bad_logits(moe4_diag * diag, const float * __restrict__ logits, const int t, const int k) {
    // no atomic on host memory (PCIe atomics are not everywhere): two tokens writing at once may mix their fields, the
    // abort it leads to is the same
    if (diag && ((volatile moe4_diag *) diag)->magic == 0) {
        diag->t = t;
        diag->k = k;
        for (int j = 0; j < 4; j++) {
            diag->logit[j] = logits[t*(MOE4_NEXP + 1) + j];
        }
        __threadfence_system();
        diag->magic = 0x4D4F4534u;
        __threadfence_system();
    }
}

// addr[3 r + {0, 1, 2}]: row r's (token t, its k-th expert) gate, up, down weights; 0: a row for the CPU (cache)
// plain: no cache, no host (no table, plan, mail, ids for the host, check, deferral or timeline): a smaller kernel, whose code
// comes back from VRAM sooner after the layer's weights evicted it
template <bool plain = false>
static __device__ __forceinline__ void moe4_plan_body(const float * __restrict__ logits, int32_t * __restrict__ ids,
        float * __restrict__ routing, uint32_t * __restrict__ masks, const int T, uint64_t * __restrict__ addr,
        const moe4_plan_args & pa) {
    __shared__ uint32_t slots[MOE4_NEXP];
    constexpr int n_cpu_mask = (8*MOE4_USED + 31)/32;
    __shared__ uint32_t cpu_mask[n_cpu_mask];
    const int t = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned long long tl_start = !plain && pa.tl && threadIdx.x == 0 ? moe4_clock() : 0;
#pragma unroll
    for (int i = 0; i < MOE4_NEXP; i += 256) {
        slots[i + threadIdx.x] = 0;
    }
    if (threadIdx.x < n_cpu_mask) {
        cpu_mask[threadIdx.x] = 0;
    }
    if (!plain && pa.defer_wait && threadIdx.x == 0) {
        // the pass's first layer: the previous pass's admissions land first (their entries then in the table)
        while (*pa.defer_wait != 0) {
            ggml_cuda_poll_pause();
        }
        __threadfence_system();
    }
    __syncthreads();
    uint32_t assigned = 0;
    if (t < T) {
        constexpr int n_sc = MOE4_NEXP/32;
        float sc[n_sc];
#pragma unroll
        for (int j = 0; j < n_sc; j++) {
            sc[j] = logits[t*(MOE4_NEXP + 1) + 32*j + lane];
        }
        float peak = 0.0f, weight = 0.0f;
#pragma unroll
        for (int k = 0; k < MOE4_USED; k++) {
            float v = sc[0];
#pragma unroll
            for (int j = 1; j < n_sc; j++) {
                v = fmaxf(v, sc[j]);
            }
            const float best = warp_reduce_max<32>(v);
            uint32_t cand = 0xFFFFFFFFu;
#pragma unroll
            for (int j = 0; j < n_sc; j++) {
                if (sc[j] == best) {
                    cand = min(cand, (uint32_t) (32*j + lane));
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                cand = min(cand, (uint32_t) __shfl_xor_sync(0xFFFFFFFF, (int) cand, o, 32));
            }
            if (k == 0) {
                peak = best;
            }
            if (lane == k) {
                assigned = cand;
                weight = expf(best - peak);
            }
#pragma unroll
            for (int j = 0; j < n_sc; j++) {
                if (cand == (uint32_t) (32*j + lane)) {
                    sc[j] = -INFINITY;
                }
            }
        }
        // no expert left with a finite logit (NaN logits): cand stayed 0xFFFFFFFF. Record it for the host, which aborts at
        // its next synchronize, and give each pick a valid expert (its lane) at a weight of 0, so nothing reads past the
        // tables meanwhile. After the loop, so the loop is the same code as without the guard
        const bool bad = __any_sync(0xFFFFFFFF, lane < MOE4_USED && assigned >= MOE4_NEXP);
        if (bad) {
            if (lane == 0) {
                moe4_bad_logits(pa.diag, logits, t, 0);
            }
            assigned = lane < MOE4_USED ? lane : 0;
            weight   = 0.0f;
        }
        const float total = warp_reduce_sum<32>(weight);
        if (lane < MOE4_USED) {
            const int r = t*MOE4_USED + lane;
            ids[r] = assigned;
            routing[r] = bad ? 0.0f : weight / total;
            if (!plain && pa.h_ids) {
                pa.h_ids[r] = assigned;
            }
        }
        if (lane < MOE4_USED && (plain || !pa.hplan)) {
            const int r = t*MOE4_USED + lane;
            uint64_t ent = 1;
            if (!plain && pa.table) {
                ent = *(const volatile uint64_t *) (pa.table + assigned);
            }
            if (!plain && ent != 0 && pa.fp) {
                const uint8_t * ref = pa.fp + (size_t) assigned*2*64;
                bool same = true;
                for (int b = 0; b < 64; b++) {
                    same = same && ((const volatile uint8_t *) (ent + pa.roff[1]))[b] == ref[b];
                }
                if (!same) {
                    atomicAdd_system(pa.fp_bad + 63, 1u);   // the table gave a slot without this expert's weights
                }
            }
            if (ent != 0) {
                addr[3*r + 0] = !plain && pa.table ? ent + pa.roff[1] : (uint64_t) (uintptr_t) (pa.gate + assigned*pa.gnb2);
                addr[3*r + 1] = !plain && pa.table ? ent + pa.roff[0] : (uint64_t) (uintptr_t) (pa.up   + assigned*pa.unb2);
                addr[3*r + 2] = !plain && pa.table ? ent + pa.roff[2] : (uint64_t) (uintptr_t) (pa.down + assigned*pa.dnb2);
                atomicOr(&slots[assigned], (uint32_t) (lane + 1) << (4*t));
            } else {
                addr[3*r + 0] = addr[3*r + 1] = addr[3*r + 2] = 0;
                atomicOr(&cpu_mask[r / 32], 1u << (r % 32));
            }
        }
    }
    if (!plain && pa.h_act8 && !pa.tab) {
        // 17 halfwords a block (d, then the 32 codes): a warp writes 64 contiguous bytes
        const uint16_t * src = (const uint16_t *) pa.xq8;   // block_q8_1: ds (2 halves), then the codes
        uint16_t * dst = (uint16_t *) pa.h_act8;
        for (int j = threadIdx.x; j < T*(MOE4_EMB/32)*17; j += blockDim.x) {
            const int b = j / 17, w = j % 17;
            dst[j] = src[b*(int) (sizeof(block_q8_1)/2) + (w == 0 ? 0 : 1 + w)];
        }
    }
    if (!plain && !pa.tab && (pa.mail || pa.h_act8)) {
        __threadfence_system();   // the ids (and the activations) reach the host before the publication
    }
    __syncthreads();
    if (!plain && pa.tab) {
        if (t < T && lane < MOE4_USED) {
            const int r = t*MOE4_USED + lane;
            const uint64_t g = pa.tab[MOE4_NEXP + assigned];   // bit 0: in RAM
            addr[3*r + 0] = g & ~1ull;
            addr[3*r + 1] = pa.tab[assigned] & ~1ull;
            addr[3*r + 2] = pa.tab[2*MOE4_NEXP + assigned] & ~1ull;
            if (g & 1) {
                atomicOr(&cpu_mask[r / 32], 1u << (r % 32));
            }
        }
        __syncthreads();
        const bool ask = !pa.direct && (cpu_mask[0] | cpu_mask[1] | cpu_mask[n_cpu_mask - 1]) != 0;   // the host shares the absent experts out (moe_hosted_plan, dev 5)
        if (ask) {
            if (t < T && lane < MOE4_USED) {
                pa.m_ids[t*MOE4_USED + lane] = assigned;
            }
            const uint16_t * src = (const uint16_t *) pa.xq8;   // as above
            uint16_t * dst = (uint16_t *) pa.h_act8;
            for (int j = threadIdx.x; j < T*(MOE4_EMB/32)*17; j += blockDim.x) {
                const int b = j / 17, w = j % 17;
                dst[j] = src[b*(int) (sizeof(block_q8_1)/2) + (w == 0 ? 0 : 1 + w)];
            }
        }
        for (int i = threadIdx.x; i < pa.n_ids*64; i += blockDim.x) {
            if ((i & 63) < T*MOE4_USED) {
                pa.tab_ids_h[i] = pa.tab_ids[i];
            }
        }
        if (ask || pa.n_ids > 0) {
            __threadfence_system();
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const uint32_t value = pa.d_seq[0] + 1;
            pa.d_seq[0] = value;
            *pa.d_expect = value;
            if (ask || pa.n_ids > 0) {
                pa.mail[1] = pa.slot;
                pa.mail[2] = (uint32_t) T;
                pa.mail[3] = ask ? 5 : 4;
                pa.mail[4] = 0;
                pa.mail[5] = 0;
                __threadfence_system();
                pa.mail[0] = value;
                __threadfence_system();
            }
            while (ask && (int32_t) (*pa.hflag - value) < 0) {
                ggml_cuda_poll_pause();
            }
            __threadfence_system();
        }
        __syncthreads();
        if (t < T && lane < MOE4_USED) {
            const int rows = T*MOE4_USED, r = t*MOE4_USED + lane;
            uint64_t g = 1;
            if (ask) {
                g = pa.hplan[rows + r];
                addr[3*r + 0] = g;
                addr[3*r + 1] = pa.hplan[r];
                addr[3*r + 2] = pa.hplan[2*rows + r];
            }
            if (g != 0) {
                atomicOr(&slots[assigned], (uint32_t) (lane + 1) << (4*t));
            }
        }
        __syncthreads();
    } else if (!plain && pa.hplan) {
        // the host's plan: publication, then one thread waits for it (k_moe_hosted_enter's protocol, dev = 2)
        if (threadIdx.x == 0) {
            const uint32_t value = pa.d_seq[0] + 1;
            pa.d_seq[0] = value;
            *pa.d_expect = value;
            pa.mail[1] = pa.slot;
            pa.mail[2] = (uint32_t) T;
            pa.mail[3] = pa.direct ? 3 : 2;
            pa.mail[4] = 0;
            pa.mail[5] = 0;
            volatile unsigned long long * tl = pa.tl ? pa.tl + (value % MOE4_TL_RING)*MOE4_TL_W : nullptr;
            if (tl) {   // [5] = [6] the plan kernel's start, [7] the top-k done, [0] publication, [1] plan seen
                tl[2] = 0; tl[3] = 0; tl[4] = 0; tl[8] = 0; tl[9] = 0; tl[10] = 0;
                tl[11] = 0; tl[12] = 0; tl[13] = 0; tl[14] = 0;   // the kernels' starts: gate, split, gate again, down
                tl[15] = 0;   // the next hosted layer's input kernel start ([8]: this down kernel's end, last block)
                tl[5] = tl_start; tl[6] = tl_start; tl[7] = moe4_clock();
                tl[0] = moe4_clock();
            }
            __threadfence_system();
            pa.mail[0] = value;
            __threadfence_system();
            while ((int32_t) (*pa.hflag - value) < 0) {
                ggml_cuda_poll_pause();
            }
            __threadfence_system();
            if (tl) {
                tl[1] = moe4_clock();
            }
        }
        __syncthreads();
        if (t < T && lane < MOE4_USED) {
            const int rows = T*MOE4_USED, r = t*MOE4_USED + lane;
            const uint64_t g = pa.hplan[rows + r], u = pa.hplan[r], d = pa.hplan[2*rows + r];
            addr[3*r + 0] = g;
            addr[3*r + 1] = u;
            addr[3*r + 2] = d;
            if (g != 0) {
                atomicOr(&slots[assigned], (uint32_t) (lane + 1) << (4*t));
            }
        }
        __syncthreads();
    }
    if (t < T && lane <= MOE4_USED) {
        const uint32_t mask = lane == MOE4_USED ? MOE4_SHARED_ROW >> (4*(8 - T)) : slots[assigned];
        masks[t*(MOE4_USED + 1) + lane] = (__ffs(mask) - 1)/4 == t ? mask : 0;
    }
    if (!plain && pa.mail && !pa.hplan && threadIdx.x == 0) {
        // the publication k_moe_hosted_enter makes, without waiting for a plan: the host computes the CPU rows and keeps
        // its books (heat, recency, admissions) from the ids
        const uint32_t value = pa.d_seq[0] + 1;
        pa.d_seq[0] = value;
        *pa.d_expect = value;
        pa.mail[1] = pa.slot;
        pa.mail[2] = (uint32_t) T;
        pa.mail[3] = 1;
        pa.mail[4] = cpu_mask[0];
        pa.mail[5] = cpu_mask[1];
        __threadfence_system();
        pa.mail[0] = value;
        __threadfence_system();
    }
}

template <bool bf16_router, int act8_fence = 1>
static __global__ void __launch_bounds__(128) k_moe4_input(const float * __restrict__ x, const void * __restrict__ router,
        const float * __restrict__ shared_router, float * __restrict__ logits, block_q8_1 * __restrict__ xq, const int T,
        block_q8_0 * __restrict__ h_act8, volatile unsigned long long * tl, const uint32_t * d_expect) {
    moe4_input_body<bf16_router, act8_fence>(x, router, shared_router, logits, xq, T, h_act8, tl, d_expect);
}

template <ggml_type type, bool preload = false>
static __device__ __forceinline__ void moe4_project(const char * gate, const char * up, const int row, const int local_row,
        const int lane, const uint32_t mask, const block_q8_1 * __restrict__ xq, float * act);

// GGML_CUDA_MOE4_SHARED_PLAN (default 1; 0: in the gate's launch as before): the shared expert's gate and up (Q8_0, preloaded)
// by 16 more blocks of the plan's launch, one 32-row chunk each, for every token, while its block 0 runs the top-k and, with
// the cache, waits for the host's plan; the routed experts' gate then has 8 slots a token, not 9. As Basalt (MIT, Jesus Gulfo:
// the shared expert on a side branch beside the routing), without a stream: no fork, no join, no queue more under HIP
template <bool plain, bool shared = false>
static __global__ void __launch_bounds__(256) k_moe4_plan(const float * __restrict__ logits, int32_t * __restrict__ ids,
        float * __restrict__ routing, uint32_t * __restrict__ masks, const int T, uint64_t * __restrict__ addr,
        const moe4_plan_args pa, const block_q8_1 * __restrict__ xq, const char * __restrict__ sgate, const char * __restrict__ sup,
        block_q8_1 * __restrict__ mid) {
    if constexpr (shared) {
        if (blockIdx.x > 0) {
            const int chunk = blockIdx.x - 1;
            const uint32_t mask = MOE4_SHARED_ROW >> (4*(8 - T));   // every token, the shared slot (as the plan's masks)
            __shared__ float act[8*32];
            const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
            for (int j = wave; j < 32; j += 8) {
                moe4_project<GGML_TYPE_Q8_0, true>(sgate, sup, 32*chunk + j, j, lane, mask, xq, act);
            }
            __syncthreads();
            const int t = threadIdx.x / 32;
            if (t < T) {
                moe4_q8(act[threadIdx.x], mid + ((MOE4_USED + 1)*t + MOE4_USED)*(MOE4_FF/32) + chunk, lane);
            }
            return;
        }
    }
    moe4_plan_body<plain>(logits, ids, routing, masks, T, addr, pa);
}

// GGML_CUDA_MOE4_SHARED_STREAM=1 (trial): the shared expert's gate and up (Q8_0, preloaded) on a stream of high priority
// forked after the input (its xq) and joined before the down, as Basalt's shared_expert_multi (MIT, Jesus Gulfo): beside
// the plan and the routed experts' gate. 16 blocks of 256 threads, a 32-row chunk each, every token
static __global__ void __launch_bounds__(256) k_moe4_shared_gu(const int T, const block_q8_1 * __restrict__ xq,
        const char * __restrict__ sgate, const char * __restrict__ sup, block_q8_1 * __restrict__ mid) {
    const int chunk = blockIdx.x;
    const uint32_t mask = MOE4_SHARED_ROW >> (4*(8 - T));
    __shared__ float act[8*32];
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int j = wave; j < 32; j += 8) {
        moe4_project<GGML_TYPE_Q8_0, true>(sgate, sup, 32*chunk + j, j, lane, mask, xq, act);
    }
    __syncthreads();
    const int t = threadIdx.x / 32;
    if (t < T) {
        moe4_q8(act[threadIdx.x], mid + ((MOE4_USED + 1)*t + MOE4_USED)*(MOE4_FF/32) + chunk, lane);
    }
}

// GGML_CUDA_MOE4_FUSE_PLAN: the input and the plan in one launch, grid (257 + 16, 1) of 256 threads (a wave a token, T <= 8);
// the last block to finish (a counter it puts back to 0) runs the plan on the logits (one launch and its gap less a layer)
static __device__ uint32_t g_moe4_plan_cnt;

template <bool bf16_router>
static __global__ void __launch_bounds__(256) k_moe4_input_plan(const float * __restrict__ x, const void * __restrict__ router,
        const float * __restrict__ shared_router, float * __restrict__ logits, block_q8_1 * __restrict__ xq, const int T,
        block_q8_0 * __restrict__ h_act8, volatile unsigned long long * tl, const uint32_t * d_expect,
        int32_t * __restrict__ ids, float * __restrict__ routing, uint32_t * __restrict__ masks, uint64_t * __restrict__ addr,
        const moe4_plan_args pa) {
    __shared__ uint32_t s_last;
    moe4_input_body<bf16_router>(x, router, shared_router, logits, xq, T, h_act8, tl, d_expect);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t last = atomicAdd(&g_moe4_plan_cnt, 1u) == gridDim.x*gridDim.y - 1;
        if (last) {
            g_moe4_plan_cnt = 0;
        }
        s_last = last;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();
    moe4_plan_body(logits, ids, routing, masks, T, addr, pa);
}

// Citron's single decode (qwen4_ffn_reuse_gate: load_quant_block once, quant_dot per token): a lane's part of a weight
// block (the 32 values one q8_1 block of the activation meets) decoded once into bytes and its integer scales, then a dot
// per token. Same integer arithmetic as the vec_dot_*_q8_1 it splits (vecdotq.cuh), so the same bits.
struct moe4_dec {
    int   g[8];
    int   ls0, ls1;
    float d;
};

template <ggml_type type> struct moe4_has_dec { static constexpr bool value = false; };
#if defined(GGML_USE_HIP)
template <> struct moe4_has_dec<GGML_TYPE_IQ2_XXS> { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ2_XS>  { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ2_S>   { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ3_XXS> { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ1_M>   { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ3_K>   { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ3_KS>  { static constexpr bool value = true; };
#endif
template <> struct moe4_has_dec<GGML_TYPE_Q8_0>    { static constexpr bool value = true; };
// all targets (22 Dec.: on CUDA the gate decoded IQ3_S and IQ4_XS again for every token, UD-Q3_K_XL's gate / up on the 3090;
// the idea of decoding once for several tokens also in Basalt, github.com/jesusgulfo/basalt, MIT)
template <> struct moe4_has_dec<GGML_TYPE_IQ3_S>   { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ4_XS>  { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_KF4>     { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ4_K>   { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ5_K>   { static constexpr bool value = true; };
template <> struct moe4_has_dec<GGML_TYPE_IQ6_K>   { static constexpr bool value = true; };

template <ggml_type type>
static __device__ __forceinline__ void moe4_decode(const void * __restrict__ vbq, const int kbx, const int iqs, moe4_dec & o) {
#if defined(GGML_USE_HIP)
    if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs * b = (const block_iq2_xxs *) vbq + kbx;
        const int q2 = get_int_b2(b->qs, iqs);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(b->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 gp = ((const uint2 *) iq2xxs_grid)[aux8[k0/2]];
            const uint32_t s8 = ggml_cuda_ksigns8(aux32 >> (7*k0/2));
            o.g[k0 + 0] = ggml_cuda_neg_bytes(gp.x, s8);
            o.g[k0 + 1] = ggml_cuda_neg_bytes(gp.y, s8 >> 4);
        }
        o.ls0 = aux32 >> 27 | 1;
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs * b = (const block_iq2_xs *) vbq + kbx;
        const int2 qp = make_int2(get_int_b2(b->qs, iqs + 0), get_int_b2(b->qs, iqs + 1));
        const uint16_t * q2 = (const uint16_t *) &qp;
        o.ls0 = b->scales[iqs/2] & 0x0F;
        o.ls1 = b->scales[iqs/2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 gp = ((const uint2 *) iq2xs_grid)[q2[l0/2] & 0x1FF];
            const uint32_t s8 = ggml_cuda_ksigns8(q2[l0/2] >> 9);
            o.g[l0 + 0] = ggml_cuda_neg_bytes(gp.x, s8);
            o.g[l0 + 1] = ggml_cuda_neg_bytes(gp.y, s8 >> 4);
        }
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const block_iq2_s * b = (const block_iq2_s *) vbq + kbx;
        const int qsp = get_int_b2(b->qs, iqs/2);
        const uint8_t * qs = (const uint8_t *) &qsp;
        const int qh = b->qh[iqs/2];
        const int sp = get_int_b2(b->qs, QK_K/32 + iqs/2);
        const uint8_t * s8 = (const uint8_t *) &sp;
        o.ls0 = b->scales[iqs/2] & 0x0F;
        o.ls1 = b->scales[iqs/2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int * gp = (const int *) (iq2s_grid + (qs[l0/2] | ((qh << (8 - l0)) & 0x300)));
            const uint32_t sb = s8[l0/2];
            o.g[l0 + 0] = ggml_cuda_neg_bytes(gp[0], sb & 0x0F);
            o.g[l0 + 1] = ggml_cuda_neg_bytes(gp[1], sb >> 4);
        }
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs * b = (const block_iq3_xxs *) vbq + kbx;
        const int2 qp = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint8_t * q3 = (const uint8_t *) &qp;
        const uint32_t aux32 = get_int_b2(b->qs, QK_K/16 + iqs/2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t s8 = ggml_cuda_ksigns8(aux32 >> (7*l0/2));
            o.g[l0 + 0] = ggml_cuda_neg_bytes(iq3xxs_grid[q3[l0 + 0]], s8);
            o.g[l0 + 1] = ggml_cuda_neg_bytes(iq3xxs_grid[q3[l0 + 1]], s8 >> 4);
        }
        o.ls0 = aux32 >> 28;
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        // iqs: the group of 32 values (vdr 1); as MMQ's tiles (mmq-load-tiles.cuh): the int8 value 8 g +- 1 (exact), the
        // scale d (2s + 1) / 8 per 16 values: an integer sum per 16, no sum of the activation for the shift
        const block_iq1_m * b = (const block_iq1_m *) vbq + kbx;
        const int qsp = get_int_b2(b->qs, iqs);
        const uint8_t * qs = (const uint8_t *) &qsp;
        const int qh = b->qh[2*iqs + 0] | (b->qh[2*iqs + 1] << 8);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int h    = qh >> (4*l);
            const int grid = iq1s_grid_gpu[qs[l] | ((h & 0x07) << 8)];
            const int off  = (h & 0x08) ? 0x09090909 : 0x07070707;
            o.g[2*l + 0] = __vsub4(((grid >> 0) & 0x0F0F0F0F) << 3, off);
            o.g[2*l + 1] = __vsub4(((grid >> 4) & 0x0F0F0F0F) << 3, off);
        }
        const uint16_t * sc = (const uint16_t *) b->scales;
        const int tmp = sc[iqs/2] >> (6*(iqs % 2));
        o.ls0 = 2*((tmp >> 0) & 7) + 1;
        o.ls1 = 2*((tmp >> 3) & 7) + 1;
        const int d16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        o.d = __half2float(__ushort_as_half((unsigned short) d16)) * 0.125f;
    } else if constexpr (type == GGML_TYPE_IQ3_K || type == GGML_TYPE_IQ3_KS) {
        // vec_dot_iq3_k(s)_q8_1: 8 weights in each of the 4 blocks of 32 of a half: g[b], g[4 + b] the two words of block b,
        // ls0 the 4 scales, a signed byte each
        const int iq = iqs/4, ib128 = iq/4, il8 = iq%4;
        uint32_t w[2], h[2], grid, sc;
        if constexpr (type == GGML_TYPE_IQ3_KS) {
            const iq3_ks_words v = iq3_ks_load(vbq, kbx, iqs);
            const uint32_t extra = (v.head.x >> 16) >> 4*ib128;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                w[i] = v.ql[i];
                h[i] = (uint32_t) v.qh[i] >> 4*ib128;
            }
            grid = extra >> 8;
            sc = ((v.head.y >> 4*ib128) & 0x0f0f0f0f) | ((((extra & 0x0f) * 0x00204081) & 0x01010101) << 4);
            sc = ((sc | 0x80808080u) - 0x10101010u) ^ 0x80808080u;   // - 16 in each byte
            o.d = __half2float(__ushort_as_half((unsigned short) (v.head.x & 0xffff)));
        } else {
            const block_iq3_k * b = (const block_iq3_k *) vbq + kbx;
            const uint16_t * ql = (const uint16_t *) b->qs + 16*ib128 + 4*il8;
            const uint16_t * qh = (const uint16_t *) b->qh + 4*il8;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                w[i] = ql[2*i + 0] | ((uint32_t) ql[2*i + 1] << 16);
                h[i] = (qh[2*i + 0] | ((uint32_t) qh[2*i + 1] << 16)) >> 4*ib128;
            }
            const uint32_t ex = b->extra >> (8*ib128 + il8/2), sh = b->scales_h >> (8*ib128 + il8/2);
            grid = (ex & 1) | ((ex >> 1) & 2) | ((ex >> 2) & 4) | ((ex >> 3) & 8);
            const uint16_t * sl = (const uint16_t *) b->scales_l + 2*ib128;
            const uint32_t m = ((((sl[0] | ((uint32_t) sl[1] << 16)) >> 4*(il8/2)) & 0x0f0f0f0f) << 1) | 0x01010101;
            const uint32_t neg = ((sh & 1) | ((sh & 4) << 6) | ((sh & 0x10) << 12) | ((sh & 0x40) << 18)) * 0xFF;
            sc = (m ^ neg) + (neg & 0x01010101);   // the sign in each byte (odd magnitudes: no carry)
            o.d = __half2float(b->d);
        }
        const uint32_t * tab = (const uint32_t *) iq3nl_values;
        const uint32_t t0 = tab[0], t1 = tab[1], t2 = tab[2], t3 = tab[3];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const bool g = (grid >> k) & 1;
            const uint32_t lo = g ? t2 : t0, hi = g ? t3 : t1;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                // IQ3_K: bit k of each nibble too (its vec_dot reads qh from bit 4 down with hshift 4*(1 - ib128))
                const uint32_t idx = ((w[i] >> 2*k) & 0x03030303) | (((h[i] >> k) & 0x01010101) << 2);
                o.g[4*i + k] = ggml_cuda_perm8(hi, lo, idx);
            }
        }
        o.ls0 = (int) sc;
    } else
#endif
    if constexpr (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * b = (const block_iq3_s *) vbq + kbx;
        const int qh = b->qh[iqs/2];
        const uint32_t lo = get_int_b2(b->qs, iqs + 0);
        const uint32_t hi = get_int_b2(b->qs, iqs + 1);
        const uint32_t signs = get_int_b2(b->signs, iqs/2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t pair = ((j < 2 ? lo : hi) >> (16*(j % 2))) & 0xFFFF;
            o.g[2*j + 0] = ggml_cuda_neg_bytes(iq3s_grid[(pair & 0xFF) | (((qh >> (2*j))     & 1) << 8)], (signs >> (8*j))     & 0xF);
            o.g[2*j + 1] = ggml_cuda_neg_bytes(iq3s_grid[(pair >> 8)   | (((qh >> (2*j + 1)) & 1) << 8)], (signs >> (8*j + 4)) & 0xF);
        }
        o.ls0 = 1 + 2*((b->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_KF4) {
        const block_kf4 * b = (const block_kf4 *) vbq + kbx;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16(get_int_b2(b->qs, iqs + j), kvalues_kf4);
            o.g[j] = v.x;
            o.g[4 + j] = v.y;
        }
        o.ls0 = 1;
        o.d = __half2float(b->d)*KF4_I8_SCALE;
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        // vec_dot_iq4_xs_q8_1's values: g[j] meets the activation's int j, g[4 + j] its int j + 4 (moe4_ddot)
        const block_iq4_xs * b = (const block_iq4_xs *) vbq + kbx;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16(get_int_b4(b->qs, iqs + j), kvalues_iq4nl);
            o.g[j] = v.x;
            o.g[4 + j] = v.y;
        }
        o.ls0 = (((b->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((b->scales_h >> (iqs/2)) & 0x03) << 4)) - 32;
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ4_K) {
        // iq4_k, iq5_k, iq6_k: iqs = 4 ib32 (vdr 4), the block of 32 as vec_dot_iq*_k_q8_1: its two halves of 16 (g[0..3],
        // g[4..7]) with their own grid (extra) and scale (ls0, ls1)
        const block_iq4_k * b = (const block_iq4_k *) vbq + kbx;
        const int ib32 = iqs/4;
        const int extra = b->extra >> (2*ib32);
        const int8_t * values1 = iq4k_values + ((extra & 1) << 4);
        const int8_t * values2 = iq4k_values + ((extra & 2) << 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t aux = get_int_b4(b->qs, iqs + j);
            o.g[j + 0] = iqk_lookup16(aux & 0x0f0f0f0f, values1);
            o.g[j + 4] = iqk_lookup16((aux >> 4) & 0x0f0f0f0f, values2);
        }
        const int sh = b->scales_h[ib32/2] >> 4*(ib32%2);
        o.ls0 = ((b->scales_l[ib32] & 0xf) | ((sh << 4) & 0x30)) - 32;
        o.ls1 = ((b->scales_l[ib32] >>  4) | ((sh << 2) & 0x30)) - 32;
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ5_K) {
        const block_iq5_k * b = (const block_iq5_k *) vbq + kbx;
        const int ib32 = iqs/4;
        const int ib64 = ib32/2, hi = ib32%2;
        const int extra = b->extra >> (2*ib32);
        const int8_t * values1 = iq5nl_values + ((extra & 1) << 5);
        const int8_t * values2 = iq5nl_values + ((extra & 2) << 4);
        const int * qs = (const int *) (b->qs + 32*ib64);
        const int * qh = (const int *) (b->qh + 32*(ib64/4));
        const int hshift = 2*(ib64%4) + hi;
#if defined(GGML_USE_HIP)
        // one grid for all the threads (scalar loads) + 2 per byte for the shifted one (7900 XT, 3 rows, a pass: 508 -> 479 us)
        GGML_UNUSED(values1); GGML_UNUSED(values2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t idx = (((uint32_t) qs[j] >> 4*hi) & 0x0f0f0f0f) | ((((uint32_t) qh[j] >> hshift) & 0x01010101) << 4);
            o.g[j] = ggml_cuda_add_bytes(ggml_cuda_lookup_n<32>((int) idx, iq5nl_values), ((extra >> (j/4)) & 1) * 0x02020202);
        }
#else
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t * values = j < 4 ? values1 : values2;
            const uint32_t q = ((uint32_t) qs[j] >> 4*hi) & 0x0f0f0f0f;
            const uint32_t m = (((uint32_t) qh[j] >> hshift) & 0x01010101) * 0xff;
            o.g[j] = (int) ((iqk_lookup16(q, values + 16) & m) | (iqk_lookup16(q, values) & ~m));
        }
#endif // defined(GGML_USE_HIP)
        const int ib = 2*ib32;
        o.ls0 = (((b->scales_l[ib32]     ) & 0xf) | (((b->scales_h[ib/4] >> 2*((ib+0)%4)) & 3) << 4)) - 32;
        o.ls1 = (((b->scales_l[ib32] >> 4) & 0xf) | (((b->scales_h[ib/4] >> 2*((ib+1)%4)) & 3) << 4)) - 32;
        o.d = __half2float(b->d);
    } else if constexpr (type == GGML_TYPE_IQ6_K) {
        const block_iq6_k * b = (const block_iq6_k *) vbq + kbx;
        const int ib32 = iqs/4;
        const int ib64 = ib32/2, hi = ib32%2;
        const int extra = b->extra >> (2*ib32);
        const int8_t * values1 = iq6nl_values + ((extra & 1) << 6);
        const int8_t * values2 = iq6nl_values + ((extra & 2) << 5);
        const int * qs = (const int *) (b->qs + 32*ib64);
        const int * qh = (const int *) (b->qh + 32*(ib64/2));
        const int hshift = 4*(ib64%2) + 2*hi;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t * values = j < 4 ? values1 : values2;
            const uint32_t q  = ((uint32_t) qs[j] >> 4*hi) & 0x0f0f0f0f;
            const uint32_t h  = ((uint32_t) qh[j] >> hshift);
            const uint32_t m0 = (h & 0x01010101) * 0xff;
            const uint32_t m1 = ((h >> 1) & 0x01010101) * 0xff;
            const uint32_t v01 = (iqk_lookup16(q, values + 16) & m0) | (iqk_lookup16(q, values +  0) & ~m0);
            const uint32_t v23 = (iqk_lookup16(q, values + 48) & m0) | (iqk_lookup16(q, values + 32) & ~m0);
            o.g[j] = (int) ((v23 & m1) | (v01 & ~m1));
        }
        o.ls0 = b->scales[2*ib32 + 0];
        o.ls1 = b->scales[2*ib32 + 1];
        o.d = __half2float(b->d);
    }
    if constexpr (type == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) vbq + kbx;
        o.g[0] = get_int_b2(b->qs, iqs + 0);
        o.g[1] = get_int_b2(b->qs, iqs + 1);
        o.d = __half2float(b->d);
    }
}

// the decoded part times one token's activation: y the q8_1 blocks of the weight block (y[kby] of vec_dot)
template <ggml_type type>
static __device__ __forceinline__ float moe4_ddot(const moe4_dec & o, const block_q8_1 * __restrict__ y, const int iqs) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        int sumi = ggml_cuda_dp4a(o.g[0], get_int_b4(y->qs, iqs + 0), 0);
        sumi = ggml_cuda_dp4a(o.g[1], get_int_b4(y->qs, iqs + 1), sumi);
        return o.d * __low2float(y->ds) * sumi;
    } else if constexpr (type == GGML_TYPE_IQ3_K || type == GGML_TYPE_IQ3_KS) {
        const int iq = iqs/4, ib128 = iq/4, il8 = iq%4;
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const block_q8_1 * yb = y + 4*ib128 + b;
            int2 q;
            __builtin_memcpy(&q, (const int *) yb->qs + 2*il8, sizeof(q));
            const int sumi = ggml_cuda_dp4a(o.g[4 + b], q.y, ggml_cuda_dp4a(o.g[b], q.x, 0));
            s += __low2float(yb->ds) * (float) __mul24((int) (int8_t) (o.ls0 >> 8*b), sumi);
        }
        return o.d * s;
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        const block_q8_1 * yb = y + iqs;
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            s0 = ggml_cuda_dp4a(o.g[k],     get_int_b4(yb->qs, k),     s0);
            s1 = ggml_cuda_dp4a(o.g[4 + k], get_int_b4(yb->qs, 4 + k), s1);
        }
        return o.d * __low2float(yb->ds) * (s0*o.ls0 + s1*o.ls1);
    } else if constexpr (type == GGML_TYPE_IQ4_K || type == GGML_TYPE_IQ5_K || type == GGML_TYPE_IQ6_K) {
        const int * q8 = (const int *) y[iqs/4].qs;
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            s0 = ggml_cuda_dp4a(o.g[k],     q8[k],     s0);
            s1 = ggml_cuda_dp4a(o.g[4 + k], q8[4 + k], s1);
        }
        return o.d * __low2float(y[iqs/4].ds) * (o.ls0*s0 + o.ls1*s1);
    } else {
        const block_q8_1 * yb = y + (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_KF4 ? iqs/4 : iqs/2);
        int u[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            u[k] = get_int_b4(yb->qs, k);
        }
        int sumi;
        if constexpr (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s0 = ggml_cuda_dp4a(o.g[k], u[k], s0);
                s1 = ggml_cuda_dp4a(o.g[4 + k], u[4 + k], s1);
            }
            sumi = (__mul24(s0, o.ls0) + __mul24(s1, o.ls1) + (s0 + s1)/2)/4;
        } else {
            sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                sumi = ggml_cuda_dp4a(o.g[k], u[k], sumi);
            }
            if constexpr (type == GGML_TYPE_IQ2_XXS) {
                sumi = sumi * o.ls0 / 8;
            } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
                sumi = (o.ls0*sumi + sumi/2)/2;
            } else {
                sumi *= o.ls0;
            }
        }
        return o.d * __low2float(yb->ds) * sumi;
    }
}

template <ggml_type type, bool preload>
static __device__ __forceinline__ void moe4_project(const char * gate, const char * up, const int row, const int local_row,
        const int lane, const uint32_t mask, const block_q8_1 * __restrict__ xq, float * act) {
    constexpr int bpr = MOE4_EMB / ggml_cuda_type_traits<type>::qk;
    if constexpr (preload && mmvq_kdec_type(type)) {
        // K-quants (21 Dec.): each weight block of the lane decoded once (mmvq_kdec_load, vec_dot's lane mapping, as k32's
        // kdec form), then a dot per token of the mask; GGML_CUDA_MOE4_PRELOAD=0: the generic dot product per token
        constexpr int qk = ggml_cuda_type_traits<type>::qk, qi = ggml_cuda_type_traits<type>::qi, vdr = get_vdr_mmvq(type);
        constexpr int lpb = qi/vdr, bpi = 32/lpb;
        float g[8], u[8];
#pragma unroll
        for (int t = 0; t < 8; t++) {
            g[t] = 0.0f; u[t] = 0.0f;
        }
        for (int kbx = lane/lpb; kbx < bpr; kbx += bpi) {
            const int iqs = vdr*(lane % lpb), kby = kbx*(qk/QK8_1);
            mmvq_kdec dg, du;
            mmvq_kdec_load<type>(gate, row*bpr + kbx, iqs, dg);
            mmvq_kdec_load<type>(up,   row*bpr + kbx, iqs, du);
#pragma unroll
            for (int t = 0; t < 8; t++) {
                if ((mask >> (4*t)) & 15) {
                    const block_q8_1 * y = xq + t*(MOE4_EMB/32) + kby;
                    g[t] += mmvq_kdec_dot<type>(dg, y, iqs);
                    u[t] += mmvq_kdec_dot<type>(du, y, iqs);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if ((mask >> (4*t)) & 15) {
                const float gs = warp_reduce_sum<32>(g[t]);
                const float us = warp_reduce_sum<32>(u[t]);
                if (lane == 0) {
                    act[32*t + local_row] = gs / (1.0f + expf(-gs)) * us;
                }
            }
        }
        return;
    } else if constexpr (moe4_has_dec<type>::value && (type != GGML_TYPE_IQ1_M || preload) &&
#if defined(GGML_USE_HIP)
            true) {
#else
            // CUDA's IQ3_S / IQ4_XS (22 Dec.): the generic dot product per token without the preload (MOE4_CHECK's reference)
            (preload || (type != GGML_TYPE_IQ3_S && type != GGML_TYPE_IQ4_XS && type != GGML_TYPE_KF4))) {
#endif // defined(GGML_USE_HIP)
        // each weight block decoded once for every token of the mask (Citron's reuse)
        constexpr int qk = ggml_cuda_type_traits<type>::qk, qi = ggml_cuda_type_traits<type>::qi, vdr = get_vdr_mmvq(type);
        constexpr int lpb = qi/vdr, bpi = 32/lpb;
        float g[8], u[8];
#pragma unroll
        for (int t = 0; t < 8; t++) {
            g[t] = 0.0f; u[t] = 0.0f;
        }
        // TEST (16 Dec.), GGML_CUDA_MOE4_PRELOAD (default 1): Citron's qwen4_ffn_reuse_gate: every weight block of the
        // lane (gate and up, 2 trips of the K loop at most) decoded first, then one token at a time its dot products, its
        // warp reduction and its activation: no accumulator per token held across the weights (Citron 96 VGPRs, 16 waves
        // a SIMD; the accumulating form 153); same additions in the same order per token
        constexpr int nit = bpr / bpi;
        if constexpr (preload && bpr % bpi == 0 && nit <= (type == GGML_TYPE_Q8_0 ? MOE4_EMB/256 : 2)) {
            const int iqs = vdr*(lane % lpb);
            moe4_dec dg[nit], du[nit];
#pragma unroll
            for (int it = 0; it < nit; it++) {
                const int kbx = lane/lpb + it*bpi;
                moe4_decode<type>(gate, row*bpr + kbx, iqs, dg[it]);
                moe4_decode<type>(up,   row*bpr + kbx, iqs, du[it]);
            }
            uint32_t mk = mask;
            while (mk != 0) {
                const int t = (__ffs(mk) - 1) / 4;
                mk &= ~(15u << (4*t));
                float gs = 0.0f, us = 0.0f;
#pragma unroll
                for (int it = 0; it < nit; it++) {
                    const block_q8_1 * y = xq + t*(MOE4_EMB/32) + (lane/lpb + it*bpi)*(qk/QK8_1);
                    gs += moe4_ddot<type>(dg[it], y, iqs);
                    us += moe4_ddot<type>(du[it], y, iqs);
                }
                gs = warp_reduce_sum<32>(gs);
                us = warp_reduce_sum<32>(us);
                if (lane == 0) {
                    act[32*t + local_row] = gs / (1.0f + expf(-gs)) * us;
                }
            }
            return;
        } else {   // (the else: the preloaded form's instances carry no code for this one)
        for (int kbx = lane/lpb; kbx < bpr; kbx += bpi) {
            const int iqs = vdr*(lane % lpb), kby = kbx*(qk/QK8_1);
            moe4_dec dg, du;
            moe4_decode<type>(gate, row*bpr + kbx, iqs, dg);
            moe4_decode<type>(up,   row*bpr + kbx, iqs, du);
#pragma unroll
            for (int t = 0; t < 8; t++) {
                if ((mask >> (4*t)) & 15) {
                    const block_q8_1 * y = xq + t*(MOE4_EMB/32) + kby;
                    g[t] += moe4_ddot<type>(dg, y, iqs);
                    u[t] += moe4_ddot<type>(du, y, iqs);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if ((mask >> (4*t)) & 15) {
                const float gs = warp_reduce_sum<32>(g[t]);
                const float us = warp_reduce_sum<32>(u[t]);
                if (lane == 0) {
                    act[32*t + local_row] = gs / (1.0f + expf(-gs)) * us;
                }
            }
        }
        return;
        }
    } else {
#pragma unroll
    for (int t = 0; t < 8; t++) {
        if ((mask >> (4*t)) & 15) {
            float g = moe4_dot<type, 32>(gate, row, bpr, xq + t*(MOE4_EMB/32), lane);
            float u = moe4_dot<type, 32>(up,   row, bpr, xq + t*(MOE4_EMB/32), lane);
            g = warp_reduce_sum<32>(g);
            u = warp_reduce_sum<32>(u);
            if (lane == 0) {
                act[32*t + local_row] = g / (1.0f + expf(-g)) * u;
            }
        }
    }
    }
}

// grid (9 * 16, T), 512 threads: block (slot, 32-row chunk) of its owner token; 16 waves, 2 rows each, for every token of the mask
// nosh: the launch has no shared expert's slot (it is in the plan's launch, grid (8 * 16, T)): the instance without its
// code. On NVIDIA the instance with it takes 81 - 103 registers whatever the routed experts' type, so one block of 512
// threads a SM where 64 registers allow two; without it <= 64 (RTX 3090, sm_86, EIATTR_REGCOUNT). Same bits.
template <ggml_type gtype, bool preload, bool spre = false, bool nosh = false>
static __global__ void __launch_bounds__(512) k_moe4_gate(const block_q8_1 * __restrict__ xq, const uint64_t * __restrict__ addr,
        const uint32_t * __restrict__ masks, const char * __restrict__ sgate, const char * __restrict__ sup, block_q8_1 * __restrict__ mid,
        volatile unsigned long long * tl, const uint32_t * d_expect, const int tl_i) {
    const int owner = blockIdx.y, slot = blockIdx.x / (MOE4_FF/32), chunk = blockIdx.x % (MOE4_FF/32);
    if (tl && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + tl_i] = moe4_clock();
    }
    const uint32_t mask = masks[owner*(MOE4_USED + 1) + slot];
    if (mask == 0) {
        return;
    }
    __shared__ float act[8*32];
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int j = wave; j < 32; j += 16) {
        const int row = 32*chunk + j;
        if constexpr (nosh) {
            const uint64_t * a = addr + 3*(owner*MOE4_USED + slot);
            moe4_project<gtype, preload>((const char *) a[0], (const char *) a[1], row, j, lane, mask, xq, act);
        } else {
            if (slot == MOE4_USED) {
                // the shared Q8_0 expert preloaded too (8 trips of the K loop; TEST 16 Dec., GGML_CUDA_MOE4_SPRE)
                moe4_project<GGML_TYPE_Q8_0, spre>(sgate, sup, row, j, lane, mask, xq, act);
            } else {
                const uint64_t * a = addr + 3*(owner*MOE4_USED + slot);
                moe4_project<gtype, preload>((const char *) a[0], (const char *) a[1], row, j, lane, mask, xq, act);
            }
        }
    }
    __syncthreads();
    const int t = threadIdx.x / 32;
    if (t < 8) {
        const uint32_t digit = (mask >> (4*t)) & 15;
        if (digit != 0) {
            moe4_q8(act[threadIdx.x], mid + ((MOE4_USED + 1)*t + digit - 1)*(MOE4_FF/32) + chunk, lane);
        }
    }
}

// a 16-lane row's sum (GGML_CUDA_MOE4_DPP16, default 1): DPP row_xmask on RDNA, in warp_reduce_sum<16>'s order (8, 4, 2,
// 1: same bits), instead of its ds_bpermute; 16 Dec.: the down at T = 5 on served routings 26.6 -> 24.6 us at the bench
// (Citron's verify down, ACO: 22.0)
template <bool dpp>
static __device__ __forceinline__ float moe4_sum16(float v) {
#if defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4))
    if constexpr (dpp) {
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + 8, 0xf, 0xf, false));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + 4, 0xf, 0xf, false));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + 2, 0xf, 0xf, false));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + 1, 0xf, 0xf, false));
        return v;
    }
#endif // defined(GGML_USE_HIP) && (defined(RDNA2) || defined(RDNA3) || defined(RDNA4))
    return warp_reduce_sum<16>(v);
}

// grid (2048 / 8, T), 128 threads: 8 rows of 16 lanes, each row over the 8 experts of its token in order then the shared one;
// blocks ordered one range of rows for every token before the next (Citron's VERIFY_POSITIONS)
template <ggml_type dtype, bool dpp = false>
static __global__ void __launch_bounds__(128) k_moe4_down(const block_q8_1 * __restrict__ mid, const uint64_t * __restrict__ addr,
        const float * __restrict__ routing, const float * __restrict__ logits, const char * __restrict__ sdown, float * __restrict__ out,
        const volatile float * h_res, const volatile uint32_t * h_flag, const uint32_t * d_expect,
        const int32_t * __restrict__ ids, const uint8_t * fp, unsigned int * fp_bad, const uint32_t hslot,
        volatile unsigned long long * tl, const bool late_merge) {
    const int job = blockIdx.y*gridDim.x + blockIdx.x;
    const int t = job % gridDim.y, tile = job / gridDim.y;
    const int row = tile*8 + threadIdx.x/16, l16 = threadIdx.x % 16;
    constexpr int bpr = MOE4_FF / ggml_cuda_type_traits<dtype>::qk;
    if (tl && job == 0 && threadIdx.x == 0) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 14] = moe4_clock();
    }
    if (tl && threadIdx.x == 0 && blockIdx.x == gridDim.x - 1 && blockIdx.y == gridDim.y - 1) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 9] = moe4_clock();   // DIAGNOSTIC: the last dispatched block's start
    }
    float vr[MOE4_USED];
    bool cpu = false;
#pragma unroll
    for (int slot = 0; slot < MOE4_USED; slot++) {
        const char * w = (const char *) addr[3*(t*MOE4_USED + slot) + 2];
        vr[slot] = 0.0f;
        if (w) {
            float v = moe4_dot<dtype, 16>(w, row, bpr, mid + ((MOE4_USED + 1)*t + slot)*(MOE4_FF/32), l16);
            vr[slot] = moe4_sum16<dpp>(v);
        } else {
            cpu = true;
        }
    }
    if (cpu && !late_merge) {   // the rows the host computed (uniform in the block: one token), once it has written them
        if (threadIdx.x == 0) {
            const uint32_t expect = *d_expect;
            volatile unsigned long long * tle = tl ? tl + (expect % MOE4_TL_RING)*MOE4_TL_W : nullptr;
            if (tle && tle[4] == 0) {
                tle[4] = moe4_clock();   // the merge reached (the first waiting block)
            }
            while ((int32_t) (*h_flag - expect) < 0) {
                ggml_cuda_poll_pause();
            }
            __threadfence_system();
            if (tle && tle[2] == 0) {
                tle[2] = moe4_clock();   // the CPU rows' flag seen (the first waiting block to see it)
            }
        }
        __syncthreads();
#pragma unroll
        for (int slot = 0; slot < MOE4_USED; slot++) {
            if (!addr[3*(t*MOE4_USED + slot) + 2]) {
                vr[slot] = h_res[(size_t) (t*MOE4_USED + slot)*MOE4_EMB + row];
            }
        }
    }
    float routed = 0.0f;
#pragma unroll
    for (int slot = 0; slot < MOE4_USED; slot++) {
        routed += vr[slot]*routing[t*MOE4_USED + slot];
    }
    if (fp && tile == 0 && threadIdx.x < 2*MOE4_USED) {   // DIAGNOSTIC: the weights read were the expert's, after the read
        const int slot = threadIdx.x / 2, part = threadIdx.x % 2;
        const uint64_t w = addr[3*(t*MOE4_USED + slot) + 2*part];
        if (w) {
            const uint8_t * ref = fp + ((size_t) ids[t*MOE4_USED + slot]*2 + part)*64;
            bool same = true;
            for (int b = 0; b < 64; b++) {
                same = same && ((const volatile uint8_t *) w)[b] == ref[b];
            }
            if (!same) {
                atomicAdd_system(fp_bad, 1u);
                atomicAdd_system(fp_bad + 1 + min(hslot, 61u), 1u);   // per hosted layer
            }
        }
    }
    float v = moe4_dot<GGML_TYPE_Q8_0, 16, MOE4_FF/32>(sdown, row, MOE4_FF/32, mid + ((MOE4_USED + 1)*t + MOE4_USED)*(MOE4_FF/32), l16);
    v = moe4_sum16<dpp>(v);
    if (l16 == 0) {
        const float g = 1.0f / (1.0f + expf(-logits[t*(MOE4_NEXP + 1) + MOE4_NEXP]));
        out[(size_t) t*MOE4_EMB + row] = routed + g*v;
    }
    if (tl && threadIdx.x == 0 && job == gridDim.x*gridDim.y - 1) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 8] = moe4_clock();   // the last block's end, roughly
    }
}

// k_moe4_down without the wait for the host's rows (k_moe4_merge adds them), the timeline and the read check
// (GGML_CUDA_MOE4_DOWN_PLAIN, default 2): less code to fetch cold between two layers (k_moe4_down 14.6 KiB). rolled: the
// experts' loop not unrolled (one dot's code instead of 8), the routed sum in the same order
template <ggml_type dtype, bool dpp, bool rolled>
static __global__ void __launch_bounds__(128) k_moe4_down_plain(const block_q8_1 * __restrict__ mid, const uint64_t * __restrict__ addr,
        const float * __restrict__ routing, const float * __restrict__ logits, const char * __restrict__ sdown, float * __restrict__ out) {
    const int job = blockIdx.y*gridDim.x + blockIdx.x;
    const int t = job % gridDim.y, tile = job / gridDim.y;
    const int row = tile*8 + threadIdx.x/16, l16 = threadIdx.x % 16;
    constexpr int bpr = MOE4_FF / ggml_cuda_type_traits<dtype>::qk;
    float routed = 0.0f;
    if constexpr (rolled) {
#pragma unroll 1
        for (int slot = 0; slot < MOE4_USED; slot++) {
            const char * w = (const char *) addr[3*(t*MOE4_USED + slot) + 2];
            float vr = 0.0f;
            if (w) {
                vr = moe4_sum16<dpp>(moe4_dot<dtype, 16>(w, row, bpr, mid + ((MOE4_USED + 1)*t + slot)*(MOE4_FF/32), l16));
            }
            routed += vr*routing[t*MOE4_USED + slot];
        }
    } else {
        float vr[MOE4_USED];
#pragma unroll
        for (int slot = 0; slot < MOE4_USED; slot++) {
            const char * w = (const char *) addr[3*(t*MOE4_USED + slot) + 2];
            vr[slot] = 0.0f;
            if (w) {
                vr[slot] = moe4_sum16<dpp>(moe4_dot<dtype, 16>(w, row, bpr, mid + ((MOE4_USED + 1)*t + slot)*(MOE4_FF/32), l16));
            }
        }
#pragma unroll
        for (int slot = 0; slot < MOE4_USED; slot++) {
            routed += vr[slot]*routing[t*MOE4_USED + slot];
        }
    }
    float v = moe4_dot<GGML_TYPE_Q8_0, 16, MOE4_FF/32>(sdown, row, MOE4_FF/32, mid + ((MOE4_USED + 1)*t + MOE4_USED)*(MOE4_FF/32), l16);
    v = moe4_sum16<dpp>(v);
    if (l16 == 0) {
        const float g = 1.0f / (1.0f + expf(-logits[t*(MOE4_NEXP + 1) + MOE4_NEXP]));
        out[(size_t) t*MOE4_EMB + row] = routed + g*v;
    }
}

// the host's rows after the down kernel (GGML_CUDA_MOE4_MERGE, default): the down kernel computes the card's rows without
// waiting, then one block per 256 outputs of a token with CPU rows waits for them and adds them. Waiting in every block of
// the down kernel held the GPU: the blocks past what it keeps resident started after the flag only (15 Dec.: flag seen ->
// the down's end 75 us a layer under VRAM pressure)
static __global__ void __launch_bounds__(256) k_moe4_merge(const uint64_t * __restrict__ addr, const float * __restrict__ routing,
        float * __restrict__ out, const volatile float * h_res, const volatile uint32_t * h_flag, const uint32_t * d_expect,
        volatile unsigned long long * tl) {
    const int t = blockIdx.y, i = blockIdx.x*256 + threadIdx.x;
    uint32_t cpu = 0;
#pragma unroll
    for (int slot = 0; slot < MOE4_USED; slot++) {
        cpu |= addr[3*(t*MOE4_USED + slot) + 2] == 0 ? 1u << slot : 0u;
    }
    if (cpu == 0) {
        return;
    }
    if (threadIdx.x == 0) {
        const uint32_t expect = *d_expect;
        volatile unsigned long long * tle = tl ? tl + (expect % MOE4_TL_RING)*MOE4_TL_W : nullptr;
        if (tle && tle[4] == 0) {
            tle[4] = moe4_clock();
        }
        while ((int32_t) (*h_flag - expect) < 0) {
            ggml_cuda_poll_pause();
        }
        __threadfence_system();
        if (tle && tle[2] == 0) {
            tle[2] = moe4_clock();
        }
    }
    __syncthreads();
    if (i < MOE4_EMB) {
        float s = 0.0f;
#pragma unroll
        for (int slot = 0; slot < MOE4_USED; slot++) {
            if (cpu & (1u << slot)) {
                s += h_res[(size_t) (t*MOE4_USED + slot)*MOE4_EMB + i]*routing[t*MOE4_USED + slot];
            }
        }
        out[(size_t) t*MOE4_EMB + i] += s;
    }
}

// GGML_CUDA_MOE4_MERGE=2 (trial): one block a range of 8 rows for every token (grid MOE4_EMB/8, all resident: 256 blocks
// against 504 places on a 7900 XT), the host's rows awaited once per block after the card's rows of every token. With a
// block per (range, token), past one token the waiting blocks held every place and the rest of the down started after the
// flag (15 Dec.: 504 resident, 256 x T blocks; the last block started after the flag in 72 % of the layers)
template <ggml_type dtype>
static __global__ void __launch_bounds__(128) k_moe4_down_rows(const block_q8_1 * __restrict__ mid, const uint64_t * __restrict__ addr,
        const float * __restrict__ routing, const float * __restrict__ logits, const char * __restrict__ sdown, float * __restrict__ out,
        const volatile float * h_res, const volatile uint32_t * h_flag, const uint32_t * d_expect, const int T,
        const int32_t * __restrict__ ids, const uint8_t * fp, unsigned int * fp_bad, const uint32_t hslot,
        volatile unsigned long long * tl) {
    const int tile = blockIdx.x;
    const int row = tile*8 + threadIdx.x/16, l16 = threadIdx.x % 16;
    constexpr int bpr = MOE4_FF / ggml_cuda_type_traits<dtype>::qk;
    if (tl && tile == 0 && threadIdx.x == 0) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 14] = moe4_clock();
    }
    uint64_t cpu_all = 0;   // 8 bits a token: its slots the host computed
    for (int t = 0; t < T; t++) {
        float routed = 0.0f;
        uint32_t cpu = 0;
#pragma unroll
        for (int slot = 0; slot < MOE4_USED; slot++) {
            const char * w = (const char *) addr[3*(t*MOE4_USED + slot) + 2];
            if (w) {
                float v = moe4_dot<dtype, 16>(w, row, bpr, mid + ((MOE4_USED + 1)*t + slot)*(MOE4_FF/32), l16);
                routed += warp_reduce_sum<16>(v)*routing[t*MOE4_USED + slot];
            } else {
                cpu |= 1u << slot;
            }
        }
        cpu_all |= (uint64_t) cpu << (8*t);
        if (fp && tile == 0 && threadIdx.x < 2*MOE4_USED) {   // DIAGNOSTIC: the weights read were the expert's, after the read
            const int slot = threadIdx.x / 2, part = threadIdx.x % 2;
            const uint64_t w = addr[3*(t*MOE4_USED + slot) + 2*part];
            if (w) {
                const uint8_t * ref = fp + ((size_t) ids[t*MOE4_USED + slot]*2 + part)*64;
                bool same = true;
                for (int b = 0; b < 64; b++) {
                    same = same && ((const volatile uint8_t *) w)[b] == ref[b];
                }
                if (!same) {
                    atomicAdd_system(fp_bad, 1u);
                    atomicAdd_system(fp_bad + 1 + min(hslot, 61u), 1u);
                }
            }
        }
        float v = moe4_dot<GGML_TYPE_Q8_0, 16, MOE4_FF/32>(sdown, row, MOE4_FF/32, mid + ((MOE4_USED + 1)*t + MOE4_USED)*(MOE4_FF/32), l16);
        v = warp_reduce_sum<16>(v);
        if (l16 == 0) {
            const float g = 1.0f / (1.0f + expf(-logits[t*(MOE4_NEXP + 1) + MOE4_NEXP]));
            out[(size_t) t*MOE4_EMB + row] = routed + g*v;
        }
    }
    if (cpu_all != 0) {   // uniform in the block
        if (threadIdx.x == 0) {
            const uint32_t expect = *d_expect;
            volatile unsigned long long * tle = tl ? tl + (expect % MOE4_TL_RING)*MOE4_TL_W : nullptr;
            if (tle && tle[4] == 0) {
                tle[4] = moe4_clock();
            }
            while ((int32_t) (*h_flag - expect) < 0) {
                ggml_cuda_poll_pause();
            }
            __threadfence_system();
            if (tle && tle[2] == 0) {
                tle[2] = moe4_clock();
            }
        }
        __syncthreads();
        if (l16 == 0) {
            for (int t = 0; t < T; t++) {
                const uint32_t cpu = (uint32_t) (cpu_all >> (8*t)) & 0xFFu;
                if (cpu == 0) {
                    continue;
                }
                float s = 0.0f;
#pragma unroll
                for (int slot = 0; slot < MOE4_USED; slot++) {
                    if (cpu & (1u << slot)) {
                        s += h_res[(size_t) (t*MOE4_USED + slot)*MOE4_EMB + row]*routing[t*MOE4_USED + slot];
                    }
                }
                out[(size_t) t*MOE4_EMB + row] += s;
            }
        }
    }
    if (tl && threadIdx.x == 0 && tile == gridDim.x - 1) {
        tl[(*d_expect % MOE4_TL_RING)*MOE4_TL_W + 8] = moe4_clock();
    }
}

static bool moe4_supported(const ggml_type gu_type, const ggml_type down_type) {
    const auto in = [](const ggml_type t, std::initializer_list<ggml_type> l) { return std::find(l.begin(), l.end(), t) != l.end(); };
#define MOE4_T(tt) tt,
    // IQ1_M: gate / up only (ISTA's Qwen4 IQ3_XXS, layer 1), by the generic dot product
    return (in(gu_type, { MOE4_GU_TYPES(MOE4_T) }) || (MOE4_IQ1_M && gu_type == GGML_TYPE_IQ1_M)) && in(down_type, { MOE4_DOWN_TYPES(MOE4_T) });
#undef MOE4_T
}

// the guard's record (moe4_diag), allocated once, read after each synchronize of the backend (ggml_cuda_moe4_check)
static moe4_diag * g_moe4_diag = nullptr;

static void moe4_check() {
    const volatile moe4_diag * d = g_moe4_diag;
    if (d && d->magic == 0x4D4F4534u) {
        GGML_ABORT("MOE4: no expert for token %d at its pick %d, its router logits not finite (first: %g %g %g %g): a NaN "
                   "reached this layer's router (GGML_CUDA_MOE4=0 to compare)", d->t, d->k,
                   d->logit[0], d->logit[1], d->logit[2], d->logit[3]);
    }
}

static moe4_diag * ggml_cuda_moe4_diag() {
    static bool tried = false;
    if (!tried) {
        tried = true;
        void * p = nullptr;
        if (cudaHostAlloc(&p, sizeof(moe4_diag), cudaHostAllocMapped) == cudaSuccess) {
            memset(p, 0, sizeof(moe4_diag));
            g_moe4_diag = (moe4_diag *) p;
        } else {
            (void) cudaGetLastError();
        }
    }
    return g_moe4_diag;
}

static void ggml_cuda_moe4_run(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a, char * keep, bool legacy = false);

// SPLIT with the host's plan: the experts the host moved to the card (h_plan2: up, gate, down entry addresses of their
// rows, rows each; 0 elsewhere) are copied once flag reaches this layer's publication; their rows take those addresses,
// and masks2 lists them alone for a second gate pass (the resident rows' gate ran meanwhile)
// skip (GGML_CUDA_MOE4_SPLIT_SKIP, default 1): every row of the layer resident (no row without an address, so no CPU row,
// and the host moves only experts of the CPU rows): no wait for the host's decision, no moved expert, masks2 empty
static __global__ void __launch_bounds__(256) k_moe4_split(const int32_t * __restrict__ ids, const int T, uint64_t * addr,
        uint32_t * __restrict__ masks2, const volatile uint64_t * plan2, const volatile uint32_t * flag,
        const uint32_t * __restrict__ d_expect, volatile unsigned long long * tl, const int skip) {
    __shared__ uint32_t slots[MOE4_NEXP];
    __shared__ int absent;
#pragma unroll
    for (int i = 0; i < MOE4_NEXP; i += 256) {
        slots[i + threadIdx.x] = 0;
    }
    if (threadIdx.x == 0) {
        absent = 0;
    }
    __syncthreads();
    if (skip && threadIdx.x < T*MOE4_USED && addr[3*threadIdx.x + 0] == 0) {
        absent = 1;
    }
    __syncthreads();
    if (skip && !absent) {
        if (threadIdx.x < T*(MOE4_USED + 1)) {
            masks2[threadIdx.x] = 0;
        }
        return;
    }
    if (threadIdx.x == 0) {
        const uint32_t value = *d_expect;
        const unsigned long long t0 = tl ? moe4_clock() : 0;
        if (tl) {
            tl[(value % MOE4_TL_RING)*MOE4_TL_W + 12] = t0;
        }
        while ((int32_t) (*flag - value) < 0) {
            ggml_cuda_poll_pause();
        }
        __threadfence_system();
        if (tl) {
            tl[(value % MOE4_TL_RING)*MOE4_TL_W + 3] = moe4_clock() - t0;   // the wait for the moved experts
        }
    }
    __syncthreads();
    const int t = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t assigned = 0;
    if (t < T && lane < MOE4_USED) {
        const int rows = T*MOE4_USED, r = t*MOE4_USED + lane;
        assigned = (uint32_t) ids[r];
        const uint64_t g = plan2[rows + r];
        if (g != 0) {
            addr[3*r + 0] = g;
            addr[3*r + 1] = plan2[r];
            addr[3*r + 2] = plan2[2*rows + r];
            atomicOr(&slots[assigned], (uint32_t) (lane + 1) << (4*t));
        }
    }
    __syncthreads();
    if (t < T && lane <= MOE4_USED) {
        const uint32_t mask = lane == MOE4_USED ? 0u : slots[assigned];
        masks2[t*(MOE4_USED + 1) + lane] = mask != 0 && (__ffs(mask) - 1)/4 == t ? mask : 0;
    }
}

// TEMPORARY: GGML_CUDA_MOE4_CHECK=1 (with GGML_CUDA_DISABLE_GRAPHS=1): every block twice on separate scratch, each stage
// compared bit for bit
static void moe4_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a) {
    static const bool check = getenv("GGML_CUDA_MOE4_CHECK") && atoi(getenv("GGML_CUDA_MOE4_CHECK")) != 0;
    if (!check || a.table || a.hplan) {
        ggml_cuda_moe4_run(ctx, a, nullptr);
        return;
    }
    static long calls = 0, bad = 0;
    const size_t n = (size_t) 2 << 20;
    char * k1, * k2;
    CUDA_CHECK(cudaMalloc(&k1, n)); CUDA_CHECK(cudaMalloc(&k2, n));
    CUDA_CHECK(cudaMemset(k1, 0x7F, n)); CUDA_CHECK(cudaMemset(k2, 0x7F, n));
    // both read a private copy of the input (the output may take its memory: ggml-alloc sees it dead after the router)
    float * xc; CUDA_CHECK(cudaMalloc(&xc, (size_t) a.T*MOE4_EMB*sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(xc, a.x, (size_t) a.T*MOE4_EMB*sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
    static long alias = 0;
    alias += (const void *) a.out == (const void *) a.x;
    ggml_cuda_moe4_args a1 = a; a1.x = xc;
    ggml_cuda_moe4_args b = a1;
    float * o2; CUDA_CHECK(cudaMalloc(&o2, (size_t) a.T*MOE4_EMB*sizeof(float)));
    b.out = o2;
    static const bool legacy_ref = getenv("GGML_CUDA_MOE4_CHECK") && atoi(getenv("GGML_CUDA_MOE4_CHECK")) == 2;   // 2: against the old gate
    ggml_cuda_moe4_run(ctx, a1, k1);
    ggml_cuda_moe4_run(ctx, b, k2, legacy_ref);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    std::vector<char> h1(n), h2(n);
    CUDA_CHECK(cudaMemcpy(h1.data(), k1, n, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(h2.data(), k2, n, cudaMemcpyDeviceToHost));
    std::vector<float> f1((size_t) a.T*MOE4_EMB), f2(f1.size());
    CUDA_CHECK(cudaMemcpy(f1.data(), a.out, f1.size()*4, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(f2.data(), o2, f2.size()*4, cudaMemcpyDeviceToHost));
    const int T = a.T;
    const size_t sz[6] = { (size_t) T*(MOE4_NEXP + 1)*4, (size_t) T*(MOE4_EMB/32)*sizeof(block_q8_1), (size_t) T*MOE4_USED*4,
        (size_t) T*MOE4_USED*4, (size_t) T*(MOE4_USED + 1)*4, (size_t) T*(MOE4_USED + 1)*(MOE4_FF/32)*sizeof(block_q8_1) };
    const char * nm[6] = { "logits", "xq", "ids", "routing", "masks", "mid" };
    size_t off = 0;
    std::string diff;
    for (int k = 0; k < 6; k++) {
        if (memcmp(h1.data() + off, h2.data() + off, sz[k]) != 0) {
            size_t first = 0; while (h1[off + first] == h2[off + first]) first++;
            diff += std::string(" ") + nm[k] + "@" + std::to_string(first);
        }
        off += GGML_PAD(sz[k], 256);
    }
    if (memcmp(f1.data(), f2.data(), f1.size()*4) != 0) diff += " out";
    calls++;
    if (!diff.empty()) {
        bad++;
        if (bad <= 20) fprintf(stderr, "MOE4_CHECK T=%d types %d/%d differs:%s\n", T, (int) a.gu_type, (int) a.down_type, diff.c_str());
    }
    if (calls % 2000 == 0) fprintf(stderr, "MOE4_CHECK %ld calls, %ld differ, out on the input %ld\n", calls, bad, alias);
    CUDA_CHECK(cudaFree(xc));
    CUDA_CHECK(cudaFree(k1)); CUDA_CHECK(cudaFree(k2)); CUDA_CHECK(cudaFree(o2));
}

// legacy (MOE4_CHECK's second run): the gate as before 22 Dec. (generic dot product of the routed experts, the shared one in the
// gate's launch)
static void ggml_cuda_moe4_run(ggml_backend_cuda_context & ctx, const ggml_cuda_moe4_args & a, char * keep, const bool legacy) {
    cudaStream_t stream = ctx.stream();
    const int T = a.T;
    const size_t s_logits = GGML_PAD((size_t) T*(MOE4_NEXP + 1)*sizeof(float), 256);
    const size_t s_xq     = GGML_PAD((size_t) T*(MOE4_EMB/32)*sizeof(block_q8_1), 256);
    const size_t s_ids    = GGML_PAD((size_t) T*MOE4_USED*sizeof(int32_t), 256);
    const size_t s_rout   = GGML_PAD((size_t) T*MOE4_USED*sizeof(float), 256);
    const size_t s_masks  = GGML_PAD((size_t) T*(MOE4_USED + 1)*sizeof(uint32_t), 256);
    const size_t s_mid    = GGML_PAD((size_t) T*(MOE4_USED + 1)*(MOE4_FF/32)*sizeof(block_q8_1), 256);
    const size_t s_addr   = GGML_PAD((size_t) T*MOE4_USED*3*sizeof(uint64_t), 256);
    ggml_cuda_pool_alloc<char> buf(ctx.pool());
    char * p = keep ? keep : buf.alloc(s_logits + s_xq + s_ids + s_rout + s_masks + s_mid + s_addr + s_masks);
    float      * logits  = (float *)      p; p += s_logits;
    block_q8_1 * xq      = (block_q8_1 *) p; p += s_xq;
    int32_t    * ids     = (int32_t *)    p; p += s_ids;
    float      * routing = (float *)      p; p += s_rout;
    uint32_t   * masks   = (uint32_t *)   p; p += s_masks;
    block_q8_1 * mid     = (block_q8_1 *) p; p += s_mid;
    uint64_t   * addr    = (uint64_t *)   p; p += s_addr;
    uint32_t   * masks2  = (uint32_t *)   p;

    const dim3 g1(MOE4_NEXP + 1 + MOE4_EMB/32/4, (T + 3)/4);
    // GGML_CUDA_MOE4_FUSE_PLAN: default under HIP (RX 7900 XT, Qwen4 IQ4K + MTP n-max 4 at a fixed draft length, the
    // same binary, 3 pairs: a short step 15.16 - 15.23 -> 15.08 - 15.16 ms, a launch and its gap less a layer), off on
    // NVIDIA (RTX 3090 equal; it would set aside ACT8_FENCE=3 and the shared expert in the plan's launch)
#if defined(GGML_USE_HIP)
    constexpr bool fuse_plan_default = true;
#else
    constexpr bool fuse_plan_default = false;
#endif // defined(GGML_USE_HIP)
    static const bool fuse_plan = [] { const char * e = getenv("GGML_CUDA_MOE4_FUSE_PLAN"); return e ? atoi(e) != 0 : fuse_plan_default; }();
    // GGML_CUDA_MOE4_ACT8_FENCE: the q8_0 activations for the host's CPU rows. 3 (default on NVIDIA) copied by the plan's block 0
    // before the system fence it makes for the ids (each thread fences its own writes, then the publication); 1 by the
    // input kernel, a system fence per warp (before); 0 no fence (trial, not ordered by the memory model). RTX 3090,
    // UD-Q3_K_XL, DFlash2 tg 512 tokens: 1 330.5 t/s, 3 341.3, 0 338.2 (a fence per block measured as one per warp): the
    // input kernel waited for its writes' round trip over PCIe, 6 -> 28 us a layer at T > 4. HIP keeps 1: RX 7900 XT,
    // Qwen4 IQ4K, tg-bench MTP, the same binary, 5 pairs: 1 11.85 - 11.90 ms a short step, 3 11.95 - 12.02 (the plan's
    // block writing the copy before its publication is on the critical path, the input's fence is cheap there)
#if defined(GGML_USE_HIP)
    constexpr int act8_fence_default = 1;
#else
    constexpr int act8_fence_default = 3;
#endif // defined(GGML_USE_HIP)
    static const int act8_fence = getenv("GGML_CUDA_MOE4_ACT8_FENCE") ? atoi(getenv("GGML_CUDA_MOE4_ACT8_FENCE")) : act8_fence_default;
    const bool act8_in_plan  = act8_fence == 3 && !fuse_plan && a.h_act8 != nullptr;
    const bool act8_on_ask   = a.tab && a.h_act8;   // by the plan, for a layer that asks the host
    const bool act8_in_input = !act8_in_plan && !act8_on_ask;
    static const bool moe4_preload = [] { const char * e = getenv("GGML_CUDA_MOE4_PRELOAD"); return e == nullptr || atoi(e) != 0; }();
    static const bool moe4_spre = [] { const char * e = getenv("GGML_CUDA_MOE4_SPRE"); return e == nullptr || atoi(e) != 0; }();
    // GGML_CUDA_MOE4_SHARED_PLAN: 1 the shared expert in the plan's launch, 0 in the gate's; unset: HIP 1; NVIDIA 1 when
    // the plan may wait for the host (expert cache: the shared expert's 16 blocks run during that wait), 0 when every
    // expert is on the card: its 16 blocks beside a plan that waits for nothing are the step's tail there, bounded by
    // their own latency (16 blocks of 256 threads on 82 SMs), where the gate's grid spreads them. RTX 3090, Qwen4
    // UD-Q3_K_XL on the card, the same binary, ABBA, same texts (md5): DFlash2 6 rows a step 12.082 -> 11.630 ms (code),
    // 12.165 -> 11.707 (prose); no draft 5.928 -> 5.817. With the cache (partial pool): nothing readable either way.
    static const int shared_plan_env = [] { const char * e = getenv("GGML_CUDA_MOE4_SHARED_PLAN"); return e == nullptr ? -1 : atoi(e) != 0 ? 1 : 0; }();
#if defined(GGML_USE_HIP)
    const bool shared_plan_want = shared_plan_env != 0;
#else
    const bool host_plan = a.table || a.hplan || a.mail || a.h_ids || a.fp || a.defer_wait || a.h_act8;
    const bool shared_plan_want = shared_plan_env < 0 ? host_plan : shared_plan_env != 0;
#endif // defined(GGML_USE_HIP)
#if !defined(GGML_USE_HIP)
    static const bool shared_stream_env = getenv("GGML_CUDA_MOE4_SHARED_STREAM") && atoi(getenv("GGML_CUDA_MOE4_SHARED_STREAM")) != 0;
#else
    static const bool shared_stream_env = false;   // a queue more under HIP
#endif // !defined(GGML_USE_HIP)
    const bool shared_stream = shared_stream_env && moe4_spre && moe4_preload && !legacy;
    // the shared expert in the plan's launch (k_moe4_plan): its preloaded form only, the plan launched apart
    const bool shared_plan = !shared_stream && shared_plan_want && !fuse_plan && moe4_spre && moe4_preload && !legacy;
    static cudaStream_t s_side[GGML_CUDA_MAX_DEVICES] = {};
    static cudaEvent_t s_fork[GGML_CUDA_MAX_DEVICES] = {}, s_join[GGML_CUDA_MAX_DEVICES] = {};
    if (shared_stream) {
        const int dev = ctx.device;
        if (!s_side[dev]) {
            int least = 0, greatest = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
            CUDA_CHECK(cudaStreamCreateWithPriority(&s_side[dev], cudaStreamNonBlocking, greatest));
            CUDA_CHECK(cudaEventCreateWithFlags(&s_fork[dev], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&s_join[dev], cudaEventDisableTiming));
        }
    }
    if (fuse_plan) {
        // launched below with the plan's arguments
    } else if (act8_fence == 0 || act8_fence == 3) {
        if (a.router_bf16) {
            k_moe4_input<true, 0><<<g1, 128, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq);
        } else {
            k_moe4_input<false, 0><<<g1, 128, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq);
        }
    } else if (a.router_bf16) {
        k_moe4_input<true><<<g1, 128, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq);
    } else {
        k_moe4_input<false><<<g1, 128, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq);
    }
    if (shared_stream && !fuse_plan) {
        const int dev = ctx.device;
        CUDA_CHECK(cudaEventRecord(s_fork[dev], stream));
        CUDA_CHECK(cudaStreamWaitEvent(s_side[dev], s_fork[dev], 0));
        k_moe4_shared_gu<<<MOE4_FF/32, 256, 0, s_side[dev]>>>(T, xq, (const char *) a.sgate, (const char *) a.sup, mid);
        CUDA_CHECK(cudaEventRecord(s_join[dev], s_side[dev]));
    }
    moe4_plan_args pa = {};
    pa.diag = ggml_cuda_moe4_diag();
    pa.gate = (const char *) a.gate; pa.up = (const char *) a.up; pa.down = (const char *) a.down;
    pa.gnb2 = a.gate_nb2; pa.unb2 = a.up_nb2; pa.dnb2 = a.down_nb2;
    pa.table = a.table; pa.roff[0] = a.roff[0]; pa.roff[1] = a.roff[1]; pa.roff[2] = a.roff[2];
    pa.h_ids = a.h_ids; pa.d_seq = a.d_seq; pa.d_expect = a.d_expect; pa.mail = a.mail; pa.slot = a.slot;
    pa.fp = a.fp; pa.fp_bad = a.fp_bad; pa.defer_wait = a.defer_wait;
    pa.hplan = a.hplan; pa.hflag = a.hflag; pa.tl = a.tab ? nullptr : a.tl;
    pa.tab = a.tab; pa.tab_ids = a.tab_ids; pa.tab_ids_h = a.tab_ids_h; pa.n_ids = a.tab ? a.tab_last : 0; pa.direct = a.direct; pa.m_ids = a.m_ids;
    if (act8_in_plan || act8_on_ask) {
        pa.xq8 = xq; pa.h_act8 = (block_q8_0 *) a.h_act8;
    }
    if (fuse_plan) {
        GGML_ASSERT(T <= 8);
        static bool said = false;
        if (!said) {
            said = true;
            GGML_LOG_INFO("%s: the MoE block's input and plan in one launch (GGML_CUDA_MOE4_FUSE_PLAN)\n", __func__);
        }
        const dim3 gf(MOE4_NEXP + 1 + MOE4_EMB/32/4, 1);
        if (a.router_bf16) {
            k_moe4_input_plan<true><<<gf, 256, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq,
                ids, routing, masks, addr, pa);
        } else {
            k_moe4_input_plan<false><<<gf, 256, 0, stream>>>(a.x, a.router, a.shared_router, logits, xq, T, act8_in_input ? (block_q8_0 *) a.h_act8 : nullptr, a.tl, a.d_seq,
                ids, routing, masks, addr, pa);
        }
    } else {
        static const bool plain_ok = [] { const char * e = getenv("GGML_CUDA_MOE4_PLAN_PLAIN"); return e == nullptr || atoi(e) != 0; }();
        const bool plain = plain_ok && !pa.table && !pa.hplan && !pa.mail && !pa.h_ids && !pa.fp && !pa.defer_wait && !pa.tl && !pa.h_act8;
        if (shared_plan) {
            if (plain) {
                k_moe4_plan<true, true><<<1 + MOE4_FF/32, 256, 0, stream>>>(logits, ids, routing, masks, T, addr, pa, xq,
                    (const char *) a.sgate, (const char *) a.sup, mid);
            } else {
                k_moe4_plan<false, true><<<1 + MOE4_FF/32, 256, 0, stream>>>(logits, ids, routing, masks, T, addr, pa, xq,
                    (const char *) a.sgate, (const char *) a.sup, mid);
            }
        } else if (plain) {
            k_moe4_plan<true><<<1, 256, 0, stream>>>(logits, ids, routing, masks, T, addr, pa, nullptr, nullptr, nullptr, nullptr);
        } else {
            k_moe4_plan<false><<<1, 256, 0, stream>>>(logits, ids, routing, masks, T, addr, pa, nullptr, nullptr, nullptr, nullptr);
        }
    }
    const bool shared_apart = shared_plan || (shared_stream && !fuse_plan);
    const dim3 g3((shared_apart ? MOE4_USED : MOE4_USED + 1)*(MOE4_FF/32), T);
#if defined(GGML_USE_HIP)
    constexpr bool nosh_gate = false;   // not measured on RDNA (the registers' thresholds differ)
#else
    // the gate's instance without the shared expert's code when its slot is not in this grid (k_moe4_gate's nosh)
    const bool nosh_gate = shared_apart && moe4_spre && moe4_preload && !legacy;
#endif // defined(GGML_USE_HIP)
    for (int pass = 0; pass < (a.split_flag ? 2 : 1); pass++) {
        const uint32_t * m = masks;
        if (pass == 1) {
            static const int split_skip = !getenv("GGML_CUDA_MOE4_SPLIT_SKIP") || atoi(getenv("GGML_CUDA_MOE4_SPLIT_SKIP")) != 0;
            k_moe4_split<<<1, 256, 0, stream>>>(ids, T, addr, masks2, a.hplan2, a.split_flag, a.d_expect, a.tl, split_skip);
            m = masks2;
        }
        static const bool moe4_iq1m_dec = !getenv("GGML_CUDA_MOE4_IQ1M_DEC") || atoi(getenv("GGML_CUDA_MOE4_IQ1M_DEC")) != 0;
        switch (a.gu_type) {
#define MOE4_G(tt) case tt: if (legacy) k_moe4_gate<tt, false, true><<<g3, 512, 0, stream>>>(xq, addr, m, \
            (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13); \
            else if (nosh_gate) k_moe4_gate<tt, true, true, true><<<g3, 512, 0, stream>>>(xq, addr, m, \
            (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13); \
            else if (moe4_spre && moe4_preload) k_moe4_gate<tt, true, true><<<g3, 512, 0, stream>>>(xq, addr, m, \
            (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13); \
            else if (moe4_preload) k_moe4_gate<tt, true><<<g3, 512, 0, stream>>>(xq, addr, m, \
            (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13); \
            else k_moe4_gate<tt, false><<<g3, 512, 0, stream>>>(xq, addr, m, \
            (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13); break;
#if MOE4_IQ1_M
            case GGML_TYPE_IQ1_M:   // GGML_CUDA_MOE4_IQ1M_DEC (trial, default 1): 0 the generic dot product
                // (the routed experts' preload is the decode; the shared expert's, spre, as for the other types)
                if (moe4_iq1m_dec && moe4_preload) {
                    if (moe4_spre) k_moe4_gate<GGML_TYPE_IQ1_M, true, true><<<g3, 512, 0, stream>>>(xq, addr, m,
                        (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13);
                    else k_moe4_gate<GGML_TYPE_IQ1_M, true><<<g3, 512, 0, stream>>>(xq, addr, m,
                        (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13);
                } else if (moe4_spre && moe4_preload) k_moe4_gate<GGML_TYPE_IQ1_M, false, true><<<g3, 512, 0, stream>>>(xq, addr, m,
                    (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13);
                else k_moe4_gate<GGML_TYPE_IQ1_M, false><<<g3, 512, 0, stream>>>(xq, addr, m,
                    (const char *) a.sgate, (const char *) a.sup, mid, a.tl, a.d_expect, pass == 0 ? 11 : 13);
                break;
#endif // MOE4_IQ1_M
            MOE4_GU_TYPES(MOE4_G)
#undef MOE4_G
            default: GGML_ABORT("moe4: gate type");
        }
    }
    if (shared_stream && !fuse_plan) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, s_join[ctx.device], 0));
    }
    // 1 (default): k_moe4_merge; 0: every down block waits; 2: k_moe4_down_rows (trial)
    static const int merge_mode = getenv("GGML_CUDA_MOE4_MERGE") ? atoi(getenv("GGML_CUDA_MOE4_MERGE")) : 1;
    static const bool moe4_dpp16 = [] { const char * e = getenv("GGML_CUDA_MOE4_DPP16"); return e == nullptr || atoi(e) != 0; }();
    static const bool late_merge = merge_mode == 1;
    if (a.tl) {   // DIAGNOSTIC: the down kernel's blocks the card keeps resident, against its grid
        static bool logged = false;
        if (!logged) {
            logged = true;
            int occ = 0, dev = 0, cu = 0;
            (void) cudaGetDevice(&dev);
            cu = ggml_cuda_info().devices[dev].nsm;
            switch (a.down_type) {
#define MOE4_O(tt) case tt: (void) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_moe4_down<tt>, 128, 0); break;
                MOE4_DOWN_TYPES(MOE4_O)
#undef MOE4_O
                default: break;
            }
            GGML_LOG_INFO("moe4: down kernel (type %d): %d blocks resident per CU x %d CUs = %d, grid %d blocks a token\n",
                          (int) a.down_type, occ, cu, occ*cu, MOE4_EMB/8);
        }
    }
    const bool merge = late_merge && a.h_flag;   // the host's rows (with the cache)
    const dim3 g4(MOE4_EMB/8, T);
    if (merge_mode == 2 && a.h_flag) {
        switch (a.down_type) {
#define MOE4_R(tt) case tt: k_moe4_down_rows<tt><<<MOE4_EMB/8, 128, 0, stream>>>(mid, addr, routing, logits, \
            (const char *) a.sdown, a.out, a.h_res, a.h_flag, a.d_expect, T, ids, a.fp, a.fp_bad, a.slot, a.tl); break;
            MOE4_DOWN_TYPES(MOE4_R)
#undef MOE4_R
            default: GGML_ABORT("moe4: down type");
        }
        return;
    }
    // GGML_CUDA_MOE4_DOWN_PLAIN: 2 (default, Fred 18 Dec.) k_moe4_down_plain rolled, 1 unrolled, 0 k_moe4_down; only without
    // a wait in the down kernel (no host rows, or k_moe4_merge), the timeline and the read check. ISTA IQ3_XXS under HRX,
    // DFlash2, 2 runs each: the step -0.11 (english) / -0.15 ms (code), unrolled equal; same texts to the bit
    static const int down_plain = getenv("GGML_CUDA_MOE4_DOWN_PLAIN") ? atoi(getenv("GGML_CUDA_MOE4_DOWN_PLAIN")) : 2;
    if (down_plain && moe4_dpp16 && (!a.h_flag || merge) && !a.tl && !a.fp) {
        switch (a.down_type) {
#define MOE4_P(tt) case tt: if (down_plain == 2) k_moe4_down_plain<tt, true, true><<<g4, 128, 0, stream>>>(mid, addr, routing, logits, \
            (const char *) a.sdown, a.out); else k_moe4_down_plain<tt, true, false><<<g4, 128, 0, stream>>>(mid, addr, routing, logits, \
            (const char *) a.sdown, a.out); break;
            MOE4_DOWN_TYPES(MOE4_P)
#undef MOE4_P
            default: GGML_ABORT("moe4: down type");
        }
        if (merge) {
            k_moe4_merge<<<dim3((MOE4_EMB + 255)/256, T), 256, 0, stream>>>(addr, routing, a.out, a.h_res, a.h_flag, a.d_expect, a.tl);
        }
        return;
    }
    switch (a.down_type) {
#define MOE4_D(tt) case tt: if (moe4_dpp16) k_moe4_down<tt, true><<<g4, 128, 0, stream>>>(mid, addr, routing, logits, \
            (const char *) a.sdown, a.out, a.h_res, a.h_flag, a.d_expect, ids, a.fp, a.fp_bad, a.slot, a.tl, merge); \
            else k_moe4_down<tt><<<g4, 128, 0, stream>>>(mid, addr, routing, logits, \
            (const char *) a.sdown, a.out, a.h_res, a.h_flag, a.d_expect, ids, a.fp, a.fp_bad, a.slot, a.tl, merge); break;
        MOE4_DOWN_TYPES(MOE4_D)
#undef MOE4_D
        default: GGML_ABORT("moe4: down type");
    }
    if (merge) {
        k_moe4_merge<<<dim3((MOE4_EMB + 255)/256, T), 256, 0, stream>>>(addr, routing, a.out, a.h_res, a.h_flag, a.d_expect, a.tl);
    }
}
