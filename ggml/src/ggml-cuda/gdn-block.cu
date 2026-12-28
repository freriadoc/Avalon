// The delta rule of a linear attention for a verification pass, as QEngine runs it (k_dn_rec_d<true>, kernels/attention_dn.cuh; MIT,
// Copyright (c) Krzysztof Jagus): a block of 128 threads for 8 columns of a head's state, 8 values a thread; the q / k norms of all
// tokens reduced in one pass, kept by token in shared memory, so the loop over the tokens has no barrier; the head's last block
// applies the output's gated norm. Here: our state, our stash of the deferred commit (ggml_gated_delta_net_set_replay).
#include "gdn-block.cuh"

#ifndef GGML_USE_HIP

static __device__ unsigned g_gdb_ctr[64];   // blocks of a head that are done (the last one sets it back)

#define GDB_PAD(t) (((t) >> 3)*12 + ((t) & 7))   // a lane group reads its 8 entries at a stride of 12 floats: no bank conflict

// k_dn_rec_d<true> with little else than our inputs' places (its text, not a rewriting: one of ours, the same steps and the same bits, took 15.8 us
// against 13.9 when 3 tokens are committed; cause not found). In QEngine's whole chain (gh/qverify4, RTX 3090, 3 tokens): this 13.5, the pass the same
struct gdb_args {
    int64_t sq1, sq2, sv1, sv2, sb1, sb2, state_row, row, w; int H, m, nk, mode;
    uint3 nk_magic; float qk_eps, qk_scale, scale, eps; int64_t sg1, sg2; bool o16;
};
template <int R>
static __global__ void __launch_bounds__(128) k_gdn_block(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ vp, const float * __restrict__ gp,
        const float * __restrict__ bp, const float * S0, const int32_t * __restrict__ ids, float * S1, float * __restrict__ stash, const int * __restrict__ ctl, float * __restrict__ o,
        const float * __restrict__ z, const float * __restrict__ nw, float * outb, const char * __restrict__ pf, const size_t pfb, const gdb_args c) {
    __shared__ __align__(16) float qs4[R][16*12], ks4[R][16*12];
    __shared__ float red[R > 1 ? 2*R*4 : 8];
    const int hv = blockIdx.x, cg = blockIdx.y, t = threadIdx.x, m = c.m, H = c.H;
    const int col = cg*8 + (t >> 4), kb = (t & 15)*8, kbp = (t & 15)*12;
    const int kh = fastmodulo((uint32_t) hv, c.nk_magic);
    const size_t OV = (size_t) c.nk*128, OG = OV + (size_t) H*128, OB = OG + H;
    const int  n = c.mode == 2 ? 0 : ctl[0];
    const bool defer = ctl[2] != 0;
    const float * pold = stash + (int64_t) ctl[1]*c.w*c.row;
    float * pnew = stash + (int64_t) (1 - ctl[1])*c.w*c.row;
    const float * sr = S0 + (ids ? (int64_t) ids[0]*c.state_row : 0) + ((size_t) hv*128 + col)*128 + kb;
    float * sp = S1 + ((size_t) hv*128 + col)*128 + kb;
    float s[8];
    {
        const float4 a = *(const float4 *) sr, b = *(const float4 *) (sr + 4);
        s[0] = a.x; s[1] = a.y; s[2] = a.z; s[3] = a.w; s[4] = b.x; s[5] = b.y; s[6] = b.z; s[7] = b.w;
    }
    // the kept tokens of the previous pass
    for (int r = 0; r < n; r++) {
        const float * pr = pold + (size_t) r*c.row, * pk = pr + kh*128;
        const float beta = pr[OB + hv], decay = expf(pr[OG + hv]);
        float mem = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i]*pk[kb + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) { mem += __shfl_xor_sync(0xffffffffu, mem, off); }
        const float delta = (pr[OV + hv*128 + col] - mem)*beta;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] += pk[kb + i]*delta; }
    }
    if (defer && c.mode != 2) {
        *(float4 *) sp = make_float4(s[0], s[1], s[2], s[3]);
        *(float4 *) (sp + 4) = make_float4(s[4], s[5], s[6], s[7]);
    }
    const int w = t >> 5, l = t & 31;
    if constexpr (R > 1) {
    // the q and k norms of every token reduced in one pass, the normalised rows by token in shared memory: no barrier in the loop over the tokens
    float qv[R], kv[R], vv[R], gg[R], bb[R], sq[2*R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        if (r >= m) { break; }
        qv[r] = q[r*c.sq2 + kh*c.sq1 + t];
        kv[r] = k[r*c.sq2 + kh*c.sq1 + t];
        vv[r] = vp[r*c.sv2 + hv*c.sv1 + col];
        bb[r] = bp[r*c.sb2 + hv*c.sb1];
        gg[r] = gp[r*c.sb2 + hv*c.sb1];
    }
#pragma unroll
    for (int r = 0; r < R; r++) { sq[2*r] = r < m ? qv[r]*qv[r] : 0.0f; sq[2*r + 1] = r < m ? kv[r]*kv[r] : 0.0f; }
#pragma unroll
    for (int u = 0; u < 2*R; u++) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { sq[u] += __shfl_xor_sync(0xffffffffu, sq[u], off); }
    }
    if (l == 0) {
#pragma unroll
        for (int u = 0; u < 2*R; u++) { red[u*4 + w] = sq[u]; }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; r++) {
        if (r >= m) { break; }
        float qq = 0.0f, kk = 0.0f;
        for (int i = 0; i < 4; i++) { qq += red[(2*r)*4 + i]; }
        for (int i = 0; i < 4; i++) { kk += red[(2*r + 1)*4 + i]; }
        qs4[r][GDB_PAD(t)] = qv[r]*(c.qk_scale*rsqrtf(qq*(1.0f/128) + c.qk_eps));
        ks4[r][GDB_PAD(t)] = kv[r]*(c.qk_scale*rsqrtf(kk*(1.0f/128) + c.qk_eps));
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; r++) {
        if (r >= m) { break; }
        const float beta = bb[r], gl = gg[r], decay = expf(gl), v = vv[r];
        if (defer) {
            float * pw = pnew + (size_t) r*c.row;
            if (cg == 0) {
                if (hv < c.nk) { pw[kh*128 + t] = ks4[r][GDB_PAD(t)]; }
                if (t == 0) { pw[OB + hv] = beta; pw[OG + hv] = gl; }
            }
            if ((t & 15) == 0) { pw[OV + hv*128 + col] = v; }
        }
        float mem = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i]*ks4[r][kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) { mem += __shfl_xor_sync(0xffffffffu, mem, off); }
        const float delta = (v - mem)*beta;
        float out = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] += ks4[r][kbp + i]*delta; out += s[i]*qs4[r][kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) { out += __shfl_xor_sync(0xffffffffu, out, off); }
        if ((t & 15) == 0) { o[((size_t) r*H + hv)*128 + col] = out*c.scale; }
    }
    } else {
    // past 4 tokens a token after the other, not unrolled (QEngine's else branch): unrolled to 8 the pass took +0.07 ms at 6 tokens (its chain, RTX 3090)
    for (int r = 0; r < m; r++) {
        const float qv = q[r*c.sq2 + kh*c.sq1 + t], kv = k[r*c.sq2 + kh*c.sq1 + t];
        float qq = qv*qv, kk = kv*kv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) { qq += __shfl_xor_sync(0xffffffffu, qq, off); kk += __shfl_xor_sync(0xffffffffu, kk, off); }
        if ((t & 31) == 0) { red[t >> 5] = qq; red[4 + (t >> 5)] = kk; }
        __syncthreads();
        qq = red[0] + red[1] + red[2] + red[3];
        kk = red[4] + red[5] + red[6] + red[7];
        qs4[0][GDB_PAD(t)] = qv*(c.qk_scale*rsqrtf(qq*(1.0f/128) + c.qk_eps));
        ks4[0][GDB_PAD(t)] = kv*(c.qk_scale*rsqrtf(kk*(1.0f/128) + c.qk_eps));
        __syncthreads();
        const float bv = bp[r*c.sb2 + hv*c.sb1], gv = gp[r*c.sb2 + hv*c.sb1];
        const float beta = bv, gl = gv, decay = expf(gl), v = vp[r*c.sv2 + hv*c.sv1 + col];
        if (defer) {
            float * pw = pnew + (size_t) r*c.row;
            if (cg == 0) {
                if (hv < c.nk) { pw[kh*128 + t] = ks4[0][GDB_PAD(t)]; }
                if (t == 0) { pw[OB + hv] = beta; pw[OG + hv] = gl; }
            }
            if ((t & 15) == 0) { pw[OV + hv*128 + col] = v; }
        }
        float mem = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i]*ks4[0][kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) { mem += __shfl_xor_sync(0xffffffffu, mem, off); }
        const float delta = (v - mem)*beta;
        float out = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] += ks4[0][kbp + i]*delta; out += s[i]*qs4[0][kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) { out += __shfl_xor_sync(0xffffffffu, out, off); }
        if ((t & 15) == 0) { o[((size_t) r*H + hv)*128 + col] = out*c.scale; }
        __syncthreads();
    }
    }
    if (!defer) {
        *(float4 *) sp = make_float4(s[0], s[1], s[2], s[3]);
        *(float4 *) (sp + 4) = make_float4(s[4], s[5], s[6], s[7]);
    }
    if (!outb) {
        return;
    }
    __shared__ unsigned s_last;
    __threadfence();
    __syncthreads();
    if (t == 0) { s_last = atomicAdd(g_gdb_ctr + hv, 1u) == gridDim.y - 1; }
    __syncthreads();
    if (s_last) {
        if (t == 0) { g_gdb_ctr[hv] = 0u; }
        // outb may be o or z, exactly (ggml_cuda_norm_gate_alias_ok): a token's row is read before it is written
        for (int r = 0; r < m; r++) {
            const float v = __ldcg(o + ((size_t) r*H + hv)*128 + t), zz = __ldcg(z + r*c.sg2 + hv*c.sg1 + t);
            float ss = v*v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, off); }
            if (l == 0) { red[w] = ss; }
            __syncthreads();
            ss = red[0] + red[1] + red[2] + red[3];
            const float y = v*rsqrtf(ss*(1.0f/128) + c.eps)*nw[t]*(1.0f/(1.0f + expf(-zz)));
            __syncthreads();
            float * d = outb + ((size_t) r*H + hv)*128;
            if (c.o16) { ((half *) d)[t/64*128 + t%64] = __float2half(y); } else { d[t] = y; }   // FP16: every 64 values in the first half of their place
        }
    }
    // the first 3 MB of the next product's weights, a slice a block (tail_prefetch_l2): without it that product takes 14.0 us instead of 11.6 when tokens are committed
    if (pf) {
        const unsigned nb = gridDim.x*gridDim.y, b = blockIdx.y*gridDim.x + blockIdx.x;
        const size_t sl = (pfb + nb - 1)/nb, b0 = sl*b, b1 = min(pfb, b0 + sl);
        for (size_t p = b0 + (size_t) t*128; p < b1; p += (size_t) blockDim.x*128) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf + p));
        }
    }
}

int ggml_cuda_gdn_block_on() {
    static const int on = getenv("GGML_CUDA_GDN_BLOCK") ? atoi(getenv("GGML_CUDA_GDN_BLOCK")) : 7;
    return on;
}

bool ggml_cuda_gdn_block_usable(const int64_t H, const int64_t n_tokens, const int64_t n_seqs) {
    return (ggml_cuda_gdn_block_on() & 2) && H <= 64 && n_tokens <= 8 && n_seqs == 1;
}

void ggml_cuda_gdn_block_launch(const gated_delta_net_args & a, const ggml_cuda_gdn_norm_gate & g, cudaStream_t stream) {
    const dim3 grid((unsigned) a.H, 16);
    GGML_ASSERT(a.rp.ctl != nullptr && a.rp.stash != nullptr);
    gdb_args c = {};
    c.sq1 = a.sq1; c.sq2 = a.sq2; c.sv1 = a.sv1; c.sv2 = a.sv2; c.sb1 = a.sb1; c.sb2 = a.sb2; c.state_row = a.state_row_stride; c.row = a.rp.row; c.w = a.rp.w;
    c.H = (int) a.H; c.m = (int) a.n_tokens; c.nk = (int) a.rp.n_k_heads; c.mode = a.rp.mode; c.nk_magic = a.neqk1_magic;
    c.qk_eps = a.qk_eps; c.qk_scale = a.qk_scale; c.scale = a.scale; c.eps = g.eps; c.sg1 = g.sg1; c.sg2 = g.sg2; c.o16 = g.o16;
    const auto kernel = a.n_tokens <= 4 ? k_gdn_block<4> : k_gdn_block<1>;   // 1: any number of tokens
    kernel<<<grid, 128, 0, stream>>>(a.q, a.k, a.v, a.g, a.beta, a.curr_state, a.state_ids, a.state, a.rp.stash, a.rp.ctl, a.dst, g.gate, g.w, g.out, g.pf, g.pfb, c);
    CUDA_CHECK(cudaGetLastError());
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_INFO("%s: the delta rule in blocks of 8 columns%s\n", __func__, g.out ? ", its output's gated norm in the last one" : "");
    }
}

#else

int  ggml_cuda_gdn_block_on() { return 0; }
bool ggml_cuda_gdn_block_usable(int64_t, int64_t, int64_t) { return false; }
void ggml_cuda_gdn_block_launch(const gated_delta_net_args &, const ggml_cuda_gdn_norm_gate &, cudaStream_t) { GGML_ABORT("gdn block: NVIDIA only"); }

#endif
