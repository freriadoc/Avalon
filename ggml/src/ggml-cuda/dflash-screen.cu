// The screen of the drafts' head (dflash-screen.cuh). Derived from QEngine's drafter_head.cuh and drafter_pick.cuh (src/models/glimmer/kernels, commit aaaec5e):
// MIT License, Copyright (c) 2026 Krzysztof Jagus; the license text is in vtiles.cuh.
#include "dflash-screen.cuh"
#include "q4g-tiles.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "vtiles.cuh"
#include <algorithm>
#include <type_traits>
#include <vector>

namespace scr {
using vt::ld_stream; using vt::ld_stream2; using vt::NIB;
constexpr int RANK = 768, G = RANK / 256, LD = 1024;          // LD: the coordinates padded to the quantizer's 512 columns
constexpr int TILE = 16 + G * 128;                           // uint4 of a tile: heads and padding, codes
constexpr int GRP = 64, NG = 3200, PICK_MOST = 1024, BINS = 256, TH = 512, CANDS = 16, SHARES = 4, LDT = 16;   // NG: groups of 64 tokens at most

// scores: 8 warps a block, a block an SM, each warp takes tiles of 16 tokens one after the other; a group ahead
template <int NT> static __global__ void __launch_bounds__(256) k_scores(const uint4 * __restrict__ w, const int tiles, const int8_t * __restrict__ q, const float * __restrict__ xs,
        const int T, float * __restrict__ z, const int64_t ldz) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, me = blockIdx.x * 8 + (threadIdx.x >> 5), step = gridDim.x * 8;
    uint4 v[NT][G][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const uint4 * x = reinterpret_cast<const uint4 *>(q + (int64_t) (8 * n + g < T ? 8 * n + g : 0) * LD) + t;
#pragma unroll
        for (int i = 0; i < G; ++i) {
#pragma unroll
            for (int c = 0; c < 4; ++c) v[n][i][c] = x[i * 16 + c * 4];
        }
    }
    struct Grp { uint2 h; uint4 w[4]; } nx;
    auto load = [&](int tile, int i) {
        Grp r; const uint4 * tp = w + (int64_t) tile * TILE;
        r.h = ld_stream2(reinterpret_cast<const uint2 *>(tp + i * 4) + g);
#pragma unroll
        for (int c = 0; c < 4; ++c) r.w[c] = ld_stream(tp + 16 + i * 128 + c * 32 + lane);
        return r;
    };
    const uint4 mq = vt::magic4();
    if (me < tiles) nx = load(me, 0);
#pragma unroll 1
    for (int tile = me; tile < tiles; tile += step) {
        float f[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0.f;
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const Grp u = nx;
            if (i + 1 < G) nx = load(tile, i + 1); else if (tile + step < tiles) nx = load(tile + step, 0);
            vt::Head r0, r1; r0.set(u.h.x), r1.set(u.h.y);
            uint32_t cc[NT][4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 & k = u.w[c];
                    const uint32_t a0 = k.x >> 4 * h & NIB, a1 = k.y >> 4 * h & NIB, a2 = k.z >> 4 * h & NIB, a3 = k.w >> 4 * h & NIB;
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        if (c + h) vt::mma_on(cc[n], a0, a1, a2, a3, h ? v[n][i][c].z : v[n][i][c].x, h ? v[n][i][c].w : v[n][i][c].y); else vt::mma(cc[n], a0, a1, a2, a3, v[n][i][c].x, v[n][i][c].y, mq);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) vt::add_tok(f[n], cc[n], r0.at(), r1.at(), *reinterpret_cast<const float2 *>(xs + i * LDT + 2 * t + n * 8));
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tok = 8 * n + 2 * t + (j & 1);
                if (tok < T) z[tok * ldz + tile * 16 + g + (j >> 1) * 8] = f[n][j] * xs[tok - LDT];
            }
        }
    }
}

// the largest score of every 64 tokens, `parts` blocks a place
static __global__ void __launch_bounds__(256) k_pick_max(const float * __restrict__ z, const int cn, const int parts, float * __restrict__ gmx) {
    const int q = blockIdx.x / parts, part = blockIdx.x % parts, ng = cn / GRP, g0 = (int) ((int64_t) ng * part / parts), g1 = (int) ((int64_t) ng * (part + 1) / parts);
    const float * r = z + (int64_t) q * cn;
    for (int g = g0 + threadIdx.x; g < g1; g += 256) {
        float x = -1e38f;
#pragma unroll
        for (int i = 0; i < GRP / 4; i++) { const float4 f = reinterpret_cast<const float4 *>(r + (int64_t) g * GRP)[i]; x = fmaxf(x, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w))); }
        gmx[(int64_t) q * NG + g] = x;
    }
}
VT_DI float block_max(float v, float * sv) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = v;
    __syncthreads();
    for (int k = 0; k < TH / 32; k++) v = fmaxf(v, sv[k]);
    __syncthreads();
    return v;
}
// the first bin at which enough tokens are counted, by all threads at once: a thread a bin, the counts up to it by a prefix over the block
VT_DI int reach_all(const int * bins, const int want, const int most, int * wsum, int * wmin) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int c = tid < BINS ? bins[tid] : 0;
    const int nx = tid + 1 < BINS ? bins[tid + 1] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, c, o); if (lane >= o) c += v; }
    if (lane == 31) wsum[w] = c;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TH / 32; i++) if (i < w) c += wsum[i];
    int b = tid < BINS - 1 && c < want && (c < CANDS || c + nx <= most) ? 1 << 30 : tid;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) b = min(b, __shfl_xor_sync(0xffffffffu, b, o));
    if (lane == 0) wmin[w] = b;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TH / 32; i++) b = min(b, wmin[i]);
    __syncthreads();
    return b;
}
// list [place][PICK_MOST], count [place]: at least `want` tokens, all whose score lies within a distance of the best one; fewer, but 16 at least, if the next ones are too many
static __global__ void __launch_bounds__(TH) k_pick_list(const float * __restrict__ z, const float * __restrict__ gmx, const int cn, const int most, int * __restrict__ list, int * __restrict__ count) {
    __shared__ float gm[NG], sv[TH / 32];
    __shared__ int bins[BINS], si[TH / 32], sj[TH / 32], near[NG], ci[NG], ln, n, kept;
    const int tid = threadIdx.x, q = blockIdx.x, ng = cn / GRP;
    const int want = q == 0 ? CANDS : most;                  // the block's first row is the last accepted token: nobody reads its logits
    const float * r = z + (int64_t) q * cn;
    list += (int64_t) q * PICK_MOST;
    float top = -1e38f, low = 1e38f;
    for (int g = tid; g < ng; g += TH) { const float x = gmx[(int64_t) q * NG + g]; gm[g] = x, top = fmaxf(top, x), low = fminf(low, x); }
    if (tid < BINS) bins[tid] = 0;
    if (tid == 0) ln = n = kept = 0;
    top = block_max(top, sv), low = -block_max(-low, sv);
    if (!(top - low < 1e30f)) { if (tid == 0) count[q] = 0; return; }
    const float s1 = fmaxf((top - low) * (1.f / BINS), 1e-6f);
    for (int g = tid; g < ng; g += TH) atomicAdd(bins + min(BINS - 1, (int) ((top - gm[g]) / s1)), 1);
    __syncthreads();
    const float D = (reach_all(bins, want, NG, si, sj) + 1.01f) * s1, s2 = D * (1.f / BINS);
    if (tid < BINS) bins[tid] = 0;
    for (int g = tid; g < ng; g += TH) if (top - gm[g] < D) near[atomicAdd(&ln, 1)] = g;
    __syncthreads();
    auto each = [&](const auto & f) {
        constexpr int U = 2;
        const int n4 = ln * (GRP / 4);
        for (int e = tid; e < n4; e += TH * U) {
            float4 v[U]; int at[U];
#pragma unroll
            for (int u = 0; u < U; u++) { const int k = e + u * TH; at[u] = k < n4 ? near[k / (GRP / 4)] * GRP + k % (GRP / 4) * 4 : -1; if (at[u] >= 0) v[u] = *reinterpret_cast<const float4 *>(r + at[u]); }
#pragma unroll
            for (int u = 0; u < U; u++) {
                if (at[u] < 0) continue;
                const float x[4] = { v[u].x, v[u].y, v[u].z, v[u].w };
#pragma unroll
                for (int j = 0; j < 4; j++) { const float d = top - x[j]; if (d < D) f(min(BINS - 1, (int) (d / s2)), at[u] + j, d); }
            }
        }
    };
    each([&](int b, int i, float d) { atomicAdd(bins + b, 1); const int k = atomicAdd(&kept, 1); if (k < NG) gm[k] = d, ci[k] = i; });   // (gm is free: the near groups are known)
    __syncthreads();
    const int last = reach_all(bins, want, PICK_MOST, si, sj);
    auto take = [&](int b, int i, float) { if (b <= last) { const int k = atomicAdd(&n, 1); if (k < PICK_MOST) list[k] = i; } };
    if (kept <= NG) { for (int e = tid; e < kept; e += TH) take(min(BINS - 1, (int) (gm[e] / s2)), ci[e], 0.f); }
    else each(take);
    __syncthreads();
    if (tid == 0) count[q] = min(n, PICK_MOST);
}

VT_DI int dot4(uint32_t a, uint32_t b, int c) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
// the exact logits of a place's tokens from the head's tiles and the INT8 rows of its product (a scale a 32 columns): a block a place and one of SHARES parts of its
// list, a thread 16 neighbouring words of the row. The best 16 to val, id [place * SHARES + share][16]
constexpr int XG = 26, XT = XG * 16;                          // Glimmer's 6,656 columns
template <int P> static __global__ void __launch_bounds__(XT) k_exact(const uint4 * __restrict__ w, const int8_t * __restrict__ q8, const float * __restrict__ xs, const int ldt, const int * __restrict__ list,
        const int * __restrict__ count, float * __restrict__ val, int * __restrict__ id) {
    constexpr int MOST = PICK_MOST / SHARES;
    __shared__ float part[XT / 32][MOST], zs[MOST];
    __shared__ int is[MOST];
    const int tid = threadIdx.x, q = blockIdx.x / SHARES, l = blockIdx.x % SHARES, i = tid >> 4, c = tid >> 2 & 3, t = tid & 3;
    val += (int64_t) blockIdx.x * CANDS, id += (int64_t) blockIdx.x * CANDS;
    const int all = count[q], n = all > l ? (all - l + SHARES - 1) / SHARES : 0;
    list += (int64_t) q * PICK_MOST + l;
    const uint4 a = reinterpret_cast<const uint4 *>(q8 + (int64_t) q * XG * 256)[tid];
    const float sc = xs[q - ldt], so = t == 0 && c == 0 ? sc * xs[(int64_t) i * ldt + q] : 0.f;
    uint4 nw[P]; uint2 nh[P]; int nt[P];
    auto ask = [&](int k) {
#pragma unroll
        for (int p = 0; p < P; p++) {
            const int k1 = nt[p] = k + p < n ? list[(k + p) * SHARES] : -1;
            if (k1 < 0) continue;
            const uint4 * tp = w + (int64_t) (k1 >> 4) * XG * 132;
            nw[p] = ld_stream(tp + XG * 4 + i * 128 + c * 32 + (k1 & 7) * 4 + t);
            nh[p] = ld_stream2(reinterpret_cast<const uint2 *>(tp + i * 4) + (k1 & 7));
        }
    };
    ask(0);
#pragma unroll 1
    for (int k = 0; k < n; k += P) {
        uint4 b[P]; uint2 h[P]; int tk[P];
#pragma unroll
        for (int p = 0; p < P; p++) b[p] = nw[p], h[p] = nh[p], tk[p] = nt[p];
        if (k + P < n) ask(k + P);
#pragma unroll
        for (int p = 0; p < P; p++) {
            const bool up = tk[p] & 8;
            const uint32_t w0 = up ? b[p].y : b[p].x, w1 = up ? b[p].w : b[p].z;
            vt::Head r; r.set(up ? h[p].y : h[p].x);
            const int d0 = dot4(w0 & NIB, a.x, dot4(w1 & NIB, a.y, 0)), d1 = dot4(w0 >> 4 & NIB, a.z, dot4(w1 >> 4 & NIB, a.w, 0));
            float f = tk[p] < 0 ? 0.f : r.d * (sc * (d0 + d1)) + r.m * so;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) f += __shfl_xor_sync(0xffffffffu, f, o);
            if ((tid & 31) == 0 && k + p < n) part[tid >> 5][k + p] = f;
        }
    }
    __syncthreads();
    for (int e = tid; e < n; e += XT) {
        float u = 0.f;
#pragma unroll
        for (int k = 0; k < XT / 32; k++) u += part[k][e];
        zs[e] = u, is[e] = list[e * SHARES];
    }
    __syncthreads();
    for (int e = tid; e < n; e += XT) {
        int k = 0;
        for (int j = 0; j < n; j++) k += zs[j] > zs[e] || (zs[j] == zs[e] && is[j] < is[e]);
        if (k < CANDS) val[k] = zs[e], id[k] = is[e];
    }
    if (tid < CANDS && tid >= n) val[tid] = -1e38f, id[tid] = l * CANDS + tid;   // fewer than 16: tokens of their own that nothing chooses
}
// the best k of the shares' lists: ids in dst, their logits in the place of their scores
static __global__ void __launch_bounds__(SHARES * CANDS) k_merge(const float * __restrict__ val, const int * __restrict__ id, const int k, int * __restrict__ dst, float * __restrict__ z, const int cn) {
    __shared__ float v[SHARES * CANDS]; __shared__ int s[SHARES * CANDS];
    const int tid = threadIdx.x, q = blockIdx.x; const float x = val[q * SHARES * CANDS + tid]; const int t = id[q * SHARES * CANDS + tid];
    v[tid] = x, s[tid] = t;
    __syncthreads();
    int r = 0;
#pragma unroll 4
    for (int j = 0; j < SHARES * CANDS; j++) r += v[j] > x || (v[j] == x && s[j] < t);
    if (r < k) dst[q * k + r] = t, z[(int64_t) q * cn + t] = x;
}

// the head's rows in the basis -> tiles: v [RANK][ldv] of the tokens of these tiles, a scale and an offset a token and 256 coordinates, rounded as QEngine's Int4Rows
static __global__ void __launch_bounds__(128) k_pack(const float * __restrict__ v, const int ldv, uint4 * __restrict__ w) {
    __shared__ float mn[4][16], mx[4][16];
    const int lane = threadIdx.x & 31, c = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    uint4 * tile = w + (int64_t) blockIdx.x * TILE;
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        float x[2][16], lo[2], hi[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            lo[r] = 1e38f, hi[r] = -1e38f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float f = x[r][k] = v[(int64_t) (i * 256 + c * 64 + (k >> 2) * 16 + t * 4 + (k & 3)) * ldv + blockIdx.x * 16 + g + 8 * r];   // 16 columns apart: the words t, t + 4, t + 8, t + 12
                lo[r] = fminf(lo[r], f), hi[r] = fmaxf(hi[r], f);
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) lo[r] = fminf(lo[r], __shfl_xor_sync(0xffffffffu, lo[r], o)), hi[r] = fmaxf(hi[r], __shfl_xor_sync(0xffffffffu, hi[r], o));
            if (t == 0) mn[c][g + 8 * r] = lo[r], mx[c][g + 8 * r] = hi[r];
        }
        __syncthreads();
        uint32_t u[2][2] = {}, h[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int e = g + 8 * r;
            const float l = fminf(fminf(mn[0][e], mn[1][e]), fminf(mn[2][e], mn[3][e])), m = fmaxf(fmaxf(mx[0][e], mx[1][e]), fmaxf(mx[2][e], mx[3][e]));
            const __half s2 = __float2half_rn(fmaxf((m - l) / 15.f, 0x1p-14f)); const float s = __half2float(s2);
            const __half o2 = __float2half_rn(l / s); const float o = __half2float(o2);
            h[r] = __half_as_ushort(s2) | (uint32_t) __half_as_ushort(o2) << 16;
#pragma unroll
            for (int k = 0; k < 16; ++k) {   // columns 0 - 31 of the 64: low nibbles, 32 - 63: high; within them the words t and t + 4
                const int q = min(15, max(0, __float2int_rn(x[r][k] / s - o)));
                u[r][k >> 2 & 1] |= (uint32_t) q << (8 * (k & 3) + 4 * (k >> 3));
            }
        }
        if (c == 0 && t == 0) reinterpret_cast<uint2 *>(tile + i * 4)[g] = make_uint2(h[0], h[1]);
        tile[16 + i * 128 + c * 32 + lane] = make_uint4(u[0][0], u[1][0], u[0][1], u[1][1]);
        __syncthreads();
    }
}

struct State {
    const void * failed = nullptr;   // a basis that did not do
    bool on = false; int n = 0, want = 1024, sms = 0;
    const uint4 * basis = nullptr, * head = nullptr; uint4 * screen = nullptr; int T = 0;
    int8_t * q = nullptr, * ql = nullptr; float * xs = nullptr, * xl = nullptr, * low = nullptr, * gmx = nullptr, * val = nullptr; int * list = nullptr, * count = nullptr, * id = nullptr;
    void * mem = nullptr; double ms = 0;
    ~State() { if (mem) { (void) cudaFree(mem); } }
};
static void product(const uint4 * w, int tiles, int K, int T, const int8_t * q, const float * xs, float * dst, int64_t ld, cudaStream_t st) {
    vt::Args a{}; a.np = 1; a.K = K; a.groups = K / 256; a.T = T; a.ldt = LDT; a.q = q; a.xs = xs; a.p[0].w = w; a.p[0].dst = dst; a.p[0].ld = ld; a.p[0].tiles = tiles;
    if (tiles <= RANK / 16) {   // the basis: few tiles, 8 warps each
        if (T > 8) vt::vt_small<2, 8, false, true><<<tiles, 256, 0, st>>>(a); else vt::vt_small<1, 8, false, true><<<tiles, 256, 0, st>>>(a);
    } else
    if (T > 8) vt::vt_small<2, 2, false, true><<<tiles, 64, 0, st>>>(a); else vt::vt_small<1, 2, false, true><<<tiles, 64, 0, st>>>(a);
}
static bool make(State & s, ggml_backend_cuda_context & ctx, const ggml_tensor * head, const ggml_tensor * basis) {
    const int64_t t0 = ggml_time_us(); cudaStream_t st = ctx.stream();
    const int K = XG * 256, N = (int) head->ne[1], PART = 512 * 16, BB = 16;   // tokens at once; rows of the basis at once
    std::vector<uint8_t> raw(ggml_nbytes(basis)); std::vector<float> f((size_t) K * RANK);
    ggml_backend_tensor_get(basis, raw.data(), 0, raw.size());
    ggml_get_type_traits(basis->type)->to_float(raw.data(), f.data(), (int64_t) K * RANK);
    if (!ggml_cuda_q4g_tiles_get(ctx, basis)) return false;
    s.n = N, s.head = (const uint4 *) head->data, s.basis = (const uint4 *) basis->data;
    CUDA_CHECK(cudaDeviceGetAttribute(&s.sms, cudaDevAttrMultiProcessorCount, ctx.device));
    if (const char * e = getenv("GGML_CUDA_DRAFT_SCREEN_PICK")) s.want = std::max(CANDS, std::min(PICK_MOST, atoi(e)));
    size_t used = 0; char * base = nullptr;
    auto lay = [&] {
        used = 0;
        auto get = [&](auto *& p, size_t bytes) { p = (std::remove_reference_t<decltype(p)>) (base + used); used += (bytes + 255) / 256 * 256; };
        get(s.screen, (size_t) N / 16 * TILE * 16), get(s.q, 16 * K), get(s.xs, vt::scales_len(K, LDT) * 4), get(s.low, 16 * LD * 4), get(s.ql, 16 * LD), get(s.xl, vt::scales_len(LD, LDT) * 4);
        get(s.gmx, 16 * NG * 4), get(s.list, 16 * PICK_MOST * 4), get(s.count, 64), get(s.val, 16 * SHARES * CANDS * 4), get(s.id, 16 * SHARES * CANDS * 4);
    };
    lay();
    char * tmp = nullptr; const size_t nq = (size_t) RANK * K, nx = (size_t) vt::scales_len(K, LDT) * 4, nf = f.size() * 4;
    if (cudaMalloc(&s.mem, used) != cudaSuccess) { (void) cudaGetLastError(); s.mem = nullptr; return false; }
    if (cudaMalloc((void **) &tmp, nf + nq + nx * (RANK / BB) + (size_t) RANK * PART * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        CUDA_CHECK(cudaFree(s.mem));   // no screen: its memory back at once
        s.mem = nullptr;
        return false;
    }
    base = (char *) s.mem; lay();
    CUDA_CHECK(cudaMemset(s.mem, 0, used));
    float * x = (float *) tmp, * xs = (float *) (tmp + nf), * v = (float *) (tmp + nf + nx * (RANK / BB)); int8_t * q = (int8_t *) (v + (size_t) RANK * PART);
    CUDA_CHECK(cudaMemcpy(x, f.data(), nf, cudaMemcpyHostToDevice));
    for (int b = 0; b < RANK / BB; ++b) vt::vt_quantize(x + (size_t) b * BB * K, K, K, BB, q + (size_t) b * BB * K, xs + b * (nx / 4) + LDT, LDT, st);
    for (int t = 0; t < N; t += PART) {
        const int n = std::min(PART, N - t);
        for (int b = 0; b < RANK / BB; ++b) product(s.head + (int64_t) (t / 16) * XG * 132, n / 16, K, BB, q + (size_t) b * BB * K, xs + b * (nx / 4) + LDT, v + (size_t) b * BB * PART, PART, st);
        k_pack<<<n / 16, 128, 0, st>>>(v, PART, s.screen + (int64_t) (t / 16) * TILE);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(st)); CUDA_CHECK(cudaFree(tmp));
    s.ms = (ggml_time_us() - t0) / 1e3;
    GGML_LOG_INFO("%s: the drafts' head behind a screen of rank %d, the best %d tokens of a place: %.0f MiB, made in %.0f ms\n", __func__, RANK, s.want, used / 1048576.0, s.ms);
    return true;
}
}  // namespace scr

bool ggml_cuda_screen_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool off = getenv("GGML_CUDA_DRAFT_SCREEN") && atoi(getenv("GGML_CUDA_DRAFT_SCREEN")) == 0;
    const ggml_tensor * m = cgraph->nodes[i], * w = m->src[0], * x = m->src[1], * b = m->src[2];
    if (b == nullptr || off || w->type != GGML_TYPE_Q4_G || b->type != GGML_TYPE_Q4_G || w->ne[0] != scr::XG * 256 || b->ne[0] != w->ne[0] || b->ne[1] != scr::RANK ||
            w->ne[1] < 65536 || w->ne[1] > scr::NG * scr::GRP || w->ne[1] % scr::GRP != 0 || x->ne[1] < 2 || x->ne[1] > 16 || ggml_nrows(x) != x->ne[1] ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(m)) return false;   // the graph hands its basis over when its selector alone reads the logits
    bool read = false;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 200 && !read; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        read = n->op == GGML_OP_TOP_K && n->src[0] == m && n->ne[0] <= scr::CANDS;
    }
    if (!read || !ggml_cuda_q4g_tiles_get(ctx, w)) return false;
    if (!ctx.screen) ctx.screen = new scr::State;
    scr::State & s = *(scr::State *) ctx.screen;
    if (s.on) return s.head == (const uint4 *) w->data && s.basis == (const uint4 *) b->data;
    if (s.failed == b->data) return false;
    // the first evaluation of a graph is never captured; one that is keeps the whole head
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (ggml_cuda_highest_compiled_arch(ggml_cuda_info().devices[ctx.device].cc) < GGML_CUDA_CC_AMPERE || cudaStreamIsCapturing(ctx.stream(), &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    s.on = scr::make(s, ctx, w, b);
    if (!s.on) { s.failed = b->data; GGML_LOG_WARN("%s: no screen for the drafts' head: the whole one\n", __func__); }
    return s.on;
}
void ggml_cuda_screen_free(void * screen) { delete (scr::State *) screen; }
void ggml_cuda_screen_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_tensor * dst) {
    scr::State & s = *(scr::State *) ctx.screen;
    cudaStream_t st = ctx.stream(); const int T = (int) src1->ne[1], K = (int) src1->ne[0];
    s.T = T; s.head = (const uint4 *) dst->src[0]->data;
    vt::vt_quantize((const float *) src1->data, K, K, T, s.q, s.xs + scr::LDT, scr::LDT, st);
    scr::product(s.basis, scr::RANK / 16, K, T, s.q, s.xs + scr::LDT, s.low, scr::LD, st);
    vt::vt_quantize(s.low, scr::LD, scr::LD, T, s.ql, s.xl + scr::LDT, scr::LDT, st);
    if (T > 8) scr::k_scores<2><<<s.sms, 256, 0, st>>>(s.screen, s.n / 16, s.ql, s.xl + scr::LDT, T, (float *) dst->data, s.n);
    else       scr::k_scores<1><<<s.sms, 256, 0, st>>>(s.screen, s.n / 16, s.ql, s.xl + scr::LDT, T, (float *) dst->data, s.n);
    CUDA_CHECK(cudaGetLastError());
}
void ggml_cuda_screen_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    scr::State & s = *(scr::State *) ctx.screen;
    cudaStream_t st = ctx.stream(); float * z = (float *) dst->src[0]->data; const int parts = 5;
    scr::k_pick_max<<<s.T * parts, 256, 0, st>>>(z, s.n, parts, s.gmx);
    scr::k_pick_list<<<s.T, scr::TH, 0, st>>>(z, s.gmx, s.n, s.want, s.list, s.count);
    scr::k_exact<8><<<s.T * scr::SHARES, scr::XT, 0, st>>>(s.head, s.q, s.xs + scr::LDT, scr::LDT, s.list, s.count, s.val, s.id);
    scr::k_merge<<<s.T, scr::SHARES * scr::CANDS, 0, st>>>(s.val, s.id, (int) dst->ne[0], (int *) dst->data, z, s.n);
    CUDA_CHECK(cudaGetLastError());
    // GGML_CUDA_DRAFT_SCREEN_CHECK=1 (diagnostic, graphs off): how many of the whole head's best 16 the screen found, and the gap of the logits in common
    static const bool check = getenv("GGML_CUDA_DRAFT_SCREEN_CHECK") != nullptr;
    if (check) {
        static bool told = false; if (!told) { told = true; fprintf(stderr, "SCREEN made in %.0f ms\n", s.ms); }
        const int k = (int) dst->ne[0]; ggml_cuda_pool_alloc<float> full(ctx.pool(), (size_t) s.T * s.n);
        scr::product(s.head, s.n / 16, scr::XG * 256, s.T, s.q, s.xs + scr::LDT, full.get(), s.n, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> f((size_t) s.T * s.n), y(f.size()); std::vector<int> d((size_t) s.T * k), cnt(16);
        CUDA_CHECK(cudaMemcpy(f.data(), full.get(), f.size() * 4, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(y.data(), z, y.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(d.data(), dst->data, d.size() * 4, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(cnt.data(), s.count, 64, cudaMemcpyDeviceToHost));
        static long rows = 0, hit = 0, top1 = 0, picked = 0; static float worst = 0;
        for (int r = 1; r < s.T; r++) {
            const float * p = f.data() + (size_t) r * s.n; std::vector<int> o(s.n); for (int i = 0; i < s.n; i++) o[i] = i;
            std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return p[a] > p[b] || (p[a] == p[b] && a < b); });
            rows++, top1 += o[0] == d[r * k], picked += cnt[r];
            for (int j = 0; j < k; j++) { const int t = d[r * k + j]; worst = std::max(worst, fabsf(p[t] - y[(size_t) r * s.n + t])); for (int i = 0; i < k; i++) hit += o[i] == t; }
        }
        fprintf(stderr, "SCREEN rows %ld found %.4f of the best %d, same first %.4f, picked %.1f a place, largest gap %.3g\n", rows, (double) hit / rows / k, k, (double) top1 / rows, (double) picked / rows, worst);
    }
}
#else
bool ggml_cuda_screen_match(ggml_backend_cuda_context &, const ggml_cgraph *, int) { return false; }
void ggml_cuda_screen_free(void *) {}
void ggml_cuda_screen_mul(ggml_backend_cuda_context &, const ggml_tensor *, ggml_tensor *) {}
void ggml_cuda_screen_top_k(ggml_backend_cuda_context &, ggml_tensor *) {}
#endif
