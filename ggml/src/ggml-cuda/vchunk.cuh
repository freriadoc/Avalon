#pragma once
// Products of a prompt on the tiles of vtiles.cuh, 65 tokens and more, NVIDIA from Ampere on. QEngine's k_chunk (src/models/glimmer/kernels/prefill_chunk.cuh, commit aaaec5e): MIT License,
// Copyright (c) 2026 Krzysztof Jagus; the license text is in vtiles.cuh. Changed: the tiles are those of vtiles.cuh (heads in the tile, both nibbles of a word in the same row, gate and up
// apart), a group's sums are added in fp32, the output is fp32, and the last piece of a unit adds all of them. INT8 rows with a scale a token, as the products of the generation.
//   block    8 warps on an SM of their own; its unit is 256 rows of the matrix x 64 tokens, a warp's share 64 x 32 (4 row tiles x 4 token groups)
//   ring     shared memory holds two groups of 256 columns (4 steps each). A place is half a group: all warps copy it, a barrier says that it has come, a byte per warp that it has been read
//   group    128 products of a warp, one written schedule: every load, nibble, copy and rounding stands between two products, and a flag is looked at some products before the branch that needs it
//   order    of the units: some token tiles stay in L2 while all row blocks pass by
#include "vtiles.cuh"
#include <algorithm>
#define DI VT_DI
namespace vt {
template <int MR, int NT, int RW, int TW> struct ChunkShape {        // MR row tiles of 16 and NT groups of 8 tokens a warp, RW x TW warps
    static constexpr int ROWS = RW * MR * 16, TOK = TW * NT * 8, TH = RW * TW * 32, PART = TH * MR * NT;   // PART: uint4 of a piece's sums
    static constexpr int WB = ROWS * 32, ST = WB + TOK * 64, HALF = 4 * ST + 32, SMEM = 2 * HALF;          // bytes: weights of a step (64 columns), a step, a half of the ring (with its barriers and flags)
    static_assert(RW * TW == 8 && RW * MR % 8 == 0 && MR % 2 == 0 && NT % 2 == 0);
};
// Units: `full` whole ones (a multiple of the blocks); the rest in `parts` pieces each, at most one a block. ctr[0]: tickets; ctr[1 + 8 j + warp]: pieces of unit j that have come. All are 0 again at the end
struct ChunkPlan { int grid, full, parts, pieces, stay; uint4 magic; int tiles; };
constexpr size_t STAY_BYTES = 3500000;                       // activations that stay in L2 (5.5 of its 6 MB hold)
template <int MR, int NT, int RW, int TW> ChunkPlan chunk_plan(int N, int K, int T, int grid, size_t stay_bytes = STAY_BYTES) {
    using P = ChunkShape<MR, NT, RW, TW>;
    const int units = N / P::ROWS * ((T + P::TOK - 1) / P::TOK), rem = units % grid, G = K / 256;
    const int fit = (int)(stay_bytes / ((size_t)P::TOK * K)), stay = fit >= 4 ? fit : 1 << 16;   // fewer than 4: all token tiles pass by for one row block after the other (down: 1 % faster)
    ChunkPlan p{grid, units - rem, 1, rem, stay, magic4()};
    double best = 1e30;
    for (int q = 1; rem && q * rem <= grid && q <= std::min(2 * NT, G / 2); q++) {   // a piece costs as much as 4 groups beside its own: its start, the sums that meet
        const double t = (G + q - 1) / q + (q > 1 ? 4. : 0.);
        if (t < best) best = t, p.parts = q, p.pieces = rem * q;
    }
    p.tiles = N / 16;
    return p;
}

struct Sc { float s, o; };
DI Sc sc_of(uint32_t v) { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v)); return {f.x, f.y}; }
template <int SH> DI void frag(uint32_t (&a)[4], const uint4& w) { a[0] = w.x >> SH & NIB, a[1] = w.y >> SH & NIB, a[2] = w.z >> SH & NIB, a[3] = w.w >> SH & NIB; }
DI uint4 ldg4(const char* p) { uint4 r; asm("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
DI uint2 ldg2(const char* p) { uint2 r; asm("ld.global.nc.v2.b32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
// The ring's barriers and flags. ld.volatile: ptxas takes a plain load out of a waiting loop
DI void ring_init(unsigned bar) { asm volatile("mbarrier.init.shared.b64 [%0], 256;" ::"r"(bar) : "memory"); }
DI void ring_sent(unsigned bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar) : "memory"); }
DI uint32_t ring_come(unsigned bar, unsigned parity) {       // one look: a place's copies are there
    uint32_t ok;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    return ok;
}
DI uint32_t ring_held(unsigned word, unsigned want) {        // one look: is there a warp that has not read the place's last round?
    uint2 z;
    asm volatile("ld.volatile.shared.v2.u32 {%0, %1}, [%2];" : "=r"(z.x), "=r"(z.y) : "r"(word) : "memory");
    return (z.x ^ want) | (z.y ^ want);
}
DI void ring_left(unsigned word, int warp, unsigned want) { asm volatile("st.shared.u8 [%0], %1;" ::"r"(word + warp), "r"(want) : "memory"); }
DI void run_end() { asm volatile("pmevent 0;" ::: "memory"); }   // ptxas leaves what is not urgent for the end of a straight run of code (100 instructions in one gap); an event nobody listens to ends the run
DI void spin() {}                                            // in a waiting loop; on the CPU the others get their turn
// 8 values of a lane, one of each of 8 blocks of 8 columns (this lane's column g of them), two bf16 a word -> the 8 columns of block g
DI uint4 turn8(const uint32_t (&x)[4], int g) {
    const bool b0 = g & 1, b1 = g & 2, b2 = g & 4;
    const unsigned give = b0 ? 0x5410u : 0x7632u, ka = b0 ? 0x3254u : 0x5410u, kb = b0 ? 0x3276u : 0x7610u;
    uint32_t y[4], z[4];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint32_t r = __shfl_xor_sync(0xffffffffu, __byte_perm(x[2 * i], x[2 * i + 1], give), 4);
        y[2 * i] = __byte_perm(x[2 * i], r, ka), y[2 * i + 1] = __byte_perm(x[2 * i + 1], r, kb);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint32_t r = __shfl_xor_sync(0xffffffffu, b1 ? y[2 * i] : y[2 * i + 1], 8);
        z[2 * i] = b1 ? r : y[2 * i], z[2 * i + 1] = b1 ? y[2 * i + 1] : r;
    }
    const uint32_t r0 = __shfl_xor_sync(0xffffffffu, b2 ? z[0] : z[2], 16), r1 = __shfl_xor_sync(0xffffffffu, b2 ? z[1] : z[3], 16);
    return make_uint4(b2 ? r0 : z[0], b2 ? r1 : z[1], b2 ? z[2] : r0, b2 ? z[3] : r1);
}

// The ending of a warp's share of a unit, fp32 rows, or a GLU's in bf16 with the largest |value| of each token (Args::amax). A warp's tokens: B column i of token group n is token (i >> 1) * 2 NT + 2 n + (i & 1), so those of a lane lie side by side.
// A piece leaves its sums; the last of the unit's to come (a warp each) adds them in their order and writes: no block waits for another one, so two launches may run side by side
template <int MR, int NT, bool GLU, class O, int PART>
DI void chunk_end(float (&f)[MR][NT][4], int j, int piece, int tile, int tok, const Args& a, const ChunkPlan& pl, unsigned* ctr, float4* ws) {
    constexpr int TT = 2 * NT, B = GLU ? MR : 2 * MR;         // tokens of a lane; blocks of 8 columns a token has here
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if (j >= 0) {
        auto at = [&](int p, int r, int n) { return ws + ((size_t)j * pl.parts + p) * PART + (size_t)tid * MR * NT + r * NT + n; };
#pragma unroll
        for (int r = 0; r < MR; r++)
#pragma unroll
            for (int n = 0; n < NT; n++) *at(piece, r, n) = make_float4(f[r][n][0], f[r][n][1], f[r][n][2], f[r][n][3]);
        __threadfence();
        __syncwarp();
        unsigned came = 0;
        if (lane == 0) { came = atomicInc(ctr + 1 + j * 8 + warp, pl.parts - 1); __threadfence(); }
        came = __shfl_sync(0xffffffffu, came, 0);
        if (came != (unsigned)pl.parts - 1) return;
#pragma unroll
        for (int r = 0; r < MR; r++)
#pragma unroll
            for (int n = 0; n < NT; n++) f[r][n][0] = f[r][n][1] = f[r][n][2] = f[r][n][3] = 0.f;
#pragma unroll 1
        for (int p = 0; p < pl.parts; p++)
#pragma unroll
            for (int r = 0; r < MR; r++)
#pragma unroll
                for (int n = 0; n < NT; n++) { const float4 v = __ldcg(at(p, r, n)); f[r][n][0] += v.x, f[r][n][1] += v.y, f[r][n][2] += v.z, f[r][n][3] += v.w; }
    }
    int pi = 0, col = tile * 16;
    if (GLU) col = tile * 8; else while (pi + 1 < a.np && col >= a.p[pi].tiles * 16) col -= a.p[pi++].tiles * 16;
    const int nt = min(a.T - tok, NT * 8);
    if constexpr (GLU && sizeof(O) == 2) {
        static_assert(TT == 8);
        float z[TT], mv[TT];
#pragma unroll
        for (int i = 0; i < TT; i++) { const int q = t * TT + i; z[i] = a.xs[tok + (q < nt ? q : 0) - a.ldt], mv[i] = 0.f; }
        auto value = [&](int o) {                            // block o of the lane's, token by token
            const int i = o / B, b = o % B, r = b >> 1 << 1, e = (b & 1) * 2 + (i & 1);
            const float v = silu(f[r][i >> 1][e] * z[i]) * (f[r + 1][i >> 1][e] * z[i]);
            mv[i] = fmaxf(mv[i], fabsf(v));
            return v;
        };
#pragma unroll
        for (int o = 0; o < TT * B; o += 8) {
            uint32_t e[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { const float lo = value(o + 2 * i), hi = value(o + 2 * i + 1); const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi); e[i] = *reinterpret_cast<const uint32_t*>(&b); }
            const uint4 r = turn8(e, g);
            const int k = o + g, q = t * TT + k / B;
            if (q < nt) *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(a.p[0].dst) + (size_t)(tok + q) * a.p[0].ld + col + k % B * 8) = r;
        }
        auto meet = [&](int n, int b) {                      // largest values over the lanes g: half of the tokens change places until a lane has one
            const bool up = g >> b & 1;
#pragma unroll
            for (int i = 0; i < n; i++) { const float x = mv[i], y = mv[n + i], r = __shfl_xor_sync(0xffffffffu, up ? x : y, 4 << b); mv[i] = fmaxf(up ? y : x, r); }
        };
        meet(4, 2), meet(2, 1), meet(1, 0);
        const int q = t * TT + g;
        if (q < nt) atomicMax(reinterpret_cast<int*>(a.amax + tok + q), __float_as_int(__bfloat162float(__float2bfloat16(mv[0]))));   // values >= 0 order as integers
        return;
    }
    if constexpr (!GLU && sizeof(O) == 2) {                  // bf16 rows, no bias
        static_assert(B == 8);
        float z[TT];
#pragma unroll
        for (int i = 0; i < TT; i++) { const int q = t * TT + i; z[i] = a.xs[tok + (q < nt ? q : 0) - a.ldt]; }
#pragma unroll
        for (int i = 0; i < TT; i++) {
            auto value = [&](int b) { return f[b >> 1][i >> 1][(b & 1) * 2 + (i & 1)] * z[i]; };
            uint32_t e[4];
#pragma unroll
            for (int k = 0; k < 4; k++) { const __nv_bfloat162 b = __floats2bfloat162_rn(value(2 * k), value(2 * k + 1)); e[k] = *reinterpret_cast<const uint32_t*>(&b); }
            const uint4 r = turn8(e, g);
            const int q = t * TT + i;
            if (q < nt) *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(a.p[pi].dst) + (size_t)(tok + q) * a.p[pi].ld + col + g * 8) = r;
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < TT; i++) {
        const int q = t * TT + i;
        if (q >= nt) continue;
        const float z = a.xs[tok + q - a.ldt];
        float* const y = static_cast<float*>(a.p[pi].dst) + (size_t)(tok + q) * a.p[pi].ld + col + g;
        const float* const bias = a.p[pi].bias ? a.p[pi].bias + (size_t)(tok + q) * a.p[pi].ldb + col + g : nullptr;
#pragma unroll
        for (int b = 0; b < B; b++) {
            float v;
            if (GLU) { const int r = b >> 1 << 1, e = (b & 1) * 2 + (i & 1); v = silu(f[r][i >> 1][e] * z) * (f[r + 1][i >> 1][e] * z); }
            else v = f[b >> 1][i >> 1][(b & 1) * 2 + (i & 1)] * z;
            y[b * 8] = bias ? v + bias[b * 8] : v;
        }
    }
}

// Where things stand in the loop, for each ending. A step's products are 0 to 31, four steps are a group. Nothing here changes a value, but ptxas orders the instructions by it and the time moves by 5 %: found by trying
// (tools/kernelsearch, specs/glimmer_chunk*.py). After a change of the loop: search again. tests/glimmer_chunk_host.cpp tells whether a set of places is right
struct ChunkOrder {
    int bias;                                                // 1: MAGIC_BITS taken off with every addition, not at the start: of three operands ptxas makes an IADD3, of two an IMAD, which costs the products four times as much
    int p0, p1, half;                                        // tile o is rounded behind product p0 + o p1 / 16 of steps 3 and 0, its second half `half` products later
    int c0, c1;                                              // copy j of a place stands in front of product c0 + j c1 / 2
    int w, wd, g, s;                                         // behind which product: the loads of the next weights, one every wd; those of scales and sums; the scales' unpacking
    int l0, l1, l2;                                          // looks at the flags in steps 0, 1, 2, for the branches at product 1 of the next step
    uint32_t ends[4];                                        // behind which products of a step a straight run of code ends (run_end)
    int zero;                                                // 1: a group's sums start at 0 and become floats by a conversion, not at MAGIC_BITS: four registers less
};
// found by a search over the places (3090, 2048 tokens; the same values): gate and up -1.0 %, down -1.4 %, Q, K, V and o -0.8 % against QEngine's orders. A flag set too early gives right values most of the
// time: every new order goes through its race check first (tests/glimmer_chunk_host.cpp there)
constexpr ChunkOrder CHUNK_ORDER[4] = {
    {1,6,52,2,4,2,18,0,12,28,27,19,31,{0x08024040u,0x000a0000u,0x02000000u,0x00040000u},1},   // gate and up
    {1,9,44,0,5,4,22,1,11,19,29,28,28,{0x02100010u,0x04100011u,0x00100010u,0x00004000u},1},   // Q, K, V and the gate
    {1,10,44,0,5,4,22,0,12,16,29,27,26,{0x02100010u,0x00120010u,0x00100010u,0x00801000u},1},   // down
    {1,7,44,0,5,4,22,0,12,16,29,28,28,{0x02140010u,0x44100010u,0x00180010u,0x02000000u},1}};  // o

template <int MR, int NT, int RW, int TW, bool GLU, int K, class O = float>
__global__ void __launch_bounds__(256, 1) vt_chunk(const __grid_constant__ Args a, const __grid_constant__ ChunkPlan pl, unsigned * __restrict__ ctr, float4 * __restrict__ ws) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800           // as mma
    __trap();
#else
    using P = ChunkShape<MR, NT, RW, TW>;
    constexpr int G = K / 256, TT = 2 * NT, NW = RW * MR / 8, Q = 2 * MR * NT, ST = P::ST, BAR = 4 * ST, FLG = BAR + 16;   // Q: products of a step
    constexpr int SPAN = 64, CX = P::TOK / SPAN, READS = 16;  // tokens that one copy of all threads covers; copies; reads of a unit's place: 8 loaders, 8 consumers
    constexpr uint32_t FLIP = 0x01010101u;
    constexpr ChunkOrder W = CHUNK_ORDER[GLU ? 0 : K == 19968 ? 2 : K == 4096 ? 3 : 1];
    constexpr uint32_t BIAS = W.bias ? MAGIC_BITS : 0u;
    static_assert(W.bias || !W.half);
    static_assert(P::TOK % SPAN == 0);
    extern __shared__ __align__(128) char sm[];
    constexpr int TB = G * 2112, HT = G * 64;                 // bytes of a tile, of its heads
    struct Unit { int n, gb, tile, tok, piece, j; };         // groups (0: no more units), the first one, first row tile and token; j: unit of the last round of which this is a piece; -1: a whole one, -2: whole, and the block's last
    __shared__ int s_tag[4], s_read[4];
    __shared__ Unit s_unit[4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rw = warp / TW, tw = warp % TW;
    const unsigned s0 = sma(sm);
    if (tid == 0)
        for (int i = 0; i < 4; i++) {
            const unsigned o = (i >> 1) * P::HALF + BAR;
            s_tag[i] = -1, s_read[i] = READS;
            ring_init(s0 + o + (i & 1) * 8);
            *reinterpret_cast<uint2*>(sm + o + 16 + (i & 1) * 8) = make_uint2(0, 0);
        }
    __syncthreads();
    // ---- the block's units, one after the other. The first warp that needs number s takes a ticket and works out the place for all
    auto put = [&](int s, const Unit& r) {
        volatile Unit& u = s_unit[s & 3];
        u.n = r.n, u.gb = r.gb, u.tile = r.tile, u.tok = r.tok, u.piece = r.piece, u.j = r.j;
        __threadfence_block();
        *(volatile int*)&s_tag[s & 3] = s;
    };
    auto claim = [&](int s) {
        if (lane) return;
        while (*(volatile int*)&s_tag[s & 3] != s) if (atomicCAS(&s_read[s & 3], READS, 0) != READS) spin(); else {
            const int u = (int)atomicInc(ctr, pl.full + pl.grid - 1), nrb = pl.tiles / (P::ROWS / 16), ntb = (a.T + P::TOK - 1) / P::TOK;
            Unit r{0, 0, 0, 0, 0, -1};
            if (u < pl.full + pl.pieces) {
                const bool whole = u < pl.full || pl.parts == 1;
                const int unit = whole ? u : pl.full + (u - pl.full) / pl.parts, piece = whole ? 0 : (u - pl.full) % pl.parts;
                const int stay = min(pl.stay, ntb), grp = unit / (stay * nrb), gsz = min(stay, ntb - grp * stay), ix = unit - grp * stay * nrb;   // `stay` token tiles x all row blocks, the tiles first
                const int gb = whole ? 0 : piece * G / pl.parts, ge = whole ? G : (piece + 1) * G / pl.parts;
                r = {ge - gb, gb, ix / gsz * RW * MR, (grp * stay + ix % gsz) * P::TOK, piece, whole ? (u < pl.full ? -1 : -2) : unit - pl.full};
            }
            put(s, r);
        }
    };
    auto unit_of = [&](int s) {
        while (*(volatile int*)&s_tag[s & 3] != s) spin();
        __threadfence_block();
        const volatile Unit& q = s_unit[s & 3];
        const Unit r{q.n, q.gb, q.tile, q.tok, q.piece, q.j};
        return r;
    };
    auto done_with = [&](int s) { __syncwarp(); if (lane == 0) atomicAdd(&s_read[s & 3], 1); };
    auto left = [&](unsigned word, unsigned want) { ring_left(word, warp, want); };
    // a tile of a unit: gate's and up's in turns (GLU), or of the matrix that the unit is in (a unit lies in one)
    auto tile_at = [&](int v) {
        if (GLU) return reinterpret_cast<const char*>(a.p[v & 1].w) + (size_t)(v >> 1) * TB;
        int pi = 0;
        while (pi + 1 < a.np && v >= a.p[pi].tiles) v -= a.p[pi++].tiles;
        return reinterpret_cast<const char*>(a.p[pi].w) + (size_t)v * TB;
    };
    // ---- the loader. Behind the last unit it goes on with rows that nobody uses: no test in the loop. Its last copies may still be under way when the block ends; no launch begins before this one is complete
    const char *wg = nullptr, *xg = nullptr;                 // of the group whose places are being filled
    int lseq = 0;
    const int xi = tid >> 2, xj = xi & 7, xn = (xi >> 3) % NT, xw = (xi >> 3) / NT;
    auto advance = [&] {
        const Unit q = unit_of(lseq);
        done_with(lseq);
        if (q.n && q.j == -1) claim(++lseq);
        else if (q.n) { ++lseq; if (tid == 0) { while (*(volatile int*)&s_read[lseq & 3] != READS) spin(); s_read[lseq & 3] = 0; put(lseq, Unit{0, 0, 0, 0, 0, -1}); } }   // its ticket behind the full rounds is used
        wg = tile_at(q.tile + warp) + HT + (size_t)q.gb * 2048 + lane * 16;
        int row = q.tok + xw * NT * 8 + (xj >> 1) * TT + 2 * xn + (xj & 1);
        if (row >= a.T) row -= 64;                           // behind the last row: one of the tile before (T > 64). All of them on the last row would queue at one slice of L2
        xg = reinterpret_cast<const char*>(a.q) + (size_t)row * a.ldq + q.gb * 256 + t * 16;
    };
    constexpr int NC = 2 * (NW + CX);                        // copies of a thread for a place
    auto copy = [&](int i, unsigned half, int p) {           // the i-th of them for place p of a half
        const int h = i / (NW + CX), j = i % (NW + CX);
        const unsigned d = half + tid * 16 + (2 * p + h) * ST;
        if (j < NW) cp16(d + j * 4096, wg + (2 * p + h) * 512 + (size_t)(j * (GLU ? 4 : 8)) * TB);
        else cp16(d + P::WB + (j - NW) * SPAN * 64, xg + (2 * p + h) * 64 + (size_t)((j - NW) * SPAN) * a.ldq);
    };
    claim(0);
    if (!unit_of(0).n) return;
    advance();
#pragma unroll
    for (int p = 0; p < 3; p++) {                            // group 0, and the first half of group 1
#pragma unroll
        for (int i = 0; i < NC; i++) copy(i, s0 + (p >> 1) * P::HALF, p & 1);
        ring_sent(s0 + (p >> 1) * P::HALF + BAR + (p & 1) * 8);
        if (p == 1) wg += 2048, xg += 256;
    }
    // ---- products
    const uint4 mq = W.zero ? make_uint4(0, 0, 0, 0) : pl.magic;
    const unsigned wl = (rw * MR * 32 + lane) * 16, xl = P::WB + (tw * NT * 32 + lane) * 16;
    auto act = [&](unsigned s, int h, int n) { return lds4(s + xl + h * ST + n * 512); };
    auto wei = [&](unsigned s, int h, int r) { return lds4(s + wl + h * ST + r * 512); };
    float f[MR][NT][4]; uint32_t c[MR][NT][4], fa[MR][2][4];        // a unit's sums, a group's, fragments of the weights of a step
    uint4 v[NT], w[MR];
    float un[TT]; Sc zs[MR][2]; uint2 zr[MR];                // a group's sums of the activations; scales
    unsigned sb = s0, ra = 0, rb = 0;                        // the half of this group; rounds of this half and of the other one, as four equal bytes
    const unsigned both = 2 * s0 + P::HALF;
    while (!ring_come(s0 + BAR, 0)) spin();
#pragma unroll
    for (int n = 0; n < NT; n++) v[n] = act(sb, 0, n);
#pragma unroll
    for (int r = 0; r < MR; r++) {
        w[r] = wei(sb, 0, r), frag<0>(fa[r][0], w[r]), frag<4>(fa[r][1], w[r]);
#pragma unroll
        for (int n = 0; n < NT; n++) c[r][n][0] = c[r][n][1] = c[r][n][2] = c[r][n][3] = W.zero ? 0u : MAGIC_BITS;
    }
    // A tile (o = row tile + MR x token group) is rounded behind its last product of step 3 and before its first one of the next step 0: behind products place_of(o) and place_of(o) + W.half of these 2 Q
    constexpr int P0 = W.p0, P1 = W.p1;                       // (a lambda without captures takes no member of a local object: g++ 15)
    auto place_of = [](int o) { return P0 + o * P1 / (MR * NT); };
    for (int seq = 0;; seq++) {
        int NK;
        const char *sp, *sq, *up;                            // scales (sq: up's), sums
        {
            const Unit q = unit_of(seq);
            if (!q.n) break;
            NK = q.n;
            sp = tile_at(q.tile + rw * MR) + q.gb * 64 + g * 8, sq = GLU ? tile_at(q.tile + rw * MR + 1) + q.gb * 64 + g * 8 : nullptr;
            const int tok = q.tok + tw * NT * 8;
            up = reinterpret_cast<const char*>(a.xs + (size_t)q.gb * a.ldt + (tok < a.T ? tok : 0) + t * TT);
        }
        // The tiles that are rounded in step 0 round the group before it, in a unit's first group with factors of 0: one more term of 0
#pragma unroll
        for (int r = 0; r < MR; r++) {
            zs[r][0] = zs[r][1] = Sc{0.f, 0.f};
#pragma unroll
            for (int n = 0; n < NT; n++) f[r][n][0] = f[r][n][1] = f[r][n][2] = f[r][n][3] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < TT; i++) un[i] = 0.f;
        auto round_half = [&](int n, int r, int half) {
            const Sc &p = zs[r][0], &q = zs[r][1];
            auto add = [](float& y, uint32_t c, float x, const Sc& a) { y = fmaf(fmaf(x, a.o, (float)(int)c), a.s, y); };
            if (half == 0) add(f[r][n][0], c[r][n][0], un[2 * n], p), add(f[r][n][1], c[r][n][1], un[2 * n + 1], p);
            else add(f[r][n][2], c[r][n][2], un[2 * n], q), add(f[r][n][3], c[r][n][3], un[2 * n + 1], q);
        };
#pragma unroll 1
        for (int k = 0; k < NK; k++) {
            const unsigned so = both - sb;                   // the other half: the next group's
            uint32_t ok = 1, busy = 0;
            // (as plain loops: the same statements in a function per step come out of ptxas 4 to 9 % slower)
#pragma unroll
            for (int h = 0; h < 4; h++)
#pragma unroll
                for (int i = 0; i < Q; i++) {
                    const int n = i / (2 * MR), s = i / MR % 2, r = i % MR;
                    // ---- in front of product i. Places of a half: 0 (steps 0, 1), 1 (steps 2, 3). A step's rows are read during the step before it
                    if (h == 1 && i == 0) left(sb + FLG, ra ^ FLIP);
                    if (h == 3 && i == 0) left(sb + FLG + 8, ra ^ FLIP);
                    if (h == 1 && i == 1) if (busy | (ok ^ 1u)) { while (ring_held(so + FLG + 8, rb)) spin(); while (!ring_come(sb + BAR + 8, ra & 1)) spin(); }
                    if (h == 2 && i == 1) if (busy | (k == NK - 2)) { while (ring_held(sb + FLG, ra ^ FLIP)) spin(); if (k == NK - 2) advance(); }   // the group after the next one is another unit's
                    if (h == 3 && i == 1) if (!ok) while (!ring_come(so + BAR, rb & 1)) spin();
                    if (h == 1 || h == 2) {                  // the next group's place 1, left in the last step 3; this half's place 0, for the group after the next one
                        constexpr int LAST = W.c0 + (NC - 1) * W.c1 / 2;
#pragma unroll
                        for (int j = 0; j < NC; j++) if (i == W.c0 + j * W.c1 / 2) copy(j, h == 1 ? so : sb, h == 1);
                        if (i == LAST) ring_sent((h == 1 ? so + 8 : sb) + BAR);
                        if (h == 1 && i == LAST + 2) wg += 2048, xg += 256;
                    }
                    // ---- product i
                    const uint32_t p0 = s ? v[n].z : v[n].x, p1 = s ? v[n].w : v[n].y;
                    if (h == 0 && s == 0) mma(c[r][n], fa[r][0][0], fa[r][0][1], fa[r][0][2], fa[r][0][3], p0, p1, mq); else mma_on(c[r][n], fa[r][s][0], fa[r][s][1], fa[r][s][2], fa[r][s][3], p0, p1);
                    // ---- behind it
                    if (h == 3 || h == 0)
#pragma unroll
                        for (int o = 0; o < MR * NT; o++) {
                            if (place_of(o) == (h == 0 ? Q : 0) + i) round_half(o / MR, o % MR, 0);
                            if (place_of(o) + W.half == (h == 0 ? Q : 0) + i) round_half(o / MR, o % MR, 1);
                        }
                    if (i % (2 * MR) == 2 * MR - 1) v[n] = act(h == 3 ? so : sb, (h + 1) & 3, n);
                    if (i >= W.w && i <= W.w + 3 * W.wd)
#pragma unroll
                        for (int q = 0; q < MR; q++) if (i == W.w + q * W.wd) w[q] = wei(h == 3 ? so : sb, (h + 1) & 3, q);
                    if (n == NT - 1) { if (s) frag<4>(fa[r][1], w[r]); else frag<0>(fa[r][0], w[r]); }
                    if (h == 1 && i == W.g)
#pragma unroll
                        for (int q = 0; q < MR; q++) zr[q] = GLU ? ldg2((q & 1 ? sq : sp) + (size_t)(q >> 1) * TB) : ldg2(sp + (size_t)q * TB);
                    if (h == 1 && i >= W.g + 2 && i % 2 == W.g % 2 && (i - W.g - 2) / 2 < NT / 2) { const int e = (i - W.g - 2) / 2; const uint4 q = ldg4(up + e * 16); un[4 * e] = __uint_as_float(q.x), un[4 * e + 1] = __uint_as_float(q.y), un[4 * e + 2] = __uint_as_float(q.z), un[4 * e + 3] = __uint_as_float(q.w); }
                    if (h == 1 && i == Q - 2) sp += 64, sq += 64, up += (size_t)a.ldt * 4;
                    if (h == 2 && i >= W.s && i < W.s + MR) { const int q = i - W.s; zs[q][0] = sc_of(zr[q].x), zs[q][1] = sc_of(zr[q].y); }
                    if (W.ends[h] >> i & 1) run_end();
                    // ---- looks at the flags, some products before the branch that needs them
                    if (h == 0 && i == W.l0) ok = ring_come(sb + BAR + 8, ra & 1), busy = ring_held(so + FLG + 8, rb);
                    if (h == 1 && i == W.l1) busy = ring_held(sb + FLG, ra ^ FLIP);
                    if (h == 2 && i == W.l2) ok = ring_come(so + BAR, rb & 1);
                }
            sb = so;
            const unsigned z = ra ^ FLIP;
            ra = rb, rb = z;
        }
#pragma unroll
        for (int o = 0; o < MR * NT; o++) {
            if (place_of(o) >= Q) round_half(o / MR, o % MR, 0);
            if (place_of(o) + W.half >= Q) round_half(o / MR, o % MR, 1);
        }
        const Unit u = unit_of(seq);
        done_with(seq);
        const int tok = u.tok + tw * NT * 8;
        if (tok < a.T) chunk_end<MR, NT, GLU, O, P::PART>(f, u.j, u.piece, u.tile + rw * MR, tok, a, pl, ctr, ws);
    }
#endif
}
constexpr size_t chunk_ctr(int blocks) { return 1 + 8 * (size_t)blocks; }   // counters, all 0 before the first launch
}  // namespace vt
#undef DI
