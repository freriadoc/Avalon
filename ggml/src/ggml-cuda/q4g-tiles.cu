// GGML_CUDA_Q4G_TILES (q4g-tiles.cuh): Q4_G weights in tiles of 16 rows in place of their rows, and the products of a
// verification pass on them, the activations in INT8 with a scale a block of 32 columns (GGML_CUDA_Q4G_TILES_TOK: a token). The tiles and the kernels (vtiles.cuh) derive from QEngine's k_verify_t (MIT License,
// Copyright (c) 2026 Krzysztof Jagus; the license text is in vtiles.cuh).
#include "q4g-tiles.cuh"
#include <mutex>
#include <atomic>
#include <map>
#include <unordered_set>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "vtiles.cuh"

static_assert(sizeof(block_q4_g) == sizeof(vt::BlkG), "q4_g block");
// Tiles of 16 rows: G = K / 256 groups in 2112 bytes each instead of 2176, the heads in fp16 pairs {scale, offset}. A weight is
// rewritten in place part by part, through a buffer of at most Q4G_PART bytes (an LM head of 202,048 x 6,656 is 681 MiB): the
// tiles, packed from the start of the weight, never reach rows that are still to be read, and the way back goes from the end
static constexpr size_t Q4G_PART = 64u << 20;
static size_t q4g_rows_size(const ggml_tensor * w) { return 16 * w->nb[1]; }                                   // a tile's rows
static size_t q4g_tile_size(const ggml_tensor * w) { return (size_t) (w->ne[0] / 256) * 132 * sizeof(uint4); }
static int64_t q4g_part_tiles(const ggml_tensor * w) {
    return std::min<int64_t>(std::max<int64_t>(Q4G_PART / q4g_rows_size(w), 1), w->ne[1] / 16);
}
static size_t q4g_part_size(const ggml_tensor * w) { return (size_t) q4g_part_tiles(w) * q4g_rows_size(w) + 16; }   // the buffer: rows or tiles, and a count
static int q4g_km(const ggml_tensor * w);
// the rows of n tiles of w from the tile t on, in dst
static void q4g_rows(const ggml_tensor * w, const int64_t t, const int64_t n, char * dst, cudaStream_t stream) {
    vt::vt_unpack16<<<(unsigned) n, 32, 0, stream>>>((const uint4 *) ((const char *) w->data + t * q4g_tile_size(w)), w->ne[0] / 256, (vt::BlkG *) dst, q4g_km(w));
    CUDA_CHECK(cudaGetLastError());
}
// rows -> tiles in place through tmp (q4g_part_size bytes). 0, and nothing written: a block's d and m are not an fp16 pair,
// else how the file rounded its mins (vt::ggml_min), 63 or 1
static int q4g_to_tiles(const ggml_tensor * w, char * tmp, cudaStream_t stream, const int km = 63, uint32_t * n_bad = nullptr) {
    const int64_t nt = w->ne[1] / 16, part = q4g_part_tiles(w);
    uint32_t * bad = (uint32_t *) (tmp + part * q4g_rows_size(w)), nbad = 0;
    CUDA_CHECK(cudaMemsetAsync(bad, 0, sizeof(uint32_t), stream));
    for (int pass = 0; pass < 2; ++pass) {        // all the blocks looked at before the first is replaced
        for (int64_t t = 0; t < nt; t += part) {
            const int64_t n = std::min(part, nt - t);
            if (pass == 0 || part < nt) {         // one part: its tiles are in tmp already
                vt::vt_pack16<<<(unsigned) n, 32, 0, stream>>>((const vt::BlkG *) ((const char *) w->data + t * q4g_rows_size(w)), w->ne[0] / 256, (uint4 *) tmp, bad, km);
                CUDA_CHECK(cudaGetLastError());
            }
            if (pass == 1) {
                CUDA_CHECK(cudaMemcpyAsync((char *) w->data + t * q4g_tile_size(w), tmp, n * q4g_tile_size(w), cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (pass == 0) {
            CUDA_CHECK(cudaMemcpyAsync(&nbad, bad, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (n_bad) {
                *n_bad = nbad;
            }
            if (nbad) {
                return km == 63 ? q4g_to_tiles(w, tmp, stream, 1) : 0;
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return km;
}
static void q4g_to_rows(const ggml_tensor * w, char * tmp, cudaStream_t stream) {
    const int64_t nt = w->ne[1] / 16, part = q4g_part_tiles(w);
    for (int64_t t = (nt - 1) / part * part; t >= 0; t -= part) {
        const int64_t n = std::min(part, nt - t);
        q4g_rows(w, t, n, tmp, stream);
        CUDA_CHECK(cudaMemcpyAsync((char *) w->data + t * q4g_rows_size(w), tmp, n * q4g_rows_size(w), cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}
// the threads of vt_quant_row for K columns: a multiple of 32 that divides K / 16, 512 at most (0: none)
static int q4g_row_threads(const int64_t K) {
    for (int p = 1; p <= 64; ++p) {
        if (K / 16 % p == 0 && K / 16 / p % 32 == 0 && K / 16 / p <= 512) {
            return (int) (K / 16 / p);
        }
    }
    return 0;
}

struct q4g_state {
    std::mutex mutex;
    std::map<const char *, size_t>   placed;    // the weights in tiles: data -> bytes
    std::unordered_set<const void *> km1;       // those whose mins were rounded with m0 = 1 (a DFlash draft)
    std::unordered_set<const void *> rows;      // the rows written back for a reader (ggml_cuda_q4g_tiles_plain): never placed
    std::unordered_set<const void *> refused;   // the weights that kept their rows once: a captured graph may read them so
    // the placed weight that holds p
    std::map<const char *, size_t>::const_iterator at(const void * p) const {
        auto it = placed.upper_bound((const char *) p);
        if (it == placed.begin()) {
            return placed.end();
        }
        --it;
        return (const char *) p < it->first + it->second ? it : placed.end();
    }
};
static q4g_state & q4g() { static q4g_state s; return s; }
static int q4g_km(const ggml_tensor * w) {
    auto & s = q4g();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.km1.count(w->data) ? 1 : 63;
}
static std::atomic<uint64_t> q4g_epoch{0};
uint64_t ggml_cuda_q4g_tiles_epoch() { return q4g_epoch.load(std::memory_order_relaxed); }

static bool q4g_on() {
    static const bool on = !getenv("GGML_CUDA_Q4G_TILES") || atoi(getenv("GGML_CUDA_Q4G_TILES")) > 0;
    return on;
}
bool ggml_cuda_q4g_tiles_check() {
    static const bool on = getenv("GGML_CUDA_Q4G_TILES_CHECK") && atoi(getenv("GGML_CUDA_Q4G_TILES_CHECK")) > 0;
    return on;
}
int ggml_cuda_q4g_tiles_tmax() { return 8; }   // more tokens: MMQ with the loader of tiles

bool ggml_cuda_q4g_tiles_class(const ggml_type type, const int cc, const int64_t ne00, const int64_t ne01) {
    return q4g_on() && type == GGML_TYPE_Q4_G && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE && ne01 >= 16 && ne01 <= 262144 &&
        ne01 % 16 == 0 && ne00 > 0 && ne00 % 512 == 0 && q4g_row_threads(ne00) > 0 && ggml_cuda_info().device_count == 1;
}

bool ggml_cuda_q4g_tiles_refused(const ggml_tensor * w) {
    if (!q4g_on() || w->type != GGML_TYPE_Q4_G) {
        return false;
    }
    auto & s = q4g();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.refused.count(w->data) != 0;
}

bool ggml_cuda_q4g_tiles_is(const ggml_tensor * w) {
    if (!q4g_on() || w->type != GGML_TYPE_Q4_G) {
        return false;
    }
    auto & s = q4g();
    std::lock_guard<std::mutex> lock(s.mutex);
    const auto it = s.placed.find((const char *) w->data);
    return it != s.placed.end() && ggml_nbytes(w) == it->second;   // itself, or a view of the whole
}
// w lies in a weight in tiles without being the whole of it
bool ggml_cuda_q4g_tiles_part(const ggml_tensor * w) {
    if (!w || w->type != GGML_TYPE_Q4_G || !w->data || !q4g_on()) {
        return false;
    }
    auto & s = q4g();
    std::lock_guard<std::mutex> lock(s.mutex);
    const auto it = s.at(w->data);
    return it != s.placed.end() && !(it->first == (const char *) w->data && ggml_nbytes(w) == it->second);
}

static void q4g_check_readers(const ggml_tensor * w, const std::vector<char> & rows);
static bool q4g_get(ggml_backend_cuda_context & ctx, const ggml_tensor * w, bool & fresh);
bool ggml_cuda_q4g_tiles_get(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!q4g_on() || w->type != GGML_TYPE_Q4_G) {
        return false;
    }
    static int checks = 0;
    std::vector<char> rows;
    if (ggml_cuda_q4g_tiles_check() && checks < 12 && !w->view_src && !ggml_cuda_q4g_tiles_is(w)) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        rows.resize(ggml_nbytes(w));
        CUDA_CHECK(cudaMemcpy(rows.data(), w->data, rows.size(), cudaMemcpyDeviceToHost));
    }
    bool fresh = false;
    const bool ok = q4g_get(ctx, w, fresh);
    if (ok && fresh && !rows.empty()) {
        checks++;
        q4g_check_readers(w, rows);
    }
    return ok;
}
static bool q4g_get(ggml_backend_cuda_context & ctx, const ggml_tensor * w, bool & fresh) {
    auto & s = q4g();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.placed.find((const char *) w->data) != s.placed.end()) {
        return ggml_nbytes(w) == s.placed[(const char *) w->data];
    }
    if (s.refused.count(w->data) || s.at(w->data) != s.placed.end()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (s.rows.count(w->data) || !ggml_cuda_q4g_tiles_class(w->type, cc, w->ne[0], w->ne[1]) || w->ne[2] != 1 || w->ne[3] != 1 || w->view_src || !w->buffer ||
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE || !ggml_is_contiguous(w) ||
            ggml_cuda_info().device_count != 1) {
        return false;
    }
    // a graph under capture, or one captured since, reads the rows: they stay
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        s.refused.insert(w->data);
        return false;
    }
    // once a matrix, in the first evaluation of a graph, which is never captured
    const size_t nb = ggml_nbytes(w);
    cudaStream_t stream = ctx.stream();
    char * tmp = nullptr;
    if (cudaMalloc((void **) &tmp, q4g_part_size(w)) != cudaSuccess) {
        (void) cudaGetLastError();
        size_t mfree = 0, mtotal = 0;
        (void) cudaMemGetInfo(&mfree, &mtotal);
        static int said = 0;
        if (said++ < 8) {
            GGML_LOG_WARN("%s: no %zu bytes to rewrite %s (%lld x %lld) as tiles (%zu MiB free of %zu): it keeps its rows\n", __func__, q4g_part_size(w), w->name,
                    (long long) w->ne[0], (long long) w->ne[1], mfree >> 20, mtotal >> 20);
        }
        s.refused.insert(w->data);
        return false;
    }
    uint32_t nbad = 0;
    const int km = q4g_to_tiles(w, tmp, stream, 63, &nbad);
    if (km == 0) {
        // not the fp16 pairs of a model trained with them: no tiles, the rows and their path stay
        static int said = 0;
        if (said++ < 4) {
            GGML_LOG_WARN("%s: %s (%lld x %lld) is not made of fp16 {scale, offset} pairs (%u blocks of %lld): it keeps its rows\n", __func__, w->name,
                    (long long) w->ne[0], (long long) w->ne[1], nbad, (long long) (w->ne[0] / 256 * w->ne[1]));
        }
        CUDA_CHECK(cudaFree(tmp));
        s.refused.insert(w->data);
        return false;
    }
    CUDA_CHECK(cudaFree(tmp));
    s.placed[(const char *) w->data] = nb;
    if (km == 1) {
        s.km1.insert(w->data);
    } else {
        s.km1.erase(w->data);
    }
    q4g_epoch.fetch_add(1, std::memory_order_relaxed);
    fresh = true;
    return true;
}
// GGML_CUDA_Q4G_TILES_CHECK: the readers of the buffer on a weight just placed. rows: its bytes before
static void q4g_check_readers(const ggml_tensor * w, const std::vector<char> & rows) {
    const size_t nb = rows.size(), off = nb / 3 & ~(size_t) 15, len = std::min(nb - off, (size_t) 4096 + 136);
    std::vector<char> back(nb), part(len), tiles0(nb), tiles1(nb);
    ggml_cuda_q4g_tiles_read(w, back.data(), 0, nb, 1, 0, 0);
    ggml_cuda_q4g_tiles_read(w, part.data(), off, len, 1, 0, 0);
    CUDA_CHECK(cudaMemcpy(tiles0.data(), w->data, nb, cudaMemcpyDeviceToHost));
    { const ggml_cuda_q4g_tiles_write wr(w); }
    CUDA_CHECK(cudaMemcpy(tiles1.data(), w->data, nb, cudaMemcpyDeviceToHost));
    fprintf(stderr, "Q4G_READERS %s: get %s, get at an offset %s, write round trip %s\n", w->name, memcmp(back.data(), rows.data(), nb) ? "DIFFERS" : "same",
            memcmp(part.data(), rows.data() + off, len) ? "DIFFERS" : "same", memcmp(tiles0.data(), tiles1.data(), nb) ? "DIFFERS" : "same");
}

void ggml_cuda_q4g_tiles_release(const void * base, const size_t size) {
    if (!q4g_on()) {
        return;
    }
    auto & s = q4g();
    std::lock_guard<std::mutex> lock(s.mutex);
    for (auto it = s.placed.begin(); it != s.placed.end();) {
        const char * p = it->first;
        it = p >= (const char *) base && p < (const char *) base + size ? s.placed.erase(it) : std::next(it);
    }
    for (auto it = s.refused.begin(); it != s.refused.end();) {
        const char * p = (const char *) *it;
        it = p >= (const char *) base && p < (const char *) base + size ? s.refused.erase(it) : std::next(it);
    }
}

// the readers and writers of the buffer (get_tensor, set_tensor, a copy): rare, each through a buffer of a part of the weight
static const ggml_tensor * q4g_placed_base(const ggml_tensor * t) {
    if (!q4g_on() || !t) {
        return nullptr;
    }
    const ggml_tensor * b = t->view_src ? t->view_src : t;
    if (b->type != GGML_TYPE_Q4_G || !b->data) {
        return nullptr;
    }
    auto & s = q4g();
    std::lock_guard<std::mutex> lock(s.mutex);
    const auto it = s.placed.find((const char *) b->data);
    return it != s.placed.end() && ggml_nbytes(b) == it->second ? b : nullptr;
}
bool ggml_cuda_q4g_tiles_any(const ggml_tensor * t) { return q4g_placed_base(t) != nullptr; }
void ggml_cuda_q4g_tiles_read(const ggml_tensor * t, void * data, const size_t offset, const size_t size, const size_t n_copies,
        const size_t stride_tensor, const size_t stride_data) {
    const ggml_tensor * b = q4g_placed_base(t);
    GGML_ASSERT(b);
    const size_t rows = q4g_rows_size(b), nb = ggml_nbytes(b), at = (size_t) ((const char *) t->data - (const char *) b->data) + offset;
    char * tmp = nullptr;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMalloc((void **) &tmp, q4g_part_size(b)));
    size_t lo = 0, hi = 0;   // the bytes of b's rows that tmp holds
    for (size_t c = 0; c < std::max(n_copies, (size_t) 1); ++c) {
        for (size_t done = 0; done < size;) {
            const size_t o = at + (n_copies > 1 ? c * stride_tensor : 0) + done;
            if (o < lo || o >= hi) {
                const int64_t first = (int64_t) (o / rows), n = std::min(q4g_part_tiles(b), b->ne[1] / 16 - first);
                lo = first * rows;
                hi = std::min(lo + n * rows, nb);
                q4g_rows(b, first, n, tmp, nullptr);
            }
            const size_t n = std::min(size - done, hi - o);
            CUDA_CHECK(cudaMemcpy((char *) data + (n_copies > 1 ? c * stride_data : 0) + done, tmp + (o - lo), n, cudaMemcpyDeviceToHost));
            done += n;
        }
    }
    CUDA_CHECK(cudaFree(tmp));
}
ggml_cuda_q4g_tiles_write::ggml_cuda_q4g_tiles_write(const ggml_tensor * t) : b(q4g_placed_base(t)) {
    if (b) {
        char * tmp = nullptr;
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMalloc((void **) &tmp, q4g_part_size(b)));
        q4g_to_rows(b, tmp, nullptr);
        CUDA_CHECK(cudaFree(tmp));
    }
}
ggml_cuda_q4g_tiles_write::~ggml_cuda_q4g_tiles_write() {
    if (b) {
        char * tmp = nullptr;
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMalloc((void **) &tmp, q4g_part_size(b)));
        const int km = q4g_to_tiles(b, tmp, nullptr);
        if (km != 0) {
            auto & s = q4g();
            std::lock_guard<std::mutex> lock(s.mutex);
            if (km == 1) {
                s.km1.insert(b->data);
            } else {
                s.km1.erase(b->data);
            }
        } else {
            // what was written is not made of fp16 pairs: the rows stay, and the graphs captured on the tiles are stale
            auto & s = q4g();
            std::lock_guard<std::mutex> lock(s.mutex);
            s.placed.erase((const char *) b->data);
            s.refused.insert(b->data);
            q4g_epoch.fetch_add(1, std::memory_order_relaxed);
        }
        CUDA_CHECK(cudaFree(tmp));
    }
}

ggml_cuda_q4g_tiles_plain::ggml_cuda_q4g_tiles_plain(ggml_backend_cuda_context & ctx, const ggml_tensor * w) : w(w), mem(ctx.pool()) {
    const bool part = w && ggml_cuda_q4g_tiles_part(w);
    if (part && !(w->view_src && q4g_placed_base(w))) {
        GGML_ABORT("%s: %s reads a part of a weight in tiles without being its view (GGML_CUDA_Q4G_TILES=0 avoids it)", __func__, w->name);
    }
    if (w && (part || ggml_cuda_q4g_tiles_is(w))) {
        const ggml_tensor * b = part ? w->view_src : w;
        const size_t rows = q4g_rows_size(b), at = (size_t) ((const char *) w->data - (const char *) b->data);
        const int64_t lo = (int64_t) (at / rows), hi = std::min<int64_t>((at + ggml_nbytes(w) + rows - 1) / rows, b->ne[1] / 16);   // the tiles w lies in
        char * r = mem.alloc((hi - lo) * rows);
        q4g_rows(b, lo, hi - lo, r, ctx.stream());
        t = *w;
        t.data = r + (at - lo * rows);
        t.view_src = nullptr; t.view_offs = 0;
        this->w = &t;
        auto & s = q4g();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.rows.insert(t.data);
    }
}
ggml_cuda_q4g_tiles_plain::~ggml_cuda_q4g_tiles_plain() {
    if (w == &t) {
        auto & s = q4g();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.rows.erase(t.data);
    }
}

// the largest magnitude of each part of each row: grid (rows, parts), 256 threads; peak [row * parts + part]
static __global__ void q4g_peak(const float * __restrict__ x, const int64_t ldx, const int Kp, const int parts, float * __restrict__ peak) {
    __shared__ float sm[8];
    const float4 * r = (const float4 *) (x + blockIdx.x * ldx + (int64_t) blockIdx.y * Kp);
    float m = 0.0f;
    for (int j = threadIdx.x; j < Kp / 4; j += blockDim.x) {
        const float4 v = r[j];
        m = fmaxf(fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y))), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    if (!(threadIdx.x & 31)) {
        sm[threadIdx.x >> 5] = m;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            m = fmaxf(m, sm[w]);
        }
        peak[blockIdx.x * parts + blockIdx.y] = m;
    }
}
void ggml_cuda_q4g_tiles_peaks(const float * x, const int64_t ldx, const int64_t K, const int64_t T, const int parts, float * peak, cudaStream_t stream) {
    q4g_peak<<<dim3((unsigned) T, (unsigned) parts), 256, 0, stream>>>(x, ldx, (int) (K / parts), parts, peak);
    CUDA_CHECK(cudaGetLastError());
}

// The parts of an activation that each have a scale of their own: the tensors of equal widths concatenated into it (the
// layers that a DFlash draft reads: one product a layer in QEngine, "so that every tap can have an INT8 scale of its own")
static void q4g_leaves(const ggml_tensor * t, std::vector<int64_t> & v) {
    if (t->op == GGML_OP_CONCAT && ggml_get_op_params_i32(t, 0) == 0 && v.size() < 64) {
        q4g_leaves(t->src[0], v);
        q4g_leaves(t->src[1], v);
    } else {
        v.push_back(t->ne[0]);
    }
}
int ggml_cuda_q4g_tiles_parts(const ggml_tensor * src1) {
    std::vector<int64_t> v;
    q4g_leaves(src1, v);
    if (v.size() < 2 || v.size() > 32 || v[0] % 256 != 0 || !q4g_row_threads(v[0]) || v[0] * (int64_t) v.size() != src1->ne[0]) {
        return 1;
    }
    for (const int64_t k : v) {
        if (k != v[0]) {
            return 1;
        }
    }
    return (int) v.size();
}

template <int NW, bool GLU, bool SPAN> static void q4g_launch_nw(const vt::Args & a, const unsigned grid, cudaStream_t stream) {
    if (ggml_cuda_q4g_tiles_tok()) {
        vt::vt_small<1, NW, GLU, SPAN, float, true><<<grid, NW * (GLU ? 64 : 32), 0, stream>>>(a);
    } else {
        vt::vt_small<1, NW, GLU, SPAN, float, false><<<grid, NW * (GLU ? 64 : 32), 0, stream>>>(a);
    }
}
template <bool SPAN> static void q4g_launch(const vt::Args & a, const int nw, const bool glu, cudaStream_t stream) {
    unsigned grid = (unsigned) a.p[0].tiles;   // vt::tiles_of
    for (int i = 1; i < a.np && !glu; ++i) {
        grid += (unsigned) a.p[i].tiles;
    }
    if (glu) {
        if (nw == 2) { q4g_launch_nw<2, true, SPAN>(a, grid, stream); } else { q4g_launch_nw<4, true, SPAN>(a, grid, stream); }
    } else if (nw == 2) {
        q4g_launch_nw<2, false, SPAN>(a, grid, stream);
    } else if (nw == 4) {
        q4g_launch_nw<4, false, SPAN>(a, grid, stream);
    } else {
        q4g_launch_nw<8, false, SPAN>(a, grid, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_q4g_tiles_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, float * const * dst, const int64_t * ld,
        const int n, const ggml_tensor * src1, const bool glu, const float * bias, const int64_t ldb) {
    const int64_t K = src1->ne[0], T = src1->ne[1];
    if (n < 1 || n > 4 || (glu && n != 2) || T < 1 || T > 8 || src1->type != GGML_TYPE_F32 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || (uintptr_t) src1->data % 16 != 0 || src1->nb[1] % 16 != 0 || K % 512 != 0) {
        return false;
    }
    for (int m = 0; m < n; m++) {
        if (w[m]->ne[0] != K || (glu && w[m]->ne[1] != w[0]->ne[1]) || !ggml_cuda_q4g_tiles_is(w[m])) {
            return false;
        }
    }
    cudaStream_t stream = ctx.stream();
    const int ldt = 8;
    const bool tok = ggml_cuda_q4g_tiles_tok();
    const int parts = n == 1 && tok ? ggml_cuda_q4g_tiles_parts(src1) : 1;   // a scale a token and a part
    const int64_t Kp = K / parts, ldx = src1->nb[1] / sizeof(float);
    const int threads = q4g_row_threads(Kp);
    if (!threads) {
        return false;
    }
    ggml_cuda_pool_alloc<int8_t> q(ctx.pool(), (size_t) T * K);
    ggml_cuda_pool_alloc<float>  sc(ctx.pool(), (size_t) vt::scales_len((int) K, ldt, tok) + parts * ldt);
    float * peak = sc.get() + vt::scales_len((int) K, ldt, tok);
    vt::Args a{};
    a.np = n; a.K = (int) K; a.T = (int) T; a.ldt = ldt; a.q = q.get(); a.glu = glu; a.xs = sc.get();
    for (int m = 0; m < n; m++) {
        a.p[m].w = (const uint4 *) w[m]->data; a.p[m].dst = dst[glu ? 0 : m]; a.p[m].ld = ld[glu ? 0 : m]; a.p[m].tiles = (int) (w[m]->ne[1] / 16);
    }
    if (!tok) {
        vt::vt_quantize<false>((const float *) src1->data, ldx, (int) K, (int) T, q.get(), sc.get(), nullptr, ldt, false, stream);
        CUDA_CHECK(cudaGetLastError());
    }
    for (int p = 0; p < parts && tok; p++) {
        vt::vt_quant_row<<<(unsigned) T, threads, 0, stream>>>((const float *) src1->data + p * Kp, ldx, (int) Kp, q.get() + p * Kp, K,
                sc.get() + p * (Kp / 256) * ldt, peak + p * ldt, ldt);
        CUDA_CHECK(cudaGetLastError());
    }
    // warps a tile (measured in a simulator of the pass on a 3090): 2, each on neighbouring groups, everywhere.
    // GGML_CUDA_Q4G_TILES_NW="multi,glu,one,span" overrides (2, 4 or 8; the GLU 2 or 4; span 0: every NW-th group)
    static int nws[4] = { -1, 0, 0, 0 };
    if (nws[0] < 0) {
        nws[0] = 2; nws[1] = 2; nws[2] = 2; nws[3] = 1;
        if (const char * e = getenv("GGML_CUDA_Q4G_TILES_NW")) {
            sscanf(e, "%d,%d,%d,%d", &nws[0], &nws[1], &nws[2], &nws[3]);
        }
    }
    const int nw = glu ? nws[1] : n > 1 ? nws[0] : nws[2];
    for (int p = 0; p < parts; p++) {
        // a part: its groups of columns at its scale, added to the parts before it
        a.g0 = (int) (p * (Kp / 256)); a.gn = (int) (Kp / 256); a.peak = peak + p * ldt;
        a.p[0].bias = p ? dst[0] : bias; a.p[0].ldb = p ? ld[0] : ldb;
        if (nws[3]) { q4g_launch<true>(a, nw, glu, stream); } else { q4g_launch<false>(a, nw, glu, stream); }
    }
    return true;
}
#else
bool ggml_cuda_q4g_tiles_class(ggml_type, int, int64_t, int64_t) { return false; }
bool ggml_cuda_q4g_tiles_get(ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
bool ggml_cuda_q4g_tiles_is(const ggml_tensor *) { return false; }
bool ggml_cuda_q4g_tiles_refused(const ggml_tensor *) { return false; }
uint64_t ggml_cuda_q4g_tiles_epoch() { return 0; }
bool ggml_cuda_q4g_tiles_part(const ggml_tensor *) { return false; }
void ggml_cuda_q4g_tiles_release(const void *, size_t) {}
int  ggml_cuda_q4g_tiles_tmax() { return 8; }
ggml_cuda_q4g_tiles_plain::ggml_cuda_q4g_tiles_plain(ggml_backend_cuda_context & ctx, const ggml_tensor * w) : w(w), mem(ctx.pool()) {}
ggml_cuda_q4g_tiles_plain::~ggml_cuda_q4g_tiles_plain() {}
bool ggml_cuda_q4g_tiles_mul(ggml_backend_cuda_context &, const ggml_tensor * const *, float * const *, const int64_t *, int, const ggml_tensor *, bool, const float *, int64_t) { return false; }
bool ggml_cuda_q4g_tiles_check() { return false; }
bool ggml_cuda_q4g_tiles_any(const ggml_tensor *) { return false; }
void ggml_cuda_q4g_tiles_read(const ggml_tensor *, void *, size_t, size_t, size_t, size_t, size_t) {}
int  ggml_cuda_q4g_tiles_parts(const ggml_tensor *) { return 1; }
void ggml_cuda_q4g_tiles_peaks(const float *, int64_t, int64_t, int64_t, int, float *, cudaStream_t) {}
ggml_cuda_q4g_tiles_write::ggml_cuda_q4g_tiles_write(const ggml_tensor *) : b(nullptr) {}
ggml_cuda_q4g_tiles_write::~ggml_cuda_q4g_tiles_write() {}
#endif
