// GGML_CUDA_Q4G_TILES (q4g-tiles.cuh): Q4_G weights in tiles of 16 rows in place of their rows, and the products of a
// verification pass on them, the activations in INT8 with a scale a token. The tiles and the kernels (vtiles.cuh) derive from QEngine's k_verify_t (MIT License,
// Copyright (c) 2026 Krzysztof Jagus; the license text is in vtiles.cuh).
#include "q4g-tiles.cuh"
#include "dflash-screen.cuh"
#include <mutex>
#include <atomic>
#include <map>
#include <unordered_set>
#include <vector>

#if !defined(GGML_USE_MUSA)
#if defined(GGML_USE_HIP)
#include "vtiles-amd.cuh"
#else
#include "vtiles.cuh"
#include "vchunk.cuh"
#endif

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
#if !defined(GGML_USE_HIP)
    if (ggml_cuda_head_planes_is(w)) {   // rare (a host's read, a reader of rows): through the tiles
        uint4 * tmp = nullptr;
        CUDA_CHECK(cudaMalloc((void **) &tmp, n * q4g_tile_size(w)));
        ggml_cuda_head_planes_join((const uint4 *) ((const char *) w->data + t * q4g_tile_size(w)), tmp, (int) n, stream);
        vt::vt_unpack16<<<(unsigned) n, 32, 0, stream>>>(tmp, w->ne[0] / 256, (vt::BlkG *) dst, q4g_km(w));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(tmp));
        return;
    }
#endif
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
struct q4g_state {
    std::mutex mutex;
    std::map<const char *, size_t>   placed;    // the weights in tiles: data -> bytes
    std::unordered_set<const void *> km1;       // those whose mins were rounded with m0 = 1 (a DFlash draft)
    std::unordered_set<const void *> rows;      // the rows written back for a reader (ggml_cuda_q4g_tiles_plain): never placed
    std::unordered_set<const void *> planes;    // among the placed: an LM head whose codes lie in two planes of bits (dflash-screen.cu); its products are ggml_cuda_head_planes_mul's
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
// the drafter's features of a prompt (five tensors side by side) in its kernel too, their INT8 rows from the five tensors. GGML_CUDA_Q4G_CAT_CHUNK=0: MMQ behind the concatenation
static constexpr int Q4G_CAT_K = 33280;
static bool q4g_cat_chunk() {
    static const bool on = !getenv("GGML_CUDA_Q4G_CAT_CHUNK") || atoi(getenv("GGML_CUDA_Q4G_CAT_CHUNK")) != 0;
    return on;
}
int ggml_cuda_q4g_tiles_tmax() {
    static const bool ring = !getenv("GGML_CUDA_Q4G_RING") || atoi(getenv("GGML_CUDA_Q4G_RING")) != 0;   // above 32 tokens: vt_ring alone (q4g_ring_rows)
    return ring ? 64 : 32;
}   // more tokens: MMQ with the loader of tiles, or a prompt's kernel
#if defined(GGML_USE_HIP)
// RDNA3: the same kernel, blocks of 64 tokens: a weight in tiles never goes to MMQ
bool ggml_cuda_q4g_tiles_chunk(const ggml_tensor * w, const int64_t T) {
    return T > ggml_cuda_q4g_tiles_tmax() && T <= 65536 && w->ne[2] == 1 && w->ne[3] == 1 &&
        ggml_cuda_q4g_tiles_class(w->type, ggml_cuda_info().devices[ggml_cuda_get_device()].cc, w->ne[0], w->ne[1]) && !ggml_cuda_q4g_tiles_refused(w);
}
static bool q4g_card(const int cc) { return GGML_CUDA_CC_IS_RDNA3(cc); }
#else
bool ggml_cuda_q4g_tiles_chunk(const ggml_tensor * w, const int64_t T) {
    static const bool on = !getenv("GGML_CUDA_Q4G_CHUNK") || atoi(getenv("GGML_CUDA_Q4G_CHUNK")) != 0;
    return on && T > 64 && T <= 65536 && w->type == GGML_TYPE_Q4_G && (w->ne[0] == 4096 || w->ne[0] == 6656 || w->ne[0] == 19968 || (w->ne[0] == Q4G_CAT_K && q4g_cat_chunk())) && w->ne[1] % 256 == 0 &&
        w->ne[2] == 1 && w->ne[3] == 1 && ggml_cuda_q4g_tiles_class(w->type, ggml_cuda_info().devices[ggml_cuda_get_device()].cc, w->ne[0], w->ne[1]) &&
        !ggml_cuda_q4g_tiles_refused(w);
}
static bool q4g_card(const int cc) { return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE; }
#endif

bool ggml_cuda_q4g_tiles_class(const ggml_type type, const int cc, const int64_t ne00, const int64_t ne01) {
    return q4g_on() && type == GGML_TYPE_Q4_G && q4g_card(cc) && ne01 >= 16 && ne01 <= 262144 &&
        ne01 % 16 == 0 && ne00 > 0 && ne00 % 512 == 0 && ggml_cuda_info().device_count == 1;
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
    return it != s.placed.end() && ggml_nbytes(w) == it->second && s.planes.count(w->data) == 0;   // itself, or a view of the whole
}
bool ggml_cuda_head_planes_is(const ggml_tensor * w) {
    if (w->type != GGML_TYPE_Q4_G || !q4g_on()) {
        return false;
    }
    auto & s = q4g();
    std::lock_guard<std::mutex> lock(s.mutex);
    return !s.planes.empty() && s.planes.count(w->data) != 0;
}
#if !defined(GGML_USE_HIP)
// the head's tiles in planes from now on, in place part by part; no graph under capture
bool ggml_cuda_head_planes_make(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!ggml_cuda_q4g_tiles_get(ctx, w)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t nt = w->ne[1] / 16, part = std::max<int64_t>(Q4G_PART / q4g_tile_size(w), 1);
    char * tmp = nullptr;
    if (cudaMalloc((void **) &tmp, part * q4g_tile_size(w)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    for (int64_t t = 0; t < nt; t += part) {
        const int64_t n = std::min(part, nt - t);
        char * at = (char *) w->data + t * q4g_tile_size(w);
        ggml_cuda_head_planes_split((const uint4 *) at, (uint4 *) tmp, (int) n, stream);
        CUDA_CHECK(cudaMemcpyAsync(at, tmp, n * q4g_tile_size(w), cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
    auto & s = q4g();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.planes.insert(w->data);
    q4g_epoch.fetch_add(1, std::memory_order_relaxed);
    return true;
}
#else
bool ggml_cuda_head_planes_make(ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
#endif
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
        return ggml_nbytes(w) == s.placed[(const char *) w->data] && s.planes.count(w->data) == 0;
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
        // not the fp16 pairs of a model trained with them: not the tiles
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
        const bool in = p >= (const char *) base && p < (const char *) base + size;
        if (in) { s.planes.erase(p); }
        it = in ? s.placed.erase(it) : std::next(it);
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
        auto & s = q4g();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.planes.erase(b->data)) {   // plain tiles again afterwards
            q4g_epoch.fetch_add(1, std::memory_order_relaxed);
        }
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
    if (w && (part || ggml_cuda_q4g_tiles_is(w) || ggml_cuda_head_planes_is(w))) {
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

// where the word of the columns 4 k .. 4 k + 3 of an INT8 row lies: in a group of 64 columns [k % 4][k / 4] for NVIDIA's fragments, in its place on RDNA3
static __device__ __forceinline__ int q4g_word(const int k) {
#if defined(GGML_USE_HIP)
    return k;
#else
    return (k & ~15) + (k & 3)*4 + ((k >> 2) & 3);
#endif
}
// The weights the next products ask for first, into the L2 beside a row kernel that leaves the DRAM idle (QEngine's warm_up): the launch gets a block an SM, those
// past its rows load the first group of 256 columns of each warp's share, tile after tile, 2 MiB in all. Real loads, one in flight a thread. GGML_CUDA_Q4G_WARM=0: none
struct q4g_warm { const uint4 * w[4]; int tiles[4]; int n, parts, G; };
static __device__ __forceinline__ void q4g_warm_up(const q4g_warm & a, const int block, const int blocks, uint32_t * keep) {   // keep: shared, the loads need a use
    int all = 0;
    for (int m = 0; m < a.n; m++) {
        all += a.tiles[m];
    }
    uint32_t v = 0;
    for (int i = block*blockDim.x + threadIdx.x; i < all * a.parts * 64; i += blocks*blockDim.x) {
        int u = (i >> 6) / a.parts, m = 0;
        while (m + 1 < a.n && u >= a.tiles[m]) {
            u -= a.tiles[m++];
        }
        const uint4 * p = a.w[m] + (int64_t) u * a.G * 132 + a.G*4 + (int64_t) ((i >> 6) % a.parts * a.G / a.parts) * 128 + (i & 63)*2;
        v = ((const uint32_t *) p)[v == 0x7a3c19e5u];
    }
    if (v == 0x7a3c19e5u) {
        *keep = v;
    }
}
static unsigned q4g_warm_set(q4g_warm & a, const ggml_tensor * const * w, const int n, const int64_t T, const int device) {   // the blocks of the launch
#if defined(GGML_USE_HIP)
    a.n = 0;
    return (unsigned) T;
#else
    static const bool on = !getenv("GGML_CUDA_Q4G_WARM") || atoi(getenv("GGML_CUDA_Q4G_WARM")) != 0;
    static int sms = 0;   // one device only (ggml_cuda_q4g_tiles_class)
    if (sms == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    }
    a.n = 0; a.G = (int) (w[0]->ne[0] / 256); a.parts = n == 2 && T > 8 ? 1 : n == 1 && w[0]->ne[1] / 16 < 2*sms ? 8 : 2;   // the ring's units, or the warps of a tile (ggml_cuda_q4g_tiles_mul)
    if (!on || n < 1 || n > 4 || T >= sms) {
        return (unsigned) T;
    }
    int left = 1024 / a.parts;
    for (int m = 0; m < n; m++) {
        if (w[m]->ne[0] != w[0]->ne[0] || !ggml_cuda_q4g_tiles_is(w[m])) {
            break;
        }
        a.w[a.n] = (const uint4 *) w[m]->data;
        a.tiles[a.n] = std::min((int) (w[m]->ne[1] / 16), n == 2 ? 512 / a.parts : left);
        left -= a.tiles[a.n++];
    }
    return a.n > 0 ? (unsigned) sms : (unsigned) T;
#endif
}
// ggml_cuda_q4g_tiles_residual: a block a token, 4 columns a thread and a pass (VPT passes), the sums in the order of rms_norm_f32
struct q4g_residual_args {
    const float * y, * wpost, * add, * wpre;
    float * res, * h;
    int8_t * q;
    float * xs, * amax;
    int64_t ldy, lda, ldq;
    float eps1, eps2;
    int K, ldt, T;
    q4g_warm warm;
};
static __device__ __forceinline__ float q4g_dot(const float4 v) { return v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w; }
// the INT8 rows as vt::words writes them: in a group of 64 columns, the word [k % 4][k / 4] at k. v: 4 columns a thread and a pass, zeros past the row
// a scale a token, the training's rounding; sm: a float a warp
template <int BS, int VPT> static __device__ __forceinline__ void q4g_put(const float4 (&v)[VPT], int8_t * q, float * xs, const int ldt, const int K, const int row, float * sm) {
    __shared__ int sums[VPT][32];
    const int tid = threadIdx.x, n4 = K / 4;
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < VPT; k++) {
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v[k].x), fabsf(v[k].y)), fmaxf(fabsf(v[k].z), fabsf(v[k].w))));
    }
    __syncthreads();
    m = block_reduce<block_reduce_method::MAX, BS>(m, sm);
    const float scale = vt::tok_scale(m), inv = 1.0f / scale;
    if (tid == 0) {
        xs[row - ldt] = scale;
    }
#pragma unroll
    for (int k = 0; k < VPT; k++) {
        const int i = tid + k*BS;
        int sum = 0;
        if (i < n4) {
            const float  x[4] = { v[k].x, v[k].y, v[k].z, v[k].w };
            uint32_t c4 = 0;
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const int c = max(-127, min(127, __float2int_rn(x[b] * inv)));
                sum += c;
                c4  |= (uint32_t) (c & 255) << 8*b;
            }
            ((uint32_t *) (q + (int64_t) row*K))[q4g_word(i)] = c4;
        }
        sum = warp_reduce_sum(sum);
        if ((tid & 31) == 0) {
            sums[k][tid >> 5] = sum;
        }
    }
    __syncthreads();
    if (tid < BS / 64) {
#pragma unroll
        for (int k = 0; k < VPT; k++) {
            const int g = tid + k*(BS / 64);
            if (g < K / 256) {
                xs[(int64_t) g*ldt + row] = (float) (sums[k][2*tid] + sums[k][2*tid + 1]);
            }
        }
    }
}
template <int BS, int VPT> static __global__ void __launch_bounds__(BS) q4g_residual(const q4g_residual_args a) {
    __shared__ float sm[32];
    if ((int) blockIdx.x >= a.T) {
        q4g_warm_up(a.warm, blockIdx.x - a.T, gridDim.x - a.T, (uint32_t *) sm);
        return;
    }
    const int row = blockIdx.x, tid = threadIdx.x, n4 = a.K / 4;
    float4 v[VPT], p[VPT], r[VPT], w[VPT];
    float  s = 0.0f;
#pragma unroll
    for (int k = 0; k < VPT; k++) {
        const int i = tid + k*BS;
        v[k] = p[k] = r[k] = w[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < n4) {
            v[k] = ((const float4 *) (a.y + row*a.ldy))[i];
            p[k] = ((const float4 *) a.wpost)[i];
            r[k] = ((const float4 *) (a.add + row*a.lda))[i];
            w[k] = ((const float4 *) a.wpre)[i];
        }
    }
#pragma unroll
    for (int k = 0; k < VPT; k++) {
        if (tid + k*BS < n4) {
            s += q4g_dot(v[k]);
        }
    }
    s = block_reduce<block_reduce_method::SUM, BS>(s, sm);
    const float s1 = rsqrtf(s / a.K + a.eps1);
    s = 0.0f;
#pragma unroll
    for (int k = 0; k < VPT; k++) {
        const int i = tid + k*BS;
        if (i < n4) {
            v[k] = make_float4(s1*v[k].x*p[k].x + r[k].x, s1*v[k].y*p[k].y + r[k].y, s1*v[k].z*p[k].z + r[k].z, s1*v[k].w*p[k].w + r[k].w);
            ((float4 *) (a.res + (int64_t) row*a.K))[i] = v[k];
            s += q4g_dot(v[k]);
        }
    }
    __syncthreads();
    s = block_reduce<block_reduce_method::SUM, BS>(s, sm);
    const float s2 = rsqrtf(s / a.K + a.eps2);
#pragma unroll
    for (int k = 0; k < VPT; k++) {
        const int i = tid + k*BS;
        if (i < n4) {
            v[k] = make_float4(s2*v[k].x*w[k].x, s2*v[k].y*w[k].y, s2*v[k].z*w[k].z, s2*v[k].w*w[k].w);
            if (a.h) {
                ((float4 *) (a.h + (int64_t) row*a.K))[i] = v[k];
            }
        }
    }
    q4g_put<BS, VPT>(v, a.q, a.xs, a.ldt, a.K, row, sm);
    if (tid == 0) {
        a.amax[row] = 0.0f;   // for the GLU that may follow
    }
}
// The same launches in the shape of QEngine's k_residual and k_conv_in: 32 NW threads take 16 columns each and go over the row once (q4g_residual<1024, 2>
// takes 32 warps and two passes for the 13 x 512 columns of Muse Glimmer, and holds registers for both). Rows in their natural order: a thread's columns
// are the quads warp * 128 + i * 32 + lane, i = 0 .. 3, a warp's loads 512 bytes in a row. A 3090, 16 rows, in the server: 6.1 -> 5.0 us a launch, 1.4 -> 1.15 mJ with warm
// caches. The sums add the columns in another order than rms_norm_f32. GGML_CUDA_Q4G_ROWS16=0: the kernels above
template <int NW, bool MAX> static __device__ __forceinline__ float q4g_all16(float v, float * sm) {   // of the block; sm is free again behind the next barrier
    v = MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) {
        sm[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    v = 0.0f;
#pragma unroll
    for (int i = 0; i < NW; i++) {
        v = MAX ? fmaxf(v, sm[i]) : v + sm[i];
    }
    return v;
}
template <int NW> static __device__ __forceinline__ void q4g_put16(const float4 (&v)[4], int8_t * q, const int64_t ldq, float * xs, const int ldt, const int row, float * sm) {   // as q4g_put
    const int at = (threadIdx.x >> 5) * 128 + (threadIdx.x & 31);
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    __syncthreads();
    const float scale = vt::tok_scale(q4g_all16<NW, true>(m, sm)), inv = 1.0f / scale;
    if (threadIdx.x == 0) {
        xs[row - ldt] = scale;
    }
    uint32_t * o = (uint32_t *) (q + row * ldq);
    int sum[2] = { 0, 0 };   // of 256 columns each: the lanes at i = 0, 1 and at i = 2, 3
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float x[4] = { v[i].x, v[i].y, v[i].z, v[i].w };
        const int   k    = at + i*32;
        uint32_t    c4   = 0;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const int c = max(-127, min(127, __float2int_rn(x[b] * inv)));
            sum[i >> 1] += c;
            c4 |= (uint32_t) (c & 255) << 8*b;
        }
        o[q4g_word(k)] = c4;
    }
    const int s0 = warp_reduce_sum(sum[0]), s1 = warp_reduce_sum(sum[1]);
    if ((threadIdx.x & 31) == 0) {
        float * p = xs + (size_t) (threadIdx.x >> 5) * 2 * ldt + row;
        p[0] = (float) s0; p[ldt] = (float) s1;
    }
}
// HALF: the rows of y in bf16, each in the first half of its place
template <int NW, bool HALF = false> static __global__ void __launch_bounds__(NW * 32) q4g_residual16(const q4g_residual_args a) {
    __shared__ float sm[NW];
    if ((int) blockIdx.x >= a.T) {
        q4g_warm_up(a.warm, blockIdx.x - a.T, gridDim.x - a.T, (uint32_t *) sm);
        return;
    }
    const int row = blockIdx.x, at = (threadIdx.x >> 5) * 128 + (threadIdx.x & 31);
    float4 u[4], x[4], post[4], pre[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int k = at + i*32;
        if constexpr (HALF) {
            const uint2 b = ((const uint2 *) (a.y + row*a.ldy))[k];
            u[i] = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
        } else {
            u[i] = ((const float4 *) (a.y + row*a.ldy))[k];
        }
        post[i] = ((const float4 *) a.wpost)[k];
        x[i]    = ((const float4 *) (a.add + row*a.lda))[k];
        pre[i]  = ((const float4 *) a.wpre)[k];
    }
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        s += q4g_dot(u[i]);
    }
    const float s1 = rsqrtf(q4g_all16<NW, false>(s, sm) / a.K + a.eps1);   // (its barrier: every load of the row is behind it, the writes below may lie on the inputs)
    s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        x[i] = make_float4(s1*u[i].x*post[i].x + x[i].x, s1*u[i].y*post[i].y + x[i].y, s1*u[i].z*post[i].z + x[i].z, s1*u[i].w*post[i].w + x[i].w);
        s += q4g_dot(x[i]);
        ((float4 *) (a.res + (int64_t) row*a.K))[at + i*32] = x[i];
    }
    __syncthreads();
    const float s2 = rsqrtf(q4g_all16<NW, false>(s, sm) / a.K + a.eps2);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        x[i] = make_float4(s2*x[i].x*pre[i].x, s2*x[i].y*pre[i].y, s2*x[i].z*pre[i].z, s2*x[i].w*pre[i].w);
        if (a.h) {
            ((float4 *) (a.h + (int64_t) row*a.K))[at + i*32] = x[i];
        }
    }
    q4g_put16<NW>(x, a.q, a.ldq, a.xs, a.ldt, row, sm);
    if (threadIdx.x == 0) {
        a.amax[row] = 0.0f;   // for the GLU that may follow
    }
}
static bool q4g_rows16() {
    static const bool on = !getenv("GGML_CUDA_Q4G_ROWS16") || atoi(getenv("GGML_CUDA_Q4G_ROWS16")) != 0;
    return on;
}
// back to fp32 in place (the residual did not take the rows)
static constexpr int Q4G_HALF_K = 6656;
static __global__ void q4g_half_expand(float * y, const int64_t ld, const int T) {
    __shared__ uint32_t sm[Q4G_HALF_K / 2];
    for (int row = blockIdx.x; row < T; row += gridDim.x) {
        for (int i = threadIdx.x; i < Q4G_HALF_K / 2; i += blockDim.x) { sm[i] = ((const uint32_t *) (y + row*ld))[i]; }
        __syncthreads();
        for (int i = threadIdx.x; i < Q4G_HALF_K / 2; i += blockDim.x) { ((float2 *) (y + row*ld))[i] = make_float2(__uint_as_float(sm[i] << 16), __uint_as_float(sm[i] & 0xffff0000u)); }
        __syncthreads();
    }
}
void ggml_cuda_q4g_half_restore(ggml_backend_cuda_context & ctx) {
    if (const ggml_tensor * y = ctx.q4g_half) {
        q4g_half_expand<<<(unsigned) std::min<int64_t>(y->ne[1], 1024), 256, 0, ctx.stream()>>>((float *) y->data, y->nb[1] / sizeof(float), (int) y->ne[1]);
        CUDA_CHECK(cudaGetLastError());
        ctx.q4g_half = nullptr;
    }
}
static void q4g_residual_launch(const q4g_residual_args & a, const unsigned T, cudaStream_t stream, const bool half = false) {
    if (a.K == 13 * 512 && q4g_rows16()) {
        if (half) {
            q4g_residual16<13, true><<<T, 13 * 32, 0, stream>>>(a);
            return;
        }
        q4g_residual16<13><<<T, 13 * 32, 0, stream>>>(a);
        return;
    }
    if (a.K <= 256 * 4) {
        q4g_residual<256, 1><<<T, 256, 0, stream>>>(a);
    } else if (a.K <= 512 * 4) {
        q4g_residual<512, 1><<<T, 512, 0, stream>>>(a);
    } else if (a.K <= 1024 * 4) {
        q4g_residual<1024, 1><<<T, 1024, 0, stream>>>(a);
    } else if (a.K <= 2048 * 4) {
        q4g_residual<1024, 2><<<T, 1024, 0, stream>>>(a);
    } else {
        q4g_residual<1024, 4><<<T, 1024, 0, stream>>>(a);
    }
}
#if defined(GGML_USE_HIP)
// ---- RDNA3 (vtiles-amd.cuh): one kernel for a pass and for a prompt, blocks of 16, 32 or 64 tokens
static constexpr int Q4G_LDT = 64, Q4G_ACT_K = 19968, Q4G_CHUNK_ROWS = 8192;
static int q4g_ldt(const int64_t T) { return (int) ((T + 63) / 64 * 64); }
static bool q4g_ring_on() { return true; }   // the rows of several matrices side by side (ggml_cuda_q4g_tiles_parts)
static constexpr size_t Q4G_XS = (size_t) vt::scales_len(Q4G_ACT_K, Q4G_LDT) * sizeof(float), Q4G_ACT_SIZE = (size_t) Q4G_LDT * Q4G_ACT_K + Q4G_XS + Q4G_LDT * sizeof(float),
        Q4G_CAT_OFF = Q4G_ACT_SIZE, Q4G_CAT_SIZE = (size_t) Q4G_LDT * Q4G_CAT_K + (size_t) vt::scales_len(Q4G_CAT_K, Q4G_LDT) * sizeof(float);
// a prompt's: the largest values of its rows, then the scales and the sums
static constexpr size_t Q4G_CHUNK_CTR = 0, Q4G_CHUNK_XS = Q4G_CHUNK_ROWS * sizeof(float), Q4G_CHUNK_WS = Q4G_CHUNK_XS + 131 * 2048 * sizeof(float);
static_assert(vt::scales_len(6656, Q4G_CHUNK_ROWS) <= 131 * 2048);
static float * q4g_amax(void * act_buf) { return (float *) ((char *) act_buf + (size_t) Q4G_LDT * Q4G_ACT_K + Q4G_XS); }
#else
template <int NW, bool GLU, bool SPAN, class O = float> static void q4g_launch_nw(const vt::Args & a, const unsigned grid, cudaStream_t stream) {
    if (a.T > 24) {
        vt::vt_small<4, NW, GLU, SPAN, O><<<grid, NW * (GLU ? 64 : 32), 0, stream>>>(a);
    } else if (a.T > 16) {
        vt::vt_small<3, NW, GLU, SPAN, O><<<grid, NW * (GLU ? 64 : 32), 0, stream>>>(a);
    } else if (a.T > 8) {
        vt::vt_small<2, NW, GLU, SPAN, O><<<grid, NW * (GLU ? 64 : 32), 0, stream>>>(a);
    } else {
        vt::vt_small<1, NW, GLU, SPAN, O><<<grid, NW * (GLU ? 64 : 32), 0, stream>>>(a);
    }
}
template <bool SPAN> static void q4g_launch(const vt::Args & a, const int nw, const bool glu, cudaStream_t stream) {
    unsigned grid = (unsigned) a.p[0].tiles;   // vt::tiles_of
    for (int i = 1; i < a.np && !glu; ++i) {
        grid += (unsigned) a.p[i].tiles;
    }
    if (glu) {
        if (a.amax) {
            if (nw == 2) { q4g_launch_nw<2, true, SPAN, __nv_bfloat16>(a, grid, stream); } else { q4g_launch_nw<4, true, SPAN, __nv_bfloat16>(a, grid, stream); }
        } else {
            if (nw == 2) { q4g_launch_nw<2, true, SPAN>(a, grid, stream); } else { q4g_launch_nw<4, true, SPAN>(a, grid, stream); }
        }
    } else if (nw == 2) {
        q4g_launch_nw<2, false, SPAN>(a, grid, stream);
    } else if (nw == 4) {
        q4g_launch_nw<4, false, SPAN>(a, grid, stream);
    } else {
        q4g_launch_nw<8, false, SPAN>(a, grid, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}


static constexpr int Q4G_ACT_K = 16384, Q4G_LDT = 64;
static int q4g_ldt(const int64_t T) { return T > 32 ? Q4G_LDT : T > 16 ? 32 : T > 8 ? 16 : 8; }
// q4g_act_buf: INT8 rows, their scales and sums, the largest values of a GLU's rows, then the ring's counters (at 0 between two launches) and its partial sums
static constexpr size_t Q4G_XS = ((size_t) vt::scales_len(Q4G_ACT_K, Q4G_LDT) * sizeof(float) + 255) / 256 * 256, Q4G_ACT_SIZE = Q4G_LDT * Q4G_ACT_K + Q4G_XS + 256, Q4G_RING_CTR = 4096, Q4G_RING_WS = 6u << 20;   // down at 64 rows in 3 pieces a unit: 4.9 MiB
// a prompt's kernel, ctx.q4g_chunk_buf (6.3 MiB on a 3090): its counters (at 0 between two launches), the largest values of a GLU's rows, the scales and sums of the INT8
// rows that ggml_cuda_q4g_tiles_residual leaves in the place of their fp32 rows, and the kernel's partial sums, a piece a block
typedef vt::ChunkShape<4, 4, 4, 2> q4g_chunk;
static constexpr int Q4G_CHUNK_SMS = 256;   // blocks at most
static constexpr size_t Q4G_CHUNK_CTR = 16384;
static_assert(vt::chunk_ctr(Q4G_CHUNK_SMS) * 4 <= Q4G_CHUNK_CTR);
static constexpr int Q4G_CHUNK_ROWS = 8192;   // more tokens: fp32 rows between the kernels
static constexpr size_t Q4G_CHUNK_XS = Q4G_CHUNK_CTR + Q4G_CHUNK_ROWS * sizeof(float), Q4G_CHUNK_WS = Q4G_CHUNK_XS + 28 * Q4G_CHUNK_ROWS * sizeof(float);
template <bool GLU, int K, class O = float> static void q4g_chunk_launch(const vt::Args & a, const vt::ChunkPlan & pl, char * mem, cudaStream_t stream) {
    static const cudaError_t set = cudaFuncSetAttribute(vt::vt_chunk<4, 4, 4, 2, GLU, K, O>, cudaFuncAttributeMaxDynamicSharedMemorySize, q4g_chunk::SMEM);   // one device (ggml_cuda_q4g_tiles_class)
    CUDA_CHECK(set);
    vt::vt_chunk<4, 4, 4, 2, GLU, K, O><<<pl.grid, q4g_chunk::TH, q4g_chunk::SMEM, stream>>>(a, pl, (unsigned *) mem, (float4 *) (mem + Q4G_CHUNK_WS));
}
static float * q4g_amax(void * act_buf) { return (float *) ((char *) act_buf + Q4G_LDT * Q4G_ACT_K + Q4G_XS); }
// behind the ring's: the INT8 rows of a concatenation (ggml_cuda_q4g_tiles_parts), 1.1 MiB
static constexpr size_t Q4G_CAT_OFF = Q4G_ACT_SIZE + Q4G_RING_CTR + Q4G_RING_WS, Q4G_CAT_SIZE = Q4G_LDT * Q4G_CAT_K + (size_t) vt::scales_len(Q4G_CAT_K, Q4G_LDT) * sizeof(float);
typedef vt::Ring<2, 2, 8, 1> q4g_ring;
// gate and up at 9 to 16 tokens in one block an SM, which reads the activations once for 16 tiles (QEngine's k_prefill): 172 -> 168 us a layer
// in the server, 166 with either kernel when nothing else has written to the L2 (3090, Glimmer). GGML_CUDA_Q4G_RING=0: vt_small
static bool q4g_ring_on() {
    static const bool on = !getenv("GGML_CUDA_Q4G_RING") || atoi(getenv("GGML_CUDA_Q4G_RING")) != 0;
    return on;
}
// gate and up of 17 to 24 and of 25 to 32 tokens (QEngine's shapes)
template <int NT, int TW> static void q4g_ring_wide(const vt::Args & a, const int sms, char * mem, cudaStream_t stream) {
    typedef vt::Ring<2, NT, 8, TW> R;
    static bool set[2] = {};   // one device (ggml_cuda_q4g_tiles_class)
    if (!set[a.amax != nullptr]) {
        CUDA_CHECK(a.amax ? cudaFuncSetAttribute(vt::vt_ring<2, NT, 8, TW, true, __nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, R::SMEM)
                          : cudaFuncSetAttribute(vt::vt_ring<2, NT, 8, TW, true, float>, cudaFuncAttributeMaxDynamicSharedMemorySize, R::SMEM));
        set[a.amax != nullptr] = true;
    }
    const vt::Plan plan = vt::vt_plan<R>(2 * a.p[0].tiles, a.groups, a.T, sms, std::max(1, (int) ((3u << 20) / (R::VT * 16 * a.K / 2))), Q4G_RING_WS);
    if (a.amax) {
        vt::vt_ring<2, NT, 8, TW, true, __nv_bfloat16><<<sms, R::TH, R::SMEM, stream>>>(a, plan, (unsigned *) mem, (uint4 *) (mem + Q4G_RING_CTR));
    } else {
        vt::vt_ring<2, NT, 8, TW, true, float><<<sms, R::TH, R::SMEM, stream>>>(a, plan, (unsigned *) mem, (uint4 *) (mem + Q4G_RING_CTR));
    }
    CUDA_CHECK(cudaGetLastError());
}
// the other products of 33 to 64 tokens (QEngine's shapes: down and the head; Q, K, V and the gate; o), whose rounds would keep less than three stages
template <int MR, int NT, int RW, int TW, class O> static void q4g_ring_any(const vt::Args & a, const int n_tiles, const int sms, char * mem, cudaStream_t stream) {
    typedef vt::Ring<MR, NT, RW, TW> R;
    static const cudaError_t set = cudaFuncSetAttribute(vt::vt_ring<MR, NT, RW, TW, false, O>, cudaFuncAttributeMaxDynamicSharedMemorySize, R::SMEM);   // one device (ggml_cuda_q4g_tiles_class)
    CUDA_CHECK(set);
    const vt::Plan plan = vt::vt_plan<R>(n_tiles, a.groups, a.T, sms, std::max(1, (int) ((3u << 20) / (R::VT * 16 * a.K / 2))), Q4G_RING_WS);
    vt::vt_ring<MR, NT, RW, TW, false, O><<<sms, R::TH, R::SMEM, stream>>>(a, plan, (unsigned *) mem, (uint4 *) (mem + Q4G_RING_CTR));
    CUDA_CHECK(cudaGetLastError());
}
template <class O> static bool q4g_ring_rows(const vt::Args & a, const int n_tiles, const int sms, char * mem, cudaStream_t stream) {
    if (a.T <= 32) {
        return false;
    }
    GGML_ASSERT(a.T <= 64 && mem && sms < 1024);
    if (a.np > 1) {
        if (a.T <= 48) { q4g_ring_any<1, 6, 8, 1, O>(a, n_tiles, sms, mem, stream); } else { q4g_ring_any<2, 4, 4, 2, O>(a, n_tiles, sms, mem, stream); }
    } else if (a.K > 16384 || n_tiles > 16*sms) {
        if (a.T <= 48) { q4g_ring_any<2, 3, 8, 2, O>(a, n_tiles, sms, mem, stream); } else { q4g_ring_any<2, 8, 8, 1, O>(a, n_tiles, sms, mem, stream); }
    } else {
        if (a.T <= 48) { q4g_ring_any<1, 3, 6, 2, O>(a, n_tiles, sms, mem, stream); } else { q4g_ring_any<1, 4, 6, 2, O>(a, n_tiles, sms, mem, stream); }
    }
    return true;
}
// the other products of 17 to 32 tokens in QEngine's round (vt_round): Q, K, V and the gate with 8 warps on a tile each, o and down with two on each of 8 tiles.
// GGML_CUDA_Q4G_ROUND=0, or more than 8 tiles an SM: false, vt_small
template <int NT, int TW, bool HW, class O> static void q4g_round_launch(const vt::Args & a, const int sms, cudaStream_t stream) {
    typedef vt::Round<NT, 8, TW> R;
    static const cudaError_t set = cudaFuncSetAttribute(vt::vt_round<NT, 8, TW, HW, O>, cudaFuncAttributeMaxDynamicSharedMemorySize, R::SMEM);
    CUDA_CHECK(set);
    vt::vt_round<NT, 8, TW, HW, O><<<sms, R::TH, R::SMEM, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
template <class O> static bool q4g_round(const vt::Args & a, const int n_tiles, const int sms, cudaStream_t stream) {
    static const bool on = !getenv("GGML_CUDA_Q4G_ROUND") || atoi(getenv("GGML_CUDA_Q4G_ROUND")) != 0;
    if (!on || a.T <= 16 || a.T > 32 || sms < 64 || n_tiles > 8*sms || n_tiles < 2*sms || a.p[0].bias) {
        return false;
    }
    if (a.np > 1) {
        if (a.T <= 24) { q4g_round_launch<3, 1, false, O>(a, sms, stream); } else { q4g_round_launch<4, 1, false, O>(a, sms, stream); }
    } else {
        if (a.T <= 24) { q4g_round_launch<3, 2, false, O>(a, sms, stream); } else { q4g_round_launch<4, 2, true, O>(a, sms, stream); }
    }
    return true;
}
static void q4g_ring_launch(const vt::Args & a, const int sms, char * mem, cudaStream_t stream) {
    if (a.T > 48) {
        q4g_ring_wide<8, 1>(a, sms, mem, stream);
        return;
    }
    if (a.T > 32) {
        q4g_ring_wide<3, 2>(a, sms, mem, stream);
        return;
    }
    if (a.T > 24) {
        q4g_ring_wide<2, 2>(a, sms, mem, stream);
        return;
    }
    if (a.T > 16) {
        q4g_ring_wide<3, 1>(a, sms, mem, stream);
        return;
    }
    const vt::Plan plan = vt::vt_plan<q4g_ring>(2 * a.p[0].tiles, a.groups, a.T, sms, std::max(1, (int) ((3u << 20) / (q4g_ring::VT * 16 * a.K / 2))), Q4G_RING_WS);
    if (a.amax) {
        vt::vt_ring<2, 2, 8, 1, true, __nv_bfloat16><<<sms, q4g_ring::TH, q4g_ring::SMEM, stream>>>(a, plan, (unsigned *) mem, (uint4 *) (mem + Q4G_RING_CTR));
    } else {
        vt::vt_ring<2, 2, 8, 1, true, float><<<sms, q4g_ring::TH, q4g_ring::SMEM, stream>>>(a, plan, (unsigned *) mem, (uint4 *) (mem + Q4G_RING_CTR));
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif
// A DFlash2 convolution (dflash-conv.cu: the same operations, each rounded on its own) and what follows it, a block a token. RES: res = conv + add,
// h = rms_norm(res) * wpre and h's INT8 rows; otherwise h = conv and its INT8 rows (QEngine's k_sub_in and k_conv_in)
struct q4g_conv_args {
    const float * y, * dyn, * base, * add, * wpre;
    float * res, * h;
    int8_t * q;
    float * xs, * amax;
    float eps;
    int K, ldt, dyn_ne0, n_groups, gsize, bs, n_taps, T;
};
template <int BS, int VPT, bool RES> static __global__ void __launch_bounds__(BS) q4g_conv(const q4g_conv_args a) {
    __shared__ float sm[32];
    const int row = blockIdx.x, tid = threadIdx.x, n4 = a.K / 4, pos = row % a.bs;
    float4 v[VPT], w[VPT];
    float  s = 0.0f;
#pragma unroll
    for (int k = 0; k < VPT; k++) {
        const int i = tid + k*BS;
        v[k] = w[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i >= n4) {
            continue;
        }
        const float * dt = a.dyn + (size_t) row * a.dyn_ne0 + 4*i / a.gsize;
        for (int t = 0; t < a.n_taps; t++) {
            const float  d = dt[t * a.n_groups];
            const float4 c = ((const float4 *) (a.base + (int64_t) t * a.K))[i];
            const float4 x = pos >= t ? ((const float4 *) (a.y + (int64_t) (row - t) * a.K))[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 m = make_float4(__fmul_rn(__fadd_rn(d, c.x), x.x), __fmul_rn(__fadd_rn(d, c.y), x.y), __fmul_rn(__fadd_rn(d, c.z), x.z), __fmul_rn(__fadd_rn(d, c.w), x.w));
            v[k] = t == 0 ? m : make_float4(__fadd_rn(v[k].x, m.x), __fadd_rn(v[k].y, m.y), __fadd_rn(v[k].z, m.z), __fadd_rn(v[k].w, m.w));
        }
        if (RES) {
            const float4 r = ((const float4 *) (a.add + (int64_t) row*a.K))[i];
            w[k] = ((const float4 *) a.wpre)[i];
            v[k] = make_float4(__fadd_rn(v[k].x, r.x), __fadd_rn(v[k].y, r.y), __fadd_rn(v[k].z, r.z), __fadd_rn(v[k].w, r.w));
        }
    }
    if (RES) {
#pragma unroll
        for (int k = 0; k < VPT; k++) {
            if (tid + k*BS < n4) {
                ((float4 *) (a.res + (int64_t) row*a.K))[tid + k*BS] = v[k];
                s += q4g_dot(v[k]);
            }
        }
        s = block_reduce<block_reduce_method::SUM, BS>(s, sm);
        const float s2 = rsqrtf(s / a.K + a.eps);
#pragma unroll
        for (int k = 0; k < VPT; k++) {
            v[k] = make_float4(s2*v[k].x*w[k].x, s2*v[k].y*w[k].y, s2*v[k].z*w[k].z, s2*v[k].w*w[k].w);
        }
    }
    if (a.h) {
#pragma unroll
        for (int k = 0; k < VPT; k++) {
            if (tid + k*BS < n4) {
                ((float4 *) (a.h + (int64_t) row*a.K))[tid + k*BS] = v[k];
            }
        }
    }
    if (tid == 0) {
        a.amax[row] = 0.0f;
    }
    q4g_put<BS, VPT>(v, a.q, a.xs, a.ldt, a.K, row, sm);
}
template <int NW, bool RES> static __global__ void __launch_bounds__(NW * 32) q4g_conv16(const q4g_conv_args a) {   // q4g_conv in q4g_residual16's shape, two taps
    __shared__ float sm[NW];
    const int row = blockIdx.x, at = (threadIdx.x >> 5) * 128 + (threadIdx.x & 31);
    const bool prev = row % a.bs > 0;
    float4 v[4], w[4], r[4], c[4][2], x[4][2];
    float  d[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++) {   // every load of the row asked for before the first is waited for
        const int k = at + i*32;
#pragma unroll
        for (int t = 0; t < 2; t++) {
            d[i][t] = a.dyn[(size_t) row * a.dyn_ne0 + 4*k / a.gsize + t * a.n_groups];
            c[i][t] = ((const float4 *) (a.base + (int64_t) t * a.K))[k];
            x[i][t] = ((const float4 *) (a.y + (int64_t) (row - (prev ? t : 0)) * a.K))[k];
        }
        if (RES) {
            r[i] = ((const float4 *) (a.add + (int64_t) row*a.K))[k];
            w[i] = ((const float4 *) a.wpre)[k];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const auto tap = [&](const int t) {
            const float  e = d[i][t];
            const float4 g = c[i][t], u = x[i][t];
            return make_float4(__fmul_rn(__fadd_rn(e, g.x), u.x), __fmul_rn(__fadd_rn(e, g.y), u.y), __fmul_rn(__fadd_rn(e, g.z), u.z), __fmul_rn(__fadd_rn(e, g.w), u.w));
        };
        const float4 m = tap(1);
        v[i] = tap(0);
        if (prev) {
            v[i] = make_float4(__fadd_rn(v[i].x, m.x), __fadd_rn(v[i].y, m.y), __fadd_rn(v[i].z, m.z), __fadd_rn(v[i].w, m.w));
        }
        if (RES) {
            v[i] = make_float4(__fadd_rn(v[i].x, r[i].x), __fadd_rn(v[i].y, r[i].y), __fadd_rn(v[i].z, r[i].z), __fadd_rn(v[i].w, r[i].w));
        }
    }
    if (RES) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            ((float4 *) (a.res + (int64_t) row*a.K))[at + i*32] = v[i];   // (res on add exactly: a thread's own columns, loaded above)
            s += q4g_dot(v[i]);
        }
        const float s2 = rsqrtf(q4g_all16<NW, false>(s, sm) / a.K + a.eps);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            v[i] = make_float4(s2*v[i].x*w[i].x, s2*v[i].y*w[i].y, s2*v[i].z*w[i].z, s2*v[i].w*w[i].w);
        }
    }
    if (a.h) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            ((float4 *) (a.h + (int64_t) row*a.K))[at + i*32] = v[i];
        }
    }
    if (threadIdx.x == 0) {
        a.amax[row] = 0.0f;
    }
    q4g_put16<NW>(v, a.q, a.K, a.xs, a.ldt, row, sm);
}
bool ggml_cuda_q4g_tiles_conv(ggml_backend_cuda_context & ctx, const ggml_tensor * conv, ggml_tensor * res, const ggml_tensor * norm, ggml_tensor * h,
        const ggml_tensor * next, bool rows_only) {
    static const bool on = !getenv("GGML_CUDA_Q4G_CONV") || atoi(getenv("GGML_CUDA_Q4G_CONV")) > 0;
    const ggml_tensor * y = conv->src[0], * dyn = conv->src[1], * base = conv->src[2];
    const ggml_tensor * add  = !res ? nullptr : res->src[0] == conv ? res->src[1] : res->src[0];
    const ggml_tensor * wpre = !res ? nullptr : h->src[0] == norm ? h->src[1] : h->src[0];
    const int64_t K = conv->ne[0], T = conv->ne[1];
    // K: the rms_norm's blocks (rms_norm_f32_dispatch), so its sums
    if (!on || !ctx.q4g_act_buf || T < 1 || T > ggml_cuda_q4g_tiles_tmax() || K % 512 != 0 || K <= 4096 || K > 8192 || next->ne[0] != K || (next->type == GGML_TYPE_BF16 ? !res || rows_only : !ggml_cuda_q4g_tiles_is(next))) {
        return false;
    }
    for (const ggml_tensor * t : { y, add, (const ggml_tensor *) res, (const ggml_tensor *) h }) {
        if (t && (t->type != GGML_TYPE_F32 || t->ne[0] != K || t->ne[1] != T || t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t) || (uintptr_t) t->data % 16 != 0)) {
            return false;
        }
    }
    if ((uintptr_t) base->data % 16 != 0 || (wpre && (wpre->type != GGML_TYPE_F32 || ggml_nelements(wpre) != K || !ggml_is_contiguous(wpre) || (uintptr_t) wpre->data % 16 != 0))) {
        return false;
    }
    // a row of y is read by the blocks of the rows after it: no output may lie on y; one may lie on add exactly, whose row is read whole first
    const auto apart = [](const ggml_tensor * p, const ggml_tensor * q) {
        const char * p0 = (const char *) p->data, * q0 = (const char *) q->data;
        return p0 + ggml_nbytes(p) <= q0 || q0 + ggml_nbytes(q) <= p0;
    };
    for (const ggml_tensor * o : { (const ggml_tensor *) res, rows_only ? nullptr : (const ggml_tensor *) h }) {
        if (o && (!apart(o, y) || !apart(o, dyn) || !apart(o, base) || (wpre && !apart(o, wpre)) || (add && o->data != add->data && !apart(o, add)))) {
            return false;
        }
    }
    if (res && !rows_only && !apart(res, h)) {
        return false;
    }
    const int kernel = (int) base->ne[1], side = ggml_get_op_params_i32(conv, 0);
    q4g_conv_args a{};
    a.amax = q4g_amax(ctx.q4g_act_buf);
    a.n_groups = (int) (dyn->ne[0] / (2 * kernel)); a.gsize = (int) K / a.n_groups; a.dyn_ne0 = (int) dyn->ne[0];
    a.bs = ggml_get_op_params_i32(conv, 1); a.n_taps = std::min(kernel, a.bs);
    if (a.gsize % 4 != 0) {
        return false;
    }
    a.y = (const float *) y->data; a.dyn = (const float *) dyn->data + (size_t) side * a.n_groups * kernel; a.base = (const float *) base->data + (size_t) side * K * kernel;
    a.h = rows_only ? nullptr : (float *) h->data; a.q = (int8_t *) ctx.q4g_act_buf;
    a.K = (int) K; a.ldt = q4g_ldt(T);
    a.xs = (float *) (a.q + Q4G_LDT * Q4G_ACT_K) + a.ldt;
    a.T = (int) T;
    const bool wide = K == 13 * 512 && a.n_taps == 2 && q4g_rows16();
    if (res) {
        a.add = (const float *) add->data; a.wpre = (const float *) wpre->data; a.res = (float *) res->data;
        memcpy(&a.eps, norm->op_params, sizeof(float));
        if (wide) { q4g_conv16<13, true><<<(unsigned) T, 13 * 32, 0, ctx.stream()>>>(a); } else { q4g_conv<1024, 2, true><<<(unsigned) T, 1024, 0, ctx.stream()>>>(a); }
    } else {
        if (wide) { q4g_conv16<13, false><<<(unsigned) T, 13 * 32, 0, ctx.stream()>>>(a); } else { q4g_conv<1024, 2, false><<<(unsigned) T, 1024, 0, ctx.stream()>>>(a); }
    }
    CUDA_CHECK(cudaGetLastError());
    ctx.q4g_act = h;
    ctx.q4g_glu_done = false;
    return true;
}
// the INT8 rows of n matrices of Kp columns side by side (n Kp columns), without the concatenated rows: vt_quant_row across them
static constexpr int Q4G_PARTS = 8;
struct q4g_parts_args { const float * x[Q4G_PARTS]; int64_t ldx[Q4G_PARTS]; int8_t * q; float * xs; int K, Kp, ldt; int64_t ldq; };
static __global__ void __launch_bounds__(1024) q4g_parts(const q4g_parts_args a) {
    __shared__ float sm[32];
    const int row = blockIdx.x;
    float u[16], m = 0.f;
    const auto at = [&](const int j) { const int p = j * 16 / a.Kp; return a.x[p] + row * a.ldx[p] + (j * 16 - p * a.Kp); };
    for (int j = threadIdx.x; j < a.K / 16; j += blockDim.x) {
        vt::ld16f(at(j), u);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            m = fmaxf(m, fabsf(u[i]));
        }
    }
    const float scale = vt::tok_scale(vt::row_max(m, sm)), inv = 1.f / scale;
    if (threadIdx.x == 0) {
        a.xs[row - a.ldt] = scale;
    }
    for (int j = threadIdx.x; j < a.K / 16; j += blockDim.x) {
        vt::ld16f(at(j), u);
        vt::put_tok(u, inv, j, a.q + (int64_t) row * a.ldq, a.xs, a.ldt, row);
    }
}
bool ggml_cuda_q4g_tiles_parts(ggml_backend_cuda_context & ctx, const ggml_tensor * const * x, const int n, const ggml_tensor * cat) {
    static const bool on = !getenv("GGML_CUDA_Q4G_PARTS") || atoi(getenv("GGML_CUDA_Q4G_PARTS")) > 0;
    const int64_t K = cat->ne[0], T = cat->ne[1], Kp = x[0]->ne[0];
    if (!on || !ctx.q4g_act_buf || !q4g_ring_on() || n < 2 || n > Q4G_PARTS || K > Q4G_CAT_K || Kp % 512 != 0 || Kp * n != K || T < 1 ||
            cat->ne[2] != 1 || cat->ne[3] != 1) {
        return false;
    }
    q4g_parts_args a{};
    a.q = (int8_t *) ctx.q4g_act_buf + Q4G_CAT_OFF; a.xs = (float *) (a.q + Q4G_LDT * Q4G_CAT_K) + Q4G_LDT; a.K = (int) K; a.Kp = (int) Kp; a.ldt = Q4G_LDT; a.ldq = K;
    const bool chunk = T > ggml_cuda_q4g_tiles_tmax();
    if (chunk) {   // a prompt's: in cat's own place, as the residual's rows (q4g_mul)
        a.ldt = (int) (T + 63) / 64 * 64;
        if (K != Q4G_CAT_K || !q4g_cat_chunk() || !ctx.q4g_chunk_buf || T <= 64 || cat->type != GGML_TYPE_F32 || (uintptr_t) cat->data % 16 != 0 ||
                vt::scales_len((int) K, a.ldt) * sizeof(float) > Q4G_CHUNK_WS - Q4G_CHUNK_XS) {
            return false;
        }
        a.q = (int8_t *) cat->data; a.ldq = cat->nb[1]; a.xs = (float *) ((char *) ctx.q4g_chunk_buf + Q4G_CHUNK_XS) + a.ldt;
    }
    for (int m = 0; m < n; m++) {
        if (x[m]->type != GGML_TYPE_F32 || x[m]->ne[0] != Kp || x[m]->ne[1] != T || x[m]->ne[2] != 1 || x[m]->ne[3] != 1 || x[m]->nb[0] != sizeof(float) ||
                x[m]->nb[1] % 16 != 0 || (uintptr_t) x[m]->data % 16 != 0) {
            return false;
        }
        if (chunk) {
            const char * lo = (const char *) x[m]->data, * cl = (const char *) cat->data;
            if (lo < cl + ggml_nbytes(cat) && cl < lo + ggml_nbytes(x[m])) {
                return false;
            }
        }
        a.x[m] = (const float *) x[m]->data; a.ldx[m] = (int64_t) (x[m]->nb[1] / sizeof(float));
    }
    q4g_parts<<<(unsigned) T, 1024, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
    (chunk ? ctx.q4g_act : ctx.q4g_glu) = cat;
    return true;
}
// sigmoid(g) x, an attention's gated output, as the INT8 rows of the product that reads it (and its fp32 rows, out not null): a block a token, 16 columns a thread
static __global__ void __launch_bounds__(256) q4g_gated(const float * g, const float * x, float * out, const int64_t ldg, const int64_t ldx, const int K, int8_t * q, float * xs, const int ldt) {
    __shared__ float sm[32];
    const int row = blockIdx.x, j = threadIdx.x;
    float u[16], v[16], m = 0.f;
    vt::ld16f(g + row * ldg + j * 16, u);
    vt::ld16f(x + row * ldx + j * 16, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] *= 1.0f / (1.0f + expf(-u[i]));   // op_sigmoid
        m = fmaxf(m, fabsf(v[i]));
    }
    const float scale = vt::tok_scale(vt::row_max(m, sm));   // (its barrier: every load of the row is behind it)
    if (j == 0) {
        xs[row - ldt] = scale;
    }
    if (out) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ((float4 *) (out + (int64_t) row * K + j * 16))[i] = make_float4(v[4*i], v[4*i + 1], v[4*i + 2], v[4*i + 3]);
        }
    }
    vt::put_tok(v, 1.f / scale, j, q + (int64_t) row * K, xs, ldt, row);
}
bool ggml_cuda_q4g_tiles_gated(ggml_backend_cuda_context & ctx, const ggml_tensor * sig, ggml_tensor * mul, const ggml_tensor * next, const bool rows_only) {
    static const bool on = !getenv("GGML_CUDA_Q4G_GATED") || atoi(getenv("GGML_CUDA_Q4G_GATED")) != 0;
    const ggml_tensor * g = sig->src[0], * x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const int64_t K = mul->ne[0], T = mul->ne[1];
    if (!on || !ctx.q4g_act_buf || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || K != 4096 || K > Q4G_ACT_K || T < 1 || T > ggml_cuda_q4g_tiles_tmax() || next->ne[0] != K ||
            !ggml_cuda_q4g_tiles_is(next)) {
        return false;
    }
    for (const ggml_tensor * t : { g, x, (const ggml_tensor *) mul }) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != K || t->ne[1] != T || t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(float) || t->nb[1] % 16 != 0 || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
        const char * a0 = (const char *) t->data, * b0 = (const char *) mul->data;
        if (!rows_only && t != mul && (t->nb[1] != mul->nb[1] || a0 != b0) && a0 < b0 + ggml_nbytes(mul) && b0 < a0 + ggml_nbytes(t)) {
            return false;   // a row is read whole before it is written: on an input exactly, or nowhere on it
        }
    }
    if (!ggml_is_contiguous(mul)) {
        return false;
    }
    const int ldt = q4g_ldt(T);
    int8_t * q = (int8_t *) ctx.q4g_act_buf;
    q4g_gated<<<(unsigned) T, 256, 0, ctx.stream()>>>((const float *) g->data, (const float *) x->data, rows_only ? nullptr : (float *) mul->data, (int64_t) (g->nb[1] / sizeof(float)),
            (int64_t) (x->nb[1] / sizeof(float)), (int) K, q, (float *) (q + (size_t) Q4G_LDT * Q4G_ACT_K) + ldt, ldt);
    CUDA_CHECK(cudaGetLastError());
    ctx.q4g_act = mul;
    ctx.q4g_glu_done = true;   // the largest values of a SwiGLU not cleared here
    return true;
}
bool ggml_cuda_q4g_tiles_residual(ggml_backend_cuda_context & ctx, const ggml_tensor * norm1, const ggml_tensor * mul1, ggml_tensor * res,
        const ggml_tensor * norm2, ggml_tensor * h, const ggml_tensor * const * nexts, int n_next, bool rows_only) {
    const ggml_tensor * next = nexts[0];
    static const bool on = !getenv("GGML_CUDA_Q4G_RESIDUAL") || atoi(getenv("GGML_CUDA_Q4G_RESIDUAL")) > 0;
    const ggml_tensor * y = norm1->src[0];
    const ggml_tensor * wpost = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
    const ggml_tensor * add   = res->src[0] == mul1 ? res->src[1] : res->src[0];
    const ggml_tensor * wpre  = h->src[0] == norm2 ? h->src[1] : h->src[0];
    const int64_t K = y->ne[0], T = y->ne[1];
    // a prompt (vchunk.cuh): the INT8 rows go to the place of h's, which nobody else reads
    const bool chunk = T > ggml_cuda_q4g_tiles_tmax();
    if (chunk) {
        if (!ctx.q4g_chunk_buf || K != 6656 || T > Q4G_CHUNK_ROWS || !rows_only || !q4g_rows16()) {
            return false;
        }
        for (int m = 0; m < n_next; m++) {
            if (!ggml_cuda_q4g_tiles_chunk(nexts[m], T)) {
                return false;
            }
        }
    }
    if (!on || !ctx.q4g_act_buf || T < 1 || K % 512 != 0 || K <= 512 || K > Q4G_ACT_K || next->ne[0] != K || !ggml_cuda_q4g_tiles_is(next)) {
        return false;
    }
    for (const ggml_tensor * t : { y, add, (const ggml_tensor *) res, (const ggml_tensor *) h }) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != K || t->ne[1] != T || t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t) || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    for (const ggml_tensor * t : { wpost, wpre }) {
        if (t->type != GGML_TYPE_F32 || ggml_nelements(t) != K || !ggml_is_contiguous(t) || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    // a row is read whole before its outputs are written: an output may lie on an input exactly, on nothing else; with one
    // row, anywhere on the inputs (every thread of the block has loaded them before the first write: block_reduce's barrier),
    // which ggml-alloc does when the residual's block was freed next to another one (Muse Glimmer's window attention op)
    const auto apart = [](const ggml_tensor * p, const ggml_tensor * q) {
        const char * p0 = (const char *) p->data, * q0 = (const char *) q->data;
        return p0 + ggml_nbytes(p) <= q0 || q0 + ggml_nbytes(q) <= p0;
    };
    static const bool one_row_any = !getenv("GGML_CUDA_Q4G_RESIDUAL_ONE_ROW") || atoi(getenv("GGML_CUDA_Q4G_RESIDUAL_ONE_ROW")) != 0;   // 0: the rule of several rows
    for (const ggml_tensor * o : { (const ggml_tensor *) res, (const ggml_tensor *) h }) {
        if (o == h && rows_only && !chunk) {
            continue;   // not written
        }
        if (!apart(o, wpost) || !apart(o, wpre) || ((T > 1 || !one_row_any) && ((o->data != y->data && !apart(o, y)) || (o->data != add->data && !apart(o, add))))) {
            return false;
        }
    }
    if ((!rows_only || chunk) && !apart(res, h)) {
        return false;
    }
    q4g_residual_args a{};
    a.y = (const float *) y->data; a.wpost = (const float *) wpost->data; a.add = (const float *) add->data; a.wpre = (const float *) wpre->data;
    a.res = (float *) res->data; a.h = rows_only ? nullptr : (float *) h->data; a.q = (int8_t *) ctx.q4g_act_buf;
    a.ldy = a.lda = K; a.K = (int) K; a.ldt = q4g_ldt(T);
    a.xs = (float *) (a.q + Q4G_LDT * Q4G_ACT_K) + a.ldt; a.amax = q4g_amax(ctx.q4g_act_buf); a.ldq = K;
    if (chunk) {
        a.ldt = (int) (T + 63) / 64 * 64; a.q = (int8_t *) h->data; a.ldq = h->nb[1];
        a.xs = (float *) ((char *) ctx.q4g_chunk_buf + Q4G_CHUNK_XS) + a.ldt; a.amax = (float *) ((char *) ctx.q4g_chunk_buf + Q4G_CHUNK_CTR);
    }
    memcpy(&a.eps1, norm1->op_params, sizeof(float));
    memcpy(&a.eps2, norm2->op_params, sizeof(float));
    // rms_norm_f32_dispatch's blocks, so its sums
    a.T = (int) T;
    const bool half = ctx.q4g_half == y;   // only for a prompt
    GGML_ASSERT(!half || (chunk && K == Q4G_HALF_K));
    q4g_residual_launch(a, chunk ? (unsigned) T : q4g_warm_set(a.warm, nexts, n_next, T, ctx.device), ctx.stream(), half);
    if (half) {
        ctx.q4g_half = nullptr;
    }
    CUDA_CHECK(cudaGetLastError());
    ctx.q4g_act = h;
    ctx.q4g_glu_done = false;
    return true;
}

#if defined(GGML_USE_HIP)
bool ggml_cuda_q4g_half_plan(ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
bool ggml_cuda_q4g_tiles_act(ggml_backend_cuda_context & ctx, const int64_t K, const int64_t T, int8_t ** q, float ** xs, int * ldt) {
    if (!ctx.q4g_act_buf || T < 1 || T > ggml_cuda_q4g_tiles_tmax() || K % 512 != 0 || K > Q4G_ACT_K) {
        return false;
    }
    *ldt = q4g_ldt(T);
    *q = (int8_t *) ctx.q4g_act_buf; *xs = (float *) (*q + (size_t) Q4G_LDT * Q4G_ACT_K) + *ldt;
    return true;
}
bool ggml_cuda_q4g_tiles_mul_raw(ggml_backend_cuda_context &, const ggml_tensor * const *, int, const ggml_tensor *, void *, const int *, const bool *, int64_t) { return false; }
void ggml_cuda_q4g_tiles_residual_prepare(ggml_backend_cuda_context & ctx) {
    ctx.q4g_act = ctx.q4g_glu = ctx.q4g_half = ctx.q4g_half_next = nullptr;
    if (ctx.q4g_act_buf || !q4g_on() || ggml_cuda_q4g_tiles_epoch() == 0) {
        return;
    }
    if (cudaMalloc(&ctx.q4g_act_buf, Q4G_CAT_OFF + Q4G_CAT_SIZE) != cudaSuccess) {
        (void) cudaGetLastError();
        ctx.q4g_act_buf = nullptr;
        return;
    }
    if (cudaMalloc(&ctx.q4g_chunk_buf, Q4G_CHUNK_WS) != cudaSuccess) {
        (void) cudaGetLastError();
        ctx.q4g_chunk_buf = nullptr;
    }
}
template <int NB, bool GLU, class O> static void q4g_launch(const vt::Args & a, cudaStream_t stream) {
    unsigned tiles = 0;
    for (int m = 0; m < (GLU ? 1 : a.np); m++) {
        tiles += a.p[m].tiles;
    }
    constexpr int NW = GLU && NB == 1 ? 1 : 2;   // measured on a 7900 XT (7.3 ms for 2,048 tokens by 19,968 x 6,656; 110 us for 16)
    vt::vt_small<NB, NW, GLU, O><<<dim3(tiles, (unsigned) ((a.T + 16 * NB - 1) / (16 * NB))), NW * (GLU ? 64 : 32), 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
template <bool GLU, class O> static void q4g_launch_any(const vt::Args & a, cudaStream_t stream) {
    if (a.T <= 16) { q4g_launch<1, GLU, O>(a, stream); } else if (a.T <= 32) { q4g_launch<2, GLU, O>(a, stream); } else { q4g_launch<4, GLU, O>(a, stream); }
}
bool ggml_cuda_q4g_tiles_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, float * const * dst, const int64_t * ld,
        const int n, const ggml_tensor * src1, const bool glu, const float * bias, const int64_t ldb, const ggml_tensor * glu_rows) {
    const int64_t K = src1->ne[0], T = src1->ne[1];
    if (n < 1 || n > 4 || (glu && n != 2) || T < 1 || T > 65536 || src1->type != GGML_TYPE_F32 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || (uintptr_t) src1->data % 16 != 0 || src1->nb[1] % 16 != 0 || K % 512 != 0) {
        return false;
    }
    for (int m = 0; m < n; m++) {
        if (w[m]->ne[0] != K || (glu && w[m]->ne[1] != w[0]->ne[1]) || !ggml_cuda_q4g_tiles_is(w[m])) {
            return false;
        }
    }
    cudaStream_t stream = ctx.stream();
    const bool chunk = T > ggml_cuda_q4g_tiles_tmax();
    const int  ldt   = q4g_ldt(T);
    vt::Args a{};
    a.np = n; a.K = (int) K; a.groups = a.K / 256; a.T = (int) T; a.ldt = ldt; a.ldq = K; a.glu = glu;
    for (int m = 0; m < n; m++) {
        a.p[m].w = (const uint4 *) w[m]->data; a.p[m].dst = dst[glu ? 0 : m]; a.p[m].ld = ld[glu ? 0 : m]; a.p[m].tiles = (int) (w[m]->ne[1] / 16);
    }
    a.p[0].bias = bias; a.p[0].ldb = ldb;
    float * const amax = chunk ? (float *) ((char *) ctx.q4g_chunk_buf + Q4G_CHUNK_CTR) : ctx.q4g_act_buf ? q4g_amax(ctx.q4g_act_buf) : nullptr;
    ggml_cuda_pool_alloc<int8_t> q(ctx.pool());
    ggml_cuda_pool_alloc<float>  sc(ctx.pool());
    const auto own = [&]() {
        a.q = q.alloc((size_t) T * K); a.xs = sc.alloc((size_t) vt::scales_len((int) K, ldt)) + ldt;
    };
    if (ctx.q4g_act == src1 && chunk) {          // ggml_cuda_q4g_tiles_residual or _parts wrote them in the place of src1's rows
        a.q = (const int8_t *) src1->data; a.ldq = src1->nb[1]; a.xs = (const float *) ((const char *) ctx.q4g_chunk_buf + Q4G_CHUNK_XS) + ldt;
    } else if (ctx.q4g_act == src1) {            // beside them, or kept below
        a.q = (const int8_t *) ctx.q4g_act_buf; a.xs = (const float *) (a.q + (size_t) Q4G_LDT * Q4G_ACT_K) + ldt;
    } else if (ctx.q4g_glu == src1 && src1->op == GGML_OP_CONCAT) {
        a.q = (const int8_t *) ctx.q4g_act_buf + Q4G_CAT_OFF; a.xs = (const float *) (a.q + (size_t) Q4G_LDT * Q4G_CAT_K) + Q4G_LDT; a.ldt = Q4G_LDT;
    } else if (ctx.q4g_glu == src1) {            // the SwiGLU's bf16 rows, whose largest values are known
        own();
        vt::vt_quant_cols<<<dim3((unsigned) T, (unsigned) (K / 512)), 32, 0, stream>>>((const __nv_bfloat16 *) src1->data, src1->nb[1] / sizeof(float), (int) K,
                (int8_t *) a.q, (float *) a.xs, amax, ldt);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const bool keep = ctx.q4g_act_buf && !chunk && K <= Q4G_ACT_K && !ggml_cuda_q4g_tiles_check();   // for the products that read the same tensor next
        if (keep) {
            a.q = (const int8_t *) ctx.q4g_act_buf; a.xs = (const float *) (a.q + (size_t) Q4G_LDT * Q4G_ACT_K) + ldt;
            ctx.q4g_act = src1;
            ctx.q4g_glu_done = true;             // no row kernel has cleared the largest values
        } else {
            own();
        }
        vt::vt_quantize((const float *) src1->data, src1->nb[1] / sizeof(float), (int) K, (int) T, (int8_t *) a.q, (float *) a.xs, ldt, stream);
        CUDA_CHECK(cudaGetLastError());
    }
    ctx.q4g_glu = nullptr;
    if (!glu) {
        q4g_launch_any<false, float>(a, stream);
    } else if (glu_rows && !bias && amax && T <= Q4G_CHUNK_ROWS) {   // read by products on tiles alone: bf16 rows and their largest values
        a.amax = amax;
        if (ctx.q4g_act != src1 || ctx.q4g_glu_done) {
            CUDA_CHECK(cudaMemsetAsync(a.amax, 0, (size_t) T * sizeof(float), stream));
        }
        ctx.q4g_glu = glu_rows;
        ctx.q4g_glu_done = true;
        q4g_launch_any<true, __nv_bfloat16>(a, stream);
    } else {
        q4g_launch_any<true, float>(a, stream);
    }
    return true;
}
bool ggml_cuda_q4g_tiles_chunk_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu, const bool rows_only) {
    const ggml_tensor * x = up->src[1];
    const char * x0 = (const char *) x->data, * y0 = (const char *) glu->data;
    if (gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT || gate->src[1] != x || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->type != GGML_TYPE_F32 ||
            glu->nb[0] != sizeof(float) || glu->ne[2] != 1 || glu->ne[3] != 1 || !(x0 + ggml_nbytes(x) <= y0 || y0 + ggml_nbytes(glu) <= x0) ||
            !((int) ggml_cuda_q4g_tiles_get(ctx, gate->src[0]) & (int) ggml_cuda_q4g_tiles_get(ctx, up->src[0]))) {
        return false;
    }
    const ggml_tensor * w[2] = { gate->src[0], up->src[0] };
    float * d = (float *) glu->data;
    const int64_t ld = glu->nb[1] / sizeof(float);
    return ggml_cuda_q4g_tiles_mul(ctx, w, &d, &ld, 2, x, true, nullptr, 0, rows_only ? glu : nullptr);
}
#else
// Q, K, V and the gate of a prompt in bf16: rows packed, not at the places of the fp32 ones. GGML_CUDA_Q4G_PACK4=0: at those places
bool ggml_cuda_q4g_pack4() {
    static const bool on = !getenv("GGML_CUDA_Q4G_PACK4") || atoi(getenv("GGML_CUDA_Q4G_PACK4")) != 0;
    return on;
}
bool ggml_cuda_q4g_half_plan(ggml_backend_cuda_context & ctx, const ggml_tensor * y) {
    static const bool on = !getenv("GGML_CUDA_Q4G_HALF") || atoi(getenv("GGML_CUDA_Q4G_HALF")) != 0;   // 0: fp32 rows
    ctx.q4g_half_next = on && ctx.q4g_chunk_buf && y->type == GGML_TYPE_F32 && y->ne[0] == Q4G_HALF_K && y->ne[1] > ggml_cuda_q4g_tiles_tmax() && y->ne[1] <= Q4G_CHUNK_ROWS && ggml_is_contiguous(y) &&
            y->ne[2] == 1 && y->ne[3] == 1 && q4g_rows16() && ggml_cuda_q4g_tiles_chunk(y->src[0], y->ne[1]) ? y : nullptr;
    return ctx.q4g_half_next != nullptr;
}
bool ggml_cuda_q4g_tiles_act(ggml_backend_cuda_context & ctx, const int64_t K, const int64_t T, int8_t ** q, float ** xs, int * ldt) {
    if (!ctx.q4g_act_buf || T < 1 || T > ggml_cuda_q4g_tiles_tmax() || K % 512 != 0 || K > Q4G_ACT_K) {
        return false;
    }
    *ldt = q4g_ldt(T);   // as ggml_cuda_q4g_tiles_mul reads them
    *q = (int8_t *) ctx.q4g_act_buf; *xs = (float *) (*q + Q4G_LDT * Q4G_ACT_K) + *ldt;
    return true;
}
void ggml_cuda_q4g_tiles_residual_prepare(ggml_backend_cuda_context & ctx) {
    ctx.q4g_act = ctx.q4g_glu = ctx.q4g_half = ctx.q4g_half_next = ctx.q4g_att = nullptr;
    if (ctx.q4g_act_buf || !q4g_on() || ggml_cuda_q4g_tiles_epoch() == 0) {
        return;
    }
    {
        int sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ctx.device));
        if (cudaMalloc(&ctx.q4g_chunk_buf, Q4G_CHUNK_WS + (size_t) std::min(sms, Q4G_CHUNK_SMS) * q4g_chunk::PART * 16) != cudaSuccess) {
            (void) cudaGetLastError();
            ctx.q4g_chunk_buf = nullptr;   // MMQ
        } else {
            CUDA_CHECK(cudaMemset(ctx.q4g_chunk_buf, 0, Q4G_CHUNK_CTR));
            CUDA_CHECK(cudaStreamSynchronize(nullptr));   // as below
        }
    }
    if (cudaMalloc(&ctx.q4g_act_buf, q4g_ring_on() ? Q4G_CAT_OFF + Q4G_CAT_SIZE : Q4G_ACT_SIZE) != cudaSuccess) {
        (void) cudaGetLastError();
        ctx.q4g_act_buf = nullptr;
        return;
    }
    if (q4g_ring_on()) {
        CUDA_CHECK(cudaMemset((char *) ctx.q4g_act_buf + Q4G_ACT_SIZE, 0, Q4G_RING_CTR));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));   // our streams do not wait for the default one: a ring that starts on other counters loses units
        CUDA_CHECK(cudaFuncSetAttribute(vt::vt_ring<2, 2, 8, 1, true, __nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, q4g_ring::SMEM));
        CUDA_CHECK(cudaFuncSetAttribute(vt::vt_ring<2, 2, 8, 1, true, float>, cudaFuncAttributeMaxDynamicSharedMemorySize, q4g_ring::SMEM));
    }
}
// raw_perm: the rows in bf16 (ggml_cuda_q4g_tiles_mul_raw)
static bool q4g_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, float * const * dst, const int64_t * ld,
        int n, const ggml_tensor * src1, bool glu, const float * bias, int64_t ldb, const ggml_tensor * glu_rows, const bool * raw_perm);
bool ggml_cuda_q4g_tiles_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, float * const * dst, const int64_t * ld,
        const int n, const ggml_tensor * src1, const bool glu, const float * bias, const int64_t ldb, const ggml_tensor * glu_rows) {
    return q4g_mul(ctx, w, dst, ld, n, src1, glu, bias, ldb, glu_rows, nullptr);
}
bool ggml_cuda_q4g_tiles_mul_raw(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, const int n, const ggml_tensor * src1, void * raw, const int * at,
        const bool * perm, const int64_t ld) {
    if (n < 2 || n > 4 || src1->ne[1] > ggml_cuda_q4g_tiles_tmax() || ggml_cuda_q4g_tiles_check()) {
        return false;
    }
    float * d[4]; int64_t l[4];
    for (int m = 0; m < n; m++) {
        d[m] = (float *) ((__nv_bfloat16 *) raw + at[m]); l[m] = ld;
    }
    return q4g_mul(ctx, w, d, l, n, src1, false, nullptr, 0, nullptr, perm);
}
static bool q4g_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, float * const * dst, const int64_t * ld,
        const int n, const ggml_tensor * src1, const bool glu, const float * bias, const int64_t ldb, const ggml_tensor * glu_rows, const bool * raw_perm) {
    const int64_t K = src1->ne[0], T = src1->ne[1];
    const bool chunk = T > ggml_cuda_q4g_tiles_tmax();
    if (n < 1 || n > 4 || (glu && n != 2) || T < 1 || (chunk && (!ctx.q4g_chunk_buf || (glu_rows && T > Q4G_CHUNK_ROWS))) || src1->type != GGML_TYPE_F32 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || (uintptr_t) src1->data % 16 != 0 || src1->nb[1] % 16 != 0 || K % 512 != 0) {
        return false;
    }
    for (int m = 0; m < n; m++) {
        if (w[m]->ne[0] != K || (glu && w[m]->ne[1] != w[0]->ne[1]) || !ggml_cuda_q4g_tiles_is(w[m]) || (chunk && !ggml_cuda_q4g_tiles_chunk(w[m], T))) {
            return false;
        }
    }
    if (!chunk && T > 32 && (!ctx.q4g_act_buf || (glu && bias))) {   // vt_small takes 32 tokens at most
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int ldt = chunk ? (int) (T + 63) / 64 * 64 : q4g_ldt(T);   // as ggml_cuda_q4g_tiles_residual
    ggml_cuda_pool_alloc<int8_t> q(ctx.pool(), (size_t) T * K);
    ggml_cuda_pool_alloc<float>  sc(ctx.pool(), (size_t) vt::scales_len((int) K, ldt));
    vt::Args a{};
    a.np = n; a.K = (int) K; a.groups = a.K / 256; a.T = (int) T; a.ldt = ldt; a.q = q.get(); a.ldq = K; a.glu = glu; a.xs = sc.get() + ldt;
    for (int m = 0; m < n; m++) {
        a.p[m].w = (const uint4 *) w[m]->data; a.p[m].dst = dst[glu ? 0 : m]; a.p[m].ld = ld[glu ? 0 : m]; a.p[m].tiles = (int) (w[m]->ne[1] / 16);
    }
    if (ctx.q4g_att == src1) {   // an attention's bf16 rows, whose largest values are known
        constexpr int TH = 256;
        GGML_ASSERT(chunk && n == 1 && K % (16 * TH) == 0);
        vt::vt_quant_cols<TH><<<dim3((unsigned) T, (unsigned) (K / (16 * TH))), TH, 0, stream>>>((const __nv_bfloat16 *) src1->data, src1->nb[1] / sizeof(float), (int) K, q.get(), sc.get() + ldt,
                ctx.q4g_att_amax, ldt);
        CUDA_CHECK(cudaGetLastError());
        ctx.q4g_att = nullptr;
    } else if (ctx.q4g_act == src1 && chunk) {   // in the place of src1's rows
        a.q = (const int8_t *) src1->data; a.ldq = src1->nb[1]; a.xs = (const float *) ((const char *) ctx.q4g_chunk_buf + Q4G_CHUNK_XS) + ldt;
    } else if (ctx.q4g_glu == src1 && chunk) {
        constexpr int TH = 416;
        GGML_ASSERT(K % (16 * TH) == 0);
        vt::vt_quant_cols<TH><<<dim3((unsigned) T, (unsigned) (K / (16 * TH))), TH, 0, stream>>>((const __nv_bfloat16 *) src1->data, src1->nb[1] / sizeof(float), (int) K, q.get(), sc.get() + ldt,
                (const float *) ((const char *) ctx.q4g_chunk_buf + Q4G_CHUNK_CTR), ldt);
        CUDA_CHECK(cudaGetLastError());
    } else if (ctx.q4g_act == src1) {   // ggml_cuda_q4g_tiles_residual wrote them with src1
        a.q = (const int8_t *) ctx.q4g_act_buf; a.xs = (const float *) (a.q + Q4G_LDT * Q4G_ACT_K) + ldt;
    } else if (ctx.q4g_glu == src1 && src1->op == GGML_OP_CONCAT) {   // ggml_cuda_q4g_tiles_parts wrote them, and nothing else
        a.q = (const int8_t *) ctx.q4g_act_buf + Q4G_CAT_OFF; a.xs = (const float *) (a.q + Q4G_LDT * Q4G_CAT_K) + Q4G_LDT; a.ldt = Q4G_LDT;
    } else if (ctx.q4g_glu == src1) {   // the GLU's bf16 rows, whose largest values are known
        vt::vt_quant_cols<<<dim3((unsigned) T, (unsigned) (K / 512)), 32, 0, stream>>>((const __nv_bfloat16 *) src1->data, src1->nb[1] / sizeof(float), (int) K, q.get(), sc.get() + ldt, q4g_amax(ctx.q4g_act_buf), ldt);
        CUDA_CHECK(cudaGetLastError());
    } else {
        // kept for the products that read the same rows next (the drafter's context: K and V of five layers from one tensor, a launch each).
        // GGML_CUDA_Q4G_ACT_KEEP=0: quantized again for each
        static const bool keep = !getenv("GGML_CUDA_Q4G_ACT_KEEP") || atoi(getenv("GGML_CUDA_Q4G_ACT_KEEP")) != 0;
        if (keep && !chunk && !glu && ctx.q4g_act_buf && K <= Q4G_ACT_K && !ggml_cuda_q4g_tiles_check()) {
            int8_t * const qb = (int8_t *) ctx.q4g_act_buf;
            float * const xb = (float *) (qb + Q4G_LDT * Q4G_ACT_K) + ldt;
            vt::vt_quantize((const float *) src1->data, src1->nb[1] / sizeof(float), (int) K, (int) T, qb, xb, ldt, stream);
            a.q = qb; a.xs = xb;
            ctx.q4g_act = src1;
        } else {
            vt::vt_quantize((const float *) src1->data, src1->nb[1] / sizeof(float), (int) K, (int) T, q.get(), sc.get() + ldt, ldt, stream);
        }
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
    // few tiles leave most of the card idle: 8 warps a tile below 2 tiles an SM (104 tiles of 6,656 columns, 16 tokens, a 3090: 26.4 -> 15.0 us; 384 tiles: 32.0 -> 38.4)
    static int sms = 0;   // one device only (ggml_cuda_q4g_tiles_class)
    if (sms == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ctx.device));
    }
    if (chunk) {
        int64_t n_rows = 0;
        for (int m = 0; m < n; m++) {
            n_rows += w[m]->ne[1];
        }
        const vt::ChunkPlan pl = vt::chunk_plan<4, 4, 4, 2>((int) n_rows, (int) K, (int) T, std::min(sms, Q4G_CHUNK_SMS));
        a.p[0].bias = bias; a.p[0].ldb = ldb;
        char * mem = (char *) ctx.q4g_chunk_buf;
        ctx.q4g_glu = nullptr;
        if (n == 1 && !glu && ctx.q4g_half_next && dst[0] == (float *) ctx.q4g_half_next->data && w[0] == ctx.q4g_half_next->src[0]) {
            a.p[0].ld *= 2;   // a row's place stays: the residual may write over it, row by row
            if (K == 19968) { q4g_chunk_launch<false, 19968, __nv_bfloat16>(a, pl, mem, stream); } else if (K == 4096) { q4g_chunk_launch<false, 4096, __nv_bfloat16>(a, pl, mem, stream); }
            else { q4g_chunk_launch<false, 6656, __nv_bfloat16>(a, pl, mem, stream); }
            CUDA_CHECK(cudaGetLastError());
            ctx.q4g_half = ctx.q4g_half_next;
            ctx.q4g_half_next = nullptr;
            return true;
        }
        const ggml_tensor * const op4 = n == 4 && !glu && K == 6656 ? ctx.q4g_half4_next : nullptr;
        ctx.q4g_half4_next = nullptr;
        if (op4) {
            for (int m = 0; m < 4 && !ggml_cuda_q4g_pack4(); m++) {
                a.p[m].ld *= 2;
            }
            q4g_chunk_launch<false, 6656, __nv_bfloat16>(a, pl, mem, stream);
            CUDA_CHECK(cudaGetLastError());
            ctx.q4g_half4 = op4;
            return true;
        }
        if (glu && glu_rows) {   // as below
            a.amax = (float *) (mem + Q4G_CHUNK_CTR);
            if (ctx.q4g_act != src1 || ctx.q4g_glu_done) {
                CUDA_CHECK(cudaMemsetAsync(a.amax, 0, (size_t) T * sizeof(float), stream));
            }
            ctx.q4g_glu = glu_rows;
            ctx.q4g_glu_done = true;
            q4g_chunk_launch<true, 6656, __nv_bfloat16>(a, pl, mem, stream);
        } else if (glu)       { q4g_chunk_launch<true, 6656>(a, pl, mem, stream); }
        else if (K == 6656)   { q4g_chunk_launch<false, 6656>(a, pl, mem, stream); }
        else if (K == 4096)   { q4g_chunk_launch<false, 4096>(a, pl, mem, stream); }
        else if (K == Q4G_CAT_K) { q4g_chunk_launch<false, Q4G_CAT_K>(a, pl, mem, stream); }
        else                  { q4g_chunk_launch<false, 19968>(a, pl, mem, stream); }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    ctx.q4g_glu = nullptr;
    // a GLU that products on tiles alone read: bf16 rows and their largest values (0 before the launch: the row kernel that wrote src1 leaves them so)
    if (glu_rows && ctx.q4g_act_buf && !bias) {
        a.amax = q4g_amax(ctx.q4g_act_buf);
        if (ctx.q4g_act != src1 || ctx.q4g_glu_done) {   // a second GLU of the same rows
            CUDA_CHECK(cudaMemsetAsync(a.amax, 0, Q4G_LDT * sizeof(float), stream));
        }
        ctx.q4g_glu = glu_rows;
        ctx.q4g_glu_done = true;
    }
    int n_tiles = 0;
    for (int m = 0; m < n; m++) {
        n_tiles += a.p[m].tiles;
    }
    const int nw = glu ? nws[1] : n_tiles < 2 * sms ? 8 : n > 1 ? nws[0] : nws[2];
    a.p[0].bias = bias; a.p[0].ldb = ldb;
    char * const ring_mem = ctx.q4g_act_buf && q4g_ring_on() ? (char *) ctx.q4g_act_buf + Q4G_ACT_SIZE : nullptr;
    if (raw_perm) {
        for (int m = 0; m < n; m++) {
            a.p[m].ldb = raw_perm[m];
        }
        if (q4g_round<__nv_bfloat16>(a, n_tiles, sms, stream) || q4g_ring_rows<__nv_bfloat16>(a, n_tiles, sms, ring_mem, stream)) {
            return true;
        }
        if (nw == 2) { q4g_launch_nw<2, false, true, __nv_bfloat16>(a, (unsigned) n_tiles, stream); } else { q4g_launch_nw<8, false, true, __nv_bfloat16>(a, (unsigned) n_tiles, stream); }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (glu && T > 8 && !bias && q4g_ring_on() && ctx.q4g_act_buf && sms < 1024) {
        a.p[1].dst = a.p[0].dst; a.p[1].ld = a.p[0].ld;
        q4g_ring_launch(a, sms, (char *) ctx.q4g_act_buf + Q4G_ACT_SIZE, stream);
        return true;
    }
    if (!glu && (q4g_round<float>(a, n_tiles, sms, stream) || q4g_ring_rows<float>(a, n_tiles, sms, ring_mem, stream))) {
        return true;
    }
    if (nws[3]) { q4g_launch<true>(a, nw, glu, stream); } else { q4g_launch<false>(a, nw, glu, stream); }
    return true;
}
bool ggml_cuda_q4g_tiles_chunk_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu, const bool rows_only) {
    const ggml_tensor * x = up->src[1];
    const char * x0 = (const char *) x->data, * y0 = (const char *) glu->data;
    if (gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT || gate->src[1] != x || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->type != GGML_TYPE_F32 ||
            glu->nb[0] != sizeof(float) || glu->ne[2] != 1 || glu->ne[3] != 1 || x->ne[0] != 6656 || !ggml_cuda_q4g_tiles_chunk(gate->src[0], x->ne[1]) ||
            !ggml_cuda_q4g_tiles_chunk(up->src[0], x->ne[1]) || !(x0 + ggml_nbytes(x) <= y0 || y0 + ggml_nbytes(glu) <= x0) ||
            !((int) ggml_cuda_q4g_tiles_get(ctx, gate->src[0]) & (int) ggml_cuda_q4g_tiles_get(ctx, up->src[0]))) {
        return false;
    }
    const ggml_tensor * w[2] = { gate->src[0], up->src[0] };
    float * d = (float *) glu->data;
    const int64_t ld = glu->nb[1] / sizeof(float);
    return ggml_cuda_q4g_tiles_mul(ctx, w, &d, &ld, 2, x, true, nullptr, 0, rows_only && x->ne[1] <= Q4G_CHUNK_ROWS && glu->ne[0] == 19968 ? glu : nullptr);
}
#endif // the products: HIP or CUDA
#else
bool ggml_cuda_q4g_tiles_chunk(const ggml_tensor *, int64_t) { return false; }
bool ggml_cuda_q4g_tiles_chunk_glu(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) { return false; }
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
bool ggml_cuda_q4g_tiles_mul(ggml_backend_cuda_context &, const ggml_tensor * const *, float * const *, const int64_t *, int, const ggml_tensor *, bool, const float *, int64_t, const ggml_tensor *) { return false; }
bool ggml_cuda_q4g_tiles_check() { return false; }
bool ggml_cuda_q4g_half_plan(ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
void ggml_cuda_q4g_half_restore(ggml_backend_cuda_context &) {}
bool ggml_cuda_q4g_tiles_parts(ggml_backend_cuda_context &, const ggml_tensor * const *, int, const ggml_tensor *) { return false; }
bool ggml_cuda_q4g_tiles_act(ggml_backend_cuda_context &, int64_t, int64_t, int8_t **, float **, int *) { return false; }
bool ggml_cuda_q4g_tiles_mul_raw(ggml_backend_cuda_context &, const ggml_tensor * const *, int, const ggml_tensor *, void *, const int *, const bool *, int64_t) { return false; }
void ggml_cuda_q4g_tiles_residual_prepare(ggml_backend_cuda_context &) {}
bool ggml_cuda_q4g_tiles_conv(ggml_backend_cuda_context &, const ggml_tensor *, ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_tensor *, bool) { return false; }
bool ggml_cuda_q4g_tiles_residual(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_tensor * const *, int, bool) { return false; }
bool ggml_cuda_q4g_tiles_gated(ggml_backend_cuda_context &, const ggml_tensor *, ggml_tensor *, const ggml_tensor *, bool) { return false; }
bool ggml_cuda_q4g_tiles_any(const ggml_tensor *) { return false; }
bool ggml_cuda_head_planes_is(const ggml_tensor *) { return false; }
bool ggml_cuda_head_planes_make(ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
void ggml_cuda_q4g_tiles_read(const ggml_tensor *, void *, size_t, size_t, size_t, size_t, size_t) {}
ggml_cuda_q4g_tiles_write::ggml_cuda_q4g_tiles_write(const ggml_tensor *) : b(nullptr) {}
ggml_cuda_q4g_tiles_write::~ggml_cuda_q4g_tiles_write() {}
#endif
