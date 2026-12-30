// Stress test of the expert cache's fill worker (ggml/src/ggml-cuda/moe-cache-fill.inc, the code moe-cache.cu compiles)
// against host-only stand-ins: a fake stream whose copies happen late (at the K-th query of the stream, K random, so a
// buffer reused or a source released too early shows), injected query and copy errors, and threads racing the worker as
// the real callers do: a producer of admissions (packed or per-tensor entries, from the arena or not, rewarm or not, from
// memory, from a sparse file mapping that is not in memory, or registered in place), the split dispatcher moving queued or
// staged jobs to the head with a flag the GPU waits for, invalidation of a layer's host memory (made PROT_NONE as soon as
// moe_cache_quiesce_range_locked returns), a trim of the device (its slabs made PROT_NONE as soon as it returns), a borrow
// waiting for the queue to idle, and the session stopping.
//
// After every run: each entry is either free or valid and byte-equal to its expert's host bytes; no job is left in flight
// or queued; the queue's byte count is 0; fills + failures + cancels = jobs; every moved-expert flag was raised exactly once
// with its pending count at 0; the arena's holds are given back; "expert fill failed" is logged only for injected errors and
// a device is trimmed at most once. A copy whose staging buffer changed between its call and its end aborts.
// --compare runs one fixed job sequence with GGML_CUDA_MOE_FILL_PIPELINE=0 and =1 (two child processes) and compares the
// final cache contents.
//
//   c++ -std=c++17 -O1 -g -fsanitize=thread -I ggml/src/ggml-cuda tests/filltest.cpp -o filltest -lpthread
//   GGML_CUDA_MOE_FILL_PIPELINE=1 ./filltest 2000 1 && GGML_CUDA_MOE_FILL_PIPELINE=0 ./filltest 2000 1 && ./filltest --compare 200
// (also: -fsanitize=address,undefined)

#include "moe-arena.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// ---- CUDA / ggml stand-ins ------------------------------------------------------------------------------------------
typedef int cudaError_t;
static const cudaError_t cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2,
                         cudaErrorNotReady = 600, cudaErrorUnknown = 999;
enum cudaMemcpyKind { cudaMemcpyHostToDevice };
static const unsigned cudaStreamNonBlocking = 1;
#define GGML_UNUSED(x) (void) (x)
#define GGML_LOG_INFO(...) do { if (getenv("V")) printf(__VA_ARGS__); } while (0)
#define MOE_ROLES 3

static void check_fail(const char * what, const char * file, int line) {
    fprintf(stderr, "FAIL %s at %s:%d\n", what, file, line);
    abort();
}
#define CHECK(x) do { if (!(x)) check_fail(#x, __FILE__, __LINE__); } while (0)

static int64_t ggml_time_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void ggml_cuda_set_device(int) {}

static uint64_t fnv(const void * p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ ((const uint8_t *) p)[i]) * 0x100000001b3ULL;
    }
    return h;
}

// the fake DMA: a copy happens when its stream's query says done (the latest a real one may read its source and write its
// destination); its source's hash is taken at the call and checked then
struct fake_copy { void * dst; const void * src; size_t n; uint64_t h; };
struct CUstream_st {
    std::vector<fake_copy> pending;
    int polls_left = 0;
    std::mt19937 rng;
};
typedef CUstream_st * cudaStream_t;

static std::atomic<int> g_max_polls{6};
static std::atomic<long long> g_queries{0}, g_issues{0};
static std::atomic<long long> g_fail_query{0}, g_fail_issue{0};   // the N-th query / copy call fails (0: never)
static std::atomic<int> g_injected{0};

static cudaError_t cudaMemcpyAsync(void * dst, const void * src, size_t n, cudaMemcpyKind, cudaStream_t s) {
    const long long k = ++g_issues;
    if (g_fail_issue.load() && k == g_fail_issue.load()) {
        g_injected++;
        return cudaErrorUnknown;
    }
    if (s->pending.empty()) {
        s->polls_left = 1 + (int) (s->rng() % (unsigned) g_max_polls.load());
    }
    s->pending.push_back({dst, src, n, fnv(src, n)});
    return cudaSuccess;
}
static void fake_complete(cudaStream_t s) {
    for (const fake_copy & c : s->pending) {
        if (fnv(c.src, c.n) != c.h) {
            check_fail("a copy's source changed before the copy ended (staging buffer reused?)", __FILE__, __LINE__);
        }
        memmove(c.dst, c.src, c.n);
    }
    s->pending.clear();
}
static cudaError_t cudaStreamQuery(cudaStream_t s) {
    if (s->pending.empty()) {
        return cudaSuccess;
    }
    const long long k = ++g_queries;
    if (g_fail_query.load() && k == g_fail_query.load()) {
        g_injected++;
        s->pending.clear();
        return cudaErrorUnknown;
    }
    if (--s->polls_left > 0) {
        return cudaErrorNotReady;
    }
    fake_complete(s);
    return cudaSuccess;
}
static cudaError_t cudaStreamSynchronize(cudaStream_t s) { fake_complete(s); return cudaSuccess; }
static cudaError_t cudaStreamDestroy(cudaStream_t s) { delete s; return cudaSuccess; }
static std::atomic<unsigned> g_stream_seed{1};
static cudaError_t cudaStreamCreateWithFlags(cudaStream_t * s, unsigned) {
    *s = new CUstream_st();
    (*s)->rng.seed(g_stream_seed++);
    return cudaSuccess;
}
static cudaError_t cudaStreamCreateWithPriority(cudaStream_t * s, unsigned f, int) { return cudaStreamCreateWithFlags(s, f); }
static cudaError_t cudaDeviceGetStreamPriorityRange(int * a, int * b) { *a = 0; *b = -1; return cudaSuccess; }
static cudaError_t cudaMemcpy(void * d, const void * s, size_t n, cudaMemcpyKind) { memmove(d, s, n); return cudaSuccess; }
static cudaError_t cudaMallocHost(void ** p, size_t n) { *p = aligned_alloc(4096, (n + 4095) / 4096 * 4096); return *p ? cudaSuccess : cudaErrorMemoryAllocation; }
static cudaError_t cudaFreeHost(void * p) { free(p); return cudaSuccess; }
static cudaError_t cudaGetLastError() { return cudaSuccess; }
static const char * cudaGetErrorString(cudaError_t) { return "injected"; }

// ---- the cache's types, as in moe-cache.cu (the fields the worker reads) ----------------------------------------------
struct moe_cache_key {
    const void * tensor = nullptr;
    int32_t expert = -1;
    bool operator==(const moe_cache_key & o) const { return tensor == o.tensor && expert == o.expert; }
};
struct moe_cache_key_hash {
    size_t operator()(const moe_cache_key & k) const { return std::hash<const void *>()(k.tensor) ^ ((size_t) k.expert * 0x9e3779b97f4a7c15ULL); }
};
using moe_expert_arena = moe_arena<moe_cache_key, moe_cache_key_hash>;

struct moe_cache_job {
    int pool = -1;
    int slot = -1;
    uint64_t generation = 0;
    moe_cache_key key;
    const void * source[MOE_ROLES] = {};
    size_t role_bytes[MOE_ROLES] = {};
    bool pad_follows[MOE_ROLES] = {};
    bool whole = false;
    size_t bytes = 0;
    bool rewarm = false;
    uint32_t * split_flag = nullptr;
    int * split_pending = nullptr;
    uint32_t split_seq = 0;
    int arena_hold = -1;
    moe_expert_arena * arena = nullptr;
    int64_t t_enqueued = 0;
};

// a moved-expert flag the "GPU" waits for: raised once, when its last job is done
struct split_group {
    uint32_t flag = 0;
    int pending = 0;
    int jobs = 0;
    std::atomic<int> done{0}, raised{0};
};
static void moe_cache_split_done_locked(const moe_cache_job & job) {
    if (job.split_flag) {
        split_group * g = (split_group *) ((char *) job.split_flag - offsetof(split_group, flag));
        g->done++;
        if (--*job.split_pending == 0) {
            __atomic_store_n(job.split_flag, job.split_seq, __ATOMIC_RELEASE);
            g->raised++;
        }
    }
}

enum class moe_cache_slot_state : unsigned char { free, copying, valid };
struct moe_cache_slot {
    moe_cache_key key;
    uint64_t generation = 0;
    int readers = 0;
    moe_cache_slot_state state = moe_cache_slot_state::free;
};
struct moe_cache_pool {
    size_t expert_size = 0;
    char * slab = nullptr;
    int n_slots = 0;
    std::vector<moe_cache_slot> slots;
    std::vector<int> free_slots;
    std::unordered_map<moe_cache_key, int, moe_cache_key_hash> map;
    size_t role_bytes[MOE_ROLES] = {};
    size_t role_offset[MOE_ROLES] = {};
    size_t role_pad[MOE_ROLES] = {};
};
static inline char * moe_cache_slot_ptr(const moe_cache_pool & pool, int index) { return pool.slab + (size_t) index * pool.expert_size; }
static void moe_cache_slot_reset(moe_cache_pool & pool, int index, bool add_to_free) {
    moe_cache_slot & slot = pool.slots[index];
    auto it = pool.map.find(slot.key);
    if (it != pool.map.end() && it->second == index) {
        pool.map.erase(it);
    }
    slot.key = {};
    slot.generation++;
    slot.readers = 0;
    slot.state = moe_cache_slot_state::free;
    if (add_to_free) {
        pool.free_slots.push_back(index);
    }
}
static void moe_cache_lru_push_back(moe_cache_pool &, int) {}
static void moe_cache_lru_push_front(moe_cache_pool &, int) {}

struct moe_lat { void add(uint64_t, uint64_t) {} };
struct moe_cache_demand { uint16_t count = 0; };

struct moe_cache_device {
    int logical = 0, physical = 0;
    std::atomic<bool> dead{false};
    std::vector<std::pair<uintptr_t, uintptr_t>> pinned;
    std::vector<std::unique_ptr<moe_cache_pool>> pools;
    std::unordered_map<moe_cache_key, moe_cache_demand, moe_cache_key_hash> demand_count;
    std::deque<moe_cache_job> queue, pregate_queue;
    struct pregate_candidate { int pool = -1; const void * tensor = nullptr; int32_t expert = -1; size_t size = 0; };
    std::vector<pregate_candidate> pg_cands;
    size_t pg_next = 0;
    bool pregate_window = false, pg_busy = false;
    long long pregate_served = 0;
    size_t queued_bytes = 0;
    bool inflight = false, inflight_rewarm = false;
    const void * inflight_source[2 * MOE_ROLES] = {};
    size_t inflight_bytes[2 * MOE_ROLES] = {};
    bool staged = false;
    moe_cache_job staged_job;
    long long fill_staged = 0, fill_staged_cold = 0, fill_staged_yield = 0, fill_cancels = 0;
    std::atomic<bool> retired{false};
    cudaStream_t fill_stream = nullptr;
    bool rewarm_bulk_pending = false;
    long long rewarm_restored = 0, fills = 0, fill_failures = 0;
    moe_lat lat_fill, lat_wait;
    std::thread worker;
};
struct moe_cache_session {
    struct { bool serial_fill = true; std::string fail_stage; } config;
    std::mutex mu, fill_mu;
    std::condition_variable cv, idle_cv;
    std::atomic<bool> stopping{false};
    struct active_source { size_t bytes = 0; int references = 0; };
    std::unordered_map<const void *, active_source> active_sources;
    std::vector<std::unique_ptr<moe_cache_device>> devices;
};

static int moe_pregate_k() { return 0; }
static bool moe_cache_enqueue_locked(moe_cache_session &, moe_cache_device &, moe_cache_pool &, int, const void *, int32_t,
                                     size_t, int &, bool &, bool, bool, bool, uint16_t = 0, bool = false) { return false; }
static void moe_cache_rewarm_feed_locked(moe_cache_session &, moe_cache_device &) {}
static void moe_cache_rewarm_bulk_locked(moe_cache_session &, moe_cache_device &, std::unique_lock<std::mutex> &) {}
static void moe_cache_rewarm_stop_locked(moe_cache_device &) {}
static bool moe_cache_fail(const moe_cache_session & s, const char * stage) { return s.config.fail_stage == stage; }
static bool moe_cache_ranges_overlap(const void * lhs, size_t lhs_size, const void * rhs, size_t rhs_size) {
    if (!lhs || !rhs || lhs_size == 0 || rhs_size == 0) {
        return false;
    }
    const uintptr_t l = (uintptr_t) lhs, r = (uintptr_t) rhs;
    return l <= r ? r - l < lhs_size : l - r < rhs_size;
}
static std::atomic<int> g_fail_logs{0}, g_trims{0}, g_trim_calls{0};
static std::atomic<long long> g_staged_moved{0};   // moved-expert flags set on the staged job in place
static bool moe_cache_cuda_ok(moe_cache_device & device, cudaError_t error, const char * operation, bool fatal) {
    if (error == cudaSuccess) {
        return true;
    }
    if (strcmp(operation, "expert fill") == 0) {
        g_fail_logs++;
    }
    if (fatal) {
        device.dead.store(true);
    }
    return false;
}
static size_t moe_cache_trim_session(moe_cache_session & session, int physical);

#include "moe-cache-fill.inc"

// moe_cache_trim_session's bookkeeping, then its slabs taken away (PROT_NONE: a late copy into them faults)
static size_t moe_cache_trim_session(moe_cache_session & session, int physical) {
    g_trim_calls++;
    moe_cache_device * d = session.devices[physical].get();
    std::unique_lock<std::mutex> lock(session.mu);
    if (!moe_cache_retire_locked(session, *d, lock)) {
        return 0;
    }
    for (auto & p : d->pools) {
        mprotect(p->slab, (size_t) p->n_slots * p->expert_size, PROT_NONE);
    }
    g_trims++;
    return 1;
}

// ---- the scenario ---------------------------------------------------------------------------------------------------
static const int N_EXPERT = 12;
struct region { char * base = nullptr; size_t bytes = 0; bool cold = false; };
struct layer_t {
    int pool = 0;
    region t[MOE_ROLES];   // packed: t[0] only
    size_t stride[MOE_ROLES] = {};
    bool gone = false;      // invalidated: never used again
    bool pinned = false;
    const void * key() const { return t[0].base; }
};

static size_t page_round(size_t n) { return (n + 4095) / 4096 * 4096; }
static char * map_region(size_t bytes, bool cold, std::mt19937 & rng, int & fd_out) {
    fd_out = -1;
    if (cold) {
        // a sparse file never read: none of its pages is in memory (mincore), each reads as zeros
        const char * dir = getenv("TMPDIR");
        std::string path = std::string(dir && *dir ? dir : ".") + "/filltest-XXXXXX";
        const int fd = mkstemp(path.data());
        CHECK(fd >= 0);
        CHECK(unlink(path.c_str()) == 0);
        CHECK(ftruncate(fd, (off_t) bytes) == 0);
        void * p = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        CHECK(p != MAP_FAILED);
        fd_out = fd;
        return (char *) p;
    }
    void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(p != MAP_FAILED);
    for (size_t i = 0; i < bytes; i += 4) {
        const uint32_t v = rng();
        memcpy((char *) p + i, &v, std::min<size_t>(4, bytes - i));
    }
    return (char *) p;
}

// the entry an expert's job fills, computed independently of the worker
static void expected_entry(const moe_cache_pool & p, const layer_t & L, int e, std::vector<char> & out) {
    out.assign(p.expert_size, 0);
    if (L.pool == 0) {
        memcpy(out.data(), L.t[0].base + (size_t) e * p.expert_size, p.expert_size);
        return;
    }
    for (int r = 0; r < MOE_ROLES; r++) {
        const char * src = L.t[r].base + (size_t) e * L.stride[r];
        memcpy(out.data() + p.role_offset[r], src, p.role_bytes[r]);
        if (p.role_pad[r]) {
            const bool follows = e + 1 < N_EXPERT;   // the next expert's blocks follow
            memcpy(out.data() + p.role_offset[r] + p.role_bytes[r], follows ? src + p.role_bytes[r] : src, p.role_pad[r]);
        }
    }
}

static unsigned r_sleep(uint32_t seed) { return (seed * 2654435761u) % 3000; }

struct run_result { uint64_t hash = 0; long long jobs = 0, fills = 0, failures = 0, cancels = 0, staged = 0, cold = 0, yield = 0, groups = 0; };

static run_result run_seed(uint32_t seed, bool chaos) {
    std::mt19937 rng(seed);
    const auto chance = [&](int pct) { return (int) (rng() % 100) < pct; };
    g_max_polls = 1 + (int) (rng() % 12);
    g_queries = 0;
    g_issues = 0;
    g_injected = 0;
    g_fail_logs = 0;
    g_trims = 0;
    g_trim_calls = 0;
    g_fail_query = chaos && chance(15) ? 1 + (long long) (rng() % 400) : 0;
    g_fail_issue = chaos && chance(10) ? 1 + (long long) (rng() % 300) : 0;

    moe_cache_session session;
    session.devices.emplace_back(new moe_cache_device());
    moe_cache_device & dev = *session.devices[0];
    std::vector<int> fds;

    // pool 0: packed entries (one copy each); pool 1: three tensors with pads
    for (int pi = 0; pi < 2; pi++) {
        auto p = std::make_unique<moe_cache_pool>();
        if (pi == 0) {
            p->expert_size = 8192 + 4096 * (rng() % 6);
        } else {
            size_t off = 0;
            for (int r = 0; r < MOE_ROLES; r++) {
                p->role_bytes[r] = 4096 + 1024 * (rng() % 8);
                p->role_pad[r] = (r != 1) ? 1024 : 0;
                p->role_offset[r] = off;
                off += (p->role_bytes[r] + p->role_pad[r] + 255) / 256 * 256;
            }
            p->expert_size = off;
        }
        p->n_slots = chaos ? 6 + (int) (rng() % 10) : 64;
        const size_t slab = page_round((size_t) p->n_slots * p->expert_size);
        p->slab = (char *) mmap(nullptr, slab, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(p->slab != MAP_FAILED);
        p->slots.resize(p->n_slots);
        for (int i = p->n_slots - 1; i >= 0; i--) {
            p->free_slots.push_back(i);
        }
        dev.pools.push_back(std::move(p));
    }
    std::vector<layer_t> layers(chaos ? 6 : 4);
    for (size_t li = 0; li < layers.size(); li++) {
        layer_t & L = layers[li];
        L.pool = (int) (li % 2);
        const moe_cache_pool & p = *dev.pools[L.pool];
        const bool cold = chance(30);
        for (int r = 0; r < (L.pool == 0 ? 1 : MOE_ROLES); r++) {
            L.stride[r] = L.pool == 0 ? p.expert_size : p.role_bytes[r];
            // the last expert's pad reads its own first bytes; one stride more keeps the region mapped
            L.t[r].bytes = page_round((size_t) N_EXPERT * L.stride[r]);
            int fd = -1;
            L.t[r].base = map_region(L.t[r].bytes, cold, rng, fd);
            L.t[r].cold = cold;
            if (fd >= 0) {
                fds.push_back(fd);
            }
        }
        L.pinned = !cold && chance(20);
        if (L.pinned) {
            for (int r = 0; r < (L.pool == 0 ? 1 : MOE_ROLES); r++) {
                dev.pinned.push_back({(uintptr_t) L.t[r].base, (uintptr_t) L.t[r].base + L.t[r].bytes});
            }
        }
    }
    std::sort(dev.pinned.begin(), dev.pinned.end());

    // the arena: slots holding a copy of some experts of the packed layers (their reads are held by the job)
    moe_expert_arena arena;
    const size_t arena_slot_bytes = dev.pools[0]->expert_size;
    const int arena_n = 8;
    std::vector<char> arena_mem((size_t) arena_n * arena_slot_bytes);
    arena.init(arena_mem.data(), arena_slot_bytes, arena_n);
    std::vector<std::pair<int, int>> arena_of(arena_n, {-1, -1});   // slot -> (layer, expert)
    for (int s = 0; s < arena_n; s++) {
        const int li = 2 * (int) (rng() % (layers.size() / 2));
        const int e = (int) (rng() % N_EXPERT);
        memcpy(arena.ptr(s), layers[li].t[0].base + (size_t) e * arena_slot_bytes, arena_slot_bytes);
        arena.slots[s].part[0] = arena.ptr(s);
        arena.slots[s].valid = true;
        arena_of[s] = {li, e};
    }

    dev.worker = std::thread(moe_cache_worker, &session, &dev);
    std::deque<split_group> groups;
    std::atomic<long long> jobs{0};
    std::atomic<bool> producing{true};
    uint32_t seq = 0;

    // an admission (session lock held): a free entry (or a valid one evicted), the job queued
    const auto admit_locked = [&](std::mt19937 & r) -> bool {
        if (dev.dead.load() || session.stopping) {
            return false;
        }
        const int li = (int) (r() % layers.size());
        layer_t & L = layers[li];
        if (L.gone) {
            return false;
        }
        const int e = (int) (r() % N_EXPERT);
        moe_cache_pool & p = *dev.pools[L.pool];
        const moe_cache_key key{L.key(), e};
        if (p.map.count(key)) {
            return false;
        }
        if (p.free_slots.empty()) {
            if (!chaos) {
                return false;
            }
            const int v = (int) (r() % p.n_slots);
            if (p.slots[v].state != moe_cache_slot_state::valid) {
                return false;
            }
            moe_cache_slot_reset(p, v, true);
        }
        const int s = p.free_slots.back();
        p.free_slots.pop_back();
        moe_cache_slot & slot = p.slots[s];
        slot.key = key;
        slot.state = moe_cache_slot_state::copying;
        p.map[key] = s;
        moe_cache_job j;
        j.pool = L.pool;
        j.slot = s;
        j.generation = slot.generation;
        j.key = key;
        j.bytes = p.expert_size;
        j.rewarm = chaos && r() % 4 == 0;
        j.t_enqueued = ggml_time_us();
        if (L.pool == 0) {
            j.whole = true;
            j.source[0] = L.t[0].base + (size_t) e * p.expert_size;
            j.role_bytes[0] = p.expert_size;
            for (int a = 0; a < arena_n && chaos; a++) {
                if (arena_of[a] == std::make_pair(li, e) && r() % 2 == 0) {
                    arena.slots[a].readers.fetch_add(1);
                    j.arena = &arena;
                    j.arena_hold = a;
                    break;
                }
            }
        } else {
            for (int k = 0; k < MOE_ROLES; k++) {
                j.source[k] = L.t[k].base + (size_t) e * L.stride[k];
                j.role_bytes[k] = p.role_bytes[k];
                j.pad_follows[k] = p.role_pad[k] && e + 1 < N_EXPERT;
            }
        }
        dev.queue.push_back(j);
        dev.queued_bytes += j.bytes;
        jobs++;
        session.cv.notify_all();
        return true;
    };

    std::thread producer([&] {
        std::mt19937 r(seed * 7 + 1);
        const int n = chaos ? 150 + (int) (r() % 250) : 120;
        for (int i = 0; i < n && producing; i++) {
            {
                std::lock_guard<std::mutex> lock(session.mu);
                admit_locked(r);
            }
            if (chaos && r() % 3 == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(r() % 60));
            }
        }
    });

    // the split dispatcher: a queued job moved to the head, or the staged job given the flag in place
    std::thread splitter;
    if (chaos) {
        splitter = std::thread([&] {
            std::mt19937 r(seed * 13 + 5);
            while (producing) {
                {
                    std::lock_guard<std::mutex> lock(session.mu);
                    if (!dev.dead.load() && !session.stopping) {
                        std::vector<moe_cache_job> moved;
                        bool staged_one = false;
                        const int want = 1 + (int) (r() % 2);
                        if (dev.staged && !dev.staged_job.split_flag && r() % 2 == 0) {
                            staged_one = true;
                        }
                        for (int k = 0; k < want - (int) staged_one && !dev.queue.empty(); k++) {
                            const size_t at = r() % dev.queue.size();
                            if (dev.queue[at].split_flag) {
                                continue;
                            }
                            moved.push_back(dev.queue[at]);
                            dev.queue.erase(dev.queue.begin() + (long) at);
                        }
                        if (staged_one || !moved.empty()) {
                            groups.emplace_back();
                            split_group & g = groups.back();
                            g.jobs = g.pending = (int) moved.size() + (int) staged_one;
                            ++seq;
                            for (auto & j : moved) {
                                j.split_flag = &g.flag;
                                j.split_pending = &g.pending;
                                j.split_seq = seq;
                            }
                            for (auto it = moved.rbegin(); it != moved.rend(); ++it) {
                                dev.queue.push_front(*it);
                            }
                            if (staged_one) {
                                g_staged_moved++;
                                dev.staged_job.split_flag = &g.flag;
                                dev.staged_job.split_pending = &g.pending;
                                dev.staged_job.split_seq = seq;
                            }
                            session.cv.notify_all();
                        }
                    }
                }
                std::this_thread::sleep_for(std::chrono::microseconds(r() % 200));
            }
        });
    }

    // invalidations, a borrow's wait for idle, a trim
    std::thread chaos_thread;
    if (chaos) {
        chaos_thread = std::thread([&] {
            std::mt19937 r(seed * 31 + 7);
            const bool will_trim = r() % 4 == 0;
            for (int step = 0; step < 6 && producing; step++) {
                std::this_thread::sleep_for(std::chrono::microseconds(200 + r() % 1500));
                const int what = (int) (r() % 3);
                if (what == 0) {
                    const int li = (int) (r() % layers.size());
                    std::vector<region> gone;
                    {
                        std::unique_lock<std::mutex> lock(session.mu);
                        layer_t & L = layers[li];
                        if (L.gone) {
                            continue;
                        }
                        L.gone = true;
                        for (int k = 0; k < (L.pool == 0 ? 1 : MOE_ROLES); k++) {
                            moe_cache_quiesce_range_locked(session, L.t[k].base, L.t[k].bytes, lock);
                            gone.push_back(L.t[k]);
                        }
                        // nothing of the range in flight or queued any more; its entries reset (moe_cache_invalidate_session)
                        moe_cache_pool & p = *dev.pools[L.pool];
                        for (int s = 0; s < p.n_slots; s++) {
                            if (p.slots[s].key.tensor == L.key()) {
                                CHECK(p.slots[s].state != moe_cache_slot_state::copying);
                                if (p.slots[s].state != moe_cache_slot_state::free) {
                                    moe_cache_slot_reset(p, s, true);
                                }
                            }
                        }
                        for (const auto & j : dev.queue) {
                            CHECK(j.key.tensor != L.key());
                        }
                    }
                    for (const region & g : gone) {
                        CHECK(mprotect(g.base, g.bytes, PROT_NONE) == 0);
                    }
                } else if (what == 1) {
                    std::unique_lock<std::mutex> lock(session.mu);
                    if (session.idle_cv.wait_for(lock, std::chrono::milliseconds(3), [&] {
                            return (dev.queue.empty() && !dev.inflight) || dev.dead.load(); })) {
                        CHECK(dev.dead.load() || !dev.staged);
                    }
                } else if (will_trim) {
                    moe_cache_trim_session(session, 0);
                }
            }
        });
    }

    producer.join();
    if (!chaos) {
        // every admission copied: the queue idle
        std::unique_lock<std::mutex> lock(session.mu);
        session.idle_cv.wait(lock, [&] { return (dev.queue.empty() && !dev.inflight) || dev.dead.load(); });
    }
    if (chaos) {
        std::this_thread::sleep_for(std::chrono::microseconds(r_sleep(seed)));
    }
    producing = false;
    if (splitter.joinable()) {
        splitter.join();
    }
    if (chaos_thread.joinable()) {
        chaos_thread.join();
    }
    // the session stops (moe_cache_session_destroy): what is queued is cancelled, the worker ends
    {
        std::lock_guard<std::mutex> lock(session.mu);
        session.stopping = true;
        moe_cache_cancel_queue_locked(dev, nullptr, 0, true);
        session.cv.notify_all();
    }
    dev.worker.join();

    // ---- invariants ----
    run_result res;
    CHECK(dev.queue.empty());
    CHECK(!dev.inflight);
    CHECK(!dev.staged);
    CHECK(dev.queued_bytes == 0);
    for (int r2 = 0; r2 < 2 * MOE_ROLES; r2++) {
        CHECK(dev.inflight_source[r2] == nullptr);
    }
    res.jobs = jobs;
    res.fills = dev.fills;
    res.failures = dev.fill_failures;
    res.cancels = dev.fill_cancels;
    res.staged = dev.fill_staged;
    res.cold = dev.fill_staged_cold;
    res.yield = dev.fill_staged_yield;
    if (res.fills + res.failures + res.cancels != res.jobs) {
        fprintf(stderr, "seed %u: jobs %lld != fills %lld + failures %lld + cancels %lld\n", seed, res.jobs, res.fills, res.failures, res.cancels);
        CHECK(false);
    }
    for (split_group & g : groups) {
        CHECK(g.pending == 0);
        CHECK(g.raised.load() == 1);
        CHECK(g.done.load() == g.jobs);
        res.groups++;
    }
    for (int s = 0; s < arena_n; s++) {
        CHECK(arena.slots[s].readers.load() == 0);
    }
    CHECK(g_fail_logs.load() <= g_injected.load());   // no "expert fill failed" but for an injected error
    CHECK(g_trims.load() <= 1);
    CHECK(g_injected.load() == 0 || dev.dead.load());
    const bool trimmed = g_trims.load() > 0;
    uint64_t h = 0xcbf29ce484222325ULL;
    std::vector<char> want;
    for (size_t pi = 0; pi < dev.pools.size() && !trimmed; pi++) {
        moe_cache_pool & p = *dev.pools[pi];
        for (int s = 0; s < p.n_slots; s++) {
            const moe_cache_slot & slot = p.slots[s];
            CHECK(slot.state != moe_cache_slot_state::copying);
            if (slot.state != moe_cache_slot_state::valid) {
                continue;
            }
            int li = -1;
            for (size_t k = 0; k < layers.size(); k++) {
                if (layers[k].key() == slot.key.tensor) {
                    li = (int) k;
                }
            }
            CHECK(li >= 0 && !layers[li].gone);
            expected_entry(p, layers[li], slot.key.expert, want);
            if (memcmp(want.data(), moe_cache_slot_ptr(p, s), p.expert_size) != 0) {
                fprintf(stderr, "seed %u: pool %zu slot %d (layer %d expert %d) differs from its expert's bytes\n", seed, pi, s, li, slot.key.expert);
                CHECK(false);
            }
            h = (h ^ fnv(&li, sizeof(li))) * 0x100000001b3ULL;
            h = (h ^ (uint64_t) slot.key.expert ^ ((uint64_t) s << 20) ^ ((uint64_t) pi << 40)) * 0x100000001b3ULL;
            h = (h ^ fnv(moe_cache_slot_ptr(p, s), p.expert_size)) * 0x100000001b3ULL;
        }
    }
    res.hash = h;

    for (auto & p : dev.pools) {
        munmap(p->slab, page_round((size_t) p->n_slots * p->expert_size));
    }
    for (layer_t & L : layers) {
        for (int k = 0; k < (L.pool == 0 ? 1 : MOE_ROLES); k++) {
            munmap(L.t[k].base, L.t[k].bytes);
        }
    }
    for (int fd : fds) {
        close(fd);
    }
    return res;
}

int main(int argc, char ** argv) {
    // small pieces: the staging is polled many times per job
    setenv("GGML_CUDA_MOE_FILL_PIECE_KB", "4", 0);
    if (argc >= 2 && strcmp(argv[1], "--compare") == 0) {
        // one fixed job sequence per seed, without and with the pipeline: the same final cache
        const int seeds = argc >= 3 ? atoi(argv[2]) : 100;
        int bad = 0;
        long long staged = 0;
        for (int s = 1; s <= seeds; s++) {
            uint64_t hashes[2] = {};
            for (int m = 0; m < 2; m++) {
                int fd[2];
                CHECK(pipe(fd) == 0);
                const pid_t pid = fork();
                if (pid == 0) {
                    setenv("GGML_CUDA_MOE_FILL_PIPELINE", m ? "1" : "0", 1);
                    const run_result r = run_seed((uint32_t) s, false);
                    CHECK(r.fills == r.jobs);
                    const uint64_t out[2] = {r.hash, (uint64_t) r.staged};
                    CHECK(write(fd[1], out, sizeof(out)) == (ssize_t) sizeof(out));
                    _exit(0);
                }
                close(fd[1]);
                uint64_t in[2] = {};
                CHECK(read(fd[0], in, sizeof(in)) == (ssize_t) sizeof(in));
                hashes[m] = in[0];
                staged += m ? (long long) in[1] : 0;
                close(fd[0]);
                int status = 0;
                waitpid(pid, &status, 0);
                CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
            }
            if (hashes[0] != hashes[1]) {
                fprintf(stderr, "seed %d: final cache differs between FILL_PIPELINE=0 and =1\n", s);
                bad++;
            }
        }
        printf("compare: %d seeds, %d differ (pipelined runs: %lld jobs staged ahead)\n", seeds, bad, staged);
        return bad ? 1 : 0;
    }
    const int seeds = argc >= 2 ? atoi(argv[1]) : 200;
    const uint32_t first = argc >= 3 ? (uint32_t) atoi(argv[2]) : 1;
    run_result tot;
    long long trimmed = 0, injected = 0;
    for (int i = 0; i < seeds; i++) {
        const run_result r = run_seed(first + (uint32_t) i, true);
        tot.jobs += r.jobs; tot.fills += r.fills; tot.failures += r.failures; tot.cancels += r.cancels;
        tot.staged += r.staged; tot.cold += r.cold; tot.yield += r.yield; tot.groups += r.groups;
        trimmed += g_trims.load();
        injected += g_injected.load();
    }
    printf("filltest pipeline=%s: %d seeds, %lld jobs: %lld fills, %lld failures, %lld cancels; staged ahead %lld, left cold %lld, "
           "behind a moved expert %lld; %lld moved-expert flags (%lld on the staged job); %lld trims, %lld injected errors: OK\n",
           getenv("GGML_CUDA_MOE_FILL_PIPELINE") ? getenv("GGML_CUDA_MOE_FILL_PIPELINE") : "default", seeds, tot.jobs, tot.fills,
           tot.failures, tot.cancels, tot.staged, tot.cold, tot.yield, tot.groups, g_staged_moved.load(), trimmed, injected);
    return 0;
}
