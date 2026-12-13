#pragma once

#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>
#include <limits.h>

// Admission floor, consistent in fit, context setup, and the provider.
static inline size_t ggml_moe_cache_effective_min_expert_bytes(
        int wtype, int explicit_minimum, size_t default_minimum) {
    (void) wtype;
    (void) explicit_minimum;
    return default_minimum;
}

// Slot IDs remain int32; the kernels take each entry's address (64 bits), not an index from the pool's base.
static inline size_t ggml_moe_cache_max_pool_slots(int wtype, size_t expert_size) {
    const size_t type_size = ggml_type_size((enum ggml_type)wtype);
    if (!type_size || !expert_size || expert_size % type_size != 0) return 0;
    size_t slots = SIZE_MAX / expert_size;
    if (slots > INT_MAX) slots = INT_MAX;
    return slots;
}

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_moe_cache_config {
    size_t budget_bytes;
    size_t reserve_bytes;
    // 0 means reserve_bytes is a provider default that may be hardware-resolved.
    int32_t reserve_explicit;
    size_t minimum_slab_bytes;
    size_t min_expert_bytes;
    // 0 lets each selected device raise or lower the admission floor.
    int32_t min_expert_explicit;
    int32_t max_batch;
    int32_t min_compute_capability;
    // 1 preserves the provider's automatic admission and safety policy.
    int32_t automatic;
    int32_t min_devices;
    // -1 selects the provider policy; 0..8 is a fixed total per node.
    int32_t overlap_cpu_rows;
    // -1 selects the provider policy; 0 disables expert-parallel dispatch.
    int32_t expert_parallel;
    const char * profile_path;
};

struct ggml_moe_cache_device_caps {
    int32_t logical_device;
    int32_t physical_device;
    int32_t compute_capability;
    // Effective admission floor for this device and configuration.
    size_t min_expert_bytes;
    size_t recommended_reserve_bytes;
};

static inline size_t ggml_moe_cache_effective_reserve_bytes(
        int32_t reserve_explicit,
        size_t configured_reserve_bytes,
        size_t automatic_reserve_bytes) {
    return reserve_explicit ? configured_reserve_bytes : automatic_reserve_bytes;
}

struct ggml_moe_cache_shape_caps {
    size_t scratch_bytes;
    size_t pool_bytes;
    size_t minimum_bytes;
};

struct ggml_moe_cache_tensor_desc {
    const char * name;
    const void * data;
    size_t expert_size;
    int64_t n_in;
    int64_t n_out;
    int64_t n_expert;
    int32_t type;
};

enum ggml_moe_cache_mode {
    GGML_MOE_CACHE_MODE_UNSPECIFIED = -1,
    GGML_MOE_CACHE_MODE_OFF = 0,
    GGML_MOE_CACHE_MODE_AUTO = 1,
    GGML_MOE_CACHE_MODE_ON = 2,
};

// Miss latency buckets, in microseconds. Index GGML_MOE_LAT_BUCKETS counts everything above the last bound.
// a queue wait spans microseconds to a full refill, a fill or a disk read stays in the millisecond range
#define GGML_MOE_LAT_BUCKETS 9
static const uint64_t ggml_moe_lat_bucket_us[GGML_MOE_LAT_BUCKETS] = {
    32, 64, 128, 512, 4096, 16384, 65536, 262144, 1048576
};
static const uint64_t ggml_moe_lat_bucket_us_io[GGML_MOE_LAT_BUCKETS] = {
    128, 256, 512, 1024, 2048, 5120, 10240, 20480, 65536
};
static inline int ggml_moe_lat_bucket(uint64_t us, bool io) {
    const uint64_t * b = io ? ggml_moe_lat_bucket_us_io : ggml_moe_lat_bucket_us;
    for (int i = 0; i < GGML_MOE_LAT_BUCKETS; i++) {
        if (us <= b[i]) {
            return i;
        }
    }
    return GGML_MOE_LAT_BUCKETS;
}

struct ggml_moe_cache_latency {
    uint64_t n;
    uint64_t sum_us;
    uint64_t max_us;
    uint64_t bytes;
    int32_t io;             // 1: fill / disk grid, 0: queue wait grid
    uint64_t bucket[GGML_MOE_LAT_BUCKETS + 1];
};

#define GGML_MOE_CACHE_MAX_DEVICES 16

struct ggml_moe_cache_device_stats {
    int32_t logical;        // the ggml CUDA device index of the card
    int32_t host_shared;    // EXPERT SPLIT: the host pin/arena belongs to another card

    size_t budget_bytes;    // the cache's budget on this card
    size_t allocated_bytes; // what the cache took from the device
    size_t pool_bytes;      // expert entries the pools hold (slots x expert_size)
    size_t pool_slots;
    size_t pool_used_slots;
    size_t zone_bytes;      // prefetch zones (lent or not)
    size_t loan_bytes;      // entries the compute buffers borrowed
    size_t arena_bytes;     // mapped expert arena
    size_t arena_used_bytes;
    size_t queue_bytes;
    size_t queue_jobs;

    uint64_t hits, misses, inserts, fills, fill_failures, evictions, insert_skips,
             admission_skips, dispatch_failures, collect_failures;
    uint64_t kv_takes, kv_moves, kv_evictions;
    uint64_t arena_reads_cpu, arena_reads_prefill, arena_read_failures,
             arena_cpu_hits, arena_evictions, arena_refused, arena_zone_full;

    struct ggml_moe_cache_latency fill; // host -> device copy of one missed expert
    struct ggml_moe_cache_latency wait; // job queued -> fill started
    struct ggml_moe_cache_latency disk; // O_DIRECT read of one expert into the arena
};

struct ggml_moe_cache_stats {
    int32_t n_devices;       // devices reported in out->devices
    int32_t n_devices_more;  // devices of the session beyond the array
    struct ggml_moe_cache_device_stats devices[GGML_MOE_CACHE_MAX_DEVICES];
};

struct ggml_moe_cache_api {
    const void * owner;

    int (*query_config)(int automatic, size_t budget_mib, struct ggml_moe_cache_config * config);
    int (*query_device)(void * device, const struct ggml_moe_cache_config * config, struct ggml_moe_cache_device_caps * caps);
    int (*query_shape)(int wtype, int64_t n_in, int64_t n_out, int64_t n_expert, size_t expert_size, struct ggml_moe_cache_shape_caps * caps);

    // The scheduler owns one cache session. backends contains the scheduler's actual backend set, so the provider can use only selected CUDA devices.
    void * (*session_create)(void * const * backends, int n_backends, const struct ggml_moe_cache_config * config);
    void   (*session_destroy)(void * session);
    // NULL and dormant sessions still create a suppressing thread-local scope.
    void   (*session_enter)(void * session);
    void   (*session_leave)(void * session);
    // the same scope for a scheduler sharing another's session (ggml_backend_sched_share_moe_cache): its graphs do
    // not count for the session's own phases (restoration after a prefill)
    void   (*session_enter_guest)(void * session);

    // Begin one CPU MUL_MAT_ID node. Returns an opaque plan, or NULL when the stock CPU path should handle the complete node.
    void * (*begin)(const char * tensor_name, const void * host_base, size_t expert_size,
                    int64_t n_in, int64_t n_out, int wtype, int64_t n_expert,
                    int64_t n_tokens, int64_t n_rows);

    // Tie a host expert tensor to the device of its layer (the backend that holds the layer's other weights): begin then
    // discovers it on that device only. An untied tensor is discovered on every device of the session.
    void   (*assign)(void * session, const void * host_base, void * backend);
    // Whether the host expert tensor is tied to the device of this backend (assign): 1 tied there, 0 tied elsewhere, -1
    // not tied (the session keeps the ties across the schedulers' rebuilds: a later scheduler finds them)
    int    (*assigned)(void * session, const void * host_base, void * backend);

    // Mark cache hits and enqueue bounded demand fills for misses. A nonnegative slot index means that the row may be omitted from CPU work only if dispatch subsequently succeeds.
    int (*plan)(void * node, const int32_t * ids, int n_ids, int32_t * slot_idx);

    // Dispatch all planned hit rows. Returns 1 only after the complete GPU operation has been accepted.
    // On 0, the caller must restore every row to the normal CPU mapping before worker threads start.
    int (*dispatch)(void * node, int wtype, int64_t n_in, int64_t n_out, int n_hits,
                    const int32_t * slot_idx, const float * const * act_rows);

    // Copy GPU results into dst_rows. On 0, the caller must recompute every skipped row on the CPU.
    int (*collect)(void * node, int n_hits, float * const * dst_rows, int64_t n_out);

    // Releases slot pins and all per-node ownership. Must be called exactly once for every non-NULL begin result, on every success or failure path.
    void (*end)(void * node);

    // Dispatch one fused up * GLU(gate) operation over experts resident for both tensors. When down is non-NULL, continue through the down projection for rows resident in all three tensors. This is used only after the CPU backend proves that the corresponding nodes form an elidable subgraph. ids and act_rows contain n_rows flattened token-major routed rows. Returns a regular node accepted by collect/end and marks the skipped logical rows in hit_mask.
    void * (*fused_begin)(const struct ggml_moe_cache_tensor_desc * up,
                          const struct ggml_moe_cache_tensor_desc * gate,
                          const struct ggml_moe_cache_tensor_desc * down,
                          int glu_op, float up_min, float up_max,
                          float gate_min, float gate_max,
                          const int32_t * ids, int n_rows, int64_t n_tokens,
                          const float * const * act_rows, uint64_t * hit_mask);

    // Host buffer mutation or teardown notification. Sessions cancel or finish any fill that still reads the supplied range before this call returns.
    void (*invalidate)(const void * base, size_t size);

    // Expert prefetch support. set_lend_size states the size of one prefetch slot (the
    // largest offloaded expert tensor, padded) and how many slots the prefetch wants; the
    // provider keeps that much room at the tail of as many pools, one slot per pool. lend
    // empties up to n_zones such zones on the device of 'backend' and returns how many it
    // lent with their addresses (at least two), or 0 without lending anything (for
    // instance before the cache has created its pools). restore gives every lent zone of
    // that device back. Both are called between graphs, never concurrently with
    // plan/dispatch on the same session.
    void (*set_lend_size)(void * session, size_t bytes, int n_zones);
    // Prefill: the experts of a prefetched MUL_MAT_ID weight (host tensor w, for node) that the cache holds are read
    // in place, the prefetch copies only the others. prefill_residents writes the device address of w's part of each
    // resident expert's entry into addrs[e] (0 for the others), pins those entries and returns how many; -1 when the
    // node does not take a table of addresses (then nothing is pinned and the whole tensor is copied). prefill_table
    // registers the table the node reads (device memory, n_expert addresses) until it is called with NULL;
    // prefill_unpin releases the pins once the device is done with them (before any lend, borrow or KV move).
    int  (*prefill_residents)(void * session, void * backend, const struct ggml_tensor * node,
                              const struct ggml_tensor * w, uint64_t * addrs);
    void (*prefill_table)(const void * w_data, const uint64_t * table);
    // Prefill, the experts the prefetch copies (resident[e] == 0): srcs[e] is the host address of w's part of expert e in
    // the expert arena (read there with O_DIRECT first when the arena does not hold it), NULL to copy it from w.
    // *pad: the bytes after an arena expert's part that are its pad (MMQ's reads past the last row). Called for prefetch
    // slot 'slot' once its previous copies are done: the arena slots that call used are released then (all of them by
    // prefill_unpin). Returns the number of experts taken from the arena.
    int  (*prefill_sources)(void * session, void * backend, const struct ggml_tensor * w, const uint64_t * resident,
                            const void ** srcs, size_t * pad, int slot);
    void (*prefill_unpin)(void * session);
    int  (*lend)(void * session, void * backend, size_t bytes, void ** zones, int n_zones);
    void (*restore)(void * session, void * backend);
    // GGML_CUDA_MOE_RING_PREFILL: the prompt's expert ring in the zones the scheduler borrowed (base, bytes), or none
    // (base NULL: the ring's copies and reads end before the zones go back)
    void (*ring_zone)(void * session, void * backend, void * base, size_t bytes);

    // Plain memory lending, for the compute buffer of a prefill graph: borrow returns a
    // contiguous block of at least 'bytes' taken from the cache of this backend's device
    // (evicting its coldest experts), or NULL if no pool can spare that much; give_back
    // returns it. Called between graphs, never concurrently with plan/dispatch.
    void * (*borrow)(void * session, void * backend, size_t bytes);
    void (*give_back)(void * session, void * backend, void * ptr);
    // true if 'buf' holds memory borrowed from a cache, false if it was allocated outside it (a borrowed buffer type's
    // fallback when no pool could spare the bytes)
    bool (*lent)(ggml_backend_buffer_t buf);

    // Buffer type whose allocations come from this session's cache on that backend's
    // device (falling back to a normal allocation), for the scheduler's compute buffers.
    ggml_backend_buffer_type_t (*compute_buffer_type)(void * session, void * backend);

    // ggml-alloc announces every chunk it is about to allocate from 'buft', before the
    // first one, so that the provider can seat them all at once. Other types are ignored.
    // Returns false when the cache cannot hold them (they would be allocated outside it), else true
    bool (*plan_borrows)(ggml_backend_buffer_type_t buft, const size_t * sizes, int n_sizes);

    // true if allocations of 'buft' are borrowed from a cache: ggml-alloc then also shrinks
    // them when a graph needs less, so that the cache gets the memory back
    bool (*borrows)(ggml_backend_buffer_type_t buft);

    // the cache's memory, counters and miss latency per device, for the server's metrics and log; false when the
    // session reports none (no device yet, or a provider without stats)
    bool (*stats)(void * session, struct ggml_moe_cache_stats * out);
    // the hosted MoE blocks' CPU work since the start, every session of the process: the rows (token x expert), the
    // distinct experts per block computed on the CPU, and of those the ones a token past a block's first brings first
    // (relaxed atomics: cheap enough for every step)
    void (*cpu_counts)(uint64_t * rows, uint64_t * experts, uint64_t * later);

    // The end of the KV cache lent to the expert cache. A KV tensor whose rows are cells (one row per cell, the
    // cells in order) is registered once, before the pools are built: the rows past the first step are lent to the
    // pools, which take them as ranges when they are built (before any graph: their virtual base never moves again).
    // kv_set_rows: the KV now uses its first 'rows' rows (n_kv): the lent rows below the step boundary above them go
    // back to the KV (their entries evacuated, the memory zeroed), those past it come back to the cache. The caller
    // has synchronized the device; it returns at once when the step boundary does not change. kv_first_lent_row: the
    // first row that may be lent (0: none), for the KV's own writes past its used cells (clear, shift).
    void (*kv_register)(void * session, const struct ggml_tensor * tensor, size_t row_bytes);
    bool (*kv_needs_set_rows)(void * session, int64_t rows);
    void (*kv_set_rows)(void * session, int64_t rows);
    int64_t (*kv_first_lent_row)(void * session);

    // rewarm_now: the restoration of the entries the prefill's loans evicted starts now (the caller gave the loans
    // back), not at the first hosted layer of the next graph that does not lend. rewarm_active: it is still going on
    void (*rewarm_now)(void * session);
    bool (*rewarm_active)(void * session);

    // Whole experts computed on the CPU, registered by ggml-cpu: for n_tokens tokens with
    // activations act [n_embd, n_tokens] and k experts each, experts [k, n_tokens],
    // out[(t*k + i)*n_embd ...] = down(swiglu(gate, up)) of expert experts[t*k + i] on token t.
    // An expert several tokens use is read once. For the MoE block the GPU hosts (the cache plans
    // it and hands the missed experts to a host thread); never called from a graph compute thread.
    // act_q8 (optional): the same activations already quantized as q8_0 blocks of 32 with the bytes of
    // the GPU's q8_1, one row per token: the CPU then does not quantize them.
    // src (optional, k = 1): per row, its expert's gate, up and down in the expert arena, NULL for the tensor's.
    void (*cpu_experts)(const struct ggml_tensor * gate_w, const struct ggml_tensor * up_w,
                        const struct ggml_tensor * down_w, const float * act, const void * act_q8,
                        const int32_t * experts, const void * const * src, int k, int n_tokens, float * out,
                        int n_threads);
    // the calling thread's OpenMP team waits without spinning after a parallel region (LLVM / Intel OpenMP; nothing
    // elsewhere): for a thread that computes CPU experts now and then beside the one that computes most of them. Its
    // workers otherwise spin for KMP_BLOCKTIME (200 ms) after each call, on the cores of the other team
    void (*cpu_team_passive)(void);
    // the calling thread's OpenMP team after its next parallel regions: spinning for KMP_BLOCKTIME (spin, the default),
    // or asleep at once. The scheduler's thread before each graph: asleep after a prompt's (its CPU work done, the team
    // would otherwise spin 200 ms on the cores the prefill ring's CPU share computes on), spinning in generation (the
    // experts' team between the layers)
    void (*cpu_team_spin)(bool spin);
    // before the cache sizes itself on the free memory: create the queues and scratch later work needs
    void (*prepare_queues)(void * session, const struct ggml_cgraph * graph);
    // the routed rows of the largest MoE block the backend hosts (the scheduler leaves no larger one on the GPU)
    int  (*hosted_max_rows)(void);
    // the largest piece one pool of the backend's device can lend now, 0 when not known (the compute buffers borrowed
    // from the cache are asked in chunks no larger: a small card's pools are smaller than the default chunk)
    size_t (*largest_lend)(void * session, void * backend);
    // what the backend's device could lend the compute buffers now, in bytes: the free room above the cache's floor and
    // under the prefetch zones (the banded slab), or every pool's lendable entries; 0 when not known
    size_t (*lend_room)(void * session, void * backend);
    // whether every GPU of the backend has a flash attention kernel that reads a QSA tile mask (ggml_qsa_select_tiles):
    // the graph builder keeps the dense slices otherwise (RDNA2 has none: the node ran on the CPU, #46); null: not known
    bool (*qsa_tiles)(void);
    // the cells of the KV cache from which the backend's attention of a list per query (ggml_qsa_select_tiles of 1) is
    // faster than its tiles of 16 queries (RDNA2, which has no tiles: than the dense slices); null or 0: not known (the
    // graph builder's own limit)
    int64_t (*qsa_query_min_kv)(void);
    // whether every GPU of the backend, without a kernel for the tiles (qsa_tiles false), has the attention of a list
    // per query (ggml_qsa_select_tiles of 1) for a K and a V of these types (ggml_type), heads of d_head values, n_head_q
    // heads of queries in all and n_head_kv of the cache: RDNA2, a q8_0 K and a q4_0 V of 256 values, 12 heads of queries
    // a head of the cache. null or false: none, the graph builder keeps the dense slices
    bool (*qsa_list)(int type_k, int type_v, int d_head, int n_head_q, int n_head_kv);
    // whether the prefill ring (GGML_CUDA_MOE_RING_PREFILL) can be used: false when only a part of the experts is in
    // registered RAM (the arena of a machine with less RAM than the experts take), where the ring would copy the others
    // through the page cache; the scheduler then keeps the prefetch and the graph builds no summed down. null: not known
    bool (*ring_usable)(void);
    // whether every GPU of the backend has the lightning indexer with the top-k fused (ggml_lightning_indexer_pos_topk,
    // which never writes the [n_kv, n_batch] scores); null or false: the graph builder keeps the scores and ggml_top_k
    bool (*indexer_topk)(void);
    // the hosted MoE's cost, to choose it over the prefetch: a block of 'rows' routed rows takes fixed_us + rows * row_us
    // hosted, its expert tensors' bytes / copy_bytes_per_us prefetched; false when not known (no device yet)
    bool (*hosted_cost)(void * session, double * copy_bytes_per_us, double * fixed_us, double * row_us);
    // the model's expert tensors in host memory, all cards together (page-rounded ranges, merged), and the GPUs they are
    // spread over: the host RAM they take is decided once for the whole session, at its first card (set before the
    // first graph; a pipeline stage's session does not see the other stage's tensors yet)
    void (*host_experts)(void * session, size_t bytes, int n_devices);
    // whether the session can host the MoE block of these three expert weights (their data): 0 when a device whose pools
    // are built knows one of them and the three are not one layer of a pool (a tensor under the cache's floor,
    // GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB, is never discovered: its layer has no shape); 1 otherwise, an unknown layer
    // included (a draft's, before its first presentation)
    int  (*hosts)(void * session, const void * gate, const void * up, const void * down);
    // whether every GPU of the backend has the attention of a list per query (ggml_qsa_select_tiles of 1) that reads a K
    // and a V of these types as stored, the V a q8_0 (no f16 copy of the cache: LLAMA_QWEN4_INDEXED_Q8, SPEC-0030 §13):
    // ggml-cuda's k_qattn_f16 on RDNA3. null or false: the graph builder converts the K/V to f16 first
    bool (*qsa_q8v)(int type_k, int type_v, int d_head, int n_head_q, int n_head_kv);
    // (appended last on purpose: the table's earlier offsets stay those of upstream's libraries; all of libggml-hip,
    // libggml-base and libllama still ship together)
};

// the table's layout is the ABI between libggml-base and the provider: members are appended only, every library rebuilt
#ifdef __cplusplus
static_assert(sizeof(struct ggml_moe_cache_api) == 56*sizeof(void *), "ggml_moe_cache_api: members are appended only");
static_assert(offsetof(struct ggml_moe_cache_api, qsa_q8v) == 55*sizeof(void *), "ggml_moe_cache_api: qsa_q8v is no longer last");
#else
_Static_assert(sizeof(struct ggml_moe_cache_api) == 56*sizeof(void *), "ggml_moe_cache_api: members are appended only");
_Static_assert(offsetof(struct ggml_moe_cache_api, qsa_q8v) == 55*sizeof(void *), "ggml_moe_cache_api: qsa_q8v is no longer last");
#endif

GGML_API struct ggml_moe_cache_api ggml_moe_cache;
GGML_API void ggml_moe_cache_unregister(const void * owner);
// reserve_mib: device memory kept out of the cache, 0 = the provider's (an explicit GGML_CUDA_MOE_CACHE_RESERVE_MB wins)
GGML_API void ggml_backend_sched_set_moe_cache(
        ggml_backend_sched_t sched, enum ggml_moe_cache_mode mode,
        size_t budget_mib, size_t reserve_mib, int expert_parallel, int cpu_overlap, const char * profile_path);

// the cache session outlives a scheduler rebuilt by a new reserve: detach it from the old one
// (lent zones and borrowed compute buffers go back to it first), attach it to the new one
GGML_API void * ggml_backend_sched_detach_moe_cache(ggml_backend_sched_t sched);
// the end of the KV cache lent to the expert cache (ggml_moe_cache.kv_*); no-ops without a session
GGML_API void    ggml_backend_sched_moe_cache_kv_register(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, size_t row_bytes);
GGML_API void    ggml_backend_sched_moe_cache_kv_set_rows(ggml_backend_sched_t sched, int64_t rows);
GGML_API int64_t ggml_backend_sched_moe_cache_kv_first_lent_row(ggml_backend_sched_t sched);
// ggml_moe_cache.rewarm_now / rewarm_active; no-ops (false) without a session or for a guest
GGML_API void    ggml_backend_sched_moe_cache_rewarm_now(ggml_backend_sched_t sched);
GGML_API bool    ggml_backend_sched_moe_cache_rewarm_active(ggml_backend_sched_t sched);
// the model's host expert bytes (all cards) and the GPUs they are spread over (ggml_moe_cache.host_experts); a no-op
// without a session
GGML_API void    ggml_backend_sched_moe_cache_host_experts(ggml_backend_sched_t sched, size_t bytes, int n_devices);
// the cache's memory, counters and miss latency per device, for the server's metrics and log; false when the scheduler
// has no session, is a guest, or the provider reports none
GGML_API bool    ggml_backend_sched_moe_cache_stats(ggml_backend_sched_t sched, struct ggml_moe_cache_stats * out);
// the hosted MoE blocks' CPU rows and distinct experts since the start (the process's every session); false without
GGML_API bool    ggml_backend_moe_cache_cpu_counts(uint64_t * rows, uint64_t * experts, uint64_t * later);
GGML_API void   ggml_backend_sched_attach_moe_cache(ggml_backend_sched_t sched, void * session);
// the session of a scheduler (NULL without one), to share it with another
GGML_API void * ggml_backend_sched_get_moe_cache(ggml_backend_sched_t sched);
// a scheduler of the same device uses another's session without owning it (the MTP draft, whose expert weights are in
// host memory: its MoE blocks are hosted by the GPU and their experts cached with the main model's). It never destroys
// it, does not prefetch and lends no KV, but borrows its compute buffers from it; the owner must outlive it. Replaces
// (and destroys) the scheduler's own session; NULL detaches.
GGML_API void   ggml_backend_sched_share_moe_cache(ggml_backend_sched_t sched, void * session);
// the expert weights (host memory) of a scheduler that will share this one's session, shown to the cache with this
// scheduler's own when it first primes it: the pools' shares of the budget count them
GGML_API void   ggml_backend_sched_set_moe_guest_weights(ggml_backend_sched_t sched, const struct ggml_tensor * const * weights, int n);

#ifdef __cplusplus
}
#endif
