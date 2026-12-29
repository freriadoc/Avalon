#include "llama-memory-hybrid-idx.h"

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"


#include <algorithm>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        type_k, type_v, v_trans, kv_size, n_pad, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_pad, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()) {
    // the cells' positions on the device: the QSA tables and masks read them in every graph (I32 [n_kv], 1 MiB at 256k,
    // uploaded each time otherwise), while only a few cells change from one graph to the next
    if (mem_idx && mem_idx->get_n_stream() == 1) {
        for (const auto & [buft, size] : mem_idx->memory_breakdown()) {
            if (size == 0 || ggml_backend_buft_is_host(buft)) {
                continue;
            }
            ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
            cell_pos_ctx.reset(ggml_init(params));
            cell_pos_dev = ggml_new_tensor_1d(cell_pos_ctx.get(), GGML_TYPE_I32, mem_idx->get_size());
            ggml_set_name(cell_pos_dev, "idx_cell_pos");
            cell_pos_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(cell_pos_ctx.get(), buft));
            if (!cell_pos_buf) {
                cell_pos_dev = nullptr;
                break;
            }
            const size_t size_stage = ggml_nbytes(cell_pos_dev);
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            ggml_backend_buffer_type_t buft_host = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            if (buft_host) {
                cell_pos_stage_buf.reset(ggml_backend_buft_alloc_buffer(buft_host, size_stage));
            }
            if (cell_pos_stage_buf) {
                cell_pos_stage = (llama_pos *) ggml_backend_buffer_get_base(cell_pos_stage_buf.get());
            } else {
                cell_pos_stage_vec.resize(mem_idx->get_size());
                cell_pos_stage = cell_pos_stage_vec.data();
            }
            break;
        }
    }
}

void llama_memory_hybrid_idx::sync_device(ggml_backend_sched_t sched) {
    llama_memory_hybrid::sync_device(sched);
    if (cell_pos_dev == nullptr) {
        return;
    }
    const auto & cells = mem_idx->get_cells(0);
    const auto [lo, hi] = cells.pos_dirty();
    if (lo >= hi) {
        return;
    }
    static_assert(sizeof(llama_pos) == sizeof(int32_t), "llama_pos is 32 bits");
    const size_t offs = (size_t) lo*sizeof(int32_t), size = (size_t) (hi - lo)*sizeof(int32_t);
    memcpy(cell_pos_stage + lo, cells.pos_data() + lo, size);
    // on the backend that runs the graph, ahead of it: no wait, and no write under a graph still reading the copy
    ggml_backend_t backend = nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_default_buffer_type(b) == ggml_backend_buffer_get_type(cell_pos_buf.get())) {
            backend = b;
            break;
        }
    }
    if (backend && ggml_backend_sched_queue_copy(sched, backend, cell_pos_dev, cell_pos_stage_buf.get(), cell_pos_stage + lo, offs, size)) {
        // with the graph's own small inputs
    } else if (backend) {
        ggml_backend_tensor_set_async(backend, cell_pos_dev, cell_pos_stage + lo, offs, size);
    } else {
        ggml_backend_tensor_set(cell_pos_dev, cell_pos_stage + lo, offs, size);
    }
    cells.pos_dirty_clear();
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                // the indexer's masks from positions need one sequence in the ubatch (kpool_pos_mode)
                const uint32_t n_multi_max = mem_idx && unified ? LLAMA_GRAPH_MULTI_SEQ_MAX_TOKENS : 0;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0, n_multi_max);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);

        // removing a sequence can free cells another sequence shared, but only this one is marked stale, so the
        // survivor would keep shared = true and pin cache_safe off forever; stale every sequence to re-derive it
        if (kpool_layout_shared()) {
            mem_idx_stale_set(-1, 0);
        }
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // the copy shares cells, which cannot hold two groupings, so both sides drop their cached keys
        mem_idx_stale_set(seq_id_src, 0);
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // cells shared with the dropped sequences become exclusive again, their keys were never cached
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    // The indexer mirrors the attention cache, so it uses the same PARTIAL_ONLY gate.
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        if (mem_idx) {
            mem_idx->state_write(io, seq_id, flags);
        }
    }

}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);
        }

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            if (mem_idx) {
                mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
                // the restore rewrites the cells behind the pool layout's back
                mem_idx_stale_set(seq_id, 0);
                // it can also change which cells are shared; re-derive sharing for every sequence, as seq_rm does
                if (kpool_layout_shared()) {
                    mem_idx_stale_set(-1, 0);
                }
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
        // clearing this sequence can end a sharing the survivor would otherwise keep flagged (see seq_rm)
        if (kpool_layout_shared()) {
            mem_idx_stale_set(-1, 0);
        }
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;

        // Length of the longest prefix [0, n_identity) where cells[j].second == j (order-mode device layout).
        size_t n_identity = 0;

        // Whether any cell also carries another sequence, which rules out caching this sequence's pooled keys.
        bool shared = false;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
    bool cache_safe      = true;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
    bool     cache_safe  = true;
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

bool llama_memory_hybrid_idx::kpool_layout_shared() const {
    return kpool_lay && !kpool_lay->cache_safe;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit at p can regroup the pools from p on, and mem_idx_stale tells us where.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;
    lay.cache_safe  = true;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        size_t n_kept = 0;
        bool   kept   = false;
        if (mem_idx_stale[s] == POS_CLEAN && !sq.cells.empty() && !sp.empty() &&
                sq.pos_min == sp.begin()->first) {
            n_kept = sq.cells.size();
            for (auto it = sp.upper_bound(sq.cells.back()); it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            kept = true;
        } else if (mem_idx_stale[s] != POS_CLEAN && mem_idx_stale[s] > 0 && !sq.shared && !sq.cells.empty() &&
                !sp.empty() && sq.pos_min == sp.begin()->first) {
            // an edit at p leaves the cells before p alone (see mem_idx_stale_set), and so the pools made of them:
            // the scan decides a pool from its own cells only. Keep them and redo the rest, as a rebuild would
            // (a speculative step removes its rejected drafts every token: a rebuild walks the whole sequence)
            const llama_pos p = mem_idx_stale[s];
            n_kept = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(p, 0u)) - sq.cells.begin();
            sq.cells.resize(n_kept);
            while (!sq.pools.empty() && sq.pools.back() + kpool > n_kept) {
                sq.pools.pop_back();
            }
            sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            for (auto it = sp.lower_bound(std::make_pair(p, 0u)); it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            kept = true;
        }

        // the appended tail accounts for every cell only if nothing before it was dropped
        if (!kept || sq.cells.size() != sp.size()) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next     = 0;
            sq.n_identity = 0;
            sq.shared     = false;
            sq.pos_min    = sp.empty() ? 0 : sp.begin()->first;
            n_kept        = 0;
        } else {
            sq.n_identity = std::min(sq.n_identity, n_kept);
        }
        while (sq.n_identity < sq.cells.size() && sq.cells[sq.n_identity].second == sq.n_identity) {
            ++sq.n_identity;
        }

        // sharing starts with a seq_cp; it ends with an edit, or a seq_rm/state_drop/state_read that frees the
        // shared cells - each stales every sequence so the rebuild above re-derives it, so once set it holds
        // until then and the rescan can be skipped
        if (unified && !sq.shared) {
            for (size_t j = n_kept; j < sq.cells.size(); ++j) {
                if (cells.seq_count(sq.cells[j].second) > 1) {
                    sq.shared = true;
                    break;
                }
            }
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
        lay.cache_safe   = lay.cache_safe && !sq.shared;
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

void llama_memory_hybrid_idx::get_lendable_kv(std::vector<std::pair<const ggml_tensor *, size_t>> & out) const {
    llama_memory_hybrid::get_lendable_kv(out);
    if (mem_idx) {
        mem_idx->get_lendable_kv(out);
    }
}

void llama_memory_hybrid_idx::set_kv_lent_from(uint32_t rows) {
    llama_memory_hybrid::set_kv_lent_from(rows);
    if (mem_idx) {
        mem_idx->set_kv_lent_from(rows);
    }
}

void llama_memory_hybrid_idx::write_taken_kv_rows() {
    llama_memory_hybrid::write_taken_kv_rows();
    if (mem_idx) {
        mem_idx->write_taken_kv_rows();
    }
}

uint32_t llama_memory_hybrid_idx_context::get_kv_rows() const {
    return std::max(llama_memory_hybrid_context::get_kv_rows(), ctx_idx ? ctx_idx->get_kv_rows() : 0u);
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

ggml_tensor * llama_memory_hybrid_idx_context::gather_mla_rows(
        ggml_context * ctx, ggml_tensor * idxs, int64_t n_rows, int64_t n_embd, int32_t il) const {
    GGML_ASSERT(mem != nullptr);
    ggml_tensor * k = mem->get_mem_attn()->get_k_storage(il);
    GGML_ASSERT(k->ne[0] == n_embd);

    ggml_tensor * rows = ggml_view_2d(ctx, k, k->ne[0], k->ne[1]*k->ne[2], k->nb[1], 0);
    return ggml_get_rows(ctx, rows, ggml_reshape_1d(ctx, idxs, n_rows));
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;
    st.cache_safe  = lay.cache_safe;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    st.n_pool_real = lay.n_pool_real;
    st.cache_safe  = lay.cache_safe;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(), st.is_new.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);

    auto mark = [&](uint32_t ip) {
        if (st.is_new[ip] != st.generation) {
            st.is_new[ip] = st.generation;
            ++st.n_new;
        }
    };

    const uint32_t kpool = mem->get_kpool();
    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;
    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        if (!st.cache_safe) {
            continue;
        }

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(pool_start[s] + (uint32_t) (it - sq.pools.begin()));
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    if (!st.cache_safe) {
        std::fill(st.is_new.begin(), st.is_new.end(), st.generation);
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        return;
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(pool_start[s] + (uint32_t) (r / kpool));
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(pool_start[s] + (uint32_t) (it - sq.pools.begin()));
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const auto *   idx        = mem->get_mem_idx();
    const uint32_t n_pool_max = idx->get_size() / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_real);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

bool llama_memory_hybrid_idx_context::get_kpool_cache_safe() const {
    return kpool_cur().cache_safe;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * gather_mask, bool gather, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos,
        ggml_tensor * pool_end_t, ggml_tensor * cell_pos_t, ggml_tensor * tok_pos_t, ggml_tensor * tok_rank_t,
        ggml_tensor * layout_meta, bool store_only, ggml_tensor * tok_pos_rank_t) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    // the pool tables built on the device (kpool_layout_on_device): only their metadata is filled here
    const bool on_device = layout_meta != nullptr;
    // store_only: a graph that only writes the keys (pooled ones included) has no selection, hence no tables, masks or
    // tail; only the blocks to re-pool are filled
    const bool no_tables = on_device || store_only;
    GGML_ASSERT(no_tables || ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(no_tables || ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(pool_mask == nullptr || ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(store_only || ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = store_only ? 0 : (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    // a fixed graph (kpool_fixed) has the tables of every pool the cache can hold, built on the device
    GGML_ASSERT(store_only || n_pool == kpool_pad(st.n_pool_real) || (layout_meta != nullptr && n_pool > st.n_pool_real));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask == nullptr || (pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens));
    // the tail may be wider than kpool - 1: the extra slots pad the selection and stay empty (sentinel)
    GGML_ASSERT(store_only || (tail_idxs->ne[0] >= (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens));
    const uint32_t n_tail_slots = store_only ? 0 : (uint32_t) tail_idxs->ne[0];
    GGML_ASSERT(store_only || (pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool));
    GGML_ASSERT(st.cache_safe == (new_pool_rep != nullptr));
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(new_pool_idxs->ne[0] == (int64_t) kpool && new_pool_idxs->ne[1] == (int64_t) n_new_g);
    if (new_pool_rep != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_rep->buffer));
        GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    }
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, pools of absent sequences must fall on the scatter sentinel row.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // Use the first ubatch cell for padded gathers.
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // Gather maps padding to a real cell and masks it separately.
    // a missing cell: past the cells the graph's cell_pos covers (every cell in a fixed graph, kpool_fixed)
    const int32_t sentinel = gather ? (int32_t) dummy_cell : (int32_t) (cell_pos_t ? cell_pos_t->ne[0] : n_kv);

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (gather_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(gather_mask->buffer));
        GGML_ASSERT(gather_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(gather_mask->ne[3] == (int64_t) n_tokens && gather_mask->ne[1] == 1 && gather_mask->ne[2] == 1);
        n_sel = (uint32_t) gather_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) gather_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = no_tables ? nullptr : (int32_t *) pool_cells->data;
    int32_t * pidx  = no_tables ? nullptr : (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = new_pool_rep != nullptr ? (int64_t *) new_pool_rep->data : nullptr;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    uint32_t i_new = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        const bool inert = !gather && n_stream_kv > 1 && !seq_in_ub[s];

        // on the device the tables need only the new pools, the last ones there (kpool_layout_on_device)
        size_t pi0 = 0;
        if (no_tables) {
            pi0 = sq.pools.size();
            while (pi0 > 0 && st.is_new[seq_pool_start[s] + pi0 - 1] == st.generation) {
                --pi0;
            }
            pool_end.resize(pool_end.size() + pi0);   // not read on the device path, counted only
        }
        for (size_t pi = pi0; pi < sq.pools.size(); ++pi) {
            const uint32_t j  = sq.pools[pi];
            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(store_only || ip + 1 < n_pool);

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!no_tables) {
                pcell[ip] = (int32_t) gcell(sq, rep);

                for (uint32_t k = 0; k < kpool; ++k) {
                    pidx[(size_t) ip*kpool + k] = inert ? sentinel :
                        (int32_t) (gather ? gcell(sq, sq.cells[j + k].second) : (int64_t) sq.cells[j + k].second);
                }
            }

            if (st.is_new[ip] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                if (nrep != nullptr) {
                    nrep[i_new] = gcell(sq, rep);
                }
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    // The first members of complete pools are never a rep (the last member) and are distinct: they serve when there
    // are enough of them, without sorting every rep (O(n_pool log n_pool) per graph).
    uint32_t n_pad_first = 0;
    if (n_new_g > n_new && kpool > 1) {
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ && n_new + n_pad_first < n_new_g; ++s) {
            const auto & sq = lay.seqs[s];
            for (size_t pi = 0; pi < sq.pools.size() && n_new + n_pad_first < n_new_g; ++pi) {
                const int64_t c = gcell(sq, sq.cells[sq.pools[pi]].second);
                const uint32_t i = n_new + n_pad_first++;
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i*kpool + k] = (int32_t) c;
                }
                if (nrep != nullptr) {
                    nrep[i] = c;
                }
            }
        }
        if (n_new + n_pad_first < n_new_g) {
            n_pad_first = 0;   // too few pools yet: as below
        }
    }
    if (n_new_g > n_new && n_pad_first == 0) {
        std::vector<int64_t> reps;
        if (no_tables) {
            for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                const auto & sq = lay.seqs[s];
                for (const uint32_t j : sq.pools) {
                    reps.push_back(gcell(sq, sq.cells[j + kpool - 1].second));
                }
            }
        } else {
            reps.assign(pcell, pcell + pool_end.size());
        }
        std::sort(reps.begin(), reps.end());

        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (std::binary_search(reps.begin(), reps.end(), pad_cell)) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < (int64_t) kv_size*n_stream_kv);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            if (nrep != nullptr) {
                nrep[i] = pad_cell;
            }
        }
    }

    if (store_only) {
        return;
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    if (on_device) {
        GGML_ASSERT(ggml_backend_buffer_is_host(layout_meta->buffer) && ggml_nelements(layout_meta) == 4);
        const llama_seq_id s0 = ubatch->seq_id[0][0];
        int32_t * meta = (int32_t *) layout_meta->data;
        meta[0] = by_order ? -1 : (int32_t) lay.seqs[s0].pos_min;
        meta[1] = (int32_t) n_pool_real;
        meta[2] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        meta[3] = sentinel;
    } else {
        for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
            pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = sentinel;
            }
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask == nullptr) {
        // the graph tests pool_end <= tok_rank for a pool (as fill_mask does: the pool's last member against
        // the token, by rank in order mode, by position otherwise) and cell_pos <= tok_pos for a cell
        GGML_ASSERT(pool_end_t && cell_pos_t && tok_pos_t && tok_rank_t);
        GGML_ASSERT(pool_end_t->ne[0] == (int64_t) n_pool && tok_pos_t->ne[0] == (int64_t) n_tokens &&
                    tok_rank_t->ne[0] == (int64_t) n_tokens && cell_pos_t->ne[0] >= (int64_t) n_kv);
        const llama_seq_id s0 = ubatch->seq_id[0][0];
        int32_t * pe = on_device ? nullptr : (int32_t *) pool_end_t->data;
        for (uint32_t ip = 0; ip < n_pool && !on_device; ++ip) {
            if (ip >= pool_end.size()) {
                pe[ip] = -1;
            } else if (by_order) {
                // fill_mask counts the first (rank + 1)/kpool pools of the sequence as visible
                pe[ip] = (int32_t) ((ip - seq_pool_start[s0] + 1)*kpool - 1);
            } else {
                pe[ip] = (int32_t) pool_end[ip];
            }
        }
        int32_t * tp = (int32_t *) tok_pos_t->data;
        int32_t * tr = (int32_t *) tok_rank_t->data;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            tp[i] = (int32_t) ubatch->pos[i];
            tr[i] = by_order ? (int32_t) rank[i] : (int32_t) ubatch->pos[i];
        }
        if (tok_pos_rank_t != nullptr) {
            GGML_ASSERT(ggml_backend_buffer_is_host(tok_pos_rank_t->buffer));
            GGML_ASSERT(tok_pos_rank_t->ne[0] == (int64_t) n_tokens && tok_pos_rank_t->ne[1] == 2 && ggml_is_contiguous(tok_pos_rank_t));
            int32_t * tpr_pos  = (int32_t *) tok_pos_rank_t->data;
            int32_t * tpr_rank = (int32_t *) ((char *) tok_pos_rank_t->data + tok_pos_rank_t->nb[1]);
            memcpy(tpr_pos,  tp, (size_t) n_tokens * sizeof(int32_t));
            memcpy(tpr_rank, tr, (size_t) n_tokens * sizeof(int32_t));
        }
        const auto & cells = mem->get_mem_idx()->get_cells(s0);
        int32_t * cp = (int32_t *) cell_pos_t->data;
        if (cell_pos_t->view_src != nullptr && cell_pos_t->view_src == mem->get_cell_pos_dev()) {
            // read from the copy on the device, see sync_device
        } else if (cells.get_used() == cells.seq_pos_get(s0).size()) {
            // every used cell carries s0: the positions as they are (-1 for an empty cell)
            static_assert(sizeof(llama_pos) == sizeof(int32_t), "llama_pos is 32 bits");
            memcpy(cp, cells.pos_data(), (size_t) n_kv * sizeof(int32_t));
        } else {
            for (uint32_t j = 0; j < n_kv; ++j) {
                cp[j] = !cells.is_empty(j) && cells.seq_has(j, s0) ? (int32_t) cells.pos_get(j) : -1;
            }
        }
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < n_tail_slots; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) (gather ? gcell(sq, c) : (int64_t) c);
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) (gather ? gcell(sq, it->second) : (int64_t) it->second);
                    real = true;
                }
            }
            tidx[(size_t) i*n_tail_slots + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0 && k < kpool - 1) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}

ggml_tensor * llama_memory_hybrid_idx_context::get_cell_pos_dev() const {
    return mem ? mem->get_cell_pos_dev() : nullptr;
}

bool llama_memory_hybrid_idx_context::kpool_fixed(const llama_ubatch & ubatch) const {
    static const bool enabled = !getenv("LLAMA_QSA_FIXED") || atoi(getenv("LLAMA_QSA_FIXED")) != 0;
    // past the context where the indexer selects (more complete pools than its top-k): below, every cell is attended,
    // which the plain causal attention does for a few cells (the graph changes shape once, at that point)
    // and below it (LLAMA_QSA_FIXED_SHORT=0 restores the plain causal path there, whose graph changes shape every 64 pools,
    // 256 cells: every shape in use rebuilt and recaptured); the fixed graph selects every live pool there (the top-k
    // reads max(live, k) columns, the dead ones score -inf and are masked), which is the same attention
    static const bool fixed_short = !getenv("LLAMA_QSA_FIXED_SHORT") || atoi(getenv("LLAMA_QSA_FIXED_SHORT")) != 0;
    const uint32_t kpool = mem->get_kpool();
    static const uint32_t fixed_max = getenv("LLAMA_QSA_FIXED_MAX") ? atoi(getenv("LLAMA_QSA_FIXED_MAX")) : LLAMA_QSA_FIXED_MAX_TOKENS;   // TEST
    if (!enabled || ubatch.n_tokens > fixed_max || get_cell_pos_dev() == nullptr ||
        kpool == 0 || !kpool_layout_on_device(ubatch)) {
        return false;
    }
    if (kpool_cur().n_pool_real > mem->get_indexer_top_k() / kpool) {
        return true;
    }
    if (!fixed_short) {
        return false;
    }
    // under the top-k threshold the non-fixed graph uses plain causal attention (cell_pos <= tok_pos):
    // when several cells of this ubatch share a position (M-RoPE images), a query must also see the later
    // cells at that position, which pool_end <= tok_rank + backward tail would exclude
    if (mem->get_kpool_by_order() && ubatch.n_tokens > 1) {
        const auto & sq = mem->kpool_layout_get().seqs[ubatch.seq_id[0][0]];
        const size_t tail_start = sq.cells.size() - ubatch.n_tokens;
        for (size_t r = tail_start; r + 1 < sq.cells.size(); ++r) {
            if (sq.cells[r].first >= sq.cells[r + 1].first) {
                return false;
            }
        }
    }
    return true;
}

bool llama_memory_hybrid_idx_context::kpool_all_selected() const {
    static const bool enabled = !getenv("LLAMA_QSA_ALL") || atoi(getenv("LLAMA_QSA_ALL")) != 0;
    return enabled && mem->get_kpool() > 0 && kpool_cur().n_pool_real <= mem->get_indexer_top_k() / mem->get_kpool();
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_fixed() const {
    return kpool_pad(mem->get_mem_idx()->get_size() / mem->get_kpool());
}

bool llama_memory_hybrid_idx_context::kpool_layout_on_device(const llama_ubatch & ubatch) const {
    static const bool enabled = !getenv("LLAMA_QSA_DEVICE_LAYOUT") || atoi(getenv("LLAMA_QSA_DEVICE_LAYOUT")) != 0;
    if (!enabled || !kpool_pos_mode(ubatch) || ubatch.n_tokens == 0) {
        return false;
    }
    const uint32_t     kpool = mem->get_kpool();
    const llama_seq_id s0    = ubatch.seq_id[0][0];
    const auto &       cells = mem->get_mem_idx()->get_cells(s0);
    const auto &       sp    = cells.seq_pos_get(s0);
    if (sp.empty() || cells.get_used() != sp.size()) {
        return false;   // another sequence holds cells
    }
    const auto & lay = mem->kpool_layout_get();
    const auto & sq  = lay.seqs[s0];
    const uint32_t n = (uint32_t) sq.pools.size();
    if (sq.shared || sq.pos_min != sp.begin()->first || lay.n_pool_real != n) {
        return false;
    }
    // in order mode (qwen4exp target and MTP draft) a pool is kpool consecutive cells in sequence order and
    // pool_end a rank: the device builds the identity layout whenever cells[r].second == r for every cell of the
    // sequence (covers M-RoPE repeated positions and draft position gaps without filling them, and falls back to
    // the host on fragmentation), provided the ubatch occupies the trailing cells so its new pools form a suffix
    if (mem->get_kpool_by_order()) {
        if (sq.cells.size() != sp.size() || sq.n_identity != sq.cells.size()) {
            return false;
        }
        if (n != sq.cells.size() / kpool || (n > 0 && sq.pools.back() != (n - 1)*kpool)) {
            return false;
        }
        if (ubatch.n_tokens > sq.cells.size() || i_cur >= sinfos_kpool.size()) {
            return false;
        }
        const auto & sinfo = sinfos_kpool[i_cur];
        const size_t n_tps = sinfo.size();
        if (n_tps == 0 || sinfo.idxs.size()*n_tps != ubatch.n_tokens) {
            return false;
        }
        const size_t tail_start = sq.cells.size() - ubatch.n_tokens;
        for (const auto & row : sinfo.idxs) {
            if (row.size() != n_tps) {
                return false;
            }
            for (const uint32_t c : row) {
                if (c < tail_start || c >= sq.cells.size()) {
                    return false;
                }
            }
        }
        return true;
    }
    // aligned blocks one after the other from the first cell (each pool's members consecutive positions): then
    // positions [pos_min, pos_min + n*kpool) have one cell each, and every one of them is in a pool
    if (n > 0 && (sq.pools.back() != (n - 1)*kpool || sq.cells[sq.pools.back() + kpool - 1].first != sq.pos_min + (llama_pos) (n*kpool) - 1)) {
        return false;
    }
    if (sp.size() >= (size_t) (n + 1)*kpool) {
        return false;   // a complete block past the last pool: not the aligned layout
    }
    llama_pos p_max = ubatch.pos[0];
    for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
        p_max = std::max(p_max, ubatch.pos[i]);
    }
    return p_max == sp.rbegin()->first;
}

bool llama_memory_hybrid_idx_context::kpool_pos_mode(const llama_ubatch & ubatch) const {
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_mem_idx()->get_n_stream() == 1 && ubatch.n_seqs_unq == 1;
}
