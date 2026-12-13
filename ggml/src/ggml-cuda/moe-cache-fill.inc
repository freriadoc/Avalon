// The expert cache's fill worker and the bookkeeping that races with it: the cancellation of queued jobs, a device's
// retirement (moe_cache_trim_session) and the quiescing of a host range going away (moe_cache_invalidate_session).
//
// Included by moe-cache.cu, where its types and helpers are defined (moe_cache_session, moe_cache_device, moe_cache_pool,
// moe_cache_job, moe_cache_slot_reset, moe_cache_split_done_locked, ...). tests/filltest.cpp includes the same file
// against host-only stand-ins of those (a fake stream that copies late, injected errors) and drives the worker with
// concurrent trims, invalidations and moved-expert jobs, under TSan. Not a header: it has no include guard and no
// includes of its own.

// The fill worker's pipeline (GGML_CUDA_MOE_FILL_PIPELINE=0: off). A source not registered in place (GGML_CUDA_MOE_PIN=0,
// which this host needs: no page of the mmap'd model may be GPU-mapped) is copied by this thread into a pinned staging
// buffer, then to the device: one after the other, ~65 us of memcpy then ~82 us of copy and wait per 2 MiB expert
// (RX 7900 XTX, PCIe 4.0, GGML_CUDA_MOE_FILL_STATS). Pipelined, the next queued job is staged into the second buffer while
// the copy of the current one runs: an expert every ~85 us, the rate the split dispatcher's copy model assumes
// (moe_split_copy_tensor_us + bytes / the link's rate). The staging goes in pieces (moe_cache_fill_piece_bytes), the
// copy polled between two: the job copying is closed (its entry valid, a moved expert's flag raised, waiters woken) as
// soon as its copy ends, not after the staging of the next one. Only a job with a source to stage (not registered in
// place) whose pages are in memory is staged ahead; a cold one is read ahead (MADV_WILLNEED) and staged in its turn.
static bool moe_cache_fill_pipeline() {
    static const bool on = !getenv("GGML_CUDA_MOE_FILL_PIPELINE") || atoi(getenv("GGML_CUDA_MOE_FILL_PIPELINE")) != 0;
    return on;
}

// the piece the pipeline stages at a time (GGML_CUDA_MOE_FILL_PIECE_KB, default 256): a bound on how late the copy before
// it is closed, ~8 us of memcpy from memory, more under the CPU rows' memory traffic
static size_t moe_cache_fill_piece_bytes() {
    static const size_t bytes = (size_t) std::max(4, getenv("GGML_CUDA_MOE_FILL_PIECE_KB") ?
                                                     atoi(getenv("GGML_CUDA_MOE_FILL_PIECE_KB")) : 256) * 1024;
    return bytes;
}

// whether every page of [p, p + n) is in memory (mincore): the 95 GB model does not stay in a 64 GB page cache, and a
// page fault in the staging would hold the worker for a read of the drive. Anything mincore cannot tell is taken as
// resident (staged as before)
static bool moe_cache_source_resident(const void * p, size_t n) {
#if defined(__linux__)
    static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    uintptr_t b = (uintptr_t) p & ~(page - 1);
    const uintptr_t e = (uintptr_t) p + n;
    unsigned char v[256];
    while (b < e) {
        const size_t pages = std::min<size_t>(sizeof(v), (e - b + page - 1) / page);
        if (mincore((void *) b, pages * page, v) != 0) {
            return true;
        }
        for (size_t i = 0; i < pages; i++) {
            if (!(v[i] & 1)) {
                return false;
            }
        }
        b += pages * page;
    }
#else
    GGML_UNUSED(p);
    GGML_UNUSED(n);
#endif
    return true;
}

static void moe_cache_source_read_ahead(const void * p, size_t n) {
#if defined(__linux__)
    static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t b = (uintptr_t) p & ~(page - 1);
    (void) madvise((void *) b, (uintptr_t) p + n - b, MADV_WILLNEED);
#else
    GGML_UNUSED(p);
    GGML_UNUSED(n);
#endif
}

// whether a fill reads from [base, base + size)
static bool moe_cache_job_overlaps(const moe_cache_job & job, const void * base, size_t size) {
    for (int r = 0; r < MOE_ROLES; r++) {
        if (moe_cache_ranges_overlap(job.source[r], job.role_bytes[r], base, size)) {
            return true;
        }
    }
    return false;
}

// a job that will not be copied (session lock held): its entry released, a GPU waiting for it as a moved expert let go,
// its arena slot and its queued bytes given back
static void moe_cache_drop_job_locked(moe_cache_device & device, const moe_cache_job & job) {
    moe_cache_split_done_locked(job);   // a GPU waiting for it must not wait forever
    if (job.arena) {
        job.arena->release(job.arena_hold);
    }
    device.queued_bytes = job.bytes <= device.queued_bytes ? device.queued_bytes - job.bytes : 0;
    if (job.pool >= 0 && job.pool < (int) device.pools.size()) {
        moe_cache_pool & pool = *device.pools[job.pool];
        if (job.slot >= 0 && job.slot < pool.n_slots) {
            moe_cache_slot & slot = pool.slots[job.slot];
            if (slot.state == moe_cache_slot_state::copying && slot.generation == job.generation && slot.key == job.key) {
                moe_cache_slot_reset(pool, job.slot, true);
            }
        }
    }
    device.fill_cancels++;
}

static void moe_cache_cancel_queue_locked(
        moe_cache_device & device, const void * base, size_t size, bool all) {
    for (std::deque<moe_cache_job> * q : {&device.queue, &device.pregate_queue})
    for (auto it = q->begin(); it != q->end();) {
        if (all || moe_cache_job_overlaps(*it, base, size)) {
            moe_cache_drop_job_locked(device, *it);
            it = q->erase(it);
        } else {
            ++it;
        }
    }
}

// a job back into the queue (session lock held): a moved expert's at the head, any other behind the moved experts' jobs
// at the head (the dispatcher's push_front: the layer being computed waits for those)
static void moe_cache_requeue_locked(moe_cache_device & device, const moe_cache_job & job) {
    auto it = device.queue.begin();
    if (!job.split_flag) {
        while (it != device.queue.end() && it->split_flag) {
            ++it;
        }
    }
    device.queue.insert(it, job);
}

// a device given up (session lock held): dead, its queue cancelled, the worker's jobs waited for (the one copying and the
// one staged: the worker cancels the latter, it sees the device dead). False when it was retired already: a second trim
// (the worker's after a failure, racing an outside one) frees nothing and logs nothing.
static bool moe_cache_retire_locked(moe_cache_session & session, moe_cache_device & device, std::unique_lock<std::mutex> & lock) {
    if (device.retired.load()) {
        return false;
    }
    device.dead.store(true);
    device.retired.store(true);
    moe_cache_cancel_queue_locked(device, nullptr, 0, true);
    session.cv.notify_all();
    session.idle_cv.wait(lock, [&] {
        return !device.inflight;
    });
    return true;
}

// host memory [base, base + size) going away (session lock held): when this returns, no fill reads it, nor will. The queued
// jobs reading it are cancelled; the reads under way (the job copying, the one being staged) are waited for
static void moe_cache_quiesce_range_locked(moe_cache_session & session, const void * base, size_t size,
                                           std::unique_lock<std::mutex> & lock) {
    for (auto & device_ptr : session.devices) {
        // host weights are going away: a restoration must not queue a read of them again
        moe_cache_rewarm_stop_locked(*device_ptr);
        moe_cache_cancel_queue_locked(*device_ptr, base, size, false);
    }
    session.idle_cv.wait(lock, [&] {
        for (const auto & active : session.active_sources) {
            if (active.second.references > 0 &&
                moe_cache_ranges_overlap(active.first, active.second.bytes, base, size)) {
                return false;
            }
        }
        for (const auto & device_ptr : session.devices) {
            for (int r = 0; r < 2 * MOE_ROLES && device_ptr->inflight; r++) {
                if (moe_cache_ranges_overlap(device_ptr->inflight_source[r], device_ptr->inflight_bytes[r], base, size)) {
                    return false;
                }
            }
        }
        return true;
    });
    // a job of the range the worker handed back meanwhile (moe_cache_requeue_locked)
    for (auto & device_ptr : session.devices) {
        moe_cache_cancel_queue_locked(*device_ptr, base, size, false);
    }
}

static void moe_cache_worker(moe_cache_session * session, moe_cache_device * device) {
    char * stage = nullptr;
    size_t stage_capacity = 0;
    cudaStream_t stream = nullptr;
    char * stage2 = nullptr;          // the second buffer: the next job staged meanwhile (FILL_PIPELINE), PREGATE's prefetches
    size_t stage2_capacity = 0;

    const auto grow = [](char *& buf, size_t & cap, size_t bytes) {
        if (cap >= bytes) {
            return true;
        }
        char * fresh = nullptr;
        if (cudaMallocHost((void **) &fresh, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (buf) {
            cudaFreeHost(buf);
        }
        buf = fresh;
        cap = bytes;
        return true;
    };
    // whether a source lies in a registered expert tensor (copied straight from it)
    const auto pinned = [&](const void * source, size_t bytes) {
        const uintptr_t src = (uintptr_t) source;
        auto range = std::upper_bound(device->pinned.begin(), device->pinned.end(), std::make_pair(src, UINTPTR_MAX));
        return range != device->pinned.begin() && src + bytes <= (--range)->second;
    };
    // the bytes of a job's tensor r copied with it (its pad when the next expert's blocks follow); a packed job: one
    const auto role_span = [](const moe_cache_job & j, const moe_cache_pool * p, int r) {
        return j.whole ? (r == 0 ? j.bytes : 0) : j.role_bytes[r] + (j.pad_follows[r] ? p->role_pad[r] : 0);
    };
    // the tensors of a job not registered in place, to the staging buffer at their offsets in the entry, in pieces with
    // between() called before each piece but the first; false when between() stopped it
    const auto stage_job = [&](const moe_cache_job & j, const moe_cache_pool * p, char * buf, auto && between) {
        const size_t piece = moe_cache_fill_piece_bytes();
        bool first = true;
        for (int r = 0; r < (j.whole ? 1 : MOE_ROLES); r++) {
            const size_t bytes = role_span(j, p, r);
            if (pinned(j.source[r], bytes)) {
                continue;
            }
            char * dst = buf + (j.whole ? 0 : p->role_offset[r]);
            for (size_t off = 0; off < bytes; off += piece, first = false) {
                if (!first && !between()) {
                    return false;
                }
                memcpy(dst + off, (const char *) j.source[r] + off, std::min(piece, bytes - off));
            }
        }
        return true;
    };
    const auto no_pause = [] { return true; };
    // whether a job has a source to stage (registered in place, GGML_CUDA_MOE_PIN=1, it has nothing to stage ahead)
    const auto to_stage = [&](const moe_cache_job & j, const moe_cache_pool * p) {
        for (int r = 0; r < (j.whole ? 1 : MOE_ROLES); r++) {
            const size_t bytes = role_span(j, p, r);
            if (bytes && !pinned(j.source[r], bytes)) {
                return true;
            }
        }
        return false;
    };
    // whether the sources it stages are in memory (mincore: not under the session lock)
    const auto stage_resident = [&](const moe_cache_job & j, const moe_cache_pool * p) {
        for (int r = 0; r < (j.whole ? 1 : MOE_ROLES); r++) {
            const size_t bytes = role_span(j, p, r);
            if (bytes && !pinned(j.source[r], bytes) && !moe_cache_source_resident(j.source[r], bytes)) {
                return false;
            }
        }
        return true;
    };
    // the job's three copies, each from the weights, from the staging buffer or from the expert's arena slot (parts)
    const auto copy_job = [&](const moe_cache_job & j, const moe_cache_pool * p, char * dst, const char * buf,
                              const char * const * parts) {
        cudaError_t err = cudaSuccess;
        if (j.whole) {   // a packed layer: the expert's up, gate, down and pads in one copy
            const void * src = parts ? (const void *) parts[0] : pinned(j.source[0], j.bytes) ? j.source[0] : (const void *) buf;
            err = cudaMemcpyAsync(dst, src, j.bytes, cudaMemcpyHostToDevice, stream);
        }
        for (int r = 0; r < MOE_ROLES && err == cudaSuccess && !j.whole; r++) {
            const size_t bytes = j.role_bytes[r] + (j.pad_follows[r] ? p->role_pad[r] : 0);
            const void * src = parts ? (const void *) parts[r] :
                pinned(j.source[r], bytes) ? j.source[r] : (const void *) (buf + p->role_offset[r]);
            err = cudaMemcpyAsync(dst + p->role_offset[r], src, bytes, cudaMemcpyHostToDevice, stream);
            if (err == cudaSuccess && p->role_pad[r] && !j.pad_follows[r]) {   // the last expert: its own first bytes
                err = cudaMemcpyAsync(dst + p->role_offset[r] + p->role_bytes[r], src, p->role_pad[r], cudaMemcpyHostToDevice, stream);
            }
        }
        return err;
    };
    // Both staging buffers sized once to the largest expert of the pools: freeing pinned memory
    // synchronizes every stream (each gives its SDMA engine back) and, once generation runs, the fill
    // stream could lose its engine to the hosted MoE or draft streams for good.
    const auto ensure_stages = [&](size_t bytes) {
        size_t need = bytes;
        {
            std::lock_guard<std::mutex> lock(session->mu);
            for (auto & p : device->pools) {
                need = std::max(need, p->expert_size);
            }
        }
        if (!grow(stage, stage_capacity, need) ||
                ((moe_pregate_k() > 0 || moe_cache_fill_pipeline()) && !grow(stage2, stage2_capacity, need))) {
            (void)cudaGetLastError();
        }
    };
    // the entry a job fills (session lock taken)
    const auto destination_of = [&](const moe_cache_job & j, moe_cache_pool *& pool) -> char * {
        std::lock_guard<std::mutex> lock(session->mu);
        pool = nullptr;
        if (j.pool >= 0 && j.pool < (int) device->pools.size()) {
            pool = device->pools[j.pool].get();
            if (pool->slab && j.slot >= 0 && j.slot < pool->n_slots) {
                return moe_cache_slot_ptr(*pool, j.slot);
            }
        }
        return nullptr;
    };
    // a copy done: the entry becomes valid (or is released), as for an ordinary fill
    const auto complete = [&](const moe_cache_job & j, moe_cache_pool * pool, cudaError_t error) {
        std::lock_guard<std::mutex> lock(session->mu);
        if (pool && j.slot >= 0 && j.slot < pool->n_slots) {
            moe_cache_slot & slot = pool->slots[j.slot];
            if (slot.state == moe_cache_slot_state::copying && slot.generation == j.generation && slot.key == j.key) {
                if (error == cudaSuccess) {
                    slot.state = moe_cache_slot_state::valid;
                    moe_cache_lru_push_back(*pool, j.slot);
                    device->fills++;
                } else {
                    moe_cache_slot_reset(*pool, j.slot, true);
                    device->fill_failures++;
                }
            }
        }
        session->idle_cv.notify_all();
    };
    // the best remaining candidate still absent, its entry reserved now (session lock held)
    const auto take_candidate = [&](moe_cache_job & out) -> bool {
        while (device->pg_next < device->pg_cands.size()) {
            const auto c = device->pg_cands[device->pg_next++];
            if (c.pool < 0 || c.pool >= (int) device->pools.size()) {
                continue;
            }
            moe_cache_pool & pool = *device->pools[c.pool];
            if (pool.map.count(moe_cache_key{c.tensor, c.expert})) {
                continue;
            }
            int inserts_left = 1;
            bool wake = false;
            if (moe_cache_enqueue_locked(*session, *device, pool, c.pool, c.tensor, c.expert, c.size, inserts_left, wake,
                                         true, false, true)) {
                out = device->pregate_queue.back();
                device->pregate_queue.pop_back();
                device->queued_bytes = out.bytes <= device->queued_bytes ? device->queued_bytes - out.bytes : 0;
                device->pregate_served++;
                return true;
            }
        }
        return false;
    };
    // PREGATE: while the window is open and no ordinary fill waits, the candidates in rank order; the
    // memcpy of the next one into the other buffer overlaps the copy of the current one
    const auto pregate_burst = [&]() {
        moe_cache_job cur;
        {
            std::lock_guard<std::mutex> lock(session->mu);
            if (!device->pregate_window || !device->queue.empty() || session->stopping || !take_candidate(cur)) {
                return;
            }
            device->pg_busy = true;
        }
        ggml_cuda_set_device(device->logical);
        cudaError_t error = cudaSuccess;
        if (!stream) {
            error = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        }
        char * bufs[2];
        size_t * caps[2] = {&stage_capacity, &stage2_capacity};
        int b = 0;
        moe_cache_pool * cur_pool = nullptr;
        char * cur_dst = destination_of(cur, cur_pool);
        if (stage_capacity < cur.bytes || stage2_capacity < cur.bytes) {
            ensure_stages(cur.bytes);
        }
        if (error != cudaSuccess || !cur_dst || stage_capacity < cur.bytes) {
            error = error != cudaSuccess ? error : cudaErrorInvalidValue;
        } else {
            bufs[0] = stage;
            stage_job(cur, cur_pool, bufs[b], no_pause);
            error = copy_job(cur, cur_pool, cur_dst, bufs[b], nullptr);
        }
        for (;;) {
            moe_cache_job next;
            bool have = false;
            if (error == cudaSuccess) {
                std::lock_guard<std::mutex> lock(session->mu);
                have = device->pregate_window && device->queue.empty() && !session->stopping && take_candidate(next);
            }
            moe_cache_pool * next_pool = nullptr;
            char * next_dst = nullptr;
            if (have) {
                next_dst = destination_of(next, next_pool);
                char *& nb = b == 0 ? stage2 : stage;
                if (!next_dst || *caps[b ^ 1] < next.bytes) {
                    complete(next, next_pool, cudaErrorInvalidValue);
                    have = false;
                } else {
                    bufs[b ^ 1] = nb;
                    stage_job(next, next_pool, bufs[b ^ 1], no_pause);
                }
            }
            if (error == cudaSuccess) {
                while ((error = cudaStreamQuery(stream)) == cudaErrorNotReady) {
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                }
            }
            complete(cur, cur_pool, error);
            if (!have) {
                break;
            }
            if (error != cudaSuccess) {
                complete(next, next_pool, error);
                break;
            }
            b ^= 1;
            cur = next;
            cur_pool = next_pool;
            cur_dst = next_dst;
            error = copy_job(cur, cur_pool, cur_dst, bufs[b], nullptr);
        }
        {
            std::lock_guard<std::mutex> lock(session->mu);
            device->pg_busy = false;
            session->idle_cv.notify_all();
        }
        if (error != cudaSuccess) {
            moe_cache_cuda_ok(*device, error, "expert prefetch", true);
            moe_cache_trim_session(*session, device->physical);
        }
    };

    // DIAGNOSTIC (GGML_CUDA_MOE_FILL_STATS=1): per 2000 fills, a job's own times: its staging (inline, or ahead while the
    // job before it copied), its copy from the call to its close, between fills; and the pipeline's choices
    static const bool fill_stats = getenv("GGML_CUDA_MOE_FILL_STATS") != nullptr;
    int64_t fs_n = 0, fs_cpy = 0, fs_dma = 0, fs_call = 0, fs_idle = 0, fs_last = 0, fs_ahead = 0;

    // the job being copied (session lock held to take or close it); a fill's closing takes the next job under the same lock
    // when one waits (one lock per fill while the queue holds jobs, instead of three: take, the entry's address, close)
    bool have_next = false;
    bool prestaged = false;   // the job's sources are in stage already (staged ahead)
    int64_t stage_us = 0;     // how long staging it took (FILL_STATS)
    moe_cache_job job;
    moe_cache_pool * pool = nullptr;
    char * destination = nullptr;
    // the next job, taken from the queue into device->staged_job and staged into stage2 while the current one copies; the
    // split dispatcher may still make it a moved expert's (it sets the flag on device->staged_job)
    moe_cache_job next;
    moe_cache_pool * next_pool = nullptr;
    char * next_dst = nullptr;

    // the queue's head taken (session lock held): marked in flight, its entry's address found
    const auto take_locked = [&]() {
        job = device->queue.front();
        device->queue.pop_front();
        device->queued_bytes = job.bytes <= device->queued_bytes ? device->queued_bytes - job.bytes : 0;
        device->inflight = true;
        device->inflight_rewarm = job.rewarm;
        for (int r = 0; r < MOE_ROLES; r++) {
            device->inflight_source[r] = job.source[r];
            device->inflight_bytes[r] = job.role_bytes[r];
        }
        pool = nullptr;
        destination = nullptr;
        if (job.pool >= 0 && job.pool < (int) device->pools.size()) {
            pool = device->pools[job.pool].get();
            if (pool->slab && job.slot >= 0 && job.slot < pool->n_slots) {
                destination = moe_cache_slot_ptr(*pool, job.slot);
            }
        }
    };
    // the queue's head out into device->staged_job (session lock held), if it is one to stage ahead: not read from the arena,
    // a source to stage, its entry there. Its bytes stay in the queue's count until it is copying; its sources count as in
    // flight from now (a range is not released under a read)
    const auto stage_take_locked = [&]() {
        if (!moe_cache_fill_pipeline() || !stage2 || session->stopping || device->dead.load() || device->queue.empty()) {
            return false;
        }
        const moe_cache_job & f = device->queue.front();
        if (f.arena || f.bytes > stage2_capacity || f.pool < 0 || f.pool >= (int) device->pools.size()) {
            return false;
        }
        moe_cache_pool * p = device->pools[f.pool].get();
        if (!p->slab || f.slot < 0 || f.slot >= p->n_slots || p->expert_size > stage2_capacity || !to_stage(f, p)) {
            return false;
        }
        next = f;
        device->queue.pop_front();   // f is gone from here on
        device->staged_job = next;
        device->staged = true;
        device->inflight_rewarm = device->inflight_rewarm && next.rewarm;
        for (int r = 0; r < MOE_ROLES; r++) {
            device->inflight_source[MOE_ROLES + r] = next.source[r];
            device->inflight_bytes[MOE_ROLES + r] = next.role_bytes[r];
        }
        next_pool = p;
        next_dst = moe_cache_slot_ptr(*p, next.slot);
        return true;
    };
    // the staged job resolved (session lock held, its staging over): promoted to the job copying, back into the queue (its
    // sources were cold, or a moved expert's job came to the head meanwhile: that one goes first), or dropped (the copy
    // before it failed, the device was retired or the session stops: as the queue was). current_open: the job before it
    // still copies (stays in flight)
    enum class staged_fate { promote, requeue, drop };
    const auto resolve_staged_locked = [&](staged_fate fate, bool current_open) {
        const moe_cache_job s = device->staged_job;   // with the flag the dispatcher may have set
        device->staged = false;
        device->staged_job = moe_cache_job();
        for (int r = MOE_ROLES; r < 2 * MOE_ROLES; r++) {
            device->inflight_source[r] = nullptr;
            device->inflight_bytes[r] = 0;
        }
        if (session->stopping || device->dead.load()) {
            fate = staged_fate::drop;
        }
        if (fate == staged_fate::promote && !s.split_flag && !device->queue.empty() && device->queue.front().split_flag) {
            fate = staged_fate::requeue;
            device->fill_staged_yield++;
        }
        if (fate == staged_fate::drop) {
            moe_cache_drop_job_locked(*device, s);
        } else if (fate == staged_fate::requeue) {
            moe_cache_requeue_locked(*device, s);
        } else {
            job = s;
            pool = next_pool;
            destination = next_dst;
            device->queued_bytes = job.bytes <= device->queued_bytes ? device->queued_bytes - job.bytes : 0;
            device->inflight = true;
            device->inflight_rewarm = job.rewarm;
            for (int r = 0; r < MOE_ROLES; r++) {
                device->inflight_source[r] = job.source[r];
                device->inflight_bytes[r] = job.role_bytes[r];
            }
            std::swap(stage, stage2);
            std::swap(stage_capacity, stage2_capacity);
            prestaged = true;
            have_next = true;
            device->fill_staged++;
        }
        if (fate != staged_fate::promote) {
            device->inflight = current_open;
            device->inflight_rewarm = current_open && job.rewarm;
        }
    };
    // the job copying closed (session lock held): its entry valid, or released (cancelled: not counted as a failure), its
    // moved expert's flag raised, waiters woken. In flight stays raised while a staged job waits.
    const auto close_locked = [&](cudaError_t error, bool cancelled, int arena_slot, bool staged) {
        device->inflight = staged;
        device->inflight_rewarm = staged && device->staged_job.rewarm;
        for (int r = 0; r < MOE_ROLES; r++) {
            device->inflight_source[r] = nullptr;
            device->inflight_bytes[r] = 0;
        }
        if (arena_slot >= 0) {
            job.arena->release(arena_slot);
            job.arena->hits += !cancelled;
        }
        if (pool && job.slot >= 0 && job.slot < pool->n_slots) {
            moe_cache_slot & slot = pool->slots[job.slot];
            if (slot.state == moe_cache_slot_state::copying &&
                slot.generation == job.generation && slot.key == job.key) {
                if (cancelled) {
                    moe_cache_slot_reset(*pool, job.slot, true);
                } else if (error == cudaSuccess) {
                    slot.state = moe_cache_slot_state::valid;
                    if (job.rewarm) {
                        // restored hottest first, each one colder than the last: at the
                        // cold end they take back their place in the LRU
                        moe_cache_lru_push_front(*pool, job.slot);
                        device->rewarm_restored++;
                    } else {
                        moe_cache_lru_push_back(*pool, job.slot);
                    }
                    device->demand_count.erase(job.key);
                    device->fills++;
                } else {
                    moe_cache_slot_reset(*pool, job.slot, true);
                    device->fill_failures++;
                }
            }
        }
        if (cancelled) {
            device->fill_cancels++;
        }
        moe_cache_split_done_locked(job);
        moe_cache_rewarm_feed_locked(*session, *device);
        session->idle_cv.notify_all();
    };

    for (;;) {
        if (!have_next) {
            std::unique_lock<std::mutex> lock(session->mu);
            session->cv.wait(lock, [&] {
                return session->stopping || device->dead.load() || device->rewarm_bulk_pending ||
                    !device->queue.empty() || (device->pregate_window && device->pg_next < device->pg_cands.size());
            });
            if ((session->stopping || device->dead.load()) &&
                device->queue.empty()) {
                break;
            }
            if (device->rewarm_bulk_pending) {
                // the restoration at once: this thread waits for its copies, never the one serving the hosted MoE's
                // plans (the GPU spins in a kernel for its plan: a wait there for the fill stream never ended on an RTX
                // 4090 after a prompt of 131k at -ub 27648)
                device->rewarm_bulk_pending = false;
                moe_cache_rewarm_bulk_locked(*session, *device, lock);
                moe_cache_rewarm_feed_locked(*session, *device);
                continue;
            }

            if (device->queue.empty()) {
                // no ordinary fill waits: the next layer's prefetches, while the window is open
                lock.unlock();
                pregate_burst();
                continue;
            }
            take_locked();
        }
        have_next = false;
        const bool from_stage = prestaged;   // never carried past this job, whatever happens to it
        prestaged = false;

        cudaError_t error = cudaSuccess;
        bool cancelled = false;   // the device was retired after the job was taken: dropped, neither a failure nor a fill
        bool quiet = false;       // the device died elsewhere (that failure is logged there): no log of this fill
        ggml_cuda_set_device(device->logical);
        // ARENA: copied from the expert's slot, held since its admission
        const int arena_slot = job.arena ? job.arena_hold : -1;
        bool staged = false;      // the next job is in device->staged_job
        bool closed = false;      // this job closed already (its copy ended during the staging of the next one)

        if (device->retired.load()) {
            cancelled = true;
        } else if (device->dead.load()) {
            error = cudaErrorUnknown;
            quiet = true;
        } else if (moe_cache_fail(*session, "insert")) {
            error = cudaErrorUnknown;
        }
        if (error == cudaSuccess && !cancelled && !stream && device->fill_stream) {
            stream = device->fill_stream; // created by moe_cache_prepare_queues, the worker owns it from here
        }
        if (error == cudaSuccess && !cancelled && !stream) {
            int least_priority = 0;
            int greatest_priority = 0;
            error = cudaDeviceGetStreamPriorityRange(
                    &least_priority, &greatest_priority);
            if (error == cudaSuccess) {
                error = cudaStreamCreateWithPriority(
                        &stream, cudaStreamNonBlocking, least_priority);
            } else {
                (void)cudaGetLastError();
                error = cudaStreamCreateWithFlags(
                        &stream, cudaStreamNonBlocking);
            }
        }
        if (error == cudaSuccess && !cancelled && stage_capacity < job.bytes) {
            ensure_stages(job.bytes);
        }
        if (error == cudaSuccess && !cancelled && !destination) {
            error = cudaErrorInvalidValue;
        }

        const int64_t t_fill0 = ggml_time_us();
        int64_t t_done = t_fill0;
        // the copy's end (from the poll's result): the job closed at once, the staging of the next one (if any) goes on
        const auto close_now = [&](cudaError_t result) {
            error = result;
            t_done = ggml_time_us();
            std::lock_guard<std::mutex> lock(session->mu);
            close_locked(error, false, arena_slot, true);
            closed = true;
        };
        {
            std::unique_lock<std::mutex> fill_lock(
                    session->fill_mu, std::defer_lock);
            if (session->config.serial_fill) {
                fill_lock.lock();
            }
            const char * const * parts = arena_slot >= 0 ? job.arena->slots[arena_slot].part : nullptr;
            if (cancelled || error != cudaSuccess) {
                // nothing to copy
            } else if (arena_slot >= 0 || (stage && stage_capacity >= job.bytes)) {
                const int64_t t0 = fill_stats ? ggml_time_us() : 0;
                if (arena_slot < 0 && !from_stage) {
                    stage_job(job, pool, stage, no_pause);
                }
                const int64_t t1 = fill_stats ? ggml_time_us() : 0;
                const int64_t own_stage_us = from_stage ? stage_us : t1 - t0;
                error = copy_job(job, pool, destination, stage, parts);
                if (error != cudaSuccess) {
                    // a call refused after others were queued: those end before the entry is released and the device
                    // trimmed (its slab freed under them, or the entry given to another expert)
                    while (cudaStreamQuery(stream) == cudaErrorNotReady) {
#if defined(__x86_64__)
                        __builtin_ia32_pause();
#endif
                    }
                }
                const int64_t t1b = fill_stats ? ggml_time_us() : 0;
                // the pipeline: the next job (not one read from the arena) out of the queue and into the second buffer
                // while this copy runs, in pieces; between two, the copy polled and closed as soon as it ends
                if (error == cudaSuccess && arena_slot < 0) {
                    {
                        std::lock_guard<std::mutex> lock(session->mu);
                        staged = stage_take_locked();
                    }
                    if (staged && !stage_resident(next, next_pool)) {
                        // cold: read ahead while this copy runs, staged in its turn (a page fault here would hold this
                        // job's close for a read of the drive)
                        for (int r = 0; r < (next.whole ? 1 : MOE_ROLES); r++) {
                            moe_cache_source_read_ahead(next.source[r], role_span(next, next_pool, r));
                        }
                        std::lock_guard<std::mutex> lock(session->mu);
                        resolve_staged_locked(staged_fate::requeue, true);
                        device->fill_staged_cold++;
                        staged = false;
                    }
                    if (staged) {
                        const int64_t ts = ggml_time_us();
                        stage_job(next, next_pool, stage2, [&] {
                            if (!closed) {
                                const cudaError_t q = cudaStreamQuery(stream);
                                if (q != cudaErrorNotReady) {
                                    close_now(q);
                                }
                            }
                            return error == cudaSuccess;   // a failed copy stops the staging (the staged job is dropped)
                        });
                        stage_us = ggml_time_us() - ts;
                    }
                }
                if (error == cudaSuccess && !closed) {
                    // Poll, do not synchronize. ROCclr (7.2) gives a stream an SDMA engine of its own
                    // at its first copy and takes it back only when the stream is synchronized; a
                    // stream that finds both engines of the card taken falls back to ROCr's shared
                    // copy path and queues behind their copies. The hosted MoE blocks and the MTP
                    // draft poll their streams, which keep an engine each: a synchronized fill
                    // stream lost its own at every fill and waited ~1.2 ms behind a copy of the main
                    // stream (itself waiting on a kernel) for a fill of ~60 us. Polled, it keeps its
                    // engine; a fill lasts tens of microseconds, this thread has nothing else to do.
                    while ((error = cudaStreamQuery(stream)) == cudaErrorNotReady) {
#if defined(__x86_64__)
                        __builtin_ia32_pause();
#endif
                    }
                    t_done = ggml_time_us();
                }
                if (fill_stats) {
                    fs_call += t1b - t1;
                    fs_cpy += own_stage_us;
                    fs_dma += t_done - t1;
                    fs_ahead += from_stage;
                    if (fs_last > 0 && t0 - fs_last < 5000) fs_idle += t0 - fs_last;
                    fs_last = t_done;
                    if (++fs_n % 2000 == 0) {
                        GGML_LOG_INFO("fill: %lld fills, per fill: memcpy %.1f us, copy+wait %.1f us (call %.1f), between fills %.1f us; "
                                "staged ahead %lld of 2000; staged %lld, left cold %lld, behind a moved expert %lld\n",
                                (long long) fs_n, (double) fs_cpy / 2000, (double) fs_dma / 2000, (double) fs_call / 2000,
                                (double) fs_idle / 2000, (long long) fs_ahead, device->fill_staged, device->fill_staged_cold,
                                device->fill_staged_yield);
                        fs_cpy = fs_dma = fs_idle = fs_call = fs_ahead = 0;
                    }
                }
            } else if (job.whole) {
                error = cudaMemcpy(destination, job.source[0], job.bytes, cudaMemcpyHostToDevice);
                t_done = ggml_time_us();
            } else {
                for (int r = 0; r < MOE_ROLES && error == cudaSuccess; r++) {
                    error = cudaMemcpy(destination + pool->role_offset[r], job.source[r],
                                       job.role_bytes[r] + (job.pad_follows[r] ? pool->role_pad[r] : 0), cudaMemcpyHostToDevice);
                    if (error == cudaSuccess && pool->role_pad[r] && !job.pad_follows[r]) {
                        error = cudaMemcpy(destination + pool->role_offset[r] + pool->role_bytes[r], job.source[r],
                                           pool->role_pad[r], cudaMemcpyHostToDevice);
                    }
                }
                t_done = ggml_time_us();
            }
        }
        if (!cancelled) {
            device->lat_fill.add((uint64_t) (t_done - t_fill0), error == cudaSuccess ? job.bytes : 0);
            if (job.t_enqueued > 0) {
                device->lat_wait.add((uint64_t) (t_fill0 - job.t_enqueued), error == cudaSuccess ? job.bytes : 0);
            }
        }

        {
            std::lock_guard<std::mutex> lock(session->mu);
            if (!closed) {
                close_locked(error, cancelled, arena_slot, staged);
            }
            if (staged) {
                resolve_staged_locked(error == cudaSuccess ? staged_fate::promote : staged_fate::drop, false);
            }
            if (!have_next && error == cudaSuccess && !session->stopping && !device->dead.load() && !device->queue.empty()) {
                take_locked();
                have_next = true;
            }
            session->idle_cv.notify_all();
        }

        if (error != cudaSuccess) {
            if (!quiet) {
                moe_cache_cuda_ok(*device, error, "expert fill", true);
            }
            moe_cache_trim_session(*session, device->physical);
        }
    }

    if (stream) {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
    if (stage2) {
        cudaFreeHost(stage2);
    }
    if (stage) {
        cudaFreeHost(stage);
    }
}
