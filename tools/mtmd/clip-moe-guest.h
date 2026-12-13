#pragma once

// The clip encoders as guests of a llama context's MoE expert cache (SPEC-0037): each encode quiesces the owner, borrows
// its compute buffer from the cache and gives it back when it ends. See mtmd_set_moe_cache_owner and clip_share_moe_cache.

#include "ggml-backend.h"
#include "../../ggml/src/ggml-backend-moe-cache.h"

#include <cstdlib>

// LLAMA_MTMD_MOE_GUEST: unset or 1 on, 0 off (the encoder keeps a buffer of its own, as before)
static inline bool clip_moe_guest_on(const char * env) {
    return !env || std::atoi(env) != 0;
}

// the cache an encoder borrows from, and how to quiesce its owner (the owner then reads none of the cache's entries)
struct clip_moe_guest {
    void * session = nullptr; // null: not a guest
    void (*quiesce)(void * owner) = nullptr;
    void * owner = nullptr;
};

// what the session's compute buffers borrowed, all devices; 0 when the cache does not say
static inline size_t clip_moe_lent_bytes(void * session) {
    ggml_moe_cache_stats stats;
    if (!session || !ggml_moe_cache.stats || !ggml_moe_cache.stats(session, &stats)) {
        return 0;
    }
    size_t bytes = 0;
    for (int i = 0; i < stats.n_devices; i++) {
        bytes += stats.devices[i].loan_bytes;
    }
    return bytes;
}

// one encode's loan: the owner is quiesced first; the compute buffers the guest scheduler borrowed (or the plain ones
// its borrowed type fell back to) go back when the encode ends, on every path. Not a guest (null sched or session):
// nothing is done, the buffers stay
struct clip_moe_loan {
    ggml_backend_sched_t sched;
    void * session;
    size_t lent_before = 0;

    clip_moe_loan(ggml_backend_sched_t sched, const clip_moe_guest & guest) :
            sched(guest.session ? sched : nullptr), session(guest.session) {
        if (this->sched && guest.quiesce) {
            guest.quiesce(guest.owner);
        }
        lent_before = clip_moe_lent_bytes(session);
    }
    ~clip_moe_loan() {
        if (sched) {
            ggml_backend_sched_release_borrowed(sched);
        }
    }

    // what the cache lent this encode so far; the rest of its compute buffers is a plain allocation
    size_t lent() const {
        const size_t now = clip_moe_lent_bytes(session);
        return now > lent_before ? now - lent_before : 0;
    }

    clip_moe_loan(const clip_moe_loan &) = delete;
    clip_moe_loan & operator=(const clip_moe_loan &) = delete;
};
