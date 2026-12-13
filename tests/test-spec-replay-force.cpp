// verification of a speculative checkpoint replay (tools/server/server-spec-replay.h)

#include "../tools/server/server-spec-replay.h"

#include <cstdio>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

static void test_mode_table() {
    for (bool is_replay : { false, true }) {
        for (bool use_rejection : { false, true }) {
            CHECK(spec_verify_mode(true, is_replay, use_rejection) == SPEC_VERIFY_SYNTH);
        }
    }

    // a replay is accepted whole at any temperature
    CHECK(spec_verify_mode(false, true, false) == SPEC_VERIFY_REPLAY);
    CHECK(spec_verify_mode(false, true, true)  == SPEC_VERIFY_REPLAY);

    CHECK(spec_verify_mode(false, false, true)  == SPEC_VERIFY_REJECTION);
    CHECK(spec_verify_mode(false, false, false) == SPEC_VERIFY_MATCH);
}

// the server's speculative step at temp 0, reduced to its token decisions: a target whose argmax at one position of the
// verify batch flips with every decode (the batch-coupled numerics of the captured stall), a draft longer than n_rs_seq
// that only the target's first k tokens match, and the checkpoint restore of a partial acceptance
namespace sim {

constexpr size_t N_RS_SEQ = 2;
constexpr size_t K        = 8;   // draft tokens the target accepts before the flipping position (the captured stall)
constexpr size_t N_DRAFT  = 12;
constexpr int    WRONG    = -1;  // a drafted token the target never chooses
constexpr int    TAIL_A   = 1000;
constexpr int    TAIL_B   = 1001;

struct target {
    int n_decode = 0;

    // the token the target chooses at position pos; at the flipping position, A and B in turn
    int argmax(size_t pos) const {
        if (pos == K) {
            return n_decode % 2 == 1 ? TAIL_A : TAIL_B;
        }
        return 100 + (int) pos;
    }
};

struct slot {
    std::vector<int> draft;
    bool is_replay = false;

    std::vector<int> emitted;
    int n_restore  = 0;
    int n_replay   = 0;
    int n_replay_rollback = 0;   // replays that left tokens to roll back
};

using policy = spec_verify (*)(bool has_synth, bool is_replay, bool use_rejection);

// the server's sampler calls of each mode, at temp 0 the argmax at each index of the batch [sampled, draft...]
static std::vector<int> verify(spec_verify mode, const target & tgt, const std::vector<int> & draft) {
    std::vector<int> accepted;
    switch (mode) {
        case SPEC_VERIFY_REPLAY:
            accepted = draft;
            break;
        case SPEC_VERIFY_MATCH:
            for (size_t i = 0; i < draft.size(); ++i) {
                accepted.push_back(tgt.argmax(i));
                if (accepted.back() != draft[i]) {
                    return accepted;
                }
            }
            break;
        case SPEC_VERIFY_SYNTH:
        case SPEC_VERIFY_REJECTION:
            return {};   // not reached at temp 0 without a synthetic acceptance
    }
    accepted.push_back(tgt.argmax(draft.size()));
    return accepted;
}

// one speculative step of the slot (server-context.cpp, post_decode)
static void step(policy mode_of, target & tgt, slot & s) {
    if (s.draft.empty()) {
        for (size_t i = 0; i < N_DRAFT; ++i) {
            s.draft.push_back(i < K ? tgt.argmax(i) : WRONG);
        }
    }

    tgt.n_decode++;
    const std::vector<int> accepted = verify(mode_of(false, s.is_replay, false), tgt, s.draft);

    const size_t n_rollback = s.draft.size() + 1 - accepted.size();
    if (s.is_replay) {
        s.n_replay++;
        s.n_replay_rollback += n_rollback > 0;
    }

    if (n_rollback > 0 && s.draft.size() > N_RS_SEQ) {
        s.is_replay = true;
        s.draft     = accepted;
        s.n_restore++;
        return;
    }

    s.emitted.insert(s.emitted.end(), accepted.begin(), accepted.end());
    s.is_replay = false;
    s.draft.clear();
}

static slot run(policy mode_of, int n_step) {
    target tgt;
    slot s;
    for (int i = 0; i < n_step && s.emitted.empty(); ++i) {
        step(mode_of, tgt, s);
    }
    return s;
}

} // namespace sim

// control: the fake target reproduces the stall when the replay is verified again
static spec_verify verify_again(bool, bool, bool) {
    return SPEC_VERIFY_MATCH;
}

static void test_reverified_replay_never_emits() {
    const sim::slot s = sim::run(verify_again, 64);
    CHECK(s.emitted.empty());
    CHECK(s.n_restore == 64);
}

static void test_replay_emits_after_one_restore() {
    const sim::slot s = sim::run(spec_verify_mode, 64);
    CHECK(s.n_restore == 1);
    CHECK(s.n_replay  == 1);
    CHECK(s.n_replay_rollback == 0);

    // the k tokens and the correction the first pass chose, then the token after the correction
    CHECK(s.emitted.size() == sim::K + 2);
    if (s.emitted.size() == sim::K + 2) {
        for (size_t i = 0; i < sim::K; ++i) {
            CHECK(s.emitted[i] == 100 + (int) i);
        }
        CHECK(s.emitted[sim::K]     == sim::TAIL_A);
        CHECK(s.emitted[sim::K + 1] == 100 + (int) sim::K + 1);
    }
}

int main() {
    test_mode_table();
    test_reverified_replay_never_emits();
    test_replay_emits_after_one_restore();

    if (n_fail > 0) {
        fprintf(stderr, "test-spec-replay-force: %d check(s) failed\n", n_fail);
        return 1;
    }
    printf("test-spec-replay-force: OK\n");
    return 0;
}
