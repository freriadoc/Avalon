#pragma once

// how the target verifies a speculative draft
enum spec_verify {
    SPEC_VERIFY_SYNTH,     // synthetic acceptance for benchmarking, which repeats its decisions on a replay
    SPEC_VERIFY_REPLAY,    // re-accept the tokens the target chose before a checkpoint restore
    SPEC_VERIFY_REJECTION, // rejection sampling against the drafter's distributions
    SPEC_VERIFY_MATCH,     // sample the target and match the draft
};

// a replay follows the checkpoint restore of a partial acceptance: its draft is the prefix the target accepted and the
// target's own correction, so it is accepted whole at any temperature. Verified again at temp 0, its tail can be
// rejected when the target's argmax there depends on the rest of the verify batch, and each rejection restores the
// checkpoint again without a token. Accepted whole, a replay leaves nothing to roll back: one restore per step at most.
inline spec_verify spec_verify_mode(bool has_synth, bool is_replay, bool use_rejection) {
    if (has_synth) {
        return SPEC_VERIFY_SYNTH;
    }
    if (is_replay) {
        return SPEC_VERIFY_REPLAY;
    }
    if (use_rejection) {
        return SPEC_VERIFY_REJECTION;
    }
    return SPEC_VERIFY_MATCH;
}
