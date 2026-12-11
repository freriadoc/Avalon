# Snapshot capture repro (#106)

`issue106_repro.sh` + `long_session.py` reproduce and guard the #106 decode
deadlock: a long conversation with ~2K new tokens per turn (cached-prefix
continuation) against a server running with context checkpoints enabled.
The conversation feeds stdlib source chunks and plants facts that must be
recalled at the end; a mid-decode wedge shows up as a request that is never
answered (exit 2).

`issue106_repro.sh` sets `LLAMA_SNAP_FORCE_REALLOC=1` (opens the snapshot
buffer realloc window on every capture — the window that wedged pre-fix builds
deterministically) and `LLAMA_SNAP_DEBUG=1` (logs each capture). Both knobs
are read in `llama-context.cpp`. Expect exit 0 with every fact recalled on
fixed builds; expect a turn-3 hang on builds before 71246b3f2.
