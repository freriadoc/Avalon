#!/usr/bin/env bash
# Regression harness for the #106 decode deadlock (pinned snapshot buffer freed
# mid-decode wedges the decode path).
#
# Starts llama-server with snapshot checkpoints on (the defaults), forces the
# realloc window onto every capture with LLAMA_SNAP_FORCE_REALLOC=1, runs a
# long multi-turn conversation (scripts/long_session.py, pattern from the
# repro thread: ~2K new tokens per turn with cached-prefix continuation),
# and reports:
#   exit 0  = clean: all turns answered, all planted facts recalled
#   exit 2  = HUNG: a request stopped being answered (the #106 wedge)
#
# On builds before the 71246b3f2 fix this wedges deterministically at turn 3
# with the forced knob; on 71246b3f2 and later it must exit 0.
#
# Usage:  MODEL=/path/to/model.gguf [DRAFT=/path/to/mtp-draft.gguf] [PORT=8095] scripts/issue106_repro.sh
set -u
MODEL="${MODEL:?set MODEL to the model file}"
PORT="${PORT:-8095}"
BIN="${BIN:-$(dirname "$0")/../build/bin/llama-server}"
RUN_DIR="$(mktemp -d /tmp/issue106-repro-XXXXXX)"
LOG="$RUN_DIR/server.log"

ARGS=(-m "$MODEL" -c 131072 -b 32768 -ub 32768 -fa on --jinja --parallel 1 \
      --host 127.0.0.1 --port "$PORT" -ctk q8_0 -ctv q4_0)
[ -n "${DRAFT:-}" ] && ARGS+=( -md "$DRAFT" --spec-type draft-mtp --spec-draft-n-max 2 \
      -ubd 1024 -ctkd q8_0 -ctvd q8_0 )

echo "starting $BIN (LLAMA_SNAP_FORCE_REALLOC=1 LLAMA_SNAP_DEBUG=1), log: $LOG"
LLAMA_SNAP_FORCE_REALLOC=1 LLAMA_SNAP_DEBUG=1 "$BIN" "${ARGS[@]}" > "$LOG" 2>&1 &
SRV=$!
cleanup() { [ -n "$SRV" ] && kill -9 "$SRV" 2>/dev/null; }
trap cleanup EXIT
for i in $(seq 1 36); do sleep 5; curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null && break; done
if ! curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null; then
  echo "FATAL: server not healthy in 180s"; tail -20 "$LOG"; exit 1
fi

python3 "$(dirname "$0")/long_session.py" --base "http://127.0.0.1:$PORT" \
  --out "$RUN_DIR/result.json" --limit 40000 --timeout 90
RC=$?
echo "repro exit code: $RC (0 = clean, 2 = hung)"
[ $RC -eq 2 ] && { echo "--- last server lines:"; tail -15 "$LOG"; echo "--- snapdbg tail:"; grep "\[snapdbg\]" "$LOG" | tail -6; }
echo "captures forced: $(grep -c "\[snapdbg\]" "$LOG" 2>/dev/null || echo 0)"
exit $RC
