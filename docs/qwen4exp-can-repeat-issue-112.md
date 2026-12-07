# Qwen4-exp `ggml_can_repeat` abort at graph build (issue #112) - evidence + deferred fix plan

Status: DEFERRED (2026-12-07). The fix is planned but not implemented. This note is the
capture point; branch `fix-qwen4exp-can-repeat` (worktree `~/Avalon.fix-qwen4exp`) carries
it. Base commit: `e4c335d37`.

## Symptom

- freriadoc/Avalon issue #112: server boot dies with
  `ggml/src/ggml.c:2321: GGML_ASSERT(ggml_can_repeat(b, a)) failed` inside
  `ggml_mul_impl`, called from `llama_model_qwen4exp::graph::build_layer_attn+0x65d`,
  during `common_fit_params` -> `llama_context` ctor -> `graph_reserve`. Exit code 134.
- Not OOM: VRAM was ~54 MB at death in the original report, and the abort reproduces
  with `-ngl 0` (no GPU at all) - it is a shape-contract violation at graph build.
- Reported config: `-c 786432 --parallel 6` (6 x 131072) dies; `-c 262144 --parallel 4`
  (4 x 65536) boots fine. Hardware in the report: 2x AMD gfx1100, ROCm 7.2.4.

## Repro (drone, CPU-only - no GPU needed)

```
./bin/llama-server \
  -m ~/models/qwen4-35b-a3b/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -c 786432 --parallel 6 -ngl 0 --host 127.0.0.1 --port 8899 --split-mode layer -sm none
# -> exit 134, ggml.c:2321 GGML_ASSERT(ggml_can_repeat(b, a)) failed
#    identical frame chain as the GPU report
```

This is the fails-before fixture: fully deterministic, independent of GPU/VRAM.

## Evidence (instrumented `ggml_mul_impl`)

Temporary patch applied in the worktree at `ggml/src/ggml.c`, immediately before the
assert (applied by `/tmp/patch_mulprint.py` on the drone; script is ephemeral, snippet
preserved here):

```c
fprintf(stderr,
    "MUL_SHAPES a=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] '%s' "
    "b=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] '%s'\n",
    a->ne[0], a->ne[1], a->ne[2], a->ne[3], a->name ? a->name : "?",
    b->ne[0], b->ne[1], b->ne[2], b->ne[3], b->name ? b->name : "?");
GGML_ASSERT(ggml_can_repeat(b, a));
```

Output from the CPU repro above (log `/tmp/repro_diag.log`):

```
MUL_SHAPES a=[4096,510,1,1] 'attn_pregate-3' b=[4096,512,1,1] 'gate_sigmoid-3'
```

Reading:

- `a` = the attention output of a QSA layer (layer 3) after `build_attn_qsa`:
  `[4096, 510]` - **510 token rows instead of 512**.
- `b` = `sigmoid(gate)` viewed as `[n_embd, n_tokens]` = `[4096, 512]` - the fit's
  ubatch token count (512).
- The output-projection gate mul at `src/models/qwen4exp.cpp:1872`
  (`cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate))`) requires
  `ggml_can_repeat(b, a)`: 510 is not a multiple/repeat of 512, so the abort fires.
- Scope: the dense path of `build_attn_qsa` always returns exactly `n_tokens` query
  rows. The only construct that can return a different count is the attention-slice
  path: `res_d.tiles_slice` with
  `n_att_slice = GGML_PAD((n_tokens + n_sl - 1) / n_sl, 16)` (att_slice block at the
  tail of `build_qsa_sel`), consumed by `build_layer_attn_qsa_sliced`
  (`src/models/qwen4exp.cpp:1886`). Candidate mechanisms: the pad-to-16 slice size vs
  the per-slice attention output dim, or the slice join yielding fewer rows than
  `n_tokens`. The exact line is NOT yet pinpointed.

## Fix plan (when resumed)

1. Pinpoint: print per-slice shapes inside `build_layer_attn_qsa_sliced` (and
   `sel.n_att_slice`) and rerun the CPU repro above.
2. Minimal fix in `src/models/qwen4exp.cpp`: make the joined sliced-attention output
   exactly `n_tokens` query rows so the gate mul contract holds (correct the slice
   math, or pad/crop the last slice), OR fall back to the dense-slice path whenever
   the sliced path would produce a mismatched row count.
3. Prefer a clean rejection of unsupported fit shapes over a hard `GGML_ASSERT` abort
   (review guidance: no asserts on config/file-derived values that kill the process).
4. Verify: fails-before = CPU repro above (already captured); passes-after = same
   command boots and `/health` returns 200; regression check: `-c 262144 --parallel 4`
   still boots; then a short generation smoke.
5. Upstream: `ggml-org/llama.cpp` carries `qwen4exp` first-class (`LLM_ARCH_QWEN4EXP`,
   `src/models/qwen4exp.cpp` with the same `build_layer_attn`). If the offending math
   is shared, port the fix upstream after landing it here (issue #112 is standalone
   repo, `fork:false`).

## Infra left on the drone (ephemeral unless noted)

- Worktree `~/Avalon.fix-qwen4exp`, branch `fix-qwen4exp-can-repeat`, CPU build in
  `build-cpu/` (`cmake -B build-cpu -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release`).
- Model: `~/models/qwen4-35b-a3b/GSQ-RCO-IQ3_XXS/` (2-split GGUF).
- Logs: `/tmp/repro_base.log` (fails-before), `/tmp/repro_diag.log` (MUL_SHAPES run),
  `/tmp/fixq4_cmake.log`, `/tmp/fixq4_build.log`, `/tmp/patch_mulprint.py` - all under
  `/tmp`, treat as ephemeral; this doc carries the essentials.
