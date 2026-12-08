# Qwen4-exp `ggml_can_repeat` abort at graph build (issue #112) - root cause, fix, evidence

Status: FIXED in this branch. Root cause was the multi-stream attention split, not the
QSA slice math originally suspected below. Commits: `3946ad805` (the fix), `034558b6c`
(the shape diagnostics), `ea10dc363` (stage-buffer sizing for the reserve retry). The
same fix is ported upstream as ggml-org/llama.cpp#34040 (issue #34039).

## Symptom

- freriadoc/Avalon issue #112: server boot dies with
  `ggml/src/ggml.c:2321: GGML_ASSERT(ggml_can_repeat(b, a)) failed` inside
  `ggml_mul_impl`, called from `llama_model_qwen4exp::graph::build_layer_attn+0x65d`,
  during `common_fit_params` -> `llama_context` ctor -> `graph_reserve`. Exit code 134.
- Not OOM: VRAM was ~54 MB at death in the original report, and the abort reproduces
  with `-ngl 0` (no GPU at all) - it is a shape-contract violation at graph build.
- Reported config: `-c 786432 --parallel 6` (6 x 131072) dies; `-c 262144 --parallel 4`
  (4 x 65536) boots fine. Hardware in the report: 2x AMD gfx1100, ROCm 7.2.4.

## Repro (CPU-only - no GPU needed)

```
./bin/llama-server \
  -m ~/models/qwen4-35b-a3b/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -c 786432 --parallel 6 -ngl 0 --host 127.0.0.1 --port 8899 --split-mode layer -sm none
# -> exit 134, ggml.c:2321 GGML_ASSERT(ggml_can_repeat(b, a)) failed
#    identical frame chain as the GPU report
```

Build: `cmake -B build-cpu -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF
-DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build-cpu -j`.

This is the fails-before fixture: fully deterministic, independent of GPU/VRAM.

## Evidence (shape diagnostics from `034558b6c`)

`ggml_mul_impl` now logs both operands before the assert:

```
ggml_mul: can_repeat(b, a) failed: a=[4096,510,1,1] 'attn_pregate-3' b=[4096,512,1,1] 'gate_sigmoid-3'
```

Reading:

- `a` = the attention output of the QSA layer (layer 3): `[4096, 510]` - **510 token
  rows instead of 512**.
- `b` = `sigmoid(gate)` viewed as `[n_embd, n_tokens]` = `[4096, 512]` - the fit's
  ubatch token count (512).
- The output-projection gate mul at `src/models/qwen4exp.cpp:1872`
  (`cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate))`) requires
  `ggml_can_repeat(b, a)`: 510 is not a multiple/repeat of 512, so the abort fires.
- 510 = 85 x 6: the attention output was truncated by `build_attn_mha`'s stream split,
  which floors `q->ne[2]/n_stream` (512 / 6 -> 85 rows per stream). The last ubatch
  tokens have no attention output at all.

## Root cause

The original note below suspected the QSA slice math (`GGML_PAD(n_att_slice, 16)`).
That was wrong: the dense QSA attention passes the full 512-row query block to
`build_attn_mha` while the hybrid cache carries one K/V stream per sequence
(`k->ne[3] == 6`), and the stream split floors the token rows:

```c
q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, ...);
```

512 / 6 floors to 85, so the joined output has 85 x 6 = 510 rows for a 512-token
ubatch. Any graph where `n_tokens % n_stream != 0` aborts (or silently drops tokens).

## Fix

`build_attn_mha` (`src/llama-graph.cpp`) pads the query rows (and a per-token 2D mask,
reshaped per stream) up to a multiple of `n_stream`, and crops the padded rows off the
attention output with a 2D view. The padded mask rows are zero (= visible); they only
feed padded query rows, which the crop removes. Reshape/crop are no-ops whenever the
row count already divides evenly, so the common (divisible) paths build the exact same
graph as before.

Validation: the CPU repro above boots and `/health` returns 200 after the fix;
`-c 262144 --parallel 4` still boots; fleet falsifiers (crash-loop -> resident flip,
greedy-output equivalence on divisible batches) are green on 2x gfx1100 ROCm.

## Original capture note (superseded, kept for the record)

Status as of 2026-12-07: deferred, cause not pinpointed. Candidate mechanisms listed
then - the pad-to-16 slice size vs the per-slice attention output dim, or the slice
join yielding fewer rows than `n_tokens` - were both ruled out by the diagnostics
above; the stream split was the culprit all along.
