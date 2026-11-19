# Engine facts — slot save/restore + KV sizing (WS-0.3)

Measured on `drone` (RX 7900 XT, RDNA3-only Avalon build), 2026-11-19.
Model: Qwen3.8-Flash-Next-Avalon-IQ3KS (33 shards) + MTP draft (shared IQ3K/IQ4NL).
Method: `bench/engine_facts.py` — fill N tokens into a fresh slot, `slot-save`, wipe
the slot, `slot-restore`, then continue generation with an identical seed; a fresh
prefill of the same continuation is the control. Equivalence = character match of
restored vs fresh continuations.

## Headlines

- **Slot restore is a true hot resume.** After restore the engine processes exactly
  1 prompt token; the first token lands in 0.08–0.16 s vs 13.7–76.6 s for a fresh
  prefill of the same context (~90–590x faster to first token at 10.8K–96.8K).
- **Byte-exact equivalence everywhere.** Seed-identical continuations at every
  checkpoint, both KV configs, full-length matches — restore loses nothing.
- **KV state is dead linear** above ~10.8K tokens:
  - `-ctk q8_0 -ctv q4_0`: **14,697 B/token**
  - `-ctk q8_0 -ctv q8_0`: **17,768 B/token**
  The q8/q8 delta isolates V-KV: ~3,071 B/token; main-K + draft-KV ~11.6 KB/token.
- **Fixed state overhead ~356.5 MB** (recurrent + windowed/draft buffers),
  independent of KV quantization. It steps up during early context:
  ~122 MB @7 tok -> ~237 MB @1.7K -> ~356 MB @10.8K, then flat. Mechanism
  unconfirmed (likely lazy materialization of windowed/draft buffers); planning
  math above ~11K is simply `bytes = 356.5 MB + slope x n_saved`.
- **I/O:** save 0.32–1.43 s, restore 0.12–0.58 s, up to 2.08 GB state
  (~3.6 GB/s restore read; save writes ~1.5 GB/s, page-cache-assisted).

## Numbers (q8K / q4V)

| n_saved | state bytes | save s | restore s | TTFT restored s | fresh prefill s | equiv (chars) |
|---|---|---|---|---|---|---|
| 10,832 | 515,690,304 | 0.319 | 0.121 | 0.156 | 13.67 | PASS (142) |
| 33,902 | 853,533,552 | 0.520 | 0.214 | 0.110 | 27.75 | PASS (177) |
| 96,830 | 1,779,516,912 | 1.185 | 0.480 | 0.131 | 76.21 | PASS (113) |
| 1,749 | 262,972,168 | — | — | — | — | PASS (144) |
| 4,674 | 305,962,156 | — | — | — | — | PASS |

Fit (large bins): slope 14,696–14,697 B/token, intercept 356.5 MB; small bins give
the same slope with intercepts 237 MB / (7-tok save: ~122 MB) — see overhead steps.

## Numbers (q8K / q8V)

| n_saved | state bytes | save s | restore s | TTFT restored s | fresh prefill s | equiv (chars) |
|---|---|---|---|---|---|---|
| 10,832 | 548,966,208 | 0.317 | 0.130 | 0.087 | 13.72 | PASS (142) |
| 33,902 | 957,680,496 | 0.580 | 0.237 | 0.076 | 27.88 | PASS (177) |
| 96,830 | 2,076,978,672 | 1.428 | 0.575 | 0.100 | 76.56 | PASS (113) |

Fit: slope 17,768 B/token, intercept 356,503,232 B (identical to q4V — overhead is
quant-independent). q4V->q8V slope delta = 3,071 B/token = the V-KV share.

## Planning math

- Slot file at 131,072 tokens ~ 2.28 GB (q8K/q4V): 356.5 MB + 14,697 B x 131,072.
- Hot-swapping a 74K-token conversation costs ~1.2 s save + ~0.5 s restore.
- **Production VRAM ceiling:** the 7900 XT exposes 21.46 GB; production
  (`-c 131072`, q8K/q4V) sits at ~21.1 GB used (~98%). q8/q8 KV at 131K
  (needs ~2.33 GB of linear KV vs ~1.93 GB) does **not** fit production —
  keep q8K/q4V there; q8/q8 is a probe-only config.

## Ops notes

- Probe instances launch through the canonical wrapper:
  `PORT=8081 avalon-server -c 131072 -ub 19072 <overrides>` — last flag wins, so a
  trailing `-ctv q8_0` overrides the wrapper's base `-ctv q4_0`. The wrapper pins
  `HIP_VISIBLE_DEVICES=0` and cds to the GGUF dir (`~/.local/bin/avalon-server`).
- Kill-by-pattern from an ssh one-liner (`pkill -f 'port 8081'`) kills the ssh
  session itself — the pattern matches the remote shell's own cmdline. Put the kill
  in a script file on the box instead.
- `--checkpoints N` targets are nominal: the filler loop overshoots/undershoots
  tokenization chunk boundaries (measured 10K -> 10,832; 40K -> 33,902; 74K ->
  96,767). All numbers here are keyed on `n_saved`, the ground truth.
