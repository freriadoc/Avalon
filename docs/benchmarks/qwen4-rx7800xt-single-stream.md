# Qwen4-35B-A3B single stream on a Radeon RX 7800 XT

Measured 8 December 2026 on an RX 7800 XT (16 GiB), Ryzen 7 7800X3D, and 64 GB host RAM. Avalon was pinned at `3b5432edd` and ran under ROCm 10.2. The target was Avalon's Qwen4-35B-A3B IQ4K and the draft head was ggml-org Q8_0. Requests used an OpenAI-compatible streaming client through a local proxy and llama-swap.

The 250K profile used `--parallel 1 -c 250000 -b 8192 -ub 8192 -fa on -ctk q8_0 -ctv q4_0` and one Q8_0 MTP head with `--spec-type draft-mtp --spec-draft-n-max 2 -ubd 1024 -ctkd q8_0 -ctvd q8_0`. The slot reported 250,112 allocated positions. Expert skipping was off.

| Input tokens | Generated tokens | Native decode (tok/s) | End to end |
|---:|---:|---:|---:|
| 4,096, cold | 1,024 | 127.0 | 9.4 s |
| 32,768, cold | 1,024 | 130.4 | 16.7 s |
| 125,600, cold | 1,024 | 126.4 | 42.6 s |
| 220,000, cold | 30,000 | **118.7** | **317.7 s** |
| 220,000, warm | 1,024 | 99.5 | 10.5 s |

The full run ended on the requested limit and returned terminal usage for exactly 250,000 tokens. Generation used temperature 1, top-p 0.95, top-k 20, min-p 0 and disabled reasoning. The timing workload forced the requested output size with EOS suppressed. A separate, cold 220K retrieval request passed, reporting **3,403.7 prompt tok/s** and **64.7 s to first token**. The following near-warm request, with 211,848 cached input tokens, reached **119.3 decode tok/s**. Rates are Avalon native timings, with first-token and end-to-end times observed at the client.

## Quality-preserving tuning

The tuning screen kept the same target quantization, draft head, K/V precision and full expert routing. It tested batch and microbatch sizes 12,288 and 16,384 and a three-token adaptive draft limit. A setting needed an improvement of at least 5% in prefill or decode on both comparisons, with the other metric within 3% and both the native tool-call and 220K exact retrieval checks passing.

| Configuration | Cold prompt tok/s | Warm decode tok/s | Result |
|---|---:|---:|---|
| 8,192, MTP 2 | 3,405.3 and 3,399.4 | 108.0 and 119.4 | Retained |
| 12,288, MTP 2 | 3,326.5 and 3,331.4 | 119.2 and 119.4 | Faster on one warm run and tied on the repeat |
| 8,192, MTP 3 | 3,399.6 | 116.4 | Near-warm screen, about 2.5% slower than its 119.3 tok/s control |
| 16,384, MTP 2 | — | — | Upstream process exited before the first quality reply |

The exact ggml-org Q8_0 draft-head revision was not recorded. The MTP 2 versus MTP 3 result applies only to the tested setup.

The exact-warm comparison reused 219,996 input tokens in both configurations. The first 12,288 screen used a changed final question, so it reused too few cached tokens for the planned match. The direct repeat used identical priming and timing prompts. Native tool calls and the deep recall task passed all four completed exact-warm arms.

## 750K capacity trial

A separate cold request completed **749,000 formatted input tokens and 1,000 generated tokens** in a 750,080-position physical slot. Avalon reached **894.4 prompt tok/s** and **69.6 decode tok/s**. Time to first token was **837.6 s**, and the request finished in **852.0 s**. The response also correctly recovered the synthetic archive's authority, job, revision and total.

The 750K request used one slot, the same IQ4K target and `q8_0` K / `q4_0` V, with MTP disabled. Automatic fit with `-b 1024 -ub 1024` kept all 41 layers on the GPU and reported 7,960 MiB of GPU KV allocation. It reduced the effective startup microbatch to 512 when the larger compute allocation failed. The 8K placement probes with automatic fit and with explicit GPU placement clustered around 983 prompt tok/s.

The 750K MTP attempt exited before its first reply. With drafting disabled, the original 8,192 batch put KV on the CPU and processed roughly 160–200 prompt tok/s. The 2,048 batch used partial GPU KV placement and reached roughly 273 tok/s in snapshots. Both slow attempts were stopped in favor of testing GPU placement. The successful 750K setting was temporary. The 250K profile uses the 8,192 batch and MTP depth 2.
