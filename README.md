<p align="center"><img src="media/avalon-logo.png" alt="Avalon" width="400"></p>

# Avalon

**Three large models at 100 to 450 tokens per second on one 20 or 24 GB consumer card, AMD or NVIDIA. Qwen4 also runs on 8 and 12 GB cards.**

Avalon is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) tuned for three models:

| model | what it is | where it runs | card |
|---|---|---|---|
| **[Qwen3.8-Flash-Next](#speed)** | 125B mixture of experts, 89 GiB | dense part and the hottest experts on the card, the others in RAM: **16 GB of RAM is enough** ([~49 t/s; ~88 with 32 GB, in November](#the-ram-cache-of-experts)) | AMD; runs on NVIDIA, not tuned for it yet |
| **[Qwen4-35B-A3B](#qwen4-35b-a3b)** | 35B mixture of experts, 4 – 6 bits, [closer to BF16 than UD-Q4_K_XL](#qwen4-35b-a3b) | same way; a 24 GB card can hold every expert | AMD and NVIDIA |
| **[Muse Glimmer 1.5 30B](#muse-glimmer-15-30b)** | 30B dense model, 4 bits | all on the card | AMD and NVIDIA |

Generation speed, in tokens per second, with speculative decoding:

| | RX 7900 XT 20 GB, new code | RX 7900 XT 20 GB, prose | RTX 3090 24 GB, new code | RTX 3090 24 GB, prose |
|---|---|---|---|---|
| Qwen3.8-Flash-Next, IQ3_KS | **139** (HRX 147) | 100 (HRX 103) | not measured | not measured |
| Qwen4-35B-A3B, HQ IQ5_K | **268** (HRX 291) | 200 (HRX 224) | **401** | 283 |
| Qwen4-35B-A3B, KF4 (faster) | NVIDIA only | NVIDIA only | **452** | 296 |
| Muse Glimmer 1.5 30B, Q4_K | **208** (HRX 246) | 107 (HRX 115) | **411** | 136 |

The RX 7900 XT runs ROCm 10.2; in brackets, the same with the [HRX runtime](#install-one-command), the installer's default. Means over whole answers of several hundred tokens, never a peak; short prompts, greedy; prose in English (Qwen3.8: mean of English and French). Code goes faster because more of the drafts are accepted. Long prompts,
French, reading speed and how each was measured: [RX 7900 XT, Qwen3.8](#speed), [Qwen4](#qwen4-35b-a3b), [Glimmer](#muse-glimmer-15-30b), [RTX 3090](#nvidia-cuda).

**[All the figures in charts](https://freriadoc.github.io/Avalon/)**: speed by context depth and by kind of text, for each model and card (English and French).

[Install with one command](#install-one-command). New in version 2 (January 2027): Muse Glimmer, kernels written for NVIDIA cards (RTX 30 and later), copies of the
text beside the drafts, a faster second turn ([release notes](https://github.com/freriadoc/Avalon/releases/tag/v2.0.0)).

## The test machines

**RTX 3090 24 GB:** rented servers, 390 W power limit for the speeds above ([details](#nvidia-cuda)).

**RX 7900 XT 20 GB:** the desktop where Avalon is developed, which most people would call old:

| part | what we have | why it matters |
|---|---|---|
| CPU | **AMD Ryzen 7 3800XT** (Zen 2, Ryzen 3000 family, 2019), 8 cores | computes the experts that are not on the GPU |
| RAM | **DDR4-3200, dual channel** (33 – 35 GB/s measured), 64 GB (16 GB works) | every expert missing from the GPU is read from here |
| GPU | **AMD Radeon RX 7900 XT 20 GB** (RDNA3, 2022), **ROCm** | holds the dense weights, the KV cache and a cache of the hottest experts |
| bus | **PCIe 3.0 x16** (~14 GB/s), on a B450 board | every expert copied to the GPU goes through it |

Qwen3.8-Flash-Next is ~89 GiB; the GPU holds ~4.6 GiB of dense weights plus a cache of 9 – 14 GiB of experts, the rest stays in
RAM, and with less RAM than the experts take (~49 GiB) Avalon reads the missing ones from the disk itself. The disk
here is an NVMe SSD, a Kingston FURY Renegade (PCIe 4.0) running at PCIe 3.0, ~3.7 GB/s; a SATA SSD was not measured,
and with less RAM the speed depends on it. Numbers with less RAM: [The RAM cache of experts](#the-ram-cache-of-experts).

## Two ideas behind Avalon

**Squeeze every last drop out of the hardware.** RAM, VRAM, CPU, PCIe link and GPU should all be busy, all the time,
at their limit. No byte of VRAM sits idle: whatever a phase does not need goes back to the expert cache. Compute
buffers are lent to the cache between phases and handed back when a graph needs them, the slots of the prefill
prefetch are borrowed from it, the end of the KV cache past the current context belongs to it until the context grows
there, and the reserve kept outside it is calculated, not guessed. The CPU computes the missing experts while the GPU
computes the cached ones. During prefill the PCIe link prefetches the next experts so the GPU hardly ever waits for
them, while during generation it carries the experts the dispatcher moves to the GPU and the cache fills.

**Optimization in partnership with an AI.** The macro optimizations, the architecture and the way the work flows
between RAM, CPU, PCIe and GPU, come from me and my 30 years of optimization work. The AI first served to build the
simulators, benchmarks and instrumented measurements that made each decision precise. Then every micro optimization,
the GPU kernels and CPU kernels above all, was written entirely by Claude Opus 5.5, with me steering. I am only the
driver; the AI is the engine, and the rest of the car.

## Speed

### Qwen3.8-Flash-Next, RX 7900 XT

[IQ3_KS hybrid](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) (2 – 4-bit experts, perplexity close
to Unsloth's UD-IQ4_XS), RX 7900 XT, ROCm 10.2, greedy decoding, answers of 512 tokens, MTP at its default settings. Every expert
is computed (no tail skip). New code is the mean of a Python and a C++ program written from scratch, prose the mean of an
English and a French essay, 2 servers each (January 1, 2027, version 2.0.0):

| case | no MTP | MTP, new code | MTP, prose | prefill, no MTP / MTP |
|---|---|---|---|---|
| 32k context, short prompt | 70.7 t/s | **138.7 t/s** | 100.2 t/s | — |
| 32k context, 30k filled | 68.1 t/s | 136.1 t/s | 96.2 t/s | 3,499 / 3,447 t/s |
| 256k context, 131k filled | 66.5 t/s | 113.3 t/s | 89.7 t/s | 3,495 / 3,361 t/s |
| 256k context, 250k filled | 63.0 t/s | 109.5 t/s | 86.0 t/s | 3,337 / 2,940 t/s (the last 152k tokens) |

The same with the HRX runtime (January 2, 2027, 2 servers each): 4 to 7 % faster without MTP; with MTP, 3 to 6 % up to 30k and about equal from 131k.

| case, HRX | no MTP | MTP, new code | MTP, prose |
|---|---|---|---|
| 32k context, short prompt | 75.8 t/s | **146.7 t/s** | 103.4 t/s |
| 32k context, 30k filled | 72.2 t/s | 140.8 t/s | 102.4 t/s |
| 256k context, 131k filled | 69.2 t/s | 116.3 t/s | 90.7 t/s |
| 256k context, 250k filled | 65.5 t/s | 108.2 t/s | 84.9 t/s |

`GGML_CUDA_MOE_TAIL_SKIP=7` skips the missed experts that every token of a verification routes only at rank 7 or lower: faster
(generation +12 to +19 % with MTP, +8 to +11 % without, same servers), at a small cost in fidelity. It was on by default for Qwen3.8 before version 2.0.0; it is now off for every model.

The full 256k context fits with the MTP draft model, the KV cache in q8_0 / q4_0 and the expert cache, under 19.7 GiB
of VRAM.

### The RAM cache of experts

The experts take ~49 GiB. llama.cpp maps the model file and leaves them to the kernel's page cache, and Avalon
registers them with the GPU driver so that the expert cache copies them without a staging buffer. Two things go wrong
with that when RAM gets short:
- the page cache is shared: any other program (a browser, a build) can push experts out, and they come back from the
  disk at the next page fault, in the middle of a token;
- the GPU driver limits the memory registered by all processes to RAM − RAM/64 − 1.5 GiB. On a 16 or 32 GB machine
  most experts cannot be registered; the GPU then copies them from plain memory, which the driver locks on the fly
  under the same limit, and a long prompt ends in a crash.

So Avalon keeps its experts in RAM it owns, instead of the page cache, and the two are never mixed. At start it looks
at the RAM it can take: the memory available at that moment (not the installed RAM), less a margin, and under the
driver's limit:
- **every expert fits**: they are read once with O_DIRECT into Avalon's own memory, at the same addresses, and
  registered in place. Nothing else can evict them, and the server is at full speed ~20 s after a start from a cold
  disk. This is the case of the 64 GB machine above when it starts with nearly all its RAM free; it is not the case of
  every 64 GB machine: with ~51 GiB available at start (a desktop session, other programs), the experts (49.7 GiB) do
  not fit and the arena below holds ~46 GiB of them ([#36](https://github.com/freriadoc/Avalon/issues/36): up in 34 s,
  90 t/s on a short prompt);
- **they do not fit**: an arena of slots, registered once, as large as the RAM allows (~23 GiB at 32 GB, ~9 GiB at
  16 GB), filled at start with the hottest experts of the shipped ranking and kept by LRU. An expert the CPU or a
  prompt needs that the arena does not hold is read into a slot from the disk with O_DIRECT; the GPU's expert cache is
  filled from the arena only. During a prompt, part of the arena is lent to the prefill's reads and restored before
  the answer starts, as the GPU cache lends VRAM to the compute buffers. The idea of a RAM tier of hot experts under
  the GPU cache comes from buun's expert store.

`GGML_CUDA_MOE_ARENA_MARGIN_MB=N` is the RAM Avalon leaves free when it sizes itself at start (4096 by default): the
experts, or the arena, take the available memory less this margin. Raise it (8192, more) when other programs need RAM
while the server runs, or when the server slows down after a long session: what Avalon registered is not given back,
and a machine short of free RAM pays for it in reclaim. `GGML_CUDA_MOE_ARENA_MB=N` fixes the arena's size instead.

`GGML_CUDA_MOE_ARENA_MB=0` restores the old behavior. On Windows the experts always go through the arena, even when they
all fit (the driver refuses to register the model's file mapping), and it takes at most half the RAM less 4 GiB (~28 GiB
at 64 GB, ~12 GiB at 32 GB; ~6 GiB at 16 GB).

Measured here with less RAM simulated: the server in a memory cgroup of 14 or 28 GB, and the driver's registration
limit lowered to the one of a 16 or 32 GB machine (MTP, 32k context, short prompt, 5 answers of 512 tokens per server):

| RAM | short prompt | after a 19k prompt | prefill of a new 19k prompt | before (page cache) |
|---|---|---|---|---|
| 64 GB | 99.1 t/s | 93.9 t/s | 1,735 t/s | same speed, ready ~3 s later after a start |
| 32 GB | 85.5 – 88.6 t/s (9 servers) | 40.6 – 49.5 t/s | 1,062 – 1,092 t/s | crash at the 19k prompt |
| 16 GB | 48.8 – 50.3 t/s (9 servers) | 30.1 – 38.1 t/s | 475 – 501 t/s | 13 – 17 t/s, crash at the 19k prompt |

These are November's figures, with the tail skip then on by default ([Speed](#speed)); they were not measured again for version 2.

The numbers this README gave before for 16 and 32 GB (90 and 89 t/s) were measured with the memory cgroup only: the
driver's limit was still the one of the 64 GB machine, so every expert could be registered, which a real 16 or 32 GB
machine refuses.

### Same machine, Strata-rdna3

[Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) (MIT) is the fork of [Strata](https://github.com/Niko1221/Strata) tuned for RDNA3. Its v2.1.0 (Dec 29, 2026), built
with the same ROCm 10.2, against Avalon 2.0.0 on our RX 7900 XT (Jan 1, 2027); each with its MTP draft, no expert skipped on either side, the same four
questions (new code in Python and C++, prose in English and French), up to 512 tokens, greedy, engine's clock, mean of 2 servers:

| | new code, Avalon | new code, Strata-rdna3 | prose, Avalon | prose, Strata-rdna3 | prefill, Avalon | prefill, Strata-rdna3 |
|---|---|---|---|---|---|---|
| short prompt | **139 t/s** | 91 t/s | **100 t/s** | 70 t/s |  |  |
| after 30k | **136 t/s** | 83 t/s | **96 t/s** | 70 t/s | **3,447** | 2,935 |
| after 131k | **113 t/s** | 73 t/s | **90 t/s** | 69 t/s | **3,336** | 2,810 |
| after 250k | **110 t/s** | 77 t/s | **86 t/s** | 63 t/s | **3,011** | 2,290 |

Strata-rdna3 serves ISTA's IQ3_S model, the one our experts come from, with its own single-card settings (7 CPU workers, as its engine advises
here, and 768 MiB of VRAM kept free). It is tuned on an RX 7900 XTX 24 GB with a Ryzen 9 9950X3D2 and DDR5, where its authors measure 110 t/s in prose and 143 in
code at 32k: both engines depend on the CPU and the RAM for the experts the card does not hold.

### NVIDIA (CUDA)

The same code builds and runs with CUDA. [Qwen4](#qwen4-35b-a3b) and [Muse Glimmer](#muse-glimmer-15-30b) have their own NVIDIA kernels, measured below.
Qwen3.8-Flash-Next runs there too, without those kernels yet; its speed on NVIDIA was not measured again for version 2.

**RTX 3090 24 GB** (rented, 390 W power limit, January 1, 2027), DFlash2 drafts (Glimmer: our conversion of Meta's drafter), greedy, new code and prose, client's clock, one pass:

| Qwen4-35B-A3B | HQ IQ5_K | HQ IQ5_K, first token | KF4 | KF4, first token |
|---|---|---|---|---|
| new code | 401 t/s | 0.04 s | **452 t/s** | 0.03 s |
| English prose | 283 t/s | 0.04 s | **296 t/s** | 0.03 s |
| French prose | 275 t/s | 0.04 s | **286 t/s** | 0.03 s |
| refactoring, after 8k | 330 t/s | 0.7 s | **351 t/s** | 0.6 s |
| prose, after 11k | 323 t/s | 1.0 s | 323 t/s | 0.9 s |
| refactoring, after 32k | 323 t/s | 3.2 s | **329 t/s** | 2.8 s |
| prose, after 35k | 289 t/s | 3.4 s | **321 t/s** | 3.0 s |
| refactoring, after 98k | 305 t/s | 10.0 s | **325 t/s** | 8.9 s |
| prose, after 110k | 271 t/s | 11.2 s | **293 t/s** | 10.0 s |
| prose, after 240k | 267 t/s | 25.6 s | **323 t/s** | 22.8 s |
| prose, after 588k | 222 t/s | 69.5 s | **283 t/s** | 63.0 s |

| Muse Glimmer 1.5 30B | Q4_K | first token |
|---|---|---|
| new code | 411 t/s | 0.05 s |
| English prose | 136 t/s | 0.05 s |
| French prose | 126 t/s | 0.05 s |
| refactoring, after 14k | 245 t/s | 3.6 s |
| prose, after 17k | 187 t/s | 4.2 s |
| refactoring, after 39k | 261 t/s | 10.4 s |
| prose, after 44k | 165 t/s | 11.8 s |
| refactoring, after 75k | 206 t/s | 21.5 s |
| prose, after 81k | 151 t/s | 23.6 s |
| prose, after 225k | 138 t/s | 82.4 s |
| prose, after 483k | 106 t/s | 251 s |
| prose, after 927k | 94 t/s | 718 s |

With a short prompt, over 32 answers of seven kinds (code, JSON then YAML, agent tool calls, maths, conversation, English and French prose), the average (all
the tokens divided by all the time) is 342 t/s with Qwen4 HQ IQ5_K, 363 with KF4 and 237 with Glimmer.

After a long prompt, "refactoring" is a question on source code (sum it up, then rewrite its main function, not a fix that returns most of the file unchanged; most of Qwen4's answer is the summary), "prose" a letter or a
discussion, in English. "After 32k" means after a prompt of 32,000 tokens. From ~225k on, only prose was asked.

The code of these tables is the one version 2.0.0 was cleaned up from. Both were then run on a second RTX 3090, limited to 285 W: same speed (means
within 0.5% at equal drafts accepted, Qwen4 HQ IQ5_K and Glimmer). Qwen4 is about 8 – 10% slower under that lower limit than at 390 W.

### Reported by users (not verified here)

Numbers posted by people running Avalon on their own machines, with the conditions they gave; their protocols differ
from the tables above.

| machine | what they measured |
|---|---|
| **Radeon AI PRO R9700 32 GB** (RDNA4, gfx1201), an older 6-core Xeon, 64 GB RAM, Linux | 262k context, MTP: Avalon **86.6 t/s** (85 – 93), prefill 4k / 16k / 32k 1,522 / 1,906 / 1,803 t/s; Strata on the same machine 31.0 t/s (UD-IQ4_XS; 33.8 with IQ3), prefill 988 / 1,837 / 1,872 t/s |
| **RX 7900 XTX 24 GB**, Ryzen 9 5900X, PCIe 4.0 (X570), 64 GB DDR4-3200, Linux | 131k context, `-ub 19072`, `GGML_SCHED_PREFETCH_EXPERTS=6`: prefill 2,024 – 2,043 t/s, generation 112.9 – 122.8 t/s (median 116.5); a later version with `--moe-cache-cpu-overlap 2`: prefill 2,113 – 2,130 t/s |
| **RX 7900 XTX 24 GB**, Ryzen 7 5800X3D, 64 GB RAM, **Windows 11** ([ppkrol's port](https://github.com/ppkrol/Avalon_windows)) | 32k context, MTP, the file cache warm: 83.6 – 92.2 t/s; the first requests after a start are slower while the 64 GB fill |
| **Radeon Pro W7800 48 GB** (RDNA3, 70 CUs) | one card 58 t/s without MTP, 87 with; two cards (all experts in VRAM) 46 and 70: compute-bound once the experts no longer come from RAM, not tuned for it |
| **RX 6800 XT 16 GB** (RDNA2, gfx1030), Ryzen 9 5950X, PCIe 4.0 (B550), 128 GB DDR4-3000, Linux | 262k context, adaptive MTP, no ngram, `-ub 4096`, with #64 and #65; generation over 163 requests replayed from two agent sessions (opencode, Rust code review): median 74 t/s at 16k – 32k, 65 at 32k – 64k, 60 at 64k – 96k, 59 at 96k – 128k, 57 at 128k – 160k; one synthetic 235k-token prompt (numbered lines): prefill 1,230 t/s, then generation 76 t/s (prefill 313 t/s without #64); a third session (Godot project with screenshots, 273 requests, 1 GiB fixed cache reserve): median 53 t/s at 128k – 160k, 50 at 160k – 192k, 52 at 192k – 224k |

The R9700 row is the first one on RDNA4: Strata's own R9700 figures come from its maintainers' machine (DDR5, PCIe 5.0,
125 – 251 GB of RAM), a different desk from this Xeon.

## Quality

Speed does not come from a smaller model. Perplexity, 8 × 4,096 tokens of external texts (*War and Peace*, *Les
Misérables*, SQLite and CPython sources; lower is better):

| quantization | English | French | code |
|---|---|---|---|
| Unsloth UD-Q4_K_XL (104 GB) | 1.316 | 3.581 | 1.325 |
| Unsloth UD-IQ4_XS | 1.401 | 3.841 | 1.343 |
| **Avalon IQ3_KS hybrid (the model above)** | **1.443** | **3.857** | **1.331** |
| ISTA GSQ-RCO IQ3_S (served by Strata above) | 1.469 | 3.932 | 1.338 |
| AtomicChat AD-4.27bpw | 1.509 | 4.073 | 1.347 |
| ISTA GSQ-RCO IQ3_XXS | 1.596 | 4.294 | 1.364 |

The hybrid keeps ISTA's experts and requantizes the up/gate tensors of 27 layers from the original BF16 weights with an
importance matrix: it beats the IQ3_S model Strata runs on all three texts and comes close to Unsloth's UD-IQ4_XS. The
KV cache in q8_0 / q4_0 adds 0.016 of KL divergence over f16 at 32 – 64k of context (same English text, measured on an
earlier quantization of the model). The MTP draft head agrees with the model on 80.7% of the positions of a fixed text (teacher-forced); in greedy
generation its acceptance follows the text: 0.55 – 0.65 on prose, up to ~0.95 on code or copied passages.

GSM8K (the first 200 problems of the test set, greedy, 4,096 tokens at most): **Avalon 196 / 200 (98.0%), Strata 196 /
200 (98.0%)** on ISTA's IQ3_S.

## What makes it fast

- **GPU expert cache** (from buun-llama-cpp), grown with the VRAM nobody else uses: compute buffers are lent to the
  cache between phases, the end of the KV cache past the current context too, and the reserve outside the cache is
  calculated (400 MiB).
- **Hosted MoE**: the GPU keeps each MoE block, computes the cached experts while the CPU computes the missing ones,
  and moves one or two missing experts to the GPU when that finishes sooner (all inside the HIP graph).
- **Expert prefetch** during prefill on 4 slots borrowed from the cache, cached experts read in place.
- **A RAM cache of experts** of Avalon's own instead of the page cache ([above](#the-ram-cache-of-experts)): all the
  experts loaded with O_DIRECT when they fit, else an arena of registered slots (buun's idea of a RAM tier), part of it
  lent to the prefill.
- **Sparse attention (QSA) for long contexts**: masks built on the GPU, gathered cells for generation, split kept
  across speculative steps.
- **MTP speculative decoding** with a small draft head (cut LM head over 65k frequent tokens) that shares the main
  model's expert cache, its length chosen token by token (up to 4) from the draft's confidence and the step's cost.
- Fused GPU kernels for generation (a linear-attention layer went from 53 to 39 launches), AVX2 kernels for the experts on the CPU, IQ3_K / IQ3_KS types.

## Install (one command)

```bash
curl -fsSL https://raw.githubusercontent.com/freriadoc/Avalon/main/install.sh | bash
```

The installer checks the machine (Linux, AVX2; for AMD, ROCm 10.x or 7.x and an RDNA3 GPU, or RDNA4: reported working on a Radeon AI PRO
R9700, or RDNA2: reported working on an RX 6800 XT, both not measured here; for NVIDIA, the CUDA toolkit, 12.8 or
later; 16 GB of RAM or more, 20 to 98 GiB of disk), builds
`llama-server` for the detected GPU, asks which model to install, downloads it with its draft (resumable), verifies
every file against its SHA-256 on Hugging Face and installs an `avalon-server` launcher in `~/.local/bin` with the
command of [Run](#run). `avalon-server` starts the model installed last; each also gets its own launcher:

| `AVALON_MODEL` | model | files | card |
|---|---|---|---|
| `qwen3.8` (default) | **Qwen3.8-Flash-Next**, the reference | ~89 GiB | AMD or NVIDIA, 20 GB |
| `qwen4` | **[Qwen4-35B-A3B](#qwen4-35b-a3b)** HQ IQ5_K (5.1 bits per expert weight on average), with ggml-org's MTP head; measured with 64 GB of RAM | ~39 GiB | AMD or NVIDIA, 20 GB |
| `qwen4-kf4` | the same in KF4: faster | ~35 GiB | NVIDIA only, RTX 30 or later, 24 GB |
| `glimmer` | **[Muse Glimmer 1.5 30B](#muse-glimmer-15-30b)**, with Meta's DFlash2 drafter, text only | ~17 GiB | AMD or NVIDIA, 20 GB |

Other settings (environment): `AVALON_BACKEND=rocm` or `cuda` (found by default), `CUDA_HOME`, `CUDA_ARCHS`, `AVALON_DIR`, `MODEL_DIR`, `BIN_DIR`,
`AMDGPU_TARGETS`, `SKIP_MODEL=1` (build only), `FORCE=1`, `AVALON_TUNE=1` (below), `AVALON_DRAFT_VOCAB`, `AVALON_HC_BF16=1` ([Qwen4](#qwen4-35b-a3b)),
`AVALON_HRX=0` or `1` (below); see the top of `install.sh`.

MTP draft vocabulary: the draft proposes only the tokens of a list, its LM head cut to them at load
(`--spec-draft-vocab`, FR-Spec), so a smaller list makes each draft step faster. The installer asks which languages the
answers will be in: `auto` (the default: the computer's languages at each start), `en-fr` (English, code, French),
`cjk` (English, code, Chinese, Japanese, Korean), `latin` (English, code, German, Spanish, French, Polish...), `fr`,
`cyrillic`, `arabic`, `en` or `full` (every token). `auto` follows Strata's rule, except that English, French and no
locale take `en-fr`. `AVALON_DRAFT_VOCAB=<list>` overrides it at install and at each start. `en-fr` is drluoto's
FR-Spec list with Strata's French tokens, the others are Strata's ([data/draft-vocab](data/draft-vocab/README.md)).
Qwen3.8-Flash-Next with `en-fr`, against its former MTP head (drluoto's list alone): English equal, French +11 %.

Kernel memory settings: the experts fill most of the RAM and are registered with the GPU driver; when the kernel
compacts memory it moves their pages and the driver stops the GPU until it has remapped them (steps of 0.5 - 2.5 s).
The installer checks four settings and prints them when they are missing; `AVALON_TUNE=1` writes them once to
`/etc/sysctl.d/99-avalon-mem.conf` (sudo): `vm.compaction_proactiveness = 0`, `vm.watermark_boost_factor = 0`,
`vm.watermark_scale_factor = 30`, `vm.compact_unevictable_allowed = 0`. The launcher also runs the server in a systemd
scope that never swaps (no root needed). Measured here with the first three: no GPU stall over 10 servers at 64, 32 and
16 GB. The server also locks its experts in RAM (`mlock`), which needs an unlimited memlock limit (`ulimit -l`; the
installer prints how to lift it): with the fourth setting the kernel's compaction then never moves them (first 19k prompt:
0.8 - 1.2 s of stalls in 2 servers of 3 unlocked, none locked; `GGML_CUDA_MOE_MLOCK=0` leaves them unlocked). Then:

```bash
avalon-server          # OpenAI-compatible API on http://127.0.0.1:8080; extra arguments go to llama-server
```

**HRX runtime (the default on RDNA3 and RDNA4, Linux).** [HRX](https://github.com/ROCm/hrx-system) is AMD's HIP runtime in development: faster,
but still experimental (not an official ROCm component). The installer asks for it or ROCm's, and takes HRX without an answer (`AVALON_HRX=0`: ROCm's).
It downloads our build of it (the branch
[`avalon-1222`](https://github.com/freriadoc/hrx-system/tree/avalon-1222): HRX upstream of 15 Dec., the prompt ring's
copies on the SDMA copy engine, on a queue of their own, and HRX's graph pull requests
[#3864](https://github.com/ROCm/hrx-system/pull/3864) and [#3865](https://github.com/ROCm/hrx-system/pull/3865), not yet
merged upstream; glibc 2.27 or later, SHA-256 checked) and the launcher preloads it
in place of ROCm's `libamdhip64.so.7`; `AVALON_HRX=0 avalon-server` goes back to ROCm's for one start. Measured on an RX
7900 XT with version 2.0.0 (January 2), at equal drafts accepted: generation about 10 % faster with Qwen4-35B-A3B, 3 to 5 % with Muse Glimmer, 3 to 7 %
with Qwen3.8-Flash-Next (about equal with MTP from 131k tokens); long prompts 1 to 4 % slower. Under HRX, sampling runs on the card by default
(`-no-bs` turns it off). Measured on a gfx1100 only, and not available on RDNA2; the DFlash2 GPU drafter (`LLAMA_DFLASH_PACK`) is off under HRX (the
ggml drafter runs instead). Our report and prototype motivated HRX's per-device queue policy
([ROCm/hrx-system#3778](https://github.com/ROCm/hrx-system/pull/3778): "The queue footprint reported in #3695 and
@freriadoc's prototype in #3731 motivated the per-device resource policy").

## Build (Linux, ROCm)

By hand, without the installer. Tested on gfx1100 (RX 7900 XT / XTX) with **ROCm 10.2.0** (recommended) and 7.2.4.
On the RX 7900 XT (Nov 24, 256k context, MTP): prefill at 32k / 131k 3,225 / 3,330 t/s against 2,888 / 3,112 with
7.2.4 (the first servers, alternated, the card cool; over an hour of servers in a row the card heats and 131k drops to
2,740 – 3,290 t/s); the same generation speed (replay at a fixed text, 8 runs each); no crash
or hang in 14 servers and 24 replays.

ROCm 10.2 needs no root: AMD's archive unpacked anywhere (gfx110X is RDNA3; RDNA4 takes `gfx120X-all`, RDNA2 `gfx103X-all`), the Linux
kernel's own `amdgpu` driver is enough.

```bash
mkdir -p ~/rocm-10.2 && curl -fL https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx110X-all-10.2.0.tar.gz \
  | tar -xz -C ~/rocm-10.2
export ROCM_PATH=~/rocm-10.2      # or /opt/rocm for a ROCm 7.x installed with amdgpu-install

git clone https://github.com/freriadoc/Avalon && cd Avalon
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DCMAKE_C_COMPILER=$ROCM_PATH/bin/amdclang -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/amdclang++ \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++ -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include"
cmake --build build -j$(nproc) --target llama-server
```

`-isystem` puts this ROCm's HIP headers first: where a distribution also ships HIP's headers in `/usr/include/hip`
(Ubuntu 26.04), the compiler would otherwise take those and fail (`__ocml_exp10_f32` undeclared). The binary finds
ROCm's libraries by its own path, nothing to set when running it.

### Build (Linux, CUDA)

Tested with CUDA 12.4 on an RTX 4090 (`89`; set your GPU's architecture). The installer does it too ([above](#install-one-command)).

```bash
git clone https://github.com/freriadoc/Avalon && cd Avalon
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target llama-server
```

## Run

```bash
hf download freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF --local-dir Qwen3.8-Flash-Next-Avalon-GGUF
cd Qwen3.8-Flash-Next-Avalon-GGUF
../Avalon/build/bin/llama-server -m Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf \
  -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 \
  -md MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf --spec-type ngram-simple,draft-mtp \
  -ubd 256 -ctkd q8_0 -ctvd q8_0
```

Nothing else to set: `--fit` (on by default) places the dense weights on the GPU and the experts in RAM, the expert
cache takes the rest of the VRAM, and the cache is prefilled from `moe-cache-ranking.bin` next to the model.
`-ub 32768` is a ceiling: each prompt runs in the largest ubatch the expert cache can lend VRAM for (about 20,500
tokens with 4 GiB less VRAM, 4,800 with 8 GiB less). On the RX 7900 XT it gives 11 – 20% more prefill than `-ub 9536`
(3,080 / 3,016 t/s at 32k / 131k, ROCm 7.2.4).
`--parallel 1` matters: other slots would keep their part of the KV cache.
The MTP draft's length is chosen token by token, up to `--spec-draft-n-max` (4 by default): a draft token is kept while
its chance of acceptance pays for its verification, the chance from the draft's confidence and the request's acceptance
so far, the cost from the step's clock and the experts it runs on the CPU. Against 2 fixed drafts, on replays of ten
kinds of text (Spec-Bench's six, essays in English and French, a code rewrite, a code edit): +5.2% on average, the worst
−0.2%; +4 – 6% on the server's short answers. `LLAMA_MTP_ADAPT=0` drafts `--spec-draft-n-max` tokens every step, as
before (2 was the advice).
Images: a vision projector (Unsloth's for Qwen3.8, ggml-org's Q8_0 for Qwen4), downloaded by the installer and loaded by
`avalon-server`, see [docs/vision.md](docs/vision.md).
On NVIDIA, backend sampling is on by default: the target's argmax runs on the GPU instead of over 248k logits on the
CPU, 6% faster on the RTX 4090 (neutral on the RX 7900 XT, where it stays off; `-bs` / `-no-bs` force it).

### With Lemonade (untested)

[Lemonade](https://github.com/lemonade-sdk/lemonade) can run Avalon's `llama-server` in place of its own ROCm build:
start `lemond` with `LEMONADE_LLAMACPP_ROCM_BIN=/path/to/Avalon/build/bin/llama-server` (for the systemd service, in
its environment), list the model where it is with `lemonade config set extra_models_dir=/path/to/models` (the 33 parts
are one model; `lemonade list` gives its name), and give it Avalon's settings in `recipe_options.json`: `"ctx_size":
262144`, `"llamacpp_backend": "rocm"` and `"llamacpp_args": "-b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 -md
/path/to/models/Qwen3.8-Flash-Next-Avalon-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf --spec-type
ngram-simple,draft-mtp -ubd 256 -ctkd q8_0 -ctvd q8_0"`. Lemonade adds the model, the context, the port,
`--jinja` and `--parallel 1` itself and no `-ngl`, so `--fit` keeps placing the model. Not tried yet: if you do, please
open an issue with what worked or not.

### Two GPUs: the pipeline stages

With two GPUs visible, Avalon runs the model as a **two-stage pipeline by default**: start it as usual, no flag needed.

- **The layers are split** between the GPUs (23 / 25 of the 48 layers by default; `-ts` moves the boundary). Each GPU
  has its own layers, its own part of the KV cache and recurrent states, its own expert cache and its own thread.
- **The prompt is pipelined.** The first GPU works on the next chunk of the prompt while the second finishes the
  current one, and each GPU streams the experts of its own layers through its own PCIe link, so both links are used.
  With two stages, a whole prompt goes through in one call (the batch is raised to the context size).
- **Generation** runs both stages in turn; only the hidden state of the tokens crosses from one GPU to the other.
- **MTP** works as with one GPU: the draft takes the target's rows chunk by chunk on the device.

Measured on 2 x RTX A4000 with MTP, against a plain layer split of the same model:

| | plain layer split | pipeline stages |
|---|---|---|
| prefill, 19k prompt | 1,190 t/s | 1,669 – 1,680 t/s |
| prefill, 60k prompt | 1,079 t/s | 1,761 t/s |
| prefill, 120k prompt | 1,027 t/s | 1,598 t/s |
| generation | reference | about 2% faster |

It was also tuned on 2 x RTX 5060 Ti.

**Two AMD GPUs: reported by users, not verified here.** The stages run on 2 x RX 7900 XTX at about 90 t/s
([#55](https://github.com/freriadoc/Avalon/issues/55)), but the server can abort with `ROCm error: invalid argument` in `ggml_cuda_cpy`, about once in 200
requests on 2 x RX 7900 XT ([#204](https://github.com/freriadoc/Avalon/issues/204), open). `LLAMA_GRAPH_REUSE_DISABLE=1` avoided it there (none in 683
requests), for about 30 % lower generation speed. If you have two AMD cards, please open
an issue with the server log (`-lv 4`), your GPUs, how they are connected (x16 / x16, x16 / x8, x8 / x8...) and your
prompt and generation speed.

Options:
- `LLAMA_STAGES=0`: no pipeline (to compare with a plain layer split, or with one card).
- `LLAMA_STAGES_FULL_UBATCH_FROM=N` (off by default): a prompt of N tokens or more runs each stage at the whole ubatch
  instead of half of it, which copies fewer expert bytes per token where the PCIe link is the limit.
- `GGML_MOE_CACHE_LAYER_DEVICE=1` with `LLAMA_STAGES=0`, experimental: the second GPU only adds **expert cache**; the
  dense weights, the KV and the prefill stay on the first GPU.

More than two GPUs is untested.

## Qwen4-35B-A3B

Qwen4-35B-A3B (256 experts, 40 layers) came out on Dec 4, 2026, and three users had it running on Avalon the
same day, each on their own card: [ParadiceNZ](https://github.com/ParadiceNZ) (RX 7800 XT, Windows),
[bilboquet](https://github.com/bilboquet) (RX 6800 XT) and [Mariomarquezt](https://github.com/Mariomarquezt)
(RX 7900 XTX); they compared their ports and picked the best parts of each in
[#93](https://github.com/freriadoc/Avalon/issues/93). Five of ParadiceNZ's fixes are merged (#94 – #98): the QSA
attention for a GQA ratio of 8 (Qwen4's ran on the CPU), the hosted MoE wait, no shared-expert fusion for experts in
host memory, the exit after a draft model that failed to load, and a card left without cache memory. `main` now loads
the stock GGUFs with their [#100](https://github.com/freriadoc/Avalon/pull/100) (ParadiceNZ's split of the merged
tensors at load, bilboquet's `qwen4` pre-tokenizer) and has three more expert types from
ik_llama.cpp (IQ4_K, IQ5_K, IQ6_K) with FP16 prompt kernels at Qwen4's shape. Our own quantization (experts IQ4_K /
IQ5_K, IQ5_K / IQ6_K on the edge layers) is closer to BF16 than Strata's Balanced package on Strata's own test (top-1
92.39 % against 91.71 %, KL 0.062 against 0.068, table below):
[freriadoc/Qwen4-35B-A3B-Avalon-GGUF](https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF), installed by
`AVALON_MODEL=qwen4` (or the installer's question). Thank you, ParadiceNZ, bilboquet and Mariomarquezt.

**Quality of the December GGUF.** It was a hybrid 5-bit mix (5.09 bits per expert weight): gate / up IQ4_K + down IQ5_K in layers
4 – 33, gate / up IQ5_K + down IQ6_K in the first 4 and last 6 layers; attention, SSM and the shared expert in Q8_0
(some tensors BF16), the per-layer embedding table in Q5_1. Against the BF16 model on Strata's `quant_quality` set
(5 × 1,000 tokens: code, docs, English, multilingual, agent):

| quant | bits / expert weight | top-1 agreement | mean KL | KL p99 |
|---|---|---|---|---|
| **Avalon hybrid 5-bit** | 5.09 | **92.39 %** | **0.0621** | **1.03** |
| Strata Balanced | 4.85 | 91.71 % | 0.0676 | 1.15 |
| Unsloth UD-Q4_K_XL | 5.32 | 91.27 % | 0.0723 | 1.31 |
| ggml-org Q4_K | 4.50 | 90.67 % | 0.0917 | 1.57 |

**HQ IQ5_K, by GPTQ (Dec 31), the GGUF the installer now downloads** (called IQ4_K until January 2, the same weights): 5.10 bits per
expert weight on average, 53 % of them in IQ5_K, 43 % in IQ4_K, 3 % in IQ6_K. The routed experts, rounded by GPTQ from the BF16 weights: gate / up
IQ5_K + down IQ6_K in layers 0 – 3, all three IQ5_K in layers 4 – 13, gate / up IQ4_K + down IQ5_K in layers 14 – 39. Against BF16 on
40 texts × 1,000 tokens, RX 7900 XT:

| quant | top-1 agreement | mean KL |
|---|---|---|
| **Avalon HQ IQ5_K** | **91.39 %** | **0.0985** |
| Unsloth UD-Q4_K_XL | 90.58 % | 0.1182 |
| Strata Balanced | 89.85 % | 0.1261 |

These 40 texts are harder than the 5 above: compare values inside one table only. No task test and no long-context measure yet.

**Hyper-connection FFN weights in Q8_0 (Dec 14).** The published GGUF had its 120 `hc_ffn_*` tensors in BF16 (the
attention side's are Q8_0); they are now Q8_0 too, read at every token by every layer:
[bilboquet](https://github.com/bilboquet) and [valantur](https://github.com/valantur) measured it in
[#148](https://github.com/freriadoc/Avalon/issues/148): decode step −2.4 to −4.8 % on an RX 6800 XT, generation +3.0 to +5.7 % on an RX 7800 XT; −1.5 % of step on our RX 7900 XT.
The cost, against BF16 with the experts on the CPU (deterministic): mean KL +0.0027 (0.0591 → 0.0618 on 23 × 1,000
tokens, 0.0660 → 0.0687 on Strata's set), top-1 −0.2 point, KL p99 unchanged. `AVALON_HC_BF16=1` at install takes the
BF16 ones (`hc-bf16/` in the repository), whose experts are still the December ones, without GPTQ. Thank you, bilboquet and valantur.

**Language fix (option).** Qwen4 sometimes drifts into Chinese characters when it answers in another language.
[LPFchan's LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (Apache 2.0, 18 MB, on the LM
head only) corrects it; the installer downloads it (`SKIP_LANGFIX=1` skips it) and `AVALON_LANGFIX=1 avalon-server`
loads it (`AVALON_LANGFIX=0.5` for half its strength). Measured here: answers with Han characters outside Japanese,
7 of 18 → 1 of 18 (7 languages, 3 seeds); on the quality set above, perplexity +0.9 % (+3.4 % on its docs part,
−0.3 % on its multilingual part), so it stays off by default; generation 1.5 % slower over three answers (its text differs). Thank you, LPFchan.

**Speed, Avalon 2.0.0** (Jan 1, 2027), our HQ IQ5_K GGUF, greedy, client's clock, mean of 2 servers; code to write, English and French
prose, then questions after a long prompt:

| RX 7900 XT 20 GB, MTP 4 drafts | new code | prose, English | prose, French | after ~32k, refactoring / prose | after ~100k, refactoring / prose | after ~240k, prose |
|---|---|---|---|---|---|---|
| 2.0.0, HRX runtime | **291 t/s** | **224 t/s** | **230 t/s** | **262 / 245 t/s** | **263 / 236 t/s** | **234 t/s** |
| 2.0.0, ROCm 10.2 | 268 t/s | 200 t/s | 205 t/s | 237 / 227 t/s | 237 / 205 t/s | 213 t/s |
| before (Dec 30), ROCm 10.2 | 216 t/s | 160 t/s | 165 t/s | 194 / 185 t/s | 196 / 176 t/s | 180 t/s |

After a long prompt, "refactoring" is a question on source code (sum it up, then rewrite its main function, not a fix that returns most of the file unchanged; most of Qwen4's answer is the summary), "prose" a letter or a
discussion, in English. "After 32k" means after a prompt of 32,000 tokens. From ~225k on, only prose was asked.

First token of a ~240k prompt: 38.8 s, as before (~6,200 t/s). Peak VRAM 19.8 GiB.

On an RTX 3090, 222 to 401 t/s: see [NVIDIA](#nvidia-cuda).

**Speed in December** (other GGUF, other prompts), ggml-org's MTP head (Q8_0) with `--spec-draft-n-max 2` (the installer uses 4 since Dec 14, #162), greedy, 512
tokens after the prompt, no prompt cache, medians of 3 runs, one server per run:

| machine | | short chat | 19k | 32k | 65k | 131k | 250k |
|---|---|---|---|---|---|---|---|
| **RX 7900 XT 20 GB**, Ryzen 7 3800XT, DDR4-3200, PCIe 3.0, ROCm 10.2, `-ub 32768` (Dec 7) | generation | 136.9 t/s | 149.7 t/s | 149.2 t/s | — | 135.4 t/s | 127.7 t/s |
| | prefill | — | 6,227 t/s | 6,183 t/s | — | 6,028 t/s | 5,820 t/s |
| **RTX 4070 12 GB** (rented), EPYC 7F52, PCIe 4.0, CUDA 12.8, `-ub 16384` (Dec 7) | generation | 109.6 t/s | 119.8 t/s | 118.3 t/s | 112.2 t/s | 108.1 t/s | 94.5 t/s |
| | prefill | — | 3,947 t/s | 4,031 t/s | 3,923 t/s | 3,753 t/s | 3,489 t/s |

Best single values: 151.4 t/s generation and 6,258 t/s prefill on the 7900 XT; 120.4 t/s and 4,031 t/s on the 4070
(peak VRAM 11.0 GiB, 262k context). On the 12 GB card, `-ub 32768` does not load yet (the load-time reservation
takes the full ubatch's compute buffer): use `-ub 16384`.

Same RTX 4070, against [Strata](https://github.com/Niko1221/Strata) 0.2.28 from its main branch at `209be8e` (strata-q4-lite engine 0.1.75.1) with its Balanced package (its MTP
draft on with 2 tokens, same prompts, one run; Strata has no `ignore_eos`, so a few of its answers stop before 512
tokens):

| | short chat | 19k | 32k | 65k | 131k | 250k |
|---|---|---|---|---|---|---|
| Avalon generation | **109.6 t/s** | **119.8 t/s** | **118.3 t/s** | **112.2 t/s** | **108.1 t/s** | **94.5 t/s** |
| Strata Balanced generation | 28.8 t/s | 36.5 t/s | 33.9 t/s | 31.6 t/s | 34.9 t/s | 32.3 t/s |
| Avalon prefill | — | **3,947 t/s** | **4,031 t/s** | **3,923 t/s** | **3,753 t/s** | **3,489 t/s** |
| Strata Balanced prefill | — | 480 t/s | 466 t/s | 448 t/s | 427 t/s | 394 t/s |

A 250k-token prompt takes 72 s with Avalon, 10.6 min with Strata Balanced.

## Muse Glimmer 1.5 30B

A dense model: everything is on the card, with its DFlash2 draft. RX 7900 XT 20 GB, default options, temperature 0, server's clock:

| RX 7900 XT | new code | prose, English | prose, French | after 14k, refactoring / prose | after 32k, refactoring / prose | after 80k, refactoring / prose |
|---|---|---|---|---|---|---|
| ROCm 10.2, t/s | 208 | 107 | 90 | 293 / 92 | 265 / 87 | 233 / 71 |
| HRX runtime, t/s | 246 | 115 | 95 | 338 / 91 | 275 / 93 | 272 / 72 |

HRX itself makes each step 3 to 5 % shorter; the rest of the difference in code comes from a different text, with more drafts accepted.

The speed follows the text: the more of its drafts are accepted (2.5 to 9 tokens at a time here), the faster, so code is well ahead of prose.

On an RTX 3090, 106 to 411 t/s, and 94 t/s after a 927k-token prompt: see [NVIDIA](#nvidia-cuda).

Each step checks a tree of drafts: up to 15 on the RX 7900 XT, 23 on the RTX 3090. The full-attention layers keep their KV cache in the
4-bit format the model was trained with: 4.2 KB a token instead of 13.3.

## Limits

- **Three models.** Avalon is tuned for Qwen3.8-Flash-Next, Qwen4-35B-A3B and Muse Glimmer 1.5; the GGUF files above use types and a
  layout stock llama.cpp does not have. Other models run as in llama.cpp, without the expert cache work.
- **GPUs measured.** One AMD GPU (RDNA3; RDNA4 and RDNA2 by users) and pairs of NVIDIA GPUs with the pipeline stages (see
  above). Two AMD GPUs can crash
  ([#204](https://github.com/freriadoc/Avalon/issues/204), with a workaround); more than two GPUs: untested.
- **Tuned on RDNA3 with ROCm 7.2 and 10.2, and on Ampere (RTX 3090) for Qwen4 and Glimmer.** Qwen3.8-Flash-Next on NVIDIA
  does not use the new NVIDIA kernels yet.
  RDNA4 runs ([reported](#reported-by-users-not-verified-here) on an R9700) and so does RDNA2 (reported on an RX 6800 XT),
  not measured here; the chunked prompt GDN kernel is RDNA3-only.
- **Windows:** ported by [ppkrol](https://github.com/ppkrol/Avalon_windows) (HIP SDK 7.2, measured on a 7900 XTX, see
  [above](#reported-by-users-not-verified-here)) and merged here; a Windows installer is being tested.
- **Base:** llama.cpp master up to Oct 31, 2026 (merged that day, a few commits left out for speed or overlap).

## Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and the ggml authors: the base.
- [buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp) (spiritbuun): Avalon started as a branch of buun and
  is built on its GPU expert cache and LFU admission; buun's expert heat profile recorded the shipped
  `moe-cache-ranking.bin`, and the expert arena in RAM follows buun's RAM tier of hot experts. Thank you.
- [thecodacus](https://github.com/thecodacus): the expert prefetch.
- [ParadiceNZ](https://github.com/ParadiceNZ), [bilboquet](https://github.com/bilboquet) and
  [Mariomarquezt](https://github.com/Mariomarquezt): Qwen4-35B-A3B on Avalon the day it came out, and its first fixes
  ([#93](https://github.com/freriadoc/Avalon/issues/93), #94 – #98).
- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (Iwan Kawrakow): the IQ3_K and IQ3_KS types, the shared
  MTP head support.
- [Strata](https://github.com/Niko1221/Strata) (Niko1221): the expert ranking format, the preload idea, and the MTP
  draft vocabularies by language with their choice by the computer's languages (`data/draft-vocab`, MIT).
- [drluoto / Vitronia](https://github.com/drluoto/llama.cpp/tree/frspec-qwen4exp-strix): the FR-Spec token frequency
  map and list behind `data/draft-vocab/en-fr.bin` (MIT).
- [Unsloth](https://huggingface.co/unsloth): the MTP head we requantized.
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [AtomicChat](https://huggingface.co/AtomicChat),
  [drluoto / Vitronia](https://huggingface.co/drluoto): the quantizations and the FR-Spec token list our GGUF files are
  built from.
- [Qwen](https://huggingface.co/Qwen): the model.
- [QEngine](https://github.com/bpx03/QEngine) (bpx03, Krzysztof Jagus, MIT, `licenses/LICENSE-qengine`): the form of many of the
  NVIDIA kernels of Qwen4 and Muse Glimmer (hyper-connections and products in tiles, attention, the drafts' selection).
- [Citron](https://github.com/kazuho/citron) (Kazuho Oku, MIT, `licenses/LICENSE-citron`): the MoE block in 4 kernels.
- [Basalt](https://github.com/jesdga95/basalt) and its Ampere port (MIT, `licenses/LICENSE-basalt`): prompt kernels on NVIDIA.
- [Radiance](https://codeberg.org/1beb/radiance) (StillDeadcode and the Radiance contributors, Apache 2.0, `licenses/LICENSE-radiance`): linear attention in chunks of 64 tokens on RDNA3.
- The contributors since December 5: ParadiceNZ, bilboquet, ninjaltd, ppkrol, mkumas, chaples55, friendsfan, zspitzer, howdya, dsilvagh,
  jheide44 and myklup.
- [HRX](https://github.com/ROCm/hrx-system) (AMD, Apache 2.0 with LLVM exceptions, `licenses/LICENSE-hrx`): the optional HIP
  runtime the installer proposes, built from our branch of it.

## License

MIT, as llama.cpp. The model files are under the Qwen Community License 1.0.
