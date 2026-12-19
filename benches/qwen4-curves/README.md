# Qwen4-35B-A3B: prefill and generation curves, 256 to 192K tokens (19 Dec. 2026)

The prompts and the request script behind the four charts of the 19 Dec. comparison. The engines compared are Avalon,
Citron, Strata and the Strata-RDNA3 fork, on one RX 7900 XT 20 GB, with a Ryzen 7 3800XT, 64 GB of DDR4-3200, PCIe 3.0
x16 and Linux.

## Prompts

`prompts/` holds two texts at eight lengths each: 256, 1024, 4096, 16384, 32768, 65024, 131072 and 196608 tokens.

| File | Text |
|---|---|
| `english-<n>` | Prose: Darwin, *On the Origin of Species* (Project Gutenberg, public domain), from Strata's frozen long-context prompts (MIT). The question asks for the central argument, the evidence and the objections it anticipates. |
| `codegen-<n>` | Code generation: excerpts of llama.cpp's `gguf-py` (MIT), then a request for a complete `gguf_inspect.py` CLI with tests. |

Each length comes in two forms:

- **`.txt`**: the user message, for a chat API.
- **`.prompt`**: the same message inside Qwen4's chat template, for a raw-completion endpoint or a CLI. It has a system
  line « Reasoning effort is set to off » and ends with `<think></think>`, so thinking is off.

## Protocol

- **Requests.** 256 tokens, greedy, EOS ignored, no prompt cache and no conversation cache. The rates are those the
  engine reports.
- **Order.** A warm-up request at 4K, then two full passes over every length and both texts, all on one server. Each
  point is the median of the two passes.
- **Script.**
  ```
  ./request.py completion <port> prompts/codegen-16384.prompt   # llama.cpp /completion (Avalon)
  ./request.py chat <port> prompts/codegen-16384.txt            # /v1/chat/completions (Strata and the fork, thinking off)
  ```

## Settings used

**Avalon**

Common to every run:
```
llama-server -m <model> -c 262144 -b 32768 -fa on -ctk q8_0 -ctv q8_0 --jinja --parallel 1 --cache-ram 0
```
The runs also set `GGML_CUDA_QSA_ATTN=3 GGML_CUDA_MOE4=1 GGML_CUDA_MOE_TAIL_SKIP=0`: the defaults on AMD cards since
the build that published these curves.

The models:

| Model | Generation setting | Prefill setting |
|---|---|---|
| ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (experts packed by `install.sh`) | `-ub 4096 --moe-cache off`: all experts on the card | `-ub 32768`, expert cache on |
| `freriadoc/Qwen4-35B-A3B-Avalon-GGUF` (IQ4K, the 5 Dec. file, `hc_ffn_*` in BF16) | `-ub 4096`, expert cache on | `-ub 32768`, expert cache on |

The drafters:

- **DFlash2**:
  ```
  -md Qwen4-35B-A3B-DFlash2-Q8_0-FR65k.gguf --spec-type draft-dflash --spec-draft-n-max 7 -ngld 99 -ubd 256
  ```
  The variable-length rule used ISTA's calibration for both models (`LLAMA_DFLASH_CAL_FILE=dflash2-cal/ista-iq3_xxs.cal`,
  `LLAMA_DFLASH_G=7.07,7.92,8.77,9.66,10.41,11.58,12.73,13.69`), now the default for Qwen4-35B-A3B: no variable
  needed. The hybrid's own table (`dflash2-cal/avalon-hybrid-iq4k.cal`, `LLAMA_DFLASH_G=9.53,10.80,12.07,13.38,14.41,
  15.57,16.72,17.83`) served no better (code 262.1 against 262.4 t/s, prose 175.2 against 177.1, mean over all lengths).
- **MTP**:
  ```
  -md mtp-Qwen4-35B-A3B-shared-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 4 -ubd 1024 --spec-draft-vocab data/draft-vocab/en-fr.bin -ctkd q8_0 -ctvd q8_0
  ```

The Avalon numbers come from the HRX runtime (`AVALON_HRX=1` in the installer) and the build of `main` that published
these curves (its MoE block of a few tokens in 4 kernels, the QSA attention in place and the DFlash2 calibration are the
defaults there).

**Citron** (`1dae5ce`):
```
citron-bench dflash --model <ISTA IQ3_XXS, unpacked> --draft <its Qwen4 DFlash2 drafter, Q8_0> --prompt prompts/<text>-<n>.prompt --context-size 262144 --limit 256
```

**Strata** (`main` `eb6613fa6`, engine 0.1.84 `hip-rx7900`)
- Pack: Compact, with the run config its installer writes for this card:
  ```
  --expert-cache auto --kv-grow --prefill 4096 --kv int8 --spec 2 --ple-io direct
  ```
  plus `--max-context 262144 --conversation-cache-mib 0`.
- Strata offers MTP only for Qwen4 on AMD.

**Strata-RDNA3 fork** (`08c164c`, ROCm 10.2)
- Model: Unsloth `UD-Q4_K_M`, in its trunk40 pack, with `docs/qwen4/strata-qwen4-best-1gpu.json`:
  ```
  --expert-cache auto --prefill 8192 --max-context 262144 --kv int8 --vram-reserve-mib 512 --kv-grow --conversation-cache-mib 0
  ```
- DFlash2 pack in Q8_0.
