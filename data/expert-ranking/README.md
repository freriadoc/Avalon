# Expert rankings

Which experts the router asks for most, counted by Avalon on our own runs: the expert cache is filled from such a file at
start, hottest first, instead of learning them during the first requests.

| File | Model | Layers x experts |
|---|---|---|
| `qwen3.8-flash-next.bin` | Qwen3.8-Flash-Next (the MTP layer included) | 49 x 512 |
| `qwen4-35b-a3b.bin` | Qwen4-35B-A3B (the MTP layer included) | 41 x 256 |

To use one, copy it next to the model as `moe-cache-ranking.bin`, or name it: `GGML_CUDA_MOE_CACHE_PRELOAD=<file>`.

To add your own runs to one, work on a copy: `GGML_CUDA_MOE_CACHE_PROFILE_SAVE=<file>` adds the routed rows of a session to
the file when the server stops, and **a file made for another model is replaced**.

Format: Strata's (https://github.com/Niko1221/Strata, MIT), version 2: `STRP`, then version, layers, experts, slots, pairs
(uint32), then the pairs, hottest first: layer (uint16), expert (uint16), routed rows (uint32), little-endian.
