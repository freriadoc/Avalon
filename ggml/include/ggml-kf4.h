#pragma once
// GGML_TYPE_KF4: whether a file's routed experts lie in the tiles of the CUDA kernels (the GGUF key avalon.kf4_tiles) and not in rows. Only NVIDIA cards from the RTX 30
// series on read tiles. GGML_KF4_FILE_TILES=1: a file in tiles without the key. Set by the loader, before the first graph
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_API bool ggml_kf4_tiles(void);
GGML_API void ggml_set_kf4_tiles(bool tiles);

#ifdef __cplusplus
}
#endif
