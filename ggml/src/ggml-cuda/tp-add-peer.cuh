// ggml_tp_add_peer: the tensor-parallel exchange over mapped coherent host memory owned by the backend.
// dst[token, :] = self[token, :] + peer[token, :]; each rank writes its partial, publishes a per-row seq, spins on the
// peer's seq, then reads and adds. Seq parity holds because the engine runs the ranks' ubatches in lockstep.
#pragma once

#include "common.cuh"
#include "ggml-cuda.h"

void ggml_cuda_op_tp_add_peer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Tier 3.1 (GGML_TP_FUSE_K1=1): what a kernel needs to run a decode exchange itself. The fused form keeps the
// per-row protocol and the FP16 payload of the captured single-block exchange, so a rank that fuses and a rank
// that does not stay compatible.
struct ggml_cuda_tp_xargs {
    const float * self;   // the rank's partial [n_embd, n_tokens]
    float       * dst;    // the sum, written by the fused kernel
    uint32_t    * seq;
    void        * pay;
    uint32_t    * hdr;    // err, rank, row, mine, peer (the head of the exchange header)
    int           n_max;
    int           self_idx;
    unsigned long long wait_ticks;
};
// true (and the arguments) when this exchange would run as the captured FP16 single-block kernel, the only form
// that may be fused
bool ggml_cuda_tp_fusable(ggml_backend_cuda_context & ctx, const ggml_tensor * tp_node, ggml_cuda_tp_xargs * out);
