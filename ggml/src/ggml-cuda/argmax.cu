#include <algorithm>
#include <climits>
#include <cstdint>

#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
                const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

// a long row (a vocabulary's logits): one block reads 1 MB on one CU (~40 us for 248k columns on RDNA3); here
// ARGMAX_SPLIT blocks per row each reduce a slice, then a warp per row reduces their partial maxima. Ties go to the
// smaller column (the CPU's argmax).
#define ARGMAX_SPLIT 64

static __device__ __forceinline__ void argmax_pick(float & maxval, int & argmax, const float val, const int col) {
    if (val > maxval || (val == maxval && col < argmax)) {
        maxval = val;
        argmax = col;
    }
}

static __global__ void argmax_f32_split(const float * __restrict__ x, float * __restrict__ pval, int * __restrict__ pidx,
        const int64_t ncols) {
    const int64_t row = blockIdx.y;
    const int64_t per = (ncols + gridDim.x - 1) / gridDim.x;
    const int64_t c0 = blockIdx.x * per, c1 = min(ncols, c0 + per);
    const float * rowx = x + row * ncols;

    float maxval = -FLT_MAX;
    int   argmax = INT_MAX;
    for (int64_t col = c0 + threadIdx.x; col < c1; col += blockDim.x) {
        argmax_pick(maxval, argmax, rowx[col], (int) col);
    }
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        argmax_pick(maxval, argmax, __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE),
                    __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE));
    }
    __shared__ float smax[1024 / WARP_SIZE];
    __shared__ int   sidx[1024 / WARP_SIZE];
    const int lane_id = threadIdx.x % WARP_SIZE, warp_id = threadIdx.x / WARP_SIZE, n_warps = blockDim.x / WARP_SIZE;
    if (lane_id == 0) {
        smax[warp_id] = maxval;
        sidx[warp_id] = argmax;
    }
    __syncthreads();
    if (warp_id == 0) {
        maxval = lane_id < n_warps ? smax[lane_id] : -FLT_MAX;
        argmax = lane_id < n_warps ? sidx[lane_id] : INT_MAX;
#pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
            argmax_pick(maxval, argmax, __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE),
                        __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE));
        }
        if (lane_id == 0) {
            pval[row * gridDim.x + blockIdx.x] = maxval;
            pidx[row * gridDim.x + blockIdx.x] = argmax;
        }
    }
}

static __global__ void argmax_f32_merge(const float * __restrict__ pval, const int * __restrict__ pidx, int32_t * __restrict__ dst,
        const int nsplit) {
    const int64_t row = blockIdx.x;
    float maxval = -FLT_MAX;
    int   argmax = INT_MAX;
    for (int i = threadIdx.x; i < nsplit; i += WARP_SIZE) {
        argmax_pick(maxval, argmax, pval[row * nsplit + i], pidx[row * nsplit + i]);
    }
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        argmax_pick(maxval, argmax, __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE),
                    __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE));
    }
    if (threadIdx.x == 0) {
        dst[row] = argmax == INT_MAX ? -1 : argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    if (ne00 >= 32768 && nrows <= 65535) {
        ggml_cuda_pool_alloc<float> pval(ctx.pool(), nrows * ARGMAX_SPLIT);
        ggml_cuda_pool_alloc<int>   pidx(ctx.pool(), nrows * ARGMAX_SPLIT);
        argmax_f32_split<<<dim3(ARGMAX_SPLIT, nrows, 1), 256, 0, stream>>>(src0_d, pval.get(), pidx.get(), ne00);
        argmax_f32_merge<<<nrows, WARP_SIZE, 0, stream>>>(pval.get(), pidx.get(), dst_d, ARGMAX_SPLIT);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}

constexpr int SOFTCAP_ARGMAX_ROWS = GGML_CUDA_SOFTCAP_ROWS;
using softcap_argmax_dst = ggml_cuda_softcap_dst;

// WRITE: y too; without it, only the choice (nobody reads the capped logits)
template <bool WRITE> static __global__ void softcap_argmax_split(const float * x, float * y, float * __restrict__ pval, int * __restrict__ pidx, const int64_t ncols,
        const float s0, const float s1, const float cap) {
    const int64_t row = blockIdx.y;
    const int64_t per = (ncols + gridDim.x - 1) / gridDim.x;
    const int64_t c0 = blockIdx.x * per, c1 = min(ncols, c0 + per);
    float maxval = -FLT_MAX;
    int   argmax = INT_MAX;
    for (int64_t col = c0 + threadIdx.x; col < c1; col += blockDim.x) {
        const float v = tanhf(s1 * (s0 * x[row * ncols + col])) * cap;
        if (WRITE) y[row * ncols + col] = v;
        argmax_pick(maxval, argmax, v, (int) col);
    }
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        argmax_pick(maxval, argmax, __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE),
                    __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE));
    }
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;   // a partial result a warp, merged by the next kernel
    if (lane == 0) {
        const int64_t at = (row * gridDim.x + blockIdx.x) * (blockDim.x / WARP_SIZE) + warp;
        pval[at] = maxval;
        pidx[at] = argmax;
    }
}

static __global__ void softcap_argmax_merge(const float * __restrict__ pval, const int * __restrict__ pidx, const softcap_argmax_dst dst, const int nsplit) {
    const int64_t row = blockIdx.x;
    float maxval = -FLT_MAX;
    int   argmax = INT_MAX;
    for (int i = threadIdx.x; i < nsplit; i += WARP_SIZE) {
        argmax_pick(maxval, argmax, pval[row * nsplit + i], pidx[row * nsplit + i]);
    }
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        argmax_pick(maxval, argmax, __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE),
                    __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE));
    }
    if (threadIdx.x == 0 && dst.p[row] != nullptr) {
        *dst.p[row] = argmax == INT_MAX ? -1 : argmax;
    }
}

ggml_cuda_softcap_info ggml_cuda_softcap_match(const ggml_cgraph * cgraph, int i) {
    ggml_cuda_softcap_info r;
    static const bool on = !getenv("GGML_CUDA_SOFTCAP_ARGMAX") || atoi(getenv("GGML_CUDA_SOFTCAP_ARGMAX")) != 0;
    if (!on || !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { i + 3 }) ||
            ggml_get_unary_op(cgraph->nodes[i + 2]) != GGML_UNARY_OP_TANH) {
        return r;
    }
    const ggml_tensor * n0 = cgraph->nodes[i], * n1 = cgraph->nodes[i + 1], * y = cgraph->nodes[i + 3], * x = n0->src[0];
    const int64_t ncols = y->ne[0], nrows = ggml_nrows(y);
    if (n1->src[0] != n0 || cgraph->nodes[i + 2]->src[0] != n1 || y->src[0] != cgraph->nodes[i + 2] || x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(y) || nrows > SOFTCAP_ARGMAX_ROWS || ncols < 32768 ||
            ggml_get_op_params_f32(n0, 1) != 0.0f || ggml_get_op_params_f32(n1, 1) != 0.0f || ggml_get_op_params_f32(y, 1) != 0.0f) {
        return r;
    }
    const char * xd = (const char *) x->data, * yd = (const char *) y->data;
    if (xd != yd && xd < yd + ggml_nbytes(y) && yd < xd + ggml_nbytes(x)) {
        return r;
    }
    softcap_argmax_dst & dst = r.dst;
    int last = 0;
    for (int j = i + 4; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE) {
            continue;
        }
        if (n->op == GGML_OP_DRAW && last == 0 && n->src[0] == y) {
            r.draw = n;
            last = j;
            break;
        }
        if (n->op != GGML_OP_ARGMAX) {
            break;
        }
        const ggml_tensor * s = n->src[0];
        const int64_t off = (const char *) s->data - yd, nb = ncols * sizeof(float);
        if ((s->view_src != y && s != y) || off < 0 || off % nb != 0 || off / nb >= nrows || s->ne[0] != ncols || ggml_nrows(s) != 1 || dst.p[off / nb] != nullptr) {
            break;
        }
        dst.p[off / nb] = (int32_t *) n->data;
        last = j;
    }
    if (last == 0) {
        return r;
    }
    // the graph says that its samplers read each row's best token only (llm_graph_context::build_sampling), no node behind reads the logits: 19 MB a step of 24 rows not written
    static const bool skip = !getenv("GGML_CUDA_SOFTCAP_SKIP") || atoi(getenv("GGML_CUDA_SOFTCAP_SKIP")) != 0;
    const int32_t best = ((const int32_t *) y->op_params)[4];   // how many of a row's best tokens they read, 0: any
    bool write = !skip || (r.draw ? best <= 0 : best != 1);
    for (int j = last + 1; j < cgraph->n_nodes && !write; ++j) {
        if (!(cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;   // the chains of rows that this step does not have
        }
        for (int s = 0; s < GGML_MAX_SRC && !write; ++s) {
            const ggml_tensor * t = cgraph->nodes[j]->src[s];
            write = t != nullptr && (t == y || t->view_src == y);
        }
    }
    r.covered = last - i; r.nrows = (int) nrows; r.write = write;
    r.s0 = ggml_get_op_params_f32(n0, 0); r.s1 = ggml_get_op_params_f32(n1, 0); r.cap = ggml_get_op_params_f32(y, 0);
    return r;
}

int ggml_cuda_softcap_argmax(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_cuda_softcap_info m = ggml_cuda_softcap_match(cgraph, i);
    if (m.covered == 0 || m.draw != nullptr) {
        return 0;
    }
    const ggml_tensor * y = cgraph->nodes[i + 3];
    const float * xd = (const float *) cgraph->nodes[i]->src[0]->data;
    const int64_t ncols = y->ne[0], nrows = m.nrows;
    const bool write = m.write;
    cudaStream_t stream = ctx.stream();
    const int parts = ARGMAX_SPLIT * (256 / WARP_SIZE);
    ggml_cuda_pool_alloc<float> pval(ctx.pool(), nrows * parts);
    ggml_cuda_pool_alloc<int>   pidx(ctx.pool(), nrows * parts);
    static bool told = false;
    if (!told && nrows > 1) {
        told = true;
        GGML_LOG_DEBUG("%s: %d rows, best rows read %d, logits written %d\n", __func__, (int) nrows, ((const int32_t *) y->op_params)[4], write);
    }
    (write ? softcap_argmax_split<true> : softcap_argmax_split<false>)<<<dim3(ARGMAX_SPLIT, nrows, 1), 256, 0, stream>>>(xd, (float *) y->data, pval.get(), pidx.get(), ncols,
            m.s0, m.s1, m.cap);
    softcap_argmax_merge<<<nrows, WARP_SIZE, 0, stream>>>(pval.get(), pidx.get(), m.dst, parts);
    CUDA_CHECK(cudaGetLastError());
    return m.covered;
}
