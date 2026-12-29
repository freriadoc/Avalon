#pragma once
// Blocks of one launch that wait for others of the same launch. The card hands the blocks out in order: a block may only wait for lower ones, so it
// never keeps out one it waits for. cnt: {blocks done, waiters gone}, set back to 0 by the last waiter. The wait and the signal are QEngine's
// (elc_wait, elc_signal: src/models/qfn/kernels/hc.cuh; MIT, Copyright (c) Krzysztof Jagus, licenses/LICENSE-qengine), who used them between kernels
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// this block is done with its writes
static __device__ __forceinline__ void block_signal(unsigned * cnt) {
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(cnt) : "memory");
    }
}
// for n blocks; n_wait blocks wait on this counter
static __device__ __forceinline__ void block_wait(unsigned * cnt, const unsigned n, const unsigned n_wait) {
    if (threadIdx.x == 0) {
        unsigned d;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(d) : "l"(cnt) : "memory");
        } while (d < n);
        if (atomicAdd(cnt + 1, 1u) == n_wait - 1) {
            cnt[0] = 0u;
            cnt[1] = 0u;
        }
    }
    __syncthreads();
}
// past the L1: what another block has just written
static __device__ __forceinline__ float ld_cg(const float * p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint4 ld_cg(const uint4 * p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// at a kernel's end: this block's slice of the next product's weights to the L2 (QEngine's tail_prefetch_l2, same file)
static __device__ __forceinline__ void block_prefetch(const char * pf, const size_t pfb, const unsigned b, const unsigned nb) {
    const size_t sl = ((pfb + nb - 1)/nb + 127)/128*128, b0 = sl*b, b1 = min(pfb, b0 + sl);
    for (size_t p = b0 + (size_t) threadIdx.x*128; p < b1; p += (size_t) blockDim.x*128) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(pf + p));
    }
}
static __device__ __forceinline__ void tail_prefetch(const char * pf, const size_t pfb) {
    if (pf) {
        block_prefetch(pf, pfb, blockIdx.y*gridDim.x + blockIdx.x, gridDim.x*gridDim.y);
    }
}
#endif
