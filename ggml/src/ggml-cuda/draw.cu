#include "draw.cuh"
#include <algorithm>
#include <vector>

// Every row's token in one launch, a block of 512 threads a row, where the samplers' chain takes some forty small nodes a row (Glimmer, 3090,
// 24 rows: 2.6 ms a step more than the greedy choice; this one 81 us). The search of the k best by the largest logit of every 64 tokens is after
// QEngine's k_sample (MIT license, bpx03; src/models/glimmer/kernels/sample.cuh, licenses/LICENSE-qengine). The rule is the chain's.

constexpr int DR_TH = 512, DR_GRP = 64, DR_GROUPS = 4096, DR_CAND = 1024, DR_K = 128, DR_BINS = 512;   // up to 262,144 tokens; bins of 1/16
struct draw_par {
    int   k;
    float top_p, min_p, temp;
};

static __device__ __forceinline__ bool draw_before(const float x, const int i, const float y, const int j) {   // (x, i) ranks before (y, j)
    return x > y || (x == y && i < j);
}

// the rule on a row's k best values, by one thread
static __device__ __forceinline__ void draw_rule(const float * kv, const int k, const draw_par & q, const float u, const int * ids, float * lo, float * pr, int * out) {
    // k values: one thread, as the chain's nodes have it (top-p keeps the token that reaches p; min-p before the temperature)
    float p[DR_K], s = 0;
    const float m0 = kv[0];
    int keep = k;
    if (q.top_p < 1.0f) {
        for (int i = 0; i < k; i++) {
            p[i] = expf(kv[i] - m0);
            s += p[i];
        }
        float a = 0;
        int c = 0;
        for (; c < k; c++) {
            a += p[c]/s;
            if (!(q.top_p - a > 0)) {
                break;
            }
        }
        keep = min(k, c + 1);
    }
    if (q.min_p > 0.0f) {
        const float th = m0 + logf(q.min_p);
        int c = 0;
        while (c < keep && kv[c] - th > 0) {
            c++;
        }
        keep = max(1, c);
    }
    s = 0;
    for (int i = 0; i < keep; i++) {
        p[i] = expf((kv[i] - m0)/q.temp);
        s += p[i];
    }
    float a = 0;
    int t = 0;
    bool got = false;
    for (int i = 0; i < k; i++) {
        const float x = i < keep ? p[i]/s : 0.0f;
        a += x;
        if (!got && x > 0) {
            t = i;   // (the last one with a probability, if the sum ends below the draw)
            got = a - u > 0;
        }
        lo[i] = i < keep ? kv[i]/q.temp : -INFINITY;
        pr[i] = x;
    }
    *out = ids[t];
}

// out: the rows' tokens | their k candidates, best first | those' logits by the temperature, -inf: cut | their probabilities
static __global__ void __launch_bounds__(DR_TH) k_draw(const float * __restrict__ z, const float * __restrict__ u, const int ncols, const int nrows, const draw_par q, int * __restrict__ out) {
    __shared__ float gm[DR_GROUPS], cv[DR_CAND], sv[DR_TH/32], kv[DR_K];
    __shared__ int ci[DR_CAND], hist[DR_BINS], si[DR_TH/32], n, cut;
    __shared__ uint16_t near_[DR_GROUPS];
    const int tid = threadIdx.x, row = blockIdx.x, ng = (ncols + DR_GRP - 1)/DR_GRP, k = q.k;
    const float * v = z + (size_t) row*ncols;
    int   * ids = out + nrows + (size_t) row*k;
    float * lo  = (float *) out + nrows + (size_t) (nrows + row)*k, * pr = lo + (size_t) nrows*k;

    // the largest logit of every group, and of the row
    float top = -INFINITY;
    for (int g = tid; g < ng; g += DR_TH) {
        float x = -INFINITY;
        if ((g + 1)*DR_GRP <= ncols && ((uintptr_t) v & 15) == 0) {
#pragma unroll
            for (int i = 0; i < DR_GRP/4; i++) {
                const float4 f = ((const float4 *) (v + (size_t) g*DR_GRP))[i];
                x = fmaxf(x, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w)));
            }
        } else {
            for (int i = g*DR_GRP; i < min(ncols, (g + 1)*DR_GRP); i++) {
                x = fmaxf(x, v[i]);
            }
        }
        gm[g] = x;
        top = fmaxf(top, x);
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, s, WARP_SIZE));
    }
    if ((tid & 31) == 0) {
        sv[tid >> 5] = top;
    }
    if (tid < DR_BINS) {
        hist[tid] = 0;
    }
    if (tid == 0) {
        n = cut = 0;
    }
    __syncthreads();
    top = -INFINITY;
#pragma unroll
    for (int i = 0; i < DR_TH/32; i++) {
        top = fmaxf(top, sv[i]);
    }
    __syncthreads();
    // the distance within which k groups have their best: k tokens at least lie there, the k best among them. Fewer groups than k with a
    // logit there (a head that wrote its best rows only): every token that has one
    for (int g = tid; g < ng; g += DR_TH) {
        const float d = (top - gm[g])*16.0f;
        if (d < DR_BINS) {
            atomicAdd(hist + (int) d, 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int c = 0, b = 0;
        for (; b < DR_BINS; b++) {
            c += hist[b];
            if (c >= k) {
                break;
            }
        }
        cut = b;
    }
    __syncthreads();
    const float lim = cut < DR_BINS ? top - (cut + 1)/16.0f - 1e-3f : -FLT_MAX;
    for (int g = tid; g < ng; g += DR_TH) {
        if (gm[g] >= lim) {
            near_[atomicAdd(&n, 1)] = (uint16_t) g;
        }
    }
    if (tid < k) {
        kv[tid] = -INFINITY;
        ids[tid] = tid;   // (a row with fewer than k logits)
    }
    __syncthreads();
    const int nn = n;
    __syncthreads();
    if (tid == 0) {
        n = 0;
    }
    __syncthreads();
    for (int e = tid; e < nn*DR_GRP; e += DR_TH) {
        const int i = near_[e/DR_GRP]*DR_GRP + e%DR_GRP;
        if (i < ncols && v[i] >= lim) {
            const int p = atomicAdd(&n, 1);
            if (p < DR_CAND) {
                cv[p] = v[i];
                ci[p] = i;
            }
        }
    }
    __syncthreads();
    const int m = n;
    __syncthreads();
    if (m <= DR_CAND) {
        for (int e = tid; e < m; e += DR_TH) {
            int r = 0;
            for (int j = 0; j < m && r < k; j++) {
                r += draw_before(cv[j], ci[j], cv[e], ci[e]);
            }
            if (r < k) {
                kv[r] = cv[e];
                ids[r] = ci[e];
            }
        }
    } else {   // a flat row: its best tokens one after the other
        float pv = INFINITY;
        int   pi = -1;
        for (int r = 0; r < k; r++) {
            float x = -INFINITY;
            int   at = INT_MAX;
            for (int i = tid; i < ncols; i += DR_TH) {
                if (draw_before(pv, pi, v[i], i) && draw_before(v[i], i, x, at)) {
                    x = v[i];
                    at = i;
                }
            }
#pragma unroll
            for (int s = 16; s; s >>= 1) {
                const float y = __shfl_xor_sync(0xffffffffu, x, s, WARP_SIZE);
                const int   j = __shfl_xor_sync(0xffffffffu, at, s, WARP_SIZE);
                if (draw_before(y, j, x, at)) {
                    x = y;
                    at = j;
                }
            }
            if ((tid & 31) == 0) {
                sv[tid >> 5] = x;
                si[tid >> 5] = at;
            }
            __syncthreads();
            for (int i = 0; i < DR_TH/32; i++) {
                if (draw_before(sv[i], si[i], x, at)) {
                    x = sv[i];
                    at = si[i];
                }
            }
            __syncthreads();
            pv = x;
            pi = at;
            if (tid == 0) {
                kv[r] = x;
                ids[r] = at;
            }
        }
    }
    __syncthreads();
    if (tid != 0) {
        return;
    }
    draw_rule(kv, k, q, u[row], ids, lo, pr, out + row);
}

bool ggml_cuda_draw_supported(const ggml_tensor * op) {
    const ggml_tensor * z = op->src[0], * u = op->src[1];
    const int k = ggml_get_op_params_i32(op, 0);
    return z->type == GGML_TYPE_F32 && u->type == GGML_TYPE_F32 && ggml_is_contiguous(z) && ggml_is_contiguous(u) &&
        k >= 1 && k <= DR_K && z->ne[0] >= k && z->ne[0] <= (int64_t) DR_GROUPS*DR_GRP;
}

void ggml_cuda_op_draw(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * z = dst->src[0];
    const draw_par q = { ggml_get_op_params_i32(dst, 0), ggml_get_op_params_f32(dst, 1), ggml_get_op_params_f32(dst, 2), ggml_get_op_params_f32(dst, 3) };
    const int nrows = (int) ggml_nrows(z);
    k_draw<<<nrows, DR_TH, 0, ctx.stream()>>>((const float *) z->data, (const float *) dst->src[1]->data, (int) z->ne[0], nrows, q, (int *) dst->data);
    CUDA_CHECK(cudaGetLastError());
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// the same from lists of candidates (the rows a screen of the head kept, with their exact values): n rows from row0 on, ld a list
static __global__ void __launch_bounds__(DR_TH) k_draw_list(const int * __restrict__ list, const float * __restrict__ val, const int * __restrict__ count, const int ld,
        const float * __restrict__ u, const int row0, const int nrows, const draw_par q, int * __restrict__ out) {
    __shared__ float cv[DR_CAND], kv[DR_K];
    __shared__ int   ci[DR_CAND];
    const int tid = threadIdx.x, b = blockIdx.x, row = row0 + b, k = q.k, m = min(count[b], DR_CAND);
    int   * ids = out + nrows + (size_t) row*k;
    float * lo  = (float *) out + nrows + (size_t) (nrows + row)*k, * pr = lo + (size_t) nrows*k;
    for (int e = tid; e < m; e += DR_TH) {
        cv[e] = val[(size_t) b*ld + e];
        ci[e] = list[(size_t) b*ld + e];
    }
    if (tid < k) {
        kv[tid]  = -INFINITY;
        ids[tid] = tid;
    }
    __syncthreads();
    for (int e = tid; e < m; e += DR_TH) {
        int r = 0;
        for (int j = 0; j < m && r < k; j++) {
            r += draw_before(cv[j], ci[j], cv[e], ci[e]);
        }
        if (r < k) {
            kv[r]  = cv[e];
            ids[r] = ci[e];
        }
    }
    __syncthreads();
    if (tid == 0) {
        draw_rule(kv, k, q, u[row], ids, lo, pr, out + row);
    }
}

static draw_par draw_params(const ggml_tensor * d) {
    return { ggml_get_op_params_i32(d, 0), ggml_get_op_params_f32(d, 1), ggml_get_op_params_f32(d, 2), ggml_get_op_params_f32(d, 3) };
}

void ggml_cuda_draw_lists(const ggml_tensor * d, const int * list, const float * val, const int * count, const int ld, const int n, const int row0, cudaStream_t stream) {
    k_draw_list<<<n, DR_TH, 0, stream>>>(list, val, count, ld, (const float *) d->src[1]->data, row0, (int) ggml_nrows(d->src[0]), draw_params(d), (int *) d->data);
}

static __global__ void k_softcap_in_place(float * z, const int64_t n, const float s0, const float s1, const float cap) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        z[i] = tanhf(s1*(s0*z[i]))*cap;
    }
}

void ggml_cuda_draw_check(ggml_backend_cuda_context & ctx, const ggml_tensor * d, float * z, const float s0, const float s1, const float cap) {
    const int     k = ggml_get_op_params_i32(d, 0), n = (int) ggml_nrows(d->src[0]), N = (int) d->src[0]->ne[0];
    const size_t  words = (size_t) n*(1 + 3*(size_t) k);
    cudaStream_t  stream = ctx.stream();
    ggml_cuda_pool_alloc<int> full(ctx.pool(), words);
    if (cap != 0.0f) {
        k_softcap_in_place<<<4096, 256, 0, stream>>>(z, (int64_t) n*N, s0, s1, cap);
    }
    k_draw<<<n, DR_TH, 0, stream>>>(z, (const float *) d->src[1]->data, N, n, draw_params(d), full.get());
    std::vector<int> a(words), b(words);
    CUDA_CHECK(cudaMemcpyAsync(a.data(), full.get(), words*sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(b.data(), d->data,    words*sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    static int64_t rows = 0, other = 0, absent = 0, kept = 0, calls = 0;
    static double  mass = 0, worst = 0, diff = 0;
    for (int r = 0; r < n; r++) {
        const int   * ia = a.data() + n + (size_t) r*k,  * ib = b.data() + n + (size_t) r*k;
        const float * pa = (const float *) a.data() + n + (size_t) (2*n + r)*k, * pb = (const float *) b.data() + n + (size_t) (2*n + r)*k;
        double lost = 0;
        for (int i = 0; i < k && pa[i] > 0; i++) {
            int j = 0;
            while (j < k && !(ib[j] == ia[i] && pb[j] > 0)) {
                j++;
            }
            kept++;
            if (j == k) {
                absent++;
                lost += pa[i];
            } else {
                diff = std::max(diff, (double) fabsf(pa[i] - pb[j]));
            }
        }
        rows++;
        other += a[r] != b[r];
        mass  += lost;
        worst  = std::max(worst, lost);
    }
    if (++calls % 256 == 0) {
        GGML_LOG_WARN("draw check: %lld rows, %lld other tokens; %lld of %lld kept tokens absent, probability lost: mean %.3g, worst %.3g; largest difference %.3g\n",
            (long long) rows, (long long) other, (long long) absent, (long long) kept, mass/rows, worst, diff);
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
