#pragma once

// Offline placement of a graph's buffer blocks (ggml-alloc's reservation): every block's size and lifetime are known
// once the graph has been walked, so the blocks are placed in a set order (from the largest down, or one of ggml_alloc_plan's others), each at the lowest address free of
// the blocks already placed that are alive at the same time, never across a chunk boundary (a chunk is a backend
// buffer of its own, at most chunk_cap bytes). The walk-order placement it replaces decided each block on arrival,
// without the sizes to come: on qwen4exp's prefill graph 3 075 MiB for 2 666 live at most, and up to 4 180 MiB after
// changes that did not raise the live peak (two inputs fewer at the start of the graph). The greedy-by-size rule is
// the one of TFLite's and TVM's memory planners. Header-only, plain C, so that a standalone bench (tests/allocplan)
// runs the same code.

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// the placements that do not depend on each other run on threads of their own (GGML_ALLOC_PLAN_THREADS), not on Windows
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#define GGML_ALLOC_PLAN_PTHREADS 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_alloc_plan_block {
    size_t  size;   // bytes, a multiple of the alignment
    int64_t t0;     // allocated at this event
    int64_t t1;     // freed at this event (INT64_MAX: never)
    // result
    int     chunk;
    size_t  offset;
};

struct ggml_alloc_plan_iv {
    size_t lo, hi; // [lo, hi) in the plan's linear address space
};

// the rank of a block: its size, weighted by its life up to life_cap events (0: the size alone); cube: the size cubed,
// which ranks a large short-lived block before the smaller ones that outlive it (the products are exact in a double up
// to 2^53 and ordered beyond: equal ranks fall to the size, then to the tie)
static double ggml_alloc_plan_rank(const struct ggml_alloc_plan_block * x, int64_t life_cap, int cube) {
    const int64_t life = x->t1 - x->t0;
    const double  w    = (double) (life_cap <= 0 ? 1 : (life < life_cap ? (life > 0 ? life : 1) : life_cap));
    const double  s    = (double) x->size;
    return cube ? s*s*s*w : s*w;
}

struct ggml_alloc_plan_sort {
    const struct ggml_alloc_plan_block * blocks;
    int64_t life_cap;
    int     tie;   // blocks of the same rank and size: 0 the longer-lived, then the earlier; 1 the earlier; 2 the later
                   // + 4: the size cubed in the rank (ggml_alloc_plan_rank)
};

static int ggml_alloc_plan_cmp_size(const void * a, const void * b, void * sort_v) {
    const struct ggml_alloc_plan_sort * sort = (const struct ggml_alloc_plan_sort *) sort_v;
    const struct ggml_alloc_plan_block * x = &sort->blocks[*(const int *) a];
    const struct ggml_alloc_plan_block * y = &sort->blocks[*(const int *) b];
    const int cube = sort->tie & 4, tie = sort->tie & 3;
    const double rx = ggml_alloc_plan_rank(x, sort->life_cap, cube), ry = ggml_alloc_plan_rank(y, sort->life_cap, cube);
    if (rx != ry) {
        return rx > ry ? -1 : 1;
    }
    if (x->size != y->size) {
        return x->size > y->size ? -1 : 1;
    }
    if (tie == 1) {
        return x->t0 < y->t0 ? -1 : (x->t0 > y->t0 ? 1 : 0);
    }
    if (tie == 2) {
        return x->t0 > y->t0 ? -1 : (x->t0 < y->t0 ? 1 : 0);
    }
    // equal sizes: the longer-lived first, then the earlier
    const int64_t lx = x->t1 - x->t0, ly = y->t1 - y->t0;
    if (lx != ly) {
        return lx > ly ? -1 : 1;
    }
    return x->t0 < y->t0 ? -1 : (x->t0 > y->t0 ? 1 : 0);
}

static int ggml_alloc_plan_cmp_iv(const void * a, const void * b) {
    const struct ggml_alloc_plan_iv * x = (const struct ggml_alloc_plan_iv *) a;
    const struct ggml_alloc_plan_iv * y = (const struct ggml_alloc_plan_iv *) b;
    return x->lo < y->lo ? -1 : (x->lo > y->lo ? 1 : 0);
}

// the lowest start >= a at which size bytes stay inside one chunk of cap bytes
static size_t ggml_alloc_plan_chunk_fit(size_t a, size_t size, size_t cap) {
    if ((a % cap) + size > cap) {
        a = (a / cap + 1) * cap;
    }
    return a;
}

// a merge sort of the block indices keeps this header free of qsort_r, which differs between platforms
static void ggml_alloc_plan_sort_order(int * order, int n, const struct ggml_alloc_plan_block * blocks, int64_t life_cap, int tie) {
    struct ggml_alloc_plan_sort sort = { blocks, life_cap, tie };
    if (n < 2) {
        return;
    }
    int * tmp = (int *) malloc((size_t) n * sizeof(int));
    if (!tmp) {
        return;
    }
    for (int w = 1; w < n; w *= 2) {
        for (int lo = 0; lo < n; lo += 2*w) {
            const int mid = lo + w < n ? lo + w : n;
            const int hi  = lo + 2*w < n ? lo + 2*w : n;
            int i = lo, j = mid, k = lo;
            while (i < mid && j < hi) {
                tmp[k++] = ggml_alloc_plan_cmp_size(&order[j], &order[i], (void *) &sort) < 0 ? order[j++] : order[i++];
            }
            while (i < mid) tmp[k++] = order[i++];
            while (j < hi)  tmp[k++] = order[j++];
        }
        for (int i = 0; i < n; i++) {
            order[i] = tmp[i];
        }
    }
    free(tmp);
}

// Places the n blocks; chunk_cap is raised to the largest block when one exceeds it. Fills chunk_sizes[0..n_chunks)
// (each the end of its highest block) and returns n_chunks, or -1 when more than max_chunks would be needed or on an
// allocation failure (the caller keeps its own placement).
// the placed blocks are found by time: each is listed in the buckets of the time axis its life covers, and a block to
// place looks only at the buckets of its own life; the long-lived ones (more than GGML_ALLOC_PLAN_LONG buckets: the
// pipeline's copies, the graph's kept inputs) are in a list of their own, looked at by every block. Every list is kept
// sorted by address: a block's lists are walked together up to the first hole that fits, nothing is gathered or sorted
// per block. qwen4exp's prefill graph at 32768 tokens (8 674 blocks, 1 284 of them long-lived, ~600 alive with a block
// on average): 235 ms -> 30 ms, the same placement
struct ggml_alloc_plan_bucket {
    int * ids;
    int n, cap;
};

#define GGML_ALLOC_PLAN_BUCKETS 256
#define GGML_ALLOC_PLAN_LONG    32
#define GGML_ALLOC_PLAN_SEARCH  12   // placements a local search may try (ggml_alloc_plan_search)
#define GGML_ALLOC_PLAN_WALK    4    // buckets a block may span for its lists to be walked

static int ggml_alloc_plan_push(struct ggml_alloc_plan_bucket * bk, int id) {
    if (bk->n == bk->cap) {
        const int cap = bk->cap ? 2*bk->cap : 16;
        int * ids = (int *) realloc(bk->ids, (size_t) cap * sizeof(int));
        if (!ids) {
            return 0;
        }
        bk->ids = ids;
        bk->cap = cap;
    }
    bk->ids[bk->n++] = id;
    return 1;
}

// a block added to a list kept sorted by address, after the blocks of the same start. bsearch 0: the list shifted up
// one element at a time from its end (the reference); 1: the place found by a binary search (the first block that
// starts above this one) and the tail moved in one memmove, the same list. The linear shift was 91 % of the host
// samples of qwen4exp's prompt reservation (a full plan per ubatch of ~8.6k tokens, ~41 ms): O(n) indirect loads a
// push, over the list of every placed block and the per-bucket ones
static int ggml_alloc_plan_push_sorted(struct ggml_alloc_plan_bucket * bk, int id, const size_t * start, int bsearch) {
    if (!ggml_alloc_plan_push(bk, id)) {
        return 0;
    }
    int j = bk->n - 1;
    if (bsearch) {
        const size_t s = start[id];
        int lo = 0, hi = j;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (start[bk->ids[mid]] > s) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        memmove(&bk->ids[lo + 1], &bk->ids[lo], (size_t) (j - lo) * sizeof(int));
        j = lo;
    } else {
        for (; j > 0 && start[bk->ids[j - 1]] > start[id]; j--) {
            bk->ids[j] = bk->ids[j - 1];
        }
    }
    bk->ids[j] = id;
    return 1;
}

// GGML_ALLOC_PLAN_BSEARCH=1: the binary-search push (default: the linear shift). GGML_ALLOC_PLAN_BSEARCH_VERIFY=1:
// every ggml_alloc_plan_place also run with the other push on a copy, the blocks' placement, the chunks, the order
// and every list compared (ggml_alloc_plan_verify_take: the counts and the times of both, for ggml-alloc to log)
static int ggml_alloc_plan_bsearch_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char * e = getenv("GGML_ALLOC_PLAN_BSEARCH");
        mode = e && atoi(e) == 1;
    }
    return mode;
}

static int ggml_alloc_plan_bsearch_verify(void) {
    static int verify = -1;
    if (verify < 0) {
        const char * e = getenv("GGML_ALLOC_PLAN_BSEARCH_VERIFY");
        verify = e && atoi(e) == 1;
    }
    return verify;
}

// GGML_ALLOC_PLAN_THREADS=N (N >= 2, at most the online CPUs and GGML_ALLOC_PLAN_MAX_THREADS): the orders of
// ggml_alloc_plan_ex placed on N threads, each on copies of its own, and the moves of a round of ggml_alloc_plan_search
// too; the plan kept is the one of the serial path (0, unset, or no pthreads: serial). GGML_ALLOC_PLAN_THREADS_VERIFY=1:
// every ggml_alloc_plan_ex also run serially on copies and the two compared (ggml_alloc_plan_threads_acc). Read on the
// thread that plans, before any is started: the threads only read them
#define GGML_ALLOC_PLAN_MAX_THREADS 16

static int ggml_alloc_plan_threads(void) {
    static int threads = -1;
    if (threads < 0) {
        const char * e = getenv("GGML_ALLOC_PLAN_THREADS");
        int t = e ? atoi(e) : 0;
#ifdef GGML_ALLOC_PLAN_PTHREADS
        const long hw = sysconf(_SC_NPROCESSORS_ONLN);
        if (hw > 0 && t > hw) {
            t = (int) hw;
        }
        if (t > GGML_ALLOC_PLAN_MAX_THREADS) {
            t = GGML_ALLOC_PLAN_MAX_THREADS;
        }
#else
        t = 0;
#endif
        threads = t >= 2 ? t : 0;
    }
    return threads;
}

static int ggml_alloc_plan_threads_verify(void) {
    static int verify = -1;
    if (verify < 0) {
        const char * e = getenv("GGML_ALLOC_PLAN_THREADS_VERIFY");
        verify = e && atoi(e) == 1;
    }
    return verify;
}

struct ggml_alloc_plan_verify_stats {
    int    calls, mismatches;
    double new_ms, old_ms;
};

static struct ggml_alloc_plan_verify_stats ggml_alloc_plan_verify_acc;    // GGML_ALLOC_PLAN_BSEARCH_VERIFY
static struct ggml_alloc_plan_verify_stats ggml_alloc_plan_threads_acc;   // GGML_ALLOC_PLAN_THREADS_VERIFY: new the threads, old serial

// the counts since the last take, reset
static struct ggml_alloc_plan_verify_stats ggml_alloc_plan_verify_take(struct ggml_alloc_plan_verify_stats * acc) {
    const struct ggml_alloc_plan_verify_stats s = *acc;
    const struct ggml_alloc_plan_verify_stats zero = { 0, 0, 0.0, 0.0 };
    *acc = zero;
    return s;
}

// fn(ctx, task) for task 0..n_tasks-1 on up to `threads` threads, the calling one among them: thread w takes the tasks
// w, w + threads, ... (no shared counter: a task writes only what is its own). A thread that cannot be started has its
// tasks run on the calling thread; all have returned when this does
struct ggml_alloc_plan_stripe {
    void (*fn)(void * ctx, int task);
    void * ctx;
    int first, step, n_tasks;
};

static void ggml_alloc_plan_stripe_run(const struct ggml_alloc_plan_stripe * s) {
    for (int t = s->first; t < s->n_tasks; t += s->step) {
        s->fn(s->ctx, t);
    }
}

#ifdef GGML_ALLOC_PLAN_PTHREADS
static void * ggml_alloc_plan_stripe_main(void * s) {
    ggml_alloc_plan_stripe_run((const struct ggml_alloc_plan_stripe *) s);
    return NULL;
}
#endif

static void ggml_alloc_plan_run(void (*fn)(void * ctx, int task), void * ctx, int n_tasks, int threads) {
    int nt = threads < n_tasks ? threads : n_tasks;
    if (nt > GGML_ALLOC_PLAN_MAX_THREADS) {
        nt = GGML_ALLOC_PLAN_MAX_THREADS;
    }
    if (nt < 1) {
        return;
    }
    struct ggml_alloc_plan_stripe st[GGML_ALLOC_PLAN_MAX_THREADS];
    for (int w = 0; w < nt; w++) {
        st[w].fn = fn; st[w].ctx = ctx; st[w].first = w; st[w].step = nt; st[w].n_tasks = n_tasks;
    }
#ifdef GGML_ALLOC_PLAN_PTHREADS
    pthread_t th[GGML_ALLOC_PLAN_MAX_THREADS];
    int started[GGML_ALLOC_PLAN_MAX_THREADS];
    for (int w = 1; w < nt; w++) {
        started[w] = pthread_create(&th[w], NULL, ggml_alloc_plan_stripe_main, &st[w]) == 0;
    }
#endif
    ggml_alloc_plan_stripe_run(&st[0]);
    for (int w = 1; w < nt; w++) {
#ifdef GGML_ALLOC_PLAN_PTHREADS
        if (started[w]) {
            if (pthread_join(th[w], NULL) != 0) {
                abort();   // the thread may still write its tasks' results: nothing after this could be trusted
            }
            continue;
        }
#endif
        ggml_alloc_plan_stripe_run(&st[w]);
    }
}

static double ggml_alloc_plan_now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

// Places the n blocks; chunk_cap is raised to the largest block when one exceeds it. Fills chunk_sizes[0..n_chunks)
// (each the end of its highest block) and returns n_chunks, or -1 when more than max_chunks would be needed or on an
// allocation failure (the caller keeps its own placement).
// life_cap, tie: the order of placement, see ggml_alloc_plan_rank and ggml_alloc_plan_sort
// order_io: when given, the order itself (n block indices), or the place the sorted order is written to (non-NULL, not given)
// stop: gives up (-1) as soon as a block ends above this address (0: no bound)
// bsearch: the push of ggml_alloc_plan_push_sorted; lists_out (or NULL): the GGML_ALLOC_PLAN_BUCKETS + 2 lists (the
// buckets, the long-lived, every block) handed to the caller to compare and free, instead of freed
static int ggml_alloc_plan_place_impl(struct ggml_alloc_plan_block * blocks, int n, size_t chunk_cap, size_t * chunk_sizes, int max_chunks,
        int64_t life_cap, int tie, int * order_io, int given, size_t stop, int bsearch, struct ggml_alloc_plan_bucket ** lists_out) {
    size_t cap = chunk_cap;
    int64_t tmax = 1;
    for (int i = 0; i < n; i++) {
        if (blocks[i].size > cap) {
            cap = blocks[i].size;
        }
        if (blocks[i].t0 + 1 > tmax) {
            tmax = blocks[i].t0 + 1;
        }
        if (blocks[i].t1 != INT64_MAX && blocks[i].t1 > tmax) {
            tmax = blocks[i].t1;
        }
    }
    if (cap == 0) {
        cap = 1;
    }
    const int64_t width = (tmax + GGML_ALLOC_PLAN_BUCKETS - 1) / GGML_ALLOC_PLAN_BUCKETS;
    const int nn = n > 0 ? n : 1;
    int * order = (int *) malloc((size_t) nn * sizeof(int));
    int * stamp = (int *) malloc((size_t) nn * sizeof(int));
    size_t * start = (size_t *) malloc((size_t) nn * sizeof(size_t));
    struct ggml_alloc_plan_bucket * bks = (struct ggml_alloc_plan_bucket *) calloc(GGML_ALLOC_PLAN_BUCKETS + 2, sizeof(struct ggml_alloc_plan_bucket));
    int ok = order && stamp && start && bks;
    struct ggml_alloc_plan_bucket * longs = bks ? &bks[GGML_ALLOC_PLAN_BUCKETS] : NULL;
    struct ggml_alloc_plan_bucket * all   = bks ? &bks[GGML_ALLOC_PLAN_BUCKETS + 1] : NULL;
    int n_chunks = 0;
    if (ok) {
        for (int i = 0; i < n; i++) {
            order[i] = i;
            stamp[i] = -1;
        }
        if (given) {
            for (int i = 0; i < n; i++) {
                order[i] = order_io[i];
            }
        } else {
            ggml_alloc_plan_sort_order(order, n, blocks, life_cap, tie);
            for (int i = 0; order_io && i < n; i++) {
                order_io[i] = order[i];
            }
        }
        for (int c = 0; c < max_chunks; c++) {
            chunk_sizes[c] = 0;
        }
    }
    for (int k = 0; k < n && ok; k++) {
        const int id = order[k];
        struct ggml_alloc_plan_block * b = &blocks[id];
        const int64_t b_end = b->t1 == INT64_MAX ? tmax : b->t1;
        const int lo_bk = (int) (b->t0 / width);
        const int hi_bk = (int) ((b_end - 1) / width);
        // the placed blocks alive at the same time: those listed in this block's buckets and the long-lived ones. Every
        // list is kept sorted by address as the blocks are placed, and the lists are walked together in address order,
        // up to the first hole that fits: no list is gathered and sorted per block (in qwen4exp's prefill graph of
        // 32768 tokens a block has ~600 placed blocks alive with it and over a thousand long-lived ones, the copies of
        // the layers' inputs; gathering and sorting them for each of 8 674 blocks took 56 to 111 ms a ubatch)
        const int n_list = hi_bk - lo_bk + 2;
        int pos[GGML_ALLOC_PLAN_BUCKETS + 2];
        for (int l = 0; l < n_list; l++) {
            pos[l] = 0;
        }
        size_t a = 0;
        if (n_list > GGML_ALLOC_PLAN_WALK + 1) {
            // a block over many buckets (the long-lived ones above all, placed last: each is alive with nearly every
            // block): the list of every placed block, sorted by address, walked alone
            for (int q = 0; q < all->n; q++) {
                const int pid = all->ids[q];
                const struct ggml_alloc_plan_block * p = &blocks[pid];
                if (!(p->t0 < b->t1 && b->t0 < p->t1 && p->size > 0)) {
                    continue;
                }
                a = ggml_alloc_plan_chunk_fit(a, b->size, cap);
                if (start[pid] >= a + b->size) {
                    break;
                }
                if (start[pid] + p->size > a) {
                    a = start[pid] + p->size;
                }
            }
        } else
        for (;;) {
            // the lowest next block of the lists, alive with this one and not seen in another bucket
            int best = -1;
            size_t best_lo = 0;
            for (int l = 0; l < n_list; l++) {
                const struct ggml_alloc_plan_bucket * bk = l == n_list - 1 ? longs : &bks[lo_bk + l];
                while (pos[l] < bk->n) {
                    const int pid = bk->ids[pos[l]];
                    const struct ggml_alloc_plan_block * p = &blocks[pid];
                    if (stamp[pid] != k && p->t0 < b->t1 && b->t0 < p->t1 && p->size > 0) {
                        break;
                    }
                    pos[l]++;
                }
                if (pos[l] < bk->n && (best < 0 || start[bk->ids[pos[l]]] < best_lo)) {
                    best = l;
                    best_lo = start[bk->ids[pos[l]]];
                }
            }
            if (best < 0) {
                break;
            }
            const struct ggml_alloc_plan_bucket * bk = best == n_list - 1 ? longs : &bks[lo_bk + best];
            const int pid = bk->ids[pos[best]++];
            stamp[pid] = k;
            a = ggml_alloc_plan_chunk_fit(a, b->size, cap);
            if (best_lo >= a + b->size) {
                break;
            }
            if (best_lo + blocks[pid].size > a) {
                a = best_lo + blocks[pid].size;
            }
        }
        a = ggml_alloc_plan_chunk_fit(a, b->size, cap);
        start[id] = a;
        b->chunk  = (int) (a / cap);
        b->offset = a % cap;
        if (b->chunk >= max_chunks || (stop > 0 && a + b->size > stop)) {
            ok = 0;
            break;
        }
        if (b->chunk + 1 > n_chunks) {
            n_chunks = b->chunk + 1;
        }
        if (b->offset + b->size > chunk_sizes[b->chunk]) {
            chunk_sizes[b->chunk] = b->offset + b->size;
        }
        // list it where the next blocks will look, each list sorted by address
        ok = ggml_alloc_plan_push_sorted(all, id, start, bsearch);
        if (!ok) {
            break;
        }
        if (hi_bk - lo_bk + 1 > GGML_ALLOC_PLAN_LONG) {
            ok = ggml_alloc_plan_push_sorted(longs, id, start, bsearch);
        } else {
            for (int bi = lo_bk; bi <= hi_bk && ok; bi++) {
                ok = ggml_alloc_plan_push_sorted(&bks[bi], id, start, bsearch);
            }
        }
    }
    if (lists_out) {
        *lists_out = bks;
        bks = NULL;
    }
    if (bks) {
        for (int bi = 0; bi <= GGML_ALLOC_PLAN_BUCKETS + 1; bi++) {
            free(bks[bi].ids);
        }
    }
    free(order); free(stamp); free(start); free(bks);
    return ok ? n_chunks : -1;
}

static void ggml_alloc_plan_free_lists(struct ggml_alloc_plan_bucket * bks) {
    if (bks) {
        for (int bi = 0; bi <= GGML_ALLOC_PLAN_BUCKETS + 1; bi++) {
            free(bks[bi].ids);
        }
    }
    free(bks);
}

// ggml_alloc_plan_place_impl with the push of GGML_ALLOC_PLAN_BSEARCH; under GGML_ALLOC_PLAN_BSEARCH_VERIFY the other
// push too, on copies, and everything it produces compared (the result kept is the selected push's)
static int ggml_alloc_plan_place(struct ggml_alloc_plan_block * blocks, int n, size_t chunk_cap, size_t * chunk_sizes, int max_chunks,
        int64_t life_cap, int tie, int * order_io, int given, size_t stop) {
    const int bsearch = ggml_alloc_plan_bsearch_mode();
    if (!ggml_alloc_plan_bsearch_verify()) {
        return ggml_alloc_plan_place_impl(blocks, n, chunk_cap, chunk_sizes, max_chunks, life_cap, tie, order_io, given, stop, bsearch, NULL);
    }
    const int nn = n > 0 ? n : 1;
    struct ggml_alloc_plan_block * sb = (struct ggml_alloc_plan_block *) malloc((size_t) nn * sizeof(struct ggml_alloc_plan_block));
    size_t * sc = (size_t *) calloc((size_t) (max_chunks > 0 ? max_chunks : 1), sizeof(size_t));
    int * so = (int *) malloc((size_t) nn * sizeof(int));   // the other run's order: written when not given
    if (!sb || !sc || !so) {
        free(sb); free(sc); free(so);
        return ggml_alloc_plan_place_impl(blocks, n, chunk_cap, chunk_sizes, max_chunks, life_cap, tie, order_io, given, stop, bsearch, NULL);
    }
    memcpy(sb, blocks, (size_t) n * sizeof(struct ggml_alloc_plan_block));
    if (order_io) {
        memcpy(so, order_io, (size_t) n * sizeof(int));
    }
    struct ggml_alloc_plan_bucket * lists = NULL, * slists = NULL;
    const double t0 = ggml_alloc_plan_now_ms();
    const int nc  = ggml_alloc_plan_place_impl(blocks, n, chunk_cap, chunk_sizes, max_chunks, life_cap, tie, order_io, given, stop, bsearch, &lists);
    const double t1 = ggml_alloc_plan_now_ms();
    const int snc = ggml_alloc_plan_place_impl(sb, n, chunk_cap, sc, max_chunks, life_cap, tie, order_io ? so : NULL, given, stop, !bsearch, &slists);
    const double t2 = ggml_alloc_plan_now_ms();
    int same = nc == snc && (lists == NULL) == (slists == NULL);
    for (int c = 0; same && c < max_chunks; c++) {
        same = chunk_sizes[c] == sc[c];
    }
    for (int i = 0; same && i < n; i++) {
        same = blocks[i].chunk == sb[i].chunk && blocks[i].offset == sb[i].offset;
    }
    for (int i = 0; same && order_io && i < n; i++) {
        same = order_io[i] == so[i];
    }
    for (int bi = 0; same && lists && bi <= GGML_ALLOC_PLAN_BUCKETS + 1; bi++) {
        same = lists[bi].n == slists[bi].n && (lists[bi].n == 0 || memcmp(lists[bi].ids, slists[bi].ids, (size_t) lists[bi].n * sizeof(int)) == 0);
    }
    ggml_alloc_plan_verify_acc.calls++;
    ggml_alloc_plan_verify_acc.mismatches += !same;
    ggml_alloc_plan_verify_acc.new_ms += bsearch ? t1 - t0 : t2 - t1;
    ggml_alloc_plan_verify_acc.old_ms += bsearch ? t2 - t1 : t1 - t0;
    ggml_alloc_plan_free_lists(lists);
    ggml_alloc_plan_free_lists(slists);
    free(sb); free(sc); free(so);
    return nc;
}

static int ggml_alloc_plan_order(struct ggml_alloc_plan_block * blocks, int n, size_t chunk_cap, size_t * chunk_sizes, int max_chunks,
        int64_t life_cap, int tie) {
    return ggml_alloc_plan_place(blocks, n, chunk_cap, chunk_sizes, max_chunks, life_cap, tie, NULL, 0, 0);
}

// A local search on the order of a placement in one chunk (blocks: placed by `order`, total bytes). The chain of blocks
// that holds the top one up is walked down (a block, the largest one that ends where it starts and is alive with it, and
// so on; the blocks under a 256th of the total are walked through: over a thousand small long-lived ones may sit on top), and for each link the upper block alone is moved
// in the order to just before the lower one, which then goes under it. The best move is kept while the total goes
// down, within `budget` placements. The orders by rank cannot do this: where a block born late in the life of a larger
// one outlives it, the larger one placed first leaves a hole of its size minus what follows, and only this pair must
// be reversed, not the classes (qwen4exp's first layer: the 525 MiB of the gated delta net over the 870 MiB of the
// product before it; the real prompt graphs go from +156 and +105 MiB over the live maximum to +7 and +6, in 6 to 9
// placements). Returns the new total; blocks and order hold its placement.
// threads >= 2 (GGML_ALLOC_PLAN_THREADS): the moves of a round placed at once, each on copies of its own, bounded by
// the round's total instead of the best move so far. The same move is kept: the placement of an order does not depend
// on the bound, which only gives up on it, and gives up exactly when the order's total reaches the bound (a placement in
// one chunk: the bound is below the chunk); the serial round keeps the first move of the lowest total below the round's,
// the moves it gave up on being no lower than one before them, and so does the comparison after the threads
static void ggml_alloc_plan_move(const int * order, int n, int up, int down, int * to) {
    int w = 0;
    for (int q = 0; q < n; q++) {
        if (order[q] == down) {
            to[w++] = up;
        }
        if (order[q] != up) {
            to[w++] = order[q];
        }
    }
}

struct ggml_alloc_plan_moves {
    const struct ggml_alloc_plan_block * blocks;   // the round's placement, only read
    const int * order, * chain;
    int    n, max_chunks;
    size_t chunk_cap, stop;
    struct ggml_alloc_plan_block * tb;             // per move: n blocks, n indices, max_chunks sizes, the chunks
    int * to, * nch;
    size_t * ts;
};

static void ggml_alloc_plan_move_task(void * ctx, int l) {
    const struct ggml_alloc_plan_moves * m = (const struct ggml_alloc_plan_moves *) ctx;
    const int mc = m->max_chunks > 0 ? m->max_chunks : 1;
    struct ggml_alloc_plan_block * tb = m->tb + (size_t) l * m->n;
    int * to = m->to + (size_t) l * m->n;
    ggml_alloc_plan_move(m->order, m->n, m->chain[l], m->chain[l + 1], to);
    memcpy(tb, m->blocks, (size_t) m->n * sizeof(struct ggml_alloc_plan_block));
    m->nch[l] = ggml_alloc_plan_place(tb, m->n, m->chunk_cap, m->ts + (size_t) l * mc, m->max_chunks, 0, 0, to, 1, m->stop);
}

static size_t ggml_alloc_plan_search(struct ggml_alloc_plan_block * blocks, int n, size_t chunk_cap, size_t * chunk_sizes, int max_chunks,
        int * order, size_t total, size_t live_max, int budget, int threads) {
    const size_t nb = (size_t) (n > 0 ? n : 1), mc = (size_t) (max_chunks > 0 ? max_chunks : 1);
    struct ggml_alloc_plan_block * tb = (struct ggml_alloc_plan_block *) malloc(nb * sizeof(struct ggml_alloc_plan_block));
    struct ggml_alloc_plan_block * bb = (struct ggml_alloc_plan_block *) malloc(nb * sizeof(struct ggml_alloc_plan_block));
    int * to = (int *) malloc(nb * sizeof(int));
    int * bo = (int *) malloc(nb * sizeof(int));
    size_t * ts = (size_t *) malloc(mc * sizeof(size_t));
    // the threads' moves: as many as the budget, the most a round can try
    const size_t nm = (size_t) (budget > 0 ? budget : 1);
    struct ggml_alloc_plan_moves par = { blocks, order, NULL, n, max_chunks, chunk_cap, 0, NULL, NULL, NULL, NULL };
    if (threads >= 2) {
        par.tb  = (struct ggml_alloc_plan_block *) malloc(nm * nb * sizeof(struct ggml_alloc_plan_block));
        par.to  = (int *) malloc(nm * nb * sizeof(int));
        par.nch = (int *) malloc(nm * sizeof(int));
        par.ts  = (size_t *) malloc(nm * mc * sizeof(size_t));
        if (!par.tb || !par.to || !par.nch || !par.ts) {
            threads = 0;
        }
    }
    while (tb && bb && to && bo && ts && budget > 0 && total > live_max) {
        // the chain under the largest block that ends at the top
        enum { GGML_ALLOC_PLAN_CHAIN = 16 };
        int chain[GGML_ALLOC_PLAN_CHAIN], nc = 0, x = -1;
        const size_t big = total / 256;
        for (int i = 0; i < n; i++) {
            if (blocks[i].size > 0 && blocks[i].offset + blocks[i].size == total && (x < 0 || blocks[i].size > blocks[x].size)) {
                x = i;
            }
        }
        if (x < 0) {
            break;
        }
        if (blocks[x].size >= big) {
            chain[nc++] = x;
        }
        for (int steps = 0; blocks[x].offset > 0 && nc < GGML_ALLOC_PLAN_CHAIN && steps < n; steps++) {
            int y = -1;
            for (int i = 0; i < n; i++) {
                if (i != x && blocks[i].size > 0 && blocks[i].offset + blocks[i].size == blocks[x].offset &&
                        blocks[i].t0 < blocks[x].t1 && blocks[x].t0 < blocks[i].t1 && (y < 0 || blocks[i].size > blocks[y].size)) {
                    y = i;
                }
            }
            if (y < 0) {
#ifdef GGML_ALLOC_PLAN_DEBUG
                fprintf(stderr, "search: nothing under block %d size %zu at %zu [%lld,%lld) after %d steps\n", x, blocks[x].size, blocks[x].offset, (long long) blocks[x].t0, (long long) blocks[x].t1, steps);
#endif
                break;
            }
            if (blocks[y].size >= big) {
                chain[nc++] = y;
            }
            x = y;
        }
#ifdef GGML_ALLOC_PLAN_DEBUG
        fprintf(stderr, "search: total %.0f, chain of %d:", total / 1048576.0, nc);
        for (int l = 0; l < nc; l++) fprintf(stderr, " %.0f/%lld@%lld", blocks[chain[l]].size / 1048576.0, (long long) (blocks[chain[l]].t1 - blocks[chain[l]].t0), (long long) blocks[chain[l]].t0);
        fprintf(stderr, "\n");
#endif
        size_t best_total = total;
        const struct ggml_alloc_plan_block * wb = bb;   // the best move's placement and order
        const int * wo = bo;
        if (threads >= 2) {
            const int n_moves = nc - 1 < budget ? (nc - 1 > 0 ? nc - 1 : 0) : budget;
            par.chain = chain;
            par.stop  = total - 1;
            ggml_alloc_plan_run(ggml_alloc_plan_move_task, &par, n_moves, threads);
            budget -= n_moves;
            for (int l = 0; l < n_moves; l++) {
                if (par.nch[l] == 1 && par.ts[(size_t) l * mc] < best_total) {
                    best_total = par.ts[(size_t) l * mc];
                    wb = par.tb + (size_t) l * nb;
                    wo = par.to + (size_t) l * nb;
                }
            }
        } else
        for (int l = 0; l + 1 < nc && budget > 0; l++, budget--) {
            ggml_alloc_plan_move(order, n, chain[l], chain[l + 1], to);
            for (int i = 0; i < n; i++) {
                tb[i] = blocks[i];
            }
            const int nch = ggml_alloc_plan_place(tb, n, chunk_cap, ts, max_chunks, 0, 0, to, 1, best_total - 1);
            if (nch == 1 && ts[0] < best_total) {
                best_total = ts[0];
                for (int i = 0; i < n; i++) {
                    bb[i] = tb[i];
                    bo[i] = to[i];
                }
            }
        }
        if (best_total >= total) {
            break;
        }
        total = best_total;
        for (int i = 0; i < n; i++) {
            blocks[i] = wb[i];
            order[i]  = wo[i];
        }
        chunk_sizes[0] = total;
    }
    free(tb); free(bb); free(to); free(bo); free(ts);
    free(par.tb); free(par.to); free(par.nch); free(par.ts);
    return total;
}

// The placement of the smallest total among a few orders: the largest block first (life_cap 0), and the size weighted by
// the life up to a few events, which ranks a short-lived temporary after the smaller blocks that outlive it. No order
// wins on every graph and the total moves by hundreds of MiB from one to the next (qwen4exp's prefill graph at 32768
// tokens, 7 029 MiB live at most: 7 541 by size, 7 156 / 7 029 / 7 361 / 7 259 / 7 349 at 4 / 8 / 16 / 32 / 64 events,
// 8 629 at 192), so each is tried, up to the first that reaches live_max (the bound of any placement, 0: unknown). A
// plan is made once per graph shape (ggml-alloc keeps it), ~30 ms per order on that graph.
// 8 first: it reaches live_max on qwen4exp's prompt graphs, whose plan is made again for the first prompt of each depth
// (10 ms instead of 20 with the size alone tried before it)
// Second, when the first does not reach live_max: the life capped at 64 events with the blocks of a same rank placed from the
// earliest born (qwen4exp's prompt graph has dozens of 40 KiB-a-token blocks of one rank, and their order decides): once
// the PLE's convolution is one node and the gated delta net's conv window is no longer allocated, that graph's live
// maximum goes from 7 029 to 6 697 MiB at 32768 tokens and the 8 orders above all stay at 7 029 or more; this one
// 6 752 (5 058 for 5 017 live at 24576, 3 369 for 3 342 at 16384, 1 962 for 1 946 at 9536, 844 for 837 at 4096).
// Third: the life capped at 24 events, from the latest born: with the prompt MoE block's gate, up and SwiGLU outputs not
// allocated either (its rows as FP16), 6 390 MiB live at 32768 tokens, every order above gives 6 590 and this one 6 390
// (1 857 for 1 915 at 9536).
// Within 1 % of live_max from the second on, the other orders are not tried (~35 ms each on that graph, 340 ms for the
// ten: the plan is made again for the first prompt of each depth)
// Fourth: capped at 12 events, from the latest born: with the gated delta net's conv output over its input, 5 750 MiB
// live at 32768 tokens, the three above give 5 880 and this one 5 750 (1 671 for 1 710 at 9536)
// Second since 30 Nov.: the size cubed times the life capped at 24 events, from the latest born. With the last layer's
// MoE block on the FP16 kernels, the real prompt graphs of qwen4exp (the first request at 32768 tokens, 3 890 MiB live;
// the batches of 22 260, 2 636) got 4 306 and 2 917 from the eleven orders below, all of them tried; this one 4 046
// and 2 741. A 768 MiB block that lives 6 events goes before the 320 MiB ones that live 60, which the plain product
// ranks first.
static const int64_t ggml_alloc_plan_life_caps[] = { 8, 24,    64, 24, 12, 0, 32, 4, 16, 64, 24, 256 };
static const int     ggml_alloc_plan_ties[]      = { 0, 2 | 4, 1,  2,  2,  0, 0,  0, 0,  0,  0,  0   };

// threads >= 2 (GGML_ALLOC_PLAN_THREADS): every order placed at once, each on copies of its own (the blocks, the chunks,
// the order), before the loop below, which then takes each order's placement from its copies instead of placing it.
// The orders are independent: a placement reads the blocks' sizes and lives only, which no order changes, and writes
// every block's chunk and offset when it succeeds; the loop decides on the same totals in the same sequence, so it keeps
// the same order and stops at the same one (the orders after it were placed for nothing). The local search starts from
// the second order's copies, after the threads. When no order succeeds the serial path is run instead: it leaves the
// blocks as the last order it tried wrote them, which the copies do not reproduce.
struct ggml_alloc_plan_orders {
    const struct ggml_alloc_plan_block * blocks;   // only read
    int    n, max_chunks;
    size_t chunk_cap;
    struct ggml_alloc_plan_block * ob;             // per order: n blocks, max_chunks sizes, n indices, the chunks
    size_t * os;
    int * oo, * nch;
};

static void ggml_alloc_plan_order_task(void * ctx, int o) {
    const struct ggml_alloc_plan_orders * p = (const struct ggml_alloc_plan_orders *) ctx;
    const int mc = p->max_chunks > 0 ? p->max_chunks : 1;
    struct ggml_alloc_plan_block * ob = p->ob + (size_t) o * p->n;
    memcpy(ob, p->blocks, (size_t) p->n * sizeof(struct ggml_alloc_plan_block));
    p->nch[o] = ggml_alloc_plan_place(ob, p->n, p->chunk_cap, p->os + (size_t) o * mc, p->max_chunks, ggml_alloc_plan_life_caps[o],
        ggml_alloc_plan_ties[o], p->oo + (size_t) o * p->n, 0, 0);
}

// chosen (or NULL): the index of the order kept, -1 when none
static int ggml_alloc_plan_ex_impl(struct ggml_alloc_plan_block * blocks, int n, size_t chunk_cap, size_t * chunk_sizes, int max_chunks,
        size_t live_max, int * order_out, int threads, int * chosen) {
    if (order_out && n > 0) {
        order_out[0] = -1;
    }
    if (chosen) {
        *chosen = -1;
    }
    const int n_orders = (int) (sizeof(ggml_alloc_plan_life_caps) / sizeof(ggml_alloc_plan_life_caps[0]));
    const size_t nb = (size_t) (n > 0 ? n : 1), mc = (size_t) (max_chunks > 0 ? max_chunks : 1);
    struct ggml_alloc_plan_block * best = (struct ggml_alloc_plan_block *) malloc(nb * sizeof(struct ggml_alloc_plan_block));
    size_t * best_sizes = (size_t *) malloc(mc * sizeof(size_t));
    if (!best || !best_sizes) {
        free(best); free(best_sizes);
        return ggml_alloc_plan_order(blocks, n, chunk_cap, chunk_sizes, max_chunks, 0, 0);
    }
    struct ggml_alloc_plan_orders par = { blocks, n, max_chunks, chunk_cap, NULL, NULL, NULL, NULL };
    if (threads >= 2 && n > 0) {
        par.ob  = (struct ggml_alloc_plan_block *) malloc((size_t) n_orders * nb * sizeof(struct ggml_alloc_plan_block));
        par.os  = (size_t *) malloc((size_t) n_orders * mc * sizeof(size_t));
        par.oo  = (int *) malloc((size_t) n_orders * nb * sizeof(int));
        par.nch = (int *) malloc((size_t) n_orders * sizeof(int));
    }
    if (!par.ob || !par.os || !par.oo || !par.nch) {
        threads = 0;
    }
    if (threads >= 2) {
        ggml_alloc_plan_run(ggml_alloc_plan_order_task, &par, n_orders, threads);
    }
    int    best_chunks = -1, best_o = -1;
    size_t best_total  = 0;
    int * order = threads >= 2 ? NULL : (int *) malloc(nb * sizeof(int));
    for (int o = 0; o < n_orders; o++) {
        // this order's placement: on the blocks themselves, or the copies of the threads
        struct ggml_alloc_plan_block * ob = blocks;
        size_t * os = chunk_sizes;
        int * oo = order;
        int n_chunks;
        if (threads >= 2) {
            ob = par.ob + (size_t) o * nb;
            os = par.os + (size_t) o * mc;
            oo = par.oo + (size_t) o * nb;
            n_chunks = par.nch[o];
        } else {
            n_chunks = ggml_alloc_plan_place(blocks, n, chunk_cap, chunk_sizes, max_chunks, ggml_alloc_plan_life_caps[o], ggml_alloc_plan_ties[o],
                order, 0, 0);
        }
        if (n_chunks < 0) {
            continue;
        }
        size_t total = 0;
        for (int c = 0; c < n_chunks; c++) {
            total += os[c];
        }
        // the second order (the size cubed) is the start of the local search, when it is in one chunk and more than 1 %
        // above the live maximum: the cost of the orders it spares when it gets there
        if (o == 1 && oo && n_chunks == 1 && live_max > 0 && total > live_max + live_max / 100) {
            total = ggml_alloc_plan_search(ob, n, chunk_cap, os, max_chunks, oo, total, live_max, GGML_ALLOC_PLAN_SEARCH, threads);
        }
        if (best_chunks < 0 || total < best_total) {
            best_chunks = n_chunks;
            best_total  = total;
            best_o      = o;
            for (int i = 0; i < n; i++) {
                best[i] = ob[i];
            }
            for (int c = 0; c < max_chunks; c++) {
                best_sizes[c] = os[c];
            }
            for (int i = 0; oo && order_out && i < n; i++) {
                order_out[i] = oo[i];
            }
        }
        if (best_total <= live_max || (o >= 1 && best_chunks >= 0 && best_total <= live_max + live_max / 100)) {
            break;
        }
    }
    if (best_chunks >= 0) {
        for (int i = 0; i < n; i++) {
            blocks[i] = best[i];
        }
        for (int c = 0; c < max_chunks; c++) {
            chunk_sizes[c] = best_sizes[c];
        }
    }
    free(best); free(best_sizes); free(order);
    free(par.ob); free(par.os); free(par.oo); free(par.nch);
    if (threads >= 2 && best_chunks < 0) {
        return ggml_alloc_plan_ex_impl(blocks, n, chunk_cap, chunk_sizes, max_chunks, live_max, order_out, 0, chosen);
    }
    if (chosen) {
        *chosen = best_o;
    }
    return best_chunks;
}

// order_out (n block indices, or NULL): the order of the placement kept, for ggml_alloc_plan_place to place a graph of
// the same topology again in one pass (order_out[0] = -1 when it is not known). GGML_ALLOC_PLAN_THREADS: see
// ggml_alloc_plan_ex_impl; serial under GGML_ALLOC_PLAN_BSEARCH_VERIFY (its counts are not shared between threads)
static int ggml_alloc_plan_ex(struct ggml_alloc_plan_block * blocks, int n, size_t chunk_cap, size_t * chunk_sizes, int max_chunks,
        size_t live_max, int * order_out) {
    ggml_alloc_plan_bsearch_mode();   // the env read here, before any thread places
    const int threads = ggml_alloc_plan_bsearch_verify() ? 0 : ggml_alloc_plan_threads();
    if (threads < 2 || !ggml_alloc_plan_threads_verify()) {
        return ggml_alloc_plan_ex_impl(blocks, n, chunk_cap, chunk_sizes, max_chunks, live_max, order_out, threads, NULL);
    }
    // the serial path on copies of what it is given, everything it gives back compared
    const size_t nb = (size_t) (n > 0 ? n : 1), mc = (size_t) (max_chunks > 0 ? max_chunks : 1);
    struct ggml_alloc_plan_block * sb = (struct ggml_alloc_plan_block *) malloc(nb * sizeof(struct ggml_alloc_plan_block));
    size_t * sc = (size_t *) calloc(mc, sizeof(size_t));
    int * so = (int *) malloc(nb * sizeof(int));
    if (!sb || !sc || !so) {
        free(sb); free(sc); free(so);
        return ggml_alloc_plan_ex_impl(blocks, n, chunk_cap, chunk_sizes, max_chunks, live_max, order_out, threads, NULL);
    }
    if (n > 0) {
        memcpy(sb, blocks, (size_t) n * sizeof(struct ggml_alloc_plan_block));
    }
    int po = -1, s_o = -1;
    const double t0 = ggml_alloc_plan_now_ms();
    const int nc  = ggml_alloc_plan_ex_impl(blocks, n, chunk_cap, chunk_sizes, max_chunks, live_max, order_out, threads, &po);
    const double t1 = ggml_alloc_plan_now_ms();
    const int snc = ggml_alloc_plan_ex_impl(sb, n, chunk_cap, sc, max_chunks, live_max, order_out ? so : NULL, 0, &s_o);
    const double t2 = ggml_alloc_plan_now_ms();
    int same = nc == snc && po == s_o;
    for (int c = 0; same && c < max_chunks; c++) {
        same = chunk_sizes[c] == sc[c];
    }
    for (int i = 0; same && i < n; i++) {
        same = blocks[i].chunk == sb[i].chunk && blocks[i].offset == sb[i].offset;
    }
    // the order kept, when one is (order_out[0] = -1 and the rest unwritten otherwise)
    if (same && order_out && n > 0) {
        same = order_out[0] == so[0];
        for (int i = 0; same && order_out[0] >= 0 && i < n; i++) {
            same = order_out[i] == so[i];
        }
    }
    ggml_alloc_plan_threads_acc.calls++;
    ggml_alloc_plan_threads_acc.mismatches += !same;
    ggml_alloc_plan_threads_acc.new_ms += t1 - t0;
    ggml_alloc_plan_threads_acc.old_ms += t2 - t1;
    free(sb); free(sc); free(so);
    return nc;
}

static int ggml_alloc_plan(struct ggml_alloc_plan_block * blocks, int n, size_t chunk_cap, size_t * chunk_sizes, int max_chunks,
        size_t live_max) {
    return ggml_alloc_plan_ex(blocks, n, chunk_cap, chunk_sizes, max_chunks, live_max, NULL);
}

// the plan before the buckets: every placed block tested, kept for tests/allocplan to check that both place alike
static int ggml_alloc_plan_ref(struct ggml_alloc_plan_block * blocks, int n, size_t chunk_cap, size_t * chunk_sizes, int max_chunks) {
    size_t cap = chunk_cap;
    for (int i = 0; i < n; i++) {
        if (blocks[i].size > cap) {
            cap = blocks[i].size;
        }
    }
    if (cap == 0) {
        cap = 1;
    }
    int * order = (int *) malloc((size_t) (n > 0 ? n : 1) * sizeof(int));
    size_t * start = (size_t *) malloc((size_t) (n > 0 ? n : 1) * sizeof(size_t));
    struct ggml_alloc_plan_iv * ivs = (struct ggml_alloc_plan_iv *) malloc((size_t) (n > 0 ? n : 1) * sizeof(struct ggml_alloc_plan_iv));
    if (!order || !start || !ivs) {
        free(order); free(start); free(ivs);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        order[i] = i;
    }
    ggml_alloc_plan_sort_order(order, n, blocks, 0, 0);
    int n_chunks = 0;
    for (int c = 0; c < max_chunks; c++) {
        chunk_sizes[c] = 0;
    }
    int ok = 1;
    for (int k = 0; k < n && ok; k++) {
        struct ggml_alloc_plan_block * b = &blocks[order[k]];
        int m = 0;
        for (int q = 0; q < k; q++) {
            const struct ggml_alloc_plan_block * p = &blocks[order[q]];
            if (p->t0 < b->t1 && b->t0 < p->t1 && p->size > 0) {
                ivs[m].lo = start[order[q]];
                ivs[m].hi = start[order[q]] + p->size;
                m++;
            }
        }
        qsort(ivs, (size_t) m, sizeof(ivs[0]), ggml_alloc_plan_cmp_iv);
        size_t a = 0;
        for (int q = 0; q < m; q++) {
            a = ggml_alloc_plan_chunk_fit(a, b->size, cap);
            if (ivs[q].lo >= a + b->size) {
                break;
            }
            if (ivs[q].hi > a) {
                a = ivs[q].hi;
            }
        }
        a = ggml_alloc_plan_chunk_fit(a, b->size, cap);
        start[order[k]] = a;
        b->chunk  = (int) (a / cap);
        b->offset = a % cap;
        if (b->chunk >= max_chunks) {
            ok = 0;
            break;
        }
        if (b->chunk + 1 > n_chunks) {
            n_chunks = b->chunk + 1;
        }
        if (b->offset + b->size > chunk_sizes[b->chunk]) {
            chunk_sizes[b->chunk] = b->offset + b->size;
        }
    }
    free(order); free(start); free(ivs);
    return ok ? n_chunks : -1;
}

#ifdef __cplusplus
}
#endif
