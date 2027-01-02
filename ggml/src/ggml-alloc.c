#include "ggml-alloc.h"
#include "ggml-alloc-plan.h"
#include "ggml-backend-impl.h"
#include "ggml-backend-moe-cache.h"
#include "ggml.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MAX_FREE_BLOCKS 256

//#define GGML_ALLOCATOR_DEBUG

//#define AT_PRINTF(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define AT_PRINTF(...)

// ops that return true for this function must not use restrict pointers for their backend implementations
bool ggml_op_can_inplace(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FILL:
        case GGML_OP_SCALE:
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_ADD:
        case GGML_OP_PLE_MIX:   // over its first source only (the same layout): a token's row is read before it is written
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_SILU_BACK:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_CLAMP:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
            return true;

        default:
            return false;
    }
}

static size_t aligned_offset(const void * buffer, size_t offset, size_t alignment) {
    assert(alignment && !(alignment & (alignment - 1))); // power of 2
    size_t align = (alignment - (((uintptr_t)buffer + offset) % alignment)) % alignment;
    return offset + align;
}

// tallocr

struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer) {
    void * base = ggml_backend_buffer_get_base(buffer);
    size_t align = ggml_backend_buffer_get_alignment(buffer);

    assert(align && !(align & (align - 1))); // power of 2

    struct ggml_tallocr talloc = (struct ggml_tallocr) {
        /*.buffer    = */ buffer,
        /*.base      = */ base,
        /*.alignment = */ align,
        /*.offset    = */ aligned_offset(base, 0, align),
    };
    return talloc;
}

enum ggml_status ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor) {
    size_t size = ggml_backend_buffer_get_alloc_size(talloc->buffer, tensor);
    size = GGML_PAD(size, talloc->alignment);

    if (talloc->offset + size > ggml_backend_buffer_get_size(talloc->buffer)) {
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %s (needed %zu, available %zu)\n",
                __func__, tensor->name, size, ggml_backend_buffer_get_size(talloc->buffer) - talloc->offset);
        GGML_ABORT("not enough space in the buffer");
    }

    void * addr = (char *)ggml_backend_buffer_get_base(talloc->buffer) + talloc->offset;
    talloc->offset += size;

    assert(((uintptr_t)addr % talloc->alignment) == 0);

    return ggml_backend_tensor_alloc(talloc->buffer, tensor, addr);
}

// dynamic tensor allocator

#define GGML_VBUFFER_MAX_CHUNKS 16
// a prompt in several batches, its draft and the steps between two prompts record more than 8: the plan of the last batch, gone,
// was made again in full (Muse Glimmer: 8.7 ms with the GPU idle on an RTX 3090 host)
#define GGML_ALLOC_PLAN_MEMOS 32
#define GGML_ALLOC_SHARES 32

// relative memory address within an allocation that can be split into multiple buffers (chunks)
struct buffer_address {
    int chunk;     // index of a backend buffer
    size_t offset; // local memory offset within the buffer
};

static const struct buffer_address GGML_BUFFER_ADDRESS_INVALID = { -1, SIZE_MAX };

static bool ggml_buffer_address_less(struct buffer_address a, struct buffer_address b) {
    return a.chunk != b.chunk ? a.chunk < b.chunk : a.offset < b.offset;
}

struct free_block {
    size_t offset;
    size_t size;
};

struct tallocr_chunk {
    struct free_block free_blocks[MAX_FREE_BLOCKS];
    int n_free_blocks;
    size_t max_size;
};

struct ggml_dyn_tallocr {
    size_t alignment;
    size_t max_chunk_size;
    struct tallocr_chunk * chunks[GGML_VBUFFER_MAX_CHUNKS];
    int n_chunks;

    // DIAGNOSTIC (GGML_ALLOC_TRACE_BUFS): bytes live now and at most, the bound any placement must reach
    size_t live;
    size_t live_max;

#ifdef GGML_ALLOCATOR_DEBUG
    struct {
        const struct ggml_tensor * tensor;
        struct buffer_address addr;
    } allocated_tensors[1024];
#endif
};

static void ggml_dyn_tallocr_insert_block(struct tallocr_chunk * chunk, size_t offset, size_t size) {
    GGML_ASSERT(chunk->n_free_blocks < MAX_FREE_BLOCKS && "out of free blocks");
    // insert the new block in the correct position to keep the array sorted by address (to make merging blocks faster)
    int insert_pos = 0;
    while (insert_pos < chunk->n_free_blocks && chunk->free_blocks[insert_pos].offset < offset) {
        insert_pos++;
    }
    // shift all blocks from insert_pos onward to make room for the new block
    for (int i = chunk->n_free_blocks; i > insert_pos; i--) {
        chunk->free_blocks[i] = chunk->free_blocks[i-1];
    }
    // insert the new block
    chunk->free_blocks[insert_pos].offset = offset;
    chunk->free_blocks[insert_pos].size = size;
    chunk->n_free_blocks++;
}

static void ggml_dyn_tallocr_remove_block(struct tallocr_chunk * chunk, int idx) {
    // shift all elements after idx by 1 to the left, overwriting the element at idx
    for (int i = idx; i < chunk->n_free_blocks - 1; i++) {
        chunk->free_blocks[i] = chunk->free_blocks[i+1];
    }
    chunk->n_free_blocks--;
}

static int ggml_dyn_tallocr_new_chunk(struct ggml_dyn_tallocr * alloc, size_t min_size) {
    if (alloc->n_chunks >= GGML_VBUFFER_MAX_CHUNKS) {
        return -1;
    }
    struct tallocr_chunk * chunk = calloc(1, sizeof(struct tallocr_chunk));
    chunk->n_free_blocks = 1;
    chunk->free_blocks[0].offset = 0;
    // available space in a chunk is limited to max_chunk_size, but can be higher if:
    // 1. a single tensor exceeds the maximum, and cannot fit any other way
    // 2. we are running out of chunks
    // backends will either manage to allocate the larger size, or report an error.
    chunk->free_blocks[0].size = MAX(min_size, alloc->max_chunk_size);
    if (alloc->n_chunks == GGML_VBUFFER_MAX_CHUNKS - 1) {
        chunk->free_blocks[0].size = SIZE_MAX/2;
    }
    alloc->chunks[alloc->n_chunks] = chunk;
    alloc->n_chunks++;
    return alloc->n_chunks - 1;
}

#ifdef GGML_ALLOCATOR_DEBUG
static void add_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].tensor == NULL) {
            alloc->allocated_tensors[i].tensor = tensor;
            alloc->allocated_tensors[i].addr = addr;
            return;
        }
    }
    GGML_ABORT("out of allocated_tensors");
}
static void remove_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].addr.chunk == addr.chunk && alloc->allocated_tensors[i].addr.offset == addr.offset) {
            alloc->allocated_tensors[i].tensor = NULL;
            return;
        }
    }
    GGML_ABORT("tried to free tensor %s not found\n", tensor->name);
}
#endif

static struct buffer_address ggml_dyn_tallocr_alloc(struct ggml_dyn_tallocr * alloc, size_t size, const struct ggml_tensor * tensor) {
    size = aligned_offset(NULL, size, alloc->alignment);

    AT_PRINTF("%s: allocating %s (%zu bytes) - ", __func__, tensor->name, size);

    int best_fit_chunk = -1;
    int best_fit_block = -1;
    size_t max_avail = 0;

    // find the best fitting free block besides the last block, within any chunk
    for (int c = 0; c < alloc->n_chunks; ++c) {
        struct tallocr_chunk * chunk = alloc->chunks[c];
        size_t best_fit_size = SIZE_MAX;
        for (int i = 0; i < chunk->n_free_blocks - 1; i++) {
            struct free_block * block = &chunk->free_blocks[i];
            max_avail = MAX(max_avail, block->size);
            if (block->size >= size && block->size <= best_fit_size) {
                best_fit_chunk = c;
                best_fit_block = i;
                best_fit_size = block->size;
            }
        }
    }

    if (best_fit_block == -1) {
        // no suitable block found, try the last block (this may grow a chunks size)
        int64_t best_reuse = INT64_MIN;
        for (int c = 0; c < alloc->n_chunks; ++c) {
            struct tallocr_chunk * chunk = alloc->chunks[c];
            if (chunk->n_free_blocks > 0) {
                struct free_block * block = &chunk->free_blocks[chunk->n_free_blocks - 1];
                max_avail = MAX(max_avail, block->size);
                int64_t reuse_factor = chunk->max_size - block->offset - size;
                // reuse_factor < 0 : amount of extra memory that needs to be allocated
                // reuse_factor = 0 : allocated free space exactly matches tensor size
                // reuse_factor > 0 : superfluous memory that will remain unused
                bool better_reuse = best_reuse < 0 && reuse_factor > best_reuse;
                bool better_fit = reuse_factor >= 0 && reuse_factor < best_reuse;
                if (block->size >= size && (better_reuse || better_fit)) {
                    best_fit_chunk = c;
                    best_fit_block = chunk->n_free_blocks - 1;
                    best_reuse = reuse_factor;
                }
            }
        }
    }

    if (best_fit_block == -1) {
        // none of the existing chunks have enough space left
        best_fit_chunk = ggml_dyn_tallocr_new_chunk(alloc, size);
        best_fit_block = 0;
    }
    if (best_fit_chunk == -1) {
        // since the last chunk always has virtually endless memory, this should never happen
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %zu bytes, largest block available %zu bytes\n",
            __func__, size, max_avail);
        GGML_ABORT("graph allocation: failed to reserve memory");
    }

    struct tallocr_chunk * chunk = alloc->chunks[best_fit_chunk];
    struct free_block    * block = &chunk->free_blocks[best_fit_block];
    struct buffer_address  addr  = {.chunk = best_fit_chunk, .offset = block->offset };
    block->offset += size;
    block->size -= size;
    if (block->size == 0) {
        // remove block if empty
        ggml_dyn_tallocr_remove_block(chunk, best_fit_block);
    }

    AT_PRINTF("block %d, offset %zu, chunk %d\n", best_fit_block, addr.offset, addr.chunk);

#ifdef GGML_ALLOCATOR_DEBUG
    add_allocated_tensor(alloc, addr, tensor);
    size_t cur_max = addr.offset + size;
    if (cur_max > chunk->max_size) {
        // sort allocated_tensors by chunk/offset
        for (int i = 0; i < 1024; i++) {
            for (int j = i + 1; j < 1024; j++) {
                if (ggml_buffer_address_less(alloc->allocated_tensors[j].addr, alloc->allocated_tensors[i].addr)) {
                    const struct ggml_tensor * tmp_tensor = alloc->allocated_tensors[i].tensor;
                    struct buffer_address tmp_addr = alloc->allocated_tensors[i].addr;
                    alloc->allocated_tensors[i].tensor = alloc->allocated_tensors[j].tensor;
                    alloc->allocated_tensors[i].addr = alloc->allocated_tensors[j].addr;
                    alloc->allocated_tensors[j].tensor = tmp_tensor;
                    alloc->allocated_tensors[j].addr = tmp_addr;
                }
            }
        }
        GGML_LOG_DEBUG("max_size[%d] = %.2f MB: tensors: ", addr.chunk, cur_max / 1024.0 / 1024.0);
        for (int i = 0; i < 1024; i++) {
            if (alloc->allocated_tensors[i].tensor) {
                GGML_LOG_DEBUG("%s [%d: %zx-%zx] (%.2f MB) ", alloc->allocated_tensors[i].tensor->name,
                    alloc->allocated_tensors[i].addr.chunk,
                    alloc->allocated_tensors[i].addr.offset,
                    alloc->allocated_tensors[i].addr.offset + ggml_nbytes(alloc->allocated_tensors[i].tensor),
                    ggml_nbytes(alloc->allocated_tensors[i].tensor) / 1024.0 / 1024.0);
            }
        }
        GGML_LOG_DEBUG("\n");
    }
#endif

    chunk->max_size = MAX(chunk->max_size, addr.offset + size);

    alloc->live += size;
    alloc->live_max = MAX(alloc->live_max, alloc->live);
    return addr;

    GGML_UNUSED(tensor);
}

// this is a very naive implementation, but for our case the number of free blocks should be very small
static void ggml_dyn_tallocr_free_bytes(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {
    alloc->live -= MIN(alloc->live, aligned_offset(NULL, size, alloc->alignment));
    size = aligned_offset(NULL, size, alloc->alignment);

    struct tallocr_chunk * chunk = alloc->chunks[addr.chunk];

    // see if we can merge with an existing block
    for (int i = 0; i < chunk->n_free_blocks; i++) {
        struct free_block * block = &chunk->free_blocks[i];
        // check if ptr is at the end of the block
        if (block->offset + block->size == addr.offset) {
            block->size += size;
            // check if we can merge with the next block
            if (i < chunk->n_free_blocks - 1) {
                struct free_block * next = &chunk->free_blocks[i+1];
                if (block->offset + block->size == next->offset) {
                    block->size += next->size;
                    ggml_dyn_tallocr_remove_block(chunk, i+1);
                }
            }
            return;
        }
        // check if ptr is at the beginning of the block
        if (addr.offset + size == block->offset) {
            block->offset = addr.offset;
            block->size += size;
            // check if we can merge with the previous block
            if (i > 0) {
                struct free_block * prev = &chunk->free_blocks[i-1];
                if (prev->offset + prev->size == block->offset) {
                    prev->size += block->size;
                    ggml_dyn_tallocr_remove_block(chunk, i);
                }
            }
            return;
        }
    }
    // otherwise, add a new block
    ggml_dyn_tallocr_insert_block(chunk, addr.offset, size);
}

static void ggml_dyn_tallocr_reset(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; i++) {
        free(alloc->chunks[i]);
        alloc->chunks[i] = NULL;
    }
    alloc->n_chunks = 0;
    alloc->live = 0;
    alloc->live_max = 0;

#ifdef GGML_ALLOCATOR_DEBUG
    for (int i = 0; i < 1024; i++) {
        alloc->allocated_tensors[i].tensor = NULL;
    }
#endif
}

static struct ggml_dyn_tallocr * ggml_dyn_tallocr_new(size_t alignment, size_t max_buffer_size) {
    struct ggml_dyn_tallocr * alloc = (struct ggml_dyn_tallocr *)malloc(sizeof(struct ggml_dyn_tallocr));

    *alloc = (struct ggml_dyn_tallocr) {
        /*.alignment      = */ alignment,
        /*.max_chunk_size = */ MIN(max_buffer_size, SIZE_MAX/2), // clamp to avoid overflows
        /*.chunks         = */ {NULL},
        /*.n_chunks       = */ 0,
        /*.live           = */ 0,
        /*.live_max       = */ 0,
#ifdef GGML_ALLOCATOR_DEBUG
        /*.allocated_tensors = */ {{0}},
#endif
    };

    ggml_dyn_tallocr_reset(alloc);

    return alloc;
}

static void ggml_dyn_tallocr_free(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < alloc->n_chunks; ++i) {
        free(alloc->chunks[i]);
    }
    free(alloc);
}

static size_t ggml_dyn_tallocr_max_size(struct ggml_dyn_tallocr * alloc, int chunk) {
    return chunk < alloc->n_chunks ? alloc->chunks[chunk]->max_size : 0;
}

static size_t ggml_dyn_tallocr_total_size(struct ggml_dyn_tallocr * alloc) {
    size_t total = 0;
    for (int c = 0; c < alloc->n_chunks; c++) {
        total += alloc->chunks[c]->max_size;
    }
    return total;
}


// virtual buffer with contiguous memory range, split into multiple backend buffers (chunks)

struct vbuffer {
    ggml_backend_buffer_t chunks[GGML_VBUFFER_MAX_CHUNKS];
};

static void ggml_vbuffer_free(struct vbuffer * buf) {
    if (buf == NULL) {
        return;
    }
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; ++i) {
        ggml_backend_buffer_free(buf->chunks[i]);
    }
    free(buf);
}

static size_t ggml_vbuffer_chunk_size(struct vbuffer * buf, int chunk) {
    return buf->chunks[chunk] ? ggml_backend_buffer_get_size(buf->chunks[chunk]) : 0;
}

static size_t ggml_vbuffer_size(struct vbuffer * buf) {
    size_t size = 0;
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        size += ggml_backend_buffer_get_size(buf->chunks[i]);
    }
    return size;
}

// need: the chunks' sizes without the growth margin of a borrowed buffer (ggml_gallocr_reserve_n_impl), or NULL
static struct vbuffer * ggml_vbuffer_alloc(ggml_backend_buffer_type_t buft, struct ggml_dyn_tallocr * talloc, enum ggml_backend_buffer_usage usage,
        const size_t * need) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    if (ggml_moe_cache.plan_borrows) {
        // the whole list is known before the first chunk: let a borrowing type seat it at once
        size_t sizes[GGML_VBUFFER_MAX_CHUNKS];
        bool margin = false;
        for (int n = 0; n < talloc->n_chunks; n++) {
            sizes[n] = talloc->chunks[n]->max_size;
            margin = margin || (need && need[n] < sizes[n]);
        }
        // the margin does not fit the cache: the exact sizes, rather than a loan outside it (8 GiB of VRAM, Qwen4-35B-A3B
        // past 116k: 378 + 128 MiB asked for a graph of 394, a largest gap of 502, the buffer allocated outside the cache)
        if (!ggml_moe_cache.plan_borrows(buft, sizes, talloc->n_chunks) && margin) {
            for (int n = 0; n < talloc->n_chunks; n++) {
                talloc->chunks[n]->max_size = need[n];
                sizes[n] = need[n];
            }
            ggml_moe_cache.plan_borrows(buft, sizes, talloc->n_chunks);
        }
    }

    for (int n = 0; n < talloc->n_chunks; n++) {
        size_t chunk_size = talloc->chunks[n]->max_size;
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, chunk_size);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
}

static void ggml_vbuffer_tensor_alloc(struct vbuffer * buf, struct ggml_tensor * tensor, struct buffer_address buf_addr) {
    void * base = ggml_backend_buffer_get_base(buf->chunks[buf_addr.chunk]);
    void * addr = (char *)base + buf_addr.offset;
    ggml_backend_tensor_alloc(buf->chunks[buf_addr.chunk], tensor, addr);
}

static void ggml_vbuffer_reset(struct vbuffer * buf) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        ggml_backend_buffer_reset(buf->chunks[i]);
    }
}


/////////////////////////////////////

// graph allocator

struct hash_node {
    int n_children;
    int n_views;
    int buffer_id;
    struct buffer_address addr;
    bool allocated;
    int block; // 1 + the index of its block in the recorded plan (ggml_gallocr_plan), 0 if none
};

struct tensor_alloc {
    int buffer_id;
    struct buffer_address addr;
    size_t size_max; // 0 = pre-allocated, unused, or view
};

struct leaf_alloc {
    struct tensor_alloc leaf;
};

struct node_alloc {
    struct tensor_alloc dst;
    struct tensor_alloc src[GGML_MAX_SRC];
};

struct ggml_gallocr {
    ggml_backend_buffer_type_t * bufts; // [n_buffers]
    struct vbuffer ** buffers; // [n_buffers]
    struct ggml_dyn_tallocr ** buf_tallocs; // [n_buffers]
    int n_buffers;

    struct ggml_hash_set hash_set;
    struct hash_node * hash_values; // [hash_set.size]

    struct node_alloc * node_allocs; // [n_nodes]
    int n_nodes;

    struct leaf_alloc * leaf_allocs; // [n_leafs]
    int n_leafs;

    bool shrink; // see ggml_gallocr_set_shrink
    bool regrow_margin; // see ggml_gallocr_set_regrow_margin
    bool shrink_fit; // see ggml_gallocr_set_shrink_fit
    void (*before_free)(void *);   // ggml_gallocr_set_before_free
    void * before_free_data;

    // the blocks of a reservation's walk, recorded for the offline placement (ggml_gallocr_plan)
    bool plan_rec;
    int64_t plan_tick;
    struct ggml_alloc_plan_block * plan_blocks;
    int * plan_buffer;
    const struct ggml_tensor ** plan_tensor; // the tensor that opened each block (GGML_ALLOC_PLAN_DUMP)
    int plan_n, plan_cap;
    // the blocks a node frees, ended only after the next node's allocations: a fusion of two nodes writes the second's
    // output while it reads the first's inputs (the QSA gather and its cast to f16 over the selected indices)
    int * plan_defer;
    int plan_defer_n, plan_defer_cap;
    // the walk's own placement, kept when it fits (ggml_gallocr_plan): each block's address, the number of blocks when
    // each deferred block was freed, and whether a block placed before a deferred one ended shares its bytes
    struct buffer_address * plan_addr;
    int * plan_defer_mark;
    bool plan_walk_clash;
    // the last plans, reused when a reservation records the same blocks (the graph shapes alternate: the plan of a
    // prefill graph took 15 ms, redone at every change of phase)
    struct ggml_alloc_plan_memo {
        const void * alloc;
        size_t cap;
        int n;
        struct ggml_alloc_plan_block * blocks; // sizes, lifetimes and the result
        int * order;                           // the order that placed them (order[0] < 0: not known)
        int n_chunks;
        size_t chunk_sizes[GGML_VBUFFER_MAX_CHUNKS];
        double ratio; // the full plan's total over its live maximum (a reordered plan: its source's)
    } plan_memo[GGML_ALLOC_PLAN_MEMOS];
    int plan_memo_next;
    // the last placements of a small graphs' allocator, whatever placed them (ggml_gallocr_share_place)
    struct ggml_alloc_share {
        const void * alloc;
        struct ggml_alloc_plan_block * blocks;
        int n;
    } share[GGML_ALLOC_SHARES];
    int share_next;

    // changes whenever a buffer is allocated again or freed: the tensors placed before are no longer valid
    uint64_t generation;
};

ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs) {
    ggml_gallocr_t galloc = (ggml_gallocr_t)calloc(1, sizeof(struct ggml_gallocr));
    GGML_ASSERT(galloc != NULL);

    galloc->bufts = calloc(n_bufs, sizeof(ggml_backend_buffer_type_t));
    GGML_ASSERT(galloc->bufts != NULL);

    galloc->buffers = calloc(n_bufs, sizeof(struct vbuffer *));
    GGML_ASSERT(galloc->buffers != NULL);

    galloc->buf_tallocs = calloc(n_bufs, sizeof(struct ggml_dyn_tallocr *));
    GGML_ASSERT(galloc->buf_tallocs != NULL);

    for (int i = 0; i < n_bufs; i++) {
        galloc->bufts[i] = bufts[i];
        galloc->buffers[i] = NULL;

        // check if the same buffer type is used multiple times and reuse the same allocator
        for (int j = 0; j < i; j++) {
            if (bufts[i] == bufts[j]) {
                galloc->buf_tallocs[i] = galloc->buf_tallocs[j];
                break;
            }
        }

        if (galloc->buf_tallocs[i] == NULL) {
            size_t alignment = ggml_backend_buft_get_alignment(bufts[i]);
            size_t max_size = ggml_backend_buft_get_max_size(bufts[i]);
            galloc->buf_tallocs[i] = ggml_dyn_tallocr_new(alignment, max_size);
        }
    }
    galloc->n_buffers = n_bufs;

    return galloc;
}

ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft) {
    return ggml_gallocr_new_n(&buft, 1);
}

void ggml_gallocr_free(ggml_gallocr_t galloc) {
    if (galloc == NULL) {
        return;
    }
    free(galloc->plan_blocks);
    free(galloc->plan_buffer);
    free(galloc->plan_tensor);
    free(galloc->plan_defer);
    free(galloc->plan_addr);
    free(galloc->plan_defer_mark);
    for (int m = 0; m < GGML_ALLOC_PLAN_MEMOS; m++) {
        free(galloc->plan_memo[m].blocks);
        free(galloc->plan_memo[m].order);
    }
    for (int m = 0; m < GGML_ALLOC_SHARES; m++) {
        free(galloc->share[m].blocks);
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buffers[j] == galloc->buffers[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_vbuffer_free(galloc->buffers[i]);
            }
        }
        if (galloc->buf_tallocs != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_dyn_tallocr_free(galloc->buf_tallocs[i]);
            }
        }
    }

    ggml_hash_set_free(&galloc->hash_set);
    free(galloc->hash_values);
    free(galloc->bufts);
    free(galloc->buffers);
    free(galloc->buf_tallocs);
    free(galloc->node_allocs);
    free(galloc->leaf_allocs);
    free(galloc);
}

typedef struct ggml_gallocr * ggml_gallocr_t;

static struct hash_node * ggml_gallocr_hash_get(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    size_t i = ggml_hash_find_or_insert(&galloc->hash_set, t);
    return &galloc->hash_values[i];
}

static bool ggml_gallocr_is_own(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return ggml_gallocr_hash_get(galloc, t)->allocated;
}

static bool ggml_gallocr_is_allocated(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return t->data != NULL // tensor data already set externally
        || t->buffer // tensor on external buffer (but not yet allocated)
        || ggml_gallocr_is_own(galloc, t); // tensor will be allocated by galloc
}

// free the extra space at the end if the new tensor is smaller
static void ggml_gallocr_free_extra_space(ggml_gallocr_t galloc, struct ggml_tensor * node, struct ggml_tensor * parent) {
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);

    size_t parent_size = ggml_backend_buft_get_alloc_size(galloc->bufts[p_hn->buffer_id], parent);
    size_t node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);

    GGML_ASSERT(parent_size >= node_size);

    // note: we want after the freeing the chunks to continue to be aligned
    struct ggml_dyn_tallocr * p_alloc = galloc->buf_tallocs[p_hn->buffer_id];
    parent_size = aligned_offset(NULL, parent_size, p_alloc->alignment);
    node_size = aligned_offset(NULL, node_size, p_alloc->alignment);

    if (parent_size > node_size) {
        struct buffer_address p_addr = p_hn->addr;
        p_addr.offset += node_size;
        size_t extra_size = parent_size - node_size;
        AT_PRINTF("freeing extra %zu bytes from parent %s for %s\n", extra_size, parent->name, node->name);
        ggml_dyn_tallocr_free_bytes(p_alloc, p_addr, extra_size);
    }
}

static void ggml_gallocr_allocate_node(ggml_gallocr_t galloc, struct ggml_tensor * node, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0);
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);

    if (!ggml_gallocr_is_allocated(galloc, node) && !ggml_impl_is_view(node)) {
        hn->allocated = true;
        assert(hn->addr.offset == 0);

        // the memory of the tensor its backend named (GGML_TENSOR_FLAG_ALIAS), when this node is its last reader
        if ((node->flags & GGML_TENSOR_FLAG_ALIAS) && node->src[GGML_SCHED_ALIAS_SRC] != NULL) {
            struct ggml_tensor * parent = node->src[GGML_SCHED_ALIAS_SRC];
            struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
            // its last reader: this node alone, or through its first source when that is a view of the whole tensor that
            // nothing else reads (a reshape between a product and its norm)
            int n_views_own = 0;
            if (node->src[0] != NULL && node->src[0]->view_src == parent && node->src[0]->view_offs == 0) {
                struct hash_node * v_hn = ggml_gallocr_hash_get(galloc, node->src[0]);
                n_views_own = v_hn->n_children == 1 && v_hn->n_views == 0 ? 1 : 0;
            }
            if (ggml_gallocr_is_own(galloc, parent) && !ggml_impl_is_view(parent) && !(parent->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    p_hn->n_children == 1 && p_hn->n_views == n_views_own && p_hn->buffer_id == buffer_id &&
                    ggml_backend_buft_get_alloc_size(galloc->bufts[p_hn->buffer_id], parent) >=
                    ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], node)) {
                AT_PRINTF("alias: %s takes the memory of %s\n", node->name, parent->name);
                hn->buffer_id = p_hn->buffer_id;
                hn->addr = p_hn->addr;
                hn->block = p_hn->block;
                p_hn->allocated = false; // avoid freeing the parent
                ggml_gallocr_free_extra_space(galloc, node, parent);
                return;
            }
        }

        // try to reuse a parent's buffer (inplace)
        if (ggml_op_can_inplace(node->op)) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                struct ggml_tensor * parent = node->src[i];
                if (parent == NULL) {
                    continue;
                }

                // if the node's data is external, then we cannot re-use it
                if (!ggml_gallocr_is_own(galloc, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as %p is external\n", parent->name, node->name, parent->data);
                    continue;
                }

                // outputs cannot be reused
                if (parent->flags & GGML_TENSOR_FLAG_OUTPUT || (parent->view_src != NULL && parent->view_src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    AT_PRINTF("not reusing parent %s for %s as it is an output\n", parent->name, node->name);
                    continue;
                }

                if (!ggml_are_same_layout(node, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as layouts are different\n", parent->name, node->name);
                    continue;
                }

                // a node written at half its precision does not read its parent value by value where it writes
                if ((node->flags & GGML_TENSOR_FLAG_HALF) && !(parent->flags & GGML_TENSOR_FLAG_HALF)) {
                    continue;
                }

                // a parent its buffer type allocates smaller than this node (a stub, half its bytes)
                {
                    struct hash_node * ps_hn = ggml_gallocr_hash_get(galloc, parent);
                    if (ggml_backend_buft_get_alloc_size(galloc->bufts[ps_hn->buffer_id], parent) <
                            ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], node)) {
                        continue;
                    }
                }

                struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
                if (p_hn->n_children == 1 && p_hn->n_views == 0) {
                    if (ggml_impl_is_view(parent)) {
                        struct ggml_tensor * view_src = parent->view_src;
                        struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                        if (view_src_hn->n_views == 1 && view_src_hn->n_children == 0 && view_src->data == parent->data) {
                            AT_PRINTF("reusing view parent %s (%s) for %s\n", parent->name, view_src->name, node->name);
                            assert(view_src_hn->addr.chunk == p_hn->addr.chunk && view_src_hn->addr.offset == p_hn->addr.offset);
                            hn->buffer_id = p_hn->buffer_id;
                            hn->addr = p_hn->addr;
                            hn->block = view_src_hn->block;
                            p_hn->allocated = false; // avoid freeing the parent
                            view_src_hn->allocated = false;
                            ggml_gallocr_free_extra_space(galloc, node, view_src);
                            return;
                        }
                    } else {
                        AT_PRINTF("reusing parent %s for %s\n", parent->name, node->name);
                        hn->buffer_id = p_hn->buffer_id;
                        hn->addr = p_hn->addr;
                        hn->block = p_hn->block;
                        p_hn->allocated = false; // avoid freeing the parent
                        ggml_gallocr_free_extra_space(galloc, node, parent);
                        return;
                    }
                }
            }
        }
        // allocate tensor from the buffer
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
        ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
        size_t size = ggml_backend_buft_get_alloc_size(buft, node);
        hn->buffer_id = buffer_id;
        hn->addr = ggml_dyn_tallocr_alloc(alloc, size, node);
        if (galloc->plan_rec) {
            if (galloc->plan_n == galloc->plan_cap) {
                galloc->plan_cap = galloc->plan_cap ? 2*galloc->plan_cap : 4096;
                galloc->plan_blocks = (struct ggml_alloc_plan_block *) realloc(galloc->plan_blocks, galloc->plan_cap*sizeof(struct ggml_alloc_plan_block));
                galloc->plan_buffer = (int *) realloc(galloc->plan_buffer, galloc->plan_cap*sizeof(int));
                galloc->plan_tensor = (const struct ggml_tensor **) realloc(galloc->plan_tensor, galloc->plan_cap*sizeof(struct ggml_tensor *));
                galloc->plan_addr = (struct buffer_address *) realloc(galloc->plan_addr, galloc->plan_cap*sizeof(struct buffer_address));
                GGML_ASSERT(galloc->plan_blocks && galloc->plan_buffer && galloc->plan_tensor && galloc->plan_addr);
            }
            // the extra space a reusing child frees early (ggml_gallocr_free_extra_space) stays in the block: a few
            // bytes of padding at most, the in-place reuse requires the same layout
            struct ggml_alloc_plan_block b = { aligned_offset(NULL, size, alloc->alignment), galloc->plan_tick++, INT64_MAX, 0, 0 };
            galloc->plan_blocks[galloc->plan_n] = b;
            galloc->plan_buffer[galloc->plan_n] = buffer_id;
            galloc->plan_tensor[galloc->plan_n] = node;
            galloc->plan_addr[galloc->plan_n] = hn->addr;
            hn->block = ++galloc->plan_n;
        }
        // DIAGNOSTIC (GGML_ALLOC_TRACE_BIG=MiB): every tensor at least that large, as it is placed
        {
            static long trace_mib = -1;
            if (trace_mib < 0) {
                trace_mib = getenv("GGML_ALLOC_TRACE_BIG") ? atol(getenv("GGML_ALLOC_TRACE_BIG")) : 0;
            }
            if (trace_mib > 0 && size >= ((size_t) trace_mib << 20)) {
                GGML_LOG_INFO("alloc big: buf%d %-40s %-12s %s [%lld,%lld,%lld,%lld] %.0f MiB at chunk %d + %.0f MiB\n", buffer_id, node->name, ggml_op_desc(node),
                        ggml_type_name(node->type), (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2],
                        (long long) node->ne[3], size / 1048576.0, hn->addr.chunk, hn->addr.offset / 1048576.0);
            }
        }
    }
}

static void ggml_gallocr_free_node(ggml_gallocr_t galloc, struct ggml_tensor * node) {
    // graph outputs are never freed
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    int buffer_id = hn->buffer_id;
    struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
    ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
    size_t size = ggml_backend_buft_get_alloc_size(buft, node);

    AT_PRINTF("%s: freeing %s at {chunk=%d, offset=%zu} (%zu bytes) - n_free_blocks = %d\n",
        __func__, node->name, hn->addr.chunk, hn->addr.offset, size, alloc->chunks[hn->addr.chunk]->n_free_blocks);
#ifdef GGML_ALLOCATOR_DEBUG
    remove_allocated_tensor(alloc, hn->addr, node);
#endif

    if (galloc->plan_rec && hn->block > 0) {
        if (galloc->plan_defer_n == galloc->plan_defer_cap) {
            galloc->plan_defer_cap = galloc->plan_defer_cap ? 2*galloc->plan_defer_cap : 256;
            galloc->plan_defer = (int *) realloc(galloc->plan_defer, galloc->plan_defer_cap*sizeof(int));
            galloc->plan_defer_mark = (int *) realloc(galloc->plan_defer_mark, galloc->plan_defer_cap*sizeof(int));
            GGML_ASSERT(galloc->plan_defer && galloc->plan_defer_mark);
        }
        galloc->plan_defer_mark[galloc->plan_defer_n] = galloc->plan_n;
        galloc->plan_defer[galloc->plan_defer_n++] = hn->block - 1;
    }
    ggml_dyn_tallocr_free_bytes(alloc, hn->addr, size);
    hn->allocated = false;
}

// the blocks deferred by ggml_gallocr_free_node end now. The walk freed them at once: a block it placed since, in their
// bytes, breaks the rule the plan keeps (a fusion of the two nodes would be refused for it, its first node computed into
// memory outside the compute buffer: ggml_cuda_elided_rescue, which a graph capture refuses), and the walk's placement
// is not kept (19 Dec.)
static void ggml_gallocr_plan_end_deferred(ggml_gallocr_t galloc) {
    for (int k = 0; k < galloc->plan_defer_n; k++) {
        const int d = galloc->plan_defer[k];
        galloc->plan_blocks[d].t1 = galloc->plan_tick++;
        const struct buffer_address ad = galloc->plan_addr[d];
        const size_t sd = galloc->plan_blocks[d].size;
        for (int b = galloc->plan_defer_mark[k]; b < galloc->plan_n && !galloc->plan_walk_clash; b++) {
            const struct buffer_address ab = galloc->plan_addr[b];
            if (galloc->plan_buffer[b] == galloc->plan_buffer[d] && ab.chunk == ad.chunk &&
                    ab.offset < ad.offset + sd && ad.offset < ab.offset + galloc->plan_blocks[b].size) {
                galloc->plan_walk_clash = true;
            }
        }
    }
    galloc->plan_defer_n = 0;
}

static int get_node_buffer_id(const int * node_buffer_ids, int i) {
    return node_buffer_ids ? node_buffer_ids[i] : 0;
}

// returns whether the graph has leafs kept for the whole graph (see below); seal_mask: the buffers whose chunks they
// seal
static bool ggml_gallocr_alloc_graph_impl(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids,
        uint32_t seal_mask) {
    // clear hash tables
    ggml_hash_set_reset(&galloc->hash_set);
    memset(galloc->hash_values, 0, sizeof(struct hash_node) * galloc->hash_set.size);
    galloc->plan_n    = 0;
    galloc->plan_tick = 0;
    galloc->plan_defer_n = 0;
    galloc->plan_walk_clash = false;

    // allocate leafs
    // these may be tensors that the application is not using in the graph, but may still want to allocate for other purposes
    bool kept_leafs = false;
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        ggml_gallocr_allocate_node(galloc, leaf, get_node_buffer_id(leaf_buffer_ids, i));
        kept_leafs = kept_leafs || ((leaf->flags & GGML_TENSOR_FLAG_INPUT) && (leaf->flags & GGML_TENSOR_FLAG_OUTPUT));
    }
    // the scheduler's pipeline copies (inputs that are also outputs: never freed) take the bottom of their chunks for
    // the whole graph: the chunks they use can be sealed at their end, so that the rest of the graph is laid out in
    // fresh chunks as without a pipeline. Below them, each later tensor was shifted by their size, and with chunks capped
    // at GGML_SCHED_BORROW_CHUNK_MB the shift opened a chunk more (qwen4exp, 2 GPUs: 3 125 -> 3 986 MiB for 144 MiB kept);
    // which layout is smaller depends on the graph (the reservation tries both, ggml_gallocr_reserve_n_impl)
    if (kept_leafs) {
        for (int b = 0; b < galloc->n_buffers && b < 32; b++) {
            if (!(seal_mask & (1u << b))) {
                continue;
            }
            struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[b];
            for (int c = 0; c < alloc->n_chunks; c++) {
                struct tallocr_chunk * chunk = alloc->chunks[c];
                if (chunk->n_free_blocks > 0 && chunk->free_blocks[chunk->n_free_blocks - 1].offset > 0) {
                    chunk->free_blocks[chunk->n_free_blocks - 1].size = 0;
                }
            }
        }
    }

    // count number of children and views
    // allocate other graph inputs and leafs first to avoid overwriting them
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];

        // TODO: better way to add external dependencies
        // GGML_OP_NONE does not appear normally in the graph nodes, but is used by ggml-backend to add dependencies to
        // control when some tensors are allocated and freed. in this case, the dependencies are in `src`, but the node
        // itself is never used and should not be considered a dependency
        if (ggml_impl_is_view(node) && node->op != GGML_OP_NONE) {
            struct ggml_tensor * view_src = node->view_src;
            ggml_gallocr_hash_get(galloc, view_src)->n_views += 1;
        }

        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_gallocr_allocate_node(galloc, graph->nodes[i], get_node_buffer_id(node_buffer_ids, i));
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }

            ggml_gallocr_hash_get(galloc, src)->n_children += 1;

            // allocate explicit inputs
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                ggml_gallocr_allocate_node(galloc, src, get_node_buffer_id(node_buffer_ids, i));
            }
        }
    }

    // allocate tensors
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int buffer_id = get_node_buffer_id(node_buffer_ids, i);

        // allocate parents (only leafs need to be allocated at this point)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            ggml_gallocr_allocate_node(galloc, parent, buffer_id);
        }

        // allocate node
        ggml_gallocr_allocate_node(galloc, node, buffer_id);
        // what the previous node freed ends after this node's output: they never share an address
        ggml_gallocr_plan_end_deferred(galloc);

        AT_PRINTF("exec: %s (%s) <= ", ggml_op_desc(node), node->name);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            AT_PRINTF("%s", parent->name);
            if (j < GGML_MAX_SRC - 1 && node->src[j + 1] != NULL) {
                AT_PRINTF(", ");
            }
        }
        AT_PRINTF("\n");

        // update parents
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
            p_hn->n_children -= 1;

            AT_PRINTF("parent %s: %d children, %d views, allocated: %d\n",
                parent->name, p_hn->n_children, p_hn->n_views, p_hn->allocated);

            if (p_hn->n_children == 0 && p_hn->n_views == 0) {
                if (ggml_impl_is_view(parent)) {
                    struct ggml_tensor * view_src = parent->view_src;
                    struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                    view_src_hn->n_views -= 1;
                    AT_PRINTF("view_src %s: %d children, %d views\n",
                        view_src->name, view_src_hn->n_children, view_src_hn->n_views);
                    if (view_src_hn->n_views == 0 && view_src_hn->n_children == 0 && view_src_hn->allocated) {
                        ggml_gallocr_free_node(galloc, view_src);
                    }
                }
                else if (p_hn->allocated) {
                    ggml_gallocr_free_node(galloc, parent);
                }
            }
            AT_PRINTF("\n");
        }
    }
    ggml_gallocr_plan_end_deferred(galloc);
    return kept_leafs;
}

// Small graphs that differ by their end only (the same step of a speculative decoder with a greedy and a sampled chain): the
// blocks of the common beginning take the places they have in the earlier graph, those of the end the lowest free place beside
// them, so that the backend's captured graphs of that beginning serve both. limit: the size not to exceed. false: not placed
static bool ggml_gallocr_share_place(ggml_gallocr_t galloc, const void * alloc, struct ggml_alloc_plan_block * blocks, int n, size_t limit, size_t * total) {
    for (int q = 0; q < GGML_ALLOC_SHARES; q++) {
        const struct ggml_alloc_share * sh = &galloc->share[(galloc->share_next + GGML_ALLOC_SHARES - 1 - q) % GGML_ALLOC_SHARES];
        if (sh->blocks == NULL || sh->alloc != alloc) {
            continue;
        }
        // the event at which the two graphs part
        int64_t t_part = INT64_MAX;
        const int n_min = MIN(n, sh->n);
        for (int k = 0; k < n_min; k++) {
            const struct ggml_alloc_plan_block * a = &blocks[k], * b = &sh->blocks[k];
            if (a->t0 >= t_part) {
                break;
            }
            if (a->t0 != b->t0 || a->size != b->size) {
                t_part = MIN(t_part, MIN(a->t0, b->t0));
                break;
            }
            if (a->t1 != b->t1) {
                t_part = MIN(t_part, MIN(a->t1, b->t1));
            }
        }
        if (n != sh->n) {
            t_part = MIN(t_part, n_min < n ? blocks[n_min].t0 : sh->blocks[n_min].t0);
        }
        int n_same = 0;
        while (n_same < n_min && blocks[n_same].t0 < t_part) {
            n_same++;
        }
        if (n_same < 200 || n - n_same > n / 10) {
            continue;
        }
        size_t top = 0;
        for (int k = 0; k < n; k++) {
            if (k < n_same) {
                blocks[k].offset = sh->blocks[k].offset;
            } else {
                size_t off = 0;
                for (bool moved = true; moved; ) {
                    moved = false;
                    for (int j = 0; j < k; j++) {
                        if (blocks[j].t0 < blocks[k].t1 && blocks[k].t0 < blocks[j].t1 &&
                                blocks[j].offset < off + blocks[k].size && off < blocks[j].offset + blocks[j].size) {
                            off   = blocks[j].offset + blocks[j].size;
                            moved = true;
                        }
                    }
                }
                blocks[k].offset = off;
            }
            blocks[k].chunk = 0;
            top = MAX(top, blocks[k].offset + blocks[k].size);
        }
        // a block of the beginning that lives longer here than there: nothing of the beginning may have taken its place
        bool clash = false;
        for (int k = 0; k < n_same && !clash; k++) {
            if (blocks[k].t1 <= sh->blocks[k].t1) {
                continue;
            }
            for (int j = 0; j < n && !clash; j++) {
                clash = j != k && blocks[j].t0 < blocks[k].t1 && blocks[k].t0 < blocks[j].t1 &&
                    blocks[j].offset < blocks[k].offset + blocks[k].size && blocks[k].offset < blocks[j].offset + blocks[j].size;
            }
        }
        if (!clash && top <= limit) {
            *total = top;
            return true;
        }
    }
    return false;
}

// the recorded blocks of the last walk placed offline (ggml_alloc_plan), per allocator (buffers of the same type share
// one): kept when the layout is smaller than the walk's own, the tensors' addresses and the chunks rewritten.
// GGML_ALLOC_PLAN_DUMP=path appends each allocator's blocks for tests/allocplan
static void ggml_gallocr_plan(ggml_gallocr_t galloc) {
    if (galloc->plan_n == 0) {
        return;
    }
    const char * dump = getenv("GGML_ALLOC_PLAN_DUMP");
    for (int i = 0; i < galloc->n_buffers; i++) {
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[i];
        bool seen = false;
        for (int j = 0; j < i; j++) {
            seen = seen || galloc->buf_tallocs[j] == alloc;
        }
        if (seen) {
            continue;
        }
        // the blocks of the buffers sharing this allocator
        int n = 0;
        for (int k = 0; k < galloc->plan_n; k++) {
            n += galloc->buf_tallocs[galloc->plan_buffer[k]] == alloc;
        }
        if (n == 0) {
            continue;
        }
        struct ggml_alloc_plan_block * blocks = (struct ggml_alloc_plan_block *) malloc(n*sizeof(struct ggml_alloc_plan_block));
        int * index = (int *) malloc(n*sizeof(int));
        if (!blocks || !index) {
            free(blocks); free(index);
            continue;
        }
        n = 0;
        for (int k = 0; k < galloc->plan_n; k++) {
            if (galloc->buf_tallocs[galloc->plan_buffer[k]] == alloc) {
                blocks[n] = galloc->plan_blocks[k];
                index[n] = k;
                n++;
            }
        }
        const size_t walk_total = ggml_dyn_tallocr_total_size(alloc);
        if (dump) {
            FILE * f = fopen(dump, "a");
            if (f) {
                fprintf(f, "allocator %s cap %zu walk %zu live_max %zu blocks %d\n", ggml_backend_buft_name(galloc->bufts[i]),
                        alloc->max_chunk_size, walk_total, alloc->live_max, n);
                for (int k = 0; k < n; k++) {
                    const struct ggml_tensor * t = galloc->plan_tensor[index[k]];
                    fprintf(f, "%zu %lld %lld %s %s %s\n", blocks[k].size, (long long) blocks[k].t0, (long long) blocks[k].t1,
                            ggml_op_desc(t), ggml_type_name(t->type), t->name[0] ? t->name : "-");
                }
                fclose(f);
            }
        }
        size_t chunk_sizes[GGML_VBUFFER_MAX_CHUNKS];
        const int64_t t_plan = ggml_time_us();
        int n_chunks = -2;
        // the same topology (every block born and freed at the same events) with blocks no larger: each fits at its
        // planned address (a graph of the same shape with fewer KV cells or tokens, the worst case planned at the
        // reservation); the chunks sized on this graph's blocks. The smallest of the plans that fit, and none when it
        // is not below the walk's own layout: the walk would then place the graph (1 Dec.: the first batch of 8 348
        // tokens of a prompt after a warm-up of 9 390 at -ub 9536, the warm-up's addresses 1 702 MiB against the walk's
        // 1 558, a plan of its own 1 513): it is planned again, from the order of a plan of that topology when it can
        // (below). GGML_ALLOC_PLAN_MEMO_ANY=1: the first plan that fits, as before
        {
            const int memo_any = getenv("GGML_ALLOC_PLAN_MEMO_ANY") ? atoi(getenv("GGML_ALLOC_PLAN_MEMO_ANY")) : 0;
            int    best_m     = -1;
            size_t best_total = 0;
            for (int m = 0; m < GGML_ALLOC_PLAN_MEMOS && !(memo_any && best_m >= 0); m++) {
                struct ggml_alloc_plan_memo * pm = &galloc->plan_memo[m];
                if (pm->blocks == NULL || pm->alloc != (const void *) alloc || pm->cap != alloc->max_chunk_size || pm->n != n) {
                    continue;
                }
                bool fits = true;
                for (int k = 0; k < n && fits; k++) {
                    fits = blocks[k].size <= pm->blocks[k].size && pm->blocks[k].t0 == blocks[k].t0 && pm->blocks[k].t1 == blocks[k].t1;
                }
                if (!fits) {
                    continue;
                }
                size_t cs[GGML_VBUFFER_MAX_CHUNKS] = {0};
                for (int k = 0; k < n; k++) {
                    cs[pm->blocks[k].chunk] = MAX(cs[pm->blocks[k].chunk], pm->blocks[k].offset + blocks[k].size);
                }
                size_t total = 0;
                for (int c = 0; c < pm->n_chunks; c++) {
                    total += cs[c];
                }
                if (best_m < 0 || total < best_total) {
                    best_m     = m;
                    best_total = total;
                }
            }
            if (best_m >= 0 && (memo_any || best_total < walk_total)) {
                const struct ggml_alloc_plan_memo * pm = &galloc->plan_memo[best_m];
                for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
                    chunk_sizes[c] = 0;
                }
                for (int k = 0; k < n; k++) {
                    blocks[k].chunk  = pm->blocks[k].chunk;
                    blocks[k].offset = pm->blocks[k].offset;
                    chunk_sizes[blocks[k].chunk] = MAX(chunk_sizes[blocks[k].chunk], blocks[k].offset + blocks[k].size);
                }
                n_chunks = pm->n_chunks;
            }
        }
        static int share_on = -1;
        if (share_on < 0) {
            share_on = !getenv("GGML_ALLOC_SHARE") || atoi(getenv("GGML_ALLOC_SHARE")) != 0;   // GGML_ALLOC_SHARE=0: each graph on its own
        }
        bool shared = false;
        if (share_on && galloc->regrow_margin && !galloc->shrink_fit) {
            struct vbuffer * vb = galloc->buffers[i];
            const size_t limit = vb != NULL && ggml_vbuffer_chunk_size(vb, 1) == 0 ? ggml_vbuffer_chunk_size(vb, 0) : 0;
            size_t total = 0;
            if (limit > 0 && ggml_gallocr_share_place(galloc, alloc, blocks, n, MIN(limit, alloc->max_chunk_size), &total)) {
                memset(chunk_sizes, 0, sizeof(chunk_sizes));
                chunk_sizes[0] = total;
                n_chunks = 1;
                shared   = true;
            }
        }
        bool memo_hit = n_chunks != -2;
        // a graph whose walk fits the buffer as it stands, and that no placement could make lend part of it back (the
        // buffer is not borrowed, or even the live maximum would not shrink it): its placement changes no byte of
        // memory, the walk's own is kept (19 Dec.: a short prompt part, 61 tokens, planned its 2 590 blocks in 32 ms
        // inside a buffer of 915 MiB, 42 MiB against the walk's 44). GGML_ALLOC_PLAN_FIT=0: planned as before
        bool keep_walk = false;
        {
            static int plan_fit = -1;
            if (plan_fit < 0) {
                plan_fit = !getenv("GGML_ALLOC_PLAN_FIT") || atoi(getenv("GGML_ALLOC_PLAN_FIT")) != 0;
            }
            struct vbuffer * vb = galloc->buffers[i];
            if (plan_fit && !memo_hit && vb != NULL && !galloc->shrink_fit && !galloc->plan_walk_clash) {
                bool fits = true;
                for (int c = 0; c < alloc->n_chunks && fits; c++) {
                    fits = c < GGML_VBUFFER_MAX_CHUNKS && ggml_dyn_tallocr_max_size(alloc, c) <= ggml_vbuffer_chunk_size(vb, c);
                }
                const size_t cur = ggml_vbuffer_size(vb);
                const bool borrowed = galloc->shrink && ggml_moe_cache.borrows && ggml_moe_cache.borrows(galloc->bufts[i]);
                const bool may_shrink = borrowed && alloc->live_max * 2 <= cur && cur - alloc->live_max >= ((size_t) 256 << 20);
                keep_walk = fits && !may_shrink;
            }
            // and when it is within 8 MiB of the live maximum, the floor of any placement: at most 8 MiB more than a plan,
            // borrowed buffers included (19 Dec.: with the MoE cache on, a short part's ubatch planned 2 591 blocks in 32 -
            // 36 ms for 65 MiB against the walk's 68, live maximum 63). GGML_ALLOC_PLAN_SLACK_MB=<n>: n MiB, 0: off
            static long slack_mb = -1;
            if (slack_mb < 0) {
                slack_mb = getenv("GGML_ALLOC_PLAN_SLACK_MB") ? atol(getenv("GGML_ALLOC_PLAN_SLACK_MB")) : 8;
            }
            if (plan_fit && !memo_hit && !keep_walk && !galloc->plan_walk_clash && slack_mb > 0 && walk_total <= alloc->live_max + ((size_t) slack_mb << 20)) {
                keep_walk = true;
            }
        }
        if (keep_walk) {
            n_chunks = -1;
            memo_hit = true;   // nothing planned, nothing recorded
        }
        int * order = (int *) malloc((n > 0 ? n : 1)*sizeof(int));
        if (order) {
            order[0] = -1;
        }
        // the same topology with larger blocks (the next batch of a prompt: the blocks that follow the depth of the KV
        // grow, the plan was made again for each batch, ~70 ms of 6.6 s at 22 260 tokens): the order of that plan places
        // this graph in one pass, kept when it is in one chunk within 1 % of the live maximum (the bound at which
        // ggml_alloc_plan stops trying orders). GGML_ALLOC_PLAN_REORDER=0: planned again
        // GGML_ALLOC_PLAN_REORDER_REL (22 Dec., on by default since 23 Dec., NVIDIA before; 0: off): the pass also kept when its total over the live maximum
        // is within 0.5 % of the full plan's own (a 19k prompt's best plan is 2.8 % over its live maximum: the 1 % bound
        // sent every new prompt size to the full plan, ~95 ms of the host before the prompt on an RTX 3090 host)
        bool   reordered   = false;
        double plan_ratio  = 0.0;
        static int reorder_rel = -1;
        if (reorder_rel < 0) {
            // 7900 XT, Qwen4 IQ4K (23 Dec.): a 40k prompt's second ubatch 75 -> 3.4 ms, a 60k's 120 -> 5.5, same placed sizes
            reorder_rel = getenv("GGML_ALLOC_PLAN_REORDER_REL") ? atoi(getenv("GGML_ALLOC_PLAN_REORDER_REL")) : 1;
        }
        if (!memo_hit && order && !getenv("GGML_ALLOC_PLAN_BY_SIZE") && !(getenv("GGML_ALLOC_PLAN_REORDER") && atoi(getenv("GGML_ALLOC_PLAN_REORDER")) == 0)) {
            for (int q = 0; q < GGML_ALLOC_PLAN_MEMOS && !reordered; q++) {
                // the latest plans first
                const struct ggml_alloc_plan_memo * pm = &galloc->plan_memo[(galloc->plan_memo_next + GGML_ALLOC_PLAN_MEMOS - 1 - q) % GGML_ALLOC_PLAN_MEMOS];
                if (pm->blocks == NULL || pm->order == NULL || pm->order[0] < 0 || pm->alloc != (const void *) alloc ||
                        pm->cap != alloc->max_chunk_size || pm->n != n) {
                    continue;
                }
                bool same = true;
                for (int k = 0; k < n && same; k++) {
                    same = pm->blocks[k].t0 == blocks[k].t0 && pm->blocks[k].t1 == blocks[k].t1;
                }
                if (!same) {
                    continue;
                }
                memcpy(order, pm->order, n*sizeof(int));
                const int nc = ggml_alloc_plan_place(blocks, n, alloc->max_chunk_size, chunk_sizes, GGML_VBUFFER_MAX_CHUNKS, 0, 0, order, 1, 0);
                const bool rel_ok = reorder_rel && pm->ratio > 0.0 && alloc->live_max > 0 &&
                    (double) chunk_sizes[0] <= (pm->ratio + 0.005) * (double) alloc->live_max;
                if (nc == 1 && (chunk_sizes[0] <= alloc->live_max + alloc->live_max / 100 || rel_ok)) {
                    n_chunks   = nc;
                    reordered  = true;
                    plan_ratio = pm->ratio;
                }
                break;   // one pass at most: the full plan otherwise
            }
        }
        if (!memo_hit) {
            // GGML_ALLOC_PLAN_BY_SIZE=1: the largest block first only, not the best of ggml_alloc_plan's orders
            if (!reordered) {
                if (order) {
                    order[0] = -1;
                }
                n_chunks = getenv("GGML_ALLOC_PLAN_BY_SIZE")
                    ? ggml_alloc_plan_order(blocks, n, alloc->max_chunk_size, chunk_sizes, GGML_VBUFFER_MAX_CHUNKS, 0, 0)
                    : ggml_alloc_plan_ex(blocks, n, alloc->max_chunk_size, chunk_sizes, GGML_VBUFFER_MAX_CHUNKS, alloc->live_max, order);
            }
            struct ggml_alloc_plan_memo * pm = &galloc->plan_memo[galloc->plan_memo_next];
            galloc->plan_memo_next = (galloc->plan_memo_next + 1) % GGML_ALLOC_PLAN_MEMOS;
            struct ggml_alloc_plan_block * copy = (struct ggml_alloc_plan_block *) realloc(pm->blocks, n*sizeof(struct ggml_alloc_plan_block));
            if (copy) {
                memcpy(copy, blocks, n*sizeof(struct ggml_alloc_plan_block));
                pm->blocks = copy;
                free(pm->order);
                pm->order = order;
                order = NULL;
                pm->alloc = alloc;
                pm->cap = alloc->max_chunk_size;
                pm->n = n;
                pm->n_chunks = n_chunks;
                memcpy(pm->chunk_sizes, chunk_sizes, sizeof(chunk_sizes));
                if (!reordered) {
                    size_t tot = 0;
                    for (int c = 0; c < n_chunks; c++) {
                        tot += chunk_sizes[c];
                    }
                    plan_ratio = alloc->live_max > 0 && n_chunks > 0 ? (double) tot / (double) alloc->live_max : 0.0;
                }
                pm->ratio = plan_ratio;
            }
        }
        const double plan_ms = (ggml_time_us() - t_plan) / 1000.0;
        size_t plan_total = 0;
        for (int c = 0; c < n_chunks; c++) {
            plan_total += chunk_sizes[c];
        }
        const bool placed = n_chunks > 0 && (shared || plan_total < walk_total);
        if (placed) {
            // the addresses: every tensor of a block (the block's owner and the children reusing it in place)
            for (size_t h = 0; h < galloc->hash_set.size; h++) {
                if (!ggml_bitset_get(galloc->hash_set.used, h)) {
                    continue;
                }
                struct hash_node * hn = &galloc->hash_values[h];
                if (hn->block <= 0 || galloc->buf_tallocs[hn->buffer_id] != alloc) {
                    continue;
                }
                // the plan's index of this block: blocks of this allocator in recording order
                int lo = 0, hi = n - 1, b = -1;
                while (lo <= hi) {
                    const int mid = (lo + hi) / 2;
                    if (index[mid] == hn->block - 1) { b = mid; break; }
                    if (index[mid] < hn->block - 1) lo = mid + 1; else hi = mid - 1;
                }
                GGML_ASSERT(b >= 0);
                hn->addr.chunk  = blocks[b].chunk;
                hn->addr.offset = blocks[b].offset;
            }
            // the chunks
            const size_t live_max = alloc->live_max;
            ggml_dyn_tallocr_reset(alloc);
            for (int c = 0; c < n_chunks; c++) {
                const int id = ggml_dyn_tallocr_new_chunk(alloc, 0);
                GGML_ASSERT(id == c);
                alloc->chunks[c]->max_size = MAX(chunk_sizes[c], alloc->alignment);
            }
            alloc->live_max = live_max;
            if (getenv("GGML_ALLOC_TRACE_BUFS")) {
                GGML_LOG_INFO("alloc plan: %s %d blocks: %.0f MiB placed in %d chunks, walk order %.0f MiB, live max %.0f MiB, %.2f ms%s\n",
                        ggml_backend_buft_name(galloc->bufts[i]), n, plan_total/1048576.0, n_chunks, walk_total/1048576.0, live_max/1048576.0, plan_ms,
                        memo_hit ? " (reused)" : reordered ? " (the order of an earlier plan)" : "");
            }
        }
        if (share_on && galloc->regrow_margin && !shared) {
            bool one = true;
            for (int k = 0; k < n && one; k++) {
                if (!placed) {
                    blocks[k].chunk  = galloc->plan_addr[index[k]].chunk;
                    blocks[k].offset = galloc->plan_addr[index[k]].offset;
                }
                one = blocks[k].chunk == 0;
            }
            if (one) {
                struct ggml_alloc_share * sh = &galloc->share[galloc->share_next];
                galloc->share_next = (galloc->share_next + 1) % GGML_ALLOC_SHARES;
                free(sh->blocks);
                sh->alloc  = alloc;
                sh->n      = n;
                sh->blocks = blocks;
                blocks     = NULL;
            }
        }
        free(blocks);
        free(index);
        free(order);
    }
}

static bool ggml_gallocr_reserve_n_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, bool no_alloc) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    // add 25% margin to avoid hash collisions
    min_hash_size += min_hash_size / 4;

    // initialize hash table
    if (galloc->hash_set.size < min_hash_size) {
        ggml_hash_set_free(&galloc->hash_set);
        galloc->hash_set = ggml_hash_set_new(min_hash_size);
        GGML_ASSERT(galloc->hash_set.keys != NULL);

        free(galloc->hash_values);
        galloc->hash_values = malloc(sizeof(struct hash_node) * galloc->hash_set.size);
        GGML_ASSERT(galloc->hash_values != NULL);
    }

    // reset allocators; a type's largest chunk read again: a borrowing type's follows the lender (the bands lend their
    // free room in one piece, known once the cache has set its zones, after the allocator was created)
    for (int i = 0; i < galloc->n_buffers; i++) {
        galloc->buf_tallocs[i]->max_chunk_size = MIN(ggml_backend_buft_get_max_size(galloc->bufts[i]), SIZE_MAX/2);
        ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }

    // allocate in hash table; the walk's blocks recorded for the offline placement (ggml_gallocr_plan),
    // GGML_ALLOC_PLAN=0: the walk's placement as before
    const int64_t t_reserve = ggml_time_us();
    static int plan_env = -1;
    if (plan_env < 0) {
        plan_env = !getenv("GGML_ALLOC_PLAN") || atoi(getenv("GGML_ALLOC_PLAN")) != 0;
    }
    const bool plan_on = plan_env != 0;
    galloc->plan_rec = plan_on;
    const bool kept_leafs = ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, UINT32_MAX);
    if (kept_leafs) {
        // the pipeline copies' chunks sealed or not, per buffer: the smaller layout (see ggml_gallocr_alloc_graph_impl)
        const int n_buf = MIN(galloc->n_buffers, 32);
        size_t sealed[32];
        for (int b = 0; b < n_buf; b++) {
            sealed[b] = ggml_dyn_tallocr_total_size(galloc->buf_tallocs[b]);
        }
        for (int i = 0; i < galloc->n_buffers; i++) {
            ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
        }
        ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, 0);
        uint32_t mask = 0;
        for (int b = 0; b < n_buf; b++) {
            if (sealed[b] < ggml_dyn_tallocr_total_size(galloc->buf_tallocs[b])) {
                mask |= 1u << b;
            }
        }
        if (mask != 0) {
            for (int i = 0; i < galloc->n_buffers; i++) {
                ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
            }
            ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, mask);
        }
    }
    galloc->plan_rec = false;
    const int64_t t_walk = ggml_time_us();
    if (plan_on) {
        ggml_gallocr_plan(galloc);
    }
    if (getenv("GGML_ALLOC_TRACE_BUFS")) {
        const int64_t t_end = ggml_time_us();
        GGML_LOG_INFO("alloc reserve: %d nodes, walk %.2f ms, plan %.2f ms\n", graph->n_nodes, (t_walk - t_reserve)/1000.0, (t_end - t_walk)/1000.0);
    }

    // set the node_allocs from the hash table
    if (galloc->n_nodes < graph->n_nodes) {
        free(galloc->node_allocs);
        galloc->node_allocs = calloc(graph->n_nodes, sizeof(struct node_alloc));
        GGML_ASSERT(galloc->node_allocs != NULL);
    }
    galloc->n_nodes = graph->n_nodes;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        if (node->view_src || node->data) {
            node_alloc->dst.buffer_id = -1;
            node_alloc->dst.addr = GGML_BUFFER_ADDRESS_INVALID;
            node_alloc->dst.size_max = 0;
        } else {
            struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
            node_alloc->dst.buffer_id = hn->buffer_id;
            node_alloc->dst.addr = hn->addr;
            node_alloc->dst.size_max  = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (!src || src->view_src || src->data) {
                node_alloc->src[j].buffer_id = -1;
                node_alloc->src[j].addr = GGML_BUFFER_ADDRESS_INVALID;
                node_alloc->src[j].size_max = 0;
            } else {
                struct hash_node * hn = ggml_gallocr_hash_get(galloc, src);
                node_alloc->src[j].buffer_id = hn->buffer_id;
                node_alloc->src[j].addr = hn->addr;
                node_alloc->src[j].size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], src);
            }
        }
    }
    if (galloc->n_leafs < graph->n_leafs) {
        free(galloc->leaf_allocs);
        galloc->leaf_allocs = calloc(graph->n_leafs, sizeof(galloc->leaf_allocs[0]));
        GGML_ASSERT(galloc->leaf_allocs != NULL);
    }
    galloc->n_leafs = graph->n_leafs;
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct hash_node * hn = ggml_gallocr_hash_get(galloc, leaf);
        if (leaf->view_src || leaf->data) {
            galloc->leaf_allocs[i].leaf.buffer_id = -1;
            galloc->leaf_allocs[i].leaf.addr = GGML_BUFFER_ADDRESS_INVALID;
            galloc->leaf_allocs[i].leaf.size_max = 0;
        } else {
            galloc->leaf_allocs[i].leaf.buffer_id = hn->buffer_id;
            galloc->leaf_allocs[i].leaf.addr = hn->addr;
            galloc->leaf_allocs[i].leaf.size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], leaf);
        }
    }

    // reallocate buffers if needed
    for (int i = 0; i < galloc->n_buffers; i++) {
        // if the buffer type is used multiple times, we reuse the same buffer
        for (int j = 0; j < i; j++) {
            if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                galloc->buffers[i] = galloc->buffers[j];
                break;
            }
        }

        // even if there are no tensors allocated in this buffer, we still need to allocate it to initialize views
        bool realloc = galloc->buffers[i] == NULL;
        // a buffer borrowed from a cache is returned when a graph needs much less of it (below)
        const bool shrink = galloc->shrink && !no_alloc && galloc->buffers[i] && ggml_moe_cache.borrows && ggml_moe_cache.borrows(galloc->bufts[i]);
        size_t new_size = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            size_t cur_chunk_size = galloc->buffers[i] ? ggml_vbuffer_chunk_size(galloc->buffers[i], c) : 0;
            size_t new_chunk_size = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
            new_size += new_chunk_size;
            if (new_chunk_size > cur_chunk_size) {
                realloc = true;
            }
        }
        // returned only when the graph needs half of it or less and that frees 256 MiB or more: the prompt's
        // buffers (GiB) when generation starts, not the tens of MiB a speculative decoder's verification batch
        // varies by (1 to 4 tokens: 16 to 40 MiB here). A reallocation moves the tensors, and the graph of
        // another draft length could no longer be replayed; 24 MiB back in the cache would be ~0.06 point of hits
        const size_t cur_size = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
        bool shrinking = false;
        if (shrink && !realloc && (new_size * 2 <= cur_size || galloc->shrink_fit) && cur_size - new_size >= ((size_t) 256 << 20)) {
            realloc = true;
            shrinking = true;
        }
        // a buffer that grows keeps every chunk at least at its size: graphs of different shapes needing more in
        // different chunks (the verification batches of a speculative decoder) otherwise reallocated it at
        // every change of shape; it settles at the largest of them
        // A borrowed chunk that grows takes a margin of its size, 128 MiB at most: the MTP draft's prompt batches need a
        // little more at each batch as the context fills (+0.5 MiB per 256 tokens at 256k), one loan and one return each
        // time; the margin (its own size for a small buffer: doubling) bounds the reallocations to a few per prompt (2 or
        // 3 for a 250k prompt). Doubling a prompt's buffer (GiB) lent 2.2 to 2.6 GiB more for its last ubatch, needing a
        // few MiB more than the first (chunks of 1 GiB capped it before the bands' single chunk)
        const bool borrowed = galloc->buffers[i] && ggml_moe_cache.borrows && ggml_moe_cache.borrows(galloc->bufts[i]);
        size_t need[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
        bool has_need = false;
        if (realloc && !shrinking && galloc->buffers[i]) {
            for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
                struct tallocr_chunk * chunk = galloc->buf_tallocs[i]->chunks[c];
                const size_t cur_chunk_size = ggml_vbuffer_chunk_size(galloc->buffers[i], c);
                need[c] = MAX(chunk->max_size, cur_chunk_size);
                has_need = has_need || borrowed;
                if (borrowed && cur_chunk_size > 0 && chunk->max_size > cur_chunk_size) {
                    const size_t margin = MIN(cur_chunk_size, (size_t) 128 << 20);
                    chunk->max_size = MAX(chunk->max_size, MIN(cur_chunk_size + margin, galloc->buf_tallocs[i]->max_chunk_size));
                } else if (galloc->regrow_margin && cur_chunk_size > 0 && chunk->max_size > cur_chunk_size) {
                    // a small graphs' allocator that grows again (ggml_gallocr_set_regrow_margin): a quarter more than
                    // needed, 1 to 4 MiB (the host buffer of the draft's inputs grew from 0.07 to 0.10 MiB)
                    const size_t margin = MIN(MAX(chunk->max_size / 4, (size_t) 1 << 20), (size_t) 4 << 20);
                    chunk->max_size = MIN(chunk->max_size + margin, MAX(chunk->max_size, galloc->buf_tallocs[i]->max_chunk_size));
                }
                chunk->max_size = MAX(chunk->max_size, cur_chunk_size);
            }
        }
        if (realloc) {
#ifndef NDEBUG
            {
                size_t cur_size = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
                if (cur_size > 0) {
                    GGML_LOG_DEBUG("%s: reallocating %s buffer from size %.02f MiB to %.02f MiB\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), cur_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
                }
            }
#endif
            {   // DIAGNOSTIC GGML_ALLOC_GEN_LOG=1: every reallocation (the kept plans of this allocator are lost)
                static int gen_log = -1;
                if (gen_log < 0) gen_log = getenv("GGML_ALLOC_GEN_LOG") != NULL;
                if (gen_log) {
                    GGML_LOG_INFO("alloc gen: %p buffer %d (%s) reallocated, %.2f -> %.2f MiB%s, generation %llu\n", (void *) galloc, i,
                            ggml_backend_buft_name(galloc->bufts[i]), (galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0) / 1048576.0,
                            new_size / 1048576.0, shrinking ? " (shrink)" : "", (unsigned long long) galloc->generation + 1);
                }
            }
            if (galloc->before_free && galloc->buffers[i]) {
                galloc->before_free(galloc->before_free_data);
            }
            galloc->generation++;
            ggml_vbuffer_free(galloc->buffers[i]);
            if (no_alloc) {
                galloc->buffers[i] = NULL;
            } else {
                galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], galloc->buf_tallocs[i], GGML_BACKEND_BUFFER_USAGE_COMPUTE,
                        has_need ? need : NULL);
                if (galloc->buffers[i] == NULL) {
                    GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
                    return false;
                }
            }
        }
    }

    return true;
}

void ggml_gallocr_reserve_n_size(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += galloc->buf_tallocs[i]->chunks[c]->max_size;
        }
    }
}

void ggml_gallocr_reserve_n_live(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = galloc->buf_tallocs[i]->live_max;
    }
}

bool ggml_gallocr_reserve_n(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false);
}

uint64_t ggml_gallocr_get_generation(ggml_gallocr_t galloc) {
    return galloc->generation;
}

void ggml_gallocr_set_regrow_margin(ggml_gallocr_t galloc, bool on) {
    galloc->regrow_margin = on;
}

void ggml_gallocr_set_shrink(ggml_gallocr_t galloc, bool shrink) {
    galloc->shrink = shrink;
}

bool ggml_gallocr_borrowed(ggml_gallocr_t galloc) {
    bool any = false;
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (!galloc->buffers[i] || ggml_backend_buft_is_host(galloc->bufts[i])) {
            continue;
        }
        if (!ggml_moe_cache.borrows || !ggml_moe_cache.borrows(galloc->bufts[i])) {
            return false;
        }
        any = true;
    }
    return any;
}

// the buffers borrowed from a cache go back to it now; the next graph reserves its own again (the generation changes:
// no kept allocation is valid any more)
void ggml_gallocr_release_borrowed(ggml_gallocr_t galloc) {
    if (!ggml_moe_cache.borrows) {
        return;
    }
    bool any = false;
    for (int i = 0; i < galloc->n_buffers; i++) {
        struct vbuffer * buf = galloc->buffers[i];
        if (!buf || !ggml_moe_cache.borrows(galloc->bufts[i])) {
            continue;
        }
        for (int j = 0; j < galloc->n_buffers; j++) {
            if (galloc->buffers[j] == buf) {
                galloc->buffers[j] = NULL;
            }
        }
        ggml_vbuffer_free(buf);
        any = true;
    }
    if (any) {
        galloc->generation++;
        if (getenv("GGML_ALLOC_GEN_LOG")) {
            GGML_LOG_INFO("alloc gen: %p borrowed buffers released, generation %llu\n", (void *) galloc, (unsigned long long) galloc->generation);
        }
    }
}

void ggml_gallocr_set_before_free(ggml_gallocr_t galloc, void (*fn)(void *), void * user_data) {
    galloc->before_free      = fn;
    galloc->before_free_data = user_data;
}

void ggml_gallocr_set_shrink_fit(ggml_gallocr_t galloc, bool fit) {
    galloc->shrink_fit = fit;
}

bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph *graph) {
    return ggml_gallocr_reserve_n(galloc, graph, NULL, NULL);
}

static void ggml_gallocr_init_tensor(ggml_gallocr_t galloc, struct ggml_tensor * tensor, struct tensor_alloc * tensor_alloc) {
    int buffer_id = tensor_alloc->buffer_id;
    assert(tensor->data || tensor->view_src || ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);

    if (tensor->view_src != NULL) {
        if (tensor->buffer == NULL) {
            assert(tensor_alloc->addr.offset == SIZE_MAX);
            if (tensor->view_src->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
            ggml_backend_view_init(tensor);
        }
    } else {
        if (tensor->data == NULL) {
            assert(tensor_alloc->addr.offset != SIZE_MAX);
            assert(ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);
            ggml_vbuffer_tensor_alloc(galloc->buffers[buffer_id], tensor, tensor_alloc->addr);
        } else {
            if (tensor->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
        }
    }
}

static bool ggml_gallocr_node_needs_realloc(ggml_gallocr_t galloc, struct ggml_tensor * node, struct tensor_alloc * talloc) {
    size_t node_size = 0;
    if (!node->data && !node->view_src) {
        // If we previously had data but don't now then reallocate
        if (talloc->buffer_id < 0) {
            return false;
        }
        node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[talloc->buffer_id], node);
    }
    return talloc->size_max >= node_size;
}

static bool ggml_gallocr_needs_realloc(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (galloc->n_nodes != graph->n_nodes) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of nodes\n", __func__);
#endif
        return true;
    }

    if (galloc->n_leafs != graph->n_leafs) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of leafs\n", __func__);
#endif
        return true;
    }

    // a leaf no node reads (an input kept allocated for its setter) is only checked here: if it grew,
    // its previous slot would let it overflow onto its neighbours
    for (int i = 0; i < graph->n_leafs; i++) {
        if (!ggml_gallocr_node_needs_realloc(galloc, graph->leafs[i], &galloc->leaf_allocs[i].leaf)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: leaf %s is not valid\n", __func__, graph->leafs[i]->name);
#endif
            return true;
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (!ggml_gallocr_node_needs_realloc(galloc, node, &node_alloc->dst)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: node %s is not valid\n", __func__, node->name);
#endif
            return true;
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            if (!ggml_gallocr_node_needs_realloc(galloc, src, &node_alloc->src[j])) {
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: src %d (%s) of node %s is not valid\n", __func__, j, src->name, node->name);
#endif
                return true;
            }
        }
    }

    return false;
}

bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (ggml_gallocr_needs_realloc(galloc, graph)) {
        if (galloc->n_buffers == 1) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: reallocating buffers automatically\n", __func__);
#endif
            if (!ggml_gallocr_reserve(galloc, graph)) {
                return false;
            }
        } else {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: cannot reallocate multi buffer graph automatically, call reserve\n", __func__);
#endif
            return false;
        }
    }

    // a failed reservation leaves the assignments of its graph without a buffer
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] == NULL) {
            return false;
        }
    }

    // reset buffers
    for (int i = 0; i < galloc->n_buffers; i++) {
        ggml_vbuffer_reset(galloc->buffers[i]);
    }

    // allocate the graph tensors from the previous assignments
    // leafs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &galloc->leaf_allocs[i];
        ggml_gallocr_init_tensor(galloc, leaf, &leaf_alloc->leaf);
    }
    // nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            ggml_gallocr_init_tensor(galloc, src, &node_alloc->src[j]);
        }
        ggml_gallocr_init_tensor(galloc, node, &node_alloc->dst);
    }

    return true;
}

size_t ggml_gallocr_get_lent_size(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);
    struct vbuffer * buf = galloc->buffers[buffer_id];
    if (buf == NULL || !ggml_moe_cache.lent) {
        return 0;
    }
    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buffers[i] == buf) {
            return 0;
        }
    }
    size_t size = 0;
    for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[c]; c++) {
        if (ggml_moe_cache.lent(buf->chunks[c])) {
            size += ggml_backend_buffer_get_size(buf->chunks[c]);
        }
    }
    return size;
}

size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);

    if (galloc->buffers[buffer_id] == NULL) {
        return 0;
    }

    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buffers[i] == galloc->buffers[buffer_id]) {
            // this buffer is the same as a previous one due to the same buffer type being used multiple times
            // only return the buffer size the first time it appears to avoid double counting
            return 0;
        }
    }

    return ggml_vbuffer_size(galloc->buffers[buffer_id]);
}

// utils

static struct ggml_tensor ** ggml_backend_alloc_ctx_tensors_from_buft_collect(
        struct ggml_context * ctx, int * n_tensors) {
    int n = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        n++;
    }
    *n_tensors = n;
    if (n == 0) {
        return NULL;
    }

    struct ggml_tensor ** tensors = (struct ggml_tensor **) malloc(n * sizeof(struct ggml_tensor *));
    if (tensors == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, n * sizeof(struct ggml_tensor *));
        return NULL;
    }
    int i = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        tensors[i++] = t;
    }
    return tensors;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return NULL;
    }

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, n_tensors);
    free(tensors);
    return buffer;
}

size_t ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return 0;
    }

    size_t nbytes_total = ggml_backend_buft_get_alloc_size_n(buft, tensors, n_tensors);
    free(tensors);
    return nbytes_total;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend) {
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
}
