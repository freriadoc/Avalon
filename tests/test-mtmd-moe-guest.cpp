// The clip encoder's compute buffer and the MoE cache, on the real scheduler with host-only stand-ins: a fake
// GPU whose graphs the CPU computes, and a fake cache whose buffer type borrows from it and falls back to a plain
// allocation, as ggml-cuda's borrowed type does. Counts every allocation and free and logs the order of the calls.
// The clip encoder itself runs too, a tiny llava model written by the test on the fake GPU. Host only: no GPU is opened
// (the build has no GPU backend: the fake cache replaces the provider's table).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-backend-moe-cache.h"
#include "ggml-cpu.h"

#include "gguf.h"

#include "clip.h"
#include "clip-impl.h"
#include "clip-moe-guest.h"
#include "mtmd.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unistd.h>
#include <map>
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

//
// the fake cache
//

static struct {
    bool lend     = true;  // borrow returns memory
    bool plain_ok = true;  // the plain allocation succeeds
    bool fail_compute = false;

    int plain_allocs = 0, plain_frees = 0;
    int borrows = 0, give_backs = 0;
    int sessions = 0;
    void * foreign = nullptr; // a session that does not hold the fake GPU
    std::map<void *, size_t> loans;
    std::vector<std::string> log;
    std::vector<std::string> lines; // clip's and mtmd's log

    void clear() {
        plain_allocs = plain_frees = borrows = give_backs = 0;
        log.clear();
        lines.clear();
    }
    bool logged(const std::string & text) const {
        for (const std::string & l : lines) {
            if (l.find(text) != std::string::npos) {
                return true;
            }
        }
        return false;
    }
    int plain_live()  const { return plain_allocs - plain_frees; }
    int borrow_live() const { return borrows - give_backs; }
} fc;

struct fake_buffer {
    void * ptr;
    bool   borrowed;
    void * session;
    void * backend;
};

// The tensor allocator budgets rounded tensor sizes assuming an aligned base.
static size_t fake_buft_alignment(ggml_backend_buffer_type_t) { return 64; }

static void * fake_alloc_zeroed(size_t bytes) {
    void * ptr = nullptr;
    if (posix_memalign(&ptr, fake_buft_alignment(nullptr), bytes) != 0) {
        std::abort();
    }
    return std::memset(ptr, 0, bytes);
}

static void * fake_borrow(void * session, void * backend, size_t bytes) {
    (void) session; (void) backend;
    if (!fc.lend) {
        return nullptr;
    }
    fc.borrows++;
    fc.log.push_back("borrow");
    void * ptr = fake_alloc_zeroed(bytes);
    fc.loans[ptr] = bytes;
    return ptr;
}

static void fake_give_back(void * session, void * backend, void * ptr) {
    (void) session; (void) backend;
    fc.give_backs++;
    fc.log.push_back("give_back");
    fc.loans.erase(ptr);
    std::free(ptr);
}

static void fake_buffer_free(ggml_backend_buffer_t buffer) {
    fake_buffer * fb = (fake_buffer *) buffer->context;
    if (fb->borrowed) {
        ggml_moe_cache.give_back(fb->session, fb->backend, fb->ptr);
    } else {
        fc.plain_frees++;
        std::free(fb->ptr);
    }
    delete fb;
}

static void * fake_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((fake_buffer *) buffer->context)->ptr;
}

static void fake_buffer_memset_tensor(ggml_backend_buffer_t, ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    std::memset((char *) t->data + offset, value, size);
}

static void fake_buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    std::memcpy((char *) t->data + offset, data, size);
}

static void fake_buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offset, size_t size) {
    std::memcpy(data, (const char *) t->data + offset, size);
}

static void fake_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    std::memset(((fake_buffer *) buffer->context)->ptr, value, buffer->size);
}

static const ggml_backend_buffer_i fake_buffer_i = {
    /* .free_buffer   = */ fake_buffer_free,
    /* .get_base      = */ fake_buffer_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ fake_buffer_memset_tensor,
    /* .set_tensor    = */ fake_buffer_set_tensor,
    /* .get_tensor    = */ fake_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ fake_buffer_clear,
    /* .reset         = */ nullptr,
};

static ggml_backend_buffer_type fake_plain_buft;

static ggml_backend_buffer_t fake_plain_alloc(ggml_backend_buffer_type_t, size_t size) {
    if (!fc.plain_ok) {
        return nullptr;
    }
    fc.plain_allocs++;
    fake_buffer * fb = new fake_buffer { fake_alloc_zeroed(size), false, nullptr, nullptr };
    return ggml_backend_buffer_init(&fake_plain_buft, fake_buffer_i, fb, size);
}

static const char * fake_buft_name(ggml_backend_buffer_type_t) { return "FAKEGPU"; }

// the borrowed type of one session (ggml_backend_cuda_borrowed_buffer_type): the cache first, a plain buffer otherwise
struct fake_borrowed_ctx {
    void * session;
    void * backend;
};

static ggml_backend_buffer_t fake_borrowed_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    fake_borrowed_ctx * ctx = (fake_borrowed_ctx *) buft->context;
    void * ptr = ggml_moe_cache.borrow(ctx->session, ctx->backend, size);
    if (!ptr) {
        return fake_plain_alloc(&fake_plain_buft, size);
    }
    fake_buffer * fb = new fake_buffer { ptr, true, ctx->session, ctx->backend };
    return ggml_backend_buffer_init(&fake_plain_buft, fake_buffer_i, fb, size);
}

static std::vector<ggml_backend_buffer_type *> fake_borrowed_bufts;

static bool fake_borrows(ggml_backend_buffer_type_t buft) {
    return buft->iface.alloc_buffer == fake_borrowed_alloc;
}

//
// the fake GPU: its own buffer types, the CPU's ops, the CPU computes its graphs
//

static ggml_backend_t cpu = nullptr;

static const char * fake_dev_name(ggml_backend_dev_t) { return "FAKEGPU"; }
static void fake_dev_memory(ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = (size_t) 1 << 30; }
static enum ggml_backend_dev_type fake_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void fake_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    std::memset(props, 0, sizeof(*props));
    props->name = props->description = fake_dev_name(dev);
    props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
}
static ggml_backend_buffer_type_t fake_dev_buft(ggml_backend_dev_t) { return &fake_plain_buft; }
static ggml_backend_t fake_backend_new(const char * name);
static ggml_backend_t fake_dev_init(ggml_backend_dev_t, const char *) { return fake_backend_new("clip"); }
static bool fake_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return ggml_backend_supports_op(cpu, op);
}
static bool fake_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &fake_plain_buft || fake_borrows(buft);
}

static ggml_backend_device fake_dev = {
    /* .iface = */ {
        /* .get_name             = */ fake_dev_name,
        /* .get_description      = */ fake_dev_name,
        /* .get_memory           = */ fake_dev_memory,
        /* .get_type             = */ fake_dev_type,
        /* .get_props            = */ fake_dev_props,
        /* .init_backend         = */ fake_dev_init,
        /* .get_buffer_type      = */ fake_dev_buft,
        /* .get_host_buffer_type = */ nullptr,
        /* .buffer_from_host_ptr = */ nullptr,
        /* .supports_op          = */ fake_dev_supports_op,
        /* .supports_buft        = */ fake_dev_supports_buft,
        /* .offload_op           = */ nullptr,
        /* .event_new            = */ nullptr,
        /* .event_free           = */ nullptr,
        /* .event_synchronize    = */ nullptr,
    },
    /* .reg     = */ nullptr,
    /* .context = */ nullptr,
};

static const char * fake_backend_name(ggml_backend_t backend) { return (const char *) backend->context; }
static void fake_backend_free(ggml_backend_t backend) { delete backend; }

static void fake_backend_synchronize(ggml_backend_t backend) {
    fc.log.push_back(std::string("sync:") + fake_backend_name(backend));
}

static ggml_status fake_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    fc.log.push_back(std::string("compute:") + fake_backend_name(backend));
    if (fc.fail_compute) {
        return GGML_STATUS_FAILED;
    }
    return ggml_backend_graph_compute(cpu, graph);
}

static ggml_guid fake_guid = { 0x5e, 0xc0, 0x37 };

static ggml_backend_t fake_backend_new(const char * name) {
    ggml_backend_i iface = {};
    iface.get_name      = fake_backend_name;
    iface.free          = fake_backend_free;
    iface.synchronize   = fake_backend_synchronize;
    iface.graph_compute = fake_backend_graph_compute;
    return new ggml_backend { &fake_guid, iface, &fake_dev, const_cast<char *>(name) };
}

static void * fake_session_create(void * const *, int, const ggml_moe_cache_config *) {
    fc.sessions++;
    return new int(fc.sessions);
}

static void fake_session_destroy(void * session) {
    delete (int *) session;
}

static ggml_backend_buffer_type_t fake_compute_buffer_type(void * session, void * backend) {
    if (session == fc.foreign || ggml_backend_get_device((ggml_backend_t) backend) != &fake_dev) {
        return nullptr;
    }
    for (ggml_backend_buffer_type * buft : fake_borrowed_bufts) {
        const fake_borrowed_ctx * ctx = (const fake_borrowed_ctx *) buft->context;
        if (ctx->session == session && ctx->backend == backend) {
            return buft;
        }
    }
    ggml_backend_buffer_type * buft = new ggml_backend_buffer_type { fake_plain_buft.iface, &fake_dev, new fake_borrowed_ctx { session, backend } };
    buft->iface.alloc_buffer = fake_borrowed_alloc;
    fake_borrowed_bufts.push_back(buft);
    return buft;
}

static void fake_prefill_unpin(void *) {
    fc.log.push_back("unpin");
}

static bool fake_stats(void * session, ggml_moe_cache_stats * out) {
    (void) session;
    std::memset(out, 0, sizeof(*out));
    out->n_devices = 1;
    for (const auto & loan : fc.loans) {
        out->devices[0].loan_bytes += loan.second;
    }
    return true;
}

static void fake_cache_register() {
    fake_plain_buft = ggml_backend_buffer_type {
        /* .iface = */ {
            /* .get_name         = */ fake_buft_name,
            /* .alloc_buffer     = */ fake_plain_alloc,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ fake_buft_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr,
        },
        /* .device  = */ &fake_dev,
        /* .context = */ nullptr,
    };
    ggml_moe_cache.session_create      = fake_session_create;
    ggml_moe_cache.session_destroy     = fake_session_destroy;
    ggml_moe_cache.compute_buffer_type = fake_compute_buffer_type;
    ggml_moe_cache.borrow              = fake_borrow;
    ggml_moe_cache.give_back           = fake_give_back;
    ggml_moe_cache.borrows             = fake_borrows;
    ggml_moe_cache.prefill_unpin       = fake_prefill_unpin;
    ggml_moe_cache.stats               = fake_stats;
}

//
// a scheduler as clip makes it, and an encode as clip_encode runs it
//

static ggml_backend_sched_t sched_new(ggml_backend_t gpu) {
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_buffer_type_t bufts[2] = { ggml_backend_get_default_buffer_type(gpu), ggml_backend_get_default_buffer_type(cpu) };
    return ggml_backend_sched_new(backends, bufts, 2, 64, false, true);
}

struct graph_ctx {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_tensor  * inp = nullptr;
    ggml_tensor  * out = nullptr;

    // out = 2 (x*x + x), an "image" of n rows, all of it on the GPU
    graph_ctx(ggml_backend_sched_t sched, ggml_backend_t gpu, int64_t n) {
        ggml_init_params params = { ggml_tensor_overhead()*16 + ggml_graph_overhead_custom(64, false), nullptr, true };
        ctx = ggml_init(params);
        inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, n);
        ggml_set_input(inp);
        ggml_tensor * sq  = ggml_mul(ctx, inp, inp);
        ggml_tensor * sum = ggml_add(ctx, sq, inp);
        out = ggml_scale(ctx, sum, 2.0f);
        ggml_set_output(out);
        gf = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(gf, out);
        for (ggml_tensor * t : { inp, sq, sum, out }) {
            ggml_backend_sched_set_tensor_backend(sched, t, gpu);
        }
    }
    ~graph_ctx() { ggml_free(ctx); }
};

// clip_encode's steps: reset, build, alloc, inputs, compute, read the output; a guest lends its buffers for that long
static bool encode(ggml_backend_sched_t sched, ggml_backend_t gpu, int64_t n, bool guest = false) {
    ggml_backend_sched_reset(sched);
    graph_ctx g(sched, gpu, n);
    clip_moe_guest moe;
    moe.session = guest ? ggml_backend_sched_get_moe_cache(sched) : nullptr;
    clip_moe_loan loan(sched, moe);
    if (!ggml_backend_sched_alloc_graph(sched, g.gf)) {
        return false;
    }
    std::vector<float> x(64*n), y(64*n);
    for (size_t i = 0; i < x.size(); i++) {
        x[i] = (float) (i % 7) - 3.0f;
    }
    ggml_backend_tensor_set(g.inp, x.data(), 0, ggml_nbytes(g.inp));
    if (ggml_backend_sched_graph_compute(sched, g.gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(g.out, y.data(), 0, ggml_nbytes(g.out));
    for (size_t i = 0; i < x.size(); i++) {
        if (y[i] != 2.0f*(x[i]*x[i] + x[i])) {
            return false;
        }
    }
    return true;
}

//
// what the scheduler does today (characterization)
//

// clip's own session (the off-switch): the borrow is refused (no budget), the buffer falls back to a plain allocation
// and is kept for the next encode
static void test_own_session_keeps_buffer() {
    ggml_backend_t gpu = fake_backend_new("clip");
    ggml_backend_sched_t sched = sched_new(gpu);
    fc.clear();
    fc.lend = false;

    CHECK(encode(sched, gpu, 256));
    CHECK(fc.plain_allocs == 1 && fc.plain_live() == 1 && fc.borrows == 0);
    CHECK(ggml_backend_sched_compute_borrowed(sched)); // the type borrows, even when it fell back
    CHECK(encode(sched, gpu, 256));
    CHECK(fc.plain_allocs == 1 && fc.plain_live() == 1); // kept, not allocated again

    ggml_backend_sched_free(sched);
    CHECK(fc.plain_live() == 0);
    delete gpu;
}

// sharing the owner's session frees what the warmup reserved: nothing is held until an image comes
static void test_share_frees_warmup() {
    ggml_backend_t owner_gpu = fake_backend_new("owner");
    ggml_backend_t gpu       = fake_backend_new("clip");
    ggml_backend_sched_t owner = sched_new(owner_gpu);
    ggml_backend_sched_t sched = sched_new(gpu);
    fc.clear();
    fc.lend = false;

    {
        graph_ctx g(sched, gpu, 256);
        CHECK(ggml_backend_sched_reserve(sched, g.gf));
    }
    CHECK(fc.plain_live() == 1);
    ggml_backend_sched_share_moe_cache(sched, ggml_backend_sched_get_moe_cache(owner));
    CHECK(fc.plain_live() == 0 && fc.borrow_live() == 0);

    ggml_backend_sched_free(sched);
    ggml_backend_sched_free(owner);
    delete gpu;
    delete owner_gpu;
}

// a guest keeps what it borrowed after its graph (the MTP draft gives it back itself): an image would hold cache slots
static void test_guest_keeps_loan() {
    ggml_backend_t owner_gpu = fake_backend_new("owner");
    ggml_backend_t gpu       = fake_backend_new("clip");
    ggml_backend_sched_t owner = sched_new(owner_gpu);
    ggml_backend_sched_t sched = sched_new(gpu);
    ggml_backend_sched_share_moe_cache(sched, ggml_backend_sched_get_moe_cache(owner));
    fc.clear();
    fc.lend = true;

    CHECK(encode(sched, gpu, 256));
    CHECK(fc.borrows == 1 && fc.borrow_live() == 1 && fc.plain_allocs == 0);

    ggml_backend_sched_free(sched);
    CHECK(fc.borrow_live() == 0);
    ggml_backend_sched_free(owner);
    delete gpu;
    delete owner_gpu;
}

//
// the guest
//

struct guest_fixture {
    ggml_backend_t owner_gpu = fake_backend_new("owner");
    ggml_backend_t gpu       = fake_backend_new("clip");
    ggml_backend_sched_t owner = sched_new(owner_gpu);
    ggml_backend_sched_t sched = sched_new(gpu);

    guest_fixture() {
        ggml_backend_sched_share_moe_cache(sched, ggml_backend_sched_get_moe_cache(owner));
        fc.clear();
        fc.lend = true;
        fc.plain_ok = true;
        fc.fail_compute = false;
    }
    ~guest_fixture() {
        fc.fail_compute = false;
        fc.plain_ok = true;
        ggml_backend_sched_free(sched);
        ggml_backend_sched_free(owner);
        delete gpu;
        delete owner_gpu;
    }
    bool holds_nothing() const {
        return fc.borrow_live() == 0 && fc.plain_live() == 0 && !ggml_backend_sched_compute_borrowed(sched);
    }
};

// VISION_CLIP_RELEASES: what an encode borrowed goes back when it ends, and the next encode borrows again
static void test_guest_releases_loan() {
    guest_fixture f;
    CHECK(encode(f.sched, f.gpu, 256, true));
    CHECK(fc.borrows == 1 && fc.give_backs == 1 && fc.plain_allocs == 0);
    CHECK(f.holds_nothing());
    CHECK(encode(f.sched, f.gpu, 1024, true));
    CHECK(fc.borrows == 2 && fc.give_backs == 2);
    CHECK(f.holds_nothing());
}

// VISION_BORROW_NO_ROOM: the plain buffer the borrowed type fell back to is freed too
static void test_guest_releases_fallback() {
    guest_fixture f;
    fc.lend = false;
    CHECK(encode(f.sched, f.gpu, 256, true));
    CHECK(fc.borrows == 0 && fc.plain_allocs == 1 && fc.plain_frees == 1);
    CHECK(f.holds_nothing());
}

// VISION_CLIP_RELEASES on the error paths: a failed compute, and an allocation that fails (VISION_CLIP_OOM)
static void test_guest_releases_on_error() {
    {
        guest_fixture f;
        fc.fail_compute = true;
        CHECK(!encode(f.sched, f.gpu, 256, true));
        CHECK(fc.borrows == 1 && fc.give_backs == 1);
        CHECK(f.holds_nothing());
    }
    {
        guest_fixture f;
        fc.lend = false;
        fc.plain_ok = false;
        CHECK(!encode(f.sched, f.gpu, 256, true));
        CHECK(f.holds_nothing());
        fc.lend = true;
        fc.plain_ok = true;
        CHECK(encode(f.sched, f.gpu, 256, true)); // the server serves the next image
        CHECK(f.holds_nothing());
    }
}

// VISION_NO_HANG ordering: the owner is quiesced (its device drained, its prefill pins released) before the guest
// borrows; the guest's device is drained before it gives back; on success and on a failed compute
static void test_order() {
    for (bool fail : { false, true }) {
        guest_fixture f;
        fc.fail_compute = fail;
        ggml_backend_sched_moe_quiesce(f.owner);
        CHECK(encode(f.sched, f.gpu, 256, true) == !fail);

        const std::vector<std::string> & log = fc.log;
        auto first = [&](const std::string & what) {
            for (size_t i = 0; i < log.size(); i++) if (log[i] == what) return (int) i;
            return -1;
        };
        auto last = [&](const std::string & what) {
            for (size_t i = log.size(); i-- > 0;) if (log[i] == what) return (int) i;
            return -1;
        };
        CHECK(!log.empty() && log.front() == "sync:owner");
        CHECK(first("borrow") > last("sync:owner"));
        CHECK(first("compute:clip") > first("borrow"));
        CHECK(last("sync:clip") > last("compute:clip"));
        CHECK(!log.empty() && log.back() == "give_back");
        CHECK(first("give_back") == last("give_back"));
    }
}

// a scheduler without a session: the quiesce only drains its devices
static void test_quiesce_without_session() {
    ggml_backend_t gpu = fake_backend_new("plain");
    ggml_backend_sched_t sched = sched_new(gpu);
    ggml_backend_sched_share_moe_cache(sched, nullptr);
    fc.clear();
    ggml_backend_sched_moe_quiesce(sched);
    CHECK(fc.log.size() == 1 && fc.log[0] == "sync:plain");
    ggml_backend_sched_free(sched);
    delete gpu;
}

//
// the real encoder: clip_share_moe_cache and clip_encode on a tiny model, mtmd_set_moe_cache_owner
//

static void capture_log(ggml_log_level, const char * text, void *) {
    fc.lines.push_back(text);
    if (std::getenv("V")) {
        std::fputs(text, stderr);
    }
}

// a llava (mlp projector) of one block that the graph never runs: 8 values, 4x4 images of 2x2 patches
static std::string write_tiny_mmproj() {
    const int64_t n_embd = 8;
    ggml_init_params params = { 16*ggml_tensor_overhead() + 64*1024, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str (gguf, "general.architecture", "clip");
    gguf_set_val_bool(gguf, "clip.has_vision_encoder", true);
    gguf_set_val_str (gguf, "clip.projector_type", "mlp");
    gguf_set_val_u32 (gguf, "clip.vision.embedding_length", n_embd);
    gguf_set_val_u32 (gguf, "clip.vision.attention.head_count", 1);
    gguf_set_val_u32 (gguf, "clip.vision.feed_forward_length", n_embd);
    gguf_set_val_u32 (gguf, "clip.vision.block_count", 1);
    gguf_set_val_u32 (gguf, "clip.vision.projection_dim", n_embd);
    gguf_set_val_f32 (gguf, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (gguf, "clip.vision.image_size", 4);
    gguf_set_val_u32 (gguf, "clip.vision.patch_size", 2);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    const float std[3]  = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(gguf, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gguf, "clip.vision.image_std",  GGUF_TYPE_FLOAT32, std, 3);
    auto add = [&](const char * name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
        ggml_set_name(t, name);
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            ((float *) t->data)[i] = 0.01f * (float) (i % 13);
        }
        gguf_add_tensor(gguf, t);
    };
    add("v.patch_embd.weight", 2, 2, 3, n_embd);
    add("v.position_embd.weight", n_embd, 4);
    add("v.blk.0.attn_out.weight", n_embd, n_embd);
    add("v.blk.0.ffn_up.weight", n_embd, n_embd);
    add("v.blk.0.ffn_down.weight", n_embd, n_embd);
    add("mm.0.weight", n_embd, n_embd);
    add("mm.0.bias", n_embd);
    add("mm.2.weight", n_embd, n_embd);
    add("mm.2.bias", n_embd);
    std::string path = (std::filesystem::temp_directory_path() / "test-mtmd-moe-guest-XXXXXX").string();
    const int fd = mkstemp(path.data());
    FILE * file = fd < 0 ? nullptr : fdopen(fd, "wb");
    bool written = false;
    if (file) {
        written = gguf_write_to_file_ptr(gguf, file, false);
        if (std::fclose(file) != 0) {
            written = false;
        }
    } else if (fd >= 0) {
        close(fd);
    }
    gguf_free(gguf);
    ggml_free(ctx);
    if (!written) {
        if (fd >= 0) {
            std::filesystem::remove(path);
        }
        return {};
    }
    return path;
}

static std::string tiny_path;

struct tiny_clip {
    clip_ctx * ctx = nullptr;

    explicit tiny_clip(bool warmup) {
        clip_context_params params = {};
        params.use_gpu         = true;
        params.device          = &fake_dev;
        params.flash_attn_type = CLIP_FLASH_ATTN_TYPE_AUTO;
        params.warmup          = warmup;
        ctx = clip_init(tiny_path.c_str(), params).ctx_v;
    }
    ~tiny_clip() { clip_free(ctx); }

    bool encode() const {
        clip_image_f32 img;
        img.set_size({ 4, 4 }, false, false);
        img.cpy_buf(std::vector<float>(4*4*3, 0.5f));
        std::vector<float> out((size_t) clip_n_mmproj_embd(ctx) * clip_n_output_tokens(ctx, &img));
        return clip_image_encode(ctx, 1, &img, out);
    }
};

static void record_quiesce(void * owner) {
    fc.log.push_back("quiesce");
    ggml_backend_sched_moe_quiesce((ggml_backend_sched_t) owner);
}

// the owner's quiesce comes with the session: clip_encode calls it before it borrows
static bool share(clip_ctx * ctx, void * session, ggml_backend_sched_t owner) {
    return clip_share_moe_cache(ctx, session, record_quiesce, owner);
}

static int index_of(const std::string & what, bool last) {
    int found = -1;
    for (size_t i = 0; i < fc.log.size(); i++) {
        if (fc.log[i] == what) {
            found = (int) i;
            if (!last) {
                break;
            }
        }
    }
    return found;
}

// VISION_CLIP_BORROWS / VISION_CLIP_RELEASES at the real call sites: the warmup buffer goes, each encode quiesces the
// owner, borrows (or falls back), says which in one line, and gives it all back
static void test_clip_guest(ggml_backend_sched_t owner, bool warmup) {
    fc.clear();
    fc.lend = false; // the encoder's own session lends nothing (its warmup falls back)
    tiny_clip c(warmup);
    CHECK(c.ctx != nullptr);
    if (!c.ctx) {
        return;
    }

    fc.clear();
    CHECK(share(c.ctx, ggml_backend_sched_get_moe_cache(owner), owner));
    CHECK(fc.plain_frees == (warmup ? 1 : 0) && fc.plain_allocs == 0); // the warmup's buffer

    fc.clear();
    fc.lend = true;
    CHECK(c.encode());
    CHECK(fc.borrows >= 1 && fc.give_backs == fc.borrows && fc.plain_allocs == 0);
    CHECK(!fc.log.empty() && fc.log.front() == "quiesce");
    CHECK(index_of("borrow", false) > index_of("quiesce", true));
    CHECK(!fc.log.empty() && fc.log.back() == "give_back");
    CHECK(fc.logged("clip_encode: compute buffer") && fc.logged("(borrowed)"));

    fc.clear();
    fc.lend = false;
    CHECK(c.encode());
    CHECK(fc.borrows == 0 && fc.plain_allocs >= 1 && fc.plain_frees == fc.plain_allocs);
    CHECK(fc.logged("clip_encode: compute buffer") && fc.logged("MoE cache loan 0.00 MiB (fallback)"));
}

// a session that does not hold the encoder's GPU: not a guest, no quiesce, the buffer is kept, no line
static void test_clip_foreign_session(ggml_backend_sched_t owner, bool reattach) {
    fc.clear();
    fc.lend = false;
    tiny_clip c(true);
    if (!c.ctx) {
        CHECK(c.ctx != nullptr);
        return;
    }
    if (reattach) {
        CHECK(share(c.ctx, ggml_backend_sched_get_moe_cache(owner), owner));
    }
    fc.foreign = ggml_backend_sched_get_moe_cache(owner);

    CHECK(!share(c.ctx, fc.foreign, owner));
    fc.clear();
    CHECK(c.encode());
    CHECK(fc.plain_allocs == 1 && fc.plain_frees == 0);
    CHECK(index_of("quiesce", false) < 0);
    CHECK(!fc.logged("clip_encode: compute buffer"));

    fc.foreign = nullptr;
}

// VISION_GUEST_OFF_SWITCH: LLAMA_MTMD_MOE_GUEST, 1 or unset on, 0 off; mtmd_set_moe_cache_owner says why it does not
// attach (switched off, or the owner has no MoE cache)
static void test_off_switch() {
    CHECK(clip_moe_guest_on(nullptr));
    CHECK(clip_moe_guest_on("1"));
    CHECK(!clip_moe_guest_on("0"));

    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu   = true;
    params.device    = &fake_dev;
    params.n_threads = 1;
    fc.lend = false;
    mtmd_context * mctx = mtmd_init_from_file(tiny_path.c_str(), nullptr, params);
    CHECK(mctx != nullptr);
    if (!mctx) {
        return;
    }

    setenv("LLAMA_MTMD_MOE_GUEST", "0", 1);
    fc.clear();
    CHECK(mtmd_set_moe_cache_owner(mctx, nullptr) == 1);
    CHECK(fc.logged("off (LLAMA_MTMD_MOE_GUEST=0)"));
    CHECK(fc.plain_frees == 0); // the encoder keeps its buffer

    unsetenv("LLAMA_MTMD_MOE_GUEST");
    fc.clear();
    CHECK(mtmd_set_moe_cache_owner(mctx, nullptr) == 1);
    CHECK(fc.logged("no MoE cache"));

    mtmd_free(mctx);
}

int main() {
    cpu = ggml_backend_cpu_init();
    fake_cache_register();
    mtmd_log_set(capture_log, nullptr);
    tiny_path = write_tiny_mmproj();
    if (tiny_path.empty()) {
        std::fprintf(stderr, "Failed to write the test projector\n");
        ggml_backend_free(cpu);
        return 1;
    }

    test_own_session_keeps_buffer();
    test_share_frees_warmup();
    test_guest_keeps_loan();

    test_guest_releases_loan();
    test_guest_releases_fallback();
    test_guest_releases_on_error();
    test_order();
    test_quiesce_without_session();
    ggml_backend_t owner_gpu = fake_backend_new("owner");
    ggml_backend_sched_t owner = sched_new(owner_gpu);
    test_clip_guest(owner, true);
    test_clip_guest(owner, false);
    test_clip_foreign_session(owner, false);
    test_clip_foreign_session(owner, true);
    ggml_backend_sched_free(owner);
    delete owner_gpu;
    test_off_switch();
    std::filesystem::remove(tiny_path);

    for (ggml_backend_buffer_type * buft : fake_borrowed_bufts) {
        delete (fake_borrowed_ctx *) buft->context;
        delete buft;
    }
    ggml_backend_free(cpu);

    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
