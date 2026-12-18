// [Avalon] segmented on-disk sequence state (llama_state_seq_save_dir / llama_state_seq_load_dir)
//
// The serialized state of a sequence (what llama_state_seq_get_data_ext returns) is a stream of small header writes
// (write()) and tensor data (write_tensor()). Here it is split into:
//   <dir>/manifest   - the header bytes, the tokens of the save, the segment table and the ordered list of ops that
//                      rebuild the stream: {header, offset, size} or {segment, offset, size}; written to a temp name
//                      and renamed last, with a checksum
//   <dir>/s<i>.bin   - segment i: the bytes of every write_tensor() call on one tensor, concatenated in call order
//
// KV cache tensors announce their rows (llama_io_write_i::kv_rows_begin): for those segments, row j is the cell at
// position pos[j] with its ext; the positions and exts are stored per row in the manifest. When the folder already holds a save whose tokens share a prefix with the new tokens, the rows that the new
// save cannot have changed are kept, and only the rest is written (see the keep rule in state_seq_save_dir). Any doubt:
// full rewrite.
// The old manifest is deleted before any segment is touched, so an interrupted save leaves a folder that fails to load.

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-memory.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <fcntl.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <sys/types.h>
#ifdef _MSC_VER
#include <BaseTsd.h>
typedef SSIZE_T ssize_t;
#endif
#else
#include <unistd.h>
#endif

namespace {

// platform shim for raw-fd io: Windows has no pwrite/pread/fsync/ftruncate, and its CRT
// opens in text mode unless told otherwise, which would corrupt binary segments. the
// positional helpers serve fds held by one thread at a time, so _lseeki64 + _write/_read
// carries the same guarantee as ::pwrite/::pread there
#ifdef _WIN32
// _O_NOINHERIT: Windows handles are only inheritable when created inheritable, but ask for
// it anyway so a tool subprocess can never end up holding a segment file open. the mode bits
// are the CRT's own symbols: MSVC reads them as _S_IREAD/_S_IWRITE, not as a POSIX mode
int fd_open_ro(const char * path)        { return _open(path, _O_RDONLY | _O_BINARY | _O_NOINHERIT); }
int fd_open_rw_create(const char * path) { return _open(path, _O_RDWR | _O_BINARY | _O_CREAT | _O_NOINHERIT, _S_IREAD | _S_IWRITE); }
int fd_open_wo_trunc(const char * path)  { return _open(path, _O_WRONLY | _O_BINARY | _O_CREAT | _O_TRUNC | _O_NOINHERIT, _S_IREAD | _S_IWRITE); }
int fd_open_rw_trunc(const char * path)  { return _open(path, _O_RDWR | _O_BINARY | _O_CREAT | _O_TRUNC | _O_NOINHERIT, _S_IREAD | _S_IWRITE); }
void fd_close(int fd)                    { _close(fd); }
ssize_t fd_pwrite(int fd, const void * p, size_t n, uint64_t off) {
    if (_lseeki64(fd, (__int64) off, SEEK_SET) < 0) { return -1; }
    const unsigned len = n > 0x7fffffffu ? 0x7fffffffu : (unsigned) n;
    return (ssize_t) _write(fd, p, len);
}
ssize_t fd_pread(int fd, void * p, size_t n, uint64_t off) {
    if (_lseeki64(fd, (__int64) off, SEEK_SET) < 0) { return -1; }
    const unsigned len = n > 0x7fffffffu ? 0x7fffffffu : (unsigned) n;
    return (ssize_t) _read(fd, p, len);
}
int fd_fsync(int fd)                { return _commit(fd); }
int fd_truncate(int fd, uint64_t n) { return _chsize_s(fd, (__int64) n); }
#else
// O_CLOEXEC so a tool subprocess spawned while a save is running cannot hold a segment open,
// which on Linux would keep a deleted folder's space charged to the cache
int fd_open_ro(const char * path)        { return ::open(path, O_RDONLY | O_CLOEXEC); }
int fd_open_rw_create(const char * path) { return ::open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644); }
int fd_open_wo_trunc(const char * path)  { return ::open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644); }
int fd_open_rw_trunc(const char * path)  { return ::open(path, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644); }
void fd_close(int fd)                    { ::close(fd); }
ssize_t fd_pwrite(int fd, const void * p, size_t n, uint64_t off) { return ::pwrite(fd, p, n, (off_t) off); }
ssize_t fd_pread(int fd, void * p, size_t n, uint64_t off)        { return ::pread(fd, p, n, (off_t) off); }
int fd_fsync(int fd)                { return ::fsync(fd); }
int fd_truncate(int fd, uint64_t n) { return ::ftruncate(fd, (off_t) n); }
#endif

// make a folder itself durable after a rename: fsync the directory on POSIX, FlushFileBuffers
// on a directory handle on Windows. FlushFileBuffers needs GENERIC_WRITE (with only
// FILE_WRITE_ATTRIBUTES it fails with ERROR_ACCESS_DENIED), and the backup-semantics flag is
// what lets CreateFile open a directory at all
void sync_dir(const std::string & dir) {
#ifdef _WIN32
    HANDLE h = CreateFileA(dir.c_str(), GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot open directory " + dir);
    }
    const BOOL flushed = FlushFileBuffers(h);
    const DWORD err = GetLastError();
    CloseHandle(h);
    if (!flushed) {
        // some filesystems (FAT/exFAT, SMB shares) cannot flush a directory handle at all; the
        // file-level fsyncs already done are all they can offer, so treat "not supported" as done
        if (err == ERROR_INVALID_FUNCTION || err == ERROR_ACCESS_DENIED) {
            return;
        }
        throw std::runtime_error("cannot flush directory " + dir);
    }
#else
    const int fd = ::open(dir.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("cannot open " + dir + ": " + strerror(errno));
    }
    if (::fsync(fd) != 0) {
        // EINVAL: this filesystem cannot fsync a directory (some FUSE and network mounts) - the
        // file-level fsyncs already done are all it can offer
        const int err = errno;
        ::close(fd);
        if (err == EINVAL) {
            return;
        }
        throw std::runtime_error(std::string("cannot fsync ") + dir + ": " + strerror(err));
    }
    ::close(fd);
#endif
}

// same as io_magic in llama-context.cpp: the stream starts like a llama_state_seq_get_data_ext blob
constexpr uint32_t seq_io_magic = 0xaf143cd8;

constexpr uint32_t manifest_magic   = 0x4d445341; // "ASDM"
constexpr uint32_t manifest_version = 3;

// staging buffer size for the copies between the tensors and the files (LLAMA_STATE_DIR_CHUNK overrides it, in
// bytes, for tests of the chunked copies)
size_t chunk_size_get() {
    static const size_t n = [] {
        const char * e = getenv("LLAMA_STATE_DIR_CHUNK");
        const long long v = e ? atoll(e) : 0;
        return v > 0 ? (size_t) v : (size_t) 64u*1024*1024;
    }();
    return n;
}

enum op_kind : uint8_t {
    OP_HDR = 0,
    OP_SEG = 1,
};

struct seg_info {
    std::string name;
    uint8_t  is_rows  = 0;
    uint64_t row_size = 0;
    uint64_t n_rows   = 0;
    uint32_t meta     = 0; // rows: index of the row metadata in manifest::metas
    uint64_t bytes    = 0; // valid bytes of the segment file
};

// the rows of one KV cache write: row j is the cell at pos[j] with ext b[off[j] .. off[j+1])
struct row_meta {
    std::vector<int32_t>  pos;
    std::vector<uint8_t>  b;
    std::vector<uint64_t> off{ 0 };

    uint64_t n() const { return off.size() - 1; }
};

// same position and same ext
bool row_meta_eq(const row_meta & a, uint64_t j, const row_meta & b, uint64_t k) {
    const uint64_t n = a.off[j + 1] - a.off[j];
    return a.pos[j] == b.pos[k] && n == b.off[k + 1] - b.off[k] &&
        (n == 0 || memcmp(a.b.data() + a.off[j], b.b.data() + b.off[k], n) == 0);
}

struct op_info {
    uint8_t  kind = OP_HDR;
    uint32_t seg  = 0;
    uint64_t off  = 0; // in the header or in the segment file
    uint64_t size = 0;
};

struct manifest {
    uint32_t flags = 0;
    std::vector<llama_token> tokens;
    std::vector<uint8_t>     hdr;
    std::vector<seg_info>    segs;
    std::vector<row_meta>    metas;
    std::vector<op_info>     ops;
};

uint64_t fnv1a(const uint8_t * p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

struct buf_writer {
    std::vector<uint8_t> b;
    void raw(const void * p, size_t n) { const uint8_t * c = (const uint8_t *) p; b.insert(b.end(), c, c + n); }
    template <class T> void put(T v) { raw(&v, sizeof(v)); }
};

struct buf_reader {
    const uint8_t * p;
    size_t n;
    size_t i = 0;
    void raw(void * dst, size_t k) {
        if (k > n - i) {
            throw std::runtime_error("manifest truncated");
        }
        memcpy(dst, p + i, k);
        i += k;
    }
    template <class T> T get() { T v; raw(&v, sizeof(v)); return v; }
};

std::vector<uint8_t> manifest_encode(const manifest & m) {
    buf_writer w;
    w.put<uint32_t>(manifest_magic);
    w.put<uint32_t>(manifest_version);
    w.put<uint32_t>(m.flags);
    w.put<uint64_t>(m.tokens.size());
    w.raw(m.tokens.data(), m.tokens.size()*sizeof(llama_token));
    w.put<uint64_t>(m.hdr.size());
    w.raw(m.hdr.data(), m.hdr.size());
    w.put<uint32_t>((uint32_t) m.segs.size());
    for (const auto & s : m.segs) {
        w.put<uint32_t>((uint32_t) s.name.size());
        w.raw(s.name.data(), s.name.size());
        w.put<uint8_t>(s.is_rows);
        w.put<uint64_t>(s.row_size);
        w.put<uint64_t>(s.n_rows);
        w.put<uint32_t>(s.meta);
        w.put<uint64_t>(s.bytes);
    }
    w.put<uint32_t>((uint32_t) m.metas.size());
    for (const auto & rm : m.metas) {
        w.put<uint64_t>(rm.n());
        for (uint64_t j = 0; j < rm.n(); ++j) {
            const uint64_t len = rm.off[j + 1] - rm.off[j];
            w.put<int32_t>(rm.pos[j]);
            w.put<uint32_t>((uint32_t) len);
            w.raw(rm.b.data() + rm.off[j], len);
        }
    }
    w.put<uint64_t>(m.ops.size());
    for (const auto & o : m.ops) {
        w.put<uint8_t>(o.kind);
        w.put<uint32_t>(o.seg);
        w.put<uint64_t>(o.off);
        w.put<uint64_t>(o.size);
    }
    w.put<uint64_t>(fnv1a(w.b.data(), w.b.size()));
    return std::move(w.b);
}

// throws on any inconsistency
manifest manifest_decode(const std::vector<uint8_t> & b) {
    if (b.size() < 8 + 3*sizeof(uint32_t)) {
        throw std::runtime_error("manifest too small");
    }
    uint64_t sum;
    memcpy(&sum, b.data() + b.size() - 8, 8);
    if (sum != fnv1a(b.data(), b.size() - 8)) {
        throw std::runtime_error("manifest checksum mismatch");
    }

    buf_reader r { b.data(), b.size() - 8 };
    if (r.get<uint32_t>() != manifest_magic || r.get<uint32_t>() != manifest_version) {
        throw std::runtime_error("manifest magic/version mismatch");
    }

    manifest m;
    m.flags = r.get<uint32_t>();

    const uint64_t n_tok = r.get<uint64_t>();
    if (n_tok > (r.n - r.i)/sizeof(llama_token)) {
        throw std::runtime_error("manifest truncated");
    }
    m.tokens.resize(n_tok);
    r.raw(m.tokens.data(), n_tok*sizeof(llama_token));

    const uint64_t n_hdr = r.get<uint64_t>();
    if (n_hdr > r.n - r.i) {
        throw std::runtime_error("manifest truncated");
    }
    m.hdr.resize(n_hdr);
    r.raw(m.hdr.data(), n_hdr);

    const uint32_t n_segs = r.get<uint32_t>();
    if (n_segs > (r.n - r.i)) {
        throw std::runtime_error("manifest truncated");
    }
    m.segs.resize(n_segs);
    for (auto & s : m.segs) {
        const uint32_t nl = r.get<uint32_t>();
        if (nl > r.n - r.i) {
            throw std::runtime_error("manifest truncated");
        }
        s.name.resize(nl);
        r.raw(s.name.data(), nl);
        s.is_rows  = r.get<uint8_t>();
        s.row_size = r.get<uint64_t>();
        s.n_rows   = r.get<uint64_t>();
        s.meta     = r.get<uint32_t>();
        s.bytes    = r.get<uint64_t>();
    }

    const uint32_t n_metas = r.get<uint32_t>();
    if (n_metas > (r.n - r.i)) {
        throw std::runtime_error("manifest truncated");
    }
    m.metas.resize(n_metas);
    for (auto & rm : m.metas) {
        const uint64_t n_rows = r.get<uint64_t>();
        if (n_rows > (r.n - r.i)/(sizeof(int32_t) + sizeof(uint32_t))) {
            throw std::runtime_error("manifest truncated");
        }
        rm.off.assign(1, 0);
        for (uint64_t j = 0; j < n_rows; ++j) {
            rm.pos.push_back(r.get<int32_t>());
            const uint32_t len = r.get<uint32_t>();
            if (len > r.n - r.i) {
                throw std::runtime_error("manifest truncated");
            }
            const size_t at = rm.b.size();
            rm.b.resize(at + len);
            if (len > 0) {
                r.raw(rm.b.data() + at, len);
            }
            rm.off.push_back(rm.b.size());
        }
    }

    const uint64_t n_ops = r.get<uint64_t>();
    if (n_ops > (r.n - r.i)) {
        throw std::runtime_error("manifest truncated");
    }
    m.ops.resize(n_ops);
    std::vector<uint64_t> seg_used(n_segs, 0);
    for (auto & o : m.ops) {
        o.kind = r.get<uint8_t>();
        o.seg  = r.get<uint32_t>();
        o.off  = r.get<uint64_t>();
        o.size = r.get<uint64_t>();
        if (o.kind == OP_HDR) {
            if (o.off > m.hdr.size() || o.size > m.hdr.size() - o.off) {
                throw std::runtime_error("manifest: header op out of range");
            }
        } else if (o.kind == OP_SEG) {
            if (o.seg >= n_segs || o.off > m.segs[o.seg].bytes || o.size > m.segs[o.seg].bytes - o.off) {
                throw std::runtime_error("manifest: segment op out of range");
            }
            seg_used[o.seg] += o.size;
        } else {
            throw std::runtime_error("manifest: bad op kind");
        }
    }
    for (uint32_t i = 0; i < n_segs; ++i) {
        const auto & s = m.segs[i];
        if (seg_used[i] != s.bytes) {
            throw std::runtime_error("manifest: segment size mismatch");
        }
        if (s.is_rows && (s.row_size == 0 || s.row_size*s.n_rows != s.bytes || s.meta >= m.metas.size() ||
                m.metas[s.meta].n() != s.n_rows)) {
            throw std::runtime_error("manifest: bad row segment");
        }
    }
    if (r.i != r.n) {
        throw std::runtime_error("manifest: trailing bytes");
    }
    return m;
}

bool read_file(const std::string & path, std::vector<uint8_t> & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    bool ok = n >= 0;
    if (ok) {
        out.resize((size_t) n);
        ok = std::fread(out.data(), 1, out.size(), f) == out.size();
    }
    std::fclose(f);
    return ok;
}

std::string seg_path(const std::string & dir, size_t i) {
    return dir + "/s" + std::to_string(i) + ".bin";
}

void pwrite_all(int fd, const void * p, size_t n, uint64_t off) {
    const uint8_t * c = (const uint8_t *) p;
    while (n > 0) {
        const ssize_t k = fd_pwrite(fd, c, n, off);
        if (k < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("write failed: ") + strerror(errno));
        }
        if (k == 0) {
            throw std::runtime_error("write made no progress");
        }
        c += k; n -= k; off += k;
    }
}

// flush a file (or a directory) to the device before it becomes visible to a reader. "manifest last" only holds across a
// crash on its own: on power loss the rename can reach the disk before the segment data, and load_dir checks sizes alone,
// so it would accept segments whose tails are stale or zero. assumes a local filesystem: over NFS fsync reaches the
// server, not necessarily stable media
void fsync_all(int fd, const std::string & what) {
    if (fd_fsync(fd) != 0) {
        throw std::runtime_error("cannot fsync " + what + ": " + strerror(errno));
    }
}

void pread_all(int fd, void * p, size_t n, uint64_t off) {
    uint8_t * c = (uint8_t *) p;
    while (n > 0) {
        const ssize_t k = fd_pread(fd, c, n, off);
        if (k < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("read failed: ") + strerror(errno));
        }
        if (k == 0) {
            throw std::runtime_error("unexpected end of segment file");
        }
        c += k; n -= k; off += k;
    }
}

struct fd_guard {
    int fd = -1;
    ~fd_guard() { if (fd >= 0) { fd_close(fd); } }
};

// first pass of a save: the header bytes are kept, the tensor writes are only recorded
// the manifest last: temp file, then rename. everything it describes has to be on the device before the rename can
// be seen, so each file is flushed before it is made reachable
void write_manifest(const std::string & dir, const std::vector<uint8_t> & enc) {
    const std::string path_man = dir + "/manifest";
    const std::string path_tmp = path_man + ".tmp";
    {
        fd_guard fd;
        fd.fd = fd_open_wo_trunc(path_tmp.c_str());
        if (fd.fd < 0) {
            throw std::runtime_error("cannot create " + path_tmp + ": " + strerror(errno));
        }
        pwrite_all(fd.fd, enc.data(), enc.size(), 0);
        fsync_all(fd.fd, path_tmp);
    }
    std::filesystem::rename(path_tmp, path_man);
    {
        // the rename itself: without this the folder can still come up with no manifest after power loss
        sync_dir(dir);
    }
}

class llama_io_write_record : public llama_io_write_i {
public:
    struct tensor_op {
        uint32_t      seg;
        ggml_tensor * tensor;
        size_t        t_off;
        uint64_t      seg_off;
        uint64_t      size;
    };

    struct seg_rec {
        ggml_tensor * tensor;
        int64_t       bracket; // -1: written outside of kv_rows_begin/end
        bool          mixed = false;
        uint64_t      bytes = 0;
        std::vector<size_t> ops; // indices into t_ops
    };

    struct bracket {
        row_meta meta;
    };

    std::vector<uint8_t>   hdr;
    std::vector<op_info>   ops;   // the stream, in order (.off is the byte offset in the header or in the segment file)
    std::vector<tensor_op> t_ops;
    std::vector<seg_rec>   segs;
    std::vector<bracket>   brackets;

    void write(const void * src, size_t size) override {
        if (size == 0) {
            return;
        }
        if (!ops.empty() && ops.back().kind == OP_HDR) {
            ops.back().size += size;
        } else {
            ops.push_back({ OP_HDR, 0, hdr.size(), size });
        }
        const uint8_t * c = (const uint8_t *) src;
        hdr.insert(hdr.end(), c, c + size);
        n_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size == 0) {
            return;
        }
        auto it = seg_of.find(tensor);
        uint32_t si;
        if (it == seg_of.end()) {
            si = (uint32_t) segs.size();
            seg_of[tensor] = si;
            segs.push_back({ tensor, cur_bracket, false, 0, {} });
        } else {
            si = it->second;
        }
        auto & s = segs[si];
        if (s.bracket != cur_bracket) {
            s.mixed = true;
        }
        s.ops.push_back(t_ops.size());
        t_ops.push_back({ si, tensor, offset, s.bytes, size });
        ops.push_back({ OP_SEG, si, s.bytes, size });
        s.bytes   += size;
        n_written += size;
    }

    size_t n_bytes() override {
        return n_written;
    }

    bool wants_kv_rows() const override {
        return true;
    }

    void kv_rows_begin(const int32_t * pos, const uint8_t * ext, const uint64_t * ext_off, uint32_t n) override {
        if (ext_off[0] != 0) {
            throw std::runtime_error("bad row ext");
        }
        row_meta rm;
        rm.pos.assign(pos, pos + n);
        rm.b.assign(ext, ext + ext_off[n]);
        rm.off.assign(ext_off, ext_off + n + 1);
        cur_bracket = (int64_t) brackets.size();
        brackets.push_back({ std::move(rm) });
    }

    void kv_rows_end() override {
        cur_bracket = -1;
    }

private:
    std::map<ggml_tensor *, uint32_t> seg_of;
    int64_t cur_bracket = -1;
    size_t  n_written   = 0;
};

// replays a manifest; tensor reads are applied by commit() once the whole state has been parsed
class llama_io_read_dir : public llama_io_read_i {
public:
    llama_io_read_dir(const manifest & m, const std::vector<int> & fds) : m(m), fds(fds) {
        starts.reserve(m.ops.size() + 1);
        uint64_t p = 0;
        for (const auto & o : m.ops) {
            starts.push_back(p);
            p += o.size;
        }
        starts.push_back(p);
        total = p;
    }

    void read(void * dst, size_t size) override {
        copy_range(cursor, size, [&](const uint8_t * src, size_t n, size_t done) {
            memcpy((uint8_t *) dst + done, src, n);
        });
        cursor += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > total - cursor) {
            throw std::runtime_error("unexpectedly reached end of state");
        }
        rinfos.push_back({ tensor, offset, size, cursor });
        cursor += size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return cursor;
    }

    uint64_t size_total() const { return total; }

    void commit() {
        for (const auto & ri : rinfos) {
            copy_range(ri.pos, ri.size, [&](const uint8_t * src, size_t n, size_t done) {
                ggml_backend_tensor_set(ri.tensor, src, ri.offset + done, n);
            });
        }
        rinfos.clear();
    }

private:
    // feed the stream bytes [pos, pos + size) to f(ptr, n, done) in pieces of at most chunk_size
    template <class F>
    void copy_range(uint64_t pos, uint64_t size, F && f) {
        if (size > total - pos) {
            throw std::runtime_error("unexpectedly reached end of state");
        }
        size_t i = std::upper_bound(starts.begin(), starts.end(), pos) - starts.begin() - 1;
        uint64_t done = 0;
        while (done < size) {
            const auto & o = m.ops[i];
            const uint64_t in_op = pos + done - starts[i];
            const uint64_t n_op  = std::min<uint64_t>(o.size - in_op, size - done);
            if (o.kind == OP_HDR) {
                f(m.hdr.data() + o.off + in_op, n_op, done);
                done += n_op;
            } else {
                uint64_t k = 0;
                while (k < n_op) {
                    const uint64_t n = std::min<uint64_t>(chunk_size_get(), n_op - k);
                    if (staging.size() < n) {
                        staging.resize(n);
                    }
                    pread_all(fds[o.seg], staging.data(), n, o.off + in_op + k);
#if defined(__linux__)
                    // a buffered read leaves the bytes it read in the page cache; parking GiB of
                    // read-once state there makes the kernel reclaim other data to make room, so
                    // a load spends its time evicting instead of reading. dropping each chunk's
                    // pages as soon as they are copied out keeps the load's cache footprint at
                    // one chunk plus the readahead window, so reclaim never starts on the load's
                    // behalf. per chunk is the whole point: a single DONTNEED after the loop
                    // arrives after the peak that triggered the reclaim, and a DONTNEED before
                    // it finds nothing to drop. O_DIRECT could skip the cache outright but
                    // demands strict alignment, answers aligned requests short, and collides
                    // with buffered writes to the same files (tmpfs accepts O_DIRECT and serves
                    // nonsense) — wrong bytes, silently. fadvise only ever drops clean pages
                    // (these just are), cannot fail a read and cannot change a byte
                    posix_fadvise(fds[o.seg], (off_t) (o.off + in_op + k), (off_t) n, POSIX_FADV_DONTNEED);
#endif
                    f(staging.data(), n, done);
                    k += n;
                    done += n;
                }
            }
            ++i;
        }
    }

    struct read_info {
        ggml_tensor * tensor;
        size_t   offset;
        size_t   size;
        uint64_t pos;
    };

    const manifest & m;
    const std::vector<int> & fds;
    std::vector<uint64_t> starts;
    uint64_t total  = 0;
    uint64_t cursor = 0;
    std::vector<read_info> rinfos;
    std::vector<uint8_t>   staging;
};

void set_reason(llama_state_dir_stats * st, const std::string & r) {
    if (st && st->reason[0] == 0) {
        snprintf(st->reason, sizeof(st->reason), "%s", r.c_str());
    }
}

// shared by the two saves that can extend a folder: the token prefix both manifests agree on. A NULL token is a
// placeholder for a media position: two different images of the same size have the same placeholder, the same
// position and the same ext, so a prefix that runs through one proves nothing about the rows below it
static size_t token_prefix_len(const manifest & old, const llama_token * tokens, size_t n_tokens) {
    size_t lcp = 0;
    const size_t n = std::min(old.tokens.size(), n_tokens);
    while (lcp < n && old.tokens[lcp] == tokens[lcp] && tokens[lcp] != LLAMA_TOKEN_NULL) {
        ++lcp;
    }
    return lcp;
}

// rows of segment i that the new save (mn) keeps from the folder save it extends (old): pure manifest arithmetic,
// so a save from a context and a spill-append of a state held in RAM agree on what to keep. The keep rule itself
// is explained in state_seq_save_dir. 0 plus a non-empty reason: rewrite this segment. The caller still checks a
// few kept rows against its own copy of the new state
static uint64_t keep_rows(const manifest & old, const manifest & mn, size_t i, size_t lcp,
        const std::string & dir, std::string & reason) {
    const auto & s = mn.segs[i];
    if (i >= old.segs.size()) {
        reason = "segment layout changed";
        return 0;
    }
    const auto & o = old.segs[i];
    if (!o.is_rows || o.name != s.name || o.row_size != s.row_size) {
        reason = "segment layout changed (" + s.name + ")";
        return 0;
    }
    const row_meta & om = old.metas[o.meta];
    const row_meta & nm = mn.metas[s.meta];
    uint64_t m = std::min<uint64_t>({ o.n_rows, s.n_rows, (uint64_t) lcp });
    for (uint64_t j = 0; j < m; ++j) {
        if (!row_meta_eq(om, j, nm, j)) {
            m = j;
            break;
        }
    }
    int32_t p_min = INT32_MAX;
    for (uint64_t j = m; j < om.n(); ++j) {
        p_min = std::min(p_min, om.pos[j]);
    }
    for (uint64_t j = m; j < nm.n(); ++j) {
        p_min = std::min(p_min, nm.pos[j]);
    }
    uint64_t r = std::min<uint64_t>({ m, (uint64_t) lcp - 1 });   // the row index bound: a save in row order, so
    for (uint64_t j = 0; j < r; ++j) {                            // row j is token j. the position bound below
        if ((int64_t) nm.pos[j] + 1 >= (int64_t) lcp              // covers a save whose rows start past position 0.
                || nm.pos[j] >= p_min) {                          // a wrapped sliding window has both bounds
            r = j;                                                // loose at once only with M-RoPE on top of it,
            break;                                                // where the cell ext carries the token and the
        }                                                         // row comparison above stops m there.
    }
    if (r == 0) {
        reason = "no row can be kept (" + s.name + ")";
        return 0;
    }
    // std::filesystem, not ::stat: on Windows struct stat's st_size is 32-bit without
    // _FILE_OFFSET_BITS=64, so a segment of 2 GiB or more would fail with EOVERFLOW
    std::error_code ec;
    const auto seg_size = std::filesystem::file_size(seg_path(dir, i), ec);
    if (ec || seg_size < (std::uintmax_t) o.bytes) {
        reason = "segment file missing or short (" + s.name + ")";
        return 0;
    }
    return r;
}

// the manifest a finished walk describes: save and capture build it the same way, so a fix
// to the segment classification lands in both. the record is spent afterwards, so its
// headers and bracket metadata move out
manifest manifest_from_record(llama_io_write_record & rec, llama_state_seq_flags flags,
        const llama_token * tokens, size_t n_tokens) {
    manifest mn;
    mn.flags = flags;
    if (tokens) {
        mn.tokens.assign(tokens, tokens + n_tokens);
    }
    mn.hdr = std::move(rec.hdr);
    mn.ops = rec.ops;
    mn.segs.resize(rec.segs.size());
    for (size_t i = 0; i < rec.segs.size(); ++i) {
        const auto & rs = rec.segs[i];
        auto & s = mn.segs[i];
        s.name  = ggml_get_name(rs.tensor);
        s.bytes = rs.bytes;
        if (rs.bracket >= 0 && !rs.mixed) {
            const uint64_t n_rows = rec.brackets[rs.bracket].meta.n();
            if (n_rows > 0 && rs.bytes % n_rows == 0) {
                s.is_rows  = 1;
                s.row_size = rs.bytes / n_rows;
                s.n_rows   = n_rows;
                s.meta     = (uint32_t) rs.bracket;
            }
        }
    }
    for (auto & b : rec.brackets) {
        mn.metas.push_back(std::move(b.meta));
    }
    return mn;
}

} // namespace

size_t llama_context::state_seq_save_dir(llama_seq_id seq_id, const char * dir_c, const llama_token * tokens, size_t n_tokens,
        llama_state_seq_flags flags, llama_state_dir_stats * stats) {
    llama_state_dir_stats st_local;
    llama_state_dir_stats * st = stats ? stats : &st_local;
    memset(st, 0, sizeof(*st));
    // set once the save has removed the old manifest: until then the folder on disk is still a
    // complete older save, and a failure must not discard it
    bool touched = false;

    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        LLAMA_LOG_ERROR("%s: LLAMA_STATE_SEQ_FLAGS_ON_DEVICE is not supported\n", __func__);
        return 0;
    }

    const std::string dir = dir_c;
    const std::string path_man = dir + "/manifest";

    try {
        std::filesystem::create_directories(dir);

        // pass 1: walk the state, keep the headers, record the tensor writes
        llama_io_write_record rec;
        rec.write(&seq_io_magic, sizeof(seq_io_magic));
        rec.write(&seq_id, sizeof(seq_id));
        state_seq_write_data(rec, seq_id, flags);

        manifest mn = manifest_from_record(rec, flags, tokens, n_tokens);

        // the previous save, if any and if readable
        manifest old;
        bool have_old = false;
        {
            std::vector<uint8_t> b;
            if (read_file(path_man, b)) {
                try {
                    old = manifest_decode(b);
                    have_old = true;
                } catch (const std::exception & e) {
                    set_reason(st, std::string("previous manifest unusable: ") + e.what());
                }
            }
        }

        size_t lcp = 0;
        if (have_old && tokens) {
            lcp = token_prefix_len(old, tokens, n_tokens);
        }

        // rows to keep per segment
        std::vector<uint64_t> keep(mn.segs.size(), 0);
        bool any_rows = false, any_kept = false, any_trunc = false;
        if (have_old) {
            if (!tokens || old.tokens.empty()) {
                set_reason(st, "no tokens to compare with the previous save");
            } else if (old.flags != flags) {
                set_reason(st, "different state flags");
            } else if (lcp < 2) {
                set_reason(st, "no common token prefix with the previous save");
            }
        }
        std::vector<uint8_t> a, b;
        for (size_t i = 0; i < mn.segs.size(); ++i) {
            const auto & s = mn.segs[i];
            if (!s.is_rows) {
                continue;
            }
            any_rows = true;
            if (!have_old || !tokens || old.tokens.empty() || old.flags != flags || lcp < 2) {
                continue;
            }
            if (i >= old.segs.size()) {
                set_reason(st, "segment layout changed");
                continue;
            }
            const auto & o = old.segs[i];
            if (!o.is_rows || o.name != s.name || o.row_size != s.row_size) {
                set_reason(st, "segment layout changed (" + s.name + ")");
                continue;
            }
            // Keep rule, shared with the spill-append of a state held in RAM (see keep_rows). Row j of a save is
            // computed from the tokens and cells the attention can see from it: cells at a position up to pos[j] (for
            // M-RoPE, same position and a 2D ext not greater than j's). Let m be the first row that differs between
            // the old and the new save (token, position or ext). Row j < m is kept if pos[j] is below the position of
            // every row from m on, in either save: no changed row can be seen from it. This is conservative for
            // M-RoPE: a same-position row is always treated as visible. The kept rows are bounded by their own
            // position too, not only the row index, and below lcp-1 only: row j of the draft (MTP) KV depends on
            // token j+1.
            std::string reason;
            const uint64_t r = keep_rows(old, mn, i, lcp, dir, reason);
            if (!reason.empty()) {
                set_reason(st, reason);
                continue;
            }

            // sanity check: a few of the kept rows must equal the rows in the context
            bool same = true;
            {
                fd_guard fd;
                fd.fd = fd_open_ro(seg_path(dir, i).c_str());
                same = fd.fd >= 0;
                // first, last and 6 rows in between (cheap; not a proof: the token prefix is what makes rows reusable)
                std::vector<uint64_t> rows = { 0, r - 1 };
                for (uint64_t q = 1; q <= 6; ++q) {
                    rows.push_back(r*q/7);
                }
                // LLAMA_STATE_DIR_EXHAUSTIVE_CHECK=1: compare every kept row with the context (tests; costs a full read of the folder)
                  static const bool exhaustive = getenv("LLAMA_STATE_DIR_EXHAUSTIVE_CHECK") != nullptr;
                  if (exhaustive) {
                      for (uint64_t q = 0; q < r; ++q) { rows.push_back(q); }
                  }
                  for (uint64_t j : rows) {
                    if (!same) {
                        break;
                    }
                    const uint64_t so = j*s.row_size;
                    // the recorded tensor op holding this segment byte (rows never straddle ops)
                    const auto & rs = rec.segs[i];
                    const llama_io_write_record::tensor_op * top = nullptr;
                    for (size_t k : rs.ops) {
                        const auto & t = rec.t_ops[k];
                        if (so >= t.seg_off && so + s.row_size <= t.seg_off + t.size) {
                            top = &t;
                            break;
                        }
                    }
                    if (!top) {
                        same = false;
                        break;
                    }
                    a.resize(s.row_size);
                    b.resize(s.row_size);
                    ggml_backend_tensor_get(top->tensor, a.data(), top->t_off + (so - top->seg_off), s.row_size);
                    pread_all(fd.fd, b.data(), s.row_size, so);
                    same = memcmp(a.data(), b.data(), s.row_size) == 0;
                }
            }
            if (!same) {
                set_reason(st, "kept rows differ from the context (" + s.name + ")");
                continue;
            }

            keep[i]  = r;
            any_kept = true;
            // the row below lcp is rewritten anyway: an edit is when the new tokens do not extend the saved ones
            any_trunc = any_trunc || lcp < old.tokens.size();
        }

        if (!any_rows) {
            set_reason(st, "no KV rows in the state");
        }
        if (any_kept) {
            // a kept segment with reason set (others were rewritten) still counts as incremental
            st->mode = any_trunc ? LLAMA_STATE_DIR_TRUNCATE_APPEND : LLAMA_STATE_DIR_APPEND;
        } else {
            st->mode = LLAMA_STATE_DIR_FULL;
        }

        // from here on the folder is invalid until the new manifest is in place
        touched = true;
        std::filesystem::remove(path_man);
        for (size_t i = mn.segs.size(); i < old.segs.size(); ++i) {
            std::filesystem::remove(seg_path(dir, i));
        }
        {
            // make the removal durable before pass 2 starts overwriting the segments: the segments can reach the device
            // first, and then an older manifest with a valid checksum describes tails that are no longer its own
            sync_dir(dir);
        }

        // pass 2: the tensor data, in chunks
        std::vector<uint8_t> staging;
        uint64_t written = 0, whole = 0;
        for (size_t i = 0; i < mn.segs.size(); ++i) {
            const auto & s = mn.segs[i];
            const uint64_t keep_bytes = keep[i]*s.row_size;
            if (!s.is_rows) {
                whole += s.bytes; // no KV rows: nothing can be kept, so the whole segment is rewritten every save
            }

            fd_guard fd;
            fd.fd = fd_open_rw_create(seg_path(dir, i).c_str());
            if (fd.fd < 0) {
                throw std::runtime_error("cannot open " + seg_path(dir, i) + ": " + strerror(errno));
            }
            if (fd_truncate(fd.fd, keep_bytes) != 0) {
                throw std::runtime_error("cannot truncate " + seg_path(dir, i) + ": " + strerror(errno));
            }
            // the rows already in the file were flushed by the save that wrote them, so only a save that wrote to this
            // segment has to flush it again
            bool wrote = false;
            for (size_t k : rec.segs[i].ops) {
                const auto & t = rec.t_ops[k];
                uint64_t from = std::max<uint64_t>(t.seg_off, keep_bytes);
                const uint64_t end = t.seg_off + t.size;
                wrote = wrote || from < end;
                while (from < end) {
                    const uint64_t n = std::min<uint64_t>(chunk_size_get(), end - from);
                    if (staging.size() < n) {
                        staging.resize(n);
                    }
                    ggml_backend_tensor_get(t.tensor, staging.data(), t.t_off + (from - t.seg_off), n);
                    pwrite_all(fd.fd, staging.data(), n, from);
                    from    += n;
                    written += n;
                }
            }
            if (wrote) {
                fsync_all(fd.fd, seg_path(dir, i));
            }
        }

        // the manifest last: temp file, then rename. see write_manifest
        const std::vector<uint8_t> enc = manifest_encode(mn);
        write_manifest(dir, enc);
        written += enc.size();
        whole   += enc.size(); // the manifest goes out on every save

        st->bytes_total   = rec.n_bytes();
        st->bytes_written = written;
        st->bytes_whole   = whole;
        if (st->mode != LLAMA_STATE_DIR_FULL) {
            st->reason[0] = 0;
        }
        return rec.n_bytes();
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: failed to save state to %s: %s\n", __func__, dir.c_str(), e.what());
        std::error_code ec;
        // only a save that already removed the manifest may leave an incomplete folder behind;
        // one that failed earlier never touched the disk, so its still-valid older save stays
        if (touched) {
            std::filesystem::remove(path_man, ec);
        }
        set_reason(st, e.what());
        return 0;
    }
}

size_t llama_context::state_seq_load_dir(llama_seq_id seq_id, const char * dir_c, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        LLAMA_LOG_ERROR("%s: LLAMA_STATE_SEQ_FLAGS_ON_DEVICE is not supported\n", __func__);
        return 0;
    }

    const std::string dir = dir_c;

    manifest mn;
    std::vector<fd_guard> fdg;
    std::vector<int> fds;
    try {
        std::vector<uint8_t> b;
        if (!read_file(dir + "/manifest", b)) {
            throw std::runtime_error("no manifest");
        }
        mn = manifest_decode(b);
        if (mn.flags != flags) {
            throw std::runtime_error("saved with different flags");
        }
        fdg.resize(mn.segs.size());
        for (size_t i = 0; i < mn.segs.size(); ++i) {
            fdg[i].fd = fd_open_ro(seg_path(dir, i).c_str());
            std::error_code ec;
            const auto seg_size = std::filesystem::file_size(seg_path(dir, i), ec);  // see the save: 32-bit st_size on Windows
            if (fdg[i].fd < 0 || ec || seg_size < (std::uintmax_t) mn.segs[i].bytes) {
                throw std::runtime_error("segment file missing or short: " + seg_path(dir, i));
            }
            fds.push_back(fdg[i].fd);
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: cannot load state from %s: %s\n", __func__, dir.c_str(), e.what());
        return 0;
    }

    llama_io_read_dir io(mn, fds);
    bool cells_exist = false;
    try {
        uint32_t magic;
        io.read(&magic, sizeof(magic));
        if (magic != seq_io_magic) {
            throw std::runtime_error("wrong sequence state magic");
        }
        llama_seq_id seq_id_read;
        io.read(&seq_id_read, sizeof(seq_id_read));

        state_seq_read_data(io, seq_id, flags);
        cells_exist = true;

        if (io.n_bytes() != io.size_total()) {
            throw std::runtime_error("state size mismatch");
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: error loading state from %s: %s\n", __func__, dir.c_str(), e.what());
        io.discard();
        if (cells_exist && memory) {
            // the cells are in the index but their data was never committed: leave the sequence empty rather
            // than let the next decode read whatever those tensors happen to hold
            memory->seq_rm(seq_id, -1, -1);
        }
        return 0;
    }

    try {
        io.commit();
    } catch (const std::exception & e) {
        // the cells are in place but not all of their data: the sequence goes
        LLAMA_LOG_ERROR("%s: error reading state data from %s: %s\n", __func__, dir.c_str(), e.what());
        if (memory) {
            memory->seq_rm(seq_id, -1, -1);
        }
        return 0;
    }

    return io.size_total();
}

size_t llama_state_seq_save_dir(llama_context * ctx, llama_seq_id seq_id, const char * dir, const llama_token * tokens,
        size_t n_tokens, llama_state_seq_flags flags, llama_state_dir_stats * stats) {
    ctx->synchronize();

    return ctx->state_seq_save_dir(seq_id, dir, tokens, n_tokens, flags, stats);
}

size_t llama_state_seq_load_dir(llama_context * ctx, llama_seq_id seq_id, const char * dir, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_load_dir(seq_id, dir, flags);
}

// the walk llama_state_seq_save_dir does before it touches the disk, stopping at the manifest: no folder, no tokens
// (they belong to the prompt, which the caller only knows at spill time)
size_t llama_context::state_dir_capture(llama_seq_id seq_id, llama_state_seq_flags flags, uint8_t * dst, size_t dst_size) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        LLAMA_LOG_ERROR("%s: LLAMA_STATE_SEQ_FLAGS_ON_DEVICE is not supported\n", __func__);
        return 0;
    }

    try {
        llama_io_write_record rec;
        rec.write(&seq_io_magic, sizeof(seq_io_magic));
        rec.write(&seq_id, sizeof(seq_id));
        state_seq_write_data(rec, seq_id, flags);

        manifest mn = manifest_from_record(rec, flags, nullptr, 0);

        const std::vector<uint8_t> enc = manifest_encode(mn);

        if (!dst) {
            return enc.size();
        }
        if (dst_size < enc.size()) {
            LLAMA_LOG_ERROR("%s: capture needs %zu bytes, the buffer holds %zu\n", __func__, enc.size(), dst_size);
            return 0;
        }
        std::memcpy(dst, enc.data(), enc.size());
        return enc.size();
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: failed to capture the state of seq %d: %s\n", __func__, seq_id, e.what());
        return 0;
    }
}

size_t llama_state_dir_capture(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags,
        uint8_t * dst, size_t dst_size) {
    ctx->synchronize();

    return ctx->state_dir_capture(seq_id, flags, dst, dst_size);
}

size_t llama_state_dir_spill_append(const char * dir_c, const llama_token * tokens, size_t n_tokens,
        const uint8_t * data, size_t size, const uint8_t * capture, size_t capture_size,
        llama_state_dir_stats * stats) {
    llama_state_dir_stats st_local;
    llama_state_dir_stats * st = stats ? stats : &st_local;
    memset(st, 0, sizeof(*st));

    const std::string dir = dir_c;
    const std::string path_man = dir + "/manifest";
    bool touched = false;

    try {
        if (!data || !capture) {
            throw std::runtime_error("no state or no capture");
        }

        manifest mn = manifest_decode(std::vector<uint8_t>(capture, capture + capture_size));
        mn.tokens.assign(tokens, tokens + n_tokens);

        uint64_t stream = 0;
        for (const auto & o : mn.ops) {
            stream += o.size;
        }
        if (stream != size) {
            throw std::runtime_error("the capture covers " + std::to_string(stream) +
                    " bytes of stream, the state has " + std::to_string(size));
        }

        std::filesystem::create_directories(dir);

        // the folder an earlier save wrote, if any
        manifest old;
        bool have_old = false;
        {
            std::vector<uint8_t> b;
            if (read_file(path_man, b)) {
                try {
                    old = manifest_decode(b);
                    have_old = true;
                } catch (const std::exception &) {
                }
            }
        }

        size_t lcp = 0;
        if (have_old && tokens && !old.tokens.empty() && old.flags == mn.flags) {
            lcp = token_prefix_len(old, tokens, n_tokens);
        }

        std::vector<uint64_t> keep(mn.segs.size(), 0);
        bool any_kept = false, any_trunc = false;
        bool any_rows = false;

        // stream position of each op, so a segment byte can be found in the buffer (rows never straddle ops)
        std::vector<uint64_t> starts(mn.ops.size());
        {
            uint64_t p = 0;
            for (size_t k = 0; k < mn.ops.size(); ++k) {
                starts[k] = p;
                p += mn.ops[k].size;
            }
        }
        auto buf_at = [&](size_t seg, uint64_t so) -> const uint8_t * {
            for (size_t k = 0; k < mn.ops.size(); ++k) {
                const auto & o = mn.ops[k];
                if (o.kind == OP_SEG && (size_t) o.seg == seg && so >= o.off && so < o.off + o.size) {
                    return data + starts[k] + (so - o.off);
                }
            }
            return nullptr;
        };

        if (have_old && lcp < 2) {
            set_reason(st, "no common token prefix with the previous save");
        }
        if (have_old && old.flags != mn.flags) {
            set_reason(st, "different state flags");
        }

        for (size_t i = 0; i < mn.segs.size(); ++i) {
            const auto & s = mn.segs[i];
            if (!s.is_rows) {
                continue;
            }
            any_rows = true;
            if (!have_old || lcp < 2) {
                continue;
            }
            std::string reason;
            const uint64_t r = keep_rows(old, mn, i, lcp, dir, reason);
            if (!reason.empty()) {
                set_reason(st, reason);
                continue;
            }

            // the same spot check the save from a context runs: a few of the kept rows must equal the buffer's
            // bytes at the same segment offsets (the token prefix is what makes rows reusable, this only catches
            // a folder that stopped matching)
            bool same = true;
            {
                fd_guard fd;
                fd.fd = fd_open_ro(seg_path(dir, i).c_str());
                same = fd.fd >= 0;
                std::vector<uint64_t> rows = { 0, r - 1 };
                for (uint64_t q = 1; q <= 6; ++q) {
                    rows.push_back(r*q/7);
                }
                std::vector<uint8_t> a(s.row_size);
                for (uint64_t j : rows) {
                    if (!same) {
                        break;
                    }
                    const uint64_t so = j*s.row_size;
                    const uint8_t * src = buf_at(i, so);
                    if (!src) {
                        same = false;
                        break;
                    }
                    try {
                        pread_all(fd.fd, a.data(), s.row_size, so);
                    } catch (...) {
                        // an unreadable row is a mismatch, not a failed spill: the folder gets a fresh full save
                        same = false;
                        break;
                    }
                    same = memcmp(a.data(), src, s.row_size) == 0;
                }
            }
            if (!same) {
                set_reason(st, "kept rows differ from the buffer (" + s.name + ")");
                continue;
            }

            keep[i]  = r;
            any_kept = true;
            any_trunc = any_trunc || lcp < old.tokens.size();
        }

        if (!any_rows) {
            set_reason(st, "no KV rows in the state");
        }

        if (any_kept) {
            st->mode = any_trunc ? LLAMA_STATE_DIR_TRUNCATE_APPEND : LLAMA_STATE_DIR_APPEND;
        } else {
            st->mode = LLAMA_STATE_DIR_FULL;
        }

        // from here the folder is invalid until the new manifest is in place, as in state_seq_save_dir: the old
        // manifest goes first, so a spill that dies halfway is never read back over half-new segment bytes
        touched = true;
        std::filesystem::remove(path_man);
        for (size_t i = mn.segs.size(); i < old.segs.size(); ++i) {
            std::filesystem::remove(seg_path(dir, i));
        }
        sync_dir(dir);

        std::vector<fd_guard> fds(mn.segs.size());
        std::vector<uint64_t> keep_bytes(mn.segs.size(), 0);
        for (size_t i = 0; i < mn.segs.size(); ++i) {
            keep_bytes[i] = keep[i] * mn.segs[i].row_size;
            fds[i].fd = fd_open_rw_create(seg_path(dir, i).c_str());
            if (fds[i].fd < 0) {
                throw std::runtime_error("cannot open " + seg_path(dir, i) + ": " + strerror(errno));
            }
            if (fd_truncate(fds[i].fd, keep_bytes[i]) != 0) {
                throw std::runtime_error("cannot truncate " + seg_path(dir, i) + ": " + strerror(errno));
            }
        }

        // the ops are the stream in order; the kept bytes are already in the file, only the rest goes out
        uint64_t written = 0, whole = 0;
        for (size_t k = 0; k < mn.ops.size(); ++k) {
            const auto & o = mn.ops[k];
            if (o.kind == OP_SEG) {
                const uint64_t from  = std::max<uint64_t>(o.off, keep_bytes[o.seg]);
                const uint64_t n     = o.off + o.size > from ? o.off + o.size - from : 0;
                if (n) {
                    pwrite_all(fds[o.seg].fd, data + starts[k] + (from - o.off), n, from);
                    written += n;
                }
            }
        }

        for (size_t i = 0; i < mn.segs.size(); ++i) {
            if (!mn.segs[i].is_rows) {
                whole += mn.segs[i].bytes; // no KV rows: rewritten in full whatever the prefix match
            }
            if (fd_truncate(fds[i].fd, mn.segs[i].bytes) != 0) {
                throw std::runtime_error("cannot size " + seg_path(dir, i) + ": " + strerror(errno));
            }
            fsync_all(fds[i].fd, seg_path(dir, i));
        }

        const std::vector<uint8_t> enc = manifest_encode(mn);
        write_manifest(dir, enc);
        written += enc.size();
        whole   += enc.size();

        st->bytes_total   = size;
        st->bytes_written = written;
        st->bytes_whole   = whole;
        if (st->mode != LLAMA_STATE_DIR_FULL) {
            st->reason[0] = 0;
        }
        return size;
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: failed to spill the state to %s: %s\n", __func__, dir.c_str(), e.what());
        if (touched) {
            std::error_code ec;
            std::filesystem::remove(path_man, ec);
        }
        return 0;
    }
}

size_t llama_state_dir_spill(const char * dir_c, const llama_token * tokens, size_t n_tokens,
        const uint8_t * data, size_t size, const uint8_t * capture, size_t capture_size) {
    const std::string dir = dir_c;
    const std::string path_man = dir + "/manifest";

    try {
        if (!data || !capture) {
            throw std::runtime_error("no state or no capture");
        }

        manifest mn = manifest_decode(std::vector<uint8_t>(capture, capture + capture_size));

        // the prompt is not part of the state, so the capture cannot carry it
        mn.tokens.assign(tokens, tokens + n_tokens);

        // the ops tile the stream the state was written to, so their sizes have to add up to it: a capture from a
        // different state, or from a context that has moved on, is refused rather than written out as a folder
        uint64_t stream = 0;
        for (const auto & o : mn.ops) {
            stream += o.size;
        }
        if (stream != size) {
            throw std::runtime_error("the capture covers " + std::to_string(stream) +
                    " bytes of stream, the state has " + std::to_string(size));
        }

        std::filesystem::create_directories(dir);

        // the old manifest goes before the segments are truncated, as in save_dir: a spill
        // that dies halfway must not leave a valid manifest over half-new segment bytes
        std::filesystem::remove(path_man);
        sync_dir(dir);

        std::vector<fd_guard> fds(mn.segs.size());
        for (size_t i = 0; i < mn.segs.size(); ++i) {
            fds[i].fd = fd_open_rw_trunc(seg_path(dir, i).c_str());
            if (fds[i].fd < 0) {
                throw std::runtime_error("cannot open " + seg_path(dir, i) + ": " + strerror(errno));
            }
        }

        // the ops are the stream in order: the header bytes live in the manifest, the segment bytes in the state
        uint64_t pos = 0;
        for (const auto & o : mn.ops) {
            if (o.kind == OP_SEG) {
                pwrite_all(fds[o.seg].fd, data + pos, o.size, o.off);
            }
            pos += o.size;
        }

        for (size_t i = 0; i < mn.segs.size(); ++i) {
            // the loader refuses a segment file that is shorter than the manifest promises, so the file gets the
            // size the manifest says even where the state left a hole
            if (fd_truncate(fds[i].fd, mn.segs[i].bytes) != 0) {
                throw std::runtime_error("cannot size " + seg_path(dir, i) + ": " + strerror(errno));
            }
            fsync_all(fds[i].fd, seg_path(dir, i));
        }

        write_manifest(dir, manifest_encode(mn));

        return size;
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: failed to spill the state to %s: %s\n", __func__, dir.c_str(), e.what());
        std::error_code ec;
        std::filesystem::remove(path_man, ec);
        return 0;
    }
}
