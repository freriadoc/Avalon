#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

struct ggml_tensor;

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // bytes written so far
    virtual size_t n_bytes() = 0;

    // optional (used by llama_state_seq_save_dir): a KV cache announces that every write_tensor() call until
    // kv_rows_end() writes whole cell rows, each tensor's calls covering the n cells in this order. Row j is the cell at
    // position pos[j], with the extra cell data ext[ext_off[j] .. ext_off[j+1]) (empty when the cache has none). Only
    // asked for when wants_kv_rows() is true.
    virtual bool wants_kv_rows() const { return false; }
    virtual void kv_rows_begin(const int32_t * /* pos */, const uint8_t * /* ext */, const uint64_t * /* ext_off */,
            uint32_t /* n */) {}
    virtual void kv_rows_end() {}

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // drop tensor data that has been read but not yet applied (e.g. when a restore fails)
    virtual void discard() {}

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);
};
