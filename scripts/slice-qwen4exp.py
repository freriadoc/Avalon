#!/usr/bin/env python3
# Slice a qwen4exp GGUF to a small test fixture.
#
# usage: slice-qwen4exp.py <shard1-or-dir> <out.gguf> [experts=64] [ple_rows=250000] [keep_layers=4]
#
# Keeps layers 0..keep_layers-1; keep_layers must be >= 4: layer 1 carries the PLE branch (the
# mid-graph embedding injection that forces scheduler splits), layer 3 is the first full-attention
# layer (compress_ratios[3]=4). Below 4 the KV cache would have no layers and the hybrid graph
# input aborts in set_input_k_idxs - a shape the real model never has. Experts: keep the first K-1 plus the file's LAST expert, whose trailing pad
# already holds its own head bytes (packer convention, scripts/pack-experts.py) - no pad
# rewrite needed. The PLE n-gram table is shrunk with rewritten head_vocab_sizes/head_offsets so
# the runtime row index (hash % size + offset) stays in range.
#
# Drops: output.weight (the arch ties it to token_embd), split.*, imatrix keys,
# avalon.experts_packed.blk.N of dropped layers.
# Rewrites: qwen4exp.block_count, qwen4exp.expert_count, kept packed-expert descriptors
# (element 1), per-layer arrays trimmed to keep_layers.

import glob
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py"))
import gguf  # noqa: E402  (for exact per-tensor n_bytes; needs numpy)

ALIGN = 32
# GGUF v3 value types: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 str,
# 9 array, 10 u64, 11 i64, 12 f64, 13 map
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B",
       10: "<Q", 11: "<q", 12: "<d"}
T_STR, T_ARR, T_MAP = 8, 9, 13


def rd_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def rd_val(f, t):
    if t in FMT:
        return struct.unpack(FMT[t], f.read(struct.calcsize(FMT[t])))[0]
    if t == T_STR:
        return rd_str(f)
    if t == T_ARR:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        return (et, [rd_val(f, et) for _ in range(n)])
    if t == T_MAP:
        n = struct.unpack("<Q", f.read(8))[0]
        pairs = []
        for _ in range(n):
            kt = struct.unpack("<I", f.read(4))[0]
            k = rd_val(f, kt)
            vt = struct.unpack("<I", f.read(4))[0]
            pairs.append((kt, k, vt, rd_val(f, vt)))
        return pairs
    raise ValueError(f"unknown GGUF type {t}")


def wr_str(out, s):
    b = s.encode("utf-8")
    out.write(struct.pack("<Q", len(b)) + b)


def wr_val(out, t, v):
    if t in FMT:
        out.write(struct.pack(FMT[t], v))
    elif t == T_STR:
        wr_str(out, v)
    elif t == T_ARR:
        et, items = v
        out.write(struct.pack("<I", et) + struct.pack("<Q", len(items)))
        for x in items:
            wr_val(out, et, x)
    elif t == T_MAP:
        out.write(struct.pack("<Q", len(v)))
        for kt, k, vt, val in v:
            wr_val(out, kt, k)
            wr_val(out, vt, val)
    else:
        raise ValueError(t)


def parse_header(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not GGUF")
        ver = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        kv = []
        for _ in range(n_kv):
            k = rd_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            kv.append((k, t, rd_val(f, t)))
        tensors = []
        for _ in range(n_tensors):
            name = rd_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            dt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors.append((name, dims, dt, off))
        align = next((v for k, t, v in kv if k == "general.alignment"), 32)
        # the data section starts at the aligned offset after the tensor records
        return ver, kv, tensors, (f.tell() + align - 1) // align * align


def main():
    src, dst = sys.argv[1], sys.argv[2]
    kw = dict(a.split("=", 1) for a in sys.argv[3:])
    K = int(kw.get("experts", 64))
    ple_rows = int(kw.get("ple_rows", 250000))
    keep_layers = int(kw.get("keep_layers", 4))
    assert keep_layers >= 4, "need layer 3 (the first full-attention layer) for a valid KV cache"

    if os.path.isdir(src):
        d = src
        shards = sorted(glob.glob(os.path.join(d, "*.gguf")))
        first = next((p for p in shards if ".00001-of-" in p), shards[0])
    else:
        d, first = os.path.dirname(src), src
        _, kv, _, _ = parse_header(src)
        nsplit = next((v for k, t, v in kv if k == "split.count"), 1)
        stem = os.path.basename(first)
        cut = stem.find("-00001-of-")
        shards = sorted(glob.glob(os.path.join(d, stem[:cut] + "-*.gguf"))) if nsplit > 1 else [src]
    print(f"metadata from {os.path.basename(first)}, {len(shards)} shards")  # noqa: NP100

    info = {}
    nbytes = {}
    data_start = {}
    kv0 = []  # KV pairs of the metadata shard (first), filled in the scan below
    for si, sp in enumerate(shards):
        _, kv, ts, ds = parse_header(sp)
        if os.path.abspath(sp) == os.path.abspath(first):
            kv0 = kv
        data_start[si] = ds
        for name, dims, dt, off in ts:
            info[name] = (dims, dt, si, off)
        for t in gguf.GGUFReader(sp).tensors:
            nbytes[t.name] = int(t.n_bytes)
    print(f"tensors seen: {len(info)}")  # noqa: NP100
    assert next((v for k, t, v in kv0 if k == "general.alignment"), 32) == ALIGN, \
        "source data alignment differs from the writer's ALIGN"

    def region_bytes(name):
        return nbytes[name]

    # ---- KV rewrite ----
    heads = 16
    hv = ple_rows // heads
    assert ple_rows % heads == 0
    drop = {"split.count", "split.no", "split.tensors.count", "quantize.imatrix.file",
            "quantize.imatrix.dataset", "quantize.imatrix.entries_count",
            "quantize.imatrix.chunks_count"}
    out_kv = []
    for k, t, v in kv0:
        if k in drop or k.startswith("avalon.experts_packed."):
            continue
        if k == "qwen4exp.block_count":
            out_kv.append((k, t, keep_layers))
        elif k == "qwen4exp.expert_count":
            out_kv.append((k, t, K))
        elif k == "qwen4exp.attention.compress_ratios" or (
                k.startswith("qwen4exp.") and t == T_ARR and isinstance(v, tuple)
                and len(v[1]) == 48):
            et, items = v
            out_kv.append((k, T_ARR, (et, items[:keep_layers])))
        elif k == "qwen4exp.ple.head_vocab_sizes":
            out_kv.append((k, T_ARR, (v[0], [hv] * heads)))
        elif k == "qwen4exp.ple.head_offsets":
            out_kv.append((k, T_ARR, (v[0], [hv * i for i in range(heads)])))
        else:
            out_kv.append((k, t, v))
    for k, t, v in kv0:
        if k.startswith("avalon.experts_packed.blk."):
            li = int(k.rsplit(".", 1)[1])
            if li < keep_layers:
                et, items = v
                items = list(items)
                assert items[1] >= K, f"{k}: file has {items[1]} experts, asked {K}"
                items[1] = K
                out_kv.append((k, T_ARR, (et, items)))

    # ---- tensor plan ----
    keep = []  # (name, dims, dtype, [(shard, off, nbytes), ...])

    def add(name, dims=None, segs=None):
        dims_, dt, si, off = info[name]
        keep.append((name, list(dims or dims_), dt,
                     segs or [(si, off, region_bytes(name))]))

    add("token_embd.weight")
    for g in ("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"):
        add(g)

    if ple_rows and "per_layer_token_embd.weight" in info:
        dims, dt, si, off = info["per_layer_token_embd.weight"]
        region = region_bytes("per_layer_token_embd.weight")
        assert region % dims[1] == 0, "per-layer table rows not uniform"
        row = region // dims[1]
        add("per_layer_token_embd.weight", dims=[dims[0], ple_rows],
            segs=[(si, off, row * ple_rows)])

    per_layer = {}
    for name in info:
        if name.startswith("blk."):
            per_layer.setdefault(int(name.split(".")[1]), []).append(name)

    for li in range(keep_layers):
        for name in sorted(per_layer[li]):
            dims, dt, si, off = info[name]
            if "ffn_exps_packed" in name:
                stride, n_expert = dims
                segs = [(si, off, stride * (K - 1)),
                        (si, off + stride * (n_expert - 1), stride)]
                add(name, dims=[stride, K], segs=segs)
            elif "ffn_gate_inp.weight" in name:
                region = region_bytes(name)
                assert region % dims[1] == 0, f"{name}: router rows not uniform"
                row = region // dims[1]
                segs = [(si, off, row * (K - 1)), (si, off + row * (dims[1] - 1), row)]
                add(name, dims=[dims[0], K], segs=segs)
            else:
                add(name)

    # ---- write ----
    out = open(dst, "wb")
    out.write(b"GGUF" + struct.pack("<I", 3)
              + struct.pack("<Q", len(keep)) + struct.pack("<Q", len(out_kv)))
    for k, t, v in out_kv:
        wr_str(out, k)
        out.write(struct.pack("<I", t))
        wr_val(out, t, v)
    hdr_end = out.tell()

    def rec_bytes(name, dims, dt, rel):
        b = b""
        nb = name.encode("utf-8")
        b += struct.pack("<Q", len(nb)) + nb
        b += struct.pack("<I", len(dims))
        for d in dims:
            b += struct.pack("<Q", d)
        return b + struct.pack("<I", dt) + struct.pack("<Q", rel)

    rec_size = sum(len(rec_bytes(name, dims, dt, 0)) for name, dims, dt, segs in keep)
    data_start_out = ((hdr_end + rec_size + ALIGN - 1) // ALIGN) * ALIGN
    cur = data_start_out
    for name, dims, dt, segs in keep:
        nb = sum(s[2] for s in segs)
        out.write(rec_bytes(name, dims, dt, cur - data_start_out))
        cur += nb
        cur = ((cur + ALIGN - 1) // ALIGN) * ALIGN
    out.write(b"\0" * (data_start_out - out.tell()))
    files = {}
    for name, dims, dt, segs in keep:
        written = 0
        for si, off, nb in segs:
            f = files.setdefault(si, open(shards[si], "rb"))
            f.seek(data_start[si] + off)
            remaining = nb
            while remaining:
                chunk = f.read(min(remaining, 1 << 22))
                out.write(chunk)
                remaining -= len(chunk)
            written += nb
        pad = ((written + ALIGN - 1) // ALIGN) * ALIGN - written
        out.write(b"\0" * pad)
    for f in files.values():
        f.close()
    out.close()
    print(f"wrote {dst}: {len(keep)} tensors, {len(out_kv)} kvs, "  # noqa: NP100
          f"{os.path.getsize(dst) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
