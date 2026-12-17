#!/usr/bin/env python3
# Validate a qwen4exp slice made by slice-qwen4exp.py: descriptor/tensor consistency and the
# PLE head-rewrite invariant, without loading the model. Complements check-packed-experts.py,
# which validates a packed file against its source; this validates the slice's own rewrites.
#
# usage: check-qwen4exp-slice.py <slice.gguf>
# exits 0 when every invariant holds, 1 with one line per violation.

import struct
import sys


def rd_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def rd_val(f, t):
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B",
           10: "<Q", 11: "<q", 12: "<d"}
    if t in fmt:
        return struct.unpack(fmt[t], f.read(struct.calcsize(fmt[t])))[0]
    if t == 8:
        return rd_str(f)
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        return [rd_val(f, et) for _ in range(n)]
    if t == 13:
        n = struct.unpack("<Q", f.read(8))[0]
        out = []
        for _ in range(n):
            kt = struct.unpack("<I", f.read(4))[0]
            k = rd_val(f, kt)
            vt = struct.unpack("<I", f.read(4))[0]
            out.append((k, rd_val(f, vt)))
        return out
    raise ValueError("unknown GGUF type %d" % t)


def parse(path):
    kv = {}
    tensors = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        struct.unpack("<I", f.read(4))[0]  # version
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_kv):
            k = rd_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            kv[k] = rd_val(f, t)
        for _ in range(n_tensors):
            name = rd_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            struct.unpack("<I", f.read(4))[0]  # ggml type
            struct.unpack("<Q", f.read(8))[0]  # data offset
            tensors[name] = dims
    return kv, tensors


def main():
    if len(sys.argv) != 2:
        sys.stdout.write("usage: check-qwen4exp-slice.py <slice.gguf>\n")
        return 1
    kv, tensors = parse(sys.argv[1])
    errs = []

    def need(name):
        if name not in kv:
            errs.append("missing kv %s" % name)
            return None
        return kv[name]

    n_layer = need("qwen4exp.block_count")
    n_expert = need("qwen4exp.expert_count")
    if errs:
        for e in errs:
            sys.stdout.write(e + "\n")
        return 1

    if any(k.startswith("split.") for k in kv):
        errs.append("split.* keys must not survive slicing")

    cr = kv.get("qwen4exp.attention.compress_ratios")
    if cr is None or len(cr) != n_layer:
        errs.append("compress_ratios length must equal block_count")

    layers = set()
    for name in tensors:
        if name.startswith("blk."):
            layers.add(int(name.split(".")[1]))
    if layers != set(range(n_layer)):
        errs.append("blk.* layers %s do not match block_count %d" % (sorted(layers), n_layer))

    for li in range(n_layer):
        desc = kv.get("avalon.experts_packed.blk.%d" % li)
        packed = tensors.get("blk.%d.ffn_exps_packed" % li)
        gate_inp = tensors.get("blk.%d.ffn_gate_inp.weight" % li)
        if desc is None or packed is None:
            errs.append("layer %d: packed expert tensor or descriptor missing" % li)
            continue
        if desc[1] != n_expert:
            errs.append("layer %d: descriptor expert count %d != expert_count %d" % (li, desc[1], n_expert))
        if packed[1] != n_expert:
            errs.append("layer %d: ffn_exps_packed rows %d != expert_count %d" % (li, packed[1], n_expert))
        if packed[0] != desc[0]:
            errs.append("layer %d: ffn_exps_packed stride %d != descriptor stride %d" % (li, packed[0], desc[0]))
        if gate_inp is not None and gate_inp[1] != n_expert:
            errs.append("layer %d: ffn_gate_inp rows %d != expert_count %d" % (li, gate_inp[1], n_expert))
    for k in kv:
        if k.startswith("avalon.experts_packed.blk."):
            li = int(k.rsplit(".", 1)[1])
            if li >= n_layer:
                errs.append("descriptor %s kept for a dropped layer" % k)

    ple_layers = kv.get("qwen4exp.ple.layers", [])
    if ple_layers:
        for li in ple_layers:
            if li >= n_layer:
                errs.append("ple layer %d out of range" % li)
        hv = kv.get("qwen4exp.ple.head_vocab_sizes", [])
        off = kv.get("qwen4exp.ple.head_offsets", [])
        table = tensors.get("per_layer_token_embd.weight")
        if not hv or len(hv) != len(off):
            errs.append("head_vocab_sizes and head_offsets must exist and be equally long")
        elif table is None:
            errs.append("PLE layers present but per_layer_token_embd.weight missing")
        else:
            rows = table[1]
            for i in range(len(hv)):
                if off[i] + hv[i] > rows:
                    errs.append("PLE head %d: offset %d + vocab %d exceeds table rows %d"
                                % (i, off[i], hv[i], rows))

    for e in errs:
        sys.stdout.write(e + "\n")
    if not errs:
        sys.stdout.write("slice ok: %d layers, %d experts, %d tensors\n"
                         % (n_layer, n_expert, len(tensors)))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
