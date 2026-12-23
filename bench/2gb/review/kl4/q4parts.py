"""q4parts.py SHARD1 SHARD2 OUT VARIANT... - Unsloth's Qwen4-35B-A3B in the layout llama.cpp 3cf0325 loads (q4split.py), as a
GGUF in three parts, so that variants of a few matrices share the rest:
    OUT/<variant>-00001-of-00003.gguf   the metadata and the matrices that some variant changes, in this variant's types
    OUT/<variant>-00002-of-00003.gguf   a link to SHARD2, the n-gram table, as Unsloth has it (its split.no is 1)
    OUT/<variant>-00003-of-00003.gguf   a link to OUT/rest.gguf, everything else, the merged tensors split by rows
A variant: as-is (every type the file's); dense-q5_k (what --dense-type q5_k changes in the engine: the attention's and
the recurrent layers' projections and the shared experts, from Q8_0); hc_up-f32 (the hyper-connections' second matrices
in floats, the values the file has).  The conversions are convert.cpp's.
"""
import ctypes
import os
import re
import struct
import sys
import time

sys.path.insert(0, os.path.expanduser("~/2gbvram/bench"))
import q4split as q  # noqa: E402

DENSE = re.compile(r"blk\.\d+\.(attn_(qkv|gate|q|k|v|output)|ssm_out|ffn_(gate|up|down)_shexp)\.weight$")
HC_UP = re.compile(r"blk\.\d+\.hc_(attn|ffn)_up\.weight$")
RULES = {"as-is": lambda name, t: t,
         "dense-q5_k": lambda name, t: 13 if DENSE.match(name) and t == 8 else t,
         "hc_up-f32": lambda name, t: 0 if HC_UP.match(name) and t != 0 else t}


def key(k, t, raw):
    return struct.pack("<Q", len(k)) + k.encode() + struct.pack("<I", t) + raw


def text(s):
    return struct.pack("<Q", len(s)) + s.encode()


def header(tensors, meta):
    """GGUF's header for these (name, dims, type) with their data back to back, and each one's offset"""
    h = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(meta))] + [key(*m) for m in meta]
    off, offs = 0, []
    for name, dims, t in tensors:
        h += [text(name), struct.pack("<I", len(dims)), struct.pack("<%dQ" % len(dims), *dims), struct.pack("<IQ", t, off)]
        offs.append(off)
        off = (off + q.nbytes(t, dims) + q.ALIGN - 1) // q.ALIGN * q.ALIGN
    h = b"".join(h)
    return h + b"\0" * (-len(h) % q.ALIGN), offs, off


def main():
    s1, s2, out, *variants = sys.argv[1:]
    kv, t1, d1 = q.parse(s1)
    kv2, t2, _ = q.parse(s2)
    P = "qwen4exp."
    trunk = q.u32_of(kv, P + "block_count") - q.u32_of(kv, P + "nextn_predict_layers")
    state, group, inner = (q.u32_of(kv, P + "ssm." + n) for n in ("state_size", "group_count", "inner_size"))
    hc, lr = q.u32_of(kv, P + "hyper_connection.count"), q.u32_of(kv, P + "hyper_connection.low_rank")
    qkv, beta = 2 * state * group + inner, inner // state
    parts = {"attn_qkv_gate": [("attn_qkv", qkv), ("attn_gate", inner)], "ssm_beta_alpha": [("ssm_beta", beta), ("ssm_alpha", beta)],
             "hc_attn_down_inject": [("hc_attn_down", lr), ("hc_attn_inject", hc)], "hc_ffn_down_inject": [("hc_ffn_down", lr), ("hc_ffn_inject", hc)]}
    plan = []   # (name, dims, type, offset in SHARD1)
    for name, dims, t, off in t1:
        if name.startswith("blk.%d." % trunk):
            continue   # the MTP block
        stem = name[:-len(".weight")].rsplit(".", 1)[-1] if name.endswith(".weight") else ""
        at = d1 + off
        if stem in parts and name.startswith("blk."):
            assert sum(n for _, n in parts[stem]) == dims[1], name
            for part, n in parts[stem]:
                plan.append((name.replace(stem, part), [dims[0], n], t, at))
                at += n * q.row_bytes(t, dims[0])
        else:
            plan.append((name, dims, t, at))
    meta = []
    for k, t, raw in kv:
        if k.startswith("split.") or k == P + "nextn_predict_layers":
            continue
        if k == P + "block_count":
            raw = struct.pack("<I" if t == 4 else "<Q", trunk)
        elif k in (P + "attention.compress_ratios", P + "attention.recurrent_layers") and t == 9:
            raw = q.cut_array(raw, trunk)
        elif k == "tokenizer.ggml.pre":
            raw = text("qwen2")   # this llama.cpp does not know "qwen4"; only its own tokenizing reads it, and it is not used
        meta.append((k, t, raw))
    assert [struct.unpack("<H", raw)[0] for k, _, raw in kv2 if k == "split.no"] == [1], "SHARD2 is not a second part"
    split = lambda no: [("split.no", 2, struct.pack("<H", no)), ("split.count", 2, struct.pack("<H", 3)),
                        ("split.tensors.count", 5, struct.pack("<i", len(plan) + len(t2)))]
    moved = {n for n, dims, t, at in plan if any(RULES[v](n, t) != t for v in variants)}
    if not moved:
        moved = {n for n, *_ in plan if DENSE.match(n)}
    lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "convert.so"))
    src = open(s1, "rb")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    rest = [p for p in plan if p[0] not in moved]
    h, offs, size = header([p[:3] for p in rest], split(2))
    with open(f"{out}/rest.gguf", "wb") as f:
        f.write(h)
        for (name, dims, t, at), off in zip(rest, offs):
            f.seek(len(h) + off)
            f.flush()
            left = q.nbytes(t, dims)
            while left:
                n = os.sendfile(f.fileno(), src.fileno(), at, left)
                assert n > 0, name
                at, left = at + n, left - n
            f.seek(0, 2)
        f.truncate(len(h) + size)
    print("rest.gguf: %d tensors, %.2f GiB, %.0f s" % (len(rest), (len(h) + size) / 2**30, time.time() - t0), flush=True)
    for v in variants:
        mine = [(n, dims, RULES[v](n, t), t, at) for n, dims, t, at in plan if n in moved]
        h, offs, size = header([m[:3] for m in mine], meta + split(0))
        changed = 0
        with open(f"{out}/{v}-00001-of-00003.gguf", "wb") as f:
            f.write(h)
            for (name, dims, to, t, at), off in zip(mine, offs):
                src.seek(at)
                data = src.read(q.nbytes(t, dims))
                if to != t:
                    buf = ctypes.create_string_buffer(q.nbytes(to, dims))
                    rc = lib.convert_rows(t, to, data, buf, ctypes.c_int64(dims[0]), ctypes.c_int64(q.nbytes(t, dims) // q.row_bytes(t, dims[0])),
                                          ctypes.c_int64(q.row_bytes(t, dims[0])), ctypes.c_int64(q.row_bytes(to, dims[0])))
                    assert rc == 0, (name, rc)
                    data, changed = buf.raw, changed + 1
                f.seek(len(h) + off)
                f.write(data)
            f.truncate(len(h) + size)
        for no, target in ((2, os.path.realpath(s2)), (3, os.path.realpath(f"{out}/rest.gguf"))):
            link = f"{out}/{v}-0000{no}-of-00003.gguf"
            if os.path.lexists(link):
                os.unlink(link)
            os.symlink(target, link)
        print("%s: %d matrices of its own, %d converted, %.2f GiB" % (v, len(mine), changed, (len(h) + size) / 2**30), flush=True)


if __name__ == "__main__":
    main()
