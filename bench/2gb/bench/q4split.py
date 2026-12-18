"""q4split.py - Unsloth's Qwen4-35B-A3B (two shards, merged tensors) as one GGUF in the layout llama.cpp 3cf0325
loads: the 40-layer trunk, the merged tensors split by rows (attn_qkv_gate -> attn_qkv + attn_gate, ssm_beta_alpha ->
ssm_beta + ssm_alpha, hc_*_down_inject -> hc_*_down + hc_*_inject: the order of tools/qwen4_split_gguf.py), the
MTP block blk.40 left out (nextn_predict_layers dropped, the per-layer arrays cut to 40), and the n-gram table
(per_layer_token_embd, shard 2) in the same file.  No numpy: the metadata is copied as raw bytes, the tensors with
copy_file_range.  A quantized row is self-contained, so the parts are byte-exact slices.

    python3 q4split.py SHARD1 SHARD2 OUT
"""
import os
import struct
import sys

ALIGN = 32
# ggml type -> (elements a block, bytes a block)
TYPES = {0: (1, 4), 1: (1, 2), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
         14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98), 20: (32, 18), 21: (256, 110), 22: (256, 82),
         23: (256, 136), 30: (1, 2)}
VSIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.path = path

    def take(self, n):
        b = self.f.read(n)
        assert len(b) == n, self.path
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def s(self):
        return self.take(self.u64()).decode()


def skip_value(r, t):
    """the raw bytes of a value of type t (after its type)"""
    if t == 8:
        n = r.u64()
        return struct.pack("<Q", n) + r.take(n)
    if t == 9:
        et = r.u32()
        n = r.u64()
        out = [struct.pack("<IQ", et, n)]
        for _ in range(n):
            out.append(skip_value(r, et))
        return b"".join(out)
    return r.take(VSIZE[t])


def parse(path):
    r = Reader(path)
    assert r.take(4) == b"GGUF"
    ver = r.u32()
    assert ver == 3
    n_t, n_kv = r.u64(), r.u64()
    kv = []   # (key, type, raw value bytes)
    for _ in range(n_kv):
        k = r.s()
        t = r.u32()
        kv.append((k, t, skip_value(r, t)))
    tensors = []   # (name, dims, type, offset)
    for _ in range(n_t):
        name = r.s()
        nd = r.u32()
        dims = list(struct.unpack("<%dQ" % nd, r.take(8 * nd)))
        t = r.u32()
        off = r.u64()
        tensors.append((name, dims, t, off))
    pos = r.f.tell()
    data = (pos + ALIGN - 1) // ALIGN * ALIGN
    r.f.close()
    return kv, tensors, data


def value_of(kv, key):
    for k, t, raw in kv:
        if k == key:
            return t, raw
    raise KeyError(key)


def u32_of(kv, key):
    t, raw = value_of(kv, key)
    return struct.unpack("<I" if t == 4 else "<Q", raw)[0] if t in (4, 10) else struct.unpack("<i", raw)[0]


def cut_array(raw, n):
    et, cnt = struct.unpack("<IQ", raw[:12])
    size = VSIZE[et]
    assert cnt >= n
    return struct.pack("<IQ", et, n) + raw[12:12 + n * size]


def row_bytes(t, ne0):
    blk, size = TYPES[t]
    assert ne0 % blk == 0
    return ne0 // blk * size


def nbytes(t, dims):
    n = row_bytes(t, dims[0])
    for d in dims[1:]:
        n *= d
    return n


def main():
    s1, s2, out = sys.argv[1:4]
    kv1, t1, d1 = parse(s1)
    kv2, t2, d2 = parse(s2)
    P = "qwen4exp."
    blocks = u32_of(kv1, P + "block_count")
    nextn = u32_of(kv1, P + "nextn_predict_layers")
    trunk = blocks - nextn
    state = u32_of(kv1, P + "ssm.state_size")
    group = u32_of(kv1, P + "ssm.group_count")
    inner = u32_of(kv1, P + "ssm.inner_size")
    hc = u32_of(kv1, P + "hyper_connection.count")
    lr = u32_of(kv1, P + "hyper_connection.low_rank")
    qkv_w = 2 * state * group + inner
    beta_w = inner // state
    splits = {}
    for l in range(trunk):
        b = "blk.%d." % l
        splits[b + "attn_qkv_gate.weight"] = [(b + "attn_qkv.weight", 0, qkv_w), (b + "attn_gate.weight", qkv_w, qkv_w + inner)]
        splits[b + "ssm_beta_alpha.weight"] = [(b + "ssm_beta.weight", 0, beta_w), (b + "ssm_alpha.weight", beta_w, 2 * beta_w)]
        for m in ("attn", "ffn"):
            splits[b + "hc_%s_down_inject.weight" % m] = [(b + "hc_%s_down.weight" % m, 0, lr),
                                                          (b + "hc_%s_inject.weight" % m, lr, lr + hc)]
    # metadata: shard 1's, without split.* and nextn, block_count = trunk, the per-layer arrays cut to the trunk
    meta = []
    for k, t, raw in kv1:
        if k.startswith("split.") or k == P + "nextn_predict_layers":
            continue
        if k == P + "block_count":
            raw = struct.pack("<I" if t == 4 else "<Q", trunk)
        elif k in (P + "attention.compress_ratios", P + "attention.recurrent_layers") and t == 9:
            raw = cut_array(raw, trunk)
        meta.append((k, t, raw))
    # tensors: (name, dims, type, source file, source offset, bytes)
    plan = []
    used = set()
    for name, dims, t, off in t1:
        if name.startswith("blk.%d." % trunk):
            continue
        src = d1 + off
        if name in splits:
            assert len(dims) == 2, name
            rb = row_bytes(t, dims[0])
            for part, a, z in splits[name]:
                plan.append((part, [dims[0], z - a], t, s1, src + a * rb, (z - a) * rb))
            assert splits[name][-1][2] == dims[1], (name, dims)
            used.add(name)
        else:
            plan.append((name, dims, t, s1, src, nbytes(t, dims)))
    # every layer has its two hyper-connection modules; the GDN ones (not every 4th) also their qkv|gate and beta|alpha
    hc = sum(1 for u in used if "_down_inject" in u)
    assert hc == 2 * trunk, "hc down_inject tensors: %d of %d" % (hc, 2 * trunk)
    n_gdn = sum(1 for u in used if "attn_qkv_gate" in u)
    assert n_gdn == sum(1 for u in used if "ssm_beta_alpha" in u) and n_gdn > 0, "GDN merged tensors"
    for name, dims, t, off in t2:
        plan.append((name, dims, t, s2, d2 + off, nbytes(t, dims)))
    # header
    hdr = [b"GGUF", struct.pack("<IQQ", 3, len(plan), len(meta))]
    for k, t, raw in meta:
        kb = k.encode()
        hdr += [struct.pack("<Q", len(kb)), kb, struct.pack("<I", t), raw]
    off = 0
    offs = []
    for name, dims, t, _, _, n in plan:
        nb = name.encode()
        hdr += [struct.pack("<Q", len(nb)), nb, struct.pack("<I", len(dims)), struct.pack("<%dQ" % len(dims), *dims),
                struct.pack("<IQ", t, off)]
        offs.append(off)
        off = (off + n + ALIGN - 1) // ALIGN * ALIGN
    head = b"".join(hdr)
    head += b"\0" * ((-len(head)) % ALIGN)
    tmp = out + ".part"
    with open(tmp, "wb") as fo:
        fo.write(head)
        base = len(head)
        files = {s1: open(s1, "rb"), s2: open(s2, "rb")}
        fo.flush()
        for (name, dims, t, sf, so, n), o in zip(plan, offs):
            dst = base + o
            done = 0
            while done < n:
                c = os.copy_file_range(files[sf].fileno(), fo.fileno(), n - done, so + done, dst + done)
                assert c > 0, name
                done += c
        fo.truncate(base + off)   # the last tensor's padding, as zeros
    os.rename(tmp, out)
    print("%s: %d tensors (%d merged split), %d metadata keys, %.2f GiB" %
          (out, len(plan), len(used), len(meta), (len(head) + off) / 2**30))


if __name__ == "__main__":
    main()
