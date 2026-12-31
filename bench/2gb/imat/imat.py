#!/usr/bin/env python3
"""imat.py FILE [OUT] - an importance matrix in GGUF (llama.cpp's llama-imatrix; Unsloth's imatrix_unsloth.gguf_file): for each matrix
how much each of its input columns was used on the calibration text (in_sum2: the sum of the squared inputs; counts).  Prints what it
covers; with OUT writes the matrices that --dense-type quantizes again, not the experts, as text: name, columns, count, then the means."""
import array, collections, re, struct, sys
KINDS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
DENSE = re.compile(r"blk\.\d+\.(attn_(qkv|gate|qkv_gate|q|k|v|output)|ssm_out|ffn_(gate|up|down)_shexp)\.weight$")


def read(path):
    f = open(path, "rb"); u = lambda k: struct.unpack("<" + k, f.read(struct.calcsize("<" + k)))[0]
    text = lambda: f.read(u("Q")).decode("utf-8", "replace")
    def value(t):
        if t == 8: return text()
        if t == 9: e, n = u("I"), u("Q"); return [value(e) for _ in range(n)]
        return u(KINDS[t])
    if f.read(4) != b"GGUF": sys.exit("not a GGUF file")
    version, n, k = u("I"), u("Q"), u("Q"); kv = {}
    for _ in range(k): name = text(); kv[name] = value(u("I"))
    tensors = {}
    for _ in range(n):
        name = text(); dims = [u("Q") for _ in range(u("I"))]; t, at = u("I"), u("Q"); tensors[name] = (dims, t, at)
    align = kv.get("general.alignment", 32); base = (f.tell() + align - 1) // align * align
    def floats(name):
        dims, t, at = tensors[name]; assert t == 0, (name, t); c = 1
        for d in dims: c *= d
        f.seek(base + at); a = array.array("f"); a.frombytes(f.read(4 * c)); return a
    return kv, tensors, floats


if __name__ == "__main__":
    kv, tensors, floats = read(sys.argv[1])
    for k, v in kv.items(): print("  ", k, "=", v if not isinstance(v, list) or len(v) < 6 else f"{len(v)} values")
    kinds = collections.defaultdict(list)
    for n, (dims, t, _) in tensors.items(): kinds[(re.sub(r"\d+", "N", n), tuple(dims), t)].append(n)
    for (n, dims, t), v in sorted(kinds.items()): print(f"  {len(v):4d}  {n}  {list(dims)}  type {t}")
    names = [n[:-len(".in_sum2")] for n in tensors if n.endswith(".in_sum2") and DENSE.match(n[:-len(".in_sum2")])]
    print(len(names), "dense matrices covered")
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as o:
            for n in names:
                s, c = floats(n + ".in_sum2"), floats(n + ".counts"); assert len(c) == 1, (n, len(c))
                o.write(f"{n} {len(s)} {c[0]:.0f} " + " ".join("%.9g" % (x / c[0] if c[0] else 1.0) for x in s) + "\n")
