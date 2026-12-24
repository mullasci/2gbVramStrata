"""sesscmp.py A.sess B.sess - do two saved sessions of one prompt hold the same attention rows?  For each attention layer that both
have: from which position on the rows differ, and how many of them do (Conversations::save()'s layout: keys' codes and scales,
then the values', a layer after the other, in pieces of rows)."""
import mmap, struct, sys
FILES = []
def parse(path):
    f = open(path, "rb"); FILES.append(f); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    for at in range(0, 4096, 4):
        row, state, n, prompt, marks, per = struct.unpack_from("<6Q", m, at)
        if 1000 < row < 100000 and 1000 < n < 200000 and marks < 8 and 0 < per <= 10 ** 6 and prompt <= n + 1 and 10 ** 6 < state < 10 ** 9: break
    else: sys.exit(f"{path}: no header")
    rows = at + 48 + 4 * n + marks * (8 + state)
    toks = m[at + 48:at + 48 + 4 * n]
    print(f"{path.rsplit('/', 1)[-1]}: {n} tokens, {row} bytes a row, {marks} states of {state} bytes, pieces of {per} rows, rows end {len(m) - rows - n * row} bytes before the file's end")
    return m, row, n, per, rows, toks
(a, ra, na, pa, oa, ta), (b, rb, nb, pb, ob, tb) = map(parse, sys.argv[1:3])
if ta[:4 * min(na, nb)] != tb[:4 * min(na, nb)]: sys.exit("other tokens")
IDX = 256 if ra % 1344 == 0 else 0   # Qwen4: 128 halves of indexer keys a layer, all layers' first
LAYER = 1088
la, lb = ra // (LAYER + IDX), rb // (LAYER + IDX); n = min(na, nb)
def run(m, off, per, total, layers, l, part, first, count):
    """bytes of `count` rows from `first` of one part of layer l, a piece at a time"""
    w, before = ((512, 0), (32, 512), (512, 544), (32, 1056))[part] if part < 4 else (IDX, 0)
    out = []
    while count:
        p = first // per; k = min(per, total - p * per); i = first - p * per; c = min(count, k - i)
        base = off + p * per * layers * (LAYER + IDX)
        base += l * k * IDX if part == 4 else layers * k * IDX + l * k * LAYER + k * before
        out.append(m[base + i * w:base + (i + c) * w]); first += c; count -= c
    return b"".join(out), w
for l in range(min(la, lb)):
    line = []
    for part, name in enumerate(("key codes", "key scales", "value codes", "value scales") + (("indexer keys",) if IDX else ())):
        first, bad = None, 0
        for f in range(0, n, 4096):
            c = min(4096, n - f)
            x, w = run(a, oa, pa, na, la, l, part, f, c); y, _ = run(b, ob, pb, nb, lb, l, part, f, c)
            if x != y:
                d = [i for i in range(c) if x[i * w:i * w + w] != y[i * w:i * w + w]]
                bad += len(d); first = f + d[0] if first is None else first
        line.append(f"{name}: " + ("the same" if first is None else f"{bad} rows differ, from {first} on"))
    print(f"  attention layer {l + 1}: " + ("every row the same" if all(x.endswith("the same") for x in line) else "; ".join(line)), flush=True)
