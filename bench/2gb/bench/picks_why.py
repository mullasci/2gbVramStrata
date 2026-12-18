"""picks_why.py VL VE - where the engine's picks and llama.cpp's part: llama.cpp's block scores at the long prompt's last
token (indexer_score-<il>), the blocks only one of the two kept, and their scores against the cut."""
import array, glob, os, re, sys
VL, VE = sys.argv[1:]
def load(p, code):
    a = array.array(code)
    with open(p, "rb") as f:
        a.frombytes(f.read())
    return list(a)
for e in sorted(glob.glob(f"{VE}/pos2537-blk*-cells.i32"), key=lambda p: int(re.search(r"blk(\d+)", p).group(1))):
    il = int(re.search(r"blk(\d+)", e).group(1))
    sp, lp = f"{VL}/indexer_score-{il}.f32", f"{VL}/indexer_top_k-{il}.i32"
    if not (os.path.exists(sp) and os.path.exists(lp)):
        continue
    s = load(sp, "f")
    nbv = 2538 // 4
    s = s[:nbv]
    eb = {c // 4 for c in load(e, "i") if c < nbv * 4}
    lc = set(load(lp, "i"))
    lb = {b for b in {c // 4 for c in lc} if b < nbv and all(4 * b + j in lc for j in range(4))}
    cut = sorted(s, reverse=True)[511]
    zeros = sum(1 for v in s if v == 0.0)
    only_e = sorted(eb - lb); only_l = sorted(lb - eb)
    fe = [s[b] for b in only_e]; fl = [s[b] for b in only_l]
    print(f"layer {il:2d}: {nbv} blocks, {zeros} of them score 0, the 512th best {cut:.4g}; only the engine's: {len(only_e)} "
          f"(llama.cpp's scores of them: {min(fe) if fe else 0:.4g} to {max(fe) if fe else 0:.4g}); only llama.cpp's: {len(only_l)} "
          f"({min(fl) if fl else 0:.4g} to {max(fl) if fl else 0:.4g})")
