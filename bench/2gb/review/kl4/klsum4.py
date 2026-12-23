"""klsum4.py DIR [ENGINE-REF] - kl4.sh's tables: for each span, how far apart each pair of runs is (KL in nats, the same
likeliest token, perplexity), and how much further than llama.cpp is from itself with the same weights (its micro-batches
of 512 against 64), with a 95% interval from a paired bootstrap over blocks of 32 positions."""
import math
import pathlib
import random
import statistics as st
import sys

BLOCK, DRAWS = 32, 4000
root = pathlib.Path(sys.argv[1])


def read(span, pair):
    f = root / span / f"{pair}.tsv"
    return [line.split("\t") for line in f.read_text().splitlines()] if f.exists() else None


for span in ("dense", "past"):
    pairs = sorted(p.stem for p in (root / span).glob("*--*.tsv"))
    variants = sorted({p.split("--")[0].rsplit("-", 1)[0] for p in pairs if p.endswith("-64") and "engine" not in p})
    print(f"\n{span}: pair | rows | KL mean / median / p90 / largest | over 1 nat | same likeliest token | perplexity | mean less llama.cpp's own (95%)")
    for pair in sorted(pairs, key=lambda p: ("engine" in p, p)):
        a, b = pair.split("--")
        rows = read(span, pair)
        kl = [float(r[2]) for r in rows]
        order = sorted(kl)
        ppl = [math.exp(-st.mean(float(r[c]) for r in rows[:-1])) for c in (7, 8)]
        own = next((v for v in variants if a.startswith(v + "-")), None)
        yard = read(span, f"{own}-512--{own}-64") if own else None
        text = ""
        if yard and f"{own}-512--{own}-64" != pair:
            d = [x - float(r[2]) for x, r in zip(kl, yard)]
            blocks = [range(s, min(s + BLOCK, len(d))) for s in range(0, len(d), BLOCK)]
            random.seed(1)
            draws = sorted(st.mean(d[i] for _ in blocks for i in random.choice(blocks)) for _ in range(DRAWS))
            text = f"{st.mean(d):+.4f} ({draws[DRAWS // 40]:+.4f} to {draws[-DRAWS // 40]:+.4f})"
        print(f"{a} vs {b} | {len(rows)} | {st.mean(kl):.4f} / {st.median(kl):.5f} / {order[int(.9 * len(kl))]:.4f} / {order[-1]:.2f} | "
              f"{sum(k > 1 for k in kl)} | {100 * st.mean(r[3] == r[5] for r in rows):.1f}% | {ppl[0]:.3f} -> {ppl[1]:.3f} | {text}")
