"""klsum.py DIR - kl.sh's table from its TSV files: each pair's KL, how often both have the same likeliest token, their
perplexities, and how much further apart the pair is than llama.cpp is from itself (ref512-ref64), with a 95% interval
from a bootstrap over blocks of 32 positions."""
import math
import pathlib
import random
import statistics as st
import sys

BLOCK, DRAWS = 32, 4000
folder = pathlib.Path(sys.argv[1])
read = lambda name: [line.split("\t") for line in (folder / f"{name}.tsv").read_text().splitlines()]
kls = lambda rows: [float(r[2]) for r in rows]
yard = kls(read("ref512-ref64"))
blocks = [range(s, min(s + BLOCK, len(yard))) for s in range(0, len(yard), BLOCK)]
random.seed(1)
picks = [[i for _ in blocks for i in random.choice(blocks)] for _ in range(DRAWS)]
print("pair | rows | KL mean / median / p90 / max | over 1 nat | same likeliest token | perplexity | mean minus llama.cpp's own, 95%")
for name in ("ref512-ref64", "ref512-ag", "ref512-i3", "ref64-ag", "ref64-i3", "ag-i3"):
    rows = read(name)
    kl, order = kls(rows), sorted(kls(rows))
    ppl = [math.exp(-st.mean(float(r[c]) for r in rows[:-1])) for c in (7, 8)]   # the last row has no next token
    more = [a - b for a, b in zip(kl, yard)]
    draws = sorted(st.mean(more[i] for i in pick) for pick in picks)
    print(f"{name} | {len(rows)} | {st.mean(kl):.3f} / {st.median(kl):.4f} / {order[int(.9 * len(kl))]:.3f} / {order[-1]:.1f} | "
          f"{sum(k > 1 for k in kl)} | {100 * st.mean(r[3] == r[5] for r in rows):.1f}% | {ppl[0]:.2f} -> {ppl[1]:.2f} | "
          f"{st.mean(more):+.3f} ({draws[DRAWS // 40]:+.3f} to {draws[-DRAWS // 40]:+.3f})")
