"""plainsum.py DIR... - plain.sh's tables: the two spans (dense: rows 0-1,026, positions 1,023-2,050; with the indexer: the
rest) and both, each pair's KL, likeliest tokens and perplexity, and how much more than llama.cpp's own (a paired
bootstrap over blocks of 32 positions)"""
import math, pathlib, random, statistics as st, sys
for d in sys.argv[1:]:
    T = {p.stem: [l.split("\t") for l in p.read_text().splitlines()] for p in pathlib.Path(d).glob("*--*.tsv")}
    n = len(T["ll512--ll64"])
    for name, a, b in (("dense", 0, 2051 - 1023), ("indexer", 2051 - 1023, n), ("all", 0, n)):
        yard = [float(r[2]) for r in T["ll512--ll64"][a:b]]
        for pair in ("ll512--ll64", "ll512--engine", "ll64--engine"):
            R = T[pair][a:b]; kl = [float(r[2]) for r in R]; s = sorted(kl)
            ppl = [math.exp(-st.mean(float(r[c]) for r in (R[:-1] if b == n else R))) for c in (7, 8)]
            t = ""
            if pair != "ll512--ll64":
                diff = [x - y for x, y in zip(kl, yard)]; B = [range(i, min(i + 32, len(diff))) for i in range(0, len(diff), 32)]; random.seed(1)
                w = sorted(st.mean(diff[i] for _ in B for i in random.choice(B)) for _ in range(4000)); t = f"{st.mean(diff):+.4f} ({w[100]:+.4f} to {w[-100]:+.4f})"
            print(f"{pathlib.Path(d).name} {name:8s} {pair:14s} | {len(R)} | KL {st.mean(kl):.4f} / {st.median(kl):.5f} / p90 {s[int(.9 * len(s))]:.4f} / max {s[-1]:.2f} | >1 nat {sum(k > 1 for k in kl)} | same {100 * st.mean(r[3] == r[5] for r in R):.1f}% | PPL {ppl[0]:.4f} -> {ppl[1]:.4f} | {t}")
