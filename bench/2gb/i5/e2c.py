"""e2c.py DIR - Qwen3.6 on E2's text in every reading there is (e2.sh's and e2c.sh's TSVs, klstream.cpp's rows, all against llama.cpp with the
file as it is): each reading's perplexity, how much higher it is than llama.cpp's with the engine's weights, at all positions and away
from the places where a reading "lets go" of the text (repeats.py: Qwen4 gives the next token over 50% in both files and programs,
Qwen3.6 under 0.1%), and how far the readings are from one another.  95% intervals: a paired bootstrap over blocks of 256 positions."""
import itertools, math, pathlib, random, statistics as st, sys
D = pathlib.Path(sys.argv[1]); YARD = "q36q5k-512"; BLOCK, DRAWS = 256, 4000
NAMES = {YARD: "llama.cpp, the engine's weights (Q5_K)", "q36-engine": "the engine: caches in 8 bits, prompt in batches of 384",
         "q36-engine-batch256": "the engine: 8 bits, batches of 256", "q36-engine-fp16": "the engine: 16 bits, batches of 256"}
rows = lambda name: [l.split("\t") for l in (D / f"{name}.tsv").read_text().splitlines()][:-1]   # the last row has no next token
T = {n: rows(f"q36--{n}") for n in NAMES if (D / f"q36--{n}.tsv").exists() and (D / f"q36--{n}.tsv").stat().st_size}
P = {n: [float(r[8]) for r in t] for n, t in T.items()}; ASIS = [float(r[7]) for r in T[YARD]]; n = len(ASIS)
Q4 = [[float(r[c]) for r in rows(pair)] for pair in ("q5k--q4km-engine", "iq2--iq2-engine") for c in (7, 8)]
sure = [i for i in range(n) if min(q[i] for q in Q4) > math.log(.5)]
gone = {k: {i for i in sure if p[i] < math.log(.001)} for k, p in P.items()}
near = lambda places: {j for i in places for j in range(i - 8, i + 9)}


def over(a, b, at):   # how much higher a's perplexity is than b's at these positions, in %, with its interval
    s = {}
    for i in at: x = s.setdefault(i // BLOCK, [0.0, 0]); x[0] += b[i] - a[i]; x[1] += 1
    s = list(s.values()); random.seed(1); w = sorted(sum(x for x, _ in c) / sum(k for _, k in c) for c in (random.choices(s, k=len(s)) for _ in range(DRAWS)))
    return "{:+.2f}% ({:+.2f} to {:+.2f})".format(*(100 * (math.exp(x) - 1) for x in (sum(x for x, _ in s) / sum(k for _, k in s), w[DRAWS // 40], w[-DRAWS // 40])))


ppl = lambda p, at: math.exp(-st.mean(p[i] for i in at)); every = range(n); union = near(set().union(*gone.values())); away = [i for i in every if i not in union]
print(f"{n:,} positions; {len(away):,} of them more than 8 tokens from every place where any of the {len(P)} readings lets go\n")
print("| Reading | Lets go at | Perplexity | Over llama.cpp's with the same weights | Away from its and llama.cpp's such places | Away from any reading's |\n|---|---:|---:|---|---|---|")
for k, p in P.items():
    own = [i for i in every if i not in near(gone[k] | gone[YARD])]
    print(f"| {NAMES[k]} | {len(gone[k])} | {ppl(p, every):.3f} | " + ("– | – | – |" if k == YARD else f"{over(p, P[YARD], every)} | {over(p, P[YARD], own)}, {len(own):,} positions | {over(p, P[YARD], away)} |"))
print(f"| llama.cpp, the file as it is | {sum(ASIS[i] < math.log(.001) for i in sure)} | {ppl(ASIS, every):.3f} | {over(ASIS, P[YARD], every)} | | {over(ASIS, P[YARD], away)} |")
print("\n| One reading, another | The second's perplexity over the first's | Away from any reading's such places | Lets go at one alone | Mean difference of the next token's log-probability, all / away |\n|---|---|---|---:|---:|")
for a, b in itertools.combinations(P, 2):
    d = [abs(x - y) for x, y in zip(P[a], P[b])]
    print(f"| {NAMES[a]}; {NAMES[b]} | {over(P[b], P[a], every)} | {over(P[b], P[a], away)} | {len(gone[a] - gone[b])} / {len(gone[b] - gone[a])} | {st.mean(d):.4f} / {st.mean(d[i] for i in away):.4f} |")
E = [k for k in P if k != YARD]; mean = [st.mean(P[k][i] for k in E) for i in every]   # a position's mean over the engine's readings, against llama.cpp's one
print(f"\nthe mean of the engine's {len(E)} readings: {over(mean, P[YARD], every)} over llama.cpp's, {over(mean, P[YARD], away)} away from any reading's such places")

# is llama.cpp's reading one more draw like the engine's?  Then each of them would be the best over a stretch of text as often
print(f"\n| Stretches of | Places | Stretches | llama.cpp is the best of the {len(P)} in | Chance of so many |\n|---:|---|---:|---:|---:|")
for size in (128, 256, 512):
    for what, at in (("all", every), ("away from any reading's such places", away)):
        s = {}
        for i in at: s.setdefault(i // size, []).append(i)
        s = [v for v in s.values() if len(v) >= size // 4]; N = len(s); k = sum(max(P, key=lambda m: sum(P[m][i] for i in v)) == YARD for v in s); q = 1 / len(P)
        print(f"| {size} tokens | {what} | {N} | {k} ({100 * k / N:.0f}%) | {sum(math.comb(N, j) * q ** j * (1 - q) ** (N - j) for j in range(k, N + 1)):.0e} |")

# by source file (e2text.py: 2,048 tokens each), and by depth
FROM = 1023; FILES = ("sampling.cpp", "vocab.py", "ggml-alloc.c", "run.sh", "chat.service.ts", "pascal_mmvq.cuh", "GgufMetadataReaderImpl.kt", "server.py"); OWN = (5, 7)
part = lambda i: (i + FROM) // 2048
print("\n| Text | Positions | The engine's readings over llama.cpp's | Their mean | Qwen4 UD-Q4_K_M, UD-IQ2_XS |\n|---|---:|---|---|---|")
for name, at in [("llama.cpp's six files", [i for i in away if part(i) not in OWN]), ("this repository's two", [i for i in away if part(i) in OWN])] + [(f"`{f}`", [i for i in away if part(i) == k]) for k, f in enumerate(FILES)]:
    each = " / ".join(f"{100 * (math.exp(st.mean(P[YARD][i] - P[k][i] for i in at)) - 1):+.2f}%" for k in E)
    print(f"| {name} | {len(at):,} | {each} | {over(mean, P[YARD], at)} | " + ", ".join(f"{100 * (math.exp(st.mean(Q4[a][i] - Q4[a + 1][i] for i in at)) - 1):+.2f}%" for a in (0, 2)) + " |")
