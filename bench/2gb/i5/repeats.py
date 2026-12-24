"""repeats.py DIR - E2 by how often a passage was in the text before: the positions sorted by how often their last four tokens had come
already, whatever followed; each side's perplexity there, and the engine's KL from llama.cpp.  DIR holds e2.sh's TSVs, and its parent
e2.ids.  Qwen3.6 avoids going on with what it has read several times, in llama.cpp as in the engine; Qwen4 does not: the column
"lets go" is the share of the next tokens that Qwen4 gives over 50% (both files, both programs) and Qwen3.6 under 0.1%.  Below the
table: where the two programs part, how much more the text costs the engine, and what is left of that away from those places."""
import collections, math, pathlib, random, statistics as st, sys
root = pathlib.Path(sys.argv[1]); ids = [int(x) for x in (root.parent / "e2.ids").read_text().split(",")]; FROM, K = 1023, 4
rows = lambda pair: [l.split("\t") for l in (root / f"{pair}.tsv").read_text().splitlines()]
SIDES = [("Qwen3.6 UD-Q4_K_M", "q36q5k--q36-engine"),   # both sides with the dense weights in Q5_K, as Qwen4's UD-Q4_K_M
         ("Qwen4 UD-Q4_K_M", "q5k--q4km-engine"), ("Qwen4 UD-IQ2_XS", "iq2--iq2-engine")]
T = {name: rows(pair) for name, pair in SIDES}
assert all([int(r[1]) for r in t] == ids[FROM:] for t in T.values())
came, before = collections.Counter(), []
for p in range(len(ids)):
    key = tuple(ids[max(p + 1 - K, 0):p + 1])
    if p >= FROM: before.append(came[key])
    came[key] += 1
n = len(ids) - FROM - 1   # the last position has no next token
ppl = lambda t, c, at: math.exp(-st.mean(float(t[i][c]) for i in at))
sure = {i for i in range(n) if min(float(T[m][i][c]) for m in ("Qwen4 UD-Q4_K_M", "Qwen4 UD-IQ2_XS") for c in (7, 8)) > math.log(.5)}
lost = [{i for i in sure if float(T["Qwen3.6 UD-Q4_K_M"][i][c]) < math.log(.001)} for c in (7, 8)]
print("| The last 4 tokens were in the text before | Positions | Qwen3.6 lets go, llama.cpp / the engine | " + " | ".join(f"{m}: perplexity, llama.cpp / the engine | KL" for m, _ in SIDES) + " |\n|---|---:|---:|" + "---:|---:|" * len(SIDES))
for name, lo, hi in (("never", 0, 1), ("once or twice", 1, 3), ("3 to 8 times", 3, 9), ("9 times and more", 9, 10 ** 9)):
    at = [i for i in range(n) if lo <= before[i] < hi]
    easy = len(sure & set(at)) or 1
    if at: print(f"| {name} | {len(at):,} | {100 * len(lost[0] & set(at)) / easy:.1f}% / {100 * len(lost[1] & set(at)) / easy:.1f}% | " + " | ".join(f"{ppl(t, 7, at):.2f} / {ppl(t, 8, at):.2f} | {st.mean(float(t[i][2]) for i in at):.4f}" for t in T.values()) + " |")
GROUPS = ((0, 1), (1, 3), (3, 9), (9, 10 ** 9))
four = lambda t, c: " / ".join(f"{ppl(t, c, [i for i in range(n) if lo <= before[i] < hi]):.2f}" for lo, hi in GROUPS)
asis, xl = rows("q36--q36q5k-512"), rows("q36--q36xl-engine")
print("in the same four groups: Qwen3.6 UD-Q4_K_M as the file has it, llama.cpp: perplexity", four(asis, 7))
print("Qwen3.6 UD-Q2_K_XL, the engine: perplexity", four(xl, 8))
t = T["Qwen3.6 UD-Q4_K_M"]; big = [r for r in t if float(r[2]) > 1]; s = sum(float(r[2]) for r in t)
print(f"\nQwen3.6, the engine against llama.cpp with the same weights: {len(big)} positions over 1 nat hold {100 * sum(float(r[2]) for r in big) / s:.0f}% of the KL's sum")
file = {i for i in sure if float(asis[i][7]) < math.log(.001)}
print(f"of the {len(sure):,} next tokens that Qwen4 gives over 50% (both files, both programs), Qwen3.6 gives under 0.1%: llama.cpp with the file as it is {len(file)}, with Q5_K {len(lost[0])}, the engine {len(lost[1])}")
a, b = len(lost[0] - lost[1]), len(lost[1] - lost[0])
print(f"with the same weights: only llama.cpp {a}, only the engine {b}, both {len(lost[0] & lost[1])}; so uneven by chance: {min(1, 2 * sum(math.comb(a + b, j) for j in range(min(a, b) + 1)) / 2 ** (a + b)):.2f}")
other = [i for i in range(n) if min(float(t[i][c]) for c in (7, 8)) > math.log(.5)]
print(f"of the {len(other):,} that Qwen3.6 gives over 50% (both programs), Qwen4 UD-Q4_K_M gives under 0.1%: llama.cpp {sum(float(T['Qwen4 UD-Q4_K_M'][i][7]) < math.log(.001) for i in other)}, the engine {sum(float(T['Qwen4 UD-Q4_K_M'][i][8]) < math.log(.001) for i in other)}")
cost = [float(r[7]) - float(r[8]) for r in t[:n]]; part = sorted((sum(cost[i:i + 256]) for i in range(0, n, 256)), reverse=True)
print(f"the text costs the engine {sum(cost):.0f} nats more than llama.cpp, {part[0] + part[1]:.0f} of them in two of the {len(part)} stretches of 256 tokens")


def more(at):   # the engine's perplexity over llama.cpp's at these positions, in %, with a 95% interval: 4,000 draws of blocks of 256
    b = collections.defaultdict(list); random.seed(1); w = []
    for i in at: b[i // 256].append(cost[i])
    s = [(sum(v), len(v)) for v in b.values()]
    for _ in range(4000):
        c = random.choices(s, k=len(s)); w.append(sum(x for x, _ in c) / sum(k for _, k in c))
    w.sort(); return " ".join(f"{100 * (math.exp(x) - 1):+.1f}" for x in (st.mean(cost[i] for i in at), w[100], w[-100]))


gone = lost[0] | lost[1]; near = {j for i in gone for j in range(i - 8, i + 9)}; away = [i for i in range(n) if i not in near]
print(f"places where either lets go: {len(gone)}, {sum(before[i] > 0 for i in gone)} of them after four tokens that had come before; within 8 tokens of one: {sum(int(r[0]) in near for r in big)} of the {len(big)} positions, and {100 * sum(float(r[2]) for r in t if int(r[0]) in near) / s:.0f}% of the KL's sum")
print(f"the engine's perplexity over llama.cpp's: {more(range(n))} % at all, {more(away)} % at the {len(away):,} more than 8 tokens from such a place")
for name, r_ in (("Qwen3.6 UD-Q4_K_M, the engine", t), ("Qwen3.6, the file as it is and with Q5_K, both in llama.cpp", asis), ("Qwen4 UD-Q4_K_M, the engine", T["Qwen4 UD-Q4_K_M"]), ("Qwen4 UD-IQ2_XS, the engine", T["Qwen4 UD-IQ2_XS"])):
    print(f"the KL's median at positions 1,023-2,050, -4,095, -8,191 and -16,383, {name}:", " / ".join(f"{st.median(float(r[2]) for r in r_[a - FROM:b - FROM]):.4f}" for a, b in ((1023, 2051), (2051, 4096), (4096, 8192), (8192, 16384))))
