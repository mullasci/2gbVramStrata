#!/usr/bin/env python3
"""ll_tables.py - Appendix AD's tables from ll.sh's files (~/2gbvram/ll/out) and e2c.sh's (~/2gbvram/i5/e2): each reading of E2's text against
the exact one (its perplexity, with a 95% interval from a bootstrap over blocks of 256 positions), and each layer's own error."""
import array, math, os, random
W = os.path.expanduser("~/2gbvram/"); D, E2, N = W + "ll/out/", W + "i5/e2/", 15360
READ = [("llama.cpp, the file as it is", None, None), ("llama.cpp, the engine's weights", D + "q36--l.tsv", "l"),
        ("the engine: a prompt of 1,024 tokens, then token by token", D + "q36--e.tsv", "e"), ("the engine: every token by itself", D + "q36--d.tsv", "d"),
        ("the engine: every token in batches", D + "q36--bx.tsv", "bx"), ("exact, with the engine's values at the first 1,023 positions", D + "q36--p.tsv", "p"),
        ("the engine, prompt batches of 256", E2 + "q36--q36-engine-batch256.tsv", None), ("the engine, 16-bit caches, batches of 256", E2 + "q36--q36-engine-fp16.tsv", None),
        ("llama.cpp's output matrix on the engine's last layer", D + "q36--f.tsv", "f"), ("the exact output matrix on the engine's last layer", D + "q36--g.tsv", "g"),
        ("exact, with the engine's error in the GDN layers", D + "q36--ig.tsv", "ig"), ("exact, with the engine's error in the attention layers", D + "q36--ia.tsv", "ia"),
        ("exact, with the engine's error in the experts", D + "q36--ix.tsv", "ix")]
SEEDS = [s for s in range(1, 100) if os.path.exists(D + "q36--s%d.tsv" % s)]
READ += [("exact, with all the errors, signs of seed %d" % s, D + "q36--s%d.tsv" % s, "s%d" % s) for s in SEEDS]
def col(path, c, n=N): return [float(l.split("\t")[c]) for l in open(path)][:n]
rng = random.Random(1); pct = lambda v: 100 * (math.exp(v) - 1)
def over(a, b):
    d = [u - v for u, v in zip(a, b)]; B = [sum(d[i:i + 256]) for i in range(0, N, 256)]
    m = sorted(sum(rng.choice(B) for _ in B) / N for _ in range(4000))
    return "%+.1f%% (%+.1f to %+.1f)" % (pct(sum(d) / N), pct(m[100]), pct(m[3899])), sum(map(abs, d)) / N, sum(v > 0 for v in d), sum(v < 0 for v in d)
ids = [l.split("\t")[1] for l in open(D + "q36--x.tsv")][:N + 1]
x = col(D + "q36--x.tsv", 8); S = {}
print("exact: perplexity %.3f\n" % math.exp(-sum(x) / N))
print("| Reading | Perplexity | Over the exact one's (95%) | KL from the exact one, mean / median | Next token's log-probability: mean difference | Worse / better at |\n|---|---:|---|---:|---:|---:|")
for name, path, key in READ:
    if path and not os.path.exists(path): continue
    y = S[key or name] = col(path or D + "q36--x.tsv", 8 if path else 7); o, ab, w, b = over(x, y); kl = "–"
    assert not path or [l.split("\t")[1] for l in open(path)][:N + 1] == ids
    if key: v = sorted(col(D + "x--%s.tsv" % key, 2)); kl = "%.4f / %.5f" % (sum(v) / N, v[N // 2])
    print("| %s | %.3f | %s | %s | %.3f | %s / %s |" % (name, math.exp(-sum(y) / N), o, kl, ab, f"{w:,}", f"{b:,}"))
print("\n| One reading, another | The second's perplexity over the first's (95%) |\n|---|---|")
for a, b in (("l", "e"), ("d", "e"), ("l", "d"), ("e", "bx"), ("d", "bx"), ("p", "e"), ("e", "g"), ("ig", "g"), ("ia", "g"), ("ix", "g"), ("ig", "ix"), ("ia", "ix"), ("ia", "ig")):
    if a in S and b in S: print("| %s, %s | %s |" % (a, b, over(S[a], S[b])[0]))
if len(SEEDS) > 1:
    v = [sum(p - q for p, q in zip(x, S["s%d" % s])) / N for s in SEEDS]; m = sum(v) / len(v); sd = math.sqrt(sum((a - m) ** 2 for a in v) / (len(v) - 1))
    print("\nSigns drawn, %d passes: mean %+.2f%%, standard deviation %.2f%%, %+.1f%% to %+.1f%%; the errors as they are: %+.2f%%" % (len(v), pct(m), 100 * sd, pct(min(v)), pct(max(v)), pct(sum(p - q for p, q in zip(x, S["g"])) / N)))
KIND = ("GDN", "attention", "experts"); kind = lambda p, il: 2 if p else int(il % 4 == 3)
def errors(name):
    a = array.array("f"); a.frombytes(open(D + name + ".f32", "rb").read()); assert len(a) == 2 * 40 * 16384 * 3
    def rel(p, il, s, t, j): b = (p * 40 + il) * 16384 * 3; return 100 * math.sqrt(sum(a[b + 3 * s + j:b + 3 * t:3]) / sum(a[b + 3 * s:b + 3 * t:3]))
    return rel
R, RB = errors("stats"), errors("statsb")
print("\n| Part (the mean of its layers' errors) | The engine, prompt batches (0–1,022) | The engine, token by token (1,023–16,383) | The engine, all in batches | llama.cpp |\n|---|---:|---:|---:|---:|")
for k in range(3):
    L = [(p, il) for p in (0, 1) for il in range(40) if kind(p, il) == k]; m = lambda r, s, t, j: sum(r(p, il, s, t, j) for p, il in L) / len(L)
    print("| %s, %d layers | %.2f%% | %.2f%% | %.2f%% | %.2f%% |" % (KIND[k], len(L), m(R, 0, 1023, 1), m(R, 1023, 16384, 1), m(RB, 0, 16384, 1), m(R, 0, 16384, 2)))
print("\n| Layer | Kind | Before the experts: the engine / llama.cpp | The experts: the engine / llama.cpp |\n|---:|---|---:|---:|")
for il in range(40): print("| %d | %s | %.2f%% / %.2f%% | %.2f%% / %.2f%% |" % (il, KIND[kind(0, il)], *(R(p, il, 1023, 16384, j) for p in (0, 1) for j in (1, 2))))
