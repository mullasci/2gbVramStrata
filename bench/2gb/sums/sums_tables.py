#!/usr/bin/env python3
"""sums_tables.py - Appendix AE's tables from sums.sh's files (~/2gbvram/sums) and ll.sh's (~/2gbvram/ll/out): the reading in batches with the
old block sums and the new against the exact one, each part's error, and the reading speed (bench.db, suite sums-read)."""
import array, json, math, os, random, sqlite3
W = os.path.expanduser(os.environ.get("W", "~/2gbvram")) + "/"; N = 15360; OLD, NEW = W + "ll/out/", W + "sums/ll/"
def col(p, c): return [float(l.split("\t")[c]) for l in open(p)][:N]
pct = lambda v: 100 * (math.exp(v) - 1); rng = random.Random(1)
def boot(d):   # the mean and its 95% interval over blocks of 256 positions
    B = [sum(d[i:i + 256]) for i in range(0, N, 256)]; m = sorted(sum(rng.choice(B) for _ in B) / N for _ in range(4000)); return sum(d) / N, m[100], m[3899]
over = lambda a, b: "%+.1f%% (%+.1f to %+.1f)" % tuple(map(pct, boot([u - v for u, v in zip(a, b)])))
x = col(OLD + "q36--x.tsv", 8); Y, K = {}, {}
print("| Every token in batches | Perplexity | Over the exact one's (95%) | KL from the exact one: mean / median / 90% / 99% | Same likeliest token |\n|---|---:|---|---|---:|")
for name, d in (("sums before the rounding (old)", OLD), ("sums as rounded (new)", NEW)):
    y = Y[d] = col(d + "q36--bx.tsv", 8); K[d] = col(d + "x--bx.tsv", 2); k = sorted(K[d]); top = [l.split("\t") for l in open(d + "x--bx.tsv")][:N]
    print("| %s | %.3f | %s | %.4f / %.5f / %.4f / %.2f | %.1f%% |" % (name, math.exp(-sum(y) / N), over(x, y), sum(k) / N, k[N // 2], k[N * 9 // 10], k[N * 99 // 100], 100 * sum(r[3] == r[5] for r in top) / N))
d = [u - v for u, v in zip(K[OLD], K[NEW])]
print("\nnew over old: perplexity %s; KL lower by %.4f (%.4f to %.4f), at %s positions lower, at %s higher\n" % (over(Y[OLD], Y[NEW]), *boot(d), f"{sum(v > 0 for v in d):,}", f"{sum(v < 0 for v in d):,}"))
def errors(p):
    a = array.array("f"); a.frombytes(open(p, "rb").read()); assert len(a) == 2 * 40 * 16384 * 3
    def rel(q, s, t, j): b = (q[0] * 40 + q[1]) * 16384 * 3; return 100 * math.sqrt(sum(a[b + 3 * s + j:b + 3 * t:3]) / sum(a[b + 3 * s:b + 3 * t:3]))
    return rel
kind = lambda q: 2 if q[0] else int(q[1] % 4 == 3); P = [(p, il) for p in (0, 1) for il in range(40)]; R, RO, RN = errors(OLD + "stats.f32"), errors(OLD + "statsb.f32"), errors(NEW + "statsb.f32")
T = [{q: r(q, s, t, j) for q in P} for r, s, t, j in ((RO, 0, 16384, 1), (RN, 0, 16384, 1), (R, 1023, 16384, 1), (R, 0, 16384, 2))]
print("| Part (the mean of its layers' errors) | Batches, old sums | Batches, new sums | Token by token | llama.cpp |\n|---|---:|---:|---:|---:|")
for k, name in enumerate(("GDN", "attention", "experts")): L = [q for q in P if kind(q) == k]; print("| %s, %d layers | %s |" % (name, len(L), " | ".join("%.2f%%" % (sum(t[q] for q in L) / len(L)) for t in T)))
f = sorted(T[1][q] / T[0][q] for q in P); print("\nnew over old, part by part: %.2f to %.2f; lower in %d of %d\n" % (f[0], f[-1], sum(v < 1 for v in f), len(f)))
print("| Model | Prompt, tokens | Old sums: tok/s, each run (mean) | New sums | Difference | Peak VRAM, MiB: old / new |\n|---|---:|---|---|---:|---|"); S = {}
for test, extra, n, peak in sqlite3.connect("file:%sresults/bench.db?mode=ro" % W, uri=True).execute("SELECT test, extra, n_prompt, peak_mib FROM runs WHERE suite='sums-read' AND exit=0 ORDER BY id"):
    m, t, s = test.split("/"); S.setdefault((m, n), {}).setdefault(s, []).append((json.loads(extra)["prompt_tps"], peak))
for (m, n), v in S.items():
    a, b = ([r[0] for r in v[s]] for s in ("float", "new")); mean = lambda l: sum(l) / len(l); show = lambda l: " / ".join("%.1f" % r for r in l) + " (**%.1f**)" % mean(l)
    print("| %s | %s | %s | %s | %+.1f%% | %d / %d |" % (m, f"{n:,}", show(a), show(b), 100 * (mean(b) / mean(a) - 1), *(max(r[1] for r in v[s]) for s in ("float", "new"))))
