#!/usr/bin/env python3
"""dist_tables.py - how far the engine is from llama.cpp and from the exact reading, before (24, 27 and 28 December) and now: Appendix
AF's last tables, from dist.sh's files (~/2gbvram/up/dist), e2.sh's (i5/e2), ll.sh's (ll/out) and sums.sh's (sums/ll).  The intervals are
95%, from a bootstrap over blocks of 256 positions.  --db records one row a comparison now (suite up-dist)."""
import array, json, math, os, random, statistics as st, subprocess, sys, time
W = os.path.expanduser(os.environ.get("W", "~/2gbvram")) + "/"; N = 15360; E, O, S, D = W + "i5/e2/", W + "ll/out/", W + "sums/ll/", W + "up/dist/"
rng = random.Random(1)
def boot(d, B=256):
    b = [sum(d[i:i + B]) for i in range(0, len(d), B)]; m = sorted(sum(rng.choice(b) for _ in b) / len(d) for _ in range(4000)); return sum(d) / len(d), m[100], m[3899]
def load(p):
    r = [l.split("\t") for l in open(p)][:N]; assert len(r) == N, (p, len(r))
    k = [float(x[2]) for x in r]; a, b = ([float(x[c]) for x in r] for c in (7, 8))
    return {"kl": k, "ref": a, "run": b, "same": 100 * sum(x[3] == x[5] for x in r) / N, "over1": sum(v > 1 for v in k)}
pct = lambda v: 100 * (math.exp(v) - 1); ppl = lambda v: math.exp(-sum(v) / N); over = lambda a, b: "%+.1f%% (%+.1f to %+.1f)" % tuple(map(pct, boot([u - v for u, v in zip(a, b)])))
C = [("Qwen4 UD-IQ2_XS, 1,024 tokens in batches", "llama.cpp", [("24 December", E + "iq2--iq2-engine.tsv"), ("now", D + "iq2--now.tsv")]),
     ("Qwen3.6 UD-Q4_K_M, 1,024 tokens in batches", "llama.cpp, the same weights", [("24 December", E + "q36q5k--q36-engine.tsv"), ("now", D + "q36q5k--now.tsv")]),
     ("Qwen3.6 UD-Q4_K_M, 1,024 tokens in batches", "llama.cpp, the file as it is", [("24 December", E + "q36--q36-engine.tsv"), ("now", D + "q36--now.tsv")]),
     ("Qwen3.6 UD-Q4_K_M, 1,024 tokens in batches", "exact", [("24 December", O + "x--e.tsv"), ("now", D + "x--now.tsv")]),
     ("Qwen3.6 UD-Q4_K_M, all in batches", "llama.cpp, the file as it is", [("old sums", O + "q36--bx.tsv"), ("28 December, share 0.65", S + "q36--bx.tsv"), ("now, share 0.70", D + "q36--bx.tsv")]),
     ("Qwen3.6 UD-Q4_K_M, all in batches", "exact", [("old sums", O + "x--bx.tsv"), ("28 December, share 0.65", S + "x--bx.tsv"), ("now, share 0.70", D + "x--bx.tsv")])]
print("| Model and reading | Against | Engine of | KL, mean / median | Over 1 nat | Same likeliest token | Perplexity, reference → engine | Engine over reference |\n|---|---|---|---|---:|---:|---|---|")
for name, ref, rows in C:
    V = {}
    for when, p in rows:
        if not os.path.exists(p): print("missing", p); continue
        d = V[when] = load(p); print("| %s | %s | %s | %.4f / %.5f | %d | %.1f%% | %.3f → %.3f | %s |" % (name, ref, when, sum(d["kl"]) / N, st.median(d["kl"]), d["over1"], d["same"], ppl(d["ref"]), ppl(d["run"]), over(d["ref"], d["run"])))
        if when.startswith("now") and "--db" in sys.argv:
            subprocess.run([sys.executable, W + "bench/record.py"], check=True, text=True, input=json.dumps({"time": time.strftime("%F %T", time.localtime(os.stat(p).st_mtime)), "suite": "up-dist", "tool": "klstream",
                "test": os.path.basename(p)[:-4], "run": 1, "exit": 0, "model": name.split(",")[0], "n_prompt": 16384, "kl": round(sum(d["kl"]) / N, 6), "median": st.median(d["kl"]), "over_1": d["over1"], "same": round(d["same"], 3), "ppl_ref": round(ppl(d["ref"]), 4), "ppl": round(ppl(d["run"]), 4)}))
    w = list(V)
    if len(w) > 1:
        a, b = V[w[-2]], V[w[-1]]; print("   %s -> %s: KL %+.4f (%+.4f to %+.4f); perplexity %s; refs equal: %s" % (w[-2], w[-1], *boot([v - u for u, v in zip(a["kl"], b["kl"])]), over(a["run"], b["run"]), a["ref"] == b["ref"]))
def errors(p):
    a = array.array("f"); a.frombytes(open(p, "rb").read()); assert len(a) == 2 * 40 * 16384 * 3
    def rel(q): b = (q[0] * 40 + q[1]) * 16384 * 3; return 100 * math.sqrt(sum(a[b + 1:b + 3 * 16384:3]) / sum(a[b:b + 3 * 16384:3]))
    return {(p, il): rel((p, il)) for p in (0, 1) for il in range(40)}
T = [errors(S + "statsb.f32"), errors(D + "statsb.f32")]; kind = lambda q: 2 if q[0] else int(q[1] % 4 == 3)
print("\n| Part (the mean of its layers' errors) | Share 0.65 | Share 0.70 |\n|---|---:|---:|")
for k, n in enumerate(("GDN", "attention", "experts")): L = [q for q in T[0] if kind(q) == k]; print("| %s, %d layers | %s |" % (n, len(L), " | ".join("%.3f%%" % (sum(t[q] for q in L) / len(L)) for t in T)))
