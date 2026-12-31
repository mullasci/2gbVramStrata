#!/usr/bin/env python3
"""q3_tables.py - Qwen4 UD-Q3_K_XL beside UD-IQ2_XS: the speeds (bench.db, suite q3-speed) and how far each is from UD-Q4_K_M in
llama.cpp (q3.sh's TSVs; the intervals are 95%, from a bootstrap over blocks of 256 positions).  --db records a row a comparison (q3-dist)."""
import glob, json, math, os, random, re, sqlite3, statistics as st, subprocess, sys, time
W = os.path.expanduser("~/2gbvram") + "/"; N = 15360; rng = random.Random(1); D = {}; bad = 0
NAMES = {"xl": "Qwen4 UD-Q3_K_XL, `--dense-type q5_k`", "iq2": "Qwen4 UD-IQ2_XS"}
def boot(d, B=256):
    b = [sum(d[i:i + B]) for i in range(0, len(d), B)]; m = sorted(sum(rng.choice(b) for _ in b) / len(d) for _ in range(4000)); return sum(d) / len(d), m[100], m[3899]
for t, r, x, tps, pk, n, e in sqlite3.connect(f"file:{W}results/bench.db?mode=ro", uri=True).execute("select test, run, exit, tps, peak_mib, n_prompt, extra from runs where suite = 'q3-speed' order by id"):
    e = json.loads(e); bad += x != 0; out = sorted(glob.glob(f"{W}results/raw/q3-speed-{t.replace('/', '_')}-r{r}-*.out")); D.setdefault(t, {})[r] = (tps, e.get("prompt_tps"), pk, n, e.get("disk_mib") or 0, e.get("others") or 0, open(out[-1]).read(), re.findall(r"(\d+) of (\d+) guessed", open(out[-1][:-3] + "err").read()))
print("runs that failed:", bad, " most read from the disk, MiB:", max(v[4] for d in D.values() for v in d.values()), " others' threads, most:", max(v[5] for d in D.values() for v in d.values()))
f = lambda v, k: " / ".join("%.1f" % x for x in v) + " | **%.1f**" % st.mean(v)
print("| Test | Prompt, tokens | Writing, tok/s, 3 runs | Mean | Reading, tok/s, 3 runs | Mean | Peak, MiB | Guesses right | Answers |\n|---|---:|---|---:|---|---:|---:|---:|---|")
for t, d in D.items():
    v = [d[r] for r in sorted(d)]; same = len({x[6] for x in v}) == 1; o = D.get(t.replace("/draft", "/plain")); g = " / ".join("%s of %s" % x[7][-1] for x in v if x[7] and x[7][-1][1] != "0") or "–"
    print(f"| {t} | {v[0][3]:,} | {f([x[0] for x in v], 0)} | {f([x[1] for x in v], 1)} | {max(x[2] for x in v)} | {g} | {'alike' if same else 'DIFFER'}{'' if o is None or o is d else ', as without the draft' if o[1][6] == v[0][6] else ', NOT as without the draft'} |")
def load(p):
    r = [l.split("\t") for l in open(p)][:N]; assert len(r) == N
    return {"kl": [float(x[2]) for x in r], "ref": [float(x[7]) for x in r], "run": [float(x[8]) for x in r], "hit": [100.0 * (x[3] == x[5]) for x in r]}
ppl = lambda v: math.exp(-sum(v) / N); pct = lambda a, b: "%+.1f%% (%+.1f to %+.1f)" % tuple(100 * (math.exp(x) - 1) for x in boot([u - v for u, v in zip(a, b)]))
print("\n| File | KL to UD-Q4_K_M, mean / median | Over 1 nat | Same likeliest token | Perplexity, UD-Q4_K_M → file | File over UD-Q4_K_M |\n|---|---|---:|---:|---|---|")
T = {"xl": load(W + "q3/q4km--xl.tsv"), "iq2": load(W + "q3/q4km--iq2.tsv"), "iq2, engine of 24 December": load(W + "i5/e2/q4km--iq2-engine.tsv"),
     "q4km, engine of 24 December": load(W + "i5/e2/q4km--q4km-engine.tsv"), "q4km in llama.cpp, dense weights in Q5_K": load(W + "i5/e2/q4km--q5k-512.tsv")}
for k, d in T.items():
    m, h = st.mean(d["kl"]), st.mean(d["hit"]); print(f"| {NAMES.get(k, k)} | {m:.4f} / {st.median(d['kl']):.5f} | {sum(x > 1 for x in d['kl'])} | {h:.1f}% | {ppl(d['ref']):.3f} → {ppl(d['run']):.3f} | {pct(d['ref'], d['run'])} |")
    if "--db" in sys.argv and k in NAMES:
        p = f"{W}q3/q4km--{k}.tsv"; subprocess.run([sys.executable, W + "bench/record.py"], check=True, text=True, input=json.dumps({"time": time.strftime("%F %T", time.localtime(os.stat(p).st_mtime)), "suite": "q3-dist", "tool": "klstream", "test": f"q4km--{k}", "run": 1, "exit": 0,
            "model": NAMES[k].split(",")[0], "n_prompt": 16384, "kl": round(m, 6), "median": st.median(d["kl"]), "over_1": sum(x > 1 for x in d["kl"]), "same": round(h, 3), "ppl_ref": round(ppl(d["ref"]), 4), "ppl": round(ppl(d["run"]), 4)}))
a, b = T["xl"], T["iq2"]
print("\nreference as on 24 December:", b["ref"] == T["iq2, engine of 24 December"]["ref"], "| xl minus iq2: KL %+.4f (%+.4f to %+.4f)" % boot([x - y for x, y in zip(a["kl"], b["kl"])]), "| same token, points %+.2f (%+.2f to %+.2f)" % boot([x - y for x, y in zip(a["hit"], b["hit"])]), "| perplexity", pct(b["run"], a["run"]))
