#!/usr/bin/env python3
"""q6_tables.py - the engine with --dense-q6-mib beside the one without: how far each is from llama.cpp with the model's UD-Q4_K_M as the file has it
(q6.sh's TSVs, and the ones the passes without the option left: i5/e2 on 24 December, up/dist on the 29th, q3 on the 30th).  The intervals are 95%,
from a bootstrap over blocks of 256 positions, of the two runs' difference at the same positions.  --db records a row a pass (suite q6-dist).
Then, from bench.db: the speeds without the option and with it (suite q6-speed), the gate (q6-gate) and tool_loop at nine shares (q6-tools)."""
import json, math, os, random, sqlite3, statistics as st, subprocess, sys, time
W = os.path.expanduser(os.environ.get("W", "~/2gbvram")) + "/"; N = 15360; rng = random.Random(1)
RUNS = [("Qwen4 UD-Q4_K_M", 62, [("before, engine of 24 December", "i5/e2/q4km--q4km-engine.tsv"), ("before", "q6/q4km--q4km.tsv"), ("with it", "q6/q4km--q4km-q6.tsv")]),
        ("Qwen4 UD-Q3_K_XL", 62, [("before", "q3/q4km--xl.tsv"), ("with it", "q6/q4km--xl-q6.tsv")]),
        ("Qwen3.6 UD-Q4_K_M", 19, [("before", "up/dist/q36--now.tsv"), ("with it", "q6/q36--q36-q6.tsv")])]
def load(p):
    r = [l.split("\t") for l in open(p)][:N]; assert len(r) == N, (p, len(r))
    return {"kl": [float(x[2]) for x in r], "ref": [float(x[7]) for x in r], "run": [float(x[8]) for x in r], "hit": [100.0 * (x[3] == x[5]) for x in r]}
def boot(d, B=256):
    b = [sum(d[i:i + B]) for i in range(0, len(d), B)]; m = sorted(sum(rng.choice(b) for _ in b) / len(d) for _ in range(4000)); return sum(d) / len(d), m[100], m[3899]
ppl = lambda v: math.exp(-sum(v) / N); pct = lambda a, b: "%+.2f%% (%+.2f to %+.2f)" % tuple(100 * (math.exp(x) - 1) for x in boot([u - v for u, v in zip(a, b)]))
print("| File | Engine | KL, mean / median | Over 1 nat | Same likeliest token | Perplexity, reference → engine |\n|---|---|---|---:|---:|---|")
notes = []
for name, mib, runs in RUNS:
    V = {}
    for when, p in runs:
        if not os.path.exists(W + p): continue
        d = V[when] = load(W + p); m, h = st.mean(d["kl"]), st.mean(d["hit"])
        print(f"| {name} | {when + (f', `--dense-q6-mib {mib}`' if when == 'with it' else '')} | {m:.4f} / {st.median(d['kl']):.5f} | {sum(x > 1 for x in d['kl'])} | {h:.1f}% | {ppl(d['ref']):.3f} → {ppl(d['run']):.3f} |")
        if "--db" in sys.argv and p.startswith("q6/"):
            subprocess.run([sys.executable, W + "bench/record.py"], check=True, text=True, input=json.dumps({"time": time.strftime("%F %T", time.localtime(os.stat(W + p).st_mtime)), "suite": "q6-dist", "tool": "klstream",
                "test": os.path.basename(p)[:-4], "run": 1, "exit": 0, "model": name, "args": "--dense-type q5_k" + (f" --dense-q6-mib {mib}" if when == "with it" else ""), "n_prompt": 16384, "kl": round(m, 6),
                "median": st.median(d["kl"]), "over_1": sum(x > 1 for x in d["kl"]), "same": round(h, 3), "ppl_ref": round(ppl(d["ref"]), 4), "ppl": round(ppl(d["run"]), 4)}))
    w = [k for k in V if k != "with it"]
    if w and "with it" in V:
        a, b = V[w[-1]], V["with it"]; k = boot([y - x for x, y in zip(a["kl"], b["kl"])])
        notes.append("- %s, with it minus %s: KL %+.4f (%+.4f to %+.4f), %+.0f%%; median %+.0f%%; same token, points %+.2f (%+.2f to %+.2f); perplexity %s; positions closer / farther %d / %d; references equal: %s" % (
            name, w[-1], *k, 100 * k[0] / st.mean(a["kl"]), 100 * (st.median(b["kl"]) / st.median(a["kl"]) - 1), *boot([y - x for x, y in zip(a["hit"], b["hit"])]), pct(a["run"], b["run"]),
            sum(y < x for x, y in zip(a["kl"], b["kl"])), sum(y > x for x, y in zip(a["kl"], b["kl"])), a["ref"] == b["ref"]))
print("\n" + "\n".join(notes))

db = sqlite3.connect(f"file:{W}results/bench.db?mode=ro", uri=True); S = {}; G = {}; bad = 0
for t, r, x, tps, pk, n, e in db.execute("select test, run, exit, tps, peak_mib, n_prompt, extra from runs where suite = 'q6-speed' order by id"):
    e = json.loads(e); bad += x != 0; m, q = t.split("/", 1)
    S.setdefault((m.removesuffix("-q6"), q), {}).setdefault(m.endswith("-q6"), {})[r] = (tps, e.get("prompt_tps"), pk, n, e.get("disk_mib") or 0, e.get("others") or 0, e.get("out_hash"), (e.get("guessed_right"), e.get("guessed")))
if S:
    every = [v for d in S.values() for o in d.values() for v in o.values()]; disk = {}
    for (m, _), d in S.items():
        for o in d:
            for r, v in d[o].items(): disk[m, o, r] = disk.get((m, o, r), 0) + v[4]
    out = {k: v for k, v in disk.items() if v > 20}   # a round whose model was not all in the page cache is left out as a whole: 18 MiB made one run 31% slower
    print("\nspeed: runs", len(every), " failed:", bad, " others' threads, most:", max(v[5] for v in every), " rounds left out, as they read from the disk:",
          "; ".join(f"{m}{'-q6' if o else ''} {r} ({v:.0f} MiB)" for (m, o, r), v in out.items()) or "none", " most that a round kept read:", max(v for k, v in disk.items() if k not in out), "MiB")
    print("\n| File and test | What | Without it, each run | Mean | With it, each run | Mean | Difference | Peak, MiB | Guesses right | Answers |\n|---|---|---|---:|---|---:|---:|---|---|---|")
    for (m, q), d in S.items():
        if len(d) < 2: continue
        a, b = ([d[o][r] for r in sorted(d[o]) if (m, o, r) not in out] for o in (False, True))
        if not a or not b: continue
        alike = lambda v: len({x[6] for x in v}) == 1; plain = lambda o: S.get((m, q.replace("/draft", "/plain")), {}).get(o, {}).get(2)
        note = ("alike" if alike(a) and alike(b) else "DIFFER") + (", equal with the option" if a[0][6] == b[0][6] else ", another with the option")
        if q.endswith("/draft") and plain(False) and plain(True): note += ", as without the draft" if a[0][6] == plain(False)[6] and b[0][6] == plain(True)[6] else ", NOT as without the draft"
        for k, what in ((1, f"reading {a[0][3]:,} tokens"), (0, "writing")):
            if k and a[0][3] < 1000: continue
            u, v = [x[k] for x in a], [x[k] for x in b]; g = "" if k else " → ".join("%s of %s" % x[0][7] if x[0][7][1] else "–" for x in (a, b))
            print(f"| {m} {q} | {what} | {' / '.join('%.1f' % x for x in u)} | {st.mean(u):.1f} | {' / '.join('%.1f' % x for x in v)} | {st.mean(v):.1f} | {100 * (st.mean(v) / st.mean(u) - 1):+.1f}% | {max(x[2] for x in a)} → {max(x[2] for x in b)} | {g} | {'' if k else note} |")
for suite in ("q6-gate", "q6-tools"):
    for t, r, x, e in db.execute("select test, run, exit, extra from runs where suite = ? order by id", (suite,)):
        e = json.loads(e); G.setdefault((suite, e.get("variant")), {}).setdefault(t, {})[r] = (x == 0, e.get("answer", ""))
for (suite, m), d in G.items():
    print(f"\n{suite} {m}: {sum(all(v[0] for v in a.values()) for a in d.values())} of {len(d)} passed, {sum(len(a) for a in d.values())} attempts; not passed: " + ("; ".join(f"{t} ({sum(not v[0] for v in a.values())} of {len(a)})" for t, a in d.items() if not all(v[0] for v in a.values())) or "none"))
