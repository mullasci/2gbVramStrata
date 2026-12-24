"""e2sum.py DIR [FILES] - E2's tables from e2.sh's TSVs (klstream.cpp's rows; row 0 is position 1,023): how far each run is from
its reference, by depth and by source file: the mean KL in nats, the same likeliest token, the perplexity on the text of
both sides, how much more the KL is than llama.cpp's own rounding on the same positions (micro-batches of 512 against 64) and
how much higher the run's perplexity is than its reference's, both with a 95% interval from a paired bootstrap over blocks of
32 positions.  --db records one row a comparison (suite i5-e2)."""
import json, math, pathlib, random, statistics as st, subprocess, sys
root = pathlib.Path([a for a in sys.argv[1:] if not a.startswith("--")][0]); FROM, BLOCK, DRAWS = 1023, 32, 2000
files = [l.split("\t") for l in (root.parent / "e2.files").read_text(encoding="utf-8").splitlines()]
T = {p.stem: [l.split("\t") for l in p.read_text().splitlines()] for p in sorted(root.glob("*--*.tsv"))}
OWN = {"q5k": "q5k--q5k-64", "iq2": "iq2--iq2-64", "q36": "q36--q36-64"}
SPANS = [("1,023-2,050 (dense)", 1023, 2051), ("2,051-4,095", 2051, 4096), ("4,096-8,191", 4096, 8192), ("8,192-16,383", 8192, 16384), ("all", 1023, 16384)]


def boot(diff):   # the mean and its 95% interval
    B = [diff[i:i + BLOCK] for i in range(0, len(diff), BLOCK)]; S = [(sum(b), len(b)) for b in B]; random.seed(1); w = []
    for _ in range(DRAWS):
        c = random.choices(S, k=len(S)); w.append(sum(x for x, _ in c) / sum(n for _, n in c))
    w.sort(); return st.mean(diff), w[DRAWS // 40], w[-DRAWS // 40]


def line(rows, yard):
    kl = [float(r[2]) for r in rows]; o = sorted(kl)
    logp = [(float(r[7]), float(r[8])) for r in rows if (r[7], r[8]) != ("0.0000", "0.0000")]   # not the last row, which has no next token
    ppl = [math.exp(-st.mean(x[c] for x in logp)) for c in (0, 1)]
    d = {"rows": len(rows), "kl": st.mean(kl), "median": st.median(kl), "p90": o[int(.9 * len(o))], "largest": o[-1], "over_1": sum(k > 1 for k in kl),
         "same": 100 * st.mean(r[3] == r[5] for r in rows), "ppl_ref": ppl[0], "ppl": ppl[1]}
    d.update(zip(("ppl_more", "ppl_lo", "ppl_hi"), (100 * (math.exp(x) - 1) for x in boot([a - b for a, b in logp]))))
    if yard: d.update(zip(("more", "lo", "hi"), boot([x - float(y[2]) for x, y in zip(kl, yard)])))
    return d


def show(name, d):
    more = f"{d['more']:+.4f} ({d['lo']:+.4f} to {d['hi']:+.4f})" if "more" in d else "–"
    print(f"| {name} | {d['rows']:,} | {d['kl']:.4f} | {d['median']:.5f} | {d['p90']:.3f} | {d['largest']:.2f} | {d['over_1']} | {d['same']:.1f}% | {d['ppl_ref']:.3f} → {d['ppl']:.3f} | {more} | {d['ppl_more']:+.2f}% ({d['ppl_lo']:+.2f} to {d['ppl_hi']:+.2f}) |")


for pair, rows in T.items():
    yard = T.get(OWN.get(pair.split("--")[0], "")); yard = None if yard is rows else yard
    print(f"\n### {pair}\n\n| Positions | Rows | KL, mean | Median | 90% under | Largest | Over 1 nat | Same likeliest token | Perplexity, reference → run | KL more than llama.cpp's own | Perplexity, run over reference |\n|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    cut = lambda R, a, b: R[max(a - FROM, 0):b - FROM]
    for name, a, b in SPANS: show(name, line(cut(rows, a, b), yard and cut(yard, a, b)))
    for i, (first, lang, _, path) in enumerate(files):
        a = int(first); b = a + 2048
        show(f"{lang}: `{path.rsplit('/', 1)[-1]}`", line(cut(rows, a, b), yard and cut(yard, a, b)))
    if "--db" in sys.argv:
        d = line(rows, yard)
        subprocess.run([sys.executable, str(pathlib.Path.home() / "2gbvram/bench/record.py")], check=True, text=True, input=json.dumps({
            "time": __import__("time").strftime("%F %T", __import__("time").localtime((root / f"{pair}.tsv").stat().st_mtime)), "suite": "i5-e2", "tool": "klstream", "test": pair, "run": 1, "exit": 0,
            "model": "Qwen3.6-35B-A3B" if pair.startswith("q36") else "Qwen4-35B-A3B", "n_prompt": 16384, **{k: round(v, 6) if isinstance(v, float) else v for k, v in d.items()}}))
