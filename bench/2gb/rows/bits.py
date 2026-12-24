"""bits.py BUILD BUILD [MODEL,...] - do two builds give the same bits?  Both models (or q4, q4n, q36, q36n of them), with the draft and without: p1, p2, p3 and c3 (3,900 tokens, read
in batches) from their first token and a120000 from its saved session, 64 greedy tokens each, with the five likeliest tokens and their
probabilities at every one.  The caller holds bench.lock (rows.sh)."""
import os, sys
BUILDS = sys.argv[1:3]; MODELS_ = (sys.argv[3:] or ["q4,q4n,q36,q36n"])[0].split(",")
W = os.path.expanduser("~/2gbvram")
sys.argv[1:] = ["none"]
exec(open(f"{W}/i4/same.py").read().split("ref, bad = None, 0")[0].replace('sys.argv[1:], args = ["none"], sys.argv[1:]', 'args = ["q4"]').replace('exec(src)', 'exec(src); fcntl.flock = lambda *_: None'))
bad = 0
for m in MODELS_:
    where = [f"{W}/m5", f"{W}/m7", f"{W}/prompts"] if m[:2] == "q4" else [f"{W}/prompts", f"{W}/m7"]
    got = {}
    for b in BUILDS:
        e = Engine(m, b, (), (), f"bits-{m}-{b}")
        for p in ("p1", "p2", "p3", "c3", "a120000"):
            if p == "a120000": e.ask(f"RESTORE {S}/{m}-{p}.sess", "RESTORED")
            i = ids(p) if p == "a120000" else open(next(f for f in (f"{d}/{p}.ids" for d in where) if os.path.exists(f))).read().strip()
            got.setdefault(p, []).append(ask(e, 64, i, "temperature=0 logprobs=5"))
        e.end()
    for p, (x, y) in got.items():
        t, l = sum(a != b for a, b in zip(x[0], y[0])) + abs(len(x[0]) - len(y[0])), sum(a != b for a, b in zip(x[1], y[1])) + abs(len(x[1]) - len(y[1]))
        bad += t + l
        print(f"{m} {p}: {len(x[0])} tokens, {t} differ; {len(x[1])} lines of probabilities, {l} differ", flush=True)
print(f"{' and '.join(BUILDS)}: " + ("the same tokens and the same probabilities, to the last digit" if not bad else f"{bad} DIFFER"))
