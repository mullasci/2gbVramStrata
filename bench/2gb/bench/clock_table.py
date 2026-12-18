"""clock_table.py BENCH_DB [SUITE] - suite clock2 (section 16; default) as Markdown: each test's runs and mean (decode tok/s; the prompt's
rate for plong and long), the CPU experts' ms a token, and the same test's mean in the earlier suites beside it:
m3-card2 (16 Dec night, Dynamic Power Savings + performance, the c2f binary), m4-explore (same night, m4a), and for
m3c, section 12's m3-card-final (schedutil)."""
import json, sqlite3, statistics, sys

db = sqlite3.connect(sys.argv[1])
SUITE = sys.argv[2] if len(sys.argv) > 2 else "clock2"


def rows(suite, test):
    out = []
    for tps, ex, rc in db.execute("SELECT tps, extra, exit FROM runs WHERE suite=? AND test=? ORDER BY run, id",
                                  (suite, test)):
        e = json.loads(ex or "{}")
        if rc == 0:
            out.append((tps, e.get("prompt_tps"), e.get("cpu_experts_ms"), e.get("guessed_right"), e.get("guessed"),
                        e.get("out_hash")))
    return out


def mean(v):
    v = [x for x in v if x is not None]
    return statistics.mean(v) if v else None


def f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


BEFORE = {  # test in suite clock -> (suite, test) of the night before, or section 12's
    "q2": [("m3-card2", "{p}/c2"), ("m4-explore", "{p}/q2")],
    "m3c": [("m3-card2", "{p}/m3c"), ("m3-card-final", "{p}/pascal")],
    "q4km-q5k": [("m4-explore", "{p}/q4km-q5k")],
    "q2-plain": [("m3-card2", "{p}/c2-nodraft")],
    "q4km-q5k-plain": [("m4-explore", "{p}/q4km-q5k-nodraft")],
}
print("| test | runs (tok/s) | mean | the night before | section 12 (schedutil) | CPU experts ms | guesses right |")
print("|---|---|---:|---:|---:|---|---|")
tests = [r[0] for r in db.execute("SELECT DISTINCT test FROM runs WHERE suite=? ORDER BY test", (SUITE,))]
for t in tests:
    p, name = t.split("/", 1)
    r = rows(SUITE, t)
    if not r:
        continue
    long_ = p in ("plong", "long")
    runs = " / ".join(f(x[0]) for x in r)
    m = mean([x[0] for x in r])
    befores = BEFORE.get(name, [])
    night = next((mean([x[0] for x in rows(s, tt.format(p=p))]) for s, tt in befores
                  if s != "m3-card-final" and rows(s, tt.format(p=p))), None)
    s12 = next((mean([x[0] for x in rows(s, tt.format(p=p))]) for s, tt in befores
                if s == "m3-card-final" and rows(s, tt.format(p=p))), None)
    cpu = " / ".join(f(x[2], 1) for x in r)
    g = " / ".join(f"{x[3]} of {x[4]}" for x in r if x[4]) or "-"
    print(f"| {t} | {runs} | {f(m)} | {f(night)} | {f(s12)} | {cpu} | {g} |")
    if long_:
        pr = " / ".join(f(x[1], 1) for x in r)
        nightp = next((mean([x[1] for x in rows(s, tt.format(p=p))]) for s, tt in befores
                       if rows(s, tt.format(p=p))), None)
        print(f"| {t}, prompt read | {pr} | {f(mean([x[1] for x in r]), 1)} | {f(nightp, 1)} | | | |")
# drafted answers must be plain decoding's, and the same in every run
for name in ("q2", "q4km-q5k"):
    for p in ("p1", "p2", "p3"):
        hs = {x[5] for x in rows(SUITE, f"{p}/{name}")}
        print(f"{p}/{name}: {len(hs)} answer(s) over its runs", end="")
        if p == "p2":
            ph = {x[5] for x in rows(SUITE, f"p2/{name}-plain")}
            print(f"; plain decoding's {'the same' if hs == ph else 'DIFFERENT'}", end="")
        print()
