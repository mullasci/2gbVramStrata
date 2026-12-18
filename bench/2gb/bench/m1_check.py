"""m1_check.py BENCH_DB [SUITE] - the M1 check as Markdown on stdout: SUITE (m1-final, the built engine; m1-auto, the
first build) run with no flags, the card's own settings, against the settings picked by hand the night before, run
by run.

    pN/auto          against cache pN/cache-off (the best setting found), answers against parity pN/no-draft
    pN/auto-nodraft  against m1 pN/no-draft (the expert cache, no guesses), answers against the same
    plong/auto       against cache plong/draft-w2-off
"""
import json
import sqlite3
import statistics
import sys

db = sqlite3.connect(sys.argv[1])
SUITE = sys.argv[2] if len(sys.argv) > 2 else "m1-final"
db.row_factory = sqlite3.Row


def runs(suite, test):
    out = []
    for r in db.execute("SELECT * FROM runs WHERE suite = ? AND test = ? ORDER BY run, id", (suite, test)):
        d = dict(r)
        d.update(json.loads(d.pop("extra") or "{}"))
        out.append(d)
    return out


def ok(r):
    return r["exit"] == 0 and r.get("tps") is not None


def each(rs, field, fmt):
    return " / ".join(fmt.format(r[field]) if ok(r) and r.get(field) is not None else f"fail({r['exit']})" for r in rs)


def mean(rs, field="tps"):
    v = [r[field] for r in rs if ok(r) and r.get(field) is not None]
    return statistics.mean(v) if v else None


def spread(rs, field="tps"):
    v = [r[field] for r in rs if ok(r) and r.get(field) is not None]
    return f"{(max(v) - min(v)) / statistics.mean(v) * 100:.1f}%" if v else "-"


def hashes(rs):
    return {r.get("out_hash") for r in rs if ok(r)}


PAIRS = [(f"{p}/auto", ("cache", f"{p}/cache-off"), ("parity", f"{p}/no-draft")) for p in ("p1", "p2", "p3")]
PAIRS += [(f"{p}/auto-nodraft", ("m1", f"{p}/no-draft"), ("m1", f"{p}/no-draft")) for p in ("p1", "p2", "p3")]
PAIRS += [("plong/auto", ("cache", "plong/draft-w2-off"), ("cache", "plong/draft-w2-off"))]

print("| test | decode runs (t/s) | mean | spread | by hand (suite/test): runs | by hand mean | auto vs by hand "
      "| prompt t/s (each run) | experts in VRAM | peak VRAM MiB | guesses right | answers alike across runs "
      "| answer equal to |")
print("|---|---|---:|---:|---|---:|---:|---|---|---|---|---|---|")
for test, ref, ans in PAIRS:
    a, b, c = runs(SUITE, test), runs(*ref), runs(*ans)
    if not a:
        continue
    ma, mb = mean(a), mean(b)
    vs = f"{(ma - mb) / mb * 100:+.1f}%" if ma and mb else "-"
    guesses = " / ".join(f"{r['guessed_right']}/{r['guessed']}" if ok(r) and r.get("guessed") else "-" for r in a)
    experts = ", ".join(str(int(r["dump_cached_experts"])) if r.get("dump_cached_experts") is not None else "-"
                        for r in a)
    ha, hc = hashes(a), hashes(c)
    alike = "yes" if len(ha) == 1 else f"no ({len(ha)} answers)"
    equal = ("yes" if ha == hc else "no") + f" ({ans[0]} {ans[1]})"
    print(f"| {test} | {each(a, 'tps', '{:.2f}')} | {ma:.2f} | {spread(a)} | {ref[0]} {ref[1]}: "
          f"{each(b, 'tps', '{:.2f}')} | {mb:.2f} | {vs} | {each(a, 'prompt_tps', '{:.1f}')} | {experts} "
          f"| {', '.join(str(r['peak_mib']) for r in a)} | {guesses} | {alike} | {equal} |")
