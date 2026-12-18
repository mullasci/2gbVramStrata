"""m3card2_check.py BENCH_DB - suites m3-card2 and m3-card2-planner (section 13: more of the card's kernels) as Markdown:
pN/c2 (the final binary), pN/c2-nodraft (plain decoding, whose answers must be pN/c2's), pN/c2-nolaunch
(STRATA_PASCAL_LAUNCHES=0, whose answers must be pN/c2's to the bit), pN/m3c (section 12's binary, run in the same night
under the same governor: the control), and section 12's suite m3-card-final (another governor) beside them.
"""
import json
import sqlite3
import statistics
import sys

db = sqlite3.connect(sys.argv[1])
db.row_factory = sqlite3.Row
S, P, OLD = "m3-card2", "m3-card2-planner", "m3-card-final"


def runs(suite, test):
    out = []
    for r in db.execute("SELECT * FROM runs WHERE suite = ? AND test = ? ORDER BY run, id", (suite, test)):
        d = dict(r)
        d.update(json.loads(d.pop("extra") or "{}"))
        out.append(d)
    return out


def ok(r, f="tps"):
    return r["exit"] == 0 and r.get(f) is not None


def each(rs, f="tps", fmt="{:.2f}"):
    return " / ".join(fmt.format(r[f]) if ok(r, f) else f"fail({r['exit']})" for r in rs)


def mean(rs, f="tps"):
    v = [r[f] for r in rs if ok(r, f)]
    return statistics.mean(v) if v else None


def spread(rs, f="tps"):
    v = [r[f] for r in rs if ok(r, f)]
    return f"{(max(v) - min(v)) / statistics.mean(v) * 100:.1f}%" if v else "-"


def toks(d):
    v = d.get("out_tokens")
    return v if isinstance(v, list) else [int(x) for x in str(v or "").replace(",", " ").split()]


def hashes(rs):
    return {r.get("out_hash") for r in rs if r["exit"] == 0}


def against(a, b):
    if not a or not b:
        return "-"
    ta, tb = toks(a[0]), toks(b[0])
    if ta == tb:
        return "yes"
    i = next((k for k in range(min(len(ta), len(tb))) if ta[k] != tb[k]), min(len(ta), len(tb)))
    return f"no, token {i + 1} of {len(ta)}"


def pct(a, b):
    return f"{(a / b - 1) * 100:+.1f}%" if a and b else "-"


def gov(rs):
    return ",".join(sorted({r.get("governor") or "?" for r in rs}))


print("| test | governor | decode runs (t/s) | mean | spread | vs m3c tonight | CPU experts ms/token "
      "| card wait ms/token | guesses right | answers alike | answer equal to |")
print("|---|---|---|---:|---:|---:|---|---|---|---|---|")
for p in ("p1", "p2", "p3"):
    c2 = runs(S, f"{p}/c2")
    plain = runs(S, f"{p}/c2-nodraft")
    nol = runs(S, f"{p}/c2-nolaunch")
    m3c = runs(S, f"{p}/m3c")
    old = runs(OLD, f"{p}/pascal")
    for name, rs in ((f"{p}/c2", c2), (f"{p}/c2-nodraft", plain), (f"{p}/c2-nolaunch", nol), (f"{p}/m3c", m3c),
                     (f"{p}/pascal (section 12)", old)):
        if not rs:
            continue
        m = mean(rs)
        if name.endswith("/c2"):
            eq = f"plain decoding: {against(rs, plain)}; launches off: {against(rs, nol)}; m3c's: {against(rs, m3c)}"
        elif name.endswith("nodraft"):
            eq = f"{p}/c2: {against(rs, c2)}"
        elif name.endswith("nolaunch"):
            eq = f"{p}/c2: {against(rs, c2)}"
        elif name.endswith("m3c"):
            eq = f"section 12's: {against(rs, old)}"
        else:
            eq = "-"
        nod = "nodraft" in name
        print(f"| {name} | {gov(rs)} | {each(rs)} | {m:.2f} | {spread(rs)} | "
              f"{pct(m, mean(m3c)) if not name.endswith('m3c') and not nod and 'section' not in name else '-'} | "
              f"{each(rs, 'cpu_experts_ms', '{:.1f}')} | {each(rs, 'router_wait_ms', '{:.1f}')} | "
              f"{each(rs, 'guessed_right', '{}') if not nod else '-'} | {'yes' if len(hashes(rs)) == 1 else 'NO'} | {eq} |")

for t in ("plong/c2", "plong/m3c"):
    rs = runs(S, t)
    if rs:
        print(f"\n{t}: prompt {each(rs, 'prompt_tps', '{:.1f}')} tok/s, decode after it {each(rs)} tok/s, mean "
              f"{mean(rs):.2f}, answers {'alike' if len(hashes(rs)) == 1 else 'not alike'} across runs")

print()
print("| setting | governor | runs (t/s) | mean | section 12 (m3-card-final-planner) | CPU experts ms/token |")
print("|---|---|---|---:|---|---|")
for t in ("p2/plain", "p2/plain-nounpack", "p2/plain-t5", "p2/plain-t5-nounpack", "p2/plain-m3c"):
    rs = runs(P, t)
    old = runs("m3-card-final-planner", t if t != "p2/plain-m3c" else "p2/plain")
    if rs:
        print(f"| {t} | {gov(rs)} | {each(rs)} | {mean(rs):.2f} | {each(old)} ({gov(old)}) | "
              f"{each(rs, 'cpu_experts_ms', '{:.1f}')} |")
