"""m3card_check.py BENCH_DB [SUITE [PLANNER_SUITE]] - suites m3-card and m3-card-planner (M3, the card's side: the Pascal products) as Markdown
on stdout, run by run: decode on the short prompts against M1's best by hand and M3 as merged (m3-final pN/auto), plain
decoding (pN/pascal-nodraft, whose answers must be pN/pascal's), the exact kernels as the control (pN/exact, whose
answers must be M3's), the long prompt, and plain decoding for the planner.
"""
import json
import sqlite3
import statistics
import sys

db = sqlite3.connect(sys.argv[1])
SUITE = sys.argv[2] if len(sys.argv) > 2 else "m3-card"
PLANNER = sys.argv[3] if len(sys.argv) > 3 else "m3-card-planner"
db.row_factory = sqlite3.Row
M1_BEST = {"p1": 25.59, "p2": 29.80, "p3": 28.39}   # cache-off by hand (BENCH-2GB.md section 6), the M3 baseline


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
    """a's first run against b's first: 'yes', or the first token that differs."""
    if not a or not b:
        return "-"
    ta, tb = toks(a[0]), toks(b[0])
    if ta == tb:
        return "yes"
    i = next((k for k in range(min(len(ta), len(tb))) if ta[k] != tb[k]), min(len(ta), len(tb)))
    return f"no: token {i + 1} of {len(ta)}"


def pct(a, b):
    return f"{(a / b - 1) * 100:+.1f}%" if a and b else "-"


print("| test | decode runs (t/s) | mean | spread | vs M1's best | vs M3 (m3-final) | CPU experts ms/token "
      "| card wait ms/token | guesses right | answers alike | answer equal to |")
print("|---|---|---:|---:|---:|---:|---|---|---|---|---|")
for p in ("p1", "p2", "p3"):
    m3 = runs("m3-final", f"{p}/auto")
    m3_plain = runs("m3-final", f"{p}/nodraft-off")
    pas = runs(SUITE, f"{p}/pascal")
    plain = runs(SUITE, f"{p}/pascal-nodraft")
    exact = runs(SUITE, f"{p}/exact")
    for name, rs, ref in ((f"{p}/pascal", pas, m3), (f"{p}/pascal-nodraft", plain, m3_plain), (f"{p}/exact", exact, m3)):
        if not rs:
            continue
        m = mean(rs)
        eq = []
        if name.endswith("/pascal"):
            eq = [f"plain decoding (pascal-nodraft): {against(rs, plain)}", f"M3's: {against(rs, m3)}"]
        elif name.endswith("pascal-nodraft"):
            eq = [f"{p}/pascal: {against(rs, pas)}"]
        else:
            eq = [f"M3's: {against(rs, m3)}"]
        print(f"| {name} | {each(rs)} | {m:.2f} | {spread(rs)} | "
              f"{pct(m, M1_BEST[p]) if not name.endswith('nodraft') else '-'} | {pct(m, mean(ref))} | "
              f"{each(rs, 'cpu_experts_ms', '{:.1f}')} | {each(rs, 'router_wait_ms', '{:.1f}')} | "
              f"{each(rs, 'guessed_right', '{}') if not name.endswith('nodraft') else '-'} | "
              f"{'yes' if len(hashes(rs)) == 1 else 'NO'} | {'; '.join(eq)} |")

pl = runs(SUITE, "plong/pascal")
m3l = runs("m3-final", "plong/auto")
if pl:
    print()
    print(f"The long prompt: prompt {each(pl, 'prompt_tps', '{:.1f}')} tok/s (M3: {each(m3l, 'prompt_tps', '{:.1f}')}), "
          f"decode after it {each(pl)} tok/s (M3: {each(m3l)}), mean {mean(pl):.2f} ({pct(mean(pl), mean(m3l))}), "
          f"answers {'alike' if len(hashes(pl)) == 1 else 'not alike'} across runs.")

print()
print("| setting | runs (t/s) | mean | vs m3-planner | CPU experts ms/token | card wait ms/token |")
print("|---|---|---:|---:|---|---|")
for t in ("p2/plain", "p2/plain-nounpack", "p2/plain-t5", "p2/plain-t5-nounpack"):
    rs = runs(PLANNER, t)
    old = runs("m3-planner", t)
    if rs:
        print(f"| {t} | {each(rs)} | {mean(rs):.2f} | {pct(mean(rs), mean(old))} | "
              f"{each(rs, 'cpu_experts_ms', '{:.1f}')} | {each(rs, 'router_wait_ms', '{:.1f}')} |")
