"""m3_check.py BENCH_DB - suite m3-final (M3) as Markdown on stdout, run by run: decode on the short prompts against
M1 (m1-final pN/auto) and M2 (m2-final pN/auto), the spin alone (pN/auto-nounpack), plain decoding with every expert
on the CPU (pN/nodraft-off, whose answers must be pN/auto's), and the long prompt.  The M3 target is +20% over M1.
"""
import json
import sqlite3
import statistics
import sys

db = sqlite3.connect(sys.argv[1])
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


def hashes(rs):
    return {r.get("out_hash") for r in rs if r["exit"] == 0}


print("| test | decode runs (t/s) | mean | spread | vs M1's best | vs M2 (m2-final) | CPU experts ms/token "
      "| card wait ms/token | guesses right | answers alike | answer equal to |")
print("|---|---|---:|---:|---:|---:|---|---|---|---|---|")
for p in ("p1", "p2", "p3"):
    m2 = mean(runs("m2-final", f"{p}/auto"))
    par = hashes(runs("parity", f"{p}/no-draft"))
    auto = hashes(runs("m3-final", f"{p}/auto"))
    for test in (f"{p}/auto", f"{p}/auto-nounpack", f"{p}/nodraft-off"):
        a = runs("m3-final", test)
        if not a:
            continue
        m = mean(a)
        g = " / ".join(f"{r['guessed_right']}/{r['guessed']}" if r.get("guessed") else "-" for r in a)
        eq = "parity no-draft: " + ("yes" if hashes(a) == par else "no")
        if test != f"{p}/auto":
            eq += f"; {p}/auto: " + ("yes" if hashes(a) == auto else "no")
        print(f"| {test} | {each(a)} | {m:.2f} | {spread(a)} | {(m / M1_BEST[p] - 1) * 100:+.1f}% "
              f"| {(m / m2 - 1) * 100:+.1f}% | {each(a, 'cpu_experts_ms', '{:.1f}')} "
              f"| {each(a, 'router_wait_ms', '{:.1f}')} | {g} | {'yes' if len(hashes(a)) == 1 else 'no'} | {eq} |")

a, b = runs("m3-final", "plong/auto"), runs("m2-final", "plong/auto")
if a:
    print(f"\nThe long prompt: prompt {each(a, 'prompt_tps', '{:.1f}')} tok/s (M2: {each(b, 'prompt_tps', '{:.1f}')}), "
          f"decode after it {each(a)} tok/s (M2: {each(b)}), peak VRAM {', '.join(str(r['peak_mib']) for r in a)} MiB, "
          f"answers {'alike' if len(hashes(a)) == 1 else 'not alike'} across runs.")
