"""m2_check.py BENCH_DB - suite m2-final (M2, the prompt) as Markdown on stdout, run by run: the engine's prompt rate,
its decode rate after the prompt, its peak VRAM and whether its answers agree, beside llama.cpp on the same prompt.

    plong/auto, plong/auto-own, plong3/auto   the prompt rate against plong/llama (llama-bench -p 2541)
    plong/nodraft-off                         the answer against plong/auto's (the standing gate)
    pN/auto                                   decode against m1-final pN/auto, answers against parity pN/no-draft
"""
import json
import sqlite3
import statistics
import sys

db = sqlite3.connect(sys.argv[1])
db.row_factory = sqlite3.Row


def runs(suite, test):
    out = []
    for r in db.execute("SELECT * FROM runs WHERE suite = ? AND test = ? ORDER BY run, id", (suite, test)):
        d = dict(r)
        d.update(json.loads(d.pop("extra") or "{}"))
        out.append(d)
    return out


def ok(r, field):
    return r["exit"] == 0 and r.get(field) is not None


def each(rs, field, fmt="{:.1f}"):
    return " / ".join(fmt.format(r[field]) if ok(r, field) else f"fail({r['exit']})" for r in rs)


def mean(rs, field):
    v = [r[field] for r in rs if ok(r, field)]
    return statistics.mean(v) if v else None


def spread(rs, field):
    v = [r[field] for r in rs if ok(r, field)]
    return f"{(max(v) - min(v)) / statistics.mean(v) * 100:.1f}%" if v else "-"


def hashes(rs):
    return {r.get("out_hash") for r in rs if r["exit"] == 0}


llama = runs("m2-final", "plong/llama")
ml = mean(llama, "tps")
print("### The prompt\n")
print("| test | build | prompt runs (t/s) | mean | spread | vs llama.cpp | decode after it (t/s) | peak VRAM MiB "
      "| answers alike across runs |")
print("|---|---|---|---:|---:|---:|---|---|---|")
for test, build in (("plong/auto", "MMQ"), ("plong/nodraft-off", "MMQ"), ("plong/auto-own", "own"),
                    ("plong3/auto", "MMQ")):
    a = runs("m2-final", test)
    if not a:
        continue
    m = mean(a, "prompt_tps")
    vs = f"{m / ml:.2f}x" if m and ml else "-"
    alike = "yes" if len(hashes(a)) == 1 else f"no ({len(hashes(a))} answers)"
    print(f"| {test} | {build} | {each(a, 'prompt_tps')} | {m:.1f} | {spread(a, 'prompt_tps')} | {vs} "
          f"| {each(a, 'tps', '{:.2f}')} | {', '.join(str(r['peak_mib']) for r in a)} | {alike} |")
if llama:
    print(f"| plong/llama | llama.cpp 3cf0325, -ub 128 -fa on -t 10 | {each(llama, 'tps')} | {ml:.1f} "
          f"| {spread(llama, 'tps')} | 1.00x | - | {', '.join(str(r['peak_mib']) for r in llama)} | - |")

gate = runs("m2-final", "plong/nodraft-off"), runs("m2-final", "plong/auto")
print(f"\nThe standing gate on the long prompt: plong/nodraft-off answers {hashes(gate[0])}, plong/auto "
      f"{hashes(gate[1])}: {'the same' if hashes(gate[0]) == hashes(gate[1]) else 'different'}.\n")

print("### Decode on the short prompts, against M1\n")
print("| test | decode runs (t/s) | mean | M1 (m1-final) runs | M1 mean | vs M1 | peak VRAM MiB | guesses right "
      "| answers alike | answer equal to parity no-draft |")
print("|---|---|---:|---|---:|---:|---|---|---|---|")
for p in ("p1", "p2", "p3"):
    a, b, c = runs("m2-final", f"{p}/auto"), runs("m1-final", f"{p}/auto"), runs("parity", f"{p}/no-draft")
    if not a:
        continue
    ma, mb = mean(a, "tps"), mean(b, "tps")
    guesses = " / ".join(f"{r['guessed_right']}/{r['guessed']}" if r.get("guessed") else "-" for r in a)
    print(f"| {p}/auto | {each(a, 'tps', '{:.2f}')} | {ma:.2f} | {each(b, 'tps', '{:.2f}')} | {mb:.2f} "
          f"| {(ma - mb) / mb * 100:+.1f}% | {', '.join(str(r['peak_mib']) for r in a)} | {guesses} "
          f"| {'yes' if len(hashes(a)) == 1 else 'no'} | {'yes' if hashes(a) == hashes(c) else 'no'} |")
