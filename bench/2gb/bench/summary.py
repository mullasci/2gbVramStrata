"""summary.py [SUITE...] - the runs in ~/2gbvram/results/bench.db as Markdown tables: every run, and the mean,
min-max and spread of each test, grouped by suite, tool, test, flash attention and threads in the order they first
ran.  Also writes runs.csv (every run, every column) and summary.csv (one line a test) beside the database.
"""
import csv
import pathlib
import sqlite3
import statistics
import sys

RESULTS = pathlib.Path.home() / "2gbvram" / "results"
db = sqlite3.connect(RESULTS / "bench.db")
db.row_factory = sqlite3.Row
want = sys.argv[1:]
rows = [dict(r) for r in db.execute("SELECT * FROM runs ORDER BY id")]

with open(RESULTS / "runs.csv", "w", newline="", encoding="utf-8") as f:
    if rows:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

groups: dict = {}
for r in rows:
    if want and r["suite"] not in want:
        continue
    key = (r["suite"], r["tool"], r["test"], r["flash_attn"] or "-", r["threads"] if r["threads"] is not None else "-")
    groups.setdefault(key, []).append(r)

summary = []
suite = None
for (s, tool, test, fa, th), rs in groups.items():
    rs.sort(key=lambda r: (r["run"], r["id"]))
    n = max(len(v) for k, v in groups.items() if k[0] == s)
    if s != suite:
        suite = s
        print(f"\n### {s}\n")
        print("| tool | test | FA | threads | " + " | ".join(f"run {i} t/s" for i in range(1, n + 1))
              + " | mean | min-max | spread | peak VRAM MiB, each run |")
        print("|---|---|---|---:|" + "---:|" * n + "---:|---:|---:|---|")
    # a run that ended well may have no rate: a gate's prompt, a whole task of an agent (0 in some old rows)
    good = [r["tps"] for r in rs if r["exit"] == 0 and r["tps"]]
    cells = [f"{r['tps']:.2f}" if r["exit"] == 0 and r["tps"] else f"failed ({r['exit']})" if r["exit"] else "-" for r in rs]
    cells += [""] * (n - len(cells))
    if good:
        mean = statistics.mean(good)
        stats = [f"{mean:.2f}", f"{min(good):.2f}-{max(good):.2f}", f"{(max(good) - min(good)) / mean * 100:.1f}%"]
    else:
        mean, stats = None, ["-", "-", "-"]
    peaks = ", ".join(str(r["peak_mib"]) for r in rs)
    print(f"| {tool} | {test} | {fa} | {th} | " + " | ".join(cells) + " | " + " | ".join(stats) + f" | {peaks} |")
    summary.append({"suite": s, "tool": tool, "test": test, "flash_attn": fa, "threads": th, "runs": len(rs),
                    "ok": len(good), "mean_tps": round(mean, 3) if mean is not None else None,
                    "min_tps": min(good) if good else None, "max_tps": max(good) if good else None,
                    "runs_tps": " ".join(f"{x:.3f}" for x in good),
                    "peak_mib_max": max(r["peak_mib"] or 0 for r in rs)})

with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8") as f:
    if summary:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
