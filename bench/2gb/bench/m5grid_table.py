"""m5grid_table.py BENCH_DB - suites m5-grid-* (section 15: Qwen4's head rows on the card against the prompt batch) as
Markdown: each setting's decode on p1-p3, the long prompt's read and decode after it, and the card's peak, run by run
and their means."""
import json, sqlite3, statistics, sys

db = sqlite3.connect(sys.argv[1])
SETS = [("m5-grid-h64k-pb64", "65,536", 64), ("m5-grid-h32k-pb384", "32,768", 384),
        ("m5-grid-h96k-pb128", "98,304", 128), ("m5-grid-h64k-pb128", "65,536", 128)]


def runs(suite, test):
    out = []
    for tps, peak, ex, rc in db.execute("SELECT tps, peak_mib, extra, exit FROM runs WHERE suite=? AND test=? "
                                        "ORDER BY run, id", (suite, test)):
        e = json.loads(ex or "{}")
        stats = e.get("stats", "")
        prompt = None
        if stats.startswith("prompt "):
            try:
                prompt = float(stats.split()[3])
            except (IndexError, ValueError):
                prompt = None
        out.append((tps if rc == 0 else None, peak, prompt))
    return out


def m(v):
    v = [x for x in v if x]
    return statistics.mean(v) if v else None


def f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


print("| head rows on the card | prompt batch | p1 | p2 | p3 | decode mean | long: prompt read | long: decode | peak |")
print("|---:|---:|---|---|---|---:|---|---|---:|")
for suite, rows, pb in SETS:
    cells, means = [], []
    for p in ("p1", "p2", "p3"):
        r = runs(suite, p)
        cells.append(" / ".join(f(x[0]) for x in r) or "-")
        means += [x[0] for x in r]
    lr = runs(suite, "long")
    peak = max([x[1] for x in runs(suite, "p1") + lr if x[1]] or [0])
    print(f"| {rows} | {pb} | {' | '.join(cells)} | {f(m(means))} | "
          f"{' / '.join(f(x[2], 1) for x in lr)} | {' / '.join(f(x[0]) for x in lr)} | {peak} MiB |")
