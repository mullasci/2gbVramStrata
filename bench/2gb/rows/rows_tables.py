"""rows_tables.py [DB] - the tables of docs/BENCH-2GB.md's Appendix Y from bench.db: decode at depth (suite rows: rows.py) and on short
prompts (suite rows-short2), the engine before (i4r) and after (rows) a copy of the input rows for each expert task.  Suite rows-short is
the same prompts with a build that copied the rows in prompt batches too, rows-final one more run at each depth with the last build."""
import collections, json, os, sqlite3, statistics as st, sys
db = sqlite3.connect(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/2gbvram/results/bench.db"))
NAME = {"q4": "Qwen4", "q36": "Qwen3.6"}; LEN = {"a32000": "31,960", "a64000": "63,960", "a120000": "119,960"}


def runs(suite):
    out = collections.defaultdict(dict)
    for test, run, tps, peak, extra in db.execute("SELECT test, run, tps, peak_mib, extra FROM runs WHERE suite = ? AND exit = 0 ORDER BY id", (suite,)):
        what, b = test.rsplit("/", 1); out[what, b][run] = (tps, peak, json.loads(extra or "{}"))   # a run made again replaces the first
    return {k: [v[r] for r in sorted(v)] for k, v in out.items()}


each = lambda v: " / ".join(f"{x[0]:.1f}" for x in v)
mean = lambda v: st.mean(x[0] for x in v)
span = lambda v: f"{min(v):.1f}–{max(v):.1f}"
order = lambda w: (w.split("/")[0].startswith("q36"), w.split("/")[0].endswith("n") is False, [*LEN, "p1", "p2", "p3", "plong"].index(w.split("/")[1]))
if __name__ == "__main__":
    r = runs("rows")
    print("\n### Depth\n\n| Model, tokens in the context | Draft | Before, each run | Mean | After, each run | Mean | | The CPU's part of a token, before → after, ms | Same tokens |\n|---|---|---|---:|---|---:|---:|---|---|")
    for w in sorted({w for w, _ in r}, key=order):
        m, p = w.split("/"); a, b = r.get((w, "i4r"), []), r.get((w, "rows"), [])
        if a and b:
            print(f"| {NAME[m.rstrip('n')]}, {LEN[p]} | {'no' if m.endswith('n') else 'yes'} | {each(a)} | {mean(a):.1f} | {each(b)} | **{mean(b):.1f}** | {mean(b) / mean(a):.2f}× | "
                  f"{span([x[2]['cpu_ms'] for x in a])} → {span([x[2]['cpu_ms'] for x in b])} | {'yes' if len({x[2]['ids_sha'] for x in a + b}) == 1 else 'NO'} |")
    r = runs("rows-short2")
    print("\n### Short\n\n| Model, prompt | Draft | Before, each run | Mean | After, each run | Mean | | Prompt read, before → after | Same tokens | Peak VRAM |\n|---|---|---|---:|---|---:|---:|---|---|---|")
    for w in sorted({w for w, _ in r}, key=order):
        m, p = w.split("/"); a, b = r.get((w, "i4r"), []), r.get((w, "rows"), [])
        if a and b:
            read = lambda v: st.mean(x[2]["prompt_tps"] for x in v); peak = {max(x[1] for x in v) for v in (a, b)}
            print(f"| {NAME[m.rstrip('n')]}, {p} | {'no' if m.endswith('n') else 'yes'} | {each(a)} | {mean(a):.1f} | {each(b)} | **{mean(b):.1f}** | {mean(b) / mean(a):.2f}× | "
                  f"{read(a):.1f} → {read(b):.1f} | {'yes' if len({x[2]['out_hash'] for x in a + b}) == 1 else 'NO'} | {' → '.join(f'{x:,}' for x in sorted(peak))} MiB |")
    print("\n### Disturbed: more than 200 MiB from the disk, or more than one CPU thread kept busy by other programs\n")
    for s in ("rows", "rows-short2", "rows-final"):
        for (w, b), v in runs(s).items():
            for i, x in enumerate(v, 1):
                if (x[2].get("disk_mib") or 0) > 200 or (x[2].get("others") or 0) > 1: print(s, w, b, i, f"{x[0]:.1f} tok/s", x[2].get("disk_mib"), "MiB,", x[2].get("others"), "threads")
