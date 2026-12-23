"""backfill.py [--dry] - what bench.db lacked on 23 December 2026, from the logs the runs left (~/2gbvram).

1. The time of rows recorded without one: their own `time_logged` (extra), M5's log, or for a quality gate the end of its
   run.  extra.time_from says which.
2. No decode rate where a line of agentic.py or claude_tasks.py had none: it was recorded as 0.
3. The runs behind the report's tables that were never recorded: Qwen3.6's agentic tests (suites q36-*), M5's check and
   long prompts (m5-check, m5-long) and M6's settings (m6-opt).  extra.backfilled is the day.

It changes no measured value and skips a suite that has rows, so it can run again.  --dry says what it would do.
runs.jsonl keeps the old rows as they were first recorded; the new ones are added to it.
"""
import collections
import json
import os
import pathlib
import re
import sys
import time

import record

H = pathlib.Path.home() / "2gbvram"
DRY, DAY = "--dry" in sys.argv, "2026-12-23"
db = record.connect()
clock = lambda p: time.strftime("%F %T", time.localtime(os.path.getmtime(p)))


def lines(path):
    return (H / path).read_text(encoding="utf-8", errors="replace").splitlines()


def found(pattern, text, kind=float):
    m = re.search(pattern, text)
    return kind(m.group(1)) if m else None


# 1. times
gates = {}   # (suite, variant) -> the end of the gate's run
for suite, log, nth in (("m4-gate", "gate", 0), ("m4-gate-fix", "gate-fix", 0), ("q4-gate", "ag/gate", 0),
                        ("q4-gate-fixed", "ag/gate", 1), ("i3-gate", "i3/gate", 0)):
    ends = collections.defaultdict(list)
    for line in lines(f"{log}/log.txt"):
        if m := re.match(r"(\S+ \S+) (\S+): gate exit", line):
            ends[m.group(2)].append(m.group(1))
    for variant, at in ends.items():
        if nth < len(at):
            gates[suite, variant] = at[nth]
grid = {}    # M5's grid: (test, run, tok/s, tokens, peak) -> time; the suite's name was changed after some of the runs
for line in lines("m5/log.txt"):
    if m := re.match(r"(\S+ \S+) \[m5-grid-\S+\] (\S+) run (\d+): exit 0, ([\d.]+) tok/s \((\d+) tokens\).*peak (\d+) MiB", line):
        grid[m.group(2), int(m.group(3)), float(m.group(4)), int(m.group(5)), int(m.group(6))] = m.group(1)
filled, left = collections.Counter(), collections.Counter()
with db:
    for id_, suite, test, run, tps, n_gen, peak, extra in db.execute(
            "SELECT id, suite, test, run, tps, n_gen, peak_mib, extra FROM runs WHERE time IS NULL").fetchall():
        d = json.loads(extra or "{}")
        at, source = d.get("time_logged"), "time_logged"
        if not at and suite.startswith("m5-grid"):
            at, source = grid.get((test, run, tps, n_gen, peak)), "m5/log.txt"
        if not at and suite == "tl-sweep":
            f = H / "tlsweep" / f"{d['variant']}-{test.split('/share')[1]}.json"
            at, source = clock(f) if f.exists() else None, "the end of its gate run"
        if not at:
            at, source = gates.get((suite, d.get("variant"))) or at, "the end of its gate run" if "gate" in suite else source
        if not at:
            left[suite] += 1
            continue
        filled[suite, source] += 1
        if not DRY:
            db.execute("UPDATE runs SET time = ?, extra = ? WHERE id = ?", (at, json.dumps({**d, "time_from": source}), id_))
    zero = db.execute("SELECT count(*) FROM runs WHERE tool = 'agentic.py' AND tps = 0").fetchone()[0]
    if not DRY:
        db.execute("UPDATE runs SET tps = NULL WHERE tool = 'agentic.py' AND tps = 0")
        db.execute("UPDATE runs SET tool = 'claude_tasks.py' WHERE suite = 'q4-d1e3'")
for (suite, source), n in filled.items():
    print(f"time: {suite}: {n} rows from {source}")
print(f"time: still none: {dict(left) or 'no row'}")
print(f"tok/s: {zero} rows of agentic.py had 0 for none")

# 3. runs never recorded
new = collections.defaultdict(list)
Q36, Q4 = "Qwen3.6-35B-A3B-UD-Q4_K_M", "Qwen4-35B-A3B-UD-IQ2_XS"
for path, prefix, tests in (("agentic/agentic.jsonl", "", {"a1", "a2", "a3", "b1", "b2", "d2"}), ("agentic/b1-preserve.jsonl", "-preserve", {"b1"}),
                            ("agentic/preserve.jsonl", "-preserve", {"b2", "f1"}), ("agentic/cc.jsonl", "-cache", {"b2"})):
    seen = collections.Counter()
    for line in lines(path):
        d = json.loads(line)
        if d.get("test") not in tests:
            continue
        name = "-".join(str(d[k]) for k in ("test", "mode", "prompt", "depth") if d.get(k))
        seen[d.get("step")] += 1   # cc.jsonl holds three runs without a number: a step's nth line is run n
        new[f"q36-{d['test']}{prefix}"].append(
            {"time": d.get("time"), "tool": "agentic.py", "test": name, "exit": 0,
             "run": int(d.get("run") or (seen[d.get("step")] if prefix == "-cache" else 1)),
             "tps": d.get("decode_tok_s"), "peak_mib": d.get("vram_over_idle_mib"), "governor": "performance",
             "n_prompt": d.get("prompt_tokens"), "model": Q36, "args": f"--dense-type {d['dense_type']}" if d.get("dense_type") else None, "line": d})
for path in ("agentic/d1e3/d1.jsonl", "agentic/d1e3/e3.jsonl"):
    seen = collections.Counter()   # the lines have no run number: a task's nth line is run n
    for line in lines(path) if (H / path).exists() else []:
        d = json.loads(line)
        seen[d["task"]] += 1
        new["q36-d1e3"].append({"time": d["time"], "tool": "claude_tasks.py", "test": f"{d['set']}-{d['task']}", "run": seen[d["task"]],
                                "exit": 0, "governor": "performance", "model": Q36, "args": "--dense-type q5_k", "line": d})
run = re.compile(r"(\S+ \S+) (\S+) run (\d+): exit (\d+), peak (\d+) MiB(?:, RSS (\d+) MiB)?(?:, tokens vs the card: (\S+))? \| (.*)")
opt = re.compile(r"(\S+ \S+) (\S+) (p5k|p2) rc (\d+) \| (.*)")


def engine_row(at, test, n, code, stats, peak=None, **extra):
    return {"time": at, "tool": "strata-fourgbvram", "test": test, "run": int(n), "exit": int(code), "peak_mib": peak and int(peak),
            "governor": "performance", "model": Q4, "tps": found(r"generated \d+ tokens ([\d.]+) tok/s", stats),
            "n_prompt": found(r"prompt (\d+) tokens", stats, int), "n_gen": found(r"generated (\d+) tokens", stats, int),
            "prompt_tps": found(r"prompt \d+ tokens ([\d.]+) tok/s", stats), "stats": stats, **extra}


for suite, path in (("m5-check", "m5/m5r.txt"), ("m5-long", "m5/m5next.txt"), ("m5-long", "m5/m5long2.txt")):
    for line in lines(path):
        if m := run.match(line):
            at, test, n, code, peak, rss, same, stats = m.groups()
            new[suite].append(engine_row(at, test, n, code, stats, peak, rss_mib=rss and int(rss), same_as_card=same))
for line in lines("m6/opt.txt"):
    if m := opt.match(line):
        at, setting, prompt, code, stats = m.groups()
        new["m6-opt"].append(engine_row(at, f"{prompt}/{setting}", 1, code, stats))
for suite, rows in new.items():
    had = db.execute("SELECT count(*) FROM runs WHERE suite = ?", (suite,)).fetchone()[0]
    print(f"{suite}: {len(rows)} rows, {rows[0]['time']} to {rows[-1]['time']}" + (f"; skipped, it has {had}" if had else ""))
    for r in [] if had or DRY else rows:
        record.store({"suite": suite, **r, "backfilled": DAY})
print("nothing written (--dry)" if DRY else f"{db.execute('SELECT count(*), count(time) FROM runs').fetchone()} rows, with a time")
