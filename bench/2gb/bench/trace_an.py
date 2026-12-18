#!/usr/bin/env python3
"""trace_an.py TRACE.csv DECODE_SECONDS [TOKENS]: the card's time in the last DECODE_SECONDS of an nvprof GPU trace.

Busy time (kernels, copies), idle, kernels by total time, gaps between consecutive operations."""
import csv
import sys
from collections import defaultdict

path, span = sys.argv[1], float(sys.argv[2])
tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 0
rows = []
with open(path, newline="") as f:
    lines = [ln for ln in f if not ln.startswith("==")]
rd = csv.reader(lines)
head = next(rd)
next(rd)  # units
ix = {k: i for i, k in enumerate(head)}
for r in rd:
    try:
        s, d = float(r[ix["Start"]]), float(r[ix["Duration"]])
    except (ValueError, IndexError):
        continue
    name = r[ix["Name"]]
    size = r[ix["Size"]]
    rows.append((s, d, name, size, r[ix["Stream"]], r[ix["Grid X"]], r[ix["Block X"]]))
rows.sort()
end = max(s + d for s, d, *_ in rows)
lo = end - span * 1e6
win = [r for r in rows if r[0] >= lo]
busy = defaultdict(float)
count = defaultdict(int)
for s, d, name, size, st, gx, bx in win:
    short = name.split("(")[0].replace("void ", "")[:90]
    if name.startswith("[CUDA"):
        short = name
    busy[short] += d
    count[short] += 1
# union of busy intervals
tot_busy = 0.0
cur_s, cur_e = None, None
gaps = []
for s, d, *_ in win:
    e = s + d
    if cur_e is None:
        cur_s, cur_e = s, e
    elif s > cur_e:
        tot_busy += cur_e - cur_s
        gaps.append(s - cur_e)
        cur_s, cur_e = s, e
    else:
        cur_e = max(cur_e, e)
tot_busy += cur_e - cur_s
wall = end - win[0][0]
print(f"window {wall/1e3:.1f} ms, {len(win)} operations, busy {tot_busy/1e3:.1f} ms ({100*tot_busy/wall:.1f}%), "
      f"idle {(wall-tot_busy)/1e3:.1f} ms")
if tokens:
    print(f"a token: {wall/1e3/tokens:.2f} ms wall, {tot_busy/1e3/tokens:.2f} ms busy, {len(win)/tokens:.0f} operations")
gaps.sort()
if gaps:
    n = len(gaps)
    print(f"gaps: {n}, median {gaps[n//2]:.1f} us, p90 {gaps[int(n*.9)]:.1f} us, p99 {gaps[int(n*.99)]:.1f} us, "
          f"sum {sum(gaps)/1e3:.1f} ms; under 10 us sum {sum(g for g in gaps if g < 10)/1e3:.1f} ms, "
          f"10-100 us {sum(g for g in gaps if 10 <= g < 100)/1e3:.1f} ms, over 100 us {sum(g for g in gaps if g >= 100)/1e3:.1f} ms")
print(f"{'ms':>8} {'%busy':>6} {'count':>7} {'us each':>8}  kernel")
for k, v in sorted(busy.items(), key=lambda kv: -kv[1])[:40]:
    print(f"{v/1e3:8.1f} {100*v/tot_busy:6.1f} {count[k]:7d} {v/count[k]:8.1f}  {k}")
small = sum(v for k, v in busy.items() if v / count[k] < 10)
nsmall = sum(count[k] for k, v in busy.items() if v / count[k] < 10)
print(f"kernels under 10 us each: {nsmall} launches, {small/1e3:.1f} ms")
