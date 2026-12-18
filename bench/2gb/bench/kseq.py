#!/usr/bin/env python3
"""kseq.py TRACE.csv START_OP COUNT: COUNT operations of an nvprof GPU trace in order from START_OP (index from the end
when negative): start gap, duration, grid, short name."""
import csv, sys
path, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with open(path, newline="") as f:
    lines = [ln for ln in f if not ln.startswith("==")]
rd = csv.reader(lines); head = next(rd); next(rd)
ix = {k: i for i, k in enumerate(head)}
rows = []
for r in rd:
    try: s, d = float(r[ix["Start"]]), float(r[ix["Duration"]])
    except (ValueError, IndexError): continue
    rows.append((s, d, r[ix["Name"]], r[ix["Grid X"]], r[ix["Block X"]]))
rows.sort()
if start < 0: start = len(rows) + start
prev = None
for s, d, name, gx, bx in rows[start:start + count]:
    short = name.replace("void ", "").split("(")[0]
    short = short.split("::")[-1][:60]
    gap = s - prev if prev is not None else 0
    print(f"{gap:8.1f} {d:8.1f}  {gx:>5}x{bx:<5} {short}")
    prev = s + d
