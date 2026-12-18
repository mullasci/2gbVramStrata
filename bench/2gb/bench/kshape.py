#!/usr/bin/env python3
"""kshape.py TRACE.csv SPAN: per kernel, grouped by grid x block and rounded duration bucket."""
import csv, sys
from collections import defaultdict
path, span = sys.argv[1], float(sys.argv[2])
pat = sys.argv[3:] 
with open(path, newline="") as f:
    lines = [ln for ln in f if not ln.startswith("==")]
rd = csv.reader(lines); head = next(rd); next(rd)
ix = {k: i for i, k in enumerate(head)}
rows = []
for r in rd:
    try: s, d = float(r[ix["Start"]]), float(r[ix["Duration"]])
    except (ValueError, IndexError): continue
    rows.append((s, d, r[ix["Name"]], r[ix["Grid X"]], r[ix["Grid Y"]], r[ix["Block X"]], r[ix["Block Y"]],
                 r[ix.get("Registers Per Thread", 0)] if "Registers Per Thread" in ix else "", r[ix["Static SMem"]] if "Static SMem" in ix else ""))
end = max(s + d for s, d, *_ in rows); lo = end - span * 1e6
g = defaultdict(list)
for s, d, name, gx, gy, bx, by, reg, sm in rows:
    if s < lo: continue
    short = name.replace("void ", "").split("(")[0]
    short = short.split("::")[-1] if "::" in short else short
    if pat and not any(p in name for p in pat): continue
    g[(short[:70], gx, gy, bx, by, reg)].append(d)
for k, v in sorted(g.items(), key=lambda kv: -sum(kv[1]))[:60]:
    v.sort()
    print(f"{sum(v)/1e3:7.1f} ms {len(v):6d} x  med {v[len(v)//2]:7.1f} us  p10 {v[len(v)//10]:7.1f} p90 {v[int(len(v)*.9)]:7.1f}  grid {k[1]}x{k[2]} block {k[3]}x{k[4]} reg {k[5]}  {k[0]}")
