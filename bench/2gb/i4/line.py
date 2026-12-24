"""line.py REP [WINDOWS] - the card's timeline of a profile's last windows: each attention phase (the first attn_score to the last
attn_value/merge of a layer) with the card's busy time and the bus's inside it, and what lies between the phases"""
import os, sqlite3, subprocess, sys
rep = sys.argv[1]; db = rep.rsplit(".", 1)[0] + ".sqlite"
if not os.path.exists(db): subprocess.run(["nsys", "export", "--type=sqlite", "-o", db, rep], check=True, capture_output=True)
c = sqlite3.connect(db)
K = c.execute("select start, end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName order by start").fetchall()
C = c.execute("select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind = 1 order by start").fetchall()
A = ("attn_score", "attn_softmax", "attn_value", "merge_attn")
phases, cur = [], None
for s, e, n in K:
    a = n.startswith(A)
    if a:
        if cur is None: cur = [s, e, e - s, 1]
        else: cur[1] = max(cur[1], e); cur[2] += e - s; cur[3] += 1
    elif cur is not None: phases.append(cur); cur = None
if cur: phases.append(cur)
phases = [p for p in phases if p[3] > 8]   # streamed layers
def busy(iv, a, b): return sum(max(0, min(e, b) - max(s, a)) for s, e, *_ in iv)
last = phases[-24:]
print("attention phase: ms from the one before's end | its length, the card busy, the bus busy | the bus busy before it")
prev = last[0][1]
tot = [0, 0, 0, 0, 0]
for p in last[1:]:
    gap = (p[0] - prev) / 1e6; L = (p[1] - p[0]) / 1e6
    kb, cb, cg, kg = busy(K, p[0], p[1]) / 1e6, busy(C, p[0], p[1]) / 1e6, busy(C, prev, p[0]) / 1e6, busy(K, prev, p[0]) / 1e6
    print(f"  {gap:6.2f} (card {kg:5.2f}) | {L:6.2f}  card {kb:6.2f}  bus {cb:6.2f} | {cg:5.2f}")
    for i, v in enumerate((gap, L, kb, cb, cg)): tot[i] += v
    prev = p[1]
n = len(last) - 1
print("mean: gap %.2f, phase %.2f, card %.2f, bus %.2f, bus in the gap %.2f" % tuple(v / n for v in tot))
