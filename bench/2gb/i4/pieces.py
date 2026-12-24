"""pieces.py DB - the pieces of two attention phases of a profile (nsys, exported to sqlite): the time of each one's score,
softmax and value launches and the wait before it"""
import sqlite3, sys
c = sqlite3.connect(sys.argv[1])
cols = [r[1] for r in c.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
K = c.execute("select start, end, s.value, gridX, gridY, gridZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName order by start").fetchall()
A = ("attn_score", "attn_softmax", "attn_value", "merge_attn")
ph, cur = [], None
for r in K:
    if r[2].startswith(A): cur = (cur or []) + [r]
    elif cur is not None: ph.append(cur); cur = None
ph = [p for p in ph if len(p) > 8]
for w in (-6, -4):
    p = ph[w]; pieces, one = [], []
    for r in p:
        if r[2].startswith("attn_score") and one: pieces.append(one); one = []
        one.append(r)
    pieces.append(one)
    print("phase", w, len(pieces), "pieces: score / softmax / value us, the wait before the piece, score's grid, value's grid")
    prev = None
    for i, x in enumerate(pieces):
        d = [(r[1] - r[0]) / 1e3 for r in x[:3]]
        print("  %2d  %4.0f %4.0f %4.0f   wait %4.0f   %s %s" % (i, *d, 0 if prev is None else (x[0][0] - prev) / 1e3, x[0][3:6], x[2][3:6]))
        prev = x[-1][1]
