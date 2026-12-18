"""cmp_ans.py DB SUITE TEST [REF_SUITE REF_TEST ...] - each run of SUITE/TEST: decode tok/s, the guesses, and its answer
against the first run of each reference (equal, or the first token that differs and the lengths)."""
import json
import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])


def runs(s, t):
    out = []
    for tps, extra, ex in db.execute("SELECT tps, extra, exit FROM runs WHERE suite=? AND test=? ORDER BY run, id", (s, t)):
        d = json.loads(extra or "{}")
        d["tps"] = tps
        d["exit"] = ex
        out.append(d)
    return out


def toks(d):
    v = d.get("out_tokens")
    return v if isinstance(v, list) else [int(x) for x in str(v or "").replace(",", " ").split()]


def cmp(a, b):
    ta, tb = toks(a), toks(b)
    if ta == tb:
        return f"equal ({len(ta)})"
    i = next((k for k in range(min(len(ta), len(tb))) if ta[k] != tb[k]), min(len(ta), len(tb)))
    return f"differs at token {i} ({len(ta)} vs {len(tb)})"


s, t = sys.argv[2], sys.argv[3]
refs = [(sys.argv[i], sys.argv[i + 1]) for i in range(4, len(sys.argv) - 1, 2)]
for r in runs(s, t):
    line = (f"{s} {t}: exit {r['exit']} decode {r['tps']} tok/s, guessed {r.get('guessed_right')}/{r.get('guessed')}, "
            f"CPU experts {r.get('cpu_experts_ms')} ms, card wait {r.get('router_wait_ms')} ms")
    for rs, rt in refs:
        ref = runs(rs, rt)
        line += f"; vs {rs} {rt}: " + (cmp(r, ref[0]) if ref else "none")
    print(line)
