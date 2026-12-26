"""diag.py BUILD CASE... - Qwen4: where does an answer that goes on from a checkpoint part from the one read from the first token?"""
import math, os, sys
build, cases = sys.argv[1], sys.argv[2:]; sys.argv = ["sess.py", "none"]; W = os.path.expanduser("~/2gbvram"); g = {}
exec(open(f"{W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0], g); g["D"] = f"{W}/ck/diag"
A = [int(x) for x in g["ids"]("a32000").split(",")]; OPEN = A[0]; head = A[max(i for i, t in enumerate(A) if t == OPEN):]
text = lambda at, n: [t for t in A[at:at + n] if t != OPEN]


def ask(e, prompt, keys, n=24):
    e.p.stdin.write(f"GEN {n} temperature=0 logprobs=5 {keys} {','.join(map(str, prompt))}\n"); e.p.stdin.flush(); r = {"t": [], "lp": [], "reused": None, "ms": 0}
    for line in e.p.stdout:
        k, _, v = line.strip().partition(" ")
        if k == "T": r["t"].append(int(v.split()[0]))
        elif k == "LP": r["lp"].append(v)
        elif k == "REUSED": r["reused"] = int(v)
        elif k == "DONE": r["ms"] = float(v.split()[2]); return r
        elif k in ("ERR", "FATAL"): sys.exit(line)


def compare(name, a, b):
    n = min(len(a["lp"]), len(b["lp"])); bad = [i for i in range(n) if a["lp"][i] != b["lp"][i]]
    first = lambda s: float(s.split()[1].split(":")[1])   # the likeliest token's log-probability
    d = max([abs(first(a["lp"][i]) - first(b["lp"][i])) for i in bad] or [0])
    print(f"{name}: kept {a['reused']} / {b['reused']}; {'THE SAME' if not bad and a['t'] == b['t'] else f'different at {len(bad)} of {n} tokens, first at {bad[0] if bad else None}, by {d:.2e} at most'}", flush=True)
    if bad: print("    ", a["lp"][bad[0]][:150], "\n    ", b["lp"][bad[0]][:150], flush=True)


CASES = {"plain": ((), ()), "ring0": ((), ("--head-ring", "0")), "nodraft": ((), ("--no-draft",)), "nokey": ((("STRATA_QSA_AHEAD", "0"),), ()), "dense": ((("STRATA_QSA", "0"),), ()), "kv0": ((), ("--kv-resident", "0"))}
for case in cases:
    env, args = CASES[case]; e = g["Engine"]("q4", build, env, args, log=f"diag-{case}")
    for S in ((2600, 2560) if case == "plain" else (2600,)):
        q = lambda k, n: A[:S] + [OPEN] + text(9000 + 1000 * k, n) + head
        keys = lambda p: f"turn_at={len(p) - len(head)} message_at={S} start_at={S}"
        other = lambda: ask(e, A[20000:20600] + head, "turn_at=1", 1)
        p1, p2 = q(0, 40), q(1, 60)
        ask(e, p1, keys(p1), 4); near = ask(e, p2, keys(p2)); again = ask(e, p2, keys(p2)); other(); far = ask(e, p2, keys(p2)); other(); far2 = ask(e, p2, keys(p2))
        compare(f"{case}, start of {S}: read from the first token twice", far, far2); compare(f"{case}, start of {S}: from the start's end, and from the first token", near, far)
        compare(f"{case}, start of {S}: asked again at once (its last token read), and from the first token", again, far)
        if case == "plain":   # the checkpoints there were before: every 2,048 tokens
            other(); old = lambda p: f"turn_at={len(p) - len(head)}"; ask(e, p1, old(p1), 4); near = ask(e, p2, old(p2)); other(); far = ask(e, p2, old(p2)); compare(f"{case}, start of {S}, no new places: from the checkpoint at 2,048, and from the first token", near, far)
    print(f"{case}: peak {e.end()} MiB", flush=True)
