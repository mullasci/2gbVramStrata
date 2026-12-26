"""diag2.py BUILD - Qwen4: what makes an answer that goes on from a checkpoint part from the one read from the first token?  The same two prompts with the
guesses where the clock puts them, never, and in no third round; without the draft; without the head's ring.  Within an engine: near (from the start's end) and
far (from the first token); between engines: far and far."""
import os, sys
build = sys.argv[1]; sys.argv = ["sess.py", "none"]; W = os.path.expanduser("~/2gbvram"); g = {}
exec(open(f"{W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0], g); g["D"] = f"{W}/ck/diag"
A = [int(x) for x in g["ids"]("a32000").split(",")]; OPEN = A[0]; head = A[max(i for i, t in enumerate(A) if t == OPEN):]; text = lambda at, n: [t for t in A[at:at + n] if t != OPEN]


def ask(e, prompt, keys, n=32):
    e.p.stdin.write(f"GEN {n} temperature=0 logprobs=5 {keys} {','.join(map(str, prompt))}\n"); e.p.stdin.flush(); r = {"t": [], "lp": [], "reused": None, "done": ""}
    for line in e.p.stdout:
        k, _, v = line.strip().partition(" ")
        if k == "T": r["t"].append(int(v.split()[0]))
        elif k == "LP": r["lp"].append(v)
        elif k == "REUSED": r["reused"] = int(v)
        elif k == "DONE": r["done"] = v; return r
        elif k in ("ERR", "FATAL"): sys.exit(line)


top = lambda s: float(s.split()[1].split(":")[1])
def compare(name, a, b):
    n = min(len(a["lp"]), len(b["lp"])); bad = [i for i in range(n) if a["lp"][i] != b["lp"][i]]
    print(f"{name}: " + ("the same" if not bad and a["t"] == b["t"] else f"different at {bad}, by {max(abs(top(a['lp'][i]) - top(b['lp'][i])) for i in bad):.1e} at most, tokens {'the same' if a['t'] == b['t'] else 'OTHER'}"), f"| guesses {a['done'].split()[5:7]} {b['done'].split()[5:7]}", flush=True)


ENGINES = {"timed": ((), ()), "no guess": ((("STRATA_GUESS_SKIP", "1"),), ()), "no guess in a third": ((("STRATA_GUESS_SKIP", "3"),), ()), "no draft": ((), ("--no-draft",)), "no ring": ((), ("--head-ring", "0"))}; FAR = {}
for name, (env, args) in ENGINES.items():
    e = g["Engine"]("q4", build, env, args, log="diag2-" + name.replace(" ", "-"))
    for S in (2560, 6000):
        q = lambda k, n: A[:S] + [OPEN] + text(9000 + 1000 * k, n) + head; keys = lambda p: f"turn_at={len(p) - len(head)} message_at={S} start_at={S}"; p1, p2 = q(0, 40), q(1, 60)
        ask(e, p1, keys(p1), 4); near = ask(e, p2, keys(p2)); near2 = ask(e, p1, keys(p1), 4) and ask(e, p2, keys(p2)); ask(e, A[20000:20600] + head, "turn_at=1", 1); far = ask(e, p2, keys(p2)); FAR[name, S] = far
        compare(f"{name}, start of {S}: near and far (kept {near['reused']} / {far['reused']})", near, far); compare(f"{name}, start of {S}: near twice", near, near2)
        if name in ("no guess", "no guess in a third"): compare(f"start of {S}: far, timed and {name}", FAR["timed", S], far)
    e.end()
