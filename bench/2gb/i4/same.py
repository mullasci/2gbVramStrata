"""same.py MODEL [PROMPT] - is an answer at depth a function of its request alone?  From a saved session, in one process a
configuration: 64 greedy tokens with their five likeliest and the probabilities, then an unrelated request, then the same
again.  Configurations: a window's rows together, in halves, the timed choice, without what is copied ahead, and with no
guess at all or none in every third round (STRATA_GUESS_SKIP: the engine guesses when its times say that it pays, so where it
does follows the clock).  Every answer must be the same to the last digit of the probabilities.  BUILD in the environment
names the engine's folder."""
import json, os, sys
sys.argv[1:], args = ["none"], sys.argv[1:]
W = os.path.expanduser("~/2gbvram")
src = open(f"{W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0]
exec(src)
model, prompt = args[0], (args[1:] or ["a120000"])[0]
build = os.environ.get("BUILD", "i4")
def ask(e, n, ids_, opts):
    e.p.stdin.write(f"GEN {n} {opts} {ids_}\n"); e.p.stdin.flush()
    t, lp = [], []
    for line in e.p.stdout:
        k, _, v = line.strip().partition(" ")
        if k == "T": t.append(int(v.split()[0]))
        elif k == "LP": lp.append(v)
        elif k == "DONE": return t, lp
        elif k in ("ERR", "FATAL"): sys.exit(line)
ref, bad = None, 0
CONF = [("the timed choice", []), ("whole", [("STRATA_WAY", "whole")]), ("halves", [("STRATA_WAY", "halves")]),
        ("whole, nothing ahead", [("STRATA_WAY", "whole"), ("STRATA_KV_AHEAD", "0"), ("STRATA_QSA_AHEAD", "0")]),
        ("every token by itself", [("STRATA_GUESS_SKIP", "1")]), ("every third token by itself", [("STRATA_GUESS_SKIP", "3")])]
for name, env in CONF:
    e = Engine(model, build, env, (), f"same-{model}-{name.split()[0]}")
    for turn in (1, 2):
        e.ask(f"RESTORE {S}/{model}-{prompt}.sess", "RESTORED")
        r = ask(e, 64, ids(prompt), "temperature=0 logprobs=5")
        if turn == 1: ask(e, 24, ",".join(ids("a32000").split(",")[3000:4500]), "temperature=0")
        ref = ref or r
        n = next((i for i in range(min(len(r[0]), len(ref[0]))) if r[0][i] != ref[0][i]), min(len(r[0]), len(ref[0])))
        lp = sum(a != b for a, b in zip(r[1], ref[1]))
        bad += n < len(ref[0]) or lp > 0
        print(f"{model} {prompt} {name}, {'first' if turn == 1 else 'after another request'}: the same {n}/{len(ref[0])} tokens, probabilities differ at {lp}/{len(ref[1])}", flush=True)
    e.end()
print(f"{model} {prompt}: " + ("every one the same" if not bad else f"{bad} DIFFER"))
