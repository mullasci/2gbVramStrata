"""start1.py SPEC ... - the first pair of ck/same_from_start.py with Qwen4 (a question on a system prompt of 6,000 tokens after another one: from
the checkpoint, and from its first token), for several engines; prints where tokens and probabilities differ.
NEAR=1 in the environment: only the answer from the checkpoint, set against the first SPEC's, a minute and a quarter each.
SPEC: BUILD[,ENV=VALUE ...][,ENGINE-ARG ...], as u5,--window,2   One process each, about two and a half minutes."""
import os, sys
SPEC = sys.argv[1:]; sys.argv = ["sess.py", "none"]; W = os.path.expanduser("~/2gbvram"); g = {}
exec(open(f"{W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0], g); g["D"] = f"{W}/up"
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../ck/same_from_start.py") if "bench/2gb/up" in os.path.abspath(__file__) else f"{W}/up/wsrc/bench/2gb/ck/same_from_start.py").read()
exec(src[src.index("A = [int(x)"):src.index("e = g[")]); exec(src[src.index("def ask("):src.index("def say(")]); exec(src[src.index("def question("):src.index("def both_ways(")])
first = None
for s in SPEC:
    b, *more = s.split(","); env = [tuple(x.split("=", 1)) for x in more if x[0] != "-" and "=" in x]; args = [x for x in more if x[0] == "-" or "=" not in x]
    e = g["Engine"]("q4", b, env, args, log="start1-" + s.replace("/", "_")); q = question(1, 60)
    ask(question(0, 40), S, 8); r = {"near": ask(q, S)}
    if os.environ.get("NEAR"):
        first = first or r["near"]; d = [i for i, (a, c) in enumerate(zip(r["near"]["lp"], first["lp"])) if a != c]
        print(s, "| near: tokens", "the same" if r["near"]["t"] == first["t"] else "DIFFER", "| probabilities differ at", d[:6], len(d), flush=True); e.end(); continue
    other(); r["far"] = ask(q, S); r["near again"] = ask(q, S); other(); r["far again"] = ask(q, S)
    f = r["far"]
    print(s, "|", "; ".join(f"{k}: reused {x['reused']}, tokens differ from {next((i for i, (a, c) in enumerate(zip(x['t'], f['t'])) if a != c), '-')}, probabilities at "
          f"{[i for i, (a, c) in enumerate(zip(x['lp'], f['lp'])) if a != c][:6]}" for k, x in r.items()), flush=True)
    d = next((i for i, (a, c) in enumerate(zip(r["near"]["lp"], f["lp"])) if a != c), None)
    if d is not None: print("   near", r["near"]["lp"][d][:170], "\n   far ", f["lp"][d][:170], flush=True)
    e.end()
