"""skip.py MODEL PROMPT BUILD - does an answer depend on where the engine guesses?  STRATA_GUESS_SKIP=N leaves every Nth round
without a guess: 40 tokens with their probabilities after a saved session and 240 tokens more, before that chat is parked and
after each of two returns, for N = 0 (guesses in every round), 1, 2 and 3, a process each.  BUILD: a folder of ~/2gbvram."""
import os, sys
args = sys.argv[1:]
W = os.path.expanduser("~/2gbvram")
sys.argv[1:] = ["none"]
exec(open(f"{W}/i4/same.py").read().split("ref, bad = None, 0")[0].replace('sys.argv[1:], args = ["none"], sys.argv[1:]', ""))
build = args[2]
base = ids(prompt).split(","); other = ids("a32000").split(",")
LP = "temperature=0 logprobs=5"; ref = None
import atexit
e = None
atexit.register(lambda: e and e.p.poll() is None and (e.p.kill(), e.p.wait()))
for skip in ("0", "1", "2", "3"):
    e = Engine(model, build, [("STRATA_GUESS_SKIP", skip)], ("--conversation-cache-mib", "4096", "--conversation-cache-slots", "4"), f"skip-{model}-{skip}")
    e.ask(f"RESTORE {S}/{model}-{prompt}.sess", "RESTORED")
    long = base + other[6000:6200] + other[500:540]
    ask(e, 4, ",".join(base + other[6000:6200]), LP)
    got = [ask(e, 40, ",".join(long), LP)]
    for n in range(2):
        ask(e, 30, ",".join(other[2000:2600]), LP)
        got.append(ask(e, 40, ",".join(long), LP))
    g = [l.split("drafts accepted ")[1].split(";")[0] if "drafts accepted" in l else "none" for l in open(e.err) if l.startswith("strata serve: prompt")]
    ref = ref or got
    for n, (a, b) in enumerate(zip(got, ref)):
        d = [i for i in range(len(b[1])) if i >= len(a[1]) or a[1][i] != b[1][i]]
        print(f"{model} {prompt} skip {skip} {'before it was parked' if n == 0 else f'return {n}'}: guesses {g[1 + 2 * n]}, tokens that differ {sum(x != y for x, y in zip(a[0], b[0]))}, probabilities {len(d)}: {d[:14]}", flush=True)
        for i in d[:1]: print(f"    token {i}: {b[1][i][:120]}\n         now: {a[1][i][:120]}", flush=True)
    e.end()
print("skip done", flush=True)
