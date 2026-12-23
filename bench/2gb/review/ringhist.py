#!/usr/bin/env python3
"""ringhist.py TAG [ENGINE-ARGS...] - does a request's answer depend on what the engine handled before it?  Qwen4 with
its draft, one engine process: p1-p3 greedy and p3 with four seeds, an unrelated 1,500-token prompt, and the seven again.
Prints how far each pair's tokens and probabilities are the same; the answers go to rf/check/hist-TAG.json.  BUILD names
the folder of the engine's build (rf).  Holds bench.lock while it runs."""
import fcntl, json, os, subprocess, sys, time
W = os.path.expanduser("~/2gbvram"); D = f"{W}/rf/check"; os.makedirs(D, exist_ok=True)
tag, extra = sys.argv[1], sys.argv[2:]
lock = open(f"{W}/bench.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX)
def ids(p, n=None):
    v = open(p).read().replace(",", " ").split(); return ",".join(v[:n])
X = {p: ids(f"{W}/prompts/{p}.ids") for p in ("p1", "p2", "p3")}
Y = ids(f"{W}/m5/long/n32000.ids", 1500)
t0 = time.time()
e = subprocess.Popen([f"{W}/{os.environ.get('BUILD', 'rf')}/build/strata-fourgbvram", "--model",
                      f"{W}/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", "--serve", "--max-context", "8192",
                      "--threads", "10", *extra], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=open(f"{D}/hist-{tag}.err", "w"), text=True, bufsize=1)
for line in e.stdout:
    if line.startswith("READY"): break
print(f"{tag}: ready after {time.time() - t0:.0f} s", flush=True)
def gen(n, opts, prompt):
    e.stdin.write(f"GEN {n} {opts} {prompt}\n"); e.stdin.flush()
    r = {"reused": 0, "t": [], "lp": []}
    for line in e.stdout:
        k, _, v = line.strip().partition(" ")
        if k == "T": r["t"].append(int(v.split()[0]))
        elif k == "LP": r["lp"].append(v)
        elif k == "REUSED": r["reused"] = int(v)
        elif k in ("DONE", "ERR"): r["end"] = line.strip(); break
    return r
out = {}
def ask(name, *a):
    out[name] = gen(*a); print(f"{tag}: {name}: reused {out[name]['reused']}, {len(out[name]['t'])} tokens, {out[name]['end'][:90]}", flush=True)
G = "temperature=0 logprobs=5"
S = "temperature=1.0 top_k=20 top_p=0.95 seed={} logprobs=5"
for ps in (1, 2):
    for p in X: ask(f"{p}-greedy-{ps}", 64, G, X[p])
    for s in (1, 2, 3, 4): ask(f"p3-seed{s}-{ps}", 64, S.format(s), X["p3"])
    if ps == 1: ask("other", 1, G, Y)
json.dump(out, open(f"{D}/hist-{tag}.json", "w"))
e.stdin.write("QUIT\n"); e.stdin.close()
try: e.wait(20)
except subprocess.TimeoutExpired: e.kill(); e.wait()
for name in [k[:-2] for k in out if k.endswith("-1")]:
    a, b = out[f"{name}-1"], out[f"{name}-2"]
    n = min(len(a["t"]), len(b["t"])); same = next((i for i in range(n) if a["t"][i] != b["t"][i]), n)
    lp = lambda r, i: float(r["lp"][i].split()[0])
    m = min(same, len(a["lp"]), len(b["lp"]))
    d = [abs(lp(a, i) - lp(b, i)) for i in range(m)]
    print(f"{tag}: {name:12s} the same {same}/{n} tokens; logprob differs at {sum(x > 0 for x in d)}/{m}, max {max(d, default=0):.6f}")
print(f"{tag}: {time.time() - t0:.0f} s")
