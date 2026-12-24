"""busy.py [MODEL] [ROUNDS] - does an answer depend on how busy the machine is?  Qwen4 (q4) or Qwen3.6 (q36) with its draft: the
same greedy requests, tokens and probabilities, with nothing else running and with 20 threads of other work, ROUNDS times (1):
p1-p3 and c3 (128 tokens), and the prompt of 119,960 tokens from its saved session (48).  The engine guesses when its own times
say that a guess pays, so on a busy machine it guesses at other places, and the answer must not show it.  BUILD in the
environment names the engine's folder."""
import os, subprocess, sys
args = sys.argv[1:]
rounds = int(next((a for a in args if a.isdigit()), "1")); which = next((a for a in args if not a.isdigit()), "q4")
W = os.path.expanduser("~/2gbvram")
sys.argv[1:] = ["none"]
exec(open(f"{W}/i4/same.py").read().split("ref, bad = None, 0")[0].replace('sys.argv[1:], args = ["none"], sys.argv[1:]', 'args = [which]'))
where = [f"{W}/m5", f"{W}/m7", f"{W}/prompts"] if which == "q4" else [f"{W}/prompts", f"{W}/m7"]
P = {p: open(next(f for f in (f"{d}/{p}.ids" for d in where) if os.path.exists(f))).read().strip() for p in ("p1", "p2", "p3", "c3")}
P["a120000"] = ids("a120000")
LOAD = "import os\np = os.getppid()\nwhile p > 1 and os.getppid() == p: sum(range(10 ** 6))"   # ends by itself once this script is gone, however it ended
e = Engine(which, build, (), (), f"busy-{which}-{build}")   # holds bench.lock to the end: the load never meets another's timed run
ref, bad, total = {}, 0, 0
guesses = lambda: [l.split("drafts accepted ")[1].split(";")[0] for l in open(e.err) if "drafts accepted" in l][-1]
for r in range(rounds):
    for busy in (False, True):
        load = []
        try:
            for p, prompt_ids in P.items():
                if p == "a120000": e.ask(f"RESTORE {S}/{which}-{p}.sess", "RESTORED")
                if busy and not load: load = [subprocess.Popen([sys.executable, "-c", LOAD]) for _ in range(20)]
                t0 = time.time(); got = ask(e, 48 if p == "a120000" else 128, prompt_ids, "temperature=0 logprobs=5"); t0 = time.time() - t0
                first = ref.setdefault(p, got); total += len(first[0])
                tokens = sum(a != b for a, b in zip(got[0], first[0])) + abs(len(got[0]) - len(first[0])); probs = sum(a != b for a, b in zip(got[1], first[1]))
                bad += tokens + probs
                print(f"{which} {build} round {r + 1} {p} {'busy' if busy else 'quiet'}: {t0:.1f} s, guesses right {guesses()}, tokens that differ {tokens} of {len(first[0])}, probabilities {probs}", flush=True)
        finally:
            for l in load: l.kill()
            for l in load: l.wait()
e.end()
print(f"{which} {build}, quiet and busy, {total} tokens: " + ("every one the same" if not bad else f"{bad} DIFFER"), flush=True)
