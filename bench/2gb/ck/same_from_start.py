"""same_from_start.py MODEL [BUILD] - is an answer the same from the checkpoint where a system prompt ends as from its first token?
MODEL q36 or q4 (i4/sess.py's names).  One engine process, the GEN lines as the server writes them (turn_at, message_at and
start_at name the places, serve/server.py): a prompt of 6,000 tokens and a question; the same start with another question, which
goes on from the start's end; an unrelated prompt, which takes the engine; and that other question again, read from its first
token.  Then a chat of twelve turns on that start, its last message exchanged, and a third question, both ways again.  Every
answer is 64 greedy tokens with their five likeliest; each pair must be the same to the last digit of the probabilities."""
import os, random, sys
model, build = sys.argv[1], (sys.argv[2:] or ["ck"])[0]; sys.argv = ["sess.py", "none"]; W = os.path.expanduser("~/2gbvram"); g = {}
exec(open(f"{W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0], g); g["D"] = f"{W}/ck"
A = [int(x) for x in g["ids"]("a32000").split(",")]; OPEN = A[0]; S = 6000   # a coding agent's prompt; <|im_start|>
start, head = A[:S], A[max(i for i, t in enumerate(A) if t == OPEN):]; end = A[A.index(OPEN, 1) - 2:A.index(OPEN, 1)]   # the turn's end: <|im_end|> and a line break
text = lambda at, n: [t for t in A[at:at + n] if t != OPEN]
e = g["Engine"](model, build, log=f"same-{model}"); bad = 0


def ask(prompt, message, n=64):
    e.p.stdin.write(f"GEN {n} temperature=0 logprobs=5 turn_at={len(prompt) - len(head)} message_at={message} start_at={S} {','.join(map(str, prompt))}\n"); e.p.stdin.flush()
    r = {"t": [], "lp": [], "reused": None, "ms": 0}
    for line in e.p.stdout:
        k, _, v = line.strip().partition(" ")
        if k == "T": r["t"].append(int(v.split()[0]))
        elif k == "LP": r["lp"].append(v)
        elif k == "REUSED": r["reused"] = int(v)
        elif k == "DONE": r["ms"] = float(v.split()[2]); return r
        elif k in ("ERR", "FATAL"): sys.exit(line)


def say(what, ok, more=""):
    global bad
    bad += not ok; print(f"{model} {what}: {'yes' if ok else 'NO'}{more}", flush=True)


def question(k, n): return start + [OPEN] + text(9000 + 1000 * k, n) + end + head
def other(): ask(A[20000:21500] + head, 1, 1)   # nothing in common with the start


def both_ways(name, prompt):
    near = ask(prompt, S); say(f"{name} goes on from the start's end", near["reused"] == S, f" ({near['reused']:,} of {len(prompt):,} tokens kept, {near['ms'] / 1000:.2f} s)")
    other(); far = ask(prompt, S)
    say(f"{name} read from its first token", far["reused"] == 0, f" ({far['ms'] / 1000:.1f} s)")
    say(f"{name}: the same tokens and probabilities", near["t"] == far["t"] and near["lp"] == far["lp"] and len(near["lp"]) == len(near["t"]) > 0, f" ({len(near['t'])} tokens)")
    return near


ask(question(0, 40), S, 8)
r = both_ways("another question", question(1, 60)); chat = question(1, 60); rng = random.Random(3)
for turn in range(12):
    before = len(chat) + len(r["t"]) - 1   # the reply's last token is shown and never read
    chat = chat + r["t"] + end; message = len(chat); chat += [OPEN] + text(12000 + 500 * turn, rng.randint(60, 500)) + end + head
    r = ask(chat, message, 24)
    if r["reused"] != before: say(f"turn {turn + 1} goes on from the reply", False, f" ({r['reused']:,}, not {before:,})")
r = ask(chat[:message] + [OPEN] + text(19000, 50) + end + head, message, 8)
say("another last message goes on from the reply before it", 0 <= message - r["reused"] <= 32, f" ({r['reused']:,} of {message:,} tokens before it kept)")
both_ways("a new chat after twelve turns", question(2, 45))
print(f"{model}: peak {e.end()} MiB; " + ("all as it should be" if not bad else f"{bad} WRONG")); sys.exit(bool(bad))
