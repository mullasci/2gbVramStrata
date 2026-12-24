"""turns.py MODEL [PROMPT] - a chat at depth that goes on, is cut and goes on again, in one process a configuration, from a
saved session: greedy answers with probabilities at every turn.  With what is copied ahead and without, a window whole or in
halves, and guesses in every round or in every other one, every turn's answer must be the same to the last digit.  Between the last two turns comes a short other chat: the
long one is parked in RAM meanwhile, as behind the server (--conversation-cache-mib).  With PROMPT a32000 it is then done once
more without that cache, so that the last turn reads all of the long chat again, with what is copied ahead and without.
BUILD in the environment names the engine's folder."""
import os, sys
args = sys.argv[1:]
W = os.path.expanduser("~/2gbvram")
sys.argv[1:] = ["none"]
exec(open(f"{W}/i4/same.py").read().split("ref, bad = None, 0")[0].replace('sys.argv[1:], args = ["none"], sys.argv[1:]', ""))
base = ids(prompt).split(","); other = ids("a32000").split(",")
LP = "temperature=0 logprobs=5"
OFF = [("STRATA_WAY", "whole"), ("STRATA_KV_AHEAD", "0"), ("STRATA_QSA_AHEAD", "0")]
PARK = ("--conversation-cache-mib", "4096", "--conversation-cache-slots", "4")
CONF = {"parked": [("the timed choice", []), ("halves", [("STRATA_WAY", "halves")]), ("whole", [("STRATA_WAY", "whole")]), ("whole, nothing ahead", OFF),
                   ("every other token by itself", [("STRATA_GUESS_SKIP", "2")])],
        "read again": [("the timed choice", []), ("whole, nothing ahead", OFF)]}      # a prompt's batches have no halves
for mode in ("parked", "read again")[:2 if prompt == "a32000" else 1]:
    ref, bad = None, 0
    for name, env in CONF[mode]:
        t0 = time.time()
        e = Engine(model, build, env, PARK if mode == "parked" else (), f"turns-{model}-{prompt}-{mode.split()[0]}-{name.replace(',', '').replace(' ', '-')}")
        e.ask(f"RESTORE {S}/{model}-{prompt}.sess", "RESTORED")
        got = []
        def turn(tokens, n):
            got.append(ask(e, n, ",".join(map(str, tokens)), LP)); return got[-1][0]
        a = turn(base, 40)                                                     # the session's own answer
        chat = base + [str(t) for t in a[:25]] + other[6000:6300]              # cut inside the answer, a turn of 300 tokens
        b = turn(chat, 40)
        chat += [str(t) for t in b] + other[7000:7009]                         # a few tokens: no prompt batch
        c = turn(chat, 40)
        turn(base[:-900] + other[9000:9700], 40)                               # back before the prompt's end, then 700 others
        c = turn(chat + [str(t) for t in c] + other[8000:8100], 40)            # and to the first line of the chat again
        turn(other[2000:2600], 30)                                             # a short chat in between, all of it on the card
        turn(chat + other[500:540], 40)                                        # and the long one again
        if ref is None: ref = got
        d = [sum(x != y for x, y in zip(g[0], r[0])) + (len(g[0]) != len(r[0])) for g, r in zip(got, ref)]
        p = [sum(x != y for x, y in zip(g[1], r[1])) for g, r in zip(got, ref)]
        bad += any(d) or any(p)
        print(f"{model} {prompt} {mode}, {name}: tokens that differ, a turn: {d}, probabilities: {p}, {time.time() - t0:.0f} s", flush=True)
        e.end()
    print(f"{model} {prompt} {mode}, {len(ref)} turns: " + ("every one the same" if not bad else f"{bad} DIFFER"), flush=True)
