"""own.py [BUILD] - Qwen3.6 at 119,960 tokens, the prompt's last 56,472 read by BUILD itself (i4r) with its draft, going on from the
session of 63,960 tokens, whose rows are the same bits in both builds (sesscmp.py): is its answer the one without the draft, which
that build read too?  Saves the session as q36r-a120000, to compare its rows with q36n-a120000's."""
import json, os, sys
args = sys.argv[1:]
W = os.path.expanduser("~/2gbvram")
sys.argv[1:] = ["none"]
exec(open(f"{W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0])
build = (args or ["i4r"])[0]
e = Engine("q36", build, (), (), "own-q36")
e.ask(f"RESTORE {S}/q36-a64000.sess", "RESTORED")
r = e.gen(1, "a120000")
say(f"q36 a120000 with {build}: {r['prompt']} tokens, {r['reused']} of them kept, read in {r['prompt_ms'] / 1000:.0f} s, others {r['others']}")
e.ask(f"SAVE {S}/q36r-a120000.sess", "SAVED")
r = e.gen(256, "a120000"); e.end()
for name in ("q36n", "q36"):
    want = json.load(open(f"{S}/{name}-a120000.json"))["tokens"]; m = min(len(want), len(r["tokens"]))
    same = next((i for i in range(m) if want[i] != r["tokens"][i]), m)
    say(f"its answer, {r['right']} of {r['guessed']} guesses right, {r['tps']} tok/s: the same first {same} of {m} tokens as {name}'s ({'without the draft, read by i4r' if name == 'q36n' else 'with it, read by the build before'})")
