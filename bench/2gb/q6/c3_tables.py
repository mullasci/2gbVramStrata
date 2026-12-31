#!/usr/bin/env python3
"""c3_tables.py [FOLDER] [TOKENIZER-FOLDER] - c3.sh's result: what llama.cpp and the engine write after c3.ids and after c3own.ids (the same prompt without
its last line break), and where llama.cpp would have gone on with another word than the engine's answer to c3.ids has: that word's probability in
llama.cpp, the likeliest one's, and what the engine itself, without its draft, has as the likeliest (its logits)."""
import json, os, re, sys
D = (sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/2gbvram/q6/c3")) + "/"; T = (sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/2gbvram/tok/qwen4/tokenizer")) + "/"
vocab = json.load(open(T + "vocab.json")); vocab = {i: s for s, i in vocab.items()} if isinstance(vocab, dict) else dict(enumerate(vocab)); vocab[248046] = "<|im_end|>"
keep = [*range(33, 127), *range(161, 173), *range(174, 256)]; rest = [b for b in range(256) if b not in keep]; byte = {chr(b): b for b in keep} | {chr(256 + k): b for k, b in enumerate(rest)}
text = lambda ids: b"".join(bytes(byte.get(c, 63) for c in str(vocab.get(i, "?"))) for i in ids).decode("utf-8", "replace")
ids = lambda p: [int(x) for x in re.findall(r"\d+", open(p).read())]; show = lambda i: "`" + text([i]).replace("\n", "⏎").replace("`", "ˋ") + "`"
NAMES = {"q4km": "UD-Q4_K_M", "xl": "UD-Q3_K_XL", "iq2": "UD-IQ2_XS"}
def engine(key):   # the engine's five likeliest after each token, by the number of the token they are the choice for
    e = {}
    for l in open(f"{D}{key}.engine") if os.path.exists(f"{D}{key}.engine") else ():
        if a := re.match(r"(prompt|decode (\d+)): (.*)", l): e[0 if a[1] == "prompt" else int(a[2]) + 1] = [(int(x), float(y)) for x, y in re.findall(r"(\d+)\((-?[\d.]+)\)", a[3])]
    return e
for m in ("q4km", "xl"):
    rows = {}
    for l in open(f"{D}{m}.tsv") if os.path.exists(f"{D}{m}.tsv") else ():
        prompt, who, i, t, p, b, q = l.split("\t"); rows.setdefault((prompt, who), []).append((int(t), float(p), int(b), float(q)))
    for (prompt, who), r in rows.items():
        own = who == "own"; key = f"{m}-llama" if own else who; eng = engine(key) if prompt == "c3" else {}
        print(f"\n### {NAMES[m]}, {prompt}: {'llama.cpp writes' if own else 'the engine wrote' + (', with --dense-q6-mib 62' if who.endswith('-q6') else '')} ({len(r)} tokens)\n\n{text([x[0] for x in r])}\n")
        print("llama.cpp's probability of the first ten words:", " ".join(f"{x[1]:.2f}" for x in r[:10]), "| of the least likely one:", f"{min(x[1] for x in r):.3f}")
        if not eng: continue
        a = [i for i, x in enumerate(r) if x[2] != x[0]]; e = [i for i, x in enumerate(r) if i in eng and eng[i][0][0] != x[0]]
        print(f"another word is the likeliest in llama.cpp at {len(a)} of {len(r)} places, in the engine without its draft at {len(e)}")
        print("\n| Word | In the answer | Its probability in llama.cpp | llama.cpp's likeliest | Its probability | The engine's likeliest without its draft |\n|---:|---|---:|---|---:|---|")
        for i in sorted({*a, *e})[:14]:
            t, p, b, q = r[i]; x = eng.get(i, []); mine = dict(x).get(t)
            print(f"| {i + 1} | {show(t)} | {p:.3f} | {show(b)} | {q:.3f} | {'–' if not x else show(x[0][0]) + ('' if x[0][0] == t else f', {x[0][1] - mine:.2f} over the word' if mine is not None else ', the word is not among its five')} |")
for k in ("iq2", "xl", "xl-q6", "q4km", "q4km-q6"):
    if os.path.exists(f"{D}own-{k}.ids"): v = ids(f"{D}own-{k}.ids"); print(f"\n### {NAMES[k.removesuffix('-q6')]}{', with --dense-q6-mib 62' if k.endswith('-q6') else ''}, c3own: the engine writes ({len(v)} tokens)\n\n{text(v)}")
