"""copydeep.py - the copy test deep in a coding agent's conversation: copytest.py's nine files are read with read_file at its start, right after
a system prompt of up to 24,576 tokens and five tools; then the agent reads other files, 4,000 tokens at a time, until the conversation is about
TOKENS long, and is asked for one of the nine again with one place changed, through write_file.  So the original is 85,000 to 93,000 tokens back.
Asked no more than that, Qwen3.6 may answer with a right call of edit_file instead, which copies nothing (suite copy-deep; FIRST=1
asks that way): so the question rules it out.

  copydeep.py run MODEL BUILD [--tokens 120000] [--files A,B] [--seeds 3] [--again]
        MODEL q36 or q4 (i4/sess.py's names), BUILD a folder of ~/2gbvram.  The conversation is read once and saved, with a checkpoint where the
        nine questions part; every answer goes on from there, a file a process: greedy, with each token's probability, and sampled as a
        worker samples (temperature 1.0, top-k 20, top-p 0.95, seeds 1 to 3).  Lines in ~/2gbvram/copy/deep-MODEL.jsonl, the greedy answers'
        probabilities in deep/MODEL/, rows in bench.db (suite copy-deep2).  An answer already there is not made again.  bench.lock is taken a
        process at a time.  --again: from the same saved conversation, but the agent reads the file again after the request and then writes it: into
        deep-MODEL-again.jsonl and deep/MODEL-again/, suite copy-again; table takes MODEL-again.
  copydeep.py probe MODEL BUILD FILE[:TOKEN]    where FILE's greedy copy leaves the right one (or at its token TOKEN): the likeliest tokens there,
        and how the copy goes on once the right one is given.  Into deep/MODEL/FILE.probe.json
  copydeep.py show MODEL [--tokens N]           the conversation's shape, without a card
  copydeep.py table MODEL ...                   the answers, a row a file; how likely the greedy copy's tokens are, and from that how often a sampled answer
        calls write_file and a sampled copy is exact (a seed draws the same random numbers for each file).  After the probes, from the run's own
        tree: the conversation is made of its documents and sources
"""
import argparse, json, math, os, random, re, subprocess, sys, time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[2] / "agentic")]
import copytest as C

W = os.path.expanduser("~/2gbvram"); H = f"{W}/copy"
TOK = {"q36": f"{W}/tok/qwen36/tokenizer", "q4": f"{W}/tok/qwen4/tokenizer"}
SAMPLED = "temperature=1 top_k=20 top_p=0.95 seed={}"
FIRST = bool(os.environ.get("FIRST"))


def ask_again(name: str, lang: str, old: str, new: str) -> str:
    return (f"Now a change to `{name}`, which you read at the start. Replace\n\n```{lang}\n{old}\n```\n\nby\n\n```{lang}\n{new}\n```\n\n(it occurs once) and leave everything else exactly as it is. "
            "Write the whole file with the write_file tool" + ("." if FIRST else ", not only the change with edit_file: I want to see all of it."))


class Chat:
    """the conversation, and what each question's prompt is as token ids"""

    def __init__(self, tokenizer: str, tokens: int, again: bool = False):   # again: after the request the agent reads the file again
        import agentic as A
        from serve import server as S
        from serve.frontend import anthropic_to_messages
        from serve.test_server import MockEngine
        self.tok = S.load_tokenizer(Path(tokenizer)); self.to = anthropic_to_messages
        self.svc = S.Service(MockEngine(self.tok, "ok", max_context=131072), self.tok, S.ChatTemplate(Path(tokenizer) / "chat_template.jinja"))
        self.svc.preserve_thinking = True   # the server's default on a card under 3 GiB
        self.tools, self.files = A.TOOLS + C.WRITE, C.files()
        docs = ("You are a coding agent working in the 2gbVramStrata repository. Use the tools to read, search, edit and write files, and to run commands. Keep answers short. "
                "The project's documentation follows.\n\n" + "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted((C.REPO / "docs").glob("*.md"))))
        self.system = self.start(docs, 24576)
        names = ", ".join(self.files)
        self.chat = [{"role": "user", "content": f"Read these files first, as I will ask for changes to them later: {names}. Then read the engine's and the server's sources, which the work after that is about."}]
        self.end = {}   # name -> the tokens of the conversation up to the end of its original
        for name, (_, text, _, _) in self.files.items():
            self.chat += self.read(self.chat, name, text); self.end[name] = len(self.ids(self.chat))
        rng = random.Random(5)
        sources = [p for p in sorted((C.REPO / "src").rglob("*.cpp")) + sorted((C.REPO / "serve").glob("*.py")) if p.stat().st_size > 20_000]
        for _ in range((tokens - 34500) // 4050):   # the same reads for both models, whatever their templates add
            p = sources[rng.randrange(len(sources))]; lines = p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            first = rng.randrange(max(1, len(lines) - 200)); text = self.start("".join(lines[first:first + 900]), 4000)
            self.chat += self.read(self.chat, p.relative_to(C.REPO).as_posix(), text, first + 1)
        self.prompts = {}
        for n, (lang, text, old, new) in self.files.items():
            asked = self.chat + [{"role": "assistant", "content": "I have read the files."}, {"role": "user", "content": ask_again(n, lang, old, new)}]
            self.prompts[n] = self.ids(asked + self.read(asked, n, text) if again else asked)
            if again: self.end[n] = len(self.prompts[n])
        v = list(self.prompts.values())
        self.common = next(i for i in range(len(v[0])) if len({p[i] for p in v}) > 1)   # where the questions part

    def start(self, text: str, n: int) -> str:
        """the first lines of the text, n tokens or a little less"""
        out, k = [], 0
        for l in text.splitlines(keepends=True):
            k += len(self.tok.encode(l))
            if k > n: break
            out.append(l)
        return "".join(out)

    def read(self, chat, path: str, text: str, offset: int = 0) -> list[dict]:
        """the call of read_file that comes after chat, and its result"""
        tid = f"toolu_{len(chat):03d}"
        return [{"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "read_file", "input": {"path": path, **({"offset": offset} if offset else {})}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": text}]}]

    def ids(self, chat) -> list[int]:
        messages, tools, kw = self.to({"model": "copy", "max_tokens": 4096, "thinking": {"type": "disabled"}, "system": self.system, "tools": self.tools, "messages": chat}, self.svc.anthropic_think_unasked)
        return self.svc.encode_prompt(messages, tools, kw)


def written(text: str):
    """what the answer's write_file call writes: the first one's content, or nothing"""
    m = re.search(r"<parameter=content>\n(.*?)\n?</parameter>", text, re.S)
    return m[1] if m else None


def edited(text: str, original: str):
    """the file as the answer's edit_file call leaves it, or nothing"""
    m = re.search(r"<function=edit_file>(.*?)</function>", text, re.S)
    p = dict(re.findall(r"<parameter=(\w+)>\n(.*?)\n</parameter>", m[1], re.S)) if m else {}   # in any order
    return original.replace(p["old"], p["new"]) if {"old", "new"} <= p.keys() and original.count(p["old"]) == 1 else None


def content_of(pieces: list[str]) -> range:
    """the answer's tokens that are the file: from the one after <parameter=content> to the one before </parameter>"""
    text, a = "", None
    for i, p in enumerate(pieces):
        text += p
        if a is None and "<parameter=content>\n" in text: a, text = i + 1, ""
        elif a is not None and "\n</parameter>" in text: return range(a, i)
    return range(a if a is not None else len(pieces), len(pieces))


def answer(e, n: int, ids: list[int], opts: str) -> dict:
    """a request to the engine (sess.py's Engine): its tokens, their LP lines, and the DONE line's numbers"""
    e.p.stdin.write(f"GEN {n} {opts} {','.join(map(str, ids))}\n"); e.p.stdin.flush()
    t, lp = [], []
    for line in e.p.stdout:
        k, _, v = line.strip().partition(" "); f = v.split()
        if k == "T": t.append(int(f[0]))
        elif k == "LP": lp.append(v)
        elif k == "DONE":   # generated, prompt, prompt ms, decode ms, finish, guesses right, guesses, reused
            return {"tokens": t, "lp": lp, "n": int(f[0]), "prompt": int(f[1]), "prompt_ms": float(f[2]), "ms": float(f[3]), "finish": f[4], "right": int(f[5]), "guessed": int(f[6]), "reused": int(f[7]),
                    "tps": round(1000 * (int(f[0]) - 1) / float(f[3]), 2) if float(f[3]) else 0}
        elif k in ("ERR", "FATAL"): sys.exit(line)
    sys.exit(f"the engine ended ({e.err})")


def copied(tok, want: str, tokens: list[int]):
    """the answer's tokens that copy the file rightly: a range that ends before the line breaks after the last line, which the test does not count,
    or at the first token that leaves the right text; and that token's index, or None"""
    part = content_of([tok.decode([t]) for t in tokens]); text = ""
    for i in part:
        if len(text) >= len(want.rstrip("\n")): return range(part.start, i), None
        text = tok.decode(tokens[part.start:i + 1]).rstrip("\ufffd")   # a character may take two tokens
        if not want.startswith(text): return range(part.start, i), i
    return part, None


def sampled(top, token) -> float:
    """a token's chance when sampled: top-k 20, of those as many as top-p 0.95 takes (top: the 20 likeliest tokens with their probabilities, the likeliest first)"""
    among, taken, mine = sum(p for _, p in top), 0.0, 0.0
    for t, p in top:
        if taken >= .95 * among: break
        taken += p
        if t == token: mine = p
    return mine / taken


def chance(lp: str, token: int) -> tuple[float, float]:
    """a token's probability, and its chance when sampled (lp: its LP line, with the 20 likeliest)"""
    own, *top = lp.split()
    return math.exp(float(own)), sampled([(int(a), math.exp(float(b))) for a, b in (x.split(":") for x in top)], token)


def judged(c: Chat, name: str, seed: int, ids: list[int], r: dict, tsv: str) -> dict:
    """what an answer did, with its text: the file it writes against the right one, and of the greedy answer (seed 0) how likely its tokens were, each of them into tsv"""
    _, text, old, new = c.files[name]; want = text.replace(old, new); said = c.tok.decode(r["tokens"]); got = written(said)
    rec = {"file": name, "seed": seed, **C.judge(want, got), "prompt_tokens": r["prompt"], "reused": r["reused"],
           "back": len(ids) - c.end[name], "output_tokens": r["n"], "finish": r["finish"], "decode_tok_s": r["tps"], "right": r["right"], "guessed": r["guessed"], "calls": re.findall(r"<function=(\w+)>", said), **({"by_edit": edited(said, text) == want} if got is None else {})}
    if not seed:
        p = [(t, *chance(l, t)) for t, l in zip(r["tokens"], r["lp"])]; part = content_of([c.tok.decode([t]) for t in r["tokens"]])
        Path(tsv).write_text("".join(f"{i}\t{t}\t{a:.8f}\t{b:.8f}\t{int(i in part)}\n" for i, (t, a, b) in enumerate(p)))
        part, wrong = copied(c.tok, want, r["tokens"]); mine, back = [p[i] for i in part], C.often(ids, r["tokens"], 4, 9); again = [p[i][1] for i in back if i in part]
        if mine: rec.update(file_tokens=len(mine), least=min(a for _, a, _ in mine), under_99=sum(a < .99 for _, a, _ in mine), whole_sampled=math.prod(b for _, _, b in mine) if wrong is None else None,
                            again=len(again), again_least=min(again, default=None))
    return {**rec, "answer": said}


def run(model: str, build: str, tokens: int, only, seeds: int, again: bool):
    sess = {}; argv, sys.argv = sys.argv, ["sess.py", "none"]
    exec(open(f"{W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0], sess); sys.argv = argv
    sess["D"] = H; Engine = sess["Engine"]; name_of = sess["MODELS"][model][1]
    c = Chat(TOK[model], tokens, again); path = f"{H}/deep-{model}.sess"; first = c.prompts[next(iter(c.prompts))]; label = model + ("-again" if again else "")
    print(f"{label}: {len(first):,} tokens, the questions part at {c.common:,}", flush=True)
    os.makedirs(f"{H}/deep/{label}", exist_ok=True)
    if not os.path.exists(path):
        e = Engine(model, build, log=f"deep-{model}-read"); r = answer(e, 1, first, f"temperature=0 turn_at={c.common}")
        f = e.ask(f"SAVE {path}", "SAVED"); e.end()
        print(f"{model}: read in {r['prompt_ms'] / 1000:.0f} s ({r['prompt'] / r['prompt_ms'] * 1000:.1f} tok/s), saved {int(f[2]) >> 20} MiB", flush=True)
    lines = Path(f"{H}/deep-{label}{'-first' if FIRST else ''}.jsonl"); there = {(r["file"], r["seed"]) for r in map(json.loads, open(lines, encoding="utf-8"))} if lines.exists() else set()
    with open(lines, "a", encoding="utf-8") as out:
        for name in c.files:
            todo = [s for s in range(seeds + 1) if (name, s) not in there]
            if only and name not in only.split(",") or not todo: continue
            ids = c.prompts[name]; limit = min(4096, 131072 - len(ids) - 8)
            e = Engine(model, build, log=f"deep-{label}-{name}"); e.ask(f"RESTORE {path}", "RESTORED")
            for seed in todo:   # all but the first go on from the checkpoint before the prompt's last token
                r = answer(e, limit, ids, SAMPLED.format(seed) if seed else "temperature=0 logprobs=20")
                rec = {"time": time.strftime("%F %T"), "test": "copy-again" if again else "copy-deep", "model": name_of, "build": build, **judged(c, name, seed, ids, r, f"{H}/deep/{label}/{name}.tsv")}
                out.write(json.dumps(rec) + "\n"); out.flush(); del rec["answer"]
                subprocess.run([sys.executable, f"{W}/bench/record.py"], check=True, text=True, input=json.dumps({"time": rec["time"], "suite": "copy-again" if again else "copy-deep" if FIRST else "copy-deep2", "tool": "strata-fourgbvram", "test": f"{name}/{'greedy' if not seed else f'seed {seed}'}",
                    "run": max(seed, 1), "exit": 0, "tps": r["tps"], "model": name_of, "build": build, "n_prompt": r["prompt"], "n_gen": r["n"], "line": rec}))
                print(f"{name} {'greedy' if not seed else f'seed {seed}'}: {'exact' if rec['exact'] else ('no file, but a right edit_file call' if rec['by_edit'] else 'no file; ' + ' '.join(rec['calls'])) if rec['wrong_lines'] is None else str(rec['wrong_lines']) + ' lines wrong; ' + rec['first']}, {r['n']} tokens, {r['tps']} tok/s, {r['reused']:,} of {r['prompt']:,} kept"
                      + (f", the least likely token {100 * rec['least']:.2f}%" if "least" in rec else ""), flush=True)
            e.end()


def probe(model: str, build: str, name: str, at, tokens: int):
    sess = {}; argv, sys.argv = sys.argv, ["sess.py", "none"]
    exec(open(f"{W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0], sess); sys.argv = argv; sess["D"] = H
    c = Chat(TOK[model], tokens); _, text, old, new = c.files[name]; want = text.replace(old, new)
    t = [int(l.split("\t")[1]) for l in open(f"{H}/deep/{model}/{name}.tsv")]; part = content_of([c.tok.decode([x]) for x in t])
    if at is None: at = copied(c.tok, want, t)[1]
    done = c.tok.decode(t[part.start:at]); assert want.startswith(done)
    rest = c.tok.encode(want[len(done):]); e = sess["Engine"](model, build, log=f"deep-{model}-probe"); e.ask(f"RESTORE {H}/deep-{model}.sess", "RESTORED")
    r = answer(e, 1, c.prompts[name] + t[:at], "temperature=0 logprobs=20")
    top = [(c.tok.decode([int(a)]), round(100 * math.exp(float(b)), 3)) for a, b in (x.split(":") for x in r["lp"][0].split()[1:])]
    right = c.tok.decode(rest[:1]); print(f"{name}, token {at}, after {done[-60:]!r}: right {right!r}; the likeliest", top[:6], flush=True)
    r = answer(e, 4096, c.prompts[name] + t[:at] + rest[:1], "temperature=0 logprobs=20"); e.end()
    said = c.tok.decode(t[:at] + rest[:1] + r["tokens"]); j = C.judge(want, written(said)); p = [chance(l, x)[0] for x, l in zip(r["tokens"], r["lp"])]
    n = content_of([c.tok.decode([x]) for x in t[:at] + rest[:1] + r["tokens"]]).stop - at - 1
    print(f"with it the copy goes on: {'exact' if j['exact'] else j}, {n} tokens more, the least likely {100 * min(p[:n], default=1):.2f}%", flush=True)
    Path(f"{H}/deep/{model}/{name}.probe.json").write_text(json.dumps({"file": name, "token": at, "after": done[-200:], "right": right, "likeliest": top, "then": j, "then_tokens": n, "then_least": min(p[:n], default=1)}, indent=1))


def sure(model: str, name: str, c: Chat) -> dict:
    """what the greedy answer's probabilities say of a file (deep/MODEL/FILE.tsv): its copied tokens' probabilities, those after four tokens that had come nine times or more, the
    least likely one's place; how often a sampled answer calls write_file; how often a sampled copy is exact, which takes the probe where the greedy one is not"""
    _, text, old, new = c.files[name]; rows = [l.split("\t") for l in open(f"{H}/deep/{model}/{name}.tsv")]; t = [int(r[1]) for r in rows]; want, tok = text.replace(old, new), c.tok
    part, wrong = copied(tok, want, t); p = [float(rows[i][2]) for i in part]; exact = math.prod(float(rows[i][3]) for i in part); calls = tok.decode(t).partition("write_file")[0]
    first = next(i for i in range(len(t)) if len(tok.decode(t[:i])) >= len(calls))   # the tokens before "write_file" and that name's first one decide
    if wrong is not None:
        j = Path(f"{H}/deep/{model}/{name}.probe.json"); j = json.loads(j.read_text()) if j.exists() else {"token": None}
        exact = exact * sampled([(a, b / 100) for a, b in j["likeliest"]], j["right"]) if j["token"] == wrong and j["then"]["exact"] and j["then_least"] > .95 else None
    return {"p": p, "again": [float(rows[i][2]) for i in C.often(c.prompts[name], t, 4, 9) if i in part], "at": part[p.index(min(p))], "wrong": wrong, "exact": exact, "writes": math.prod(float(r[3]) for r in rows[:first + 1])}


def table(models, tokens: int):
    print("| Model | File | Tokens back | Greedy | Sampled, seeds 1 / 2 / 3 | A sampled answer calls write_file | A sampled copy is exact | The greedy copy's least likely token | Under 99% | Decode, tok/s |\n|---|---|---:|---|---|---:|---:|---:|---:|---:|")
    for m in models:
        R, c, p, again = {}, Chat(TOK[m.partition("-")[0]], tokens, m.endswith("-again")), [], []   # q36-fp16: copylen.py's
        for l in open(f"{H}/deep-{m}.jsonl", encoding="utf-8"):
            r = json.loads(l); R.setdefault(r["file"], {})[r["seed"]] = r   # an answer made again replaces the first
        cell = lambda r: "exact" if r["exact"] else f"**{r['wrong_lines']} wrong**" if r["wrong_lines"] is not None else "right edit_file" if r["by_edit"] else " ".join(r["calls"]) or "**no file**"
        for name, v in R.items():
            g, v_ = v[0], [r["decode_tok_s"] for r in v.values()]
            if len(c.prompts[name]) != g["prompt_tokens"]: sys.exit(f"{name}: a prompt of {len(c.prompts[name]):,} tokens here and {g['prompt_tokens']:,} in the run: another tree, or other --tokens")
            if "least" in g: q = sure(m, name, c); p += q["p"]; again += q["again"]
            print(f"| {g['model']}{' ' + m.partition('-')[2] if '-' in m else ''} | {name} | {g['back']:,} | {cell(g)} | {' / '.join(cell(v[s]) for s in sorted(v) if s)} | "
                  + (f"{100 * q['writes']:.0f}% | {'–' if q['exact'] is None else format(100 * q['exact'], '.0f') + '%'} | {100 * min(q['p']):.2f}% | {sum(x < .99 for x in q['p'])}" if "least" in g else "– | – | – | –") + f" | {min(v_):.1f}–{max(v_):.1f} |")
        a = [r for v in R.values() for r in v.values()]
        for what, plain in (("repetitive", False), ("the other two", True)):
            b = [r for r in a if (r["file"] in C.PLAIN) == plain]; print(f"{m}, {what}: {sum(r['exact'] for r in b)} of {len(b)} exact")
        print(f"{m}, greedy: {len(p):,} tokens copied, {sum(x < .99 for x in p)} under 99%; {len(again):,} of them after four tokens that had come nine times or more, the least likely {100 * min(again):.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "probe", "show", "table")); ap.add_argument("models", nargs="+"); ap.add_argument("--tokens", type=int, default=120000)
    ap.add_argument("--files"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--again", action="store_true"); a = ap.parse_args()
    if a.what == "run": run(a.models[0], a.models[1], a.tokens, a.files, a.seeds, a.again)
    elif a.what == "table": table(a.models, a.tokens)
    elif a.what == "probe":
        for f in a.models[2:]: name, _, at = f.partition(":"); probe(a.models[0], a.models[1], name, int(at) if at else None, a.tokens)
    else:
        c = Chat(TOK[a.models[0]], a.tokens)
        print(f"system prompt {len(c.tok.encode(c.system)):,} tokens; {len(c.chat):,} messages; the questions part at {c.common:,}")
        for n, p in c.prompts.items(): print(f"{n}: prompt {len(p):,} tokens, the original ends {len(p) - c.end[n]:,} before its end")
        t = c.tok.decode(c.prompts["errors.h"]); print("--- after the system prompt:\n" + t[t.index("Read these files first") - 60:][:900] + "\n--- the end:\n" + t[-900:])
