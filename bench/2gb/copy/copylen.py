"""copylen.py - from which length of a conversation on does a model copy wrongly, and does the attention caches' format matter?  copydeep.py's
conversation, read in one process a few of its 4,000-token reads at a time.  At each length it is asked for a file with the right answer
already written up to a place where Qwen3.6's copies at the full length were the least sure (PLACES): how likely is the right token there?

  copylen.py run MODEL BUILD KV [--after 0,1,2,4,7,10,14,21] [--copies | --whole] [--name N] [-- ENGINE-ARGS...]
        MODEL q36 or q4, BUILD a folder of ~/2gbvram, KV the caches' format (--kv); --after: how many of the 21 reads; --copies: at the full length
        the greedy copies of all nine files too, as copydeep.py makes them (deep-MODEL-KV.jsonl, for its table).  Needs copydeep.py's greedy
        answers (deep/MODEL/).  Lines in ~/2gbvram/copy/len-MODEL-KV.jsonl, rows in bench.db (suite copy-len).  Holds bench.lock to the end:
        24 minutes of reading.  --whole: not the places alone but every token of the files' right answers, into whole-MODEL-KV.tsv, for take.
        --name: the same with other ENGINE-ARGS, or read in other steps, goes into files of its own, MODEL-KV-N.
  copylen.py plan MODEL FILE [--after 0,1,2,4] [--files en.ts,head_ring.hpp,test_api.py,schema.sql]
        the same for llama.cpp: the conversation and, at each length, the questions with the whole right answers, for llprobe.cpp
  copylen.py take MODEL OUT.tsv NAME [--record]              what llprobe's output, or --whole's, says of the whole answers, a row a length and file; the places
                                                            of llprobe's into len-MODEL-NAME.jsonl, for the table; --record: the rows into bench.db too (suite copy-whole)
  copylen.py table MODEL-KV ...                             the right token's probability, a row a length and place
"""
import argparse, json, math, os, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import copydeep as D

NAME = {"q36": "Qwen3.6-35B-A3B-UD-Q4_K_M", "q4": "Qwen4-35B-A3B-UD-IQ2_XS"}
READS = 21   # of 4,000 tokens, after the nine files: 120,000 tokens in all
PLACES = {   # file -> (a name, what stands right before the token asked for)
    "en.ts": [("title", r"'settings\.updates\.title': 'Updates',\n  '$"), ("Save", r"'settings\.updates\.save': '$"), ("Save, backup", r"'settings\.backup\.save': '$")],
    "head_ring.hpp": [("0", r"\(int32_t\) s;\n        next_ = $"), ("0, the member", r"int base_ = 0, next_ = $")],
    "test_api.py": [("/releases", r"def test_releases_needs_a_body\(client\):\n    response = client\.post\(\"/api/v2$")],
    "schema.sql": [("reason", r"TABLE refunds \([^)]*    number TEXT NOT NULL,\n   $")]}


def right_answer(c: D.Chat, model: str, name: str) -> list[int]:
    """the greedy answer at the full length (deep/MODEL/NAME.tsv) as token ids, with the right text from where it left it"""
    _, text, old, new = c.files[name]; want = text.replace(old, new); t = [int(l.split("\t")[1]) for l in open(f"{D.H}/deep/{model}/{name}.tsv")]
    part, wrong = D.copied(c.tok, want, t)
    return t if wrong is None else t[:wrong] + c.tok.encode(want[len(c.tok.decode(t[part.start:wrong])):])


def places(c: D.Chat, name: str, ids: list[int]) -> list[tuple[str, int]]:
    """(name, index of the token) of each of PLACES in the answer"""
    text, out, todo = "", [], list(PLACES[name])
    for i, t in enumerate(ids):
        for p in [p for p in todo if re.search(p[1], text)]: out.append((p[0], i)); todo.remove(p)
        text += c.tok.decode([t])
    if todo: sys.exit(f"{name}: no place for {todo}")
    return out


def common(a, b) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def lengths(c: D.Chat, model: str, after: list[int]):
    """the right answers, their places, and for each length the prompts and how many of their tokens it shares with the next"""
    assert len(c.chat) == 1 + 2 * (len(c.files) + READS)
    def asked(k, name):   # the prompt for a file after k reads
        lang, _, old, new = c.files[name]
        return c.ids(c.chat[:1 + 2 * (len(c.files) + k)] + [{"role": "assistant", "content": "I have read the files."}, {"role": "user", "content": D.ask_again(name, lang, old, new)}])
    answers = {n: right_answer(c, model, n) for n in PLACES}; at = {n: places(c, n, answers[n]) for n in PLACES}
    prompts = [{n: asked(k, n) for n in (c.files if k == READS else PLACES)} for k in after]; assert after[-1] != READS or prompts[-1] == c.prompts
    turns = [min(common(p["en.ts"], x) for x in [*[v for n, v in p.items() if n != "en.ts"], *[q["en.ts"] for q in prompts[i + 1:i + 2]]]) for i, p in enumerate(prompts)]
    return answers, at, prompts, turns


def plan(model: str, path: str, after: list[int], files: list[str]):
    c = D.Chat(D.TOK[model], 120000); answers, _, prompts, turns = lengths(c, model, after); had = 0; row = lambda ids: ",".join(map(str, ids))
    with open(path, "w") as out:
        for p, turn in zip(prompts, turns):
            out.write(f"R {row(p['en.ts'][had:turn])}\n"); had = turn
            for n in files: out.write(f"B {n} {len(p[n]) - turn} {row(p[n][turn:] + answers[n])}\n")
    print(f"{path}: {had:,} tokens, {len(prompts)} lengths ({', '.join(f'{t:,}' for t in turns)}), {sum(len(p[n]) - t + len(answers[n]) for p, t in zip(prompts, turns) for n in files):,} tokens of questions and answers")


def whole(e, prompt: list[int], right: list[int], turn: int):
    """(number, token, its probability, the likeliest token, that one's probability) of every token of a right answer: greedy decoding gives them, and where it takes another token
    the right one is put in its place and it goes on from there"""
    done = 0
    while done < len(right):
        r = D.answer(e, len(right) - done, prompt + right[:done], f"temperature=0 logprobs=20 turn_at={turn}")
        if not r["tokens"]: sys.exit(f"no token {done} of the answer")
        for t, lp in zip(r["tokens"], r["lp"]):
            top = [(int(a), math.exp(float(b))) for a, b in (x.split(":") for x in lp.split()[1:])]
            yield done, right[done], dict(top).get(right[done], top[-1][1]), *top[0]   # not among the 20 likeliest: no more than the last of them
            done += 1
            if t != right[done - 1]: break


def take(model: str, tsv: str, name: str, record: bool):
    c = D.Chat(D.TOK[model], 120000); R = {}; after = list(range(READS + 1)); answers, at, prompts, turns = lengths(c, model, after)
    for l in open(tsv):
        turn, n, i, right, p, best, p_best = l.split(); R.setdefault((int(turn), n), []).append((int(i), int(right), float(p), int(best), float(p_best)))
    ours = tsv.endswith(f"whole-{model}-{name}.tsv")   # the engine's, whose places are in its own lines already
    out = None if ours else open(f"{D.H}/len-{model}-{name}.jsonl", "w", encoding="utf-8"); print("| Reads | File | Tokens back | Right tokens | Under 99% | Not the likeliest | The least likely one | A copy sampled as the worker does is exact, at least |\n|---:|---|---:|---:|---:|---:|---:|---:|")
    for (turn, n), v in R.items():
        k = max(k for k in after if turns[k] <= turn); ids = prompts[k][n]; _, text, old, new = c.files[n]; part, _ = D.copied(c.tok, text.replace(old, new), answers[n])
        assert [x[1] for x in v] == answers[n], (turn, n)
        mine = [x for x in v if x[0] in part]; low = min(mine, key=lambda x: x[2]); exact = math.prod(x[2] for x in mine if x[2] < .95)   # from 95% on it is all that top-p 0.95 leaves; under that a little more than its own
        says = {"after": k, "file": n, "back": len(ids) - c.end[n], "right_tokens": len(mine), "under_99": sum(x[2] < .99 for x in mine), "not_likeliest": sum(x[1] != x[3] for x in mine), "least": low[2], "least_token": c.tok.decode([low[1]]), "sampled_exact": exact}
        print(f"| {k} | {n} | {says['back']:,} | {len(mine):,} | {says['under_99']} | {says['not_likeliest']} | {100 * low[2]:.2f}% {says['least_token']!r} | {100 * exact:.0f}% |")
        if record:
            subprocess.run([sys.executable, f"{D.W}/bench/record.py"], check=True, text=True, input=json.dumps({"time": time.strftime("%F %T", time.localtime(os.path.getmtime(tsv))), "suite": "copy-whole", "tool": "strata-fourgbvram" if ours else "llama.cpp",
                "test": f"{name}/{k}/{n}", "run": 1, "exit": 0, "model": NAME[model], "n_prompt": len(ids), "n_gen": len(v), "line": says}))
        for what, i in () if ours else at[n]:
            _, right, p, best, p_best = v[i]
            out.write(json.dumps({"test": "copy-len", "model": model, "build": "llama.cpp", "kv": name, "after": k, "file": n, "place": what, "token": i, "right": c.tok.decode([right]), "p": p, "likeliest": [(c.tok.decode([best]), round(100 * p_best, 4))],
                                  "back": len(ids) - c.end[n], "prompt_tokens": len(ids)}) + "\n")


def run(model: str, build: str, kv: str, after: list[int], copies: bool, all_of: list[str], name: str, args: list[str]):
    sess = {}; argv, sys.argv = sys.argv, ["sess.py", "none"]
    exec(open(f"{D.W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0], sess); sys.argv = argv; sess["D"] = D.H
    c = D.Chat(D.TOK[model], 120000); label = f"{model}-{kv}" + (f"-{name}" if name else ""); name_of = sess["MODELS"][model][1]; answers, at, prompts, turns = lengths(c, model, after)
    print(f"{label}: " + ", ".join(f"{k} reads {t:,}" for k, t in zip(after, turns)) + " tokens before the questions part", flush=True)
    for n in PLACES: print("  ", n, [(w, i, c.tok.decode([answers[n][i]])) for w, i in at[n]], flush=True)
    os.makedirs(f"{D.H}/deep/{label}", exist_ok=True)
    def write(out, rec, test, n_prompt, n_gen, tps, again=0):
        out.write(json.dumps(rec) + "\n"); out.flush()
        subprocess.run([sys.executable, f"{D.W}/bench/record.py"], check=True, text=True, input=json.dumps({"time": rec["time"], "suite": "copy-len", "tool": "strata-fourgbvram", "test": test, "run": 1 + again, "exit": 0, "tps": tps,
            "model": name_of, "build": build, "n_prompt": n_prompt, "n_gen": n_gen, "line": {k: v for k, v in rec.items() if k != "answer"}}))
    e = sess["Engine"](model, build, args=["--kv", kv, "--prompt-cache", "12", "--prompt-cache-every", "0", *args], log=f"len-{label}")   # no checkpoints but where a length ends and a question does: others push those out
    there = [json.loads(l) for l in open(f"{D.H}/len-{label}.jsonl", encoding="utf-8")] if os.path.exists(f"{D.H}/len-{label}.jsonl") else []
    if all_of:
        with open(f"{D.H}/whole-{label}.tsv", "w") as out:
            for k, p, turn in zip(after, prompts, turns):
                for n in all_of:
                    t0 = time.time(); v = list(whole(e, p[n], answers[n], turn)); out.write("".join(f"{turn}\t{n}\t{i}\t{t}\t{a:.8f}\t{b}\t{x:.8f}\n" for i, t, a, b, x in v)); out.flush()
                    print(f"{label} after {k} reads, {n}: {len(v):,} tokens in {time.time() - t0:.0f} s, {sum(x[1] != x[3] for x in v)} of the right ones not the likeliest", flush=True)
        return print(f"{label}: peak {e.end()} MiB", flush=True)
    with open(f"{D.H}/len-{label}.jsonl", "a", encoding="utf-8") as out:
        for k, p, turn in zip(after, prompts, turns):
            t0, first = time.time(), True
            for n in PLACES:
                for what, i in at[n]:
                    r = D.answer(e, 1, p[n] + answers[n][:i], f"temperature=0 logprobs=20 turn_at={turn}"); right = answers[n][i]
                    top = [(int(a), math.exp(float(b))) for a, b in (x.split(":") for x in r["lp"][0].split()[1:])]; mine = dict(top).get(right, 0.0)   # 0: not among the 20 likeliest
                    write(out, {"time": time.strftime("%F %T"), "test": "copy-len", "model": name_of, "build": build, "kv": kv, "args": args, "after": k, "file": n, "place": what, "token": i, "right": c.tok.decode([right]), "p": mine,
                                "sampled": D.sampled(top, right), "likeliest": [(c.tok.decode([a]), round(100 * b, 4)) for a, b in top[:5]], "back": len(p[n]) - c.end[n], "prompt_tokens": len(p[n]), "read": r["prompt"] - r["reused"], "read_ms": r["prompt_ms"]},
                          f"{label.partition('-')[2]}/{k}/{n}: {what}", r["prompt"], 1, None, sum((x["after"], x["file"], x["place"]) == (k, n, what) for x in there))
                    if not first and r["reused"] < turn: print(f"   read again from {r['reused']:,}", flush=True)
                    if first: print(f"{label} after {k} reads: {turn:,} tokens, {r['prompt'] - r['reused']:,} of them read in {r['prompt_ms'] / 1000:.0f} s ({1000 * (r['prompt'] - r['reused']) / r['prompt_ms']:.0f} tok/s)", flush=True); first = False
                    print(f"   {n} {what}: {c.tok.decode([right])!r} {100 * mine:.3f}%, likeliest {c.tok.decode([top[0][0]])!r} {100 * top[0][1]:.3f}%, the original {len(p[n]) - c.end[n]:,} back", flush=True)
            print(f"   {time.time() - t0:.0f} s", flush=True)
    if copies:
        with open(f"{D.H}/deep-{label}.jsonl", "a", encoding="utf-8") as out:
            for n, ids in c.prompts.items():
                r = D.answer(e, 4096, ids, f"temperature=0 logprobs=20 turn_at={turns[-1]}")
                rec = {"time": time.strftime("%F %T"), "test": "copy-len", "model": name_of, "build": build, "kv": kv, "args": args, **D.judged(c, n, 0, ids, r, f"{D.H}/deep/{label}/{n}.tsv")}
                write(out, rec, f"{label.partition('-')[2]}/{READS}/{n}: greedy", r["prompt"], r["n"], r["tps"])
                print(f"{n} greedy: {'exact' if rec['exact'] else str(rec['wrong_lines']) + ' lines wrong; ' + rec['first']}, {r['n']} tokens, {r['tps']} tok/s, {r['reused']:,} of {r['prompt']:,} kept, the least likely token {100 * rec.get('least', 0):.2f}%", flush=True)
    print(f"{label}: peak {e.end()} MiB", flush=True)


def table(labels):
    R = {l: [json.loads(x) for x in open(f"{D.H}/len-{l}.jsonl", encoding="utf-8")] for l in labels}
    print(f"| File | The right token | Reads after the files | Tokens back | {' | '.join(labels)} |\n|---|---|---:|---:|" + "---:|" * len(labels))
    for key in dict.fromkeys((r["file"], r["place"], r["right"], r["after"], r["back"]) for v in R.values() for r in sorted(v, key=lambda r: (list(PLACES).index(r["file"]), r["token"], r["after"]))):
        cell = lambda v: next((f"{100 * r['p']:.2f}%" + ("" if r["likeliest"][0][0] == r["right"] else f" ({r['likeliest'][0][0]!r} {r['likeliest'][0][1]:.2f}%)") for r in reversed(v) if (r["file"], r["place"], r["right"], r["after"], r["back"]) == key), "–")
        print(f"| {key[0]} | {key[1]} | {key[3 - 0]} | {key[4]:,} | " + " | ".join(cell(v) for v in R.values()) + " |")


if __name__ == "__main__":
    own, engine = (sys.argv[1:], []) if "--" not in sys.argv else (sys.argv[1:sys.argv.index("--")], sys.argv[sys.argv.index("--") + 1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "plan", "take", "table")); ap.add_argument("names", nargs="+"); ap.add_argument("--after", default="0,1,2,4,7,10,14,21"); ap.add_argument("--copies", action="store_true"); ap.add_argument("--whole", action="store_true"); ap.add_argument("--record", action="store_true"); ap.add_argument("--name", default=""); ap.add_argument("--files", default=",".join(PLACES)); a = ap.parse_args(own); after = [int(x) for x in a.after.split(",")]
    if a.what == "run": run(*a.names, after, a.copies, a.files.split(",") if a.whole else [], a.name, engine)
    elif a.what == "plan": plan(*a.names, after, a.files.split(","))
    elif a.what == "take": take(*a.names, a.record)
    else: table(a.names)
