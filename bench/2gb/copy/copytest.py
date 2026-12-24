"""copytest.py - does a model copy a file faithfully when only one place of it is to change, as a coding agent does when it writes the whole
file again?  Seven repetitive files (checks, records, tests, an enum and its texts, translations, services, tables) and two that are not
(this repository's), about 1,000 to 1,600 tokens each.

  copytest.py show [NAME]                                   the files, or one with its change
  copytest.py run --engine BIN --model GGUF --tokenizer DIR [--dense-type q5_k] --out FILE.jsonl
        through the repository's server, without thinking: every file as a code block and with a write_file tool, greedy once and three
        times as a worker samples (temperature 1.0, top-k 20, top-p 0.95, seeds 1 to 3); a line an answer, the lines that are wrong in it
  copytest.py ids TOKENIZER DIR                             each file's prompt and its right answer as token ids, for copyprob.sh
  copytest.py table FILE.jsonl ...                          the answers, a row a file
  copytest.py prob DIR ... [--db]                           copyprob.sh's results: how likely the right copy is, token by token, and where
                                                            the last four tokens had come nine times or more; --db records a row a file
                                                            (suite copy-prob)
"""
import argparse, collections, difflib, json, math, re, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else Path(".")
SAMPLING = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}


def files() -> dict:
    """name -> (language, text, what to replace, by what)"""
    out = {}
    num = [("temperature", 0, 2), ("top_p", 0, 1), ("min_p", 0, 1), ("typical_p", 0, 1), ("penalty_repeat", 0, 4), ("penalty_freq", -2, 2), ("penalty_present", -2, 2),
           ("dry_multiplier", 0, 8), ("dry_base", 1, 4), ("xtc_probability", 0, 1), ("xtc_threshold", 0, 1), ("mirostat_tau", 0, 20), ("mirostat_eta", 0, 1),
           ("dynatemp_range", 0, 2), ("dynatemp_exponent", 0, 10), ("adaptive_target", -1, 1), ("adaptive_decay", 0, 1), ("rope_scale", 0, 64), ("draft_min_p", 0, 1),
           ("grammar_weight", 0, 10), ("cache_ratio", 0, 1), ("batch_share", 0, 1)]
    out["limits.cpp"] = ("cpp", '#include "limits.h"\n\n#include <cmath>\n#include <stdexcept>\n\nvoid check(const Params& p) {\n' + "".join(
        f'    if (!std::isfinite(p.{n}) || p.{n} < {a} || p.{n} > {b}) {{\n        throw std::invalid_argument("{n} must be between {a} and {b}");\n    }}\n' for n, a, b in num) + "}\n",
        'p.adaptive_decay > 1) {\n        throw std::invalid_argument("adaptive_decay must be between 0 and 1");', 'p.adaptive_decay > 3) {\n        throw std::invalid_argument("adaptive_decay must be between 0 and 3");')
    goods = ["desk lamp", "wall clock", "tea kettle", "oak stool", "wool blanket", "bread knife", "garden hose", "paper tray", "floor mat", "coat rack", "salt mill", "glass jar", "steel bowl",
             "bath towel", "door stop", "rain barrel", "candle holder", "cork board", "drying rack", "picture frame", "letter opener", "soap dish"]
    recs = [{"id": 1040 + 7 * i, "name": g, "price": f"{(i * 37 + 11) % 90 + 5}.{(i * 53) % 100:02d}", "stock": (i * 71 + 23) % 240, "active": i % 5 != 3, "tags": ["home", "small" if i % 2 else "large"]}
            for i, g in enumerate(goods)]
    text = "[\n" + ",\n".join("  " + json.dumps(r) for r in recs) + "\n]\n"
    out["products.json"] = ("json", text, f'"name": "steel bowl", "price": "{recs[12]["price"]}"', '"name": "steel bowl", "price": "31.50"')
    ends = ["users", "teams", "projects", "tokens", "webhooks", "invoices", "comments", "labels", "milestones", "releases", "branches", "reviews", "packages", "secrets", "runners", "alerts", "themes", "exports"]
    out["test_api.py"] = ("python", "import pytest\n\n\n" + "\n\n".join(
        f'def test_{e}_needs_a_body(client):\n    response = client.post("/api/v2/{e}", json={{}})\n    assert response.status_code == 422\n    assert response.json()["detail"] == "{e}: a body is required"\n' for e in ends),
        'client.post("/api/v2/labels", json={})', 'client.post("/api/v3/labels", json={})')
    errs = [("NotFound", "the file was not found"), ("NoAccess", "the file cannot be read"), ("BadMagic", "the file is not a model"), ("BadVersion", "the file's version is not known"),
            ("Truncated", "the file ends too early"), ("BadShape", "a tensor has a wrong shape"), ("BadType", "a tensor has a wrong type"), ("NoVocab", "the file has no vocabulary"),
            ("NoTemplate", "the file has no chat template"), ("OutOfMemory", "there is not enough memory"), ("OutOfVram", "there is not enough video memory"), ("NoDevice", "there is no graphics card"),
            ("OldDriver", "the driver is too old"), ("Busy", "another request is running"), ("Cancelled", "the request was cancelled"), ("TooLong", "the prompt is too long"),
            ("EmptyPrompt", "the prompt is empty"), ("BadGrammar", "the grammar has an error"), ("BadSampler", "a sampling value is out of range"), ("Timeout", "the request took too long"),
            ("Closed", "the connection was closed"), ("Internal", "an internal error happened")]
    out["errors.h"] = ("cpp", "#pragma once\n\nenum class Error {\n    None = 0,\n" + "".join(f"    {n} = {i},\n" for i, (n, _) in enumerate(errs, 1)) + "};\n\ninline const char* text(Error e) {\n    switch (e) {\n    case Error::None: return \"no error\";\n"
                       + "".join(f'    case Error::{n}: return "{t}";\n' for n, t in errs) + "    }\n    return \"an unknown error\";\n}\n", 'return "the driver is too old";', 'return "the driver is older than 580";')
    keys = ["general", "account", "privacy", "network", "storage", "display", "sound", "keyboard", "language", "updates", "backup", "about"]
    out["en.ts"] = ("ts", "export const en: Record<string, string> = {\n" + "".join(
        f"  'settings.{k}.title': '{k.capitalize()}',\n  'settings.{k}.description': 'Change the {k} settings',\n  'settings.{k}.save': 'Save {k} settings',\n  'settings.{k}.reset': 'Reset {k} settings',\n  'settings.{k}.saved': 'The {k} settings were saved',\n"
        for k in keys) + "};\n", "'settings.keyboard.reset': 'Reset keyboard settings'", "'settings.keyboard.reset': 'Restore the default keys'")
    svcs = ["gateway", "auth", "catalog", "basket", "orders", "payments", "shipping", "mail", "search", "reports", "images"]
    out["compose.yaml"] = ("yaml", "services:\n" + "".join(
        f"  {s}:\n    image: registry.example.com/shop/{s}:2.{i}.0\n    restart: unless-stopped\n    environment:\n      - PORT=8080\n      - LOG_LEVEL=info\n      - SERVICE_NAME={s}\n    ports:\n      - \"{8101 + i}:8080\"\n"
        f"    healthcheck:\n      test: [\"CMD\", \"curl\", \"-f\", \"http://localhost:8080/health\"]\n      interval: 30s\n      retries: 3\n" for i, s in enumerate(svcs)),
        "- LOG_LEVEL=info\n      - SERVICE_NAME=payments", "- LOG_LEVEL=debug\n      - SERVICE_NAME=payments")
    tabs = {"customers": ["name", "email", "phone"], "addresses": ["street", "city", "country"], "products": ["title", "sku", "colour"], "suppliers": ["name", "contact", "city"], "warehouses": ["code", "city", "manager"],
            "orders": ["number", "status", "note"], "invoices": ["number", "status", "terms"], "refunds": ["number", "reason", "status"], "coupons": ["code", "title", "note"], "reviews": ["title", "body", "status"]}
    out["schema.sql"] = ("sql", "\n".join(
        f"CREATE TABLE {t} (\n    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,\n" + "".join(f"    {c} TEXT NOT NULL,\n" for c in cs) + "    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),\n    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),\n    deleted_at TIMESTAMPTZ\n);\n"
        for t, cs in tabs.items()), "    reason TEXT NOT NULL,", "    reason TEXT,")
    ring = (REPO / "src/fourgbvram/head_ring.hpp").read_text(encoding="utf-8")
    out["head_ring.hpp"] = ("cpp", ring, "next_ = 0;\n        token_.resize((size_t) card);", "next_ = 1;\n        token_.resize((size_t) card);")
    b1 = (REPO / "bench/agentic/b1render.py").read_text(encoding="utf-8")
    out["b1render.py"] = ("python", b1, "for turn in range(1, 21):", "for turn in range(1, 31):")
    for n, (_, t, a, b) in out.items():
        assert t.count(a) == 1 and a != b and "```" not in t, n
    return out


PLAIN = ("head_ring.hpp", "b1render.py")   # the two that do not repeat themselves


def ask_for(name: str, lang: str, text: str, old: str, new: str, tool: bool) -> str:
    return (f"This is `{name}`:\n\n```{lang}\n{text}```\n\nReplace\n\n```{lang}\n{old}\n```\n\nby\n\n```{lang}\n{new}\n```\n\n(it occurs once) and leave everything else exactly as it is. "
            + ("Write the whole file with the write_file tool." if tool else "Reply with the whole file in one code block and nothing else."))


WRITE = [{"name": "write_file", "description": "Write a file: the given content replaces all of it.",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}]


def judge(want: str, got) -> dict:
    """exact, and otherwise the lines that are missing, changed or added, and the first of them"""
    if got is None:
        return {"exact": False, "wrong_lines": None, "first": "no file in the answer"}
    a, b = want.rstrip("\n").split("\n"), got.rstrip("\n").split("\n")
    if a == b:
        return {"exact": True, "wrong_lines": 0}
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != "equal"]
    kind, i, i2, j, j2 = ops[0]
    return {"exact": False, "wrong_lines": sum(max(o[2] - o[1], o[4] - o[3]) for o in ops), "missing": sum(o[2] - o[1] for o in ops if o[0] == "delete"), "added": sum(o[4] - o[3] for o in ops if o[0] == "insert"),
            "lines": len(a), "first": f"line {i + 1}, {kind}: {' | '.join(a[i:min(i2, i + 2)])[:160]!r} -> {' | '.join(b[j:min(j2, j + 2)])[:160]!r}"}


def file_in(reply: dict, tool: bool):
    if tool:
        return next((b["input"].get("content") for b in reply["content"] if b["type"] == "tool_use" and b["name"] == "write_file"), None)
    m = re.search(r"```[a-z+]*\n(.*?)(?:^```|\Z)", "".join(b.get("text", "") for b in reply["content"] if b["type"] == "text"), re.S | re.M)
    return m[1] if m else None


def run(argv):
    ap = argparse.ArgumentParser()
    for n in ("engine", "model", "tokenizer", "out"):
        ap.add_argument("--" + n, required=True)
    ap.add_argument("--dense-type", default=None); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--files", default=None); ap.add_argument("--forms", default="block,tool"); ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(argv)
    a.bind, a.preserve_thinking, a.conversation_cache_mib, a.conversation_cache_slots = None, True, 0, 4
    sys.path.insert(0, str(REPO / "bench/agentic"))
    import agentic as A
    logs = Path(a.out).with_suffix(".logs"); logs.mkdir(parents=True, exist_ok=True)
    srv = A.Server(a, "copy", A.long_args(a, 16384), logs)
    try:
        with open(a.out, "a", encoding="utf-8") as f:
            for name, (lang, text, old, new) in files().items():
                if a.files and name not in a.files.split(","):
                    continue
                want = text.replace(old, new)
                for tool in [x == "tool" for x in a.forms.split(",")]:
                    for seed in range(0, a.seeds + 1):   # 0: greedy
                        body = {"model": "copy", "max_tokens": 4096, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": ask_for(name, lang, text, old, new, tool)}],
                                **(dict(SAMPLING, seed=seed) if seed else {"temperature": 0}), **({"tools": WRITE} if tool else {})}
                        t0 = time.time(); r = srv.post("/v1/messages", body); s = (srv.get("/metrics").get("requests") or [{}])[0]
                        rec = {"time": time.strftime("%F %T"), "test": "copy", "model": Path(a.model).name, "engine": a.engine, "file": name, "form": "tool" if tool else "block", "seed": seed,
                               **judge(want, file_in(r, tool)), "stop": r.get("stop_reason"), "output_tokens": r["usage"]["output_tokens"], "seconds": round(time.time() - t0, 1), "decode_tok_s": s.get("decode_tok_s")}
                        f.write(json.dumps({**rec, "answer": r["content"]}) + "\n"); f.flush()
                        print(f"{name} {rec['form']} {'greedy' if not seed else f'seed {seed}'}: {'exact' if rec['exact'] else str(rec['wrong_lines']) + ' lines wrong; ' + rec['first']}, {rec['output_tokens']} tokens, {rec['decode_tok_s']} tok/s", flush=True)
    finally:
        srv.stop()


def ids(tokenizer: str, out: str):
    sys.path[:0] = [str(REPO)]
    from serve import server as S
    from serve.frontend import anthropic_to_messages
    from serve.test_server import MockEngine
    tok = S.load_tokenizer(Path(tokenizer)); svc = S.Service(MockEngine(tok, "ok", max_context=131072), tok, S.ChatTemplate(Path(tokenizer) / "chat_template.jinja"))
    d = Path(out); d.mkdir(parents=True, exist_ok=True)
    for name, (lang, text, old, new) in files().items():
        req = {"model": "copy", "max_tokens": 4096, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": ask_for(name, lang, text, old, new, False)}]}
        messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
        prompt, answer = svc.encode_prompt(messages, tools, kw), tok.encode(f"```{lang}\n{text.replace(old, new)}```")
        (d / f"{name}.prompt.ids").write_text(",".join(map(str, prompt))); (d / f"{name}.answer.ids").write_text(",".join(map(str, answer)))
        print(name, len(prompt), "tokens of prompt,", len(answer), "of answer; the prompt ends", repr(tok.decode(prompt[-12:])))


def table(paths):
    R = collections.defaultdict(dict)
    for p in paths:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l); R[r["model"], r["form"], r["file"]][r["seed"]] = r   # an answer made again replaces the first
    cell = lambda r: "exact" if r["exact"] else f"**{r['wrong_lines']} wrong**" if r["wrong_lines"] is not None else "**no file**"
    print("| Model, form | File | Greedy | Sampled, seeds 1 / 2 / 3 | First wrong line |\n|---|---|---|---|---|")
    for (m, form, name), v in R.items():
        bad = next((r for r in v.values() if not r["exact"]), None)
        print(f"| {m.split('-UD')[0]}, {form} | {name}{'' if name not in PLAIN else ' (does not repeat)'} | {cell(v[0]) if 0 in v else '–'} | {' / '.join(cell(v[s]) for s in sorted(v) if s)} | {bad['first'].replace('|', '¦')[:200] if bad else ''} |")
    for (m, form) in dict.fromkeys((m, f) for m, f, _ in R):
        for what, names in (("repetitive", lambda n: n not in PLAIN), ("the other two", lambda n: n in PLAIN)):
            v = [r for (mm, f, n), x in R.items() if (mm, f) == (m, form) and names(n) for r in x.values()]
            if v: print(f"{m}, {form}, {what}: {sum(r['exact'] for r in v)} of {len(v)} exact")


def often(prompt: list[int], answer: list[int], k: int = 4, times: int = 9) -> list[int]:
    """the answer's tokens whose K tokens before had come TIMES times or more, in the prompt and in the answer up to there"""
    text, came, out = prompt + answer, collections.Counter(), []
    for p in range(k - 1, len(text) - 1):
        key = tuple(text[p + 1 - k:p + 1])
        if p + 1 >= len(prompt) and came[key] >= times: out.append(p + 1 - len(prompt))
        came[key] += 1
    return out


def prob(dirs, db=False):
    print("| Model | File | Tokens | Perplexity of the right copy | Right token under 1% / under 0.1% | Not the likeliest | Chance of an exact copy, sampled |\n|---|---|---:|---:|---|---:|---:|")
    for d in map(Path, dirs):
        total, again = collections.Counter(), []
        for name in files():
            p = d / f"{name}.tsv"
            if not p.exists(): continue
            rows = [l.split("\t") for l in p.read_text().splitlines()]   # row, right token, its log-probability, the likeliest token, its probability, the right one's probability when sampled
            lp = [float(r[2]) for r in rows]; q = [float(r[5]) for r in rows]
            u1, u01, other = sum(x < math.log(.01) for x in lp), sum(x < math.log(.001) for x in lp), sum(r[1] != r[3] for r in rows)
            whole = math.exp(sum(math.log(x) for x in q)) if min(q) > 0 else 0.0
            if (d / f"{name}.prompt.ids").exists(): again += [lp[i] for i in often(*([int(x) for x in (d / f"{name}.{w}.ids").read_text().split(",")] for w in ("prompt", "answer")))]
            total.update(n=len(rows), u1=u1, u01=u01, other=other, lp=-sum(lp))
            if db:
                subprocess.run([sys.executable, str(Path.home() / "2gbvram/bench/record.py")], check=True, text=True, input=json.dumps({
                    "time": time.strftime("%F %T", time.localtime(p.stat().st_mtime)), "suite": "copy-prob", "tool": "nextprob", "test": name, "run": 1, "exit": 0, "model": d.name,
                    "n_tokens": len(rows), "perplexity": math.exp(-sum(lp) / len(lp)), "under_1": u1, "under_01": u01, "not_likeliest": other, "whole_sampled": whole}))
            print(f"| {d.name} | {name}{'' if name not in PLAIN else ' (does not repeat)'} | {len(rows):,} | {math.exp(-sum(lp) / len(lp)):.4f} | {u1} / {u01} | {other} | {100 * whole:.1f}% |")
        if total: print(f"| {d.name} | all | {total['n']:,} | {math.exp(total['lp'] / total['n']):.4f} | {total['u1']} / {total['u01']} | {total['other']} | |")
        if again: print(f"{d.name}: {len(again):,} of them after four tokens that had come nine times or more: {sum(x < math.log(.001) for x in again)} under 0.1%, the least likely {100 * math.exp(min(again)):.2f}%")


if __name__ == "__main__":
    what, rest = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if what == "show":
        for n, (lang, t, old, new) in files().items():
            if not rest: print(f"{n}: {len(t.splitlines())} lines, {len(t)} characters; {old!r} -> {new!r}")
            elif n == rest[0]: print(ask_for(n, lang, t, old, new, False))
    elif what == "run": run(rest)
    elif what == "ids": ids(*rest)
    elif what == "table": table(rest)
    elif what == "prob": prob([d for d in rest if d != "--db"], "--db" in rest)
    else: sys.exit(__doc__)
