#!/usr/bin/env python3
"""agentic.py - the agentic tests of docs/PLAN-2GB.md (A1-F1) against strata-fourgbvram behind serve/server.py.

It runs on the machine with the card.  Each test starts the server with the engine settings it needs (the card's own
otherwise), sends requests to its Anthropic endpoint (/v1/messages, streamed), and reads the server's own account of
each request (GET /metrics: prompt tokens, tokens reused from its caches, prompt and decode times, drafts offered and
taken).  One JSON line a measurement goes to --out; stdout has a line a measurement for people.  "others" in a line: how
many CPU threads the machine's other programs kept busy meanwhile; one or more, and the time is not the engine's alone.

    python3 bench/agentic/agentic.py a1 --engine BIN --model GGUF --tokenizer DIR --out a1.jsonl
    python3 bench/agentic/agentic.py all ...       # a1 a2 a3 b1 b2 b3 c1 c2 c3 d2, one after another

The tests (docs/PLAN-2GB.md, "The agentic tests"):
  a1  load at 16k, 32k, 64k and 128k context, the attention caches in host RAM: VRAM and RAM, and the same with
      --kv-resident 0 (no ring: caches that grow with the chat, in VRAM while 256 MiB of it stay free); --runs times
  a2  decode speed with 4k to 120k tokens already in the context (prompt read and decode rates)
  a3  time to the first token for a ~25k-token prompt shaped as an agent's (system text and tool schemas), cold and
      again with the same prefix
  a3w a3 with the server's "warm_start": the agent's system prompt kept, read once and pinned; new chats that begin with
      it, with side requests between them and after the server's restarts
  b1  20 turns, each adding 1-3k tokens of tool output: time to the first token and the tokens read a turn
  b2  an edited last message, and a side request between two turns: what the caches keep
  b3  a3's two requests, ten of b1's turns, their last message exchanged for another, and a new chat with the same system
      prompt: what each reads again of what the engine had read; every run a server of its own
  c1  decode speed and draft acceptance at temperature 1.0, top-k 20, top-p 0.95 against greedy
  c2  whether the draft changes what sampling gives: the first tokens' distribution with and without it
  c3  4k-8k-token answers with a thinking budget: the decode rate as the answer grows
  d2  the server's own tests (python3 -m unittest, serve/test_*.py)
  f1  a session of --hours hours of b1's turns: time to first token, decode rate, the engine's memory over time
D1 and E3 drive Claude Code against the server from another machine (bench/agentic/claude_tasks.py); E1 (the quality
gate) and E2 (KL on a longer text) are in docs/BENCH-2GB.md, Appendix M.

Only the standard library.  The texts come from the repository's own files, so a run is the same everywhere.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CTX_LONG = 131072          # the long tests' context
KV_RESIDENT = 4096         # attention-cache cells kept on the card when the rest is in host RAM


# ------------------------------------------------------------------ the texts

def corpus(seed: int = 0) -> str:
    """The repository's own text files, in an order fixed by `seed`, each under a header: a long, varied text for
    the long-context tests (code in several languages, docs, JSON)."""
    files = []
    for sub, pats in (("src", ("*.cpp", "*.hpp", "*.cu", "*.cuh")), ("serve", ("*.py",)), ("tools", ("*.py",)),
                      ("docs", ("*.md",)), ("bench", ("*.py", "*.sh"))):
        for pat in pats:
            files += sorted((REPO / sub).rglob(pat))
    files = [f for f in files if f.is_file() and f.stat().st_size < 400_000 and "archive" not in f.parts]
    random.Random(seed).shuffle(files)
    out = []
    for f in files:
        try:
            out.append(f"=== {f.relative_to(REPO).as_posix()} ===\n" + f.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return "\n".join(out)


def text_of_tokens(srv: "Server", text: str, n: int) -> str:
    """The start of `text` that is about n tokens long by the server's tokenizer (/v1/messages/count_tokens), within
    1%: a guess from the characters, then a few corrections."""
    lo, hi = 0, len(text)
    guess = min(hi, n * 3)
    for _ in range(12):
        got = srv.count_tokens(text[:guess])
        if abs(got - n) <= max(16, n // 100):
            return text[:guess]
        guess = max(1, min(hi, int(guess * n / max(1, got))))
    return text[:guess]


TOOLS = [  # the shape of a coding agent's tool schemas, so a3's and b1's prompts look like an agent's
    {"name": "read_file", "description": "Read a file of the repository. Returns its lines with their numbers.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"},
                                                       "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "grep", "description": "Search the repository's files for a regular expression.",
     "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"},
                                                       "glob": {"type": "string"}}, "required": ["pattern"]}},
    {"name": "edit_file", "description": "Replace an exact string of a file with another.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                                       "new": {"type": "string"}}, "required": ["path", "old", "new"]}},
    {"name": "run", "description": "Run a shell command in the repository and return its output.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"},
                                                       "timeout_s": {"type": "integer"}}, "required": ["command"]}},
]


def agent_system(srv: "Server", n: int, nonce: str) -> str:
    """About n tokens of system text in the shape of a coding agent's: instructions, then the project's docs as
    context.  `nonce` makes it a prompt no cache has seen."""
    head = (f"[session {nonce}]\nYou are a coding agent working in the 2gbVramStrata repository. Use the tools to "
            "read, search and edit files, and to run commands. Keep answers short. The project's documentation "
            "follows.\n\n")
    docs = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted((REPO / "docs").glob("*.md")))
    return text_of_tokens(srv, head + docs, n)


# ------------------------------------------------------------------ the server

def park_args(a) -> list[str]:
    """The engine's conversation cache: a chat's state parked in RAM while another request runs (off unless asked)."""
    if not a.conversation_cache_mib:
        return []
    return ["--conversation-cache-mib", str(a.conversation_cache_mib),
            "--conversation-cache-slots", str(a.conversation_cache_slots)]


class Server:
    """serve/server.py with strata-fourgbvram, started for a test and stopped after it."""

    def __init__(self, a, name: str, engine_args: list[str], log_dir: Path, config: dict | None = None):
        self.a, self.name, self.port, self.host = a, name, a.port, "127.0.0.1"
        self.log = log_dir / f"{name}.server.log"
        cfg = log_dir / f"{name}.cfg.json"
        cfg.write_text(json.dumps({
            "exe": a.engine, "args": ["--model", a.model, "--threads", str(a.threads)] + engine_args + park_args(a),
            "cwd": str(REPO), "tokenizer": a.tokenizer, "model_name": name, "display_name": name,
            "log": str(log_dir / f"{name}.engine.log"), "port": self.port,
            "preserve_thinking": a.preserve_thinking, **(config or {})}, indent=1))
        self.engine_args = engine_args
        bind = ["--host", a.bind] if a.bind else []
        self.proc = subprocess.Popen([sys.executable, "-m", "serve.server", "--engine", "strata", "--config", str(cfg),
                                      "--port", str(self.port)] + bind, cwd=a.serve or REPO, stdout=open(self.log, "w"),
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        t0, c0 = time.time(), cpu_s(self.proc.pid)
        while time.time() - t0 < 900:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server stopped: {self.tail()}")
            try:
                self.get("/v1/models")
                self.load_s = round(time.time() - t0, 1)
                self.load_others = others(c0, cpu_s(self.proc.pid), self.load_s)
                return
            except (OSError, http.client.HTTPException, RuntimeError):
                time.sleep(2)
        self.stop()
        raise RuntimeError(f"the server did not come up in 900 s: {self.tail()}")

    def tail(self, n: int = 3) -> str:
        try:
            return " | ".join(self.log.read_text(errors="replace").strip().splitlines()[-n:])[:600]
        except OSError:
            return ""

    def conn(self, timeout=3600):
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def get(self, path: str) -> dict:
        c = self.conn(30)
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()
        if r.status != 200:
            raise RuntimeError(f"GET {path}: {r.status} {body[:200]!r}")
        return json.loads(body)

    def post(self, path: str, body: dict) -> dict:
        c = self.conn()
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"POST {path}: {r.status} {data[:300]!r}")
        return json.loads(data)

    def count_tokens(self, text: str) -> int:
        r = self.post("/v1/messages/count_tokens",
                      {"model": self.name, "messages": [{"role": "user", "content": text}]})
        return int(r["input_tokens"])

    def engine_pid(self) -> int | None:
        """The engine's process: the server's session's strata-fourgbvram."""
        try:
            sid = os.getsid(self.proc.pid)
        except OSError:
            return None
        for p in Path("/proc").iterdir():
            if not p.name.isdigit():
                continue
            try:
                stat = (p / "stat").read_text()
                comm = stat[stat.index("(") + 1:stat.rindex(")")]
                fields = stat[stat.rindex(")") + 2:].split()
                if int(fields[3]) == sid and comm.startswith("strata-fourgbv"):
                    return int(p.name)
            except (OSError, ValueError, IndexError):
                continue
        return None

    def memory(self) -> dict:
        """The engine's resident memory now and at its peak (MiB), and the card's use (MiB)."""
        out = {"vram_mib": vram_used()}
        pid = self.engine_pid()
        if pid:
            try:
                st = (Path("/proc") / str(pid) / "status").read_text()
                for key, name in (("VmRSS", "rss_mib"), ("VmHWM", "rss_peak_mib")):
                    m = re.search(rf"^{key}:\s+(\d+) kB", st, re.M)
                    if m:
                        out[name] = round(int(m.group(1)) / 1024)
            except OSError:
                pass
        return out

    def stop(self):
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except OSError:
            pass
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass
            self.proc.wait(20)
        for _ in range(30):
            if (vram_used() or 0) < 100:
                break
            time.sleep(2)

    def ask(self, messages: list, system=None, max_tokens=64, thinking: int | None = None, sampling: dict | None = None,
            tools: list | None = None, timings: bool = False) -> dict:
        """One request to /v1/messages, streamed.  `thinking`: None off, else a budget in tokens.  Returns the time
        to the first token and to the end as the client saw them, the text, and the server's record of it."""
        body = {"model": self.name, "max_tokens": max_tokens, "messages": messages, "stream": True,
                "thinking": {"type": "disabled"} if thinking is None else {"type": "enabled", "budget_tokens": thinking}}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = tools
        if sampling:
            body.update(sampling)
        c, c0 = self.conn(), cpu_s(self.proc.pid)
        t0 = time.time()
        c.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"/v1/messages: {r.status} {r.read()[:300]!r}")
        first, text, think, stamps, event = None, [], [], [], None
        for raw in r:
            line = raw.decode("utf-8", "replace").rstrip("\n")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event == "content_block_delta":
                d = json.loads(line[5:]).get("delta", {})
                now = time.time()
                if first is None:
                    first = now
                if timings:
                    stamps.append(now - t0)
                text.append(d.get("text", "") or d.get("partial_json", ""))
                think.append(d.get("thinking", ""))
            elif line.startswith("data:") and event == "message_stop":
                break
        t1 = time.time()
        rec = self.get("/metrics").get("requests") or [{}]
        s = rec[0]
        out = {"ttft_s": round(first - t0, 3) if first else None, "wall_s": round(t1 - t0, 3),
               "text": "".join(text), "thinking_chars": len("".join(think)),
               "prompt_tokens": s.get("prompt_total") or s.get("prompt_tokens"), "reused": s.get("reused"),
               "prompt_read": s.get("prompt_read"), "prompt_ms": s.get("prompt_ms"),
               "output_tokens": s.get("output_tokens"), "decode_tok_s": s.get("decode_tok_s"),
               "drafts_offered": s.get("drafts_offered"), "drafts_accepted": s.get("drafts_accepted"),
               "server_ttft_s": s.get("ttft_s"), "others": others(c0, cpu_s(self.proc.pid), t1 - t0)}
        if timings:
            out["stamps"] = stamps
        return out


def cpu_s(sid: int) -> tuple[float, float]:
    """Seconds of CPU used so far: by everything on the machine, and by the processes of one session."""
    own = 0
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                f = (p / "stat").read_text().rsplit(")", 1)[1].split()
            except (OSError, IndexError):   # it has just ended
                continue
            own += int(f[11]) + int(f[12]) if int(f[3]) == sid else 0
    every = sum(map(int, Path("/proc/stat").read_text().split(None, 4)[1:4]))
    return every / os.sysconf("SC_CLK_TCK"), own / os.sysconf("SC_CLK_TCK")


def others(before: tuple[float, float], after: tuple[float, float], seconds: float) -> float:
    """The CPU threads that all but the session kept busy between two cpu_s()."""
    return round((after[0] - before[0] - after[1] + before[1]) / max(seconds, 0.1), 2)


def vram_used() -> int | None:
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=20).stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


# ------------------------------------------------------------------ recording

class Out:
    def __init__(self, path: Path, a):
        self.f = open(path, "a", encoding="utf-8")
        self.base = {"model": Path(a.model).name, "engine": Path(a.engine).name, "dense_type": a.dense_type,
                     "preserve_thinking": a.preserve_thinking}
        if a.serve:
            self.base["serve"] = str(a.serve)
        if a.conversation_cache_mib:
            self.base.update(conversation_cache_mib=a.conversation_cache_mib,
                             conversation_cache_slots=a.conversation_cache_slots)

    def __call__(self, test: str, **kw):
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "test": test, **self.base, **kw}
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()
        short = {k: v for k, v in kw.items() if k not in ("text", "stamps", "answers") and v is not None}
        print(f"{test}: {json.dumps(short)[:400]}", flush=True)


def base_args(a) -> list[str]:
    return ["--dense-type", a.dense_type] if a.dense_type else []


def long_args(a, ctx=CTX_LONG) -> list[str]:
    return base_args(a) + ["--max-context", str(ctx), "--kv-resident", str(KV_RESIDENT)]


# ------------------------------------------------------------------ the tests

def t_a1(a, out, logs):
    """Load at 16k-128k context, the caches in host RAM with a ring in VRAM (--kv-resident) and, for comparison, without
    one (--kv-resident 0: a card under 3 GiB has one unless told)."""
    for run in range(1, a.runs + 1):
        for where in ("host", "vram"):
            for ctx in (16384, 32768, 65536, 131072):
                args = base_args(a) + ["--max-context", str(ctx), "--kv-resident", str(KV_RESIDENT if where == "host" else 0)]
                idle = vram_used()
                try:
                    srv = Server(a, f"a1-{where}-{ctx}-{run}", args, logs)
                except RuntimeError as e:
                    out("a1", run=run, where=where, ctx=ctx, loaded=False, error=str(e)[-300:])
                    continue
                try:
                    r = srv.ask([{"role": "user", "content": "Say hello in five words."}], max_tokens=16)
                    mem = srv.memory()
                    out("a1", run=run, where=where, ctx=ctx, loaded=True, load_s=srv.load_s, others=srv.load_others,
                        answered=bool(r["text"]), vram_over_idle_mib=(mem["vram_mib"] or 0) - (idle or 0), **mem)
                except RuntimeError as e:
                    out("a1", run=run, where=where, ctx=ctx, loaded=True, answered=False, error=str(e)[-300:])
                finally:
                    srv.stop()


def t_a2(a, out, logs):
    """Decode with 4k-120k tokens in the context: one fresh prompt a size and run (a nonce at its start)."""
    srv = Server(a, "a2", long_args(a), logs)
    try:
        text = corpus(1)
        for n in (4096, 16384, 32768, 65536, 122880):
            body = text_of_tokens(srv, text, n)
            for run in range(1, a.runs + 1):
                q = f"[run {run} {time.time():.0f}]\n{body}\n\nIn one sentence: which file above is the longest?"
                r = srv.ask([{"role": "user", "content": q}], max_tokens=64)
                pr = r["prompt_read"] or r["prompt_tokens"]
                out("a2", context=r["prompt_tokens"], run=run, ttft_s=r["ttft_s"], prompt_ms=r["prompt_ms"],
                    prompt_tok_s=round(pr / (r["prompt_ms"] / 1000), 1) if r["prompt_ms"] else None,
                    decode_tok_s=r["decode_tok_s"], output_tokens=r["output_tokens"], **srv.memory())
    finally:
        srv.stop()


def t_a3(a, out, logs):
    """Time to the first token for a ~25k-token agent prompt: cold (a prefix no cache has), then the same prefix with
    another question."""
    srv = Server(a, "a3", long_args(a), logs)
    try:
        for run in range(1, a.runs + 1):
            system = agent_system(srv, 24576, f"a3-{run}-{time.time():.0f}")
            for turn, q in enumerate(("Which test checks the planner's VRAM sums?",
                                      "Name the file that holds the Pascal products."), 1):
                r = srv.ask([{"role": "user", "content": q}], system=system, tools=TOOLS, max_tokens=64)
                out("a3", run=run, turn=turn, prompt_tokens=r["prompt_tokens"], reused=r["reused"],
                    ttft_s=r["ttft_s"], prompt_ms=r["prompt_ms"], decode_tok_s=r["decode_tok_s"],
                    others=r["others"])
    finally:
        srv.stop()


def t_a3w(a, out, logs):
    """a3 with "warm_start": the server keeps the start of the last long prompt with tools, reads it when it starts and pins
    it.  One request as a3's first; the server again, which reads the start and saves it to a file; --runs rounds of a new
    chat, a side request and another new chat; and --runs more starts, which take it from the file, each with a new chat."""
    for f in logs.glob("a3w.cfg.warm-start*"):   # what an earlier test kept
        f.unlink()
    logs_kept = []

    def start(run: int, step: str) -> Server:
        t0 = time.time()
        srv = Server(a, "a3w", long_args(a), logs, {"warm_start": True})
        logs_kept.append(f"{step.replace(' ', '-')}-{run}")
        if step == "kept":
            return srv
        while time.time() - t0 < 1800 and srv.proc.poll() is None:
            m = re.search(r"the (\d+)-token prompt start is pinned from \S+ \((\d+) MiB, ([\d.]+) s\)", srv.log.read_text(errors="replace"))
            if m:
                out("a3w", run=run, step=step, ready_s=round(time.time() - t0, 1), pinned_tokens=int(m[1]), pinned_mib=int(m[2]), pin_s=float(m[3]))
                return srv
            time.sleep(0.2)
        srv.stop()   # nobody else has it yet: left running, it keeps the card
        raise RuntimeError(f"no prompt start was pinned: {srv.tail()}")

    def stop(srv: Server):
        srv.stop()
        srv.log.rename(srv.log.with_name(f"a3w.server.{logs_kept[-1]}.log"))

    def chat(srv: Server, run: int, step: str, q: str, side: bool = False):
        r = srv.ask([{"role": "user", "content": q}], system=None if side else system, tools=None if side else TOOLS, max_tokens=64)
        out("a3w", run=run, step=step, prompt_tokens=r["prompt_tokens"], reused=r["reused"], ttft_s=r["ttft_s"],
            prompt_ms=r["prompt_ms"], decode_tok_s=r["decode_tok_s"], others=r["others"], text=r["text"])

    ask = "Which test checks the planner's VRAM sums?"
    srv = start(1, "kept")
    try:
        system = agent_system(srv, 24576, f"a3w-{time.time():.0f}")
        chat(srv, 1, "the first request", ask)
        if not (logs / "a3w.cfg.warm-start").exists():
            raise RuntimeError("the server kept no prompt start")
    finally:
        stop(srv)
    srv = start(1, "read again")
    try:
        for run in range(1, a.runs + 1):
            chat(srv, run, "a new chat", ask)
            chat(srv, run, "a side request", "What is 17 times 23?", side=True)
            chat(srv, run, "a new chat after it", "Name the file that holds the Pascal products.")
    finally:
        stop(srv)
    for run in range(1, a.runs + 1):
        srv = start(run, "from the file")
        try:
            chat(srv, run, "a new chat after a restart", ask)
        finally:
            stop(srv)


def tool_turns(srv: Server, n_turns: int, rng: random.Random, system: str | None = None, msgs: list | None = None):
    """b1's conversation, a generator: each turn the assistant asks for a file and the user returns 1-3k tokens of
    it, then the model answers.  Yields (turn, request result, the tokens the turn added).  `msgs`, a chat to go on
    with under `system`, grows as the turns do."""
    files = [p for p in sorted((REPO / "src").rglob("*.cpp")) + sorted((REPO / "serve").glob("*.py"))
             if p.stat().st_size > 20_000]
    if msgs is None:
        system = agent_system(srv, 24576, f"b1-{time.time():.0f}")
        msgs = [{"role": "user", "content": "Find where the engine picks its settings on a small card, and explain it."}]
    for turn in range(1, n_turns + 1):
        f = files[rng.randrange(len(files))]
        want = rng.randint(1024, 3072)
        body = text_of_tokens(srv, f.read_text(encoding="utf-8", errors="replace"), want)
        tid = f"toolu_{turn:03d}"
        msgs.append({"role": "assistant", "content": [
            {"type": "text", "text": "Reading the next file."},
            {"type": "tool_use", "id": tid, "name": "read_file", "input": {"path": f.relative_to(REPO).as_posix()}}]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": body}]})
        r = srv.ask(msgs, system=system, tools=TOOLS, max_tokens=128)
        yield turn, r, want
        msgs.append({"role": "assistant", "content": r["text"] or "(no answer)"})
        msgs.append({"role": "user", "content": "Go on."})


def t_b1(a, out, logs):
    """20 turns of tool output: the tokens read a turn should be the turn's own, not the whole context."""
    srv = Server(a, "b1", long_args(a), logs)
    try:
        for turn, r, added in tool_turns(srv, 20, random.Random(1)):
            out("b1", turn=turn, added_tokens=added, prompt_tokens=r["prompt_tokens"], reused=r["reused"],
                read=(r["prompt_tokens"] or 0) - (r["reused"] or 0), ttft_s=r["ttft_s"], prompt_ms=r["prompt_ms"],
                decode_tok_s=r["decode_tok_s"])
    finally:
        srv.stop()


def t_b2(a, out, logs):
    """The caches across an edited last message, and across a side request between two turns."""
    srv = Server(a, "b2", long_args(a), logs)
    try:
        system = agent_system(srv, 16384, f"b2-{time.time():.0f}")
        base = [{"role": "user", "content": "Summarize what docs/PLAN-2GB.md plans for M5."}]
        r0 = srv.ask(base, system=system, tools=TOOLS, max_tokens=64)
        out("b2", step="first", prompt_tokens=r0["prompt_tokens"], reused=r0["reused"], ttft_s=r0["ttft_s"])
        edited = [{"role": "user", "content": "Summarize what docs/PLAN-2GB.md plans for M6."}]
        r1 = srv.ask(edited, system=system, tools=TOOLS, max_tokens=64)
        out("b2", step="edited last message", prompt_tokens=r1["prompt_tokens"], reused=r1["reused"],
            ttft_s=r1["ttft_s"])
        conv = edited + [{"role": "assistant", "content": r1["text"] or "-"},
                         {"role": "user", "content": "And what does it say about the attention caches?"}]
        r2 = srv.ask(conv, system=system, tools=TOOLS, max_tokens=64)
        out("b2", step="next turn", prompt_tokens=r2["prompt_tokens"], reused=r2["reused"], ttft_s=r2["ttft_s"])
        r3 = srv.ask([{"role": "user", "content": "What is 17 times 23?"}], max_tokens=16)
        out("b2", step="side request", prompt_tokens=r3["prompt_tokens"], reused=r3["reused"], ttft_s=r3["ttft_s"])
        conv += [{"role": "assistant", "content": r2["text"] or "-"},
                 {"role": "user", "content": "Which milestone comes last?"}]
        r4 = srv.ask(conv, system=system, tools=TOOLS, max_tokens=64)
        out("b2", step="turn after the side request", prompt_tokens=r4["prompt_tokens"], reused=r4["reused"],
            ttft_s=r4["ttft_s"])
    finally:
        srv.stop()


def t_b3(a, out, logs):
    """What the engine reads again when a request leaves the last one's prompt early: at the end of the system prompt, right
    after another question on it and after a long chat, and at the last message."""
    for run in range(1, a.runs + 1):
        srv = Server(a, "b3", long_args(a), logs)
        try:
            system = agent_system(srv, 24576, f"b3-{run}-{time.time():.0f}")

            def record(step: str, r: dict, **kw):
                out("b3", run=run, step=step, prompt_tokens=r["prompt_tokens"], reused=r["reused"],
                    read=(r["prompt_tokens"] or 0) - (r["reused"] or 0), ttft_s=r["ttft_s"], prompt_ms=r["prompt_ms"],
                    decode_tok_s=r["decode_tok_s"], others=r["others"], **kw)

            def ask(step: str, messages: list):
                record(step, srv.ask(messages, system=system, tools=TOOLS, max_tokens=64))

            ask("the first request", [{"role": "user", "content": "Which test checks the planner's VRAM sums?"}])
            msgs = [{"role": "user", "content": "Find where the engine picks its settings on a small card, and explain it."}]
            ask("another question", msgs)
            for turn, r, added in tool_turns(srv, 10, random.Random(1), system, msgs):
                record("a turn", r, turn=turn, added_tokens=added)
            asked = msgs[:-2]   # the last turn's request: what follows is the model's answer to it and the next "Go on."
            last = {"type": "tool_result", "tool_use_id": asked[-1]["content"][0]["tool_use_id"],
                    "content": "Stopped by the user. Say what you have found so far."}
            ask("another last message", asked[:-1] + [{"role": "user", "content": [last]}])
            ask("a new chat", [{"role": "user", "content": "Name the file that holds the Pascal products."}])
            out("b3", run=run, step="memory", **srv.memory())
        finally:
            srv.stop()


PROMPTS = {  # the benchmark's p1-p3 as chat text
    "p1": "Why is the sky blue? Answer in a short paragraph.",
    "p2": "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
    "p3": "Explain the difference between TCP and UDP for a beginner.",
}
SAMPLED = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}


def t_c1(a, out, logs):
    """Decode rate and draft acceptance, greedy and at the worker's sampling."""
    srv = Server(a, "c1", base_args(a), logs)
    try:
        for run in range(1, a.runs + 1):
            for mode, s in (("greedy", None), ("sampled", dict(SAMPLED, seed=run))):
                for p, q in PROMPTS.items():
                    r = srv.ask([{"role": "user", "content": q}], max_tokens=256, sampling=s)
                    acc = (r["drafts_accepted"] / r["drafts_offered"]) if r["drafts_offered"] else None
                    out("c1", mode=mode, prompt=p, run=run, decode_tok_s=r["decode_tok_s"],
                        output_tokens=r["output_tokens"], drafts_offered=r["drafts_offered"],
                        drafts_accepted=r["drafts_accepted"], acceptance=round(acc, 3) if acc is not None else None)
    finally:
        srv.stop()


def chi2_sf(x: float, k: int) -> float:
    """P(X >= x) for a chi-squared variable of k degrees of freedom (the regularized upper incomplete gamma)."""
    if x <= 0:
        return 1.0
    s, a_ = x / 2.0, k / 2.0
    if s < a_ + 1:   # the series for the lower part
        term = total = 1.0 / a_
        n = 1
        while n < 1000:
            term *= s / (a_ + n)
            total += term
            if term < total * 1e-12:
                break
            n += 1
        return max(0.0, 1.0 - total * math.exp(-s + a_ * math.log(s) - math.lgamma(a_)))
    b = s + 1 - a_   # the continued fraction for the upper part (Lentz)
    c, d = 1e300, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a_)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        h *= d * c
        if abs(d * c - 1) < 1e-12:
            break
    return min(1.0, math.exp(-s + a_ * math.log(s) - math.lgamma(a_)) * h)


C2_PROMPTS = {  # "fruit": nearly one answer (Qwen3.6 gave "apple" 300 times of 300); "story": many first words
    "fruit": "Name one fruit. Answer with the word only.",
    "story": "Write the opening sentence of a short story. Answer with the sentence only.",
}


def t_c2(a, out, logs):
    """Sampling with and without the draft: --samples answers of a few tokens each way and prompt (--c2-prompts),
    seeds 1..N; the first word's and the whole answer's distributions compared (chi-squared on the shared
    categories, and the total variation distance)."""
    names = [p for p in a.c2_prompts.split(",") if p]
    got = {p: {} for p in names}
    for mode, extra in (("draft", []), ("no draft", ["--no-draft"])):
        srv = Server(a, f"c2-{mode.replace(' ', '')}", base_args(a) + extra, logs)
        try:
            for p in names:
                ans = []
                for seed in range(1, a.samples + 1):
                    r = srv.ask([{"role": "user", "content": C2_PROMPTS[p]}], max_tokens=4,
                                sampling=dict(SAMPLED, seed=seed))
                    ans.append(r["text"].strip())
                got[p][mode] = ans
        finally:
            srv.stop()
    for p in names:
        c2_compare(out, a, p, got[p])


def c2_compare(out, a, prompt, got):
    for depth, key in ((1, lambda t: t.split()[0].lower() if t.split() else ""), (3, lambda t: t.lower())):
        ca, cb = {}, {}
        for t in got["draft"]:
            ca[key(t)] = ca.get(key(t), 0) + 1
        for t in got["no draft"]:
            cb[key(t)] = cb.get(key(t), 0) + 1
        cats = sorted(set(ca) | set(cb))
        na, nb = sum(ca.values()), sum(cb.values())
        tv = 0.5 * sum(abs(ca.get(c, 0) / na - cb.get(c, 0) / nb) for c in cats)
        # categories under 5 expected in either sample pooled into one
        big = [c for c in cats if (ca.get(c, 0) + cb.get(c, 0)) * min(na, nb) / (na + nb) >= 5]
        rows = [(ca.get(c, 0), cb.get(c, 0)) for c in big]
        rest = (na - sum(x for x, _ in rows), nb - sum(y for _, y in rows))
        if rest[0] + rest[1] > 0:
            rows.append(rest)
        x2 = 0.0
        for x, y in rows:
            tot = x + y
            ex, ey = tot * na / (na + nb), tot * nb / (na + nb)
            x2 += (x - ex) ** 2 / ex + (y - ey) ** 2 / ey
        dof = max(1, len(rows) - 1)
        out("c2", prompt=prompt, depth="first word" if depth == 1 else "whole answer", samples=a.samples,
            categories=len(cats),
            tv_distance=round(tv, 3), chi2=round(x2, 2), dof=dof, p_value=round(chi2_sf(x2, dof), 4),
            draft_top=sorted(ca.items(), key=lambda kv: -kv[1])[:5],
            nodraft_top=sorted(cb.items(), key=lambda kv: -kv[1])[:5])


def t_c3(a, out, logs):
    """Long answers with a thinking budget: the decode rate in windows of 512 tokens as the answer grows."""
    srv = Server(a, "c3", long_args(a, 32768), logs)
    try:
        q = ("Design, in detail, a plan to port a C++ inference engine to a new GPU architecture: the kernels to "
             "write, the tests, the risks, and a week-by-week schedule. Think it through first.")
        for run in range(1, a.runs + 1):
            r = srv.ask([{"role": "user", "content": q}], max_tokens=8192, thinking=6000,
                        sampling=dict(SAMPLED, seed=run), timings=True)
            st = r["stamps"]
            rates = []   # deltas are about a token each
            for i in range(512, len(st), 512):
                dt = st[i] - st[i - 512]
                rates.append(round(512 / dt, 1) if dt > 0 else None)
            out("c3", run=run, output_tokens=r["output_tokens"], deltas=len(st), thinking_chars=r["thinking_chars"],
                decode_tok_s=r["decode_tok_s"], rate_by_512=rates, ttft_s=r["ttft_s"])
    finally:
        srv.stop()


def t_d2(a, out, logs):
    """The server's own tests, as the repository runs them (unittest)."""
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "serve", "-p", "test_*.py", "-t", "."],
                       cwd=REPO, capture_output=True, text=True, timeout=7200)
    (logs / "d2.unittest.txt").write_text(p.stdout + p.stderr)
    tail = (p.stderr.strip().splitlines() or [""])[-3:]
    m = re.search(r"Ran (\d+) tests", p.stderr)
    fails = re.search(r"failures=(\d+)", p.stderr)
    errs = re.search(r"errors=(\d+)", p.stderr)
    skips = re.search(r"skipped=(\d+)", p.stderr)
    out("d2", exit=p.returncode, ran=int(m.group(1)) if m else None, failures=int(fails.group(1)) if fails else 0,
        errors=int(errs.group(1)) if errs else 0, skipped=int(skips.group(1)) if skips else 0,
        seconds=round(time.time() - t0), tail=" | ".join(tail))


def t_f1(a, out, logs):
    """b1's turns for --hours hours, a new conversation when one passes 100k tokens."""
    srv = Server(a, "f1", long_args(a), logs)
    t_end = time.time() + a.hours * 3600
    session, rng = 0, random.Random(7)
    try:
        while time.time() < t_end:
            session += 1
            for turn, r, added in tool_turns(srv, 200, rng):
                out("f1", session=session, turn=turn, elapsed_min=round((time.time() - (t_end - a.hours * 3600)) / 60, 1),
                    prompt_tokens=r["prompt_tokens"], read=(r["prompt_tokens"] or 0) - (r["reused"] or 0),
                    ttft_s=r["ttft_s"], decode_tok_s=r["decode_tok_s"], **srv.memory())
                if time.time() >= t_end or (r["prompt_tokens"] or 0) > 100_000:
                    break
    finally:
        srv.stop()


TESTS = {"a1": t_a1, "a2": t_a2, "a3": t_a3, "a3w": t_a3w, "b1": t_b1, "b2": t_b2, "b3": t_b3, "c1": t_c1, "c2": t_c2,
         "c3": t_c3, "d2": t_d2, "f1": t_f1}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tests", nargs="+", help=" ".join(TESTS) + ", or all (every one but f1)")
    ap.add_argument("--engine", required=True, help="the strata-fourgbvram binary")
    ap.add_argument("--model", required=True, help="the GGUF")
    ap.add_argument("--tokenizer", required=True, help="the model's tokenizer directory, as the server takes it")
    ap.add_argument("--dense-type", default=None, help="--dense-type for the engine (q5_k for UD-Q4_K_M)")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--bind", default=None, help="the server's --host (default: its own)")
    ap.add_argument("--no-preserve-thinking", dest="preserve_thinking", action="store_false",
                    help="the server's preserve_thinking off (it is on by default, as on a card under 3 GiB): Qwen3.6's "
                         "template then drops the empty thinking block of the turns since the last user message "
                         "once the next one comes, and the prompt cache reads them again (the first b1 run)")
    ap.add_argument("--conversation-cache-mib", type=int, default=0,
                    help="the engine's conversation cache, MiB of RAM (default 0: off, the engine's own default)")
    ap.add_argument("--conversation-cache-slots", type=int, default=4, help="how many chats it parks")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--samples", type=int, default=300, help="c2's answers each way")
    ap.add_argument("--c2-prompts", default="fruit,story", help="c2's prompts, of " + ",".join(C2_PROMPTS))
    ap.add_argument("--hours", type=float, default=3.0, help="f1's length")
    ap.add_argument("--serve", type=Path, default=None,
                    help="another checkout whose serve/ to start, to compare with; the texts stay this one's")
    ap.add_argument("--out", required=True, help="JSON lines, appended")
    ap.add_argument("--logs", default=None, help="the servers' logs and configs (default: beside --out)")
    a = ap.parse_args(argv)
    names = [t for t in TESTS if t != "f1"] if a.tests == ["all"] else a.tests
    bad = [t for t in names if t not in TESTS]
    if bad:
        ap.error(f"unknown tests: {bad}")
    logs = Path(a.logs or Path(a.out).with_suffix(".logs"))
    logs.mkdir(parents=True, exist_ok=True)
    out = Out(Path(a.out), a)
    for t in names:
        try:
            TESTS[t](a, out, logs)
        except Exception as e:   # one test's failure is recorded, and the next one runs
            out(t, error=f"{type(e).__name__}: {e}"[-500:])


if __name__ == "__main__":
    main()
