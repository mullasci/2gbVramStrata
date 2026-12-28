#!/usr/bin/env python3
"""What a request with tool_choice "none" reads again after a chat with tools, and whether its reply holds a call.

    none.py http://127.0.0.1:8096 [REPEATS]       (serve.sh; one JSON line a request)
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

base, repeats = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
ROOT = Path(__file__).resolve().parents[3]
STR = {"type": "string"}
TOOLS = [{"name": n, "description": d, "input_schema": {"type": "object", "properties": p, "required": list(p)}} for n, d, p in (
    ("read_file", "Read a file of the project.", {"path": STR}), ("list_files", "List a folder's files.", {"path": STR}),
    ("run_tests", "Run the project's tests.", {"pattern": STR}))]
TEXT = (ROOT / "serve" / "grammar.py").read_text() + (ROOT / "tools" / "vram_planner.py").read_text()[:16000]


def ask(messages, **kw):
    body = {"model": "m", "max_tokens": 200, "tools": TOOLS, "messages": messages, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
            "thinking": {"type": "disabled"}, **kw}
    t = time.time()
    with urllib.request.urlopen(urllib.request.Request(base + "/v1/messages", json.dumps(body).encode(), {
            "Content-Type": "application/json", "anthropic-version": "2023-06-01"}), timeout=1800) as r:
        b = json.load(r)
    text = "".join(c.get("text", "") for c in b["content"])
    u = b["usage"]
    print(json.dumps({"choice": (kw.get("tool_choice") or {}).get("type", "auto"), "seconds": round(time.time() - t, 1),
                      "read": u.get("input_tokens"), "cached": u.get("cache_read_input_tokens"), "stop": b["stop_reason"],
                      "calls": sum(c["type"] == "tool_use" for c in b["content"]), "call_as_text": "<tool_call>" in text,
                      "text": text[:160]}), flush=True)
    return text or "(a call)"


chat = [{"role": "user", "content": "Two files of my project:\n\n" + TEXT + "\n\nIn one sentence: what is the second one for?"}]
chat += [{"role": "assistant", "content": ask(chat, tool_choice={"type": "auto"}, system="You are a coding agent. Use the tools.")}]
ASK = ["Now list the files in serve/ and tell me which one parses tool calls.", "Run the tests that touch the planner, please.",
       "Open README.md and give me its first heading.", "Summarize this conversation so far in two sentences.",
       "Read tools/setup.py and tell me what it does."]
for k in range(repeats):
    ask(chat + [{"role": "user", "content": ASK[k % len(ASK)]}], tool_choice={"type": "none"}, system="You are a coding agent. Use the tools.")
