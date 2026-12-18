"""a2_lemonade.py - agentic test A2 (decode speed with 4k-120k tokens in the context) against an OpenAI-compatible
server, here Lemonade's llama.cpp: the same text (bench/agentic/agentic.py's corpus(1)), the same question, 3 runs a
size, a fresh tag at the prompt's start so no run reuses another's cache.  The server's own timings (llama.cpp's,
in the stream's last chunk) give the prompt and decode rates.  One JSON line a run to OUT."""
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # agentic.py, for corpus()
import agentic  # noqa: E402

URL, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SIZES = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "4096,16384,32768,65536,122880").split(",")]
RUNS = 3


def ask(content, max_tokens):
    body = {"model": MODEL, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
            "return_progress": True,   # progress chunks while the prompt is read: llama-server's 600 s timeout otherwise
            "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first, last, text = None, None, []
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            j = json.loads(data)
            last = j
            for ch in j.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece and first is None:
                    first = time.time()
                text.append(d.get("content") or "")
    t1 = time.time()
    return {"ttft_s": round(first - t0, 3) if first else None, "wall_s": round(t1 - t0, 3), "text": "".join(text),
            "usage": (last or {}).get("usage"), "timings": (last or {}).get("timings")}


text = agentic.corpus(1)
# characters a token on this text, from one request of about 8k tokens (its prompt read is the only cost)
import os
if os.environ.get("A2_RATIO"):   # the characters a token of an earlier calibration
    ratio = float(os.environ["A2_RATIO"])
    print(f"calibration: {ratio:.3f} characters a token (given)", flush=True)
else:
    cal = ask(text[:30000] + "\n\nReply with OK.", 1)
    ratio = 30000 / cal["usage"]["prompt_tokens"]
    print(f"calibration: {cal['usage']['prompt_tokens']} tokens for 30,000 characters, {ratio:.3f} a token", flush=True)
with open(OUT, "a", encoding="utf-8") as out:
    for n in SIZES:
        body = text[:int(n * ratio)]
        for run in range(1, RUNS + 1):
            q = f"[run {run} {time.time():.0f}]\n{body}\n\nIn one sentence: which file above is the longest?"
            r = ask(q, 64)
            t, u = r["timings"] or {}, r["usage"] or {}
            rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "test": "a2", "server": "lemonade", "model": MODEL,
                   "target": n, "run": run, "context": u.get("prompt_tokens"), "cached": t.get("cache_n"),
                   "ttft_s": r["ttft_s"], "prompt_ms": t.get("prompt_ms"),
                   "prompt_tok_s": round(t["prompt_per_second"], 1) if t.get("prompt_per_second") else None,
                   "decode_tok_s": round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None,
                   "output_tokens": t.get("predicted_n"), "draft_n": t.get("draft_n"),
                   "draft_accepted": t.get("draft_n_accepted"), "wall_s": r["wall_s"], "answer": r["text"][:200]}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(json.dumps({k: v for k, v in rec.items() if k not in ("answer", "time", "server", "model")}), flush=True)
