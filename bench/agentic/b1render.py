"""Render b1's successive prompts with the server's own code, a chat template and a tokenizer (no engine) and report,
for each request, where its ids first differ from the request before, the previous prompt's length and its turn_at.

    PYTHONPATH=~/2gbvram/pylib python3 bench/agentic/b1render.py TOKENIZER_DIR/chat_template.jinja "(no answer)" [preserve]

The second argument is the text each answer is stored as (b1 stores the model's text; its tool calls left none).
"preserve" renders with the server's preserve_thinking (docs/BENCH-2GB.md, Appendix O)."""
import random, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "bench/agentic")]
from serve import server as S
from serve.frontend import anthropic_to_messages
from serve.test_server import MockEngine
import agentic as A

tok = S.load_tokenizer(Path(sys.argv[1]).parent)
svc = S.Service(MockEngine(tok, "ok", max_context=131072), tok, S.ChatTemplate(Path(sys.argv[1])))

class Fake:
    def count_tokens(self, text): return len(tok.encode(text))
svc.preserve_thinking = len(sys.argv) > 3
srv = Fake()

def ids_of(msgs, system):
    req = {"model": "b1", "max_tokens": 128, "system": system, "tools": A.TOOLS, "messages": msgs,
           "thinking": {"type": "disabled"}}
    messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
    return svc.encode_prompt(messages, tools, kw)

def turn_at(ids):
    return next((i for i in range(len(ids) - 1, 0, -1) if ids[i] in svc.turn_ids), -1)

rng = random.Random(1)
files = [p for p in sorted((REPO / "src").rglob("*.cpp")) + sorted((REPO / "serve").glob("*.py"))
         if p.stat().st_size > 20_000]
system = A.agent_system(srv, 24576, "b1-x")
msgs = [{"role": "user", "content": "Find where the engine picks its settings on a small card, and explain it."}]
prev = None
for turn in range(1, 21):
    f = files[rng.randrange(len(files))]
    want = rng.randint(1024, 3072)
    body = A.text_of_tokens(srv, f.read_text(encoding="utf-8", errors="replace"), want)
    tid = f"toolu_{turn:03d}"
    msgs.append({"role": "assistant", "content": [
        {"type": "text", "text": "Reading the next file."},
        {"type": "tool_use", "id": tid, "name": "read_file", "input": {"path": f.relative_to(REPO).as_posix()}}]})
    msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": body}]})
    ids = ids_of(msgs, system)
    same = 0
    if prev is not None:
        m = min(len(prev), len(ids))
        while same < m and prev[same] == ids[same]: same += 1
    ta = turn_at(ids)
    print(f"turn {turn:2d}: n={len(ids):6d} turn_at={ta:6d} common_with_prev={same:6d} prev_n={len(prev) if prev else 0:6d}"
          + (f"  prev[{same}:{same+6}]={tok.decode(prev[same:same+6])!r} now={tok.decode(ids[same:same+6])!r}" if prev and same < len(prev) else ""))
    prev = ids
    msgs.append({"role": "assistant", "content": sys.argv[2]})
    msgs.append({"role": "user", "content": "Go on."})
