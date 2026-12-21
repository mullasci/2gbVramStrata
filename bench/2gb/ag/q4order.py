# q4order.py [ENGINE ARGS] - Qwen4 behind the server: a short chat, a 436-token tool prompt, a short one, the tool prompt again (the first build failed both tool prompts; with --no-graphs it did not).
import sys, os, json, argparse
sys.path.insert(0, os.path.expanduser("~/2gbvram/2gbVramStrata/bench/agentic"))
import agentic as A
from pathlib import Path
W = os.path.expanduser("~/2gbvram")
a = argparse.Namespace(engine=f"{W}/ag/build/strata-fourgbvram", model=f"{W}/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
    tokenizer=f"{W}/tok/qwen4/tokenizer", threads=10, port=8199, bind=None, dense_type=None, preserve_thinking=True,
    conversation_cache_mib=0, conversation_cache_slots=4)
logs = Path(f"{W}/q4order"); logs.mkdir(exist_ok=True)
srv = A.Server(a, "q4order", sys.argv[1:], logs)
q = [{"role": "user", "content": "Read the file README.md and tell me its first heading."}]
def show(tag, r): print(tag, json.dumps({k: r.get(k) for k in ("text", "prompt_tokens", "output_tokens", "decode_tok_s", "drafts_offered", "drafts_accepted")})[:500], flush=True)
try:
    for tag, msgs, tl in (("PLAIN0", [{"role": "user", "content": "Why is the sky blue? Answer in a short paragraph."}], None), ("TOOL1", q, A.TOOLS), ("PLAIN", [{"role": "user", "content": "Why is the sky blue? One sentence."}], None), ("TOOL2", q, A.TOOLS)):
        try: show(tag, srv.ask(msgs, tools=tl, max_tokens=120))
        except Exception as e: print(tag, "ERROR", e)
finally:
    srv.stop()
