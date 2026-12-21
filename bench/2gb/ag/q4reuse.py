# q4reuse.py - a prompt reused after a long answer (C3's failure): the same request three times, a different one
# between the second and the third; greedy, so the three answers must be the same.
import sys, os, json, argparse
sys.path.insert(0, os.path.expanduser("~/2gbvram/2gbVramStrata/bench/agentic"))
import agentic as A
from pathlib import Path
W = os.path.expanduser("~/2gbvram")
a = argparse.Namespace(engine=f"{W}/ag/build/strata-fourgbvram", model=f"{W}/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
    tokenizer=f"{W}/tok/qwen4/tokenizer", threads=10, port=8199, bind=None, dense_type=None, preserve_thinking=True,
    conversation_cache_mib=int(sys.argv[1]) if len(sys.argv) > 1 else 0, conversation_cache_slots=4)
logs = Path(f"{W}/q4reuse"); logs.mkdir(exist_ok=True)
srv = A.Server(a, "q4reuse", [], logs)
q = [{"role": "user", "content": "Write a Python class for a bank account with deposit, withdraw and a history of transactions."}]
o = [{"role": "user", "content": "Explain the difference between TCP and UDP for a beginner."}]
texts = []
try:
    for tag, m in (("A1", q), ("A2", q), ("B", o), ("A3", q)):
        try:
            r = srv.ask(m, max_tokens=300)
            print(tag, json.dumps({k: r.get(k) for k in ("prompt_tokens", "reused", "output_tokens", "decode_tok_s")}), flush=True)
            if tag[0] == "A": texts.append(r["text"])
        except Exception as e:
            print(tag, "ERROR", e, flush=True)
    print("SAME" if len(texts) == 3 and len(set(texts)) == 1 else "DIFFERENT", [len(t) for t in texts])
finally:
    srv.stop()
