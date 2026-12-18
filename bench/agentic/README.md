# The agentic tests

The tests of `docs/PLAN-2GB.md` ("The agentic tests", A1–F1) for the target use: the model on the 2 GB card as the
worker behind a coding agent, with long contexts, tool output and sampling. The results are in `docs/BENCH-2GB.md`.

| File | Runs on | Tests |
|---|---|---|
| `agentic.py` | the machine with the card | A1, A2, A3 (long contexts, the attention caches in host RAM), B1, B2 (multi-turn prompt caching), C1, C2, C3 (sampling and the draft, long answers with a thinking budget), D2 (the server's own tests), F1 (a session of hours) |
| `claude_tasks.py` | any machine with Claude Code | D1 (ten trivial edits), E3 (ten small coding tasks with unit tests), Claude Code against the server |

`agentic.py` starts `serve/server.py` with `strata-fourgbvram` for each test (`--kv-resident` and a 128k context for
the long ones), sends its requests to the Anthropic endpoint (`/v1/messages`, streamed) and reads the server's own
account of each one (`GET /metrics`). Only the standard library; the texts come from the repository's own files.

```bash
# on the card's machine: UD-Q4_K_M with its dense part in Q5_K
python3 bench/agentic/agentic.py all --engine build/strata-fourgbvram \
    --model Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --dense-type q5_k --tokenizer tok/qwen36/tokenizer --out agentic.jsonl
python3 bench/agentic/agentic.py f1 --hours 3 ... --out f1.jsonl

# a server for Claude Code to reach, then from the other machine
python3 serve/server.py --engine strata --config strata.json --host 0.0.0.0 --port 8097
python bench/agentic/claude_tasks.py --base-url http://HOST:8097 --model NAME --set d1 --out d1.jsonl
python bench/agentic/claude_tasks.py --base-url http://HOST:8097 --model NAME --set e3 --out e3.jsonl
```

The server's `preserve_thinking` is on in every test (`--no-preserve-thinking` turns it off): without it Qwen3.6's
template drops the empty thinking block of the turns since the chat's last user message once the next one comes, and
the prompt cache reads those turns again (`docs/BENCH-2GB.md`, Appendix O). `b1render.py` renders b1's prompts with
the server's code and a template, without an engine, and shows where each one differs from the one before.

Claude Code gets the file tools only (`Read`, `Edit`, `Write`, `Glob`, `Grep`, `LS`; no shell), in a throwaway
directory a task; the script checks each result itself. E1 (the quality gate, `bench/quality/run.py`) and E2 (KL on a
longer text) are measured with M4 (`docs/BENCH-2GB.md`, Appendix M).
