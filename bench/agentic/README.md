# The agentic tests

The tests of `docs/PLAN-2GB.md` ("The agentic tests", A1–F1) for the target use: the model on the 2 GB card as the
worker behind a coding agent, with long contexts, tool output and sampling. The results are in `docs/BENCH-2GB.md`.

| File | Runs on | Tests |
|---|---|---|
| `agentic.py` | the machine with the card | A1, A2, A3 (long contexts, the attention caches in host RAM), a3w (A3 with the server's `warm_start`: new chats on a system prompt it keeps, also after a restart), B1, B2 (multi-turn prompt caching), B3 (what a new chat and a chat with another last message read again; `--serve` starts another checkout's server, to compare), C1, C2, C3 (sampling and the draft, long answers with a thinking budget), D2 (the server's own tests), F1 (a session of hours) |
| `claude_tasks.py` | any machine with Claude Code | D1 (ten trivial edits), E3 (ten small coding tasks with unit tests), Claude Code against the server |
| `a2_lemonade.py` | any machine | A2 against another server's OpenAI-compatible endpoint, for comparison (below); its runs are in `a2-lemonade.jsonl` |
| `gpumetrics.py` | a Linux machine with AMD integrated graphics | logs the firmware's `gpu_metrics` table (v2_1, as on the 7840HS) once a second: package and SoC power, the clocks actually run, temperatures, the throttle flags; `--dump` prints the raw table. Used to time Lemonade's slow state (below) |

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
directory a task; the script checks each result itself. E1 is the quality gate, `bench/quality/run.py` (`docs/BENCH-2GB.md`,
Appendix M), and E2, the distance from llama.cpp over 16,384 tokens of code, `bench/2gb/i5/e2.sh` (Appendix Z).

## A2 against Lemonade, for comparison

On 18 December 2026 A2 ran against another machine on the same network: Lemonade 2026.50.7 (its llama.cpp, Vulkan) in
a Proxmox VM on a Ryzen 7 7840HS whose integrated Radeon 780M holds the model in the system's DDR5-5600 (2 × 64 GB).
The model was `Qwen3.6-35B-A3B-MTP-GGUF-UD-Q4_K_XL` with its MTP draft; the card's A2 used UD-Q4_K_M with its dense
part in Q5_K. Same text (`corpus(1)`), same question, 3 runs a size, thinking off, the rates from llama.cpp's own
timings. The text is read from the repository when the script runs, so its token counts differ a little from the
card's run.

```bash
python bench/agentic/a2_lemonade.py http://HOST:13305/api/v1 Qwen3.6-35B-A3B-MTP-GGUF-UD-Q4_K_XL a2-lemonade.jsonl
```

Means of 3 runs, against the card's A2 (`--kv-resident 4096`, a 128k context):

| Context (Lemonade / card) | Lemonade prompt read | Lemonade decode | Lemonade time to first token | Card prompt read | Card decode | Card time to first token |
|---|---:|---:|---:|---:|---:|---:|
| 4,454 / 4,088 | 388 tok/s | 31.0 tok/s | 11.6 s | 118 tok/s | 25–28 tok/s | 34.5 s |
| 16,795 / 16,330 | 348 tok/s | 24.0 tok/s | 48.5 s | 107 tok/s | 22 tok/s | 152 s |
| 33,536 / 33,078 | 219 tok/s | 11.9 tok/s | 154 s | 96 tok/s | 16–17 tok/s | 344 s |
| 66,235 / 65,742 | 186 tok/s | 12.5 tok/s | 353 s | 80 tok/s | 10.8 tok/s | 821 s |
| 120,139 / — | 150 tok/s | 10.1 tok/s | 805 s | — | — | — |

**Only the first rows are at full speed.** About 3 minutes into continuous load the 7840HS drops into a slower state
and stays there until it has idled for a few minutes: the same 4,454-token prompt read at 388 tok/s at the start, at
251 tok/s (decode 12.7 tok/s) after the 120k runs, and at 388 tok/s again after 8 minutes idle. Four series of six
16k runs found the drop each time, 2¼ to 3¼ minutes in (359 → 236–240 tok/s reading, about 30 → 11–17 tok/s
decoding). The 16k row's third run and everything after it were in the slow state, so the 32k–120k rows are what the
machine sustains, not its best.

What the logs on the VM and the Proxmox host showed at the drop:

- before it, the package sat at its power limit (about 52 W), with the firmware's throttle flags set and the GPU's
  clock trimmed to 2,300–2,700 MHz;
- after it, the GPU ran at its full 2,700 MHz with the throttle flags mostly clear, 99.8% busy, yet did 35% less;
  package power fell to 46–48 W because the GPU was waiting, not because it was limited;
- the memory, fabric and SoC clocks stayed the same (2,800, 2,800 and 1,028 MHz in the firmware's table), and the
  host's CPU temperature (77–80 °C), clocks and load did not change;
- no other client used Lemonade during the runs (its request counter counted only these).

Ruled out: heat in the CPU or GPU, the power limit, other guests, the server's state (an idle pause restores the speed
without reloading the model) and the reported clocks. The likely cause is the memory itself heating up (more frequent
refreshes or the memory controller throttling), which would cut bandwidth without changing any reported clock and hit
decode hardest. It is not measured: the firmware blocks the DDR5 modules' temperature sensors (`spd5118` does not
attach on any SMBus port). A fan on the memory modules is the test left to make.

llama.cpp's server drops a request after 600 s with no output, which a 120k prompt read exceeds: `a2_lemonade.py` asks
for progress chunks (`return_progress`) to keep the connection open.
