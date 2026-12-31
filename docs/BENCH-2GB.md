# Measured on a card of two gigabytes

## 1. What this page is

What this fork's engine does on the machine it is made for: a Hewlett Packard Enterprise ProLiant ML350 server of the
ninth generation, with an NVIDIA GeForce GTX 1050 graphics card of two gigabytes that drives no display, one Intel Xeon
E5-2640 v4 processor (10 cores, 20 threads) and 64 gigabytes of main memory on four channels. The models are
Qwen3.6-35B-A3B and Qwen4-35B-A3B, two mixture-of-experts models; the target use is agentic coding, the model as the
worker behind a coding agent with long contexts ([docs/PLAN-2GB.md](PLAN-2GB.md)). Every number was measured on that
machine; nothing is estimated unless it says so, and every table names the build of this repository that reproduces
it, with the scripts in [bench/2gb/](../bench/2gb/).

The sections below tell what was tried, in order, and what came of it. Each ends with a link to an appendix that has
every run behind it: the tables of each run, the means and spreads, the profiles and the commands. The abbreviations
and test names they use are defined in [Appendix A](#appendix-a).

## 2. The numbers that matter now

The engine on the GTX 1050 with no flags but the ones shown, the cores at their turbo clocks, MMQ builds, 3 runs each, the
mean: section 4.21's build of 23 December 2026 ([Appendix X](#appendix-x)), the engine of 29 December for Qwen4 UD-Q3_K_XL
([Appendix AG](#appendix-ag)), and that of 30 December for Qwen4 UD-Q4_K_M ([Appendix AH](#appendix-ah)). llama.cpp's rows
are from 17 to 23 December ([Appendix D](#appendix-d), [Appendix L](#appendix-l), [Appendix W](#appendix-w)):

| Model file | Decode p1 / p2 / p3, tok/s | Decode without the draft, p2 | plong: prompt read / decode after it | Same answer every run |
|---|---|---:|---|---|
| Qwen3.6 UD-Q2_K_XL | 42.6 / 46.9 / 45.2 | 31.9 | 226.2 / 41.4 | yes |
| **Qwen3.6 UD-Q4_K_M, `--dense-type q5_k`** (the one to use) | **42.1 / 47.1 / 44.9** | 30.6 | 208.3 / 41.4 | yes |
| Qwen4 UD-IQ2_XS, with its draft and the head ring (M7) | 21.2 / 23.7 / 22.3 | 19.2 | 138.1 / 22.8 | yes |
| Qwen4 UD-Q3_K_XL, `--dense-type q5_k`, with its draft (29 December) | 22.4 / 25.8 / 23.0 | 19.3 | 136.3 / 23.3 | yes |
| Qwen4 UD-Q4_K_M, `--dense-type q5_k --dense-q6-mib 62`, with its draft (30 December) | 20.8 / 26.4 / 23.5 | 19.9 (p1) | 127.2 / 22.6 | yes |
| llama.cpp 3cf0325, `-ub 128`, FA on (Qwen3.6 UD-Q2_K_XL), with its MTP draft | 19.2 / 20.4 / 19.8 | 15.4 | 79.2 / 15.4 (without the draft) | yes |
| llama.cpp 3cf0325 on the CPU alone (Qwen3.6 UD-Q2_K_XL, 1 run) | not measured | 12.9 | not measured (43.1 on 512 tokens) | — |
| llama.cpp 3cf0325 on the CPU alone (Qwen4 UD-IQ2_XS) | not measured | 10.1 | not measured (35.6 on 512 tokens, 33.4 on 4,096) | — |

- **Since 29 December prompts are read faster than the table says** (section 4.30): plong at 224.7 tok/s with Qwen3.6 UD-Q4_K_M
  and at 153.8 with Qwen4 UD-IQ2_XS. Qwen4 writes p1 / p2 / p3 at 20.6 / 27.0 / 22.4 tok/s. The other rows, Qwen3.6's longest
  prompt and the waiting times below were not measured again.
- **Qwen4 has three files to choose from.** UD-IQ2_XS reads fastest. UD-Q4_K_M with `--dense-type q5_k --dense-q6-mib 62`
  reads 12 to 17% slower and is closest to the reference, llama.cpp with UD-Q4_K_M: a KL of 0.018 (section 4.32). UD-Q3_K_XL
  lies between them: 9 to 10% slower than UD-IQ2_XS, and a KL of 0.041 where that one has 0.090 (section 4.31). All three
  write about as fast.
- **The engine decodes 2.2–2.3× faster than llama.cpp with the same draft on the same card**, 2.1× faster without a
  draft on either side, and reads a long prompt 2.6–2.9× faster ([Appendix W](#appendix-w)). Until 23 December this page
  said 2.7–3.0×: that set the engine with its draft against llama.cpp without one.
- **A prompt of 119,960 tokens takes 22 to 25 minutes to read:** Qwen3.6 UD-Q4_K_M 83.3 tok/s (section 4.21), and since 29
  December Qwen4 UD-IQ2_XS 91.9, UD-Q3_K_XL 84.0 (section 4.31) and UD-Q4_K_M 80.6 (section 4.32), one run each. Decode after
  it is 10.0 tok/s with Qwen3.6 and 18 to 19 with Qwen4.
- **A coding agent's first request, 25,287 tokens, waits 152 s for its first token with Qwen3.6 UD-Q4_K_M and 257 s with
  Qwen4.** The next chat on the same system prompt waits 0.7–0.9 and 1.0–1.3 s (section 4.26), with the server's `warm_start`
  also after a restart or another chat (section 4.23).
- **UD-Q4_K_M with its dense weights requantized to Q5_K is as fast as UD-Q2_K_XL and much closer to the reference:** on
  14,000 tokens of code and prose its KL to llama.cpp's own UD-Q4_K_M is 0.022 against UD-Q2_K_XL's 0.093, and it gives
  the same likeliest token 94.7% of the time against 88.8%.
- **The quality gate** (22 prompts, 3 attempts each): every Qwen3.6 file passes 21; the one missed, a plan of three
  tool calls, is a near-tie for UD-Q4_K_M and UD-Q2_K_XL (7 of 12 roundings pass) and a failure for UD-Q3_K_M. Since 28 December
  UD-Q4_K_M and Qwen4 UD-IQ2_XS pass all 22 (section 4.29). Qwen4's two larger files pass 20 or 22, and a small change of the
  rounding decides which (section 4.32).
- **Qwen4 runs on the card** at 19 tok/s without its draft and 20–26 tok/s with it (M6), the draft's tokens the same as without
  it in every run. Its tokens are llama.cpp's on p2; on p1 and p3 the two part after 5 and 14 tokens. On 16,384 tokens of plain
  source code both have the same likeliest token at 97.1% of the positions, and llama.cpp with another micro-batch size at 97.4%
  (section 4.23).
- **In a short chat both models write a file again with the one change asked for and no other:** Qwen3.6 UD-Q4_K_M in 71 of 72
  copies, Qwen4 UD-IQ2_XS in all 72. **In a long conversation Qwen3.6 gets a line wrong now and then,** even right after it has
  read the file again: at 119,000 tokens 4 of its 31 greedy copies have a wrong line, and none of Qwen4's 27. It is not the
  engine's fault: llama.cpp, which read the first 51,000 tokens, has the same doubts in the same places. All seven changes that
  the two models made there with an edit tool instead are right (sections 4.24 and 4.25).

## 3. How it was measured

Three runs of a test, each its own process, in interleaved rounds after a warm-up run of each model, so a slow moment of
the machine shows as one odd run. Some tests ran once, mostly the long ones: [Appendix B](#appendix-b) lists them. The
tables give each run, the mean, and the spread ((max − min) / mean). Peak VRAM is the card's use sampled every 50 ms,
less its use before the run. Every run was made with the server's iLO Power Regulator in OS Control Mode, EPB 0 and the
`performance` governor: the cores at 3.2–3.3 GHz with one busy and 2.6 with ten. The first runs, in a power-saving mode,
are kept in [docs/archive/BENCH-2GB-dynamic-power-savings.md](archive/BENCH-2GB-dynamic-power-savings.md) and compared
in [4.9](#49-the-server-was-throttled-the-power-setting-and-the-rerun). Details: [Appendix B](#appendix-b).

## 4. The story: what was tried, and what came of it

### 4.1 The stock engine fits with five flags; llama.cpp only with a micro-batch of 128

The upstream engine (M0: built for `sm_61`, otherwise unchanged) fills the card with its defaults and stops. With
five flags (`--max-context 4096 --kv q8_0 --prompt-batch 16 --stage-mib 32 --window 2`) Qwen3.6 UD-Q2_K_XL fits in
1,790 MiB and decodes 24.6–27.9 tok/s with its MTP draft. llama.cpp fits only with a micro-batch of 128: its default
of 512 needs a 485 MiB output buffer. It decodes 15.4 tok/s; FA makes its decode 25% faster at a depth of 4,096
tokens and costs nothing elsewhere. Details: [Appendix C](#appendix-c), [Appendix D](#appendix-d).

### 4.2 Decode is held up by arithmetic and fixed costs, not by memory bandwidth

From 2 to 18 threads, both runtimes read the experts' weights at a small share of what the host can read at the same
thread count: llama.cpp 8–11%, the engine 18–31%. Both fit a fixed part plus a part split over the threads (llama.cpp
49 ms + 138 ms ÷ threads a token; the engine's experts 8.5 ms + 113 ms ÷ threads). The AVX2 kernels decode about
2.4–2.6 GB/s of quantized weights a thread where one thread reads 13.5 GB/s: what to cut is arithmetic and fixed
costs, not bytes. Details: [Appendix E](#appendix-e).

### 4.3 The draft is lossless, and experts kept on the card slow it

| The upstream engine, 10 threads | p1 / p2 / p3, tok/s | Answers as plain greedy decoding's |
|---|---|---|
| the draft, 112 experts cached on the card | 24.6 / 27.9 / 26.0 | no |
| **the draft, every expert on the CPU** | **28.0 / 31.1 / 29.8** | **yes, every token** |
| no draft, every expert on the CPU | 20.2 / 20.2 / 20.0 | — |

The draft's guesses are accepted 85–97% of the time on the short prompts and gain 39–54%. With experts on the card,
the card's part of each layer grows by more than the CPU time it saves; a smaller VRAM reserve, which fits more
experts, was 4–10% slower still. Details: [Appendix F](#appendix-f).

### 4.4 The plan is revised

These results reordered [docs/PLAN-2GB.md](PLAN-2GB.md)'s milestones: the stock engine already put every dense
weight, the output head and the draft block on the card, so M1 became "the engine picks this card's settings itself",
M2 the prompt (about 2× behind llama.cpp), M3 the CPU's experts and the card's products, M4 the larger files with
requantized dense weights, and M5 and M6 Qwen4.

### 4.5 M1: the engine picks the card's settings itself

On a card under 3 GiB, each flag the user leaves out takes the setting measured best (`small_card_settings()`).
With no flags the engine decodes 28.1 / 31.1 / 29.8 tok/s in 1,682 MiB, within 0.3% of the settings picked by hand,
every answer plain greedy decoding's. Details: [Appendix G](#appendix-g).

### 4.6 M2: prompts read 1.8× faster than llama.cpp

The engine already read a prompt a layer at a time, but on Pascal its own prompt products turned every expert matrix
into 16-bit floats for cuBLAS at every batch (45 s of a 2,541-token read). Built with llama.cpp's MMQ kernels and
batches of 384, it reads plong at 140 tok/s, 1.77× llama.cpp's 79.2; with M3's card kernels, 149 tok/s (1.88×),
and 227 since section 4.20. Details: [Appendix H](#appendix-h).

### 4.7 M3, the CPU's side: unpacked rows and a spin by the clock

The CPU's workers slept at every layer (their spin lasted 80 µs on this CPU, not the 1 ms it was meant to); they now
spin by the clock. The IQ2_XS and IQ3_XXS experts are unpacked once at load into a layout that needs no table lookup,
with the same bits: their products run 1.8–2.1× faster, for 13.2 GiB of RAM. Decode with the draft is 29.9 / 32.3 /
31.2 tok/s, and without it 25.2 (+25% over M1); the CPU now waits for the card. Spreading some experts to the card
over PCIe made decode slower and was dropped. Details: [Appendix I](#appendix-i), [Appendix J](#appendix-j).

### 4.8 M3, the card's side: Pascal's own products

A profile showed the card busy 88% of a step, its matrix–vector products reading 25–60 GB/s of its 105.8. New
products for Pascal (a warp a row, the activation in registers) read the large matrices at 90–103 GB/s, 1.1–2.3×
faster; then launches with the same bits for the recurrent state's update, the router and the small products. The
card's time a token went from 27.7 to 20.4 to 17.9 ms, and decode with the draft from 29.9–32.3 to 39.7–43.0 to
**41.9 / 46.6 / 45.1 tok/s**. Details: [Appendix K](#appendix-k).

### 4.9 The server was throttled: the power setting, and the rerun

Every first run was made with the iLO's Power Regulator in Dynamic Power Savings Mode (EPB 15), which held the cores
below their turbo clock and, under the `performance` governor, below their base clock. In OS Control Mode with EPB 0
and `performance`, the cores run at their turbo, and every suite was run again: the first runs had understated the
engine by 0–6% under `schedutil` and 20–29% under `performance`, and llama.cpp by 12%. Every number on this page is
from the reruns. Details: [Appendix L](#appendix-l).

### 4.10 M4: the larger files, as fast and closer to the reference

Unsloth stores the dense weights of the Q3 and Q4 files in Q8_0, 1,424 MiB, which with the head is more than the
card holds. `--dense-type q5_k` requantizes them to Q5_K at load, and both files then fit at 1,948 MiB. UD-Q4_K_M,
whose experts are k-quants that the CPU computes as fast as UD-Q2_K_XL's i-quants, decodes as fast as UD-Q2_K_XL;
UD-Q3_K_M is 14–24% slower. On 16,000 tokens of code in four languages, prose in three and tool-call JSON, against
llama.cpp running UD-Q4_K_M:

| Model file and dense format | KL, code and prose (14,000 tokens) | Same likeliest token | Decode p2, tok/s |
|---|---:|---:|---:|
| **UD-Q4_K_M, q5_k** | **0.022** | **94.7%** | **46.4** |
| UD-Q4_K_M, q6_k, the head split | 0.014 | 95.8% | 36.2 |
| UD-Q3_K_M, q5_k | 0.048 | 91.8% | 38.9 |
| UD-Q2_K_XL as stored | 0.093 | 88.8% | 46.5 |

q6_k needs the head split (its first 131,072 rows on the card, the rest on the CPU), which costs 13–22% of the decode
speed for a third less distance: q5_k stays. The JSON chunk is far from the reference for every file, llama.cpp's
own included, at a few positions where two quantizations each give a confident and different token.
Details: [Appendix M](#appendix-m).

### 4.11 The same answer every run

The quality gate (`bench/quality/run.py`: 22 prompts, 3 attempts each, through the server) gave 3–4 different answers a
file between two runs of the same binary. The cause: for prompts of 32 to 1,023 tokens, the share of a prompt batch's
experts the CPU computes followed the measured times, and the CPU rounds differently from the card. On a card under
3 GiB the share is now fixed (0.65), and the answers are the same bits in every process, under load too, at the same
speed. With it every file passes 21 of the 22 prompts; the one missed, `tool_loop` (three tool calls in order), passes
in 7 of 12 roundings of its read for UD-Q4_K_M and UD-Q2_K_XL, and in none for UD-Q3_K_M: a near-tie for the first
two, a failure for the third. Without the draft, the card's settings kept an expert cache whose uploads are timed
too; it held no expert beside the prompt batches and cost UD-Q2_K_XL 25–27% of its decode, so the card now keeps
every expert on the CPU with or without the draft. Details: [Appendix M](#appendix-m).

### 4.12 M5: Qwen4 on the card

Qwen4 is Qwen3.6's layers with hyper-connections, the PLE n-gram table read from RAM, a sigmoid output gate and the
QSA indexer; the engine runs it as a variant of its Qwen3.6 class. Its dense part and head do not fit with the head
whole, so the output's first 65,536 rows are on the card and the rest on the CPU. It decodes 19.0 tok/s (16.0 past
2,051 positions); on p2 its 128 tokens are llama.cpp's, and the indexer picks llama.cpp's cells but for blocks at the
cut. Its attention caches were in VRAM, which ended a conversation near 2,600 tokens. **From M5 on the attention caches
are in RAM, with only the last 4,096 positions on the card,** the engine's default on a card under 3 GiB. The indexer
then reads the older cells it picks over the bus, and past about 24,000 positions it keeps its block keys in RAM too. On
a 5,068-token prompt the 64 tokens are the same as with every cell on the card, in three runs each, with a window of
2,048 positions and with the default 4,096; with 1,024 they part at the 21st token. **Qwen4 now reads prompts of 120,000
tokens on the 2 GB card:** asked for a password put a tenth of the way into 32,000, 64,000 and 120,000 tokens of the
engine's source, it answered it in all three runs at each length, reading the prompt at 49.6, 45.1 and 39.0 tok/s (51
minutes for the longest; 41 since section 4.20) with 1,956 MiB of the card at most. Details: [Appendix N](#appendix-n).

### 4.13 A coding agent's chat was read again at every turn

The first agentic tests (18 December) ran a coding agent's chat on the card: B1 is 20 turns, each a tool call and 1,100
to 3,100 tokens of the file it read, on a system prompt of 24,576 tokens. Each turn should read only what it added.
It read far more: the first turn's 26,626 tokens took 262 s, as they should, but by turn 13 a turn of 1,911 tokens
read 16,442 and waited 230 s for its first token, and from turn 14 the reused part of the prompt stayed at 49,152
tokens while the chat grew to 66,037.

The engine was keeping its checkpoints as it should. **Qwen3.6's own chat template changed the prompt:** an assistant
turn after the chat's last user message gets an empty thinking block, and the template drops it once the next user
message comes. So every new message changed the prompt where the agent's last tool call began, 1,100–3,100 tokens
before the previous prompt's end. The two checkpoints the engine keeps near a prompt's end (where its last turn
begins, and before its last token) were both past that place, and the engine went back to an older one of the
checkpoints it takes every 2,048 tokens. The repository's own copy of the template keeps the block, which is why
rendering the chat with it showed nothing wrong.

**The server's `preserve_thinking` keeps every turn's thinking block, and with it each prompt goes on from the one
before:** the same 20 turns reused everything up to the previous prompt's end, read 1,126–3,108 tokens a turn and
waited 16–51 s, against 51–267 s. Turns 2 to 20 read 38,847 tokens in 572 s against 203,338 in 2,838 s. Decode was
unchanged. In a real agent session it matters more: every tool call since the user's last message loses its block
at once when the user writes again, so the whole loop was read again. **The server now turns `preserve_thinking` on
when the config does not say and every card is under 3 GiB.** With thinking on, the cost is that earlier turns'
thinking stays in the context.

Two more tests ran with it on. **F1 ran such a chat for three hours without a fault:** seven chats in turn, each from
about 27,000 tokens to just over 100,000, 228 turns. After each chat's first turn (258–281 s) a turn read 3,132 tokens
at most and waited 35 s on average, 64 s at most; decode fell from about 16 tok/s to 9.5 as a chat grew to 100,000
tokens, and the engine's memory held at 21,941–22,126 MiB of RAM and 1,980 MiB of the card, the same in the seventh
chat as in the first. **B2 found what the prompt cache does not keep:** after an edited last message the engine reused
14,336 of 16,883 tokens, and on the next turn all but one, but a short side request between two turns, a new chat
of 22 tokens, took the conversation's place, and the turn after it read all 16,997 tokens again, 156 s. The engine can
keep a chat in RAM for this, its conversation cache (`--conversation-cache-mib`), off unless the config sets it.
**With 4,096 MiB for it, the side request no longer costs the chat anything:** in three runs the turn after it reused
all but its new message and waited 1.1–1.2 s. Parking a chat of 16,900 tokens took 17 ms and at most 570 MiB of RAM, and
restoring it 41–43 ms. Details: [Appendix O](#appendix-o).

### 4.14 Long contexts, against a laptop processor's graphics

A2 reads a prompt of 4,000 to 123,000 tokens of the repository's files and asks one question about it. On the card,
with the attention caches past 4,096 positions in RAM, the prompt read fell from 118 tok/s at 4,088 tokens to 62 at
123,104, and decode from 27 tok/s to 7.5: the first token of the longest came after 33 minutes. For comparison the
same test ran on another machine on the network, Lemonade (AMD's local server, running llama.cpp on Vulkan) on a Ryzen
7 7840HS whose Radeon 780M graphics hold Qwen3.6 UD-Q4_K_XL and its MTP draft in the system's DDR5-5600 memory.

**The 780M read prompts 2.3–3.3× faster than the card** (388 tok/s at 4,454 tokens, 150 at 120,139; the longest's
first token after 13 minutes) **and decoded about as fast**: 31 tok/s against 27 at 4,000 tokens, 10.1 against 7.5 at
120,000, but 11.9 against 16.5 at 33,000. **But only for about three minutes.** After 2¼ to 3¼ minutes of continuous
load, in each of four series, it reads 35% slower and decodes about 55% slower, until it has idled for a few minutes,
so its rows past 16,000 tokens are what it sustains. Logs on the machine showed what that is not: before the drop the
processor sits at its 52 W power limit with the graphics clock trimmed; after it, the graphics run at their full
2,700 MHz, unthrottled and 99.8% busy, and do 35% less, with every reported memory clock unchanged and no change on
the host. The likely cause is the memory heating up, which cuts its bandwidth without changing a reported clock; it
is not measured, as the firmware blocks the memory modules' sensors. The card has since read prompts 1.3–1.7× faster
(section 4.20), which leaves the 780M about 1.5–2× ahead. Details: [Appendix P](#appendix-p).

### 4.15 Claude Code on the card

D1 and E3 (19 December) drove Claude Code, Anthropic's coding agent, on another machine against the repository's
server on the card: Qwen3.6 UD-Q4_K_M with `--dense-type q5_k`, a 131,072-token context with the attention caches past
4,096 positions in RAM, `preserve_thinking` and the conversation cache on. Claude Code had the file tools only, no
shell, in a new directory a task; the script checked each result itself. Three runs of each.

**D1, ten one-line edits, passed 29 of 30,** 84–99 s a task on average, 14–16 minutes a run. Each of Claude Code's
requests is about 17,800 tokens, its system prompt and tools first: a trial task before the runs read all 18,111 of them
and took 238 s, and after it each task read about 3,700 new tokens across its requests, the rest from the engine's
cache. The one failure was a comment the model said it had added above a function, which the check did not find; the
next two runs passed it.

**E3, ten small functions to write against unit tests, passed 27 of 30:** each run passed 9. A task took 1½ to 15
minutes, and four of the thirty ran into the 30-minute limit, three of them with code that already passed: the model had
not stopped. Without a shell it cannot run the tests, only read them, so it does not know when it is done. The task all
three runs failed is a line of comma-separated values with quoted fields: each time the test ended in an error, an
exception rather than a wrong answer; the directories were not kept, so the code is not known. Details: [Appendix
Q](#appendix-q).

### 4.16 M6: Qwen4's draft

Qwen4's MTP block (`blk.40`) is one more of its attention layers, with an indexer and hyper-connections of its own,
and it reads the model's four streams, not one row: its input projection takes the token's embedding beside each
stream, and its own streams are read for the output by a head of its own. Nothing ran it before: llama.cpp loads
Qwen4 without it, and the upstream engine's drafter accepted none of 21 guesses. The engine now runs it (M6, 19
December), and its guesses are right 50–82% of the time. **The draft's tokens are plain decoding's in every run, on
all four Qwen4 files, and decode is 7–42% faster** (3 runs each, the mean; the larger files' first run after loading
was slower, without the draft more than with it, which widens their gain: [Appendix R](#appendix-r)):

| Model file | Without the draft, p1 / p2 / p3 | With it | Guesses right |
|---|---|---|---|
| UD-IQ2_XS | 19.0 / 19.0 / 19.0 | 20.3 / 23.1 / 21.6 | 58% / 80% / 70% |
| UD-Q2_K_XL, `--dense-type q5_k` | 16.4 / 16.8 / 16.6 | 19.9 / 23.9 / 21.6 | 53% / 78% / 59% |
| UD-Q3_K_XL, `--dense-type q5_k` | 17.2 / 18.6 / 18.2 | 20.3 / 25.7 / 23.5 | 50% / 82% / 68% |
| UD-Q4_K_M, `--dense-type q5_k` | 17.7 / 20.0 / 19.8 | 19.7 / 23.8 / 23.0 | 55% / 76% / 73% |

The draft needs room the card did not have: its layer (32 MB), and a copy of the delta net's state, 66 MB, which a
window of two tokens keeps so that a wrong guess can be undone. On a card under 3 GiB, when Qwen4 guesses, the engine
now keeps 8,192 of the head's rows on the card instead of 65,536, and the guesses are picked from those; the larger
files fit only with their dense weights requantized to Q5_K (`--dense-type q5_k`), with or without the draft. Each
token of a prompt goes through the draft's attention too, which reads a prompt 4–6% slower
(5,068 tokens: 4%; 32k to 120k: 5–6%). On M5's long prompts the draft decodes 23% faster at 32k and 22% at 64k,
but only 3% at 120k (13.2 → 13.5 tok/s), where reading the caches in system RAM for each extra row costs most of what
the right guesses save.
Details: [Appendix R](#appendix-r).

### 4.17 M7: the head's rows follow the context

With the draft the card holds 8,192 of the head's 248,320 rows (M6), and a guess can only be one of their tokens: until
now the first 8,192 ids. The tokens the answers needed and did not find there were the topic's own words (sky,
molecules, TCP, Fibonacci) and the names in the code the prompt held. Rows ranked by how often each token occurs in 12
MB of code and English held these answers' tokens no more often than the first ids. So the last 2,048 of the 8,192 rows
now hold the tokens the context has had, the prompt's and the answer's, the oldest replaced first (the head ring:
`--head-ring`, on by default with the draft and the head split). A token not yet on the card has its row copied there
when it comes in. Every row still has its logit, the card's or the CPU's, and the two differ only in their last bits:
**every answer is plain decoding's, token for token, and decode is 0–5% faster than with the first ids alone**
(UD-IQ2_XS, 3 runs each, the mean; [Appendix S](#appendix-s)):

| Prompt | Plain decoding, tok/s | The draft, the first 8,192 ids | The draft, the ring | Guesses right, without → with the ring |
|---|---:|---:|---:|---|
| p1 | 19.00 | 20.21 | **20.91** (+3.4%) | 19/33 → 21/32 |
| p2 | 18.99 | 23.08 | **23.38** (+1.3%) | 55/69 → 56/68 |
| p3 | 18.97 | 21.64 | 21.65 | 51/73 → 51/73 |
| s1 (upstream's speed prompt) | 14.89 | 18.73 | **19.34** (+3.2%) | 40/55 → 43/55 |
| c1 | 14.85 | 22.42 | 22.41 | 125/130 → 125/130 |
| c2 | 14.73 | 22.08 | 22.25 (+0.8%) | 122/128 → 125/129 |
| c3 | 14.95 | 19.00 | **19.96** (+5.1%) | 100/139 → 107/131 |
| a32000 | 13.81 | 20.44 | 20.44 | 127/128 → 127/128 |
| a64000 | 13.09 | 17.23 | 17.35 (+0.7%) | 116/130 → 116/128 |
| a120000 | 13.18 | 14.96 | 14.80 (−1.1%) | 113/128 → 113/130 |

**On p1 and p3 Qwen4 stays under the plan's bar of 80% right guesses** (66 / 82 / 70% on p1–p3; Qwen3.6 has 85–100%):
a guess has to be one of the 8,192 tokens whose rows are on the card. Decode is faster with the draft all the same.

- **The gain is smaller than the share of the answers' tokens the card now holds** (c1: 86% → 99%). A token that was
  missing is most often one the draft would have guessed wrong anyway, so having its row helps only when the guess
  would have been right.
- **It gains most where the answer goes beyond the prompt's words:** c3 explains and criticizes code, p1 and s1 answer
  in prose. It gains nothing where the first ids already hold almost every token: c1, and the 32k prompt, which asks
  for a file of the prompt rewritten.
- **At 120k it is 1% slower**, more than the runs' spread (0.2–0.5%), with as many guesses right.
- **On coding prompts the draft alone decodes 27–51% faster than plain decoding** at 4k–64k tokens, and 12–14% at 120k.
- **A ring of 1,024 is as fast as 2,048**, with the same guesses right; the default stays 2,048.
- **Lending the prompt's buffers to more head rows was not built.** It would give about 40,000 rows between prompts,
  but the first 40,960 ids hold 96–97% of c1's and c2's answers, which the ring reaches with 8,192.

Details: [Appendix S](#appendix-s).

### 4.18 Sampling, and Qwen4 behind the server

The worker samples (temperature 1.0, top-k 20, top-p 0.95), and every number before this one is greedy. C1–C3 measure
the draft when sampling: Qwen3.6 UD-Q4_K_M on 18 December (not written up then) and Qwen4 UD-IQ2_XS on 21 December,
both through the repository's server ([Appendix T](#appendix-t)).

| Model | Decode, greedy, p1 / p2 / p3 (tok/s) | Decode, sampled | Guesses right, greedy → sampled |
|---|---|---|---|
| Qwen3.6 UD-Q4_K_M, `--dense-type q5_k` | 45.0 / 47.5 / 42.6 | 45.4 / 47.3 / 41.9 | 87% / 98% / 79% → 87% / 97% / 76% |
| Qwen4 UD-IQ2_XS | 22.0 / 24.6 / 22.8 | 22.5 / 24.8 / 21.6 | 70% / 91% / 79% → 75% / 94% / 72% |

- **Sampling costs the draft almost nothing:** its guesses are right as often as when greedy, and decode is as fast.
- **The draft does not change what is sampled** (C2): with the same seeds, 300 answers with it and 300 without came out
  the same for Qwen3.6 on both prompts, and for Qwen4 but about 5 of 300 whole answers on the open one (a story's first
  sentence: 88 different answers, chi-squared p = 1.0).
- **Long answers with a thinking budget** (C3, up to 8,192 tokens): Qwen3.6 decodes at 39 tok/s at first and 24–25 by
  4,000 tokens, as its dense attention reads a longer context; Qwen4 at 20 and then 17–19 to 8,192 tokens, as its
  indexer reads the same number of cells whatever the context. Qwen4 thinks longer: 7,739–8,192 tokens against
  Qwen3.6's 4,043–4,732.

Qwen4 had not been through the server before, and it took three fixes:
- **Its own template:** the server reads a model's chat template from its tokenizer folder, and Qwen4's differs from
  Qwen3.6's (an effort line in the system turn, tool results in a role of their own); the folder is now written from
  the model file, as upstream's setup does.
- **A thinking budget of 2,000–8,000 tokens** asked the template for the effort "medium", which Qwen4's does not know
  (it raised an error); the server now asks for "high" from a template without "medium".
- **Two engine faults only a server shows:** a prompt of 436 tokens after a short chat failed with "out of memory", as
  the first decode's recorded launch, which does not fit beside the draft, left the card without room for the prompt
  products: with the draft Qwen4 now has no recorded launches, which M6 measured as fast. And a prompt that reused
  another's start after an answer longer than 64 tokens failed, as the n-gram layer's tokens before that point were
  gone: they are now saved with each checkpoint.

Details: [Appendix T](#appendix-t).

### 4.19 Qwen4 in the agentic tests

On 21–22 December Qwen4 UD-IQ2_XS went through the quality gate, B1, B2, F1, D1 and E3, behind the repository's
server with the settings of Qwen3.6's runs (a 131,072-token context, the attention caches past 4,096 positions in RAM,
`preserve_thinking` and the conversation cache on), three runs each and F1 for three hours ([Appendix U](#appendix-u)).

| Test | Qwen3.6 UD-Q4_K_M (18–19 December) | Qwen4 UD-IQ2_XS (21–22 December) |
|---|---|---|
| Quality gate, 3 attempts a prompt | 21/22, missing `tool_loop` | 21/22, missing `summary_moe` (49 words for at most 45) |
| B1: the first turn, 26,500 tokens | 261 s | 537 s |
| B1: turns 2–20, read / waited | 38,847 tokens / 572 s | 38,582 tokens / 987 s |
| B1: decode, turn 1 → 20 | 16.3 → 11.8 tok/s | 19.0 → 18.3 tok/s |
| B2: the chat's turn after a side request | 1.1 s | 1.1–2.3 s |
| F1: decode from 25,000 to past 100,000 tokens | 15.7 → 9.5 tok/s | 19.7 → 17.4 tok/s |
| F1: turns in three hours, errors | 228, none | 147, none |
| D1: passed, mean time a task | 29/30, 92 s | 30/30, 97 s (runs 2 and 3) |
| E3: passed, mean time a task | 27/30, 471 s | 30/30, 206 s |

- **Qwen4 reads a prompt at half Qwen3.6's rate** (49 tok/s against about 100 for a fresh one, 39 against 68 for a
  turn's new 1,100–3,100 tokens), so every first token comes later; section 4.20 made both faster.
- **Its decode hardly falls as a chat grows:** its indexer reads the same number of cache cells whatever the context,
  where Qwen3.6's attention reads all of them. Past 75,000 tokens Qwen4 decodes 1.8× faster.
- **E3 passed every task, csvline too,** which Qwen3.6 failed in all three runs, and in less than half the time: no
  task came near the 30-minute limit (840 s at most). Qwen4 stops when its code is done.
- **None of this shows which model is better at coding.** The gate decodes greedily, so its three attempts repeat one
  answer: it has 22 results, not 66. (Qwen4 worded two of them differently from attempt to attempt, by a fault of the
  head ring since mended, [Appendix W](#appendix-w), and with the same verdict.) D1 and E3 have ten tasks each, and one,
  csvline, is the whole difference in E3. The two files also differ in size: 2 bits a weight against 4.
- **The gate found a server fault:** Qwen4's template writes its answer right after `</think>`, with no line break,
  and the server took such an end after a quote (`..."Die Katze sitzt auf der Matte."</think>Die Katze...`) for a
  quoted tag: the whole answer stayed in the reasoning and `lang_german` failed three times out of three with an empty
  answer. The server now ends the reasoning at every `</think>` for a template that writes it so; the gate run again
  passed it.

### 4.20 Prompts read 1.3–1.7× faster

In the target use most of the wait is the prompt, and Qwen4 read one at half Qwen3.6's rate. A profile of a 4,096-token
read found two causes, both fixed on 22 December ([Appendix V](#appendix-v)):

- **The CPU took no part in a long prompt.** From 1,024 prompt tokens on, the engine copied a layer's experts to the
  card before it knew which ones a batch needed (`--stage-ahead`, upstream's default, made for batches of thousands of
  tokens, which need nearly all of them). This card's batches are 128–384 tokens; they waited for the bus (20.5 of the
  read's 52 s) while the CPU's threads idled, and the CPU's fixed share of the experts (0.65, section 4.11) applied only
  to shorter prompts. A card under 3 GiB no longer copies ahead. **Qwen3.6 had the same fault and gains as much.**
- **Two matrices of Qwen4's n-gram layer were multiplied one token at a time** (8.7 of the 52 s): the file stores them
  as BF16, and the batch product took only F32. It now takes BF16, from 32 tokens on.

Prompt read in tok/s, the mean of three runs (one run where marked), each model with its draft and a 131,072-token
context:

| Prompt | Qwen4 UD-IQ2_XS, before → after | Qwen3.6 UD-Q4_K_M, before → after |
|---:|---|---|
| 4,096 tokens | 60.9 → **99.0** (1.6×) | 116.4 → **194.3** (1.7×) |
| 31,960 | 47.6 → **70.2** (1.5×) | 95.3 → **149.7** (1.6×) |
| 63,960 | 42.9 (1 run) → **60.5** (1.4×) | 80.2 (1 run) → **115.2** (1.4×) |
| 119,960 | 36.8 (1 run) → **49.0** (1.3×) | 63.0 (1 run) → **82.5** (1.3×) |

- **The longest prompt's first token comes after 41 minutes instead of 54 for Qwen4,** and 24 instead of 32 for
  Qwen3.6. Every run from 31,960 tokens on found the password in its prompt.
- **Qwen4 is still slower,** at 47–59% of Qwen3.6's rate: its n-gram layer, its four residual streams and its indexer are
  work Qwen3.6 does not have.
- **Peak VRAM is the same,** and the quality gate too (21/22, the same prompt missed); three of its answers are worded
  differently, as the CPU's experts and the tiled product round differently.
- **The change did not move Qwen4 away from llama.cpp:** over 2,050 positions the KL to llama.cpp is 0.43 with it and
  0.44 without. That text was a poor yardstick: code inside a chat's user turn, where llama.cpp is 0.32 from itself. **On
  the same code as plain text the engine is 0.009 from llama.cpp, with the same likeliest token at 97.8% of 3,073
  positions,** and llama.cpp 0.006 from itself ([Appendix V](#appendix-v)).
- **The times in sections 4.13 to 4.19 are from before this change:** first tokens there, and the 780M's lead in section
  4.14, would now be smaller. B1, F1, D1 and E3 were not run again.

### 4.21 A long chat decodes 1.1–1.6× faster

With 119,960 tokens in the context Qwen3.6 decoded at 7.2 tok/s and Qwen4 at 15.0. Past the last 4,096 positions the
attention caches are in system RAM (M5), and each attention layer reads them over the bus. Profiles of decoding at that
depth found five faults, all mended on 23 December ([Appendix X](#appendix-x)):

- **The newest 4,096 positions were not on the card.** Of the 88 MiB set aside for them, 78 were in RAM for UD-Q4_K_M with
  its draft and all 88 for Qwen4: each layer's arrays took whole 2 MiB pages, nearly twice what they hold, and a rule made
  for larger cards keeps 256 MiB of the card free. The card read them over the bus a few bytes at a time, 5 times slower
  than rows copied first. It had been so since M4 for UD-Q4_K_M and since M5 for Qwen4, in short chats too, and **it is
  why UD-Q4_K_M decoded a quarter slower than UD-Q2_K_XL after a prompt of 2,500 tokens.** They are now one block of 48
  MiB, on the card. The room comes from recorded launches (56 MiB; decode is as fast without them) and, with Qwen4, from
  scratch space that nothing used (40 MiB).
- **The bus stood still between two attention layers,** while the CPU computed the experts. A queue now copies the next
  layers' older rows meanwhile.
- **The attention's last step waited for its weights,** which it read again for every 32 values. A kernel for this card reads
  them once for 128: 2.6–2.8 times faster, the same bits.
- **Qwen4's indexer read all its block keys over the bus for every token,** 15 MB a layer. One read now serves up to 16
  tokens, and a layer's keys are copied ahead.
- **Qwen4's draft block ran its attention for tokens whose next one was already known,** and nothing used the result.

Decode in tok/s with the draft, the mean of three runs of 128 tokens after a coding agent's prompt:

| Tokens in the context | Qwen4 UD-IQ2_XS, before → after | Qwen3.6 UD-Q4_K_M, before → after |
|---:|---|---|
| 31,960 | 17.4 → **19.5** (1.1×) | 17.0 → **27.9** (1.6×) |
| 63,960 | 16.3 → **19.7** (1.2×) | 11.0 → **16.9** (1.5×) |
| 119,960 | 15.0 → **19.5** (1.3×) | 7.2 → **10.0** (1.4×) |

- **Qwen4 decodes as fast with 119,960 tokens in the context as with 31,960.** Qwen3.6 attends to every position, so it still
  slows down, with the bus and the card both busy most of the time.
- **The draft at 119,960 tokens:** Qwen4 decodes at 14.7 tok/s without it and 19.5 with it, Qwen3.6 at 7.8 and 10.0.
- **Qwen4 reads a long chat's next turn 1.5–2.1× faster:** 2,049 new tokens after 119,960 at 72.3 tok/s instead of 34.4.
  A whole prompt of 119,960 tokens takes it 24 minutes instead of 41. Qwen3.6 reads as fast as before.
- **Two ways in which an answer followed the clock are gone.** How many rows came from RAM depended on whether a window of
  two tokens went through the layers together or one half after the other, which the engine times: Qwen3.6's answers past
  100,000 tokens changed with it. And where the engine guesses, which it times too, decided whether the card or the CPU
  computed some of Qwen4's logits (the head ring, since M7): only last digits changed in these tests, but a near-tie can turn
  on them. The same request now gives the same tokens and probabilities after another chat, whichever way a window goes,
  wherever the engine guesses, and with the queue off, at all three lengths.
- **The quality gate is as before:** Qwen4 passes 21 of 22, all but `summary_moe`,
  and Qwen3.6 UD-Q4_K_M 21 of 22, all but `tool_loop`. The other answers are the same too, but Qwen3.6's
  at 119,960 tokens, for the reason above.
- **The times in sections 4.13 to 4.20 are from before this change.** The agentic tests were not run again.

### 4.22 A long chat without the draft: the same speed in every run

Without the draft, decode after a long prompt scattered by up to 12% from run to run: a process that started slow stayed slow to
its last token, with the same tokens as a fast one, and only the CPU's part of a token took longer. The ten threads that compute
the experts read a token's input row again with every weight row of an expert, and all of them read the one copy there was. In
some processes that copy kept leaving the cores' caches. Each task of theirs now works on a copy of its own
([Appendix Y](#appendix-y)).

Decode in tok/s without the draft, the slowest and the fastest of five runs of 128 tokens after a coding agent's prompt:

| Tokens in the context | Qwen4 UD-IQ2_XS, before → after | Qwen3.6 UD-Q4_K_M, before → after |
|---:|---|---|
| 31,960 | 15.2–17.2 → **17.1–17.2** | 18.4–19.6 → **19.9–20.0** |
| 63,960 | 14.7–16.7 → **16.6–16.7** | 14.1–14.6 → **14.6–14.7** |
| 119,960 | 14.2–15.7 → **15.8** | 7.9 → **7.9** |

- **No answer changes.** The two builds give the same tokens and the same probabilities, to the last digit, with both models,
  with the draft and without, on short and long prompts, and the quality gate's 132 answers are the same word for word.
- **With the draft, which is the default, decode is as fast as before** (−0.1% to +0.3% at these lengths): a slow process is
  rare there.
- **Qwen3.6 at 119,960 tokens gains nothing:** there a token waits for the bus, not for the CPU, whose part is shorter all the
  same.

### 4.23 An agent's first request, and both models against llama.cpp on 16,384 tokens

The last four of the agentic tests ran on 24 December with section 4.21's engine ([Appendix Z](#appendix-z)):

- **A coding agent's first request gets its first token after 152 s with Qwen3.6 UD-Q4_K_M, not 246** (A3: 25,287 tokens of
  system prompt, tools and question), and after 257 s with Qwen4. Another question on the same system prompt waits 21 and 30 s:
  the engine goes back to a checkpoint 2,700 tokens before it (about a second since section 4.26).
- **With the server's `warm_start` a new chat waits 0.7–0.9 s, and 1.0–1.3 with Qwen4,** also after the server was restarted.
  The server keeps an agent's system prompt in RAM, and in a file for its next start. With Qwen4 it had kept nothing: its
  template writes the tools and the system prompt as two turns, and the server kept the first. This section's commit makes it
  keep both.
- **A context of 131,072 tokens takes no more of the card than one of 16,384** (A1): 1,956–1,958 MiB in use with Qwen3.6 and
  1,956–1,960 with Qwen4, and 1,336 and 1,799 MiB more RAM.
- **A1 found a fault of section 4.21's change,** which this section's commit mends: with `--kv-resident 0`, which lets the
  attention caches grow with the chat instead of keeping its newest 4,096 positions on the card, Qwen4 no longer loaded with a
  context of more than 4,096 tokens. The card's own settings were not affected.
- **The server's own tests** (D2): 1,351 ran and two failed, neither through this fork.
- **With Qwen4 the engine is as close to llama.cpp at depth as on short texts** (E2: 16,384 tokens of source code in one
  context, most of whose attention caches are in RAM). Qwen3.6 is further from it, 0.1255 with the same weights: 85% of that
  lies at 306 of the 15,361 positions, most of them beside a passage that comes again (below), and its perplexity is 3.4% higher
  than llama.cpp's, 1.0% away from such places. Why it loses that, and Qwen4 nothing, is not known (section 4.27).

| Model file | KL, llama.cpp with another micro-batch / the engine | Same likeliest token | Perplexity, llama.cpp / the engine |
|---|---:|---:|---:|
| Qwen4 UD-Q4_K_M, `--dense-type q5_k` | 0.0125 / **0.0134** | 96.9% / 96.7% | 2.574 / 2.577 |
| Qwen4 UD-IQ2_XS | 0.0065 / **0.0094** | 97.4% / 97.1% | 2.539 / 2.540 |
| Qwen3.6 UD-Q4_K_M, `--dense-type q5_k` | 0.0000 / **0.1255** | 100.0% / 94.8% | 4.361 / 4.510 |

- **Qwen3.6 avoids going on with what it has read several times,** in llama.cpp as in the engine. Where the last four tokens had
  come nine times or more, its perplexity is 39.42 in llama.cpp, and Qwen4's 1.91: at 25.4% of the obvious next tokens it
  expects anything but them. Most of what the two programs differ by lies beside such places. Section 4.24 asks whether an agent's repetitive code shows it.
- **What a smaller file costs on this text:** Qwen4's UD-IQ2_XS gives the likeliest token of its UD-Q4_K_M at 91.7% of the
  positions, and predicts the text no worse (perplexity 2.540 against 2.566). With Qwen3.6 the dense weights in Q5_K, this
  card's setting for UD-Q4_K_M, raise the perplexity by 3.7% in llama.cpp and 7.2% in the engine, and UD-Q2_K_XL by 9.6%.

### 4.24 Does Qwen3.6 copy repetitive code faithfully?

Section 4.23 found that Qwen3.6 avoids going on with a passage of plain text that it has read several times. A coding agent asks
for just that when it has the model write a file again with one change. The copy test (24 December, [Appendix AA](#appendix-aa))
asked for it: nine files of 24 to 144 lines, seven of them the same few lines over and over, with one place to change and the
whole file back; greedy once, and three times sampled as the worker does. First with the file in the request, then deep in an
agent's conversation of 119,000 tokens that had read the nine files at its beginning.

| Model file | The original stands | Answers | Exact copies | Copies with a wrong line | It reads the file again first | It edits the file instead | Decode, tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.6 UD-Q4_K_M, `--dense-type q5_k` | in the request | 72 | 71 | 1 | – | – | 47–52 |
| | 85,000–93,000 tokens back | 36 | 26 | 5 | 5 | 0 | 12–13 |
| Qwen4 UD-IQ2_XS | in the request | 72 | 72 | 0 | – | – | 25–26 |
| | 85,000–93,000 tokens back | 36 | 27 | 0 | 8 | 1 | 20–22 |

- **Right after it has read a file it does.** All 56 copies of the repetitive files are exact, and in one of the 16 others a
  line stands five lines lower, where it does the same. Fed the right copies, Qwen3.6 gives each of their 9,192 tokens the
  highest probability, also after passages that had come nine times or more; in section 4.23's plain text a quarter of the
  obvious ones got under 0.1% there.
- **Deep in a conversation two of the nine files went wrong.** 26 of its 31 copies there are exact, and five have one wrong
  line. In four it is the same one: `'Save updates settings'` became `'Updates settings'`, in the tenth of twelve such lines.
  Right after the file `Save` had 99.9999%, here 11%. These four count as one: they go on from one saved reading of the
  conversation, and in another reading `Save` had 99.8% (section 4.25). The fifth copy also changed a second `next_ = 0;`, which
  looks like the one it was asked to change.
- **Qwen4 makes no such mistake:** all its 27 copies there are exact, and at both places where Qwen3.6 went wrong it is about as
  sure of the right token as right after the file.
- **Both models often ask for the file again first:** Qwen3.6 in five of the 36 answers and Qwen4 in eight. Qwen3.6 also made
  the change with `edit_file` in two answers of nine when the request did not rule it out, and Qwen4 in one although it did; all
  three are right. An edit tool copies only the lines around the change. Reading the file again first does not make the copy
  safe (section 4.25).

### 4.25 Qwen3.6's wrong lines in a long conversation are not the engine's fault

Section 4.24 left four questions: from which distance on Qwen3.6 makes such mistakes, how much one reading of the conversation
says, whether the engine or its 8-bit attention caches are to blame, and whether it helps to read the file again. On 25 December
the engine read the conversation six more times with Qwen3.6, with the caches in 8 and in 16 bits a value, with more and fewer
of their positions on the card, in one go and in steps, and twice more with Qwen4; llama.cpp read its first 50,664 tokens with
the same weights ([Appendix AB](#appendix-ab)). For the four files that Qwen3.6 had been least sure of, the probabilities of the
right copy's tokens say how often a copy is exact when it is sampled as the worker does:

| The original stands | Of a conversation of | 8 bits, 2,048 positions on the card | 8 bits, 4,096 | 8 bits, none | 16 bits, 2,048 | The engine's mean | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1,123–6,195 tokens back | 34,481 tokens | 82% | 79% | 95% | 76% | 83% | 85% |
| 5,180–10,252 tokens back | 38,538 tokens | 79% | 78% | 83% | 83% | 81% | 78% |
| 9,225–14,297 tokens back | 42,583 tokens | 79% | 94% | 96% | 87% | 89% | 84% |
| 17,290–22,362 tokens back | 50,664 tokens | 89% | 89% | 96% | 83% | 89% | 89% |
| 86,015–91,087 tokens back | 119,389 tokens | 80% | 66% | – | 87% | 77% | – |

Right after the file, in the short prompts of section 4.24, it is 96%. The first four rows of a column are one reading, the last
row is another one but in 16 bits.

- **A few thousand tokens are enough for the doubt,** and it does not clearly grow with the distance: 81 to 89% of the copies
  are exact from 1,100 to 22,000 tokens back, 77% near 90,000. It lies in a few tokens, 26 to 34 of 15,916 under 99%, where the
  text could go on another way: `'Save network settings'` beside `'Change the network settings'`, or `next_ = 0;` when the
  request makes another one `next_ = 1;`.
- **llama.cpp has the same doubts.** 84% of the copies are exact there, against 82 to 92% in the engine's readings. All 12
  places where it gives the right token less than 99% are in doubt in the engine too, and at two of the four lengths its greedy
  copy of `head_ring.hpp` has the wrong line. So the wrong lines come from the model, or from its four-bit file, which both
  read.
- **One reading is one draw of the rounding.** Every setting rounds the sums another way, and at such a place that moved the
  right token from 11% to 99.8%. At the full length each of three readings got one greedy copy wrong, `en.ts` once and
  `head_ring.hpp` twice, and about one sampled copy in nine has a wrong line.
- **Reading the file again first does not make the copy safe.** At 119,000 tokens the agent read each file once more right
  before it wrote it. Both places that had been in doubt were sure then, `Save` with 99.98% instead of 11% and `0` with 99.99%
  instead of 52%. But one of the five files it wrote has a wrong line where it had been sure before: `'The display settings were
  saved'` became `'The settings were saved'`.
- **An edit tool looks like the safer way.** In the other four of these nine answers Qwen3.6 changed the file with `edit_file`,
  although the request asks for the whole file. All four are right, as are the three of section 4.24. Seven are few, but the
  tool copies only the lines around the change, which leaves few places to go wrong. It is faster too: 58 to 146 tokens written
  in 5 to 13 s, against 640 to 1,501 in 53 to 122 s for a whole file.
- **Attention caches in 16 bits do not help.** At the four shorter lengths 82% of the copies are exact with them, against 82, 85
  and 92% in the readings with 8, and at the full length one greedy copy of nine is wrong as well. They cost speed: at 119,000
  tokens Qwen3.6 decodes at 6.4–6.7 tok/s instead of 12–13, as their newest positions find no room on the card. `--kv q8_0`
  stays the card's setting.
- **Qwen4 stays sure in another reading too.** Its second reading gave the same bits as its first, as its sparse attention takes
  the same positions wherever they lie. Read in steps, which rounds another way, its probabilities moved by three quarters of
  what Qwen3.6's do from reading to reading, and its nine greedy copies are exact again: four of their 9,147 tokens have less
  than 99%, and none less than 94%. At the seven places where Qwen3.6 doubts, it gives the right token 90% or more at each of
  eight lengths.
- **Not measured:** llama.cpp at 119,000 tokens, and whether Qwen3.6 has these doubts without its quantization to four bits.

### 4.26 A new chat and a changed last message start within two seconds

An agent often leaves its last request early: it opens a new chat on the same system prompt, or sends the same chat with another
last message. The engine then went back to a checkpoint some way before that place and read the rest again. Since 25 December it
keeps two more checkpoints, at places the server names: **where the system prompt with the tools ends, and where the last
message begins** ([Appendix AC](#appendix-ac)). B3 measures it on a system prompt of 25,000 tokens; "before" ran once, "now"
three times:

| Time to the first token | Qwen3.6 UD-Q4_K_M, before | now | Qwen4 UD-IQ2_XS, before | now |
|---|---:|---:|---:|---:|
| Another question on the same system prompt | 21.0 s | **0.9 s** | 30.5 s | **1.3 s** |
| Another last message, after ten turns of tool output | 51.2 s | **1.3 s** | 57.5 s | **0.9 s** |
| A new chat, after those ten turns | 63.3 s | **0.7 s** | 97.2 s | **1.0 s** |

- **A long chat had made it worse than section 4.23 says.** After one request a new chat read 2,700 tokens of the system prompt
  again; after ten turns it was 8,900, as the long chat's own checkpoints had pushed out those near the system prompt's end.
- **It needs no setting and costs no speed worth naming:** the first request takes as long as before, and the ten turns together
  about 1% longer. The engine's memory did not grow measurably.
- **`warm_start` is still of use:** it also keeps the system prompt over a restart of the server, and while other chats have the
  engine.
- **The answers are the same,** to the last digit of the probabilities, as when the whole prompt is read from its first token.
  With Qwen4 they first were not: in the fourth decimal at most, and with the old checkpoints too. The engine had noted a
  prompt's tokens twice in the head ring; now it notes them once.

### 4.27 Qwen3.6 scores a little worse in the engine than in llama.cpp

Section 4.23 found Qwen3.6's perplexity on 16,384 tokens of source code 3.4% higher in the engine than in llama.cpp with the
same weights, and 1.0% higher away from the places where it "lets go" of a passage that comes again. That was one reading a
side, and a reading is one draw of the rounding. On 25 December the engine read the text twice more ([Appendix Z](#appendix-z)):
with the prompt in smaller batches, which rounds another way, and with the attention caches in 16 bits instead of 8.

| The engine's reading | Perplexity over llama.cpp's (95%) | Away from the places where any reading lets go |
|---|---|---|
| caches in 8 bits, prompt batches of 384 (24 December) | +3.4% (1.3 to 6.2) | +1.0% (0.4 to 1.6) |
| caches in 8 bits, batches of 256 | +3.3% (1.7 to 5.2) | +1.3% (0.8 to 1.8) |
| caches in 16 bits, batches of 256 | +5.0% (3.0 to 7.3) | +1.5% (0.9 to 2.0) |

- **It did not look like chance** (section 4.28 says why it may be, all the same). All three readings are worse than
  llama.cpp's, by more than they differ from one another. If llama.cpp's reading were one more draw like them, it would be the
  best of the four in a quarter of the stretches of 256 tokens; it is in 35 of 60. llama.cpp still has a single reading with
  these weights.
- **The 8-bit attention caches are not the cause:** with 16 bits it is no better.
- **The loss is in the text from llama.cpp's repository,** six files: +1.7% (1.0 to 2.3) away from the difficult places. In this
  repository's two files it is too small to measure: +0.15% (−0.24 to 0.60). The six were public long before, so the model may know
  them by heart, where a small error costs the most; two files are few to say so.
- **Qwen4 has no such loss,** in either group. Section 4.28 looks for the cause.

### 4.28 Layer by layer, no part of the engine stands out, and the loss is no larger than chance

On 26 December every layer of the engine was set against llama.cpp's on the same text ([Appendix AD](#appendix-ad)). The
yardstick is **the exact reading**: llama.cpp's own steps with the same weights, but with every product of a quantized matrix in
32-bit floats, without rounding the inputs to 8 bits as both programs do. One run each:

| Reading | Perplexity over the exact one's (95%) | Error of a GDN layer |
|---|---|---:|
| llama.cpp | -0.1% (-2.2 to +1.9) | 3.5% |
| the engine, 1,024 tokens in batches and the rest one by one | +3.3% (+1.5 to +5.3) | 4.0%, then 1.5% |
| the engine, every token by itself | +5.3% (+3.4 to +7.6) | not recorded |
| the engine, every token in batches | +8.3% (+6.1 to +10.8) | 4.1% |

- **No layer shows a fault.** Given the same inputs, each of the 80 parts (40 layers, each before its experts and its
  experts) is closer to the exact one in the engine than in llama.cpp, when tokens go one by one. A wrong step in one of them
  would stand out.
- **Yet the engine scores worse.** What is left are small errors that add up through the layers. In
  the engine they cost the right token some of its probability; llama.cpp's are larger and cost nothing here. llama.cpp has one
  reading, so luck may have a part in that.
- **Batches are not the root of it, but they add to it.** Without any batch the loss is there too. Reading the whole text in
  batches costs 2.9% (1.3 to 4.7) more than reading it token by token, and the error of a GDN or attention layer is two to three
  times as large. The reason is a shortcut in llama.cpp's kernels for batches, which the engine used; section 4.29 takes it out.
- **The output matrix is not the cause:** the exact one in its place changes nothing.

On 27 December the engine's errors were put into the exact reading, one kind of part at a time. Everything else stayed exact:

| The engine's errors in | Perplexity over the exact one's (95%) |
|---|---|
| the GDN layers alone | +3.1% (+1.6 to +5.1) |
| the attention layers alone | +3.8% (+2.3 to +5.4) |
| the experts alone | -3.6% (-5.1 to -2.3) |
| all three | +3.3% (+1.5 to +5.4) |

- **No single kind carries the loss.** The errors of the GDN layers or of the attention layers alone cost as much as all of them
  together. Those of the experts gain about as much.
- **An error can move the score of this text by 3 to 4% either way.** The experts' errors cannot make the model better, so their
  gain must be chance or a feature of this text. The engine's loss may be the same thing. The intervals do not cover this:
  they allow for another text, not for other errors of the same size.

In the night to 28 December the engine's errors in all 80 parts were put in again, six times. Each time the error of each part
was added or taken away as a coin decided. So the errors keep their size, and only their directions change:

| The engine's errors in all 80 parts | Perplexity over the exact one's |
|---|---|
| as they are | +3.3% |
| with signs drawn at random, six passes | -4.5%, +9.1%, +4.5%, +3.4%, -4.5%, +6.2% |
| the six together | mean +2.2%, standard deviation 5.6 points |

- **The engine's 3.3% is no larger than chance.** It lies well within the six, and four of them are worse. On this text nothing
  is left that needs a cause, so the search for one ends here.
- **That does not prove that the engine has no fault.** One smaller than this spread would not show. Six passes also give the
  spread only roughly, and do not tell whether errors of this size cost anything on average.
- **That several readings of the engine agree is weak evidence.** They share most of their errors, so they lean the same way
  together. That is why section 4.27 took the loss for more than chance.
- **One text cannot judge small changes by perplexity.** A change of a few percent in this score says little about the engine.
  A part's own error and the distance from the exact probabilities are better measures.

### 4.29 Prompts read in batches are now as exact as tokens read one by one, at the same speed

The engine reads prompts with llama.cpp's kernels for batches. Before a product they round the inputs to 8 bits. Many weight
formats also need the sum of each block of inputs, and llama.cpp takes that sum before the rounding. The two then do not match,
and the error of a product is two to three times as large as need be. On 28 December the engine got a rounding step of its own
that sums the rounded inputs ([Appendix AE](#appendix-ae)). The products themselves are still llama.cpp's.

Qwen3.6 UD-Q4_K_M on the text of section 4.28, every token in batches, one run each:

| | Old sums | New sums | Token by token |
|---|---:|---:|---:|
| Error of a GDN layer | 4.12% | **1.50%** | 1.52% |
| Error of an attention layer | 4.37% | **1.89%** | 1.98% |
| Error of the experts | 2.48% | **1.13%** | 1.87% |
| Distance from the exact probabilities (KL, mean / median) | 0.124 / 0.0038 | **0.081 / 0.0016** | 0.095 / 0.0023 |
| Same likeliest token as the exact reading | 94.4% | **96.3%** | 95.7% |

"Token by token" is Appendix AD's: the errors from the reading with 1,024 tokens in batches first, the last two rows from the
one without any batch.

- **All 80 parts of the 40 layers are closer to the exact ones,** with 0.31 to 0.60 times the error they had.
- **Reading is as fast as before,** at 2,541, 3,940 and 32,000 tokens with both models, 3 runs each: within 1%, leaving out
  three runs with the old sums that had to read from the disk. Peak video memory is the same to within 2 MiB.
- **Both models pass the quality gate, 22 of 22.** Before, each passed 21 and missed a different prompt. One prompt more is
  no proof of a better model: the prompt Qwen3.6 used to miss is a near-tie.
- **The perplexity also fell,** from 8.3% to 3.1% above the exact one. Section 4.28 says why that number proves little by
  itself.
- **Qwen4 gains less.** In its 2-bit file only one matrix in each of the 30 GDN layers and a handful of others have such a
  format. Its layers were not measured.
- **llama.cpp has made the same correction itself,** in its pull request #31247 of 3 November 2026. The version this engine is
  built with (`3cf0325`, 20 September) is older. That was found only after these measurements.
- **Someone measured a loss with that correction on a GTX 1080,** the same generation of cards as the GTX 1050: Qwen3.5-9B
  Q4_K_M had a perplexity 1.2% higher and did worse in a test of their own. The measurements here do not explain it
  ([Appendix AE](#appendix-ae)).
- **Answers can differ from those of earlier builds,** as after any change of rounding. `STRATA_FOURGBVRAM_MMQ_SUMS=float`
  brings the old sums back, and with them the old answers to the last digit.

### 4.30 Prompts read 6 to 12% faster, and Qwen4 writes 4% faster

On 28 and 29 December the newer changes in llama.cpp, the PolyStrata project and Strata were gone through, and six steps (U1
to U6) were taken or left out by measurement ([docs/PLAN-2GB.md](PLAN-2GB.md)). Every run and every reason is in [Appendix
AF](#appendix-af), so that nothing has to be tried twice without need.

Reading a prompt, 3 runs each, the mean:

| Model | Prompt, tokens | Before, tok/s | Now, tok/s | Difference |
|---|---:|---:|---:|---:|
| Qwen3.6 UD-Q4_K_M | 2,541 | 209.2 | **224.7** | +7.4% |
| Qwen3.6 UD-Q4_K_M | 3,940 | 211.9 | **230.7** | +8.9% |
| Qwen3.6 UD-Q4_K_M | 31,960 | 152.8 | **161.4** | +5.6% |
| Qwen4 UD-IQ2_XS | 2,541 | 137.6 | **153.8** | +11.8% |
| Qwen4 UD-IQ2_XS | 3,940 | 122.7 | **137.1** | +11.7% |
| Qwen4 UD-IQ2_XS | 31,960 | 96.7 | **105.4** | +9.0% |

The rows of 31,960 tokens are from the test builds with the same settings given by hand, not from the final build. Prompts of
120,000 tokens were not measured again.

**What went in:**

- **Size classes for the card's experts.** One launch gave every expert as much room as the busiest one needs. Now experts
  with up to 16 tokens, up to 32 and more go in launches of their own. The answers are the same to the last digit.
- **The processor computes 70% of a prompt's experts, before 65%.** This is the one trade-off: the processor rounds differently
  from the card, so answers can differ from those of earlier builds. `--cpu-share 0.65` with
  `STRATA_FOURGBVRAM_STAGED_TILES=0` brings the old way back.
- **Faster products for Qwen4's 2-bit experts on the processor,** from the PolyStrata project: 10% less time a layer, the same
  bits.
- **Two guesses at a time for Qwen4:** 4.4% faster on average over seven prompts, from +13% to -2.6%.
- **Two repairs in the server:** tool calls that were lost, and requests with `tool_choice: none`, which read the whole chat
  again.

**What stayed out, and why:**

- **The newer llama.cpp kernels for prompts:** 2 to 15% faster by themselves in most formats, but a whole prompt gained 1% with
  Qwen3.6 and lost 2% with Qwen4. The card waits for experts from RAM, not for its kernels.
- **A share of 75% or more:** slower than 70% at two of three prompt lengths.
- **The same faster products for Qwen3.6's formats:** 3 to 9% on the products alone, and one of them gives other bits.
- **More words for Qwen4's draft (U6):** 3 to 4% at best.

**Checked at the end, with everything in:** both models pass the quality gate, 22 of 22, and an answer that goes on from a saved
system prompt is the one read from its first token, to the last digit.

**The distance from llama.cpp was measured again with the final engine,** on section 4.23's 16,384 tokens of code, one run each.
Nothing moved by more than its uncertainty. KL is the mean distance between two programs' probabilities for the next token:

| Reading | Against | KL before | KL now | Same likeliest token, before / now |
|---|---|---:|---:|---:|
| Qwen4 UD-IQ2_XS | llama.cpp | 0.0094 | 0.0094 | 97.1% / 97.2% |
| Qwen3.6 UD-Q4_K_M | llama.cpp with the same weights | 0.1255 | 0.1237 | 94.8% / 94.5% |
| Qwen3.6 UD-Q4_K_M, all in batches | the exact reading | 0.0805 | 0.0829 | 96.3% / 96.2% |

"Before" is 24 December, in the last row 28 December. The last row is the one that shows the processor's larger share.

### 4.31 Qwen4 UD-Q3_K_XL: 9% slower to read, twice as close to the larger file

The larger Qwen4 file UD-Q3_K_XL was measured on 30 December beside UD-IQ2_XS, both with the engine of 29 December ([Appendix
AG](#appendix-ag)). Speeds are the mean of 3 runs, but for the prompt of 119,960 tokens, which each file read once:

| | UD-Q3_K_XL, `--dense-type q5_k` | UD-IQ2_XS |
|---|---:|---:|
| Reading 2,541 tokens, tok/s | 136.3 | **151.9** |
| Reading 3,940 tokens, tok/s | 123.2 | **136.8** |
| Reading 31,960 tokens, tok/s | 95.7 | **105.1** |
| Reading 119,960 tokens, tok/s (1 run) | 84.0 (23.8 min) | **91.9** (21.8 min) |
| Writing p1 / p2 / p3 with the draft, tok/s | 22.4 / 25.8 / 23.0 | 20.6 / 26.9 / 22.4 |
| Writing p1 / p2 / p3 without the draft, tok/s | 19.2 / 19.3 / 19.3 | 19.1 / 19.2 / 19.2 |
| Writing after 119,960 tokens, tok/s (two sets of 3 runs) | 18.5 and 18.9 | 19.3 and 18.0 |
| KL to llama.cpp's UD-Q4_K_M, on 16,384 tokens of code | **0.0405** | 0.0895 |
| The same likeliest token as UD-Q4_K_M | **94.4%** | 91.7% |
| Perplexity on that code (UD-Q4_K_M: 2.566) | 2.539 | 2.539 |
| Quality gate | 22 of 22 | 22 of 22 (29 December) |
| Peak VRAM, MiB | 1,890 | 1,964 |
| Size of the files, GB | 30.9 | 24.5 |

- **Reading is 9 to 10% slower at every length:** 2 minutes more on a prompt of 119,960 tokens.
- **Writing is a tie.** With the draft the speed depends on how many guesses are right, and the two files write different
  answers.
- **UD-Q3_K_XL is about twice as close to UD-Q4_K_M,** far beyond chance. That it answers better is not shown: both files
  predict the code equally well, and both pass every prompt of the gate.
- **It needs more RAM.** After other large models had been in use, its first run read 7.9 GB from the disk while it wrote, at
  6.3 tok/s. The next one was back at 18.7.
- **Which to use:** UD-Q3_K_XL where 9% more reading time is acceptable, UD-IQ2_XS where the wait matters most. The next
  section adds UD-Q4_K_M, which is closer still.

### 4.32 Qwen4 UD-Q4_K_M with some matrices in a finer format: the closest file, 12 to 17% slower to read

Qwen4's still larger file UD-Q4_K_M was measured on 30 December like section 4.31's two. It was also the reason for a new
option of the engine, `--dense-q6-mib` ([Appendix AH](#appendix-ah)).

**What the option does.** This file's dense weights, which every token needs, do not fit the card as they are. So
`--dense-type q5_k` rounds 250 of their matrices to 5.5 bits a weight when the model loads. That leaves about 60 MiB of the
card unused. `--dense-q6-mib 62` spends them on a finer format for the 180 smallest matrices, Q6_K with 6.6 bits a weight. The
smallest come first because a matrix's error does not depend on its size: 140 small ones hold a tenth of these weights and
make two thirds of the error.

Speeds are the mean of 3 runs, but for the prompt of 119,960 tokens, which a file read once:

| | UD-IQ2_XS | UD-Q3_K_XL, `--dense-type q5_k` | UD-Q4_K_M, `--dense-type q5_k` | UD-Q4_K_M, `--dense-q6-mib 62` as well |
|---|---:|---:|---:|---:|
| Reading 2,541 tokens, tok/s | **151.9** | 136.3 | 127.1 | 127.2 |
| Reading 3,940 tokens, tok/s | **136.8** | 123.2 | 114.2 | 114.1 |
| Reading 31,960 tokens, tok/s | **105.1** | 95.7 | 90.7 | not measured |
| Reading 119,960 tokens, tok/s (1 run) | **91.9** (21.8 min) | 84.0 (23.8 min) | not measured | 80.6 (24.8 min) |
| Writing p1 / p2 / p3 with the draft, tok/s | 20.6 / 26.9 / 22.4 | 22.4 / 25.8 / 23.0 | 21.3 / 26.6 / 24.9 | 20.8 / 26.4 / 23.5 |
| Writing p1 without the draft, tok/s | 19.1 | 19.2 | 20.2 | 19.9 |
| Writing after 119,960 tokens, tok/s | 19.3 and 18.0 | 18.5 and 18.9 | not measured | 19.4 |
| KL to llama.cpp's UD-Q4_K_M, on 16,384 tokens of code | 0.0895 | 0.0405 | 0.0227 | **0.0180** |
| The same likeliest token as llama.cpp's UD-Q4_K_M | 91.7% | 94.4% | 95.9% | **96.0%** |
| Perplexity on that code (llama.cpp's UD-Q4_K_M: 2.566) | 2.539 | 2.539 | 2.570 | 2.568 |
| Quality gate | 22 of 22 | 22 of 22 | 20 of 22 | 22 of 22 |
| Peak VRAM, MiB | 1,964 | 1,890 | 1,902 | 1,964 |
| Size of the files, GB | 24.5 | 30.9 | 35.2 | 35.2 |

- **The option takes a fifth off the distance from llama.cpp,** almost ten times as much as another rounding of the engine has
  moved it. For scale: llama.cpp is 0.0125 away from itself when it reads the text in other batches ([Appendix
  Z](#appendix-z)).
- **It costs no reading speed and about 2% of the writing speed.**
- **Reading is slower than with UD-IQ2_XS, and less so the longer the prompt:** 16 to 17% at 2,541 and 3,940 tokens, 14% at
  31,960 and 12% at 119,960. There it is three minutes more, 24.8 instead of 21.8.
- **The gate says nothing for or against the option.** UD-Q4_K_M passes 20 prompts without it and 22 with it, UD-Q3_K_XL 22
  without it and 20 with it. It is the same two prompts both times, and small changes of the rounding decide them. One wants
  at most 45 words, and the answers that fail have 46 and 55.
- **What the distance does not show:** the reference is the same file in llama.cpp. So 0.0180 says how little of UD-Q4_K_M
  this engine loses, not that its answers are better. All three files predict the code about equally well.
- **The option is for this file.** UD-Q3_K_XL comes only 6% closer with it. Qwen3.6 UD-Q4_K_M has room for 19 MiB and came out
  14% farther away. That is no more than chance gives on this text (section 4.28), but it is no reason to use it. So the
  option is off unless it is given.
- **Which file to use:** UD-IQ2_XS where the wait matters most, UD-Q4_K_M with both options where the file with the most bits
  a weight is worth 12 to 17% of the reading speed. Its files are 11 GB larger than UD-IQ2_XS's and have to stay in RAM.

### 4.33 A test prompt with a wrong ending gave odd answers

The speed tests compare answers with each other, but nobody had read them. After the test prompt c3, a request to explain
3,940 tokens of code, three of four answers of Qwen4's larger files were odd: one copied the code, one fell into repeating a
word, and one pretended to run a command. The check is in [Appendix AH](#appendix-ah).

- **The prompt was at fault.** It ends with a line break after the empty thinking block, which neither model's chat format
  has. Without that line break all seven answers explain the code: five of the engine, with three files, and two of llama.cpp.
- **After the wrong ending small differences decide.** llama.cpp answers well there, but gives its likeliest first word only
  18 to 22%. The engine's rounding makes other words the likeliest.
- **It is not the draft and not the files.** Without the draft the engine has the same likeliest word at all 428 places of
  these answers, and llama.cpp answers well with the same files.
- **Real use is not affected.** The server writes each model's own chat format. The quality gate, the agentic tests and the
  copy tests went through it.
- **The speeds stand, but for a few.** Reading does not depend on the ending. For writing, one answer to each of the other
  long prompts was read, and they do what was asked. Only the writing speeds of UD-Q3_K_XL and UD-Q4_K_M after c3 belong to
  odd answers, and these are in the appendixes only.
- **One point is open.** As the first word UD-Q3_K_XL in the engine gives `#include` as much as `The`. In llama.cpp it is 0.4%
  against 18%, and the distance test has hardly any change that large. Whether llama.cpp moves as far when it reads this
  prompt in other batches was not tested.

### 4.34 What is next

Every step of the plan's order of work is done ([docs/PLAN-2GB.md](PLAN-2GB.md)); what is open is listed after it.

## 5. Settings that did not help

| Setting | What it did | Details |
|---|---|---|
| A VRAM reserve under 256 MiB, for more cached experts | 4–10% slower decode | [Appendix F](#appendix-f) |
| Windows of 3 for Qwen3.6 | no faster than 2; fewer guesses accepted. Qwen4 uses them since 29 December | [Appendix F](#appendix-f), [AF](#appendix-af) |
| llama.cpp's newer kernels for prompts (its version of 28 December) | whole prompts 1% faster with Qwen3.6, 2% slower with Qwen4, and another rounding | [Appendix AF](#appendix-af) |
| 75% or more of a prompt's experts on the processor | slower than 70% at two of three prompt lengths | [Appendix AF](#appendix-af) |
| Eight-token products on the processor for Qwen3.6's formats | 3–9% faster by themselves; the Q5_K one gives other bits | [Appendix AF](#appendix-af) |
| More words for Qwen4's draft (24,576 or 40,960 rows on the card) | 3–4% at best, and only where a short context leaves the room | [Appendix AF](#appendix-af) |
| `--reproducible` (a frozen expert split) with the draft | 6–11% slower; not needed with every expert on the CPU | [Appendix F](#appendix-f) |
| 15 and 18 threads | +0.5–2.7% for the engine: the second thread of a core shares its vector units | [Appendix E](#appendix-e) |
| The card computing some experts, copied over PCIe | 7–28% slower | [Appendix J](#appendix-j) |
| CPU kernels taking four weight rows a call | 0.93–1.01× the one-row kernels | [Appendix I](#appendix-i) |
| `--dense-type q6_k` with the head split | a third closer to the reference for UD-Q4_K_M, but 13–22% slower: the CPU computes the head's other 117,248 rows | [Appendix M](#appendix-m) |
| `--dense-q6-mib 19` with Qwen3.6 UD-Q4_K_M | 14% farther from llama.cpp on the one text tested: no more than chance gives there, but no gain | [Appendix AH](#appendix-ah) |
| A better rounding to Q5_K, with data on how much each input column is used | 14% less squared error by calculation, where Q6_K for the 180 smallest matrices takes away 61%: not built | [Appendix AH](#appendix-ah) |
| Recorded launches (CUDA graphs), upstream's default | Qwen3.6's decode 0–4% slower, and 56 MiB of the card | [Appendix X](#appendix-x) |
| Qwen3.6's attention caches in 16 bits (`--kv fp16`) | no surer copies in a long conversation, and decode 38–46% slower | [Appendix AB](#appendix-ab) |
| Qwen4 with prompt batches of 384 | the long prompt read 1.4× faster, but the card full and decode 9% slower | [Appendix N](#appendix-n) |
| Qwen4's draft with 16,384 or 32,768 of the head's rows on the card | faster on short prompts, but out of VRAM on a 5,068-token one | [Appendix R](#appendix-r) |
| Qwen4's draft with its state's copy in pinned RAM, written over the bus | 9% slower than on the card, and still no room for the head's 65,536 rows | [Appendix R](#appendix-r) |
| Qwen4's draft with prompt batches of 64 | fits, but M5 measured the long prompt read 1.7× slower | [Appendix R](#appendix-r) |
| The head's rows on the card ranked by how often each token occurs in code and English | held the answers' tokens no more often than the first ids | [Appendix S](#appendix-s) |

## 6. Measuring your own

The scripts and inputs that produced every number are in this repository, in [bench/2gb/](../bench/2gb/README.md):
the layout of `~/2gbvram/` on the ML350, without the models, the binaries and the results. `bench/2gb/bench/rerun.sh` runs every
suite of the report in order, each on the binary that first measured it, and stops if the power setting changes;
`bench/ebench.sh` and `bench/lbench.sh` run one `strata-fourgbvram` or `llama-bench` process and record it in a SQLite
database (the same directory). Each appendix opens with the builds that reproduce its tables, and [Appendix B](#appendix-b) maps every
binary to its commit. The agentic tests are in [bench/agentic/](../bench/agentic/).

# Appendixes

<a id="appendix-a"></a>

## Appendix A. Abbreviations and terms

Every abbreviation, name and test name this page uses. Section 1 uses none of them; the sections after it, and the
other appendixes, use them as defined here.

| Term | Meaning |
|---|---|
| Qwen3.6-35B-A3B, Qwen4-35B-A3B | the two models: 35 billion parameters, of which about 3 billion are active for each token (A3B) |
| own build, MMQ build | the engine built with Strata's own prompt products, or with llama.cpp's MMQ ones ([Appendix B](#appendix-b)) |
| GB, GiB, MB, MiB, KiB | gigabyte (10⁹ bytes), gibibyte (2³⁰ bytes), megabyte (10⁶), mebibyte (2²⁰), kibibyte (2¹⁰) |
| GTX 1050 | NVIDIA GeForce GTX 1050, the graphics card measured: 2 GB, of which 1,992 MiB are usable |
| VRAM | the graphics card's own memory |
| RAM | the host computer's main memory |
| DDR4-2133 | the RAM's kind (the fourth generation of double data rate memory) and speed (2,133 million transfers a second) |
| CPU | the host's processor |
| GPU | the graphics card's processor; "the card" below |
| HPE ML350 Gen9 | the host: a Hewlett Packard Enterprise ProLiant ML350, ninth generation |
| Xeon E5-2640 v4 | the host's Intel processor: 10 cores, 20 threads |
| Lemonade | AMD's local model server, which runs llama.cpp; the comparison of [Appendix P](#appendix-p) ran on it |
| Ryzen 7 7840HS, Radeon 780M | the laptop-class AMD processor of that comparison's machine (8 cores), and the graphics built into it, which use the system's memory |
| DDR5-5600 | the fifth generation of double data rate memory, at 5,600 million transfers a second |
| Vulkan | a cross-vendor graphics and compute interface; llama.cpp's way to run on AMD graphics there |
| VM, Proxmox | a virtual machine; the virtualization system that hosts Lemonade's |
| SoC | system on a chip: here the part of the AMD processor outside its cores and graphics (memory controller, fabric) |
| SMBus | the system management bus, where memory modules report their temperature |
| W, MHz, °C | watts, megahertz, degrees Celsius |
| vs | versus: against |
| LLM | large language model |
| MoE | mixture of experts: each layer sends each token to a few of its many "expert" sub-networks (8 of 256 here) |
| MTP | multi-token prediction: a small block of the model that guesses the next tokens ("the draft"), which the full model then checks in one step ("a window") |
| M0, M1, M2, M3, M4, M5, M6, M7 | the milestones of [docs/PLAN-2GB.md](PLAN-2GB.md): M0 the upstream engine built for this card, M1 its own settings, M2 the prompt, M3 decode speed, M4 the larger model files, M5 Qwen4, M6 Qwen4's draft, M7 the head ring |
| tok/s | tokens a second |
| ms, µs, s | milliseconds, microseconds, seconds |
| GB/s | gigabytes a second |
| GHz | gigahertz |
| Claude Code | Anthropic's coding agent, which D1 and E3 drive against the engine's server |
| A1, B1, … F1 | the agentic tests ([bench/agentic/](../bench/agentic/README.md)); B1 is a chat of 20 tool calls, each returning 1,100–3,100 tokens of a file; B3 is A3's two requests, ten of B1's turns, their last message exchanged for another, and a new chat on the same system prompt |
| prompt cache, checkpoint | what the engine keeps of a chat so the next request reads only what is new; a checkpoint is the model's state at one position, kept at the end of a prompt, where its last turn begins, and every 2,048 tokens (six at most), and beside those where the system prompt ends and where the last message begins ([Appendix AC](#appendix-ac)) |
| chat template, thinking block | the text the server builds a prompt from a chat's messages with; the `<think>` … `</think>` part of an assistant turn, empty when thinking is off |
| `preserve_thinking` | the server's option that keeps the thinking blocks of earlier turns in the prompt |
| `warm_start`, pinned | the server's option that keeps an agent's system prompt: the model's state after it stays in RAM ("pinned") for every new chat that begins with it, and in a file for the server's next start |
| time to first token | from a request's arrival to the first token of the answer: mostly reading the prompt |
| KV, attention caches | the keys and values the attention layers keep for every position of the context |
| logits | a model's scores for every token of its vocabulary, from which the next token's probabilities come |
| KL, nat | Kullback–Leibler divergence: how far one model's next-token probabilities are from a reference's (0 = the same); its unit, from natural logarithms |
| PPL | perplexity on a text: lower is better |
| bootstrap, 95% interval | the mean taken again over 2,000 random draws from the measured blocks of positions, and the range that 95% of those means fall in |
| GGUF | the model file format of llama.cpp |
| UD | Unsloth Dynamic: Unsloth's mix of formats inside one model file |
| Q2_K … Q8_0, IQ, IQ2_XS … IQ4_XS, k-quants, i-quants, the Q3 and Q4 files | llama.cpp's quantized weight formats, about the number's bits a weight: `_K` the k-quants, `IQ` the i-quants (lookup grids), `_S` `_M` `_L` `_XL` `_XS` `_XXS` size variants; UD-Q4_K_M and the like name a whole file's mix, and "the Q3 and Q4 files" UD-Q3_K_M and UD-Q4_K_M |
| q8_1, q4_0 | two more of llama.cpp's formats: 8-bit blocks with their sums (a matrix product's input), and 4-bit blocks |
| F32, F16, fp16, BF16, int8 | 32-bit float, 16-bit float (twice), bfloat16, 8-bit integer |
| q8_0, q5_k, q6_k | the engine's option values for a format (an attention-cache format, `--dense-type`) |
| PCIe | Peripheral Component Interconnect Express, the bus between the card and the host |
| AVX2, AVX-512 | the x86 CPU's vector instruction sets |
| `sm_61`, SM | the GTX 1050's compute capability 6.1 (Pascal); SM, a streaming multiprocessor (the card has five) |
| CUDA, cuBLAS | NVIDIA's programming platform, and its matrix library |
| ggml | the tensor library llama.cpp is built on, whose CPU kernels the engine also uses |
| pshufb, vpinsrq, maddubs | x86 vector instructions: a byte shuffle, a 64-bit insert, a multiply-add of bytes |
| MMQ | llama.cpp's matrix products on quantized weights for prompt batches |
| mmvq | (in code names) a matrix–vector product on quantized weights, a decoded token's |
| `dp4a` | Pascal's instruction for a dot product of four 8-bit integers |
| FA | flash attention |
| GDN | gated delta net: the linear-attention layers of Qwen3.6 and Qwen4 (30 of their 40) |
| FFN | feed-forward network |
| dense weights, dense matrices | what every token needs of a layer, all of it on the card: the projections of attention and GDN, the shared expert, the router, and Qwen4's hyper-connections. The routed experts are not among them |
| routed experts, shared expert | the 256 experts of a layer, of which the router picks 8 for each token; the small one beside them that every token goes through |
| importance data | how much each input column of a matrix is used on a sample text. Unsloth publishes it for its models (llama.cpp calls it an importance matrix), and a quantizer can weigh its errors with it |
| part (of a layer) | one of the two sums a layer adds to the running state: attention or GDN first, then the experts |
| the exact reading | llama.cpp's graph with the products of quantized matrices in 32-bit floats, the inputs not rounded to 8 bits ([Appendix AD](#appendix-ad)) |
| RMS, SiLU | root-mean-square normalization; the sigmoid linear unit |
| PLE, n-gram layer | Qwen4's per-layer embedding: a table each token's n-grams index (11 GiB) |
| HC, hyper-connections | Qwen4's four residual streams in place of one |
| QSA, the indexer | Qwen4's sparse attention: past 2,051 positions each query attends to the cells an indexer picks |
| EOS | the end-of-sequence token |
| DRAM, L2 | the host's main memory chips; the CPU's second-level cache |
| iLO | HPE's integrated Lights-Out: the server's management controller, where its Power Regulator is set |
| EPB | `energy_perf_bias`: the CPU's power/performance bias, 0 (performance) to 15 (power saving) |
| RSS | resident set size: a process's memory in RAM |
| p1, p2, p3 | the three short chat prompts (19–23 tokens): why the sky is blue, a Fibonacci function in Python, and two network protocols compared |
| s1 | upstream Strata's speed prompt (`bench/speed/prompt.txt`): a 1,905-token document on how the engine keeps an MoE model on a small card, and a question about it |
| c1, c2, c3 | coding prompts of about 3,940 tokens, a source file and a task: unit tests for llama.cpp's top-k and top-p samplers, type hints and smaller helpers for Python's `textwrap`, and the bugs of llama.cpp's `common/arg.cpp`. How these and the other fixed prompts end: [Appendix B](#appendix-b) |
| a32000, a64000, a120000 | coding-agent prompts of 31,960, 63,960 and 119,960 tokens: the engine's own source files, then a request to rewrite its GGUF reader so that every error names the file and the byte offset |
| head, head split, the head's rows | the output matrix (one row a vocabulary token, 248,320 rows); the split keeps its first rows on the card and has the CPU compute the others |
| head ring | M7: the last rows of the head's share on the card, which hold the context's tokens, the oldest replaced first |
| ring (of the attention caches), the newest rows | the last 4,096 positions' keys and values on the card (`--kv-resident`), each new position in the place of the oldest; RAM holds every position's |
| block key | one key for every four positions, by which Qwen4's indexer scores them |
| softmax | the function that turns a row of scores into weights that add up to 1 |
| recorded launches, CUDA graphs | the card's launches for a token, recorded once and then started with one call |
| plong, plong3 | a 2,541-token prompt (the fork's README and a request to summarize it), and a 7,623-token one |
| pp512, tg32, d4096, `-ub` | `llama-bench`'s tests: reading a prompt of 512 tokens, generating 32, at a depth of 4,096 tokens of context; `-ub`, its micro-batch |
| JSON, CSV, SQLite, API, UI, OS, SHA-256 | data formats, a database, a programming interface, a user interface, the operating system, a checksum |
| README | a repository's introductory file |
| Tesla P4, P40 | NVIDIA data-center cards of the same compute capability as the GTX 1050 |
| DeepSeek V4 | another model the upstream engine runs |
| nvprof, nsys, ccache, mold | NVIDIA's profilers, the older one and Nsight Systems; a compiler cache; a fast linker |

<a id="appendix-b"></a>

## Appendix B. Setup, method, the builds and the data

### When it was measured

Every number in this report was measured on the ML350 Gen9 on 17 and 18 December 2026 with the iLO's Power Regulator in
OS Control Mode, `energy_perf_bias` 0 and the `performance` governor: the cores at their turbo clocks, 3.2–3.3 GHz with
one busy and 2.6 with ten ([Appendix L](#appendix-l)). Suite clock2 ran from 09:38 to 09:49; every other suite was run again from 14:04
to 18:32 (`bench/2gb/bench/rerun.sh` and its follow-ups), each on the binary that first measured it. M4's last runs (the q6_k
runs, the longer KL text, the gate with the fixed CPU share, its `tool_loop` sweep and the runs without the draft) were
made on 18 December in the same setting. The suites were first run on 16 and 17 December with the Power Regulator in
Dynamic Power Savings Mode, which held the cores below their turbo and, under the `performance` governor, below their
base clock: those results, and this report as it stood, are in `docs/archive/BENCH-2GB-dynamic-power-savings.md`;
[Appendix L](#appendix-l) compares the two. Kept from the first runs, and said so where they appear: correctness results that do not
depend on the clock (KL and token comparisons with llama.cpp, the indexer's picks), a few timings of the card's kernels
alone ([Appendix H](#appendix-h)'s profile of Strata's own prompt products, the `test-backend-ops` figures of Appendixes [J](#appendix-j), [K](#appendix-k), the
register notes of [Appendix K](#appendix-k)), and, with a pointer to the archive, two results of builds no longer in the tree
([Appendix I](#appendix-i)'s four-row kernels, [Appendix J](#appendix-j)'s experts on the card).

### How every number was taken

- **Three runs of a test.** Each run is its own process. The rounds are interleaved (all tests once, then all
  again), so a slow moment of the machine shows up as one odd run, not as one odd test. Every table shows each run,
  then the mean and the spread, which is (max − min) / mean.
- **One run only:** Qwen3.6's B1 and its B2 without the conversation cache ([Appendix O](#appendix-o)), both sessions of F1,
  C2's answers ([Appendix T](#appendix-t)), the quality gates (three attempts a prompt in one run, and greedy, so the same
  answer three times but for the fault of [Appendix W](#appendix-w)), the settings tried on the way (suites `m2-explore`,
  `m3-explore`, `m4c-explore`, `tl-sweep`, `m6-opt` and `i3-var`), "before" at 63,960 and 119,960 tokens in
  [Appendix V](#appendix-v), llama.cpp on the CPU alone ([Appendix W](#appendix-w)), the profiles, the steps and the other Qwen4
  files in [Appendix X](#appendix-x), D2, E2 and the runs without a ring in [Appendix Z](#appendix-z), the greedy copies, the
  probabilities and the reading of the long conversation in [Appendix AA](#appendix-aa), every reading in
  [Appendix AB](#appendix-ab), "before" and the same-answer checks in [Appendix AC](#appendix-ac), every pass of
  [Appendix AD](#appendix-ad), in [Appendix AF](#appendix-af) what is marked so, in
  [Appendix AG](#appendix-ag) the prompt of 119,960 tokens and the distances, and in [Appendix AH](#appendix-ah) the same two,
  `tool_loop` and the check of the odd answers.
- **One thing at a time.** The suites ran one after another from one driver script, with nothing else on the card or
  the CPU, and a warm-up run before each model's group, so the model's file is in the page cache.
- **Peak VRAM.** The card's whole use, sampled every 50 ms with `nvidia-smi`, less its use just before the run.
- **Tokens/s.**
  - llama.cpp: `llama-bench`, one measured repetition after its warm-up.
  - strata-fourgbvram: the rate the engine prints. Greedy decoding, real chat prompts of 19–23 tokens (p1–p3), or a
    2,541-token prompt (plong: the fork's README with "Summarize the following document in three sentences.").
- **How the fixed prompts end.** The speed tests give the engine token ids, not a chat. Each prompt is one user message and
  the opening of an answer, with an empty thinking block. Not every opening is the model's own, which was noticed on 30
  December ([Appendix AH](#appendix-ah)):

| Prompts | The opening's thinking block | Whose form it is |
|---|---|---|
| p1–p3, plong and plong3 with Qwen3.6 | `<think>`, two line breaks, `</think>`, two line breaks | its own |
| p1–p3 with Qwen4, and plong with Qwen4 up to [Appendix V](#appendix-v) | `<think></think>` | its own |
| p1–p3 with Qwen4 in Appendixes [W](#appendix-w), [X](#appendix-x) and [Y](#appendix-y), and plong with Qwen4 from Appendix X on | as with Qwen3.6 | Qwen3.6's |
| the prompts with a password of Appendixes [N](#appendix-n) and [V](#appendix-v), with either model | `<think></think>` | Qwen4's |
| c1–c3, s1, a32000, a64000 and a120000, with either model | `<think></think>` and a line break | neither's |

  The number of tokens tells which it was: p1 has 21 with Qwen4's opening and 23 with Qwen3.6's, plong 2,539 and 2,541. With
  thinking off, the server also puts a line about the reasoning effort before Qwen4's chat. None of these prompts has it.

### The machine and the engine

| | |
|---|---|
| Machine | HPE ML350 Gen9, one Xeon E5-2640 v4 (10 cores, 20 threads, AVX2), 64 GB DDR4-2133 on 4 channels. iLO Power Regulator in OS Control Mode, governor `performance` (intel_cpufreq), `energy_perf_bias` 0: 3.2–3.3 GHz with one core busy, 2.6 with ten ([Appendix L](#appendix-l)) |
| Card | GTX 1050 2 GB (Pascal, `sm_61`), 1992 MiB visible to CUDA, headless; driver 580, CUDA 12.4 |
| Model | `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf` (unsloth, Qwen3.6-35B-A3B-MTP-GGUF), 12.6 GB, SHA-256 checked |
| llama.cpp | 3cf0325, built for `sm_61`. Every run: `llama-bench -m MODEL -ngl 99 -ot exps=CPU -r 1 -o json -ub 128 -t T -fa on/off`, plus `-p N -n 0` for prompts and `-p 0 -n N [-d DEPTH]` for decode |
| strata-fourgbvram | this fork, `planner-2gb` at 61bd7ef7 (M0: upstream's engine built for `sm_61`), built 15 December 22:02. Every run: `--threads T --max-context 4096 --prompt-batch 16 --stage-mib 32 --kv q8_0` plus `--window 2` (the MTP draft) or `--no-draft --window 1`. Sections 4 and 6 add `--no-gpu-experts`, and `--reproducible` where named |
| Reserve suite | the same engine with `reserve_floor_mib()`: the least reserve is 64 MiB on a card under 3 GiB. Dropped after these runs, never committed; its binary is kept as `bin/strata-fourgbvram.reserve-floor` |

What the engine's five flags do on this card:
- **With its defaults it fills the card.** The window, the most tokens that go through the model at once, is 4 when
  every guess keeps its own copy of the recurrent state. For Qwen3.6 that is about 450 MiB. The first run failed with
  "no VRAM for a prompt's buffers (26 MiB more)".
- **`--window 2`** keeps two copies.
- **`--max-context 4096 --kv q8_0`** makes the KV cache 48 MiB on the card.
- **`--prompt-batch 16 --stage-mib 32`** keep the prompt and staging buffers small. A prompt batch of 64 also fits,
  but it leaves room for 31 experts instead of 112 and decodes slower ([Appendix D](#appendix-d)).
- **Where the VRAM goes**, from the engine's own dump with the MTP draft (`STRATA_VRAM_DUMP=1`):
  - 1368 MiB: dense weights, output head and MTP block, all of them on the card.
  - 48 MiB: the KV cache.
  - 110 MiB: 112 routed experts.
  - About 4 MiB: scratch.
  - 255 MiB free: the reserve.

### The builds

Every table names the binary it ran. Each is a build of a commit of this repository's `planner-2gb` branch, in one of
two configurations: "own", with Strata's own prompt products, and "MMQ", with llama.cpp's (M2 on). The commands, and
the scripts and inputs of every run, are in [bench/2gb/](../bench/2gb/README.md); every timed run needs the power
setting of [Appendix L](#appendix-l).

| Binary (`bin/strata-fourgbvram.*`) | Commit | Build |
|---|---|---|
| `m0` | `61bd7ef7` (the engine as upstream had it, built for `sm_61`) | own |
| `reserve-floor` | `61bd7ef7` with `reserve_floor_mib()` at 64 MiB on a card under 3 GiB: never committed | own |
| `m1-first` | the first M1 build, before `2e642d3e` gave a model without a draft windows of 1: never committed | own |
| `m1` | `2e642d3e` | own |
| `m2`, `m2-own` | `b49acea5` | MMQ, own |
| `iq/bin/…base`, `…unpack` | `b49acea5`, `26ebaeb8` (branch `m3-iq-kernels`) | MMQ |
| `m3` | `294943ce` | MMQ |
| `m4c-a` | `12950ada` without its fix of the Q6_K kernel's registers: never committed | MMQ |
| `m3c` | `12950ada` | MMQ |
| `c2f`, `m4a` | the working tree that became `0070426d`: build `0070426d` | MMQ |
| `0070426` | `0070426d` | MMQ |
| `way-fix` | `bbead542` | MMQ |
| `m4-final` | `1859c7a0` | MMQ |
| `m7/build/strata-fourgbvram` | the M7 commit (branch `head-ring`, after `0a1743dc`) | MMQ |
| `ag/build/strata-fourgbvram` | `bd3cb462` | MMQ |
| `i3/build/strata-fourgbvram` | `b96f8340` | MMQ |
| `rf/build/strata-fourgbvram` | `1f9281f9` | MMQ |
| `i4/build/strata-fourgbvram` | `f721f129` without its change to the head ring | MMQ |
| `i4r/build/strata-fourgbvram` | `f721f129` | MMQ |
| `rows/build/strata-fourgbvram` | `c7c16f9b` | MMQ |
| `i4f/build/strata-fourgbvram` | `f721f129` with a first version of the fix of [Appendix Z](#appendix-z): never committed | MMQ |
| `i5f/build/strata-fourgbvram` | `aed1ac4a` | MMQ |
| `ck/build/strata-fourgbvram` | the commit of [Appendix AC](#appendix-ac) | MMQ |
| `ll/build/fourgbvram_logits_dump` | `eea08327` with a recorder (`bench/2gb/ll/stages.patch.py`): never committed in the engine | MMQ |
| `up/*build/` | listed in [Appendix AF](#appendix-af); `up/dbuild` made [Appendix AG](#appendix-ag) and the first runs of [Appendix AH](#appendix-ah) too | MMQ |
| `q6/build/strata-fourgbvram` | the commit of [Appendix AH](#appendix-ah) | MMQ |
| `llama-bench`, `llref` | llama.cpp `3cf0325`, built with CUDA for `sm_61` and flash attention | — |

The builds never committed were experiments that did not stay; each appendix that uses one says what it changed,
on top of which commit.

### The data

This repository's [bench/2gb/](../bench/2gb/README.md) has the same layout as `~/2gbvram/`, with every script and input
(not the models, the binaries or the results).

On the ML350, under `~/2gbvram/`:

| What | Where |
|---|---|
| Every run behind the tables, one row each | `results/bench.db` (SQLite, table `runs`), `results/runs.jsonl`, `results/runs.csv` (`bench/summary.py` writes it). `bench/backfill.py` added on 23 December what had not been recorded: Qwen3.6's agentic runs (suites `q36-*`), M5's check and long prompts, M6's settings, and the time of 1,274 rows. Not in it: the kernels' benches, the dumps of logits (files, below) and Lemonade's A2 (`bench/agentic/a2-lemonade.jsonl` in the repository) |
| A copy of it all | `bench/backup.sh`, run on another machine: the database, the CSVs, and every run's output and logs |
| Means and spreads | `results/summary.csv` |
| Each run's own output | `results/raw/<suite>-<test>-r<run>-<args hash>.{json,out,err,vram}`: llama-bench's JSON or the engine's answer and stderr, and the 50 ms VRAM samples |
| The rerun (17 December) | `bench/rerun.sh`: every suite of this report in order, each on the binary that first measured it, with a warm-up run before each model; it stops if the governor or `energy_perf_bias` changes. `bench/post.sh` ([Appendix I](#appendix-i)'s `quant_bench`) and `bench/post2.sh` (the profiles of [Appendix K](#appendix-k)) ran after it. `rerun/`: `log.txt` (with the clocks before and after), `results.md` (every suite's means), `m3bench-r1.txt` to `-r3.txt` ([Appendix I](#appendix-i)), `qbench-r1.txt` to `-r3.txt`, `bench-mmvq-warm-r*.log` and `bench-launches-warm-r*.log` ([Appendix K](#appendix-k): the benches run again with the card warm by `bench/post5.sh`, after `rerun.sh`'s `bench-*-r*.log` began on an idle card), `prof-<binary>.txt` with their `nvprof` traces (`prof.txt`, `rerun.sh`'s profile of the committed engine, ran with Qwen3.6's file out of the page cache and is not used: `bench/post4.sh` profiled it again warm). `bench/post3.sh` relabelled `rerun.sh`'s Qwen4 rows of 32,768 head rows, which had run with batches of 128, and ran batches of 384 |
| The tables | `bench/report_tables.py` (Appendixes [C](#appendix-c), [D](#appendix-d), [E](#appendix-e), [F](#appendix-f)), `m1_check.py`, `m2_check.py`, `m3iq_table.py`, `m3_check.py`, `m3card_check.py`, `m3card2_check.py`, `m4_table.py`, `m5grid_table.py` and `clock_table.py` (Appendixes [G](#appendix-g), [H](#appendix-h), [I](#appendix-i), [J](#appendix-j), [K](#appendix-k), [M](#appendix-m), [N](#appendix-n), [L](#appendix-l)), `summary.py`, `record.py`, `eparse.py`, `cmp_ans.py` (two answers' first differing token), `trace_an.py`, `kshape.py` and `kseq.py` (a trace's kernels: by kind, by shape, in order), `gate_record.py` (the quality gate's rows) |
| The runs under the old power setting | `results/archive/2026-12-16-dynamic-power-savings/` (its own `bench.db`, `runs.jsonl`, `runs.csv`, `summary.csv`, `raw/` and a README), `gate-2026-12-17-dynamic-power-savings/` (the gate's first runs), and the first runs' drivers, logs, tables and profiles: `bench/night.sh` to `night18.sh` and the other drivers, `night/` to `night17/`, `m2x/` to `m2x4/`, `m3x/`, `m3x2/`, `m3iq/`, `m4c/`, `c2/`, `fa-ub512/`. In the repository, `docs/archive/BENCH-2GB-dynamic-power-savings.md` is this report as it stood then |
| What does not depend on the clock | [Appendix M](#appendix-m): `m4/` (the references `ref-Q3_K_M.f32` and `ref-Q4_K_M.f32`, `llref.cpp`, `klcmp.cpp`, `code.txt` and `code.ids`, the engine's dumps' logs). [Appendix N](#appendix-n): `m5/` (the prompts, llama.cpp's references, each check's directory, the indexer's rows and picks, `q36/`, the Qwen3.6 baseline), `models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf` (llama.cpp's GGUF of Qwen4, `bench/q4split.py`), `bench/llgen.cpp`, `llcb.cpp`, `gate_exact.py`, `picks_why.py` |
| The quality gate | `gate-fix/` (18 December, the fixed share; `bench/gate-fix.sh`) and `gate/` (17 December; `bench/gate.sh`): the gate's log, each model's run config, server log, `run.py`'s JSON and text. Suites m4-gate-fix and m4-gate, one row an attempt. `tlsweep/` (`bench/tlsweep.sh`, suite tl-sweep): `tool_loop` at each share: for each run its config, server and engine logs, and `run.py`'s JSON and text |
| M7 | `m7/`: the prompts' ids (`c1.ids` to `c3.ids`, `s1.ids`, `a32000.ids`, `a64000.ids`, `a120000.ids`), `order.txt` (the ranked tokens), `m7r/`, `m7s/` and `m7long/` (each run's answer and stderr, and the log) |
| The prompt read (section 4.20) | `i3/`: `var.txt` and `var/` (the variants), `long/` (the long prompts' answers, stderr and log), `gate/`, `i3plong.txt`, and `kl/past/` and `kl/dense/` (each position's distance from llama.cpp, TSV) |
| The review of 23 December | `review/`: `llspec/` (llama.cpp with its draft), `cpuonly.txt`, `ring/` (the head ring before), `kl4/` (Qwen4 against llama.cpp on both texts: each position's distance, TSV), and `rf/check/` and `rf/check.txt` (the head ring after) |
| Decode at depth (section 4.21) | `i4/`: `sess/` (the prompts' sessions, 7 GB), `log/` (the engines' stderr), `long/` (the whole prompts' answers, stderr and log), `gate/`, `end-*` (the profiles), `benches.txt`, and the logs of `i4a.sh` to `i4d.sh`; `i4r/gate/` (Qwen4's gate) |
| The experts' input row (section 4.22) | `rows/`: `rows.txt` (every check and run, a line each), `gate/`; `i4w/` (the night's search: `copy1.txt` to `copy4.txt`, `detail.txt` and `detail2.txt`) |
| A1, A3, D2 and E2 (section 4.23) | `i5/`: `a1.jsonl`, `a1f.jsonl`, `a3.jsonl`, `a3w.jsonl` and `d2.jsonl` (each run's line) with the servers' logs beside them, `noring.txt` and `a1f.txt`, and `e2/` (each position's distance from its reference, TSV, `tables.md` and `log.txt`) |
| The copy test (section 4.24) | `copy/`: `copy-q36.jsonl` and `copy-q4.jsonl` (every answer, a line each), `prob/` (each token's probability in the right copy, TSV), `copy.txt` and `tables.md`; in the long conversation `deep-q36.jsonl`, `deep-q4.jsonl` and `deep-q36-first.jsonl` (the first wording), `deep/` (each greedy token's probability, and the probes), `deep.txt`, `deep.md` and `probe.txt` |
| The other readings (section 4.25) | `copy/`: `len-*.jsonl` (seven places at each length, a line each), `whole-*.tsv` (every token of four right copies at four lengths), `deep-q36-fp16.jsonl`, `deep-q36-q8_0-once.jsonl`, `deep-q4-q8_0-once.jsonl` and `deep-q4-q8_0.jsonl` with their folders in `deep/` (the greedy copies at the full length), `deep-q36-again.jsonl` and `deep/q36-again/` (after a second read of the file), `ll-q5k.tsv`, `ll-q5k.err` and `ll.md` (llama.cpp), `log/len-*.err` (the engine's own lines), `len-first.txt`, `len.txt`, `whole.txt`, `whole2.txt` and `three.txt` |
| The two checkpoints (section 4.26) | `ck/`: `b3-before.jsonl` and `b3.jsonl` (each request, a line) with the servers' logs beside them, `night.txt` (every check and run), `ck-first.txt` (the same-answer check before the head ring's fix), `diag-fixed.txt`, `gate/` |
| Qwen3.6 in two more readings (section 4.27) | `i5/e2/`, beside the first reading's |
| Layer by layer (section 4.28) | `ll/`: `ll.txt`, `ll2.txt`, `ll3.txt`, `ll4.txt` and `ll5.txt` (every pass, a line), `out/` (each position's distance from its references, TSV; each part's errors, `stats*.tsv` and `stats*.f32`; `tables.md`), `smoke/`. The recorded values, 47 GB, are on the data disk |
| The sums of the rounded inputs (section 4.29) | `sums/`: `sums.txt` and `sums-a32000.txt` (every check and run), `qbits.txt`, `paths-new.txt`, `paths-old.txt`, `tiles.txt`, `ctest.txt`, `bits.txt`, `same-*.txt`, `ll/` (each position's distance, TSV; each part's errors), `gate/`. The recorded values, 11 GB, are on the data disk |
| The steps U1 to U6 (section 4.30) | `up/`: a log for each script (`decide.txt` is the last check of everything together), `mmq/` (the kernels alone), and the gates of the final build in `dec/gate/`. Suites `up-*` |
| Qwen4 UD-Q3_K_XL (section 4.31) | `q3/`: `q3.txt`, `long.txt` and `deep.txt` (every run, a line), `q4km--*.tsv` (each position's distance), and its gate in `dec/gate/`. Suites `q3-*`. The saved sessions, 2 GB each, are on the data disk |
| Qwen4 UD-Q4_K_M and `--dense-q6-mib` (section 4.32) | `q6/`: `q6.txt` (every check and pass, a line), `q4km--*.tsv` and `q36--q36-q6.tsv` (each position's distance), `gate/`, and `tools/` (`tool_loop` at nine shares: each run's config, logs, JSON and text). UD-Q4_K_M's first runs are in `q3/` and `dec/gate/`, and the answer after 119,960 tokens is `q3/long-q4km-q6.json`. `imat/`: `q4-errors.txt` and `q4-errors.tsv` (each matrix's error). Suites `q3-speed`, `q3-long` and `q6-*` |
| The odd answers after c3 (section 4.33) | `q6/c3/`: `c3.txt`, every answer's token ids, each word's probability in llama.cpp (TSV), and the engine's five likeliest words at each place. Suite `q6-c3` |
| The clock | `proto/ghz2.c` (one thread a physical core; its readings are about 0.75 of the clock, so take the kernel's `/proc/cpuinfo` figure of the busy CPUs) |
| The binaries | `bin/strata-fourgbvram.m0` (M0), `.reserve-floor` (the reserve suite's build), `.m1-first` (suite m1-auto), `.m1` (M1 as committed), `.m2` (M2 with MMQ), `.m2-own` (M2 with Strata's own products), `.m3` (M3 as merged), `.m4c-a` (the first Pascal build), `.m3c` (M3 with the Pascal products as committed), `.c2f` ([Appendix K](#appendix-k)'s final build), `.m4a` (with `--dense-type`, suites m4-explore and m4-gate), `.0070426` (the committed engine: M4's head split and M5's Qwen4, suites m5-grid and clock2); `iq/bin/strata-fourgbvram.base` and `.unpack` ([Appendix I](#appendix-i)'s branch, built in `iq/build-mmq/`) |

The `runs` table has these columns:
- `time suite tool test run exit tps peak_mib wall_ms threads flash_attn n_prompt n_gen n_depth governor model args
  error`
- `extra`, a JSON object holding the engine's prompt rate, guesses, experts cached, VRAM dump, answer ids and their
  hash.

To query it:

```bash
python3 -c "import sqlite3; [print(r) for r in sqlite3.connect('results/bench.db').execute(
  \"SELECT suite, test, threads, run, tps, peak_mib FROM runs WHERE suite='threads' ORDER BY test, threads, run\")]"
```

<a id="appendix-c"></a>

## Appendix C. llama.cpp: flash attention and the micro-batch

**Builds to reproduce:** llama.cpp `3cf0325`, built with CUDA for `sm_61` and flash attention (`cmake -B build-sm61
-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-real -DGGML_CUDA_FA=ON`). The runs: `lbench.sh` from `rerun.sh`
(suites fa, fa-ub512).

Micro-batch 128 and 10 threads. Before the runs, `test-backend-ops -o FLASH_ATTN_EXT` checked the CUDA kernel against
the CPU for heads of 256: 145 of 145 cases passed (131 with F16 K, 10 with q8_0 and 4 with q4_0), none failed, and none
were unsupported.

| test | FA | runs (t/s) | mean | spread | peak VRAM MiB | on vs off |
|---|---|---|---:|---:|---|---:|
| pp512 | off | 84.19 / 83.81 / 83.72 | 83.91 | 0.6% | 1634, 1634, 1634 |  |
| pp512 | on | 83.52 / 83.79 / 83.55 | 83.62 | 0.3% | 1634, 1634, 1634 | -0.3% |
| pp2048 | off | 80.03 / 79.81 / 80.00 | 79.95 | 0.3% | 1666, 1666, 1666 |  |
| pp2048 | on | 79.29 / 79.25 / 79.53 | 79.36 | 0.3% | 1664, 1664, 1664 | -0.7% |
| pp8192 | off | 75.74 / 75.82 / 75.83 | 75.80 | 0.1% | 1796, 1796, 1796 |  |
| pp8192 | on | 74.30 / 74.27 / 74.24 | 74.27 | 0.1% | 1788, 1788, 1788 | -2.0% |
| tg32@d0 | off | 14.61 / 15.44 / 15.62 | 15.22 | 6.6% | 1600, 1600, 1600 |  |
| tg32@d0 | on | 14.87 / 15.17 / 16.27 | 15.44 | 9.1% | 1600, 1600, 1600 | +1.4% |
| tg32@d4096 | off | 12.31 / 12.30 / 12.16 | 12.25 | 1.3% | 1802, 1802, 1802 |  |
| tg32@d4096 | on | 15.65 / 15.09 / 15.37 | 15.37 | 3.7% | 1712, 1712, 1712 | +25.4% |

The result:
- **Prompts:** the same within 2%. Flash attention is slightly slower at pp8192 (−2.0%), which is past the noise.
- **Decode at depth 4096:** +25.4%, with less VRAM (1712 against 1802 MiB).
- **Decode at depth 0:** +1.4%, within the runs' spread of 6.6–9.1%.

The threads suite therefore runs with flash attention on.

### llama.cpp's default micro-batch of 512 (suite fa-ub512)

Every prompt test and decode at depth 4096 fail to create a context. At a micro-batch of 512, the output buffer for
the 248,320-token vocabulary alone is about 485 MiB. Decode at depth 0 runs (14.6–16.1 tok/s).

| test | runs | exits | first error |
|---|---:|---|---|
| pp512 | 6 | 1, 1, 1, 1, 1, 1 | no result; llama-bench: error: failed to create context |
| pp2048 | 6 | 1, 1, 1, 1, 1, 1 | no result; llama-bench: error: failed to create context |
| pp8192 | 6 | 1, 1, 1, 1, 1, 1 | no result; llama-bench: error: failed to create context |
| tg32@d0 | 6 | 0, 0, 0, 0, 0, 0 |  |
| tg32@d4096 | 6 | 1, 1, 1, 1, 1, 1 | no result; llama-bench: error: failed to create context |

<a id="appendix-d"></a>

## Appendix D. The stock engine: the baseline runs

**Builds to reproduce:** `strata-fourgbvram` at `61bd7ef7`, the own build (`m0`); llama.cpp `3cf0325` for the
comparison. The runs: `ebench.sh` from `rerun.sh` (suite m1).

The M0 build (upstream's engine built for `sm_61`), 10 threads, 128 new tokens; the long prompt 64.

| test | decode runs (t/s) | mean | spread | prompt t/s (each run) | guesses right | experts in VRAM | expert use from VRAM | peak VRAM MiB | answers alike |
|---|---|---:|---:|---|---|---:|---|---|---|
| p1/draft-w2 | 25.21 / 23.62 / 25.05 | 24.63 | 6.5% | 31.2 / 9.3 / 31.3 | 23/27, 23/27, 23/27 | 112, 112, 112 | 9.7%, 9.7%, 9.7% | 1790, 1790, 1790 | yes |
| p1/no-draft | 21.05 / 20.92 / 21.14 | 21.04 | 1.0% | 31.4 / 31.7 / 31.6 | -, -, - | 214, 214, 214 | 14.5%, 14.5%, 14.5% | 1740, 1740, 1740 | yes |
| p2/draft-w2 | 27.95 / 27.93 / 27.92 | 27.93 | 0.1% | 31.9 / 31.8 / 32.0 | 62/64, 62/64, 62/64 | 112, 112, 112 | 10.7%, 10.7%, 10.7% | 1790, 1790, 1790 | yes |
| p2/no-draft | 20.91 / 20.97 / 21.08 | 20.99 | 0.8% | 32.5 / 32.4 / 32.1 | -, -, - | 214, 214, 214 | 15.9%, 15.9%, 15.9% | 1740, 1740, 1740 | yes |
| p3/draft-w2 | 26.00 / 25.83 / 26.06 | 25.96 | 0.9% | 30.2 / 29.2 / 30.3 | 59/63, 59/65, 59/63 | 112, 112, 112 | 14.3%, 14.4%, 14.3% | 1790, 1790, 1790 | yes |
| p3/no-draft | 20.95 / 20.72 / 21.02 | 20.90 | 1.4% | 30.3 / 30.6 / 30.4 | -, -, - | 214, 214, 214 | 20.6%, 20.6%, 20.6% | 1740, 1740, 1740 | yes |
| plong/draft-w2-pb16 | 23.74 / 23.61 / 23.77 | 23.71 | 0.7% | 39.0 / 38.9 / 39.0 | 26/34, 26/34, 26/34 | 112, 112, 112 | 1.4%, 1.4%, 1.4% | 1790, 1790, 1790 | yes |
| plong/draft-w2-pb64 | 20.86 / 21.14 / 21.14 | 21.05 | 1.3% | 25.2 / 25.2 / 25.2 | 26/33, 26/33, 26/33 | 31, 31, 31 | 46.7%, 46.7%, 46.7% | 1812, 1812, 1812 | yes |

Notes:
- **"Expert use from VRAM"** counts every expert the engine ran, prompt tokens included. So for plong it mostly
  describes the prompt: at a prompt batch of 64 the engine streams experts to the card through its staging buffer,
  and at 16 it does not.
- **The experts cached** are those the engine keeps on the card after loading. The draft takes room, so there are
  112 with the draft and 214 without it.
- **Every configuration gave the same answer in all three runs.**
- **One irregular run:** p1's second run with the draft read its prompt at 9.3 tok/s and decoded at 23.62, against
  31.2–31.3 and 25.05–25.21 in the other two; its answer and guesses are the same. Nothing else in the suite moved, so
  it was most likely a moment of the box, not of the engine.

### Draft against no draft: the answers

- p1: the first 13 of 48 tokens agree
- p2: the first 128 of 128 tokens agree
- p3: the first 28 of 128 tokens agree

The two configurations hold different experts on the card (112 against 214). Where the card and the CPU compute the
same expert, the sums differ in the last bits, and at a near-tie greedy decoding then picks another token. The
engine's own documentation says answers match with and without guesses only when every expert is on the CPU. Section
4 tests exactly that.

### Against llama.cpp

Both at 10 threads.

| | strata-fourgbvram, MTP draft, every expert on the CPU ([Appendix F](#appendix-f)) | strata-fourgbvram, MTP draft, expert cache | strata-fourgbvram, no draft, expert cache | llama.cpp, flash attention on |
|---|---:|---:|---:|---:|
| Decode tok/s | 28.03 / 31.13 / 29.78 (p1 / p2 / p3) | 24.63 / 27.93 / 25.96 | 21.04 / 20.99 / 20.90 | 15.44 (tg32@d0), 15.66 (tg64@d0), 15.37 (tg32@d4096) |
| Against llama.cpp at 15.44 | +82% / +102% / +93% | +60% / +81% / +68% | +36% / +36% / +35% | = |
| Prompt tok/s | 30.5–33.0 (19–23 tokens), 38.6–38.8 (2,541 tokens) | 29.2–32.0 (one run 9.3), 38.9–39.0 | 30.3–32.5 | 83.6 (pp512), 79.4 (pp2048), 74.3 (pp8192) |
| Peak VRAM over idle, MiB | 1678 | 1790 | 1740 | 1600 (d0), 1712 (d4096), 1634–1788 (prompts) |

The two are not measured identically:
- `llama-bench` decodes from synthetic tokens at a set depth.
- The engine decodes a real answer after a 19–23-token prompt, so its decode is closest to tg@d0.
- `llama-bench` measures no speculative decoding, so in this comparison the draft's gain is the engine's alone.

<a id="appendix-e"></a>

## Appendix E. Threads and the host's bandwidth

**Builds to reproduce:** llama.cpp `3cf0325`; `strata-fourgbvram` at `61bd7ef7`, the own build (`m0`); `host_bw`
from `tools/host_bw.cpp`. The runs: `rerun.sh` (suites threads, threads-low).

The question: once the CPU does real work, is reading the experts from RAM still the limit? If decode were
memory-bound, more threads would add nothing, and the rate at which a decode reads the experts would be close to what
the host can read.

How to read the tables:
- **llama.cpp's implied read rate** is tok/s × 312.6 MiB. That is the routed experts' bytes per token for this model
  (10,002 MiB of experts, 8 of 256 used in each of 40 layers), and llama.cpp keeps all of them on the CPU.
- **The engine's implied read rate** is (1 − its share from VRAM) × 312.6 MiB / its CPU experts' time per token. The
  engine counts that time over every token it runs, drafted ones included, and a verify batch's tokens share some
  experts. So this rate is an upper bound.
- **Both are estimates, and say so.** The reads were not counted.
- **Thread counts:** 10, 15 and 18 threads are the ones you asked for. 2, 4, 6 and 8 (suite threads-low) were added,
  because all of 10, 15 and 18 fill the 10 cores and so cannot separate a memory limit from a core limit; fewer
  threads can. The engine is the M0 build with the MTP draft and its expert cache (as suite m1).

### llama.cpp

| test | threads | runs (t/s) | mean | spread | vs 10 threads | implied host read GB/s (estimate) |
|---|---:|---|---:|---:|---:|---:|
| pp512 | 10 | 83.61 / 83.55 / 83.57 | 83.58 | 0.1% | = |  |
| pp512 | 15 | 83.58 / 83.76 / 83.85 | 83.73 | 0.3% | +0.2% |  |
| pp512 | 18 | 83.51 / 83.62 / 83.69 | 83.61 | 0.2% | +0.0% |  |
| tg64@d0 | 2 | 8.23 / 8.55 / 8.46 | 8.41 | 3.9% | -46.3% | 2.8 |
| tg64@d0 | 4 | 12.01 / 12.14 / 12.00 | 12.05 | 1.2% | -23.1% | 3.9 |
| tg64@d0 | 6 | 14.09 / 14.16 / 14.09 | 14.11 | 0.5% | -9.9% | 4.6 |
| tg64@d0 | 8 | 14.82 / 14.70 / 14.61 | 14.71 | 1.5% | -6.1% | 4.8 |
| tg64@d0 | 10 | 14.71 / 16.20 / 16.08 | 15.66 | 9.5% | = | 5.1 |
| tg64@d0 | 15 | 15.12 / 15.27 / 15.42 | 15.27 | 2.0% | -2.5% | 5.0 |
| tg64@d0 | 18 | 16.50 / 16.50 / 16.47 | 16.49 | 0.2% | +5.3% | 5.4 |
| tg64@d4096 | 10 | 15.64 / 15.68 / 15.63 | 15.65 | 0.3% | = | 5.1 |
| tg64@d4096 | 15 | 14.91 / 14.93 / 14.90 | 14.91 | 0.2% | -4.7% | 4.9 |
| tg64@d4096 | 18 | 15.95 / 15.97 / 16.10 | 16.01 | 0.9% | +2.3% | 5.2 |

### strata-fourgbvram (MTP draft, window 2)

| test | threads | decode runs (t/s) | mean | spread | vs 10 threads | CPU experts ms/token (each run) | implied host read GB/s (estimate) |
|---|---:|---|---:|---:|---:|---|---:|
| p1/draft-w2 | 2 | 12.61 / 12.63 / 12.47 | 12.57 | 1.3% | -50.2% | 64.3, 64.3, 65.1 | 4.6 |
| p1/draft-w2 | 4 | 19.61 / 19.39 / 19.59 | 19.53 | 1.1% | -22.6% | 36.3, 37.1, 36.6 | 8.1 |
| p1/draft-w2 | 6 | 22.62 / 22.97 / 22.60 | 22.73 | 1.6% | -9.9% | 28.1, 26.8, 27.8 | 10.7 |
| p1/draft-w2 | 8 | 24.57 / 24.69 / 24.79 | 24.68 | 0.9% | -2.2% | 22.6, 22.3, 21.8 | 13.3 |
| p1/draft-w2 | 10 | 25.24 / 25.20 / 25.26 | 25.23 | 0.2% | = | 19.5, 19.7, 19.8 | 15.1 |
| p1/draft-w2 | 15 | 25.35 / 25.49 / 25.38 | 25.41 | 0.6% | +0.7% | 18.7, 18.7, 18.4 | 15.9 |
| p1/draft-w2 | 18 | 25.49 / 25.49 / 25.51 | 25.50 | 0.1% | +1.0% | 17.4, 17.4, 17.5 | 17.0 |
| p2/draft-w2 | 2 | 13.47 / 13.37 / 13.24 | 13.36 | 1.7% | -52.2% | 64.2, 64.6, 65.2 | 4.5 |
| p2/draft-w2 | 4 | 21.14 / 21.35 / 21.04 | 21.18 | 1.5% | -24.3% | 37.1, 36.7, 37.4 | 7.9 |
| p2/draft-w2 | 6 | 24.91 / 24.89 / 25.05 | 24.95 | 0.6% | -10.8% | 28.3, 28.4, 28.1 | 10.4 |
| p2/draft-w2 | 8 | 27.31 / 27.33 / 27.37 | 27.34 | 0.2% | -2.3% | 22.4, 22.2, 22.0 | 13.2 |
| p2/draft-w2 | 10 | 27.90 / 27.98 / 28.03 | 27.97 | 0.5% | = | 19.5, 19.4, 19.3 | 15.1 |
| p2/draft-w2 | 15 | 28.08 / 28.09 / 28.13 | 28.10 | 0.2% | +0.5% | 18.5, 18.6, 18.4 | 15.8 |
| p2/draft-w2 | 18 | 28.24 / 28.22 / 28.21 | 28.22 | 0.1% | +0.9% | 17.3, 17.4, 17.4 | 16.9 |
| p3/draft-w2 | 2 | 13.22 / 13.19 / 13.28 | 13.23 | 0.7% | -49.1% | 65.0, 65.1, 64.8 | 4.3 |
| p3/draft-w2 | 4 | 20.49 / 20.56 / 20.57 | 20.54 | 0.4% | -20.9% | 37.6, 37.5, 37.3 | 7.5 |
| p3/draft-w2 | 6 | 24.05 / 24.16 / 24.21 | 24.14 | 0.7% | -7.1% | 27.5, 26.9, 26.9 | 10.4 |
| p3/draft-w2 | 8 | 25.47 / 25.35 / 25.38 | 25.40 | 0.5% | -2.2% | 22.0, 22.6, 22.4 | 12.6 |
| p3/draft-w2 | 10 | 26.06 / 25.95 / 25.94 | 25.98 | 0.5% | = | 19.3, 20.2, 19.3 | 14.3 |
| p3/draft-w2 | 15 | 26.43 / 26.42 / 26.30 | 26.38 | 0.5% | +1.5% | 17.8, 18.0, 18.0 | 15.7 |
| p3/draft-w2 | 18 | 26.70 / 26.68 / 26.66 | 26.68 | 0.1% | +2.7% | 16.6, 16.6, 16.6 | 16.9 |

### What the host can read (`host_bw`, 4 GiB buffer)

| threads | runs (GB/s) | mean | spread |
|---:|---|---:|---:|
| 1 | 13.5 / 13.6 / 13.5 | 13.53 | 0.7% |
| 2 | 25.4 / 25.3 / 25.3 | 25.33 | 0.4% |
| 4 | 43.4 / 43.1 / 44.0 | 43.50 | 2.1% |
| 6 | 53.6 / 55.3 / 54.3 | 54.40 | 3.1% |
| 8 | 57.7 / 57.0 / 57.8 | 57.50 | 1.4% |
| 10 | 57.1 / 57.1 / 57.1 | 57.10 | 0.0% |
| 15 | 54.2 / 54.2 / 54.1 | 54.17 | 0.2% |
| 18 | 54.5 / 54.8 / 54.8 | 54.70 | 0.5% |

### The verdict

**No. Neither runtime's decode is held up by the memory bus, at any thread count tested.**

| threads | host_bw GB/s | llama.cpp tg64@d0, implied GB/s | share of host_bw | strata-fourgbvram, implied GB/s (upper bound) | share of host_bw |
|---:|---:|---:|---:|---:|---:|
| 2 | 25.3 | 2.8 | 11% | 4.5 | 18% |
| 4 | 43.5 | 3.9 | 9% | 7.8 | 18% |
| 6 | 54.4 | 4.6 | 8% | 10.5 | 19% |
| 8 | 57.5 | 4.8 | 8% | 13.0 | 23% |
| 10 | 57.1 | 5.1 | 9% | 14.8 | 26% |
| 15 | 54.2 | 5.0 | 9% | 15.8 | 29% |
| 18 | 54.7 | 5.4 | 10% | 16.9 | 31% |

The evidence:

1. **The decode reads a small share of what the host reads at the same thread count:** 8–11% for llama.cpp and
   18–31% for the engine. That holds at 2 threads, where the bus is far from full, just as at 18. A memory-bound
   decode would come close to the host's rate somewhere along the sweep. These do not come close anywhere.

2. **A model with a fixed part and a part split over the threads fits both runtimes, from 2 to 10 threads.**

   | | Fit: time per token | Fixed part at 10 threads | Fit against measured, 2–10 threads |
   |---|---|---|---|
   | llama.cpp, per token | 49 ms + 138 ms / threads | 49 of 63 ms | within 2.2% |
   | The engine's CPU expert time | 8.5 ms + 113 ms / threads | 8 of 20 ms | within 1.5% |

   - **The split part runs at about 2.4 GB/s per thread (llama.cpp) and 2.6 GB/s per thread (the engine).** That is
     310 MiB, or 90% of it for the engine, over those ms·thread. One thread alone reads 13.5 GB/s (`host_bw`, 1
     thread). So the kernels use about a fifth of what a thread could read.
   - **That rate is arithmetic.** The AVX2 kernels unpack IQ2_XS, IQ3_XXS and IQ4_XS blocks (lookup grids, signs,
     scales) and multiply.

3. **Past the 10 cores, the second thread of each core adds little:** llama.cpp −5% to +5%, the engine +0.5–2.7%.
   The two threads share the core's vector units, which is what compute-bound code shows. A memory-bound kernel would
   also gain nothing, but it would read near the bus's rate (point 1).

**What holds the decode up instead.** These are not profiled here; what the timings say:
- **llama.cpp, about 49 ms a token that threads do not shrink.** The card's part is in it: about 1.37 GB of dense
  weights, attention and head a token, at least 13 ms at the card's measured 105 GB/s. So is the round trip between
  card and CPU twice in each of the 40 layers, each one a synchronisation of llama.cpp's graph scheduler.
- **The engine, about 8.5 ms a token of its CPU expert time that threads do not shrink.** That is about 0.2 ms per
  layer, most likely for waking the threads, waiting for the router's result and gathering inputs (M3 cut it further,
  [Appendix J](#appendix-j)).

**What this means for the fork:**
- **The planner's CPU model is a rate per thread for each quant type,** not host bandwidth × an efficiency: the
  kernels reach about a fifth of the bandwidth (M3, [Appendix J](#appendix-j)).
- **The levers are arithmetic and fixed costs, not bytes:**
  - faster AVX2 kernels for IQ quants ([Appendix I](#appendix-i))
  - experts in a quant that is cheaper to unpack (K quants, [Appendix M](#appendix-m))
  - fewer synchronisation points per token ([Appendix J](#appendix-j))

<a id="appendix-f"></a>

## Appendix F. The draft against no draft, the reserve floor, the expert cache, and what they changed in the plan

**Builds to reproduce:** `strata-fourgbvram` at `61bd7ef7`, the own build (`m0`), for suites parity and cache.
Suite reserve ran `61bd7ef7` with `reserve_floor_mib()` returning 64 MiB on a card under 3 GiB (256 elsewhere), a
change never committed. The runs: `rerun.sh`.

### MTP is lossless: draft against no draft with every expert on the CPU (suite parity)

The M0 build, 10 threads, `--no-gpu-experts --reproducible`. Every routed expert is on the CPU and the split is
frozen. This is the case where the engine promises the same greedy answer with and without guesses.

| test | decode runs (t/s) | mean | spread | guesses right | CPU experts ms/token | peak VRAM MiB | answers alike | answer |
|---|---|---:|---:|---|---|---|---|---|
| p1/draft-w2 | 23.63 / 23.55 / 23.66 | 23.61 | 0.5% | 22/26, 22/26, 22/26 | 19.2, 19.4, 19.2 | 1644, 1644, 1644 | yes | d15de2984a |
| p1/no-draft | 19.86 / 20.11 / 20.18 | 20.05 | 1.6% | -, -, - | 21.1, 20.9, 20.6 | 1528, 1528, 1528 | yes | d15de2984a |
| p2/draft-w2 | 24.77 / 24.58 / 24.65 | 24.67 | 0.8% | 62/64, 62/64, 62/64 | 19.5, 19.9, 19.7 | 1644, 1644, 1644 | yes | a8c577aff3 |
| p2/no-draft | 20.05 / 20.11 / 19.99 | 20.05 | 0.6% | -, -, - | 22.1, 21.8, 22.1 | 1528, 1528, 1528 | yes | a8c577aff3 |
| p3/draft-w2 | 24.39 / 24.30 / 24.04 | 24.24 | 1.4% | 59/63, 59/63, 59/63 | 19.9, 19.9, 20.3 | 1644, 1644, 1644 | yes | b8f2d56e03 |
| p3/no-draft | 20.14 / 20.14 / 20.11 | 20.13 | 0.1% | -, -, - | 22.3, 22.2, 22.1 | 1528, 1528, 1528 | yes | b8f2d56e03 |

- p1: draft and no draft agree on 51 of 51 tokens (the whole answer)
- p2: draft and no draft agree on 128 of 128 tokens (the whole answer)
- p3: draft and no draft agree on 128 of 128 tokens (the whole answer)

The promise holds:
- **The answers are the same tokens, all of them,** on all three prompts and in all three runs.
- **Acceptance** is 85%, 97% and 94% (22 of 26, 62 of 64, 59 of 63). With the cache it is 85%, 97% and 91–94%.
- **The draft's gain** is +18% / +23% / +20% here. `--reproducible` holds it back: with every expert on the CPU and
  nothing frozen, the draft gains 39–54% and the answers are still the same tokens as here ([Appendix F](#appendix-f)).

### The reserve floor (suite reserve)

The engine always keeps at least 256 MiB of the card free, whatever `--vram-reserve-mib` asks. On this card that is an
eighth of it. The change under test lowers that floor to 64 MiB on cards under 3 GiB (`reserve_floor_mib()` in
`engine.cpp`; dropped after these runs, never committed; its binary is kept as `bin/strata-fourgbvram.reserve-floor`).
The default reserve stays 256 MiB.

The runs: MTP draft (window 2), 10 threads, `--vram-reserve-mib` 256 / 128 / 96 / 64.

| test | reserve MiB | decode runs (t/s) | mean | spread | vs 256 | prompt t/s (each run) | experts in VRAM | expert use from VRAM | swapped in | free after load MiB | peak VRAM MiB | guesses right |
|---|---:|---|---:|---:|---:|---|---:|---|---|---:|---|---|
| p1 | 256 | 25.26 / 25.16 / 25.05 | 25.16 | 0.8% | = | 30.1 / 31.1 / 31.2 | 112, 112, 112 | 9.7%, 9.7%, 9.7% | 198, 198, 198 | 254, 254, 255 | 1790, 1790, 1790 | 23/27, 23/27, 23/27 |
| p1 | 128 | 23.90 / 23.52 / 23.75 | 23.72 | 1.6% | -5.7% | 31.6 / 31.6 / 31.7 | 242, 242, 242 | 16.8%, 16.8%, 16.8% | 316, 316, 316 | 126, 126, 127 | 1918, 1918, 1918 | 22/26, 22/26, 22/26 |
| p1 | 96 | 24.12 / 24.24 / 24.10 | 24.15 | 0.6% | -4.0% | 31.6 / 30.9 / 30.7 | 274, 274, 274 | 18.6%, 18.6%, 18.6% | 325, 325, 325 | 94, 95, 95 | 1950, 1950, 1950 | 23/26, 23/26, 23/26 |
| p1 | 64 | 22.73 / 22.75 / 22.76 | 22.75 | 0.1% | -9.6% | 31.2 / 31.5 / 31.8 | 307, 307, 307 | 19.6%, 19.6%, 19.6% | 362, 362, 362 | 62, 63, 63 | 1976, 1976, 1976 | 21/27, 21/27, 21/27 |
| p2 | 256 | 27.94 / 27.88 / 28.08 | 27.97 | 0.7% | = | 31.7 / 32.0 / 31.4 | 112, 112, 112 | 10.7%, 10.7%, 10.7% | 167, 167, 167 | 254, 254, 255 | 1790, 1790, 1790 | 62/64, 62/64, 62/64 |
| p2 | 128 | 26.20 / 26.10 / 26.24 | 26.18 | 0.5% | -6.4% | 32.0 / 32.1 / 31.8 | 242, 242, 242 | 16.8%, 16.8%, 16.8% | 337, 337, 337 | 126, 126, 127 | 1918, 1918, 1918 | 62/63, 62/63, 62/63 |
| p2 | 96 | 26.00 / 26.19 / 25.99 | 26.06 | 0.8% | -6.8% | 31.8 / 31.8 / 31.8 | 274, 274, 274 | 18.2%, 18.2%, 18.2% | 367, 367, 367 | 94, 95, 95 | 1950, 1950, 1950 | 62/63, 62/63, 62/63 |
| p2 | 64 | 25.92 / 25.92 / 25.85 | 25.90 | 0.3% | -7.4% | 32.3 / 31.5 / 32.1 | 307, 307, 307 | 19.4%, 19.4%, 19.4% | 408, 408, 408 | 62, 63, 63 | 1976, 1976, 1976 | 62/63, 62/63, 62/63 |
| p3 | 256 | 26.03 / 26.04 / 26.18 | 26.08 | 0.6% | = | 30.6 / 29.5 / 30.2 | 112, 112, 112 | 14.3%, 14.3%, 14.3% | 206, 206, 206 | 254, 254, 255 | 1790, 1790, 1790 | 59/63, 59/63, 59/63 |
| p3 | 128 | 24.85 / 24.93 / 24.80 | 24.86 | 0.5% | -4.7% | 29.6 / 30.1 / 30.5 | 242, 242, 242 | 21.5%, 21.5%, 21.5% | 379, 379, 379 | 126, 126, 127 | 1918, 1918, 1918 | 59/62, 59/62, 59/62 |
| p3 | 96 | 24.26 / 24.19 / 24.32 | 24.26 | 0.5% | -7.0% | 30.9 / 30.4 / 30.9 | 274, 274, 274 | 23.2%, 23.2%, 23.2% | 423, 422, 422 | 94, 95, 95 | 1950, 1950, 1950 | 57/62, 57/61, 57/61 |
| p3 | 64 | 24.48 / 24.52 / 24.45 | 24.48 | 0.3% | -6.1% | 30.3 / 29.5 / 30.1 | 307, 307, 307 | 24.2%, 24.2%, 24.2% | 452, 452, 452 | 62, 63, 63 | 1976, 1976, 1976 | 59/63, 59/63, 59/63 |
| plong | 256 | 23.64 / 23.73 / 23.74 | 23.70 | 0.4% | = | 38.9 / 39.1 / 38.8 | 112, 112, 112 | 1.4%, 1.4%, 1.4% | 107, 107, 107 | 254, 254, 255 | 1790, 1790, 1790 | 26/34, 26/34, 26/34 |
| plong | 128 | 22.53 / 22.52 / 22.58 | 22.54 | 0.3% | -4.9% | 39.4 / 39.3 / 39.4 | 242, 242, 242 | 2.6%, 2.6%, 2.6% | 224, 224, 224 | 126, 126, 127 | 1918, 1918, 1918 | 27/33, 27/33, 27/33 |
| plong | 96 | 21.34 / 21.31 / 21.27 | 21.31 | 0.3% | -10.1% | 39.4 / 39.4 / 39.3 | 274, 274, 274 | 3.0%, 3.0%, 3.0% | 252, 252, 252 | 94, 95, 95 | 1950, 1950, 1950 | 24/34, 24/34, 24/34 |
| plong | 64 | 22.49 / 22.41 / 22.53 | 22.48 | 0.5% | -5.2% | 39.4 / 39.4 / 39.4 | 307, 307, 307 | 3.2%, 3.2%, 3.2% | 282, 282, 282 | 62, 63, 63 | 1976, 1976, 1976 | 27/33, 27/33, 27/33 |

The result:
- **Every lower reserve decodes slower,** on every prompt and in every run: −4% to −10%.
- **Prompt rates do not change.**
- **The cache fills as expected:** 242, 274 and 307 experts.
- **The share of expert uses from VRAM** only rises from 10–14% to 17–24%.
- **More experts are swapped in** during the answer: 167–206 to 316–452 for p1–p3.
- **No run failed.** The highest peak is 1976 MiB over idle.

Keeping more experts on this card costs more than it saves; [Appendix F](#appendix-f) asks why. With the cache off, the setting
[Appendix F](#appendix-f) recommends, the reserve has nothing to hold back, so the floor change has no use.

### What the expert cache on the card is worth (suite cache)

The M0 build, 10 threads. The first three settings use the MTP draft at window 2:
- **cache-on:** as the m1 suite runs, with 112 experts on the card.
- **cache-frozen:** the same, with the split frozen (`--reproducible`). This is what that flag alone costs.
- **cache-off:** every routed expert on the CPU (`--no-gpu-experts`), not frozen.

After those, still with every expert on the CPU:
- **no-draft-off:** no draft. This gives the draft's gain with no cache on either side.
- **draft-w3-off:** the draft at window 3, in the room the cache left.
- **plong/draft-w2-off:** the long prompt.

"vs cache-on" compares each row with the same prompt's cache-on row.

| test | decode runs (t/s) | mean | spread | vs cache-on | prompt t/s (each run) | experts in VRAM | expert use from VRAM | CPU experts ms/token | router wait ms/token | guesses right | peak VRAM MiB |
|---|---|---:|---:|---:|---|---:|---|---|---|---|---|
| p1/cache-on | 25.36 / 25.23 / 25.02 | 25.20 | 1.3% | = | 31.5 / 31.3 / 31.1 | 112, 112, 112 | 9.7%, 9.7%, 9.7% | 19.4, 19.6, 20.0 | 12.1, 12.0, 11.9 | 23/27, 23/27, 23/27 | 1790, 1790, 1790 |
| p1/cache-frozen | 23.51 / 23.72 / 23.97 | 23.73 | 1.9% | -5.8% | 30.8 / 31.5 / 31.2 | 112, 112, 112 | 1.2%, 1.2%, 1.2% | 20.0, 19.5, 19.2 | 13.5, 13.5, 13.5 | 22/26, 22/26, 22/26 | 1756, 1756, 1756 |
| p1/cache-off | 28.20 / 27.83 / 28.06 | 28.03 | 1.3% | +11.2% | 32.7 / 32.8 / 32.2 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 20.1, 20.8, 20.4 | 8.2, 7.8, 8.1 | 22/26, 22/26, 22/26 | 1678, 1678, 1678 |
| p2/cache-on | 27.92 / 27.94 / 27.96 | 27.94 | 0.1% | = | 30.8 / 31.8 / 31.6 | 112, 112, 112 | 10.7%, 10.7%, 10.7% | 20.2, 19.9, 19.4 | 9.7, 9.8, 10.4 | 62/64, 62/64, 62/64 | 1790, 1790, 1790 |
| p2/cache-frozen | 24.85 / 24.68 / 24.73 | 24.75 | 0.7% | -11.4% | 31.4 / 31.9 / 31.3 | 112, 112, 112 | 1.9%, 1.9%, 1.9% | 19.5, 19.6, 19.6 | 13.6, 13.6, 13.6 | 60/64, 60/64, 60/64 | 1756, 1756, 1756 |
| p2/cache-off | 31.09 / 31.15 / 31.16 | 31.13 | 0.2% | +11.4% | 33.0 / 32.9 / 33.0 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 20.8, 20.8, 20.7 | 5.7, 5.7, 5.7 | 62/64, 62/64, 62/64 | 1678, 1678, 1678 |
| p3/cache-on | 26.06 / 25.97 / 26.12 | 26.05 | 0.6% | = | 30.2 / 29.5 / 30.4 | 112, 112, 112 | 14.3%, 14.3%, 14.3% | 19.1, 19.4, 18.9 | 12.7, 12.6, 12.8 | 59/63, 59/63, 59/63 | 1790, 1790, 1790 |
| p3/cache-frozen | 24.54 / 24.44 / 24.60 | 24.53 | 0.7% | -5.8% | 30.5 / 30.3 / 29.9 | 112, 112, 112 | 1.0%, 1.0%, 1.0% | 19.7, 19.9, 19.7 | 13.9, 13.9, 13.9 | 59/62, 59/63, 59/62 | 1756, 1756, 1756 |
| p3/cache-off | 29.65 / 29.84 / 29.84 | 29.78 | 0.6% | +14.3% | 31.0 / 30.5 / 31.2 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 22.4, 21.9, 21.9 | 5.4, 5.7, 5.7 | 59/67, 59/67, 59/67 | 1678, 1678, 1678 |
| p1/no-draft-off | 20.08 / 20.25 / 20.26 | 20.20 | 0.9% | -19.9% | 32.5 / 32.8 / 32.9 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 20.9, 20.6, 20.5 | 17.3, 17.3, 17.2 | -, -, - | 1528, 1528, 1528 |
| p1/draft-w3-off | 25.09 / 25.33 / 26.49 | 25.64 | 5.5% | +1.7% | 31.4 / 32.5 / 32.0 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 21.6, 20.9, 20.4 | 9.0, 9.2, 8.9 | 27/38, 27/38, 27/34 | 1796, 1796, 1796 |
| p2/no-draft-off | 20.27 / 20.29 / 20.16 | 20.24 | 0.6% | -27.6% | 33.0 / 32.7 / 33.3 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 21.6, 21.6, 21.8 | 18.8, 18.8, 18.8 | -, -, - | 1528, 1528, 1528 |
| p2/draft-w3-off | 32.73 / 32.70 / 32.84 | 32.76 | 0.4% | +17.2% | 33.4 / 33.0 / 32.3 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 18.9, 18.9, 19.0 | 6.0, 6.2, 6.0 | 82/85, 82/84, 82/85 | 1760, 1760, 1760 |
| p3/no-draft-off | 20.01 / 20.12 / 19.96 | 20.03 | 0.8% | -23.1% | 31.6 / 30.9 / 31.1 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 22.3, 22.3, 22.6 | 19.0, 19.0, 19.0 | -, -, - | 1528, 1528, 1528 |
| p3/draft-w3-off | 27.93 / 27.77 / 27.99 | 27.90 | 0.8% | +7.1% | 31.0 / 29.9 / 30.9 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 21.7, 22.0, 21.6 | 7.0, 6.9, 7.0 | 74/95, 74/95, 74/95 | 1814, 1814, 1814 |
| plong/draft-w2-off | 25.40 / 25.45 / 25.39 | 25.41 | 0.2% | - | 38.8 / 38.6 / 38.7 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 14.8, 14.9, 14.9 | 10.6, 10.6, 10.6 | 25/35, 25/35, 25/35 | 1678, 1678, 1678 |

The result:

1. **With the draft, the cache costs speed.**
   - With every expert on the CPU, decode is +11.2%, +11.4% and +14.3% on p1–p3, and +7.2% on the long prompt
     (25.41 against 23.71 tok/s in m1).
   - The CPU then computes every expert instead of 86–90% of them, and takes 20–22 against 19–20 ms per token.
   - The router wait falls from 10–13 to 5–8 ms per token.
   - So the card's share of the experts makes the card's path longer than the CPU time it saves. Swapping experts in
     and the split's coordination also land on the critical path.
2. **Without the draft, the cache helps a little.** The m1 suite's no-draft runs, with 214 experts cached, decode
   21.04 / 20.99 / 20.90 tok/s, against 20.20 / 20.24 / 20.03 here: +4%. A plausible reason, not checked: a token
   alone meets 8 experts per layer, and the card's part of it is short. A verify batch of 2–3 tokens meets up to 24
   different experts, and few of them are cached.
3. **`--reproducible` costs the draft 6–11% and costs no draft nothing** (parity's no-draft runs: 20.05 / 20.05 /
   20.13). Most likely it runs a verify batch's tokens one at a time, for answers that cannot depend on the batch. With
   every expert on the CPU it is not needed: cache-off and no-draft-off give the parity answers token for token.
4. **The draft with every expert on the CPU gains 39% / 54% / 49% over no draft** (28.03 / 31.13 / 29.78 against
   20.20 / 20.24 / 20.03 tok/s). The answers are the same tokens: all 51, 128 and 128.
5. **Window 3 fits once the cache is off** (peak 1760–1814 MiB) **and is not better than window 2:** −8.5% on p1,
   +5.2% on p2, −6.3% on p3. Acceptance on p1 and p3 falls from 85–88% to 71–79%. Window 2 stays the setting.
6. **The prompt rate barely moves.** It is 30.5–33.0 against 29.5–31.8 tok/s on the short prompts, and 38.7 against
   39.0 on the long one. That leaves prefill as the gap to close ([Appendix D](#appendix-d)).

**The setting this section recommends for the GTX 1050:**

```
--no-gpu-experts --window 2 --kv q8_0 --max-context 4096 --prompt-batch 16 --stage-mib 32 --threads 10
```

This uses 1678 MiB over idle, decodes at 28.0–31.1 tok/s with the M0 build, and gives answers identical to plain
greedy decoding. About 300 MiB of the card is unused, and could hold a larger prompt batch or a longer context.

### What this changes in the plan

The proposal below was adopted on 16 December 2026, from these suites' first runs (`docs/archive/`); `docs/PLAN-2GB.md`
now has these milestones. The reruns' numbers above lead to the same plan.

What the suites show against `docs/PLAN-2GB.md` as it was:
- **M1, the planner's placement, is mostly done by the stock engine for Q2_K_XL.**
  - It already puts every dense weight, the head and the MTP block on the card (1368 MiB).
  - `--no-gpu-experts` already gives "no expert cache".
  - "Decodes in under 1.8 GB" is met: 1678 MiB.
  - The planner's rule, experts last, is now measured as well as reasoned: with the draft, experts on this card cost
    decode speed.
- **M4, MTP for Qwen3.6, works in the stock engine.** It is accepted 85–97% of the time on the short prompts (71–79%
  on the long one), gains 39–54% in decode, and gives exact answers.
- **The real gaps are elsewhere:**
  - prompt processing, about 2× behind llama.cpp
  - the CPU expert path, a fixed ~8.5 ms a token plus slow arithmetic
  - settings that fit the card only with flags picked by hand
  - a planner whose CPU model assumes bandwidth where the box is held up by arithmetic

The milestones proposed:

| | Scope | Done when |
|---|---|---|
| M1 | **A 2 GB profile.** On a card under 3 GiB the engine picks this report's settings itself: experts on the CPU when drafting, MTP window 2, KV q8_0, prompt and staging buffers sized to the free VRAM. The reserve floor change is dropped | `strata-fourgbvram --model M` with no flags fits and decodes at this report's cache-off rates, answers equal to plain greedy |
| M2 | **Prefill.** Spend the ~300 MiB the cache left on large prompt batches, with experts streamed through the card a layer at a time (the old M2; llama.cpp's `-ub 128` path shows the rate is there) | the 2,541-token prompt at llama.cpp's rate or better |
| M3 | **The CPU expert path.** Profile it (`--trace-dir`), cut the fixed cost per token, and speed up the AVX2 kernels for IQ quants. The planner's CPU model becomes a compute rate per thread for each quant type | decode +20% over this report; planner ceilings within 15% of measured |
| M4 | **Qwen3.6 UD-Q3_K_M** with dense requantized at load, the old M3, behind the quality gate. It also shows whether K-quant experts unpack faster on AVX2 | gate passed; tok/s against Q2_K_XL |
| M5–M6 | Qwen4, unchanged | as before |

Kept as a standing gate on every change: MTP acceptance ≥ 80% on p1–p3, and the cache-off answers identical with
and without the draft.

The benchmark reference stays llama.cpp at `-ngl 99 -ot exps=CPU -ub 128 -fa on`: decode 15.4 tok/s, prompts 74–84
tok/s.

On 18 December 2026 the order of the remaining work was set again, for the target use, agentic coding with very
large prompts: M4's last items, then the agentic tests, then M5 and M6 with the attention caches in system RAM
(`docs/PLAN-2GB.md`, "Order of work").

<a id="appendix-g"></a>

## Appendix G. M1: the card's own settings

**Builds to reproduce:** `2e642d3e`, the own build (`m1`), for suite m1-final. Suite m1-auto ran the first M1
build, never committed: `2e642d3e` without its rule that a model without a draft takes windows of 1. The runs:
`rerun.sh`.

The change was made on 16 December 2026, after the plan's revision ([Appendix F](#appendix-f)); the runs below are the reruns of 17
December, the M1 binaries `bin/strata-fourgbvram.m1` (m1-final) and `.m1-first` (m1-auto).

**The change** (`small_card_settings()` in `src/fourgbvram/engine.cpp`). On one CUDA card under 3 GiB, each of these
options that the command line leaves out takes the setting measured best in Appendixes [D](#appendix-d), [E](#appendix-e), [F](#appendix-f):
- `--prompt-batch 16` and `--stage-mib 32`
- `--kv q8_0`, for qwen35moe models
- where the model has a block that guesses ahead: `--window 2` and `--no-gpu-experts`
- where it has none, or with `--no-draft`: `--window 1`, with the expert cache

A flag that is given keeps its value, and `STRATA_SMALL_CARD=0` keeps every default. The engine prints the settings
it took. `--threads` and `--max-context` keep their defaults: 10 threads on this box (the engine's log says so) and
8,192 tokens, against the 4,096 of the runs by hand.

**The runs.** The engine with no flag but the prompt and `--max-new` (`pN/auto`, `plong/auto`), and with `--no-draft`
alone (`pN/auto-nodraft`). Each is set against the same prompt run by hand in the earlier suites:
- `pN/auto` against cache `pN/cache-off`, the best setting found. Its answers are compared with parity
  `pN/no-draft`, plain greedy decoding.
- `pN/auto-nodraft` against m1 `pN/no-draft`, the expert cache without guesses.
- `plong/auto` against cache `plong/draft-w2-off`.

Suite m1-final is the engine as committed:

| test | decode runs (t/s) | mean | spread | by hand (suite/test): runs | by hand mean | auto vs by hand | prompt t/s (each run) | experts in VRAM | peak VRAM MiB | guesses right | answers alike across runs | answer equal to |
|---|---|---:|---:|---|---:|---:|---|---|---|---|---|---|
| p1/auto | 28.14 / 28.04 / 28.15 | 28.11 | 0.4% | cache p1/cache-off: 28.20 / 27.83 / 28.06 | 28.03 | +0.3% | 31.6 / 32.9 / 32.7 | 0, 0, 0 | 1682, 1682, 1682 | 22/26 / 22/26 / 22/26 | yes | yes (parity p1/no-draft) |
| p2/auto | 30.97 / 31.15 / 31.21 | 31.11 | 0.8% | cache p2/cache-off: 31.09 / 31.15 / 31.16 | 31.13 | -0.1% | 33.4 / 32.7 / 33.2 | 0, 0, 0 | 1682, 1682, 1682 | 62/64 / 62/64 / 62/64 | yes | yes (parity p2/no-draft) |
| p3/auto | 29.80 / 29.84 / 29.63 | 29.76 | 0.7% | cache p3/cache-off: 29.65 / 29.84 / 29.84 | 29.78 | -0.1% | 31.1 / 30.8 / 30.9 | 0, 0, 0 | 1682, 1682, 1682 | 59/67 / 59/67 / 59/67 | yes | yes (parity p3/no-draft) |
| p1/auto-nodraft | 21.06 / 20.78 / 20.81 | 20.88 | 1.3% | m1 p1/no-draft: 21.05 / 20.92 / 21.14 | 21.04 | -0.7% | 31.0 / 31.3 / 31.8 | 210, 210, 210 | 1740, 1740, 1740 | - / - / - | yes | no (m1 p1/no-draft) |
| p2/auto-nodraft | 20.69 / 20.66 / 20.81 | 20.72 | 0.7% | m1 p2/no-draft: 20.91 / 20.97 / 21.08 | 20.99 | -1.3% | 32.0 / 32.2 / 32.2 | 210, 210, 210 | 1740, 1740, 1740 | - / - / - | yes | no (m1 p2/no-draft) |
| p3/auto-nodraft | 21.06 / 21.06 / 20.98 | 21.03 | 0.4% | m1 p3/no-draft: 20.95 / 20.72 / 21.02 | 20.90 | +0.7% | 30.0 / 28.6 / 29.9 | 210, 210, 210 | 1740, 1740, 1740 | - / - / - | yes | no (m1 p3/no-draft) |
| plong/auto | 25.51 / 25.39 / 25.44 | 25.45 | 0.5% | cache plong/draft-w2-off: 25.40 / 25.45 / 25.39 | 25.41 | +0.1% | 38.9 / 38.3 / 38.8 | 0, 0, 0 | 1682, 1682, 1682 | 25/35 / 25/35 / 25/35 | yes | yes (cache plong/draft-w2-off) |

The result:
- **M1 is done.** With no flags:
  - The engine decodes at 28.1 / 31.1 / 29.8 tok/s, within 0.3% of the setting picked by hand (28.0 / 31.1 /
    29.8).
  - Its peak is 1682 MiB, 4 MiB over the runs by hand, most likely for the 8,192-token context.
  - In all 9 runs, every answer is the same tokens as plain greedy decoding.
  - The long prompt decodes at 25.5 tok/s and reads at 38.3–38.9, as by hand.
- **With `--no-draft` alone, as by hand.**
  - It takes windows of 1 and keeps 210 experts on the card, against 214 at 4,096 tokens.
  - It decodes at 20.7–21.0 tok/s, within 1.3% of the runs by hand.
  - Its answers differ from those runs on all three prompts. With the cache on the card, an answer depends on which
    experts the card computes ([Appendix D](#appendix-d), "Draft against no draft"), and 4 fewer are cached here. That is the
    likely cause; it was not checked further.

**The first build (suite m1-auto)** left the window at the engine's default of 4 when the model did not guess.
- With `--no-draft`, the guesses from repeats (`--lookup`) still ran, and each needs a copy of the recurrent state
  in VRAM.
- Those copies took the room of the expert cache: 0 experts on the card, peaks of 1952–1976 MiB.
- Decode is 20.04 / 19.42 / 19.93 tok/s (runs: 20.18 / 19.76 / 20.19, 19.26 / 19.79 / 19.22, 20.04 / 19.77 /
  19.99), 5–7% slower than with the cache.
- The committed build takes windows of 1 there.
- Its runs with the draft match m1-final's: 28.06 / 31.15 / 29.90 tok/s, with the same answers.

<a id="appendix-h"></a>

## Appendix H. M2: the prompt

**Builds to reproduce:** `b49acea5`, built with llama.cpp's MMQ (`m2`) and without it (`m2-own`); the
exploration's rows on Strata's own products ran `2e642d3e`, the own build (`m1`); llama.cpp `3cf0325` for
plong/llama. The runs: `rerun.sh` (suites m2-explore, m2-final).

The change was made on 16 December 2026; the runs below are the reruns of 17 December (M2's binaries
`bin/strata-fourgbvram.m2` with MMQ and `.m2-own` without, and M1's for the own build's exploration).

**Where the prompt's time went.** The engine already reads a long prompt a layer at a time (`Engine::read()`):
- each call's rows go to pinned RAM between layers;
- from 32 tokens a batch, the experts are multiplied on the card;
- a staging buffer that the read widens (`--stage-read-mib`) holds a layer's experts, so they cross PCIe once a read.

M1's settings (batches of 16) left that path off. Turned on, it was hardly faster: batches of 32 to 128 read the
2,541-token prompt at 20–36 tok/s, against 39 at batches of 16.

`nvprof` on a read in batches of 64 (16 December) found why: Strata's own prompt products (`mmq_own.cu`) have no tile
for a card before Volta. There each expert matrix a batch uses is dequantized to halves and multiplied by cuBLAS, for
every batch of the read:

| Kernel (one read of 2,541 tokens, batches of 64) | Time | Calls |
|---|---:|---:|
| `dequant_flat_kernel<__half>` (the experts to halves) | 45.2 s | 360,400 |
| cuBLAS `maxwell_sgemm_fp16_*` | 30.4 s | 249,216 |
| copies to the card | 20.3 s | 28,301 |
| cuBLAS `gemv2T_kernel_val` | 5.1 s | 111,184 |

The fork can build llama.cpp's MMQ kernels in their place (`-DSTRATA_FOURGBVRAM_MMQ=ON` with a llama.cpp checkout
at the pinned commit, `-DSTRATA_GGML_DIR`). Their tiles work on Pascal's `dp4a`, multiplying the quantized weights by
int8 rows.

**Exploration, one run each** (not for comparison; the long prompt, `--max-new 8`). Settings are added to M1's,
and "MMQ" is the build with llama.cpp's kernels:

| build | settings | prompt t/s | free VRAM after load, MiB | peak VRAM MiB |
|---|---|---:|---:|---:|
| own (M1) | M1's (batches of 16) | 38.9 | 363 | 1682 |
| own (M1) | `--prompt-batch 32 --stage-read-mib 256` | 19.6 | 297 | 1938 |
| own (M1) | `--prompt-batch 32 --stage-read-mib 256 --stage-ring 1` | 19.5 | 297 | 1938 |
| own (M1) | `--prompt-batch 32 --stage-mib 128` | 16.0 | 201 | 1878 |
| own (M1) | `--prompt-batch 64 --stage-read-mib 256` | 28.5 | 271 | 1966 |
| own (M1) | `--prompt-batch 128 --stage-read-mib 256` | 36.1 | 217 | 1868 |
| own (M1) | `--prompt-batch 256` | 54.2 | 169 | 1924 |
| MMQ (M2) | M2's own (batches of 384) | 139.9 | 133 | 1914 |
| MMQ (M2) | `--prompt-batch 32 --stage-read-mib 256` | 76.3 | 299 | 1904 |
| MMQ (M2) | `--prompt-batch 64 --stage-read-mib 256` | 91.0 | 273 | 1930 |
| MMQ (M2) | `--prompt-batch 128 --stage-read-mib 256` | 91.8 | 219 | 1828 |
| MMQ (M2) | `--prompt-batch 192` | 108.0 | 197 | 1850 |
| MMQ (M2) | `--prompt-batch 256` | 125.0 | 175 | 1872 |
| MMQ (M2) | `--prompt-batch 256 --stage-mib 64` | 128.1 | 143 | 1904 |
| MMQ (M2) | `--prompt-batch 256 --stage-mib 128` | 135.5 | 79 | 1968 |
| MMQ (M2) | `--prompt-batch 384` | 140.3 | 133 | 1914 |
| MMQ (M2) | `--prompt-batch 512` | 167.1 | 89 | 1958 |
| MMQ (M2) | `--prompt-batch 256`, 7,623-token prompt | 117.6 | 175 | 1872 |
| MMQ (M2) | `--prompt-batch 384`, 7,623-token prompt | 136.7 | 133 | 1914 |

The MMQ rows ran on M2's binary, whose default is batches of 384; the build of the first exploration, which still had
M1's batches of 16 (25.8 tok/s then), is not kept.

What the table shows:
- **Larger batches pay more than a widened staging buffer.** A larger batch copies and decodes a layer's experts
  fewer times a read.
- **Batches of 512 leave 34 MiB of the card's 1,992,** and a widened buffer needs the room a large batch takes.
- **The prompt is the card's work:** every rate here is within 1% of the first runs' (`docs/archive/`) except M1's
  batches of 16, whose experts run on the CPU (26.6 then, 38.9 now).
- **A 7,623-token prompt peaked as high as the 2,541-token one.**

**The change.**
- **The card's settings:** on a card under 3 GiB, prompt batches of 384 with MMQ and 256 with Strata's own products
  (`Mmq::llama()`). Own products take about 50 MiB more at the same batch.
- **The build:** `setup.py` builds `strata-fourgbvram` for a card before Volta with MMQ (`fourgbvram_prompt_defs()`).
  CMake warns when a build for such a card has no MMQ.

**Suite m2-final**, the engine as committed with no settings flag, 3 runs of each:

| test | build | prompt runs (t/s) | mean | spread | vs llama.cpp | decode after it (t/s) | peak VRAM MiB | answers alike across runs |
|---|---|---|---:|---:|---:|---|---|---|
| plong/auto | MMQ | 140.2 / 140.2 / 140.2 | 140.2 | 0.0% | 1.77x | 24.78 / 24.84 / 24.97 | 1914, 1914, 1914 | yes |
| plong/nodraft-off | MMQ | 140.3 / 140.2 / 140.2 | 140.2 | 0.1% | 1.77x | 17.74 / 17.37 / 17.63 | 1748, 1748, 1748 | yes |
| plong/auto-own | own | 54.3 / 54.2 / 54.4 | 54.3 | 0.4% | 0.69x | 25.25 / 24.84 / 25.27 | 1924, 1924, 1924 | yes |
| plong3/auto | MMQ | 136.4 / 136.8 / 136.4 | 136.5 | 0.3% | 1.72x | 13.91 / 14.05 / 13.95 | 1914, 1914, 1914 | yes |
| plong/llama | llama.cpp 3cf0325, -ub 128 -fa on -t 10 | 79.3 / 79.1 / 79.3 | 79.2 | 0.2% | 1.00x | - | 1674, 1674, 1674 | - |

| test | decode runs (t/s) | mean | M1 (m1-final) runs | M1 mean | vs M1 | peak VRAM MiB | guesses right | answers alike | answer equal to parity no-draft |
|---|---|---:|---|---:|---:|---|---|---|---|
| p1/auto | 27.93 / 27.95 / 27.95 | 27.94 | 28.14 / 28.04 / 28.15 | 28.11 | -0.6% | 1912, 1912, 1912 | 22/26 / 22/26 / 22/26 | yes | yes |
| p2/auto | 31.08 / 31.01 / 31.08 | 31.06 | 30.97 / 31.15 / 31.21 | 31.11 | -0.2% | 1912, 1912, 1912 | 62/64 / 62/64 / 62/64 | yes | yes |
| p3/auto | 29.81 / 29.85 / 29.87 | 29.84 | 29.80 / 29.84 / 29.63 | 29.76 | +0.3% | 1912, 1912, 1912 | 59/67 / 59/67 / 59/67 | yes | yes |

The result:
- **M2 is done.** The engine built with MMQ reads the 2,541-token prompt at 140.2 tok/s, 1.77× llama.cpp's 79.2 on
  the same prompt.
  - A 7,623-token prompt reads at 136.5 tok/s.
  - Every run fits, with a peak of 1914 MiB.
  - Strata's own build reads at 54.3 tok/s, 1.4× M1's 38.9, but still 0.69× llama.cpp.
- **The standing gate holds.**
  - On the long prompt the answer is the same with and without the draft, every expert on the CPU.
  - On the short prompts the draft is accepted 85–97% of the time, and decode is M1's within 0.6%, with answers
    equal to plain greedy decoding.
- **The long prompt's answer changes with the products.** MMQ multiplies int8 rows, as llama.cpp does, where Strata's
  own products multiply halves. Its first sentence:
  - MMQ: "The document describes 4gbVramStrata, a project enabling the local execution of large Mixture-of-Experts
    LLMs on 4 GB VRAM laptops through adaptive PCIe caching and optimized CUDA kernels."
  - Strata's own build: "4gbVramStrata is an open-source engine that enables running large Mixture-of-Experts LLMs
    locally on laptops with only 4 GB of VRAM, featuring adaptive PCIe expert caching and a live telemetry Web UI."

  The project's quality gate (`docs/QUALITY-4GB.md`, through the server) was not run here.
- **The prompt's batches now hold their VRAM.** The short prompts peak at 1912 MiB, against 1682 in M1. Decode is no
  slower for it.

The first runs' profile is in `night9/pb64.nvprof.txt` on the ML350.

<a id="appendix-i"></a>

## Appendix I. M3: the CPU's IQ expert products

**Builds to reproduce:** branch `m3-iq-kernels`: `base` is `b49acea5` and `unpack` is `26ebaeb8`, both MMQ
builds (`735874e2` only takes the unused four-row kernels out of the build); the benches `fourgbvram_expert_dot_bench`
and `quant_bench` at `26ebaeb8`. The runs: `rerun.sh` (suite m3-iq), `post.sh` (`quant_bench`).

The branch `m3-iq-kernels` was written on 16 December 2026; the bench and decode runs below are the reruns of 17
December, with the branch's binaries (`iq/build-mmq/`, `iq/bin/`).

**The question.** With every routed expert on the CPU, the experts take 20–22 ms of each token ([Appendix H](#appendix-h)'s build).
- 37 of the 40 layers are IQ2_XS for gate and up (rows of 2,048 values) and IQ3_XXS for down (rows of 512).
- Layers 34 and 38 have IQ4_XS down. Layer 39 has IQ3_XXS gate and up, and IQ4_XS down. The draft block's are Q2_K and Q3_K.
- A decode call is one activation row against about nine experts, so ggml's one-row kernels do the work.

Two ways to make them faster were tried, cheapest first: four weight rows a call, then the rows repacked at load.

**What the one-row kernels spend their time on.** `quant_bench`, one thread, rows of the bench's sizes, 3 runs (the
median of 7 measurements each; `rerun/qbench-r1.txt` to `-r3.txt`):

| kernel | from DRAM: runs | from L2: runs | values a second (DRAM) |
|---|---|---|---:|
| IQ2_XS (74 bytes a block of 256 values) | 2.65 / 2.64 / 2.64 GB/s | 2.70 / 2.70 / 2.70 GB/s | 9.2 G |
| IQ3_XXS (98 bytes) | 2.41 / 2.42 / 2.41 GB/s | 2.47 / 2.47 / 2.47 GB/s | 6.3 G |
| IQ4_XS (136 bytes) | 7.64 / 7.66 / 7.66 GB/s | 8.35 / 8.36 / 8.36 GB/s | 14.4 G |

- **Memory does not hold them up.** From L2 they are only 2–9% faster than from DRAM.
- **IQ2_XS and IQ3_XXS spend most of their work fetching grid words.**
  - A packed block gives each group of values as an index into a table of words: 8 values a 9-bit index for IQ2_XS, 4 values
    an 8-bit one for IQ3_XXS.
  - Each group of 8 values also has a 7-bit index of its signs.
  - IQ4_XS's values are a 4-bit code each, and one pshufb turns 32 codes into values. It makes 1.6× IQ2_XS's values a
    second and 2.3× IQ3_XXS's.

**The bench.** `fourgbvram_expert_dot_bench` is new.
- **The rows:** the model's own experts, here layers 4–7, 984 MiB of IQ2_XS and IQ3_XXS.
- **The work:** each thread takes experts at random and multiplies all the rows of one by one activation row, as decode does.
  The threads start together and run 3 s.
- **A thread's rate:** the packed bytes it multiplied over its own time. The tables give the mean of the threads.
- **Cycles:** after its run each thread times its clock with a chain of adds, which gives the cycles a block of 256 values took.
  Alone, the clock read 2.89–3.39 GHz from run to run, so cycles are given at 10 threads only, where it read 2.57–2.59.
- **Bits:** `--check 16` compares every value of 16 experts' rows with the engine's kernel's, bit for bit.

### Four weight rows a call: no

Kernels taking four weight rows a call, sharing the activation row's loads, were no faster: 0.93–1.01× the one-row
kernels a thread at 10 threads for IQ2_XS, IQ3_XXS and IQ4_XS, with the same bits. They were measured in the first runs
(commit 26ebaeb8, one run each; the table is in `docs/archive/`) and taken out of the build again in 735874e2, so they
were not run again.

- **A four-row kernel shares only the activation row's loads among the rows.** Here they are a small part of the work: each
  row's grid words are its own.
- **My guess about the cause was wrong.** I took the kernels to be held up by the core's one shuffle port, where ggml builds
  each grid vector with vpinsrq and vinserti128. The broadcast versions build it on other ports, and are no faster. Without
  `perf` (blocked on the box) I could not see what does hold them up.

### Rows unpacked at load: yes

**The change.**
- **At load, each IQ2_XS and IQ3_XXS expert tensor is unpacked once into a copy** (`strata::quant::unpack_rows()`,
  `cpu_unpack()`). The CPU's products then read the copy:
  - IQ2_XS: each value's 2-bit level and its sign bit, in two planes, with the block's scales and d. 106 bytes a block, against
    74.
  - IQ3_XXS: a nibble a value, holding its 3-bit level and its sign. 134 bytes, against 98.
- **A value then needs no table lookup.** A pshufb finds 32 of them at a time, as IQ4_XS's kernel does.
- **The products are ggml's, bit for bit.**
  - ggml's kernels sum a block's products in eight int32 lanes: lane j gets values 4j..4j+3 of each sub-block of 32.
  - Here each value is the same grid byte, each product the same maddubs of it by the same signed q8, each scale the same,
    in the same lane.
  - Integer sums are exact, so the lanes are the same, and the float steps after them are the same.
- **This is not ik_llama.cpp's `_R4` layout.** `_R4` interleaves four rows and sums their products in other lanes, so its sums
  are not ggml's. Here the gain comes from the lookups, and each row keeps ggml's order.
- **Which kernels the engine takes:**
  - IQ2_XS: one row a call. In the first runs a four-row kernel of the unpacked blocks read 2.0 GB/s a thread at 10
    threads, against 3.1 for one row a call: four rows 848 bytes apart, a block at a time, are not a stream the core's
    prefetchers follow. It is not in the bench, so it was not run again.
  - IQ3_XXS: four rows a call, 3% faster than one. Its rows are only two blocks long.
  - An expert that several of a call's rows use keeps the packed rows and ggml's several-rows kernels. Those decode a row once
    for all of the rows.
- **When the engine makes the copy** (`Engine::unpack_cpu_experts()`):
  - every routed expert is on the CPU and read through the mapping, as in the small card's own setting
  - and the RAM has the copy and 4 GiB more
  - `STRATA_CPU_UNPACK=0` never makes it, and `=1` makes it whatever the experts' place.

**The bench:** 3 runs, each its own process, 3 s a measurement. GB/s are counted in packed bytes, so every line
of a format is the same work.

| kernel | 1 thread: runs | mean | spread | 10 threads, a thread: runs | mean | spread | all threads | cycles a block | vs ggml's at 10 threads |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| IQ2_XS, ggml's one row | 2.285 / 2.306 / 2.315 | 2.302 | 1.3% | 1.786 / 1.784 / 1.786 | 1.785 | 0.1% | 17.85 | 107.3 | = |
| IQ2_XS, unpacked, one row | 4.379 / 4.385 / 4.378 | 4.381 | 0.2% | 3.203 / 3.210 / 3.208 | 3.207 | 0.2% | 32.07 | 59.5 | 1.80× |
| IQ3_XXS, ggml's one row | 2.215 / 2.214 / 2.223 | 2.217 | 0.4% | 1.710 / 1.698 / 1.707 | 1.705 | 0.7% | 17.05 | 148.6 | = |
| IQ3_XXS, unpacked, four rows | 5.007 / 5.028 / 5.009 | 5.015 | 0.4% | 3.551 / 3.555 / 3.556 | 3.554 | 0.1% | 35.54 | 71.1 | 2.08× |

IQ3_XXS's unpacked rows one a call read 3.44 GB/s a thread at 10 threads (3.447 / 3.434 / 3.440), so four a call are
3% faster.

- **Every value had the engine kernel's bits:** in each run, 8,192 of IQ2_XS and 32,768 of IQ3_XXS. `cpu_x4_test` checks the
  same on random blocks with real scales, rows of 256 to 4,096 values.
- **At 10 threads the copies are read at 45.9 and 48.6 GB/s.** That is 80–85% of what the host reads (57.1 GB/s,
  [Appendix E](#appendix-e)), so faster products of these rows would soon be held up by memory.
- **The copy is 13.2 GiB for this model.**
  - Unpacking it takes 2.4 s on the 10 workers, so the engine loads in 2.8 s instead of 0.4–0.5 s.
  - The engine's peak RSS goes from 10.7 to 23.9 GiB (`/usr/bin/time`, p1).

### Decode (suite m3-iq)

How it was run:
- No settings flag, `--max-new 128`.
- **base:** M2's engine as this branch builds it before its kernels (`iq/bin/strata-fourgbvram.base`).
- **unpack:** the branch.
- **unpack-off:** the branch with `STRATA_CPU_UNPACK=0`.
- Three rounds, interleaved.

| test | decode runs (t/s) | mean | spread | vs base | CPU experts ms/token (each run) | router wait ms/token (each run) | prompt t/s (each run) | guesses right | peak VRAM MiB | answers alike across runs | answer equal to base |
|---|---|---:|---:|---:|---|---|---|---|---|---|---|
| p1/base | 27.92 / 27.83 / 28.12 | 27.96 | 1.0% | = | 20.7, 20.9, 20.2 | 8.2, 8.0, 8.5 | 30.5 / 32.1 / 31.9 | 22/26 / 22/26 / 22/26 | 1912, 1912, 1912 | yes | yes |
| p1/unpack | 29.41 / 29.30 / 29.13 | 29.28 | 1.0% | +4.7% | 14.3, 14.2, 14.2 | 12.2, 12.4, 12.4 | 34.7 / 36.0 / 36.5 | 22/26 / 22/26 / 22/26 | 1912, 1912, 1912 | yes | yes |
| p1/unpack-off | 27.83 / 28.03 / 27.97 | 27.94 | 0.7% | -0.0% | 21.1, 20.7, 20.6 | 8.0, 8.4, 8.2 | 31.5 / 30.9 / 32.1 | 22/26 / 22/26 / 22/26 | 1912, 1912, 1912 | yes | yes |
| p2/base | 31.13 / 31.20 / 31.12 | 31.15 | 0.3% | = | 20.7, 20.5, 20.8 | 5.9, 5.9, 5.8 | 32.0 / 32.8 / 32.6 | 62/64 / 62/64 / 62/64 | 1912, 1912, 1912 | yes | yes |
| p2/unpack | 32.09 / 32.07 / 31.96 | 32.04 | 0.4% | +2.9% | 13.8, 13.9, 14.1 | 11.5, 11.4, 11.2 | 36.1 / 36.3 / 36.5 | 62/64 / 62/64 / 62/64 | 1912, 1912, 1912 | yes | yes |
| p2/unpack-off | 31.19 / 31.08 / 31.17 | 31.15 | 0.4% | -0.0% | 20.7, 20.8, 20.6 | 5.9, 5.8, 5.9 | 31.7 / 32.2 / 32.8 | 62/64 / 62/64 / 62/64 | 1912, 1912, 1912 | yes | yes |
| p3/base | 29.91 / 29.82 / 29.78 | 29.84 | 0.4% | = | 21.9, 21.9, 22.1 | 5.7, 5.8, 5.6 | 30.5 / 30.4 / 30.1 | 59/67 / 59/67 / 59/67 | 1912, 1912, 1912 | yes | yes |
| p3/unpack | 30.79 / 30.63 / 30.60 | 30.67 | 0.6% | +2.8% | 14.2, 14.6, 14.4 | 12.0, 11.7, 11.9 | 35.5 / 35.5 / 35.4 | 59/66 / 59/67 / 59/67 | 1912, 1912, 1912 | yes | yes |
| p3/unpack-off | 29.77 / 29.75 / 29.91 | 29.81 | 0.5% | -0.1% | 22.0, 22.2, 21.7 | 5.6, 5.5, 5.9 | 31.2 / 30.5 / 30.8 | 59/67 / 59/67 / 59/67 | 1912, 1912, 1912 | yes | yes |
| plong/base | 26.64 / 26.53 / 26.51 | 26.56 | 0.5% | = | 1.1, 1.2, 1.2 | 0.4, 0.4, 0.3 | 140.2 / 140.5 / 140.4 | 55/69 / 55/69 / 55/69 | 1914, 1914, 1914 | yes | yes |
| plong/unpack | 27.61 / 27.52 / 27.54 | 27.56 | 0.3% | +3.8% | 0.7, 0.7, 0.7 | 0.7, 0.7, 0.7 | 140.3 / 140.2 / 140.4 | 55/66 / 55/66 / 55/66 | 1914, 1914, 1914 | yes | yes |

The result:
- **The CPU's experts take 31–34% less time a token, and decode is 2.8–4.7% faster** on p1–p3, and 3.8% faster after the
  long prompt.
- **Every answer is base's, token for token, and so are the guesses accepted.** The guesses made differ by 1 to 3 in 4
  of the 12 unpack runs (p3's first, and the long prompt's). With `STRATA_CPU_UNPACK=0` the branch decodes as base,
  within 0.1%.
- **The CPU now waits for the card.**
  - Router wait is the CPU's wait for the card to route the next layer. It goes from 5.5–8.5 to 11.2–12.4 ms a token.
  - That is most of what the experts gained: a token takes 0.9–1.6 ms less, where the experts take 6.4–7.6 ms less.
  - What holds decode up now is the card's side of each layer and the fixed part of each layer's round trip ([Appendix E](#appendix-e)), not the
    CPU's products.
- **Short prompts read 12–17% faster** (30.1–32.8 to 34.7–36.5 tok/s): their experts are computed on the CPU too. The
  long prompt reads at 140 tok/s either way: its products are the card's.
- **M3's target is not reached by the products alone.** The target is +20% decode over the best of [Appendix F](#appendix-f). The rest has to
  come from the round trip and the card's side.

What it leaves:
- **Whether the copy is worth its RAM is your call.** It is 13.2 GiB beside the 12.6 GB model file, on a box with 64 GB, and it
  is on by default where every expert is on the CPU. `STRATA_CPU_UNPACK=0` turns it off.
- **Only measured on Broadwell.** The unpacked kernels are AVX2. A CPU with AVX-512 takes them too, untested. The packed AVX2
  kernels stay as they were.
- **Other formats are untested.** IQ2_XXS, IQ2_S and IQ3_S have grids too, and could be unpacked the same way. This model has none
  of them on the CPU.

Every run is in `results/bench.db` (suite `m3-iq`), the bench's output in `rerun/m3bench-r1.txt` to `-r3.txt`, and the
decode table came from `bench/m3iq_table.py`.

<a id="appendix-j"></a>

## Appendix J. M3: the workers' spin, the merged decode and the planner

**Builds to reproduce:** `294943ce`, the MMQ build (`m3`), for suites m3-explore, m3-final and m3-planner; the
planner `tools/vram_planner.py` at `1859c7a0`. The runs: `rerun.sh`.

The changes were made on 16 December 2026; the runs below are the reruns of 17 December, on M3's binary
(`bin/strata-fourgbvram.m3`). [Appendix I](#appendix-i) is the CPU kernels' half of M3, from its own branch; this section is the
rest, and the two together on `planner-2gb`.

### The workers slept at every layer

The CPU experts' workers spun 20,000 `pause` instructions before they slept, "about a millisecond".
- That holds where `pause` takes about 140 cycles (Skylake and later). On Broadwell it takes about 10, so on this
  Xeon E5-2640 v4 the spin lasted about 80 µs.
- That is less than the card's part of a layer in a decode step, about 0.4 ms. So the workers slept at every layer,
  and every layer woke them again.
- They now spin 1 ms by the clock (`STRATA_SPIN_US`).

Exploration, one run each, p1–p3, 128 tokens (suite m3-explore, M3's binary with `STRATA_SPIN_US`):

| idle spin | p1 | p2 | p3 |
|---|---:|---:|---:|
| 80 µs (the old count, here) | 29.28 | 31.92 | 30.65 |
| 1 ms (the new default) | 29.84 | 32.30 | 31.13 |
| 3 ms | 29.75 | 32.33 | 31.19 |

The 1 ms spin gains 1.2–1.9% over 80 µs at the turbo clock. In the first runs, under the iLO's power saving
(`docs/archive/`), it gained 4–11%: a slow core took longer to wake.

**Thread count** (one run each, 1 ms spin):

| threads | p1 | p2 | p3 |
|---|---:|---:|---:|
| 8 | 29.32 | 32.01 | 30.59 |
| 10 (the default) | 29.84 | 32.30 | 31.13 |
| 15 | 30.13 | 32.49 | 31.33 |
| 20 | 28.47 | 31.32 | 30.31 |

15 threads give +0.6–1.0%, 8 and 20 less. The default stays 10 threads, unpinned (`STRATA_CPU_AFFINITY=1`, one
worker a core, was 2–4% slower in the first runs and was not run again).

**Where a call's time goes** (`STRATA_CPU_PROF=1`, new; plain decoding of p2, 128 tokens, suite m3-planner):
- **Calls:** 5,240 calls, mostly of one row against 8.6 distinct experts (9.2 experts of 1.2 rows).
- **With ggml's kernels:** 574 µs a call. The 10 workers are 92% busy, all of it in the IQ2_XS and IQ3_XXS products
  at 1.74 and 1.61 GB/s a thread.
- **With the rows unpacked ([Appendix I](#appendix-i)):** 368 µs a call, 94% busy, at 2.42 and 2.85 GB/s a thread.
- **No waiting:** waiting for gate/up before down, quantizing and summing take under 1%.

### The card computing some experts: tried, made decode slower

The engine already copies experts to the card from a pinned copy in RAM, the adaptive PCIe split of its expert-cache
mode. Made to work with every expert on the CPU and the half-step pipeline, it pinned a 10.4 GiB copy at load (4.1 s)
and copied a few of each call's experts to the card while the CPU computed the rest.

One run each, p2, 128 tokens, in the first runs (its table is in `docs/archive/`; the build is not in the tree, so
it was not run again): one expert a call on the card was 7% slower than none, and four were 28% slower. An adaptive
share fell to about 0.1 expert a call and decoded within 2% of none.

Why it lost:
- **The card's IQ products are slow on Pascal.** By `nvprof`, the engine's `mmvq_slots_kernel` took about 290 µs for
  IQ2_XS gate and up and about 250 µs for IQ3_XXS down, for 3 experts. That is as long as the 10 CPU threads take
  for all 9 of a call's experts.
  - The `STRATA_SLOTS_WARP`, `STRATA_IQ_SLOT_LANES` and `STRATA_IQ3_LANES` variants were no faster.
  - llama.cpp's own matrix-vector product is about 5× faster on this card (`test-backend-ops`, the first runs:
    4096 × 14336 IQ2_XS in 583 µs, IQ3_XXS in 688 µs).
  - This is likely also why the expert cache on the card cost the draft speed in [Appendix F](#appendix-f).
- **The copies slowed the CPU.** Its products fell by about 7% a thread while the copies ran.
- **A call's copies waited for the one before.** They waited for the previous call's experts on the card to be done.
- **The answers would no longer repeat.** The card's products round differently from the CPU's, and which experts
  went to the card depended on timing.

It is not in the tree.

### M3 as merged (suite m3-final)

The 1 ms spin, and the IQ2_XS and IQ3_XXS experts unpacked at load ([Appendix I](#appendix-i)). The MMQ build, no settings flag, 3
runs each:

| test | decode runs (t/s) | mean | spread | vs M1's best | vs M2 (m2-final) | CPU experts ms/token | card wait ms/token | guesses right | answers alike | answer equal to |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| p1/auto | 29.77 / 29.85 / 29.94 | 29.85 | 0.6% | +16.7% | +6.8% | 13.4 / 13.4 / 13.3 | 12.8 / 12.6 / 12.7 | 22/26 / 22/26 / 22/26 | yes | parity no-draft: yes |
| p1/auto-nounpack | 28.48 / 28.42 / 28.50 | 28.47 | 0.3% | +11.2% | +1.9% | 20.1 / 20.1 / 20.1 | 8.4 / 8.4 / 8.4 | 22/26 / 22/26 / 22/26 | yes | parity no-draft: yes; p1/auto: yes |
| p1/nodraft-off | 25.35 / 25.08 / 25.33 | 25.25 | 1.1% | -1.3% | -9.6% | 12.6 / 12.9 / 12.5 | 17.6 / 17.6 / 17.5 | - / - / - | yes | parity no-draft: yes; p1/auto: yes |
| p2/auto | 32.36 / 32.29 / 32.29 | 32.31 | 0.2% | +8.4% | +4.0% | 13.0 / 13.2 / 13.2 | 12.0 / 11.8 / 11.7 | 62/64 / 62/64 / 62/64 | yes | parity no-draft: yes |
| p2/auto-nounpack | 31.39 / 31.37 / 31.42 | 31.39 | 0.2% | +5.3% | +1.1% | 20.6 / 20.5 / 20.5 | 5.9 / 5.8 / 5.9 | 62/64 / 62/64 / 62/64 | yes | parity no-draft: yes; p2/auto: yes |
| p2/nodraft-off | 25.22 / 25.05 / 25.36 | 25.21 | 1.2% | -15.4% | -18.8% | 12.8 / 13.0 / 12.8 | 19.0 / 19.0 / 18.9 | - / - / - | yes | parity no-draft: yes; p2/auto: yes |
| p3/auto | 31.18 / 31.12 / 31.17 | 31.16 | 0.2% | +9.7% | +4.4% | 13.5 / 13.7 / 13.6 | 12.3 / 12.1 / 12.3 | 59/65 / 59/65 / 59/65 | yes | parity no-draft: yes |
| p3/auto-nounpack | 30.08 / 29.97 / 30.04 | 30.03 | 0.4% | +5.8% | +0.6% | 21.5 / 21.9 / 21.7 | 5.8 / 5.6 / 5.7 | 59/67 / 59/67 / 59/67 | yes | parity no-draft: yes; p3/auto: yes |
| p3/nodraft-off | 25.09 / 25.01 / 25.32 | 25.14 | 1.2% | -11.4% | -15.8% | 13.0 / 13.2 / 12.7 | 19.2 / 19.1 / 19.2 | - / - / - | yes | parity no-draft: yes; p3/auto: yes |

The long prompt: prompt 140.3 / 140.2 / 140.9 tok/s (M2: 140.2 / 140.2 / 140.2), decode after it 26.09 / 26.05 / 26.22
tok/s (M2: 24.78 / 24.84 / 24.97), peak VRAM 1914, 1914, 1914 MiB, answers alike across runs.

The result:
- **Decode with the draft:** 29.9 / 32.3 / 31.2 tok/s, +16.7% / +8.4% / +9.7% over M1's best by hand.
  - The spin alone (`auto-nounpack`) gives +11.2% / +5.3% / +5.8%.
  - The +20% target is not reached.
- **Plain decoding with every expert on the CPU** is 25.1–25.3 tok/s, against 20.0–20.2 in M1 ([Appendix F](#appendix-f)): +25%.
- **Every answer is plain greedy decoding's,** and with every expert on the CPU the same with and without the draft.
- **The card is now the limit.**
  - The CPU's experts take 13–14 ms a token, down from 20–22. The CPU's wait for the card rose from 6–8 to 12–13 ms
    a token.
  - In halves the card reads every layer's dense weights twice a step. The engine times both ways and keeps halves
    (`pick_way()`).
  - The next gain is on the card's side: its dense products on Pascal, and the round trip of every layer.

### The planner's CPU model (suite m3-planner)

`tools/vram_planner.py` modelled the CPU's experts as the host's bandwidth × 0.7. [Appendix E](#appendix-e) showed the arithmetic
bounds them, so the model now has:
- **The CPU's products:** each expert type at its own GB/s a thread times `--threads`, capped by the bandwidth.
  - Measured by `STRATA_CPU_PROF` at 10 threads: IQ2_XS 2.43 and IQ3_XXS 2.81 GB/s a thread, unpacked.
  - Other types: `--cpu-other-gbs`, 2.0, an assumption.
- **A fixed cost a MoE layer** (`--layer-us`): 240 µs, fitted to plain decoding at 10 threads.
- **`--no-gpu-experts`:** no expert cache, the engine's small-card setting.

Plain decoding, p2, 128 tokens, 3 runs each, against the planner's figure (Qwen3.6 UD-Q2_K_XL,
`--no-gpu-experts --kv-type q8_0 --context 8192 --kv-window 8192`):

| setting | runs (t/s) | mean | the CPU's products, a thread | planner | planner vs measured |
|---|---|---:|---|---:|---:|
| 10 threads, unpacked (fitted) | 25.30 / 25.28 / 25.15 | 25.24 | 2.43 / 2.81 GB/s | 25.3 | 0% |
| 10 threads, ggml's kernels | 21.12 / 21.13 / 21.01 | 21.09 | 1.72 / 1.61 GB/s | 21.7 | +3% |
| 5 threads, unpacked | 20.90 / 20.86 / 21.05 | 20.94 | 2.85 / 3.29 GB/s | 19.0 | −9% |
| 5 threads, ggml's kernels | 16.52 / 16.42 / 16.30 | 16.41 | 1.99 / 1.85 GB/s | 15.3 | −7% |

How the planner was run:
- The ggml rows give it the measured rates (`--cpu-type-gbs IQ2_XS=1.72 --cpu-type-gbs IQ3_XXS=1.61`).
- The 5-thread rows add `--threads 5` and keep the 10-thread rates. A thread is faster when fewer share the memory,
  which is the −9% and −7%.
- Every figure is within 15% of the measurement, as M3 asked.
- The draft's gain is not in the model.

<a id="appendix-k"></a>

## Appendix K. M3: the card's side

**Builds to reproduce:** `12950ada`, the MMQ build (`m3c`), for suite m3-card-final. Suite m3-card ran
`12950ada` without its fix of the Q6_K kernel's registers, never committed. Suite m3-card2's binary (`c2f`) was the
working tree that became `0070426d`: build `0070426d`. The kernel benches (`pascal_mmvq_parity`,
`fourgbvram_pascal_launches_test`) are the own build at `0070426d`. The runs: `rerun.sh`, `post2.sh`, `post4.sh` and
`post5.sh`.

### M3: the card's side (suites m3-card, m3-card-final and m3-card-final-planner)

The kernels were written on 16 December 2026; the decode runs below are the reruns of 17 December. After [Appendix J](#appendix-j)
the card limited decode. This section is the
card's matrix-vector products: why they were slow on the GTX 1050, the kernels that replace them on a Pascal card, and
decode with them.

#### Where a drafted step went

`nvprof --print-gpu-trace` of p2 with M3's binary, 64 tokens (`rerun/prof-m3.txt`; the trace's window holds 32
drafted steps):
- **The card was busy 88% of a step.** A drafted step (about two tokens) took 62.8 ms, of which the card's kernels
  ran 55.3 ms. The CPU's experts, about 27 ms a step (13.4 a token), were hidden behind them.
- **The card's kernels took 27.7 ms a token.**
- **Most of that was matrix-vector products at 25–60 GB/s.** A plain read kernel reads 105.8 GB/s on this card.

| kernel (Qwen3.6's matrix) | calls a step | ms a step | GB/s |
|---|---:|---:|---:|
| Q5_K attn_qkv and attn_q, 2048 inputs | 70 | 13.7 | 60 |
| Q6_K ssm_out, 4096 inputs | 61 | 7.4 | 54 |
| Q4_K head, two columns (the verify) | 1 | 5.9 | 45 |
| Q5_K attn_gate | 53 | 5.2 | 60 |
| the GDN state update | 53 | 4.3 | 53 |
| F32 router | 71 | 3.1 | 50 |
| Q4_K draft head, 131,072 rows | 1 | 2.7 | 53 |
| Q6_K shared expert down, 512 inputs | 67 | 2.3 | 25 |
| Q5_K shared expert gate and up | 141 | 2.1 | 52 |

A step's calls are one-column calls and two-column ones together: the engine takes a window's two tokens in halves
or together, timing both (`pick_way()`). GB/s are the one-column calls'.

#### Why: llama.cpp's layout on five SMs

- **Strata's products are llama.cpp's.**
  - A block of four warps takes a row. A row of 2048 inputs is 8 super-blocks, so each thread computes one 16-value
    piece, then the block reduces through shared memory behind a barrier.
  - Every piece reads its activation values and their scales again, and sums those values with dp4a again.
- **llama.cpp's own products are no faster here.** `test-backend-ops perf` (the first runs), 4096 × 14336, one column:
  - Q4_K 66 GB/s, Q5_K 66, Q6_K 55.
  - F16 103, F32 106.
  - The memory is there; the quantized kernels' instructions per weight are not.
- **Strata's interleaved kernels help little.** These are bitwise the same as the exact kernels, with rows a warp
  chosen per card (`mmvq_il_parity --bench`):
  - Q4_K and Q5_K: 8–22% faster.
  - Q6_K: no faster.

#### Pascal's own products (`src/kernels/cuda/pascal_mmvq.cuh`)

Q4_K, Q5_K and Q6_K matrices of 2048 or 4096 inputs, any number of columns:
- **A warp a row.** Each lane takes a quarter of every super-block it covers: for Q4_K and Q5_K, the 64 values of a
  sub-block pair; for Q6_K, 16 values of each of four runs.
- **The activation in registers.** A lane reads its activation values once, with their q8_1 scales and the exact
  integer sums of the values (for the mins), and they serve every row the warp computes.
- **A grid of as many blocks as the card holds.** Each warp walks the rows, with two rows' reads in flight where that
  was faster.
- **16-byte reads.** Q4_K and Q5_K read 16 bytes at a time. Q6_K blocks are 210 bytes, so only 2-byte aligned: their
  pieces are aligned words shifted into place.
- **No shared memory and no barrier.** A row's sum is a shuffle within the warp.

What changes:
- **Not bitwise the exact kernels' outputs:** the float sums go in another order. On synthetic matrices they are
  within 2.1e-7 of each column's largest output (`pascal_mmvq_parity`, a new test).
- **Every column of a 2–8 column call is bitwise its one-column call,** so a window's tokens still come out as each
  would alone. `native_mmvq()` and `native_mmvq_il()` both take them, so every path to a matrix has their arithmetic.
- **On by default in strata-fourgbvram on a card of compute capability 6.1** (GTX 10 series, Tesla P4 and P40),
  whatever its memory. `STRATA_PASCAL_MMVQ=0` turns them off. The kernel library keeps them off unless asked, so its
  exact-parity tests are unchanged.
- **One fix on the way.** In `native_mmvq.cu` ptxas gave the one-column Q6_K kernel of 4096 inputs 80 registers
  instead of the 122 of a standalone build, and it ran in 99 µs instead of 77. Computing all four shifted scale words
  before picking two gave it back its registers.

The kernels on the model's shapes, as the library compiles them (`pascal_mmvq_parity --bench` of [Appendix K](#appendix-k)'s build,
whose one-column kernels are this section's code; each call on another copy of the weights, 96 MB of copies, past L2;
the mean of 200 calls; 3 runs with the card warm, `rerun/bench-mmvq-warm-r*.log`):

| matrix | columns | exact kernels (µs) | Pascal kernels (µs) | Pascal GB/s | speed-up |
|---|---:|---|---|---:|---:|
| Q5_K attn_qkv 2048 × 8192 | 1 | 177.6 / 177.7 / 176.9 | 116.5 / 116.5 / 116.5 | 99.0 | 1.52× |
| Q5_K attn_gate 2048 × 4096 | 1 | 89.9 / 89.8 / 89.4 | 60.5 / 60.7 / 60.6 | 95.2 | 1.48× |
| Q5_K shared expert 2048 × 512 | 1 | 13.0 / 13.0 / 12.9 | 11.6 / 11.6 / 11.6 | 62.1 | 1.12× |
| Q5_K attn_output 4096 × 2048 | 1 | 82.9 / 83.1 / 82.9 | 62.8 / 62.7 / 62.8 | 91.9 | 1.32× |
| Q6_K ssm_out 4096 × 2048 | 1 | 121.5 / 121.3 / 121.2 | 76.6 / 76.6 / 76.5 | 89.9 | 1.58× |
| Q6_K attn_k 2048 × 512 | 1 | 17.2 / 17.2 / 17.1 | 14.8 / 14.7 / 14.7 | 58.5 | 1.17× |
| Q6_K attn_q 2048 × 8192 | 1 | 242.3 / 242.2 / 241.2 | 145.9 / 146.0 / 146.0 | 94.3 | 1.66× |
| Q4_K draft head 2048 × 131072 | 1 | 2771 / 2773 / 2755 | 1469 / 1470 / 1470 | 102.7 | 1.88× |
| Q4_K head 2048 × 248320 | 1 | 5249 / 5241 / 5236 | 2796 / 2797 / 2794 | 102.3 | 1.88× |
| Q4_K head 2048 × 248320 | 2 | 6516 / 6539 / 6542 | 2847 / 2850 / 2846 | 100.5 | 2.29× |
| Q5_K attn_qkv 2048 × 8192 | 2 | 226.3 / 225.3 / 226.3 | 118.4 / 118.6 / 118.5 | 97.3 | 1.91× |
| Q6_K ssm_out 4096 × 2048 | 2 | 155.8 / 155.7 / 156.1 | 81.7 / 81.8 / 81.9 | 84.1 | 1.91× |

Started on an idle card (`rerun/bench-mmvq-r*.log`, right after a CPU-only bench), the first cases ran up to a third
slower: Q5_K attn_qkv's exact kernel took 235 µs, its Pascal kernel 118.5; later cases were as above. In the engine,
under `nvprof`, the exact kernel takes 191 µs a call (M3's profile above).

#### Decode with them (suite m3-card-final)

The MMQ build as committed, no settings flag, 3 runs each:
- **pN/pascal:** as the engine now runs.
- **pN/pascal-nodraft:** `--no-draft --no-gpu-experts`, plain decoding. Its answers must be pN/pascal's.
- **pN/exact:** `STRATA_PASCAL_MMVQ=0`, the control. Its answers and speed must be M3's.

| test | decode runs (t/s) | mean | spread | vs M1's best | vs M3 (m3-final) | CPU experts ms/token | card wait ms/token | guesses right | answers alike | answer equal to |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| p1/pascal | 39.77 / 39.68 / 39.76 | 39.74 | 0.2% | +55.3% | +33.1% | 13.5 / 13.2 / 13.3 | 7.5 / 7.7 / 7.7 | 22 / 22 / 22 | yes | plain decoding (pascal-nodraft): yes; M3's: no: token 17 of 48 |
| p1/pascal-nodraft | 30.73 / 30.26 / 30.69 | 30.56 | 1.5% | - | +21.0% | 12.5 / 12.9 / 12.5 | 13.0 / 13.0 / 13.0 | - | yes | p1/pascal: yes |
| p1/exact | 29.80 / 29.85 / 29.79 | 29.81 | 0.2% | +16.5% | -0.1% | 13.6 / 13.3 / 13.2 | 12.6 / 12.8 / 12.9 | 22 / 22 / 22 | yes | M3's: yes |
| p2/pascal | 42.96 / 42.96 / 43.02 | 42.98 | 0.1% | +44.2% | +33.0% | 12.6 / 12.9 / 12.6 | 7.4 / 7.1 / 7.4 | 62 / 62 / 62 | yes | plain decoding (pascal-nodraft): yes; M3's: no: token 18 of 128 |
| p2/pascal-nodraft | 30.38 / 30.37 / 30.44 | 30.40 | 0.2% | - | +20.6% | 13.0 / 13.0 / 13.0 | 14.4 / 14.4 / 14.4 | - | yes | p2/pascal: yes |
| p2/exact | 32.44 / 32.45 / 32.37 | 32.42 | 0.2% | +8.8% | +0.3% | 12.8 / 12.8 / 13.0 | 12.1 / 12.0 / 11.9 | 62 / 62 / 62 | yes | M3's: yes |
| p3/pascal | 40.44 / 40.47 / 40.45 | 40.45 | 0.1% | +42.5% | +29.8% | 13.6 / 13.6 / 13.6 | 7.4 / 7.5 / 7.5 | 59 / 59 / 59 | yes | plain decoding (pascal-nodraft): yes; M3's: yes |
| p3/pascal-nodraft | 30.46 / 30.33 / 30.32 | 30.37 | 0.5% | - | +20.8% | 13.0 / 13.1 / 13.1 | 14.6 / 14.6 / 14.6 | - | yes | p3/pascal: yes |
| p3/exact | 31.19 / 31.23 / 31.24 | 31.22 | 0.2% | +10.0% | +0.2% | 13.3 / 13.6 / 13.2 | 12.5 / 12.1 / 12.6 | 59 / 59 / 59 | yes | M3's: yes |

The long prompt: prompt 140.4 / 140.8 / 140.9 tok/s (M3: 140.3 / 140.2 / 140.9), decode after it 33.77 / 34.60 / 34.57
tok/s (M3: 26.09 / 26.05 / 26.22), mean 34.31 (+31.4%), answers alike across runs.

Suite m3-card, the same tests with the first build (before the Q6_K register fix, binary `strata-fourgbvram.m4c-a`):
39.25 / 42.36 / 39.88 tok/s drafted, 30.41 / 30.22 / 30.13 plain, the same answers.

The result:
- **Decode with the draft:** 39.7 / 43.0 / 40.5 tok/s.
  - That is +55% / +44% / +43% over M1's best by hand, and +30–33% over M3 as merged.
  - It is 2.6–2.8× llama.cpp's 15.4 tok/s without a draft ([Appendix W](#appendix-w) has it with one).
  - M3's +20% target is passed.
- **Plain decoding:** 30.4–30.6 tok/s, +21% over M3's, and +50–52% over M1's 20.0–20.2 ([Appendix F](#appendix-f)).
- **The CPU's wait for the card** fell from 12–13 to 7–8 ms a token with the draft.
- **The long prompt** decodes 31% faster after it (34.3 against M3's 26.1 tok/s), and reads at 140.4–140.9 as M3.
- **The answers:**
  - Drafted decoding gives plain decoding's answers on every prompt and run.
  - Against M3's answers, p3 is the same 128 tokens. p1 and p2 each differ at one word, a near-tie that the new
    rounding tips the other way.
  - p2: "Return the n-th Fibonacci number." becomes "Returns the n-th Fibonacci number."; the other 127 tokens are
    the same.
  - p1: "…by gases and particles in the air. … travels as shorter, smaller waves…" becomes "…by gases and particles.
    … travels in shorter, smaller waves…", 48 tokens instead of 51.
  - The control (`STRATA_PASCAL_MMVQ=0`) gives M3's answers and speed.

#### The step after them

`nvprof` again, the first build (m3-card's), p2, 64 tokens (`rerun/prof-m4c-a.txt`; [Appendix K](#appendix-k)'s final build,
`prof-m3c.txt`, in brackets where it differs):
- **A drafted step took 48.7 ms** instead of 62.8. The card's kernels ran 40.8 ms of it, 84% of the step.
- **The card's kernels took 20.4 ms a token** (20.1), against 27.7.

| kernel | ms a step, M3 | ms a step, Pascal products |
|---|---:|---:|
| Q5_K, 2048 inputs (attn_qkv, attn_q, attn_gate, the shared expert's gate and up), one and two columns | 21.0 | 13.3 |
| Q6_K ssm_out | 7.4 | 5.6 (5.0 with the final build's register fix) |
| Q4_K head, two columns | 5.9 | 2.8 |
| Q4_K draft head | 2.7 | 1.6 |
| Q5_K attn_output | 1.5 | 1.0 |
| the GDN state update | 4.3 | 4.3 |
| F32 router | 3.1 | 3.1 |
| Q6_K shared expert down, 512 inputs (still the exact kernel) | 2.2 | 2.2 |

The card's side is still the larger one. What is left on it, 13.4 ms of a 48.7 ms step:
- the GDN state update, 4.3 ms at 53 GB/s
- the F32 router, 3.1 ms at 50 GB/s
- the shared expert's down product, 512 inputs, still on the exact kernel: 2.2 ms at 25 GB/s
- about 1,000 launches a step of kernels under 10 µs each, 3.8 ms

At the card's bandwidth the first three would take about 4 ms instead of 9.6.

#### The planner (suite m3-card-final-planner)

The planner's fixed cost a MoE layer (`--layer-us`) held, besides the round trip, what the card's products took beyond
85% of its bandwidth. Refitted to plain decoding with the Pascal products at 10 threads, it is 69 µs instead of 240.
Plain decoding, p2, 128 tokens, 3 runs each, run as in [Appendix J](#appendix-j), the planner given this suite's CPU rates:

| setting | runs (t/s) | mean | vs m3-planner | the CPU's products, a thread | planner | planner vs measured |
|---|---|---:|---:|---|---:|---:|
| 10 threads, unpacked (fitted) | 30.46 / 30.41 / 30.47 | 30.45 | +20.6% | 2.38 / 2.83 GB/s | 30.4 | 0% |
| 10 threads, ggml's kernels | 24.82 / 24.78 / 24.64 | 24.75 | +17.4% | 1.72 / 1.62 GB/s | 25.5 | +3% |
| 5 threads, unpacked | 24.60 / 24.26 / 24.70 | 24.52 | +17.1% | 2.86 / 3.33 GB/s | 21.8 | −11% |
| 5 threads, ggml's kernels | 18.20 / 18.92 / 18.49 | 18.54 | +12.9% | 1.98 / 1.87 GB/s | 17.0 | −8% |

Every figure is within 15% of the measurement. Suite m3-card-planner, the first build: 30.22 / 24.47 / 24.22 / 18.37
tok/s in the same order.

### The card's side, continued (suites m3-card2 and m3-card2-planner)

The kernels were written on 16 December 2026; the decode runs below are the reruns of 17 December.

After [Appendix K](#appendix-k) the card still spent about 13 ms of a 49 ms drafted step on four things: the gated delta net's state
update, the F32 router, the shared expert's down product (512 inputs, still on the exact kernel at 25 GB/s) and about
1,000 launches of small kernels.

#### What changed

- **The delta net's state update, four columns a warp.** A block of 32 warps, a column each, was one block an SM on
  the 1050: each wave waited on its reads in turn. Now a warp takes four columns, all their reads issued before the
  first sum, in blocks of two warps. A column's arithmetic is the same code, so the state, the output and the kept
  state are the same bits.
- **The F32 products, R warps an output.** `gemv_kernel` (the router, the shared expert's gate) and `gemv_pair_kernel`
  (the gates' alpha and beta) gave an output a block of 512 threads, each reading four floats and summing behind two
  barriers. Now R warps take an output, each playing two of the block's warps: every thread's terms, each warp's
  butterfly (two at once, each lane keeping half of its values) and the warps' sum in order are the old kernels', so
  the bits are.
- **Pascal products for rows of 512 and 1024 inputs.** Such a row is 2 or 4 super-blocks, 8 or 16 lanes, so a warp
  takes 4 or 2 rows side by side with the same activation. This takes the shared expert's down product, Q6_K 512 x
  2048, off the exact kernel.
- **Two matrices on one input in one launch** (`native_mmvq_pair()`, one column): the shared expert's gate and up,
  the recurrent layers' qkv and output gate. Each row's arithmetic is its own call's. `Engine::lin_pair()` now asks
  for a pair from one token on.
- **The bit-identical launches are on for compute capability 6.1** (`pascal_launches()` in the fourgbvram kernels;
  `STRATA_PASCAL_LAUNCHES=0` turns them off, `=2` on any card). The products stay under `STRATA_PASCAL_MMVQ`.

One lesson on the way: written as one template with the rows a warp (G) and the pair (P), the one-row one-matrix kernels
lost registers. ptxas gave the Q6_K kernel of 4096 inputs 96 registers in place of 122, and it took 87–97 µs in place
of 76–84, whatever the template's G = 1 expressions were made to look like. Those kernels are [Appendix K](#appendix-k)'s code again
(`k45_one`, `k6_one`); the template takes the narrow rows and the pairs.

The kernels, 3 runs each with the card warm (`pascal_mmvq_parity --bench`, `fourgbvram_pascal_launches_test --bench`;
`rerun/bench-*-warm-r*.log`):

| call | before (µs) | after (µs) | bits |
|---|---|---|---|
| Q6_K shared expert down, 512 x 2048, 1 column | 28.8 / 28.7 / 28.9 | 14.2 / 14.2 / 14.2 | Pascal's (2e-7) |
| Q6_K shared expert down, 2 columns | 37.7 / 37.7 / 37.8 | 15.5 / 15.5 / 15.5 | Pascal's |
| Q5_K shared expert gate + up, 2 x 512 rows | 23.3 / 23.3 / 23.3 (two calls) | 18.3 / 18.3 / 18.3 (pair) | the same |
| Q5_K qkv + output gate, 8192 + 4096 rows | 177.0 / 177.2 / 177.2 (two calls) | 171.1 / 171.0 / 171.1 (pair) | the same |
| F32 router, 2048 x 256, 1 token | 39.2 / 39.3 / 39.2 | 23.5 / 23.5 / 23.4 | the same |
| F32 router, 2 tokens | 52.2 / 52.2 / 52.1 | 28.0 / 28.0 / 28.0 | the same |
| F32 alpha + beta, 2048 x (32 + 32) | 10.5 / 10.5 / 10.5 | 7.9 / 7.9 / 7.9 | the same |
| F32 alpha + beta, 2 tokens | 15.2 / 15.2 / 15.2 | 8.9 / 8.9 / 8.9 | the same |
| F32 shared expert gate, 2048 x 1 | 2.4 / 2.4 / 2.4 | 1.9 / 2.2 / 1.9 | the same |
| delta net step, 32 heads of 128, 1 token | 76.7 / 76.5 / 76.6 | 54.5 / 54.5 / 54.5 | the same |
| the same, its state kept | 85.1 / 84.7 / 84.9 | 72.2 / 72.2 / 72.2 | the same |
| the same, 2 tokens | 111.3 / 111.5 / 111.4 | 59.7 / 59.7 / 59.7 | the same |
| the same, 2 tokens, state kept | 114.1 / 114.0 / 114.1 | 74.4 / 74.4 / 74.4 | the same |

The [Appendix K](#appendix-k) kernels kept their times: Q6_K 4096 x 2048 76.5–76.6 µs, Q5_K 2048 x 8192 116.5 µs, the head at two
columns 2846–2850 µs.

Tests, on the final build:
- `fourgbvram_pascal_launches_test` (new): 16 F32 / BF16 products (1 to 17 tokens, 128 to 5000 inputs, pairs,
  rows_per_x) and 5 delta net steps (1 to 5 tokens, kept states), every output the same to the bit.
- `pascal_mmvq_parity`: 18 cases now (rows of 512 and 1024 inputs, odd counts among them), worst difference 1.4e-7
  to 2.2e-7 of a column's largest; every column of 2–8 bitwise its one-column call; the pair bitwise the one call,
  and declined from two columns.
- `mmvq_multi_parity`, `mmvq_il_parity`, `quant_selftest`, `fourgbvram_cpu_x4_test`, `fourgbvram_workers_test`: pass.

`nvprof`, p2 drafted, 64 tokens (`rerun/prof-c2f.txt`): the card's kernels take 17.9 ms a token, against [Appendix K](#appendix-k)'s
final build's 20.1 (`prof-m3c.txt`, measured the same way): 2.3 ms a token less, 11%. A step's GDN state update
takes 3.2 ms instead of 4.3, the F32 products 1.8 instead of 3.1, the shared expert's down product 1.0 instead of 2.2;
the step is 44.9 ms instead of 48.7, the card busy 79% of it. The committed engine's card takes the same 17.9 ms a
token (`prof-0070426.txt`).

#### The first runs: the CPU at a lower clock

This suite first ran on the night of 16 December, when the iLO's Power Regulator was in Dynamic Power Savings Mode
(`energy_perf_bias` 15). The cores then ran at about 2.1–3.0 GHz instead of the turbo's 2.6–3.4, the CPU's products
were 30% slower a thread, and the CPU set the pace: [Appendix K](#appendix-k)'s kernels showed −0.4 to +2.1% drafted against section
12's binary. Those runs are in `docs/archive/`; [Appendix L](#appendix-l) has the power setting and the clocks since.

#### Decode (suite m3-card2)

The final binary (`c2`, `bin/strata-fourgbvram.c2f`), 3 runs each:
- **pN/c2:** as the engine now runs.
- **pN/c2-nodraft:** plain decoding. Its answers must be pN/c2's.
- **pN/c2-nolaunch:** `STRATA_PASCAL_LAUNCHES=0`. Its answers must be pN/c2's to the bit.
- **pN/m3c:** [Appendix K](#appendix-k)'s binary in the same rounds: the control.

| test | decode runs (t/s) | mean | spread | vs m3c | CPU experts ms/token | card wait ms/token | guesses right | answers alike | answer equal to |
|---|---|---:|---:|---:|---|---|---|---|---|
| p1/c2 | 41.79 / 41.98 / 41.96 | 41.91 | 0.5% | +5.7% | 13.6 / 13.3 / 13.5 | 6.3 / 6.6 / 6.4 | 22 / 22 / 22 | yes | plain decoding: yes; launches off: yes; m3c's: no, token 17 of 51 |
| p1/c2-nodraft | 32.20 / 31.92 / 31.78 | 31.97 | 1.3% | - | 12.7 / 12.8 / 12.9 | 11.9 / 11.9 / 11.9 | - | yes | p1/c2: yes |
| p1/c2-nolaunch | 39.59 / 39.74 / 39.50 | 39.61 | 0.6% | -0.1% | 13.6 / 13.6 / 13.5 | 7.3 / 7.4 / 7.5 | 22 / 22 / 22 | yes | p1/c2: yes |
| p1/m3c | 39.72 / 39.77 / 39.47 | 39.65 | 0.8% | - | 13.2 / 13.0 / 13.7 | 7.7 / 7.9 / 7.2 | 22 / 22 / 22 | yes | [Appendix K](#appendix-k)'s: yes |
| p2/c2 | 46.52 / 46.63 / 46.55 | 46.57 | 0.2% | +8.4% | 13.0 / 12.8 / 12.8 | 5.5 / 5.4 / 5.5 | 62 / 62 / 62 | yes | plain decoding: yes; launches off: yes; m3c's: no, token 18 of 128 |
| p2/c2-nodraft | 31.90 / 32.15 / 31.90 | 31.98 | 0.8% | - | 13.1 / 12.7 / 12.9 | 13.1 / 13.1 / 13.1 | - | yes | p2/c2: yes |
| p2/c2-nolaunch | 43.98 / 43.99 / 44.00 | 43.99 | 0.0% | +2.4% | 13.3 / 13.3 / 13.1 | 6.2 / 6.3 / 6.4 | 62 / 62 / 62 | yes | p2/c2: yes |
| p2/m3c | 42.91 / 42.98 / 42.93 | 42.94 | 0.2% | - | 13.0 / 12.6 / 12.8 | 7.0 / 7.4 / 7.2 | 62 / 62 / 62 | yes | [Appendix K](#appendix-k)'s: yes |
| p3/c2 | 45.13 / 45.12 / 44.96 | 45.07 | 0.4% | +11.5% | 13.6 / 13.4 / 13.8 | 5.2 / 5.4 / 5.1 | 60 / 60 / 60 | yes | plain decoding: yes; launches off: yes; m3c's: yes |
| p3/c2-nodraft | 31.85 / 31.93 / 31.91 | 31.90 | 0.3% | - | 13.1 / 13.0 / 13.0 | 13.2 / 13.2 / 13.2 | - | yes | p3/c2: yes |
| p3/c2-nolaunch | 42.64 / 42.60 / 42.64 | 42.63 | 0.1% | +5.4% | 13.5 / 13.7 / 13.3 | 6.6 / 6.3 / 6.7 | 60 / 60 / 60 | yes | p3/c2: yes |
| p3/m3c | 40.47 / 40.45 / 40.37 | 40.43 | 0.2% | - | 13.3 / 13.3 / 13.7 | 7.7 / 7.7 / 7.2 | 59 / 59 / 59 | yes | [Appendix K](#appendix-k)'s: yes |

The long prompt: c2 reads it at 148.6 / 148.9 / 148.9 tok/s against m3c's 140.6 / 140.9 / 140.7 (+5.8%); decode after
it 36.62 tok/s (36.83 / 36.30 / 36.73) against 34.51 (34.56 / 34.62 / 34.35), +6.1%.

Plain decoding for the planner (m3-card2-planner, p2, 3 runs; [Appendix K](#appendix-k)'s suite beside it):

| setting | runs (t/s) | mean | [Appendix K](#appendix-k) (m3-card-final-planner) | vs [Appendix K](#appendix-k) | the CPU's products, a thread | planner | planner vs measured |
|---|---|---:|---|---:|---|---:|---:|
| 10 threads, unpacked (fitted) | 32.06 / 31.89 / 32.02 | 31.99 | 30.46 / 30.41 / 30.47 | +5.1% | 2.42 / 2.79 GB/s | 31.9 | 0% |
| 10 threads, ggml's kernels | 25.55 / 25.68 / 25.67 | 25.63 | 24.82 / 24.78 / 24.64 | +3.6% | 1.71 / 1.60 GB/s | 26.5 | +3% |
| 5 threads, unpacked | 25.38 / 25.59 / 25.70 | 25.56 | 24.60 / 24.26 / 24.70 | +4.2% | 2.88 / 3.33 GB/s | 22.6 | −12% |
| 5 threads, ggml's kernels | 18.97 / 19.38 / 18.91 | 19.09 | 18.20 / 18.92 / 18.49 | +3.0% | 1.99 / 1.84 GB/s | 17.4 | −9% |
| 10 threads, unpacked, m3c | 30.42 / 30.58 / 30.62 | 30.54 | - | - | 2.43 / 2.82 GB/s | - | - |

The planner is refitted to this suite: `--layer-us` 31 µs (69 with [Appendix K](#appendix-k)'s kernels), and as its defaults the CPU
rates at 10 threads, unpacked, averaged over the four planner suites' 12 runs (Appendixes [J](#appendix-j), [K](#appendix-k)): IQ2_XS 2.41 and
IQ3_XXS 2.81 GB/s a thread (`tools/vram_planner.py`). Every figure is within 15% of the measurement.

The result:
- **Drafted decode is +5.7% / +8.4% / +11.5% over [Appendix K](#appendix-k)'s binary** run beside it: 41.9 / 46.6 / 45.1
  tok/s, 2.7–3.0× llama.cpp's 15.4 without a draft (with one: [Appendix W](#appendix-w)). Plain decoding is +4.6–5.2%
  (31.9–32.0 tok/s), the long prompt reads 5.8% faster and decodes 6.1% faster after it.
- **The launches (`STRATA_PASCAL_LAUNCHES`) give +5.7–5.9%** with the draft (c2 against c2-nolaunch); the rest is the
  narrow rows' products, −0.1% / +2.4% / +5.4%.
- **The CPU's wait for the card** falls from 7.0–7.9 (m3c) to 5.1–6.6 ms a token with the draft. The CPU's experts
  stay at 13–14 ms a token.
- **The answers:** drafted decoding gives plain decoding's answers on every prompt and run; with the launches off,
  every answer is the same to the bit. Against [Appendix K](#appendix-k)'s answers p3 is the same; p2 is M3's original again
  ("Return the n-th Fibonacci number"); p1 is M3's original but for token 32, a near-tie (the shared expert's down
  product now rounds as Pascal's products do). The answers are the same tokens as in the first runs.

Builds: ccache and mold (installed on 16 December) are on in both build directories. The MMQ engine after the own build
now compiles in 30–64 s (ccache hits for the kernel library both share) instead of about 290 s.

**What the build tools are worth** (27 December, `bench/2gb/readme/buildtime.sh`: the README's build of `strata-fourgbvram` at
`06b37f7e`, 10 jobs, 3 rounds, a compiler cache of its own, only the build timed and not CMake's configuration):

| Build | CMake's defaults (make, GNU ld, no cache), s | Mean | Ninja, ccache and mold, s | Mean |
|---|---|---:|---|---:|
| from nothing | 401.5 / 400.1 / 401.5 | 401.0 | 329.0 / 327.3 / 328.2 | 328.2 |
| again, from an empty build folder | the same as from nothing | – | 3.6 / 0.9 / 0.6 | 1.7 |
| after one more line in `engine.cpp` | 26.8 / 26.9 / 27.0 | 26.9 | 26.5 / 26.5 / 26.5 | 26.5 |

- **From nothing the tools save 18%.** Which of them saves it was not measured.
- **ccache gives the most:** a new build folder of the same source, or one that shares most files with another build.
- **A changed `engine.cpp` takes 27 s either way:** it is one large file, and it has to be compiled again.
- **A first measurement was thrown away.** llama.cpp's CMake files turn ccache on by themselves, so the build "without tools" had
  filled the cache for the one with them.

<a id="appendix-l"></a>

## Appendix L. The power setting

**Builds to reproduce:** `0070426d`, the MMQ build, and `12950ada` (`m3c`) as the control. The runs: `night18.sh`
(suite clock2) and `rerun.sh`.

Measured on 17 December 2026 from 09:38 to 09:49, after Marco set the iLO's Power Regulator to OS Control Mode (it had
been in Dynamic Power Savings Mode, power capping off, since before [Appendix C](#appendix-c)), rebooted, and set `energy_perf_bias`
to 0 and the `performance` governor. The kernel's clock of the busy cores (the cores' own cycle counters, with
`proto/ghz2` running): 3.21–3.29 GHz with one busy, 2.60 with ten, before and after the suite: the E5-2640 v4's turbo.
The rerun of every other section (from 14:04) logged the same clocks at its start and end.

The committed engine (`bin/strata-fourgbvram.0070426`) with no flags but the ones shown, and [Appendix K](#appendix-k)'s binary
(`m3c`) as the control. Grouped by model, each model's tests in 3 interleaved rounds after one warm-up run: a first
attempt interleaving the three models (suite clock) ran them out of the file cache (about 60 GB of files beside each
process's 7–10 GiB of unpacked experts, in 64 GB), and the reboot had emptied it.

| test | runs (tok/s) | mean | in the rerun (suite: test, mean) | CPU experts ms | guesses right |
|---|---|---:|---|---|---|
| p1/q2 | 41.95 / 41.78 / 41.83 | **41.85** | m4-explore: p1/q2, 41.66 | 13.3 / 13.4 / 13.6 | 22 of 26 |
| p2/q2 | 46.49 / 46.59 / 46.57 | **46.55** | m4-explore: p2/q2, 46.50 | 13.0 / 12.9 / 13.2 | 62 of 64 |
| p3/q2 | 44.95 / 45.09 / 45.12 | **45.05** | m4-explore: p3/q2, 45.12 | 13.6 / 13.6 / 13.5 | 60 of 66 |
| p2/q2, plain | 32.12 / 32.10 / 31.88 | 32.03 | m4-explore: p2/q2-nodraft, 31.93 | 12.8 / 12.8 / 13.0 | - |
| plong/q2 | 37.31 / 37.30 / 36.41 | 37.01 | m4-explore: plong/q2, 36.52 | 0.4 | 27 of 35 |
| plong/q2, prompt read | 148.4 / 149.1 / 148.7 | 148.7 | m4-explore: plong/q2, 148.6 | | |
| p1/m3c | 39.70 / 39.64 / 39.71 | 39.68 | m3-card-final: p1/pascal, 39.74 | 13.4 / 13.3 / 13.4 | 22 of 25 |
| p2/m3c | 42.78 / 42.99 / 42.95 | 42.91 | m3-card-final: p2/pascal, 42.98 | 12.9 / 12.7 / 12.7 | 62 of 63 |
| p3/m3c | 40.51 / 40.47 / 40.43 | 40.47 | m3-card-final: p3/pascal, 40.45 | 13.2 / 13.3 / 13.7 | 59 of 67 |
| p1/q4km-q5k | 42.62 / 42.41 / 42.43 | **42.49** | m4-explore: p1/q4km-q5k, 42.48 (the 2 warm runs) | 13.7 / 14.0 / 13.8 | 23 of 26 |
| p2/q4km-q5k | 46.37 / 46.51 / 46.40 | **46.43** | m4-explore: p2/q4km-q5k, 46.27 | 13.6 / 13.5 / 13.6 | 63 of 63 |
| p3/q4km-q5k | 44.00 / 44.11 / 44.00 | **44.04** | m4-explore: p3/q4km-q5k, 43.83 | 14.2 / 14.4 / 14.4 | 60 of 66 |
| p2/q4km-q5k, plain | 30.36 / 30.46 / 30.63 | 30.48 | m4-explore: p2/q4km-q5k-nodraft, 30.43 | 13.8 / 13.6 / 13.5 | - |
| plong/q4km-q5k | 30.49 / 30.50 / 30.51 | 30.50 | m4-explore: plong/q4km-q5k, 30.72 | 0.4 | 29 of 33 |
| plong/q4km-q5k, prompt read | 116.5 / 116.6 / 116.9 | 116.7 | m4-explore: plong/q4km-q5k, 116.6 | | |
| p1/qwen4 | 18.99 / 19.12 / 19.14 | 19.08 | m5-grid-h64k-pb128: p1, 19.01 | 15.4 / 15.1 / 15.1 | - |
| p2/qwen4 | 19.05 / 19.11 / 19.07 | 19.08 | m5-grid-h64k-pb128: p2, 19.01 | 15.4 | - |
| p3/qwen4 | 16.29 / 19.04 / 18.99 | 18.11 | m5-grid-h64k-pb128: p3, 18.98 | 15.7 / 15.7 / 15.8 | - |
| long/qwen4 | 15.56 / 16.59 / 16.65 | 16.27 | m5-grid-h64k-pb128: long, 16.04 | 0.4 | - |
| long/qwen4, prompt read | 62.6 / 73.7 / 73.7 | 70.0 | m5-grid-h64k-pb128: long, 73.7 | | |

q2 is Qwen3.6 UD-Q2_K_XL, q4km-q5k UD-Q4_K_M with `--dense-type q5_k`, qwen4 Qwen4-35B-A3B UD-IQ2_XS with no flags
(no guesses: M6). The rerun's q2 and q4km-q5k rows ran on `m4a` ([Appendix K](#appendix-k)'s code with `--dense-type`), its Qwen4
rows on this binary ([Appendix N](#appendix-n)). The 2,541-token plong and Qwen4's 2,539-token long prompt each decode 64 tokens.

- **The setting holds through the day:** the same tests in the rerun, hours later and on the same or the previous
  binary, are within 1% (the long prompt's decode within 1.3%).
- **[Appendix K](#appendix-k)'s card-side work shows in full:** against m3c in the same rounds the committed engine is +5.5% /
  +8.5% / +11.3% faster drafted on Qwen3.6 UD-Q2_K_XL, **41.9 / 46.6 / 45.1 tok/s**, and 32.0 plain
  (2.1× llama.cpp's 15.4).
- **UD-Q4_K_M with q5_k is as fast as UD-Q2_K_XL on the short prompts** (42.5 / 46.4 / 44.0) and 18% slower on the
  long one (30.5 against 37.0; its prompt read 117 against 149 tok/s). With the quality gate as good as the others'
  (21 of 22 with the fixed share, 22 of 22 in two runs before it; `tool_loop` 7 of 12 across the shares, as UD-Q2_K_XL)
  and a KL to the reference of 0.019 against 0.108 ([Appendix M](#appendix-m)), **it is the model to run on this card.**
- **Qwen4 decodes 19.1 tok/s without guesses and 16.3 past the indexer's budget**, reading the long prompt at 74
  tok/s (the first runs, 15.6 and 62.6, the file not yet in the cache).
- Every drafted answer is the same in its three runs, and p2's is plain decoding's, for both Qwen3.6 models.

### What the old setting cost

The first runs of every suite (`docs/archive/BENCH-2GB-dynamic-power-savings.md`) were made in Dynamic Power Savings
Mode with `energy_perf_bias` 15: under `schedutil` until 16 December at about 22:35, under `performance` after. The
same tests, then and now (p2 for the engine):

| test | binary | first runs | governor then | now | change |
|---|---|---:|---|---:|---:|
| llama.cpp tg64@d0, 10 threads | llama.cpp 3cf0325 | 13.96 | `schedutil` | 15.66 | +12% |
| cache: p2/cache-off | M0 | 29.80 | `schedutil` | 31.13 | +4% |
| m1-final: p2/auto | M1 | 29.84 | `schedutil` | 31.11 | +4% |
| m2-final: plong/auto, decode | M2 | 23.35 | `schedutil` | 24.86 | +6% |
| m3-final: p2/auto | M3 | 32.31 | `schedutil` | 32.31 | 0% |
| m3-planner: p2/plain | M3 | 24.32 | `schedutil` | 25.24 | +4% |
| m3-card-final: p2/pascal | m3c | 42.67 | `schedutil` | 42.98 | +1% |
| m3-card2: p2/c2 | c2f | 37.40 | `performance` | 46.57 | +25% |
| m3-card2-planner: p2/plain | c2f | 25.99 | `performance` | 31.99 | +23% |
| m4-explore: p2/q4km-q5k | m4a | 35.97 | `performance` | 46.27 | +29% |
| m5-grid-h64k-pb128: p2 | 0070426 | 18.71 | `performance` | 19.01 | +2% |

- **Under `schedutil` the old setting cost 0–6% of the engine's decode, and 12% of llama.cpp's.** So the comparisons
  of Appendixes [C](#appendix-c), [D](#appendix-d), [E](#appendix-e), [F](#appendix-f), [G](#appendix-g), [H](#appendix-h), [I](#appendix-i), [J](#appendix-j), [K](#appendix-k) held within each section; the ratios to llama.cpp were larger than they are (its decode is
  15.4 tok/s, not 14.4).
- **Under `performance` it cost 20–29% where the CPU set the pace:** the cores ran below their base clock (section
  13's first runs). Sections 13 and 14's first runs understated the engine against Appendixes [C](#appendix-c), [D](#appendix-d), [E](#appendix-e), [F](#appendix-f), [G](#appendix-g), [H](#appendix-h), [I](#appendix-i), [J](#appendix-j), [K](#appendix-k). Qwen4's decode
  lost only 2%, because its card's side sets its pace ([Appendix N](#appendix-n)), but its batches of 64 decoded a quarter slower.
- The bias and the governor do not survive a reboot: set them again after one (`energy_perf_bias` 0, `performance`),
  before measuring.

<a id="appendix-m"></a>

## Appendix M. M4: the larger files, their quality, and the same answer every run

**Builds to reproduce:** `0070426d`, the MMQ build, for suite m4-explore and the first two quality gates (`m4a`
was the working tree that became it); `bbead542`, the MMQ build with the fixed CPU share (`way-fix`), for suites
m4-final, m4-nodraft, m4-gate-fix and tl-sweep; `1859c7a0` (`m4-final`) for suite m4-verify. The logits dumps:
`fourgbvram_logits_dump`, the own build at `0070426d`, and llama.cpp `3cf0325` through `bench/2gb/m4/llref.cpp`. The
runs: `rerun.sh`, `m4f.sh` and `m4f2.sh`, `m4g.sh`, `gate.sh`, `gate-fix.sh`, `tlsweep.sh`, `q6probe.sh`.

`--dense-type` was written on 16 December 2026; the speed runs below are the reruns of 17 December, with
`bin/strata-fourgbvram.m4a` ([Appendix K](#appendix-k)'s code plus `--dense-type`).

### `--dense-type`

Unsloth keeps the dense matrices of the Q3 and Q4 sizes in Q8_0: 1424 MiB, which with the Q6_K head is more than the
card holds. `--dense-type q5_k|q6_k` quantizes the layers' Q8_0, F16 and BF16 projections and shared experts again at
load (the path Inkling 2's `--attn-requant` takes; `kDenseMat` in `upload_as()`); F32 tensors, the routers, the gates'
alpha and beta and every K-quant stay as the file has them. Qwen3.6 only.

| model | dense | fits? |
|---|---|---|
| UD-Q3_K_M as the file has it | Q8_0 1424 + F32 100 MiB, head Q6_K 398 | no: "no VRAM for the dense weights (1961 MiB)" |
| UD-Q3_K_M, q6_k | 1099 + 100 MiB | no: 90 MiB short at prompt batches of 256, out of memory at 192 and 128 |
| UD-Q3_K_M, q5_k | 921 + 100 MiB | yes, 1948 MiB peak |
| UD-Q4_K_M, q5_k | 921 + 100 MiB | yes, 1948 MiB peak |

q6_k would need the head's rows split between the card and the CPU, which the engine does not do.

### Speed (3 runs each; Q2_K_XL with the same binary; one warm-up run of p2 before each model's group)

| test | decode runs (t/s) | mean | CPU experts ms/token | guesses right | prompt tok/s |
|---|---|---:|---|---|---|
| p1/q2 | 41.29 / 41.85 / 41.83 | 41.66 | 13.5 / 13.7 / 13.5 | 22 of 26 | 42.0 / 41.2 / 40.6 |
| p1/q3-q5k | 33.47 / 35.87 / 35.67 | 35.00 | 20.2 / 18.7 / 18.8 | 22 of 25 | 35.5 / 36.3 / 36.0 |
| p1/q4km-q5k | 25.89 / 42.83 / 42.13 | 36.95 | 43.8 / 13.5 / 13.9 | 23 of 26 | 11.4 / 41.1 / 39.3 |
| p2/q2 | 46.53 / 46.51 / 46.47 | 46.50 | 13.2 / 12.9 / 12.9 | 62 of 64 | 42.6 / 42.6 / 42.7 |
| p2/q3-q5k | 38.49 / 38.11 / 38.46 | 38.35 | 19.2 / 19.4 / 19.3 | 63 of 63 | 37.8 / 37.6 / 37.4 |
| p2/q4km-q5k | 46.28 / 46.07 / 46.45 | 46.27 | 13.6 / 13.7 / 13.5 | 63 of 63 | 41.3 / 39.7 / 41.9 |
| p3/q2 | 45.15 / 45.13 / 45.09 | 45.12 | 13.7 / 13.4 / 13.9 | 60 of 66 | 39.2 / 41.4 / 39.6 |
| p3/q3-q5k | 37.04 / 37.55 / 37.76 | 37.45 | 19.8 / 19.8 / 19.7 | 61 of 65 | 34.8 / 36.3 / 36.1 |
| p3/q4km-q5k | 43.35 / 43.95 / 44.18 | 43.83 | 14.5 / 14.8 / 14.3 | 60 of 66 | 39.0 / 39.4 / 38.9 |
| p2/q2, plain | 32.05 / 31.80 / 31.95 | 31.93 | 12.9 / 13.1 / 13.0 | - | 43.1 / 40.9 / 41.9 |
| p2/q3-q5k, plain | 24.87 / 24.79 / 24.94 | 24.87 | 20.2 / 20.4 / 20.1 | - | 38.3 / 36.2 / 36.3 |
| p2/q4km-q5k, plain | 30.34 / 30.51 / 30.43 | 30.43 | 13.7 / 13.6 / 13.7 | - | 42.3 / 41.3 / 41.3 |
| plong/q2 | 36.58 / 36.59 / 36.39 | 36.52 | - | 27 of 35 | 148.5 / 148.8 / 148.6 |
| plong/q3-q5k | 27.91 / 27.74 / 27.83 | 27.83 | - | 30 of 32 | 134.1 / 135.2 / 135.2 |
| plong/q4km-q5k | 30.57 / 30.79 / 30.79 | 30.72 | - | 29 of 33 | 116.2 / 116.9 / 116.6 |

- **p1/q4km-q5k's first run was the first read of p1's experts from the file** (25.89 tok/s, the experts 43.8 ms):
  Q4_K_M's experts are not unpacked, so they come from the file as the router first asks for them, and p2's warm-up
  had not touched these. Its other two runs are Q2_K_XL's rate. Suite clock2 ([Appendix L](#appendix-l)) has three warm runs:
  42.62 / 42.41 / 42.43.
- **Q3_K_M is 14–24% slower than Q2_K_XL:** 14–17% on the short prompts drafted, 22% plain, 24% after the long prompt.
  Its experts are IQ3_XXS (unpacked at load, 10.2 GiB), IQ4_XS and Q6_K, and the CPU takes 19–20 ms a token over them
  against 13–14.
- **Q4_K_M is within 0–5% of Q2_K_XL warm:** +2.0% / −0.5% / −2.9% drafted (p1's warm runs), −4.7% plain. Its
  experts are Q4_K, Q5_K and Q6_K, 18.7 GB, 1.9× Q2_K_XL's bytes, but the CPU's K-quant kernels compute them as fast
  as Q2_K_XL's unpacked IQ2_XS and IQ3_XXS: 13.5–14.8 ms a token against 12.9–13.9. It reads the long prompt 22%
  slower (116.6 against 148.6 tok/s), as more experts' bytes cross PCIe, and decodes 16% slower after it.
- **Drafting stays lossless:** on p2 every variant's drafted answer is its plain decoding's. Q3_K_M's and Q4_K_M's are
  the same answer, Q2_K_XL's another, and all are the first runs' answers. Acceptance is as high as Q2_K_XL's.

### Quality: logits against llama.cpp

1,625 tokens of code (the planner's first 2,400 characters of Python and 2,400 of `pascal_mmvq.cuh`), every position's
logits: llama.cpp 3cf0325 on the CPU for Q3_K_M and Q4_K_M as the files have them (the references, `m4/llref`), the
engine one token at a time (`fourgbvram_logits_dump`, now with the small card's settings and `--dense-type`). KL is
KL(reference || engine) a position; the perplexity is on the text's next tokens.

| engine | reference | KL mean | median | p99 | top-1 same | perplexity, reference → engine |
|---|---|---:|---:|---:|---:|---|
| Q3_K_M, q5_k | llama.cpp Q3_K_M | 0.0189 | 0.0085 | 0.165 | 93.5% | 6.395 → 6.444 |
| Q2_K_XL | llama.cpp Q3_K_M | 0.1044 | 0.0523 | 0.856 | 86.5% | 6.395 → 6.678 |
| Q4_K_M, q5_k | llama.cpp Q4_K_M | 0.0188 | 0.0081 | 0.134 | 94.3% | 6.281 → 6.330 |
| Q3_K_M, q5_k | llama.cpp Q4_K_M | 0.0452 | 0.0214 | 0.296 | 91.1% | 6.281 → 6.444 |
| Q2_K_XL | llama.cpp Q4_K_M | 0.1082 | 0.0528 | 0.879 | 86.8% | 6.281 → 6.678 |
| (llama.cpp Q3_K_M) | llama.cpp Q4_K_M | 0.0413 | 0.0189 | 0.355 | 91.5% | 6.281 → 6.395 |

- **The requantization costs little:** against its own file in llama.cpp, each q5_k model is at KL 0.019 and
  perplexity +0.8% (the Q5_K matrices and the engine's own arithmetic together).
- **Q4_K_M on the card is the closest to the best reference:** KL 0.019 against Q2_K_XL's 0.108, the same top token
  94% of the time against 87%, perplexity 6.33 against 6.68.
- One text of 1,625 tokens: a first measure, not the quality gate. The gate (`bench/quality/run.py`, through the
  server) executes the model's Python on the box, so it was not run unattended.

The result: **UD-Q4_K_M with `--dense-type q5_k` fits the 2 GB card, decodes about as fast as UD-Q2_K_XL warm, and
is much closer to the reference.**

### `--dense-type q6_k` with the head split (suite m4-final)

Run on 18 December 2026, with the committed engine and its fixed CPU share (`bin/strata-fourgbvram.way-fix`).

**What fits.** q6_k's dense part is 178 MiB larger than q5_k's, so the head cannot stay whole on the card. Probed on
p2 (one run each, `bench/q6probe.sh`, `m4f/probe-*`):

| `--head-rows` (of 248,320) | UD-Q4_K_M | UD-Q3_K_M |
|---:|---|---|
| all | no: "no VRAM for a prompt's buffers (132 MiB more)" | the same |
| 196,608 | no: out of memory while running | the same |
| 163,840 | loads, peak 1976 MiB, but no room for the recorded launches | the same |
| **131,072** | **loads, peak 1942 MiB** | **the same** |
| 98,304 | refused: the draft picks its guesses from the first 131,072 rows | the same |

So 131,072 rows on the card, the CPU's threads computing the other 117,248 each token: the only setting that works.

**Speed**, 3 runs each, one warm-up run of each model first; q5_k beside it with the same binary:

| test | decode runs (t/s) | mean | prompt t/s | CPU experts ms | guesses right | peak MiB | q6_k against q5_k |
|---|---|---:|---|---|---|---:|---:|
| p1/q4km-q5k | 42.19 / 42.36 / 42.67 | 42.41 | 39.2 / 38.7 / 39.3 | 13.7 / 13.7 / 13.8 | 23/26 | 1948 | |
| p1/q4km-q6k | 33.82 / 33.77 / 33.82 | 33.80 | 37.4 / 38.3 / 38.2 | 13.8 / 13.8 / 13.8 | 23/26 | 1942 | −20.3% |
| p2/q4km-q5k | 46.36 / 46.33 / 46.40 | 46.36 | 41.0 / 40.8 / 39.8 | 13.6 / 13.5 / 13.4 | 63/63 | 1948 | |
| p2/q4km-q6k | 36.24 / 36.23 / 36.20 | 36.22 | 38.7 / 38.2 / 37.4 | 13.6 / 13.5 / 13.5 | 63/63 | 1942 | −21.9% |
| p3/q4km-q5k | 43.42 / 44.05 / 44.11 | 43.86 | 37.5 / 37.0 / 37.1 | 14.5 / 14.4 / 14.0 | 60/66 | 1948 | |
| p3/q4km-q6k | 35.18 / 35.19 / 35.22 | 35.20 | 34.8 / 36.3 / 36.5 | 13.9 / 13.9 / 13.9 | 61/65 | 1942 | −19.8% |
| p2/q4km-q5k, plain | 30.66 / 30.74 / 30.47 | 30.62 | 41.3 / 41.4 / 41.3 | 13.5 / 13.4 / 13.6 | - | 1826 | |
| p2/q4km-q6k, plain | 26.90 / 27.00 / 27.07 | 26.99 | 38.7 / 38.6 / 38.8 | 13.5 / 13.3 / 13.2 | - | 1816 | −11.9% |
| plong/q4km-q5k | 30.34 / 30.57 / 30.87 | 30.59 | 115.9 / 116.5 / 116.3 | 0.4 | 29/33 | 1950 | |
| plong/q4km-q6k | 24.65 / 24.71 / 24.80 | 24.72 | 116.7 / 116.3 / 116.3 | 0.4 | 28/34 | 1944 | −19.2% |
| p1/q3km-q5k | 36.30 / 35.76 / 36.42 | 36.16 | 36.5 / 35.8 / 36.5 | 18.6 / 19.2 / 18.4 | 22/25 | 1948 | |
| p1/q3km-q6k | 30.53 / 30.91 / 30.77 | 30.74 | 34.9 / 34.7 / 35.4 | 19.1 / 18.4 / 18.8 | 23/27 | 1942 | −15.0% |
| p2/q3km-q5k | 39.14 / 38.88 / 38.63 | 38.88 | 38.3 / 37.8 / 38.4 | 18.7 / 19.0 / 18.9 | 63/63 | 1948 | |
| p2/q3km-q6k | 33.86 / 33.89 / 33.82 | 33.86 | 34.7 / 35.9 / 35.2 | 19.0 / 19.1 / 19.2 | 63/63 | 1942 | −12.9% |
| p3/q3km-q5k | 37.53 / 37.65 / 37.59 | 37.59 | 34.9 / 35.3 / 34.5 | 19.7 / 19.7 / 19.7 | 61/65 | 1948 | |
| p3/q3km-q6k | 31.92 / 32.69 / 32.59 | 32.40 | 33.9 / 32.9 / 33.8 | 20.3 / 19.8 / 19.9 | 60/66 | 1942 | −13.8% |
| p2/q3km-q5k, plain | 25.20 / 24.91 / 24.98 | 25.03 | 38.2 / 37.7 / 38.7 | 19.7 / 20.2 / 20.0 | - | 1826 | |
| p2/q3km-q6k, plain | 22.77 / 22.86 / 22.66 | 22.76 | 35.2 / 36.5 / 34.4 | 19.4 / 19.3 / 19.6 | - | 1816 | −9.1% |
| plong/q3km-q5k | 27.76 / 28.21 / 27.96 | 27.98 | 134.4 / 134.9 / 135.3 | 0.5 | 30/32 | 1950 | |
| plong/q3km-q6k | 24.34 / 24.12 / 24.06 | 24.17 | 134.4 / 134.8 / 134.5 | 0.5 | 28/33 | 1944 | −13.6% |

- **q6_k is 13–22% slower with the draft and 9–12% without:** the CPU computes the head's other 117,248 rows each
  token, 192 MB of Q6_K, and twice in a drafted step. The CPU's experts take the same time either way.
- **Every setting gives the same answer in its three runs.** q6_k's answers differ from q5_k's on some prompts, as a
  different rounding of the same weights does.

### Quality on a longer, more varied text (`bench/m4f.sh`, `m4f/kl.tsv`)

The first look's text was 1,625 tokens of code. This one is 16,000: 8 chunks of 2,000 tokens from the repository,
code in four languages (Python, CUDA, C++, shell), prose in three (English, German, Chinese: the upstream README's
translations) and tool-call JSON (`serve/fixtures/rcall_specimens.json`). Each position's logits, one token at a time:
the engine's variants (`fourgbvram_logits_dump`) against llama.cpp 3cf0325 on the CPU, which is the reference.

KL(llama.cpp Q4_K_M ‖ the variant), the mean of each chunk:

| variant | py | cuda | cpp | shell | en | de | zh | json | mean, without json | top-1 same |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UD-Q4_K_M q5_k | 0.0146 | 0.0179 | 0.0129 | 0.0100 | 0.0152 | 0.0244 | 0.0613 | 0.2920 | **0.0223** | 94.7% |
| UD-Q4_K_M q6_k | 0.0098 | 0.0123 | 0.0074 | 0.0054 | 0.0104 | 0.0131 | 0.0410 | 0.2552 | **0.0142** | 95.8% |
| UD-Q3_K_M q5_k | 0.0479 | 0.0439 | 0.0318 | 0.0302 | 0.0393 | 0.0598 | 0.0827 | 0.3482 | 0.0479 | 91.8% |
| UD-Q3_K_M q6_k | 0.0429 | 0.0378 | 0.0280 | 0.0280 | 0.0346 | 0.0614 | 0.0685 | 0.3249 | 0.0430 | 92.6% |
| UD-Q2_K_XL | 0.1049 | 0.0847 | 0.0582 | 0.0716 | 0.0854 | 0.1121 | 0.1351 | 0.3752 | 0.0931 | 88.8% |
| *llama.cpp UD-Q3_K_M* | 0.0421 | 0.0366 | 0.0252 | 0.0285 | 0.0341 | 0.0512 | 0.0718 | 0.3279 | 0.0414 | 92.6% |
| *llama.cpp UD-Q2_K_XL* | 0.1056 | 0.0842 | 0.0580 | 0.0728 | 0.0854 | 0.1143 | 0.1296 | 0.4025 | 0.0928 | 88.7% |

Against each file's own llama.cpp run, the engine's own arithmetic (and, for Q3_K_M, its requantized dense part):

| variant | against | mean, without json | json | top-1 same |
|---|---|---:|---:|---:|
| UD-Q3_K_M q5_k | llama.cpp UD-Q3_K_M | 0.0224 | 0.3635 | 94.6% |
| UD-Q3_K_M q6_k | llama.cpp UD-Q3_K_M | 0.0161 | 0.2330 | 95.5% |
| UD-Q2_K_XL | llama.cpp UD-Q2_K_XL | 0.0144 | 0.1644 | 96.2% |

- **UD-Q4_K_M with q5_k is 4× closer to the reference than UD-Q2_K_XL** (0.022 against 0.093) and twice as close as
  UD-Q3_K_M (0.048), on every chunk; it gives the reference's likeliest token 94.7% of the time against 88.8%.
- **q6_k takes a third off UD-Q4_K_M's distance (0.014) and a tenth off UD-Q3_K_M's**, for 13–22% of the decode
  speed. q5_k stays the setting; `--dense-type q6_k --head-rows 131072` is there for a run that wants the closer one.
- **The engine adds about what its own arithmetic does:** UD-Q2_K_XL, which it runs as the file has it, is at 0.014
  from its own llama.cpp run; llama.cpp's UD-Q3_K_M is at 0.041 from its UD-Q4_K_M, where the engine's UD-Q3_K_M with
  q5_k is at 0.048.
- **The JSON chunk is far from every reference, llama.cpp's own files included** (0.16–0.40): its median is 0.001–0.007,
  but a few positions in the tool-call records reach a KL of 15–30, where two quantizations each give a confident and
  different next token. It is a property of that text, not of the engine, so the means above leave it out; with it,
  UD-Q4_K_M q5_k is at 0.056 and UD-Q2_K_XL at 0.128.
- The perplexity on the text's next tokens moves with the KL: UD-Q4_K_M q5_k within 1% of llama.cpp's on every chunk
  but the JSON, where it is 9% lower; UD-Q2_K_XL 2–6% higher.

### The quality gate (suites m4-gate, m4-gate-fix and tl-sweep)

The repo's gate (`bench/quality/run.py`: 22 prompts in nine domains, greedy, pass or fail; `docs/QUALITY-4GB.md`)
through `serve/server.py`, each prompt asked 3 times (`--repeat 3`; the 4 GB results asked twice). The server ran the
engine with `--max-context 24576 --threads 10` and the 2 GB card's own settings; the tokenizer is
`tools/strata_tokenizer.py`'s from the GGUF. One prompt, `code_runs`, executes the model's Python in the runner's
process. It ran three times:
- **18 December, 07:26 to 08:24 (suite m4-gate-fix, `gate-fix/`):** the committed engine with the CPU share of a
  prompt read fixed (bbead542, `bin/strata-fourgbvram.way-fix`; below). Its answers are the same in every process.
- **17 December, 17:25 to 18:22 (suite m4-gate, `gate/`):** `bin/strata-fourgbvram.m4a`, its share timed.
- **The first runs, 17 December from 07:15** (`gate-2026-12-17-dynamic-power-savings/`): the same binary under the old
  power setting.

| model | the fixed share: passed every attempt (at least once) | time | 17 December, timed share | the first runs |
|---|---:|---:|---|---|
| UD-Q4_K_M, `--dense-type q5_k` | 21 / 22 (21) | 18 min | 22 / 22, 18 min | 22 / 22, 24 min |
| UD-Q3_K_M, `--dense-type q5_k` | 21 / 22 (21) | 22 min | 21 / 22, 21 min | 21 / 22, 28 min |
| UD-Q2_K_XL | 21 / 22 (21) | 17 min | 21 / 22, 17 min | 22 / 22, 21 min |

- **With the fixed share every model misses `tool_loop` 0 of 3, and passes the other 21 prompts every attempt,** the
  long-context prompt included: 13,722 tokens, its three facts found at 15%, 50% and 85% (Q4_K_M 158 s the first
  time, 45 s the next two, the server's prompt cache taking the document).
- **`tool_loop` is a near-tie for all three.** The prompt asks for `read_file`, `grep` and `write_file`, one call a line,
  in order; all three answer `grep` then `write_file`, the `read_file` step left out, the way Gemma 4 misses it on
  4 GB (`docs/QUALITY-4GB.md`). With the share timed, Q4_K_M passed it 3 of 3 in both runs, and Q2_K_XL in the first;
  Q3_K_M never did. Which side each fell on followed the prompt read's rounding (below).
- **Between the two runs with the share timed, 3 or 4 prompts a model changed their answers** (Q4_K_M: `tool_call`,
  `lang_russian`, `tool_loop`, `code_runs`; Q3_K_M: `lang_russian`, `math_change`, `tool_loop`, `code_runs`; Q2_K_XL:
  `logic_roses`, `lang_russian`, `tool_loop`), all but Q2_K_XL's `tool_loop` passing either way; within a run each
  prompt's three attempts were the same answer.
- **Why: a prompt read's CPU share followed the clock.** A prompt of 32 to 1,023 tokens is read in batches whose
  experts outside VRAM are split between the card and the CPU, and that split (`share_`, `moe_rows()`) was set from
  the measured times of both. An expert the CPU computes rounds differently from the card's, so the prompt's last
  row, and from there the answer, depended on the clock and the load: an 89-token prompt (a gate prompt's length) gave
  a different hash of its logits in each of 6 processes, 3 on an idle box and 3 beside 10 busy loops. Shorter prompts
  are read a token at a time and longer ones on the card alone (all 18 runs of the 2,541-token prompt were the same
  bits), so p1–p3 and plong never showed it; the gate's prompts (89 and 741 tokens) did. `--check-batch` already
  fixed the share at 0 for the same reason. The engine's choice of a window's way (`Engine::pick_way()`: halves, or
  the tokens together) changes no bits: every output and logits row of p1–p3 was the same in both ways and without
  guesses (`STRATA_WAY`, `STRATA_WAY_DUMP`).
- **The fix:** on a card under 3 GiB the CPU share is now a fixed 0.65 (`kSmallCardCpuShare`, `small_card_settings()`;
  `--cpu-share` sets another, `--cpu-share -1` the timed one). With it, `tool_loop` through the server was the same
  to the bit at all 740 positions in 5 processes (each way, the timed choice, no guesses, and beside 10 busy loops).
  Its cost, 3 runs each: an 89-token prompt read at 116.1 tok/s against the timed share's 119.2 (in a grid of shares
  118.7 against 118.9), a 741-token one at 230.9 against 232.3, p1's decode 41.95 against 41.96. Against the timed
  share's run of 17 December, the gate's answers changed on 3 or 4 prompts a model again (`logic_roses` and
  `lang_russian` for all three), only `tool_loop`'s result with them, and only Q4_K_M's.
- **The fixed share makes the gate repeatable, not better:** which side of a near-tie a prompt lands on is now the
  share's, the same in every run. A gate result that changes with it, as `tool_loop` does, says the model is at a
  near-tie there.

**`tool_loop` against the share (suite tl-sweep, 18 December 09:07 to 09:28).** The prompt alone through the same
server (`run.py --only tool_loop`), with the committed engine and the fixed share (`bin/strata-fourgbvram.way-fix`), at
9 fixed shares and the timed one (`--cpu-share -1`) in 3 server processes. Each a fresh server and one attempt: a
server's next attempts take the prompt from its cache, so they cannot differ (`bench/tlsweep.sh`, `tlsweep/`).

| CPU share | 0 | 0.25 | 0.5 | 0.6 | **0.65** | 0.7 | 0.75 | 0.9 | 1 | timed, 3 processes | passed |
|---|---|---|---|---|---|---|---|---|---|---|---:|
| UD-Q4_K_M, `--dense-type q5_k` | pass | pass | pass | pass | fail | pass | pass | fail | fail | pass, fail, fail | 7 / 12 |
| UD-Q3_K_M, `--dense-type q5_k` | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail, fail, fail | 0 / 12 |
| UD-Q2_K_XL | fail | fail | pass | pass | fail | pass | pass | pass | fail | pass, pass, fail | 7 / 12 |

- **For UD-Q4_K_M and UD-Q2_K_XL `tool_loop` is a near-tie:** each passes 7 of the 12 roundings of the prompt's read,
  and 0.65 is a failing share between passing ones (0.6 and 0.7) for both. Every failure is the same plan, `grep`
  then `write_file`, but UD-Q2_K_XL's at share 1, which gives the `read_file` call alone.
- **For UD-Q3_K_M it is not:** it fails all 12.
- **So the fixed share did not make the models worse at it;** it took one rounding, the same in every run, and on this
  prompt that rounding fails. The share stays 0.65, chosen for the prompt read's speed: a share chosen to pass this
  prompt would be tuned to one prompt, and the next near-tie could fall the other way. For a prompt at a near-tie the
  gate's pass or fail is one rounding's; the sweep's rate is the measure.
- **For agentic use, a plan of three tool calls in order is fragile at these sizes:** about 60% for UD-Q4_K_M and
  UD-Q2_K_XL, none for UD-Q3_K_M.
- Of the 220 engine tests the two runs of Appendixes [D](#appendix-d), [E](#appendix-e), [F](#appendix-f), [G](#appendix-g), [H](#appendix-h), [I](#appendix-i), [J](#appendix-j), [K](#appendix-k), [M](#appendix-m) share, 201 give the first runs' answers; 18 of the other
  19 keep the expert cache on the card, whose answers depend on which experts the card computes and when they are
  swapped in ([Appendix D](#appendix-d); `vram_ahead()`, a timed path the fix does not cover), and one is an exploration run of the
  long prompt (m2-explore's `plong/auto-mmq`, a read in batches of 384 on the M2 binary).
- So of M4's two larger files, **UD-Q4_K_M with q5_k is still the one to use**: on the gate it does as well as the
  others in every run, and better in two; on `tool_loop` across the shares as well as UD-Q2_K_XL (7 of 12) and better
  than UD-Q3_K_M (0 of 12); it decodes within 0–5% of UD-Q2_K_XL and is the closest to the reference (KL 0.019
  against 0.108).

### The planner's `--dense-type` against these measurements

- **One rule was wrong:** the planner requantized every dense matrix above the target type, the Q6_K ones
  included, where the engine (`upload_as()`, `kDenseMat`) takes only Q8_0, F16 and BF16. For UD-Q2_K_XL with Q5_K it
  counted 222 MiB of Q6_K as Q5_K. Fixed (`requantize_dense()`); the planner's 17 tests pass.
- **The card's total, without guesses:** the planner's sum is within 36 MiB of the engine's peak (Q2_K_XL 1713 MiB
  modelled against 1744 measured; Q3_K_M with q5_k 1790 against 1826). With windows of 2 the engine fills the card
  to 1910–1948 MiB (the recurrent states' copies come out of what is free), so a peak is not the measure of a fit
  there.
- **q6_k:** the planner keeps 220,279 of the head's 248,320 rows on the card, the rest on the CPU. The engine now
  splits the head (`--head-rows`, [Appendix N](#appendix-n)), so q6_k is a candidate again; not measured yet.

### Without the draft: the expert cache (suites m4-nodraft and m4-verify)

Without the draft, the card's own settings kept the expert cache, whose uploads ahead (`vram_ahead()`) and miss split
put an expert on the card or the CPU as their arrival times say: a timed path, like the prompt read's CPU share. Run
on 18 December, 3 runs each with the committed engine (`way-fix`), `--no-draft` and the card's settings otherwise
(`bench/m4g.sh`): the cache as the settings had it, every expert on the CPU (`--no-gpu-experts`), and a frozen cache
(`--expert-swaps 0`):

| test | decode runs (t/s) | mean | CPU experts ms | experts cached | against the cache |
|---|---|---:|---|---:|---:|
| p1/q2kxl-cache | 25.36 / 25.47 / 25.55 | 25.46 | 19.7 / 19.5 / 19.5 | 0 | |
| p1/q2kxl-cpu | 32.37 / 31.99 / 32.36 | 32.24 | 12.7 / 12.8 / 12.7 | 0 | +26.6% |
| p1/q2kxl-frozen | 25.41 / 25.38 / 25.62 | 25.47 | 19.7 / 19.7 / 20.1 | 0 | +0.0% |
| p2/q2kxl-cache | 25.54 / 25.30 / 25.44 | 25.43 | 20.2 / 20.5 / 20.2 | 0 | |
| p2/q2kxl-cpu | 32.03 / 32.30 / 32.18 | 32.17 | 12.9 / 12.7 / 12.8 | 0 | +26.5% |
| p2/q2kxl-frozen | 25.69 / 25.30 / 25.69 | 25.56 | 20.2 / 20.5 / 20.1 | 0 | +0.5% |
| p3/q2kxl-cache | 25.44 / 25.42 / 25.73 | 25.53 | 20.7 / 20.6 / 20.3 | 0 | |
| p3/q2kxl-cpu | 32.23 / 31.80 / 32.05 | 32.03 | 12.8 / 13.1 / 12.9 | 0 | +25.4% |
| p3/q2kxl-frozen | 25.64 / 25.44 / 25.60 | 25.56 | 20.3 / 20.7 / 20.4 | 0 | +0.1% |
| plong/q2kxl-cache | 21.10 / 20.83 / 21.32 | 21.08 | 0.7 | 0 | |
| plong/q2kxl-cpu | 23.15 / 22.86 / 23.57 | 23.19 | 0.6 | 0 | +10.0% |
| plong/q2kxl-frozen | 20.74 / 21.22 / 20.38 | 20.78 | 0.7 | 0 | −1.4% |
| p1/q4km-cache | 22.80 / 30.16 / 30.34 | 27.77 | 28.1 / 13.7 / 13.7 | 0 | |
| p1/q4km-cpu | 29.87 / 29.63 / 30.61 | 30.04 | 14.0 / 14.4 / 13.5 | 0 | +8.2% |
| p1/q4km-frozen | 30.40 / 30.30 / 30.58 | 30.43 | 13.8 / 13.8 / 13.6 | 0 | +9.6% |
| p2/q4km-cache | 30.55 / 30.55 / 30.53 | 30.54 | 13.6 / 13.7 / 13.6 | 0 | |
| p2/q4km-cpu | 30.63 / 30.51 / 30.62 | 30.59 | 13.5 / 13.6 / 13.5 | 0 | +0.1% |
| p2/q4km-frozen | 30.51 / 30.73 / 30.53 | 30.59 | 13.6 / 13.4 / 13.6 | 0 | +0.2% |
| p3/q4km-cache | 30.40 / 30.58 / 30.48 | 30.49 | 13.7 / 13.7 / 13.7 | 0 | |
| p3/q4km-cpu | 30.65 / 30.43 / 30.39 | 30.49 | 13.5 / 13.8 / 13.8 | 0 | +0.0% |
| p3/q4km-frozen | 30.55 / 30.56 / 30.52 | 30.54 | 13.6 / 13.7 / 13.7 | 0 | +0.2% |
| plong/q4km-cache | 21.95 / 26.52 / 25.45 | 24.64 | 0.4 | 0 | |
| plong/q4km-cpu | 25.82 / 25.93 / 25.81 | 25.85 | 0.4 | 0 | +4.9% |
| plong/q4km-frozen | 25.60 / 26.50 / 26.30 | 26.13 | 0.4 | 0 | +6.1% |

(q2kxl: UD-Q2_K_XL; q4km: UD-Q4_K_M with `--dense-type q5_k`. p1/q4km-cache's and plong/q4km-cache's first runs read
experts from the file.)

- **The cache held no expert.** Beside M2's prompt batches of 384 the card has no room left for one, so nothing was
  uploaded ahead either, and every setting gave the same answer in its three runs.
- **Asking for it still cost UD-Q2_K_XL 25–27%:** the CPU unpacks its IQ2_XS and IQ3_XXS rows only when every expert
  is on the CPU (`unpack_cpu_experts()`), so with the cache asked for it ran ggml's kernels (20 ms of experts a token
  against 13). UD-Q4_K_M, whose experts are K-quants and are not unpacked, decodes alike.
- **The change:** on a card under 3 GiB every routed expert is now on the CPU with or without the draft
  (`small_card_settings()`), which also leaves the small card no timed upload. With it (`bin/strata-fourgbvram.m4-final`,
  suite m4-verify, 3 runs each), `--no-draft` alone decodes UD-Q2_K_XL at 31.9 / 32.2 / 31.9 tok/s on p1–p3 (p1's first
  run, the first after the build, at 20.0) and the draft is unchanged at 42.0 / 46.6 / 45.2; every answer is the same
  in its three runs.

<a id="appendix-n"></a>

## Appendix N. M5: Qwen4-35B-A3B UD-IQ2_XS

**Builds to reproduce:** `0070426d`, the MMQ build; llama.cpp `3cf0325`, with the GGUF that `q4split.py` makes of
Unsloth's two shards, for the references (`llgen.cpp`, `llcb.cpp`). The runs: `rerun.sh` (the grid, `m5s.sh`) and
`post3.sh` (batches of 384).

The engine's Qwen4 was written and checked against llama.cpp on 17 December 2026 (the comparisons below do not depend
on the clock); the speed runs are the reruns of 17 December, with the committed engine.

### What it took

Qwen4 (llama.cpp architecture `qwen4exp`) is Qwen3.6's layers with four things more, so it is a variant of the
engine's `Qwen35` class (`qwen4_`), as Clover is, not an engine of its own:
- **Hyper-connections:** four residual streams in place of one, and in place of the norms a read before the mixer, the
  FFN and the output (each stream RMS-normed with its weights, a low-rank gate `silu(down / 4) -> up`, the streams
  gated by its sigmoid and averaged) and a write after each block (every stream adds the block's output times
  `2 * sigmoid(inject / 4)`). The engine already carried several streams for DeepSeek V4 (`streams()`); the kernels are
  new (`kernels_qwen4.cu`: `hc_norm`, `hc_lo`, `hc_mix`, `hc_combine`).
- **The n-gram layer (PLE), layer 1:** each token hashes itself and the two tokens before it (an EOS or the start
  cuts the window) into 16 rows of an 11 GiB IQ4_NL table, which stays in the mapped file. The CPU gathers and
  dequantizes the rows (8 KiB a token), the card does the rest: key and value products (BF16), a gate a stream, and a
  causal convolution (kernel 4, dilation 3) whose last 9 inputs join the recurrent state. A call is refused if it
  does not follow the tokens the layer saw last (a draft's rollback is M6's).
- **The delta net's output gate** is a sigmoid where Qwen3.6's is a SiLU (`gdn_sigmoid_gate()`).
- **The sparse attention's indexer:** past 2,051 positions each query attends to the 512 blocks of 4 positions the
  indexer scores highest, and its own incomplete block (below).

Unsloth's file merges tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`); the engine reads their parts as
views of their rows (`Engine::row_view()`), in llama.cpp's order (`tools/qwen4_split_gguf.py`). Qwen4's block that
guesses ahead (`blk.40`) is not run yet: M6.

### It does not fit as Unsloth stores it: the head split

The dense weights as the file has them are 1,492 MiB (Q6_K 541, Q5_K 495, Q8_0 304, F32 87, BF16 65), the head Q6_K
398 MiB: with the recurrent state the load stopped at "no VRAM for the recurrent state (63 MiB)", the card at 1943 MiB.
The engine now splits the output matrix (`--head-rows N`, `Engine::head_logits()`): the first N rows on the card (the
vocabulary's common tokens come first), the rest computed by the CPU's threads from the mapped file with the quant
layer's dot product of the head's type, ggml-cpu's bits; their logits join the card's in the same row, so sampling,
the likeliest token and `finish_logits()` see a whole row. The host waits for the card there, so the step's last
launches are not a recorded graph when the head is split.

With `--head-rows 65536 --prompt-batch 64` Qwen4 loads, peaks at 1835 MiB and answers. With 131,072 rows and the
default batches of 384 the prompt's buffers are 168 MiB short.

### Against llama.cpp: the same tokens on p2, near-ties on p1 and p3

The reference is llama.cpp 3cf0325 on the CPU, from one GGUF made of Unsloth's two (`bench/q4split.py`: the merged
tensors split by rows into byte-exact slices, the MTP block left out; this llama.cpp predates the merged layout and
does not know the `qwen4` pre-tokenizer, which only its own tokenizing reads). The prompts are p1–p3 in Qwen4's
template with thinking off, tokenized once by `tools/strata_tokenizer.py`, the same ids for both. 128 greedy tokens;
then the engine's logits at each of llama.cpp's steps (`fourgbvram_logits_dump`).

| prompt | tokens as llama.cpp's | KL mean | median | max | top-1 same | perplexity, llama.cpp → engine |
|---|---:|---:|---:|---:|---:|---|
| p1 | 5 of 128 | 0.0308 | 0.0080 | 0.371 | 90.6% | 1.507 → 1.596 |
| p2 | **128 of 128** | 0.0020 | 0.00003 | 0.040 | 100% | 1.063 → 1.062 |
| p3 | 14 of 128 | 0.0132 | 0.0015 | 0.282 | 97.7% | 1.175 → 1.193 |
| *Qwen3.6 UD-Q2_K_XL, p1* | | 0.0210 | 0.0018 | 0.463 | 100% | 1.188 → 1.190 |
| *Qwen3.6 UD-Q2_K_XL, p2* | | 0.0007 | 0.0000 | 0.030 | 98.4% | 1.025 → 1.027 |
| *Qwen3.6 UD-Q2_K_XL, p3* | | 0.0043 | 0.0003 | 0.050 | 98.4% | 1.202 → 1.203 |

- **p2 is llama.cpp's answer token for token.** p1 and p3 part at one token each, where llama.cpp's own
  probabilities were close: p1's sixth token " air" 0.320 against the engine's " sunlight" 0.294; p3's fifteenth
  0.615 against 0.384. Both answers go on correct.
- **The distance is mostly llama.cpp's own rounding.** Layer by layer (the 4th token, every stage's row whole:
  `bench/llcb.cpp` with ggml's graph callback, the engine's `--dump-layers` with `STRATA_DUMP_DIR`) the embedding, the
  n-gram rows and every stream norm are identical; the first difference is the hyper-connections' low-rank gate, 1.7%,
  and it grows to 13% at the output. Computed exactly from the file's weights (float64, `bench/gate_exact.py`), layer
  0's gate is 0.55% from the engine's and 1.98% from llama.cpp's: on the CPU llama.cpp quantizes the gate's 256
  activations for Q6_K's dot product in one Q8_K block with one scale, and they reach 22 against a typical 1.9; the
  engine's 32-value blocks lose less. Qwen3.6 has no such product, which is why its numbers are closer.

### The sparse attention past 2,051 positions

Each of Qwen4's ten attention layers attends, past 2,051 positions, to 2,048 cells the indexer picks and the query's
own incomplete block (llama.cpp's `build_qsa_top_k`, `build_attn_qsa`). The engine keeps every position's raw indexer
key (fp16, 256 bytes a layer, saved and restored with the caches' rows); a call past the budget pools the whole
blocks' keys (the mean of 4, normed, turned at the block's first position), scores them against each query
(`sum over 4 heads of relu(q . k)`), picks the best 512 blocks a query (`qsa_select`: a binary search for the 512th
score on its bits, the earlier block of equal ones), gathers those cells' K and V rows and runs the unchanged
`attend()` over them alone (the keys were turned when stored, so the result is the attention restricted to the
cells). Each query's count is known on the host, so nothing waits for the card. A layer past the budget is not a
recorded graph. `STRATA_QSA=0` keeps the attention dense, for comparison.

Checked against llama.cpp at the long prompt's last token (position 2,538, 634 whole blocks), each attention layer:

| layer | the indexer's query | the blocks' scores | blocks only one of the two picks (of 512) |
|---:|---|---|---:|
| 3 | rel L2 0.019, cos 0.99982 | rel L2 0.016, cos 0.99994 | 3 |
| 7 | 0.033, 0.99945 | 0.015, 0.99992 | 3 |
| 11 / 15 / 19 / 23 / 27 / 31 | | | 4 / 7 / 9 / 10 / 12 / 9 |
| 35 | | | 22 |
| 39 | 0.082, 0.99661 | 0.086, 0.99658 | 18 |

**Every block the two disagree on is at the cut:** in layer 3 the engine's three extra blocks score 26.98–27.15 in
llama.cpp, whose 512th best is 27.19, and the three it left out 27.19–27.88. The disagreements grow with the layer as
the residual's difference does ([Appendix N](#appendix-n)'s 2–9%).

Over the 64 tokens after the long prompt (`m5f.sh`):

| engine | KL to llama.cpp, mean / median / max | top-1 same | perplexity, llama.cpp → engine |
|---|---|---:|---|
| with the indexer | 0.0068 / 0.00001 / 0.127 | 98.4% | 1.090 → 1.104 |
| dense (`STRATA_QSA=0`) | 0.0064 / 0.00001 / 0.112 | 98.4% | 1.090 → 1.101 |
| with the indexer against dense | 0.0012 | 96.9% | |

On this prompt the selection changes little (the two engines differ less than each differs from llama.cpp); it is
the picks above that check it.

### Speed: the head's rows against the prompt's batch (suites m5-grid-*)

3 runs each, the committed engine (`bin/strata-fourgbvram.0070426`), no guesses (Qwen4's block is M6's), every routed
expert on the CPU, `--max-context 4096`, after one warm-up run. p1–p3: 128 tokens (p1's answer ends at 55); long: the
2,538-token prompt, then 64 tokens, past the indexer's budget.

| head rows on the card | prompt batch | decode p1 | p2 | p3 | decode mean | long: prompt read | long: decode | peak |
|---:|---:|---|---|---|---:|---|---|---:|
| 65,536 | 64 | 16.07 / 19.03 / 19.17 | 18.97 / 18.98 / 19.00 | 15.07 / 19.13 / 18.96 | 18.26 | 43.8 / 57.9 / 57.8 | 13.75 / 16.61 / 14.99 | 1862 MiB |
| 32,768 | 128 | 19.11 / 19.09 / 19.18 | 19.00 / 19.00 / 19.05 | 19.01 / 18.93 / 19.17 | 19.06 | 74.4 / 74.4 / 74.4 | 16.53 / 15.61 / 16.43 | 1858 MiB |
| **65,536** | **128** | **18.98 / 19.03 / 19.03** | **19.11 / 18.98 / 18.94** | **19.00 / 18.97 / 18.98** | **19.00** | 73.7 / 73.8 / 73.7 | 16.51 / 15.01 / 16.60 | 1904 MiB |
| 98,304 | 128 | 19.37 / 19.35 / 19.34 | 19.17 / 19.11 / 19.06 | 19.19 / 19.10 / 19.13 | 19.20 | 73.7 / 73.8 / 73.8 | 16.11 / 15.82 / 16.38 | 1958 MiB |
| 32,768 | 384 | 14.94 / 19.12 / 18.96 | 17.31 / 19.05 / 19.02 | 16.41 / 19.02 / 18.93 | 18.08 | 81.3 / 101.6 / 101.6 | 14.08 / 14.67 / 14.57 | **1992 MiB** |

- **The prompt's batch does not change decode on short prompts:** batches of 64 and 384 decode 19.0–19.2 tok/s once
  the file is read, as batches of 128 do. Their slow first runs (15–17 tok/s) came first after another model or the
  warm-up, and read experts from the file. In the first runs, at the reduced clock, batches of 64 were a quarter
  slower; that was the clock.
- **Nor do the head's rows, in this range:** 32,768 to 98,304 rows decode 19.0–19.2 tok/s. The CPU's rows take a few
  milliseconds of a 53 ms token, and 98,304 rows take 54 MiB more of the card than 65,536.
- **Batches of 128 read the long prompt 1.3× faster than 64** (73.7–74.4 against 57.8 tok/s), **and batches of 384
  1.4× faster than 128** (101.6, after a first run at 81.3), **but 384 take the whole card** (1992 MiB): the step's
  recorded launches find no room ("no VRAM for a recorded launch"), so the long prompt decodes 9% slower after it
  (14.1–14.7 against 15.0–16.6 tok/s), and the attention caches cannot grow past about 2,600 tokens of context. **The
  2 GB card's own settings for Qwen4 are 65,536 rows and batches of 128** (`small_card_settings()`, and every routed
  expert on the CPU: the card has no room for a cache of them).
- **Decode is 19.0 tok/s on short prompts and 16.0 past the indexer's budget.** Against Qwen3.6 UD-Q2_K_XL's 32.0
  without guesses: the dense part read for every token is 1,492 MiB against 1,065, the head's rows on the CPU, and the
  n-gram layer and (past the budget) the attention layers are not recorded graphs. Past the budget each attention
  layer pools every block, scores, selects and gathers 2,051 rows a token: about 10 ms of the token at 2,600
  positions (62 against 53 ms), which a cache of the blocks' keys and recorded launches would cut.

### M5: the attention caches in host RAM (19 December 2026)

**Builds to reproduce:** the commit after `d40d693c`, the MMQ build (`~/2gbvram/m5/build`, the same flags as
`0070426d`'s). The runs, in [bench/2gb/m5/](../bench/2gb/m5/): `m5r.sh` (the check), `m5next.sh` (the block keys in
RAM on the check's prompt) and `m5long.sh` (long contexts); the prompts `long/p5k.ids` and `long/n32000.ids`,
`n64000.ids`, `n120000.ids` (made by `mklong.py`).

What changed (`qwen35.cpp`, `kernels_qwen4.cu`, `engine.cpp`):
- **`--kv-resident` with Qwen4:** the engine refused it. Now each attention layer keeps every position's cache row and
  its indexer's raw key in pinned host RAM, and the last N positions' rows on the card as a ring. The card writes the
  raw keys straight into RAM and reads them back over the bus (pinned memory is in the card's address space).
- **The indexer's block keys are kept, not rebuilt each token:** each layer holds the normed, rotated key of every
  whole block, and a token pools and norms only the blocks completed since the last (in steps of 4,096 blocks). Before,
  every token pooled every block of the context. A cache restored from a checkpoint marks the blocks after it stale.
- **The gather reads both places:** a picked cell in the ring's span from the card, an older one from RAM.
- **The block keys stay on the card up to 6 MiB a layer** (about 24,000 positions) **and in pinned RAM past that:**
  at 131,072 positions they are 33.5 MB a layer, 335 MB for the ten attention layers, and beside the window of 4,096
  cells the card ran out of memory for the attention's scores at load. In RAM the indexer's scores read them over the
  bus, every block once a token. `STRATA_QSA_KB=card` or `host` decides instead.
- **The default on a card under 3 GiB is now a window of 4,096 positions** (`small_card_settings()`), for Qwen4 as for
  Qwen3.6; `--kv-resident 0` keeps every cell on the card.

**The check, 5,068 tokens** (the long prompt's question twice), `--max-context 8192`, 64 greedy tokens, no draft,
three runs each, against the first run with every cell on the card:

| Setting | Same tokens as the card | Prompt read, tok/s | Decode, tok/s | Peak on the card |
|---|---|---|---|---:|
| `--kv-resident 0` (every cell on the card) | yes, 3 of 3 | 55.3 / 61.4 / 61.5 | 14.50 / 14.77 / 14.24 | 1,940 MiB |
| `--kv-resident 2048` | yes, 3 of 3 | 63.7 / 63.5 / 63.7 | 17.06 / 15.62 / 16.96 | 1,964 MiB |
| the default (4,096 on the card) | yes, 3 of 3 | 63.7 / 63.3 / 63.4 | 14.79 / 17.06 / 17.04 | 1,968 MiB |
| `--kv-resident 1024` | no: from token 21 on, the same in all three runs | 63.5 / 63.5 / 63.7 | 16.43 / 16.48 / 16.82 | 1,960 MiB |
| the default, block keys in RAM (`STRATA_QSA_KB=host`) | yes, 1 run | 63.1 | 14.70 | — |

- **Windows of 2,048 and 4,096 give the card's tokens exactly:** the sparse attention gathers the same bytes from
  either place. A window of 1,024 is under the indexer's 2,051 positions, so the likely cause is the dense attention
  of the first 2,051 positions, which then streams older cells from RAM in pieces and adds them in another order; the
  answer parts the same way every run. Not checked further: the default is 4,096.
- **The window reads the prompt faster than the whole cache on the card** (63.5 against 59.4 tok/s on average), and
  decodes about as fast; the spread in decode is from run to run, not from the setting.

**Long contexts**, `--max-context 131072`, the default (4,096 positions on the card, the block keys in RAM): the
engine's own source files, with "the maintenance password of the build farm is AMBER-7719" put in at a tenth of the
way, and a question for it at the end; three runs each; the answer ends after 8 tokens, so the decode rates are rough.

| Prompt | Answer | Prompt read, tok/s | Mean | Decode, tok/s | Mean | Peak on the card | Engine's RAM (resident, peak) |
|---:|---|---|---:|---|---:|---:|---:|
| 31,960 | AMBER-7719, 3 of 3 | 48.7 / 50.0 / 50.0 | 49.6 (10.7 min) | 15.24 / 14.02 / 15.55 | 14.9 | 1,954 MiB | 27,009–27,416 MiB |
| 63,960 | AMBER-7719, 3 of 3 | 45.1 / 45.1 / 45.2 | 45.1 (23.6 min) | 13.08 / 13.53 / 12.86 | 13.2 | 1,956 MiB | 30,571–30,847 MiB |
| 119,960 | AMBER-7719, 3 of 3 | 38.9 / 39.0 / 39.0 | 39.0 (51.3 min) | 13.19 / 13.12 / 13.19 | 13.2 | 1,956 MiB | 32,179–32,238 MiB |

- **The answer was right at every length, in all three runs.**
- **The prompt read slows by a fifth from 32,000 to 120,000 tokens,** against Qwen3.6's halving (118 to 62 tok/s, A2 in
  [Appendix P](#appendix-p)): both models have attention in 10 of their 40 layers, but there Qwen4 attends to the
  2,051 cells its indexer picks, a fixed number, and Qwen3.6 to every cell. Qwen3.6 still reads prompts faster at
  every length measured.
- **Decode stays at 13–15 tok/s** where Qwen3.6's falls to 7.5 at 123,000 tokens, for the same reason: past the window a
  token reads the 2,051 cells its indexer picks and every block's key, about 31 MB a layer at 120,000 positions,
  not every cell.
- **The card stays under 1,956 MiB at every length.** The RAM grows with the context (the caches, the raw keys and the
  block keys in pinned RAM), 5 GiB from 32,000 to 120,000 tokens.

<a id="appendix-o"></a>

## Appendix O. The agentic tests: a coding agent's chat and the prompt cache

**Builds to reproduce:** the engine at `1859c7a0`, MMQ build (`bin/strata-fourgbvram.m4-final`); the server of this
repository, whose `serve/` is the same on the ML350. `preserve_thinking` off: the server at `41262770` (where it was
off unless the config said so), or `--no-preserve-thinking`; on: `--preserve-thinking`'s run, and the server's
default on this card from the commit after `41262770`. Scripts: [bench/agentic/agentic.py](../bench/agentic/agentic.py)
`b1`, Qwen3.6 UD-Q4_K_M with `--dense-type q5_k`, `--max-context 131072 --kv-resident 4096`, thinking off.

B1, 18 December 2026: 20 requests of one chat on a system prompt of 24,576 tokens. Each turn the assistant calls a
tool to read a file and the user returns 1,100–3,100 tokens of it; then the model answers (at most 128 tokens) and the
user writes "Go on.". One run each way; "reused" is the part of the prompt the engine took from its checkpoints,
"read" the rest.

| Turn | Tokens it added | Off: prompt / reused / read | Off: first token | Off: decode | On: prompt / reused / read | On: first token | On: decode |
|---:|---:|---|---:|---:|---|---:|---:|
| 1 | 1,282 | 26,626 / 0 / 26,626 | 262.4 s | 17.3 | 26,626 / 0 / 26,626 | 260.8 s | 16.3 |
| 2 | 1,506 | 28,207 / 22,528 / 5,679 | 66.6 s | 18.3 | 28,278 / 26,625 / 1,653 | 20.3 s | 17.3 |
| 3 | 2,865 | 31,101 / 22,528 / 8,573 | 100.9 s | 15.7 | 31,232 / 28,277 / 2,955 | 37.4 s | 15.8 |
| 4 | 2,578 | 33,777 / 22,528 / 11,249 | 134.5 s | 17.5 | 33,944 / 31,309 / 2,635 | 33.3 s | 15.1 |
| 5 | 1,408 | 35,288 / 26,624 / 8,664 | 107.8 s | 17.4 | 35,473 / 34,003 / 1,470 | 20.0 s | 14.6 |
| 6 | 1,140 | 36,512 / 26,624 / 9,888 | 123.3 s | 17.2 | 36,732 / 35,549 / 1,183 | 16.0 s | 15.6 |
| 7 | 2,796 | 39,416 / 26,624 / 12,792 | 161.9 s | 16.2 | 39,656 / 36,793 / 2,863 | 38.5 s | 14.6 |
| 8 | 2,848 | 42,366 / 34,816 / 7,550 | 100.8 s | 15.8 | 42,623 / 39,714 / 2,909 | 40.5 s | 14.4 |
| 9 | 1,961 | 44,438 / 34,816 / 9,622 | 129.7 s | 15.6 | 44,702 / 42,671 / 2,031 | 29.1 s | 14.3 |
| 10 | 2,324 | 46,871 / 34,816 / 12,055 | 163.7 s | 15.0 | 47,134 / 44,742 / 2,392 | 35.2 s | 13.9 |
| 11 | 1,115 | 48,084 / 34,816 / 13,268 | 181.9 s | 14.7 | 48,348 / 47,176 / 1,172 | 17.3 s | 13.3 |
| 12 | 1,061 | 49,251 / 34,816 / 14,435 | 200.0 s | 14.6 | 49,512 / 48,386 / 1,126 | 16.9 s | 13.2 |
| 13 | 1,911 | 51,258 / 34,816 / 16,442 | 230.0 s | 14.6 | 51,513 / 49,547 / 1,966 | 30.1 s | 13.9 |
| 14 | 1,142 | 52,500 / 49,152 / 3,348 | 50.7 s | 14.4 | 52,751 / 51,550 / 1,201 | 18.9 s | 13.7 |
| 15 | 1,932 | 54,539 / 49,152 / 5,387 | 81.8 s | 13.9 | 54,787 / 52,789 / 1,998 | 31.0 s | 13.6 |
| 16 | 3,054 | 57,688 / 49,152 / 8,536 | 130.7 s | 13.5 | 57,933 / 54,825 / 3,108 | 50.6 s | 12.2 |
| 17 | 1,978 | 59,754 / 49,152 / 10,602 | 163.6 s | 13.4 | 59,998 / 57,973 / 2,025 | 33.3 s | 12.5 |
| 18 | 1,969 | 61,836 / 49,152 / 12,684 | 197.4 s | 13.1 | 62,075 / 60,034 / 2,041 | 33.8 s | 12.2 |
| 19 | 2,906 | 64,831 / 49,152 / 15,679 | 246.0 s | 12.8 | 65,066 / 62,112 / 2,954 | 48.8 s | 12.4 |
| 20 | 1,112 | 66,037 / 49,152 / 16,885 | 266.6 s | 12.5 | 66,269 / 65,104 / 1,165 | 20.5 s | 11.8 |
| **2–20** | 37,606 | read **203,338** | **2,838 s** | | read **38,847** | **572 s** | |

- **Off, the reused part fell behind:** 22,528 tokens for turns 2–4, 26,624 for 5–7, 34,816 for 8–13 and 49,152 for
  14–20, each a checkpoint of the series taken every 2,048 tokens. A turn read its own tokens and everything since
  that checkpoint: up to 16,885 tokens, 267 s.
- **The cause is Qwen3.6's chat template** (the tokenizer's `chat_template.jinja`, which the server takes before the
  repository's `serve/chat_template.jinja`). It gives an assistant turn after the chat's last user message an empty
  thinking block, `<think>\n\n</think>\n\n`, and leaves it out once a later user message comes. Rendered with
  the server's own code and that template ([bench/agentic/b1render.py](../bench/agentic/b1render.py), no engine), each of the 20 prompts differs from the one
  before where the previous request's tool call begins, 1,100–3,100 tokens before that prompt's end; rendered with
  the repository's template, or with `preserve_thinking`, each one goes on from the end of the one before.
- **The engine kept its checkpoints as designed** (`src/fourgbvram/conversations.hpp`): six at most, the two last
  (where the prompt's last turn begins, and before its last token) always kept, the others thinned where they are
  closest. Both of the last two were after the place the next prompt differed, so the engine went back to the
  furthest checkpoint of the 2,048-token series it still had. Replayed with these turns' prompt lengths, the
  thinning gives exactly the reused column above.
- **On, every turn reused everything up to the previous prompt's end** (with the answer the engine had written) and
  read only what it added: 1,126–3,108 tokens, 16–51 s to the first token. Turns 2–20 read 5.2× fewer tokens and
  waited 5.0× less in all.
- **Decode is the same either way:** 17.3 → 12.5 tok/s off and 16.3 → 11.8 on, falling as the context grows: past the 4,096
  positions the card holds (`--kv-resident 4096`), the attention caches are read from RAM for every token.
- **In a coding agent the cost off is larger:** every tool call since the user's last message keeps its block until
  the user writes again, and then all of them lose it, so the whole tool loop since that message is read again.

**B2, 18 December 2026,** same build and settings, a system prompt of 16,384 tokens: one run each way.

| Step | Off: prompt / reused | Off: first token | On: prompt / reused | On: first token |
|---|---|---:|---|---:|
| The first request | 16,883 / 0 | 155.1 s | 16,883 / 0 | 154.9 s |
| The same request, its last message edited | 16,883 / 14,336 | 26.8 s | 16,883 / 14,336 | 26.9 s |
| The next turn | 16,937 / 16,876 | 1.1 s | 16,946 / 16,882 | 1.1 s |
| A side request: a new chat, "What is 17 times 23?" | 22 / 0 | 0.4 s | 22 / 0 | 0.4 s |
| The chat's next turn, after the side request | 16,985 / 0 | 155.8 s | 16,997 / 0 | 156.0 s |

- **An edited message and the next turn are as they should be**, with or without `preserve_thinking` (the chat has
  one turn, so the template's block plays no part): the edit reuses the last checkpoint before it, and the next turn
  everything but its new message.
- **The side request evicts the chat:** the engine keeps one conversation's checkpoints, and the 22-token chat takes
  its place, so the chat's next turn reads its 16,997 tokens again. A coding agent sends such requests (a title, a
  summary) between its turns. The engine's conversation cache (`--conversation-cache-mib`, `--conversation-cache-slots`)
  parks a chat's state in RAM and restores it; it is off unless the config sets it.

**B2 with the conversation cache, 19 December 2026,** the same build and settings and `preserve_thinking` on, with
`--conversation-cache-mib 4096 --conversation-cache-slots 4` (agentic.py's options of the same names). Three runs:

| Step | Run 1: prompt / reused / first token | Run 2 | Run 3 | Mean first token |
|---|---|---|---|---:|
| The first request | 16,883 / 0 / 155.2 s | 16,883 / 0 / 155.8 s | 16,883 / 0 / 155.4 s | 155.5 s |
| The same request, its last message edited | 16,883 / 14,336 / 27.0 s | 16,883 / 14,336 / 27.0 s | 16,883 / 14,336 / 27.0 s | 27.0 s |
| The next turn | 16,931 / 16,882 / 1.0 s | 16,920 / 16,896 / 0.9 s | 16,945 / 16,882 / 1.1 s | 1.0 s |
| A side request: a new chat, "What is 17 times 23?" | 22 / 0 / 0.4 s | 22 / 0 / 0.4 s | 22 / 0 / 0.4 s | 0.4 s |
| The chat's next turn, after the side request | 16,974 / 16,930 / 1.1 s | 16,966 / 16,919 / 1.1 s | 17,014 / 16,944 / 1.2 s | 1.1 s |

- **The chat survives the side request:** when the side request came, the engine parked the chat in RAM (16,919–16,944
  tokens, 17 ms), and it restored it for the chat's next turn in 41–43 ms (its log's `conversation cache: parked`
  and `restored` lines). The turn read only its own new message. Earlier in each run the engine had parked the edited
  request's state too (16,882 tokens, 106 ms).
- **The cost is RAM:** the cache held 570 MiB with one chat of 16,900 tokens parked and 725 MiB with two, well inside the
  4,096 MiB given; the ML350's 64 GiB has room for that beside the engine's 22,000 MiB.

**F1, 18 December 2026, 19:35–22:36,** same build and settings, `preserve_thinking` on: B1's kind of turns (a tool
call, then 1,100–3,100 tokens of a file) for three hours, a new chat whenever one passes 100,000 tokens. One run.

| Chat | Started at minute | Turns | Prompt, first → last turn | First turn's wait | Later turns: wait mean / most | Later turns: read mean / most | Decode, first → last turn |
|---:|---:|---:|---|---:|---|---|---|
| 1 | 4.5 | 36 | 26,972 → 100,719 | 265.4 s | 34.9 / 64.0 s | 2,053 / 3,105 | 15.7 → 9.4 |
| 2 | 32.5 | 34 | 28,248 → 101,525 | 281.4 s | 36.8 / 58.6 s | 2,147 / 3,104 | 16.6 → 9.2 |
| 3 | 61.0 | 36 | 27,140 → 102,172 | 267.9 s | 35.5 / 61.4 s | 2,085 / 3,084 | 16.0 → 10.1 |
| 4 | 89.2 | 35 | 26,706 → 100,778 | 262.6 s | 35.7 / 57.8 s | 2,110 / 3,082 | 16.2 → 9.6 |
| 5 | 117.4 | 34 | 26,929 → 101,221 | 265.1 s | 37.1 / 59.0 s | 2,190 / 3,119 | 16.2 → 9.4 |
| 6 | 145.4 | 39 | 26,456 → 102,411 | 258.3 s | 33.8 / 63.2 s | 1,980 / 3,132 | 16.9 → 9.4 |
| 7 | 172.9 | 14 | 28,106 → 56,010 (the three hours ended) | 279.3 s | 29.5 / 46.7 s | 2,087 / 2,974 | 16.4 → 13.2 |

- **228 turns, no errors.** Every turn after a chat's first read only what it added (3,132 tokens at most): the
  prompt cache held across all seven chats.
- **Decode falls with the chat's length**, the same in every chat: 15.7 tok/s on average at 25,000–50,000 tokens, 12.6 at
  50,000–75,000, 10.3 at 75,000–100,000 and 9.5 past 100,000, as the attention caches past the card's 4,096 positions are read
  from RAM for every token.
- **The engine's memory did not grow:** 21,941–22,126 MiB of RAM (peak 22,273) and 1,978–1,980 MiB of the card from
  the first chat to the seventh.

<a id="appendix-p"></a>

## Appendix P. A2 on the card and on a Radeon 780M

**Builds to reproduce:** the card: the engine at `1859c7a0`, MMQ build (`bin/strata-fourgbvram.m4-final`), with
[bench/agentic/agentic.py](../bench/agentic/agentic.py) `a2`: Qwen3.6 UD-Q4_K_M with `--dense-type q5_k`,
`--max-context 131072 --kv-resident 4096`. The other machine: Lemonade 2026.50.7 with llama.cpp b12973 (Vulkan) and
`unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q4_K_XL` with its MTP draft, at a context of 262,144, driven by
[bench/agentic/a2_lemonade.py](../bench/agentic/a2_lemonade.py) at `fc7d16ff`; every run is in
[bench/agentic/a2-lemonade.jsonl](../bench/agentic/a2-lemonade.jsonl).

A2, 18 December 2026: the repository's text files in an order fixed by a seed (`corpus(1)`), cut to the size, then "In
one sentence: which file above is the longest?", at most 64 tokens, thinking off, 3 runs a size, a fresh tag at the
start of each prompt so no run reuses another's cache. The card's rates are the server's own account (`/metrics`),
Lemonade's llama.cpp's own timings. The text is read from the repository when the script runs, so the two machines'
token counts differ a little.

The machine: a Proxmox VM (Ubuntu 26.04, 103 GB of RAM) on a Ryzen 7 7840HS with 2 × 64 GB of DDR5-5600
(`CT64G56C46S5`); the Radeon 780M passed through to the VM holds the whole model in that memory.

### The sizes (3 runs each; prompt read and decode in tok/s, the mean and the spread)

| Context (Lemonade / card) | Lemonade prompt read | Lemonade decode | Lemonade first token | Card prompt read | Card decode | Card first token |
|---|---|---|---:|---|---|---:|
| 4,454 / 4,088 | 388.9 / 388.3 / 388.2: **388.5** (0.2%) | 30.0 / 35.1 / 27.9: **31.0** (23%) | 11.6 s | 118.1 / 118.6 / 118.4: **118.4** (0.4%) | 25.3 / 28.5 / 28.0: **27.3** (12%) | 34.5 s |
| 16,795 / 16,330 | 358.8 / 359.4 / 327.1: **348.4** (9.3%) | 30.3 / 28.7 / 13.1: **24.0** (72%) | 48.5 s | 107.3 / 107.5 / 107.1: **107.3** (0.4%) | 22.0 / 22.0 / 21.9: **22.0** (0.5%) | 152.2 s |
| 33,536 / 33,078 | 220.8 / 217.7 / 217.0: **218.5** (1.7%) | 12.8 / 12.8 / 10.0: **11.9** (24%) | 153.9 s | 96.1 / 96.2 / 96.2: **96.2** (0.1%) | 16.5 / 17.1 / 15.8: **16.5** (8%) | 344.0 s |
| 66,235 / 65,742 | 186.2 / 186.4 / 186.0: **186.2** (0.2%) | 14.3 / 11.6 / 11.5: **12.5** (22%) | 353.4 s | 80.1 / 80.2 / 80.3: **80.2** (0.2%) | 10.8 / 10.4 / 11.2: **10.8** (7%) | 819.7 s |
| 120,139 / 123,104 | 149.7 / 149.7 / 149.3: **149.6** (0.3%) | 8.9 / 11.6 / 9.8: **10.1** (27%) | 804.7 s | 62.4 / 62.4 / 62.5: **62.4** (0.2%) | 6.7 / 7.3 / 8.4: **7.5** (23%) | 1,971.6 s |

- **Lemonade read 2.3–3.3× faster** (before the change of [Appendix V](#appendix-v); 3.3× up to 16,000 tokens, 2.3–2.4× past 33,000, where it was in its slow state:
  below). **Decode was close:** faster on Lemonade at 4,000, 16,000, 66,000 and 120,000 tokens, slower at 33,000.
  Decode's spreads are wide on both: an answer of 10–30 tokens moves with how many of the draft's guesses are taken.
- **The card held 1,976–1,978 MiB of VRAM and 21,489–22,026 MiB of RAM** at every size; its decode past 4,096
  positions reads the attention caches from RAM over PCIe for every token.
- **llama.cpp's server drops a request after 600 s with no output**, and the first 120,139-token run failed so;
  `a2_lemonade.py` asks for progress chunks (`return_progress`), which keep the connection open.

### Lemonade's slow state

The third 16,000-token run decoded at 13.1 tok/s against 30, and everything after it was slower than the sizes
explained. The same 4,454-token prompt, read again (local time of the client):

| When | Before it | Prompt read | Decode | First token |
|---|---|---|---|---:|
| 15:13–15:14 | the first requests of the day | 388.9 / 388.3 / 388.2 | 30.0 / 35.1 / 27.9 | 11.6 s |
| 16:33–16:34 | 80 minutes of load (the 32,000–120,000 sizes) | 251.2 / 251.1 / 252.0 | 12.5 / 11.5 / 14.1 | 17.8–19.8 s |
| 16:42–16:43 | 8 minutes idle, the model still loaded | 389.9 / 388.6 / 387.1 | 34.7 / 30.4 / 26.1 | 11.6 s |

Then five series of six 16,000-token runs in a row (the fourth on a newer copy of the repository, 14,949 tokens, the
fifth on a newer one still, 16,990 tokens, on 19 December); the prompt read of the run where it slowed puts the drop
within a few seconds. The machine sat under another mini PC (a Ryzen 7 5825U) for the first four and on top of it for
the fifth, its only change; its own settings stayed as they left the factory:

| Series (start) | Idle before | Prompt read, runs 1–6 | Decode, runs 1–6 | The drop, into the load |
|---|---|---|---|---:|
| 1 (16:45:44) | 2 min 38 s | 358.9 / 358.3 / 324.9 / 239.5 / 236.1 / 235.7 | 31.8 / 30.5 / 13.1 / 16.7 / 16.8 / 10.5 | 2 min 13 s |
| 2 (17:05:50) | 14 min 2 s | 359.2 / 358.2 / 358.5 / 300.8 / 237.2 / 235.7 | 28.5 / 28.6 / 28.4 / 13.9 / 12.6 / 16.8 | 2 min 52 s |
| 3 (17:25:01) | 13 min 26 s | 358.1 / 358.3 / 358.1 / 296.6 / 237.2 / 235.6 | 28.2 / 22.3 / 26.4 / 17.3 / 11.9 / 13.4 | 2 min 51 s |
| 4 (19:26:39) | 1 h 56 min | 360.4 / 361.3 / 361.4 / 360.8 / 301.4 / 240.5 | 29.6 / 34.5 / 26.6 / 35.9 / 14.4 / 16.8 | 3 min 14 s |
| 5 (00:06:31), on top | about 4 h 35 min | 358.4 / 357.9 / 357.9 / 358.2 / 285.7 / 241.5 | 26.7 / 26.4 / 24.9 / 28.3 / 13.9 / 13.3 | 3 min 35 s |

- **On top of the other machine the drop came 21 seconds later than in series 4, and no shallower** (about 240 tok/s
  read, 13–14 decode). Longer rests have given longer fast periods every time, and series 5 rested more than twice as
  long, so the placement may account for little or none of it. Air around the case does not remove the slow state;
  heat that builds inside the closed case, at the memory, still fits. No logs ran during series 5.

### What the logs showed at the drop

Each second, in the VM: the graphics driver's power reading and selected clocks, and in series 4 the firmware's own
table (`gpu_metrics`: average clocks, power, temperatures, throttle flags); on the Proxmox host: the processor's
temperature (`k10temp`), its cores' clocks and the load.

| | Package power | Graphics clock (average) | Graphics busy | Throttle flags | Memory / fabric / SoC clocks | Host: processor, load |
|---|---:|---|---:|---|---|---|
| Before the drop | 51–53 W | 2,300–2,700 MHz, trimmed | 99.7% | set nearly every second | 2,800 / 2,800 / 1,028 MHz | 78–80 °C, 0.7–1.0 |
| After it | 46–48 W | mostly 2,700 MHz, the most | 99.8% | mostly clear | 2,800 / 2,800 / 1,028 MHz | 77–80 °C, 0.6–0.9 |

- **Before the drop the processor works at its power limit;** after it the graphics are not held back, run at their
  full clock and stay busy, yet get 35% less done. Power falls because they wait, not because they are limited.
- **Ruled out:** heat in the processor or the graphics (the graphics at 72–81 °C, the host's cores at 77–80 °C, no
  change at the drop), the power limit, other VMs (the host's load the same), Lemonade's state (8 minutes idle restore
  the speed without reloading the model) and other clients (Lemonade's request count counted only these runs).
- **Not measured: the memory's temperature.** DDR5 that heats past about 85 °C refreshes twice as often, and its
  controller may throttle it; either cuts bandwidth without changing a reported clock, and hits decode, which mostly
  reads memory, hardest, as here. The modules' sensors cannot be read: the `spd5118` driver attaches on none of the
  three SMBus ports, which the firmware blocks. A fan on the modules is the test left to make.

<a id="appendix-q"></a>

## Appendix Q. D1 and E3: Claude Code against the card

**Builds to reproduce:** the engine at `1859c7a0`, MMQ build (`bin/strata-fourgbvram.m4-final`); the server of this
repository at `d40d693c`, on the ML350 with `--host 0.0.0.0`; Claude Code 2.1.261 on a Windows PC on the same network.
Model config: Qwen3.6 UD-Q4_K_M, `--dense-type q5_k --max-context 131072 --kv-resident 4096
--conversation-cache-mib 4096 --conversation-cache-slots 4`, `preserve_thinking` on (the server's default on this card).
Script: [bench/agentic/claude_tasks.py](../bench/agentic/claude_tasks.py) `--set d1` and `--set e3`, its defaults (15
turns and 30 minutes a task); Claude Code runs as `claude -p` with `Read`, `Edit`, `Write`, `Glob`, `Grep` and `LS`, no
shell. 19 December 2026: D1 00:19–01:05, E3 01:12–05:01, three runs each in turn.

**D1:** each task a one-line change to a small Python file, a JSON file or a README in a new directory, checked by
the script. Each cell is the result, the time and Claude Code's turns.

| Task | Run 1 | Run 2 | Run 3 | Passed | Mean time |
|---|---|---|---|---:|---:|
| rename | pass, 104 s, 5 | pass, 127 s, 6 | pass, 125 s, 5 | 3 | 119 s |
| constant | pass, 79 s, 3 | pass, 89 s, 4 | pass, 84 s, 4 | 3 | 84 s |
| docstring | pass, 76 s, 3 | pass, 82 s, 3 | pass, 85 s, 3 | 3 | 81 s |
| default | pass, 97 s, 4 | pass, 86 s, 4 | pass, 101 s, 5 | 3 | 95 s |
| fstring | pass, 87 s, 4 | pass, 128 s, 4 | pass, 83 s, 4 | 3 | 99 s |
| json | pass, 89 s, 4 | pass, 90 s, 4 | pass, 90 s, 4 | 3 | 90 s |
| version | pass, 85 s, 4 | pass, 99 s, 4 | pass, 111 s, 5 | 3 | 98 s |
| readme | pass, 73 s, 3 | pass, 102 s, 3 | pass, 75 s, 3 | 3 | 83 s |
| newfile | pass, 60 s, 2 | pass, 91 s, 3 | pass, 71 s, 2 | 3 | 74 s |
| comment | fail, 88 s, 4 | pass, 92 s, 4 | pass, 105 s, 4 | 2 | 95 s |
| **Run** | **9/10, 84.0 s, 14.0 min** | **10/10, 98.5 s, 16.4 min** | **10/10, 92.9 s, 15.5 min** | **29/30** | **91.8 s** |

- **Each request is about 17,800 tokens** (Claude Code's reported usage, its input over its turns), its system prompt
  and tool definitions first. The trial task before the runs read 18,111 of them fresh and took 238 s; after it each
  task read 3,400–3,800 tokens fresh in all, the rest from the engine's cache.
- **The failure:** asked to put `# helpers below` on its own line just above `def greet`, the model answered that it
  had; the check did not find the line there. The task's directory was not kept.

**E3:** each task a function stub that raises `NotImplementedError` and a unit test, with the instruction to implement
it so the tests pass without changing them; the script then runs the tests. "Timeout" is the 30-minute limit, after
which the tests still run on what the model has written.

| Task | Run 1 | Run 2 | Run 3 | Passed | Mean time |
|---|---|---|---|---:|---:|
| palindrome | pass, 417 s, 16 | pass, 165 s, 7 | pass, 144 s, 7 | 3 | 242 s |
| roman | pass, 269 s, 13 | pass, 154 s, 7 | pass, 155 s, 7 | 3 | 193 s |
| intervals | pass, 181 s, 7 | pass, 636 s, 16 | pass, 1,800 s, timeout | 3 | 872 s |
| wordcount | pass, 1,800 s, timeout | pass, 90 s, 6 | pass, 923 s, 7 | 3 | 937 s |
| flatten | pass, 272 s, 9 | pass, 735 s, 7 | pass, 88 s, 8 | 3 | 365 s |
| dedupe | pass, 451 s, 12 | pass, 156 s, 7 | pass, 90 s, 5 | 3 | 232 s |
| bsearch | pass, 135 s, 6 | pass, 181 s, 8 | pass, 128 s, 10 | 3 | 148 s |
| csvline | fail, 1,800 s, timeout | fail, 155 s, 9 | fail, 83 s, 7 | 0 | 680 s |
| transpose | pass, 196 s, 6 | pass, 178 s, 9 | pass, 83 s, 6 | 3 | 152 s |
| rle | pass, 634 s, 7 | pass, 236 s, 9 | pass, 1,800 s, timeout | 3 | 890 s |
| **Run** | **9/10, 615 s, 103 min** | **9/10, 269 s, 45 min** | **9/10, 529 s, 88 min** | **27/30** | **471 s** |

- **csvline failed every time with an error, not a wrong answer** (`FAILED (errors=1)`): `split_csv` must split
  `a,"b,c",d` and `"x ""y""",z` and return `['']` for an empty line. The test is right: a 15-line reference passes it.
  What the model wrote is not known, as the directories were not kept (`--keep` keeps them).
- **The time varies most where the model does not stop:** without a shell it cannot run the tests, so it cannot tell
  that it is done; three of the four timeouts had code that passed.

<a id="appendix-r"></a>

## Appendix R. M6: Qwen4's draft

**Builds to reproduce:** the engine at the M6 commit (the one after `5010d167`), MMQ build, configured as
[bench/2gb/m5/build.sh](../bench/2gb/m5/build.sh) does; the scripts in [bench/2gb/m6/](../bench/2gb/m6/):
`m6r.sh` (the check), `m6opt.sh` (the settings, one run each), `m6long.sh` (the long contexts), `m6all.sh` (them in
a row) and `m6_record.py` (the runs into `bench.db`, suites `m6-check` and `m6-long`). The models: Unsloth's Qwen4
UD-IQ2_XS, UD-Q2_K_XL, UD-Q3_K_XL and UD-Q4_K_M, each with the n-gram table's shard of UD-IQ2_XS, which is the same
file in every size. The prompts p1–p3 and M5's long ones ([Appendix N](#appendix-n)).

### What it took

- **The block loads as the model's 41st layer.** The loader already took a Qwen4 layer's hyper-connections, attention
  and indexer; the engine had turned the block off for Qwen4. Its own parts beside the layer: `nextn.eh_proj` (the
  input projection, 2 × 2,048 inputs), `nextn.enorm`, `nextn.hnorm` (2,048 and 4 × 2,048 weights) and
  `nextn.hc_head_*` (its streams' read for the output, as the model's `output_hc_*`).
- **The model's output the block reads is its four streams,** kept for every token of a call (8,192 floats a token
  instead of 2,048), before the output's read of them.
- **The input:** for each stream, the token's embedding normed with `enorm` beside the stream normed with its slice of
  `hnorm`, through `eh_proj`: four rows, which are the block's four streams. Then its attention and its experts
  through its hyper-connections, as a layer of the model, and its streams read by `nextn.hc_head_*` into the output
  matrix. A prompt's tokens go through the block's whole attention, seven at a time, which also keeps its indexer's
  keys.
- **A window that goes wrong puts the state back.** The n-gram layer's convolution now keeps its history after each
  token of a window, as the delta net's state does.
- **The guesses are picked from the head's rows on the card.**

### Room on the card (one run each, `m6opt.sh`)

Without the draft the card has 40.6 MiB free after loading UD-IQ2_XS (`STRATA_VRAM_DUMP=1`). The draft adds its layer
on the card (25.4 MiB), its own parts (6.8 MiB), a 4,096-cell window of its attention cache, and a copy of the delta
net's state for the window (30 layers of 548,864 floats and the n-gram layer's history: 66 MB). With the defaults of
M5 the prompt's buffers (62 MiB) did not fit.

| Setting (UD-IQ2_XS) | 5,068-token prompt: read / decode, tok/s | p2: decode, tok/s | Guesses right (p2) |
|---|---|---|---|
| without the draft (M5's defaults) | 63.8 / 16.2 | 18.9 | — |
| without the draft, `--no-graphs` | 63.7 / 17.0 | 18.9 | — |
| without the draft, 16,384 of the head's rows | 63.6 / 15.6 | 18.8 | — |
| the draft, 16,384 of the head's rows | out of VRAM | 24.4 | — |
| the draft, 32,768 rows, `--stage-mib 16` | out of VRAM | 24.2 | 59 of 65 |
| the draft, 32,768 rows, the state's copy in pinned RAM | 61.0 / 17.3 | 22.2 | 59 of 65 |
| the draft, 65,536 rows, the state's copy in pinned RAM | out of VRAM at load | — | — |
| **the draft, 8,192 of the head's rows (the new default)** | **60.9 / 19.4** | **23.0** | 55 of 69 |
| the draft, `--prompt-batch 64 --stage-mib 16` | — | 22.0 | 28 of 33 (64 tokens) |

- **Recorded launches did not matter:** none fit beside the draft, and without them decode is as fast.
- **The head's rows on the card cost little:** 16,384 instead of 65,536 made decode without the draft 1–4% slower; the
  guesses then come from fewer tokens, 80% right on p2 against 91% from 32,768.
- **The state's copy over the bus costs 9%** (22.2 against 24.2 tok/s) and did not free enough for the whole head.
- **Prompt batches of 64** fit, but M5 measured them reading a long prompt 1.7× slower (43.8 against 73.7 tok/s).
- **The indexer's block keys** stay on the card up to 2 MiB a layer now, contexts of about 8,000 positions, instead of
  6 MiB (M5): eleven layers of 6 MiB are 66 MB the card no longer has, and M5 measured them as fast in RAM.

### The check (3 runs each, `m6r.sh`; decode in tok/s, the mean in bold, the spread; guesses right of those made)

The larger files with `--dense-type q5_k`, without which their dense weights do not fit the card (UD-Q3_K_XL's are
2,031 MiB, UD-Q4_K_M's 2,062; UD-Q2_K_XL's leave 62 MiB too few for the prompt's buffers), and one untimed run of each
first. Peak VRAM is the card's whole use, the desktop's none.

| Model file | Prompt | Draft | Decode, tok/s | Mean | Spread | Guesses right | Peak, MiB |
|---|---|---|---|---:|---:|---|---:|
| UD-IQ2_XS | p1 | without | 18.89 / 19.03 / 19.03 | **18.98** | 0.7% | — | 1966 |
| UD-IQ2_XS | p1 | with | 20.32 / 20.35 / 20.36 | **20.34** | 0.2% | 19/33, 19/33, 19/33 | 1992 |
| UD-IQ2_XS | p1 | with, one norm | 20.98 / 20.91 / 20.90 | **20.93** | 0.4% | 20/32, 20/32, 20/32 | 1992 |
| UD-IQ2_XS | p2 | without | 19.01 / 19.04 / 18.94 | **19.00** | 0.5% | — | 1966 |
| UD-IQ2_XS | p2 | with | 23.05 / 23.21 / 23.08 | **23.11** | 0.7% | 55/69, 55/69, 55/69 | 1992 |
| UD-IQ2_XS | p2 | with, one norm | 23.29 / 23.15 / 23.23 | **23.22** | 0.6% | 55/68, 55/68, 55/68 | 1992 |
| UD-IQ2_XS | p3 | without | 19.00 / 18.98 / 18.99 | **18.99** | 0.1% | — | 1966 |
| UD-IQ2_XS | p3 | with | 21.47 / 21.65 / 21.71 | **21.61** | 1.1% | 51/73, 51/73, 51/73 | 1992 |
| UD-IQ2_XS | p3 | with, one norm | 21.56 / 21.60 / 21.72 | **21.63** | 0.7% | 51/73, 51/73, 51/73 | 1992 |
| UD-Q2_K_XL | p1 | without | 14.31 / 17.24 / 17.60 | **16.38** | 20.1% | — | 1894 |
| UD-Q2_K_XL | p1 | with | 19.03 / 20.36 / 20.31 | **19.90** | 6.7% | 18/34, 18/34, 18/34 | 1958 |
| UD-Q2_K_XL | p2 | without | 15.72 / 17.32 / 17.49 | **16.84** | 10.5% | — | 1894 |
| UD-Q2_K_XL | p2 | with | 23.79 / 23.85 / 24.04 | **23.89** | 1.0% | 54/70, 54/69, 54/70 | 1958 |
| UD-Q2_K_XL | p3 | without | 14.89 / 17.35 / 17.48 | **16.57** | 15.6% | — | 1894 |
| UD-Q2_K_XL | p3 | with | 20.83 / 22.05 / 21.89 | **21.59** | 5.7% | 47/79, 47/79, 47/79 | 1958 |
| UD-Q3_K_XL | p1 | without | 13.20 / 19.14 / 19.13 | **17.16** | 34.6% | — | 1894 |
| UD-Q3_K_XL | p1 | with | 18.77 / 21.07 / 21.05 | **20.30** | 11.3% | 21/43, 21/42, 21/42 | 1958 |
| UD-Q3_K_XL | p2 | without | 17.89 / 19.00 / 19.01 | **18.63** | 6.0% | — | 1894 |
| UD-Q3_K_XL | p2 | with | 25.55 / 25.78 / 25.62 | **25.65** | 0.9% | 56/68, 56/68, 56/68 | 1958 |
| UD-Q3_K_XL | p3 | without | 16.76 / 18.88 / 18.94 | **18.19** | 12.0% | — | 1894 |
| UD-Q3_K_XL | p3 | with | 23.04 / 23.74 / 23.76 | **23.51** | 3.1% | 50/74, 50/74, 50/74 | 1958 |
| UD-Q4_K_M | p1 | without | 12.82 / 20.08 / 20.13 | **17.68** | 41.4% | — | 1926 |
| UD-Q4_K_M | p1 | with | 17.33 / 20.63 / 21.04 | **19.67** | 18.9% | 17/31, 20/37, 20/36 | 1968 |
| UD-Q4_K_M | p2 | without | 19.85 / 20.07 / 20.10 | **20.01** | 1.2% | — | 1926 |
| UD-Q4_K_M | p2 | with | 23.47 / 23.98 / 24.05 | **23.83** | 2.4% | 54/72, 54/71, 54/71 | 1968 |
| UD-Q4_K_M | p3 | without | 19.42 / 20.01 / 19.98 | **19.80** | 3.0% | — | 1926 |
| UD-Q4_K_M | p3 | with | 22.83 / 22.99 / 23.03 | **22.95** | 0.9% | 51/70, 51/70, 51/70 | 1968 |

- **The tokens:** for each file and prompt, the 128 tokens (or the reply, where it ended first) are the same in every
  run, with the draft and without.
- **The larger files' first run** after the untimed one is the slow one, most of all on p1, the first prompt: the
  untimed run read p2. Runs 2 and 3 alone: 17.4 → 20.3, 17.4 → 23.9 and 17.4 → 22.0 tok/s for UD-Q2_K_XL; 19.1 →
  21.1, 19.0 → 25.7 and 18.9 → 23.8 for UD-Q3_K_XL; 20.1 → 20.8, 20.1 → 24.0 and 20.0 → 23.0 for UD-Q4_K_M: 4–38%
  faster.
- **Without the draft the K-quant files decode as fast as UD-IQ2_XS or faster** (19–20 tok/s in runs 2 and 3): the
  CPU's products for K-quants cost less than for IQ2_XS, which it unpacks.
- **p1 has the fewest guesses right** (50–58%): likely because it asks for an explanation in prose, whose next word
  is less certain than in code or a list.
- **One norm or one a stream:** `hnorm` normed as one row of 8,192 (`STRATA_MTP_HNORM=whole`) gives the same tokens and
  as many guesses right, and decodes 3% faster on p1 and the same on p2 and p3. The default is one norm a stream, as the
  model's own hyper-connections norm them.

### Long contexts (`m6long.sh`; 3 runs each)

Each prompt from M5's long-context set is read whole, then 64 tokens are generated with the end of text ignored, so
that every run decodes the same 64 tokens (`--max-new 64 --eos-ids 248319 --max-context 131072`). UD-IQ2_XS, default
settings; the mean of 3 runs, with each run's value after it.

| Prompt | Draft | Prompt read, tok/s | Decode, tok/s | Guesses right | Peak VRAM | RSS |
|---|---|---|---|---|---|---|
| 31,960 tokens | no | 50.0 (50.0 / 50.0 / 50.0) | 13.79 (13.38 / 14.19 / 13.80) | – | 1,954 MiB | 27,160–27,426 MiB |
| 31,960 tokens | yes | 47.2 (46.3 / 47.6 / 47.6) | 16.96 (16.58 / 17.15 / 17.14) | 75 of 105 (71%) | 1,992 MiB | 27,809–28,151 MiB |
| 63,960 tokens | no | 45.2 (45.2 / 45.2 / 45.2) | 12.97 (12.85 / 13.13 / 12.94) | – | 1,956 MiB | 30,642–30,843 MiB |
| 63,960 tokens | yes | 42.9 (42.8 / 42.9 / 42.9) | 15.77 (15.48 / 16.06 / 15.77) | 72 of 93 (77%) | 1,992 MiB | 31,282–31,565 MiB |
| 119,960 tokens | no | 39.0 (39.0 / 39.0 / 38.9) | 13.17 (13.14 / 13.21 / 13.15) | – | 1,956 MiB | 32,235–32,236 MiB |
| 119,960 tokens | yes | 36.7 (36.7 / 36.7 / 36.8) | 13.53 (13.41 / 13.59 / 13.58) | 72 of 96 (75%) | 1,992 MiB | 32,894–32,957 MiB |

- **The answers:** every run, with the draft and without, answers `AMBER-7719`, and the first 12 tokens the log keeps are
  the same.
- **Decode:** 23% faster at 32k, 22% at 64k, 3% at 120k. The guesses are as often right at 120k as at 32k, so the
  smaller gain likely comes from the cost of each verified row: a window of two reads the whole attention cache, which
  is in system RAM past the last 4,096 positions, twice a step.
- **Prompt read:** 5–6% slower with the draft, the cost of block 40's attention over every prompt position.
- **Memory:** the draft adds 36–38 MiB to the card's peak and 650–725 MiB to the resident memory (RSS).


<a id="appendix-s"></a>

## Appendix S. M7: the head ring

**Builds to reproduce:** the engine at the M7 commit (the `head-ring` branch, after `0a1743dc`), MMQ build, configured
as [bench/2gb/m7/build.sh](../bench/2gb/m7/build.sh) does; the scripts in [bench/2gb/m7/](../bench/2gb/m7/):
`mkcode.py` (c1–c3), `mkspeed.py` (s1), `mkagent.py` (a32000–a120000), `headorder.py` and `cover.py` (the ranked
rows), `sim.py` (the ring's simulation), `m7r.sh` (p1–p3, c1–c3 and s1), `m7long.sh` (the long prompts) and
`m7_record.py` (the runs into `bench.db`, suites `m7-ring`, `m7-ring-speed`, `m7-ring-long` and `m7-ring1k`). The model: Unsloth's
Qwen4 UD-IQ2_XS. The prompts p1–p3 ([Appendix N](#appendix-n)) and the ones of [Appendix A](#appendix-a).

### What it does

- **The ring is the last N of the head's rows on the card** (`--head-ring N`, 2,048 of 8,192 by default; 0 turns it
  off). It is on when the model guesses, the head is split and the head's format on the card is the file's. The rows
  before it stay the first ids.
- **Each token the engine reads or generates** that has no row on the card takes the ring's oldest slot. Its row is
  copied from the mapped model file through a pinned buffer of 3.4 MB, on the card's stream, and an event keeps the
  next copy from overwriting the buffer before the card has read it. The card's VRAM use does not change.
- **The logits:** the card computes its rows. The CPU computes every id past the first ids that has no slot, from the
  file's rows. They are put in the vocabulary's order and copied to the card as one row, so the greedy pick and the
  draft's check see every token's logit. The card's and the CPU's products round differently, so a logit's last bits
  depend on where its row is. Until 23 December the ring also kept its tokens from one request to the next, which let
  an answer depend on the requests before it ([Appendix W](#appendix-w)).
- **The draft's guesses** are picked from the card's rows, so a slot is mapped back to its token.

### Choosing the rows (`headorder.py`, `cover.py`, `sim.py`; the plain answers of p1–p3 and c1–c3)

The share of each answer's tokens that were on the card's 8,192 rows when they were picked:

| Prompt | The first 8,192 ids | The ring (6,144 ids and 2,048 slots) | 16,384 ids | 40,960 ids |
|---|---:|---:|---:|---:|
| p1 | 67% | 67% | 80% | 89% |
| p2 | 88% | 90% | 92% | 94% |
| p3 | 76% | 77% | 80% | 91% |
| c1 | 86% | 99% | 91% | 96% |
| c2 | 80% | 97% | 88% | 96% |
| c3 | 84% | 89% | 92% | 97% |

- **The tokens ranked by how often they occur** in 12 MB of llama.cpp's sources and docs and Python's standard
  library (`headorder.py`) held p1–p3's answers as often as the first ids, or less often.
- **A ring of 4,096** held p1 and p3's answers less often (62% and 70%), as the first ids it replaces are common in
  prose. **A ring of 1,024 held as many or more** (p1 71%, p2 91%, p3 78%, c1 99%, c2 97%, c3 91%), but on the
  card it is as fast as 2,048, with the same guesses right (below).

### The check (3 runs each, `m7r.sh`; decode in tok/s, the mean in bold, the spread; guesses right of those made)

p1–p3 and s1 generate up to 128 tokens (p1 and s1 end first, at 55 and 102), c1–c3 256. One untimed run of p2 first.
Each answer's tokens are compared with the first run of plain decoding's.

| Prompt | Setting | Decode, tok/s | Mean | Spread | Guesses right | Prompt read, tok/s | Same as plain |
|---|---|---|---:|---:|---|---:|---|
| p1 | plain | 19.00 / 18.98 / 19.02 | **19.00** | 0.2% | — | 31.3 | yes |
| p1 | the first ids | 20.19 / 20.32 / 20.13 | **20.21** | 0.9% | 19/33 | 30.4 | yes |
| p1 | the ring | 20.88 / 20.95 / 20.90 | **20.91** | 0.3% | 21/32 | 30.7 | yes |
| p2 | plain | 18.94 / 18.98 / 19.04 | **18.99** | 0.5% | — | 31.1 | yes |
| p2 | the first ids | 23.06 / 23.06 / 23.11 | **23.08** | 0.2% | 55/69 | 30.8 | yes |
| p2 | the ring | 23.37 / 23.38 / 23.39 | **23.38** | 0.1% | 56/68 | 30.8 | yes |
| p3 | plain | 18.91 / 19.06 / 18.95 | **18.97** | 0.8% | — | 29.4 | yes |
| p3 | the first ids | 21.60 / 21.66 / 21.66 | **21.64** | 0.3% | 51/73 | 29.0 | yes |
| p3 | the ring | 21.73 / 21.63 / 21.60 | **21.65** | 0.6% | 51/73 | 29.2 | yes |
| s1 | plain | 14.60 / 15.13 / 14.95 | **14.89** | 3.6% | — | 83.7 | yes |
| s1 | the first ids | 18.71 / 18.74 / 18.75 | **18.73** | 0.2% | 40/54, 40/55, 40/55 | 80.0 | yes |
| s1 | the ring | 19.35 / 19.34 / 19.32 | **19.34** | 0.2% | 43/55 | 80.0 | yes |
| c1 | plain | 14.85 / 14.85 / 14.84 | **14.85** | 0.1% | — | 65.7 | yes |
| c1 | the first ids | 22.45 / 22.42 / 22.38 | **22.42** | 0.3% | 125/130 | 63.0 | yes |
| c1 | the ring | 22.37 / 22.46 / 22.39 | **22.41** | 0.4% | 125/130 | 62.8 | yes |
| c2 | plain | 14.76 / 14.88 / 14.56 | **14.73** | 2.2% | — | 65.4 | yes |
| c2 | the first ids | 22.06 / 22.09 / 22.08 | **22.08** | 0.1% | 122/128 | 62.6 | yes |
| c2 | the ring | 22.33 / 22.20 / 22.21 | **22.25** | 0.6% | 125/129 | 62.7 | yes |
| c3 | plain | 14.93 / 14.96 / 14.96 | **14.95** | 0.2% | — | 64.9 | yes |
| c3 | the first ids | 18.94 / 19.03 / 19.02 | **19.00** | 0.5% | 100/139 | 62.2 | yes |
| c3 | the ring | 19.98 / 19.97 / 19.94 | **19.96** | 0.2% | 107/130, 107/131, 107/131 | 62.2 | yes |

- **s1 is upstream's speed prompt** as one chat turn, with the thinking block empty, given to the engine as token ids
  as the others are. Upstream's `bench/speed/run.py` sends it through the server.
- **The prompt read** is 1–5% slower with the draft, as in M6; the ring does not change it.

### A ring of 1,024 (3 runs each, `m7r.sh`, suite `m7-ring1k`; decode in tok/s, the mean, the spread)

Plain decoding, the ring of 2,048 and one of 1,024 (`--head-ring 1024`) run in turn, a day after the check above.

| Prompt | Plain | The ring of 2,048 | The ring of 1,024 | Guesses right, 2,048 → 1,024 |
|---|---|---|---|---|
| p1 | **18.99** (0.5%) | **20.87** (0.1%) | **20.89** (0.0%) | 21/32 → 21/32 |
| p2 | **18.91** (0.4%) | **23.41** (0.2%) | **23.39** (0.1%) | 56/68 → 56/68 |
| p3 | **18.94** (0.3%) | **21.64** (0.5%) | **21.65** (0.1%) | 51/73 → 51/73 |
| s1 | **14.69** (1.0%) | **19.36** (0.5%) | **19.47** (1.1%) | 43/55 → 44/55, 43/55, 43/55 |
| c1 | **14.82** (2.6%) | **22.43** (0.3%) | **22.41** (0.2%) | 125/130 → 125/130 |
| c2 | **14.76** (0.8%) | **22.29** (0.3%) | **22.25** (0.2%) | 125/129 → 125/129 |
| c3 | **14.87** (0.6%) | **19.98** (0.2%) | **19.97** (0.5%) | 107/131 → 107/132, 107/132, 107/131 |

- **Every answer is plain decoding's** with either ring.
- **The two rings are as fast** (within 0.6%, inside the runs' spread), and the guesses right are the same: the
  tokens the smaller ring adds are ones the draft did not guess. The default stays 2,048.
- **The check above repeats** within 0.5%, but for s1's plain decoding (1.3% slower).

### Long prompts (`m7long.sh`; 3 runs each)

Each prompt is read whole, then 256 tokens are generated with the end of text ignored (`--max-new 256 --eos-ids
248319 --max-context 131072`). Each run's tokens are compared with the same run's plain decoding.

| Prompt | Setting | Prompt read, tok/s | Decode, tok/s | Mean | Spread | Guesses right | Peak VRAM, MiB | RSS, MiB |
|---|---|---:|---|---:|---:|---|---:|---|
| a32000 | plain | 50.0 | 14.10 / 13.65 / 13.67 | **13.81** | 3.3% | — | 1,954 | 27,419–27,420 |
| a32000 | the first ids | 47.7 | 20.47 / 20.45 / 20.41 | **20.44** | 0.3% | 127/128 | 1,992 | 28,142–28,143 |
| a32000 | the ring | 47.7 | 20.48 / 20.41 / 20.44 | **20.44** | 0.3% | 127/128 | 1,992 | 28,147–28,149 |
| a64000 | plain | 45.3 | 13.23 / 13.01 / 13.02 | **13.09** | 1.7% | — | 1,956 | 30,872–30,877 |
| a64000 | the first ids | 42.9 | 17.23 / 17.25 / 17.22 | **17.23** | 0.2% | 116/130 | 1,992 | 31,594–31,598 |
| a64000 | the ring | 42.9 | 17.25 / 17.38 / 17.41 | **17.35** | 0.9% | 117/131, 116/127, 116/127 | 1,992 | 31,594–31,602 |
| a120000 | plain | 39.0 | 13.19 / 13.21 / 13.15 | **13.18** | 0.5% | — | 1,956 | 32,271–32,272 |
| a120000 | the first ids | 36.8 | 15.00 / 14.93 / 14.95 | **14.96** | 0.5% | 113/128 | 1,992 | 32,991–32,993 |
| a120000 | the ring | 36.8 | 14.81 / 14.78 / 14.81 | **14.80** | 0.2% | 113/130 | 1,992 | 33,000–33,001 |

- **The tokens:** every run, with the draft and without, with the ring and without, generates plain decoding's 256.
- **The draft gains more here than on M6's long prompts** (32k: +48% against +23%): these ask for a file of the prompt
  rewritten, which the draft guesses right 88–99% of the time, against 71–77% on M6's.
- **The ring changes nothing at 32k and 64k,** where the first ids already hold the answer's tokens, and is 1% slower
  at 120k with as many guesses right. Where that 1% goes was not measured.
- **Memory:** the ring adds no VRAM and up to 10 MiB of RSS.


<a id="appendix-t"></a>

## Appendix T. C1–C3: the draft when sampling

**Builds to reproduce:** Qwen3.6: the engine at `1859c7a0`, MMQ build (`bin/strata-fourgbvram.m4-final`), on 18
December. Qwen4: the commit after M7 (`d9c7de0c`) with its three fixes, MMQ build as
[bench/2gb/m7/build.sh](../bench/2gb/m7/build.sh) configures it (`~/2gbvram/ag/` on the ML350). The server of this
repository; the script [bench/agentic/agentic.py](../bench/agentic/agentic.py) `c1 c2 c3`, thinking off but in C3.
Qwen3.6 UD-Q4_K_M with `--dense-type q5_k` and its tokenizer folder; Qwen4 UD-IQ2_XS with the folder
`tools/strata_tokenizer.py --gguf` writes from its file. Results: `agentic/agentic.jsonl` (Qwen3.6), `ag/c.jsonl`
and `ag/c3fix.jsonl` (Qwen4); in `bench.db`, suites `c-qwen36` and `c-qwen4`.

### C1: decode and the guesses right (3 runs each; 256 tokens at most; the mean, each run after it)

Sampled: temperature 1.0, top-k 20, top-p 0.95, the seed the run's number. The guesses right are the three runs'
together.

| Model | Mode | Prompt | Decode, tok/s | Guesses right |
|---|---|---|---|---|
| Qwen3.6 | greedy | p1 | 45.0 (44.0 / 47.1 / 43.8) | 132 of 151 (87%) |
| Qwen3.6 | greedy | p2 | 47.5 (47.3 / 47.9 / 47.4) | 319 of 326 (98%) |
| Qwen3.6 | greedy | p3 | 42.6 (42.8 / 41.3 / 43.8) | 336 of 424 (79%) |
| Qwen3.6 | sampled | p1 | 45.4 (45.5 / 45.2 / 45.6) | 146 of 168 (87%) |
| Qwen3.6 | sampled | p2 | 47.3 (47.9 / 46.3 / 47.8) | 336 of 345 (97%) |
| Qwen3.6 | sampled | p3 | 41.9 (44.3 / 41.0 / 40.4) | 328 of 431 (76%) |
| Qwen4 | greedy | p1 | 22.0 (20.6 / 22.9 / 22.5) | 130 of 186 (70%) |
| Qwen4 | greedy | p2 | 24.6 (24.1 / 24.8 / 24.8) | 364 of 399 (91%) |
| Qwen4 | greedy | p3 | 22.8 (21.7 / 23.4 / 23.2) | 329 of 418 (79%) |
| Qwen4 | sampled | p1 | 22.5 (21.8 / 22.9 / 22.7) | 149 of 200 (75%) |
| Qwen4 | sampled | p2 | 24.8 (24.9 / 25.0 / 24.4) | 368 of 392 (94%) |
| Qwen4 | sampled | p3 | 21.6 (21.5 / 21.5 / 21.9) | 314 of 436 (72%) |

- **The greedy answers are the same in every run.** Qwen4's first run guessed right less often (p1: 60% against
  74–77%): the head ring keeps the context's tokens from one request to the next, and the first request found it
  empty.

### C2: the sampled answers with the draft and without (300 each way; 4 tokens; seeds 1 to 300)

| Model | Prompt | Answers | Different answers | Total variation distance | Chi-squared, p |
|---|---|---|---|---:|---|
| Qwen3.6 | a fruit | first word / whole | 1 / 1 ("apple", 300) | 0 | — |
| Qwen3.6 | a story's first sentence | first word / whole | 1 / 39 | 0 / 0 | 1.0 |
| Qwen4 | a fruit | first word / whole | 2 / 2 (apple 228, mango 72, both ways) | 0 | 1.0 |
| Qwen4 | a story's first sentence | first word / whole | 3 / 88 | 0 / 0.017 | 1.0 |

- **The same seed gives the same answer with the draft and without,** but for about 5 of Qwen4's 300 story openings
  (a total variation distance of 0.017 on 300). That is a stronger result than the test asks for, which is only the
  same distribution. Why those few differ was not looked into; near-ties rounded otherwise by a window's read are
  the likely cause.
- **The fruit prompt alone did not test anything for Qwen3.6,** which names an apple every time; the story's opening
  was added on 21 December.

### C3: long answers with a thinking budget of 6,000 tokens (3 runs; 8,192 tokens at most)

| Model | Run | Tokens | Decode, tok/s | Decode by 512 tokens, tok/s |
|---|---|---:|---:|---|
| Qwen3.6 | 1 | 4,043 | 31.5 | 38.9, 38.6, 35.0, 29.9, 28.0, 27.0, 25.7 |
| Qwen3.6 | 2 | 4,732 | 29.8 | 38.9, 35.6, 34.1, 32.9, 28.9, 27.0, 25.3, 23.5 |
| Qwen3.6 | 3 | 4,303 | 30.6 | 39.3, 35.3, 34.0, 32.5, 28.2, 27.7, 25.4, 24.6 |
| Qwen4 | 1 | 8,192 | 18.1 | 20.2, 19.0, 18.1, 17.3, 18.0, 17.4, 17.5, 17.8, 17.6, 18.2, 17.9, 17.7, 17.0, 18.0, 17.1 |
| Qwen4 | 2 | 8,192 | 18.2 | 20.3, 18.9, 18.1, 17.6, 18.6, 18.1, 18.4, 18.2, 17.4, 17.5, 17.8, 17.6, 17.6, 17.0, 17.7 |
| Qwen4 | 3 | 7,739 | 18.3 | 20.4, 19.0, 18.1, 17.3, 17.7, 18.6, 18.5, 18.2, 18.2, 19.0, 18.3, 17.1, 17.2, 17.0 |

- **Qwen4's second run reached the budget:** the server ended its thinking at 6,001 tokens and asked for the answer,
  reading 18 new tokens after 6,065 it reused.
- **The first try of Qwen4's C3 lost its second run** to the n-gram fault (below): the same prompt again, after 8,192
  tokens. Runs 1 and 3 of it (18.2 and 18.7 tok/s) were as fast as the runs above.

### What Qwen4 needed through the server

- **Its tokenizer folder,** with its own chat template, from its file: `tools/strata_tokenizer.py --gguf <file> --out
  <dir>`, as upstream's `setup.py` does.
- **The effort "high" for a thinking budget of 2,000–8,000 tokens** (`serve/frontend.py`): Qwen4's template knows
  xhigh, high, low and off.
- **No recorded launches beside the draft** (`small_card_settings()`): after a short chat, a 436-token prompt failed
  ("mmq quantize: out of memory") whenever the first decode's recording had failed for VRAM; with `--no-graphs` it
  did not, in either order.
- **The n-gram layer's last 7 tokens saved with each checkpoint** (`Qwen35::extra_bytes()`, `load_extra()`), and its
  ring of tokens 4,096 long instead of 64: a prompt that went on from a checkpoint after a longer answer found the
  tokens before it overwritten ("Qwen4's n-gram layer has not seen the token at position 62"). Checked: the same
  prompt three times with a 300-token answer, another chat before the third, gives the same answer each time, with
  the conversation cache and without; and the build gives p1–p3's and c1's answers token for token as M7's plain
  greedy decoding did.

<a id="appendix-u"></a>

## Appendix U. Qwen4 in the agentic tests

**Builds to reproduce:** the engine at `bd3cb462` (the C1–C3 commit), MMQ build, configured as
[bench/2gb/m5/build.sh](../bench/2gb/m5/build.sh) does (`~/2gbvram/ag/build/strata-fourgbvram`); the server of this
repository at the commit after `bd3cb462` (the `</think>` fix below), with Qwen4's tokenizer folder written by
`tools/strata_tokenizer.py --gguf <file> --out <dir>`. The model: Unsloth's Qwen4 UD-IQ2_XS with the card's own
settings and `--max-context 131072 --kv-resident 4096`; `preserve_thinking` on (the server's default on this card).
Scripts in [bench/2gb/ag/](../bench/2gb/ag/): `gate.sh` (the quality gate), `item2.sh` (it, then B1 and B2 three times
each and F1 for three hours, with [bench/agentic/agentic.py](../bench/agentic/agentic.py) as Appendix O's runs),
`sum2.py` and `tab2.py` (the tables), `ag_record.py` (the runs into `bench.db`: suites `q4-gate`, `q4-gate-fixed`,
`q4-b1`, `q4-b2`, `q4-f1` and `q4-d1e3`), and `d1e3/`: the server for D1 and E3 (`serve.sh`, `strata.json`) and
`run.sh`, which runs [bench/agentic/claude_tasks.py](../bench/agentic/claude_tasks.py) on the PC, with Claude Code
2.1.261 as in Appendix Q. 21 December (the ML350's clock): the gate 18:25–18:36, B1 18:36–19:55, B2 19:55–20:14, F1
20:14–23:21, the gate again with the fixed server 23:38–23:49; 22 December: D1 05:45–06:43, E3 06:43–08:26.

### The quality gate

22 prompts, three attempts each, greedy. The first run passed 20: `summary_moe` (a summary of at most 45 words; the
model wrote 49 every time) and `lang_german`, an empty answer every time. The model had answered; its reply was
`The user wants a German translation ... "Die Katze sitzt auf der Matte."</think>Die Katze sitzt auf der Matte.`,
and the server returned all of it as reasoning. The server tells a `</think>` the model quotes while it thinks from
the end of its thinking by what is around it: written after a quote and followed by anything but a line break, it is
a quote. Qwen3.6's template writes `</think>` and then two line breaks, and its model does the same; Qwen4's writes
`'<think>' + reasoning + '</think>' + content`, and its model puts the answer right after the tag. The server now
ends the reasoning at every `</think>` for a template that never writes a line break after it (`think_end_glued()`
and the parser's `glued_end` in `serve/frontend.py`; [serve/test_qwen4_think.py](../serve/test_qwen4_think.py)). The
gate again: 21/22, only `summary_moe` missing, 648 s.

### B1: 20 tool turns on a system prompt of 24,576 tokens (3 runs)

Appendix O's chat: each turn a tool call reading a file, 1,100–3,100 tokens of it back, an answer of at most 128
tokens and "Go on.". Prompt, reused and read are the three runs' means.

| Turn | Tokens it added | Prompt / reused / read | First token, runs 1 / 2 / 3 | Mean | Decode, tok/s |
|---:|---:|---|---|---:|---:|
| 1 | 1,282 | 26,528 / 0 / 26,528 | 537.0 / 537.9 / 536.2 | 537.0 s | 19.0 |
| 2 | 1,506 | 28,117 / 26,527 / 1,590 | 36.9 / 36.8 / 36.9 | 36.8 s | 19.8 |
| 3 | 2,865 | 31,053 / 28,116 / 2,937 | 69.2 / 69.1 / 68.7 | 69.0 s | 19.7 |
| 4 | 2,578 | 33,706 / 31,052 / 2,654 | 63.3 / 63.1 / 63.1 | 63.2 s | 19.7 |
| 5 | 1,408 | 35,164 / 33,705 / 1,459 | 35.5 / 35.4 / 35.5 | 35.5 s | 20.2 |
| 6 | 1,140 | 36,362 / 35,163 / 1,199 | 29.5 / 29.4 / 29.5 | 29.5 s | 20.2 |
| 7 | 2,796 | 39,227 / 36,361 / 2,867 | 69.1 / 69.0 / 69.1 | 69.0 s | 19.3 |
| 8 | 2,848 | 42,120 / 39,226 / 2,894 | 71.5 / 71.4 / 71.5 | 71.5 s | 19.1 |
| 9 | 1,961 | 44,148 / 42,119 / 2,029 | 51.2 / 51.1 / 51.0 | 51.1 s | 19.2 |
| 10 | 2,324 | 46,514 / 44,153 / 2,361 | 60.3 / 60.2 / 59.6 | 60.1 s | 19.3 |
| 11 | 1,115 | 47,682 / 46,531 / 1,151 | 30.3 / 30.2 / 30.2 | 30.2 s | 19.2 |
| 12 | 1,061 | 48,800 / 47,699 / 1,101 | 28.9 / 28.8 / 28.9 | 28.9 s | 19.2 |
| 13 | 1,911 | 50,788 / 48,817 / 1,971 | 51.9 / 51.7 / 51.8 | 51.8 s | 18.9 |
| 14 | 1,142 | 51,991 / 50,805 / 1,186 | 31.1 / 31.0 / 31.0 | 31.1 s | 18.9 |
| 15 | 1,932 | 53,986 / 52,008 / 1,978 | 52.8 / 52.7 / 52.8 | 52.7 s | 18.8 |
| 16 | 3,054 | 57,089 / 54,003 / 3,086 | 82.4 / 82.4 / 82.6 | 82.5 s | 18.6 |
| 17 | 1,978 | 59,125 / 57,106 / 2,019 | 55.9 / 55.8 / 55.8 | 55.8 s | 18.5 |
| 18 | 1,969 | 61,139 / 59,142 / 1,997 | 54.9 / 54.8 / 54.9 | 54.8 s | 18.4 |
| 19 | 2,906 | 64,093 / 61,156 / 2,937 | 80.9 / 80.8 / 80.8 | 80.8 s | 18.2 |
| 20 | 1,112 | 65,277 / 64,110 / 1,167 | 32.6 / 32.5 / 32.5 | 32.5 s | 18.3 |
| **2–20** | 37,606 | read **38,582** | **988 / 986 / 986 s** | **987 s** | |

- **Every turn reused everything up to the previous prompt's end** and read only what it added, as Qwen3.6 did with
  `preserve_thinking`: Qwen4's template keeps the thinking of earlier turns too (its `preserve_thinking` is on by
  default).
- **Reading is the cost:** 49 tok/s for the first turn's 26,528 tokens and 39 tok/s for the later turns' new
  tokens, against Qwen3.6's 102 and 68. Turns 2–20 waited 987 s in all, against 572.
- **Decode stays at 18–20 tok/s** to 65,000 tokens, where Qwen3.6's fell from 16.3 to 11.8.
- **The three runs are the same to 0.1–0.6 s a turn.**

### B2: an edited message and a side request, with the conversation cache (3 runs)

`--conversation-cache-mib 4096 --conversation-cache-slots 4`, a system prompt of 16,384 tokens.

| Step | Run 1: prompt / reused / first token | Run 2 | Run 3 | Mean first token |
|---|---|---|---|---:|
| The first request | 16,811 / 0 / 322.1 s | 16,811 / 0 / 322.6 s | 16,811 / 0 / 322.6 s | 322.4 s |
| The same request, its last message edited | 16,811 / 14,336 / 53.6 s | 16,811 / 14,336 / 53.6 s | 16,811 / 14,336 / 53.3 s | 53.5 s |
| The next turn | 16,844 / 16,810 / 1.8 s | 16,849 / 16,810 / 1.3 s | 16,889 / 16,810 / 1.9 s | 1.7 s |
| A side request: a new chat, "What is 17 times 23?" | 33 / 0 / 1.1 s | 33 / 0 / 0.9 s | 33 / 0 / 0.9 s | 1.0 s |
| The chat's next turn, after the side request | 16,877 / 16,843 / 1.6 s | 16,877 / 16,848 / 1.1 s | 16,961 / 16,888 / 2.3 s | 1.7 s |

- **As with Qwen3.6, the chat survives both:** the edit reuses the last checkpoint before it, and after the side
  request the chat's turn reads only its own new message. The checkpoints now carry the n-gram layer's last tokens
  (Appendix T), and a restored chat goes on with them.

### F1: three hours of B1's turns, a new chat past 100,000 tokens (1 run)

| Chat | Started at minute | Turns | Prompt, first → last turn | First turn's wait | Later turns: wait mean / most | Later turns: read mean / most | Decode, first → last turn | RAM, MiB |
|---:|---:|---:|---|---:|---|---|---|---|
| 1 | 9.1 | 37 | 26,878 → 101,609 | 543.9 s | 58.0 / 98.2 s | 2,063 / 3,090 | 18.1 → 17.5 | 29,666–31,621 |
| 2 | 53.8 | 36 | 26,649 → 101,617 | 538.5 s | 59.5 / 90.2 s | 2,121 / 3,056 | 20.6 → 17.2 | 31,622–31,854 |
| 3 | 98.9 | 36 | 27,662 → 100,238 | 560.9 s | 57.6 / 97.2 s | 2,060 / 3,063 | 20.1 → 17.6 | 31,860–31,935 |
| 4 | 142.7 | 37 | 27,670 → 101,266 | 561.5 s | 56.9 / 99.0 s | 2,027 / 3,083 | 18.7 → 17.3 | 31,937–31,963 |
| 5 | 186.9 | 1 | 27,063 (the three hours ended) | 547.4 s | – | – | 20.2 | 31,965 |

- **147 turns, no errors,** and every turn after a chat's first read only what it added.
- **Decode by the chat's length:** 19.7 tok/s on average at 25,000–50,000 tokens, 19.2 at 50,000–75,000, 17.8 at
  75,000–100,000 and 17.4 past 100,000 (Qwen3.6: 15.7, 12.6, 10.3 and 9.5).
- **Memory:** 1,956 MiB of the card throughout; RAM 29,666 MiB at the first turn and 31,965 at the last (peak
  32,857), 2,300 MiB more over three hours, most of it in the first chat (1,955 MiB) and 1–232 MiB a chat after it.
  Qwen3.6's 22,000 MiB did not grow. Where the difference goes was not looked into.
- **Fewer turns than Qwen3.6's 228:** each chat's first turn takes 9 minutes, and the later ones 58 s on average
  against 35.

### D1 and E3: Claude Code against the server (3 runs each)

The same tasks and checks as Appendix Q; each cell is the result, the time and Claude Code's turns.

**D1:**

| Task | Run 1 | Run 2 | Run 3 | Passed | Mean time |
|---|---|---|---|---:|---:|
| rename | pass, 370 s, 4 | pass, 100 s, 4 | pass, 100 s, 4 | 3 | 190 s |
| constant | pass, 394 s, 4 | pass, 98 s, 4 | pass, 97 s, 4 | 3 | 196 s |
| docstring | pass, 103 s, 4 | pass, 100 s, 4 | pass, 99 s, 4 | 3 | 101 s |
| default | pass, 98 s, 4 | pass, 100 s, 4 | pass, 98 s, 4 | 3 | 99 s |
| fstring | pass, 98 s, 4 | pass, 98 s, 4 | pass, 99 s, 4 | 3 | 98 s |
| json | pass, 93 s, 3 | pass, 96 s, 4 | pass, 96 s, 4 | 3 | 95 s |
| version | pass, 94 s, 3 | pass, 98 s, 4 | pass, 99 s, 4 | 3 | 97 s |
| readme | pass, 95 s, 3 | pass, 95 s, 3 | pass, 94 s, 3 | 3 | 95 s |
| newfile | pass, 88 s, 2 | pass, 88 s, 2 | pass, 87 s, 2 | 3 | 88 s |
| comment | pass, 98 s, 4 | pass, 98 s, 4 | pass, 98 s, 4 | 3 | 98 s |
| **Run** | **10/10, 153.2 s, 25.5 min** | **10/10, 96.8 s, 16.1 min** | **10/10, 96.8 s, 16.1 min** | **30/30** | **115.6 s** |

- **The first two tasks of run 1 took 370 and 394 s,** as the server had just started and the engine read Claude
  Code's prompt of about 18,100 tokens with nothing cached (Qwen3.6's runs had a trial task before them, 238 s).
  After them each task read about 4,000 tokens fresh, the rest from the engine's cache, and took 87–103 s.

**E3:**

| Task | Run 1 | Run 2 | Run 3 | Passed | Mean time |
|---|---|---|---|---:|---:|
| palindrome | pass, 127 s, 7 | pass, 116 s, 6 | pass, 128 s, 6 | 3 | 123 s |
| roman | pass, 168 s, 8 | pass, 257 s, 7 | pass, 163 s, 6 | 3 | 196 s |
| intervals | pass, 139 s, 5 | pass, 168 s, 6 | pass, 260 s, 7 | 3 | 189 s |
| wordcount | pass, 148 s, 6 | pass, 154 s, 5 | pass, 149 s, 5 | 3 | 150 s |
| flatten | pass, 182 s, 6 | pass, 165 s, 6 | pass, 140 s, 6 | 3 | 162 s |
| dedupe | pass, 180 s, 6 | pass, 161 s, 7 | pass, 192 s, 7 | 3 | 178 s |
| bsearch | pass, 211 s, 7 | pass, 176 s, 6 | pass, 175 s, 6 | 3 | 187 s |
| csvline | pass, 227 s, 6 | pass, 310 s, 6 | pass, 205 s, 6 | 3 | 248 s |
| transpose | pass, 132 s, 6 | pass, 126 s, 6 | pass, 143 s, 6 | 3 | 134 s |
| rle | pass, 302 s, 6 | pass, 327 s, 6 | pass, 840 s, 10 | 3 | 490 s |
| **Run** | **10/10, 181.6 s, 30.3 min** | **10/10, 195.9 s, 32.7 min** | **10/10, 239.5 s, 39.9 min** | **30/30** | **205.7 s** |

- **csvline passed in all three runs,** which Qwen3.6 failed in all three.
- **No task came near the 30-minute limit** (840 s at most, 5–10 turns). Qwen3.6 ran into it four times, three of them
  with code that already passed; Qwen4 stopped once its code was written, although it cannot run the tests either.
- **A first attempt at D1 and E3 does not count:** two copies of `run.sh` ran at once against the one server
  (21 December 23:49 to 22 December 04:43, the PC's clock), each task's time doubled by the other's requests. Its
  results are kept apart and not in `bench.db`. Of its 117 finished tasks, 116 passed; the failure was rle, in one
  E3 run, with tests that failed.

<a id="appendix-v"></a>

## Appendix V. The prompt read: experts left to the CPU, and Qwen4's BF16 products

**Builds to reproduce:** "after" is `b96f8340`, "before" its parent's engine (`bd3cb462`, the same `src/`), both MMQ
builds, configured as [bench/2gb/i3/build.sh](../bench/2gb/i3/build.sh) does
(`~/2gbvram/i3/build` and `~/2gbvram/ag/build`). Scripts in [bench/2gb/i3/](../bench/2gb/i3/):
`i3prof.sh` and `kgroup.py` (the profile), `i3vars.sh` and `i3var.sh` (the variants, suite `i3-var`), `i3all.sh` and
`i3long.sh` (the long prompts, suite `i3-long`), `i3plong.sh` (the 2,541-token prompt, suite `i3-plong`), `gate.sh`
(the quality gate, suite `i3-gate`), `kl.sh` with `llrefub.cpp`, `klpos.cpp` and `klsum.py` (the distance from
llama.cpp) and `i3_record.py` (the logs into `bench.db`). 22 December (the ML350's clock): the variants 08:28–09:42,
the long prompts 09:44–18:03, the gate 18:04–18:14; 23 December: the distance from llama.cpp, until 09:03, and the
2,541-token prompt, 09:03–09:11.

The prompts: M5's three long ones ([Appendix N](#appendix-n); a password a tenth of the way into 31,960, 63,960 and
119,960 tokens of the engine's source, asked for at the end) and the first 4,096 tokens of the shortest (`p4k.ids`, no
question). The models run with the card's own settings, their draft on, `--max-context 131072`; Qwen3.6 with
`--dense-type q5_k`.

### Where a 4,096-token read went, before

`nsys` on the "before" build, Qwen4, 52.1 s of the card's kernels and copies:

| What | Time |
|---|---:|
| Copies from RAM to the card (experts, and the attention caches' cells) | 20.5 s |
| `mul_mat_q`: the experts' and the dense layers' products, llama.cpp's MMQ | 24.8 s |
| `gemv_bf16`: the n-gram layer's key and value matrices, 2,048 × 8,192 and 2,048 × 2,048 | 8.7 s |
| `qsa_gather`: the cells the indexer picks | 7.2 s |
| `attn_value_t`, `gdn_state_cols`, `attn_score` | 2.7, 1.2, 1.1 s |

(The copies overlap the kernels, so the rows add up to more than the total.)

### What each change is worth (one run each, 1 token out, `--max-context 32768`)

Qwen4 on the 4,096-token prompt:

| Build and flags | Prompt read, tok/s | Peak VRAM |
|---|---:|---:|
| before | 61.3 | 1,950 MiB |
| the BF16 product alone | 68.8 | 1,950 MiB |
| the BF16 product, batches of 192 | 76.9 | 1,980 MiB |
| the BF16 product, no copying ahead, CPU share 0.65 (**the default until 29 December**) | **99.5** | 1,950 MiB |
| … CPU share 0.5 / 0.6 / 0.7 / 0.8 / 1 | 87.2 / 94.7 / 102.9 / 94.6 / 61.4 | 1,950 MiB |
| … batches of 192 | 108.5 | 1,980 MiB |
| … batches of 256 | out of VRAM | |

- **Most of the gain is the CPU's:** 68.8 → 99.5 tok/s; the BF16 product adds 61.3 → 68.8.
- **The CPU's share stays 0.65.** 0.7 read 3% faster here and 2% on 31,960 tokens (71.8 against 70.1), one run each;
  the share decides the rounding of every prompt read ([Appendix M](#appendix-m)), so it does not move for that.
- **Batches of 192 stay out:** 9% faster, with 12 MiB of the card left.
- **Qwen3.6 UD-Q4_K_M:** 115.2 → 202.7 tok/s on 4,096 tokens and 95.3 → 150.2 on 31,960, from the CPU's share alone
  (it has no BF16 product of this size).

### The long prompts (suite i3-long; 64 tokens after each prompt)

| Model, prompt | Build | Prompt read, tok/s, each run | Mean | Time | Peak VRAM | RSS, most |
|---|---|---|---:|---:|---:|---:|
| Qwen4, 4,096 | before | 60.8 / 61.0 / 61.0 | 60.9 | 1.1 min | 1,952 MiB | 22,556 MiB |
| | after | 99.3 / 98.7 / 99.0 | **99.0** | 0.7 min | 1,954 MiB | 22,437 MiB |
| Qwen4, 31,960 | before | 47.6 / 47.6 / 47.6 | 47.6 | 11.2 min | 1,956 MiB | 28,302 MiB |
| | after | 70.2 / 70.2 / 70.1 | **70.2** | 7.6 min | 1,954 MiB | 27,256 MiB |
| Qwen4, 63,960 | before | 42.9 (1 run) | 42.9 | 24.8 min | 1,958 MiB | 31,770 MiB |
| | after | 60.4 / 60.5 / 60.5 | **60.5** | 17.6 min | 1,954 MiB | 29,727 MiB |
| Qwen4, 119,960 | before | 36.8 (1 run) | 36.8 | 54.3 min | 1,958 MiB | 33,224 MiB |
| | after | 49.0 / 49.0 / 49.0 | **49.0** | 40.8 min | 1,954 MiB | 31,181 MiB |
| Qwen3.6, 4,096 | before | 116.5 / 116.3 / 116.5 | 116.4 | 0.6 min | 1,976 MiB | 21,433 MiB |
| | after | 175.5 / 203.7 / 203.6 | **194.3** | 0.4 min | 1,976 MiB | 21,414 MiB |
| Qwen3.6, 31,960 | before | 95.4 / 95.2 / 95.2 | 95.3 | 5.6 min | 1,978 MiB | 21,947 MiB |
| | after | 149.7 / 149.6 / 149.7 | **149.7** | 3.6 min | 1,976 MiB | 21,703 MiB |
| Qwen3.6, 63,960 | before | 80.2 (1 run) | 80.2 | 13.3 min | 1,978 MiB | 22,228 MiB |
| | after | 115.2 / 115.3 / 115.2 | **115.2** | 9.3 min | 1,976 MiB | 21,728 MiB |
| Qwen3.6, 119,960 | before | 63.0 (1 run) | 63.0 | 31.7 min | 1,978 MiB | 22,704 MiB |
| | after | 82.4 / 82.6 / 82.6 | **82.5** | 24.2 min | 1,976 MiB | 21,756 MiB |

- **"Before" has one run at 63,960 and 119,960 tokens, not three,** to save the box three hours. M6's three runs of
  the same prompts read Qwen4's at 42.9 and 36.7 tok/s ([Appendix R](#appendix-r)), and no test's three runs here are
  more than 0.6% apart but the next one's.
- **Qwen3.6's first 4,096-token run after the change (175.5) came after five hours of Qwen4 alone,** so probably with
  the model's file out of the page cache. The other two are 203.7 and 203.6; the mean keeps all three.
- **The password** came out of all 28 runs that ask for it, and the runs of a test gave the same tokens.
- **Decode after the prompt cannot be compared here.** The answer ends after about ten tokens and the rest of the 64 are
  forced, so the two builds go on with different text and the draft's hits with it: Qwen4 decoded 14.1–20.0 tok/s
  after the change and 13.5–20.2 before, Qwen3.6 6.2–25.8 and 6.8–25.5. The change touches prompt batches only.

### plong, the 2,541-token prompt of the earlier appendixes (suite i3-plong)

64 tokens after it; the prompt's tokens differ between the models' templates (Qwen4's 2,538). "Before" for Qwen3.6 is
[Appendix L](#appendix-l)'s three runs; Qwen4's "before" was run beside "after", with the draft on.

| Model | Prompt read before, tok/s | After, each run | Mean | Decode before → after | Peak VRAM |
|---|---:|---|---:|---|---:|
| Qwen3.6 UD-Q2_K_XL | 148.7 | 227.3 / 226.0 / 228.6 | **227.3** (×1.53) | 37.0 → 40.3 | 1,956 MiB |
| Qwen3.6 UD-Q4_K_M, q5_k | 116.7 | 205.3 / 206.5 / 205.6 | **205.8** (×1.76) | 30.5 → 30.6 | 1,960 MiB |
| Qwen4 UD-IQ2_XS | 71.0 (71.0 / 71.0 / 71.0) | 122.4 / 122.4 / 122.5 | **122.4** (×1.72) | 19.0 → 18.7 | 1,952 MiB |

- **llama.cpp reads it at 79.2 tok/s** (UD-Q2_K_XL, [Appendix D](#appendix-d)): the engine is now 2.9× faster.
- **The decode moved only with the draft's hits,** as the prompt's other rounding words the answers differently: with
  UD-Q2_K_XL 29 of 33 guesses were right, 27 of 35 before.
- **A fourth run stands in for the first of UD-Q4_K_M and of Qwen4 after the change,** which read the prompt at
  41.8 and 92.7 tok/s: other models' files had pushed theirs out of the page cache, and the 16-token warm-up does
  not bring back the experts a long prompt needs. Both are in `bench.db` as run 1. The first long prompt after a
  switch of model costs this.

### The quality gate, and the rounding

The gate, 22 prompts and three attempts each as in [Appendix U](#appendix-u): **21/22, `summary_moe` missed as
before**, in 606 s. The answers to `code_palindrome`, `instruction_words` and `summary_moe` are worded differently from
the "before" build's. p1–p3's 128 tokens are the same in both builds (prompts under 32 tokens take neither path).

### Against llama.cpp, position by position

`kl.sh`: the text is `p4k.ids`, source code; the engine reads all but the last 1,024 tokens as a prompt and is fed those
one at a time. The reference is llama.cpp on the CPU as in [Appendix N](#appendix-n), run twice, in micro-batches of
512 and of 64 tokens: nothing but its rounding differs between the two. The last column is how much larger the mean is
than llama.cpp's distance from itself, with a 95% interval (a bootstrap over blocks of 32 positions). 1,025 positions
each.

| Pair | KL mean / median / largest | Over 1 nat | Same likeliest token | Perplexity | More than llama.cpp's own |
|---|---|---:|---:|---|---|
| **Positions 3,071–4,095, with the indexer** | | | | | |
| llama.cpp, 512 against 64 | 0.207 / 0.0072 / 12.8 | 37 | 90.7% | 6.58 → 5.88 | |
| llama.cpp 512 against before | 0.264 / 0.0097 / 17.0 | 49 | 90.0% | 6.58 → 6.96 | +0.057 (−0.012 to +0.133) |
| llama.cpp 512 against after | 0.280 / 0.0096 / 17.1 | 50 | 89.5% | 6.58 → 6.36 | +0.073 (−0.006 to +0.151) |
| llama.cpp 64 against before | 0.261 / 0.0101 / 17.0 | 47 | 90.0% | 5.88 → 6.96 | +0.053 (−0.018 to +0.120) |
| llama.cpp 64 against after | 0.242 / 0.0091 / 17.1 | 46 | 90.1% | 5.88 → 6.36 | +0.035 (−0.036 to +0.097) |
| before against after | 0.170 / 0.0061 / 15.9 | 33 | 93.7% | 6.96 → 6.36 | −0.037 (−0.076 to −0.001) |
| **Positions 1,023–2,047, the attention dense** | | | | | |
| llama.cpp, 512 against 64 | 0.442 / 0.0175 / 17.0 | 90 | 86.0% | 16.75 → 13.78 | |
| llama.cpp 512 against before | 0.610 / 0.0306 / 16.4 | 137 | 82.1% | 16.75 → 16.44 | +0.168 (+0.093 to +0.249) |
| llama.cpp 512 against after | 0.572 / 0.0271 / 15.1 | 135 | 82.3% | 16.75 → 16.11 | +0.130 (+0.040 to +0.217) |
| llama.cpp 64 against before | 0.566 / 0.0283 / 16.8 | 132 | 83.2% | 13.78 → 16.44 | +0.124 (+0.037 to +0.225) |
| llama.cpp 64 against after | 0.582 / 0.0243 / 15.5 | 124 | 83.3% | 13.78 → 16.11 | +0.140 (+0.049 to +0.235) |
| before against after | 0.402 / 0.0147 / 19.0 | 85 | 86.5% | 16.44 → 16.11 | −0.040 (−0.126 to +0.038) |

- **The change did not move the engine away from llama.cpp:** "after" is as far from it as "before" in both spans.
- **Most of the distance is rounding.** With another micro-batch size and nothing else changed, llama.cpp gives another
  likeliest token at 9–14% of the positions, and another perplexity. A few dozen positions make up most of each mean
  (50 of 1,025 make 79% of it with the indexer, "after"); in half of those one side's likeliest token is the end of
  the text, and either side may be the one that is wrong.
- **Some of it is not rounding:** in the dense span the engine is further from llama.cpp than llama.cpp is from itself,
  by 0.12–0.17, and no interval includes zero. With the indexer the excess is 0.04–0.07 and every interval includes it.
  One lasting difference is known, llama.cpp's coarser quantization in the hyper-connections' gate
  ([Appendix N](#appendix-n)); whether it explains this is not measured. Perplexity shows no loss: three of the
  engine's four lie between llama.cpp's two, the fourth ("before", 6.96) above them.

### The same code as plain text: the distances above come from the chat wrapper

The text above starts with `<|im_start|>user`, so all of it is a user's turn, which a chat model is not trained to
predict: the end of the text was one side's likeliest token at 8–22% of the positions. The first version of this page
took the distances for the 2-bit file's sensitivity to rounding. That was wrong. UD-Q4_K_M is no steadier on that text:
llama.cpp is 0.62 from itself in the dense span and 0.30 with the indexer, and the engine is not measurably further from
it (0.68–0.73 and 0.31–0.32, every interval of the difference includes zero). Without the wrapper's three tokens both
files are steady.

23 December, 10:40–11:37, scripts in [bench/2gb/review/kl4/](../bench/2gb/review/kl4/): `kl4.sh` (UD-Q4_K_M on the text
above), `raw.sh` (llama.cpp against itself without the wrapper) and `plain.sh` (this table: positions 1,023–4,095, the
engine at `1f9281f9`). The card needs `--dense-type q5_k` for UD-Q4_K_M, so llama.cpp runs that file with the same
matrices in the same Q5_K, made by the engine's own quantizer (`q4parts.py`):

| File | KL, llama.cpp 512 against 64 | KL, llama.cpp 512 against the engine | Same likeliest token: llama.cpp's own / the engine | Perplexity, llama.cpp → engine | More than llama.cpp's own |
|---|---:|---:|---|---|---|
| UD-IQ2_XS | 0.0061 | 0.0089 | 97.9% / 97.8% | 1.859 → 1.857 | +0.0028 (+0.0019 to +0.0038) |
| UD-Q4_K_M | 0.0094 | 0.0104 | 97.4% / 97.4% | 1.873 → 1.875 | +0.0010 (+0.0001 to +0.0020) |

- **The engine runs Qwen4 as llama.cpp does:** what is left beyond llama.cpp's own rounding is 0.001–0.003, and the
  perplexities agree within 0.2%.
- **The 2-bit file's rest is larger,** which fits llama.cpp's coarser product in the hyper-connections' gate
  ([Appendix N](#appendix-n)): its matrices are Q6_K there and Q8_0 in UD-Q4_K_M. That was not tested by itself.

<a id="appendix-w"></a>

## Appendix W. The review of 23 December: llama.cpp's own draft, the CPU alone, and the head ring

**Builds to reproduce:** llama.cpp `3cf0325`, the CUDA build of [Appendix C](#appendix-c), and its
`examples/speculative-simple` compiled against it (the command is in `llspec/ll.sh`); the engine at `1f9281f9`
("after"; `~/2gbvram/rf/build`) and at its parent `b96f8340` ("before"; `~/2gbvram/i3/build`), both MMQ builds. Scripts in [bench/2gb/review/](../bench/2gb/review/): `llspec/llall.sh` (suite `review-llspec`), `cpuonly.sh`
(`review-cpuonly`), `review_record.py` (both into `bench.db`), `ringhist.py` and `ringcheck.sh` (the head ring, suite
`ring-fix`), and `gate_build.sh rf` in [bench/2gb/bench/](../bench/2gb/bench/) (the quality gate, suite `rf-gate`). 23
December (the ML350's clock), 08:45–09:58.

### llama.cpp with its MTP draft, and without the card

Every comparison with llama.cpp before this one set the engine **with** its draft against llama.cpp **without** one.
llama.cpp `3cf0325` can run Qwen3.6's MTP block too (`--spec-type draft-mtp`). Qwen3.6 UD-Q2_K_XL, `-ngl 99 -ot exps=CPU
-otd exps=CPU -ub 128 -fa on -t 10`, greedy, 128 tokens, 3 runs, each its own process:

| Prompt | llama.cpp with its draft, tok/s | Mean | Guesses right | The engine with its draft ([Appendix L](#appendix-l)) | Ratio |
|---|---|---:|---:|---:|---:|
| p1 | 19.34 / 19.25 / 19.09 | **19.2** | 23 of 27 | 41.9 | 2.2× |
| p2 | 20.22 / 20.74 / 20.17 | **20.4** | 64 of 65 | 46.6 | 2.3× |
| p3 | 20.16 / 19.73 / 19.42 | **19.8** | 62 of 68 | 45.1 | 2.3× |

- **It guesses one token a step,** as the engine does (`--window 2`), and takes 1,960 MiB of the card. Two or three
  guesses a step do not fit.
- **The draft gives llama.cpp 25–32%** over its 15.4 tok/s, and the engine 31–46% over its 32.0.
- **Without a draft on either side** the engine is 2.1× faster (32.0–32.2 against 15.4 tok/s).
- **With the card hidden** llama.cpp decodes at 12.9 tok/s and reads 512 tokens at 43.1 (one process, three
  repetitions). The card gives llama.cpp 1.2× in decode; the engine makes it 2.5×, before any draft.
- **Qwen4 with the card hidden** (27 December, `cpuonly-q4.sh`, suite `cpuonly-q4`: UD-IQ2_XS, `-ngl 0 -t 10 -fa on`, 3 runs,
  each its own process): llama.cpp decodes at 10.07 / 10.13 / 10.10 tok/s, mean **10.1**. It reads 512 tokens at 35.49 / 35.57 /
  35.59, mean **35.6**, and 4,096 tokens at 33.41 / 33.38 / 33.43, mean **33.4**. On the card the engine decodes at 19.2
  without its draft and 21.2–23.7 with it.
- **llama.cpp was not measured on the long prompts.** Its attention caches do not fit on the card there; `-nkvo` would
  keep them in RAM.

### The head ring kept its tokens from one request to the next

The ring's rows ([Appendix S](#appendix-s)) are computed by the card, the others by the CPU, and the two round
differently. Nothing started the ring again when a request ended, so the tokens of earlier chats decided which logits
came from where. `ringhist.py`, Qwen4 UD-IQ2_XS with its draft, one engine process: seven requests of 64 tokens, an
unrelated prompt of 1,500 tokens, and the same seven again.

| Request | Before: the same tokens | Logits that differ | After | `--head-ring 0` (before) |
|---|---:|---:|---|---|
| p1, greedy | **10 of 62** | 9 of 10 | 64 of 64, no logit differs | 64 of 64, none |
| p2, greedy | 64 of 64 | 15 of 64 | 64 of 64, none | 64 of 64, none |
| p3, greedy | 64 of 64 | 32 of 64 | 64 of 64, none | 64 of 64, none |
| p3, sampled, seed 1 | 64 of 64 | 27 of 64 | 64 of 64, none | 64 of 64, none |
| p3, sampled, seed 2 | **27 of 64** | 7 of 27 | 64 of 64, none | 64 of 64, none |
| p3, sampled, seed 3 | 64 of 64 | 16 of 64 | 64 of 64, none | 64 of 64, none |
| p3, sampled, seed 4 | 64 of 64 | 10 of 64 | 64 of 64, none | 64 of 64, none |

(The logits compared are the chosen tokens' log-probabilities, up to where the answers part; they differ by 0.03 at
most.)

- **p1's two answers were both right and worded differently:** at the 11th token the two likeliest were 0.02 apart in
  log-probability the first time, and 0.05 the other way round the second.
- **It shows in the gates of section 4.19:** in both of 21 December the three greedy attempts at two prompts
  (`code_palindrome` and `lang_russian`) were not worded alike, with the same verdict each time. Qwen3.6's always were.
- **A request now starts the ring from its own tokens:** none for a new chat, or the ones it goes on from
  (`Engine::head_context()`, [src/fourgbvram/head_ring.hpp](../src/fourgbvram/head_ring.hpp)). Only the rows that change
  go to the card, 3.4 MB at most.
- **One request a process is as it was:** p1–p3, c1 and s1 give the same 64 tokens and the same five likeliest tokens
  with the same probabilities before and after, at every step.
- **It is as fast:** p1 / p2 / p3 / c3 decode at 20.9 / 23.3 / 21.8 / 19.2 tok/s after the change and 21.0 / 23.3 / 22.0 /
  19.3 before (3 runs each, 128 tokens, interleaved). The first round, which another job on the machine broke into, was
  0.8–2% slower after; the other two are within 0.5%.
- **The quality gate gives 21/22 as before,** `summary_moe` missed (suite `rf-gate`, 625 s). The three attempts now give
  the same answer at all 22 prompts.
- **It is tested without a card:** `fourgbvram_head_ring_test` sends 2,000 requests through one ring and checks at every
  call that it holds what a ring that had only that request would.
- **It concerned Qwen4 with its draft on a small card,** which alone has the ring: the server runs behind section 4.19
  and [Appendix U](#appendix-u), where every chat followed others. Qwen3.6 has its whole head on the card.

<a id="appendix-x"></a>

## Appendix X. Decode with a long context: where the newest rows were, the bus, and the kernels

**Builds to reproduce:** "after" is the commit that adds this appendix, "before" its parent `87a82fbb`, whose engine is
`1f9281f9`'s (`~/2gbvram/rf/build`), both MMQ builds, configured as [bench/2gb/i4/build.sh](../bench/2gb/i4/build.sh) does.
The commit has two builds on the machine. `~/2gbvram/i4r/build` is its code. `~/2gbvram/i4/build` is the same without the last
change, to the head ring of Qwen4's draft, which came in the evening; it measured what does not have that ring. Scripts in
[bench/2gb/i4/](../bench/2gb/i4/): `i4a.sh` and `i4b.sh` (with `i4/build`: Qwen3.6, the new text, p2 without the draft, the
profiles, the benches and Qwen3.6's gate), `i4c.sh` (`i4r/build`: the tests and the same answers) and `i4d.sh` (`i4r/build`:
Qwen4 with its draft, decode without the draft, the other Qwen4 files and the whole prompts); suites `i4`, `i4-turn`,
`i4-short`, `i4-plain`, `i4-long` and `i4-others`. They use `sess.py` (the runs from saved sessions), `same.py`, `turns.py`,
`busy.py` and `skip.py` (does an answer depend on anything but its request), `sesscmp.py` and `own.py` (is a prompt read as before),
`prof.py`, `line.py` and `pieces.py` (the profiles), and `i4_tables.py` (the tables below, from `bench.db`). From 14:42 on 23
December to 06:37 on the 24th (the ML350's clock).

**How decode at depth was measured.** The prompts are M7's a32000, a64000 and a120000 ([Appendix A](#appendix-a)). Each was read
once and saved to a file (`SAVE`), and every run below is a process of its own that brings the session back in 0.4–6 seconds
(`RESTORE`) and decodes 128 tokens, greedy, with `--max-context 131072`; the two builds take turns. A restored session gives
the tokens that the engine gave when it had read the prompt itself, 128 of 128, but for Qwen3.6 with its draft at 119,960
tokens, whose answer followed the clock before this change and moved with it (below).

### Decode after a long prompt (suite i4; 128 tokens, tok/s)

| Model, tokens in the context | Draft | Before, each run | Mean | After, each run | Mean | | Guesses right, after | Peak VRAM, before → after |
|---|---|---|---:|---|---:|---:|---:|---|
| Qwen4, 31,960 | yes | 17.0 / 17.6 / 17.6 | 17.4 | 19.5 / 19.4 / 19.5 | **19.5** | 1.12× | 49 of 65 | 1,950 → 1,960 MiB |
| Qwen4, 31,960 | no | 14.1 / 13.7 / 13.7 | 13.8 | 14.8 / 17.1 / 16.9 | **16.3** | 1.18× | – | 1,950 → 1,942 MiB |
| Qwen4, 63,960 | yes | 16.3 / 16.3 / 16.4 | 16.3 | 19.7 / 19.7 / 19.7 | **19.7** | 1.21× | 54 of 65 | 1,950 → 1,960 MiB |
| Qwen4, 63,960 | no | 12.9 / 12.9 / 12.9 | 12.9 | 16.3 / 16.2 / 14.8 | **15.8** | 1.22× | – | 1,950 → 1,942 MiB |
| Qwen4, 119,960 | yes | 15.0 / 15.0 / 15.0 | 15.0 | 19.5 / 19.5 / 19.6 | **19.5** | 1.30× | 56 of 64 | 1,950 → 1,960 MiB |
| Qwen4, 119,960 | no | 11.9 / 11.8 / 13.0 | 12.2 | 14.3 / 14.2 / 15.6 | **14.7** | 1.20× | – | 1,950 → 1,942 MiB |
| Qwen3.6, 31,960 | yes | 16.6 / 17.0 / 17.4 | 17.0 | 28.0 / 27.9 / 27.8 | **27.9** | 1.64× | 64 of 64 | 1,974 → 1,958 MiB |
| Qwen3.6, 31,960 | no | 14.6 / 15.0 / 15.2 | 14.9 | 18.4 / 18.2 / 18.4 | **18.3** | 1.23× | – | 1,892 → 1,844 MiB |
| Qwen3.6, 63,960 | yes | 10.9 / 11.0 / 11.0 | 11.0 | 16.9 / 16.9 / 17.0 | **16.9** | 1.54× | 56 of 64 | 1,974 → 1,958 MiB |
| Qwen3.6, 63,960 | no | 10.0 / 9.8 / 9.7 | 9.8 | 14.2 / 14.6 / 14.6 | **14.5** | 1.47× | – | 1,892 → 1,844 MiB |
| Qwen3.6, 119,960 | yes | 7.2 / 7.2 / 7.2 | 7.2 | 9.7 / 10.1 / 10.1 | **10.0** | 1.38× | 54 of 72 | 1,974 → 1,958 MiB |
| Qwen3.6, 119,960 | no | 6.2 / 6.2 / 6.2 | 6.2 | 7.9 / 7.7 / 7.9 | **7.8** | 1.25× | – | 1,892 → 1,844 MiB |

- **A fourth run stands in for three others here and below** that found the model's file partly out of the page cache, as
  another job on the machine had filled it: Qwen3.6 "before" at 63,960 tokens (6.5 tok/s), and its new text "after" at
  31,960 (87.4) and at 63,960 (16.2). The first round of Qwen4's short prompts, both builds, is replaced as well: it was
  the first after a switch of model and read the file from the disk. All of them are in `bench.db`. From 17:00 on each run
  also records what it read from the disk (`disk_mib`), and from 21:00 on how many CPU threads other programs kept busy
  meanwhile (`others`). Eight runs of the evening count for nothing (suite `i4-loops`): a load test of ours had been stopped
  and its 20 loops had not, and Qwen4 decoded at 7 tok/s beside them.
- **Without the draft Qwen4's runs scatter by up to 15%, before and after,** with the same tokens. A process keeps the speed it
  starts with, and nothing else on the machine explains it. The card's part of a token is the same in all of them; the CPU's takes
  16–18 ms in the fast ones and 24–27 in the slow ones, all of the difference in the experts' first products. With the draft
  a slow run is rare. Qwen3.6 without its draft has the two speeds too (18 and 20 tok/s at 31,960). They are not this change's.
  The cause was found during the night (suite `i4-spin` is from that search): the ten threads read a token's input row from one
copy, which in some processes keeps leaving their caches. [Appendix Y](#appendix-y) mends that.

### The newest rows were in RAM

`--kv-resident 4096` (the small card's default since M5) keeps the last 4,096 positions of the attention caches on the card in
a ring, and all of them in RAM. In q8_0 the ring is 47 MiB for Qwen3.6's ten attention layers and its draft's. The engine
reserved four arrays a layer (keys, values and the scales of each), 44 in all, each in whole pages of 2 MiB: 88 MiB. And
where the caches would leave less than 256 MiB of the card free, which is what a larger card's expert cache needs, it backed
them with RAM. The runs' own records (`dump_kv_vram_mib` and `dump_kv_host_mib` in `bench.db`) say how much:

| Model, with its draft | In RAM before | After |
|---|---:|---:|
| Qwen3.6 UD-Q2_K_XL | 0 of 88 MiB | 0 of 48 |
| Qwen3.6 UD-Q4_K_M, q5_k | 78 of 88 MiB (80 with a context of 131,072) | 0 of 48 |
| Qwen4 UD-IQ2_XS | 88 of 88 MiB | 0 of 48 |

- **In earlier reports too:** UD-Q4_K_M and UD-Q3_K_M with the draft had 44 of 48 MiB in RAM in M4's runs, and Qwen4 all of
  its caches from M5's first run on. Without the draft Qwen3.6's were on the card.
- **What it cost:** the card's threads fetch such rows over the bus as they ask for them. In Qwen3.6's profile below, the
  4,096 rows of the ring took 2.90 ms of a layer's attention for a window of two tokens (1.72 for one token), where a
  chunk of 4,096 older rows, copied to the card first, took 0.54 (0.31). They now take 0.34 ms (0.20).
- **Now** the ring is one reservation for all the layers, mapped whole down to 24 MiB of free VRAM, which is what a prompt's
  products need at their first launch. If a part of it still has to be in RAM, a line on stderr says so.

The room, on a card under 3 GiB:

- **No recorded launches** (CUDA graphs, upstream's default). They took 56 MiB beside Qwen3.6, and decode is as fast or
  faster without them (128 tokens; UD-Q4_K_M two runs each, UD-Q2_K_XL one; Qwen4 with its draft had none since section
  4.18):

  | Model, p1 / p2 / p3 | With them, tok/s | Without | Peak VRAM |
  |---|---|---|---|
  | Qwen3.6 UD-Q4_K_M | 42.3 / 46.2 / 43.7 | 42.4 / 46.6 / 44.3 | 1,958 → 1,902 MiB |
  | Qwen3.6 UD-Q2_K_XL | 40.4 / 46.5 / 43.4 | 42.0 / 46.4 / 44.9 | 1,954 → 1,898 MiB |

- **Less scratch for the scores** (`score_`): 24 MiB for Qwen4 in place of 64. It had been sized for the whole context, which
  no launch reads at once when there is a ring; every product keeps the room it used.

### Where a token's time went

`nsys`, 65 tokens less 1, a window's two tokens together (`STRATA_WAY=whole`), ms of the card and of the bus a generated token
(the two overlap; one profile each):

| A token, at 119,960 | Qwen3.6, before → after | Qwen4, before → after |
|---|---|---|
| The attention's scores (`attn_score_*`), ms | 29.3 → 28.3 | 0.5 → 0.5 |
| Their softmax, ms | 6.1 → 6.8 | 0.2 → 0.1 |
| Its last step, the weighted values (`attn_value_*`), ms | 69.3 → 24.8 | 1.2 → 0.4 |
| The indexer's scores and the rows it picks (`qsa_*`), ms | – | 21.1 → 6.5 |
| Copies to the card, ms | 93.3 → 82.8 | 1.9 → 8.6 |
| Copies to the card, MB | 831.9 → 862.6 | 24.0 → 88.1 |

- **The attention's last step** sums each head's 256 values of every row by the row's weight. A group of 32 threads took 32 of
  the values and read the row's weights for them, every thread the same ones, and this card waited for those reads. In
  `attn_value_wide_kernel` the group takes 128 values, and each thread reads one of the weights and passes it on. The sums
  are made in the same order, so their bits are the same. A chunk's 4,096 rows take this step 135 µs instead of 349 for a
  window of two tokens, and 71 instead of 200 for one.
- **The queue** (`ColdFeed`, [src/fourgbvram/cold_feed.hpp](../src/fourgbvram/cold_feed.hpp)) copies the rows before the ring in
  chunks of 4,096 to nine buffers, in the order the layers will ask for them: seven in the 32 MiB where a prompt's experts
  are staged, which decoding does not use, and the two there were. A layer's attention with Qwen3.6 took 17.6 ms and 9.7 after, with
  0.2 and 2.9 ms of copying in the 5.0 ms between two layers' attention.
- **The queue needs the faster kernel:** copying ahead alone made Qwen3.6 slower, as the card's kernels were the limit then.
  Decode at 119,960 tokens on the way (one run each):

  | Step | Decode, tok/s |
  |---|---:|
  | before | 7.4 |
  | the kernel for the last step | 8.5 |
  | the newest rows on the card, and the queue | 10.5 |

- **What is left is mostly the bus:** a step of Qwen3.6 and its draft reads 1.4 GB of older rows, about 135 ms at the bus's 10.4
  GB/s, and gives 1.7 tokens. The CPU is idle during the attention and could take a part of those rows; that was not tried.

The kernels by themselves (the tests' `--bench`, the card warm):

| | Before, µs | After, µs |
|---|---:|---:|
| The attention over 4,096 rows, 1 token | 304 | 171 |
| … 2 tokens, a window | 529 | 309 |
| The indexer's scores, 30,000 keys in RAM, 1 token | 1,377 | 1,321 |
| … 2 tokens | 2,770 | 1,342 |
| … 16 tokens | 22,156 | 3,322 |
| … the keys on the card, 1 token | 371 | 195 |
| … 2 tokens | 739 | 326 |
| … 16 tokens | 6,035 | 2,971 |

### Qwen4: the indexer's keys, and the draft block

- **`qsa_score`** compares a token's query with one key for every four positions, 30,000 keys and 15 MB a layer at 119,960
  tokens, which are in RAM past about 24,000 positions (M5). It read all of them for each query. It now takes up to 16
  queries a read. For decoding, the keys of the next attention layer are copied to the staging buffer while the layers
  before it run (`STRATA_QSA_AHEAD=0` turns that off).
- **The draft block** ran its whole attention, with an indexer of its own, for every token the model reads, of a prompt or of an
  answer, to have the token's rows in its caches. Only a guess needs that attention's result. The other tokens' rows are now
  stored without it. This and the shared reads of the keys are why Qwen4 reads prompts faster (below).

### The same answer whatever came before

Which rows a token reads from RAM and which from the ring decides where its sums are split, and so their last bits. The split
was taken from the last position of a call: for a window's first token it was one row further than for the same token by
itself. Whether a window goes through the layers whole or in two halves follows the clock (`pick_way()`), so Qwen3.6's greedy
answers past 100,000 tokens did too. `kv_split()` now makes it a function of the token's own position, in steps of 64 rows, so
that a window's two tokens share one read. This changed Qwen3.6's tokens at 119,960, from the third on; at 31,960 and 63,960,
and for Qwen4 at all three, the 128 tokens are the old build's. **A prompt is read as before:** `sesscmp.py` compares the
attention rows of Qwen3.6's saved sessions, those with the draft (read by the build before) and those without it (read by this
one). They are the same bits but for rows that went through the layers in groups of fewer than 32 tokens, to which the split
applies: the last one at 31,960, and the last 24 at 119,960.
When this build reads the prompt itself, its answer at 119,960 with the draft is the one without it, 256 of 256 tokens
(`own.py`).

**The head ring took guesses too early.** `turns.py` found one more way in which Qwen4's answers followed the clock: when a
long chat came back, the last digits of 4 of 40 probabilities were not those of a run that another job had slowed down. The
engine guesses while its own times say that a guess pays, so a slow machine guesses at other places. A guess is the draft
block's, which is always a token whose row of the head is on the card, or, where the context repeats itself, the token that
followed the last time, whose row may have left the card since ([Appendix S](#appendix-s)). Such a guess had its row moved to
the card ahead of the whole window, so the token before it saw the card's logit for it where it was guessed and the CPU's where
it was not, and the two round differently; the row of a wrong guess stayed. It had been so since M7. **A guess now joins the
ring just ahead of its own logits, and leaves it if it was wrong,** so that a token's logits are those it gets by itself.
`STRATA_GUESS_SKIP=N` (for measuring) leaves every Nth round without a guess, and `same.py` and `turns.py` now ask with it too.
After the prompt of 119,960 tokens and 240 more, 40 tokens against those with a guess in every round:

| Rounds without a guess | Probabilities that differ, of 40, without the change | With it |
|---|---|---|
| every one | 6 / 6 / 6 | 0 / 0 / 0 |
| every other | 3 / 3 / 5 | 0 / 0 / 0 |
| every third | 6 / 6 / 4 | 0 / 0 / 0 |

(The three numbers: before the chat is parked, and after its first and its second return.) Nothing but Qwen4 with its draft has
the ring.

- **`same.py`:** 64 greedy tokens, each with its five likeliest and their probabilities, after each of the three prompts:
  with a window whole, in halves and as timed, with nothing copied ahead, with no guess, and with none in every third round;
  each before and after another request of 1,500 tokens. For both models all twelve answers are the same to the last digit,
  at all three lengths.
- **`turns.py`:** seven turns of a chat that starts from the prompt of 119,960 tokens, or of 31,960: it goes on with 300 new
  tokens and with 9, is cut back into the prompt and goes on differently, is taken up again where it was cut, makes room for a
  short chat of 600 tokens (parked in RAM, `--conversation-cache-mib`), and comes back. Every turn's tokens and
  probabilities are the same in five settings, for both models: a window as timed, in halves and whole, with nothing copied
  ahead, and with guesses in every other round only. At 31,960 tokens the long chat was also read again from its first token,
  with what is copied ahead and without: the same.
- **`busy.py`:** p1, p2, p3 and c3 (128 tokens), and 48 tokens after the prompt of 119,960, with nothing else running and beside
  20 threads of other work, which move the engine's guesses to other places. Both models give the same tokens and
  probabilities.

### A chat's next turn (suite i4-turn; 2,049 new tokens of source code after the prompt, tok/s)

| Model, tokens before it | Before, each run | Mean | After, each run | Mean | |
|---|---|---:|---|---:|---:|
| Qwen4, 31,960 | 58.5 / 58.5 / 58.7 | 58.6 | 86.0 / 85.7 / 85.8 | **85.8** | 1.47× |
| Qwen4, 63,960 | 46.8 / 46.7 / 46.7 | 46.7 | 80.3 / 80.4 / 80.5 | **80.4** | 1.72× |
| Qwen4, 119,960 | 34.4 / 34.5 / 34.5 | 34.4 | 72.2 / 72.4 / 72.4 | **72.3** | 2.10× |
| Qwen3.6, 31,960 | 108.2 / 107.8 / 107.4 | 107.8 | 109.6 / 110.2 / 109.5 | **109.8** | 1.02× |
| Qwen3.6, 63,960 | 75.9 / 75.9 / 75.8 | 75.9 | 76.7 / 76.4 / 76.6 | **76.6** | 1.01× |
| Qwen3.6, 119,960 | 48.8 / 48.7 / 48.8 | 48.8 | 49.4 / 49.4 / 49.2 | **49.3** | 1.01× |

### Short prompts and plong (suite i4-short; 128 tokens, 64 after plong)

| Model, prompt | Decode before, each run | Mean | After, each run | Mean | | Prompt read, before → after | Same tokens | Peak VRAM |
|---|---|---:|---|---:|---:|---|---|---|
| Qwen4, p1 | 20.9 / 21.0 / 20.9 | 20.9 | 21.1 / 21.1 / 21.2 | **21.2** | 1.01× | 31.5 → 31.9 | yes | 1,950 → 1,960 MiB |
| Qwen4, p2 | 23.4 / 23.3 / 23.4 | 23.3 | 23.7 / 23.7 / 23.6 | **23.7** | 1.01× | 31.5 → 31.5 | yes | 1,950 → 1,960 MiB |
| Qwen4, p3 | 21.7 / 21.9 / 21.9 | 21.8 | 22.3 / 22.3 / 22.2 | **22.3** | 1.02× | 30.1 → 30.3 | yes | 1,950 → 1,960 MiB |
| Qwen4, c3 | 19.3 / 19.2 / 19.2 | 19.2 | 20.6 / 20.6 / 20.7 | **20.7** | 1.07× | 102.6 → 123.3 | yes | 1,954 → 1,962 MiB |
| Qwen4, plong | 21.2 / 21.4 / 21.3 | 21.3 | 22.8 / 22.8 / 22.8 | **22.8** | 1.07× | 122.5 → 138.1 | yes | 1,952 → 1,964 MiB |
| Qwen3.6 UD-Q4_K_M, p1 | 42.2 / 40.2 / 41.7 | 41.4 | 42.6 / 41.0 / 42.8 | **42.1** | 1.02× | 39.8 → 41.3 | yes | 1,958 → 1,940 MiB |
| Qwen3.6 UD-Q4_K_M, p2 | 45.4 / 45.4 / 45.6 | 45.5 | 47.0 / 47.1 / 47.2 | **47.1** | 1.04× | 40.0 → 42.1 | yes | 1,958 → 1,940 MiB |
| Qwen3.6 UD-Q4_K_M, p3 | 42.3 / 43.6 / 43.5 | 43.1 | 45.0 / 44.9 / 44.8 | **44.9** | 1.04× | 38.2 → 39.4 | yes | 1,958 → 1,940 MiB |
| Qwen3.6 UD-Q4_K_M, plong | 30.2 / 30.5 / 30.5 | 30.4 | 41.3 / 41.5 / 41.4 | **41.4** | 1.36× | 206.1 → 208.3 | yes | 1,960 → 1,942 MiB |
| Qwen3.6 UD-Q2_K_XL, p1 | 40.0 / 41.9 / 40.6 | 40.8 | 42.3 / 42.2 / 43.2 | **42.6** | 1.04× | 42.2 → 40.2 | yes | 1,954 → 1,858 MiB |
| Qwen3.6 UD-Q2_K_XL, p2 | 46.4 / 45.0 / 46.5 | 46.0 | 46.3 / 47.2 / 47.1 | **46.9** | 1.02× | 42.9 → 42.6 | yes | 1,954 → 1,862 MiB |
| Qwen3.6 UD-Q2_K_XL, p3 | 44.8 / 45.0 / 45.0 | 45.0 | 45.6 / 45.1 / 45.0 | **45.2** | 1.01× | 41.3 → 41.8 | yes | 1,954 → 1,858 MiB |
| Qwen3.6 UD-Q2_K_XL, plong | 40.4 / 40.4 / 40.4 | 40.4 | 41.9 / 41.4 / 40.8 | **41.4** | 1.02× | 227.1 → 226.2 | yes | 1,956 → 1,860 MiB |

Without the draft, p2 (suite i4-plain; 128 tokens, tok/s):

| Model | Before, each run | Mean | After, each run | Mean | Same tokens | Peak VRAM, before → after |
|---|---|---:|---|---:|---|---|
| Qwen4 | 18.9 / 18.8 / 18.9 | 18.9 | 19.1 / 19.3 / 19.2 | **19.2** | yes | 1,950 → 1,942 MiB |
| Qwen3.6 UD-Q4_K_M | 30.3 / 30.3 / 30.3 | 30.3 | 30.6 / 30.6 / 30.7 | **30.6** | yes | 1,874 → 1,826 MiB |
| Qwen3.6 UD-Q2_K_XL | 32.1 / 32.0 / 32.0 | 32.0 | 32.0 / 31.7 / 32.0 | **31.9** | yes | 1,792 → 1,744 MiB |

### Whole prompts (suite i4-long; section 4.20's prompts; "before" is [Appendix V](#appendix-v)'s "after")

| Model, prompt | Before, each run | Mean | After, each run | Mean | | Time |
|---|---|---:|---|---:|---:|---|
| Qwen4, 4,096 | 99.3 / 98.7 / 99.0 | 99.0 | 121.6 / 121.4 / 120.0 | **121.0** | 1.22× | 0.7 → 0.6 min |
| Qwen4, 31,960 | 70.2 / 70.2 / 70.1 | 70.2 | 96.6 / 96.6 / 96.6 | **96.6** | 1.38× | 7.6 → 5.5 min |
| Qwen4, 63,960 | 60.4 / 60.5 / 60.5 | 60.5 | 90.8 / 91.6 / 91.6 | **91.3** | 1.51× | 17.6 → 11.7 min |
| Qwen4, 119,960 | 49.0 / 49.0 / 49.0 | 49.0 | 84.9 / 85.1 / 85.2 | **85.1** | 1.74× | 40.8 → 23.5 min |
| Qwen3.6, 4,096 | 175.5 / 203.7 / 203.6 | 194.3 | 208.0 / 206.2 / 206.8 | **207.0** | 1.07× | 0.4 → 0.3 min |
| Qwen3.6, 31,960 | 149.7 / 149.6 / 149.7 | 149.7 | 152.0 / 152.3 / 152.2 | **152.2** | 1.02× | 3.6 → 3.5 min |
| Qwen3.6, 63,960 | 115.2 / 115.3 / 115.2 | 115.2 | 116.6 / 116.8 / 116.9 | **116.8** | 1.01× | 9.3 → 9.1 min |
| Qwen3.6, 119,960 | 82.4 / 82.6 / 82.6 | 82.5 | 83.3 / 83.3 / 83.4 | **83.3** | 1.01× | 24.2 → 24.0 min |

- **Four of the runs "after" are second tries.** Other tests of ours, with the other model, had pushed a part of the model's file
  out of the page cache just before: Qwen4's first two at 4,096 tokens (78.4 and 109.7 tok/s) and its first at 31,960 (87.1), and
  Qwen3.6's first at 4,096 (79.4). `i4/long/log.txt` keeps their lines, `bench.db` only the second tries. Three of the
  table's runs "after" still read 0.7–1.7 GiB from the disk; they are within 1% of the others.
- **The password was found every time** in the prompts of 31,960 tokens and more, by both models.

### The quality gate, the other Qwen4 files, and the tests

- **The gate** ([Appendix U](#appendix-u)'s, suites `i4-gate` and, with the commit's build, `i4r-gate`):
  Qwen4 passes 21 of 22, all but `summary_moe`, and Qwen3.6 UD-Q4_K_M 21 of 22, all but `tool_loop`.
  Both builds gave Qwen4's 66 answers word for word alike.
- **The larger Qwen4 files fill the card further,** so each was loaded, read a prompt and decoded, one run each (p5k is M5's
  5,068-token prompt):

  | File, `--dense-type q5_k` | Prompt | Prompt read, tok/s | Decode, tok/s | Guesses right | Peak VRAM |
  |---|---|---:|---:|---:|---:|
  | UD-Q2_K_XL | p2 | 23.9 | 19.8 | 26 of 35 | 1,886 MiB |
  | UD-Q2_K_XL | p5k | 113.8 | 21.1 | 27 of 36 | 1,888 MiB |
  | UD-Q2_K_XL | plong | 129.4 | 22.7 | 28 of 34 | 1,888 MiB |
  | UD-Q3_K_XL | p2 | 31.5 | 19.8 | 27 of 34 | 1,886 MiB |
  | UD-Q3_K_XL | p5k | 109.3 | 21.4 | 26 of 35 | 1,888 MiB |
  | UD-Q3_K_XL | plong | 124.1 | 24.3 | 28 of 33 | 1,888 MiB |
  | UD-Q4_K_M | p2 | 32.0 | 23.8 | 27 of 33 | 1,896 MiB |
  | UD-Q4_K_M | p5k | 100.3 | 21.7 | 28 of 35 | 1,900 MiB |
  | UD-Q4_K_M | plong | 112.7 | 22.9 | 28 of 34 | 1,900 MiB |

- **Without a card:** `fourgbvram_cold_feed_test` runs the queue against a model of the bus and the buffers: every row a layer
  reads is the right one, and no buffer is filled while it is still read (105 million checks). **With a card:**
  `fourgbvram_pascal_launches_test` and `fourgbvram_attend_test` compare the attention's kernels with the ones they stand in
  for, bit for bit, and the new `fourgbvram_qsa_test` the indexer's with the same work on the host.

<a id="appendix-y"></a>

## Appendix Y. The experts' input row: a copy for each task

**Builds to reproduce:** "before" is `f721f129`, [Appendix X](#appendix-x)'s commit (`~/2gbvram/i4r/build`), "after" the commit
that adds this appendix (`~/2gbvram/rows/build`), both MMQ builds, configured as
[bench/2gb/rows/build.sh](../bench/2gb/rows/build.sh) does. Scripts in [bench/2gb/rows/](../bench/2gb/rows/): `rows.sh` runs all
of them, `unit.sh` (the new unit test on this machine's CPU), `bits.py` (are the two builds' answers the same bits), `rows.py`
(decode at depth, suite `rows`), the short prompts (suite `rows-short2`), item 4's `same.py` and `busy.py`, and the quality gate
(suite `rows-gate`); `rows_tables.py` makes the tables from `bench.db`. 24 December 2026 (the ML350's clock), 10:35–13:12.

### What was slow

In a slow process every task of an expert's first two products (gate and up) takes longer: 75–83 µs instead of 42–47 with Qwen4
at 31,960 tokens, on all ten threads, in all 40 layers, from the first token to the last. The tasks of the third product (down)
take 40–43 µs in both. The weights pass through a core's caches once. A token's input row (2,336 bytes, the token's values in 8
bits) is read again with each of the task's 64 gate rows and 64 up rows, and every thread read it from the same place.

What the search gave (Qwen4 without its draft at 31,960 tokens, 128 tokens a run, tok/s; two series of runs in turn, a build
with a switch for each way, which was not kept; suite `rows-search`, logs in `i4w/`):

| The shared row | First series | Second series |
|---|---|---|
| as it was | 16.4 / 16.9 / 16.8 / 17.1 / 17.2 / 14.7 | 16.6 / 14.5 / 17.0 / 14.5 / 14.6 |
| alone on its cache lines, 128 bytes free on either side | 17.2 / 17.0 / 17.2 / 14.7 / 17.2 / 17.2 | not run |
| and so every other buffer the threads share | not run | 16.8 / 16.9 / 15.9 / 17.2 / 17.2 |
| **copied by every task** | 17.2 / 17.2 / 17.2 / 17.2 / 17.1 / 17.2 | 17.2 / 17.2 / 17.2 / 17.2 / 17.2 |

- **It is not two threads writing to one cache line:** lines of its own did not keep the row from being slow, a copy did.
- **What evicts it was not measured** (the CPU's counters need a system setting that was left as it is). The pattern fits the
  cache that all cores share. That cache holds a copy of whatever a core's own caches hold, and a line it drops leaves those
  too. A row that the threads keep reading from their own caches looks unused there while the weights stream through. Which
  other lines it competes with depends on where in memory it lies, which stays the same for a process's whole life.

### The change

`cpu_experts()` ([src/fourgbvram/cpu_experts.cpp](../src/fourgbvram/cpu_experts.cpp)): in a decode step (four tokens at most: a
token and its guesses) a gate and up task first copies the input rows it reads into a buffer of its thread. The products are the
same ones on the same values, in the same order. A prompt batch reads the shared rows as before: its rows would not stay in a
core's own cache either way. A first build copied them too, where a few tokens of the batch share an expert. In its runs (suite
`rows-short`) Qwen3.6 with its draft read p1–p3, 24 tokens each, 4.1% slower and plong 0.6%. That is little more than two builds
with the same code for it differ by: the commit's read p1–p3 2.9% faster than the build before.

The runs at depth, the checks on a busy machine and the gate below are that first build's, whose decode steps are the same code.
The short prompts, the comparison bit for bit and one more run at each depth (suite `rows-final`: all twelve within 0.4% of the
first build's means) are the commit's.

### Decode after a long prompt (suite rows; 128 tokens, tok/s)

From [Appendix X](#appendix-x)'s saved sessions, the two builds in turn; five runs without the draft, as the slow processes come
at random, and three with it. `STRATA_CPU_PROF=1` measured the CPU's part (its experts, for a token).

| Model, tokens in the context | Draft | Before, each run | Mean | After, each run | Mean | | The CPU's part of a token, before → after, ms | Same tokens |
|---|---|---|---:|---|---:|---:|---|---|
| Qwen4, 31,960 | no | 16.8 / 15.2 / 17.2 / 17.1 / 16.9 | 16.6 | 17.1 / 17.1 / 17.2 / 17.1 / 17.1 | **17.1** | 1.03× | 16.5–24.0 → 16.4–16.6 | yes |
| Qwen4, 63,960 | no | 16.6 / 16.3 / 14.7 / 16.3 / 16.7 | 16.1 | 16.7 / 16.6 / 16.7 / 16.7 / 16.7 | **16.7** | 1.04× | 16.7–24.8 → 16.6–16.8 | yes |
| Qwen4, 119,960 | no | 15.7 / 14.2 / 15.2 / 15.4 / 14.3 | 15.0 | 15.8 / 15.8 / 15.8 / 15.8 / 15.8 | **15.8** | 1.05× | 17.5–24.6 → 17.4–17.5 | yes |
| Qwen4, 31,960 | yes | 19.4 / 19.5 / 19.5 | 19.5 | 19.5 / 19.6 / 19.6 | **19.6** | 1.00× | 18.5–18.8 → 18.1–18.3 | yes |
| Qwen4, 63,960 | yes | 19.7 / 19.7 / 19.6 | 19.7 | 19.7 / 19.7 / 19.7 | **19.7** | 1.00× | 17.6–17.7 → 17.5–17.6 | yes |
| Qwen4, 119,960 | yes | 19.4 / 19.5 / 19.6 | 19.5 | 19.5 / 19.4 / 19.5 | **19.5** | 1.00× | 16.6–16.8 → 16.4–16.6 | yes |
| Qwen3.6, 31,960 | no | 18.4 / 18.5 / 19.6 / 18.5 / 18.4 | 18.7 | 19.9 / 20.0 / 19.9 / 19.9 / 19.9 | **19.9** | 1.07× | 16.4–19.9 → 15.5–15.6 | yes |
| Qwen3.6, 63,960 | no | 14.6 / 14.6 / 14.6 / 14.1 / 14.6 | 14.5 | 14.7 / 14.7 / 14.7 / 14.7 / 14.6 | **14.7** | 1.01× | 16.8–20.3 → 15.9–16.2 | yes |
| Qwen3.6, 119,960 | no | 7.9 / 7.9 / 7.9 / 7.9 / 7.9 | 7.9 | 7.9 / 7.9 / 7.9 / 7.9 / 7.9 | **7.9** | 1.00× | 16.2–18.3 → 16.0–16.1 | yes |
| Qwen3.6, 31,960 | yes | 28.0 / 28.0 / 28.0 | 28.0 | 28.0 / 28.0 / 28.0 | **28.0** | 1.00× | 15.3–15.3 → 15.0–15.3 | yes |
| Qwen3.6, 63,960 | yes | 17.0 / 16.9 / 16.9 | 17.0 | 16.9 / 16.9 / 17.0 | **16.9** | 1.00× | 14.3–14.4 → 14.3–14.4 | yes |
| Qwen3.6, 119,960 | yes | 10.1 / 10.1 / 10.1 | 10.1 | 10.1 / 10.1 / 10.1 | **10.1** | 1.00× | 16.1–16.2 → 16.0–16.1 | yes |

- **With the copy no process is slow:** the CPU's part of a token takes 15.5–17.5 ms in every run without the draft, and took up
  to 24.8 before.
- **What that is worth depends on what a token waits for.** Qwen4 waits for the CPU at every length, Qwen3.6 at 31,960 tokens.
  At 119,960 tokens Qwen3.6 waits for the bus (section 4.21), and the CPU's shorter part does not show.
- **With the draft the means move by −0.1% to +0.3%.** A window of two tokens goes through the experts together, and slow
  processes were rare before too.
- **Qwen4's runs at depth were made twice.** The first series was disturbed: we logged in to follow it, which takes CPU time,
  and the page cache was full of both models' files, so the kernel had to make room while the engines ran. The copy gave
  16.4–17.2, 16.2–16.7 and 15.5–15.8 tok/s there, the build before 14.1–17.2, 5.7–16.6 and 13.8–15.7. In the run of 5.7 the
  CPU's part was as short as in the others and the rest of a token three times as long; it did not come again, and why is not
  known. For the second series the other model's files were taken out of the cache (`drop.py`) and nobody logged in. `bench.db`
  has both, the table the second.

### Short prompts and plong (suite rows-short2; 128 tokens, 64 after plong, 3 runs each, tok/s)

| Model, prompt | Draft | Before, each run | Mean | After, each run | Mean | | Prompt read, before → after | Same tokens | Peak VRAM |
|---|---|---|---:|---|---:|---:|---|---|---|
| Qwen4, p1 | no | 19.2 / 19.4 / 19.1 | 19.2 | 19.3 / 19.3 / 19.2 | **19.3** | 1.00× | 32.1 → 32.1 | yes | 1,942 MiB |
| Qwen4, p2 | no | 19.3 / 19.2 / 19.2 | 19.2 | 19.3 / 19.3 / 19.3 | **19.3** | 1.00× | 32.2 → 32.2 | yes | 1,942 MiB |
| Qwen4, p3 | no | 19.2 / 19.2 / 19.1 | 19.2 | 19.4 / 19.3 / 19.3 | **19.3** | 1.01× | 30.6 → 30.9 | yes | 1,942 MiB |
| Qwen4, p1 | yes | 21.2 / 21.2 / 21.1 | 21.1 | 21.2 / 21.2 / 21.2 | **21.2** | 1.00× | 31.8 → 31.9 | yes | 1,960 MiB |
| Qwen4, p2 | yes | 23.8 / 23.7 / 23.6 | 23.7 | 23.7 / 23.7 / 23.7 | **23.7** | 1.00× | 31.8 → 31.8 | yes | 1,960 MiB |
| Qwen4, p3 | yes | 22.2 / 22.3 / 22.2 | 22.3 | 22.3 / 22.3 / 22.3 | **22.3** | 1.00× | 30.3 → 30.4 | yes | 1,960 MiB |
| Qwen4, plong | yes | 22.9 / 22.8 / 22.8 | 22.8 | 22.9 / 22.9 / 22.7 | **22.8** | 1.00× | 137.3 → 138.2 | yes | 1,962 MiB |
| Qwen3.6, p1 | no | 30.7 / 30.6 / 30.5 | 30.6 | 30.7 / 30.7 / 30.8 | **30.7** | 1.00× | 41.4 → 41.4 | yes | 1,826 MiB |
| Qwen3.6, p2 | no | 30.6 / 30.6 / 30.7 | 30.6 | 30.7 / 30.8 / 30.6 | **30.7** | 1.00× | 41.9 → 41.8 | yes | 1,826 MiB |
| Qwen3.6, p3 | no | 30.7 / 30.6 / 30.7 | 30.7 | 30.7 / 30.8 / 30.7 | **30.7** | 1.00× | 39.5 → 39.4 | yes | 1,826 MiB |
| Qwen3.6, p1 | yes | 42.6 / 42.6 / 42.6 | 42.6 | 42.8 / 42.7 / 42.5 | **42.7** | 1.00× | 40.1 → 41.0 | yes | 1,940 → 1,944 MiB |
| Qwen3.6, p2 | yes | 47.2 / 47.1 / 47.1 | 47.2 | 47.2 / 47.1 / 47.3 | **47.2** | 1.00× | 40.4 → 41.7 | yes | 1,940 MiB |
| Qwen3.6, p3 | yes | 44.9 / 44.8 / 44.8 | 44.8 | 44.9 / 44.7 / 44.8 | **44.8** | 1.00× | 38.0 → 39.1 | yes | 1,940 MiB |
| Qwen3.6, plong | yes | 41.5 / 41.4 / 41.5 | 41.5 | 41.5 / 41.5 / 41.5 | **41.5** | 1.00× | 208.7 → 209.6 | yes | 1,942 MiB |

- **No process was slow here before either:** the slow ones came only with a long context, when the card reads the older rows of
  the attention caches from RAM while the CPU computes the experts.
- **The means move by** 0.0% to +0.3% (Qwen4) and 0.0% to +0.1% (Qwen3.6) with the draft, and by +0.2% to +0.7% and +0.1% to
  +0.5% without it.
- **Prompts are read as fast as before:** plong at 137.3 → 138.2 tok/s with Qwen4 and 208.7 → 209.6 with Qwen3.6.

### The same answers

- **The two builds** (`bits.py`): p1, p2, p3 and c3 from their first token, so that each build reads the prompt too, and the
  prompt of 119,960 tokens from its saved session; both models, with the draft and without. All 1,236 greedy tokens are the
  same, and at each of them the five likeliest tokens and their probabilities, to the last digit.
- **The unit test** (`fourgbvram_cpu_experts_test`, new; it needs no model and no card): `cpu_experts()` on random weights in
  Q4_K, in IQ2_XS and IQ3_XXS, and in Q8_0, 1 to 40 tokens on 1, 4 and 10 threads, is bit for bit what a call for each token
  alone gives. The checksum over its 1,013,760 values is the same with the code before.
- **Whatever else the machine does** (item 4's `same.py` and `busy.py` with the new build): the answer after 119,960 tokens is
  the same alone and after another request, a window's two tokens together or in halves, with the copies ahead and without,
  wherever the engine guesses; and 1,940 tokens are the same, with their probabilities, on a quiet machine and beside 20 busy
  threads. Both models.
- **The quality gate:** Qwen4 passes 21 of 22 (all but `summary_moe`) and Qwen3.6 UD-Q4_K_M 21 of 22 (all but `tool_loop`), as
  before, and all 132 answers are the earlier builds' word for word.

<a id="appendix-z"></a>

## Appendix Z. An agent's first request (A1, A3), the server's own tests (D2), and both models against llama.cpp on 16,384 tokens (E2)

**Builds to reproduce:** the engine and the server of `f721f129`, [Appendix X](#appendix-x)'s commit (`~/2gbvram/i4r/build`, an
MMQ build); "with the fix", this commit (`~/2gbvram/i5f/build`, configured alike), or a first version of the fix where the text
says so. Scripts in [bench/2gb/i5/](../bench/2gb/i5/): `i5.sh` runs `i5a.sh` (A3, A1 and D2 through
[bench/agentic/agentic.py](../bench/agentic/agentic.py); suites `i5-a3`, `i5-a1` and `i5-d2`) and `e2.sh` (E2; `e2text.py`,
`densefile.py`, `klstream.cpp`, `e2sum.py` and `repeats.py`; suite `i5-e2`); `i5w.sh` is A3 with the server's `warm_start`
(`i5-a3w`), `noring.sh` and `a1f.sh` check the fix (`i5-noring`, `i5-a1-fix`, `i5-ring`), and `i5_tables.py` makes the tables
from `bench.db`. 24 December 2026 (the ML350's clock), 06:46–15:57. Three runs of everything but D2, E2 and `i5-noring`, which
ran once.

### A3: the first token of a coding agent's request

A system prompt of 24,576 tokens, eight tool schemas and a question, the newest 4,096 positions of the attention caches on the
card (`--kv-resident 4096`, its default there), a context of 131,072. Then the same system prompt and tools with another
question, as an agent's next chat has them.

| Model, request | Build of | Prompt | From the cache | Read | First token, each run | Mean | Prompt read, tok/s | Decode after it, tok/s |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Qwen3.6 UD-Q4_K_M, the first | 18 December | 25,287 | 0 | 25,287 | 245.6 / 246.0 / 246.0 s | **245.9 s** | 102.9 | 16.8 |
| Qwen3.6 UD-Q4_K_M, the first | 23 December | 25,287 | 0 | 25,287 | 151.8 / 152.1 / 151.9 s | **151.9 s** | 166.5 | 28.2 |
| Qwen3.6 UD-Q4_K_M, another question | 18 December | 25,286 | 22,528 | 2,758 | 31.2 / 31.2 / 31.2 s | **31.2 s** | 88.5 | 17.5 |
| Qwen3.6 UD-Q4_K_M, another question | 23 December | 25,286 | 22,528 | 2,758 | 20.7 / 20.8 / 20.8 s | **20.8 s** | 133.1 | 27.1 |
| Qwen4 UD-IQ2_XS, the first | 23 December | 25,208 | 0 | 25,208 | 260.9 / 255.7 / 255.3 s | **257.3 s** | 98.1 | 21.2 |
| Qwen4 UD-IQ2_XS, another question | 23 December | 25,207 | 22,528 | 2,679 | 30.4 / 30.4 / 30.3 s | **30.4 s** | 89.3 | 21.0 |

- **The first request reads 1.6× faster than on 18 December,** when the CPU still took no part in a prompt's experts (section
  4.20).
- **Another question reads the last tenth of the system prompt again.** The engine keeps six checkpoints of a chat: where its
  last turn begins, before its last token, and four of those it takes every 2,048 tokens, of which the one whose neighbours are
  closest goes first. That is 24,576's here, so the next chat goes on from 22,528.
  Since 25 December the engine keeps one more where the system prompt ends ([Appendix AC](#appendix-ac)).

### A3 with `warm_start`

With `"warm_start": true` in the server's config (`docs/DETAILS.md`; off by default) the server keeps the first turn of the last
long prompt with tools, the system prompt of an agent. When it starts it reads that turn once, saves it to a file, and pins it
in RAM: a new chat that begins the same way goes on from its end. `agentic.py a3w`: A3's first request; the server started
again, which reads the turn; three rounds of a new chat, a side request ("What is 17 times 23?") and another new chat; and three
more starts, which take the turn from the file, each with a new chat. Qwen3.6 ran with the server of `f721f129`, Qwen4 with this
commit's (`~/2gbvram/i5f`).

| Model, request | Prompt | From the pinned start | Read | First token, each run | Mean |
|---|---:|---:|---:|---|---:|
| Qwen3.6 UD-Q4_K_M, the first request | 25,288 | 0 | 25,288 | 152.94 s | **152.94 s** |
| Qwen3.6 UD-Q4_K_M, a new chat | 25,288 | 25,266 | 22 | 0.73 / 0.69 / 0.69 s | **0.70 s** |
| Qwen3.6 UD-Q4_K_M, a side request | 22 | 0 | 22 | 0.41 / 0.40 / 0.40 s | **0.40 s** |
| Qwen3.6 UD-Q4_K_M, a new chat after it | 25,287 | 25,266 | 21 | 0.82 / 0.80 / 0.80 s | **0.80 s** |
| Qwen3.6 UD-Q4_K_M, a new chat after a restart | 25,288 | 25,266 | 22 | 0.93 / 0.92 / 0.92 s | **0.92 s** |
| Qwen4 UD-IQ2_XS, the first request | 25,208 | 0 | 25,208 | 256.74 s | **256.74 s** |
| Qwen4 UD-IQ2_XS, a new chat | 25,208 | 25,188 | 20 | 1.07 / 1.04 / 1.01 s | **1.04 s** |
| Qwen4 UD-IQ2_XS, a side request | 33 | 0 | 33 | 0.96 / 0.92 / 0.92 s | **0.94 s** |
| Qwen4 UD-IQ2_XS, a new chat after it | 25,207 | 25,188 | 19 | 1.20 / 1.15 / 1.18 s | **1.18 s** |
| Qwen4 UD-IQ2_XS, a new chat after a restart | 25,208 | 25,188 | 20 | 1.31 / 1.31 / 1.31 s | **1.31 s** |

| Model, the server's start | Pinned tokens | RAM and file, MiB | From the start to the pinned prompt, s |
|---|---:|---:|---|
| Qwen3.6 UD-Q4_K_M, read again | 25,266 | 476 | 162.0 |
| Qwen3.6 UD-Q4_K_M, from the file | 25,266 | 476 | 10.0 / 10.1 / 10.0 |
| Qwen4 UD-IQ2_XS, read again | 25,188 | 544 | 259.6 |
| Qwen4 UD-IQ2_XS, from the file | 25,188 | 544 | 4.0 / 4.0 / 4.0 |

- **A new chat on a kept system prompt reads its question alone:** 20 tokens or so, where the engine's own checkpoints left it
  2,700 to read (above). It does not matter what the engine read in between.
- **After a restart the first chat is as fast.** The server takes the state from the file and is ready when the model is.
- **What it costs:** the RAM and the file in the table, and one read of the system prompt when it is new or has changed: the
  server reads it at its next start, and a request that comes meanwhile goes first.
- **Qwen4 kept nothing before this commit.** Its template writes the tools in a system turn of its own, with the line on the
  reasoning effort, and the request's system prompt in a second one. The server kept a prompt's first turn alone, which was
  shorter than the 2,048 tokens it takes. It now keeps every turn of the first one's role (`Service.keep_start()`,
  `serve/test_qwen4_think.py`).
- **The start has to be the same to the token.** With Qwen4 that includes the reasoning effort, which stands at its beginning: a
  request with thinking and one without begin differently.

### A1: contexts of 16,384 to 131,072 tokens

The server started with each context, then one short question. The load is looked at every 2 s; VRAM is the card's whole use and
RAM the engine's resident memory, both after the answer. "No ring" is `--kv-resident 0`: the caches grow with the chat.

| Model | Caches | Context | Loaded, answered | Load, s | VRAM in use, MiB | RAM (RSS), MiB | 18 December: VRAM / RAM |
|---|---|---:|---|---|---:|---:|---|
| Qwen3.6 UD-Q4_K_M | in RAM, the last 4,096 positions on the card too | 16,384 | 3 of 3 | 10 / 10 / 10 | 1,956 | 19,964 | 1,974 / 19,985 |
| Qwen3.6 UD-Q4_K_M | in RAM, the last 4,096 positions on the card too | 32,768 | 3 of 3 | 10 / 10 / 10 | 1,956 | 20,154 | 1,974 / 20,175 |
| Qwen3.6 UD-Q4_K_M | in RAM, the last 4,096 positions on the card too | 65,536 | 3 of 3 | 10 / 10 / 10 | 1,958 | 20,536 | 1,976 / 20,557 |
| Qwen3.6 UD-Q4_K_M | in RAM, the last 4,096 positions on the card too | 131,072 | 3 of 3 | 10 / 10 / 10 | 1,958 | 21,300 | 1,974 / 21,321 |
| Qwen3.6 UD-Q4_K_M | no ring (`--kv-resident 0`) | 16,384 | 3 of 3 | 10 / 10 / 10 | 1,942 | 19,775–19,776 | 1,964 / 19,801 |
| Qwen3.6 UD-Q4_K_M | no ring (`--kv-resident 0`) | 32,768 | 3 of 3 | 10 / 10 / 10 | 1,942 | 19,780 | 1,964 / 19,804 |
| Qwen3.6 UD-Q4_K_M | no ring (`--kv-resident 0`) | 65,536 | 3 of 3 | 10 / 10 / 10 | 1,942 | 19,787–19,788 | 1,964 / 19,813 |
| Qwen3.6 UD-Q4_K_M | no ring (`--kv-resident 0`) | 131,072 | 3 of 3 | 10 / 10 / 10 | 1,942 | 19,804 | 1,964 / 19,829 |
| Qwen4 UD-IQ2_XS | in RAM, the last 4,096 positions on the card too | 16,384 | 3 of 3 | 4 / 4 / 4 | 1,956 | 18,703–18,704 | – |
| Qwen4 UD-IQ2_XS | in RAM, the last 4,096 positions on the card too | 32,768 | 3 of 3 | 4 / 4 / 4 | 1,956 | 18,962 | – |
| Qwen4 UD-IQ2_XS | in RAM, the last 4,096 positions on the card too | 65,536 | 3 of 3 | 4 / 4 / 4 | 1,958 | 19,475–19,476 | – |
| Qwen4 UD-IQ2_XS | in RAM, the last 4,096 positions on the card too | 131,072 | 3 of 3 | 4 / 4 / 4 | 1,960 | 20,501–20,504 | – |
| Qwen4 UD-IQ2_XS | no ring (`--kv-resident 0`) | 16,384 | 0 of 3 | – | – | no VRAM for the expert staging buffer (32 MiB): out of memory | – |
| Qwen4 UD-IQ2_XS | no ring (`--kv-resident 0`) | 32,768 | 0 of 3 | – | – | no VRAM for the expert staging buffer (32 MiB): out of memory | – |
| Qwen4 UD-IQ2_XS | no ring (`--kv-resident 0`) | 65,536 | 0 of 3 | – | – | no VRAM for the expert staging buffer (32 MiB): out of memory | – |
| Qwen4 UD-IQ2_XS | no ring (`--kv-resident 0`) | 131,072 | 0 of 3 | – | – | no VRAM for a prompt's buffers (62 MiB more) | – |
| Qwen4 UD-IQ2_XS | no ring, with the fix | 16,384 | 3 of 3 | 4 / 4 / 4 | 1,940 | 18,451 | – |
| Qwen4 UD-IQ2_XS | no ring, with the fix | 32,768 | 3 of 3 | 4 / 4 / 4 | 1,946 | 18,455 | – |
| Qwen4 UD-IQ2_XS | no ring, with the fix | 65,536 | 3 of 3 | 4 / 4 / 4 | 1,954 | 18,463 | – |
| Qwen4 UD-IQ2_XS | no ring, with the fix | 131,072 | 3 of 3 | 4 / 4 / 4 | 1,970 | 18,479 | – |

- **The card's share does not depend on the context:** of the attention caches it holds the newest 4,096 positions. The rest is
  set aside in RAM when the engine loads: 191 MiB for every 16,384 positions with Qwen3.6, 257 with Qwen4.
- **Every start took the same time,** the model's file in the page cache.

### The fault A1 found

Without a ring, `load()` maps the first rows of each layer's cache before the experts' staging buffer and a prompt's buffers
have their VRAM. [Appendix X](#appendix-x)'s change lets the attention caches of a small card take all of its VRAM but 24 MiB,
which is right for the ring: nothing else grows into that room. It did the same without a ring, and Qwen4, with its draft or
without, found none left for the staging buffer, or for a prompt's, and stopped. The fix keeps that rule to the ring, and to
contexts no longer than it (4,096 tokens), whose caches cannot grow past the room there is. Other caches without a ring again
leave 256 MiB free and go on in RAM. Every setting without a ring that a chat can meet, one run each (`noring.sh`: 64 tokens,
greedy):

| Model | Draft | Context | Prompt | Before section 4.21: read / decode, tok/s | Section 4.21's build | With the fix | Same tokens | Caches on the card / in RAM, with the fix |
|---|---|---:|---|---|---|---|---|---|
| Qwen4 | yes | 2,048 | s1 | 132.5 / 17.1 | 153.5 / 23.2 | 153.1 / 23.1 | yes | 46 / 0 MiB |
| Qwen4 | yes | 4,096 | plong | 117.8 / 20.3 | 138.9 / 22.8 | 139.0 / 22.7 | yes | 70 / 0 MiB |
| Qwen4 | yes | 16,384 | p5k | 91.6 / 18.0 | **does not load** | 101.9 / 19.0 | yes | 0 / 70 MiB |
| Qwen4 | yes | 131,072 | p7k | 84.7 / 17.9 | **does not load** | 95.5 / 18.6 | yes | 0 / 70 MiB |
| Qwen4 | no | 2,048 | s1 | 155.0 / 15.5 | 157.5 / 18.9 | 158.4 / 19.0 | yes | 42 / 0 MiB |
| Qwen4 | no | 4,096 | plong | 129.5 / 16.7 | 143.3 / 18.4 | 142.7 / 18.3 | yes | 64 / 0 MiB |
| Qwen4 | no | 16,384 | p5k | 99.8 / 16.1 | **does not load** | 104.5 / 16.4 | yes | 0 / 64 MiB |
| Qwen4 | no | 131,072 | p7k | 92.8 / 15.9 | **does not load** | 97.9 / 16.1 | yes | 0 / 64 MiB |
| Qwen3.6 | yes | 2,048 | s1 | 237.1 / 37.5 | 238.3 / 39.5 | 237.3 / 39.5 | yes | 24 / 0 MiB |
| Qwen3.6 | yes | 4,096 | plong | 206.0 / 30.2 | 207.4 / 41.6 | 207.1 / 41.5 | yes | 48 / 0 MiB |
| Qwen3.6 | yes | 16,384 | p5k | 203.5 / 21.9 | 206.4 / 39.6 | 203.5 / 33.9 | yes | 4 / 44 MiB |
| Qwen3.6 | yes | 131,072 | p7k | 199.2 / 17.6 | 201.4 / 32.8 | 199.2 / 27.1 | yes | 4 / 44 MiB |
| Qwen3.6 | no | 2,048 | s1 | 236.9 / 29.4 | 239.0 / 29.9 | 236.0 / 29.9 | yes | 22 / 0 MiB |
| Qwen3.6 | no | 4,096 | plong | 209.3 / 29.1 | 209.8 / 29.8 | 210.0 / 29.8 | yes | 44 / 0 MiB |
| Qwen3.6 | no | 16,384 | p5k | 206.8 / 25.8 | 207.7 / 29.1 | 206.2 / 28.0 | yes | 44 / 0 MiB |
| Qwen3.6 | no | 131,072 | p7k | 202.2 / 19.3 | 203.4 / 28.0 | 201.9 / 25.4 | yes | 44 / 0 MiB |

- **Every setting loads and answers,** with the tokens of the build before section 4.21. The table's last column is where the
  engine's caches lay at the end; those in RAM are read over the bus, so decode is slower than with the ring.
- **Qwen3.6 gives back a part of what section 4.21 had brought it without a ring:** with the draft 39.6 → 33.9 and 32.8 → 27.1
  tok/s, as 256 MiB of the card stay free again and its caches go to RAM sooner. Before section 4.21 it was 21.9 and 17.6. The
  ring is the card's default.
- **Without a ring Qwen4's caches were in RAM before section 4.21 too,** all of them, as 256 MiB of the card stay free. So M5's
  runs with `--kv-resident 0`, "every cell on the card" in [Appendix N](#appendix-n), were not that. The tokens are the same
  wherever the cells lie, which is what those runs were for.

A first version of the fix (`~/2gbvram/i4f/build`) took the rule from the short contexts too, which decoded up to 10% slower for
it; that is what this check was for. It does what the commit's does everywhere else: the table of A1 above and the one below are
its runs.

With the ring, the card's default, the fix changes nothing. Three runs each (`a1f.sh`, 64 tokens):

| Model, prompt | Section 4.21's build: decode, each run | Mean | With the fix | Mean | Prompt read | Same tokens |
|---|---|---:|---|---:|---|---|
| Qwen4, p2 | 21.3 / 22.1 / 22.1 | 21.8 | 22.2 / 22.1 / 22.1 | 22.2 | 30.9 → 32.1 | yes |
| Qwen4, plong | 22.9 / 22.9 / 22.8 | 22.9 | 22.9 / 22.8 / 22.9 | 22.9 | 138.1 → 137.8 | yes |
| Qwen3.6, p2 | 45.8 / 45.6 / 45.8 | 45.7 | 45.8 / 45.8 / 45.7 | 45.7 | 41.5 → 41.9 | yes |
| Qwen3.6, plong | 41.4 / 41.6 / 41.5 | 41.5 | 41.4 / 41.5 / 41.4 | 41.4 | 208.9 → 209.2 | yes |

This commit's own build answers like the one before it (`c7c16f9b`), to the last digit of the probabilities: with the draft, p1,
p2, p3, a prompt of 3,900 tokens and one of 120,000 with either model (`rows/bits.py rows i5f q4,q36`).

### D2: the server's own tests on the ML350

`python3 -m unittest` over `serve/`: 1,351 tests in 367 s, 27 skipped, one failure and one error. Those of a request longer than
the context, of a cancelled one and of several at once pass.

- `test_prefill_rate_excludes_cached_tokens` fails upstream too: commit `3f85ab9c` (8 December) changed the prompt rate that the
  server reports and not its test.
- `test_draw_sleep_hides_after_unload_and_shows_when_loaded` runs a part of the web page in Node, which this machine does not
  have.

### E2: against llama.cpp on 16,384 tokens of source code

`e2text.py` makes the text: the first 2,048 tokens of eight source files in seven languages, each under a line with its path,
one after another in one context and with no chat around them (an earlier text inside a chat's user turn was a poor yardstick,
[Appendix V](#appendix-v)). Six files are llama.cpp's and two this repository's. The engine reads the first 1,024 tokens as a
prompt and is fed the other 15,360 one at a time, as it decodes, with the card's own settings, so that from position 4,096 on
more and more of what it attends to comes from RAM. llama.cpp (`3cf0325`) reads all of them on the CPU, in micro-batches of 512;
once more in micro-batches of 64, it shows its own rounding. Positions 1,023–16,383, one run a side. A run's logits are 15 GB,
so `klstream.cpp` compares them as they come. The intervals are 95%, from a paired bootstrap over blocks of 32 positions.

| The run, against llama.cpp in micro-batches of 512 with the same file | KL, mean | Median | Largest | Over 1 nat | Same likeliest token | Perplexity, reference → run | KL more than llama.cpp's own (95%) |
|---|---:|---:|---:|---:|---:|---|---|
| Qwen4 UD-Q4_K_M: llama.cpp in micro-batches of 64 | 0.0125 | 0.00103 | 2.60 | 5 | 96.9% | 2.574 → 2.574 | – |
| Qwen4 UD-Q4_K_M: **the engine** | 0.0134 | 0.00106 | 2.00 | 4 | 96.7% | 2.574 → 2.577 | +0.0009 (+0.0001 to +0.0016) |
| Qwen4 UD-IQ2_XS: llama.cpp in micro-batches of 64 | 0.0065 | 0.00089 | 0.76 | 0 | 97.4% | 2.539 → 2.541 | – |
| Qwen4 UD-IQ2_XS: **the engine** | 0.0094 | 0.00135 | 0.57 | 0 | 97.1% | 2.539 → 2.540 | +0.0029 (+0.0026 to +0.0033) |
| Qwen3.6 UD-Q4_K_M: llama.cpp in micro-batches of 64 | 0.0000 | 0.00000 | 0.00 | 0 | 100.0% | 4.206 → 4.206 | – |
| Qwen3.6 UD-Q4_K_M: **the engine** | 0.1255 | 0.00361 | 19.71 | 306 | 94.8% | 4.361 → 4.510 | – |

llama.cpp ran the UD-Q4_K_M files with their dense weights in the same Q5_K as the engine's (`q4parts.py`,
[Appendix V](#appendix-v), and `densefile.py`). With Qwen3.6 it gives the same bits with either micro-batch, so its own rounding
is not measured there.

KL by depth, llama.cpp's own / the engine's:

| Positions | Qwen4 UD-Q4_K_M | Qwen4 UD-IQ2_XS | Qwen3.6 UD-Q4_K_M |
|---|---|---|---|
| 1,023–2,050 | 0.0155 / 0.0158 | 0.0063 / 0.0088 | 0.0000 / 0.0383 |
| 2,051–4,095 | 0.0104 / 0.0094 | 0.0042 / 0.0064 | 0.0000 / 0.1456 |
| 4,096–8,191 | 0.0110 / 0.0127 | 0.0052 / 0.0073 | 0.0000 / 0.1996 |
| 8,192–16,383 | 0.0135 / 0.0144 | 0.0078 / 0.0113 | 0.0000 / 0.0943 |
| All | 0.0125 / 0.0134 | 0.0065 / 0.0094 | 0.0000 / 0.1255 |

And by source file:

| Source file | Qwen4 UD-Q4_K_M | Qwen4 UD-IQ2_XS | Qwen3.6 UD-Q4_K_M |
|---|---|---|---|
| C++: `sampling.cpp` | 0.0155 / 0.0150 | 0.0062 / 0.0087 | 0.0000 / 0.0384 |
| Python: `vocab.py` | 0.0104 / 0.0098 | 0.0042 / 0.0065 | 0.0000 / 0.1455 |
| C: `ggml-alloc.c` | 0.0099 / 0.0111 | 0.0049 / 0.0071 | 0.0000 / 0.1767 |
| shell: `run.sh` | 0.0122 / 0.0143 | 0.0054 / 0.0075 | 0.0000 / 0.2225 |
| TypeScript: `chat.service.ts` | 0.0086 / 0.0087 | 0.0055 / 0.0081 | 0.0000 / 0.0364 |
| CUDA: `pascal_mmvq.cuh` (this repository) | 0.0204 / 0.0225 | 0.0113 / 0.0151 | 0.0000 / 0.0193 |
| Kotlin: `GgufMetadataReaderImpl.kt` | 0.0062 / 0.0068 | 0.0039 / 0.0060 | 0.0000 / 0.2290 |
| Python: `server.py` (this repository) | 0.0186 / 0.0197 | 0.0104 / 0.0161 | 0.0000 / 0.0927 |

- **Qwen4: at depth as on short texts.** What the engine adds to llama.cpp's own rounding, 0.0009 nats with UD-Q4_K_M and 0.0029
  with UD-IQ2_XS, is what [Appendix V](#appendix-v) found on 3,073 positions (0.0010 and 0.0028). It does not grow with the
  depth: the engine's distance is 0.9 to 1.2 times llama.cpp's own in each of the four spans with UD-Q4_K_M, and 1.4 to 1.5
  times with UD-IQ2_XS.
- **Qwen3.6: further away, mostly at a few positions.** With the same weights the KL is 0.1255 in the mean and 0.0036 in the
  median: 306 positions over 1 nat hold 85% of its sum. 257 of them, and 83% of the sum, are within 8 tokens of a place where
  one program or the other "lets go" of the text (below), three times in four in a passage that comes again. Neither does so
  clearly more often: llama.cpp alone at 59 places, the engine alone at 76, both at 273 (so uneven a split comes by chance 17
  times in 100).
- **It costs Qwen3.6 a little, and Qwen4 nothing.** The engine's perplexity is 3.4% (95%: 1.3 to 6.2) higher than llama.cpp's
  with the same weights, almost half of that in two of the 60 stretches of 256 tokens; at the 12,592 positions more than 8
  tokens from any such place it is 1.0% (0.4 to 1.7). The change of the dense weights to Q5_K does as much inside llama.cpp: a
  KL of 0.1683 and a perplexity 3.7% (95%: 1.7 to 5.8) higher. Two more readings with the engine, below, find the same loss.

#### Qwen3.6 in two more readings (25 December)

**Builds to reproduce:** `f721f129` again (`~/2gbvram/i4r/build`). `e2c.sh` runs both, about 14 minutes each; `e2c.py` makes the
tables.

The same text, in the same way, against the same reading of llama.cpp, which has the same Q5_K weights: once with the prompt's
1,024 tokens in batches of 256 instead of 384, and once like that with the attention caches in 16 bits (`--kv fp16`; batches of
384 do not fit beside them). The same setting twice gives the same bits, so each setting ran once. A place where a reading "lets
go" is one where Qwen4 gives the next token over 50% and Qwen3.6 under 0.1% (below); 12,341 of the 15,360 positions are more
than 8 tokens from any such place in any of the four readings. These intervals come from blocks of 256 positions.

| Reading | Lets go at | Perplexity | Over llama.cpp's with the same weights | Away from its and llama.cpp's such places | Away from any reading's |
|---|---:|---:|---|---|---|
| llama.cpp, the engine's weights (Q5_K) | 332 | 4.361 | – | – | – |
| the engine: caches in 8 bits, prompt in batches of 384 | 349 | 4.510 | +3.41% (+1.27 to +6.17) | +1.03% (+0.41 to +1.68), 12,592 positions | +0.95% (+0.35 to +1.55) |
| the engine: 8 bits, batches of 256 | 357 | 4.507 | +3.34% (+1.71 to +5.15) | +1.42% (+0.91 to +1.93), 12,509 positions | +1.28% (+0.75 to +1.78) |
| the engine: 16 bits, batches of 256 | 372 | 4.578 | +4.98% (+3.02 to +7.29) | +1.63% (+1.01 to +2.31), 12,489 positions | +1.46% (+0.90 to +2.04) |
| llama.cpp, the file as it is | 294 | 4.206 | -3.56% (-5.90 to -1.43) | | -0.77% (-1.62 to +0.19) |

| One reading, another | The second's perplexity over the first's | Away from any reading's such places | Lets go at one alone | Mean difference of the next token's log-probability, all / away |
|---|---|---|---:|---:|
| llama.cpp, the engine's weights (Q5_K); the engine: caches in 8 bits, prompt in batches of 384 | +3.41% (+1.27 to +6.17) | +0.95% (+0.35 to +1.55) | 59 / 76 | 0.2070 / 0.0862 |
| llama.cpp, the engine's weights (Q5_K); the engine: 8 bits, batches of 256 | +3.34% (+1.71 to +5.15) | +1.28% (+0.75 to +1.78) | 57 / 82 | 0.2062 / 0.0907 |
| llama.cpp, the engine's weights (Q5_K); the engine: 16 bits, batches of 256 | +4.98% (+3.02 to +7.29) | +1.46% (+0.90 to +2.04) | 54 / 94 | 0.2151 / 0.0904 |
| the engine: caches in 8 bits, prompt in batches of 384; the engine: 8 bits, batches of 256 | -0.07% (-2.01 to +1.59) | +0.32% (+0.00 to +0.67) | 44 / 52 | 0.1520 / 0.0635 |
| the engine: caches in 8 bits, prompt in batches of 384; the engine: 16 bits, batches of 256 | +1.51% (+0.16 to +2.85) | +0.51% (+0.09 to +0.95) | 37 / 60 | 0.1510 / 0.0636 |
| the engine: 8 bits, batches of 256; the engine: 16 bits, batches of 256 | +1.59% (+0.49 to +2.81) | +0.18% (-0.27 to +0.67) | 41 / 56 | 0.1452 / 0.0644 |

Is llama.cpp's reading one more draw like the engine's three? Then each of the four would be the best over a stretch of text as
often as the others, in 25% of the stretches:

| Stretches of | Places | Stretches | llama.cpp is the best of the 4 in | Chance of so many |
|---:|---|---:|---:|---:|
| 128 tokens | all | 120 | 72 (60%) | 5e-16 |
| 128 tokens | away from any reading's such places | 114 | 60 (53%) | 3e-10 |
| 256 tokens | all | 60 | 35 (58%) | 4e-08 |
| 256 tokens | away from any reading's such places | 59 | 32 (54%) | 2e-06 |
| 512 tokens | all | 30 | 18 (60%) | 5e-05 |
| 512 tokens | away from any reading's such places | 30 | 19 (63%) | 1e-05 |

By source file, away from the places where any reading lets go:

| Text | Positions | The engine's readings over llama.cpp's | Their mean | Qwen4 UD-Q4_K_M, UD-IQ2_XS |
|---|---:|---|---|---|
| llama.cpp's six files | 8,645 | +1.48% / +1.67% / +1.92% | +1.69% (+1.04 to +2.34) | -0.11%, +0.02% |
| this repository's two | 3,696 | -0.29% / +0.37% / +0.38% | +0.15% (-0.24 to +0.60) | +0.64%, +0.20% |
| `sampling.cpp` | 980 | +1.20% / +1.14% / +0.22% | +0.85% (-0.12 to +1.74) | -0.09%, -0.69% |
| `vocab.py` | 1,647 | +1.39% / +1.78% / +1.20% | +1.46% (+0.47 to +2.47) | -1.15%, +0.40% |
| `ggml-alloc.c` | 1,534 | +0.74% / +0.92% / +2.11% | +1.26% (-1.33 to +3.99) | -0.35%, +0.01% |
| `run.sh` | 1,112 | +0.50% / +0.65% / +2.83% | +1.32% (-0.10 to +2.78) | +0.52%, +0.03% |
| `chat.service.ts` | 1,841 | +3.16% / +2.59% / +2.31% | +2.69% (+1.84 to +3.82) | -0.23%, +0.23% |
| `pascal_mmvq.cuh` | 1,992 | -0.17% / +0.77% / -0.03% | +0.19% (-0.40 to +0.91) | +0.85%, +0.53% |
| `GgufMetadataReaderImpl.kt` | 1,531 | +1.21% / +2.27% / +2.50% | +1.99% (+1.02 to +2.95) | +0.95%, -0.16% |
| `server.py` | 1,704 | -0.43% / -0.10% / +0.87% | +0.11% (-0.35 to +0.56) | +0.41%, -0.18% |

- **The three readings agree:** their mean is 3.9% (2.2 to 6.0) above llama.cpp's, 1.2% (0.7 to 1.7) away from those places.
  There the three differ from one another by 0.2 to 0.5%.
- **The chances in the third table take the stretches as independent.** They are not quite, as a reading's state runs through
  all of them, so they are too small; the order of magnitude leaves room for that. llama.cpp gives the same bits with either
  micro-batch, so its own draw is not measured.
- **The loss is spread out,** not made by a few tokens, and does not grow with the depth.
- **What is left as a cause:** something in how the engine computes Qwen3.6 on this card that it does not do, or that does not
  matter, with Qwen4. The comparison layer by layer is in [Appendix AD](#appendix-ad): no part stands out.

#### Qwen3.6 does not go on with what it has read several times

The positions by how often their last four tokens had been in the text before, whatever followed them (`repeats.py`):

| The last 4 tokens were in the text before | Positions | Qwen3.6 lets go, llama.cpp / the engine | Qwen3.6 UD-Q4_K_M: perplexity, llama.cpp / the engine | KL | Qwen4 UD-Q4_K_M: perplexity, llama.cpp / the engine | KL | Qwen4 UD-IQ2_XS: perplexity, llama.cpp / the engine | KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| never | 11,890 | 0.9% / 1.2% | 4.02 / 4.15 | 0.0450 | 2.93 / 2.93 | 0.0153 | 2.89 / 2.89 | 0.0108 |
| once or twice | 2,154 | 4.5% / 4.2% | 3.37 / 3.46 | 0.2341 | 1.65 / 1.66 | 0.0076 | 1.64 / 1.63 | 0.0047 |
| 3 to 8 times | 941 | 12.6% / 12.3% | 9.07 / 8.92 | 0.5464 | 1.55 / 1.57 | 0.0044 | 1.54 / 1.55 | 0.0045 |
| 9 times and more | 375 | 25.4% / 25.1% | 39.42 / 52.27 | 0.9955 | 1.91 / 1.92 | 0.0087 | 1.87 / 1.88 | 0.0058 |

- **A passage that comes again is the easiest text there is, and to Qwen4 it is.** Qwen3.6 does worse the more often it has
  come. It "lets go" where Qwen4 gives the next token over 50% (both files, both programs) and Qwen3.6 under 0.1%: 332 of 10,821
  tokens in llama.cpp and 349 in the engine, 273 of them the same ones. The other way round it is 3 and 4 of 9,920.
- **It is the model's,** not one program's or one file's: llama.cpp with UD-Q4_K_M as the file has it lets go at 294 of them,
  and its perplexity in the four rows is 3.99, 3.02, 7.59 and 33.90; UD-Q2_K_XL's in the engine is 4.33, 3.24, 9.19 and 45.91.
- **An example:** after two blocks of `if (!std::isfinite(params.penalty_...)) {` and `throw std::invalid_argument(...)`, the
  third block's ` throw` gets less than 0.0001% in both programs, which expect ` logits` (98%). With the dense weights as the
  file has them llama.cpp gives it 0.002% and expects ` previous` (69%).
- **Where it lets go of the text it can go anywhere,** and a small difference decides whether and where. The JSON records of
  [Appendix M](#appendix-m), repetitive as they are, look like the same thing: every file of Qwen3.6 was far from every other at
  a few positions there.
- **This is plain text with no chat around it.** Asked to write a repetitive file again with one line changed, Qwen3.6 does it
  right after it has read the file ([Appendix AA](#appendix-aa)), and with a wrong line now and then in a long conversation
  ([Appendix AB](#appendix-ab)).

#### What a smaller file costs

Each run against llama.cpp with the same model's UD-Q4_K_M as the file has it.

| The run, against llama.cpp with the model's UD-Q4_K_M as the file has it | KL, mean | Median | Largest | Over 1 nat | Same likeliest token | Perplexity, reference → run | Perplexity over the reference's (95%) |
|---|---:|---:|---:|---:|---:|---|---|
| Qwen4 UD-Q4_K_M, dense weights in Q5_K, llama.cpp | 0.0236 | 0.00213 | 2.38 | 8 | 95.8% | 2.566 → 2.574 | +0.30% (−0.16 to +0.75) |
| **Qwen4 UD-Q4_K_M, `--dense-type q5_k`, the engine** | 0.0232 | 0.00214 | 4.81 | 7 | 95.6% | 2.566 → 2.577 | +0.44% (−0.00 to +0.88) |
| Qwen4 UD-IQ2_XS, llama.cpp | 0.0917 | 0.01175 | 6.29 | 172 | 91.6% | 2.566 → 2.539 | −1.05% (−2.00 to −0.13) |
| **Qwen4 UD-IQ2_XS, the engine** | 0.0887 | 0.01138 | 5.90 | 157 | 91.7% | 2.566 → 2.540 | −1.00% (−1.90 to −0.08) |
| Qwen3.6 UD-Q4_K_M, dense weights in Q5_K, llama.cpp | 0.1683 | 0.00734 | 21.86 | 392 | 93.1% | 4.206 → 4.361 | +3.69% (+1.70 to +5.85) |
| **Qwen3.6 UD-Q4_K_M, `--dense-type q5_k`, the engine** | 0.1552 | 0.00627 | 23.13 | 371 | 93.5% | 4.206 → 4.510 | +7.23% (+5.13 to +9.60) |
| **Qwen3.6 UD-Q2_K_XL, the engine** | 0.3020 | 0.03349 | 22.17 | 722 | 87.2% | 4.206 → 4.609 | +9.58% (+6.07 to +13.23) |

- **Qwen4's UD-IQ2_XS predicts this text no worse than UD-Q4_K_M,** though it gives another likeliest token at one position in
  twelve. It is one text of code, much of it repeated, and says little about answers.
- **Qwen3.6's dense weights in Q5_K cost it 3.7% (95%: 1.7 to 5.8) of perplexity in llama.cpp,** and in the engine 7.2% (95%:
  5.1 to 9.6). On [Appendix M](#appendix-m)'s 14,000 tokens of code and prose the engine with them was within 1%. UD-Q2_K_XL
  costs more, 9.6% (95%: 6.1 to 13.2), and is twice as far from the file as it is: UD-Q4_K_M with `--dense-type q5_k` stays the
  one to use.

<a id="appendix-aa"></a>

## Appendix AA. The copy test: writing a file again with one change

**Builds to reproduce:** `aed1ac4a`, an MMQ build (`~/2gbvram/i5f/build`), and its server. Scripts in
[bench/2gb/copy/](../bench/2gb/copy/): `copyall.sh` runs `copytest.py run` (the answers, through the server; suite `copy`) and
`copyprob.sh` (the probabilities, with `fourgbvram_logits_dump` and `nextprob.cpp`; suite `copy-prob`); `copydeep.sh` runs
`copydeep.py` (the long conversation; suites `copy-deep`, the first wording, and `copy-deep2`). 24 December 2026 (the ML350's
clock), 16:07–20:48.

### The file in the request

The request names the file, gives it in a code block and asks to replace one passage, which occurs once, by another and to leave
everything else exactly as it is. The answer is a code block, or a call of a `write_file` tool. No thinking, the card's own
settings with the draft, a prompt of 700 to 1,600 tokens. Each file four times in each form: greedy, and with temperature 1.0,
top-k 20 and top-p 0.95 (seeds 1 to 3). A copy is exact when every line is, but for line breaks at its end.

| File | What it is | Lines | Tokens of the copy | Qwen3.6: exact, block / tool | Its least likely right token | Qwen4: exact, block / tool | Its least likely right token |
|---|---|---:|---:|---|---:|---|---:|
| `limits.cpp` | 22 checks of a value's range (C++) | 73 | 1,227 | 4 of 4 / 4 of 4 | 99.94% | 4 of 4 / 4 of 4 | 99.79% |
| `products.json` | 22 records | 24 | 1,124 | 4 of 4 / 4 of 4 | 99.95% | 4 of 4 / 4 of 4 | 99.81% |
| `test_api.py` | 18 tests (Python) | 109 | 989 | 4 of 4 / 4 of 4 | 99.56% | 4 of 4 / 4 of 4 | 99.46% |
| `errors.h` | an enum of 23 and its texts (C++) | 56 | 607 | 4 of 4 / 4 of 4 | 99.94% | 4 of 4 / 4 of 4 | 99.62% |
| `en.ts` | 60 translated texts (TypeScript) | 62 | 761 | 4 of 4 / 4 of 4 | 99.97% | 4 of 4 / 4 of 4 | 99.82% |
| `compose.yaml` | 11 services | 144 | 1,277 | 4 of 4 / 4 of 4 | 99.98% | 4 of 4 / 4 of 4 | 99.78% |
| `schema.sql` | 10 tables | 99 | 782 | 4 of 4 / 4 of 4 | 99.98% | 4 of 4 / 4 of 4 | 99.90% |
| `head_ring.hpp` | this repository's, does not repeat | 101 | 1,467 | 3 of 4 / 4 of 4 | 90.10% | 4 of 4 / 4 of 4 | 95.82% |
| `b1render.py` | this repository's, does not repeat | 59 | 958 | 4 of 4 / 4 of 4 | 99.52% | 4 of 4 / 4 of 4 | 98.99% |

"Its least likely right token" is from the other half of the test: the right answer, as a code block, fed one token at a time
after the same prompt, and what the model gave each token before it came (temperature 1, all tokens of the vocabulary).

- **Qwen3.6's one fault:** in `head_ring.hpp` (code block, seed 2) `base_ = card - ring;` came after the five lines that follow
  it. None of them uses `base_`, so the class works as before. The right token has 90.10% there, and sampling takes another one
  now and then: worked out from the probabilities, 83% of the sampled copies of this file are exact, and all of the repetitive
  ones'.
- **Qwen4 has no fault.** Its answers through the tool begin with a sentence now and then, and one wrote the whole file as a
  code block first and then through the tool, both times right.
- **Repetition does not lower the probabilities.** After four tokens that had come nine times or more, in the prompt or in the
  copy up to there, Qwen3.6 gives each of the 3,914 right tokens over 99.5%. In [Appendix Z](#appendix-z)'s plain text a quarter
  of the obvious ones got under 0.1% there.
- **Copies are fast,** 47–52 tok/s with Qwen3.6 and 25–26 with Qwen4: 98.3% and 98.6% of the draft's guesses are right.

### Deep in a conversation

A coding agent's conversation: a system prompt of 24,325 tokens (this repository's documents) and five tools, the nine files
read with `read_file`, 21 more reads of about 4,000 tokens each from the engine's and the server's sources, and then the
request: one of the nine again with its one change, through `write_file`. The engine reads the conversation once, in 1,429 s
with Qwen3.6 and 1,390 s with Qwen4, and saves its state (`SAVE`, 1,552 and 1,872 MiB); each answer goes on from there
(`RESTORE`). The prompts are the server's own rendering of the conversation, the answers the engine's.

| File | Tokens back, Qwen3.6 | Qwen3.6: greedy / seeds 1 / 2 / 3 | A sampled copy is exact | Qwen4: greedy / seeds 1 / 2 / 3 | A sampled copy is exact |
|---|---:|---|---:|---|---:|
| `limits.cpp` | 93,308 | exact / exact / exact / exact | 100% | exact / exact / reads it again / exact | 100% |
| `products.json` | 92,122 | exact / exact / exact / exact | 100% | exact / exact / edit / exact | 100% |
| `test_api.py` | 91,087 | exact / exact / reads it again / exact | 100% | exact / exact / reads it again / exact | 100% |
| `errors.h` | 90,441 | exact / exact / exact / exact | 100% | exact / exact / reads it again / exact | 100% |
| `en.ts` | 89,644 | **1 line wrong** / **1 line wrong** / **1 line wrong** / **1 line wrong** | 11% | exact / exact / reads it again / exact | 100% |
| `compose.yaml` | 88,332 | exact / exact / reads it again / exact | 100% | exact / exact / reads it again / exact | 100% |
| `schema.sql` | 87,496 | exact / exact / reads it again / exact | 100% | exact / exact / reads it again / exact | 100% |
| `head_ring.hpp` | 86,015 | exact / exact / reads it again / **1 line wrong** | 52% | exact / exact / reads it again / exact | 100% |
| `b1render.py` | 85,006 | exact / exact / reads it again / exact | 100% | exact / exact / reads it again / exact | 100% |

"A sampled copy is exact" is worked out from the probabilities of the greedy copy's tokens, as in the first part, and for
`en.ts` from the right word's (`copydeep.py probe`). It says more than the seeds do, as a seed draws the same random numbers for
every file. How many line breaks follow a file's last line is not counted.

- **`en.ts`, all four copies:** line 49 is `'settings.updates.save': 'Updates settings'`, not `'Save updates settings'`. The
  file has five lines for each of twelve parts of a program's settings, and "updates" is the tenth; in the eleven others `Save`
  has 99.1% or more. Here it has 11.0% and `Updates` 86.5%, and given `Save` the rest of the copy is right. Qwen4 gives `Save`
  99.98% here. The four copies say no more than one: up to there they are the same tokens after the same saved state, so each
  had the same 11%. Two other readings of the conversation gave `Save` 99.8% and 99.1% ([Appendix AB](#appendix-ab)).
- **`head_ring.hpp`, seed 3:** the request changes `next_ = 0;` to `next_ = 1;` in one function, and the copy does it in a
  second one too. `0` and `1` are about even there, 53 and 47%; right after the file `0` had 92.6%. Qwen4 gives it 96% in both
  places, the least of all its copies' tokens.
- **After four tokens that had come nine times or more** Qwen3.6 gives each of the 4,014 right tokens 97.8% or more here too,
  and Qwen4 each of 4,069 99.3%. Neither mistake stands at such a place: the four tokens before `Save` hold the word "updates".
- **Both models often want the file again first.** Qwen3.6 asked for it in five answers and Qwen4 in eight, all with seed 2, and
  Qwen4's ninth answer with that seed made the change with `edit_file`, right. From the first tokens' probabilities, over the
  nine files, Qwen3.6 calls something other than `write_file` in 15% of the sampled answers and Qwen4 in 34%. In an agent's
  conversation the file then stands right before the copy, which does not make it safe ([Appendix AB](#appendix-ab)).
- **The first wording** asked for the whole file through `write_file` and no more. Qwen3.6 then made the change with `edit_file`
  in two of its first nine answers, both right, which copies nothing. The wording of the table adds "not only the change with
  edit_file: I want to see all of it".
- **The path:** `head_ring.hpp` names itself `src/fourgbvram/head_ring.hpp` in its first line, and Qwen3.6 wrote its three
  copies there, though it had read the file as `head_ring.hpp`. Qwen4 wrote to the path it had read. The test judges the text
  alone.
- **Decode was at 12–13 tok/s with Qwen3.6 and 20–22 with Qwen4** at this depth, with 98% of the draft's guesses right.
- **From which distance on Qwen3.6 makes such mistakes,** what another reading of the conversation, attention caches in 16 bits
  or a second read of the file change, and how llama.cpp does, is in [Appendix AB](#appendix-ab).

<a id="appendix-ab"></a>

## Appendix AB. The copy test at other lengths, in other readings, in llama.cpp, and after a second read of the file

**Builds to reproduce:** `aed1ac4a`, as in [Appendix AA](#appendix-aa) (`~/2gbvram/i5f/build`), and llama.cpp 3cf0325
(`~/2gbvram/llama.cpp/build-sm61`), here on the CPU alone. Scripts in [bench/2gb/copy/](../bench/2gb/copy/): `copylen.sh` runs
`copylen.py` on `copydeep.py`'s conversation (its parts `steps`, `whole`, `once`, `rings`, `q4` and `q4steps`; suites `copy-len`
and `copy-whole`) and `copydeep.py --again` (its part `again`; suite `copy-again`); `lllen.sh` asks llama.cpp the same with
`llprobe.cpp` (suite `copy-whole`). Both need `copydeep.sh`'s answers. 25 December 2026 (the ML350's clock), 00:08–05:59 and
07:13–09:26. Each reading once.

### The readings

The conversation is [Appendix AA](#appendix-aa)'s: a system prompt, the nine files, then 21 reads of about 4,000 tokens. At a
shorter length the request for a file comes after fewer of those reads. "In steps": one process reads up to a length, is asked
for the files, goes on from there to the next length. The settings are the card's own but for the attention caches: their
format, and how many of their newest positions are on the card (`--kv-resident`).

| Reading | Attention caches | Positions on the card | Read | Asked for | Peak VRAM, MiB |
|---|---|---:|---|---|---:|
| 1: 24 December, [Appendix AA](#appendix-aa) | 8 bits | 4,096 | 119,389 tokens in one go | nine copies, greedy and sampled | – |
| 2 | 8 bits | 2,048 | in steps, from 34,481 tokens to 119,389 | seven places at eight lengths; every token of four right copies at the four shortest | 1,932 |
| 3 | 16 bits | 2,048 | in steps, as 2 | as 2, and nine greedy copies at the full length | 1,918 |
| 4 | 8 bits | 2,048 | in one go | the seven places, and nine greedy copies | 1,932 |
| 5 | 8 bits | 4,096 | in steps, to 50,664 tokens | every token of four right copies | 1,960 |
| 6 | 8 bits | none | in steps, to 50,664 tokens | every token of four right copies | 1,900 |
| llama.cpp | 16 bits | none | in steps, to 50,664 tokens | every token of four right copies | – |
| 1, after a second read of the file | 8 bits | 4,096 | from reading 1's saved state | nine greedy copies | – |
| Qwen4's second | 8 bits | 2,048 | in one go | as 4 | 1,934 |
| Qwen4's third | 8 bits | 2,048 | in steps, as 2 | the seven places at eight lengths, and nine greedy copies at the full length | 1,936 |

- **In 16 bits "on the card" is not true:** the caches take nearly twice the room, and 38 of the 44 MiB of the newest 2,048
  positions lie in RAM, where the card reads them over the bus. 4,096 positions are no better (12,000 tokens read at 140 tok/s
  against 165). With "none" all of the caches are in RAM but for 4 MiB, in one piece.
- **Readings 2 and 3 were made twice,** once for the seven places and once for every token: the same settings in the same steps,
  and so the same state at each length.
- **A first run in 16 bits was stopped after 50,664 tokens,** as three of the questions there read 12,000 tokens again: the
  engine takes a checkpoint every 2,048 tokens, and those had pushed out the one where the questions begin.
  `--prompt-cache-every 0` keeps it. What that run had measured is one reading more.
- **llama.cpp has the same weights:** the dense ones are in Q5_K, as the engine has them on this card (`i5/densefile.py`). It
  reads 512 tokens at a time, and so the copies too, which the engine writes token by token. On the CPU it took 70 minutes, at
  22 tok/s for the first 34,481 tokens and 13 for the last 8,081.

### Every token of four right copies

For each length and file the engine decodes the right copy, greedily; where it takes another token the right one is put in its
place, and it goes on. From the right tokens' probabilities comes the chance that a copy sampled as the worker does (temperature
1.0, top-k 20, top-p 0.95) is exact: the product of those under 95%. From 95% on a token is all that top-p leaves, and below
that it gets a little more than its own, so the chance is at least that. The four files are those with the least sure tokens in
reading 1; the other five were not asked for at these lengths, and at the full length their copies are sure but for one (below).

| Reads after the files | File | Tokens back | Reading 2: 8 bits, 2,048 | 5: 8 bits, 4,096 | 6: 8 bits, none | 3: 16 bits, 2,048 | llama.cpp, 16 bits |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `en.ts` | 4,752 | 79% | 42% | 100% | 43% | 62% |
| 0 | `head_ring.hpp` | 1,123 | 89% | 93% | 87% | 79% | 86% |
| 0 | `test_api.py` | 6,195 | 100% | 100% | 100% | 100% | 100% |
| 0 | `schema.sql` | 2,604 | 61% | 79% | 91% | 83% | 92% |
| 1 | `en.ts` | 8,809 | 89% | 80% | 84% | 80% | 92% |
| 1 | `head_ring.hpp` | 5,180 | 66% | 76% | 77% | 78% | 44% |
| 1 | `test_api.py` | 10,252 | 100% | 100% | 100% | 100% | 100% |
| 1 | `schema.sql` | 6,661 | 59% | 56% | 70% | 75% | 75% |
| 2 | `en.ts` | 12,854 | 60% | 92% | 100% | 100% | 90% |
| 2 | `head_ring.hpp` | 9,225 | 65% | 84% | 83% | 47% | 45% |
| 2 | `test_api.py` | 14,297 | 100% | 100% | 100% | 100% | 100% |
| 2 | `schema.sql` | 10,706 | 92% | 100% | 100% | 100% | 100% |
| 4 | `en.ts` | 20,919 | 100% | 89% | 100% | 85% | 93% |
| 4 | `head_ring.hpp` | 17,290 | 55% | 68% | 83% | 49% | 64% |
| 4 | `test_api.py` | 22,362 | 100% | 100% | 100% | 100% | 100% |
| 4 | `schema.sql` | 18,771 | 100% | 100% | 100% | 100% | 100% |
| | **Mean** | | **82%** | **85%** | **92%** | **82%** | **84%** |

- **The greedy copies are all right in readings 2, 5 and 6.** In reading 3, 16 bits, `head_ring.hpp` is wrong at 42,583 and at
  50,664 tokens: `0` has 47 and 49%. In llama.cpp it is wrong at 38,538 and at 42,583, where `0` has 44 and 45%.
- **Few tokens are in doubt:** of the 15,916 of the four files at the four lengths, 26, 32, 27 and 34 have less than 99%
  (readings 2, 5, 6 and 3), and 24 in llama.cpp.
- **llama.cpp's doubts are the engine's.** Its 24 tokens stand at 12 places of the files, and each of these has less than 99% in
  a reading of the engine's too, for 21 of the 24 at the same length. Of the doubtful tokens of one of the engine's readings, 85
  to 93% are so in another of the four at the same length.

Every place where the right token had less than 95% once, after 0 / 1 / 2 / 4 reads, in % (⏎ is a line break):

| File | After | The right token | Reading 2 | 5 | 6 | 3 (16 bits) | llama.cpp |
|---|---|---|---|---|---|---|---|
| `en.ts` | `'settings.network.save': '` | `Save` | 84 / 96 / 60 / 100 | 93 / 100 / 97 / 100 | 100 / 99 / 100 / 100 | 55 / 87 / 99 / 100 | 62 / 95 / 100 / 93 |
| `en.ts` | `'settings.display.saved': 'The` | `display` | 100 / 100 / 100 / 97 | 100 / 100 / 100 / 94 | 99 / 100 / 100 / 98 | 98 / 99 / 99 / 85 | 100 / 100 / 100 / 98 |
| `en.ts` | `'settings.sound.reset': '` | `Reset` | 98 / 99 / 99 / 100 | 87 / 99 / 100 / 100 | 99 / 100 / 100 / 100 | 82 / 100 / 100 / 100 | 99 / 92 / 90 / 100 |
| `en.ts` | `'settings` | `.keyboard` | 94 / 89 / 99 / 99 | 100 / 95 / 100 / 100 | 99 / 84 / 99 / 100 | 99 / 92 / 98 / 98 | 100 / 100 / 100 / 100 |
| `en.ts` | `'settings.keyboard.saved': 'The` | `keyboard` | 96 / 100 / 100 / 100 | 90 / 100 / 92 / 99 | 98 / 100 / 99 / 99 | 95 / 100 / 97 / 99 | 99 / 99 / 97 / 99 |
| `en.ts` | `'settings.about.save': '` | `Save` | 100 / 100 / 100 / 100 | 57 / 80 / 96 / 95 | 99 / 100 / 100 / 100 | 97 / 97 / 99 / 100 | 100 / 100 / 100 / 100 |
| `head_ring.hpp` | `// With --head-rows the card` | `holds` | 99 / 100 / 99 / 99 | 99 / 100 / 99 / 99 | 94 / 100 / 97 / 98 | 93 / 100 / 100 / 99 | 99 / 100 / 99 / 100 |
| `head_ring.hpp` | `(int32_t) s; ⏎         next_ =` | `0` | 89 / 66 / 68 / 58 | 93 / 76 / 84 / 73 | 93 / 77 / 83 / 83 | 85 / 78 / 47 / 49 | 86 / 44 / 45 / 64 |
| `head_ring.hpp` | `int base_ = 0, next_ =` | `0` | 100 / 100 / 99 / 94 | 100 / 99 / 97 / 93 | 100 / 100 / 100 / 99 | 100 / 100 / 98 / 95 | 100 / 99 / 98 / 99 |
| `head_ring.hpp` | `> token_, row_;   // the card's rows' tokens,` | `and` | 100 / 100 / 94 / 100 | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 100 / 99 / 99 / 100 | 100 / 100 / 99 / 100 |
| `schema.sql` | `number TEXT NOT NULL, ⏎` | `reason` | 96 / 69 / 92 / 97 | 97 / 85 / 98 / 98 | 98 / 89 / 98 / 99 | 97 / 84 / 98 / 99 | 99 / 93 / 98 / 99 |
| `schema.sql` | `reason TEXT` | `,` | 61 / 86 / 99 / 95 | 79 / 66 / 99 / 97 | 91 / 79 / 100 / 97 | 83 / 90 / 99 / 98 | 92 / 81 / 98 / 97 |

- **They are places where the text could go on another way.** Each text of `en.ts` has a sister line that says nearly the same
  (`Change the network settings`, `Save network settings`), in `schema.sql` the line after `number` is another one in two other
  tables, and the request changes another `next_ = 0;` to `next_ = 1;`.
- **The same place is sure in one reading and in doubt in the next:** `Save` in the line on "about" has 57% in reading 5 after
  no read, and 100% in reading 2.

### Two places at eight lengths

The seven places are where Qwen3.6's copies had been least sure at the full length. The two that went wrong in
[Appendix AA](#appendix-aa), each asked for right after the right copy up to there, read as a part of the prompt:

| Reads after the files | `en.ts`: tokens back | `Save`: reading 2, 8 bits | 3, 16 bits | 16 bits, the first run | `head_ring.hpp`: tokens back | `0`: reading 2, 8 bits | 3, 16 bits | 16 bits, the first run |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4,752 | 99.98% | 98.3% | 98.0% | 1,123 | 85.5% | 91.8% | 78.6% |
| 1 | 8,809 | 99.99% | 99.80% | 99.4% | 5,180 | 33.7% | 78.2% | 84.0% |
| 2 | 12,854 | 99.94% | 99.95% | 97.9% | 9,225 | 54.9% | 37.9% | 47.3% |
| 4 | 20,919 | 99.96% | 99.98% | 95.4% | 17,290 | 59.8% | 34.0% | 48.9% |
| 7 | 33,035 | 99.98% | 99.91% | – | 29,406 | 72.9% | 64.0% | – |
| 10 | 45,169 | 99.86% | 95.9% | – | 41,540 | 52.2% | 54.8% | – |
| 14 | 61,351 | 99.99% | 99.92% | – | 57,722 | 75.8% | 96.1% | – |
| 21 | 89,644 | 99.1% | 68.5% | – | 86,015 | 18.9% | 37.6% | – |

- **Between 5,000 and 60,000 tokens the distance makes no clear difference.** `0` goes up and down between 34 and 96%, in both
  formats. At the full length it is at its lowest in reading 2, 19%, and in reading 4 it has 53%.
- **At the other five places** the right token stays between 83 and 100% everywhere.
- **Qwen4 at the same places and lengths,** in its third reading: `0` in `head_ring.hpp` has 90 to 98%, up and down, ` reason`
  in `schema.sql` 97 to 99.7%, and each of the other five places 99.8% or more.

### The full length

| Reading | Greedy copies exact | The wrong one | `Save` in `en.ts`: as it writes / read as a prompt | `0` in `head_ring.hpp`: as it writes / read as a prompt | A sampled copy is exact, mean of the files |
|---|---|---|---|---|---:|
| 1: 8 bits, 4,096 positions | 8 of 9 | `en.ts` | 11% / 11% | 52% / 53% | 85% |
| 1, after a second read of the file | 4 of 5; it edits the other four | `en.ts`, another line | 99.98% / – | 99.99% / – | 86% of five |
| 4: 8 bits, 2,048 | 7 of 8; it asks to read `compose.yaml` again | `head_ring.hpp` | 84% / 99.8% | 33% / 53% | 86% |
| 3: 16 bits | 8 of 9 | `head_ring.hpp` | 99% / 69% | 47% / 38% | 94% |
| 2: 8 bits, 2,048, in steps | not asked for | | – / 99.1% | – / 19% | – |
| Qwen4, readings 1 and 2 | 9 of 9 | – | 99.98% / 99.99% | 96% / 97% | 100% |
| Qwen4, reading 3, in steps | 9 of 9 | – | 99.99% / 99.99% | 95% / 95% | 99% |

- **Another file went wrong than the day before.** `en.ts`, wrong in all four copies of reading 1, is right in readings 3 and 4,
  and `head_ring.hpp` is wrong in both. In reading 4 a token of `b1render.py` has 72%, which had 99.7% or more in reading 1.
- **The two columns of a place are from one saved state.** Writing the copy token by token and reading it as a prompt round
  differently: at the seven places at the four shorter lengths the right token's log-odds, the logarithm of p / (1 − p), differ
  by 1.3 between the two in 8 bits and by 0.9 in 16 (standard deviation), and by 1.4 between the two readings in 16 bits.
- **Qwen4's nine copies have the same probabilities in readings 1 and 2, to the last digit.** Past 2,051 positions it attends to
  the 2,048 that its indexer picks, gathered the same way from the card or from RAM. Qwen3.6 attends to all of them, a piece at
  a time, and the pieces change with the positions on the card.
- **In reading 3 they are others, and the copies the same.** Read in steps, the prompt's blocks of 128 tokens begin at other
  places, which rounds another way. Over the 9,147 tokens the log-odds are 0.40 away from reading 1's (root mean square),
  against 0.53 to 0.55 between Qwen3.6's readings at this length. At the five tokens with less than 99% in one of the two it is
  0.8, against 2.2 to 2.9 at Qwen3.6's 6 to 11.

### After a second read of the file

From reading 1's saved state, at 119,389 tokens: the request for a file, then the agent reads that file with `read_file`, and
the model answers. The original stands right before the answer now, and at the beginning of the conversation too. The prompts
have 120,124 to 121,004 tokens; the answers are greedy.

| File | Tokens read | The answer | The copy's least likely right token: after the second read | without it | A sampled copy is exact: after the second read | without it |
|---|---:|---|---:|---:|---:|---:|
| `limits.cpp` | 1,395 | exact | 99.97% | 99.98% | 100% | 100% |
| `products.json` | 1,268 | right, with `edit_file` | – | 99.63% | – | 100% |
| `test_api.py` | 1,127 | right, with `edit_file` | – | 98.02% | – | 100% |
| `errors.h` | 735 | exact | 99.97% | 99.59% | 100% | 100% |
| `en.ts` | 893 | **1 line wrong** | ≤ 31% | 11% | ≤ 31% | 11% |
| `compose.yaml` | 1,413 | exact | 99.88% | 99.93% | 100% | 100% |
| `schema.sql` | 906 | right, with `edit_file` | – | 98.26% | – | 100% |
| `head_ring.hpp` | 1,615 | exact | 99.55% | 51.60% | 100% | 52% |
| `b1render.py` | 1,096 | right, with `edit_file` | – | 99.70% | – | 100% |

"Tokens read" are the request and the file; at this depth it took 14 to 32 s to read them, at 51 tok/s.

- **The two places in doubt are sure now.** `Save` in the line on "updates", 11% without the second read, has 99.98%, and `0` in
  `head_ring.hpp` 99.99% instead of 52%.
- **Another place went wrong,** in line 31 of `en.ts`: `'settings.display.saved': 'The settings were saved'`, without "display".
  ` settings` has 69% there; without the second read the right ` display` had 99.98%. The same word of the next part, ` sound`,
  has 65% after that, and the rest of the copy is right.
- **Four answers call `edit_file` instead,** though the request says "not only the change with edit_file: I want to see all of
  it". No answer to this request had done so without the second read. Each replaces the one line of the change, and rightly, in
  58 to 146 tokens and 5 to 13 s; the whole files took 53 to 122 s. Which tool the model calls is a matter of chance: for the
  five files that it wrote `write_file` has 57 to 81%, and for the other four `edit_file` 54 to 81%.
- **Of the five copies' tokens up to the wrong one, 4,935, one has less than 99%.** Still a second read does not end the doubt
  but moves it, and a sampled copy of these files is exact in 86% of the cases at most, against 73% without the second read, in
  one reading.

### How far the readings are apart

Over the 16,468 tokens of the four answers at the four lengths, the right token's log-odds differ by 0.55 to 0.58 (root mean
square) between any two of the readings 2, 3, 5 and 6: another number of positions on the card changes as much as the other
format does. llama.cpp differs from each of the four by 0.61 to 0.63. At the 121 tokens with less than 99% in one of the five it
is 1.4 to 2.0 between the engine's readings and 1.7 to 2.0 between them and llama.cpp.

- **So neither the format nor the pieces in which the caches are read explain the doubt, nor the engine.** llama.cpp is a little
  further off over all the tokens, which it reads in blocks and on the CPU, but not at the doubtful ones.
- **Reading 6,** with the caches in one piece, was the surest, 92% against 82 to 85% and llama.cpp's 84%, but it is no further
  from the others than they are from each other. One reading of each setting cannot say more, as all the answers of a reading go
  on from one state.
- **[Appendix Z](#appendix-z)'s comparison with llama.cpp was one reading a side too.** Two more readings there find the same loss.

### Decode and reading speed

Qwen3.6, tok/s, over the right copies above and, at 119,389 tokens, the greedy ones:

| Attention caches, positions on the card | 34,481 tokens | 38,538 | 42,583 | 50,664 | 119,389 | The first 34,592 tokens read at |
|---|---:|---:|---:|---:|---:|---:|
| 8 bits, 4,096: the card's own | 25.2 | 23.9 | 21.8 | 20.2 | 12.3 | 154.8 |
| 8 bits, 2,048 | 22.9 | 21.9 | 21.0 | 19.4 | 11.6 | 152.2 |
| 8 bits, none | 10.3 | 9.4 | 8.6 | 7.3 | – | 153.2 |
| 16 bits, 2,048 | 15.4 | 14.5 | 13.6 | 12.3 | 6.6 | 136.3 |

- **The card's own setting is the fastest at every length,** 4 to 10% faster than half as many positions.
- **What it does not say:** whether Qwen3.6 has these doubts without its quantization to four bits, how llama.cpp does at the
  full length, how the other five files do at the shorter lengths, and how often a copy is wrong after a second read, which was
  tried from one state.

<a id="appendix-ac"></a>

## Appendix AC. Checkpoints where the system prompt ends and where the last message begins

**Builds to reproduce:** "now", this commit (`~/2gbvram/ck/build`, an MMQ build) and its server; "before", `aed1ac4a`
(`~/2gbvram/i5f/build`) with the server of `00578578`. Scripts in [bench/2gb/ck/](../bench/2gb/ck/): `build.sh`, then `ck.sh`,
which runs `same_from_start.py`, B3 of [bench/agentic/agentic.py](../bench/agentic/agentic.py) (suites `ck-b3-before`, one run,
and `ck-b3`, three) and the quality gate (suite `ck-gate`); `ck_tables.py` makes the tables. 25 December 2026, 23:21, to 26
December, 01:49 (the ML350's clock).

### What changed

- **The server names two more places in the prompt:** where the message before the reply's turn begins (`message_at`), and where
  the system prompt with the tools ends (`start_at`; Qwen4's two system turns count as one). It leaves out a place in the first
  256 tokens, which are quick to read again.
- **The engine takes a checkpoint at each,** beside the six it kept before. The two are not counted among the six and stay for
  as long as the chat's requests name them (`src/fourgbvram/conversations.hpp`). A checkpoint is up to about 65 MB of RAM.
- **A last message that begins at most 32 tokens after the read's start gets its checkpoint at that start.** That is the common
  case, a chat's next turn, and a stop so soon after the start would cost a batch of its own.
- **The six are chosen without the two,** so a system prompt that changes near its end is read again from about 400 tokens
  further back on average than before (a simulation, not measured on the card).

### B3: the time to the first token

A3's settings: a system prompt of 24,576 tokens, eight tool schemas, a context of 131,072. "The first request" and "another
question" are A3's two. Ten turns of B1's tool output follow; then the tenth turn's tool result is exchanged for a short
message, and at last a new chat asks a question of its own. Every run has a server of its own and a system prompt with another
first line. The prompts' lengths after the ten turns differ a little, as the model's own answers are in them.

| Model, request | Engine | Prompt | Read | First token, each run | Mean |
|---|---|---:|---:|---|---:|
| Qwen3.6 UD-Q4_K_M, the first request | before | 25,287 | 25,287 | 152.48 s | **152.48 s** |
| Qwen3.6 UD-Q4_K_M, the first request | now | 25,287 | 25,287 | 152.60 / 152.56 / 152.56 s | **152.57 s** |
| Qwen3.6 UD-Q4_K_M, another question | before | 25,293 | 2,765 | 20.95 s | **20.95 s** |
| Qwen3.6 UD-Q4_K_M, another question | now | 25,293 | 28 | 0.89 s | **0.89 s** |
| Qwen3.6 UD-Q4_K_M, another last message | before | 44,828 | 5,164 | 51.16 s | **51.16 s** |
| Qwen3.6 UD-Q4_K_M, another last message | now | 44,743 / 45,463 / 44,944 | 29 | 1.63 / 1.19 / 1.18 s | **1.33 s** |
| Qwen3.6 UD-Q4_K_M, a new chat | before | 25,286 | 8,902 | 63.27 s | **63.27 s** |
| Qwen3.6 UD-Q4_K_M, a new chat | now | 25,286 | 21 | 0.68 s | **0.68 s** |
| Qwen4 UD-IQ2_XS, the first request | before | 25,208 | 25,208 | 255.66 s | **255.66 s** |
| Qwen4 UD-IQ2_XS, the first request | now | 25,208 | 25,208 | 255.52 / 255.51 / 255.62 s | **255.55 s** |
| Qwen4 UD-IQ2_XS, another question | before | 25,214 | 2,686 | 30.49 s | **30.49 s** |
| Qwen4 UD-IQ2_XS, another question | now | 25,214 | 26 | 1.28 / 1.28 / 1.29 s | **1.29 s** |
| Qwen4 UD-IQ2_XS, another last message | before | 44,247 | 5,019 | 57.52 s | **57.52 s** |
| Qwen4 UD-IQ2_XS, another last message | now | 44,234 / 44,249 / 44,290 | 24 | 0.88 / 0.89 / 0.89 s | **0.89 s** |
| Qwen4 UD-IQ2_XS, a new chat | before | 25,207 | 8,823 | 97.18 s | **97.18 s** |
| Qwen4 UD-IQ2_XS, a new chat | now | 25,207 | 19 | 1.00 / 1.03 / 1.03 s | **1.02 s** |

- **What is left to read is the new message alone,** 19 to 29 tokens.
- **Qwen3.6's first run with another last message took 1.63 s, the other two 1.18 and 1.19.** All three read 29 tokens; why the
  first was slower was not looked for.

### B3: the turns, and memory

| Model, the ten turns of tool output | Engine | Tokens read | First token, the ten turns together, each run | Read, tok/s | Decode, tok/s |
|---|---|---:|---|---:|---:|
| Qwen3.6 UD-Q4_K_M | before | 21,549 | 202.1 s | 106.8 | 25.7 |
| Qwen3.6 UD-Q4_K_M | now | 21,440 / 21,332 / 21,597 | 203.7 / 204.6 / 205.9 s | 105.0 | 25.2 |
| Qwen4 UD-IQ2_XS | before | 21,269 | 245.1 s | 87.1 | 22.6 |
| Qwen4 UD-IQ2_XS | now | 21,299 / 21,314 / 21,355 | 246.9 / 246.4 / 247.2 s | 86.6 | 22.3 |

| Model, after the last request | Engine | RAM (RSS), MiB | VRAM in use, MiB |
|---|---|---:|---:|
| Qwen3.6 UD-Q4_K_M | before | 21,691 | 1,960 |
| Qwen3.6 UD-Q4_K_M | now | 21,630 | 1,960 |
| Qwen4 UD-IQ2_XS | before | 31,143 | 1,964 |
| Qwen4 UD-IQ2_XS | now | 31,089 | 1,964 |

- **A turn reads its own tokens alone, before and now.** The ten together take 0.8 to 1.9% longer with Qwen3.6 and 0.5 to 0.9%
  with Qwen4. Some of it is the extra checkpoints' copies to RAM, some the differing prompts; one run "before" cannot tell them
  apart.
- **RAM did not grow,** although two more checkpoints can take 130 MB: the engine is 54 to 61 MiB smaller at the end than
  before.

### The same answers

`same_from_start.py` asks 64 greedy tokens with their five likeliest, on a system prompt of 6,000 tokens: once from the
checkpoint where it ends, once from the first token, with another prompt in between. Then the same after a chat of twelve turns.

| | Qwen3.6 UD-Q4_K_M: from the checkpoint / from the first token | Qwen4 UD-IQ2_XS: the same | Tokens and probabilities |
|---|---:|---:|---|
| Another question | 0.87 / 30.0 s | 1.03 / 53.5 s | the same, both models |
| A new chat after twelve turns | 0.72 / 29.9 s | 0.87 / 53.3 s | the same, both models |

**Qwen4 failed this check at first.** Its tokens were the same, but their log-probabilities differed by up to 0.0004, and they
did so with the old checkpoints as well. The engine notes each token of a prompt in the head ring, which keeps the context's own
tokens' rows of the output matrix on the card. While it read a prompt it noted them twice, in the read and again in each of its
batches. A token the ring had given away in between came back by that, so which rows were on the card followed where the read
had started, and a row computed on the card rounds differently from one computed on the CPU. `Engine::eval()` now leaves the
noting to the read.

With that, every case that had differed is the same to the last digit: starts of 2,560, 2,600 and 6,000 tokens, from the new
checkpoints and from the old one at 2,048. So are answers without the draft, without the head ring, and with the draft's guesses
in other places (`diag.py` and `diag2.py`; `diag-fixed.txt` and `night.txt`). A simulation of the ring had predicted the
difference at 6,000 tokens but not the one at 2,560, so how the second came about is not fully explained; it has not come back.

**The quality gate** is as before: Qwen3.6 UD-Q4_K_M passes 21 of 22 (all but `tool_loop`) and Qwen4 UD-IQ2_XS 21 of 22 (all but
`summary_moe`), in 907 and 566 s.

<a id="appendix-ad"></a>

## Appendix AD. Qwen3.6 in the engine and in llama.cpp, layer by layer

**Builds to reproduce:** the engine at `eea08327` with a recorder put into a copy of its source (`stages.patch.py`), an MMQ
build (`~/2gbvram/ll/build`); llama.cpp `3cf0325` with `llayers.cpp`. Scripts in [bench/2gb/ll/](../bench/2gb/ll/): `build.sh`,
`smoke.sh` (the self-checks on 700 tokens), `ll.sh` (the passes: 18 to 29 minutes each, one of 4), then `ll_tables.py`. 26
December 2026, 22:00, to 27 December, 01:48 (the ML350's clock).

### How it was done

- **The text and the weights** are E2's ([Appendix Z](#appendix-z)): 16,384 tokens of source code, Qwen3.6 UD-Q4_K_M with its
  dense weights in Q5_K on both sides, 15,360 positions scored.
- **The exact reading:** llama.cpp's graph on the CPU with every product of a quantized matrix in 32-bit floats, and 32-bit
  attention caches. The weights stay quantized; what is gone is the rounding of the inputs to 8 bits.
- **A part's own error:** the engine records what each part of each layer takes in and adds. llama.cpp then runs with the
  engine's values put in after every part, once as it is and once exact. So all three work on the same inputs, and an error does
  not travel to the next layer. The error is the root of the summed squares of the difference, over that of the exact part.
- **Self-checks, all passed:** recording does not change a bit of the engine's output, and the engine's reading is the one of 24
  December line for line. llama.cpp with its own recorded values put in gives its own output.
- **One run a pass:** the same setting gives the same bits. The intervals are 95%, from a bootstrap over blocks of 256
  positions; they cover the choice of text, not another draw of the rounding.
- **One pass was run twice.** The first "every token by itself" was compared one position off, by a mistake in `ll.sh`; its
  numbers were not used.
- **One kind of part at a time** (27 December, 08:28 to 10:43, passes `r`, `ig`, `ia` and `ix`, 27 to 32 minutes each): the exact
  reading on its own inputs. After every part of the chosen kind, the engine's error is added: what the engine's part gave less
  what the exact part gives on the engine's inputs. On 700 tokens (`smoke2.sh`), no errors gave the exact reading and all of
  them gave the exact reading on the engine's inputs (g), as they should.
- **Signs drawn at random** (28 December, 00:17 to 03:55, passes `s1` to `s6`, 26 to 32 minutes each): the same with all three
  kinds, but the error of each of the 80 parts is multiplied by +1 or -1, drawn once a pass from the seed in the pass's name. A
  part keeps its sign over the whole text. The signs are in `out/s1.err` to `s6.err`. On 700 tokens (`smoke3.sh`), all signs
  at +1 gave the run without signs to the bit, and seed 1 gave another one.

### The readings

| Reading | Perplexity | Over the exact one's (95%) | KL from the exact one, mean / median | Next token's log-probability: mean difference | Worse / better at |
|---|---:|---|---:|---:|---:|
| llama.cpp, the file as it is | 4.206 | -3.7% (-6.1 to -1.3) | – | 0.237 | 7,540 / 7,410 |
| llama.cpp, the engine's weights | 4.361 | -0.1% (-2.2 to +1.9) | 0.1156 / 0.00335 | 0.202 | 6,817 / 8,090 |
| the engine: a prompt of 1,024 tokens, then token by token | 4.510 | +3.3% (+1.5 to +5.3) | 0.0894 / 0.00175 | 0.159 | 8,500 / 6,338 |
| the engine: every token by itself | 4.598 | +5.3% (+3.4 to +7.6) | 0.0950 / 0.00226 | 0.170 | 9,244 / 5,613 |
| the engine: every token in batches | 4.731 | +8.3% (+6.1 to +10.8) | 0.1240 / 0.00381 | 0.213 | 9,005 / 5,920 |
| exact, with the engine's values at the first 1,023 positions | 4.316 | -1.2% (-2.3 to +0.2) | 0.0384 / 0.00074 | 0.092 | 6,922 / 7,688 |
| the engine, prompt batches of 256 | 4.507 | +3.2% (+1.7 to +4.8) | – | 0.164 | 8,412 / 6,499 |
| the engine, 16-bit caches, batches of 256 | 4.578 | +4.8% (+3.2 to +6.8) | – | 0.166 | 9,001 / 5,867 |
| llama.cpp's output matrix on the engine's last layer | 4.510 | +3.3% (+1.5 to +5.4) | 0.0895 / 0.00181 | 0.160 | 8,510 / 6,350 |
| the exact output matrix on the engine's last layer | 4.509 | +3.3% (+1.5 to +5.4) | 0.0894 / 0.00172 | 0.159 | 8,483 / 6,350 |
| exact, with the engine's error in the GDN layers | 4.504 | +3.1% (+1.6 to +5.1) | 0.0761 / 0.00135 | 0.142 | 8,838 / 6,046 |
| exact, with the engine's error in the attention layers | 4.531 | +3.8% (+2.3 to +5.4) | 0.0565 / 0.00121 | 0.128 | 9,411 / 5,381 |
| exact, with the engine's error in the experts | 4.209 | -3.6% (-5.1 to -2.3) | 0.0599 / 0.00144 | 0.128 | 6,833 / 7,882 |
| exact, with all the errors, signs of seed 1 | 4.172 | -4.5% (-6.1 to -3.0) | 0.0800 / 0.00190 | 0.155 | 6,561 / 8,215 |
| exact, with all the errors, signs of seed 2 | 4.764 | +9.1% (+6.8 to +11.6) | 0.0959 / 0.00294 | 0.187 | 9,722 / 5,225 |
| exact, with all the errors, signs of seed 3 | 4.563 | +4.5% (+2.9 to +6.1) | 0.0892 / 0.00219 | 0.163 | 8,216 / 6,605 |
| exact, with all the errors, signs of seed 4 | 4.513 | +3.4% (+1.7 to +5.1) | 0.0916 / 0.00182 | 0.167 | 7,599 / 7,181 |
| exact, with all the errors, signs of seed 5 | 4.171 | -4.5% (-6.6 to -2.7) | 0.0777 / 0.00196 | 0.147 | 6,179 / 8,619 |
| exact, with all the errors, signs of seed 6 | 4.637 | +6.2% (+4.5 to +8.0) | 0.0866 / 0.00229 | 0.169 | 8,883 / 6,011 |

"Worse / better at": the positions where the next token of the text is less or more likely than in the exact reading.

| One reading, another | The second's perplexity over the first's (95%) |
|---|---|
| llama.cpp; the engine, 1,024 tokens in batches and the rest one by one | +3.4% (+1.3 to +6.1) |
| the engine, every token by itself; the engine, 1,024 tokens in batches and the rest one by one | -1.9% (-3.5 to -0.2) |
| llama.cpp; the engine, every token by itself | +5.4% (+3.4 to +8.0) |
| the engine, 1,024 tokens in batches and the rest one by one; the engine, every token in batches | +4.9% (+3.0 to +6.8) |
| the engine, every token by itself; the engine, every token in batches | +2.9% (+1.3 to +4.7) |
| exact, with the engine's values at the first 1,023 positions; the engine, 1,024 tokens in batches and the rest one by one | +4.5% (+2.8 to +6.4) |
| the engine, 1,024 tokens in batches and the rest one by one; the exact output matrix on the engine's last layer | -0.0% (-0.0 to -0.0) |

- **All five of the engine's own readings are worse than the exact one,** by 3.2 to 8.3%. llama.cpp's is not.
- **It is not the distance.** Token by token the engine's probabilities are closer to the exact ones than llama.cpp's (KL 0.089
  and 0.095 against 0.116), and all in batches about as far (0.124). But the engine's differences go against the right token
  more often: at 9,244 positions against 5,613 without batches.
- **What the prompt read leaves behind does no harm that can be measured:** the exact reading that goes on from the engine's
  first 1,023 positions is not worse than the exact one.
- **The output matrix is not the cause:** llama.cpp's or the exact one on the engine's last layer gives the engine's perplexity.
- **One kind of part at a time:** the errors of GDN and of attention each cost about what all three cost together, and the
  experts' gain as much. In log-probability a token the three are 0.031, 0.037 and -0.037. Their sum, 0.031, is close to the
  0.032 of all together. The signs hold in each quarter of the text, so each is a lean over the whole text, not one bad place.
- **Signs drawn at random:** the six are as far from the exact reading as the engine is (KL 0.078 to 0.096; the engine 0.089),
  so they are fair comparisons. Each leans one way in all four quarters of the text, like the engine. So a steady lean, and an
  interval that leaves out zero, are what errors of this size give by themselves. They are no sign of a fault.

### Each part's own error

| Part (the mean of its layers' errors) | The engine, prompt batches (0–1,022) | The engine, token by token (1,023–16,383) | The engine, all in batches | llama.cpp |
|---|---:|---:|---:|---:|
| GDN, 30 layers | 3.95% | 1.52% | 4.12% | 3.50% |
| attention, 10 layers | 4.16% | 1.98% | 4.37% | 3.93% |
| experts, 40 layers | 2.44% | 1.87% | 2.48% | 2.25% |

Token by token, positions 1,023 to 16,383:

| Layer | Kind | Before the experts: the engine / llama.cpp | The experts: the engine / llama.cpp |
|---:|---|---:|---:|
| 0 | GDN | 1.10% / 2.73% | 1.71% / 1.85% |
| 1 | GDN | 1.03% / 2.38% | 2.50% / 2.60% |
| 2 | GDN | 1.70% / 4.83% | 2.13% / 2.29% |
| 3 | attention | 1.62% / 3.82% | 2.20% / 2.41% |
| 4 | GDN | 1.24% / 2.58% | 2.30% / 2.49% |
| 5 | GDN | 1.59% / 3.78% | 2.62% / 2.69% |
| 6 | GDN | 1.56% / 3.74% | 2.14% / 2.26% |
| 7 | attention | 2.07% / 4.68% | 2.12% / 2.31% |
| 8 | GDN | 1.51% / 3.47% | 2.14% / 2.39% |
| 9 | GDN | 1.56% / 3.56% | 2.02% / 2.22% |
| 10 | GDN | 1.48% / 3.49% | 1.76% / 2.11% |
| 11 | attention | 2.36% / 4.30% | 1.96% / 2.19% |
| 12 | GDN | 1.51% / 3.52% | 2.06% / 2.22% |
| 13 | GDN | 1.46% / 3.22% | 1.85% / 2.21% |
| 14 | GDN | 1.48% / 3.24% | 1.44% / 2.35% |
| 15 | attention | 1.82% / 3.56% | 1.84% / 2.17% |
| 16 | GDN | 1.49% / 3.29% | 1.68% / 2.23% |
| 17 | GDN | 1.43% / 3.21% | 1.83% / 2.22% |
| 18 | GDN | 1.42% / 3.12% | 1.66% / 2.13% |
| 19 | attention | 2.09% / 3.92% | 1.80% / 2.21% |
| 20 | GDN | 1.51% / 3.44% | 2.02% / 2.38% |
| 21 | GDN | 1.61% / 3.60% | 1.87% / 2.15% |
| 22 | GDN | 1.58% / 3.61% | 1.54% / 2.39% |
| 23 | attention | 2.07% / 4.07% | 1.83% / 2.22% |
| 24 | GDN | 1.63% / 3.76% | 1.94% / 2.14% |
| 25 | GDN | 1.63% / 3.64% | 1.90% / 2.41% |
| 26 | GDN | 1.54% / 3.53% | 1.67% / 2.60% |
| 27 | attention | 2.01% / 4.03% | 1.74% / 2.43% |
| 28 | GDN | 1.59% / 3.74% | 1.69% / 2.40% |
| 29 | GDN | 1.45% / 3.41% | 1.82% / 2.14% |
| 30 | GDN | 1.62% / 3.64% | 1.78% / 2.32% |
| 31 | attention | 1.91% / 3.83% | 1.77% / 2.03% |
| 32 | GDN | 1.52% / 3.39% | 2.05% / 2.42% |
| 33 | GDN | 2.08% / 5.25% | 1.88% / 2.47% |
| 34 | GDN | 1.44% / 3.30% | 1.68% / 2.03% |
| 35 | attention | 2.00% / 3.95% | 1.71% / 1.97% |
| 36 | GDN | 1.73% / 4.00% | 1.90% / 2.30% |
| 37 | GDN | 1.67% / 3.91% | 1.70% / 2.06% |
| 38 | GDN | 1.35% / 2.94% | 1.56% / 2.15% |
| 39 | attention | 1.83% / 3.34% | 0.87% / 1.28% |

- **The engine's error is the smaller one in all 80 parts,** for GDN and attention about half of llama.cpp's.
- **What this rules out, and what it does not:** a step computed wrongly would show as a large error in its part. A small lean,
  the same way at each token, would not stand out among errors of 1 to 2.6%. In the mean over all positions no part leans
  clearly.
- **In batches the engine's error is two to three times as large** for GDN and attention, as large as llama.cpp's or a little
  larger.

### Why batches have the larger error

A Q5_K block stores a minimum, which multiplies the sum of the block's inputs. The engine's own kernels for single tokens take
the sum of the inputs **as rounded** to 8 bits, so the two errors cancel in part. llama.cpp's CUDA kernels for batches (MMQ),
which the engine used for prompts until 28 December, take the sum **before the rounding**. `sums.cpp` computes both on five of
the model's matrices with random inputs; "uneven" has one value in 64 ten times as large:

| Matrix | Normal inputs: sums as rounded / before rounding | Uneven inputs: sums as rounded / before rounding |
|---|---:|---:|
| `blk.0.attn_qkv` | 0.54% / 1.65% | 1.01% / 2.37% |
| `blk.20.attn_qkv` | 0.53% / 1.65% | 0.94% / 2.38% |
| `blk.19.attn_q` | 0.53% / 1.67% | 0.96% / 2.33% |
| `blk.19.attn_output` | 0.54% / 1.51% | 1.00% / 2.73% |
| `blk.20.ffn_down_shexp` | 0.56% / 1.40% | 0.94% / 2.90% |

- **Sums before the rounding make the error 2.3 to 3.2 times as large,** which fits what the layers show. It is a calculation
  with made-up inputs, not a measurement in the engine.
- **The card shows the same** (27 December, `fourgbvram_mmq_paths_test` in the MMQ build, made-up inputs, one run): against exact
  products llama.cpp's kernels have an error of 3.6% in Q4_K and Q5_K and 2.6% in Q2_K, which store a minimum, and of 1.2% in
  Q3_K and Q6_K, which do not. The test allows 2%, so it failed with these kernels.
- **The engine now uses the sums as rounded for batches too:** [Appendix AE](#appendix-ae).

### What is still open

On this text, nothing that could be told from chance: the engine's 3.3% lies within the spread of the six random draws. Whether
the engine is worse on average over many texts is not known. It would take readings of several texts of different kinds, by both
programs and by the exact one. The error of reading in batches was real, though, and is smaller now ([Appendix
AE](#appendix-ae)).

<a id="appendix-ae"></a>
## Appendix AE. Prompt batches with the sums of the rounded inputs

**Builds to reproduce:** the commit that added this appendix, an MMQ build (`~/2gbvram/sums/build`), and a copy of its source
with Appendix AD's recorder (`lbuild`). Both ways of summing are in the one build: `STRATA_FOURGBVRAM_MMQ_SUMS=float` gives
llama.cpp's sums. Scripts in [bench/2gb/sums/](../bench/2gb/sums/): `sums.sh`, then `sums_tables.py`. 28 December 2026, 09:36 to
12:19 (the ML350's clock).

### What changed

- **The formats with a stored minimum** (Q4_0, Q4_1, Q5_1, Q2_K, Q4_K, Q5_K and IQ1_S in llama.cpp's kernels) multiply that
  minimum by the sum of a block's inputs. `src/fourgbvram/mmq.cu` has its own rounding step for them. It writes the same 8-bit
  integers and the same scales in the same places, and as the sum, the scale times the sum of the integers.
- **The other formats** (Q3_K, Q6_K, Q8_0, IQ2_XXS and the like) still take llama.cpp's step, as do builds for AMD cards.
- **What it touches:** nearly all dense matrices of Qwen3.6 UD-Q4_K_M with `--dense-type q5_k`; in Qwen4 UD-IQ2_XS
  `attn_qkv_gate` (Q5_K, 30 layers) and a handful of Q4_K matrices. Single tokens never took this path.

### The checks

- **The rounding step by itself** (`qbits.cu`, on the card, 11 formats, rows of 2,048 and 1,152 values, in order and picked by
  number): integers and scales are llama.cpp's to the bit, and the sums are those of the integers. Four formats without sums
  are unchanged.
- **The old sums give the old engine:** with the switch, the tokens and probabilities on five prompts up to 119,960 tokens are
  those of section 4.26's build to the last digit, both models, with the draft and without.
- **An answer from a checkpoint is the one read from the first token,** both models, with the new sums.
- **The products against exact ones** (`fourgbvram_mmq_paths_test`, made-up inputs, one run). The test allows 2%. It failed with
  the old sums and passes now:

| Format | Old sums | New sums |
|---|---:|---:|
| Q4_0 | 3.20% | 1.20% |
| Q5_1 | 3.53% | 1.18% |
| Q2_K | 2.65% | 1.75% |
| Q4_K | 3.65% | 1.25% |
| Q5_K | 3.58% | 1.24% |
| IQ1_S | 2.65% | 1.23% |
| the others | about 1.2% | unchanged |

- **The engine's own tests** (`ctest -R "^fourgbvram"`): 26 of 33 pass, 6 are skipped as before and one fails. Of the five
  runs of `fourgbvram_mmq_paths_test`, which all failed before, four pass. The fifth (`_blas`) has the same small errors, but it
  asks for a route through the engine's own product kernels, and an MMQ build has llama.cpp's instead. It cannot pass in such a
  build, before or after this change.

### Each part's error, and the distance from the exact reading

As in [Appendix AD](#appendix-ad): the same text, weights and exact reading, every token in batches, one run (the same setting
gives the same bits).

| Every token in batches | Perplexity | Over the exact one's (95%) | KL from the exact one: mean / median / 90% / 99% | Same likeliest token |
|---|---:|---|---|---:|
| sums before the rounding (old) | 4.731 | +8.3% (+6.1 to +10.9) | 0.1240 / 0.00381 / 0.0439 / 3.38 | 94.4% |
| sums as rounded (new) | 4.501 | +3.1% (+1.7 to +4.6) | 0.0805 / 0.00159 / 0.0183 / 1.90 | 96.3% |

New over old: perplexity -4.9% (-6.7 to -3.0); KL lower by 0.0435 (0.0303 to 0.0578), at 11,390 positions lower, at 3,920
higher.

| Part (the mean of its layers' errors) | Batches, old sums | Batches, new sums | Token by token | llama.cpp |
|---|---:|---:|---:|---:|
| GDN, 30 layers | 4.12% | 1.50% | 1.52% | 3.50% |
| attention, 10 layers | 4.37% | 1.89% | 1.98% | 3.93% |
| experts, 40 layers | 2.48% | 1.13% | 1.87% | 2.25% |

- **The errors of batches are now those of single tokens or smaller.** That the experts' is even lower than with single tokens
  was not looked into.
- **The probabilities are closer to the exact ones at three positions in four.**
- **The perplexity is one draw.** Errors of this size with random signs moved it by -4.5% to +9.1%. What this
  change is judged by are the errors and the KL.

### The same correction in llama.cpp

- **llama.cpp's pull request [#31247](https://github.com/ggml-org/llama.cpp/pull/31247)** (`8fc0376`, merged on 3 November 2026)
  sums the rounded inputs in the same kernel. This engine's llama.cpp is `3cf0325` of 20 September, 1,019 commits older. With a
  newer one the engine's own rounding step would not be needed.
- **Its author measured a smaller gain** on an NVIDIA GB10 with another model: a KL 4% lower in batches, over the whole of
  WikiText-2.
- **A user of a GTX 1080 measured a loss** (the same page, 13 December): Qwen3.5-9B Q4_K_M, 40 chunks of WikiText-2, perplexity
  6.725 against 6.647 before, and 6.637 again with the correction taken out. On 657 documents of a test of their own the
  accuracy fell from 80 to 75%. That is another model and another program, and no distance from exact products was measured.
- **What follows for this engine:** the products are closer to the exact ones, which is measured here. Whether a model's answers
  get better is not shown by one text and 22 prompts. Perplexity moves by a few percent either way with errors of this size
  ([Appendix AD](#appendix-ad)), but a loss of accuracy that came back in repeated runs is more than that explains.

### Reading speed

16 tokens written after each prompt, `--max-context 40960`, old and new in turn, 3 runs each:

| Model | Prompt, tokens | Old sums: tok/s, each run (mean) | New sums | Difference | Peak VRAM, MiB: old / new |
|---|---:|---|---|---:|---|
| Qwen3.6 UD-Q4_K_M | 2,541 | 207.8 / 206.7 / 208.9 (**207.8**) | 208.1 / 209.3 / 207.4 (**208.3**) | +0.2% | 1942 / 1942 |
| Qwen3.6 UD-Q4_K_M | 3,940 | 212.0 / 211.4 / 212.1 (**211.8**) | 212.3 / 212.4 / 211.7 (**212.1**) | +0.1% | 1942 / 1942 |
| Qwen4 UD-IQ2_XS | 2,541 | 137.2 / 137.9 / 137.4 (**137.5**) | 137.9 / 137.9 / 138.3 (**138.0**) | +0.4% | 1942 / 1942 |
| Qwen4 UD-IQ2_XS | 3,940 | 120.2 / 123.5 / 123.5 (**122.4**) | 123.1 / 123.3 / 123.3 (**123.2**) | +0.7% | 1942 / 1944 |
| Qwen3.6 UD-Q4_K_M | 31,960 | 151.4 / 152.4 / 152.3 (**152.0**) | 152.6 / 152.4 / 152.4 (**152.5**) | +0.3% | 1942 / 1942 |
| Qwen4 UD-IQ2_XS | 31,960 | 93.0 / 96.8 / 96.8 (**95.5**) | 96.7 / 96.8 / 96.7 (**96.7**) | +1.3% | 1944 / 1944 |

- **No difference in reading.** In three of the first runs with the old sums, part of the model's file came from the disk: 249
  MiB for Qwen4 at 3,940 tokens, 1,648 for Qwen3.6 and 4,223 for Qwen4 at 31,960. Without them the difference is 0.2% or less
  there.
- **Writing costs the same a step.** The answers' words differ, and so do the draft's guesses. After 31,960 tokens Qwen3.6 wrote
  its 16 tokens in 8 steps with the old sums and in 10 with the new, so at 24.8 and 19.7 tok/s. Sixteen tokens are too few to
  say whether the draft guesses better or worse in general.
- **The 32,000-token prompts ran later than the rest,** 11:12 to 12:08. On the first try the token ids did not fit in one
  command-line argument, and the engine did not start. Those 12 starts left no rows in `bench.db`; `sums.txt` has them, with
  exit code 126.

### The quality gate

22 prompts, 3 attempts each, the new sums:

| Model | Passed every attempt | Before |
|---|---:|---|
| Qwen3.6 UD-Q4_K_M, `--dense-type q5_k` | 22 of 22 | 21; missed `tool_loop` |
| Qwen4 UD-IQ2_XS | 22 of 22 | 21; missed `summary_moe` |

<a id="appendix-af"></a>
## Appendix AF. The changes taken from llama.cpp, the PolyStrata project and Strata (steps U1 to U6)

**Builds to reproduce:** all are MMQ builds, in `~/2gbvram/up/`. The scripts are in [bench/2gb/up/](../bench/2gb/up/).

| Build | What it is |
|---|---|
| `build` | `ec2855d1`: the engine before U3 to U5, "before" below |
| `nbuild` | the same with the newer llama.cpp kernels: `newmmq/mmq_llama.cu` as `src/fourgbvram/mmq_llama.cu`, `newmmq/cmake.patch.py` on the tree, `-DSTRATA_MMQ_LLAMA_DIR=` a llama.cpp at `df263f8d2` (28 December 2026). Never in the engine |
| `wbuild` | U5 without the repair of the ring. Never committed |
| `xbuild` | U5 as committed, `b96ecb55` |
| `vbuild` | U4 on `wbuild`. Never committed |
| `dbuild` | the commit that added this appendix: everything that was kept |

28 December 2026, 15:28 to 29 December, 15:51 (the ML350's clock). Runs that read more than 50 MiB of the model from the disk
were made again; the tables have the repeats. `bench.db` keeps both (suites `up-*`).

### What was decided, and why

| Step | Decision | The reason in one line |
|---|---|---|
| U1, tool calls and answers the server lost | in, but for (d) | reproduced on this fork's parser; (d) concerns a model this fork does not run |
| U2, `tool_choice: none` keeps the prompt cache | in | such a request reads 22 to 30 new tokens, not 6,118 |
| U3, size classes 16,32 | in | 2 to 8% faster, the same bits, no more video memory |
| U3, the processor's share of a prompt's experts 0.70, before 0.65 | in, the owner's decision of 29 December | 3 to 5% more; it changes the rounding |
| U3, a share of 0.75 | **out** | faster than 0.70 only with Qwen3.6 at 3,940 tokens, slower at the other two lengths |
| U3, the newer llama.cpp kernels | **out**, the owner's decision of 29 December | +1% with Qwen3.6, -2% with Qwen4, another rounding, and a maintained copy of `mmq.cu` |
| U4, for IQ2_XS, IQ2_S and IQ3_XXS | in | 3 to 5% at a share of 0.70, the same bits; nothing at 0.65 |
| U4, for Q4_K, Q5_K and Q6_K | **out** | the products alone gain 3 to 9%; the Q5_K one rounds differently |
| U5, two guesses at a time for Qwen4 | in, the owner's decision of 29 December | +4.4% on average, though two of seven prompts lose 1 to 3% |
| U5 for Qwen3.6 | **out** | no gain in one run each |
| U6, more words for Qwen4's draft | **out** | its best case is 3 to 4% |

The steps left out are worth another look on other hardware: `docs/PLAN-2GB.md`, "To test again with other hardware".

### U1 and U2: the server

- **U1:** the authors' tests pass, and both models did all ten edit tasks with Claude Code (test D1, one run each).
- **U2,** after a chat of about 6,400 tokens, `none.py`. The old server read a "none" request from its first token: 6,118 tokens
  in 31.5 s with Qwen3.6 (one run). The new one, ten requests a model, five questions asked twice:

| Model | New tokens read, first time asked | Seconds to the whole answer | Replies with a call |
|---|---|---|---:|
| Qwen3.6 UD-Q4_K_M | 24 to 30 | 1.0 to 5.8 | 0 of 10 |
| Qwen4 UD-IQ2_XS | 22 to 28 | 0.7 to 11.0 | 0 of 10 |

- **One reply of Qwen3.6 holds the text of a call without the token that opens it.** The server sends it as plain text, as the
  request asked for no call. The engine bans the opening token only.

### U3: the kernels alone

`mmq/mmqspeed.cu`: a prompt batch's products by themselves, with the shapes and batch sizes of this fork. Milliseconds a set of
launches, the median of 7 blocks, 3 runs. "One" is one launch for all experts, "classes" a launch for 8, 16, 32 and more rows.

| Model | Format | Matrix | Rows / matrices | Launch | Pinned kernels: ms, each run (mean) | Newer kernels | Difference |
|---|---|---|---:|---|---|---|---:|
| Qwen3.6 | Q5_K | 4096 × 2048 | 384 / 1 | one | 2.416 / 2.425 / 2.423 (**2.421**) | 2.293 / 2.292 / 2.291 (**2.292**) | -5.4% |
| Qwen3.6 | Q5_K | 2048 × 4096 | 384 / 1 | one | 2.400 / 2.403 / 2.419 (**2.407**) | 2.298 / 2.296 / 2.305 (**2.300**) | -4.5% |
| Qwen3.6 | Q5_K | 512 × 2048 | 384 / 1 | one | 0.307 / 0.307 / 0.307 (**0.307**) | 0.294 / 0.294 / 0.294 (**0.294**) | -4.4% |
| Qwen3.6 | Q4_K | 1024 × 2048 | 684 / 24 | one | 2.226 / 2.233 / 2.233 (**2.231**) | 2.076 / 2.086 / 2.087 (**2.083**) | -6.6% |
| Qwen3.6 | Q4_K | 1024 × 2048 | 684 / 24 | classes | 1.563 / 1.564 / 1.564 (**1.564**) | 1.470 / 1.467 / 1.469 (**1.469**) | -6.1% |
| Qwen3.6 | Q5_K | 2048 × 512 | 684 / 24 | one | 1.236 / 1.238 / 1.238 (**1.237**) | 1.208 / 1.208 / 1.208 (**1.208**) | -2.4% |
| Qwen3.6 | Q5_K | 2048 × 512 | 684 / 24 | classes | 0.981 / 0.983 / 0.986 (**0.983**) | 0.834 / 0.834 / 0.834 (**0.834**) | -15.2% |
| Qwen4 | Q6_K | 4096 × 2048 | 128 / 1 | one | 0.821 / 0.821 / 0.821 (**0.821**) | 0.815 / 0.815 / 0.815 (**0.815**) | -0.7% |
| Qwen4 | Q5_K | 8192 × 2048 | 128 / 1 | one | 1.606 / 1.622 / 1.619 (**1.616**) | 1.531 / 1.530 / 1.531 (**1.530**) | -5.3% |
| Qwen4 | Q8_0 | 2048 × 2048 | 128 / 1 | one | 0.387 / 0.387 / 0.388 (**0.387**) | 0.308 / 0.307 / 0.308 (**0.308**) | -20.5% |
| Qwen4 | IQ2_XS | 1024 × 2048 | 272 / 24 | one | 1.959 / 1.965 / 1.952 (**1.959**) | 1.712 / 1.712 / 1.711 (**1.712**) | -12.6% |
| Qwen4 | IQ2_XS | 1024 × 2048 | 272 / 24 | classes | 1.140 / 1.144 / 1.142 (**1.142**) | 1.103 / 1.104 / 1.107 (**1.105**) | -3.2% |
| Qwen4 | IQ2_S | 1024 × 2048 | 272 / 24 | one | 1.963 / 1.970 / 1.957 (**1.963**) | 1.717 / 1.718 / 1.718 (**1.718**) | -12.5% |
| Qwen4 | IQ2_S | 1024 × 2048 | 272 / 24 | classes | 1.146 / 1.147 / 1.146 (**1.146**) | 1.125 / 1.125 / 1.130 (**1.127**) | -1.7% |
| Qwen4 | IQ2_S | 2048 × 512 | 272 / 24 | one | 1.009 / 1.012 / 1.006 (**1.009**) | 0.868 / 0.868 / 0.868 (**0.868**) | -14.0% |
| Qwen4 | IQ2_S | 2048 × 512 | 272 / 24 | classes | 0.638 / 0.637 / 0.640 (**0.639**) | 0.587 / 0.586 / 0.587 (**0.587**) | -8.1% |
| Qwen4 | IQ3_XXS | 2048 × 512 | 272 / 24 | one | 0.978 / 0.984 / 0.978 (**0.980**) | 0.861 / 0.861 / 0.862 (**0.861**) | -12.1% |
| Qwen4 | IQ3_XXS | 2048 × 512 | 272 / 24 | classes | 0.643 / 0.644 / 0.644 (**0.644**) | 0.586 / 0.585 / 0.586 (**0.586**) | -9.0% |
| Qwen3.6 | Q4_K | 1024 × 2048 | 684 / 24 | their own rule | – | 1.855 / 1.854 / 1.855 (**1.855**) | – |
| Qwen3.6 | Q5_K | 2048 × 512 | 684 / 24 | their own rule | – | 0.998 / 0.998 / 0.998 (**0.998**) | – |
| Qwen4 | IQ2_XS | 1024 × 2048 | 272 / 24 | their own rule | – | 1.215 / 1.215 / 1.215 (**1.215**) | – |
| Qwen4 | IQ2_S | 1024 × 2048 | 272 / 24 | their own rule | – | 1.219 / 1.219 / 1.219 (**1.219**) | – |
| Qwen4 | IQ2_S | 2048 × 512 | 272 / 24 | their own rule | – | 0.621 / 0.620 / 0.621 (**0.621**) | – |
| Qwen4 | IQ3_XXS | 2048 × 512 | 272 / 24 | their own rule | – | 0.625 / 0.625 / 0.625 (**0.625**) | – |

- **The classes gain more than the newer kernels:** 21 to 43% on the experts' products.
- **The newer kernels' own rule for the width of a launch** (from the average matrix, not the busiest) lies between the two:
  1.86 ms for Q4_K, where one launch takes 2.08 and the classes 1.47. So their gain on Pascal is mostly had without them.
- **Both are correct:** `fourgbvram_mmq_paths_test` gives errors of 1.2 to 1.4% in all formats with the newer kernels too, and
  the size-class test passes its 48 cases.

### U3: whole prompts

16 tokens written after each prompt, `--max-context 40960`, the ways in turn, tokens/s of the prompt read: each run (mean).
`u3.sh`.

| Model | Prompt, tokens | Before | Classes 16,32 | Classes, share 0.70 | Classes, share 0.75 | Classes, newer kernels |
|---|---:|---|---|---|---|---|
| Qwen3.6 | 2,541 | 207.7 / 209.3 / 209.5 (**208.8**) | 215.6 / 217.2 / 215.2 (**216.0**) | 226.9 / 224.4 / 225.2 (**225.5**) | 221.0 / 222.0 / 220.0 (**221.0**) | 219.3 / 218.7 / 219.2 (**219.1**) |
| Qwen3.6 | 3,940 | 212.6 / 212.4 / 212.2 (**212.4**) | 219.6 / 220.5 / 219.4 (**219.8**) | 231.3 / 230.5 / 230.8 (**230.9**) | 234.9 / 235.2 / 235.0 (**235.0**) | 222.6 / 223.0 / 222.4 (**222.7**) |
| Qwen3.6 | 31,960 | 152.8 / 152.6 / 152.9 (**152.8**) | 156.5 / 156.5 / 156.6 (**156.5**) | 161.4 / 161.4 / 161.4 (**161.4**) | 157.6 / 157.5 / 157.4 (**157.5**) | 158.1 / 158.3 / 158.2 (**158.2**) |
| Qwen4 | 2,541 | 138.0 / 137.5 / 137.7 (**137.7**) | 148.5 / 147.8 / 148.3 (**148.2**) | 145.4 / 146.3 / 145.3 (**145.7**) | – | 144.4 / 145.6 / 145.3 (**145.1**) |
| Qwen4 | 3,940 | 123.5 / 122.7 / 123.0 (**123.1**) | 132.5 / 132.2 / 131.9 (**132.2**) | 133.3 / 133.1 / 133.1 (**133.2**) | – | 129.7 / 129.9 / 129.7 (**129.8**) |
| Qwen4 | 31,960 | 96.6 / 96.7 / 96.8 (**96.7**) | 102.3 / 102.2 / 102.4 (**102.3**) | 101.3 / 101.1 / 101.0 (**101.1**) | – | 100.7 / 100.5 / 100.8 (**100.7**) |

- **Against "before":** the classes +2.4 to 3.5% with Qwen3.6, +5.8 to 7.6% with Qwen4. With 0.70 as well, +5.6 to 8.7% with
  Qwen3.6; Qwen4 gains nothing more, until U4.
- **Why 0.75 is out:** at 31,960 tokens it gives back most of the gain. Single runs at 3,940 tokens went on to 0.80: 219.3 tok/s
  with Qwen3.6 and 116.9 with Qwen4, slower than at 0.70 (231.2 and 133.2). Shares of 0.45 to 0.60 were slower than 0.65 too.
- **More classes gain nothing:** 8,16,32 and 4,8,16,32,48 read within 0.5% of 16,32 (one run each, both models, 3,940 and
  31,960 tokens).
- **Peak video memory is the same,** 1,942 to 1,944 MiB in all of them.
- **Why the newer kernels gain so little in a whole prompt:** the products are 2 to 15% faster by themselves, but the card
  waits for experts that come over the bus. Why Qwen4 loses 2% was not looked into.
- **Not measured:** the newer kernels' quality gate. They were out on speed before it was due.
- **The classes change nothing in the answers:** the same tokens and probabilities to the last digit on five prompts up to
  119,960 tokens, both models, with the draft and without (`rows/bits.py`).

### U3: does the larger share harm the answers?

- **It changes them.** An expert that the processor computes rounds differently from the card's.
- **Neither better nor worse, as far as is known.** In [Appendix M](#appendix-m)'s sweep the borderline prompt `tool_loop`
  passed at 0.7 and 0.75 and failed at 0.65, for reasons of rounding alone.
- **With 0.70 both models pass the quality gate:** the last part of this appendix.

### U4: the processor's products for several tokens

- **The count that decides** (`uses.patch.py`, a prompt of 3,940 tokens, share 0.65): the processor's experts have few tokens
  each. With Qwen3.6 23% have one token, 39% two or fewer, 48% four or more. With Qwen4 38% have one, 61% two or fewer, 23%
  four or more.
- **The products alone** (`cpu8/cpu8.cpp`, 10 threads, nanoseconds a weight row and token, the mean of 3 runs; "eight tokens"
  are the kernels of the PolyStrata project):

| Matrix | Kernel | 2 tokens | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Q4_K gate, up | before | 134.7 | 120.8 | 111.2 | 117.8 | 110.9 | 109.0 | 107.5 |
| | eight tokens | 120.2 | 114.4 | 107.5 | 105.7 | 105.9 | 103.8 | 103.2 |
| Q5_K down | before | 48.1 | 40.2 | 38.4 | 39.9 | 37.9 | 36.8 | 34.5 |
| | eight tokens (other bits) | 42.0 | 37.1 | 36.7 | 34.1 | 34.6 | 32.9 | 31.8 |
| Q6_K down | before | 44.5 | 33.7 | 32.3 | 33.1 | 30.8 | 28.8 | 28.0 |
| | eight tokens | 40.2 | 32.8 | 30.9 | 29.5 | 28.1 | 27.3 | 28.2 |
| IQ2_XS gate, up | before | 207.6 | 186.3 | 153.7 | 184.6 | 169.5 | 166.3 | 154.0 |
| | eight tokens | 205.9 | 154.8 | 126.5 | 118.3 | 105.8 | 113.1 | 109.2 |
| | unpacked rows | 168.9 | 166.2 | 163.3 | 164.4 | 161.3 | 162.7 | 163.2 |
| IQ2_S gate, up | before | 210.9 | 170.6 | 163.5 | 204.2 | 174.6 | 165.4 | 161.6 |
| | eight tokens | 223.0 | 166.9 | 139.9 | 128.6 | 119.4 | 115.0 | 113.5 |
| IQ3_XXS down | before | 71.4 | 54.5 | 48.3 | 61.1 | 54.1 | 50.1 | 46.1 |
| | eight tokens | 61.0 | 45.5 | 41.5 | 36.2 | 35.6 | 32.3 | 31.6 |
| | unpacked rows | 48.0 | 46.7 | 45.8 | 45.2 | 44.7 | 44.0 | 43.9 |

- **What went in:** the unpacked rows also for two tokens, those of the PolyStrata project from three on, for Qwen4's three
  formats. One call for a layer's experts takes 8,475 µs, before 9,397 (-10%).
- **What stayed out:** the Q4_K, Q5_K and Q6_K kernels. Most of their gain is at two tokens, and Q5_K's change the bits.
- **Prompts, Qwen4,** old and new in turn, tokens/s of the prompt read (`u4.sh`):

| Prompt, tokens | Launch, processor's share | Old products: tok/s, each run (mean) | U4's | Difference |
|---:|---|---|---|---:|
| 2,541 | one launch, 0.65 | 138.3 / 136.7 / 137.8 (**137.6**) | 137.8 / 137.4 / 137.7 (**137.6**) | +0.0% |
| 2,541 | classes, 0.65 | 148.4 / 147.3 / 148.2 (**148.0**) | 148.3 / 148.3 / 148.0 (**148.2**) | +0.2% |
| 2,541 | classes, 0.70 | 146.5 / 146.5 / 146.0 (**146.3**) | 154.5 / 154.3 / 153.3 (**154.0**) | +5.3% |
| 3,940 | one launch, 0.65 | 123.2 / 122.6 / 123.3 (**123.0**) | 123.0 / 122.9 / 123.0 (**123.0**) | -0.1% |
| 3,940 | classes, 0.65 | 132.4 / 131.9 / 132.0 (**132.1**) | 132.3 / 131.7 / 132.1 (**132.0**) | -0.1% |
| 3,940 | classes, 0.70 | 133.9 / 132.9 / 133.2 (**133.3**) | 138.3 / 137.8 / 137.7 (**137.9**) | +3.4% |
| 31,960 | classes, 0.70 | 100.9 / 101.0 / 100.9 (**100.9**) | 105.4 / 105.4 / 105.3 (**105.4**) | +4.4% |

- **At 0.65 the card is the slower side, so a faster processor gains nothing.** At 0.70 the two are even again. That is why U4
  went in only with the larger share. In single runs with the new kernels 0.75 gave 135.1 tok/s and 0.80 gave 127.1.
- **Writing is as fast as before,** tokens/s, 128 tokens at most:

| Prompt | Old products: tok/s, each run (mean) | U4's | Difference |
|---|---|---|---:|
| p1 | 20.7 / 20.6 / 20.5 (**20.6**) | 20.8 / 20.8 / 20.8 (**20.8**) | +0.8% |
| p2 | 27.2 / 26.9 / 27.2 (**27.1**) | 27.0 / 27.2 / 27.2 (**27.1**) | +0.1% |
| p3 | 22.5 / 22.5 / 22.4 (**22.5**) | 22.5 / 22.4 / 22.5 (**22.5**) | -0.0% |
| s1 | 22.9 / 22.5 / 22.5 (**22.6**) | 22.9 / 23.0 / 22.9 (**22.9**) | +1.3% |
| c1 | 21.7 / 21.1 / 21.4 (**21.4**) | 21.4 / 20.6 / 20.8 (**20.9**) | -2.3% |
| c2 | 26.9 / 26.9 / 27.1 (**27.0**) | 27.0 / 27.1 / 27.1 (**27.1**) | +0.3% |
| c3 | 20.7 / 21.3 / 20.8 (**20.9**) | 21.1 / 21.1 / 20.6 (**20.9**) | +0.1% |

  After 119,960 tokens, from a saved session: 20.9 / 21.4 / 21.5 before, 20.7 / 21.5 / 21.5 now.
- **The same bits:** five prompts, with the draft and without; `quant_selftest` and `fourgbvram_cpu_experts_test` pass.

### U5: two guesses at a time for Qwen4

Windows of 2 (one guess, the draft's input normed a stream at a time) against windows of 3 (two guesses, normed as one row),
both with the card's own settings. Tokens/s written, 128 tokens at most (`u5c.sh`):

| Prompt | One guess: tok/s, each run (mean) | Two guesses | Difference |
|---|---|---|---:|
| p1 | 21.1 / 21.2 / 21.2 (**21.2**) | 20.6 / 20.6 / 20.6 (**20.6**) | -2.6% |
| p2 | 23.9 / 23.7 / 23.8 (**23.8**) | 26.9 / 27.2 / 26.8 (**27.0**) | +13.3% |
| p3 | 21.9 / 21.9 / 21.9 (**21.9**) | 22.5 / 22.5 / 22.2 (**22.4**) | +2.3% |
| s1 | 22.3 / 22.3 / 22.3 (**22.3**) | 22.9 / 22.5 / 22.8 (**22.7**) | +1.9% |
| c1 | 21.3 / 21.3 / 21.3 (**21.3**) | 21.3 / 20.9 / 20.9 (**21.0**) | -1.2% |
| c2 | 24.1 / 24.0 / 24.1 (**24.0**) | 27.1 / 27.0 / 27.1 (**27.1**) | +12.7% |
| c3 | 19.9 / 20.2 / 20.2 (**20.1**) | 21.0 / 21.0 / 20.9 (**21.0**) | +4.4% |

- **The plan's bar was more speed on each of p1 to p3 and c1 to c3.** p1 and c1 miss it. It was kept for the average.
- **After a long context,** from saved sessions, 128 tokens, before the repair of the ring:

| Context, tokens | One guess: tok/s, each run (mean) | Two guesses | Difference |
|---:|---|---|---:|
| 31,960 | 19.3 / 19.0 / 18.9 (**19.1**) | 19.0 / 20.3 / 20.8 (**20.0**) | +5.1% |
| 63,960 | 19.5 / 19.5 / 19.5 (**19.5**) | 20.6 / 20.5 / 21.0 (**20.7**) | +6.1% |
| 119,960 | 19.2 / 19.5 / 19.6 (**19.4**) | 21.0 / 21.0 / 19.4 (**20.5**) | +5.4% |

- **Two guesses need room.** Each place of a window kept its own copy of the recurrent state, 66 MB; with two copies the engine
  did not start (12 of 12 tries). Both now share one (`Options::snap_places`).
- **The input normed as one row** changes nothing with one guess at a time. With two, one run each, it gave +2.2% on p2 and c3
  and +2.8% on s1, -3.9% on p1.
- **The fault that was found:** an answer that went on from a saved system prompt differed from the same one read from its
  start, from the 18th token on, in the probabilities only (-0.82 for -0.71 at one place). It needed two guesses and a window
  run in halves. A wrong second guess overwrote the oldest row of the ring that holds the newest 4,096 positions, and Qwen4's
  sparse attention still read that row from the card. The 16 oldest rows are now read from RAM (`kSplitSpare`).
- **After the repair:** the same tokens and probabilities at 119,960 tokens in 12 of 12 comparisons, from a saved system
  prompt and after twelve turns; the quality gate 22 of 22; a peak of 1,966 of 1,992 MiB.
- **Qwen3.6 keeps one guess.** p3 43.8 for 44.0 tok/s, 39.2 for 42.7 after 2,541 tokens (one run each). Three of its eight runs
  read the model from the disk and say nothing about p1 and p2.

### U6: more words for Qwen4's draft

The most U6 could give, measured with the real rows instead of the 2-bit copy, in a short context where they fit (`u6.sh`, one
run each, tokens/s written):

| Rows of the output matrix on the card | p1 | p2 | p3 | Mean gain |
|---:|---:|---:|---:|---:|
| 8,192 (today) | 21.2 | 23.8 | 21.8 | |
| 24,576 | 21.8 | 24.8 | 22.4 | +3.4% |
| 40,960 | 21.5 | 24.4 | 22.8 | +2.8% |

U6 adds a second step that scores the best few again, so it can only gain less. It also needs video memory that is not free in a
long context.

### What was kept, together

The engine with its own settings, no switch given, against `xbuild` (U5 alone). `decide.sh`.

| Model | Prompt, tokens | U5 alone: tok/s, each run (mean) | As decided | Difference | Peak VRAM, MiB: before / now |
|---|---:|---|---|---:|---|
| Qwen3.6 | 2,541 | 209.5 / 209.5 / 208.7 (**209.2**) | 224.0 / 224.7 / 225.3 (**224.7**) | +7.4% | 1942 / 1942 |
| Qwen3.6 | 3,940 | 211.7 / 211.6 / 212.3 (**211.9**) | 230.9 / 231.2 / 229.9 (**230.7**) | +8.9% | 1942 / 1942 |
| Qwen4 | 2,541 | 137.9 / 137.8 / 137.1 (**137.6**) | 153.7 / 153.6 / 154.1 (**153.8**) | +11.8% | 1944 / 1946 |
| Qwen4 | 3,940 | 122.8 / 122.8 / 122.6 (**122.7**) | 137.5 / 136.8 / 137.0 (**137.1**) | +11.7% | 1948 / 1944 |

- **Nothing had to be read from the disk** but 16 MiB in one run of the old build.
- **The defaults do what the settings by hand did:** against `xbuild` with `STRATA_FOURGBVRAM_STAGED_TILES=16,32` and
  `--cpu-share 0.7` the same tokens and probabilities to the last digit, on p1, p2, p3, c3 and the prompt of 119,960 tokens,
  both models, with the draft and without. So U4 changes no bit either.
- **An answer from a saved start is the one read from its first token,** both models, for another question and after twelve
  turns (`ck/same_from_start.py`). Peak video memory there: 1,960 MiB with Qwen3.6, 1,966 with Qwen4.
- **The unit test of the processor's products passes** (`fourgbvram_cpu_experts_test`, 1,013,760 values).
- **The quality gate,** 22 prompts, 3 attempts each:

| Model | Passed every attempt |
|---|---:|
| Qwen3.6 UD-Q4_K_M, `--dense-type q5_k` | 22 of 22 |
| Qwen4 UD-IQ2_XS | 22 of 22 |

### The distance from llama.cpp, again

`dist.sh` and `dist_tables.py`, 29 December, 15:55 to 17:58, one run each (the same setting gives the same bits; one pass was
made twice and did). The builds are `dbuild`, and `dlbuild`, which is `dbuild` with `ll/stages.patch.py`'s recorder. The text is
E2's ([Appendix Z](#appendix-z)), positions 1,023 to 16,382. In the first four pairs of rows only the first 1,024 tokens are
read in batches and the rest one by one. The intervals are 95%, from a bootstrap over blocks of 256 positions.

| Model | Against | Engine of | KL, mean / median | Over 1 nat | Same likeliest token | Perplexity, reference → engine | Engine over reference |
|---|---|---|---|---:|---:|---|---|
| Qwen4 UD-IQ2_XS | llama.cpp | 24 December | 0.0094 / 0.00135 | 0 | 97.1% | 2.539 → 2.540 | +0.1% (-0.2 to +0.3) |
| | | now | 0.0094 / 0.00136 | 0 | 97.2% | 2.539 → 2.539 | +0.0% (-0.2 to +0.3) |
| Qwen3.6 UD-Q4_K_M | llama.cpp, the same weights (Q5_K) | 24 December | 0.1255 / 0.00361 | 306 | 94.8% | 4.361 → 4.510 | +3.4% (+1.3 to +6.1) |
| | | now | 0.1237 / 0.00389 | 310 | 94.5% | 4.361 → 4.530 | +3.9% (+2.0 to +6.2) |
| Qwen3.6 UD-Q4_K_M | llama.cpp, the file as it is | 24 December | 0.1553 / 0.00627 | 371 | 93.5% | 4.206 → 4.510 | +7.2% (+4.6 to +10.3) |
| | | now | 0.1520 / 0.00658 | 377 | 93.5% | 4.206 → 4.530 | +7.7% (+4.8 to +10.9) |
| Qwen3.6 UD-Q4_K_M | the exact reading | 24 December | 0.0894 / 0.00175 | 205 | 96.1% | 4.367 → 4.510 | +3.3% (+1.5 to +5.4) |
| | | now | 0.0884 / 0.00182 | 231 | 95.8% | 4.367 → 4.530 | +3.7% (+1.8 to +6.1) |
| Qwen3.6, all in batches | llama.cpp, the file as it is | 28 December, share 0.65 | 0.1489 / 0.00634 | 361 | 93.6% | 4.206 → 4.501 | +7.0% (+4.2 to +10.1) |
| | | now, share 0.70 | 0.1440 / 0.00610 | 350 | 93.8% | 4.206 → 4.468 | +6.2% (+3.7 to +9.0) |
| Qwen3.6, all in batches | the exact reading | 28 December, share 0.65 | 0.0805 / 0.00159 | 213 | 96.3% | 4.367 → 4.501 | +3.1% (+1.8 to +4.6) |
| | | now, share 0.70 | 0.0829 / 0.00152 | 207 | 96.2% | 4.367 → 4.468 | +2.3% (+0.7 to +4.3) |

What changed, the engine now against the engine before, on the same positions:

| Reading | KL, change (95%) | Perplexity, change (95%) |
|---|---|---|
| Qwen4, against llama.cpp | +0.0000 (-0.0003 to +0.0003) | -0.0% (-0.2 to +0.1) |
| Qwen3.6, against llama.cpp with the same weights | -0.0018 (-0.0115 to +0.0080) | +0.4% (-1.3 to +2.2) |
| Qwen3.6, against the exact reading | -0.0010 (-0.0088 to +0.0071) | +0.4% (-1.2 to +2.2) |
| Qwen3.6, all in batches, share 0.65 to 0.70, against the exact reading | +0.0024 (-0.0064 to +0.0111) | -0.7% (-2.3 to +0.8) |

- **No change is larger than its uncertainty.** That is no proof of none: a small one could hide in these intervals.
- **The larger share makes the experts' own error a little larger,** 1.16% for 1.13% (the mean of 40 layers). GDN and attention
  stay at 1.50 and 1.89%.
- **Do not set the two llama.cpp rows of Qwen3.6 against each other.** One runs the file as it is, the other the engine's own
  Q5_K weights. The script first made only the former, which has no 0.1255 beside it; part `q36w` was added for that.

<a id="appendix-ag"></a>
## Appendix AG. Qwen4 UD-Q3_K_XL beside UD-IQ2_XS

**Builds to reproduce:** `up/dbuild` of [Appendix AF](#appendix-af), the engine of `55926d93`, an MMQ build. The scripts are
in [bench/2gb/q3/](../bench/2gb/q3/): `q3.sh` (speed, distance, gate), `long.py` and `deep.py` (119,960 tokens),
`q3_tables.py` (the tables). 30 December 2026, 07:22 to 14:13 (the ML350's clock), with other tests between the runs, never
beside them. Suites `q3-speed`, `q3-dist`, `q3-long` and `dec-gate`; logs in `~/2gbvram/q3/`.

UD-Q3_K_XL ran with `--dense-type q5_k`, which it needs to fit, and UD-IQ2_XS with no flag. p1 to p3, plong and c3 wrote up to
128 tokens, a32000 64. In the tables `xl` is UD-Q3_K_XL, `iq2` UD-IQ2_XS, and `plain` is without the draft.

### Speed

| Test | Prompt, tokens | Writing, tok/s, 3 runs | Mean | Reading, tok/s, 3 runs | Mean | Peak, MiB | Guesses right | Answers |
|---|---:|---|---:|---|---:|---:|---:|---|
| xl/p1/draft | 21 | 22.3 / 22.4 / 22.4 | **22.4** | 30.3 / 28.5 / 28.7 | **29.2** | 1888 | 26 of 42 / 26 of 42 / 26 of 42 | alike, as without the draft |
| xl/p1/plain | 21 | 19.1 / 19.3 / 19.2 | **19.2** | 30.4 / 29.6 / 30.5 | **30.2** | 1870 | – | alike |
| xl/p2/draft | 22 | 25.9 / 25.7 / 25.6 | **25.8** | 29.6 / 30.7 / 30.1 | **30.1** | 1888 | 71 of 89 / 65 of 84 / 65 of 84 | alike, as without the draft |
| xl/p2/plain | 22 | 19.2 / 19.3 / 19.3 | **19.3** | 31.0 / 31.0 / 29.7 | **30.6** | 1870 | – | alike |
| xl/p3/draft | 18 | 22.7 / 23.1 / 23.3 | **23.0** | 27.6 / 27.4 / 28.1 | **27.7** | 1888 | 68 of 110 / 68 of 110 / 68 of 110 | alike, as without the draft |
| xl/p3/plain | 18 | 19.3 / 19.3 / 19.3 | **19.3** | 27.5 / 27.7 / 28.4 | **27.9** | 1870 | – | alike |
| xl/plong/draft | 2,541 | 23.3 / 23.4 / 23.4 | **23.3** | 136.5 / 135.8 / 136.5 | **136.3** | 1872 | 71 of 93 / 71 of 93 / 71 of 93 | alike |
| xl/c3/draft | 3,940 | 26.6 / 28.8 / 26.3 | **27.2** | 123.3 / 122.5 / 123.8 | **123.2** | 1872 | 63 of 65 / 80 of 83 / 63 of 65 | alike |
| xl/a32000/draft | 31,960 | 28.1 / 28.3 / 28.4 | **28.3** | 95.5 / 95.7 / 95.8 | **95.7** | 1872 | 42 of 42 / 42 of 42 / 42 of 42 | alike |
| iq2/p1/draft | 21 | 20.4 / 20.9 / 20.7 | **20.6** | 30.5 / 31.0 / 30.5 | **30.7** | 1962 | 23 of 34 / 23 of 34 / 23 of 34 | alike, as without the draft |
| iq2/p1/plain | 21 | 19.1 / 19.1 / 19.0 | **19.1** | 32.6 / 32.3 / 32.9 | **32.6** | 1942 | – | alike |
| iq2/p2/draft | 22 | 26.4 / 27.1 / 27.1 | **26.9** | 32.1 / 32.5 / 32.6 | **32.4** | 1962 | 74 of 95 / 74 of 89 / 74 of 92 | alike, as without the draft |
| iq2/p2/plain | 22 | 19.1 / 19.2 / 19.3 | **19.2** | 32.7 / 33.0 / 33.1 | **32.9** | 1942 | – | alike |
| iq2/p3/draft | 18 | 22.2 / 22.5 / 22.6 | **22.4** | 30.1 / 30.4 / 30.7 | **30.4** | 1962 | 65 of 104 / 65 of 102 / 65 of 102 | alike, as without the draft |
| iq2/p3/plain | 18 | 19.2 / 19.3 / 19.1 | **19.2** | 30.9 / 30.2 / 30.0 | **30.4** | 1942 | – | alike |
| iq2/plong/draft | 2,541 | 25.1 / 26.9 / 26.9 | **26.3** | 151.2 / 152.9 / 151.6 | **151.9** | 1948 | 79 of 91 / 80 of 88 / 80 of 88 | alike |
| iq2/c3/draft | 3,940 | 23.0 / 23.1 / 23.1 | **23.1** | 136.8 / 135.6 / 137.9 | **136.8** | 1946 | 67 of 86 / 67 of 87 / 67 of 87 | alike |
| iq2/a32000/draft | 31,960 | 24.7 / 24.8 / 24.8 | **24.7** | 104.8 / 105.3 / 105.3 | **105.1** | 1948 | 40 of 47 / 40 of 47 / 40 of 47 | alike |

- **Nothing disturbed these runs:** none failed, the most that one read from the disk was 58 MiB, and other programs used 0.15
  of a processor thread at most. A file's three answers were alike, and on p1 to p3 the draft's was the one without it.
- **UD-Q3_K_XL's 27.2 tok/s after c3 is the speed of a copy.** Its answer copies the prompt's code instead of explaining it,
  and a copy is easy to guess. The prompt's ending is at fault ([Appendix AH](#appendix-ah)).

### 119,960 tokens

One process read the prompt from its first token (one run) and saved the session; three more brought it back and wrote 128
tokens (`long.py`). Between these processes other tests used the machine, and pushed the model's file out of the page cache. So
the three were made again back to back, after a run that was not counted (`deep.py`, runs 11 to 13 in `bench.db`):

| | UD-Q3_K_XL | UD-IQ2_XS |
|---|---|---|
| Prompt read, tok/s (seconds) | 84.02 (1,428) | 91.90 (1,305) |
| Decode where it was read, tok/s | 18.4 | 17.0 |
| Decode, `long.py`, tok/s | 18.7 / 18.7 / 18.2, mean **18.5** | 19.1 / 19.3 / 19.3, mean **19.3** |
| Read from the disk by each, MiB | 6,609 / 4,967 / 10,408 | 13,006 / 6,293 / 4,018 |
| Decode, `deep.py`, tok/s | 18.7 / 18.9 / 19.1, mean **18.9** | 18.3 / 18.7 / 17.1, mean **18.0** |
| Read from the disk by each, MiB | 738 / 0 / 0 | 271 / 857 / 33 |
| Other programs' processor threads | 0.17 / 0.08 / 0.18 | 0.77 / 0.29 / 0.49 |
| Guesses right, `deep.py` | 66 of 102 / 66 of 102 / 65 of 94 | 64 of 83 / 64 of 86 / 51 of 68 |
| The same 128 tokens every time | yes | yes |

- **UD-IQ2_XS read this prompt at 85.2 tok/s before 29 December,** so section 4.30's changes are worth 8% at this length too.
- **It wrote at 21.2 tok/s on 29 December** (suite `i4`, test `u4-new`, from the session saved on 23 December). The engine of
  today reads the prompt with another rounding, writes another answer, and fewer of its guesses are right: now 64
  of 84, then 71 of 83.
- **The run that was not counted** shows a cold start: UD-Q3_K_XL read 18,641 MiB from the disk, 7,940 of them while it wrote,
  and wrote at 6.3 tok/s.

### Distance from UD-Q4_K_M

Test E2's 16,384 tokens of code, positions 1,023 to 16,382. The reference is llama.cpp with UD-Q4_K_M as it is, made again; its
values are those of 24 December. One run each, as a pass gives the same bits every time. The intervals are 95%, from a bootstrap
over blocks of 256 positions:

| File | KL to UD-Q4_K_M, mean / median | Over 1 nat | Same likeliest token | Perplexity, UD-Q4_K_M → file | File over UD-Q4_K_M |
|---|---|---:|---:|---|---|
| Qwen4 UD-Q3_K_XL, `--dense-type q5_k` | 0.0405 / 0.00403 | 40 | 94.4% | 2.566 → 2.539 | -1.1% (-1.9 to -0.3) |
| Qwen4 UD-IQ2_XS | 0.0895 / 0.01135 | 164 | 91.7% | 2.566 → 2.539 | -1.0% (-2.3 to +0.2) |
| Qwen4 UD-IQ2_XS, the engine of 24 December | 0.0887 / 0.01138 | 157 | 91.7% | 2.566 → 2.540 | -1.0% (-2.3 to +0.2) |

UD-Q3_K_XL against UD-IQ2_XS, on the same positions: KL -0.0490 (-0.0562 to -0.0422), the same likeliest token at 2.68 points
more of the positions (+2.12 to +3.23), perplexity 0.0% (-0.9 to +0.9).

- **What this does not show:** UD-Q4_K_M is itself quantized, and no larger file was measured. UD-Q3_K_XL was not set against
  llama.cpp with the same file; the engine is as close to llama.cpp with two other Qwen4 files as section 4.23 says.

### Quality gate

UD-Q3_K_XL passed 22 of 22 prompts, all 66 attempts, in 488 s; UD-IQ2_XS on 29 December the same, in 494 s.

<a id="appendix-ah"></a>
## Appendix AH. Qwen4 UD-Q4_K_M, the option `--dense-q6-mib`, and a test prompt with a wrong ending

**Builds to reproduce:** `q6/build`, an MMQ build of the commit that added this appendix. Without the option it computes the
same as `up/dbuild` of [Appendix AF](#appendix-af), to the bit; that build made the first runs with UD-Q4_K_M (suites
`q3-speed` and `dec-gate`). The scripts are in [bench/2gb/q6/](../bench/2gb/q6/): `q6.sh` (the checks, the distance, the
speeds, the gate, the longest prompt), `tools.sh` (`tool_loop`), `c3.sh` with `llanswer.cpp` (the odd answers), `q6_tables.py`
and `c3_tables.py` (the tables). The first runs are `q3.sh`'s with `MODELS=q4km` ([bench/2gb/q3/](../bench/2gb/q3/)), and
`errors.py` in [bench/2gb/imat/](../bench/2gb/imat/) worked out the matrices' errors. 30 December 2026, 15:18, to 31 December,
00:38, and the longest prompt from 09:27 to 09:54 (the ML350's clock), with other tests between the runs, never beside them.
Logs in `~/2gbvram/q6/` and `~/2gbvram/imat/`.

In the tables `q4km` is UD-Q4_K_M and `xl` UD-Q3_K_XL, both with `--dense-type q5_k`. "With it" means with `--dense-q6-mib` as
well.

### The first runs with UD-Q4_K_M (suite q3-speed)

| Test | Prompt, tokens | Writing, tok/s, 3 runs | Mean | Reading, tok/s, 3 runs | Mean | Peak, MiB | Guesses right | Answers |
|---|---:|---|---:|---|---:|---:|---:|---|
| q4km/p1/draft | 21 | 21.1 / 21.3 / 20.8 | **21.0** | 32.0 / 32.2 / 32.0 | **32.1** | 1898 | 23 of 39 / 23 of 39 / 23 of 38 | alike, as without the draft |
| q4km/p1/plain | 21 | 20.2 / 20.3 / 20.2 | **20.2** | 31.0 / 30.9 / 31.7 | **31.2** | 1902 | – | alike |
| q4km/p2/draft | 22 | 26.9 / 25.0 / 27.2 | **26.4** | 32.2 / 32.3 / 29.8 | **31.4** | 1898 | 73 of 90 / 57 of 70 / 73 of 90 | alike, as without the draft |
| q4km/p2/plain | 22 | 20.2 / 20.2 / 20.3 | **20.2** | 32.5 / 32.8 / 32.3 | **32.5** | 1902 | – | alike |
| q4km/p3/draft | 18 | 20.5 / 24.9 / 22.3 | **22.6** | 11.7 / 29.8 / 29.7 | **23.7** | 1898 | 69 of 101 / 69 of 100 / 69 of 101 | alike, as without the draft |
| q4km/p3/plain | 18 | 20.2 / 20.3 / 20.3 | **20.3** | 30.1 / 28.6 / 28.6 | **29.1** | 1902 | – | alike |
| q4km/plong/draft | 2,541 | 24.2 / 24.1 / 23.8 | **24.1** | 127.2 / 127.4 / 127.2 | **127.3** | 1884 | 68 of 86 / 68 of 87 / 68 of 88 | alike |
| q4km/c3/draft | 3,940 | 24.9 / 25.1 / 24.6 | **24.9** | 113.7 / 114.4 / 113.8 | **114.0** | 1884 | 67 of 80 / 67 of 80 / 67 of 80 | alike |
| q4km/a32000/draft | 31,960 | 26.0 / 26.2 / 26.3 | **26.2** | 90.5 / 90.7 / 90.8 | **90.7** | 1884 | 37 of 39 / 38 of 40 / 38 of 40 | alike |

- **p3's first run was slow,** reading and writing. The records show no cause: it read 2 MiB from the disk, and other programs
  used 0.02 of a processor thread. No other run read more than 40 MiB.

### The option, and why it takes the smallest matrices first

`--dense-type q5_k` quantizes 250 matrices of the layers again, which the file has in Q8_0 (8.5 bits a weight). In Q5_K they
have 5.5. All of them in Q6_K (6.6 bits) take 178 MiB more, which the card does not have ([Appendix M](#appendix-m)).
`--dense-q6-mib N` gives Q6_K to as many as N MiB hold, the smallest first. Of two as large, the one whose output goes
straight into the running state comes first. The draft's block stays in Q5_K: its errors cost guesses, not answers.

`errors.py` worked out from the file's weights, without running the model, how large an error each matrix makes: the error of
its product as a share of the product's own size, with inputs as large as Unsloth's importance data for Qwen4 says. The file
keeps two of the engine's matrices of a GDN layer in one (`attn_qkv_gate`), so they are 220 here:

| Matrices | How many | Weights, millions | Error of a product in Q5_K | In Q6_K | Share of all the squared error, in Q5_K | MiB more in Q6_K |
|---|---:|---:|---:|---:|---:|---:|
| `attn_k`, `attn_v` | 20 | 21 | 4.3% | 2.3% | 11% | 2.7 |
| the shared experts (`ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`) | 120 | 126 | 3.9% | 2.0% | 54% | 15.9 |
| `attn_output`, `ssm_out` | 40 | 336 | 3.8% | 2.0% | 18% | 42.5 |
| `attn_q`, `attn_qkv_gate` | 40 | 923 | 3.8% | 1.9% | 17% | 116.9 |

- **A matrix's error hardly depends on its size,** so a MiB spent on a small one removes the most.
- **62 MiB are enough for the first three rows,** 180 matrices. The squared error of all falls to 39%. With all 250 it would
  be 27%.
- **A better rounding to Q5_K would give much less.** With llama.cpp's finer search the squared error is 97% of today's, and
  with the importance data 86%. It would need a file of such data beside each model. It was not built.

### The checks (suite q6-try)

- **Without the option nothing changes:** the logits are the same to the bit for 1,024 tokens read and 16 fed, with Qwen4
  UD-Q3_K_XL and with Qwen3.6 UD-Q4_K_M.
- **With it** the card holds the finer matrices, and the engine says how many:

| File | Budget, MiB | Matrices in Q6_K | MiB taken | Highest peak of all runs, MiB |
|---|---:|---:|---:|---:|
| Qwen4 UD-Q4_K_M | 62 | 180 of 250 | 61.1 | 1,962 |
| Qwen4 UD-Q3_K_XL | 62 | 180 of 250 | 61.1 | 1,950 |
| Qwen3.6 UD-Q4_K_M (2 runs) | 19 | 140 of 250 | 18.6 | 1,960 |

- **Where the budgets come from:** they fill the card as far as UD-IQ2_XS does with the engine's own settings (1,962 MiB,
  [Appendix AG](#appendix-ag)). Larger budgets were not tried.
- **Contexts:** these runs had contexts of up to 40,960 tokens, the gate 24,576. The card's use does not grow with the context
  (test A1, [Appendix Z](#appendix-z)). The run of 119,960 tokens, below, had 131,072.

### Distance from llama.cpp (suite q6-dist)

Test E2's 16,384 tokens of code ([Appendix Z](#appendix-z)), positions 1,023 to 16,382, one run each, as a pass gives the same
bits every time. The reference is llama.cpp with the model's UD-Q4_K_M as the file has it: made again for Qwen4, kept from 24
December for Qwen3.6. "Without it" is the engine of 29 December where no other day is given.

| File | Engine | KL, mean / median | Over 1 nat | Same likeliest token | Perplexity, reference → engine |
|---|---|---|---:|---:|---|
| Qwen4 UD-Q4_K_M | without it, the engine of 24 December | 0.0232 / 0.00214 | 7 | 95.6% | 2.566 → 2.577 |
| Qwen4 UD-Q4_K_M | without it | 0.0227 / 0.00200 | 6 | 95.9% | 2.566 → 2.570 |
| Qwen4 UD-Q4_K_M | with it, `--dense-q6-mib 62` | 0.0180 / 0.00157 | 10 | 96.0% | 2.566 → 2.568 |
| Qwen4 UD-Q3_K_XL | without it | 0.0405 / 0.00403 | 40 | 94.4% | 2.566 → 2.539 |
| Qwen4 UD-Q3_K_XL | with it, `--dense-q6-mib 62` | 0.0380 / 0.00389 | 43 | 94.6% | 2.566 → 2.524 |
| Qwen3.6 UD-Q4_K_M | without it | 0.1520 / 0.00658 | 377 | 93.5% | 4.206 → 4.530 |
| Qwen3.6 UD-Q4_K_M | with it, `--dense-q6-mib 19` | 0.1728 / 0.00950 | 404 | 92.6% | 4.206 → 4.931 |

With the option minus without it, at the same positions. The intervals are 95%, from a bootstrap over blocks of 256 positions:

| File | KL | In percent | Same likeliest token, points | Perplexity | Positions closer / farther |
|---|---|---:|---|---|---|
| Qwen4 UD-Q4_K_M | -0.0047 (-0.0059 to -0.0035) | -21% | +0.07 (-0.31 to +0.45) | -0.1% (-0.5 to +0.3) | 9,310 / 5,774 |
| Qwen4 UD-Q3_K_XL | -0.0025 (-0.0038 to -0.0014) | -6% | +0.28 (-0.01 to +0.56) | -0.6% (-0.9 to -0.3) | 8,334 / 6,876 |
| Qwen3.6 UD-Q4_K_M | +0.0208 (+0.0081 to +0.0351) | +14% | -0.95 (-1.37 to -0.53) | +8.9% (+6.2 to +12.0) | 5,759 / 9,565 |

- **UD-Q4_K_M gains most.** From the engine of 24 December to that of 29 December, which rounds a prompt in another way, its
  distance moved by 0.0005. The option moves it by 0.0047.
- **UD-Q3_K_XL gains less.** Most of its distance comes from its coarser experts, which the option does not touch.
- **Qwen3.6 came out worse, and chance can do that here.** The intervals allow for another text, not for another draw of the
  rounding. On this text, errors of the engine's size with random signs gave a perplexity 4.5% lower to 9.1% higher than the
  exact reading's, and a KL of 0.078 to 0.096 from it ([Appendix AD](#appendix-ad)). On another text all matrices in Q6_K came
  out a third closer ([Appendix M](#appendix-m)). Still, nothing measured speaks for the option with Qwen3.6.

### Speed without the option and with it (suite q6-speed)

Three runs each, in turn. A round began with a run that was not counted. Four rounds read 48 to 1,177 MiB from the disk,
because another model's file still filled the page cache. They were left out as a whole and made again; `bench.db` has all 96
runs. In the rounds below no more than 19 MiB were read. The peaks and the guesses are "without it → with it".

| Test | What | Without it, tok/s, each run | Mean | With it, each run | Mean | Difference | Peak, MiB | Guesses right | Answers |
|---|---|---|---:|---|---:|---:|---|---|---|
| q4km p1/draft | writing | 21.3 / 21.3 / 21.2 | 21.3 | 20.9 / 20.7 / 20.9 | 20.8 | -2.1% | 1898 → 1960 | 23 of 38 → 27 of 44 | alike, another with it, as without the draft |
| q4km p2/draft | writing | 27.2 / 27.5 / 25.1 | 26.6 | 26.4 / 26.7 / 26.1 | 26.4 | -0.7% | 1898 → 1960 | 73 of 90 → 73 of 88 | alike, another with it |
| q4km p3/draft | writing | 24.9 / 24.9 / 24.9 | 24.9 | 22.2 / 24.1 / 24.2 | 23.5 | -5.6% | 1898 → 1960 | 69 of 101 → 69 of 99 | alike, the same with it |
| q4km p1/plain | writing | 20.2 / 20.1 / 20.3 | 20.2 | 19.9 / 19.8 / 19.9 | 19.9 | -1.8% | 1902 → 1962 | – | alike, another with it |
| q4km plong/draft | reading 2,541 tokens | 127.1 / 127.1 / 127.1 | 127.1 | 127.4 / 127.0 / 127.2 | 127.2 | +0.1% | 1884 → 1946 | | |
| q4km plong/draft | writing | 24.6 / 24.5 / 24.6 | 24.6 | 22.5 / 22.6 / 22.6 | 22.6 | -8.0% | 1884 → 1946 | 68 of 86 → 70 of 97 | alike, another with it |
| q4km c3/draft | reading 3,940 tokens | 114.4 / 114.1 / 114.2 | 114.2 | 113.8 / 114.2 / 114.2 | 114.1 | -0.1% | 1884 → 1946 | | |
| q4km c3/draft | writing | 25.1 / 24.9 / 25.0 | 25.0 | 19.4 / 20.4 / 19.6 | 19.8 | -21.0% | 1884 → 1946 | 67 of 77 → 16 of 25 | alike, another with it |
| xl p1/draft | writing | 22.3 / 22.4 / 22.4 | 22.4 | 19.6 / 21.2 / 21.2 | 20.7 | -7.6% | 1888 → 1950 | 26 of 42 → 27 of 48 | alike, another with it, as without the draft |
| xl p2/draft | writing | 25.2 / 26.2 / 25.6 | 25.7 | 26.3 / 26.2 / 26.0 | 26.2 | +1.9% | 1888 → 1950 | 65 of 84 → 72 of 87 | alike, another with it |
| xl p3/draft | writing | 23.5 / 22.8 / 23.2 | 23.2 | 22.4 / 22.2 / 22.1 | 22.2 | -4.0% | 1892 → 1950 | 68 of 107 → 63 of 94 | alike, another with it |
| xl p1/plain | writing | 19.1 / 19.1 / 19.3 | 19.2 | 18.5 / 18.9 / 18.8 | 18.7 | -2.2% | 1870 → 1932 | – | alike, another with it |
| xl plong/draft | reading 2,541 tokens | 136.4 / 136.5 / 136.7 | 136.5 | 136.2 / 136.5 / 136.4 | 136.4 | -0.1% | 1872 → 1936 | | |
| xl plong/draft | writing | 23.3 / 23.2 / 23.2 | 23.2 | 21.5 / 21.1 / 21.9 | 21.5 | -7.6% | 1872 → 1936 | 71 of 93 → 60 of 84 | alike, another with it |
| xl c3/draft | reading 3,940 tokens | 124.4 / 124.0 / 124.0 | 124.1 | 123.8 / 124.0 / 124.2 | 124.0 | -0.1% | 1872 → 1936 | | |
| xl c3/draft | writing | 26.7 / 26.7 / 26.7 | 26.7 | 21.7 / 22.1 / 21.9 | 21.9 | -18.0% | 1872 → 1936 | 63 of 65 → 58 of 80 | alike, another with it |

- **Reading is the same.** A batch of 128 tokens reads the larger matrices once.
- **Writing without the draft is 1.8 and 2.2% slower.** Each token reads all of them, 61 MiB more than before.
- **With the draft the speed also depends on the guesses,** and the option changes most answers. UD-Q4_K_M's answer to p3 is
  the same both ways: 5.6% slower, or 3% without the one slow run.
- **The rows after c3 compare odd answers,** see below.

### 119,960 tokens, with the option (suite q3-long)

As in [Appendix AG](#appendix-ag): one process read the prompt from its first token (one run), saved the session and wrote 128
tokens. Three more brought the session back and wrote the same 128. The context was 131,072 tokens. Nothing came between these
processes, and none read the model from the disk while it was timed.

| | UD-Q4_K_M, `--dense-q6-mib 62` |
|---|---|
| Prompt read, tok/s (seconds) | 80.62 (1,488) |
| Decode where it was read, tok/s | 18.3 |
| Decode from the saved session, tok/s | 19.4 / 19.4 / 19.4, mean **19.4** |
| Guesses right | 67 of 97 / 67 of 95 / 67 of 97 |
| Peak, MiB | 1,964 where it was read, 1,960 after it |
| The same 128 tokens every time | yes |

- **It reads 12.3% slower than UD-IQ2_XS and 4.0% slower than UD-Q3_K_XL,** which took 1,305 and 1,428 s.
- **The answer does what was asked:** it begins to write the file again and says that each error names the file and the byte
  offset.

### The quality gate, and `tool_loop` at nine shares (suites dec-gate, q6-gate and q6-tools)

| File | Without the option | With it |
|---|---|---|
| Qwen4 UD-Q4_K_M | 20 of 22, in 462 s | 22 of 22, in 524 s |
| Qwen4 UD-Q3_K_XL | 22 of 22, in 488 s | 20 of 22, in 499 s |

- **The two prompts that fail are the same both times:** `summary_moe` and `tool_loop`, in all three attempts, which are one
  answer three times.
- **`summary_moe` wants one sentence of at most 45 words.** The answers that fail are right but have 46 and 55 words. Those
  that pass have 34 and 44.
- **`tool_loop` wants three calls in order,** `read_file`, `grep` and `write_file`. Each answer that fails leaves one of them
  out.
- **`tool_loop` was asked again with nine shares of the prompt's experts on the CPU,** as each share rounds the prompt in its
  own way, with the option on. UD-Q4_K_M passes all nine. UD-Q3_K_XL passes five and fails at 0, 0.25, 0.6 and 0.7. It was not
  asked without the option, so this does not say what the option changes. Nine are also too few to call one file better than
  the other.

### The odd answers after c3 (suite q6-c3)

c3 ends with `<think></think>` and a line break. Qwen4's own format has no line break there ([Appendix B](#appendix-b)).
`c3.sh` had both forms answered. One run each, but for the engine's answers to c3, which are those of the speed tests. They
have 128 tokens at most, the engine's without the line break 256:

| Who answers | After c3 | After c3 without its last line break |
|---|---|---|
| llama.cpp with UD-Q4_K_M | explains the code | explains the code |
| llama.cpp with UD-Q3_K_XL | explains the code | explains the code |
| the engine with UD-IQ2_XS | explains the code | explains the code |
| the engine with UD-Q4_K_M | begins to explain, then writes `mtp` eleven times in a row | explains the code |
| the same with `--dense-q6-mib 62` | "I'll start by exploring the workspace", an invented command and its output, and the end after 44 tokens | explains the code |
| the engine with UD-Q3_K_XL | copies the code from its first line | explains the code |
| the same with `--dense-q6-mib 62` | explains the code, but says "it's a partial file" three times | explains the code |

- **llama.cpp is unsure after the wrong ending.** Its likeliest first word is `#` with 22% (UD-Q4_K_M) and `The` with 18%
  (UD-Q3_K_XL). Without the line break it is `##` with 34 and 38%.
- **The engine's first words were not llama.cpp's favourites.** In llama.cpp `The` has 10%, with the option `I` 7%, and
  UD-Q3_K_XL's `#include` 0.4%. Only with the option did UD-Q3_K_XL begin like llama.cpp.
- **The draft has no part in it.** Fed the four answers word by word without the draft, the engine has each next word as its
  likeliest, at all 428 places.
- **Along llama.cpp's own answers the engine would take another word at 13 (UD-Q4_K_M) and 10 (UD-Q3_K_XL) of 128 places.** At
  all but one of them llama.cpp gives its own word less than 50%.
- **`#include` is not explained.** In the engine it is level with `The`, in llama.cpp it is 45 times less likely. The distance
  test has 522 places whose next word has 0.1 to 1% in llama.cpp. The engine makes such a word ten times likelier at 2 of them
  with UD-Q4_K_M and at 9 with UD-Q3_K_XL, and thirty times at none and at 1. But inside a chat's turn llama.cpp moves far
  too: there it was 0.30 to 0.62 from itself when only its batches changed, against 0.01 in plain text ([Appendix
  V](#appendix-v)). llama.cpp in other batches on c3 would tell. That was not run.

**Which numbers this touches.** Reading speeds do not depend on an answer. For the writing speeds, one answer to each long
prompt was read: Qwen4's after plong, s1, c1, c2, a32000, a64000 and a120000 (20 to 31 December), Qwen3.6's after plong,
a32000, a64000 and a120000 (23 December). All do what was asked. At 63,960 and 119,960 tokens Qwen3.6 says first that the
header with the reader is not among the files, which is true. The answers after 119,960 tokens of 30 December ([Appendix
AG](#appendix-ag)) were not kept, so they could not be read. So the speeds after c3 of UD-Q3_K_XL and UD-Q4_K_M, here and in
Appendix AG, are the only ones known to belong to odd answers.
