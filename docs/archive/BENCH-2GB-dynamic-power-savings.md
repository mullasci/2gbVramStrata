# Benchmarks on the GTX 1050: llama.cpp and strata-fourgbvram, Qwen3.6-35B-A3B UD-Q2_K_XL

> **Archive.** This is `docs/BENCH-2GB.md` as it stood on 17 December 2026 (commit 1e339e3e), before every suite was run again. Sections 1–15 were measured while the iLO's Power Regulator was in Dynamic Power Savings Mode (`energy_perf_bias` 15; `schedutil`, and `performance` from 16 December 22:35), so their speeds do not compare with the current report's, measured in OS Control Mode with `energy_perf_bias` 0 and `performance`. The runs are in `results/archive/2026-12-16-dynamic-power-savings/` on the ML350. The KL comparisons and Qwen4's against llama.cpp do not depend on the clock; the quality gate's answers can change between runs (the rerun's, in the current report's section 14, differ on 3–4 prompts a model, and UD-Q2_K_XL misses `tool_loop`). Paths and section references below are as they were.

Measured on the ML350 Gen9 on 16 December 2026, from 02:44 to 04:36; section 8 (M1) from 09:23 to 09:41, section 9
(M2) from 09:59 to 10:54, section 10 (M3's CPU products) from 12:47 to 13:17, section 11 (M3) from 11:28 to 15:01,
section 12 (M3, the card's side) from 16:41 to 18:08, section 13 (more of the card's side) from 21:30 to 23:31,
section 14 (M4) from 23:06 to 23:42 and on 17 December from 07:15 to 08:56 (the quality gate), and section 15 (M5,
Qwen4) on 17 December from 07:40 to 09:20. Sections 13 to 15 ran under the `performance` governor, with the cores
below their turbo clock (section 13), and section 16 after the iLO's power setting was changed; every earlier
section under `schedutil`.

How every number here was taken:
- **Three runs of every test.** Each run is its own process. The rounds are interleaved (all tests once, then all
  again), so a slow moment of the machine shows up as one odd run, not as one odd test. Every table shows each run,
  then the mean and the spread, which is (max − min) / mean.
- **One thing at a time.** The suites ran one after another from one driver script per group, with nothing else on
  the card or the CPU. The only other load was the model download over the powerline link, about 1.2 MB/s.
- **Peak VRAM.** The card's whole use, sampled every 50 ms with `nvidia-smi`, less its use just before the run.
- **Tokens/s.**
  - llama.cpp: `llama-bench`, one measured repetition after its warm-up.
  - strata-fourgbvram: the rate the engine prints. Greedy decoding, real chat prompts of 19–23 tokens (p1–p3), or a
    2,541-token prompt (plong: the fork's README with "Summarize the following document in three sentences.").

## Summary

1. **Both runtimes fit.**
   - **llama.cpp** has to use a micro-batch of 128, `-ub 128`. Its default of 512 fails on this card with "failed to
     create context", in every prompt test and in decode at depth 4096.
   - **strata-fourgbvram** fits with five flags. Its defaults fill the card and stop. Since M1 (section 8) it
     picks those settings itself, and fits and decodes as fast with no flags.
   - **Peaks:** llama.cpp 1600–1802 MiB over idle. The engine 1788 MiB, or 1678 MiB with every expert on the
     CPU.
2. **Decode: the engine with MTP is 1.8–2.1× llama.cpp.**
   - The engine with the MTP draft and every routed expert on the CPU: 25.6 / 29.8 / 28.4 tok/s. That is the best
     setting found (section 6).
   - The engine with its default expert cache: 23.0–26.6 tok/s with the draft, 16.1–16.4 without it.
   - llama.cpp: 14.4 tok/s with flash attention, at 10 threads.
   - Since M3 (section 11), with no flags: 29.6 / 32.3 / 31.1 tok/s, 2.1–2.2× llama.cpp, and plain decoding 24.4.
   - With the card's own Pascal products (section 12): 39.2 / 42.7 / 40.2 tok/s, 2.7–3.0× llama.cpp, and plain
     decoding 29.9–30.1.
   - More of the card's kernels (section 13) cut its time a token by 10%. Under the `performance` governor the CPU
     set the pace: +0–2% drafted, +4% plain, +5% on the long prompt's reading against section 12's binary run beside
     them; single runs under `schedutil` gave +6–9%.
   - UD-Q4_K_M with its dense part in Q5_K (`--dense-type q5_k`, section 14) fits and decodes within 0–5% of
     UD-Q2_K_XL, with a KL to the reference of 0.019 against 0.108, and passes the quality gate, 22 of 22 prompts
     every attempt (UD-Q3_K_M with q5_k 21 of 22).
   - Qwen4-35B-A3B UD-IQ2_XS runs (section 15): the output's rows split between the card and the CPU, 18.7 tok/s
     without guesses (its block that guesses is M6's); p2's 128 tokens are llama.cpp's, p1 and p3 part at near-ties.
   - **With the iLO's Power Regulator in OS Control Mode** (section 16; it had been in Dynamic Power Savings Mode):
     Qwen3.6 UD-Q2_K_XL 41.9 / 46.6 / 45.1 tok/s, 2.9–3.2× llama.cpp, plain 32.0; UD-Q4_K_M with q5_k 42.5 / 46.4 /
     44.0, as fast on short prompts; Qwen4 19.1.
3. **Prompts: llama.cpp is about 3× the engine.**
   - llama.cpp: 74–83 tok/s. The engine: 21–28 tok/s.
   - A 2,541-token prompt takes the engine about 91 s. At its pp2048 rate, llama.cpp would read it in about 33 s
     (an estimate).
   - This is the engine's biggest gap on this card. Since M2 (section 9), built with llama.cpp's MMQ kernels, the engine
     reads the same prompt at 140 tok/s, 1.8× llama.cpp.
4. **MTP is lossless. The draft is accepted 85–97% of the time on the short prompts at window 2, and 71–74% on the
   long one.** With every expert on the CPU, the answers with and without
   the draft are the same tokens, all of them, on all three prompts. That holds with the split frozen
   (`--reproducible`) and without it.
5. **Flash attention on Pascal works and helps decode at depth.**
   - llama.cpp's kernel passes all 145 `FLASH_ATTN_EXT` cases of `test-backend-ops` with heads of 256.
   - It decodes 23% faster at depth 4096 (14.36 against 11.70 tok/s) with 90 MiB less VRAM.
   - Prompt rates are the same within 2%.
   - My earlier note, that flash attention would buy mostly VRAM and not speed on the 1050, was inferred from
     documentation. For decode at depth it was wrong.
6. **Threads: the CPU path is not limited by memory bandwidth.** At every thread count from 2 to 18, decode reads
   the experts at a small share of what the host can read at the same thread count:
   - llama.cpp: 8–10% (2.4–4.9 GB/s).
   - The engine: 16–22% (3.9–11.7 GB/s, an upper bound).

   What limits decode instead:
   - **A part of each token that threads do not shrink:** about 58 of llama.cpp's 72 ms at 10 threads, and about 14
     ms of the engine's CPU expert time.
   - **The expert kernels' arithmetic:** about 2.1–2.4 GB/s of quantized weights per thread, where one thread can
     read 13 GB/s.

   15 and 18 threads add 0–8% for llama.cpp and 1–3% for the engine. Section 3 has the details.
7. **The reserve floor change does not pay.**
   - Lowering the engine's VRAM reserve from 256 to 128, 96 or 64 MiB fits 240, 273 or 305 experts on the card
     instead of 111.
   - Every prompt then decodes 6–14% slower, in every run.
   - The change is safe: no run failed, with peaks up to 1974 MiB over idle. But the room it frees is worth nothing
     as more experts.
8. **The expert cache on the card slows decode with the draft, and turning it off is the best setting found.**
   With every routed expert on the CPU (`--no-gpu-experts`), the MTP draft:
   - decodes 12–19% faster than with 111 experts cached
   - uses 110 MiB less VRAM
   - gives exactly the no-draft answers, token for token, without `--reproducible`
   - gains 71–98% over no draft in the same setting

   Without the draft, the cache does help a little: +7–8% with 212 experts.

## Setup

| | |
|---|---|
| Machine | HPE ML350 Gen9, one Xeon E5-2640 v4 (10 cores, 20 threads, AVX2), 64 GB DDR4-2133 on 4 channels, governor `schedutil` |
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
  but it leaves room for 30 experts instead of 111 and decodes slower (section 2).
- **Where the VRAM goes**, from the engine's own dump with the MTP draft (`STRATA_VRAM_DUMP=1`):
  - 1368 MiB: dense weights, output head and MTP block, all of them on the card.
  - 48 MiB: the KV cache.
  - 109 MiB: 111 routed experts.
  - About 4 MiB: scratch.
  - 255 MiB free: the reserve.

## 1. Flash attention in llama.cpp, off against on

Micro-batch 128 and 10 threads. Before the runs, `test-backend-ops -o FLASH_ATTN_EXT` checked the CUDA kernel against
the CPU for heads of 256: 145 of 145 cases passed (131 with F16 K, 10 with q8_0 and 4 with q4_0), none failed, and none
were unsupported.

| test | FA | runs (t/s) | mean | spread | peak VRAM MiB | on vs off |
|---|---|---|---:|---:|---|---:|
| pp512 | off | 82.81 / 82.61 / 82.71 | 82.71 | 0.2% | 1634, 1634, 1634 |  |
| pp512 | on | 82.49 / 82.49 / 82.78 | 82.59 | 0.3% | 1634, 1634, 1634 | -0.2% |
| pp2048 | off | 78.86 / 78.57 / 78.76 | 78.73 | 0.4% | 1666, 1666, 1666 |  |
| pp2048 | on | 78.35 / 78.33 / 78.28 | 78.32 | 0.1% | 1664, 1664, 1664 | -0.5% |
| pp8192 | off | 74.51 / 74.72 / 74.96 | 74.73 | 0.6% | 1796, 1796, 1796 |  |
| pp8192 | on | 73.31 / 73.05 / 73.59 | 73.32 | 0.7% | 1788, 1788, 1788 | -1.9% |
| tg32@d0 | off | 13.69 / 12.81 / 13.70 | 13.40 | 6.6% | 1600, 1600, 1600 |  |
| tg32@d0 | on | 14.60 / 14.89 / 13.74 | 14.41 | 8.0% | 1600, 1600, 1600 | +7.5% |
| tg32@d4096 | off | 11.78 / 11.78 / 11.54 | 11.70 | 2.0% | 1802, 1802, 1802 |  |
| tg32@d4096 | on | 14.18 / 14.58 / 14.31 | 14.36 | 2.8% | 1712, 1712, 1712 | +22.7% |

The result:
- **Prompts:** the same within 2%. Flash attention is slightly slower at pp8192 (−1.9%), which is past the noise.
- **Decode at depth 4096:** +22.7%, with less VRAM (1712 against 1802 MiB).
- **Decode at depth 0:** +7.5%, but the runs spread 6.6–8%, so that difference is within the noise.

The threads suite therefore ran with flash attention on.

### The first attempt: llama.cpp's default micro-batch of 512

These runs are kept as suite `fa-ub512`. Every prompt test and decode at depth 4096 failed to create a context. At a
micro-batch of 512, the output buffer for the 248,320-token vocabulary alone is about 485 MiB.

| test | runs | exits | first error |
|---|---:|---|---|
| pp512 | 6 | 1, 1, 1, 1, 1, 1 | no result; llama-bench: error: failed to create context |
| pp2048 | 6 | 1, 1, 1, 1, 1, 1 | no result; llama-bench: error: failed to create context |
| pp8192 | 6 | 1, 1, 1, 1, 1, 1 | no result; llama-bench: error: failed to create context |
| tg32@d0 | 6 | 0, 0, 0, 0, 0, 0 |  |
| tg32@d4096 | 6 | 1, 1, 1, 1, 1, 1 | no result; llama-bench: error: failed to create context |

## 2. strata-fourgbvram, the baseline (suite m1)

10 threads, 128 new tokens; the long prompt 64.

| test | decode runs (t/s) | mean | spread | prompt t/s (each run) | guesses right | experts in VRAM | expert use from VRAM | peak VRAM MiB | answers alike |
|---|---|---:|---:|---|---|---:|---|---|---|
| p1/draft-w2 | 23.11 / 23.08 / 22.91 | 23.03 | 0.9% | 21.8 / 23.0 / 22.6 | 23/27, 23/27, 23/27 | 111, 111, 111 | 9.6%, 9.6%, 9.6% | 1788, 1788, 1788 | yes |
| p1/no-draft | 16.03 / 16.23 / 15.99 | 16.08 | 1.5% | 22.8 / 22.4 / 22.6 | -, -, - | 212, 212, 212 | 14.4%, 14.4%, 14.4% | 1738, 1738, 1738 | yes |
| p2/draft-w2 | 26.55 / 26.60 / 26.66 | 26.60 | 0.4% | 23.1 / 23.5 / 23.2 | 62/64, 62/64, 62/64 | 111, 111, 111 | 10.6%, 10.6%, 10.6% | 1788, 1788, 1788 | yes |
| p2/no-draft | 16.06 / 16.10 / 16.05 | 16.07 | 0.3% | 23.0 / 23.0 / 22.5 | -, -, - | 212, 212, 212 | 16.2%, 16.2%, 16.2% | 1738, 1738, 1738 | yes |
| p3/draft-w2 | 23.82 / 23.89 / 23.78 | 23.83 | 0.5% | 21.7 / 21.7 / 21.7 | 58/66, 58/66, 58/65 | 111, 111, 111 | 14.5%, 14.5%, 14.4% | 1788, 1788, 1788 | yes |
| p3/no-draft | 16.60 / 16.26 / 16.30 | 16.39 | 2.1% | 21.2 / 21.9 / 22.1 | -, -, - | 212, 212, 212 | 20.5%, 20.5%, 20.5% | 1738, 1738, 1738 | yes |
| plong/draft-w2-pb16 | 22.07 / 21.99 / 22.10 | 22.05 | 0.5% | 27.8 / 27.8 / 27.7 | 26/35, 26/35, 26/35 | 111, 111, 111 | 1.4%, 1.4%, 1.4% | 1788, 1788, 1788 | yes |
| plong/draft-w2-pb64 | 18.37 / 18.43 / 18.77 | 18.52 | 2.2% | 25.1 / 25.2 / 25.2 | 24/32, 24/32, 25/33 | 30, 30, 30 | 45.9%, 45.9%, 45.8% | 1810, 1810, 1810 | yes |

Notes:
- **"Expert use from VRAM"** counts every expert the engine ran, prompt tokens included. So for plong it mostly
  describes the prompt: at a prompt batch of 64 the engine streams experts to the card through its staging buffer,
  and at 16 it does not.
- **The experts cached** are those the engine keeps on the card after loading. The draft takes room, so there are
  111 with the draft and 212 without it.
- **Every configuration gave the same answer in all three runs.**

### Draft against no draft: the answers

- p1: the first 13 of 48 tokens agree
- p2: the first 17 of 128 tokens agree
- p3: the first 92 of 128 tokens agree

The two configurations hold different experts on the card (111 against 212). Where the card and the CPU compute the
same expert, the sums differ in the last bits, and at a near-tie greedy decoding then picks another token. The
engine's own documentation says answers match with and without guesses only when every expert is on the CPU. Section
4 tests exactly that. All six answers read as correct. For example, p1 with the draft: "Sunlight reaches Earth's
atmosphere and is scattered in all directions by all the gases and particles in the air. Blue light is scattered more
than other colors because it travels as shorter, smaller waves…"; without the draft, the same answer without "all
the".

### Against llama.cpp

Both at 10 threads.

| | strata-fourgbvram, MTP draft, every expert on the CPU (section 6) | strata-fourgbvram, MTP draft, expert cache | strata-fourgbvram, no draft, expert cache | llama.cpp, flash attention on |
|---|---:|---:|---:|---:|
| Decode tok/s | 25.59 / 29.80 / 28.39 (p1 / p2 / p3) | 23.03 / 26.60 / 23.83 | 16.08 / 16.07 / 16.39 | 14.41 (tg32@d0), 13.96 (tg64@d0), 14.36 (tg32@d4096) |
| Against llama.cpp at 14.41 | +78% / +107% / +97% | +60% / +85% / +65% | +12% / +12% / +14% | = |
| Prompt tok/s | 23.0–24.7 (19–23 tokens), 26.3–26.6 (2,541 tokens) | 21.7–23.5, 27.6–27.8 | 21.2–23.0 | 82.6 (pp512), 78.3 (pp2048), 73.3 (pp8192) |
| Peak VRAM over idle, MiB | 1678 | 1788 | 1738 | 1600 (d0), 1712 (d4096), 1634–1788 (prompts) |

The two are not measured identically:
- `llama-bench` decodes from synthetic tokens at a set depth.
- The engine decodes a real answer after a 19–23-token prompt, so its decode is closest to tg@d0.
- `llama-bench` measures no speculative decoding, so in this comparison the draft's gain is the engine's alone.

## 3. Threads: does the CPU path run out of memory bandwidth?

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
  threads can.

### llama.cpp

| test | threads | runs (t/s) | mean | spread | vs 10 threads | implied host read GB/s (estimate) |
|---|---:|---|---:|---:|---:|---:|
| pp512 | 10 | 82.53 / 82.61 / 83.00 | 82.71 | 0.6% | = |  |
| pp512 | 15 | 82.60 / 81.29 / 82.29 | 82.06 | 1.6% | -0.8% |  |
| pp512 | 18 | 82.46 / 82.09 / 82.25 | 82.27 | 0.4% | -0.5% |  |
| tg64@d0 | 2 | 7.40 / 7.90 / 7.06 | 7.45 | 11.2% | -46.6% | 2.4 |
| tg64@d0 | 4 | 9.69 / 10.20 / 9.42 | 9.77 | 8.0% | -30.0% | 3.2 |
| tg64@d0 | 6 | 11.86 / 11.70 / 12.50 | 12.02 | 6.6% | -13.9% | 3.9 |
| tg64@d0 | 8 | 12.61 / 13.76 / 12.89 | 13.09 | 8.8% | -6.2% | 4.3 |
| tg64@d0 | 10 | 13.51 / 13.94 / 14.42 | 13.96 | 6.6% | = | 4.6 |
| tg64@d0 | 15 | 13.89 / 13.89 / 13.88 | 13.89 | 0.1% | -0.5% | 4.6 |
| tg64@d0 | 18 | 15.08 / 15.04 / 14.99 | 15.04 | 0.6% | +7.8% | 4.9 |
| tg64@d4096 | 10 | 14.33 / 13.98 / 13.43 | 13.91 | 6.5% | = | 4.6 |
| tg64@d4096 | 15 | 14.65 / 13.12 / 13.13 | 13.63 | 11.2% | -2.0% | 4.5 |
| tg64@d4096 | 18 | 15.66 / 15.03 / 14.49 | 15.06 | 7.8% | +8.2% | 4.9 |

### strata-fourgbvram (MTP draft, window 2)

| test | threads | decode runs (t/s) | mean | spread | vs 10 threads | CPU experts ms/token (each run) | implied host read GB/s (estimate) |
|---|---:|---|---:|---:|---:|---|---:|
| p1/draft-w2 | 2 | 10.43 / 11.24 / 11.64 | 11.10 | 10.9% | -51.2% | 79.8, 74.8, 70.8 | 4.0 |
| p1/draft-w2 | 4 | 17.45 / 17.15 / 17.20 | 17.27 | 1.7% | -24.1% | 44.1, 45.1, 44.8 | 6.6 |
| p1/draft-w2 | 6 | 20.70 / 20.26 / 20.55 | 20.50 | 2.1% | -9.9% | 34.9, 34.8, 34.4 | 8.5 |
| p1/draft-w2 | 8 | 22.10 / 22.38 / 22.16 | 22.21 | 1.3% | -2.4% | 30.2, 29.8, 30.6 | 9.8 |
| p1/draft-w2 | 10 | 22.59 / 22.83 / 22.83 | 22.75 | 1.1% | = | 29.1, 28.4, 28.7 | 10.3 |
| p1/draft-w2 | 15 | 23.42 / 23.29 / 23.17 | 23.29 | 1.1% | +2.4% | 27.2, 26.8, 26.9 | 11.0 |
| p1/draft-w2 | 18 | 23.47 / 23.31 / 23.42 | 23.40 | 0.7% | +2.9% | 25.9, 26.3, 26.6 | 11.3 |
| p2/draft-w2 | 2 | 12.39 / 12.68 / 12.54 | 12.54 | 2.3% | -52.9% | 71.3, 70.1, 70.6 | 4.1 |
| p2/draft-w2 | 4 | 18.85 / 19.22 / 18.66 | 18.91 | 3.0% | -28.9% | 44.1, 43.2, 44.1 | 6.7 |
| p2/draft-w2 | 6 | 23.76 / 23.69 / 23.59 | 23.68 | 0.7% | -11.0% | 31.7, 31.8, 31.9 | 9.2 |
| p2/draft-w2 | 8 | 25.94 / 25.71 / 25.82 | 25.82 | 0.9% | -2.9% | 26.6, 27.0, 26.9 | 10.9 |
| p2/draft-w2 | 10 | 26.66 / 26.61 / 26.54 | 26.60 | 0.5% | = | 24.6, 25.0, 25.1 | 11.8 |
| p2/draft-w2 | 15 | 26.93 / 26.81 / 26.94 | 26.89 | 0.5% | +1.1% | 23.9, 23.9, 23.7 | 12.3 |
| p2/draft-w2 | 18 | 27.11 / 27.00 / 27.08 | 27.06 | 0.4% | +1.7% | 23.0, 23.3, 23.1 | 12.7 |
| p3/draft-w2 | 2 | 11.43 / 11.20 / 12.40 | 11.68 | 10.3% | -51.1% | 77.2, 78.8, 71.3 | 3.7 |
| p3/draft-w2 | 4 | 18.41 / 18.23 / 18.46 | 18.37 | 1.3% | -23.1% | 43.9, 44.2, 43.4 | 6.4 |
| p3/draft-w2 | 6 | 21.62 / 22.34 / 21.92 | 21.96 | 3.3% | -8.1% | 33.7, 31.6, 32.8 | 8.6 |
| p3/draft-w2 | 8 | 23.47 / 23.46 / 23.43 | 23.45 | 0.2% | -1.8% | 28.8, 28.4, 28.2 | 9.8 |
| p3/draft-w2 | 10 | 23.89 / 23.90 / 23.87 | 23.89 | 0.1% | = | 26.9, 26.8, 26.9 | 10.4 |
| p3/draft-w2 | 15 | 24.22 / 24.31 / 24.38 | 24.30 | 0.7% | +1.7% | 25.6, 25.6, 25.4 | 11.0 |
| p3/draft-w2 | 18 | 24.40 / 24.36 / 24.43 | 24.40 | 0.3% | +2.1% | 24.9, 24.8, 25.2 | 11.2 |

### What the host can read (`host_bw`, 4 GiB buffer)

| threads | runs (GB/s) | mean | spread |
|---:|---|---:|---:|
| 1 | 13.0 / 13.2 / 13.0 | 13.07 | 1.5% |
| 2 | 23.8 / 24.3 / 23.7 | 23.93 | 2.5% |
| 4 | 41.4 / 40.7 / 40.2 / 43.2 / 41.7 / 40.8 | 41.33 | 7.3% |
| 6 | 51.9 / 51.5 / 52.2 | 51.87 | 1.3% |
| 8 | 57.5 / 56.2 / 56.3 | 56.67 | 2.3% |
| 10 | 56.7 / 56.5 / 56.5 | 56.57 | 0.4% |
| 15 | 54.0 / 53.6 / 53.2 | 53.60 | 1.5% |
| 18 | 54.0 / 54.6 / 54.2 | 54.27 | 1.1% |

The 4-thread row has six runs:
- `night3.sh` meant to measure 2 threads, but `host_bw` always measures 1, 2 and 4 threads, and the script kept its
  last line, which was the 4-thread one.
- Those three rows are relabelled in the database, with a note.
- 1 and 2 threads were measured afterwards, from `host_bw`'s own lines for them.

### The verdict

**No. Neither runtime's decode is held up by the memory bus, at any thread count tested.**

| threads | host_bw GB/s | llama.cpp tg64@d0, implied GB/s | share of host_bw | strata-fourgbvram, implied GB/s (upper bound) | share of host_bw |
|---:|---:|---:|---:|---:|---:|
| 2 | 23.9 | 2.4 | 10% | 3.9 | 16% |
| 4 | 41.3 | 3.2 | 8% | 6.6 | 16% |
| 6 | 51.9 | 3.9 | 8% | 8.8 | 17% |
| 8 | 56.7 | 4.3 | 8% | 10.2 | 18% |
| 10 | 56.6 | 4.6 | 8% | 10.8 | 19% |
| 15 | 53.6 | 4.6 | 8% | 11.4 | 21% |
| 18 | 54.3 | 4.9 | 9% | 11.7 | 22% |

The evidence:

1. **The decode reads a small share of what the host reads at the same thread count:** 8–10% for llama.cpp and
   16–22% for the engine. That holds at 2 threads, where the bus is far from full, just as at 18. A memory-bound
   decode would come close to the host's rate somewhere along the sweep. These do not come close anywhere.

2. **A model with a fixed part and a part split over the threads fits both runtimes, from 2 to 10 threads.**

   | | Fit: time per token | Fixed part at 10 threads | Fit against measured, 2–10 threads |
   |---|---|---|---|
   | llama.cpp, per token | 58 ms + 156 ms / threads | 58 of 72 ms | within 6% |
   | The engine's CPU expert time | 14 ms + 120 ms / threads | 14 of 27 ms | within 4% |

   - **The split part runs at about 2.1 GB/s per thread (llama.cpp) and 2.4 GB/s per thread (the engine).** That is
     310 MiB, or 90% of it for the engine, over those ms·thread. One thread alone reads 13.1 GB/s (`host_bw`, 1
     thread). So the kernels use about a sixth of what a thread could read.
   - **That rate is arithmetic.** The AVX2 kernels unpack IQ2_XS, IQ3_XXS and IQ4_XS blocks (lookup grids, signs,
     scales) and multiply.

3. **Past the 10 cores, the second thread of each core adds 0–8%.** The two threads share the core's vector units,
   which is what compute-bound code shows. A memory-bound kernel would also gain nothing, but it would read near the
   bus's rate (point 1).

**What holds the decode up instead.** These are not profiled yet; what the timings say:
- **llama.cpp, about 58 ms a token that threads do not shrink.** The card's part is in it: about 1.37 GB of dense
  weights, attention and head a token, at least 13 ms at the card's measured 105 GB/s. So is the round trip between
  card and CPU twice in each of the 40 layers, each one a synchronisation of llama.cpp's graph scheduler.
- **The engine, about 14 ms a token of its CPU expert time that threads do not shrink.** That is about 0.35 ms per
  layer, most likely for waking the threads, waiting for the router's result and gathering inputs.

**What this means for the fork:**
- **The planner's CPU model is wrong for this box.** It takes host bandwidth × 0.7 as the ceiling for experts on
  the CPU. The kernels reach about a fifth of the bandwidth. Its `--cpu-eff` should be about 0.2 here, or better, a
  rate per thread for each quant type.
- **The levers are arithmetic and fixed costs, not bytes:**
  - faster AVX2 kernels for IQ quants
  - experts in a quant that is cheaper to unpack (K quants), tested on the Q3_K_M download
  - fewer synchronisation points per token
  - the CPU governor: `performance` in place of `schedutil`. Untested; it needs sudo.

## 4. MTP is lossless: draft against no draft with every expert on the CPU (suite parity)

The M0 build, 10 threads, `--no-gpu-experts --reproducible`. Every routed expert is on the CPU and the split is
frozen. This is the case where the engine promises the same greedy answer with and without guesses.

| test | decode runs (t/s) | mean | spread | guesses right | CPU experts ms/token | peak VRAM MiB | answers alike | answer |
|---|---|---:|---:|---|---|---|---|---|
| p1/draft-w2 | 17.18 / 17.09 / 17.40 | 17.22 | 1.8% | 22/26, 22/26, 22/26 | 33.6, 33.9, 33.3 | 1644, 1644, 1644 | yes | d15de2984a |
| p1/no-draft | 15.24 / 15.23 / 15.10 | 15.19 | 0.9% | -, -, - | 35.0, 35.0, 35.7 | 1528, 1528, 1528 | yes | d15de2984a |
| p2/draft-w2 | 17.98 / 18.07 / 18.12 | 18.06 | 0.8% | 62/64, 62/64, 62/64 | 33.8, 33.9, 33.7 | 1644, 1644, 1644 | yes | a8c577aff3 |
| p2/no-draft | 15.10 / 14.99 / 15.05 | 15.05 | 0.7% | -, -, - | 37.4, 37.8, 37.7 | 1528, 1528, 1528 | yes | a8c577aff3 |
| p3/draft-w2 | 18.03 / 17.98 / 17.92 | 17.98 | 0.6% | 59/62, 59/62, 59/63 | 33.8, 34.0, 34.0 | 1644, 1644, 1644 | yes | b8f2d56e03 |
| p3/no-draft | 15.03 / 15.17 / 15.10 | 15.10 | 0.9% | -, -, - | 38.0, 37.6, 37.9 | 1528, 1528, 1528 | yes | b8f2d56e03 |

- p1: draft and no draft agree on 51 of 51 tokens (the whole answer)
- p2: draft and no draft agree on 128 of 128 tokens (the whole answer)
- p3: draft and no draft agree on 128 of 128 tokens (the whole answer)

The promise holds:
- **The answers are the same tokens, all of them,** on all three prompts and in all three runs.
- **Acceptance** is 85%, 97% and 94–95% (22 of 26, 62 of 64, and 59 of 62 or 63). With the cache it was 85%, 97% and
  88%.
- **The draft's gain** is smaller here: +13–20%, against +43–66% in the m1 suite. That is the cost of
  `--reproducible`, not of the CPU:
  - It costs the draft 23–32% and costs no draft nothing (section 6).
  - With every expert on the CPU and nothing frozen, the draft gains 71–98%. The answers are still the same tokens
    as here (section 6).

## 5. The reserve floor (suite reserve)

The engine always keeps at least 256 MiB of the card free, whatever `--vram-reserve-mib` asks. On this card that is an
eighth of it. The change under test lowers that floor to 64 MiB on cards under 3 GiB (`reserve_floor_mib()` in
`engine.cpp`; dropped after these runs, never committed). The default reserve stays 256 MiB.

The runs: MTP draft (window 2), 10 threads, `--vram-reserve-mib` 256 / 128 / 96 / 64.

| test | reserve MiB | decode runs (t/s) | mean | spread | vs 256 | prompt t/s (each run) | experts in VRAM | expert use from VRAM | swapped in | free after load MiB | peak VRAM MiB | guesses right |
|---|---:|---|---:|---:|---:|---|---:|---|---|---:|---|---|
| p1 | 256 | 22.91 / 23.09 / 22.96 | 22.99 | 0.8% | = | 21.7 / 22.4 / 21.9 | 111, 111, 111 | 9.6%, 9.6%, 9.6% | 196, 196, 196 | 255, 255, 255 | 1788, 1788, 1788 | 23/27, 23/27, 23/27 |
| p1 | 128 | 21.13 / 21.05 / 21.00 | 21.06 | 0.6% | -8.4% | 23.2 / 23.0 / 22.7 | 240, 240, 240 | 17.0%, 17.0%, 17.0% | 317, 317, 317 | 127, 127, 127 | 1916, 1916, 1916 | 23/27, 23/27, 23/27 |
| p1 | 96 | 20.88 / 20.63 / 20.71 | 20.74 | 1.2% | -9.8% | 22.1 / 23.2 / 22.6 | 273, 273, 273 | 19.0%, 19.0%, 18.9% | 324, 324, 324 | 95, 95, 95 | 1948, 1948, 1948 | 23/26, 23/26, 23/27 |
| p1 | 64 | 20.42 / 20.52 / 20.57 | 20.50 | 0.7% | -10.8% | 22.6 / 22.3 / 23.3 | 305, 305, 305 | 19.5%, 19.5%, 19.5% | 358, 358, 358 | 63, 63, 63 | 1974, 1974, 1974 | 22/26, 22/26, 22/26 |
| p2 | 256 | 26.52 / 26.68 / 26.66 | 26.62 | 0.6% | = | 23.2 / 23.3 / 22.2 | 111, 111, 111 | 10.6%, 10.6%, 10.6% | 167, 167, 167 | 255, 255, 255 | 1788, 1788, 1788 | 62/64, 62/64, 62/64 |
| p2 | 128 | 24.22 / 24.14 / 24.11 | 24.16 | 0.5% | -9.3% | 23.3 / 22.7 / 22.4 | 240, 240, 240 | 16.6%, 16.5%, 16.6% | 335, 333, 335 | 127, 127, 127 | 1916, 1916, 1916 | 61/65, 61/64, 61/65 |
| p2 | 96 | 24.14 / 24.42 / 24.62 | 24.39 | 2.0% | -8.4% | 22.5 / 23.2 / 23.2 | 273, 273, 273 | 18.2%, 17.7%, 17.7% | 366, 364, 364 | 95, 95, 95 | 1948, 1948, 1948 | 62/63, 62/63, 62/63 |
| p2 | 64 | 23.96 / 23.91 / 23.66 | 23.84 | 1.3% | -10.4% | 23.0 / 23.2 / 23.0 | 305, 305, 305 | 19.4%, 19.3%, 19.3% | 406, 406, 406 | 63, 63, 63 | 1974, 1974, 1974 | 62/63, 62/64, 62/64 |
| p3 | 256 | 23.86 / 23.71 / 23.92 | 23.83 | 0.9% | = | 21.2 / 22.2 / 21.7 | 111, 111, 111 | 14.5%, 14.5%, 14.5% | 206, 206, 206 | 255, 255, 255 | 1788, 1788, 1788 | 58/66, 58/66, 58/66 |
| p3 | 128 | 22.33 / 22.38 / 22.29 | 22.33 | 0.4% | -6.3% | 21.5 / 21.7 / 22.5 | 240, 240, 240 | 21.5%, 21.5%, 21.5% | 378, 378, 378 | 127, 127, 127 | 1916, 1916, 1916 | 59/64, 59/64, 59/64 |
| p3 | 96 | 21.94 / 21.96 / 21.80 | 21.90 | 0.7% | -8.1% | 22.1 / 22.1 / 21.6 | 273, 273, 273 | 22.9%, 22.9%, 22.9% | 414, 414, 414 | 95, 95, 95 | 1948, 1948, 1948 | 59/64, 59/64, 59/64 |
| p3 | 64 | 21.32 / 20.59 / 20.66 | 20.86 | 3.5% | -12.5% | 22.1 / 20.9 / 21.8 | 305, 305, 305 | 24.6%, 24.7%, 24.7% | 450, 458, 458 | 63, 63, 63 | 1974, 1974, 1974 | 56/62, 55/64, 55/64 |
| plong | 256 | 22.16 / 22.06 / 22.11 | 22.11 | 0.5% | = | 27.8 / 27.8 / 27.6 | 111, 111, 111 | 1.4%, 1.4%, 1.4% | 106, 106, 106 | 255, 255, 255 | 1788, 1788, 1788 | 26/35, 26/35, 26/35 |
| plong | 128 | 20.53 / 20.40 / 20.63 | 20.52 | 1.1% | -7.2% | 28.0 / 28.0 / 27.8 | 240, 240, 240 | 2.6%, 2.6%, 2.6% | 222, 222, 222 | 127, 127, 127 | 1916, 1916, 1916 | 27/33, 27/33, 27/33 |
| plong | 96 | 19.12 / 19.10 / 19.00 | 19.07 | 0.6% | -13.7% | 28.0 / 28.1 / 27.9 | 273, 273, 273 | 3.0%, 3.0%, 3.0% | 251, 251, 251 | 95, 95, 95 | 1948, 1948, 1948 | 24/36, 24/36, 24/36 |
| plong | 64 | 20.71 / 20.73 / 20.86 | 20.77 | 0.7% | -6.1% | 28.0 / 28.1 / 28.0 | 305, 305, 305 | 3.2%, 3.2%, 3.2% | 282, 282, 282 | 63, 63, 63 | 1974, 1974, 1974 | 27/32, 27/32, 27/32 |

The result:
- **Every lower reserve decodes slower,** on every prompt and in every run: −6% to −14%.
- **Prompt rates do not change.**
- **The cache fills as expected:** 240, 273 and 305 experts.
- **The share of expert uses from VRAM** only rises from 10–15% to 17–25%.
- **More experts are swapped in** during the answer: 196 to 358–458 for p1–p3.
- **No run failed.** The highest peak is 1974 MiB over idle.

Keeping more experts on this card costs more than it saves; section 6 asks why. With the cache off, the setting
section 6 recommends, the reserve has nothing to hold back, so the floor change has no use.

## 6. What the expert cache on the card is worth (suite cache)

The M0 build, 10 threads. The first three settings use the MTP draft at window 2:
- **cache-on:** as the m1 suite ran, with 111 experts on the card.
- **cache-frozen:** the same, with the split frozen (`--reproducible`). This is what that flag alone costs.
- **cache-off:** every routed expert on the CPU (`--no-gpu-experts`), not frozen.

After those, still with every expert on the CPU:
- **no-draft-off:** no draft. This gives the draft's gain with no cache on either side.
- **draft-w3-off:** the draft at window 3, in the room the cache left.
- **plong/draft-w2-off:** the long prompt.

"vs cache-on" compares each row with the same prompt's cache-on row.

| test | decode runs (t/s) | mean | spread | vs cache-on | prompt t/s (each run) | experts in VRAM | expert use from VRAM | CPU experts ms/token | router wait ms/token | guesses right | peak VRAM MiB |
|---|---|---:|---:|---:|---|---:|---|---|---|---|---|
| p1/cache-on | 22.91 / 22.94 / 22.65 | 22.83 | 1.3% | = | 22.4 / 22.3 / 22.7 | 111, 111, 111 | 9.6%, 9.6%, 9.6% | 28.3, 28.2, 28.8 | 9.7, 9.8, 9.6 | 23/27, 23/27, 23/27 | 1788, 1788, 1788 |
| p1/cache-frozen | 17.48 / 17.48 / 17.68 | 17.55 | 1.1% | -23.2% | 22.4 / 22.8 / 22.1 | 111, 111, 111 | 1.2%, 1.2%, 1.2% | 33.5, 33.5, 33.3 | 13.5, 13.5, 13.5 | 22/26, 22/26, 22/26 | 1754, 1754, 1754 |
| p1/cache-off | 25.11 / 25.87 / 25.80 | 25.59 | 3.0% | +12.1% | 23.6 / 24.7 / 23.9 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 27.6, 26.3, 26.7 | 6.9, 7.3, 7.2 | 22/26, 22/26, 22/26 | 1678, 1678, 1678 |
| p2/cache-on | 26.45 / 26.53 / 26.62 | 26.53 | 0.6% | = | 22.6 / 22.9 / 22.7 | 111, 111, 111 | 10.6%, 10.6%, 10.6% | 25.1, 24.9, 25.0 | 8.0, 8.1, 8.0 | 62/64, 62/64, 62/64 | 1788, 1788, 1788 |
| p2/cache-frozen | 18.02 / 17.79 / 18.11 | 17.97 | 1.8% | -32.3% | 23.2 / 23.1 / 22.8 | 111, 111, 111 | 1.7%, 1.7%, 1.7% | 34.0, 34.5, 33.8 | 13.5, 13.5, 13.6 | 60/64, 60/64, 60/64 | 1754, 1754, 1754 |
| p2/cache-off | 29.92 / 29.64 / 29.85 | 29.80 | 0.9% | +12.3% | 23.6 / 24.1 / 24.2 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 24.2, 24.3, 24.3 | 5.1, 5.1, 5.0 | 62/64, 62/64, 62/64 | 1678, 1678, 1678 |
| p3/cache-on | 24.01 / 23.86 / 23.49 | 23.79 | 2.2% | = | 21.5 / 21.7 / 21.7 | 111, 111, 111 | 14.4%, 14.5%, 14.5% | 27.0, 27.2, 27.5 | 9.4, 9.3, 9.2 | 58/65, 58/66, 58/66 | 1788, 1788, 1788 |
| p3/cache-frozen | 17.71 / 17.99 / 17.77 | 17.82 | 1.6% | -25.1% | 21.5 / 21.9 / 22.1 | 111, 111, 111 | 1.0%, 1.0%, 1.0% | 34.9, 34.2, 34.6 | 13.9, 13.8, 13.8 | 59/65, 59/62, 59/62 | 1754, 1754, 1754 |
| p3/cache-off | 28.25 / 28.61 / 28.31 | 28.39 | 1.3% | +19.4% | 23.0 / 23.0 / 23.0 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 25.5, 25.2, 25.6 | 4.9, 5.0, 4.9 | 59/67, 59/67, 59/67 | 1678, 1678, 1678 |
| p1/no-draft-off | 15.05 / 15.07 / 14.87 | 15.00 | 1.3% | -34.3% | 24.1 / 23.8 / 24.9 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 35.5, 35.6, 35.7 | 17.3, 17.1, 17.2 | -, -, - | 1528, 1528, 1528 |
| p1/draft-w3-off | 23.78 / 24.00 / 24.03 | 23.94 | 1.0% | +4.8% | 24.3 / 23.3 / 23.9 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 28.0, 28.1, 27.9 | 7.6, 7.6, 7.7 | 24/30, 24/30, 24/30 | 1796, 1796, 1796 |
| p2/no-draft-off | 15.22 / 14.91 / 14.94 | 15.02 | 2.1% | -43.4% | 24.8 / 24.0 / 24.3 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 37.0, 38.2, 38.0 | 18.7, 18.7, 18.7 | -, -, - | 1528, 1528, 1528 |
| p2/draft-w3-off | 29.06 / 29.11 / 29.22 | 29.13 | 0.5% | +9.8% | 23.9 / 24.6 / 23.9 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 24.2, 24.0, 24.0 | 5.7, 5.7, 5.7 | 82/84, 82/84, 82/84 | 1760, 1760, 1760 |
| p3/no-draft-off | 15.21 / 15.18 / 15.10 | 15.16 | 0.7% | -36.3% | 23.6 / 23.2 / 23.7 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 37.5, 37.7, 37.9 | 18.9, 18.9, 19.0 | -, -, - | 1528, 1528, 1528 |
| p3/draft-w3-off | 24.89 / 25.17 / 25.51 | 25.19 | 2.5% | +5.9% | 22.6 / 22.6 / 23.0 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 27.3, 27.0, 26.6 | 6.6, 6.6, 6.6 | 72/90, 72/90, 72/88 | 1814, 1814, 1814 |
| plong/draft-w2-off | 23.73 / 23.73 / 23.80 | 23.75 | 0.3% | - | 26.6 / 26.3 / 26.4 | 0, 0, 0 | 0.0%, 0.0%, 0.0% | 25.5, 25.7, 25.5 | 11.5, 11.7, 11.7 | 25/35, 25/35, 25/35 | 1678, 1678, 1678 |

The result:

1. **With the draft, the cache costs speed.**
   - With every expert on the CPU, decode is +12.1%, +12.3% and +19.4% on p1–p3, and +7.7% on the long prompt
     (23.75 against 22.05 tok/s in m1).
   - The CPU then computes every expert instead of 85–90% of them, yet takes no longer per token: 24–28 against 25–29
     ms.
   - The router wait falls from 8–10 to 5–7 ms per token.
   - So the card's share of the experts makes the card's path longer than the CPU time it saves. Swapping experts in
     and the split's coordination also land on the critical path.
   - Not profiled. The Pascal card's IQ-quant expert kernels and the swaps are the first things to look at.
2. **Without the draft, the cache helps a little.** The m1 suite's no-draft runs, with 212 experts cached, decoded
   16.08 / 16.07 / 16.39 tok/s, against 15.00 / 15.02 / 15.16 here: +7–8%. A plausible reason, not yet checked: a token
   alone meets 8 experts per layer, and the card's part of it is short. A verify batch of 2–3 tokens meets up to 24
   different experts, and few of them are cached.
3. **`--reproducible` costs the draft 23–32% and costs no draft nothing** (parity's no-draft runs: 15.19 / 15.05 /
   15.10). Most likely it runs a verify batch's tokens one at a time, for answers that cannot depend on the batch. With
   every expert on the CPU it is not needed: cache-off and no-draft-off give the parity answers token for token.
4. **The draft with every expert on the CPU gains 71% / 98% / 87% over no draft** (25.59 / 29.80 / 28.39 against
   15.00 / 15.02 / 15.16 tok/s). The answers are the same tokens: all 51, 128 and 128.
5. **Window 3 fits once the cache is off** (peak 1760–1814 MiB) **but is slower than window 2**: −6%, −2% and −11%.
   Acceptance on p1 and p3 falls from 85–88% to 80%. Window 2 stays the setting.
6. **The prompt rate barely moves.** It is 23–25 against 21–23 tok/s on the short prompts, and 26.4 against 27.8 on
   the long one. That leaves prefill as the gap to close (section 2).

**The setting this report recommends for the GTX 1050:**

```
--no-gpu-experts --window 2 --kv q8_0 --max-context 4096 --prompt-batch 16 --stage-mib 32 --threads 10
```

This uses 1678 MiB over idle, decodes at 25.6–29.8 tok/s, and gives answers identical to plain greedy decoding. About
300 MiB of the card is unused, and could hold a larger prompt batch or a longer context.

## 7. What this changes in the plan

The proposal below was adopted on 16 December 2026: `docs/PLAN-2GB.md` now has these milestones.

What the night showed against `docs/PLAN-2GB.md`:
- **M1, the planner's placement, is mostly done by the stock engine for Q2_K_XL.**
  - It already puts every dense weight, the head and the MTP block on the card (1368 MiB).
  - `--no-gpu-experts` already gives "no expert cache".
  - "Decodes in under 1.8 GB" is met: 1678 MiB.
  - The planner's rule, experts last, is now measured as well as reasoned: with the draft, experts on this card cost
    decode speed.
- **M4, MTP for Qwen3.6, works in the stock engine.** It is accepted 85–97% of the time on the short prompts (71–74%
  on the long one), gains 71–98% in decode, and gives exact answers.
- **The real gaps are elsewhere:**
  - prompt processing, about 3× behind llama.cpp
  - the CPU expert path, a fixed ~14 ms a token plus slow arithmetic
  - settings that fit the card only with flags picked by hand
  - a planner whose CPU model assumes bandwidth where the box is held up by arithmetic

The milestones I would propose instead:

| | Scope | Done when |
|---|---|---|
| M1 | **A 2 GB profile.** On a card under 3 GiB the engine picks this report's settings itself: experts on the CPU when drafting, MTP window 2, KV q8_0, prompt and staging buffers sized to the free VRAM. The reserve floor change is dropped | `strata-fourgbvram --model M` with no flags fits and decodes at this report's cache-off rates, answers equal to plain greedy |
| M2 | **Prefill.** Spend the ~300 MiB the cache left on large prompt batches, with experts streamed through the card a layer at a time (the old M2; llama.cpp's `-ub 128` path shows the rate is there) | the 2,541-token prompt at llama.cpp's rate or better: 78 tok/s at `-ub 128` |
| M3 | **The CPU expert path.** Profile it (`--trace-dir`), cut the fixed cost per token, and speed up the AVX2 kernels for IQ quants. The planner's CPU model becomes a compute rate per thread for each quant type | decode +20% over this report; planner ceilings within 15% of measured |
| M4 | **Qwen3.6 UD-Q3_K_M** (downloading) with dense requantized at load, the old M3, behind the quality gate. It also shows whether K-quant experts unpack faster on AVX2 | gate passed; tok/s against Q2_K_XL |
| M5–M6 | Qwen4, unchanged | as now |

Kept as a standing gate on every change: MTP acceptance ≥ 80% on p1–p3, and the cache-off answers identical with
and without the draft.

The benchmark reference stays llama.cpp at `-ngl 99 -ot exps=CPU -ub 128 -fa on`: decode 14.4 tok/s, prompts 74–83
tok/s.

## 8. M1: the card's own settings, with no flags (suites m1-auto and m1-final)

Measured on 16 December 2026 from 09:23 to 09:41, after the plan's revision (section 7).

**The change** (`small_card_settings()` in `src/fourgbvram/engine.cpp`). On one CUDA card under 3 GiB, each of these
options that the command line leaves out takes the setting measured best in sections 2 to 6:
- `--prompt-batch 16` and `--stage-mib 32`
- `--kv q8_0`, for qwen35moe models
- where the model has a block that guesses ahead: `--window 2` and `--no-gpu-experts`
- where it has none, or with `--no-draft`: `--window 1`, with the expert cache

A flag that is given keeps its value, and `STRATA_SMALL_CARD=0` keeps every default. The engine prints the settings
it took. `--threads` and `--max-context` keep their defaults: 10 threads on this box (the engine's log says so) and
8,192 tokens, against the 4,096 of the runs by hand.

**The runs.** The engine with no flag but the prompt and `--max-new` (`pN/auto`, `plong/auto`), and with `--no-draft`
alone (`pN/auto-nodraft`). Each is set against the same prompt run by hand the night before:
- `pN/auto` against cache `pN/cache-off`, the best setting found. Its answers are compared with parity
  `pN/no-draft`, plain greedy decoding.
- `pN/auto-nodraft` against m1 `pN/no-draft`, the expert cache without guesses.
- `plong/auto` against cache `plong/draft-w2-off`.

Suite m1-final is the engine as committed:

| test | decode runs (t/s) | mean | spread | by hand (suite/test): runs | by hand mean | auto vs by hand | prompt t/s (each run) | experts in VRAM | peak VRAM MiB | guesses right | answers alike across runs | answer equal to |
|---|---|---:|---:|---|---:|---:|---|---|---|---|---|---|
| p1/auto | 25.21 / 26.05 / 25.65 | 25.64 | 3.3% | cache p1/cache-off: 25.11 / 25.87 / 25.80 | 25.59 | +0.2% | 22.9 / 24.0 / 23.9 | 0, 0, 0 | 1682, 1682, 1682 | 22/26 / 22/26 / 22/26 | yes | yes (parity p1/no-draft) |
| p2/auto | 30.00 / 29.73 / 29.79 | 29.84 | 0.9% | cache p2/cache-off: 29.92 / 29.64 / 29.85 | 29.80 | +0.1% | 24.4 / 24.1 / 24.3 | 0, 0, 0 | 1682, 1682, 1682 | 62/64 / 62/64 / 62/64 | yes | yes (parity p2/no-draft) |
| p3/auto | 28.66 / 28.59 / 28.44 | 28.56 | 0.8% | cache p3/cache-off: 28.25 / 28.61 / 28.31 | 28.39 | +0.6% | 23.3 / 22.5 / 22.8 | 0, 0, 0 | 1682, 1682, 1682 | 59/67 / 59/67 / 59/67 | yes | yes (parity p3/no-draft) |
| p1/auto-nodraft | 15.99 / 16.19 / 16.12 | 16.10 | 1.2% | m1 p1/no-draft: 16.03 / 16.23 / 15.99 | 16.08 | +0.1% | 21.8 / 22.5 / 21.6 | 208, 208, 208 | 1738, 1738, 1738 | - / - / - | yes | no (m1 p1/no-draft) |
| p2/auto-nodraft | 16.10 / 16.07 / 15.89 | 16.02 | 1.3% | m1 p2/no-draft: 16.06 / 16.10 / 16.05 | 16.07 | -0.3% | 23.3 / 22.9 / 23.3 | 208, 208, 208 | 1738, 1738, 1738 | - / - / - | yes | yes (m1 p2/no-draft) |
| p3/auto-nodraft | 16.54 / 16.41 / 16.42 | 16.46 | 0.8% | m1 p3/no-draft: 16.60 / 16.26 / 16.30 | 16.39 | +0.4% | 22.3 / 21.7 / 21.8 | 208, 208, 208 | 1738, 1738, 1738 | - / - / - | yes | no (m1 p3/no-draft) |
| plong/auto | 23.68 / 23.76 / 23.87 | 23.77 | 0.8% | cache plong/draft-w2-off: 23.73 / 23.73 / 23.80 | 23.75 | +0.1% | 26.4 / 26.6 / 26.3 | 0, 0, 0 | 1682, 1682, 1682 | 25/35 / 25/35 / 25/35 | yes | yes (cache plong/draft-w2-off) |

The result:
- **M1 is done.** With no flags:
  - The engine decodes at 25.6 / 29.8 / 28.6 tok/s, within 0.6% of the setting picked by hand (25.6 / 29.8 /
    28.4).
  - Its peak is 1682 MiB, 4 MiB over the runs by hand, most likely for the 8,192-token context.
  - In all 9 runs, every answer is the same tokens as plain greedy decoding.
  - The long prompt decodes at 23.8 tok/s and reads at 26.4, as by hand.
- **With `--no-draft` alone, as by hand.**
  - It takes windows of 1 and keeps 208 experts on the card, against 212 at 4,096 tokens.
  - It decodes at 16.0–16.5 tok/s, within 0.4% of the runs by hand.
  - Its answers to p1 and p3 differ from those runs. With the cache on the card, an answer depends on which
    experts the card computes (section 2, "Draft against no draft"), and 4 fewer are cached here. That is the
    likely cause; it was not checked further.

**The first build (suite m1-auto)** left the window at the engine's default of 4 when the model did not guess.
- With `--no-draft`, the guesses from repeats (`--lookup`) still ran, and each needs a copy of the recurrent state
  in VRAM.
- Those copies took the room of the expert cache: 0 experts on the card, peaks of 1952–1974 MiB.
- Decode was 14.84 / 14.30 / 14.76 tok/s (runs: 14.80 / 14.91 / 14.81, 14.19 / 14.38 / 14.34, 14.83 / 14.80 /
  14.65), 8–11% slower than with the cache.
- The committed build takes windows of 1 there.
- Its runs with the draft matched m1-final's: 25.82 / 29.93 / 28.31 tok/s, with the same answers.

Both suites' tables, every column, are in `night8/results.md` on the ML350.

## 9. M2: the prompt (suites m2-explore and m2-final)

Measured on 16 December 2026 from 09:59 to 10:54.

**Where the prompt's time went.** The engine already reads a long prompt a layer at a time (`Engine::read()`):
- each call's rows go to pinned RAM between layers;
- from 32 tokens a batch, the experts are multiplied on the card;
- a staging buffer that the read widens (`--stage-read-mib`) holds a layer's experts, so they cross PCIe once a read.

M1's settings (batches of 16) left that path off. Turned on, it was hardly faster: batches of 32 to 128 read the
2,541-token prompt at 20–36 tok/s.

`nvprof` on a read in batches of 64 found why: Strata's own prompt products (`mmq_own.cu`) have no tile for a card
before Volta. There each expert matrix a batch uses is dequantized to halves and multiplied by cuBLAS, for every batch
of the read:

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
| own | M1's (batches of 16) | 26.6 | 361 | 1682 |
| own | `--prompt-batch 32 --stage-read-mib 256` | 19.6 | 295 | 1938 |
| own | `--prompt-batch 64 --stage-read-mib 256` | 28.4 | 269 | 1966 |
| own | `--prompt-batch 128 --stage-read-mib 256` | 36.0 | 215 | 1868 |
| own | `--prompt-batch 256` | 54.3 | 167 | 1924 |
| MMQ | M1's (batches of 16) | 25.8 | 361 | 1682 |
| MMQ | `--prompt-batch 64 --stage-read-mib 256` | 91.5 | 271 | 1930 |
| MMQ | `--prompt-batch 128 --stage-read-mib 256` | 92.0 | 217 | 1828 |
| MMQ | `--prompt-batch 192` | 108.0 | 195 | 1850 |
| MMQ | `--prompt-batch 256` | 125.1 | 173 | 1872 |
| MMQ | `--prompt-batch 256 --stage-mib 128` | 135.6 | 77 | 1968 |
| MMQ | `--prompt-batch 384` | 140.5 | 131 | 1914 |
| MMQ | `--prompt-batch 512` | 168.0 | 87 | 1958 |
| MMQ | `--prompt-batch 256`, 7,623-token prompt | 118.3 | 173 | 1872 |
| MMQ | `--prompt-batch 384`, 7,623-token prompt | 136.7 | 131 | 1914 |

What the table shows:
- **Larger batches pay more than a widened staging buffer.** A larger batch copies and decodes a layer's experts
  fewer times a read.
- **Batches of 512 left 30 MiB of the card's 1,992,** and a widened buffer needs the room a large batch takes.
- **A 7,623-token prompt peaked as high as the 2,541-token one.**

**The change.**
- **The card's settings:** on a card under 3 GiB, prompt batches of 384 with MMQ and 256 with Strata's own products
  (`Mmq::llama()`). Own products take about 50 MiB more at the same batch.
- **The build:** `setup.py` builds `strata-fourgbvram` for a card before Volta with MMQ (`fourgbvram_prompt_defs()`).
  CMake warns when a build for such a card has no MMQ.

**Suite m2-final**, the engine as committed with no settings flag, 3 runs of each:

| test | build | prompt runs (t/s) | mean | spread | vs llama.cpp | decode after it (t/s) | peak VRAM MiB | answers alike across runs |
|---|---|---|---:|---:|---:|---|---|---|
| plong/auto | MMQ | 140.7 / 139.8 / 139.9 | 140.1 | 0.6% | 1.79x | 23.37 / 23.24 / 23.44 | 1914, 1914, 1914 | yes |
| plong/nodraft-off | MMQ | 140.6 / 140.1 / 140.2 | 140.3 | 0.4% | 1.80x | 13.34 / 13.30 / 13.68 | 1748, 1748, 1748 | yes |
| plong/auto-own | own | 54.5 / 54.3 / 54.2 | 54.3 | 0.6% | 0.70x | 23.41 / 23.17 / 23.40 | 1924, 1924, 1924 | yes |
| plong3/auto | MMQ | 136.9 / 136.2 / 136.2 | 136.4 | 0.5% | 1.75x | 11.12 / 11.04 / 11.36 | 1914, 1914, 1914 | yes |
| plong/llama | llama.cpp 3cf0325, -ub 128 -fa on -t 10 | 78.0 / 78.0 / 78.3 | 78.1 | 0.4% | 1.00x | - | 1674, 1674, 1674 | - |

| test | decode runs (t/s) | mean | M1 (m1-final) runs | M1 mean | vs M1 | peak VRAM MiB | guesses right | answers alike | answer equal to parity no-draft |
|---|---|---:|---|---:|---:|---|---|---|---|
| p1/auto | 25.76 / 25.76 / 25.67 | 25.73 | 25.21 / 26.05 / 25.65 | 25.64 | +0.4% | 1912, 1912, 1912 | 22/26 / 22/26 / 22/26 | yes | yes |
| p2/auto | 29.70 / 29.70 / 29.31 | 29.57 | 30.00 / 29.73 / 29.79 | 29.84 | -0.9% | 1912, 1912, 1912 | 62/64 / 62/64 / 62/64 | yes | yes |
| p3/auto | 28.70 / 28.43 / 28.37 | 28.50 | 28.66 / 28.59 / 28.44 | 28.56 | -0.2% | 1912, 1912, 1912 | 59/67 / 59/67 / 59/67 | yes | yes |

The result:
- **M2 is done.** The engine built with MMQ reads the 2,541-token prompt at 140.1 tok/s, 1.79× llama.cpp's 78.1 on
  the same prompt.
  - A 7,623-token prompt reads at 136.4 tok/s.
  - Every run fits, with a peak of 1914 MiB.
  - Strata's own build reads at 54.3 tok/s, twice M1's 26.6, but still 0.70× llama.cpp.
- **The standing gate holds.**
  - On the long prompt the answer is the same with and without the draft, every expert on the CPU.
  - On the short prompts the draft is accepted 85–97% of the time, and decode is M1's within 1%, with answers equal
    to plain greedy decoding.
- **The long prompt's answer changes with the products.** MMQ multiplies int8 rows, as llama.cpp does, where Strata's
  own products multiply halves. Its first sentence:
  - MMQ: "The document describes 4gbVramStrata, a project enabling the local execution of large Mixture-of-Experts
    LLMs on 4 GB VRAM laptops through adaptive PCIe caching and optimized CUDA kernels."
  - Strata's own build: "4gbVramStrata is an open-source engine that enables running large Mixture-of-Experts LLMs
    locally on laptops with only 4 GB of VRAM, featuring adaptive PCIe expert caching and a live telemetry Web UI."

  The project's quality gate (`docs/QUALITY-4GB.md`, through the server) was not run here.
- **The prompt's batches now hold their VRAM.** The short prompts peak at 1912 MiB, against 1682 in M1. Decode is no
  slower for it.

Both tables are also in `night9/results.md` on the ML350, and the profile in `night9/pb64.nvprof.txt`.

## 10. M3: the CPU's IQ expert products (suite m3-iq)

Measured on 16 December 2026 from 12:47 to 13:17, on the branch `m3-iq-kernels`.

**The question.** With every routed expert on the CPU, the experts take 24–27 ms of each token (section 8).
- 37 of the 40 layers are IQ2_XS for gate and up (rows of 2,048 values) and IQ3_XXS for down (rows of 512).
- Layers 34 and 38 have IQ4_XS down. Layer 39 has IQ3_XXS gate and up, and IQ4_XS down. The draft block's are Q2_K and Q3_K.
- A decode call is one activation row against about nine experts, so ggml's one-row kernels do the work.

Two ways to make them faster were tried, cheapest first: four weight rows a call, then the rows repacked at load.

**What the one-row kernels spend their time on.** `quant_bench`, one thread, rows of the bench's sizes:

| kernel | from DRAM | from L2 | values a second (DRAM) |
|---|---:|---:|---:|
| IQ2_XS (74 bytes a block of 256 values) | 2.55 GB/s | 2.68 GB/s | 8.8 G |
| IQ3_XXS (98 bytes) | 2.12 GB/s | 2.29 GB/s | 5.5 G |
| IQ4_XS (136 bytes) | 6.44 GB/s | 7.26 GB/s | 12.1 G |

- **Memory does not hold them up.** From L2 they are only 5–13% faster than from DRAM.
- **IQ2_XS and IQ3_XXS spend most of their work fetching grid words.**
  - A packed block gives each group of values as an index into a table of words: 8 values a 9-bit index for IQ2_XS, 4 values
    an 8-bit one for IQ3_XXS.
  - Each group of 8 values also has a 7-bit index of its signs.
  - IQ4_XS's values are a 4-bit code each, and one pshufb turns 32 codes into values. It makes 1.4× IQ2_XS's values a second
    and 2.2× IQ3_XXS's.

**The bench.** `fourgbvram_expert_dot_bench` is new.
- **The rows:** the model's own experts, here layers 4–7, 984 MiB of IQ2_XS and IQ3_XXS.
- **The work:** each thread takes experts at random and multiplies all the rows of one by one activation row, as decode does.
  The threads start together and run 3 s.
- **A thread's rate:** the packed bytes it multiplied over its own time. The tables give the mean of the threads.
- **Cycles:** after its run each thread times its clock with a chain of adds, which gives the cycles a block of 256 values took.
  Alone, the clock read anywhere from 1.75 to 3.38 GHz, so cycles are given at 10 threads only, where it read 2.52–2.59.
- **Bits:** `--check 16` compares every value of 16 experts' rows with the engine's kernel's, bit for bit.

### Four weight rows a call: no

One run each, 2 s a measurement. The kernels are in commit 26ebaeb8; commit 735874e2 takes them out of the build again.

| kernel | bits | 1 thread GB/s | 10 threads, GB/s a thread | vs one row, 10 threads |
|---|---|---:|---:|---:|
| IQ2_XS, one row (ggml's, the engine's) | = | 2.070 | 1.760 | = |
| IQ2_XS, four rows, grid words by broadcast loads and blends | the same | 2.194 | 1.744 | 0.99× |
| IQ2_XS, four rows, grid words by gathers | the same | 2.022 | 1.629 | 0.93× |
| IQ3_XXS, one row (ggml's) | = | 2.152 | 1.682 | = |
| IQ3_XXS, four rows, broadcast loads and blends | the same | 1.854 | 1.705 | 1.01× |
| IQ3_XXS, four rows, gathers | the same | 1.992 | 1.578 | 0.94× |
| IQ4_XS, one row (ggml's), layers 34–39 | = | 6.466 | 4.861 | = |
| IQ4_XS, four rows (the kernel already in the tree, not used on AVX2) | the same | 6.102 | 4.501 | 0.93× |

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
  - IQ2_XS: one row a call. A four-row kernel of the unpacked blocks read 2.0 GB/s a thread at 10 threads, against 3.1 for one
    row a call: four rows 848 bytes apart, a block at a time, are not a stream the core's prefetchers follow.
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
| IQ2_XS, ggml's one row | 2.082 / 1.788 / 2.192 | 2.021 | 20.0% | 1.735 / 1.776 / 1.726 | 1.746 | 2.9% | 17.46 | 109.0 | = |
| IQ2_XS, unpacked, one row | 4.093 / 4.112 / 3.952 | 4.052 | 3.9% | 3.169 / 3.166 / 3.168 | 3.168 | 0.1% | 31.68 | 60.1 | 1.81× |
| IQ3_XXS, ggml's one row | 2.086 / 2.122 / 2.138 | 2.115 | 2.5% | 1.649 / 1.654 / 1.683 | 1.662 | 2.0% | 16.62 | 152.6 | = |
| IQ3_XXS, unpacked, four rows | 4.526 / 4.684 / 4.435 | 4.548 | 5.5% | 3.538 / 3.531 / 3.524 | 3.531 | 0.4% | 35.31 | 71.7 | 2.12× |

- **Every value had the engine kernel's bits:** in each run, 8,192 of IQ2_XS and 32,768 of IQ3_XXS. `cpu_x4_test` checks the
  same on random blocks with real scales, rows of 256 to 4,096 values.
- **At 10 threads the copies are read at 45.4 and 48.3 GB/s.** That is 80–85% of what the host reads (56.6 GB/s, section 3), so
  faster products of these rows would soon be held up by memory.
- **The copy is 13.2 GiB for this model.**
  - Unpacking it takes 2.4–2.5 s on the 10 workers, so the engine loads in 2.9–3.1 s instead of 0.5–0.7 s.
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
| p1/base | 26.14 / 25.30 / 26.13 | 25.86 | 3.2% | = | 26.3, 27.5, 26.2 | 7.4, 8.2, 7.5 | 23.4 / 21.9 / 24.0 | 22/26 / 22/26 / 22/26 | 1912, 1912, 1912 | yes | = |
| p1/unpack | 27.14 / 27.34 / 27.15 | 27.21 | 0.7% | +5.2% | 20.6, 20.4, 20.4 | 10.7, 10.6, 10.8 | 26.8 / 27.2 / 26.7 | 22/26 / 22/26 / 22/26 | 1912, 1912, 1912 | yes | yes |
| p1/unpack-off | 25.37 / 25.18 / 25.49 | 25.35 | 1.2% | -2.0% | 27.2, 27.4, 27.2 | 7.4, 7.2, 7.3 | 23.2 / 23.1 / 23.3 | 22/26 / 22/26 / 22/26 | 1912, 1912, 1912 | yes | yes |
| p2/base | 29.86 / 29.81 / 29.67 | 29.78 | 0.6% | = | 24.3, 24.5, 24.4 | 5.0, 4.9, 5.1 | 23.9 / 24.0 / 23.9 | 62/64 / 62/64 / 62/64 | 1912, 1912, 1912 | yes | = |
| p2/unpack | 31.02 / 30.93 / 30.83 | 30.93 | 0.6% | +3.9% | 18.3, 18.8, 18.1 | 8.9, 8.7, 9.3 | 28.8 / 27.1 / 28.5 | 62/64 / 62/64 / 62/64 | 1912, 1912, 1912 | yes | yes |
| p2/unpack-off | 29.47 / 29.95 / 29.70 | 29.71 | 1.6% | -0.2% | 24.9, 24.3, 24.4 | 4.8, 5.1, 5.0 | 23.9 / 23.6 / 24.2 | 62/64 / 62/64 / 62/64 | 1912, 1912, 1912 | yes | yes |
| p3/base | 28.76 / 28.36 / 28.28 | 28.47 | 1.7% | = | 25.0, 25.4, 25.7 | 5.1, 5.0, 4.8 | 23.2 / 22.8 / 23.2 | 59/67 / 59/67 / 59/67 | 1912, 1912, 1912 | yes | = |
| p3/unpack | 29.78 / 29.50 / 29.49 | 29.59 | 1.0% | +3.9% | 19.0, 19.1, 19.1 | 9.2, 9.5, 9.3 | 27.8 / 26.4 / 27.7 | 59/67 / 59/67 / 59/67 | 1912, 1912, 1912 | yes | yes |
| p3/unpack-off | 28.62 / 28.66 / 28.43 | 28.57 | 0.8% | +0.4% | 25.4, 25.1, 25.3 | 4.9, 5.0, 5.0 | 23.4 / 23.0 / 23.0 | 59/67 / 59/67 / 59/67 | 1912, 1912, 1912 | yes | yes |
| plong/base | 25.64 / 25.69 / 25.31 | 25.55 | 1.5% | = | 1.3, 1.3, 1.3 | 0.3, 0.3, 0.3 | 140.0 / 140.3 / 139.8 | 55/69 / 55/69 / 55/69 | 1914, 1914, 1914 | yes | = |
| plong/unpack | 26.20 / 26.06 / 26.17 | 26.14 | 0.5% | +2.3% | 1.0, 1.0, 1.0 | 0.5, 0.5, 0.6 | 140.1 / 139.9 / 139.8 | 55/69 / 55/69 / 55/69 | 1914, 1914, 1914 | yes | yes |

The result:
- **The CPU's experts take 23–25% less time a token, and decode is 3.9–5.2% faster** on p1–p3, and 2.3% faster after the long
  prompt.
- **Every answer is base's, token for token, and so are the guesses.** With `STRATA_CPU_UNPACK=0` the branch decodes as base,
  within 2%.
- **The CPU now waits for the card.**
  - Router wait is the CPU's wait for the card to route the next layer. It goes from 5.0–7.7 to 9.0–10.7 ms a token.
  - That is most of what the experts gained: a token takes 1.3–1.9 ms less, where the experts take 6.0–6.3 ms less.
  - What holds decode up now is the card's side of each layer and the fixed part of each layer's round trip (section 3), not the
    CPU's products.
- **Short prompts read 16–18% faster** (23.1–23.9 to 26.9–28.1 tok/s): their experts are computed on the CPU too. The long
  prompt reads at 140 tok/s either way: its products are the card's.
- **M3's target is not reached by the products alone.** The target is +20% decode over the best of section 6. The rest has to
  come from the round trip and the card's side.

What it leaves:
- **Whether the copy is worth its RAM is your call.** It is 13.2 GiB beside the 12.6 GB model file, on a box with 64 GB, and it
  is on by default where every expert is on the CPU. `STRATA_CPU_UNPACK=0` turns it off.
- **Only measured on Broadwell.** The unpacked kernels are AVX2. A CPU with AVX-512 takes them too, untested. The packed AVX2
  kernels stay as they were.
- **Other formats are untested.** IQ2_XXS, IQ2_S and IQ3_S have grids too, and could be unpacked the same way. This model has none
  of them on the CPU.

Every run is in `results/bench.db` (suite `m3-iq`), the bench's output in `m3iq/bench-r1.txt` to `bench-r3.txt`, and the table
above came from `bench/m3iq_table.py`.

## 11. M3: decode as merged (suites m3-explore, m3-final and m3-planner)

Measured on 16 December 2026 from 11:28 to 15:01. Section 10 is the CPU kernels' half of M3, from its own branch;
this section is the rest, and the two together on `planner-2gb`.

### The workers slept at every layer

The CPU experts' workers spun 20,000 `pause` instructions before they slept, "about a millisecond".
- That holds where `pause` takes about 140 cycles (Skylake and later). On Broadwell it takes about 10, so on this
  Xeon E5-2640 v4 the spin lasted about 80 µs.
- That is less than the card's part of a layer in a decode step, about 0.4 ms. So the workers slept at every layer,
  and every layer woke them again.
- They now spin 1 ms by the clock (`STRATA_SPIN_US`).

Exploration, one run each, p1–p3, 128 tokens (suite m3-explore):

| idle spin | p1 | p2 | p3 |
|---|---:|---:|---:|
| about 80 µs (the old count, here) | 24.60 | 29.48 | 28.35 |
| 1 ms (the new default) | 27.36 | 31.10 | 29.66 |
| 3 ms | 27.59 | 30.96 | 29.78 |

**Thread count and pinning** (one run each, 1 ms spin): 15 threads gave +1%, 8 and 20 threads less, and
`STRATA_CPU_AFFINITY=1` (one worker a core) 2–4% less. The default stays 10 threads, unpinned.

**Where a call's time goes** (`STRATA_CPU_PROF=1`, new, p2, 128 tokens):
- **Calls:** 5,144 calls, mostly of one row against 8.9 distinct experts, 650 µs each.
- **Busy threads:** the 10 workers are 93% busy, all of it in the IQ2_XS and IQ3_XXS products at about 1.5 GB/s a
  thread.
- **No waiting:** waiting for gate/up before down, quantizing and summing take under 3%.

### The card computing some experts: tried, made decode slower

The engine already copies experts to the card from a pinned copy in RAM, the adaptive PCIe split of its expert-cache
mode. Made to work with every expert on the CPU and the half-step pipeline, it pinned a 10.4 GiB copy at load (4.1 s)
and copied a few of each call's experts to the card while the CPU computed the rest.

One run each, p2, 128 tokens:

| experts a call on the card | decode t/s | experts from the card | CPU experts ms/token | card wait ms/token |
|---|---:|---:|---:|---:|
| none (the 1 ms spin, above) | 31.10 | 0% | 22.5 | 5.1 |
| adaptive (it fell to about 0.1 a call) | 31.85 | 2.6% | 22.0 | 5.3 |
| 1 | 29.05 | 11.1% | 22.6 | 7.3 |
| 2 | 26.58 | 20.1% | 18.5 | 13.9 |
| 3 | 24.87 | 28.8% | 16.5 | 17.5 |
| 4 | 22.30 | 36.6% | 15.9 | 21.9 |

Why it lost:
- **The card's IQ products are slow on Pascal.** By `nvprof`, the engine's `mmvq_slots_kernel` took about 290 µs for
  IQ2_XS gate and up and about 250 µs for IQ3_XXS down, for 3 experts. That is as long as the 10 CPU threads take
  for all 9 of a call's experts.
  - The `STRATA_SLOTS_WARP`, `STRATA_IQ_SLOT_LANES` and `STRATA_IQ3_LANES` variants were no faster.
  - llama.cpp's own matrix-vector product is about 5× faster on this card (`test-backend-ops`: 4096 × 14336 IQ2_XS
    in 583 µs, IQ3_XXS in 688 µs).
  - This is likely also why the expert cache on the card cost the draft speed in section 6.
- **The copies slowed the CPU.** Its products fell from about 1.5 to 1.4 GB/s a thread while the copies ran.
- **A call's copies waited for the one before.** They waited for the previous call's experts on the card to be done.
- **The answers would no longer repeat.** The card's products round differently from the CPU's, and which experts
  went to the card depended on timing.

It is not in the tree.

### M3 as merged (suite m3-final)

The 1 ms spin, and the IQ2_XS and IQ3_XXS experts unpacked at load (section 10). The MMQ build, no settings flag, 3
runs each:

| test | decode runs (t/s) | mean | spread | vs M1's best | vs M2 (m2-final) | CPU experts ms/token | card wait ms/token | guesses right | answers alike | answer equal to |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| p1/auto | 29.73 / 29.45 / 29.48 | 29.55 | 0.9% | +15.5% | +14.9% | 16.0 / 15.1 / 15.4 | 12.7 / 12.6 / 12.5 | 22/26 / 22/26 / 22/26 | yes | parity no-draft: yes |
| p1/auto-nounpack | 28.08 / 27.84 / 27.89 | 27.94 | 0.9% | +9.2% | +8.6% | 23.4 / 23.5 / 23.1 | 7.7 / 7.7 / 7.8 | 22/26 / 22/26 / 22/26 | yes | parity no-draft: yes; p1/auto: yes |
| p1/nodraft-off | 24.44 / 24.37 / 24.44 | 24.42 | 0.3% | -4.6% | -5.1% | 15.1 / 15.2 / 15.3 | 17.4 / 17.5 / 17.5 | - / - / - | yes | parity no-draft: yes; p1/auto: yes |
| p2/auto | 32.44 / 32.27 / 32.23 | 32.31 | 0.6% | +8.4% | +9.3% | 13.8 / 14.3 / 14.1 | 11.9 / 11.8 / 11.9 | 62/64 / 62/64 / 62/64 | yes | parity no-draft: yes |
| p2/auto-nounpack | 30.76 / 30.90 / 31.07 | 30.91 | 1.0% | +3.7% | +4.5% | 23.1 / 22.6 / 22.1 | 4.8 / 5.1 / 5.4 | 62/64 / 62/64 / 62/64 | yes | parity no-draft: yes; p2/auto: yes |
| p2/nodraft-off | 24.59 / 24.63 / 24.09 | 24.44 | 2.2% | -18.0% | -17.4% | 14.7 / 14.4 / 15.1 | 18.8 / 18.9 / 19.0 | - / - / - | yes | parity no-draft: yes; p2/auto: yes |
| p3/auto | 31.21 / 31.06 / 31.00 | 31.09 | 0.7% | +9.5% | +9.1% | 14.7 / 14.6 / 14.6 | 11.7 / 12.0 / 12.0 | 59/65 / 59/65 / 59/65 | yes | parity no-draft: yes |
| p3/auto-nounpack | 29.73 / 29.60 / 29.91 | 29.75 | 1.0% | +4.8% | +4.4% | 23.5 / 23.9 / 22.8 | 5.2 / 5.0 / 5.7 | 59/67 / 59/67 / 59/67 | yes | parity no-draft: yes; p3/auto: yes |
| p3/nodraft-off | 24.55 / 24.29 / 24.09 | 24.31 | 1.9% | -14.4% | -14.7% | 14.6 / 14.8 / 15.2 | 19.3 / 19.1 / 19.1 | - / - / - | yes | parity no-draft: yes; p3/auto: yes |

The long prompt: prompt 140.1 / 140.5 / 140.0 tok/s (M2: 140.7 / 139.8 / 139.9), decode after it 25.97 / 25.93 / 25.72 tok/s (M2: 23.37 / 23.24 / 23.44), peak VRAM 1914, 1914, 1914 MiB, answers alike across runs.

The result:
- **Decode with the draft:** 29.6 / 32.3 / 31.1 tok/s, +15.5% / +8.4% / +9.5% over M1's best by hand.
  - The spin alone gives +9.2% / +3.7% / +4.8%.
  - The +20% target is not reached.
- **Plain decoding with every expert on the CPU** is 24.3–24.4 tok/s, against 15.0–15.2 in M1 (section 6): +60%.
- **Every answer is plain greedy decoding's,** and with every expert on the CPU the same with and without the draft.
- **The card is now the limit.**
  - The CPU's experts take 14–16 ms a token, down from 23. The CPU's wait for the card rose from 5 to 12 ms a token.
  - In halves the card reads every layer's dense weights twice a step. The engine times both ways and keeps halves
    (`pick_way()`).
  - The next gain is on the card's side: its dense products on Pascal, and the round trip of every layer.

### The planner's CPU model (suite m3-planner)

`tools/vram_planner.py` modelled the CPU's experts as the host's bandwidth × 0.7. Section 3 showed the arithmetic
bounds them, so the model now has:
- **The CPU's products:** each expert type at its own GB/s a thread times `--threads`, capped by the bandwidth.
  - Measured by `STRATA_CPU_PROF` at 10 threads: IQ2_XS 2.09 and IQ3_XXS 2.48 GB/s a thread, unpacked.
  - Other types: `--cpu-other-gbs`, 2.0, an assumption.
- **A fixed cost a MoE layer** (`--layer-us`): 233 µs, fitted to plain decoding at 10 threads.
- **`--no-gpu-experts`:** no expert cache, the engine's small-card setting.

Plain decoding, p2, 128 tokens, 3 runs each, against the planner's figure (Qwen3.6 UD-Q2_K_XL,
`--no-gpu-experts --kv-type q8_0 --context 8192 --kv-window 8192`):

| setting | runs (t/s) | mean | the CPU's products, a thread | planner | planner vs measured |
|---|---|---:|---|---:|---:|
| 10 threads, unpacked (fitted) | 24.30 / 24.22 / 24.44 | 24.32 | 2.09 / 2.48 GB/s | 24.3 | 0% |
| 10 threads, ggml's kernels | 20.06 / 19.99 / 19.96 | 20.00 | 1.46 / 1.37 GB/s | 20.4 | +2% |
| 5 threads, unpacked | 19.97 / 19.74 / 20.57 | 20.09 | 2.58 / 2.98 GB/s | 17.9 | −11% |
| 5 threads, ggml's kernels | 13.92 / 13.94 / 13.98 | 13.95 | 1.50 / 1.43 GB/s | 13.9 | 0% |

How the planner was run:
- The ggml rows give it the measured rates (`--cpu-type-gbs IQ2_XS=1.46 --cpu-type-gbs IQ3_XXS=1.37`).
- The 5-thread rows add `--threads 5` and keep the 10-thread rates. A thread is faster when fewer share the memory,
  which is the −11%.
- Every figure is within 15% of the measurement, as M3 asked.
- The draft's gain is not in the model.

## 12. M3: the card's side (suites m3-card, m3-card-final and m3-card-final-planner)

Measured on 16 December 2026 from 16:41 to 18:08. After section 11 the card limited decode. This section is the
card's matrix-vector products: why they were slow on the GTX 1050, the kernels that replace them on a Pascal card, and
decode with them.

### Where a drafted step went

`nvprof --print-gpu-trace` of p2 with M3's binary, 64 tokens:
- **The card was busy 96% of a step.** A drafted step (about two tokens) took 62.3 ms, of which the card's kernels
  ran 60.0 ms. The CPU's experts, about 28 ms a step, were hidden behind them.
- **The card's kernels took 29.6 ms a token**, drafted or not (plain decoding: about 30 ms).
- **Most of that was matrix-vector products at 25–60 GB/s.** A plain read kernel reads 105.8 GB/s on this card.

| kernel (Qwen3.6's matrix) | calls a step | ms a step | GB/s |
|---|---:|---:|---:|
| Q5_K attn_qkv and attn_q, 2048 inputs | 79 | 15.1 | 60 |
| Q6_K ssm_out, 4096 inputs | 62 | 7.9 | 54 |
| Q4_K head, two columns (the verify) | 1 | 6.3 | 45 |
| Q5_K attn_gate | 60 | 5.7 | 60 |
| the GDN state update | 60 | 4.7 | 54 |
| F32 router | 80 | 3.4 | 50 |
| Q4_K draft head, 131,072 rows | 1 | 2.9 | 53 |
| Q6_K shared expert down, 512 inputs | 79 | 2.7 | 25 |
| Q5_K shared expert gate and up | 158 | 2.3 | 50 |

### Why: llama.cpp's layout on five SMs

- **Strata's products are llama.cpp's.**
  - A block of four warps takes a row. A row of 2048 inputs is 8 super-blocks, so each thread computes one 16-value
    piece, then the block reduces through shared memory behind a barrier.
  - Every piece reads its activation values and their scales again, and sums those values with dp4a again.
- **llama.cpp's own products are no faster here.** `test-backend-ops perf`, 4096 × 14336, one column:
  - Q4_K 66 GB/s, Q5_K 66, Q6_K 55.
  - F16 103, F32 106.
  - The memory is there; the quantized kernels' instructions per weight are not.
- **Strata's interleaved kernels help little.** These are bitwise the same as the exact kernels, with rows a warp
  chosen per card (`mmvq_il_parity --bench`):
  - Q4_K and Q5_K: 8–22% faster.
  - Q6_K: no faster.

### Pascal's own products (`src/kernels/cuda/pascal_mmvq.cuh`)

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

The kernels on the model's shapes, as the library compiles them (`pascal_mmvq_parity --bench`; each call on another
copy of the weights, 96 MB of copies, past L2; the mean of 200 calls; 3 runs):

| matrix | columns | exact kernels (µs) | Pascal kernels (µs) | Pascal GB/s | speed-up |
|---|---:|---|---|---:|---:|
| Q5_K attn_qkv 2048 × 8192 | 1 | 176.6 / 177.5 / 176.7 | 116.4 / 116.3 / 116.5 | 99.1 | 1.52× |
| Q5_K attn_gate 2048 × 4096 | 1 | 89.4 / 89.7 / 89.4 | 60.7 / 60.6 / 60.6 | 95.1 | 1.48× |
| Q5_K shared expert 2048 × 512 | 1 | 12.9 / 13.0 / 12.9 | 11.6 / 11.7 / 11.6 | 62.1 | 1.11× |
| Q5_K attn_output 4096 × 2048 | 1 | 82.8 / 82.8 / 82.9 | 62.7 / 62.8 / 62.8 | 91.9 | 1.32× |
| Q6_K ssm_out 4096 × 2048 | 1 | 121.1 / 121.4 / 121.3 | 76.4 / 76.7 / 76.6 | 89.9 | 1.58× |
| Q6_K attn_k 2048 × 512 | 1 | 17.1 / 17.1 / 17.1 | 14.7 / 14.7 / 14.7 | 58.4 | 1.16× |
| Q6_K attn_q 2048 × 8192 | 1 | 240.9 / 242.0 / 241.3 | 146.0 / 146.1 / 146.1 | 94.2 | 1.65× |
| Q4_K draft head 2048 × 131072 | 1 | 2766 / 2765 / 2769 | 1470 / 1470 / 1471 | 102.7 | 1.88× |
| Q4_K head 2048 × 248320 | 1 | 5243 / 5251 / 5231 | 2797 / 2796 / 2798 | 102.3 | 1.87× |
| Q4_K head 2048 × 248320 | 2 | 6554 / 6514 / 6539 | 2849 / 2847 / 2846 | 100.5 | 2.30× |
| Q5_K attn_qkv 2048 × 8192 | 2 | 225.4 / 226.4 / 226.2 | 118.5 / 118.4 / 118.7 | 97.3 | 1.91× |
| Q6_K ssm_out 4096 × 2048 | 2 | 156.1 / 155.8 / 156.1 | 81.9 / 81.6 / 81.8 | 84.2 | 1.91× |

The exact kernels' times moved between processes: Q5_K attn_qkv took 235 µs in an earlier run of the same bench, and
191 µs a call in the engine under `nvprof`. The Pascal kernels' did not.

### Decode with them (suite m3-card-final)

The MMQ build as committed, no settings flag, 3 runs each:
- **pN/pascal:** as the engine now runs.
- **pN/pascal-nodraft:** `--no-draft --no-gpu-experts`, plain decoding. Its answers must be pN/pascal's.
- **pN/exact:** `STRATA_PASCAL_MMVQ=0`, the control. Its answers and speed must be M3's.

| test | decode runs (t/s) | mean | spread | vs M1's best | vs M3 (m3-final) | CPU experts ms/token | card wait ms/token | guesses right | answers alike | answer equal to |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| p1/pascal | 39.18 / 39.39 / 39.09 | 39.22 | 0.8% | +53.3% | +32.7% | 14.8 / 14.2 / 14.5 | 7.6 / 7.6 / 7.4 | 22/25 / 22/25 / 22/25 | yes | plain decoding: yes; M3's: no, token 17 of 48 |
| p1/pascal-nodraft | 30.22 / 29.81 / 30.15 | 30.06 | 1.4% | - | +23.1% | 13.9 / 14.1 / 13.6 | 13.0 / 13.0 / 13.0 | - | yes | p1/pascal: yes |
| p1/exact | 29.68 / 29.54 / 29.73 | 29.65 | 0.6% | +15.9% | +0.3% | 15.6 / 15.4 / 15.1 | 12.2 / 12.4 / 12.3 | 22/26 / 22/26 / 22/26 | yes | M3's: yes |
| p2/pascal | 42.78 / 42.61 / 42.63 | 42.67 | 0.4% | +43.2% | +32.1% | 13.5 / 13.8 / 13.7 | 7.1 / 6.8 / 7.0 | 62/63 / 62/63 / 62/63 | yes | plain decoding: yes; M3's: no, token 18 of 128 |
| p2/pascal-nodraft | 30.11 / 29.68 / 29.87 | 29.89 | 1.4% | - | +22.3% | 13.6 / 14.0 / 14.0 | 14.4 / 14.4 / 14.4 | - | yes | p2/pascal: yes |
| p2/exact | 32.26 / 32.28 / 32.01 | 32.18 | 0.8% | +8.0% | −0.4% | 14.5 / 14.3 / 14.7 | 11.4 / 11.2 / 11.0 | 62/64 / 62/64 / 62/64 | yes | M3's: yes |
| p3/pascal | 40.18 / 40.18 / 40.23 | 40.20 | 0.1% | +41.6% | +29.3% | 14.1 / 14.0 / 14.5 | 7.3 / 7.4 / 6.9 | 59/67 / 59/67 / 59/67 | yes | plain decoding: yes; M3's: yes |
| p3/pascal-nodraft | 29.96 / 29.93 / 29.68 | 29.86 | 0.9% | - | +22.8% | 13.8 / 13.9 / 14.0 | 14.6 / 14.7 / 14.6 | - | yes | p3/pascal: yes |
| p3/exact | 31.05 / 31.13 / 31.07 | 31.08 | 0.3% | +9.5% | 0.0% | 14.8 / 14.4 / 14.8 | 12.1 / 11.9 / 11.7 | 59/65 / 59/65 / 59/65 | yes | M3's: yes |

The long prompt: prompt 140.7 / 140.4 / 140.1 tok/s (M3: 140.1 / 140.5 / 140.0), decode after it 34.20 / 33.43 /
34.11 tok/s (M3: 25.97 / 25.93 / 25.72), +31.1%, answers alike across runs.

Suite m3-card, the same tests with the first build (before the Q6_K register fix, binary `strata-fourgbvram.m4c-a`):
38.79 / 42.18 / 39.68 tok/s drafted, 29.59 / 29.67 / 29.28 plain, the same answers.

The result:
- **Decode with the draft:** 39.2 / 42.7 / 40.2 tok/s.
  - That is +53% / +43% / +42% over M1's best by hand, and +29–33% over M3 as merged.
  - It is 2.7–3.0× llama.cpp's 14.4 tok/s.
  - M3's +20% target is passed.
- **Plain decoding:** 29.9–30.1 tok/s, +22–23% over M3's, and twice M1's 15.0–15.2 (section 6).
- **The CPU's wait for the card** fell from 11–12 to 7 ms a token with the draft.
- **The answers:**
  - Drafted decoding gives plain decoding's answers on every prompt and run.
  - Against M3's answers, p3 is the same 128 tokens. p1 and p2 each differ at one word, a near-tie that the new
    rounding tips the other way.
  - p2: "Return the n-th Fibonacci number." becomes "Returns the n-th Fibonacci number."; the other 127 tokens are
    the same.
  - p1: "…by gases and particles in the air. … travels as shorter, smaller waves…" becomes "…by gases and particles.
    … travels in shorter, smaller waves…", 48 tokens instead of 51.
  - The control (`STRATA_PASCAL_MMVQ=0`) gives M3's answers and speed.

### The step after them

`nvprof` again, the first build (m3-card's), p2, 64 tokens:
- **A drafted step took 47.4 ms** instead of 62.3. The card's kernels ran 44.7 ms of it, 84% of the step.
- **The card's kernels took 22.0 ms a token,** against 29.6.

| kernel | ms a step, M3 | ms a step, Pascal products |
|---|---:|---:|
| Q5_K one column (attn_qkv, attn_q, attn_gate, the shared expert's gate and up) | 23.1 | 14.9 |
| Q6_K ssm_out | 7.9 | 6.3 (4.7 with the final build's 76.5 µs a call) |
| Q4_K head, two columns | 6.3 | 2.8 |
| Q4_K draft head | 2.9 | 1.5 |
| Q5_K attn_output | 1.6 | 1.3 |
| the GDN state update | 4.7 | 4.7 |
| F32 router | 3.4 | 3.4 |
| Q6_K shared expert down, 512 inputs (still the exact kernel) | 2.7 | 2.6 |

The card's side is still the larger one. What is left on it, 14.4 ms of a 47.4 ms step:
- the GDN state update, 4.7 ms at 54 GB/s
- the F32 router, 3.4 ms at 50 GB/s
- the shared expert's down product, 512 inputs, still on the exact kernel: 2.6 ms at 25 GB/s
- about 1,000 launches a step of kernels under 10 µs each, 3.7 ms

At the card's bandwidth the first three would take about 5 ms instead of 10.7.

### The planner (suite m3-card-final-planner)

The planner's fixed cost a MoE layer (`--layer-us`) held, besides the round trip, what the card's products took beyond
85% of its bandwidth. Refitted to plain decoding with the Pascal products at 10 threads, it is 46 µs instead of 233.
Plain decoding, p2, 128 tokens, 3 runs each, run as in section 11:

| setting | runs (t/s) | mean | vs m3-planner | planner | planner vs measured |
|---|---|---:|---:|---:|---:|
| 10 threads, unpacked (fitted) | 30.06 / 29.30 / 29.73 | 29.70 | +22.1% | 29.7 | 0% |
| 10 threads, ggml's kernels | 23.70 / 23.86 / 23.64 | 23.73 | +18.6% | 24.0 | +1% |
| 5 threads, unpacked | 23.19 / 24.76 / 23.15 | 23.70 | +17.9% | 20.6 | −13% |
| 5 threads, ggml's kernels | 17.44 / 17.42 / 17.80 | 17.55 | +25.9% | 15.9 | −9% |

Every figure is within 15% of the measurement. The CPU's products ran at 2.13–2.27 GB/s a thread for gate and up and
2.58–2.66 for down at 10 threads; the planner keeps section 11's rates.

## 13. The card's side, continued (suites m3-card2 and m3-card2-planner)

Measured on 16 December 2026 from 21:30 to 23:31. The suites ran under the `performance` governor, which the box had
from about 22:35 (see "The governor" below); every suite before this one ran under `schedutil`.

After section 12 the card still spent about 7 ms of a 47 ms drafted step on four things: the gated delta net's state
update, the F32 router, the shared expert's down product (512 inputs, still on the exact kernel at 25 GB/s) and about
1,000 launches of small kernels.

### What changed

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
of 76–84, whatever the template's G = 1 expressions were made to look like. Those kernels are section 12's code again
(`k45_one`, `k6_one`); the template takes the narrow rows and the pairs.

The kernels, 3 runs each (`pascal_mmvq_parity --bench`, `fourgbvram_pascal_launches_test --bench`):

| call | before (µs) | after (µs) | bits |
|---|---|---|---|
| Q6_K shared expert down, 512 x 2048, 1 column | 28.6 / 28.6 / 28.7 | 14.1 / 14.1 / 14.1 | Pascal's (2e-7) |
| Q6_K shared expert down, 2 columns | 37.5 / 37.5 / 37.6 | 15.4 / 15.4 / 15.5 | Pascal's |
| Q5_K shared expert gate + up, 2 x 512 rows | 23.2 / 23.4 / 23.5 (two calls) | 18.2 / 18.4 / 18.3 (pair) | the same |
| Q5_K qkv + output gate, 8192 + 4096 rows | 176.8 / 176.8 / 177.1 (two calls) | 171.0 / 171.0 / 171.0 (pair) | the same |
| F32 router, 2048 x 256, 1 token | 39.0 / 38.9 / 38.9 | 23.4 / 23.4 / 23.4 | the same |
| F32 router, 2 tokens | 52.0 / 51.9 / 51.9 | 28.0 / 27.9 / 27.9 | the same |
| F32 alpha + beta, 2048 x (32 + 32) | 10.5 / 10.4 / 10.4 | 7.9 / 7.9 / 7.9 | the same |
| F32 shared expert gate, 2048 x 1 | 2.6 / 2.5 / 2.5 | 2.6 / 2.5 / 2.5 | the same |
| delta net step, 32 heads of 128, 1 token | 76.2 / 75.9 / 76.2 | 54.4 / 54.4 / 54.3 | the same |
| the same, its state kept | 85.2 / 85.1 / 85.1 | 72.1 / 72.0 / 72.0 | the same |
| the same, 2 tokens | 110.9 / 110.8 / 110.7 | 59.6 / 59.5 / 59.5 | the same |

The section 12 kernels kept their times: Q6_K 4096 x 2048 76.4 µs, Q5_K 2048 x 8192 116.3 µs, the head at two columns
2847–2851 µs.

Tests, on the final build:
- `fourgbvram_pascal_launches_test` (new): 16 F32 / BF16 products (1 to 17 tokens, 128 to 5000 inputs, pairs,
  rows_per_x) and 5 delta net steps (1 to 5 tokens, kept states), every output the same to the bit.
- `pascal_mmvq_parity`: 18 cases now (rows of 512 and 1024 inputs, odd counts among them), worst difference 1.4e-7
  to 2.2e-7 of a column's largest; every column of 2–8 bitwise its one-column call; the pair bitwise the one call,
  and declined from two columns.
- `mmvq_multi_parity`, `mmvq_il_parity`, `quant_selftest`, `fourgbvram_cpu_x4_test`, `fourgbvram_workers_test`: pass.

`nvprof`, p2 drafted, 64 tokens: the card's kernels take 17.9 ms a token. Section 12's first Pascal build took 20.5
(its window measured the same way), about 19.9 with the final build's Q6_K kernel: 2 ms a token less, 10%.

### The governor

At about 22:35 the box's governor went from `schedutil` to `performance`. From then on its cores ran slower, not
faster:
- **The clock:** a chain of dependent adds a core (`proto/ghz`) read 2.13–2.29 on one core and 1.95 on five; at
  23:31, 1.56 and 1.78. Two corrections, made on 17 December: the probe's loop runs about 0.75 iterations a cycle, so
  its readings are about 0.75 of the clock (against the kernel's, from the cores' own cycle counters, with the load
  running: 2.52 against 3.21 GHz on one core, 1.94 against 2.60 on ten), and its ten-thread figures, which this
  section first gave as a clock of 1.41 and 1.34 GHz, ran two threads to a core on five cores (it pinned thread i to
  CPU 2i, and on this box a core's two threads are CPUs n and n + 10; `proto/ghz2` pins one a physical core). So that
  night the cores ran at about 2.8–3.0 GHz alone and 2.6 with five busy, and at 23:31 about 2.1 and 2.4: below the
  E5-2640 v4's turbo (3.4 GHz on one or two cores, 2.6 on ten) and, late, below its 2.4 GHz base.
- **No thermal limit and no cap:** the throttle counters stayed at 0, the package at 24 °C, the package power limit
  at its 90 W. The iLO's Power Regulator was in Dynamic Power Savings Mode (power capping off), and
  `energy_perf_bias` 15, the most power saving. On 17 December Marco set OS Control Mode, rebooted, and set the
  bias to 0 and the `performance` governor: the cores then run at 3.26 GHz with one busy and 2.60 with ten (the
  kernel's figures), the turbo's own clocks (suite clock, section 16).
- **The CPU's products:** at 10 threads 1.55 GB/s a thread for gate and up and 1.83 for down, against 2.27 and 2.62
  in section 12: 30% less, at 5 threads too.
- **The same binary:** section 12's `m3c` decodes 33.8 / 36.9 / 35.1 tok/s tonight against 39.2 / 42.7 / 40.2 in
  section 12, 14% less, with the CPU's experts at 22 ms a token instead of 14.

So in this suite the CPU sets the pace and the card waits: in the profile the card is busy 62% of a step.

### Decode (suite m3-card2)

The final binary (`c2`, `bin/strata-fourgbvram.c2f`), 3 runs each:
- **pN/c2:** as the engine now runs.
- **pN/c2-nodraft:** plain decoding. Its answers must be pN/c2's.
- **pN/c2-nolaunch:** `STRATA_PASCAL_LAUNCHES=0`. Its answers must be pN/c2's to the bit.
- **pN/m3c:** section 12's binary in the same rounds, under the same governor: the control.

| test | decode runs (t/s) | mean | spread | vs m3c tonight | CPU experts ms/token | card wait ms/token | guesses right | answers alike | answer equal to |
|---|---|---:|---:|---:|---|---|---|---|---|
| p1/c2 | 34.50 / 32.97 / 33.37 | 33.61 | 4.6% | −0.4% | 21.8 / 22.9 / 22.0 | 4.3 / 4.3 / 4.4 | 22 / 22 / 22 | yes | plain: yes; launches off: yes |
| p1/c2-nodraft | 25.73 / 25.43 / 26.05 | 25.74 | 2.4% | - | 20.7 / 22.2 / 20.2 | 11.9 / 12.0 / 11.9 | - | yes | p1/c2: yes |
| p1/c2-nolaunch | 31.16 / 32.38 / 31.27 | 31.60 | 3.9% | −6.4% | 23.1 / 22.8 / 23.3 | 4.7 / 4.8 / 4.7 | 22 / 22 / 22 | yes | p1/c2: yes |
| p1/m3c | 34.34 / 33.81 / 33.14 | 33.76 | 3.6% | - | 22.2 / 22.4 / 22.7 | 4.5 / 4.6 / 4.5 | 22 / 22 / 22 | yes | section 12's: yes |
| p2/c2 | 37.05 / 37.44 / 37.72 | 37.40 | 1.8% | +1.5% | 22.1 / 21.7 / 21.3 | 2.7 / 2.7 / 2.5 | 62 / 62 / 62 | yes | plain: yes; launches off: yes |
| p2/c2-nodraft | 26.03 / 26.21 / 25.68 | 25.97 | 2.0% | - | 20.2 / 19.8 / 20.4 | 13.1 / 13.1 / 13.1 | - | yes | p2/c2: yes |
| p2/c2-nolaunch | 36.87 / 36.05 / 36.90 | 36.61 | 2.3% | −0.7% | 21.6 / 22.2 / 21.6 | 2.7 / 3.0 / 2.7 | 62 / 62 / 62 | yes | p2/c2: yes |
| p2/m3c | 36.96 / 36.08 / 37.51 | 36.85 | 3.9% | - | 21.7 / 22.6 / 21.1 | 2.8 / 2.7 / 2.8 | 62 / 62 / 62 | yes | section 12's: yes |
| p3/c2 | 35.51 / 36.38 / 35.65 | 35.85 | 2.4% | +2.1% | 22.8 / 22.3 / 22.6 | 2.4 / 2.5 / 2.4 | 60 / 60 / 60 | yes | plain: yes; launches off: yes |
| p3/c2-nodraft | 26.25 / 27.08 / 25.82 | 26.38 | 4.8% | - | 19.9 / 18.8 / 20.4 | 13.2 / 13.2 / 13.3 | - | yes | p3/c2: yes |
| p3/c2-nolaunch | 35.96 / 35.82 / 36.53 | 36.10 | 2.0% | +2.8% | 22.2 / 22.3 / 21.7 | 2.8 / 2.7 / 2.6 | 60 / 60 / 60 | yes | p3/c2: yes |
| p3/m3c | 34.25 / 35.10 / 35.96 | 35.10 | 4.9% | - | 23.0 / 22.8 / 22.1 | 2.6 / 2.6 / 2.9 | 59 / 59 / 59 | yes | section 12's: yes |

The long prompt: c2 reads it at 148.4 / 147.8 / 146.5 tok/s against m3c's 140.2 / 140.1 / 139.9 (+5.4%); decode after
it 30.49 against 30.52.

Plain decoding for the planner (m3-card2-planner, p2, 3 runs; section 12's under `schedutil` beside it):

| setting | runs (t/s) | mean | section 12 |
|---|---|---:|---|
| 10 threads, unpacked | 26.55 / 26.08 / 25.33 | 25.99 | 30.06 / 29.30 / 29.73 |
| 10 threads, ggml's kernels | 19.18 / 18.93 / 18.70 | 18.94 | 23.70 / 23.86 / 23.64 |
| 5 threads, unpacked | 21.64 / 18.86 / 20.51 | 20.34 | 23.19 / 24.76 / 23.15 |
| 5 threads, ggml's kernels | 15.63 / 17.86 / 16.02 | 16.50 | 17.44 / 17.42 / 17.80 |
| 10 threads, unpacked, m3c | 25.40 / 24.90 / 24.51 | 24.94 | - |

The planner was not refitted: its CPU rates are section 11's, under `schedutil`, and tonight's 30% lower rates are the
box's power setting, not the engine.

The result:
- **The card's kernels take 2 ms a token less (10%).** Under tonight's clocks the CPU's experts set the pace, so
  drafted decode moves −0.4 / +1.5 / +2.1% against section 12's binary run beside it, plain decoding +4.2%, the long
  prompt's reading +5.4%.
- **Under `schedutil`, before the governor changed,** single runs of p2 with the intermediate builds gave 45.2–46.3
  tok/s against m3c's 42.5 the same evening (+6–9%). The suite should be run again under `schedutil` to measure it.
- **The answers:** drafted decoding gives plain decoding's answers on every prompt and run; with the launches off,
  every answer is the same to the bit. Against section 12's answers p3 is the same; p2 is M3's original again
  ("Return the n-th Fibonacci number"); p1 differs at token 32, a near-tie (the shared expert's down product now
  rounds as Pascal's products do).
- **p1/c2-nolaunch −6.4%** is the one odd row: its answers are c2's to the bit, and p2's and p3's show no such gap.

Builds: ccache and mold (installed tonight) are on in both build directories. The MMQ engine after the own build now
compiles in 30–64 s (ccache hits for the kernel library both share) instead of about 290 s.

## 14. M4, a first look: Qwen3.6 UD-Q3_K_M and UD-Q4_K_M on the card (suite m4-explore)

Measured on 16 December 2026 from 23:06 to 23:42, under the `performance` governor (section 13), with the working
tree's engine (`bin/strata-fourgbvram.m4a`, section 13's code plus `--dense-type`).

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

### Speed (3 runs each; Q2_K_XL with the same binary)

| test | decode runs (t/s) | mean | CPU experts ms/token | guesses right | prompt tok/s |
|---|---|---:|---|---|---|
| p1/q2 | 33.04 / 32.61 / 33.54 | 33.06 | 22.6 / 22.4 / 22.5 | 22 of 26 | 30.7 / 31.8 / 30.3 |
| p1/q3-q5k | 26.23 / 26.72 / 26.81 | 26.59 | 27.9 / 27.8 / 27.6 | 22 of 25 | 28.3 / 28.9 / 28.1 |
| p1/q4km-q5k | 24.06 / 34.11 / 33.94 | 30.70 | 34.6 / 21.1 / 21.8 | 23 of 26 | 19.2 / 30.6 / 29.4 |
| p2/q2 | 38.17 / 37.47 / 37.11 | 37.58 | 21.1 / 21.3 / 21.7 | 62 of 64 | 31.7 / 32.2 / 30.8 |
| p2/q3-q5k | 28.64 / 28.47 / 28.43 | 28.51 | 27.8 / 28.1 / 28.2 | 63 of 63 | 29.9 / 29.0 / 27.8 |
| p2/q4km-q5k | 37.12 / 35.45 / 35.34 | 35.97 | 20.7 / 21.9 / 22.0 | 63 of 63 | 30.6 / 30.7 / 30.0 |
| p3/q2 | 36.07 / 36.04 / 36.14 | 36.08 | 22.4 / 22.4 / 22.3 | 60 of 66 | 29.7 / 29.8 / 30.4 |
| p3/q3-q5k | 27.66 / 27.57 / 27.49 | 27.57 | 29.0 / 29.0 / 29.3 | 61 of 65 | 24.2 / 27.4 / 26.3 |
| p3/q4km-q5k | 32.84 / 35.20 / 34.81 | 34.28 | 23.5 / 22.1 / 22.4 | 60 of 66 | 29.4 / 27.9 / 27.8 |
| p2/q2, plain | 26.41 / 26.84 / 25.22 | 26.16 | 19.7 / 19.1 / 21.3 | - | 31.9 / 31.9 / 31.0 |
| p2/q3-q5k, plain | 20.87 / 20.82 / 20.56 | 20.75 | 28.0 / 28.0 / 28.5 | - | 28.4 / 28.1 / 28.0 |
| p2/q4km-q5k, plain | 24.93 / 25.42 / 25.44 | 25.26 | 21.0 / 20.4 / 20.2 | - | 29.8 / 29.1 / 30.6 |
| plong/q2 | 30.49 / 29.95 / 30.02 | 30.15 | - | 27 of 35 | 146.7 / 148.4 / 148.3 |
| plong/q3-q5k | 22.83 / 22.65 / 22.55 | 22.68 | - | 30 of 32 | 134.0 / 134.7 / 135.0 |
| plong/q4km-q5k | 26.05 / 26.78 / 26.42 | 26.42 | - | 29 of 33 | 116.0 / 116.5 / 116.6 |

- **p1/q4km-q5k's first run was the file's first read** (24.06 tok/s, the experts 34.6 ms); its other two are Q2_K_XL's
  rate.
- **Q3_K_M is 20–25% slower than Q2_K_XL:** its experts are IQ3_XXS (unpacked at load, 10.2 GiB), IQ4_XS and Q6_K,
  and the CPU takes 28 ms a token over them against 22.
- **Q4_K_M is within 0–5% of Q2_K_XL warm:** its experts are Q4_K, Q5_K and Q6_K, 18.7 GB, 1.9× Q2_K_XL's bytes, but
  the CPU's K-quant kernels compute them as fast as Q2_K_XL's IQ2_XS and IQ3_XXS. It reads the long prompt 21% slower
  (116 against 148 tok/s): more experts' bytes cross PCIe.
- **Drafting stays lossless:** on p2 every variant's drafted answer is its plain decoding's. Q3_K_M's and Q4_K_M's are
  the same answer, Q2_K_XL's another. Acceptance is as high as Q2_K_XL's.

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

### The quality gate (suite m4-gate)

Measured on 17 December 2026 from 07:15, under the `performance` governor, with `bin/strata-fourgbvram.m4a`. The repo's
gate (`bench/quality/run.py`: 22 prompts in nine domains, greedy, pass or fail; `docs/QUALITY-4GB.md`) through
`serve/server.py`, each prompt asked 3 times (`--repeat 3`; the 4 GB results asked twice). The server ran the engine
with `--max-context 24576 --threads 10` and the 2 GB card's own settings; the tokenizer is `tools/strata_tokenizer.py`'s
from the GGUF. One prompt, `code_runs`, executes the model's Python in the runner's process.

| model | passed every attempt | passed at least once | time |
|---|---:|---:|---:|
| UD-Q4_K_M, `--dense-type q5_k` | **22 / 22** | 22 / 22 | 24 min |
| UD-Q3_K_M, `--dense-type q5_k` | 21 / 22 | 21 / 22 | 28 min |
| UD-Q2_K_XL | **22 / 22** | 22 / 22 | 21 min |

- **UD-Q4_K_M with q5_k passes the gate, all 66 attempts**, the long-context prompt included: 13,722 tokens, its three
  facts found at 15%, 50% and 85% (160 s the first time, 47 s the next two, the server's prompt cache taking the
  document).
- **UD-Q3_K_M with q5_k misses `tool_loop`, 0 of 3:** the same answer each time, `grep` then `write_file`, the
  `read_file` step between them left out (the plan has three calls, in order) - the way Gemma 4 misses it on 4 GB
  (`docs/QUALITY-4GB.md`). Its other 21 prompts pass every attempt.
- **UD-Q2_K_XL passes every prompt** too, all 66 attempts.
- So of M4's two larger files, **UD-Q4_K_M with q5_k is the one to use**: it passes the gate, decodes within 0–5% of
  UD-Q2_K_XL and is the closest to the reference (KL 0.019 against 0.108).

### The planner's `--dense-type` against these measurements

- **One rule was wrong:** the planner requantized every dense matrix above the target type, the Q6_K ones
  included, where the engine (`upload_as()`, `kDenseMat`) takes only Q8_0, F16 and BF16. For UD-Q2_K_XL with Q5_K it
  counted 222 MiB of Q6_K as Q5_K. Fixed (`requantize_dense()`); the planner's 17 tests pass.
- **The card's total, without guesses:** the planner's sum is within 36 MiB of the engine's peak (Q2_K_XL 1713 MiB
  modelled against 1744 measured; Q3_K_M with q5_k 1790 against 1826). With windows of 2 the engine fills the card
  to 1910–1948 MiB (the recurrent states' copies come out of what is free), so a peak is not the measure of a fit
  there.
- **q6_k:** the planner keeps 220,279 of the head's 248,320 rows on the card, the rest on the CPU. The engine now
  splits the head (`--head-rows`, section 15), so q6_k is a candidate again; not measured yet.

Still open for M4: a longer and more varied text, q6_k with the head split, and the runs under `schedutil`.

## 15. M5: Qwen4-35B-A3B UD-IQ2_XS on the card

Measured on 17 December 2026 from 07:40, under the `performance` governor, with the working tree's engine.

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
the residual's difference does (section 15's 2–9%).

Over the 64 tokens after the long prompt (`m5f.sh`):

| engine | KL to llama.cpp, mean / median / max | top-1 same | perplexity, llama.cpp → engine |
|---|---|---:|---|
| with the indexer | 0.0068 / 0.00001 / 0.127 | 98.4% | 1.090 → 1.104 |
| dense (`STRATA_QSA=0`) | 0.0064 / 0.00001 / 0.112 | 98.4% | 1.090 → 1.101 |
| with the indexer against dense | 0.0012 | 96.9% | |

On this prompt the selection changes little (the two engines differ less than each differs from llama.cpp); it is
the picks above that check it.

### Speed: the head's rows against the prompt's batch (suites m5-grid-*)

One run each, no guesses (Qwen4's block is M6's), every routed expert on the CPU, `--max-context 4096`, under the
reduced clocks (section 13's power setting). p1–p3: 128 tokens (p1's answer ends at 55); long: the
2,538-token prompt, then 64 tokens, past the indexer's budget.

| head rows on the card | prompt batch | decode p1 / p2 / p3 (tok/s) | long: prompt read | long: decode | peak |
|---:|---:|---|---:|---:|---:|
| 65,536 | 64 | 12.81 / 14.34 / 13.63 | 57.8 | 11.58 | 1863 MiB |
| 32,768 | 384 | 18.46 / 18.72 / 18.81 | **101.3** | 11.64 | **1991 MiB** |
| 98,304 | 128 | 17.38 / 16.85 / 17.68 | 73.6 | 12.79 | 1959 MiB |
| **65,536** | **128** | **18.56 / 18.71 / 18.69** | 73.7 | 13.42 | 1905 MiB |

- **Batches of 64 decode a quarter slower** whatever the head; from 128 on the head's split hardly moves decode in
  this range (the CPU's rows take a few milliseconds of a 53 ms token).
- **Batches of 384 read the long prompt 1.4× faster but take the whole card** at 2,600 tokens of context, which
  leaves the attention caches no room to grow. **The 2 GB card's own settings for Qwen4 are now 65,536 rows and batches
  of 128** (`small_card_settings()`, and every routed expert on the CPU: the card has no room for a cache of them).
- **Decode is 18.7 tok/s on short prompts and 13.4 past the indexer's budget.** Against Qwen3.6 UD-Q2_K_XL's 26 without
  guesses: the dense part read for every token is 1,492 MiB against 1,065, the head's rows on the CPU, and the n-gram
  layer and (past the budget) the attention layers are not recorded graphs. Past the budget each attention layer
  pools every block, scores, selects and gathers 2,051 rows a token: 21 ms of the token at 2,600 positions, which a
  cache of the blocks' keys and recorded launches would cut.

## 16. The box at full clock (suite clock2)

Measured on 17 December 2026 from 09:38 to 09:49, after Marco set the iLO's Power Regulator to OS Control Mode (it had
been in Dynamic Power Savings Mode, power capping off, since before section 1), rebooted, and set `energy_perf_bias`
to 0 and the `performance` governor. The kernel's clock of the busy cores (the cores' own cycle counters, with
`proto/ghz2` running): 3.21–3.29 GHz with one busy, 2.60 with ten, before and after the suite: the E5-2640 v4's turbo.

The committed engine (`bin/strata-fourgbvram.0070426`) with no flags but the ones shown, and section 12's binary
(`m3c`) as the control. Grouped by model, each model's tests in 3 interleaved rounds after one warm-up run: a first
attempt interleaving the three models (suite clock) ran them out of the file cache (about 60 GB of files beside each
process's 7–10 GiB of unpacked experts, in 64 GB), and the reboot had emptied it.

| test | runs (tok/s) | mean | the night before | section 12 | CPU experts ms | guesses right |
|---|---|---:|---:|---:|---|---|
| p1/q2 | 41.95 / 41.78 / 41.83 | **41.85** | 33.61 | | 13.3 / 13.4 / 13.6 | 22 of 26 |
| p2/q2 | 46.49 / 46.59 / 46.57 | **46.55** | 37.40 | | 13.0 / 12.9 / 13.2 | 62 of 64 |
| p3/q2 | 44.95 / 45.09 / 45.12 | **45.05** | 35.85 | | 13.6 / 13.6 / 13.5 | 60 of 66 |
| p2/q2, plain | 32.12 / 32.10 / 31.88 | 32.03 | 25.97 | | 12.8 / 12.8 / 13.0 | - |
| plong/q2 | 37.31 / 37.30 / 36.41 | 37.01 | 30.49 | | 0.4 | 27 of 35 |
| plong/q2, prompt read | 148.4 / 149.1 / 148.7 | 148.7 | 147.6 | | | |
| p1/m3c | 39.70 / 39.64 / 39.71 | 39.68 | 33.76 | 39.22 | 13.4 / 13.3 / 13.4 | 22 of 25 |
| p2/m3c | 42.78 / 42.99 / 42.95 | 42.91 | 36.85 | 42.67 | 12.9 / 12.7 / 12.7 | 62 of 63 |
| p3/m3c | 40.51 / 40.47 / 40.43 | 40.47 | 35.10 | 40.20 | 13.2 / 13.3 / 13.7 | 59 of 67 |
| p1/q4km-q5k | 42.62 / 42.41 / 42.43 | **42.49** | 30.70 | | 13.7 / 14.0 / 13.8 | 23 of 26 |
| p2/q4km-q5k | 46.37 / 46.51 / 46.40 | **46.43** | 35.97 | | 13.6 / 13.5 / 13.6 | 63 of 63 |
| p3/q4km-q5k | 44.00 / 44.11 / 44.00 | **44.04** | 34.28 | | 14.2 / 14.4 / 14.4 | 60 of 66 |
| p2/q4km-q5k, plain | 30.36 / 30.46 / 30.63 | 30.48 | 25.26 | | 13.8 / 13.6 / 13.5 | - |
| plong/q4km-q5k | 30.49 / 30.50 / 30.51 | 30.50 | 26.42 | | 0.4 | 29 of 33 |
| plong/q4km-q5k, prompt read | 116.5 / 116.6 / 116.9 | 116.7 | 116.4 | | | |
| p1/qwen4 | 18.99 / 19.12 / 19.14 | 19.08 | | | 15.4 / 15.1 / 15.1 | - |
| p2/qwen4 | 19.05 / 19.11 / 19.07 | 19.08 | | | 15.4 | - |
| p3/qwen4 | 16.29 / 19.04 / 18.99 | 18.11 | | | 15.7 / 15.7 / 15.8 | - |
| long/qwen4 | 15.56 / 16.59 / 16.65 | 16.27 | | | 0.4 | - |
| long/qwen4, prompt read | 62.6 / 73.7 / 73.7 | 70.0 | | | | |

q2 is Qwen3.6 UD-Q2_K_XL, q4km-q5k UD-Q4_K_M with `--dense-type q5_k`, qwen4 Qwen4-35B-A3B UD-IQ2_XS with no flags
(no guesses: M6). "The night before" is suite m3-card2's c2f and m4-explore's m4a under the old setting; "section
12" is suite m3-card-final, under `schedutil` and the old setting. The 2,541-token plong and Qwen4's 2,539-token
long prompt each decode 64 tokens.

- **The control is section 12's speed again:** m3c decodes 39.68 / 42.91 / 40.47 against 39.22 / 42.67 / 40.20 when
  it was first measured (+0.6–1.2%). The CPU's experts take 13 ms a token, as then, against 21–22 the night before.
- **Section 13's card-side work shows in full:** against m3c in the same rounds the committed engine is +5.5% /
  +8.5% / +11.3% faster drafted on Qwen3.6 UD-Q2_K_XL, **41.9 / 46.6 / 45.1 tok/s, 2.9–3.2× llama.cpp's 14.4**,
  and 32.0 plain (+23% over the night before).
- **UD-Q4_K_M with q5_k is as fast as UD-Q2_K_XL on the short prompts** (42.5 / 46.4 / 44.0) and 18% slower on the
  long one (30.5 against 37.0; its prompt read 117 against 149 tok/s). With the quality gate passed and a KL to the
  reference of 0.019 against 0.108 (section 14), **it is the model to run on this card.**
- **Qwen4 decodes 19.1 tok/s without guesses and 16.3 past the indexer's budget**, reading the long prompt at 74
  tok/s (the first runs, 16.3 and 62.6, the file not yet in the cache).
- Every drafted answer is the same in its three runs, and p2's is plain decoding's, for both Qwen3.6 models.

## The data

On the ML350, under `~/2gbvram/`:

| What | Where |
|---|---|
| Every run, one row each | `results/bench.db` (SQLite, table `runs`), `results/runs.jsonl`, `results/runs.csv` |
| Means and spreads | `results/summary.csv` |
| Each run's own output | `results/raw/<suite>-<test>-r<run>-<args hash>.{json,out,err,vram}`: llama-bench's JSON or the engine's answer and stderr, and the 50 ms VRAM samples |
| The scripts | `bench/`: `lbench.sh`, `ebench.sh`, `eparse.py`, `record.py`, `summary.py`, `report_tables.py` (this report's tables), `compose_doc.py`, `fix_hostbw2.py`, `m1_check.py`, `m2_check.py`, `m3_check.py`, `m3card_check.py`, `m3card2_check.py` and `m4_table.py` (sections 8, 9, 11, 12, 13 and 14), `cmp_ans.py` (two answers' first differing token), and the drivers `night.sh` to `night14.sh`, `m2x.sh` to `m2x4.sh` (section 9's exploration) and `m3x.sh`, `m3x2.sh` (section 11's); `m3iq.sh`, `m3bench.sh` and `m3iq_table.py` (section 10); section 12's `prof1.sh`, `prof2.sh` and `trace_an.py` (the `nvprof` traces), `tbo.sh` (llama.cpp's `test-backend-ops`), `il_bench.sh` and `m4q.sh`; section 13's `c2build.sh`, `c2build2.sh`, `c2b.sh` and `c2prof.sh` (the builds and profiles on the way), `kshape.py` and `kseq.py` (a trace's kernels by shape, in order); section 14's `m4a.sh` to `m4d.sh`, `gate.sh`, `gate2.sh`, `gate3.sh` (the quality gate's runs) and `gate_record.py` (its rows in the database); section 15's `q4split.py` (llama.cpp's GGUF of Qwen4), `llgen.cpp` (llama.cpp's greedy reference), `llcb.cpp` (llama.cpp's tensors through ggml's graph callback), `gate_exact.py` (layer 0's gate in float64), `picks_why.py`, `m5a.sh`, `m5a2.sh`, `m5b.sh` to `m5f.sh`, `m5h.sh`, `m5i.sh`, `m5s.sh`, `m5z.sh`, `m5build.sh`, `night15.sh` and `night16.sh` |
| Logs and each driver's tables | `night/` to `night9/` and `m2x/` to `m2x4/`: `log.txt`, and `results.md` for the first four, `night8/` (section 8, both suites) and `night9/` (section 9, with the `nvprof` profile) and `night10/` (section 11); `m3x/`, `m3x2/` and `night11/` have their logs. Section 12: `m4c/` (the `nvprof` traces `trace-*.csv` of M3's binary and `trace2-*.csv` of the first Pascal build, `il_bench.txt`, the first look's log), `night12/` (suite m3-card) and `night13/` (the final build's log, its tests' logs, `bench-r1.log` to `bench-r3.log`, and suites m3-card-final and m3-card-final-planner); the prototypes in `proto/`. Section 13: `c2/` (the intermediate builds' tests, benches and profiles) and `night14/` (the final build's log, tests, `bench-*-r1.log` to `-r3.log`, `prof.txt` and the trace, the suites); `proto/gdn.cu`, `proto/gv.cu` and `proto/ghz.c` (the clock probe). Section 14: `m4/` (log, the loads' output, `llref.cpp` and `klcmp.cpp`, `code.txt` and `code.ids`, the references `ref-Q3_K_M.f32` and `ref-Q4_K_M.f32`, the engine's dumps' logs) and `gate/` (the gate's log, each model's run config, server log, `run.py`'s JSON and text). Section 15: `m5/` (`log.txt`; the prompts `p1.ids` to `p3.ids` and `long/plong.ids`; llama.cpp's references `ref-p1.ids` to `ref-p3.f32` and `long/ref.*`; each check's directory; `vec-*` and `stages-*`, `picks-*` (the rows and picks of both); `q36/`, the Qwen3.6 baseline), and llama.cpp's GGUF of Qwen4 in `models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf`. `night3/results.md` was rewritten after the `host_bw` relabel, and `night4/results.md` with `night6.sh`'s runs |
| The first flash attention attempt | `fa-ub512/` (and suite `fa-ub512` in the database) |
| Section 16 | `night17/`: `log.txt` (the clocks before and after, both attempts); the drivers `bench/night17.sh` (suite clock, stopped: the models evicted each other from the file cache) and `bench/night18.sh` (suite clock2), `bench/clock_table.py` (the table), `proto/ghz2.c` (the clock probe, one thread a physical core; its readings are about 0.75 of the clock: take the kernel's `/proc/cpuinfo` figure of the busy CPUs); the committed binary `bin/strata-fourgbvram.0070426` |
| Section 10 | `m3iq/`: `log.txt` and the bench's three runs `bench-r1.txt` to `bench-r3.txt`.  The branch's clone and build are in `iq/` (`iq/build-mmq/`), with `iq/bin/strata-fourgbvram.base` (base) and `iq/bin/strata-fourgbvram.unpack` (unpack) |
| The binaries | `bin/strata-fourgbvram.m0` (M0), `bin/strata-fourgbvram.reserve-floor` (the reserve suite's build), `bin/strata-fourgbvram.m1-first` (suite m1-auto) `bin/strata-fourgbvram.m1` (M1 as committed, suite m1-final), `bin/strata-fourgbvram.m2` (M2 with MMQ), `bin/strata-fourgbvram.m2-own` (M2 with Strata's own products) `bin/strata-fourgbvram.m3` (M3 as merged, suites m3-final and m3-planner), `bin/strata-fourgbvram.m4c-a` (the first Pascal build, suite m3-card) `bin/strata-fourgbvram.m3c` (M3 with the Pascal products as committed, suites m3-card-final and m3-card-final-planner, and the control of m3-card2), `bin/strata-fourgbvram.c2a` to `.c2e` (section 13's intermediate builds), `bin/strata-fourgbvram.c2f` (section 13's final build, suites m3-card2 and m3-card2-planner), `bin/strata-fourgbvram.m4a` (with `--dense-type`, suites m4-explore and m4-gate), and section 15's builds on the way, `bin/strata-fourgbvram.m5-*` (`m5-g`: the grid; `m5-z`: the closing checks) |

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
