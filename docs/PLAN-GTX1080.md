# The GTX 1080: what to take in first

A build and settings of their own for a GeForce GTX 1080 (8 GB, Pascal `sm_61`) are planned and not started. **Nothing on this
page has been tried or measured by this project.** It keeps the changes in other projects that were left out for the GTX 1050
([docs/PLAN-2GB.md](PLAN-2GB.md), "Changes in the projects this fork comes from", 28 December 2026) but matter on a card with
room for experts. Each needs its own check against the code of that day, and its own measurement.

**What differs from the GTX 1050:** 8 GB hold a cache of the most used experts, so the engine's code for that cache runs. On
the 2 GB card every expert is on the CPU and it never does. The card also has 20 processors (SMs), not 5, so settings that
suit the one need not suit the other.

Names used below: the **expert cache** is the part of the card's memory that holds experts; a **swap** replaces one of them by
another while the engine answers; **MMQ** are llama.cpp's kernels for the products of a prompt.

## 1. Repairs, before any measurement

All are in the code of [PolyStrata](https://github.com/VecSzn/PolyStrata), whose engine is this fork's
`src/fourgbvram`.

| Change | What it repairs | State here, 28 December |
|---|---|---|
| `7c171bd96` (20 December) | a swap can overwrite an expert that a running kernel still reads; a buffer in RAM can be given away while the card still copies from it | the first is open in `Engine::follow()`, which waits only where the old expert's copy goes back to RAM; the second in `Engine::mirror_give()` |
| `d72af6801` (5 December) | wrong answers and crashes with Qwen4 past 80,000 tokens over several turns: uploads ahead into a buffer that is resized or used by a prompt | open: the uploads ahead are not cancelled when the buffer changes, nor waited for |
| `d0f729b3f` (15 December) | several more of the same kind | mostly in parts this fork does not have; read it again |
| `eca642165` (21 December) | the draft's input can overwrite the rows a prompt call still copies to the card | open; it needs a call in which the CPU computes no expert, so all of them on the card |
| `cd6855d11` (10 December) | buffers too small for a window's experts on the card, and for the draft's input | the draft's is large enough for Qwen3.6 and Qwen4; the other has to be checked |

## 2. Speed, to be measured

| Change | What it does | Its authors' numbers |
|---|---|---|
| llama.cpp [#25479](https://github.com/ggml-org/llama.cpp/pull/25479) | fewer threads for each row in the products of single tokens on Pascal | decode +2 to 14% on a GTX 1060 6 GB. This fork has its own Pascal kernels, tuned for 5 processors: compare the two |
| llama.cpp [#31352](https://github.com/ggml-org/llama.cpp/pull/31352) | larger MMQ tiles for Q8_0, IQ3_XXS, IQ4_XS and others at batches of 64 | prompts +8 to 18% on a GTX 1080 Ti; 3% slower at 64 tokens |
| llama.cpp [#35431](https://github.com/ggml-org/llama.cpp/pull/35431) | the newer MMQ kernels: step U3 of the 2 GB plan | Tesla P40: Q4_K +7 to 11%, Q5_K +5 to 6% |
| Strata `b569fd723` | larger tiles for a prompt's experts on `sm_61` (`STRATA_I8_PASCAL_GRID=1`) | none given. It is in Strata's own engine, not in the one used here, so only the idea can be taken |
| Strata `a33899018` | a prompt's sparse attention on Pascal without a second merging step (`STRATA_PATTN_SM60=1`) | 2 to 3% less time on prompts of 8,000 to 150,000 tokens, on Tesla P100s. In this tree, but in Strata's engine only |
| [PolyStrata](https://github.com/VecSzn/PolyStrata) `6435ea7a8` (`--kv-block-cache`) | keeps the older attention rows Qwen4 picks most often on the card | needs 45 MB and more, and does not work with `--kv-resident` |

**Steps of the 2 GB plan to test again on this card:** U6 (more words for Qwen4's draft), U4 for Qwen3.6 (eight tokens at once
on the processor), U3's newer llama.cpp kernels (left out there on 29 December) and U5 for Qwen3.6. The reasons, and the same
list for a larger processor (Xeon E5-2695 v4), are in [docs/PLAN-2GB.md](PLAN-2GB.md), "To test again with other hardware".

**The dense weights can stay as the file has them.** On 2 GB `--dense-type q5_k` squeezes them, and since 30 December
`--dense-q6-mib` gives a few back their bits. 8 GB hold all of them in Q8_0: 1,922 MiB for Qwen4 UD-Q4_K_M, and 515 MiB for
its output matrix. So begin without both options, and give the experts what room is left. In llama.cpp the squeezing alone
moves Qwen4 UD-Q4_K_M by 0.024 nats ([docs/BENCH-2GB.md](BENCH-2GB.md), Appendix Z).

## 3. Two warnings

- **The more exact sums of a prompt's products** (this fork's change of 28 December, llama.cpp's #31247) made a GTX 1080
  user's results worse: Qwen3.5-9B Q4_K_M, perplexity +1.2% and about 5 points less in a test of their own. It is not
  explained. Compare both ways on that card, with both models, before choosing (`STRATA_FOURGBVRAM_MMQ_SUMS=float` brings the
  old sums back).
- **llama.cpp [#36042](https://github.com/ggml-org/llama.cpp/pull/36042):** CUDA up to 12.6 ignores some loop hints and makes
  slower code. The GTX 1050's build has CUDA 12.4 and none of the affected kernels; check again if the build for this card
  takes others.

## 4. Numbers to compare with

A user of the PolyStrata project, 17 December 2026, GTX 1080 8 GB, i7-6700K, 64 GB DDR4, Qwen4-35B-A3B UD-Q4_K_XL, version
0.2.20-poly.14, medians of 3 runs (`3477ea9cc`):

| Test | Result |
|---|---|
| Prompt of 4,020 tokens | 381 tok/s, first token after 10.6 s |
| Prompt of 16,058 tokens | 416 tok/s, first token after 38.7 s |
| Decode, short chat (100 tokens) | 21.2 tok/s (11.9 to 41.3) |
| Decode in an agent's session of up to 15,000 tokens | 41.1 tok/s (30.3 to 48.0) |
