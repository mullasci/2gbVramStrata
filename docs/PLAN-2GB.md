# 2gbVramStrata: the plan for a 2 GB card

This fork takes `strata-fourgbvram` one step further down: Qwen3.6-35B-A3B and Qwen4-35B-A3B, with their MTP
draft blocks where they work, on a **2 GB** card.

The target machine:
- **Card:** GeForce GTX 1050, 2 GB, Pascal `sm_61`, 112 GB/s, headless, so no display takes VRAM.
- **Host:** HPE ProLiant ML350 Gen9 running Linux, with one Xeon E5-2640 v4 (10 cores, 20 threads; AVX2, no
  AVX-512).
- **Memory and bus:** 64 GB of DDR4-2133 on 4 channels (68.3 GB/s); PCIe 3.0 x16.

The target use is agentic coding: the model on the ML350 as the worker behind Claude Code, through an
Anthropic-compatible endpoint (`serve/server.py`'s `/v1/messages`), with contexts of about 120k tokens, thinking on,
and sampling at temperature 1.0, top-k 20, top-p 0.95. Very large prompts matter more than short chats, so from M5 on
the attention caches live in system RAM, not VRAM ("The attention caches in system RAM", below).

This page is the plan. Its first numbers come from the models' own file headers, read with `tools/vram_planner.py`.
The measurements with both models loaded on the ML350 are in `docs/BENCH-2GB.md`, and the milestones at the end follow
from them.

**Where it stands (25 December 2026):** every milestone (M0–M7) and every agentic test (A1–F1) is done. Both models run on
the card with their drafts and with contexts of up to 131,072 tokens. What is still open is listed under "Open after
these", below.

## Why the 4 GB engine does not fit

`strata-fourgbvram` puts everything but the routed experts in VRAM and fills what is left with an expert cache
(`src/fourgbvram/engine.hpp`). How much it needs before any expert:
- **Qwen3.6:** 4.2–4.8 GB (`setup.py`, `vram_beside_gb`).
- **Qwen4:** 3.4–5.5 GB (`docs/QWEN4-4GB.md`).

Two things in that "everything" are not worth VRAM on a small card:
- **The token embedding:** a token reads one row of it.
- **The routed experts:** one is read only when the router picks it, 8 of 256.

## The rule: VRAM by bytes read per token

Each byte of a tensor kept on the card saves a byte of host memory traffic **every time a token reads it**. So the
card is filled in this order:

1. What the kernels need on the card: GDN recurrent state, an attention-cache window (plus Qwen4's indexer keys),
   decode scratch, a ring that prefill streams experts through, and the small global tensors.
2. The trunk layers' dense weights (attention and GDN projections, router, shared expert, Qwen4's
   hyper-connections, norms), a whole layer at a time. Every token reads all of them.
3. The MTP block's dense weights. Every draft step reads them.
4. The output head, by rows. Rows that do not fit are computed on the CPU at the same time as the card computes
   its own.
5. Routed experts, in whatever is left.

Never on the card: the lookup tables (`token_embd`, Qwen4's `per_layer_token_embd` n-gram table).

**Measured with Qwen3.6 UD-Q2_K_XL, step 5 does not pay while the MTP draft runs** (`docs/BENCH-2GB.md`, Appendix F):
- With every routed expert on the CPU, the draft decodes 12–19% faster than with 111 experts cached on the card.
- Fitting more experts, up to 305 behind a smaller reserve, was 6–14% slower still.
- Without the draft, an expert cache gains 7–8%.

So with the draft on, the card holds no routed experts.

## What the headers say

These are the files `setup.py` pins, at its revisions. Only the headers were read: 16 MiB per file at most.

| Model file | Dense (MiB by type) | Head | Routed experts | MTP dense / experts | Lookup tables |
|---|---|---|---:|---|---|
| Qwen3.6 UD-Q2_K_XL | 1065: Q5_K 697, Q6_K 265, F32 100 | 273 MiB Q4_K | 9.8 GiB | 30 / 278 MiB | 333 MiB |
| Qwen3.6 UD-Q3_K_M | 1524: Q8_0 1424, F32 100 | 398 MiB Q6_K | 13.3 GiB | 40 / 364 MiB | 398 MiB |
| Qwen3.6 UD-Q4_K_M | 1524: Q8_0 1424, F32 100 | 398 MiB Q6_K | 18.2 GiB | 40 / 464 MiB | 515 MiB |
| Qwen4 UD-IQ2_XS | 1492: Q6_K 541, Q5_K 495, Q8_0 304, F32 87, BF16 65 | 398 MiB Q6_K | 9.5 GiB | 32 / 432 MiB | 11.0 GiB |
| Qwen4 UD-Q2_K_XL | 1607: Q8_0 878, Q5_K 578, F32 87, BF16 65 | 398 MiB Q6_K | 12.4 GiB | 32 / 432 MiB | 11.0 GiB |
| Qwen4 UD-Q3_K_XL | 1922: Q8_0 1770, F32 87, BF16 65 | 398 MiB Q6_K | 15.0 GiB | 32 / 432 MiB | 11.0 GiB |
| Qwen4 UD-Q4_K_M | 1922: Q8_0 1770, F32 87, BF16 65 | 515 MiB Q8_0 | 18.8 GiB | 38 / 528 MiB | 11.1 GiB |

What stands out:

- **The dense part is most of what a token reads.**
  - Qwen3.6 UD-Q3_K_M reads about 1.5 GiB of dense weights and head per token, against 0.42 GiB of routed experts.
  - That is why the card should hold dense weights, not an expert cache.
- **Unsloth keeps the dense part of the Q3/Q4 sizes at Q8_0.** That is 1424 MiB of Q8_0 for Qwen3.6 Q3_K_M and Q4_K_M,
  and 1770 MiB for Qwen4 Q3_K_XL and Q4_K_M. It is what pushes the head (and, for these two, 9 layers) off the card.
- **The routers are F32: 80 MiB.** The engine already uploads a router as BF16 when its values are exactly BF16
  (`kExactBF16`). The planner does not assume that saving.
- **MTP costs very little VRAM in this layout.** The draft block's dense part is 30–40 MiB. Its experts
  (278–464 MiB) run on the CPU like the trunk's. The 4 GB fork's "+1 GB" for MTP is almost all experts.
- **Qwen4's hyper-connection matrices** (`hc_*`) are 300–340 MiB of its dense part.
- **Qwen4's sparse attention keeps host reads small.** Each query reads `attention.indexer.top_k` = 2048 cache rows;
  the indexer keys are 1 per 4 tokens (`attention.compress_ratios`) and stay on the card up to about 24,000 positions
  (in RAM past that, since M5).
- **Qwen4's lookup tables (11.0 GiB, IQ4_NL) stay in host RAM.** 64 GB has room for them beside every size's experts.

## Plans for the GTX 1050

The table below comes from `python tools/vram_planner.py --sweep`, at 16K context with defaults otherwise. The
defaults are the ML350's measured numbers (next section).

- **Card budget:** 1992 MiB as CUDA sees it − 96 MiB for contexts − 64 MiB reserve = 1832 MiB.
- **On the card:** 4096 cache rows, 48 MiB of decode scratch and a 96 MiB prefill ring.
- **"dense Q6_K"** plans as if the matrices that the engine's `--dense-type` quantizes again were in Q6_K: the projections of
  attention and GDN and the shared experts, where the file has them in 8 or 16 bits. The table was made again on 31 December
  2026: until then the planner had counted Qwen4's hyper-connections among them, which the engine leaves as the file has them.
- **The decode figure is plain decoding (no MTP draft), from a model calibrated in M3** (`docs/BENCH-2GB.md`,
  Appendixes J and K, measured with the cores at their turbo clocks):
  - The card's reads at 105.4 GB/s × 0.85, and 5 µs a card↔host handoff. Since M3 the card's own Pascal products
    read the large matrices at 0.84–0.97 of that bandwidth.
  - The routed experts on the CPU at the rate its kernels compute them, 2.41 GB/s a thread for IQ2_XS and 2.81 for
    IQ3_XXS (measured at 10 threads, the mean of 12 runs), 2.0 for other types (an assumption), capped by the host's
    57.1 GB/s × 0.7.
  - A fixed 31 µs a MoE layer for the round trip, routing, launches and what the card's reads take beyond 0.85,
    fitted to the measurement (69 µs with M3's first Pascal products, 240 before them, when the card's products read
    at about half its bandwidth).
  - Card and host times add up, because the layers alternate between them.
  - The expert-cache hit rate assumes uniform routing, which is a floor. "CPU alone" is the same model with every
    expert and dense byte on the host.
  - **Against measured plain decoding** it is within 12% at 5 and 10 threads, with and without the unpacked
    kernels. Before M3 it planned 35.7 tok/s where 20.7–21.0 decoded.

| model | dense | cache | dense MiB | layers on card | MTP on card | head on card | expert slots | decode tok/s | CPU alone | gain |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| qwen36-ud-q2_k_xl | keep | f16 | 1065 | 40/40 | yes | 100% | 136 | 26.8 | 17.3 | 1.54x |
| qwen36-ud-q2_k_xl | keep | q8_0 | 1065 | 40/40 | yes | 100% | 165 | 29.4 | 18.6 | 1.58x |
| qwen36-ud-q2_k_xl | Q6_K | f16 | 1064 | 40/40 | yes | 100% | 137 | 26.8 | 17.3 | 1.54x |
| qwen36-ud-q2_k_xl | Q6_K | q8_0 | 1064 | 40/40 | yes | 100% | 166 | 29.5 | 18.6 | 1.58x |
| qwen36-ud-q3_k_m | keep | f16 | 1523 | 40/40 | no | 5% | 0 | 18.1 | 12.7 | 1.42x |
| qwen36-ud-q3_k_m | keep | q8_0 | 1523 | 40/40 | yes | 5% | 0 | 19.3 | 13.4 | 1.44x |
| qwen36-ud-q3_k_m | Q6_K | f16 | 1199 | 40/40 | yes | 79% | 0 | 22.1 | 14.3 | 1.55x |
| qwen36-ud-q3_k_m | Q6_K | q8_0 | 1199 | 40/40 | yes | 88% | 0 | 23.7 | 15.1 | 1.57x |
| qwen36-ud-q4_k_m | keep | f16 | 1523 | 40/40 | no | 5% | 0 | 14.9 | 11.0 | 1.35x |
| qwen36-ud-q4_k_m | keep | q8_0 | 1523 | 40/40 | yes | 5% | 0 | 15.7 | 11.5 | 1.36x |
| qwen36-ud-q4_k_m | Q6_K | f16 | 1199 | 40/40 | yes | 79% | 0 | 17.5 | 12.2 | 1.44x |
| qwen36-ud-q4_k_m | Q6_K | q8_0 | 1199 | 40/40 | yes | 88% | 0 | 18.4 | 12.8 | 1.44x |
| qwen4-ud-iq2_xs | keep | f16 | 1492 | 40/40 | yes | 2% | 0 | 22.4 | 15.1 | 1.49x |
| qwen4-ud-iq2_xs | keep | q8_0 | 1492 | 40/40 | yes | 11% | 0 | 23.1 | 15.2 | 1.53x |
| qwen4-ud-iq2_xs | Q6_K | f16 | 1463 | 40/40 | yes | 9% | 0 | 23.0 | 15.2 | 1.51x |
| qwen4-ud-iq2_xs | Q6_K | q8_0 | 1463 | 40/40 | yes | 18% | 0 | 23.7 | 15.3 | 1.55x |
| qwen4-ud-q2_k_xl | keep | f16 | 1607 | 38/40 | no | 1% | 0 | 20.0 | 13.8 | 1.44x |
| qwen4-ud-q2_k_xl | keep | q8_0 | 1607 | 39/40 | no | 1% | 0 | 20.4 | 13.9 | 1.46x |
| qwen4-ud-q2_k_xl | Q6_K | f16 | 1486 | 40/40 | yes | 3% | 0 | 21.2 | 14.5 | 1.46x |
| qwen4-ud-q2_k_xl | Q6_K | q8_0 | 1486 | 40/40 | yes | 13% | 0 | 21.8 | 14.6 | 1.50x |
| qwen4-ud-q3_k_xl | keep | f16 | 1922 | 31/40 | no | 7% | 0 | 15.1 | 11.3 | 1.34x |
| qwen4-ud-q3_k_xl | keep | q8_0 | 1922 | 32/40 | no | 6% | 0 | 15.3 | 11.3 | 1.35x |
| qwen4-ud-q3_k_xl | Q6_K | f16 | 1598 | 38/40 | no | 2% | 0 | 17.3 | 12.5 | 1.38x |
| qwen4-ud-q3_k_xl | Q6_K | q8_0 | 1598 | 39/40 | no | 2% | 0 | 17.5 | 12.5 | 1.40x |
| qwen4-ud-q4_k_m | keep | f16 | 1922 | 31/40 | no | 6% | 0 | 13.2 | 10.2 | 1.30x |
| qwen4-ud-q4_k_m | keep | q8_0 | 1922 | 32/40 | no | 4% | 0 | 13.4 | 10.2 | 1.31x |
| qwen4-ud-q4_k_m | Q6_K | f16 | 1598 | 38/40 | no | 2% | 0 | 14.9 | 11.2 | 1.33x |
| qwen4-ud-q4_k_m | Q6_K | q8_0 | 1598 | 39/40 | no | 1% | 0 | 15.1 | 11.2 | 1.34x |

What the plans say:

1. **Every size fits its dense part on the card once the Q8_0 dense matrices go to Q6_K,** but for Qwen4's UD-Q3_K_XL and
   UD-Q4_K_M, which are one or two layers too large. In Q5_K these two fit as well.
   - Qwen3.6 UD-Q2_K_XL needs no requantization at all. It fits whole, with its MTP block, the full head and
     about 136–166 expert slots.
2. **Requantizing the dense part to Q6_K is the largest lever on the Q3/Q4 sizes.**
   - For Qwen3.6 Q3_K_M/Q4_K_M it moves the head from 5% to 79–88% on the card.
   - It also shortens the card's own reads.
   - **Measured in M4, Q5_K is the one to use** (`--dense-type q5_k`). Q6_K is a third closer to llama.cpp's UD-Q4_K_M
     (KL 0.014 against 0.022), but decodes 13–22% slower: the CPU then computes nearly half of the head's rows
     (`docs/BENCH-2GB.md`, Appendix M). Since 30 December the smallest matrices can have Q6_K and the others Q5_K, as far as the
     card has room (`--dense-q6-mib`, item 5 of "To try next").
3. **The planner's decode figure is about 1.3–1.6× the CPU alone.**
   - With the head on the card, the card's reads are the larger share of a token's time, so the GTX 1050's
     bandwidth is what bounds it.
   - MTP is where more speed comes from: a verify step reads the dense part once for several tokens.
   - **Measured, the card's bandwidth is not what bounds decode on the ML350.** The CPU expert path's arithmetic and
     fixed costs are. MTP does bring the speed: 39–54% over no draft (`docs/BENCH-2GB.md`, Appendixes E and F).
   - **Since M3 the CPU's part is a third smaller, and the card's side of a layer limits decode again:** its dense
     reads, twice a step in the half-step pipeline, and the round trip of every layer (Appendix J).
   - **Its products read at about half the card's bandwidth until M3 gave Pascal its own** (Appendix K): llama.cpp's
     layout, a block of four warps a row, on five SMs. With a warp a row they read the large matrices at 90–103 GB/s,
     and drafted decode is 40–43 tok/s. The card was then still busy 84% of a step: its GDN state update, F32 router,
     the shared expert's down product and its many small kernels were what was left there. The later kernels of Appendix K cut
     those by 2.3 ms a token (busy 79% of a step), and drafted decode is 42–47 tok/s.
4. **Prefill a layer at a time.** Each layer's experts then cross PCIe once per prompt: 0.9–1.8 s at 10.8 GB/s,
   whatever the prompt's length.
   - That avoids the current chunked prefill, whose scratch is about 1.4 MiB of VRAM per token
     (`engine.hpp`, `prompt_batch`).
   - The ring holds 49–93 experts at a time.
   - **Measured: the engine already reads a prompt a layer at a time** (`Engine::read()`). On Pascal its limit was the
     prompt products: Strata's own dequantize every matrix to halves for cuBLAS before Volta. llama.cpp's MMQ
     (`-DSTRATA_FOURGBVRAM_MMQ=ON`) and batches of 384 read 2,541 tokens at 140 tok/s (`docs/BENCH-2GB.md`, Appendix H).
5. **Host RAM is not a constraint.**
   - 14–24 GiB with the lookup tables mapped from the file.
   - Qwen4's 11 GiB table fits in RAM beside it too.
   - **Measured:** 20–21 GiB with a context of 131,072 tokens, and 31 GiB at most in a three-hour session with Qwen4 (A1
     and F1, below).

## Measured on the ML350

The machine:
- **Software:** Ubuntu 26.04.1, kernel 7.0.0-48, NVIDIA 580.196.07, CUDA 12.4.131 (Ubuntu's `nvidia-cuda-toolkit`)
  with g++ 13.4.
- **Display:** the monitor is on the iLO's Matrox VGA, and nothing is plugged into the GTX 1050.

The probes are `tools/card_probe.cu` and `tools/host_bw.cpp`.

| What the planner needs | Assumed before | Measured | Planner default now |
|---|---|---|---|
| Card memory as CUDA sees it | 2048 MiB | **1992 MiB** (nvidia-smi says 2048) | `--card-mib 1992` |
| CUDA context, other processes | 160 MiB | **42 MiB** for a small program's context; **13 MiB** for `gnome-shell` (GDM's Wayland session opens the card) | `--driver-mib 96`: the rest is a margin for the engine's own modules, to be measured with a model loaded |
| Card read bandwidth | 112 GB/s × 0.75 | **105.4 GB/s** (94% of 112) | `--gpu-gbs 105.4 --gpu-eff 0.85` |
| Host read bandwidth | 68.3 GB/s × 0.6 | **57.1 GB/s** at 10 threads (57.5 at 8; 54.7 at 18; 13.5 at 1) | `--cpu-gbs 57.1 --cpu-eff 0.7` |
| Card↔host handoff | 25 µs | **9.9 µs** for an 8 KB row to the card, a kernel and back (5.9 µs one way) | `--sync-us 5` |
| PCIe streaming, pinned | 12 GB/s | **10.8 GB/s** to the card, 11.1 back | `--pcie-gbs 10.8` |

Measured since with a model loaded (`docs/BENCH-2GB.md`, Appendix E): the AVX2 expert kernels on IQ2/IQ3/IQ4 blocks.
- They unpack about 2.4–2.6 GB/s of quantized weights a thread, where one thread reads 13.5 GB/s.
- They add about 8.5 ms a token that more threads do not shrink.

The card's matrix-vector products are measured too: since M3 they read the large matrices at 90–103 of its 105.8 GB/s
(Appendix K).

Still to measure: the engine's own context, as it loads its kernels lazily. Only the planner's estimate needs it; the
VRAM of every run is measured as a whole.

## M0 on the ML350: built and tested

The build:
- **Configure:** `strata-fourgbvram` configured as the fork's CUDA 12 CI job does (`-DSTRATA_EXPERIMENTAL_SM60=ON`),
  for `61-real` only, with tests on and g++-13 as host compiler. Ubuntu's CUDA 12.4.1 builds it; the CI uses
  12.9.1.
- **Since M2**, a Pascal build also takes llama.cpp's MMQ for its prompt products, from a llama.cpp checkout at the
  commit in `third_party/ggml/VERSION.txt` (`setup.py` does this itself for a card before Volta):

  ```bash
  cmake -S . -B build-sm61-mmq -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61-real -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON \
    -DSTRATA_FOURGBVRAM_MMQ=ON -DSTRATA_GGML_DIR=/path/to/llama.cpp
  cmake --build build-sm61-mmq --target strata-fourgbvram -j 10
  ```
- **Time:** the engine built in 307 s and its 45 test programs in 213 s, at 10 jobs.

The tests:
- **ctest, 33 engine tests:** 23 passed, 10 skipped, 0 failed. Each skip says why:
  - three HIP-only tests
  - two GDN tensor-core fast paths. `fourgbvram_gdn_mma_test` still checks the stock kernels against the
    reference, and those match to about 1e-7.
  - three int8-product MMQ variants, since Pascal has no int8 product
  - two IQ lane kernels that are off by default on `sm_61`. With `STRATA_IQ3_LANES=1` and `STRATA_IQ_SLOT_LANES=1`
    both pass.
- **All 433 tests of the source tree** (27 December, MMQ build, 20 minutes): 372 passed, 51 were skipped, 5 failed and 5 could
  not run. Those five fail too now that their program can be built.
  - **Build lines:** five test and diagnostic programs lacked a library when linked, one of them the program of the five that
    did not run. Mended in `cmake/`; the engine's own code is unchanged.
  - **`fourgbvram_mmq_paths_test`, five runs:** it allows an error of 2% in a prompt product. llama.cpp's kernels have 2.6 to 3.7%
    in Q2_K, Q4_K, Q5_K, Q4_0, Q5_1 and IQ1_S and 1.2 to 1.3% in every other format, on the GTX 1050. That is the shortcut below,
    under "To try next". The program could not be linked with these kernels before, so nobody had seen it. **Since 28 December,
    with the shortcut gone, four of the five pass.** The fifth, `_blas`, tests a route that a build with llama.cpp's kernels
    does not have; its products are within the limit too.
  - **Not enough video memory:** `gdn_rec_parity` and `gemm_w16_parity`.
  - **A file of another model is missing:** `ple_parity`.
  - **`native_grouped_parity`:** a card kernel for IQ3_S with IQ4_XS experts is up to 0.1% from its older version. The kernel is
    upstream's, and neither model here uses it on this card.
  - **`quant_golden_regen`:** a Q2_0 product differs in its last digit. The reason was not looked for; neither model uses Q2_0.
- **The 18 test programs ctest does not run:**
  - **Passed:** routing, Q8 norms, small GEMMs, attention merge, sink attention, short convolution, hyper-connections
    (Qwen4), control, MXFP4 and Inkling's q8 cache.
  - **`attend_test` passes after a fix to the test itself.**
    - On a card without the flash kernels (`kernels_ptx() >= 80` for heads of 256), `attend_batch()` reads a prompt
      batch's attention through cuBLAS.
    - The test passed a null handle and a null workspace, which only the flash kernels never touch. It now
      creates both, as `kernels.hpp` asks of every caller: the workspace has the size documented there, and the
      header now lists all four flash kernels.
    - Each batch line names the implementation `attend_batch()` took on the card (`attend_batch_path()`, new). On
      Ampere and later the 256-wide checks run `attn_flash256_kernel`, as the test was written for. On the GTX 1050
      they run the blas products, the engine's own path on Pascal, and say so.
    - Its 42 checks pass, Qwen3.6's shape included (heads of 256, 16 query and 2 KV heads).
  - **`fattn_test` finds no kernel for `sm_61`.** llama.cpp's flash attention is optional: the engine checks
    `fattn_fits()` and uses the cuBLAS path above instead.
  - **`dsv4_test` aborts.** DeepSeek V4's indexer queries need more shared memory than Pascal has.
    - It is not a model of this fork.
    - It is a warning for M5: Qwen4's sparse-attention indexer has to fit in Pascal's 48 KB per block.
  - **Not run:** `gdn_mma_state_test`, `draft_race_test` and `inkling2_attend_test`, which need a model file, and
    `expert_parity`.
  - **Not run, Inkling only:** `ink_flash_test` (no call on this card).

## Milestones

These milestones were revised on 16 December 2026 after the first benchmarks (`docs/BENCH-2GB.md`, Appendix F), and
their order on 18 December ("Order of work", below).

**For Qwen3.6 UD-Q2_K_XL, the stock engine already does most of what M1 and M4 first asked:**
- It puts every dense weight, the head and the MTP block on the card: 1368 MiB.
- `--no-gpu-experts` gives "no expert cache".
- It decodes in 1678 MiB.
- Its MTP draft is accepted 85–97% of the time on short prompts and gives exact answers.

**The gaps the benchmarks showed, and where they stand:**
- the box's power setting (resolved 17 December): the iLO's Power Regulator was in Dynamic Power Savings Mode, and
  under the `performance` governor the CPU's experts ran 30% slower. In OS Control Mode, with `energy_perf_bias` 0
  and `performance`, the cores run at their turbo and Qwen3.6 UD-Q2_K_XL decodes 41.9 / 46.6 / 45.1 tok/s. Every
  benchmark was run again in this setting (`docs/BENCH-2GB.md`; the first runs are in `docs/archive/`, and Appendix L
  compares them). Neither setting outlives a restart by itself, so since 21 December a service of the machine sets both
  at every start. **Still open:** it has not been restarted since, so that is untested.
- Qwen4's long contexts: its attention caches stayed in VRAM, so on 2 GB a conversation of about 2,600 tokens was the
  limit; the indexer reads 2,051 rows a token whatever the context, which is what lets the caches live in host RAM
  (Appendix N). **Done in M5 (19 December):** the caches in host RAM, prompts of 120,000 tokens read on the card.
- prompt processing, about 2× behind llama.cpp. **Done in M2:** 1.9× ahead of it.
- the CPU expert path. **Done in M3:** a third less time a token.
- the card's matrix-vector products at half its bandwidth. **Done in M3:** 1.1–2.3× faster with Pascal's own; the
  card's side still limits decode.
- settings that fit the card only with flags picked by hand. **Done in M1.**
- a planner CPU model that assumes bandwidth where the box is held up by arithmetic. **Done in M3**, refitted on 17
  December.
- answers that followed the clock: a prompt read's CPU share was timed. **Fixed on 18 December** (fixed share on a card
  under 3 GiB); the expert cache's timed uploads (`vram_ahead()`) by keeping every expert on the CPU there (M4).

With no flags, on a card under 3 GiB, the committed engine decodes Qwen3.6 UD-Q2_K_XL at 42.6 / 46.9 / 45.2 tok/s,
2.2–2.3× llama.cpp with the same draft (`docs/BENCH-2GB.md`, Appendix W), and UD-Q4_K_M with `--dense-type q5_k` at 42.1
/ 47.1 / 44.9, with answers equal to plain greedy decoding (`docs/BENCH-2GB.md`, Appendix X).

| | Scope | Done when |
|---|---|---|
| M0 | `strata-fourgbvram` built with CUDA 12 for `sm_61` (580 driver), parity tests passing on the GTX 1050 | **done** on the ML350: see above |
| M1 | **A 2 GB profile.** On a card under 3 GiB the engine picks the best measured settings itself: experts on the CPU when drafting, MTP window 2, KV q8_0, prompt and staging buffers sized to the free VRAM. The VRAM reserve floor stays 256 MiB: a lower one was measured slower | `strata-fourgbvram --model M` with no flags fits and decodes at `docs/BENCH-2GB.md`'s cache-off rates (28.0–31.1 tok/s on p1–p3), with answers equal to plain greedy. **Done:** 28.1 / 31.1 / 29.8 tok/s in 1682 MiB, every answer plain greedy's (`docs/BENCH-2GB.md`, Appendix G) |
| M2 | **Prefill.** Spend the ~300 MiB the expert cache left on large prompt batches, with experts streamed through the card a layer at a time, activations in pinned RAM. llama.cpp's `-ub 128` path shows the rate is there | the 2,541-token prompt at llama.cpp's rate or better: 79 tok/s at `-ub 128`. **Done:** 140.2 tok/s, 1.77× llama.cpp's 79.2 on the same prompt, built with llama.cpp's MMQ and batches of 384; 54.3 with Strata's own products (`docs/BENCH-2GB.md`, Appendix H) |
| M3 | **The CPU expert path.** Profile it (`--trace-dir`), cut the fixed ~14 ms a token, and speed up the AVX2 kernels for IQ quants. The planner's CPU model becomes a compute rate per thread for each quant type | decode +20% over `docs/BENCH-2GB.md`'s best; planner ceilings within 15% of measured. **Done:** decode 39.7 / 43.0 / 40.5 tok/s, +43–55% over the best, 2.6–2.8× llama.cpp; plain decoding 30.4–30.6, +50% over M1's; with Appendix K's kernels 41.9 / 46.6 / 45.1 drafted and 32.0 plain. It took the workers' spin by the clock, the IQ2_XS / IQ3_XXS experts unpacked at load, and the card's own Pascal products for Q4_K / Q5_K / Q6_K; the card computing some experts made it slower and is not in. Drafted answers are plain decoding's; the Pascal products round differently, so p1's and p2's answers differ from M3's at one word each (p3's not). The planner is within 12% (`docs/BENCH-2GB.md`, Appendixes I, J and K) |
| M4 | **Qwen3.6 UD-Q3_K_M.** Requantize dense at load (`--dense-type Q6_K`), behind the quality gate. Where the head still does not fit, the planner's placement (`--plan plan.json`) splits its rows between card and CPU. It also shows whether K-quant experts unpack faster on AVX2 | gate passed; tok/s measured against Q2_K_XL. **Done:** the engine's `--dense-type q5_k\|q6_k` and `--head-rows` (the head's rows split between the card and the CPU). Q3_K_M and Q4_K_M fit with q5_k (1948 MiB); Q4_K_M, whose experts are K-quants, decodes as fast as Q2_K_XL, Q3_K_M 14–24% slower. On 14,000 tokens of code and prose in seven chunks, the KL to llama.cpp's Q4_K_M is 0.022 for Q4_K_M q5_k, 0.048 for Q3_K_M q5_k and 0.093 for Q2_K_XL; q6_k (with the head's first 131,072 rows on the card) takes a third off Q4_K_M's but decodes 13–22% slower, so q5_k stays. The quality gate, 3 attempts a prompt: answers changed between runs because a prompt read's CPU share followed the clock; on a card under 3 GiB it is now a fixed 0.65, the same bits in every process, and every file passes 21/22, missing `tool_loop`, three tool calls in order (Q4_K_M and Q2_K_XL pass it in 7 of 12 roundings, Q3_K_M in none). Without the draft the card's settings now keep every expert on the CPU too: the expert cache held none beside the prompt batches and cost Q2_K_XL 25–27%, and its uploads were timed. The planner's `--dense-type` rule fixed (`docs/BENCH-2GB.md`, Appendix M) |
| A | **Agentic tests (A1–F1, below):** long contexts with the attention caches in host RAM, multi-turn prompt caching, sampling with the draft, Claude Code against the server, the quality gate, a longer KL corpus, end-to-end coding tasks, a long session. Qwen3.6 and Qwen4, the card's own settings | each built and run; results in `docs/BENCH-2GB.md`. **Done** on 18–24 December with both models |
| M5 | Qwen4 as an architecture of `strata-fourgbvram` (hyper-connections, PLE n-gram table from RAM, sparse-attention indexer, sigmoid output gate) on `sm_61`. **From M5 on the attention caches live in system RAM** (below), and the other Qwen4 sizes are measured | 128/128 greedy tokens match llama.cpp; long contexts with the caches in host RAM. **Done for UD-IQ2_XS with the caches in VRAM:** a variant of the `Qwen35` class (`qwen4_`), the kernels in `kernels_qwen4.cu`; on the 2 GB card with no flags (the head's first 65,536 rows on the card, batches of 128). p2: 128/128 tokens as llama.cpp's; p1 and p3 part at near-ties (0.32 against 0.29, 0.62 against 0.38), and layer 0's gate computed exactly is 3.6× nearer the engine's than llama.cpp's CPU rounding. The indexer's picks are llama.cpp's but for blocks at the cut. 19.0 tok/s without guesses, 16.0 past 2,051 positions (`docs/BENCH-2GB.md`, Appendix N). **19 December, the attention caches in host RAM:** `--kv-resident` works with Qwen4 and is the small card's default (4,096 positions on the card); the indexer gathers older cells from RAM and keeps its block keys, in RAM past about 24,000 positions. On a 5,068-token prompt the tokens are the card's with windows of 2,048 and 4,096; prompts of 32,000, 64,000 and 120,000 tokens are read at 49.6, 45.1 and 39.0 tok/s (means of three runs), decode 13–15 tok/s, with at most 1,956 MiB of the card, and the password hidden in them is found in all nine runs (`docs/BENCH-2GB.md`, Appendix N). Of what was open then, the server's conversation cache works with Qwen4 since 21 December (B2, below), and the recorded graphs were dropped on 23 December: decode is as fast without them (Appendix X). Several answers at once are still open, below |
| M6 | Qwen4 MTP (its block `blk.40`), with the attention caches in system RAM | drafts accepted, answers equal to plain greedy; upstream accepted 0 of 21 on 4 GB. **Done on 19 December:** the block runs as the model's 41st layer over streams of its own, its input each of the model's four streams beside the token's embedding; 50–82% of its guesses right, the tokens plain decoding's in every run on all four Qwen4 files, decode 7–42% faster (UD-IQ2_XS 19.0 → 20.3 / 23.1 / 21.6 tok/s on p1 / p2 / p3). To fit, a card under 3 GiB keeps 8,192 of the head's rows on it when Qwen4 guesses, and UD-Q2_K_XL, UD-Q3_K_XL and UD-Q4_K_M need `--dense-type q5_k` with or without the draft. On M5's long prompts it decodes 23% faster at 32k, 22% at 64k and 3% at 120k, and reads a prompt 5–6% slower (`docs/BENCH-2GB.md`, Appendix R) |

### Order of work (from 18 December 2026)

1. **Download the other Qwen4 sizes in the background,** so that M5's measurements do not wait for them.
2. **Finish M4.** Done on 18 December: `--dense-type q6_k` with the head split measured, the KL comparison on a
   longer and more varied text, and no timed expert uploads left on a small card.
3. **Build and run the agentic tests** (table below), on Qwen3.6 with the card's own settings. B1, B2, D1, E3 and F1
   run on 18–19 December.
4. **M5, with the attention caches in system RAM.** Done for UD-IQ2_XS on 19 December; the other Qwen4 sizes were
   measured in M6, with `--dense-type q5_k`.
5. **M6.** Done on 19 December (`docs/BENCH-2GB.md`, Appendix R).
6. **M7, the head ring.** Done on 21 December (`docs/BENCH-2GB.md`, Appendix S): with the draft, the last 2,048 of
   the 8,192 head rows on the card hold the context's tokens; the same answers, decode 0–5% faster (1% slower at
   120k). Rows ranked by a corpus did not help, and lending the prompt's buffers to more rows was not built.
7. **Sampling (C1–C3), and Qwen4 behind the server.** Done on 21 December (`docs/BENCH-2GB.md`, Appendix T).
8. **Qwen4 through the quality gate, B1, B2, D1, E3 and F1.** Done on 21–22 December (`docs/BENCH-2GB.md`, Appendix
   U): every D1 and E3 task passed; prompts are read at half Qwen3.6's rate, decode holds at 17–20 tok/s to 100,000
   tokens.
9. **Qwen4's long-prompt read.** Done on 22 December (`docs/BENCH-2GB.md`, Appendix V): the CPU now takes its share of
   a long prompt's experts, and Qwen4's BF16 products go a batch at a time. Qwen4 and Qwen3.6 both read 1.3–1.7×
   faster (120,000 tokens in 41 and 24 minutes).
10. **A review of all of it.** Done on 23 December (`docs/BENCH-2GB.md`, Appendix W): llama.cpp measured with its own
   draft, and without the card; a request's answer no longer depends on the ones before it; every run in the database.
11. **Decode with a long context.** Done on 23 December (`docs/BENCH-2GB.md`, Appendix X): the attention caches' newest
   positions, which were in RAM for want of room, are on the card, the older ones are copied ahead of the layer that reads
   them, and the attention's last step is 2.8 times faster. With 119,960 tokens in the context Qwen4 decodes at 19.5 tok/s
   instead of 15.0 and Qwen3.6 at 10.0 instead of 7.2; Qwen4 also reads a prompt of that length in 24 minutes
   instead of 41, and a chat's next turn 1.5–2.1 times faster.
12. **The same speed in every run without the draft.** Done on 24 December (`docs/BENCH-2GB.md`, Appendix Y): each task of the
    CPU's experts works on its own copy of a token's input row. Some processes had decoded up to 12% slower from start to end;
    every answer is the same, bit for bit.
13. **A1, A3, D2 and E2.** Done on 24 December (`docs/BENCH-2GB.md`, Appendix Z): a coding agent's first request of 25,000
    tokens waits 152 s with Qwen3.6 and 257 with Qwen4, and a new chat 0.7–0.9 and 1.0–1.3 s once the server keeps the system
    prompt (`warm_start`); a context of 131,072 tokens takes the same VRAM as one of 16,384; and over 16,384 tokens of code
    Qwen4 is as close to llama.cpp as on short texts, Qwen3.6 less so, mostly beside passages that come again. A1 found a fault
    of step 11's change, fixed the same day: with `--kv-resident 0` Qwen4 did not load.
14. **The copy test.** Done on 24 December (`docs/BENCH-2GB.md`, Appendix AA): asked to write nine files again with one change,
    seven of them very repetitive, Qwen3.6 does it exactly right after it has read them (71 of 72; Qwen4 72 of 72). In a
    conversation of 119,000 tokens that had read them at its beginning, 26 of its 31 copies are exact and five have one wrong
    line; Qwen4's 27 are all exact.
15. **The same conversation at other lengths, in other readings, and in llama.cpp.** Done on 25 December (`docs/BENCH-2GB.md`,
    Appendix AB): Qwen3.6 doubts a few places already a few thousand tokens after it has read a file, and at 119,000 tokens
    about one copy in nine has a wrong line. Which one it is changes from one reading of the conversation to the next.
    llama.cpp, which read the first 51,000 tokens, doubts the same places, so it is not the engine. Caches in 16 bits do not
    help, and decode is 38 to 46% slower with them; nor does it make a copy safe to read the file again first. Qwen4 makes no
    such mistake in another reading either. All seven changes made with an edit tool instead are right.
16. **A new chat, and a chat with another last message, read only what is new.** Done on 25 December (`docs/BENCH-2GB.md`,
    section 4.26 and Appendix AC): the engine keeps a checkpoint where the system prompt ends and one where the last message
    begins. After ten turns a new chat on a system prompt of 25,000 tokens waits 0.7 s for its first token with Qwen3.6 instead
    of 63, and 1.0 with Qwen4 instead of 97. The answers are the same as from the first token, to the last digit, which with
    Qwen4 took a fix of the head ring.
17. **Is Qwen3.6's lower score than llama.cpp's a fault or a draw?** Done on 25 December (`docs/BENCH-2GB.md`, section 4.27 and
    Appendix Z): read again in two other settings, Qwen3.6 is 3.3 to 5.0% behind on the same text each time, so it does not look
    like chance, and with attention caches in 16 bits it is no better. The loss is in public source files, not measurable in
    this repository's own. Later found to be no larger than chance (item 1 below).
18. **Where does Qwen3.6's loss come from? Layer by layer against llama.cpp.** Done on 26 December (`docs/BENCH-2GB.md`, section
    4.28 and Appendix AD): no part of any layer stands out. Token by token each is closer to exact products than llama.cpp's,
    and still the engine's perplexity is 3 to 5% above the exact one, where llama.cpp's is not. Text read in batches throughout
    is 8% above. Later found to be no larger than chance (item 1 below).

**To try next,** in this order (as decided on 27 December):

1. **The search for the cause of Qwen3.6's loss** (among the open points below): the engine's errors put into the exact reading,
   one kind of part at a time. **Done on 27 December, and it names no part:** GDN alone costs 3.1%, attention alone 3.8%, the
   experts alone *gain* 3.6%, all together cost 3.3%. So errors of this size can move this text's score either way, and the loss
   may be chance. **Done on 28 December too: the same errors with signs drawn at random,** six times. They move the score by
   -4.5% to +9.1% (standard deviation 5.6 points), so the engine's 3.3% is no larger than chance, and the search ends here. A
   small fault could still hide in that spread; only more texts would show it.
2. **Prompt batches without the shortcut in llama.cpp's kernels.** They take a block's sum before the inputs are rounded, which
   makes the error of a product 2.3 to 3.2 times as large in a calculation (Appendix AD). On the card it is 2.2 to 3 times that
   of the other formats (`fourgbvram_mmq_paths_test`, above). The engine could sum the rounded inputs instead
   (`src/fourgbvram/mmq.cu`). **Done on 28 December** (`docs/BENCH-2GB.md`, section 4.29 and Appendix AE): the errors of GDN
   and attention fall from 4.1 and 4.4% to 1.5 and 1.9%, as small as those of single tokens, and the distance from the exact
   probabilities by a third. Reading is as fast as before, and both models pass the quality gate, 22 of 22. llama.cpp has made
   the same correction since the version pinned here; a user of a GTX 1080 reports a loss with it, which is not explained.

3. **The changes in the projects this fork comes from,** steps U1 to U6 below. **Done on 29 December**: every
   test and decision is in `docs/BENCH-2GB.md`, section 4.30 and Appendix AF.

4. **Qwen4 UD-Q3_K_XL beside UD-IQ2_XS,** speed and quality. **Done on 30 December** (`docs/BENCH-2GB.md`, section 4.31 and
   Appendix AG): it reads 9 to 10% slower, writes as fast, and is twice as close to UD-Q4_K_M.

5. **Qwen4 UD-Q4_K_M, and more bits for its smallest matrices.** **Done on 30 December** (`docs/BENCH-2GB.md`, section 4.32
   and Appendix AH). The question was what else brings speed, or more quality at no more than 10% less speed.
   - **UD-Q4_K_M reads 14 to 17% slower than UD-IQ2_XS,** so it misses that limit, and writes as fast. It is the closest to
     llama.cpp's UD-Q4_K_M: a KL of 0.0227.
   - **`--dense-q6-mib 62` takes a fifth off that,** to 0.0180, for 2% of the writing speed. It gives Q6_K to the 180 smallest
     of the 250 matrices that `--dense-type q5_k` quantizes again. It is off unless given: UD-Q3_K_XL gains 6%, and Qwen3.6
     came out farther away, which chance can do on this text.
   - **Rounding to Q5_K with Unsloth's importance data was not built:** by calculation it removes 14% of the squared error,
     where the option removes 61%.

**Open after these:**

- **The CPU attending to a part of Qwen3.6's older rows:** past 64,000 tokens the bus and the card are busy most of the time and
  the CPU waits for them (Appendix X).
- **What is left of the 2-bit Qwen4 file's distance from llama.cpp beyond its rounding,** 0.003 nats: llama.cpp's coarser
  product in the hyper-connections' gate fits it (Appendix N), but was not tested by itself. It is small,
  and most likely llama.cpp's own rounding.
- **What makes Qwen3.6 a little worse in the engine than in llama.cpp with the same weights:** 3.3 to 5.0% in perplexity over
  16,384 tokens of code (step 17). Nothing on this text sets it apart from chance (item 1 above). Whether it is there on average
  over many texts is not known.
- **Does Qwen3.6 doubt the same places without its quantization to four bits?** llama.cpp does with the same file (Appendix AB),
  so it is the model or the file. A file with more bits a weight would tell; the ML350 has none.
- **`--dense-q6-mib` with a context of 131,072 tokens.** It was run with up to 40,960. The card's use does not grow with the
  context, so it should fit.
- **Test prompts in each model's own form.** The prompts c1–c3, s1 and a32000 to a120000 end with a line break that neither
  model's chat format has. After c3 it made three answers of Qwen4's larger files odd (`docs/BENCH-2GB.md`, section 4.33).
  Reading speeds do not depend on it. New prompts would break the comparison with the old numbers, so both would have to be
  run once.
- **Why UD-Q3_K_XL begins its answer to c3 with `#include`,** which llama.cpp gives 0.4%. llama.cpp in other batches on the
  same prompt would show whether that is rounding (about ten minutes).
- **A bar of its own for Qwen4's guesses** (the standing gate, below).
- **Do the processor's power settings come back after a restart?** The service that sets them (above) has not been through one.
- **Several answers at once with Qwen4** (`--batch`, the server's `"parallel"`): the engine refuses it ("Qwen4 runs one sequence
  at a time in this engine").

### Changes in the projects this fork comes from (as of 28 December 2026)

**What was looked at.** Three projects feed this fork's engine:

- **[llama.cpp](https://github.com/ggml-org/llama.cpp):** the prompt's products (MMQ) come from its version of 20 September
  (`3cf0325`). 2,696 commits since.
- **[PolyStrata](https://github.com/VecSzn/PolyStrata):** `src/fourgbvram` is its engine under another name. The last
  common commit is of 18 November; 4gbVramStrata copied parts of later versions by hand. About 6,700 commits since, 445 of
  them after its version poly.8 in the engine files used here.
- **[Strata](https://github.com/Niko1221/Strata):** the server and the shared kernels. The last common commit is of 16
  October; about 8,700 commits since.

4gbVramStrata itself has no new commits since this fork left it (`81fff3b5`). The commits were sorted by the files they change
and by their titles; about 60 were read. So a useful change under an unclear title may be missing here. "Expected" below is an
estimate from the authors' numbers on other cards; nothing in these steps has been measured on the GTX 1050 yet, but for the
server's lost tool calls, which were reproduced on this fork's parser.

**The steps, in this order.** Each is a commit of its own, is measured before the next begins, and is dropped if it misses its
bar.

| Step | What | From | Why it matters here | Kept if |
|---|---|---|---|---|
| U1 | **Tool calls and answers the server loses.** (a) The thinking budget ends inside an open code block: the next tool call goes out as text. (b) A code block's end and `</think>` without a line break between them: Qwen3.6's answer stays in the thinking. (c) A call right behind a sentence in the thinking, and (d) one without `</parameter>`: only with `tool_call_recovery`, which is off by default | 4gbVramStrata's open pull request 41 (a); Strata `a16119dac` (b), `6a134bcc2` (c), `18c528b4f` (d); [PolyStrata](https://github.com/VecSzn/PolyStrata) `ea2e613ba` (d) | a coding agent's turn ends without its call, and no error says so. All four happen with this fork's parser | the authors' tests and all of the server's own pass |
| U2 | **`tool_choice: none` keeps the prompt cache.** The server takes the tools out of the prompt for such a request, so it differs from its first tokens on | [PolyStrata](https://github.com/VecSzn/PolyStrata) `cfad8cfac` | the whole conversation is read again: up to 24 minutes at 120,000 tokens | such a request after a chat reads only its new tokens, and the reply holds no call |
| U3 | **Newer MMQ kernels** (llama.cpp of 22 December or later, for these kernels only) | llama.cpp #35431, and #31352 for Q8_0, IQ3_XXS and IQ4_XS | on a Tesla P40, the same chip generation, with batches of 128 to 512: Q4_K +7 to 11%, Q5_K +5 to 6%, IQ2_XS +4%, IQ2_S +3%, Q6_K and Q8_0 none. Expected of a whole prompt: Qwen3.6 +2 to 5%, Qwen4 +1 to 2%, as the products are about half of the time | the products alone are 3% faster in the formats used, then a prompt of 32,000 tokens 2% |
| U4 | **CPU products for eight tokens at once** (now four) | [PolyStrata](https://github.com/VecSzn/PolyStrata) `74a8c8da9`, `fb400d429`, `d7300dee2`, `5ed584807` | the CPU computes 65% of a prompt's experts, and Qwen3.6's batches of 384 bring about 12 tokens to an expert. The authors give no speed for a processor like this one | same bits; 10% faster in `fourgbvram_expert_dot_bench` at 5 to 8 tokens, then a prompt 2% |
| U5 | **Qwen4's draft: its input normed as one row** | llama.cpp #33778 | the engine has it as `STRATA_MTP_HNORM=whole`. With one guess at a time it changes nothing (Appendix R, and llama.cpp says the same); with three, right guesses went from 66.8 to 73.2% on code. So windows of 3 may now pay | windows of 3 decode faster than windows of 2 on p1 to p3 and c1 to c3 |
| U6 | **Qwen4's draft: more words to guess from,** a 2-bit copy of the head's rows, the best few scored again from the real ones | [PolyStrata](https://github.com/VecSzn/PolyStrata) `ef3f90eab` | a guess has to be one of 8,192 tokens, and Qwen4 misses the 80% bar on p1 and p3. A 2-bit row takes 640 bytes, not 1,680: 16,384 more rows are 10 MiB | first, without the card: enough of the wrong guesses are tokens outside the 8,192. Then p1 or p3 decode 3% faster in the same VRAM |

**Done so far**

- **U1, 28 December: (a), (b) and (c) are in, (d) is not.** (d) was only reported with Hy4-Flash, which this fork does not
  run, and its repair needs a parser rewritten since. With (a) comes a second repair from the same pull request: a request
  that meets a restarting engine is answered with an error the client may try again (503), not with one that blames the
  request (400). (c) works where `tool_call_recovery` is on. Both models passed all ten edit tasks with Claude Code (D1, one
  run each).
- **U2, 28 December: in, with a small addition to the engine.** With the tools in the prompt Qwen3.6 opened a call in 8 of 10
  replies to such a request. So the engine takes tokens that no pick may be (`ban=` in a request's line), and the server names
  the one that opens a call; with an older engine it drops the tools as before. After a chat of 6,400 tokens a "none" request
  reads 22 to 30 tokens instead of 6,118 and is answered in 1.0 to 5.8 s instead of 31.5 with Qwen3.6 (one run). None of 20
  replies held a call, ten with each model. It is made for the call format of the Qwen models; others go without the tools, as
  before.

- **U3, 29 December: the size classes and a larger share for the processor are in, the newer llama.cpp kernels are not.** It was
  the owner's decision, on three-run numbers.
  - **Size classes 16,32 (in):** the card multiplies experts with few tokens, with more and with many in launches of their own.
    Prompts are read 2 to 4% faster with Qwen3.6 and 6 to 8% with Qwen4, with the same bits and the same video memory.
  - **The processor's share of a prompt's experts, 0.70 instead of 0.65 (in):** 3 to 5% more with Qwen3.6, and with Qwen4
    together with U4. It changes the rounding, so answers can differ from those of earlier builds. 0.75 was faster only for one
    of three prompt lengths.
  - **The newer kernels (not in):** by themselves 2 to 15% faster in most formats, but a whole prompt gained 1% with Qwen3.6 and
    lost 2% with Qwen4. They would change the rounding too, need a rewritten `mmq.cu`, and hold the change that a GTX 1080's
    owner reports a loss with. **Do not try them again on the GTX 1050 without a new reason.** The code is kept in
    `bench/2gb/up/newmmq/`.
- **U4, 29 December: in for Qwen4's 2-bit formats, not for Qwen3.6's.** The processor needs 10% less time for a layer's experts,
  with the same bits. Prompts gain 3 to 5% at a share of 0.70 and nothing at 0.65, where the processor waits for the card. For
  Qwen3.6's formats the products alone gain only 3 to 9%, and the Q5_K one gives other bits.
- **U5, 29 December: in for Qwen4, two guesses at a time.** They fit because the window's two places share one copy of the
  recurrent state (66 MB). Three runs each: 4.4% faster on average on seven prompts, from 13% (p2, c2) to -2.6% (p1) and -1.2%
  (c1), and 5 to 6% after 32,000 to 120,000 tokens of context. The bar asked for more speed on each of p1 to p3 and c1 to c3,
  so two of the six miss it; the owner kept it for the average. The answers and their probabilities are those of one guess, to
  the last digit, and the quality gate gives 22 of 22. The card's peak is 1,966 of 1,992 MiB. Qwen3.6 gained nothing (one run)
  and keeps one guess.
- **U5 found a fault that windows of two cannot show.** Qwen4's sparse attention read a row of the card's ring that a wrong second
  guess had just overwritten. It now leaves the 16 oldest rows of the ring to the copy in RAM, as the dense attention does
  (`kSplitSpare`). `bench/2gb/ck/same_from_start.py` found it; `bench/2gb/up/start1.py` is the short form.
- **U6, 28 December: dropped.** Even 16,384 to 32,768 more real rows of the output matrix made decode only 3 to 4% faster.

- **All of it together, 29 December:** against the engine with U5 alone, prompts of 2,541 and 3,940 tokens are read 7 to 9%
  faster with Qwen3.6 and 12% with Qwen4 (3 runs each). Both models pass the quality gate, 22 of 22, and answers from a saved start
  are those read from the first token.

**Notes on the steps** (written before they were tried)

- **U3 is the largest.** The kernels' internal interface has changed, so `src/fourgbvram/mmq.cu` has to be rewritten for it,
  and every prompt's rounding changes. The new version sums the rounded inputs itself (#31247), so this fork's own step for
  that goes. Begin with the products alone, old and new, in the formats and batch sizes used here; #31352 slowed batches of 64
  by 3% on a card with 28 processors, and this one has 5. It also holds the change that a GTX 1080's owner reports a loss with
  (section 4.29 of `docs/BENCH-2GB.md`): the quality gate decides.
- **U4 begins with a count** of how many tokens each expert of the CPU's share has in a real prompt. Fewer than 5 as a rule:
  dropped.
- **U5 costs almost nothing to try:** two settings and no code. If windows of 3 do not pay, the default still moves to one
  row, as in vLLM, SGLang and llama.cpp; Hugging Face's code norms each stream by itself.
- **(c) of U1** needs `tool_call_recovery` on. Whether it becomes this fork's default is a decision of its own.

**How each engine step is tested** (U3 to U6; about an hour and a half of the card a step, from the runs of 28 December):

1. The unit tests on the card and on the CPU, and "the same bits" where the step promises them (`bench/2gb/rows/bits.py`).
2. Speed, 3 runs each, old and new in turn: prompts of 2,541, 3,940 and 31,960 tokens, and p1 to p3, with both models.
3. The standing gate below: an answer from a checkpoint, the draft's right guesses, and the quality gate (22 prompts, both
   models).
4. If the rounding changes: the errors of the parts against exact products for Qwen3.6 (`bench/2gb/sums/`), about 40 minutes
   more.

U1 and U2 need no card but for one run of the ten edit tasks with Claude Code (D1), about 15 minutes a model.

**The distance from llama.cpp, measured again on 29 December with the engine as decided** (`bench/2gb/up/dist.sh`, about two
hours of the card; `docs/BENCH-2GB.md`, Appendix AF). On test E2's 16,384 tokens of code nothing moved by more than its uncertainty:

- **Qwen4 UD-IQ2_XS:** a KL of 0.0094 from llama.cpp, as on 24 December.
- **Qwen3.6 against llama.cpp with the same weights:** 0.1237, before 0.1255. The perplexity is 3.9% higher than llama.cpp's,
  before 3.4%.
- **The processor's share of 0.70 for 0.65,** the whole text in batches: 0.083 from the exact reading, before 0.081.

**To test again with other hardware.** Two replacements are possible later: a GeForce GTX 1080 (8 GB, 20 processors) for the
GTX 1050 (2 GB, 5), and a Xeon E5-2695 v4 (18 cores, 45 MB of cache) for the E5-2640 v4 (10 cores, 25 MB). Both processors
have AVX2 and no AVX-512, so the same kernels run on both. A step dropped here was dropped for this machine only. "Expected"
is reasoning, not a measurement.

| Step, and why it was dropped here | With a GTX 1080 | With an E5-2695 v4 |
|---|---|---|
| **U6, more words for Qwen4's draft to guess from.** Even with the real rows of 16,384 to 32,768 more words on the card, decode was only 3 to 4% faster (28 December, one run each), and the 2-bit copy can only do less | **Test again.** The whole output matrix (398 MiB) fits there, so every word can be guessed without U6: measure that first. The 2-bit copy is then a way to read the matrix faster, which is what its authors built it for | Little expected: the processor's part of the matrix gets faster, but the draft can still guess only the words on the card |
| **U4, eight tokens at once, for Qwen3.6's formats** (Q4_K, Q5_K, Q6_K). One pass over the weights for eight tokens, not two for four, was only 3 to 9% faster on 10 threads. (For Qwen4's 2-bit formats U4 is in) | Test again if experts stay on the processor. Larger prompt batches fit on that card, so each expert gets more tokens at a time | **Test again.** 18 cores share the same four memory channels, so memory is more likely to be what holds them up, and U4 reads the weights half as often |
| **U3, llama.cpp's newer kernels for a prompt's products.** By themselves 2 to 15% faster in most formats, up to 21% in Q8_0, but a whole prompt read 1% faster with Qwen3.6 and 2% slower with Qwen4 (29 December, 3 runs each): the card waits for experts that come over the bus | **Test again.** Experts in the card's own memory do not wait for the bus, so the kernels' own gain counts for more. Compare the quality too: a GTX 1080's owner reports a loss (section 4.29 of `docs/BENCH-2GB.md`) | Not expected: the kernels run on the card |
| **U5, two guesses at a time, for Qwen3.6.** No gain on two prompts (one run each) | Test again with more experts on the card, as a wider window then costs less | Test again: the processor's time for a wider window gets shorter |
| **A processor's share of 0.75 or more.** Slower than 0.70 at 2,541 and 31,960 tokens (Qwen3.6, 3 runs each) | Measure the whole range again: the card gets faster, so expect a smaller share | Measure the whole range again: the processor gets faster, so expect a larger share |

- **Settings to measure again with either part,** as they balance the two against each other: the processor's share of a
  prompt's experts (`--cpu-share`, 0.70 here), the number of threads, the size classes of U3, and Qwen4's window. With 8 GB
  the limit on the copies of Qwen4's state (U5) is not needed.
- **One part at a time:** measure the machine as it is, change one part, measure again. Otherwise nobody can say which one
  helped.

**Not taken, and why**

- **Repairs of races in the expert cache on the card** ([PolyStrata](https://github.com/VecSzn/PolyStrata) `7c171bd96`,
  `d72af6801`, `d0f729b3f`): on this card every expert is on the CPU, so that code does not run. The race of the prompt's
  input buffer (`eca642165`) cannot happen either while the CPU has experts to compute in every layer.
- **Buffer sizes** (llama.cpp #29953, [PolyStrata](https://github.com/VecSzn/PolyStrata) `e2f7abcb3`, `cd6855d11`): already
  in, or large enough for both models here.
- **The unrolling fault of CUDA up to 12.6** (llama.cpp #36042): it is in kernels this build does not use on the card.
- **The PolyStrata project's block cache for Qwen4's long contexts** (`6435ea7a8`): it needs at least 45 MB beside the cache
  of the newest rows, and does not work together with `--kv-resident`, which this card depends on.
- **Everything for tensor cores, several cards, many requests at once, and other models:** most of the commits.

**What of this matters for the GTX 1080** is kept in [docs/PLAN-GTX1080.md](PLAN-GTX1080.md).

### The agentic tests

The first suites were short chat prompts; the target workload has long, growing contexts and samples. All of these tests have
run. B1, B2, C1–C3, D1, E3 and F1 ran before steps 9 and 11 made long prompts and long contexts faster, and were not run
again: their times would be shorter now.

| ID | Test | Why |
|---|---|---|
| A1 | Load at 16k, 32k, 64k and 128k context; VRAM and RAM | whether 120k works at all on 2 GB. **Run 24 December, 3 runs:** it does: 1,956–1,958 MiB of the card with Qwen3.6 and 1,956–1,960 with Qwen4 whatever the context, and 21,300 and 20,501–20,504 MiB of RAM at 128k (`docs/BENCH-2GB.md`, Appendix Z) |
| A2 | Decode speed with 4k–120k tokens already in context | the attention cache is read from host RAM. **Run 18 December** (Appendix P); since 23 December the newest positions are on the card: 10.0 tok/s at 120k with Qwen3.6, 19.5 with Qwen4 (Appendix X) |
| A3 | Time to the first token for a prompt of about 25k tokens | Claude Code's system prompt and tools come first. **Run 18 December (Qwen3.6) and 24 December, 3 runs:** 152 s with Qwen3.6 (246 before step 9), 257 with Qwen4; a new chat on the same system prompt 21 and 30 s, and 0.7–0.9 and 1.0–1.3 with the server's `warm_start` (Appendix Z); since step 16 0.9 and 1.3 without it too (B3) |
| B1 | 20 turns, each adding 1–3k tokens of tool output; time to first token per turn | only the new tokens should be processed. **Run 18 December:** they were not, because Qwen3.6's template drops an empty thinking block once a new user message comes; with `preserve_thinking`, now the server's default on a card under 3 GiB, each turn read only its own 1–3k tokens, 16–51 s against 51–267 s (`docs/BENCH-2GB.md`, Appendix O). **Qwen4, 21 December, 3 runs:** each turn read only its own tokens too, but at 39 tok/s: 29–83 s; decode 18–20 tok/s to 65,000 tokens (Appendix U) |
| B2 | An edited last message, and small side requests between turns | the prompt cache must survive both. **Run 18 December:** it survives the edit (14,336 of 16,883 tokens reused), not the side request: the chat's next turn read all of it again, 156 s; **19 December:** with the conversation cache on (`--conversation-cache-mib 4096`) it survives the side request too: 1.1 s in three runs (`docs/BENCH-2GB.md`, Appendix O). **Qwen4, 21 December, 3 runs:** the same, 1.1–2.3 s (Appendix U) |
| B3 | A3's two requests, ten of B1's turns, another last message, and a new chat | what is read again when a request leaves the last one early. **Run 25 December, 3 runs:** the new message alone, 0.7–1.3 s on average where it had been 21–97 (`docs/BENCH-2GB.md`, Appendix AC) |
| C1 | Speed and draft acceptance at temperature 1.0, top-k 20, top-p 0.95 | the worker samples; the suites so far are greedy. **Run 18 December (Qwen3.6) and 21 December (Qwen4):** guesses right as often as greedy, decode as fast (`docs/BENCH-2GB.md`, Appendix T) |
| C2 | A statistical check that drafting does not change the sampled output | the greedy identity check does not cover sampling. **Run 18 and 21 December:** the same seed gives the same answer with the draft and without, but about 5 of Qwen4's 300 story openings (Appendix T) |
| C3 | 4k–8k-token generations with a thinking budget | sustained speed as the context grows. **Run 18 and 21 December:** Qwen3.6 39 → 24 tok/s over 4,000 tokens, Qwen4 20 → 17–19 over 8,192 (Appendix T) |
| D1 | Claude Code against the repo's server, ten trivial edit tasks | tool calls and thinking come through intact. **Run 19 December, 3 runs:** 29 of 30 passed, 84–99 s a task on average; the one failure, a comment above a function, passed in the other two runs (`docs/BENCH-2GB.md`, Appendix Q). **Qwen4, 22 December, 3 runs:** 30 of 30, 97 s a task after the first two (Appendix U) |
| D2 | The server's own tests, run on the box | overflow, cancel and parallel requests. **Run 24 December:** those pass; of 1,351 tests two fail, neither by this fork's doing: an upstream one that its own commit broke, and one that needs Node (Appendix Z) |
| E1 | The repo's quality gate | whether a file or a setting costs answers. **Run 18 December:** 21/22 with each Qwen3.6 file, missing `tool_loop` (`docs/BENCH-2GB.md`, Appendix M). **Qwen4 behind the server, 21 December:** 21/22, missing `summary_moe`, after a fix to the server's end of Qwen4's thinking (Appendix U) |
| E2 | Probability comparison on a longer code corpus of 16k+ tokens | firmer quality numbers (with M4's longer text). **Run 24 December** on 16,384 tokens of code in one context: Qwen4 is as close to llama.cpp as on short texts, KL 0.0134 with UD-Q4_K_M and 0.0094 with UD-IQ2_XS where llama.cpp with another micro-batch is 0.0125 and 0.0065 from itself; Qwen3.6 is 0.1255 from it with the same weights, 85% of that at 306 positions (Appendix Z) |
| E3 | About ten small coding tasks with tests, driven end to end | the deciding measure, but hours of box time. **Run 19 December, 3 runs:** 27 of 30 passed, 9 in each run; csvline (quoted comma-separated fields) failed all three with an exception; 4 of 30 ran into the 30-minute limit, as the model, with no shell, cannot run the tests (`docs/BENCH-2GB.md`, Appendix Q). **Qwen4, 22 December, 3 runs:** 30 of 30, csvline too, 206 s a task on average, 840 s at most (Appendix U) |
| F1 | A session of several hours | slowdown over time, memory growth, crashes. **Run 18 December, 3 hours:** seven chats of 27k–100k tokens, 228 turns, no errors; 35 s mean to the first token after a chat's first turn, decode 16 → 9.5 tok/s as a chat grows, RAM steady at about 22,000 MiB (`docs/BENCH-2GB.md`, Appendix O). **Qwen4, 21 December, 3 hours:** 147 turns in five chats, no errors; 58 s mean to the first token after a chat's first turn, decode 19.7 → 17.4 tok/s, RAM 29,666 → 31,965 MiB (Appendix U) |

### The attention caches in system RAM (from M5 on)

From M5 on, the engine keeps the attention caches in system RAM, with only a window of cells on the card, because the
target use is very large prompts:
- **What a token's cache takes:** Qwen3.6 has 10 attention layers of 2 KV heads of 256, 10,240 values a token: in
  q8_0 about 10.6 KiB, so 340 MiB at 32k tokens and 1.24 GiB at 120k. Qwen4 adds its indexer's raw keys, 256 bytes a
  layer a position. Beside the dense weights, the head and the prompt's buffers, the card has room for a few thousand
  tokens of it.
- **How:** `--kv-resident N` keeps N cells on the card and the rest in pinned host RAM, streamed to the card a layer
  at a time. Qwen3.6 had it already; since M5 Qwen4's indexer gathers the cells it picks from host RAM too, and
  keeps its blocks' keys (on the card up to about 24,000 positions, in pinned RAM past that). The indexer reads 2,051 cells a token whatever the context, about 2 MiB a layer,
  so a token's traffic does not grow with the context; Qwen3.6's dense attention reads every cell, and A2 measures
  what that costs.
- **The default on a card under 3 GiB** is the caches in host RAM (`small_card_settings()`), with the last 4,096 positions on
  the card; `--kv-resident 0` goes without that window: the caches grow with the chat, on the card while 256 MiB of it stay
  free. Done 19 December (M5).

**Standing gate on every change:**
- MTP acceptance ≥ 80% on the three chat prompts of `docs/BENCH-2GB.md` (p1–p3). Qwen3.6 has 85–100%. **Qwen4 misses it
  on p1 and p3** (66 / 82 / 70% with the head ring) and has since M6, which nothing said until 23 December: its guesses
  come from the 8,192 tokens whose head rows fit on the card. Decode is 10–23% faster with the draft all the same.
  Whether Qwen4 gets a bar of its own is open.
- An answer depends on its request alone (since 23 December): not on the ones before it (`bench/2gb/review/ringhist.py`), nor
  on the machine's times, which decide where the engine guesses and how a window goes through the layers
  (`bench/2gb/i4/same.py`, `turns.py` and `busy.py`: the same tokens and probabilities, to the last digit).
- An answer that goes on from a checkpoint is the one read from the first token, to the last digit (since 25 December:
  `bench/2gb/ck/same_from_start.py`, both models, half an hour).
- With every expert on the CPU, the answers are identical with and without the draft.
- Both models load and answer with contexts of 2,048 to 131,072 tokens, also with `--kv-resident 0` (since 24 December:
  `bench/2gb/i5/noring.sh`, or its `quick` for Qwen4 with its draft alone, two minutes).
- Qwen4's parts have unit tests of their own (since 24 December): on the card `fourgbvram_qwen4_test` and `fourgbvram_qsa_test`
  set each of its kernels against its formula, worked out on the CPU, and `fourgbvram_pascal_launches_test` its delta net's gate
  too; `fourgbvram_ngrams_test` needs no card. GitHub's "Backend compile checks" runs the tests that need none and compiles the
  engine for other cards, and its "Checks" runs the server's and the planner's tests; on `planner-2gb` both are started by hand
  (`gh workflow run backends.yml --ref planner-2gb`).

**Benchmark reference:** llama.cpp built for `sm_61`, on the same machine with the same placement.
- Flags: `-ngl 99 -ot exps=CPU -ub 128 -fa on`. Its default `-ub 512` does not fit this card.
- Decode 15.4 tok/s, prompts 74–84 tok/s; 79.2 tok/s on the 2,541-token prompt (with the cores at their turbo
  clocks, `docs/BENCH-2GB.md`, Appendixes C and H).
- With its own MTP draft, one guess at a time as more does not fit: 19.2 / 20.4 / 19.8 tok/s on p1 / p2 / p3 (Appendix W).

## Running the planner

```bash
python tools/vram_planner.py --preset qwen36-ud-q3_k_m --dense-type Q6_K --kv-type q8_0
python tools/vram_planner.py --preset qwen4-ud-iq2_xs --context 32768 --json plan.json
python tools/vram_planner.py --preset qwen4-ud-q4_k_m --dense-type Q5_K --dense-q6-mib 62 --kv-type q8_0
python tools/vram_planner.py /models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf      # a local file
python tools/vram_planner.py --sweep                                       # the table above
python -m unittest tools.test_vram_planner
```

A remote file is read by HTTP range requests, only as far as its header goes. The bytes read are kept in
`~/.cache/strata-2gb/headers` (`--cache`).
