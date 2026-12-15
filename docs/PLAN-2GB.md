# 2gbVramStrata: the plan for a 2 GB card

This fork takes `strata-fourgbvram` one step further down: Qwen3.6-35B-A3B and Qwen4-35B-A3B, with their MTP
draft blocks where they work, on a **2 GB** card.

The target machine:
- **Card:** GeForce GTX 1050, 2 GB, Pascal `sm_61`, 112 GB/s, headless, so no display takes VRAM.
- **Host:** HPE ProLiant ML350 Gen9 running Linux, with one Xeon E5 v3/v4 (AVX2, no AVX-512).
- **Memory and bus:** 64 GB of DDR4-2133 on 4 channels (68.3 GB/s); PCIe 3.0 x16.

Nothing here runs a model yet. This page is the plan, and the numbers behind it come from the models' own file
headers, read with `tools/vram_planner.py`.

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

What stands out:

- **The dense part is most of what a token reads.**
  - Qwen3.6 UD-Q3_K_M reads about 1.5 GiB of dense weights and head per token, against 0.42 GiB of routed experts.
  - That is why the card should hold dense weights, not an expert cache.
- **Unsloth keeps the dense part of the Q3/Q4 sizes at Q8_0.** That is 1424 MiB of Q8_0 for Qwen3.6 Q3_K_M and Q4_K_M,
  and 1770 MiB for Qwen4 Q3_K_XL. It is what pushes the head (and, for Qwen4 Q3_K_XL, 9 layers) off the card.
- **The routers are F32: 80 MiB.** The engine already uploads a router as BF16 when its values are exactly BF16
  (`kExactBF16`). The planner does not assume that saving.
- **MTP costs very little VRAM in this layout.** The draft block's dense part is 30–40 MiB. Its experts
  (278–464 MiB) run on the CPU like the trunk's. The 4 GB fork's "+1 GB" for MTP is almost all experts.
- **Qwen4's hyper-connection matrices** (`hc_*`) are 300–340 MiB of its dense part.
- **Qwen4's sparse attention keeps host reads small.** Each query reads `attention.indexer.top_k` = 2048 cache rows;
  the indexer keys are 1 per 4 tokens (`attention.compress_ratios`) and stay on the card.
- **Qwen4's lookup tables (11.0 GiB, IQ4_NL) stay in host RAM.** 64 GB has room for them beside every size's experts.

## Plans for the GTX 1050

The table below comes from `python tools/vram_planner.py --sweep`, at 16K context with defaults otherwise. The
defaults are the ML350's measured numbers (next section).

- **Card budget:** 1992 MiB as CUDA sees it − 96 MiB for contexts − 64 MiB reserve = 1832 MiB.
- **On the card:** 4096 cache rows, 48 MiB of decode scratch and a 96 MiB prefill ring.
- **"dense Q6_K"** plans as if the Q8_0/F16/BF16 dense matrices were requantized to Q6_K at load.
- **The decode figure is a ceiling from bandwidths, not a measurement.**
  - Bandwidths: card 105.4 GB/s × 0.85, host 57.0 GB/s × 0.7, 5 µs a card↔host handoff. The bandwidths and the
    handoff are measured; the two efficiency factors are assumptions until a model runs.
  - Card and host times add up, because the layers alternate between them.
  - The expert-cache hit rate assumes uniform routing, which is a floor.
  - "CPU alone" is the same model with every byte read by the host.

| model | dense | cache | dense MiB | layers on card | MTP on card | head on card | expert slots | decode ceiling tok/s | CPU alone | gain |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| qwen36-ud-q2_k_xl | keep | f16 | 1065 | 40/40 | yes | 100% | 136 | 31.8 | 19.3 | 1.65x |
| qwen36-ud-q2_k_xl | keep | q8_0 | 1065 | 40/40 | yes | 100% | 165 | 35.7 | 20.9 | 1.71x |
| qwen36-ud-q2_k_xl | Q6_K | f16 | 1064 | 40/40 | yes | 100% | 139 | 31.8 | 19.3 | 1.65x |
| qwen36-ud-q2_k_xl | Q6_K | q8_0 | 1064 | 40/40 | yes | 100% | 168 | 35.7 | 20.9 | 1.71x |
| qwen36-ud-q3_k_m | keep | f16 | 1523 | 40/40 | no | 5% | 0 | 21.5 | 14.3 | 1.51x |
| qwen36-ud-q3_k_m | keep | q8_0 | 1523 | 40/40 | yes | 5% | 0 | 23.1 | 15.1 | 1.53x |
| qwen36-ud-q3_k_m | Q6_K | f16 | 1199 | 40/40 | yes | 79% | 0 | 27.4 | 16.3 | 1.68x |
| qwen36-ud-q3_k_m | Q6_K | q8_0 | 1199 | 40/40 | yes | 89% | 0 | 29.8 | 17.4 | 1.72x |
| qwen36-ud-q4_k_m | keep | f16 | 1523 | 40/40 | no | 5% | 0 | 19.7 | 13.5 | 1.46x |
| qwen36-ud-q4_k_m | keep | q8_0 | 1523 | 40/40 | yes | 5% | 0 | 21.1 | 14.2 | 1.48x |
| qwen36-ud-q4_k_m | Q6_K | f16 | 1199 | 40/40 | yes | 79% | 0 | 24.6 | 15.2 | 1.61x |
| qwen36-ud-q4_k_m | Q6_K | q8_0 | 1199 | 40/40 | yes | 89% | 0 | 26.5 | 16.2 | 1.64x |
| qwen4-ud-iq2_xs | keep | f16 | 1492 | 40/40 | yes | 2% | 0 | 26.9 | 16.9 | 1.59x |
| qwen4-ud-iq2_xs | keep | q8_0 | 1492 | 40/40 | yes | 11% | 0 | 27.9 | 17.1 | 1.64x |
| qwen4-ud-iq2_xs | Q6_K | f16 | 1385 | 40/40 | yes | 29% | 0 | 30.2 | 17.8 | 1.70x |
| qwen4-ud-iq2_xs | Q6_K | q8_0 | 1385 | 40/40 | yes | 38% | 0 | 31.6 | 17.9 | 1.76x |
| qwen4-ud-q2_k_xl | keep | f16 | 1607 | 38/40 | no | 1% | 0 | 23.7 | 15.5 | 1.53x |
| qwen4-ud-q2_k_xl | keep | q8_0 | 1607 | 39/40 | no | 1% | 0 | 24.2 | 15.6 | 1.55x |
| qwen4-ud-q2_k_xl | Q6_K | f16 | 1369 | 40/40 | yes | 33% | 0 | 28.7 | 17.2 | 1.67x |
| qwen4-ud-q2_k_xl | Q6_K | q8_0 | 1369 | 40/40 | yes | 42% | 0 | 29.9 | 17.3 | 1.72x |
| qwen4-ud-q3_k_xl | keep | f16 | 1922 | 31/40 | no | 7% | 0 | 19.0 | 13.3 | 1.43x |
| qwen4-ud-q3_k_xl | keep | q8_0 | 1922 | 32/40 | no | 6% | 0 | 19.4 | 13.4 | 1.44x |
| qwen4-ud-q3_k_xl | Q6_K | f16 | 1480 | 40/40 | yes | 5% | 0 | 24.2 | 15.8 | 1.53x |
| qwen4-ud-q3_k_xl | Q6_K | q8_0 | 1480 | 40/40 | yes | 14% | 0 | 25.0 | 15.9 | 1.57x |

What the plans say:

1. **Every size fits its dense part on the card once the Q8_0 dense matrices go to Q6_K.**
   - Qwen3.6 UD-Q2_K_XL needs no requantization at all. It fits whole, with its MTP block, the full head and
     about 136–168 expert slots.
2. **Requantizing the dense part to Q6_K is the largest lever on the Q3/Q4 sizes.**
   - For Qwen3.6 Q3_K_M/Q4_K_M it moves the head from 5% to 79–89% on the card.
   - It also shortens the card's own reads.
   - Its quality cost is not measured. It has to pass the quality gate (`docs/QUALITY-4GB.md`) and a KL comparison
     against the file's own weights before it becomes a default.
3. **The planner's decode ceiling is about 1.4–1.8× the CPU alone.**
   - With the head on the card, the card's reads are the larger share of a token's time, so the GTX 1050's
     bandwidth is what bounds it.
   - MTP is where more speed comes from: a verify step reads the dense part once for several tokens.
4. **Prefill a layer at a time.** Each layer's experts then cross PCIe once per prompt: 0.9–1.8 s at 10.8 GB/s,
   whatever the prompt's length.
   - That avoids the current chunked prefill, whose scratch is about 1.4 MiB of VRAM per token
     (`engine.hpp`, `prompt_batch`).
   - The ring holds 49–93 experts at a time.
5. **Host RAM is not a constraint.**
   - 14–24 GiB with the lookup tables mapped from the file.
   - Qwen4's 11 GiB table fits in RAM beside it too.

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
| Host read bandwidth | 68.3 GB/s × 0.6 | **57.0 GB/s** at 10 threads (54.7 at 20; 13.5 at 1) | `--cpu-gbs 57.0 --cpu-eff 0.7` |
| Card↔host handoff | 25 µs | **9.9 µs** for an 8 KB row to the card, a kernel and back (5.9 µs one way) | `--sync-us 5` |
| PCIe streaming, pinned | 12 GB/s | **10.8 GB/s** to the card, 11.1 back | `--pcie-gbs 10.8` |

What still needs a model loaded:
- The engine's own context: it loads its kernels lazily.
- The efficiency of the dense and expert kernels: the weight matvecs on the card, and the AVX2 expert kernels on
  IQ2/IQ3/IQ4 blocks.

## M0 on the ML350: built and tested

The build:
- **Configure:** `strata-fourgbvram` configured as the fork's CUDA 12 CI job does (`-DSTRATA_EXPERIMENTAL_SM60=ON`),
  for `61-real` only, with tests on and g++-13 as host compiler. Ubuntu's CUDA 12.4.1 builds it; the CI uses
  12.9.1.
- **Time:** the engine built in 307 s and its 45 test programs in 213 s, at 10 jobs.

The tests:
- **ctest, 33 engine tests:** 23 passed, 10 skipped, 0 failed. Each skip says why:
  - three HIP-only tests
  - two GDN tensor-core fast paths. `fourgbvram_gdn_mma_test` still checks the stock kernels against the
    reference, and those match to about 1e-7.
  - three int8-product MMQ variants, since Pascal has no int8 product
  - two IQ lane kernels that are off by default on `sm_61`. With `STRATA_IQ3_LANES=1` and `STRATA_IQ_SLOT_LANES=1`
    both pass.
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

| | Scope | Done when |
|---|---|---|
| M0 | `strata-fourgbvram` built with CUDA 12 for `sm_61` (580 driver), parity tests passing on the GTX 1050 | **done** on the ML350: see above |
| M1 | The engine takes the planner's placement (`--plan plan.json`): lookup tables on the host, no expert cache by default, dense layers and head rows split by the plan, head split between card and CPU | Qwen3.6 UD-Q2_K_XL decodes in under 1.8 GB, and matches the 4 GB engine's tokens on the same prompts |
| M2 | Prefill a layer at a time, activations in pinned RAM, experts through the ring | a 16K prompt reads with the ring as the only prefill VRAM |
| M3 | Requantize dense at load (`--dense-type Q6_K`), behind the quality gate | Qwen3.6 UD-Q3_K_M with the head mostly on the card, gate passed |
| M4 | MTP for Qwen3.6: draft block dense on the card, its experts on the CPU, multi-token verify | acceptance and tokens/s measured against M1 |
| M5 | Qwen4 as an architecture of `strata-fourgbvram` (hyper-connections, PLE n-gram table from RAM, sparse-attention indexer, sigmoid output gate) on `sm_61` | 128/128 greedy tokens match llama.cpp |
| M6 | Qwen4 MTP | drafts accepted; upstream accepted 0 of 21 on 4 GB |

Benchmark gate after M1: llama.cpp built for `sm_61` with the same placement (`-ngl 99 -ot exps=CPU`) on the same
machine. This fork has to beat it with overlap, MTP and the layer-at-a-time prefill.

## Running the planner

```bash
python tools/vram_planner.py --preset qwen36-ud-q3_k_m --dense-type Q6_K --kv-type q8_0
python tools/vram_planner.py --preset qwen4-ud-iq2_xs --context 32768 --json plan.json
python tools/vram_planner.py /models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf      # a local file
python tools/vram_planner.py --sweep                                       # the table above
python -m unittest tools.test_vram_planner
```

A remote file is read by HTTP range requests, only as far as its header goes. The bytes read are kept in
`~/.cache/strata-2gb/headers` (`--cache`).
