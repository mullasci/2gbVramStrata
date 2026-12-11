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

The table below comes from `python tools/vram_planner.py --sweep`, at 16K context with defaults otherwise.

- **Card budget:** 2048 MiB − 160 MiB driver and context − 64 MiB reserve = 1824 MiB.
- **On the card:** 4096 cache rows, 48 MiB of decode scratch and a 96 MiB prefill ring.
- **"dense Q6_K"** plans as if the Q8_0/F16/BF16 dense matrices were requantized to Q6_K at load.
- **The decode figure is a ceiling from bandwidths, not a measurement.**
  - Assumed: card 112 GB/s × 0.75, host 68.3 GB/s × 0.6, 25 µs a card↔host handoff.
  - Card and host times add up, because the layers alternate between them.
  - The expert-cache hit rate assumes uniform routing, which is a floor.
  - "CPU alone" is the same model with every byte read by the host.

| model | dense | cache | dense MiB | layers on card | MTP on card | head on card | expert slots | decode ceiling tok/s | CPU alone | gain |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| qwen36-ud-q2_k_xl | keep | f16 | 1065 | 40/40 | yes | 100% | 130 | 29.6 | 19.8 | 1.49x |
| qwen36-ud-q2_k_xl | keep | q8_0 | 1065 | 40/40 | yes | 100% | 159 | 32.9 | 21.5 | 1.53x |
| qwen36-ud-q2_k_xl | Q6_K | f16 | 1064 | 40/40 | yes | 100% | 133 | 29.6 | 19.8 | 1.49x |
| qwen36-ud-q2_k_xl | Q6_K | q8_0 | 1064 | 40/40 | yes | 100% | 162 | 32.9 | 21.5 | 1.53x |
| qwen36-ud-q3_k_m | keep | f16 | 1523 | 40/40 | no | 3% | 0 | 20.5 | 14.7 | 1.40x |
| qwen36-ud-q3_k_m | keep | q8_0 | 1523 | 40/40 | yes | 3% | 0 | 21.9 | 15.5 | 1.41x |
| qwen36-ud-q3_k_m | Q6_K | f16 | 1199 | 40/40 | yes | 77% | 0 | 25.7 | 16.7 | 1.54x |
| qwen36-ud-q3_k_m | Q6_K | q8_0 | 1199 | 40/40 | yes | 87% | 0 | 27.8 | 17.8 | 1.56x |
| qwen36-ud-q4_k_m | keep | f16 | 1523 | 40/40 | no | 3% | 0 | 18.9 | 13.8 | 1.36x |
| qwen36-ud-q4_k_m | keep | q8_0 | 1523 | 40/40 | yes | 3% | 0 | 20.1 | 14.6 | 1.38x |
| qwen36-ud-q4_k_m | Q6_K | f16 | 1199 | 40/40 | yes | 77% | 0 | 23.3 | 15.6 | 1.49x |
| qwen36-ud-q4_k_m | Q6_K | q8_0 | 1199 | 40/40 | yes | 87% | 0 | 25.0 | 16.6 | 1.50x |
| qwen4-ud-iq2_xs | keep | f16 | 1492 | 40/40 | no | 8% | 0 | 25.7 | 17.4 | 1.48x |
| qwen4-ud-iq2_xs | keep | q8_0 | 1492 | 40/40 | yes | 9% | 0 | 26.1 | 17.5 | 1.49x |
| qwen4-ud-iq2_xs | Q6_K | f16 | 1385 | 40/40 | yes | 27% | 0 | 28.1 | 18.3 | 1.54x |
| qwen4-ud-iq2_xs | Q6_K | q8_0 | 1385 | 40/40 | yes | 36% | 0 | 29.2 | 18.4 | 1.59x |
| qwen4-ud-q2_k_xl | keep | f16 | 1607 | 37/40 | yes | 1% | 0 | 22.2 | 15.9 | 1.39x |
| qwen4-ud-q2_k_xl | keep | q8_0 | 1607 | 38/40 | yes | 0% | 0 | 22.6 | 16.0 | 1.41x |
| qwen4-ud-q2_k_xl | Q6_K | f16 | 1369 | 40/40 | yes | 31% | 0 | 26.8 | 17.6 | 1.52x |
| qwen4-ud-q2_k_xl | Q6_K | q8_0 | 1369 | 40/40 | yes | 40% | 0 | 27.8 | 17.8 | 1.56x |
| qwen4-ud-q3_k_xl | keep | f16 | 1922 | 31/40 | no | 5% | 0 | 18.2 | 13.7 | 1.33x |
| qwen4-ud-q3_k_xl | keep | q8_0 | 1922 | 32/40 | no | 4% | 0 | 18.5 | 13.8 | 1.34x |
| qwen4-ud-q3_k_xl | Q6_K | f16 | 1480 | 40/40 | yes | 3% | 0 | 22.8 | 16.2 | 1.41x |
| qwen4-ud-q3_k_xl | Q6_K | q8_0 | 1480 | 40/40 | yes | 12% | 0 | 23.6 | 16.3 | 1.44x |

What the plans say:

1. **Every size fits its dense part on the card once the Q8_0 dense matrices go to Q6_K.**
   - Qwen3.6 UD-Q2_K_XL needs no requantization at all. It fits whole, with its MTP block, the full head and
     about 130–160 expert slots.
2. **Requantizing the dense part to Q6_K is the largest lever on the Q3/Q4 sizes.**
   - For Qwen3.6 Q3_K_M/Q4_K_M it moves the head from 3% to 77–87% on the card.
   - It also shortens the card's own reads.
   - Its quality cost is not measured. It has to pass the quality gate (`docs/QUALITY-4GB.md`) and a KL comparison
     against the file's own weights before it becomes a default.
3. **The planner's decode ceiling is about 1.4–1.6× the CPU alone.**
   - With the head on the card, the card's reads are the larger share of a token's time, so the GTX 1050's
     bandwidth is what bounds it.
   - MTP is where more speed comes from: a verify step reads the dense part once for several tokens.
4. **Prefill a layer at a time.** Each layer's experts then cross PCIe once per prompt: 0.8–1.6 s at 12 GB/s,
   whatever the prompt's length.
   - That avoids the current chunked prefill, whose scratch is about 1.4 MiB of VRAM per token
     (`engine.hpp`, `prompt_batch`).
   - The ring holds 49–93 experts at a time.
5. **Host RAM is not a constraint.**
   - 14–24 GiB with the lookup tables mapped from the file.
   - Qwen4's 11 GiB table fits in RAM beside it too.

## To measure on the ML350 before trusting the numbers

| Assumption | Default | How to measure |
|---|---|---|
| Driver and CUDA context on a headless card | 160 MiB | `nvidia-smi` with the engine loaded and idle |
| Card bandwidth and efficiency | 112 GB/s × 0.75 | a dense Q6_K/Q8_0 matvec over 1 GiB on the card |
| Host bandwidth and efficiency for expert kernels | 68.3 GB/s × 0.6 | the engine's AVX2 expert kernels on IQ2/IQ3/IQ4 blocks, all threads of the one socket |
| Card↔host handoff | 25 µs | a round trip of one 8 KB residual row, pinned (`tools/h2d_bench.cu` times expert-sized copies today; it needs a small-copy case) |
| PCIe streaming | 12 GB/s | `tools/h2d_bench.cu` (expert-sized copies into a registered arena) |

Each of these is a command-line option of the planner (`--driver-mib`, `--gpu-gbs`, `--gpu-eff`, `--cpu-gbs`,
`--cpu-eff`, `--sync-us`, `--pcie-gbs`).

## Milestones

| | Scope | Done when |
|---|---|---|
| M0 | `strata-fourgbvram` built with CUDA 12 for `sm_61` (580 driver), parity tests passing on the GTX 1050 | the kernel parity tests pass on the card |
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
