# The 2 GB card's benchmarks: the scripts and their inputs

Everything [docs/BENCH-2GB.md](../../docs/BENCH-2GB.md) measured was run by the scripts in this directory, on an HPE
ML350 Gen9 with a GeForce GTX 1050 (2 GB). This directory is the layout of `~/2gbvram/` on that machine, without the
model files, the binaries and the results: copy it to `~/2gbvram/` and the scripts run as they did there.

| Path | What it holds |
|---|---|
| `bench/` | the drivers and the table scripts: `rerun.sh` ran every suite of the report again at full clock, in order; `post.sh` to `post5.sh` and `m4f.sh`, `m4f2.sh`, `m4g.sh`, `gate-fix.sh`, `tlsweep.sh` ran after it; `gate_build.sh` runs the quality gate on any build, with any of Qwen4's files or Qwen3.6, with `--dense-q6-mib` or without; `ebench.sh` (one `strata-fourgbvram` process) and `lbench.sh` (one `llama-bench` process) record a run in `results/bench.db` through `record.py` and `eparse.py`; `summary.py` (`runs.csv` and `summary.csv` too), `report_tables.py`, `*_check.py` and `*_table.py` make the report's tables from the database; `backfill.py` added on 23 December the runs and times it lacked, and `backup.sh` copies it with every run's logs to another machine; `night*.sh`, `m2x*.sh`, `m3x*.sh`, `m4*.sh`, `m5*.sh` and `c2*.sh` are the first runs' drivers |
| `prompts/` | the prompts p1, p2, p3 (text and token ids), plong and plong3 (token ids) |
| `m4/` | `llref.cpp` (llama.cpp's logits, the KL reference) and `klcmp.cpp` (KL between two files of logits) |
| `m5/` | Qwen4's prompts in its template, and llama.cpp's answers to them; M5's runs with the attention caches in host RAM: `build.sh` (the MMQ build of the working tree in `m5/src`), `m5r.sh` (the check), `m5next.sh`, `m5long.sh` (long contexts) and `mklong.py`, which made `long/n32000.ids`, `n64000.ids` and `n120000.ids` from the engine's source on the machine (kept as token ids, as that source was an uncommitted checkout) |
| `m6/` | M6, Qwen4's draft: `m6r.sh` (p1–p3 with the draft and without, any Qwen4 file), `m6opt.sh` (settings, one run each), `m6long.sh` (M5's long prompts with the draft and without), `m6all.sh` (them in a row) and `m6_record.py` (their logs into `bench.db`) |
| `m7/` | M7, the head ring: `build.sh`, `mkcode.py` (c1–c3), `mkspeed.py` (s1, upstream's speed prompt), `mkagent.py` (the long coding prompts), `headorder.py` and `cover.py` (rows ranked by a corpus), `sim.py` (the ring's simulation), `m7r.sh` (the check), `m7long.sh` (the long prompts) and `m7_record.py` (their logs into `bench.db`) |
| `ag/` | The agentic tests on Qwen4 (item 1 of 21 December: C1–C3): `c.sh` (C1–C3 on Qwen4, C2's story prompt on Qwen3.6), `c3.sh` (C3 again after the n-gram fix, and the build's answers against M7's), `q4order.py` (a short chat, then a 436-token tool prompt: the out-of-memory fault), `q4reuse.py` (a prompt reused after a long answer: the n-gram fault) and `ag_record.py` (agentic.py's lines into `bench.db`); item 2 (21–22 December: Qwen4 through the gate, B1, B2, F1, D1 and E3): `gate.sh`, `item2.sh`, `sum2.py` and `tab2.py` (the tables), and `d1e3/` (the server for D1 and E3 and `run.sh`, run on the PC) |
| `i3/` | Item 3 (22–23 December: the prompt read): `build.sh`, `i3prof.sh` and `kgroup.py` (a profile of a prompt read, by kernel), `i3var.sh` and `i3vars.sh` (the variants), `i3all.sh` and `i3long.sh` (the long prompts, before and after), `i3plong.sh` (plong), `gate.sh`, `i3_record.py` (the logs into `bench.db`), and `kl.sh` with `llrefub.cpp`, `klpos.cpp` and `klsum.py` (Qwen4 against llama.cpp and llama.cpp against itself, position by position); `p4k.ids` is the first 4,096 tokens of `m5/long/n32000.ids` |
| `i4/` | Item 4 (23 December: decode with a long context): `build.sh`, `i4a.sh` to `i4d.sh` (every check and measurement, in order), `sess.py` (decode, or a chat's next turn, from a prompt read once and saved), `same.py`, `turns.py`, `busy.py` and `skip.py` (the same answer after other requests, however a window goes through the layers, wherever the engine guesses, with the copies ahead and without, on a quiet machine and on a busy one), `sesscmp.py` and `own.py` (is a prompt read as before: the attention rows of two saved sessions, and the last half of a long prompt read by another build), `prof.py`, `line.py` and `pieces.py` (what a token costs on the card and the bus, from two `nsys` profiles), and `i4_tables.py` (the tables from `bench.db`) |
| `rows/` | The experts' input row (24 December: a copy for each task): `rows.sh` runs everything in order: `build.sh`, `unit.sh` (the unit test on the machine's CPU, before and after), `bits.py` (two builds, the same tokens and probabilities), `rows.py` (decode from item 4's saved sessions), the short prompts, item 4's `same.py` and `busy.py` through `nolock.py`, and the gate; `drop.py` takes the other model's files out of the page cache first, and `rows_tables.py` makes the tables from `bench.db` |
| `i5/` | Item 5 (24 December: the agentic tests A1, A3, D2 and E2): `i5.sh` runs `i5a.sh` (A3, A1 and D2, through `bench/agentic/agentic.py`) and `e2.sh` (both models against llama.cpp on 16,384 tokens of source code in one context: `e2text.py` made `e2.ids`, `densefile.py` makes llama.cpp's Qwen3.6 with the engine's requantized matrices, `klstream.cpp` compares logits as they come, `e2sum.py` and `repeats.py` make the tables); `i5w.sh` is A3 with the server's `warm_start`; `noring.sh` and `a1f.sh` check that the engine loads and answers the same with `--kv-resident 0`, and that a fix there changes nothing else; `i5_tables.py` makes the tables from `bench.db`; `e2c.sh` with `e2c.py` (25 December) reads E2's text again with Qwen3.6 in other settings: a fault of the engine, or the draw of one reading? |
| `ck/` | The checkpoints where a system prompt ends and where the last message begins (25 December): `build.sh`, then `ck.sh`: `same_from_start.py` (an answer that goes on from there is the one read from the first token, to the last digit), B3 of `bench/agentic/agentic.py` before and after, and the quality gate; `diag.py` and `diag2.py` look for what makes such an answer differ (Qwen4 with parts of the engine switched off); `ck_tables.py` makes the tables |
| `ll/` | Qwen3.6 in the engine and in llama.cpp, layer by layer (26 December): `build.sh` (with `stages.patch.py`, which puts a recorder into a copy of the engine's source, and `llayers.cpp`, llama.cpp's side: its products exact, or on the engine's inputs), `smoke.sh` (the self-checks), `ll.sh` (the passes), `sums.cpp` (the error of the two ways to sum a block's inputs) and `ll_tables.py` (the tables); it needs `i5/`'s text, `klstream.cpp` and references, and 47 GB of disk. `smoke2.sh` is the self-check of the passes with the engine's errors in one kind of part, `smoke3.sh` of those with random signs |
| `sums/` | Prompt batches with the sums of the rounded inputs (28 December): `sums.sh` runs everything in order: both builds, `qbits.cu` with `qbits.py` (the rounding step against llama.cpp's, to the bit), the engine's test of its products, the same answers as before with the old sums, the reading speed (suite `sums-read`), each part's error through `ll/`'s passes, and the quality gate (suite `sums-gate`); `sums_tables.py` makes the tables. It needs `ll/`'s files and 11 GB of disk |
| `up/` | The steps U1 to U6 of 28 December (docs/PLAN-2GB.md, "Changes in the projects this fork comes from"): `serve.sh` (a tree's server on the card's machine), `none.py` (U2: what a request with `tool_choice: none` reads again, and whether its reply holds a call), `build.sh` (a tree's engine), `mmq/` (U3: the prompt's products alone), `newmmq/` (llama.cpp's newer kernels in this engine: tried and left out), `tiles.sh` and `u3.sh` (U3: whole prompts by size classes and share), `uses.patch.py` (how many tokens each of the processor's experts has), `cpu8/` and `u4.sh` (U4), `start1.py`, `reach.py`, `end.sh` and `u5.sh` to `u5d.sh` (U5), `u6.sh` (U6), `decide.sh` (the engine as decided: every check) and `dist.sh` with `dist_tables.py` (the distance from llama.cpp). Results: docs/BENCH-2GB.md, Appendix AF |
| `q3/` | Qwen4 UD-Q3_K_XL beside UD-IQ2_XS (30 December): `q3.sh` (speed, the distance of both from UD-Q4_K_M in llama.cpp, the quality gate; with `MODELS=q4km` the first runs of UD-Q4_K_M), `long.py` (a prompt of 119,960 tokens read once, saved, and decoded from three times; UD-Q4_K_M with `--dense-q6-mib` too), `deep.py` (those decode runs again, back to back) and `q3_tables.py` (the tables). Results: docs/BENCH-2GB.md, Appendix AG |
| `imat/` | What a better rounding of the dense weights is worth, worked out from Qwen4 UD-Q4_K_M's own matrices without running it (30 December): `imat.py` (reads Unsloth's importance data, a GGUF file, and writes the dense matrices' part as text), `weigh.cpp` (the roundings, a library) and `errors.py` (each matrix's error in five ways, the tables); `guess.cpp` is the first estimate, with random weights. Results: docs/BENCH-2GB.md, Appendix AH |
| `q6/` | `--dense-q6-mib`, the smallest dense matrices in Q6_K (30 December): `q6.sh` runs the parts by name (the same bits without the option, the distance from llama.cpp, the speeds in turn, the quality gate, and `q3/long.py`'s prompt of 119,960 tokens), `tools.sh` asks the gate's `tool_loop` at nine shares of the experts on the processor, and `q6_tables.py` makes the tables. `c3.sh` with `llanswer.cpp` and `c3_tables.py` look for the reason of Qwen4's odd answers to the prompt c3: llama.cpp's answers to it and its probability for each word of the engine's, the engine without its draft, and all of them without the prompt's last line break. Results: docs/BENCH-2GB.md, Appendix AH |
| `readme/` | Does the repository's own README work as written, and what the build tools are worth: `readme.sh` (takes the commands out of "Try it" with `blocks.py` and runs them in an empty folder), `buildtime.sh` (the engine's build with and without ninja, ccache and mold) |
| `copy/` | The copy test (24 December): does a model write a repetitive file again faithfully, with one change? `copyall.sh` runs the part with the file in the request: `copytest.py` (the nine files, the answers through the server, the tables) and `copyprob.sh` with `nextprob.cpp` (how likely each token of the right copy is); `copydeep.sh` with `copydeep.py` the part deep in a conversation of 119,000 tokens; `copylen.sh` with `copylen.py` (25 December) the same conversation at shorter lengths, in other readings, with attention caches in 16 bits and after a second read of the file; `lllen.sh` with `llprobe.cpp` asks llama.cpp the same |
| `review/` | The review of 23 December: `llspec/` (`ll.sh`, `llall.sh`: llama.cpp with its MTP draft), `cpuonly.sh` and `cpuonly-q4.sh` (llama.cpp without the card, Qwen3.6 and Qwen4), `ringhist.py` and `ringcheck.sh` (does an answer depend on the requests before it; the engine before and after the fix), `review_record.py` (the llama.cpp runs into `bench.db`) and `kl4/` (Qwen4's 2-bit and 4-bit files against llama.cpp, inside a chat's user turn and as plain text: `kl4.sh`, `raw.sh`, `plain.sh`; `q4parts.py` with `convert.cpp` makes llama.cpp's files in parts, so that one with requantized matrices shares the rest; `klsum4.py`, `plainsum.py` and `eot.py` make the tables) |
| `proto/` | the probes: `ghz2.c` (the cores' clock under load), the kernel prototypes of the card-side work |
| `fetch_queue.sh`, `fetch_qwen4.sh` | the model files, each checked against Unsloth's SHA-256 at the revision `setup.py` pins |

## The machine

The runs need the cores at their turbo clocks: the iLO's Power Regulator in **OS Control Mode**, then (as root, after
every boot: neither survives a reboot)

```bash
echo 0 | sudo tee /sys/devices/system/cpu/cpu*/power/energy_perf_bias
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

`rerun.sh` and the later drivers stop if either changes. Every timed run takes `flock ~/2gbvram/bench.lock`, so two
drivers never overlap.

## The binaries

Each table of the report names the binary it ran. Each is a build of a commit of this repository's `planner-2gb`
branch, in one of two configurations (CUDA 12.4, g++ 13, Release):

```bash
# "own": Strata's own prompt products (the M0 and M1 builds, and every test program)
cmake -S . -B build-sm61 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON \
  -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13
# "MMQ": llama.cpp's prompt products, from a llama.cpp checkout at 3cf0325 (M2 on)
cmake -S . -B build-sm61-mmq -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_FOURGBVRAM_MMQ=ON \
  -DSTRATA_GGML_DIR=/path/to/llama.cpp -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13
cmake --build build-sm61 --target strata-fourgbvram -j 10
cmake --build build-sm61-mmq --target strata-fourgbvram -j 10
```

| Binary (`bin/strata-fourgbvram.*`) | Commit | Build | Used in the report's |
|---|---|---|---|
| `m0` | `61bd7ef7` (the engine as upstream had it, built for `sm_61`) | own | Appendixes D, E, F |
| `reserve-floor` | `61bd7ef7` with `reserve_floor_mib()` lowered to 64 MiB on a card under 3 GiB: never committed | own | Appendix F |
| `m1-first` | the first M1 build, before `2e642d3e` made a model without a draft take windows of 1: never committed | own | Appendix G |
| `m1` | `2e642d3e` | own | Appendixes G, H |
| `m2` | `b49acea5` | MMQ | Appendix H |
| `m2-own` | `b49acea5` | own | Appendix H |
| `iq/bin/…base` | `b49acea5`, built in the `m3-iq-kernels` branch's clone | MMQ | Appendix I |
| `iq/bin/…unpack` | `26ebaeb8` (branch `m3-iq-kernels`; `735874e2` takes its unused four-row kernels out of the build) | MMQ | Appendix I |
| `m3` | `294943ce` | MMQ | Appendix J |
| `m4c-a` | `12950ada` without its fix of the Q6_K kernel's registers: never committed | MMQ | Appendix K |
| `m3c` | `12950ada` | MMQ | Appendixes K, L |
| `c2f` | the working tree that became `0070426d`, without its M4 and M5 work: build `0070426d` | MMQ | Appendix K |
| `m4a` | the working tree that became `0070426d`: build `0070426d` | MMQ | Appendix M |
| `0070426` | `0070426d` | MMQ | Appendixes L, N |
| `way-fix` | `bbead542` (the prompt read's fixed CPU share) | MMQ | Appendix M |
| `m4-final` | `1859c7a0` (every expert on the CPU on a small card) | MMQ | Appendix M, and the agentic tests |
| `llama-bench`, `llref` | llama.cpp `3cf0325`: `cmake -B build-sm61 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-real -DGGML_CUDA_FA=ON` | — | Appendixes C, E, H, M, N |

The test programs (`pascal_mmvq_parity`, `fourgbvram_pascal_launches_test`, `fourgbvram_expert_dot_bench`,
`quant_bench`, `fourgbvram_logits_dump`) are built in the same directories, at the same commits.
