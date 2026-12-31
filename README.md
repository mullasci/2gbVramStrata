# 2gbVramStrata

**Two 35-billion-parameter models on a consumer graphics card of NVIDIA's Pascal generation, as the worker behind a coding agent.
The current build is for the GeForce GTX 1050 with 2 GB.**

This is a fork of [4gbVramStrata](https://github.com/RandoTeam/4gbVramStrata), which runs large mixture-of-experts models on
laptops with 4 GB cards. The fork takes its engine one step further down: a GeForce GTX 1050 from 2016, with 2 GB, in a server
with one ten-core Xeon and 64 GB of RAM.

[Results](#results) · [Other hardware](#against-other-hardware) · [How far it is](#how-far-it-is) ·
[What is open](#what-is-open) · [Try it](#try-it) · [Documentation](#documentation)

| Card | State | Where |
|---|---|---|
| **GeForce GTX 1050, 2 GB** | **the current build: everything on this page** | [docs/BENCH-2GB.md](docs/BENCH-2GB.md), [docs/PLAN-2GB.md](docs/PLAN-2GB.md) |
| GeForce GTX 1080, 8 GB | planned: a build and settings of its own, not started | – |

**No number and no setting on this page is meant for the GTX 1080.** The two cards share a generation, but the engine's choices
here follow from 2 GB of memory.

## What it is for

- **The models:** Qwen3.6-35B-A3B and Qwen4-35B-A3B, each with its own draft block (MTP), which guesses the next token or two so
  that the model can check them all at once.
- **The use:** agentic coding, with a tool such as Claude Code talking to the server here. That means prompts of up to about
  120,000 tokens, so long contexts matter more than short chats.
- **The question:** how useful can old, cheap hardware be, if the engine is made for it? Everything is measured, with the runs,
  the scripts and the failures in the open.

**How it fits:** the card holds the parts of the model that every token needs. The experts stay in RAM, where the processor
computes them, and so does the attention cache, with the newest 4,096 positions on the card too. On a card under 3 GiB the
engine picks these settings itself.

## Results

Measured on a GTX 1050 2 GB with a Xeon E5-2640 v4 and 64 GB of DDR4-2133, under Linux. Each number is the mean of three runs.
**tok/s** is tokens per second; a token is a short word or a piece of one.

| | Qwen3.6 UD-Q4_K_M | Qwen4 UD-IQ2_XS |
|---|---:|---:|
| **Writing the answer** | | |
| in a short chat | **42–47 tok/s** | **21–27 tok/s** |
| after a prompt of 32,000 tokens | 28.0 tok/s | 19.6 tok/s |
| after a prompt of 120,000 tokens | 10.1 tok/s | **18.7 tok/s** |
| **Reading the prompt, before the answer starts** | | |
| a prompt of 3,940 tokens | 17 seconds (231 tok/s) | 29 seconds (137 tok/s) |
| a prompt of 120,000 tokens | 24 minutes (83 tok/s) | 22 minutes (92 tok/s) |
| **Waiting for the first token, with a coding agent** | | |
| its first request, 25,000 tokens | 152 seconds | 257 seconds |
| the next new chat with the same system prompt | 0.7–0.9 seconds | 1.0–1.3 seconds |
| **RAM in use, about** | 21 GB | 29–33 GB |

- **How time and speed go together:** the time is the prompt's length divided by the speed. 120,000 tokens at 83 tok/s take about
  1,440 seconds, which is 24 minutes. The speed is the average over the whole prompt. It is lower for a long prompt, because each
  new part is compared with all the text before it.
- **When it was measured:** Qwen4 in a short chat, both prompts of 3,940 tokens and Qwen4's of 120,000 (read once) on 29 and
  30 December 2026, with the newest engine. The other speeds and waiting times are older; reading has become 6–12% faster
  since, at up to 32,000 tokens.
- **Against llama.cpp on the same card:** 2.2–2.3× faster at writing, both with the draft, and 2.6–2.9× at reading a long prompt
  (Qwen3.6 UD-Q2_K_XL).
- **Answers:** the same request gives the same answer every run, with the draft or without.
- **Quality gate:** each model passes 22 of 22 prompts.
- **With Claude Code** (ten one-line edits and ten small functions, three times each): Qwen3.6 passed 29 and 27 of 30, Qwen4 30
  and 30. That is too few tasks to say which model codes better.

**Two larger files of Qwen4 run here too** (measured on 30 and 31 December). They read more slowly and write about as fast:

| Qwen4 file | Flags it needs | Reading 3,940 tokens | Reading 120,000 tokens (once) | Writing without the draft | Distance from the reference | Size of its files |
|---|---|---:|---:|---:|---:|---:|
| UD-IQ2_XS, the one above | none | 29 seconds (137 tok/s) | 22 minutes (92 tok/s) | 19.1 tok/s | 0.090 nats | 24.5 GB |
| UD-Q3_K_XL | `--dense-type q5_k` | 32 seconds (123 tok/s) | 24 minutes (84 tok/s) | 19.2 tok/s | 0.041 nats | 30.9 GB |
| **UD-Q4_K_M** | `--dense-type q5_k --dense-q6-mib 62` | 35 seconds (114 tok/s) | 25 minutes (81 tok/s) | 19.9 tok/s | **0.018 nats** | 35.2 GB |

- **The distance** is how far the probabilities of the next token are from the reference, llama.cpp with UD-Q4_K_M, on 16,384
  tokens of code (KL divergence, 0 is the same). For scale: llama.cpp is 0.013 nats from itself when it reads the text in
  other batches.
- **It does not show better answers.** All three files predict that code about equally well, and all pass the quality gate, 22
  of 22. The two larger ones pass only 20 with other settings, and small changes of the rounding decide that.
- **Which one to take:** UD-IQ2_XS where the wait matters most. UD-Q4_K_M, the file with the most bits a weight, where that is
  worth 12–17% of the reading speed. The longer the prompt, the smaller the difference.
- **`--dense-q6-mib`** gives the smallest matrices a finer format, as far as the card has room. It is made for this file and
  off unless given. With Qwen3.6 it brought nothing.

**Its limits:** the first read of a very long prompt takes many minutes. Qwen3.6 slows down as a chat grows, Qwen4 hardly does.
In conversations of about 119,000 tokens Qwen3.6 copied a line wrongly in 4 of 31 copies; llama.cpp shows the same doubts there.

## Against other hardware

**These rows are not a contest under equal conditions.** Files, prompts, settings and programs differ; take them as orders of
magnitude. Only the rows with "this fork" as their source were measured by this project. "Upstream" is
4gbVramStrata, the project this one is forked from. "Writing" and "reading" are speeds in tokens per second (tok/s). Reading slows
down with the length of the prompt, so the length is given beside it.

### Qwen3.6-35B-A3B

| Hardware | Program and file | Writing, tok/s | Reading, tok/s | Length of the prompt read, tokens | Source |
|---|---|---:|---:|---:|---|
| **Processor only:** Xeon E5-2640 v4 | llama.cpp, UD-Q2_K_XL, no draft | 12.9 | 43 | 512 | this fork, 1 run |
| GTX 1050 2 GB, same server | llama.cpp, UD-Q2_K_XL, draft for writing only | 19–20 | 79 | 2,541 | this fork |
| **GTX 1050 2 GB, same server** | **this fork, UD-Q4_K_M** | **42–47** | **225** | 2,541 | this fork |
| Radeon 780M (Ryzen 7 7840HS), DDR5-5600 | Lemonade / llama.cpp, UD-Q4_K_XL | 31 (after that prompt) | 389 | 4,454 | this fork |
| RX 7600 8 GB, Ryzen 5 5600X | upstream's engine, UD-Q2_K_XL | 74 | 481 | 31,834 | [community][c] |
| RX 7600 XT 16 GB, Ryzen 7 5700X | upstream's engine, UD-Q4_K_M | 74 | 702 | about 4,000 | [community][c] |
| RTX 4070 Ti SUPER 16 GB, Ryzen 7 7800X3D | upstream's engine, UD-Q4_K_M | 164 | 2,043 | about 4,000 | [community][c] |

With a very long prompt the picture changes. Writing is measured after the prompt has been read:

| Hardware | Length of the prompt, tokens | Writing, tok/s | Reading, tok/s | Time to read the prompt |
|---|---:|---:|---:|---:|
| **GTX 1050 2 GB, this fork** | 119,960 | **10.1** | **83** | **24 minutes** |
| Radeon 780M, Lemonade | 120,139 | 10.1 | 150 | 13 minutes |
| RTX 4060 Laptop 8 GB, upstream's engine ([community][c]) | 117,977 | 32–51 | 814–1,318 | 1.5–2.4 minutes |

### Qwen4-35B-A3B

| Hardware | Program and file | Writing, tok/s | Reading, tok/s | Length of the prompt read, tokens | Source |
|---|---|---:|---:|---:|---|
| **Processor only:** Xeon E5-2640 v4 | llama.cpp, UD-IQ2_XS, no draft | 10.1 | 33 | 4,096 | this fork |
| **GTX 1050 2 GB, Xeon E5-2640 v4** | **this fork, UD-IQ2_XS** | **21–27** | **137** | 3,940 | this fork |
| GTX 1050 2 GB, Xeon E5-2640 v4 | this fork, UD-Q3_K_XL | 22–26 | 123 | 3,940 | this fork |
| GTX 1050 2 GB, Xeon E5-2640 v4 | this fork, UD-Q4_K_M | 21–26 | 114 | 3,940 | this fork |
| RTX 3050 Laptop 4 GB (60 W), Ryzen 5 5500U | upstream's Qwen4 engine, UD-Q3_K_XL | 31 | 195 | 4,117 | [upstream][u] |
| RTX 3050 Laptop 4 GB (60 W), Ryzen 5 5500U | upstream's Qwen4 engine, GSQ-RCO IQ3_XXS | 33 | 314 | 4,117 | [upstream][u] |
| RTX 3050 Laptop 4 GB, processor in `powersave` | upstream's Qwen4 engine, UD-Q5_K_XL | 14 | 74 | 1,916 | [upstream][u] |

Upstream's two 60 W rows are the mean of one answer of about 6,000 tokens; this fork's are short answers of up to 128.

[c]: docs/COMMUNITY_BENCHMARKS.md
[u]: docs/BENCH-4GB.md

## How far it is

Every planned milestone is done, and both models work with contexts of up to 131,072 tokens:

- **Fits by itself:** the engine finds its own settings on 2 GB. Files with larger dense weights, such as Qwen3.6 UD-Q4_K_M,
  need one flag, `--dense-type q5_k`. Qwen4 UD-Q4_K_M takes a second one, `--dense-q6-mib 62`, for the room that is left.
- **Faster on this card:** matrix kernels written for the GTX 10 series (Pascal), and faster expert products on processors with
  AVX2.
- **Qwen4 on 2 GB,** with its draft, its sparse attention and its 11 GB table in RAM.
- **Long contexts:** the attention cache lives in RAM.
- **Made for agents:** a new chat, or a changed last message, reads only what is new.
- **Prompts read more exactly than with the kernels of the llama.cpp version it is built with:** in Qwen3.6 the
  rounding errors are less than half as large on average, at the same speed.
- **Checked against llama.cpp** on 16,384 tokens of source code. Qwen4 is as close to it as llama.cpp is to itself with other
  settings, or nearly. Qwen3.6 predicts the text a little worse (perplexity 3–5% higher), which is no more than chance gives.

## What is open

1. **Whether Qwen3.6 is worse here than in llama.cpp on average.** On the one text tested it scores a little worse, but no layer
   is at fault, and rounding errors of the same size with random signs moved that score by −4.5% to +9.1%. More texts would tell.
2. **Several answers at once with Qwen4.** The engine does one at a time.
3. **Qwen3.6 past 64,000 tokens:** the processor could take over a part of the attention, as it now waits for the card.

The full list, with the reasons, is in [docs/PLAN-2GB.md](docs/PLAN-2GB.md).

## Try it

**These steps build for the GTX 1050, 2 GB.** Measured on one machine only: Linux, CUDA 12.4 and g++ 13. There is no ready-made
download. You need a processor with AVX2, and about 32 GB of RAM for Qwen3.6 or 48 GB for Qwen4 (an estimate from the use
above; Qwen4's larger files need 6 to 11 GB more than UD-IQ2_XS).

On Ubuntu the tools are the packages `cmake ninja-build ccache mold g++-13 nvidia-cuda-toolkit python3-venv curl`. CMake must be
3.29 or newer for mold.

**1. Get the source,** and llama.cpp's at the version the engine was built with:

```bash
git clone --depth 1 https://github.com/mullasci/2gbVramStrata.git
mkdir llama.cpp
curl -L https://github.com/ggml-org/llama.cpp/archive/3cf03257f219afbe7334045ff7c6a06ac68c627d.tar.gz | tar xz -C llama.cpp --strip-components 1
cd 2gbVramStrata
```

**2. Build the engine:**

```bash
cmake -S . -B build-gtx1050 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_FOURGBVRAM_MMQ=ON \
  -DSTRATA_GGML_DIR="$(realpath ../llama.cpp)" -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DCMAKE_LINKER_TYPE=MOLD
cmake --build build-gtx1050 --target strata-fourgbvram -j 10
```

**Build tools make rebuilding fast.** The commands above use three: **Ninja** runs the build steps, **ccache** keeps what was
compiled before, and **mold** links. Together, on this project's server (Xeon E5-2640 v4, 10 jobs, mean of 3 runs):

| Building the engine | CMake's defaults | Ninja, ccache and mold | |
|---|---:|---:|---|
| the first time | 401 s | 328 s | 18% less time |
| **again, from an empty build folder** | the same | **2 s** | **ccache has it all** |
| after one new line in `engine.cpp`, the engine's main file | 27 s | 27 s | no gain: compiling that file is nearly all of it |

**3. Take the tokenizer out of the model file:**

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python3 tools/strata_tokenizer.py --gguf /models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --out /models/qwen36
```

**4. Write `strata.json`,** with whole paths. `--threads` is the number of the processor's physical cores:

```json
{
  "exe": "/path/to/2gbVramStrata/build-gtx1050/strata-fourgbvram",
  "args": ["--model", "/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "--dense-type", "q5_k", "--threads", "10",
           "--max-context", "131072"],
  "cwd": "/path/to/2gbVramStrata",
  "tokenizer": "/models/qwen36/tokenizer",
  "model_name": "qwen3.6"
}
```

**For Qwen4,** name the first of its two files, here and in step 3, and keep both in one folder. UD-IQ2_XS needs no
`--dense-type`. For UD-Q4_K_M write `"--dense-type", "q5_k", "--dense-q6-mib", "62"`.

**5. Start the server.** It speaks the OpenAI and the Anthropic API and has a web page at `http://127.0.0.1:8080/`:

```bash
python3 -m serve.server --engine strata --config strata.json --port 8080
```

**6. Check it,** in a second terminal, in the same folder. The quality gate asks 22 questions and checks the answers. It runs a
piece of Python that the model writes:

```bash
. .venv/bin/activate
python3 bench/quality/run.py --model qwen3.6 --port 8080 --out gate.json
```

Expect 22 of 22, or 21: `tool_loop`, a plan of three tool calls, is a near-tie that this file can miss; the command then ends
with exit code 1.

The engine's own tests need the card to themselves, so stop the server first:

```bash
cmake -S . -B build-gtx1050 -DSTRATA_BUILD_TESTS=ON
cmake --build build-gtx1050 -j 10
ctest --test-dir build-gtx1050 -R "^fourgbvram" --timeout 300
```

**Expect 26 of 33 to pass, 6 to be skipped and 1 to fail.** The skipped ones are for other cards or for kernels that are off
here. The one that fails, `fourgbvram_mmq_paths_test_blas`, tests a route through product kernels that this build does not have.
Without `-R` ctest runs all 433 tests of the source tree, 20 minutes on this project's server; a few of those fail here, as they
need more than 2 GB of video memory or another model's file.

For a card with 4 GB or more, or for Windows, take [4gbVramStrata](https://github.com/RandoTeam/4gbVramStrata) and its
ready-made downloads.

## Documentation

| Page | What it holds |
|---|---|
| [docs/BENCH-2GB.md](docs/BENCH-2GB.md) | every measurement on the 2 GB card, what was tried and what failed |
| [docs/PLAN-2GB.md](docs/PLAN-2GB.md) | the plan, what is done and what is open |
| [docs/PLAN-GTX1080.md](docs/PLAN-GTX1080.md) | for the GTX 1080, not started: what to take in from other projects first |
| [bench/2gb/](bench/2gb/README.md) | the scripts and inputs behind the numbers |
| [docs/BENCH-4GB.md](docs/BENCH-4GB.md), [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md) | upstream's measurements, and its users' |
| [docs/INDEX.md](docs/INDEX.md) | upstream's documentation: other models, installation, how the engine works |

## Credits and license

Built on [4gbVramStrata](https://github.com/RandoTeam/4gbVramStrata), which builds on
[Strata](https://github.com/Niko1221/Strata), [PolyStrata](https://github.com/VecSzn/PolyStrata) and
[Basalt](https://github.com/jesdga95/basalt), and uses kernels of [llama.cpp](https://github.com/ggml-org/llama.cpp). To support
the authors of the engine this fork starts from, see [DONATION.md](DONATION.md). [MIT License](LICENSE).
