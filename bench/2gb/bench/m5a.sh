#!/bin/bash
# m5a.sh - M5's reference: llama.cpp (3cf0325, CPU only) on Qwen4-35B-A3B UD-IQ2_XS, greedy.
#   1. q4split.py: the two Unsloth shards as one GGUF in the layout this llama.cpp loads (models/Qwen4-...-llama.gguf)
#   2. llgen (llama.cpp's greedy loop); the chat prompts p1-p3 in Qwen4's template with thinking off
#   3. 128 greedy tokens for each, with the logits of each step (m5/ref-pN.ids, m5/ref-pN.f32)
# Not a timed run: it shares the CPU with whatever else runs, and leaves the card alone (CUDA_VISIBLE_DEVICES="").
# Log m5/log.txt; then m5/DONE_A.
set -u
W=~/2gbvram; N=$W/m5; LOG=$N/log.txt; LL=$W/llama.cpp
mkdir -p "$N"; rm -f "$N/DONE_A"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
Q=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf
if [ ! -s "$Q" ]; then
    t0=$(date +%s)
    nice -n 10 ionice -c 3 python3 $W/bench/q4split.py $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
        $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf "$Q" > "$N/split.log" 2>&1
    say "split exit $? after $(( $(date +%s) - t0 )) s: $(tail -1 "$N/split.log")"
fi
g++ -O2 -std=c++17 $W/bench/llgen.cpp -I $LL/include -I $LL/ggml/include -L $LL/build-sm61/bin -lllama -lggml \
    -lggml-base -Wl,-rpath,$LL/build-sm61/bin -o "$N/llgen" > "$N/llgen-build.log" 2>&1
say "llgen build exit $?"
export CUDA_VISIBLE_DEVICES=""
for p in p1 p2 p3; do
    python3 - "$W/prompts/$p.txt" "$N/$p.txt" <<'EOF'
import sys
s = open(sys.argv[1]).read()
q = s.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
open(sys.argv[2], "w").write("<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think></think>")
EOF
    "$N/llgen" "$Q" --tokenize "$N/$p.txt" > "$N/$p.ids" 2> "$N/$p.tok.err"
    say "$p: $(tr ',' '\n' < "$N/$p.ids" | wc -l) tokens: $(cat "$N/$p.ids")"
    t0=$(date +%s)
    nice -n 5 "$N/llgen" "$Q" --gen "$N/$p.ids" 128 "$N/ref-$p.f32" > "$N/ref-$p.ids" 2> "$N/ref-$p.err"
    say "$p: llama.cpp 128 tokens, exit $? after $(( $(date +%s) - t0 )) s: $(cut -c1-200 "$N/ref-$p.ids")"
done
PYTHONPATH=$W/pylib:$W/2gbVramStrata/tools python3 - "$N" <<'EOF' >> "$LOG" 2>&1
import os
import sys, strata_tokenizer as ST
t = ST.Tokenizer.from_gguf(os.path.expanduser("~/2gbvram/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"))
for p in ("p1", "p2", "p3"):
    ids = [int(x) for x in open(f"{sys.argv[1]}/ref-{p}.ids").read().split(",")]
    print(f"--- {p}: {t.decode(ids)!r}")
EOF
touch "$N/DONE_A"
