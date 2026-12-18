#!/bin/bash
# m3bench.sh - fourgbvram_expert_dot_bench three times, each its own process under the box's lock: the engine's one-row kernels
# (ggml's) against the unpacked rows', IQ2_XS gate/up and IQ3_XXS down of layers 4-7, 1 and 10 threads, 3 s each.
# Logs: m3iq/bench-rN.txt; then m3iq/BENCH-DONE.
W=~/2gbvram; N=$W/m3iq
mkdir -p "$N"; rm -f "$N/BENCH-DONE"
for r in 1 2 3; do
    flock "$W/bench.lock" "$W/iq/build-mmq/fourgbvram_expert_dot_bench" "$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf" \
        --layers 4-7 --threads 1,10 --seconds 3 --check 16 > "$N/bench-r$r.txt" 2>&1
done
touch "$N/BENCH-DONE"
