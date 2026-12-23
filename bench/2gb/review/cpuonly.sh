#!/bin/bash
# llama.cpp with the card hidden: what the CPU does alone.  Qwen3.6 UD-Q2_K_XL, one process of three repetitions.
W=~/2gbvram; B=$W/llama.cpp/build-sm61/bin; cd $W/review || exit 1
exec 9<>$W/bench.lock; flock 9
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH=$B $B/llama-bench -m $W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf -ngl 0 -t 10 -p 512 -n 64 -r 3 -fa on -o md 2> cpuonly.err
echo "exit $? $(date +%T)"
