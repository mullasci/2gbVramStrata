#!/bin/bash
# cpuonly-q4.sh - llama.cpp with the card hidden, as cpuonly.sh, with Qwen4 UD-IQ2_XS (in one file, with the names llama.cpp reads): 3 processes
W=~/2gbvram; B=$W/llama.cpp/build-sm61/bin; M=/mnt/AI-models/2gbvram/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf; cd $W/review || exit 1
exec 9<>$W/bench.lock; flock 9
export CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH=$B; cat $M > /dev/null
$B/llama-bench -m $M -ngl 0 -t 10 -p 64 -n 8 -r 1 -fa on -o json > /dev/null 2> cpuonly-q4.err   # one to warm up
for r in 1 2 3; do $B/llama-bench -m $M -ngl 0 -t 10 -p 512,4096 -n 64 -r 1 -fa on -o json > cpuonly-q4.r$r.json 2>> cpuonly-q4.err
    echo "run $r: exit $? $(date +%T) $(python3 -c "import json; print(*('%s%d %.2f' % ('pp' if d['n_prompt'] else 'tg', d['n_prompt'] or d['n_gen'], d['avg_ts']) for d in json.load(open('cpuonly-q4.r$r.json'))))")"; done
