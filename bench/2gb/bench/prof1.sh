#!/bin/bash
# prof1.sh - the card side of decode: nvprof GPU trace of p2 (draft, 64 tokens) and of plain decoding (no draft,
# every expert on the CPU, 64 tokens), the MMQ build, no settings flag.  Out: m4c/; then m4c/DONE1.
set -u
W=~/2gbvram; N=$W/m4c
cd "$W" || exit 1
exec 9>"$W/bench.lock"; flock 9
E=$W/2gbVramStrata/build-sm61-mmq/strata-fourgbvram
M=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
rm -f "$N/DONE1"
nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file "$N/trace-draft.csv" \
  "$E" --model "$M" --tokens "$(cat prompts/p2.ids)" --max-new 64 > "$N/draft.out" 2> "$N/draft.err"
nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file "$N/trace-plain.csv" \
  "$E" --model "$M" --tokens "$(cat prompts/p2.ids)" --max-new 64 --no-draft --no-gpu-experts > "$N/plain.out" 2> "$N/plain.err"
touch "$N/DONE1"
