#!/bin/bash
# q6probe.sh - Qwen3.6 UD-Q3_K_M and UD-Q4_K_M with --dense-type q6_k: which --head-rows fit, with the card's own
# settings otherwise (p2, 32 tokens).  Output m4f/probe-*.{err,out,vram}.
W=~/2gbvram; N=$W/m4f; mkdir -p "$N"
E=$W/bin/strata-fourgbvram.way-fix
cd "$W" || exit 1
exec 9>"$W/bench.lock"; flock 9
for m in Q4_K_M Q3_K_M; do
    M=$W/models/Qwen3.6-35B-A3B-UD-$m.gguf
    for h in 0 196608 163840 131072 98304; do
        tag=probe-$m-h$h; args="--dense-type q6_k"; [ $h -gt 0 ] && args="$args --head-rows $h"
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 50 > "$N/$tag.vram" & mon=$!
        idle=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        "$E" --model "$M" --tokens "$(cat prompts/p2.ids)" --max-new 32 $args > "$N/$tag.out" 2> "$N/$tag.err"; rc=$?
        kill $mon; wait $mon 2>/dev/null
        peak=$(sort -n "$N/$tag.vram" | tail -1)
        echo "$tag: exit $rc, peak $((peak - idle)) MiB over idle; $(grep -E "^prompt |no VRAM|out of memory|free" "$N/$tag.err" | tail -2 | tr '\n' ' ' | cut -c1-260)"
    done
done
