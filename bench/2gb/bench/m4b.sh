#!/bin/bash
# m4b.sh - after m4a.sh: Q3_K_M --dense-type q6_k with smaller prompt batches (q6_k missed 132 MiB at batches of 384),
# the long prompt with Q3_K_M q5_k and Q2_K_XL, and q6_k's logits if it loads.  Log m4/log.txt; then m4/DONE_B.
set -u
W=~/2gbvram; N=$W/m4; LOG=$N/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
until [ -f "$N/DONE" ]; do sleep 30; done
rm -f "$N/DONE_B"
M2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf; M3=$W/models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf
E=$W/bin/strata-fourgbvram.m4a
cd "$W" || exit 1
pb=0
for b in 256 192 128; do
    (
        exec 9>"$W/bench.lock"; flock 9
        "$E" --model "$M3" --tokens "$(cat prompts/p2.ids)" --max-new 128 --dense-type q6_k --prompt-batch $b \
            > "$N/q3-q6k-pb$b.out" 2> "$N/q3-q6k-pb$b.err"
    )
    rc=$?
    say "load q3-q6k --prompt-batch $b: exit $rc; $(tail -1 "$N/q3-q6k-pb$b.err" | cut -c1-160)"
    if [ $rc -eq 0 ]; then pb=$b; break; fi
done
EB=bench/ebench.sh
for run in 1 2 3; do
    if [ $pb -gt 0 ]; then
        for p in p1 p2 p3; do
            ENGINE=$E MODEL=$M3 $EB m4-explore "$p/q3-q6k-pb$pb" $run prompts/$p.ids --max-new 128 --dense-type q6_k --prompt-batch $pb
        done
        ENGINE=$E MODEL=$M3 $EB m4-explore "p2/q3-q5k-pb$pb" $run prompts/p2.ids --max-new 128 --dense-type q5_k --prompt-batch $pb
    fi
    ENGINE=$E MODEL=$M3 $EB m4-explore "plong/q3-q5k" $run prompts/plong.ids --max-new 64 --dense-type q5_k
    ENGINE=$E MODEL=$M2 $EB m4-explore "plong/q2" $run prompts/plong.ids --max-new 64
done >> "$LOG" 2>&1
if [ $pb -gt 0 ]; then
    FIRST=$(cut -d, -f1 "$N/code.ids")
    D=$W/2gbVramStrata/build-sm61/fourgbvram_logits_dump
    (
        exec 9>"$W/bench.lock"; flock 9
        mkdir -p "$N/dump-q3-q6k"
        $D "$M3" --tokens "$FIRST" --decode "@$N/code-rest.ids" --out "$N/dump-q3-q6k" --max-context 4096 --dense-type q6_k \
            --prompt-batch $pb > "$N/dump-q3-q6k/stdout.txt" 2> "$N/dump-q3-q6k/stderr.txt"
        say "engine q3-q6k logits exit $?"
        cat "$N/dump-q3-q6k/prompt_logits.f32" "$N/dump-q3-q6k/decode_logits.f32" > "$N/eng-q3-q6k.f32" 2>/dev/null
        rm -f "$N/dump-q3-q6k/prompt_logits.f32" "$N/dump-q3-q6k/decode_logits.f32"
    )
    for ref in Q3_K_M Q4_K_M; do
        say "KL vs llama.cpp $ref, engine q3-q6k: $($N/klcmp "$N/ref-$ref.f32" "$N/eng-q3-q6k.f32" "$N/code.ids" 248320)"
    done
    rm -f "$N/eng-q3-q6k.f32"
fi
say "m4b done"
touch "$N/DONE_B"
