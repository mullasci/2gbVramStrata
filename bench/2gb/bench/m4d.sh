#!/bin/bash
# m4d.sh - after m4c.sh: Qwen3.6 UD-Q4_K_M with --dense-type q5_k further: p2 plain decoding and the long prompt, 3 runs
# each, and its logits of code.ids against the llama.cpp references.  Log m4/log.txt; then m4/DONE_D.
set -u
W=~/2gbvram; N=$W/m4; LOG=$N/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
until [ -f "$N/DONE_C" ]; do sleep 30; done
rm -f "$N/DONE_D"
M4=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
E=$W/bin/strata-fourgbvram.m4a
cd "$W" || exit 1
for run in 1 2 3; do
    ENGINE=$E MODEL=$M4 bench/ebench.sh m4-explore "p2/q4km-q5k-nodraft" $run prompts/p2.ids --max-new 128 --dense-type q5_k --no-draft --no-gpu-experts
    ENGINE=$E MODEL=$M4 bench/ebench.sh m4-explore "plong/q4km-q5k" $run prompts/plong.ids --max-new 64 --dense-type q5_k
done >> "$LOG" 2>&1
D=$W/2gbVramStrata/build-sm61/fourgbvram_logits_dump
FIRST=$(cut -d, -f1 "$N/code.ids")
(
    exec 9>"$W/bench.lock"; flock 9
    mkdir -p "$N/dump-q4km-q5k"
    t0=$(date +%s)
    $D "$M4" --tokens "$FIRST" --decode "@$N/code-rest.ids" --out "$N/dump-q4km-q5k" --max-context 4096 --dense-type q5_k \
        > "$N/dump-q4km-q5k/stdout.txt" 2> "$N/dump-q4km-q5k/stderr.txt"
    say "engine q4km-q5k logits exit $? after $(( $(date +%s) - t0 )) s"
    cat "$N/dump-q4km-q5k/prompt_logits.f32" "$N/dump-q4km-q5k/decode_logits.f32" > "$N/eng-q4km-q5k.f32" 2>/dev/null
    rm -f "$N/dump-q4km-q5k/prompt_logits.f32" "$N/dump-q4km-q5k/decode_logits.f32"
)
for ref in Q3_K_M Q4_K_M; do
    say "KL vs llama.cpp $ref, engine q4km-q5k: $($N/klcmp "$N/ref-$ref.f32" "$N/eng-q4km-q5k.f32" "$N/code.ids" 248320)"
done
rm -f "$N/eng-q4km-q5k.f32"
say "m4d done"
touch "$N/DONE_D"
