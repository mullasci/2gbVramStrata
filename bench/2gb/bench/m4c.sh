#!/bin/bash
# m4c.sh - after m4b.sh: fourgbvram_logits_dump with the small card's settings (o.small_card), the engine's logits of
# code.ids for Q3_K_M q5_k and Q2_K_XL, KL against the llama.cpp references; then whether Q4_K_M q5_k loads, and if
# it does, p1-p3 drafted 3 runs.  Log m4/log.txt; then m4/DONE_C.
set -u
W=~/2gbvram; N=$W/m4; LOG=$N/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
until [ -f "$N/DONE_B" ]; do sleep 30; done
rm -f "$N/DONE_C"
M2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf; M3=$W/models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf; M4=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
cd "$W/2gbVramStrata" || exit 1
D=$W/2gbVramStrata/build-sm61/fourgbvram_logits_dump
FIRST=$(cut -d, -f1 "$N/code.ids")
dump() {   # dump NAME MODEL ARGS...
    local name=$1 model=$2; shift 2
    mkdir -p "$N/dump-$name"
    local t0=$(date +%s)
    $D "$model" --tokens "$FIRST" --decode "@$N/code-rest.ids" --out "$N/dump-$name" --max-context 4096 "$@" \
        > "$N/dump-$name/stdout.txt" 2> "$N/dump-$name/stderr.txt"
    local rc=$?
    cat "$N/dump-$name/prompt_logits.f32" "$N/dump-$name/decode_logits.f32" > "$N/eng-$name.f32" 2>/dev/null
    rm -f "$N/dump-$name/prompt_logits.f32" "$N/dump-$name/decode_logits.f32"
    say "engine $name logits exit $rc after $(( $(date +%s) - t0 )) s; $(grep -m1 "loaded:" "$N/dump-$name/stderr.txt")"
}
(
    exec 9>"$W/bench.lock"; flock 9
    t0=$(date +%s)
    cmake --build build-sm61 -j20 --target fourgbvram_logits_dump > "$N/build-dump2.log" 2>&1
    say "logits_dump build exit $? after $(( $(date +%s) - t0 )) s"
    dump q3-q5k "$M3" --dense-type q5_k
    dump q2 "$M2"
)
NV=248320
for ref in Q3_K_M Q4_K_M; do
    for t in q3-q5k q2; do
        [ -s "$N/eng-$t.f32" ] && say "KL vs llama.cpp $ref, engine $t: $($N/klcmp "$N/ref-$ref.f32" "$N/eng-$t.f32" "$N/code.ids" $NV)"
    done
done
say "KL engine Q2_K_XL vs engine Q3_K_M q5_k: $($N/klcmp "$N/eng-q3-q5k.f32" "$N/eng-q2.f32" "$N/code.ids" $NV)"
rm -f "$N"/eng-*.f32
cd "$W" || exit 1
E=$W/bin/strata-fourgbvram.m4a
(
    exec 9>"$W/bench.lock"; flock 9
    "$E" --model "$M4" --tokens "$(cat prompts/p2.ids)" --max-new 128 --dense-type q5_k > "$N/q4-q5k.out" 2> "$N/q4-q5k.err"
    say "load q4km-q5k: exit $?; $(grep -E "loaded in|unpacked" "$N/q4-q5k.err" | tr '\n' ' ' | cut -c1-200); $(tail -1 "$N/q4-q5k.err" | cut -c1-170)"
)
if grep -q "generated" "$N/q4-q5k.err"; then
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$E MODEL=$M4 bench/ebench.sh m4-explore "$p/q4km-q5k" $run prompts/$p.ids --max-new 128 --dense-type q5_k
        done
    done >> "$LOG" 2>&1
fi
say "m4c done"
touch "$N/DONE_C"
