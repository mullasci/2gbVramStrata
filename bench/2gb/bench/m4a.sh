#!/bin/bash
# m4a.sh - M4's first look: Qwen3.6 UD-Q3_K_M on the GTX 1050 with --dense-type (the engine of the working tree),
# under the governor the box has.  Log m4/log.txt; then m4/DONE.
#   1. build strata-fourgbvram (MMQ) and fourgbvram_logits_dump; bin/strata-fourgbvram.m4a
#   2. does it load: Q3_K_M as the file has it, --dense-type q6_k, q5_k (p2, 128 tokens, once each, VRAM peak)
#   3. suite m4-explore: each variant that loads, p1-p3 drafted and p2 plain, 3 runs; Q2_K_XL with the same binary
#   4. logits of code.ids (1,625 tokens of Python and CUDA): llama.cpp on the CPU for Q3_K_M and Q4_K_M as the files
#      have them (references), the engine for Q3_K_M q6_k / q5_k and Q2_K_XL; KL and top-1 against both references
set -u
W=~/2gbvram; N=$W/m4; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
M2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf; M3=$W/models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf; M4=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
cd "$W/2gbVramStrata" || exit 1
(
    exec 9>"$W/bench.lock"; flock 9
    t0=$(date +%s)
    cmake --build build-sm61-mmq -j20 --target strata-fourgbvram > "$N/build-mmq.log" 2>&1
    say "MMQ engine build exit $? after $(( $(date +%s) - t0 )) s"
    t0=$(date +%s)
    cmake --build build-sm61 -j20 --target fourgbvram_logits_dump > "$N/build-dump.log" 2>&1
    say "logits_dump build exit $? after $(( $(date +%s) - t0 )) s"
    cp build-sm61-mmq/strata-fourgbvram "$W/bin/strata-fourgbvram.m4a"
)
cd "$W" || exit 1
E=$W/bin/strata-fourgbvram.m4a
loads() {   # loads NAME MODEL ARGS...: once, p2, 128 tokens; prints the result line or the error
    local name=$1 model=$2; shift 2
    (
        exec 9>"$W/bench.lock"; flock 9
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 50 > "$N/$name.vram" &
        mon=$!
        "$E" --model "$model" --tokens "$(cat prompts/p2.ids)" --max-new 128 "$@" > "$N/$name.out" 2> "$N/$name.err"
        rc=$?
        kill $mon; wait $mon 2>/dev/null
        say "load $name: exit $rc, peak $(sort -n "$N/$name.vram" | tail -1) MiB; $(grep -E "loaded in|dense|VRAM" "$N/$name.err" | tail -2 | tr '\n' ' ' | cut -c1-300)"
        say "    $(tail -1 "$N/$name.err" | cut -c1-200)"
        return $rc
    )
}
ok_keep=0; ok_q6=0; ok_q5=0
loads q3-keep "$M3" && ok_keep=1
loads q3-q6k "$M3" --dense-type q6_k && ok_q6=1
loads q3-q5k "$M3" --dense-type q5_k && ok_q5=1
say "m4-explore"
EB=bench/ebench.sh
for run in 1 2 3; do
    for p in p1 p2 p3; do
        [ $ok_keep = 1 ] && ENGINE=$E MODEL=$M3 $EB m4-explore "$p/q3" $run prompts/$p.ids --max-new 128
        [ $ok_q6 = 1 ] && ENGINE=$E MODEL=$M3 $EB m4-explore "$p/q3-q6k" $run prompts/$p.ids --max-new 128 --dense-type q6_k
        [ $ok_q5 = 1 ] && ENGINE=$E MODEL=$M3 $EB m4-explore "$p/q3-q5k" $run prompts/$p.ids --max-new 128 --dense-type q5_k
        ENGINE=$E MODEL=$M2 $EB m4-explore "$p/q2" $run prompts/$p.ids --max-new 128
    done
    [ $ok_q6 = 1 ] && ENGINE=$E MODEL=$M3 $EB m4-explore "p2/q3-q6k-nodraft" $run prompts/p2.ids --max-new 128 --dense-type q6_k --no-draft --no-gpu-experts
    [ $ok_q5 = 1 ] && ENGINE=$E MODEL=$M3 $EB m4-explore "p2/q3-q5k-nodraft" $run prompts/p2.ids --max-new 128 --dense-type q5_k --no-draft --no-gpu-experts
    ENGINE=$E MODEL=$M2 $EB m4-explore "p2/q2-nodraft" $run prompts/p2.ids --max-new 128 --no-draft --no-gpu-experts
done >> "$LOG" 2>&1
say "logits"
IDS=$N/code.ids
FIRST=$(cut -d, -f1 "$IDS"); REST=$(cut -d, -f2- "$IDS"); echo "$REST" > "$N/code-rest.ids"
D=$W/2gbVramStrata/build-sm61/fourgbvram_logits_dump
(
    exec 9>"$W/bench.lock"; flock 9
    for m in Q3_K_M Q4_K_M; do
        t0=$(date +%s)
        $N/llref $W/models/Qwen3.6-35B-A3B-UD-$m.gguf --logits "$IDS" "$N/ref-$m.f32" 0 > "$N/ref-$m.log" 2>&1
        say "llama.cpp $m reference exit $? after $(( $(date +%s) - t0 )) s: $(tail -1 "$N/ref-$m.log")"
    done
    dump() {   # dump NAME MODEL ARGS...
        local name=$1 model=$2; shift 2
        mkdir -p "$N/dump-$name"
        t0=$(date +%s)
        $D "$model" --tokens "$FIRST" --decode "@$N/code-rest.ids" --out "$N/dump-$name" --max-context 4096 "$@" \
            > "$N/dump-$name/stdout.txt" 2> "$N/dump-$name/stderr.txt"
        local rc=$?
        cat "$N/dump-$name/prompt_logits.f32" "$N/dump-$name/decode_logits.f32" > "$N/eng-$name.f32" 2>/dev/null
        rm -f "$N/dump-$name/prompt_logits.f32" "$N/dump-$name/decode_logits.f32"
        say "engine $name logits exit $rc after $(( $(date +%s) - t0 )) s"
    }
    [ $ok_q6 = 1 ] && dump q3-q6k "$M3" --dense-type q6_k
    [ $ok_q5 = 1 ] && dump q3-q5k "$M3" --dense-type q5_k
    dump q2 "$M2"
)
NV=248320
for ref in Q3_K_M Q4_K_M; do
    for t in q3-q6k q3-q5k q2; do
        [ -f "$N/eng-$t.f32" ] && say "KL vs llama.cpp $ref, engine $t: $($N/klcmp "$N/ref-$ref.f32" "$N/eng-$t.f32" "$IDS" $NV)"
    done
done
say "KL llama.cpp Q4_K_M vs Q3_K_M: $($N/klcmp "$N/ref-Q4_K_M.f32" "$N/ref-Q3_K_M.f32" "$IDS" $NV)"
rm -f "$N"/eng-*.f32
say "done"
touch "$N/DONE"
