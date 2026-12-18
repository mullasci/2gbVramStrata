#!/bin/bash
# m4f2.sh - m4f.sh's part B for the chunks it had not done, in an order that loads each model file once a chunk: the
# engine's variants of a file, then llama.cpp on the same file (m4f.sh read the three files up to eight times a chunk,
# more than the page cache holds beside them, so most of its time went to the disk).  Appends to m4f/kl.tsv; then
# m4f/DONE.
set -u
W=~/2gbvram; N=$W/m4f; LOG=$N/log.txt; R=$W/2gbVramStrata
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
CPU=/sys/devices/system/cpu/cpu0
guard() { [ "$(cat $CPU/cpufreq/scaling_governor)" = performance ] && [ "$(cat $CPU/power/energy_perf_bias)" = 0 ] || { say "STOP: governor or bias changed"; exit 1; }; }
Q6="--dense-type q6_k --head-rows 131072"; Q5="--dense-type q5_k"
LL=$W/m4/llref; KL=$W/m4/klcmp; D=$R/build-sm61/fourgbvram_logits_dump; C=$N/corpus
M() { echo $W/models/Qwen3.6-35B-A3B-UD-$1.gguf; }
dump() {   # dump CHUNK VARIANT FILE ARGS...
    local k=$1 v=$2 f=$3; shift 3
    local o=$N/dump-$v t0=$(date +%s); rm -rf "$o"; mkdir -p "$o"
    $D "$(M $f)" --tokens "$(cut -d, -f1 "$C/$k.ids")" --decode "@$C/$k-rest.ids" --out "$o" --max-context 4096 "$@" \
        > "$o/stdout.txt" 2> "$o/stderr.txt"
    local rc=$?
    cat "$o/prompt_logits.f32" "$o/decode_logits.f32" > "$N/eng-$v.f32" 2>/dev/null; rm -f "$o"/*.f32
    say "$k: engine $v exit $rc after $(( $(date +%s) - t0 )) s"
}
ref() {   # ref CHUNK FILE OUT
    local t0=$(date +%s)
    $LL "$(M $2)" --logits "$C/$1.ids" "$3" 0 > "$N/ref-$1-$2.log" 2>&1
    say "$1: llama.cpp $2 reference exit $? after $(( $(date +%s) - t0 )) s"
}
cmp() {   # cmp CHUNK REF.f32 TEST.f32 VARIANT REFNAME
    local s; s=$($KL "$2" "$3" "$C/$1.ids" 248320)
    printf "%s\t%s\t%s\t%s\t%s\n" "$1" "$(cat "$C/$1.n")" "$4" "$5" "$s" >> "$N/kl.tsv"
    say "$1: $4 vs llama.cpp $5: $s"
}
cd "$W" || exit 1
say "B (m4f2): the chunks left, a model file at a time"
for k in "$@"; do
    guard
    (
        exec 9>"$W/bench.lock"; flock 9
        $LL "$(M Q4_K_M)" --tokenize "$C/$k.txt" 2>/dev/null | python3 -c "
import sys; ids=[x for x in sys.stdin.read().replace(',', ' ').split() if x.strip()][:2000]
open('$C/$k.ids','w').write(','.join(ids)); open('$C/$k-rest.ids','w').write(','.join(ids[1:])); print(len(ids))" > "$C/$k.n"
        dump $k q4km-q5k Q4_K_M $Q5; dump $k q4km-q6k Q4_K_M $Q6; ref $k Q4_K_M "$N/ref-q4.f32"
        cmp $k "$N/ref-q4.f32" "$N/eng-q4km-q5k.f32" q4km-q5k Q4_K_M
        cmp $k "$N/ref-q4.f32" "$N/eng-q4km-q6k.f32" q4km-q6k Q4_K_M
        rm -f "$N/eng-q4km-q5k.f32" "$N/eng-q4km-q6k.f32"
        dump $k q3km-q5k Q3_K_M $Q5; dump $k q3km-q6k Q3_K_M $Q6; ref $k Q3_K_M "$N/ref.f32"
        for v in q3km-q5k q3km-q6k; do cmp $k "$N/ref-q4.f32" "$N/eng-$v.f32" $v Q4_K_M; cmp $k "$N/ref.f32" "$N/eng-$v.f32" $v Q3_K_M; done
        cmp $k "$N/ref-q4.f32" "$N/ref.f32" llama.cpp-Q3_K_M Q4_K_M
        rm -f "$N"/eng-q3km-*.f32
        dump $k q2kxl Q2_K_XL; ref $k Q2_K_XL "$N/ref.f32"
        cmp $k "$N/ref-q4.f32" "$N/eng-q2kxl.f32" q2kxl Q4_K_M; cmp $k "$N/ref.f32" "$N/eng-q2kxl.f32" q2kxl Q2_K_XL
        cmp $k "$N/ref-q4.f32" "$N/ref.f32" llama.cpp-Q2_K_XL Q4_K_M
        rm -f "$N"/eng-*.f32 "$N/ref.f32" "$N/ref-q4.f32"
    )
done
say "B done"
touch "$N/DONE"
