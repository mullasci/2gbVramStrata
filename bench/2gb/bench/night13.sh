#!/bin/bash
# night13.sh - M3 continued, the card's side, as it will be committed: build (the MMQ engine, Strata's own engine and the
# kernel tests), run the tests and the Pascal products' bench, then the suites of night12.sh again with the final
# binary (bin/strata-fourgbvram.m3c) as m3-card-final and m3-card-final-planner.  Log: night13/log.txt; then DONE.
set -u
W=~/2gbvram; N=$W/night13; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W/2gbVramStrata" || exit 1
(
    exec 9>"$W/bench.lock"; flock 9
    t0=$(date +%s)
    cmake --build build-sm61-mmq -j20 --target strata-fourgbvram > "$N/build-mmq.log" 2>&1
    say "MMQ engine build exit $? after $(( $(date +%s) - t0 )) s"
    t0=$(date +%s)
    cmake --build build-sm61 -j20 --target strata-fourgbvram pascal_mmvq_parity mmvq_il_parity mmvq_multi_parity \
        quant_selftest fourgbvram_cpu_x4_test fourgbvram_workers_test > "$N/build-own.log" 2>&1
    say "own engine and tests build exit $? after $(( $(date +%s) - t0 )) s"
    cuobjdump --dump-resource-usage build-sm61/CMakeFiles/strata_kernels.dir/src/kernels/cuda/native_mmvq.cu.o 2>/dev/null |
        grep -A1 "pmv" | grep -E "Function|REG" | paste - - |
        sed -E "s/^.*pmv([0-9]k[0-9]*[^ ]*)EEEv.*REG:([0-9]+).*LOCAL:([0-9]+).*/\1 reg \2 local \3/" >> "$LOG"
    for t in pascal_mmvq_parity mmvq_multi_parity mmvq_il_parity quant_selftest fourgbvram_cpu_x4_test fourgbvram_workers_test; do
        timeout 900 ./build-sm61/$t > "$N/test-$t.log" 2>&1
        say "test $t exit $? ($(tail -1 "$N/test-$t.log"))"
    done
    ./build-sm61/pascal_mmvq_parity --bench > "$N/bench.log" 2>&1
    say "bench exit $?"
    cat "$N/bench.log" >> "$LOG"
)
cp build-sm61-mmq/strata-fourgbvram "$W/bin/strata-fourgbvram.m3c"
cd "$W" || exit 1
E=bench/ebench.sh
export ENGINE=$W/bin/strata-fourgbvram.m3c
say "m3-card-final (engine $ENGINE)"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        $E m3-card-final "$p/pascal" $run prompts/$p.ids --max-new 128
        $E m3-card-final "$p/pascal-nodraft" $run prompts/$p.ids --max-new 128 --no-draft --no-gpu-experts
        STRATA_PASCAL_MMVQ=0 $E m3-card-final "$p/exact" $run prompts/$p.ids --max-new 128
    done
    $E m3-card-final "plong/pascal" $run prompts/plong.ids --max-new 64
done >> "$LOG" 2>&1
say "m3-card-final-planner"
P="--max-new 128 --no-draft --no-gpu-experts"
for run in 1 2 3; do
    STRATA_CPU_PROF=1 $E m3-card-final-planner "p2/plain" $run prompts/p2.ids $P
    STRATA_CPU_PROF=1 STRATA_CPU_UNPACK=0 $E m3-card-final-planner "p2/plain-nounpack" $run prompts/p2.ids $P
    STRATA_CPU_PROF=1 $E m3-card-final-planner "p2/plain-t5" $run prompts/p2.ids $P --threads 5
    STRATA_CPU_PROF=1 STRATA_CPU_UNPACK=0 $E m3-card-final-planner "p2/plain-t5-nounpack" $run prompts/p2.ids $P --threads 5
done >> "$LOG" 2>&1
say "done"
touch "$N/DONE"
