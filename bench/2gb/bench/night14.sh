#!/bin/bash
# night14.sh - section 13, the card's side continued, under the governor the box has (performance since 22:40):
#   1. builds with ccache and mold (both build directories reconfigured for them; a full build, timed), dropping mold if
#      a link fails with it; then a rebuild after touching engine.cpp, timed
#   2. the tests, both benches three times, the cores' clock (proto/ghz)
#   3. nvprof of p2 drafted with the final binary (bin/strata-fourgbvram.c2f)
#   4. suites m3-card2 (c2f with its controls and section 12's m3c beside it) and m3-card2-planner
# Log: night14/log.txt; then DONE.
set -u
W=~/2gbvram; N=$W/night14; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
clock() { say "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor); $($W/proto/ghz 1 2); $($W/proto/ghz 5 2); $($W/proto/ghz 10 2)"; }
cd "$W/2gbVramStrata" || exit 1
(
    exec 9>"$W/bench.lock"; flock 9
    clock
    ccache -z > /dev/null
    # mold: a CUDA-only target first (nvcc links it); if its link fails, both directories go back to the default linker
    t0=$(date +%s)
    cmake --build build-sm61 -j20 --target fourgbvram_pascal_launches_test > "$N/build-probe.log" 2>&1
    rc=$?
    say "probe build (fourgbvram_pascal_launches_test, mold) exit $rc after $(( $(date +%s) - t0 )) s"
    if [ $rc -ne 0 ]; then
        tail -20 "$N/build-probe.log" >> "$LOG"
        for d in build-sm61 build-sm61-mmq; do
            cmake -S . -B $d -UCMAKE_LINKER_TYPE -DCMAKE_LINKER_TYPE= > "$N/cmake-nomold-$d.log" 2>&1
            say "$d reconfigured without mold: exit $?"
        done
    fi
    t0=$(date +%s)
    cmake --build build-sm61 -j20 --target strata-fourgbvram pascal_mmvq_parity fourgbvram_pascal_launches_test \
        mmvq_il_parity mmvq_multi_parity quant_selftest fourgbvram_cpu_x4_test fourgbvram_workers_test > "$N/build-own.log" 2>&1
    say "own engine and tests build exit $? after $(( $(date +%s) - t0 )) s"
    ccache -s > "$N/ccache-1.txt" 2>&1
    t0=$(date +%s)
    cmake --build build-sm61-mmq -j20 --target strata-fourgbvram > "$N/build-mmq.log" 2>&1
    say "MMQ engine build exit $? after $(( $(date +%s) - t0 )) s"
    ccache -s > "$N/ccache-2.txt" 2>&1
    touch src/fourgbvram/engine.cpp
    t0=$(date +%s)
    cmake --build build-sm61-mmq -j20 --target strata-fourgbvram > "$N/build-touch.log" 2>&1
    say "MMQ engine rebuild after touching engine.cpp exit $? after $(( $(date +%s) - t0 )) s"
    ccache -s > "$N/ccache-3.txt" 2>&1
    grep -E "Hits|Misses|Cache size" "$N/ccache-3.txt" >> "$LOG"
    grep -m1 -o "mold[^ ]*" build-sm61-mmq/build.ninja >> "$LOG" 2>/dev/null || say "no mold in build.ninja"
    cuobjdump --dump-resource-usage build-sm61/CMakeCache.txt > /dev/null 2>&1
    for t in pascal_mmvq_parity fourgbvram_pascal_launches_test mmvq_multi_parity mmvq_il_parity quant_selftest \
             fourgbvram_cpu_x4_test fourgbvram_workers_test; do
        timeout 900 ./build-sm61/$t > "$N/test-$t.log" 2>&1
        say "test $t exit $? ($(tail -1 "$N/test-$t.log"))"
    done
    for r in 1 2 3; do
        ./build-sm61/pascal_mmvq_parity --bench > "$N/bench-mmvq-r$r.log" 2>&1
        ./build-sm61/fourgbvram_pascal_launches_test --bench > "$N/bench-launches-r$r.log" 2>&1
        say "benches run $r done"
    done
    cp build-sm61-mmq/strata-fourgbvram "$W/bin/strata-fourgbvram.c2f"
    clock
)
cd "$W" || exit 1
# the profile (c2prof.sh's, into night14/)
(
    exec 9>"$W/bench.lock"; flock 9
    M=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
    nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file "$N/trace-draft.csv" \
        "$W/bin/strata-fourgbvram.c2f" --model "$M" --tokens "$(cat prompts/p2.ids)" --max-new 64 > "$N/prof.out" 2> "$N/prof.err"
    TPS=$(grep -o "generated 64 tokens [0-9.]*" "$N/prof.err" | awk '{print $4}')
    SPAN=$(python3 -c "print(round(64 / $TPS * 0.95, 3))")
    { tail -1 "$N/prof.err"; echo "span $SPAN s"; python3 bench/trace_an.py "$N/trace-draft.csv" $SPAN 64; python3 bench/kshape.py "$N/trace-draft.csv" $SPAN; } > "$N/prof.txt" 2>&1
    say "profile done: $(sed -n 3,4p "$N/prof.txt" | tr '\n' ' ')"
)
E=bench/ebench.sh
C2=$W/bin/strata-fourgbvram.c2f; M3C=$W/bin/strata-fourgbvram.m3c
say "m3-card2 (c2f and m3c)"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        ENGINE=$C2 $E m3-card2 "$p/c2" $run prompts/$p.ids --max-new 128
        ENGINE=$C2 $E m3-card2 "$p/c2-nodraft" $run prompts/$p.ids --max-new 128 --no-draft --no-gpu-experts
        ENGINE=$C2 STRATA_PASCAL_LAUNCHES=0 $E m3-card2 "$p/c2-nolaunch" $run prompts/$p.ids --max-new 128
        ENGINE=$M3C $E m3-card2 "$p/m3c" $run prompts/$p.ids --max-new 128
    done
    ENGINE=$C2 $E m3-card2 "plong/c2" $run prompts/plong.ids --max-new 64
    ENGINE=$M3C $E m3-card2 "plong/m3c" $run prompts/plong.ids --max-new 64
done >> "$LOG" 2>&1
say "m3-card2-planner"
P="--max-new 128 --no-draft --no-gpu-experts"
for run in 1 2 3; do
    ENGINE=$C2 STRATA_CPU_PROF=1 $E m3-card2-planner "p2/plain" $run prompts/p2.ids $P
    ENGINE=$C2 STRATA_CPU_PROF=1 STRATA_CPU_UNPACK=0 $E m3-card2-planner "p2/plain-nounpack" $run prompts/p2.ids $P
    ENGINE=$C2 STRATA_CPU_PROF=1 $E m3-card2-planner "p2/plain-t5" $run prompts/p2.ids $P --threads 5
    ENGINE=$C2 STRATA_CPU_PROF=1 STRATA_CPU_UNPACK=0 $E m3-card2-planner "p2/plain-t5-nounpack" $run prompts/p2.ids $P --threads 5
    ENGINE=$M3C STRATA_CPU_PROF=1 $E m3-card2-planner "p2/plain-m3c" $run prompts/p2.ids $P
done >> "$LOG" 2>&1
( exec 9>"$W/bench.lock"; flock 9; clock )
say "done"
touch "$N/DONE"
