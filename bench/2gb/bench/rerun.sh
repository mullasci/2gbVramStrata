#!/bin/bash
# rerun.sh - every performance suite of docs/BENCH-2GB.md again, in the iLO's OS Control Mode with energy_perf_bias 0
# and the performance governor (17 December 2026), into the fresh results/ (the earlier runs are in
# results/archive/2026-12-16-dynamic-power-savings/).  Each suite under its own name, with its own tests, flags, rounds
# and binary (the ones its driver ran: bin/strata-fourgbvram.m0, .reserve-floor, .m1-first, .m1, .m2, .m2-own, .m3,
# .m4c-a, .m3c, .c2f, .m4a, iq/bin/*, and the committed .0070426), grouped by model so that the file cache keeps each
# model's file: Qwen3.6 UD-Q2_K_XL's suites (llama.cpp's too), then M4's pairs, then Qwen4, the micro-benchmarks and the
# quality gate.  A warm-up run (suite warmup) before each model.  Stops if the governor or the bias changes (a reboot).
# Not run again: the loads that did not fit (UD-Q3_K_M as the file has it and with q6_k; Qwen4 with 131,072 head rows
# and batches of 384), VRAM facts the clock does not change.  Log: rerun/log.txt; then rerun/DONE (or STOPPED).
set -u
W=~/2gbvram; N=$W/rerun; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE" "$N/STOPPED"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
CPU=/sys/devices/system/cpu/cpu0
guard() {
    local gov epb
    gov=$(cat $CPU/cpufreq/scaling_governor); epb=$(cat $CPU/power/energy_perf_bias)
    if [ "$gov" != performance ] || [ "$epb" != 0 ]; then
        say "STOP: governor $gov, energy_perf_bias $epb (the setting the reruns need is lost: a reboot?)"
        touch "$N/STOPPED"
        exit 1
    fi
}
clocks() {
    (
        exec 9>"$W/bench.lock"; flock 9
        for n in 1 10; do
            proto/ghz2 $n 6 > /dev/null & sleep 3
            say "clock, $n busy: $(awk -v n=$n '/^processor/{p=$3} /MHz/{ if (p < n) {s+=$4; c++} } END {printf "%.0f MHz", s/c}' /proc/cpuinfo) (kernel)"
            wait
        done
    )
}
stage() { guard; say "$*"; }
# host_bw at t threads, the line for t (it also measures 1, 2 and 4), stored as the threads suites' rows are
hostbw() {
    local suite=$1 run=$2 t=$3 line gbs
    line=$(flock "$W/bench.lock" env OMP_NUM_THREADS=$t ./host_bw 4 | awk -v t=$t '$1 == "threads" && $2 == t' | tail -1)
    gbs=$(echo "$line" | awk '{print $3}')
    printf '{"time": "%s", "suite": "%s", "tool": "host_bw", "test": "read 4 GiB (GB/s)", "run": %d, "exit": 0, "tps": %s, "threads": %d, "governor": "%s", "args": "OMP_NUM_THREADS=%d ./host_bw 4", "line": "%s"}\n' \
        "$(date "+%F %T")" "$suite" $run "${gbs:-null}" $t "$(cat $CPU/cpufreq/scaling_governor)" $t "$line" \
        | python3 bench/record.py
    echo "host_bw $suite $t threads run $run: $line"
}
L=bench/lbench.sh; E=bench/ebench.sh; B=$W/bin
M2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf; M3=$W/models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf
M4=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; QW4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
ENG="--max-context 4096 --prompt-batch 16 --stage-mib 32 --kv q8_0"
DRAFT="$ENG --window 2"
NODRAFT="$ENG --no-draft --window 1"
DRAFT64="--max-context 4096 --prompt-batch 64 --stage-mib 32 --kv q8_0 --window 2"
P="--max-new 128 --no-draft --no-gpu-experts"
clocks

# ---- Qwen3.6 UD-Q2_K_XL: llama.cpp and the host's bandwidth (night.sh, night3.sh, night5.sh, night9.sh)
stage "fa"
for run in 1 2 3; do
    for fa in off on; do
        for p in 512 2048 8192; do $L fa "pp$p" $run -fa $fa -ub 128 -t 10 -p $p -n 0; done
        for d in 0 4096; do $L fa "tg32@d$d" $run -fa $fa -ub 128 -t 10 -p 0 -n 32 -d $d; done
    done
done >> "$LOG" 2>&1
stage "fa-ub512 (llama-bench's default micro-batch)"
for run in 1 2 3; do
    for fa in off on; do
        for p in 512 2048 8192; do $L fa-ub512 "pp$p" $run -fa $fa -t 10 -p $p -n 0; done
        for d in 0 4096; do $L fa-ub512 "tg32@d$d" $run -fa $fa -t 10 -p 0 -n 32 -d $d; done
    done
done >> "$LOG" 2>&1
stage "m2-final, llama.cpp's long prompt"
for run in 1 2 3; do $L m2-final "plong/llama" $run -p 2541 -n 0 -ub 128 -fa on -t 10; done >> "$LOG" 2>&1
stage "threads: llama.cpp (flash attention on), the M0 engine, host_bw at 10, 15 and 18 threads"
for run in 1 2 3; do
    for t in 10 15 18; do
        $L threads pp512 $run -fa on -ub 128 -t $t -p 512 -n 0
        $L threads tg64@d0 $run -fa on -ub 128 -t $t -p 0 -n 64
        $L threads tg64@d4096 $run -fa on -ub 128 -t $t -p 0 -n 64 -d 4096
    done
done >> "$LOG" 2>&1
{
    ENGINE=$B/strata-fourgbvram.m0 $E warmup "p2/m0" 1 prompts/p2.ids --threads 10 --max-new 128 $DRAFT
    for run in 1 2 3; do
        for t in 10 15 18; do
            for p in p1 p2 p3; do ENGINE=$B/strata-fourgbvram.m0 $E threads "$p/draft-w2" $run prompts/$p.ids --threads $t --max-new 128 $DRAFT; done
        done
    done
    for run in 1 2 3; do for t in 10 15 18; do hostbw threads $run $t; done; done
} >> "$LOG" 2>&1
stage "threads-low: 2, 4, 6 and 8 threads (host_bw at 1 too)"
for run in 1 2 3; do
    for t in 2 4 6 8; do
        $L threads-low tg64@d0 $run -fa on -ub 128 -t $t -p 0 -n 64
        for p in p1 p2 p3; do ENGINE=$B/strata-fourgbvram.m0 $E threads-low "$p/draft-w2" $run prompts/$p.ids --threads $t --max-new 128 $DRAFT; done
        hostbw threads-low $run $t
    done
    hostbw threads-low $run 1
done >> "$LOG" 2>&1

# ---- Qwen3.6 UD-Q2_K_XL: the engine's suites, each on the binary it measured
stage "m1 (M0)"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        ENGINE=$B/strata-fourgbvram.m0 $E m1 "$p/draft-w2" $run prompts/$p.ids --threads 10 --max-new 128 $DRAFT
        ENGINE=$B/strata-fourgbvram.m0 $E m1 "$p/no-draft" $run prompts/$p.ids --threads 10 --max-new 128 $NODRAFT
    done
    ENGINE=$B/strata-fourgbvram.m0 $E m1 "plong/draft-w2-pb16" $run prompts/plong.ids --threads 10 --max-new 64 $DRAFT
    ENGINE=$B/strata-fourgbvram.m0 $E m1 "plong/draft-w2-pb64" $run prompts/plong.ids --threads 10 --max-new 64 $DRAFT64
done >> "$LOG" 2>&1
stage "parity (M0)"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        ENGINE=$B/strata-fourgbvram.m0 $E parity "$p/draft-w2" $run prompts/$p.ids --threads 10 --max-new 128 $ENG --window 2 --no-gpu-experts --reproducible
        ENGINE=$B/strata-fourgbvram.m0 $E parity "$p/no-draft" $run prompts/$p.ids --threads 10 --max-new 128 $ENG --no-draft --window 1 --no-gpu-experts --reproducible
    done
done >> "$LOG" 2>&1
stage "reserve (the reserve-floor build)"
for run in 1 2 3; do
    for r in 256 128 96 64; do
        for p in p1 p2 p3; do
            ENGINE=$B/strata-fourgbvram.reserve-floor $E reserve "$p/r$r" $run prompts/$p.ids --threads 10 --max-new 128 $ENG --window 2 --vram-reserve-mib $r
        done
        ENGINE=$B/strata-fourgbvram.reserve-floor $E reserve "plong/r$r" $run prompts/plong.ids --threads 10 --max-new 64 $ENG --window 2 --vram-reserve-mib $r
    done
done >> "$LOG" 2>&1
stage "cache (M0)"
{
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$B/strata-fourgbvram.m0 $E cache "$p/cache-on" $run prompts/$p.ids --threads 10 --max-new 128 $DRAFT
            ENGINE=$B/strata-fourgbvram.m0 $E cache "$p/cache-frozen" $run prompts/$p.ids --threads 10 --max-new 128 $DRAFT --reproducible
            ENGINE=$B/strata-fourgbvram.m0 $E cache "$p/cache-off" $run prompts/$p.ids --threads 10 --max-new 128 $DRAFT --no-gpu-experts
        done
    done
    OFF="$ENG --no-gpu-experts"
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$B/strata-fourgbvram.m0 $E cache "$p/no-draft-off" $run prompts/$p.ids --threads 10 --max-new 128 $OFF --no-draft --window 1
            ENGINE=$B/strata-fourgbvram.m0 $E cache "$p/draft-w3-off" $run prompts/$p.ids --threads 10 --max-new 128 $OFF --window 3
        done
        ENGINE=$B/strata-fourgbvram.m0 $E cache "plong/draft-w2-off" $run prompts/plong.ids --threads 10 --max-new 64 $OFF --window 2
    done
} >> "$LOG" 2>&1
for suite in m1-auto m1-final; do
    bin=$B/strata-fourgbvram.m1; [ $suite = m1-auto ] && bin=$B/strata-fourgbvram.m1-first
    stage "$suite ($(basename $bin))"
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$bin $E $suite "$p/auto" $run prompts/$p.ids --max-new 128
            ENGINE=$bin $E $suite "$p/auto-nodraft" $run prompts/$p.ids --max-new 128 --no-draft
        done
        ENGINE=$bin $E $suite "plong/auto" $run prompts/plong.ids --max-new 64
    done >> "$LOG" 2>&1
done
stage "m2-explore (one run each: M1, M2's MMQ build)"
{
    M1=$B/strata-fourgbvram.m1; MMQ=$B/strata-fourgbvram.m2
    ENGINE=$M1 $E m2-explore "plong/auto" 1 prompts/plong.ids --max-new 8
    ENGINE=$M1 $E m2-explore "plong/pb32-read256" 1 prompts/plong.ids --max-new 8 --prompt-batch 32 --stage-read-mib 256
    ENGINE=$M1 $E m2-explore "plong/pb64-read256" 1 prompts/plong.ids --max-new 8 --prompt-batch 64 --stage-read-mib 256
    ENGINE=$M1 $E m2-explore "plong/pb128-read256" 1 prompts/plong.ids --max-new 8 --prompt-batch 128 --stage-read-mib 256
    ENGINE=$M1 $E m2-explore "plong/pb32-read256-ring" 1 prompts/plong.ids --max-new 8 --prompt-batch 32 --stage-read-mib 256 --stage-ring 1
    ENGINE=$M1 $E m2-explore "plong/pb32-s128" 1 prompts/plong.ids --max-new 8 --prompt-batch 32 --stage-mib 128
    ENGINE=$MMQ $E m2-explore "plong/auto-mmq" 1 prompts/plong.ids --max-new 8
    ENGINE=$MMQ $E m2-explore "plong/pb64-read256-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 64 --stage-read-mib 256
    ENGINE=$MMQ $E m2-explore "plong/pb128-read256-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 128 --stage-read-mib 256
    ENGINE=$MMQ $E m2-explore "plong/pb32-read256-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 32 --stage-read-mib 256
    ENGINE=$MMQ $E m2-explore "plong/pb256-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 256
    ENGINE=$MMQ $E m2-explore "plong/pb192-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 192
    ENGINE=$MMQ $E m2-explore "plong/pb384-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 384
    ENGINE=$MMQ $E m2-explore "plong/pb512-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 512
    ENGINE=$MMQ $E m2-explore "plong/pb256-s64-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 256 --stage-mib 64
    ENGINE=$MMQ $E m2-explore "plong/pb256-s128-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 256 --stage-mib 128
    ENGINE=$M1 $E m2-explore "plong/pb256" 1 prompts/plong.ids --max-new 8 --prompt-batch 256
    ENGINE=$MMQ $E m2-explore "plong3/pb256-mmq" 1 prompts/plong3.ids --max-new 8 --prompt-batch 256
    ENGINE=$MMQ $E m2-explore "plong3/pb384-mmq" 1 prompts/plong3.ids --max-new 8 --prompt-batch 384
} >> "$LOG" 2>&1
stage "m2-final (M2, MMQ and own)"
for run in 1 2 3; do
    ENGINE=$B/strata-fourgbvram.m2 $E m2-final "plong/auto" $run prompts/plong.ids --max-new 64
    ENGINE=$B/strata-fourgbvram.m2 $E m2-final "plong/nodraft-off" $run prompts/plong.ids --max-new 64 --no-draft --no-gpu-experts
    ENGINE=$B/strata-fourgbvram.m2-own $E m2-final "plong/auto-own" $run prompts/plong.ids --max-new 64
    for p in p1 p2 p3; do ENGINE=$B/strata-fourgbvram.m2 $E m2-final "$p/auto" $run prompts/$p.ids --max-new 128; done
    ENGINE=$B/strata-fourgbvram.m2 $E m2-final "plong3/auto" $run prompts/plong3.ids --max-new 8
done >> "$LOG" 2>&1
stage "m3-explore (M3, one run each)"
{
    for us in 80 1000 3000; do
        for p in p1 p2 p3; do STRATA_SPIN_US=$us ENGINE=$B/strata-fourgbvram.m3 $E m3-explore "$p/spin$us" 1 prompts/$p.ids --max-new 128; done
    done
    for t in 15 20 8; do
        for p in p1 p2 p3; do ENGINE=$B/strata-fourgbvram.m3 $E m3-explore "$p/t$t" 1 prompts/$p.ids --max-new 128 --threads $t; done
    done
} >> "$LOG" 2>&1
stage "m3-iq (the IQ branch: base, unpack)"
for r in 1 2 3; do
    for p in p1 p2 p3; do
        ENGINE=$W/iq/bin/strata-fourgbvram.base $E m3-iq "$p/base" $r prompts/$p.ids --max-new 128
        ENGINE=$W/iq/bin/strata-fourgbvram.unpack $E m3-iq "$p/unpack" $r prompts/$p.ids --max-new 128
        STRATA_CPU_UNPACK=0 ENGINE=$W/iq/bin/strata-fourgbvram.unpack $E m3-iq "$p/unpack-off" $r prompts/$p.ids --max-new 128
    done
    ENGINE=$W/iq/bin/strata-fourgbvram.base $E m3-iq "plong/base" $r prompts/plong.ids --max-new 128
    ENGINE=$W/iq/bin/strata-fourgbvram.unpack $E m3-iq "plong/unpack" $r prompts/plong.ids --max-new 128
done >> "$LOG" 2>&1
stage "m3-final and m3-planner (M3)"
{
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$B/strata-fourgbvram.m3 $E m3-final "$p/auto" $run prompts/$p.ids --max-new 128
            STRATA_CPU_UNPACK=0 ENGINE=$B/strata-fourgbvram.m3 $E m3-final "$p/auto-nounpack" $run prompts/$p.ids --max-new 128
            ENGINE=$B/strata-fourgbvram.m3 $E m3-final "$p/nodraft-off" $run prompts/$p.ids --max-new 128 --no-draft --no-gpu-experts
        done
        ENGINE=$B/strata-fourgbvram.m3 $E m3-final "plong/auto" $run prompts/plong.ids --max-new 64
    done
    for run in 1 2 3; do
        STRATA_CPU_PROF=1 ENGINE=$B/strata-fourgbvram.m3 $E m3-planner "p2/plain" $run prompts/p2.ids $P
        STRATA_CPU_PROF=1 STRATA_CPU_UNPACK=0 ENGINE=$B/strata-fourgbvram.m3 $E m3-planner "p2/plain-nounpack" $run prompts/p2.ids $P
        STRATA_CPU_PROF=1 ENGINE=$B/strata-fourgbvram.m3 $E m3-planner "p2/plain-t5" $run prompts/p2.ids $P --threads 5
        STRATA_CPU_PROF=1 STRATA_CPU_UNPACK=0 ENGINE=$B/strata-fourgbvram.m3 $E m3-planner "p2/plain-t5-nounpack" $run prompts/p2.ids $P --threads 5
    done
} >> "$LOG" 2>&1
# the Pascal products: m4c-explore and m3-card on the first build (m4c-a), m3-card-final on M3 as committed (m3c),
# m3-card2 on section 13's (c2f) with m3c as its control; each suite's planner rows after it
card_suite() {   # card_suite SUITE BIN
    local s=$1 bin=$2
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$bin $E $s "$p/pascal" $run prompts/$p.ids --max-new 128
            ENGINE=$bin $E $s "$p/pascal-nodraft" $run prompts/$p.ids $P
            STRATA_PASCAL_MMVQ=0 ENGINE=$bin $E $s "$p/exact" $run prompts/$p.ids --max-new 128
        done
        ENGINE=$bin $E $s "plong/pascal" $run prompts/plong.ids --max-new 64
    done
}
planner_suite() {   # planner_suite SUITE BIN [CONTROL]
    local s=$1 bin=$2 ctl=${3:-}
    for run in 1 2 3; do
        STRATA_CPU_PROF=1 ENGINE=$bin $E $s "p2/plain" $run prompts/p2.ids $P
        STRATA_CPU_PROF=1 STRATA_CPU_UNPACK=0 ENGINE=$bin $E $s "p2/plain-nounpack" $run prompts/p2.ids $P
        STRATA_CPU_PROF=1 ENGINE=$bin $E $s "p2/plain-t5" $run prompts/p2.ids $P --threads 5
        STRATA_CPU_PROF=1 STRATA_CPU_UNPACK=0 ENGINE=$bin $E $s "p2/plain-t5-nounpack" $run prompts/p2.ids $P --threads 5
        [ -n "$ctl" ] && STRATA_CPU_PROF=1 ENGINE=$ctl $E $s "p2/plain-m3c" $run prompts/p2.ids $P
    done
}
stage "m4c-explore, m3-card, m3-card-planner (the first Pascal build)"
{
    C4=$B/strata-fourgbvram.m4c-a
    ENGINE=$C4 $E m4c-explore "p2/pascal" 1 prompts/p2.ids --max-new 128
    ENGINE=$C4 $E m4c-explore "p2/pascal-nodraft-off" 1 prompts/p2.ids $P
    STRATA_PASCAL_MMVQ=0 ENGINE=$C4 $E m4c-explore "p2/exact" 1 prompts/p2.ids --max-new 128
    card_suite m3-card $C4
    planner_suite m3-card-planner $C4
} >> "$LOG" 2>&1
stage "m3-card-final, m3-card-final-planner (m3c)"
{ card_suite m3-card-final $B/strata-fourgbvram.m3c; planner_suite m3-card-final-planner $B/strata-fourgbvram.m3c; } >> "$LOG" 2>&1
stage "m3-card2, m3-card2-planner (c2f, with m3c)"
{
    C2=$B/strata-fourgbvram.c2f; M3C=$B/strata-fourgbvram.m3c
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$C2 $E m3-card2 "$p/c2" $run prompts/$p.ids --max-new 128
            ENGINE=$C2 $E m3-card2 "$p/c2-nodraft" $run prompts/$p.ids --max-new 128 --no-draft --no-gpu-experts
            ENGINE=$C2 STRATA_PASCAL_LAUNCHES=0 $E m3-card2 "$p/c2-nolaunch" $run prompts/$p.ids --max-new 128
            ENGINE=$M3C $E m3-card2 "$p/m3c" $run prompts/$p.ids --max-new 128
        done
        ENGINE=$C2 $E m3-card2 "plong/c2" $run prompts/plong.ids --max-new 64
        ENGINE=$M3C $E m3-card2 "plong/m3c" $run prompts/plong.ids --max-new 64
    done
    planner_suite m3-card2-planner $C2 $M3C
} >> "$LOG" 2>&1

# ---- M4: UD-Q3_K_M q5_k with UD-Q2_K_XL (about 30 GB together), then UD-Q4_K_M q5_k (m4a.sh, m4b.sh, m4c.sh, m4d.sh)
stage "m4-explore: UD-Q3_K_M q5_k and UD-Q2_K_XL"
{
    A4=$B/strata-fourgbvram.m4a
    ENGINE=$A4 MODEL=$M3 $E warmup "p2/q3-q5k" 1 prompts/p2.ids --max-new 128 --dense-type q5_k
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$A4 MODEL=$M3 $E m4-explore "$p/q3-q5k" $run prompts/$p.ids --max-new 128 --dense-type q5_k
            ENGINE=$A4 MODEL=$M2 $E m4-explore "$p/q2" $run prompts/$p.ids --max-new 128
        done
        ENGINE=$A4 MODEL=$M3 $E m4-explore "p2/q3-q5k-nodraft" $run prompts/p2.ids --max-new 128 --dense-type q5_k --no-draft --no-gpu-experts
        ENGINE=$A4 MODEL=$M2 $E m4-explore "p2/q2-nodraft" $run prompts/p2.ids --max-new 128 --no-draft --no-gpu-experts
        ENGINE=$A4 MODEL=$M3 $E m4-explore "plong/q3-q5k" $run prompts/plong.ids --max-new 64 --dense-type q5_k
        ENGINE=$A4 MODEL=$M2 $E m4-explore "plong/q2" $run prompts/plong.ids --max-new 64
    done
} >> "$LOG" 2>&1
stage "m4-explore: UD-Q4_K_M q5_k"
{
    ENGINE=$A4 MODEL=$M4 $E warmup "p2/q4km-q5k" 1 prompts/p2.ids --max-new 128 --dense-type q5_k
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$A4 MODEL=$M4 $E m4-explore "$p/q4km-q5k" $run prompts/$p.ids --max-new 128 --dense-type q5_k
        done
        ENGINE=$A4 MODEL=$M4 $E m4-explore "p2/q4km-q5k-nodraft" $run prompts/p2.ids --max-new 128 --dense-type q5_k --no-draft --no-gpu-experts
        ENGINE=$A4 MODEL=$M4 $E m4-explore "plong/q4km-q5k" $run prompts/plong.ids --max-new 64 --dense-type q5_k
    done
} >> "$LOG" 2>&1

# ---- Qwen4 UD-IQ2_XS: the head's rows against the prompt's batch, now 3 runs each (m5s.sh; the committed engine)
stage "m5-grid (Qwen4)"
{
    Z=$B/strata-fourgbvram.0070426
    ENGINE=$Z MODEL=$QW4 $E warmup "p2/qwen4" 1 m5/p2.ids --max-new 128
    export RUNS=3
    bench/m5s.sh m5-grid-h64k-pb64 $Z --no-draft --no-gpu-experts --head-rows 65536 --prompt-batch 64
    bench/m5s.sh m5-grid-h32k-pb384 $Z --no-draft --no-gpu-experts --head-rows 32768
    bench/m5s.sh m5-grid-h96k-pb128 $Z --no-draft --no-gpu-experts --head-rows 98304 --prompt-batch 128
    bench/m5s.sh m5-grid-h64k-pb128 $Z --no-draft --no-gpu-experts --head-rows 65536 --prompt-batch 128
    unset RUNS
} >> "$LOG" 2>&1

# ---- micro-benchmarks and the profile (night13.sh, night14.sh, m3bench.sh)
stage "micro-benchmarks: the IQ rows' CPU products, the Pascal products and launches, the profile"
(
    exec 9>"$W/bench.lock"; flock 9
    for r in 1 2 3; do
        "$W/iq/build-mmq/fourgbvram_expert_dot_bench" "$M2" --layers 4-7 --threads 1,10 --seconds 3 --check 16 > "$N/m3bench-r$r.txt" 2>&1
        2gbVramStrata/build-sm61/pascal_mmvq_parity --bench > "$N/bench-mmvq-r$r.log" 2>&1
        2gbVramStrata/build-sm61/fourgbvram_pascal_launches_test --bench > "$N/bench-launches-r$r.log" 2>&1
    done
    nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file "$N/trace-draft.csv" \
        "$B/strata-fourgbvram.0070426" --model "$M2" --tokens "$(cat prompts/p2.ids)" --max-new 64 > "$N/prof.out" 2> "$N/prof.err"
    TPS=$(grep -o "generated 64 tokens [0-9.]*" "$N/prof.err" | awk '{print $4}')
    SPAN=$(python3 -c "print(round(64 / $TPS * 0.95, 3))")
    { tail -1 "$N/prof.err"; echo "span $SPAN s"; python3 bench/trace_an.py "$N/trace-draft.csv" $SPAN 64; python3 bench/kshape.py "$N/trace-draft.csv" $SPAN; } > "$N/prof.txt" 2>&1
) >> "$LOG" 2>&1
say "micro-benchmarks done: $(sed -n 3,4p "$N/prof.txt" | tr '\n' ' ')"

# ---- the quality gate (gate.sh: the three Qwen3.6 models, 3 attempts a prompt; its earlier runs moved aside)
stage "m4-gate"
[ -d "$W/gate" ] && [ ! -d "$W/gate-2026-12-17-dynamic-power-savings" ] && mv "$W/gate" "$W/gate-2026-12-17-dynamic-power-savings"
bench/gate.sh >> "$LOG" 2>&1

guard
clocks
python3 bench/summary.py fa fa-ub512 threads threads-low m1 parity reserve cache m1-auto m1-final m2-explore m2-final \
    m3-explore m3-iq m3-final m3-planner m4c-explore m3-card m3-card-planner m3-card-final m3-card-final-planner \
    m3-card2 m3-card2-planner m4-explore clock2 > "$N/results.md" 2>> "$LOG"
say "done"
touch "$N/DONE"
