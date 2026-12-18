#!/bin/bash
# night18.sh - suite clock2: night17.sh's tests grouped by model, so that each model's file stays in the file cache
# (the three are about 60 GB beside 7-10 GiB of unpacked experts a process, in 64 GB): for each model one warm-up run
# (suite clock2-warmup), then its tests in 3 interleaved rounds.  OS Control Mode, energy_perf_bias 0, performance.
set -u
W=~/2gbvram; N=$W/night17; LOG=$N/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
clocks() {
    for n in 1 10; do
        proto/ghz2 $n 6 > /tmp/ghz18.out & sleep 3
        say "clock, $n busy: $(awk -v n=$n "/^processor/{p=\$3} /MHz/{ if (p < n) {s+=\$4; c++} } END {printf \"%.0f MHz\", s/c}" /proc/cpuinfo) (kernel); governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor), bias $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
        wait
    done
}
( exec 9>"$W/bench.lock"; flock 9; clocks )
E=bench/ebench.sh
Z=$W/bin/strata-fourgbvram.0070426; M3C=$W/bin/strata-fourgbvram.m3c
Q4KM=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; QW4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
say "suite clock2: Qwen3.6 UD-Q2_K_XL"
{
    ENGINE=$Z $E clock2-warmup "p2/q2" 1 prompts/p2.ids --max-new 128
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$Z $E clock2 "$p/q2" $run prompts/$p.ids --max-new 128
            ENGINE=$M3C $E clock2 "$p/m3c" $run prompts/$p.ids --max-new 128
        done
        ENGINE=$Z $E clock2 "p2/q2-plain" $run prompts/p2.ids --max-new 128 --no-draft --no-gpu-experts
        ENGINE=$Z $E clock2 "plong/q2" $run prompts/plong.ids --max-new 64
    done
} >> "$LOG" 2>&1
say "suite clock2: Qwen3.6 UD-Q4_K_M q5_k"
{
    ENGINE=$Z MODEL=$Q4KM $E clock2-warmup "p2/q4km-q5k" 1 prompts/p2.ids --max-new 128 --dense-type q5_k
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$Z MODEL=$Q4KM $E clock2 "$p/q4km-q5k" $run prompts/$p.ids --max-new 128 --dense-type q5_k
        done
        ENGINE=$Z MODEL=$Q4KM $E clock2 "p2/q4km-q5k-plain" $run prompts/p2.ids --max-new 128 --no-draft --no-gpu-experts --dense-type q5_k
        ENGINE=$Z MODEL=$Q4KM $E clock2 "plong/q4km-q5k" $run prompts/plong.ids --max-new 64 --dense-type q5_k
    done
} >> "$LOG" 2>&1
say "suite clock2: Qwen4 UD-IQ2_XS"
{
    ENGINE=$Z MODEL=$QW4 $E clock2-warmup "p2/qwen4" 1 m5/p2.ids --max-new 128
    for run in 1 2 3; do
        for p in p1 p2 p3; do
            ENGINE=$Z MODEL=$QW4 $E clock2 "$p/qwen4" $run m5/$p.ids --max-new 128
        done
        ENGINE=$Z MODEL=$QW4 $E clock2 "long/qwen4" $run m5/long/plong.ids --max-new 64
    done
} >> "$LOG" 2>&1
( exec 9>"$W/bench.lock"; flock 9; clocks )
say "done"
touch "$N/DONE2"
