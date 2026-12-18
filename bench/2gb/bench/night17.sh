#!/bin/bash
# night17.sh - suite clock: after the iLO Power Regulator went to OS Control Mode (17 Dec), with energy_perf_bias 0 and
# the performance governor.  The committed engine (bin/strata-fourgbvram.0070426) on Qwen3.6 UD-Q2_K_XL and UD-Q4_K_M
# q5_k (p1-p3 drafted, p2 plain, plong) and Qwen4 UD-IQ2_XS (no flags: p1-p3, the long prompt), and section 12's binary
# (m3c) on p1-p3 as the control; 3 rounds, interleaved.  The kernel's clock of the busy CPUs before and after.
set -u
W=~/2gbvram; N=$W/night17; LOG=$N/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
clocks() {
    for n in 1 10; do
        proto/ghz2 $n 6 > /tmp/ghz17.out & sleep 3
        say "clock, $n busy: $(awk -v n=$n "/^processor/{p=\$3} /MHz/{ if (p < n) {s+=\$4; c++} } END {printf \"%.0f MHz\", s/c}" /proc/cpuinfo) (kernel); governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor), bias $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
        wait
    done
}
( exec 9>"$W/bench.lock"; flock 9; clocks )
E=bench/ebench.sh
Z=$W/bin/strata-fourgbvram.0070426; M3C=$W/bin/strata-fourgbvram.m3c
Q4KM=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; QW4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
say "suite clock"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        ENGINE=$Z $E clock "$p/q2" $run prompts/$p.ids --max-new 128
        ENGINE=$M3C $E clock "$p/m3c" $run prompts/$p.ids --max-new 128
        ENGINE=$Z MODEL=$Q4KM $E clock "$p/q4km-q5k" $run prompts/$p.ids --max-new 128 --dense-type q5_k
        ENGINE=$Z MODEL=$QW4 $E clock "$p/qwen4" $run m5/$p.ids --max-new 128
    done
    ENGINE=$Z $E clock "p2/q2-plain" $run prompts/p2.ids --max-new 128 --no-draft --no-gpu-experts
    ENGINE=$Z MODEL=$Q4KM $E clock "p2/q4km-q5k-plain" $run prompts/p2.ids --max-new 128 --no-draft --no-gpu-experts --dense-type q5_k
    ENGINE=$Z $E clock "plong/q2" $run prompts/plong.ids --max-new 64
    ENGINE=$Z MODEL=$Q4KM $E clock "plong/q4km-q5k" $run prompts/plong.ids --max-new 64 --dense-type q5_k
    ENGINE=$Z MODEL=$QW4 $E clock "long/qwen4" $run m5/long/plong.ids --max-new 64
    say "round $run done"
done >> "$LOG" 2>&1
( exec 9>"$W/bench.lock"; flock 9; clocks )
say "done"
touch "$N/DONE"
