#!/bin/bash
# After post.sh: nvprof of p2 drafted, 64 tokens, with section 12's and 13's binaries (M3, the first Pascal build,
# section 12's final, section 13's), as the rerun profiled the committed engine.
W=~/2gbvram; N=$W/rerun; B=$W/bin; M2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
while [ ! -e "$N/POST-DONE" ] && [ ! -e "$N/STOPPED" ]; do sleep 60; done
[ -e "$N/STOPPED" ] && exit 1
cd "$W" || exit 1
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor); epb=$(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)
[ "$gov" = performance ] && [ "$epb" = 0 ] || { echo "$(date "+%F %T") post2: STOP, $gov $epb" >> "$N/log.txt"; exit 1; }
echo "$(date "+%F %T") post2: profiles of m3, m4c-a, m3c, c2f" >> "$N/log.txt"
(
    exec 9>"$W/bench.lock"; flock 9
    for b in m3 m4c-a m3c c2f; do
        nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file "$N/trace-$b.csv" \
            "$B/strata-fourgbvram.$b" --model "$M2" --tokens "$(cat prompts/p2.ids)" --max-new 64 > "$N/prof-$b.out" 2> "$N/prof-$b.err"
        TPS=$(grep -o "generated 64 tokens [0-9.]*" "$N/prof-$b.err" | awk '{print $4}')
        SPAN=$(python3 -c "print(round(64 / $TPS * 0.95, 3))")
        { tail -1 "$N/prof-$b.err"; echo "span $SPAN s"; python3 bench/trace_an.py "$N/trace-$b.csv" $SPAN 64; python3 bench/kshape.py "$N/trace-$b.csv" $SPAN; } > "$N/prof-$b.txt" 2>&1
    done
)
echo "$(date "+%F %T") post2: done" >> "$N/log.txt"
touch "$N/POST2-DONE"
