#!/bin/bash
# night5.sh - after night4.sh: relabel night3's three "2-thread" host_bw rows as the 4-thread runs they were
# (fix_hostbw2.py), then measure host_bw at 1 and 2 threads properly, 3 runs, from the lines host_bw prints for them.
set -u
W=~/2gbvram; N=$W/night5; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
until [ -f "$W/night4/DONE" ]; do
    pgrep -f "^bash /home/mullasci/2gbvram/bench/night4.sh" > /dev/null || break
    sleep 15
done
python3 bench/fix_hostbw2.py >> "$LOG" 2>&1
for run in 1 2 3; do
    out=$(OMP_NUM_THREADS=2 ./host_bw 4)
    echo "$out" >> "$LOG"
    for t in 1 2; do
        line=$(echo "$out" | awk -v t=$t '$1 == "threads" && $2 == t')
        gbs=$(echo "$line" | awk '{print $3}')
        printf '{"time": "%s", "suite": "threads-low", "tool": "host_bw", "test": "read 4 GiB (GB/s)", "run": %d, "exit": 0, "tps": %s, "threads": %d, "governor": "%s", "args": "OMP_NUM_THREADS=2 ./host_bw 4 (its %d-thread line)", "line": "%s"}\n' \
            "$(date "+%F %T")" $run "${gbs:-null}" $t "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" $t "$line" \
            | python3 bench/record.py
    done
done
say "done"
touch "$N/DONE"
