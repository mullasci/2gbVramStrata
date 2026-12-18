#!/bin/bash
# night3.sh - after night2.sh (waits for night2/DONE or FAILED): suite threads-low, the same decode tests as the
# threads suite at 2, 4, 6 and 8 threads.  10, 15 and 18 threads all fill the Xeon's 10 cores, so they cannot tell a
# memory-bound decode from a compute-bound one; below 10 threads they can: a decode that the host's memory holds up
# stops gaining well before 10 threads, one that the cores hold up gains about in step with them.
#   llama.cpp tg64@d0 (flash attention on, -ub 128), strata-fourgbvram p1..p3 with the MTP draft (window 2, the M0
#   binary bin/strata-fourgbvram.m0, so as the threads suite ran), host_bw at the same threads.
# Every test 3 times, each run in its own process, the rounds interleaved.  Log: night3/log.txt; tables:
# night3/results.md; then night3/DONE.
set -u
W=~/2gbvram; N=$W/night3; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE" "$N/FAILED"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
say "waiting for night2.sh"
until [ -f "$W/night2/DONE" ] || [ -f "$W/night2/FAILED" ]; do
    pgrep -f "^bash /home/mullasci/2gbvram/bench/night2.sh" > /dev/null || break
    sleep 30
done
L=bench/lbench.sh; E=bench/ebench.sh
DRAFT="--max-context 4096 --prompt-batch 16 --stage-mib 32 --kv q8_0 --window 2"
export ENGINE=$W/bin/strata-fourgbvram.m0
[ -x "$ENGINE" ] || ENGINE=$W/2gbVramStrata/build-sm61/strata-fourgbvram
say "threads-low: 2, 4, 6, 8 threads (engine $ENGINE)"
for run in 1 2 3; do
    for t in 2 4 6 8; do
        $L threads-low tg64@d0 $run -fa on -ub 128 -t $t -p 0 -n 64
        for p in p1 p2 p3; do $E threads-low "$p/draft-w2" $run prompts/$p.ids --threads $t --max-new 128 $DRAFT; done
        line=$(OMP_NUM_THREADS=$t ./host_bw 4 | tail -1)
        gbs=$(echo "$line" | awk '{print $3}')
        printf '{"time": "%s", "suite": "threads-low", "tool": "host_bw", "test": "read 4 GiB (GB/s)", "run": %d, "exit": 0, "tps": %s, "threads": %d, "governor": "%s", "args": "OMP_NUM_THREADS=%d ./host_bw 4", "line": "%s"}\n' \
            "$(date "+%F %T")" $run "${gbs:-null}" $t "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" $t "$line" \
            | python3 bench/record.py
        echo "host_bw $t threads run $run: $line"
    done
done >> "$LOG" 2>&1
{
echo "# threads-low: decode at 2, 4, 6 and 8 threads (llama.cpp, strata-fourgbvram, host_bw), GTX 1050"
echo
python3 bench/summary.py threads-low
} > "$N/results.md" 2>> "$LOG"
say "done"
touch "$N/DONE"
