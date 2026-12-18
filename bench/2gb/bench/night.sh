#!/bin/bash
# night.sh - the benchmarks for the morning report, one after another so that nothing else uses the card or the CPU:
#   1. fa       llama.cpp 3cf0325, flash attention off against on, micro-batch 128 (the default 512 does not fit the
#               card: those runs are suite fa-ub512)
#   2. m1       strata-fourgbvram, the M1 baseline: MTP draft (window 2) against none, three short prompts and a long one
#   3. threads  llama.cpp at 10, 15 and 18 threads (flash attention as fa found better), strata-fourgbvram at 10, 15
#               and 18 threads, and the host's read bandwidth at 10, 15 and 18 threads
# Every test runs 3 times, each run in its own process, the rounds interleaved.  Every run goes to results/ (bench.db,
# runs.jsonl, CSV).  Log: night/log.txt; tables: night/results.md; then night/DONE (or FAILED).
set -u
W=~/2gbvram; N=$W/night; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE" "$N/FAILED"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
L=bench/lbench.sh; E=bench/ebench.sh
ENG="--max-context 4096 --prompt-batch 16 --stage-mib 32 --kv q8_0"
DRAFT="$ENG --window 2"
NODRAFT="$ENG --no-draft --window 1"
DRAFT64="--max-context 4096 --prompt-batch 64 --stage-mib 32 --kv q8_0 --window 2"

say "1. fa: llama.cpp flash attention off/on, -ub 128, 10 threads"
for run in 1 2 3; do
    for fa in off on; do
        for p in 512 2048 8192; do $L fa "pp$p" $run -fa $fa -ub 128 -t 10 -p $p -n 0; done
        for d in 0 4096; do $L fa "tg32@d$d" $run -fa $fa -ub 128 -t 10 -p 0 -n 32 -d $d; done
    done
done >> "$LOG" 2>&1

say "2. m1: strata-fourgbvram, 10 threads"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        $E m1 "$p/draft-w2" $run prompts/$p.ids --threads 10 --max-new 128 $DRAFT
        $E m1 "$p/no-draft" $run prompts/$p.ids --threads 10 --max-new 128 $NODRAFT
    done
    $E m1 "plong/draft-w2-pb16" $run prompts/plong.ids --threads 10 --max-new 64 $DRAFT
    $E m1 "plong/draft-w2-pb64" $run prompts/plong.ids --threads 10 --max-new 64 $DRAFT64
done >> "$LOG" 2>&1

FA=$(python3 - <<'PY'
import pathlib, sqlite3, statistics
db = sqlite3.connect(pathlib.Path.home() / "2gbvram" / "results" / "bench.db")
m = {}
for fa in ("off", "on"):
    v = [r[0] for r in db.execute("SELECT tps FROM runs WHERE suite='fa' AND test='tg32@d4096' AND flash_attn=? "
                                  "AND exit=0 AND tps IS NOT NULL", (fa,))]
    m[fa] = statistics.mean(v) if v else 0.0
print("off" if m["off"] > m["on"] * 1.02 else "on")
PY
)
say "3. threads: llama.cpp (flash attention $FA), strata-fourgbvram and host_bw at 10, 15 and 18 threads"
for run in 1 2 3; do
    for t in 10 15 18; do
        $L threads pp512 $run -fa $FA -ub 128 -t $t -p 512 -n 0
        $L threads tg64@d0 $run -fa $FA -ub 128 -t $t -p 0 -n 64
        $L threads tg64@d4096 $run -fa $FA -ub 128 -t $t -p 0 -n 64 -d 4096
    done
done >> "$LOG" 2>&1
for run in 1 2 3; do
    for t in 10 15 18; do
        for p in p1 p2 p3; do $E threads "$p/draft-w2" $run prompts/$p.ids --threads $t --max-new 128 $DRAFT; done
    done
done >> "$LOG" 2>&1
for run in 1 2 3; do
    for t in 10 15 18; do
        line=$(OMP_NUM_THREADS=$t ./host_bw 4 | tail -1)
        gbs=$(echo "$line" | awk '{print $3}')
        printf '{"time": "%s", "suite": "threads", "tool": "host_bw", "test": "read 4 GiB (GB/s)", "run": %d, "exit": 0, "tps": %s, "threads": %d, "governor": "%s", "args": "OMP_NUM_THREADS=%d ./host_bw 4", "line": "%s"}\n' \
            "$(date "+%F %T")" $run "${gbs:-null}" $t "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" $t "$line" \
            | python3 bench/record.py
        echo "host_bw $t threads run $run: $line"
    done
done >> "$LOG" 2>&1

{
echo "# Night of 16 December 2026: llama.cpp 3cf0325 and strata-fourgbvram on the GTX 1050, Qwen3.6-35B-A3B UD-Q2_K_XL"
echo
echo "Every test 3 times, each run in its own process, the rounds interleaved.  Peak VRAM: the card's whole use"
echo "sampled every 50 ms, less its idle use just before the run.  llama.cpp: dense part on the card, routed experts on"
echo "the CPU (-ngl 99 -ot exps=CPU), one measured repetition after llama-bench's warm-up.  strata-fourgbvram: greedy,"
echo "decode rate as the engine reports it.  host_bw: tps is GB/s.  Flash attention for the threads suite: $FA."
python3 bench/summary.py fa m1 threads
} > "$N/results.md" 2>> "$LOG"
say "done"
touch "$N/DONE"
