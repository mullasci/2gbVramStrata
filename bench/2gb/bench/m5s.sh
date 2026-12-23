#!/bin/bash
# m5s.sh SUITE BIN [ENGINE-ARGS...] - Qwen4-35B-A3B UD-IQ2_XS on the engine: p1-p3 (Qwen4's template, thinking off),
# 128 tokens, and the long prompt (2,538 tokens, 64), RUNS runs each (default 3), the card's peak; one row a run in
# bench.db (suite SUITE).  Log m5/log.txt.
set -u
SUITE=$1; E=$2; shift 2
W=~/2gbvram; N=$W/m5; LOG=$N/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
(
    exec 9>"$W/bench.lock"; flock 9
    gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
    for run in $(seq 1 ${RUNS:-3}); do
        for p in p1 p2 p3 long; do
            ids=$N/$p.ids; new=128
            [ $p = long ] && ids=$N/long/plong.ids && new=64
            d=$N/$SUITE-$p-$run; mkdir -p "$d"
            nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > "$d/vram" &
            mon=$!
            t0=$(date +%s%N)
            "$E" --model "$M" --tokens "$(cat "$ids")" --max-new $new --max-context 4096 "$@" > "$d/out" 2> "$d/err"
            rc=$?
            t1=$(date +%s%N)
            kill $mon; wait $mon 2>/dev/null
            peak=$(sort -n "$d/vram" | tail -1)
            line=$(grep -E "^prompt " "$d/err")
            tps=$(echo "$line" | sed -n 's/.*generated [0-9]* tokens \([0-9.]*\) tok\/s.*/\1/p')
            ptps=$(echo "$line" | sed -n 's/^prompt [0-9]* tokens \([0-9.]*\) tok\/s.*/\1/p')
            ngen=$(echo "$line" | sed -n 's/.*generated \([0-9]*\) tokens.*/\1/p')
            say "[$SUITE] $p run $run: exit $rc, $tps tok/s ($ngen tokens), prompt $ptps tok/s, peak $peak MiB"
            python3 - "$SUITE" "$p" "$run" "$rc" "${tps:-0}" "$peak" "$(( (t1 - t0) / 1000000 ))" "${ngen:-0}" "$gov" "$*" "$line" <<'PY'
import json, os, subprocess, sys
suite, p, run, rc, tps, peak, ms, ngen, gov, args, line = sys.argv[1:]
rec = {"suite": suite, "tool": "strata-fourgbvram", "test": p, "run": int(run), "exit": int(rc), "tps": float(tps),
       "peak_mib": int(peak), "wall_ms": int(ms), "n_gen": int(ngen), "governor": gov,
       "model": "Qwen4-35B-A3B-UD-IQ2_XS", "args": args, "stats": line}
subprocess.run(["python3", os.path.expanduser("~/2gbvram/bench/record.py")], input=json.dumps(rec), text=True, check=True)
PY
        done
    done
)
