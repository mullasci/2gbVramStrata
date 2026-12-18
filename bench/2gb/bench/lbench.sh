#!/bin/bash
# lbench.sh SUITE TEST RUN LLAMA-BENCH-ARGS... - one llama-bench process (one measured repetition after its warm-up,
# JSON) on Qwen3.6 UD-Q2_K_XL, the dense part on the card and the routed experts on the CPU (-ngl 99 -ot exps=CPU),
# the card's use sampled every 50 ms.  The run is stored by record.py: results/runs.jsonl and the SQLite table runs in
# bench.db; llama-bench's own output stays in results/raw/TAG.{json,err,vram} (TAG in the record's extra).
suite=$1 test=$2 run=$3; shift 3
W=~/2gbvram; R=$W/results; mkdir -p "$R/raw"
# one timed run on the box at a time, whichever session or script starts it: builds take the same lock
exec 9>"$W/bench.lock"; flock 9
B=$W/llama.cpp/build-sm61/bin/llama-bench
M=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
tag="$suite-$test-r$run-$(echo "$*" | md5sum | cut -c1-6)"; tag=${tag//\//_}
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 50 > "$R/raw/$tag.vram" &
mon=$!
sleep 0.2
t0=$(date +%s%N)
"$B" -m "$M" -ngl 99 -ot "exps=CPU" -r 1 -o json "$@" > "$R/raw/$tag.json" 2> "$R/raw/$tag.err"
rc=$?
t1=$(date +%s%N)
kill $mon; wait $mon 2>/dev/null
peak=$(sort -n "$R/raw/$tag.vram" | tail -1)
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)
python3 - "$suite" "$test" "$run" "$rc" "$(( peak - base ))" "$(( (t1 - t0) / 1000000 ))" "$R/raw/$tag.json" \
    "$gov" "$(basename "$M")" "$*" "$tag" <<'PY' | python3 "$W/bench/record.py"
import json, sys, time
suite, test, run, rc, peak, ms, path, gov, model, args, tag = sys.argv[1:12]
rec = {"time": time.strftime("%F %T"), "suite": suite, "tool": "llama.cpp", "test": test, "run": int(run),
       "exit": int(rc), "peak_mib": int(peak), "wall_ms": int(ms), "governor": gov, "model": model, "args": args,
       "raw": tag, "llama_cpp": "3cf0325"}
try:
    r = json.load(open(path))[0]
    fa = r.get("flash_attn")
    rec.update(tps=r.get("avg_ts"), samples_ts=r.get("samples_ts"), n_prompt=r.get("n_prompt"), n_gen=r.get("n_gen"),
               n_depth=r.get("n_depth"), threads=r.get("n_threads"), n_ubatch=r.get("n_ubatch"),
               flash_attn={0: "off", 1: "on", -1: "auto"}.get(fa, fa) if not isinstance(fa, bool) else fa)
except Exception as e:
    rec["error"] = "%s: %s" % (type(e).__name__, e)
    try:
        rec["error"] += " | " + open(path[:-5] + ".err").read().strip().splitlines()[-1][:200]
    except Exception:
        pass
print(json.dumps(rec))
PY
echo "$tag: exit $rc, peak $(( peak - base )) MiB over idle"
