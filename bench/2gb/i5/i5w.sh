#!/bin/bash
# i5w.sh - A3 with the server's "warm_start" (agentic.py a3w), both models: an agent's prompt read once and pinned,
# then three rounds of new chats and three restarts of the server.  Qwen3.6 with f721f129's server and engine (src, i4r), Qwen4 with
# this commit's (i5f), whose server keeps its system prompt.  About 20 minutes.  Log i5w.txt.
W=~/2gbvram; H=$W/i5; cd $H || exit 1; export PYTHONPATH=$W/pylib
say() { echo "$(date "+%F %T") $*"; }
say "start $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epb $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
exec 9<>$W/bench.lock
Q36="$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --dense-type q5_k"; Q4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
for m in q36 q4; do f=$Q36 tok=qwen36 T=$H/src E=$W/i4r/build/strata-fourgbvram; [ $m = q4 ] && f=$Q4 tok=qwen4 T=$W/i5f/src E=$W/i5f/build/strata-fourgbvram
    cd $T || exit 1
    flock 9; $E --model $f --tokens @$W/prompts/plong.ids --max-new 8 > /dev/null 2>&1; say "$m warm: exit $?"
    python3 bench/agentic/agentic.py a3w --runs 3 --engine $E --model $f --tokenizer $W/tok/$tok/tokenizer --out $H/a3w.jsonl --logs $H/a3w-$m.logs; say "$m a3w exit $?"
    flock -u 9
done
cd $H && python3 ../ag/ag_record.py i5-a3w a3w.jsonl "" a3w
say done
