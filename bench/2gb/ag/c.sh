#!/bin/bash
# agc.sh - item 1: the sampling tests C1-C3 on Qwen4 UD-IQ2_XS (the ag build: no recorded launches beside the draft,
# the server's effort fix), then C2's new "story" prompt on Qwen3.6 UD-Q4_K_M --dense-type q5_k (its C1-C3 ran on 18
# December, agentic/agentic.jsonl).  One JSON line a measurement to ag/c.jsonl.
set -u
W=$HOME/2gbvram; cd $W/2gbVramStrata; export PYTHONPATH=$W/pylib
E=$W/ag/build/strata-fourgbvram; O=$W/ag
say() { echo "$(date "+%F %T") $*"; }
(
exec 9>"$W/bench.lock"; flock 9
say "start $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epb $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
python3 bench/agentic/agentic.py c1 c2 c3 --engine $E --model $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
    --tokenizer $W/tok/qwen4/tokenizer --out $O/c.jsonl --logs $O/c.logs; say "qwen4 exit $?"
python3 bench/agentic/agentic.py c2 --c2-prompts story --engine $E --model $W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
    --dense-type q5_k --tokenizer $W/tok/qwen36/tokenizer --out $O/c.jsonl --logs $O/c.logs; say "qwen36 exit $?"
say done
)
