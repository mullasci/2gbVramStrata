#!/bin/bash
# ag/item2.sh - item 2 of 21 December on the box: Qwen4 UD-IQ2_XS (the ag build) behind the server through the
# quality gate (ag/gate.sh), B1 three times, B2 with the conversation cache three times, and F1 for three hours.
# D1 and E3 run afterwards from the PC: d1e3/run.sh (claude_tasks.py) against d1e3/serve.sh.  Log ag/item2.txt.
set -u
W=$HOME/2gbvram; cd $W/2gbVramStrata; export PYTHONPATH=$W/pylib
E=$W/ag/build/strata-fourgbvram; O=$W/ag
A="--engine $E --model $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --tokenizer $W/tok/qwen4/tokenizer"
say() { echo "$(date "+%F %T") $*"; }
say "start $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epb $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
$O/gate.sh; say "gate exit $?: $(tail -2 $O/gate/log.txt | tr '\n' ' ')"
(
exec 9>"$W/bench.lock"; flock 9
for i in 1 2 3; do
    python3 bench/agentic/agentic.py b1 $A --out $O/b1.jsonl --logs $O/b1.logs; say "b1 run $i exit $?"
done
for i in 1 2 3; do
    python3 bench/agentic/agentic.py b2 $A --conversation-cache-mib 4096 --conversation-cache-slots 4 \
        --out $O/b2.jsonl --logs $O/b2.logs; say "b2 run $i exit $?"
done
python3 bench/agentic/agentic.py f1 --hours 3 $A --out $O/f1.jsonl --logs $O/f1.logs; say "f1 exit $?"
)
say done
