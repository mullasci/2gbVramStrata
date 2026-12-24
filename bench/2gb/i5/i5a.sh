#!/bin/bash
# i5a.sh - item 5's timed tests, both models, three runs each, through the repository's server (bench/agentic/agentic.py):
# A1 (loading at a context of 16k, 32k, 64k and 128k, the attention caches in RAM and all on the card) and A3 (the first token
# of a 25,000-token agent's prompt, then the same prompt with another question); then D2, the server's own tests, once.
# TREE is the repository at the commit measured, with this agentic.py.  About 45 minutes.  Log i5a.txt.
W=~/2gbvram; H=$W/i5; T=${TREE:-$H/src}; E=$W/i4r/build/strata-fourgbvram; cd $T || exit 1; export PYTHONPATH=$W/pylib
say() { echo "$(date "+%F %T") $*"; }
say "start $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epb $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
exec 9<>$W/bench.lock
Q36="--engine $E --model $W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --dense-type q5_k --tokenizer $W/tok/qwen36/tokenizer"
Q4="--engine $E --model $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --tokenizer $W/tok/qwen4/tokenizer"
for m in q36 q4; do a=$Q36; [ $m = q4 ] && a=$Q4
    flock 9   # a long prompt first: it brings the model's file into the page cache
    f="--model $W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --dense-type q5_k"; [ $m = q4 ] && f="--model $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
    $E $f --tokens @$W/prompts/plong.ids --max-new 8 > /dev/null 2>&1; say "$m warm: exit $?"
    python3 bench/agentic/agentic.py a3 --runs 3 $a --out $H/a3.jsonl --logs $H/a3-$m.logs; say "$m a3 exit $?"
    flock -u 9; flock 9
    python3 bench/agentic/agentic.py a1 --runs 3 $a --out $H/a1.jsonl --logs $H/a1-$m.logs; say "$m a1 exit $?"
    flock -u 9
done
flock 9; python3 bench/agentic/agentic.py d2 $Q36 --out $H/d2.jsonl --logs $H/d2.logs; say "d2 exit $?"; flock -u 9
say "done"
