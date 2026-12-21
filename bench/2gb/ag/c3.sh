#!/bin/bash
# agc3.sh - C3 on Qwen4 again with the n-gram fix (run 2 of the first had failed on the reused prompt), then the
# ag build's answers on p1-p3 and c1 against M7's plain greedy ones.
set -u
W=$HOME/2gbvram; cd $W/2gbVramStrata; export PYTHONPATH=$W/pylib
E=$W/ag/build/strata-fourgbvram; O=$W/ag
say() { echo "$(date "+%F %T") $*"; }
(
exec 9>"$W/bench.lock"; flock 9
say "start $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epb $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
python3 bench/agentic/agentic.py c3 --engine $E --model $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
    --tokenizer $W/tok/qwen4/tokenizer --out $O/c3fix.jsonl --logs $O/c3fix.logs; say "c3 exit $?"
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
for p in p1 p2 p3 c1; do
    ids=$W/m5/$p.ids; n=128; case $p in c*) ids=$W/m7/$p.ids; n=256;; esac
    for c in plain ring; do
        f=""; [ $c = plain ] && f=--no-draft
        $E --model $M --tokens @$ids --max-new $n $f > $O/chk-$p-$c.out 2> $O/chk-$p-$c.err
        cmp -s $O/chk-$p-$c.out $W/m7/m7r/$p-plain-1/out && s=same || s=DIFF
        say "check $p $c: $s as M7's plain | $(grep -o "generated [0-9]* tokens [0-9.]* tok/s" $O/chk-$p-$c.err)"
    done
done
say done
)
