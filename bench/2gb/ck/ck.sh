#!/bin/bash
# ck.sh - the checkpoints where a system prompt ends and where the last message begins (docs/BENCH-2GB.md, Appendix AC), both models:
#   same_from_start.py  an answer that goes on from the first of them is the one read from the first token, to the last digit
#                       (nothing else runs when it is not);
#   agentic.py b3       what another question, another last message and a new chat after a long one read again: three runs
#                       with this commit's engine and server, one with those before it (suites ck-b3 and ck-b3-before);
#   gate_build.sh       the quality gate with this commit's engine and server (suite ck-gate).
# TREE is the repository at the commit measured, built in ~/2gbvram/ck/build (build.sh); OLD and OLDB are the tree and the build
# before it.  About an hour and a half.  PARTS and MODELS choose some of it.  Log ck.txt.
W=~/2gbvram; H=$W/ck; T=${TREE:-$H/src}; OLD=${OLD:-$W/copy/src}; OLDB=${OLDB:-i5f}; cd $T || exit 1; export PYTHONPATH=$W/pylib
say() { echo "$(date "+%F %T") $*"; }
say "start $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epb $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
exec 9<>$W/bench.lock
for p in ${PARTS:-same b3 gate}; do for m in ${MODELS:-q36 q4}; do
    f="--model $W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --dense-type q5_k"; t=qwen36; g=q4km-q5k; n=Qwen3.6
    [ $m = q4 ] && { f="--model $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"; t=qwen4; g=q4-iq2xs; n=Qwen4; }
    case $p in
    same) python3 bench/2gb/ck/same_from_start.py $m ck; rc=$?; say "$m same: exit $rc"; [ $rc = 0 ] || exit 1 ;;   # takes the lock itself, as the gate does
    b3) flock 9   # a long prompt first: it brings the model's file into the page cache
        $H/build/strata-fourgbvram $f --tokens @$W/prompts/plong.ids --max-new 8 > /dev/null 2>&1; say "$m warm: exit $?"
        python3 bench/agentic/agentic.py b3 --runs 1 --serve $OLD --engine $W/$OLDB/build/strata-fourgbvram $f --tokenizer $W/tok/$t/tokenizer --out $H/b3-before.jsonl --logs $H/b3-before-$m.logs; say "$m b3 before: exit $?"
        python3 bench/agentic/agentic.py b3 --runs 3 --engine $H/build/strata-fourgbvram $f --tokenizer $W/tok/$t/tokenizer --out $H/b3.jsonl --logs $H/b3-$m.logs; say "$m b3: exit $?"
        python3 bench/2gb/ag/ag_record.py ck-b3-before $H/b3-before.jsonl $n; python3 bench/2gb/ag/ag_record.py ck-b3 $H/b3.jsonl $n; flock -u 9 ;;
    gate) TREE=$T bash bench/2gb/bench/gate_build.sh ck $g; say "$m gate: exit $?" ;;
    esac
done; done
say "done"
