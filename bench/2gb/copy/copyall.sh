#!/bin/bash
# copyall.sh - the copy test, all of it, one model after the other: the answers through the server (copytest.py run) and how likely the right copy is,
# token by token (copyprob.sh); every row into bench.db (suites copy and copy-prob).  An hour and three quarters.  Log copy.txt.
W=~/2gbvram; H=$W/copy; T=${TREE:-$H/src}; B=${BUILD:-$W/i5f}; cd $H || exit 1; export PYTHONPATH=$W/pylib TREE=$T BUILD=$B
Q36="$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --dense-type q5_k"; Q4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
exec 9<>$W/bench.lock
[ -x $B/build/fourgbvram_logits_dump ] || { flock 9; nice -n 19 cmake --build $B/build --target fourgbvram_logits_dump -j 10 > build-dump.log 2>&1 || { echo "copy failed: no fourgbvram_logits_dump"; exit 1; }; flock -u 9; }
for m in ${MODELS:-q36 q4}; do M=$Q36 tok=qwen36 d=Qwen3.6; [ $m = q4 ] && M=$Q4 tok=qwen4 d=Qwen4
    flock 9; echo "$(date "+%F %T") $m"; $B/build/strata-fourgbvram --model $M --tokens @$W/prompts/plong.ids --max-new 8 > /dev/null 2>&1; echo "$m warm: exit $?"
    (cd $T && python3 bench/2gb/copy/copytest.py run --engine $B/build/strata-fourgbvram --model $M --tokenizer $W/tok/$tok/tokenizer --out $H/copy-$m.jsonl); echo "$m answers: exit $?"
    flock -u 9
    python3 $T/bench/2gb/ag/ag_record.py copy copy-$m.jsonl "" copy
    MODELS=$m $T/bench/2gb/copy/copyprob.sh; echo "$m probabilities: exit $?"
    python3 $T/bench/2gb/copy/copytest.py prob prob/$d --db > /dev/null
done
cd $T && python3 bench/2gb/copy/copytest.py table $H/copy-*.jsonl > $H/tables.md && python3 bench/2gb/copy/copytest.py prob $H/prob/* >> $H/tables.md
echo "copy done $(date "+%F %T")"
