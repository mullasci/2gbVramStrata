#!/bin/bash
# copydeep.sh - the copy test deep in a conversation (copydeep.py), one model after the other, after copyall.sh.  Two hours and a half: a model
# reads its 119,000 tokens in 24 minutes and writes 36 files.  The saved conversations (deep-MODEL.sess, 2 GB each) stay.  Log deep.txt.
W=~/2gbvram; H=$W/copy; T=${TREE:-$H/src}; B=${BUILD_NAME:-i5f}; cd $T || exit 1; export PYTHONPATH=$W/pylib
until grep -qE "^copy (done|failed)" $H/copy.txt 2> /dev/null; do sleep 10; done
Q36=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; Q4="$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"
exec 9<>$W/bench.lock
for m in ${MODELS:-q36 q4}; do   # the page cache holds one model's files: with both the kernel keeps taking memory back
    flock 9; if [ $m = q36 ]; then python3 $W/rows/drop.py $Q4; cat $Q36 > /dev/null; else python3 $W/rows/drop.py $Q36; cat $Q4 > /dev/null; fi; flock -u 9
    echo "$(date "+%F %T") $m"; python3 bench/2gb/copy/copydeep.py run $m $B; rc=$?; echo "$m deep: exit $rc"
    if [ $m = q36 ]; then python3 bench/2gb/copy/copydeep.py probe q36 $B en.ts head_ring.hpp:1117 | tee $H/probe.txt; fi   # where its copies left the right one on 24 December
done
python3 bench/2gb/copy/copydeep.py table ${MODELS:-q36 q4} > $H/deep.md; cat $H/deep.md
echo "deep done $(date "+%F %T")"
