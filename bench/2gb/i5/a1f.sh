#!/bin/bash
# a1f.sh - A1 again with the fix, Qwen4, which did not load without a ring (agentic.py a1, three runs), and what the fix must not
# move: short prompts and plong with the ring, both models, beside i4r, three runs each (suite i5-ring).  It ran with the fix's
# first version (i4f), which does the same in these cases; noring.sh has the others.  About 12 minutes.  Log a1f.txt.
W=~/2gbvram; H=$W/i5; cd $H || exit 1; export PYTHONPATH=$W/pylib
echo "start $(date "+%F %T")"
Q4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf; Q36=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
exec 9<>$W/bench.lock; flock 9
$W/i4f/build/strata-fourgbvram --model $Q4 --tokens @$W/prompts/plong.ids --max-new 8 > /dev/null 2>&1; echo "q4 warm: exit $?"
(cd src && python3 bench/agentic/agentic.py a1 --runs 3 --engine $W/i4f/build/strata-fourgbvram --model $Q4 --tokenizer $W/tok/qwen4/tokenizer --out $H/a1f.jsonl --logs $H/a1f-q4.logs); echo "q4 a1 exit $?"
for m in q4 q36; do M=$Q4 a=; [ $m = q36 ] && M=$Q36 a="--dense-type q5_k"
    [ $m = q36 ] && $W/i4f/build/strata-fourgbvram --model $M $a --tokens @$W/prompts/plong.ids --max-new 8 > /dev/null 2>&1
    for r in 1 2 3; do for p in p2 plong; do for b in i4r i4f; do ENGINE=$W/$b/build/strata-fourgbvram MODEL=$M ./ebench-locked.sh i5-ring $m/$p/$b $r $W/prompts/$p.ids --max-new 64 $a | tail -1; done; done; done; done
flock -u 9
python3 ../ag/ag_record.py i5-a1-fix a1f.jsonl "" a1
echo "done $(date "+%F %T")"
