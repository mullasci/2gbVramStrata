#!/bin/bash
# noring.sh [quick] - the engine without a ring for its attention caches, which a small card has when the context is no longer than
# 4,096 tokens or with --kv-resident 0: does it load, read a prompt and answer the same in the builds before item 4 (rf), at
# item 4 (i4r), with the first version of item 5's fix (i4f) and with the fix (i5f)?  BUILDS picks others.  Both models, with the
# draft and without, greedy; one run each into bench.db (suite i5-noring).  quick: only whether Qwen4 with its draft loads.
# bench.lock is held throughout: ebench.sh without its own.
W=~/2gbvram; H=$W/i5; cd $H || exit 1; sed '/flock 9/d' $W/bench/ebench.sh > ebench-locked.sh; chmod +x ebench-locked.sh
Q4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf; Q36=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
BUILDS=${BUILDS:-rf i4r i4f i5f}
exec 9<>$W/bench.lock; flock 9; echo "start $(date "+%F %T")"
if [ "${1:-}" = quick ]; then
    for c in 2048 4096 "16384 --kv-resident 0" "131072 --kv-resident 0"; do for b in $BUILDS; do
        $W/$b/build/strata-fourgbvram --model $Q4 --tokens @$W/prompts/p2.ids --max-new 8 --max-context $c > nr.out 2> nr.err < /dev/null; rc=$?
        echo "Qwen4 | context $c | $b | exit $rc | $(cut -c1-60 nr.out) | $(grep "no VRAM for" nr.err | grep -v recorded | tail -1 | cut -c1-120)"
    done; done
else
    for m in q4 q36; do M=$Q4 a=; [ $m = q36 ] && M=$Q36 a="--dense-type q5_k"
        $W/${BUILDS##* }/build/strata-fourgbvram --model $M $a --tokens @$W/prompts/plong.ids --max-new 8 > /dev/null 2>&1; echo "$m warm: exit $?"
        for d in "" --no-draft; do for c in "2048 s1 $W/m7/s1.ids" "4096 plong $W/prompts/plong.ids" "16384 p5k $W/m5/long/p5k.ids --kv-resident 0" "131072 p7k $W/m5/long/p7k.ids --kv-resident 0"; do
            set -- $c; for b in $BUILDS; do
                ENGINE=$W/$b/build/strata-fourgbvram MODEL=$M ./ebench-locked.sh i5-noring $m${d:+n}/$1-$2/$b 1 $3 --max-new 64 --max-context $1 $4 $5 $a $d | tail -1
            done; done; done; done
fi
echo "done $(date "+%F %T")"
