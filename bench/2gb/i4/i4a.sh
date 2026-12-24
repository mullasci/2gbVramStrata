#!/bin/bash
# i4a.sh - item 4's measurements, part 1, with ~/2gbvram/i4/build (the commit without its change to Qwen4's head ring, which
# i4c.sh and i4d.sh have): the build and its tests; the same answer whatever came before and
# whatever way a window goes; short prompts and plong against the build before (rf), decode and a turn's new text at depth:
# 3 runs each, the two builds in turn.  About an hour.
W=~/2gbvram; cd $W/i4 || exit 1
( exec 9<>$W/bench.lock; flock 9
  nice cmake -S src -B build > reconf.log 2>&1
  nice cmake --build build --target strata-fourgbvram fourgbvram_pascal_launches_test fourgbvram_qsa_test fourgbvram_attend_test fourgbvram_cold_feed_test fourgbvram_head_ring_test fourgbvram_logits_dump -j 8 > build-final.log 2>&1; echo "build exit $? $(date +%T)"
  for t in cold_feed head_ring pascal_launches qsa attend; do echo "== fourgbvram_${t}_test"; T=$(find build -name fourgbvram_${t}_test -type f | head -1); $T > t-$t.txt 2>&1; echo "exit $?: $(tail -1 t-$t.txt)"; done )
grep -q "build exit 0" i4a.txt || { grep error build-final.log | head; exit 1; }
for m in q4 q36; do for p in a120000 a64000 a32000; do python3 same.py $m $p | tail -1; done; done
Q4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf; Q36=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; Q2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
short() {   # NAME MODEL ARGS...: p1-p3, c3 (Qwen4) and plong, the builds in turn, after a long prompt that brings the file in
    local n=$1 m=$2 ps="p1 p2 p3 plong"; shift 2; [ $n = q4 ] && ps="p1 p2 p3 c3 plong"
    ENGINE=$W/i4/build/strata-fourgbvram MODEL=$m $W/bench/ebench.sh warmup $n 1 $W/prompts/plong.ids --max-new 8 "$@" > /dev/null
    for r in 1 2 3; do for p in $ps; do for b in rf i4; do
        f=$W/prompts/$p.ids; [ -s $f ] || f=$W/m7/$p.ids; g=128; [ $p = plong ] && g=64
        ENGINE=$W/$b/build/strata-fourgbvram MODEL=$m $W/bench/ebench.sh i4-short $n/$p/$b $r $f --max-new $g "$@" > /dev/null
    done; done; done; echo "short $n done $(date +%T)"; }
short q4 $Q4; short q36-q4km $Q36 --dense-type q5_k; short q36-q2kxl $Q2
P=a32000,a64000,a120000
for m in q4 q36; do python3 sess.py turn $m warm i4 2048 1 a32000 > /dev/null   # brings the model's file back into the page cache
  for r in 1 2 3; do for b in rf i4; do RUN=$r python3 sess.py run $m $b $b 128 1 $P; done; done
  for r in 1 2 3; do for b in rf i4; do RUN=$r python3 sess.py turn $m $b $b 2048 1 $P; done; done; done
echo "i4a done $(date +%T)"
