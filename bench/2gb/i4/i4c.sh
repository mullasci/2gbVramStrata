#!/bin/bash
# i4c.sh - item 4's checks, with the commit's own build (~/2gbvram/i4r/build): the test programs, and the same answer from the
# saved sessions (same.py), in a chat (turns.py) and beside other work (busy.py), both models.  Every result is a line in
# i4c.txt.  About an hour and a half.
W=~/2gbvram; cd $W/i4r || exit 1
( exec 9<>$W/bench.lock; flock 9
  nice cmake -S src -B build > reconf.log 2>&1
  nice cmake --build build --target strata-fourgbvram fourgbvram_pascal_launches_test fourgbvram_qsa_test fourgbvram_attend_test fourgbvram_cold_feed_test fourgbvram_head_ring_test fourgbvram_guesses_test fourgbvram_logits_dump -j 8 > build-final.log 2>&1; echo "build exit $? $(date +%T)"
  for t in cold_feed head_ring guesses pascal_launches qsa attend; do T=$(find build -name fourgbvram_${t}_test -type f | head -1); $T > t-$t.txt 2>&1; echo "fourgbvram_${t}_test exit $?: $(tail -1 t-$t.txt)"; done )
grep -q "build exit 0" $W/i4/i4c.txt || { grep error build-final.log | head; echo "i4c done $(date +%T)"; exit 1; }
cd $W/i4; export BUILD=i4r
for m in q4 q36; do for p in a120000 a64000 a32000; do python3 same.py $m $p > same-$m-$p.txt 2>&1; tail -1 same-$m-$p.txt; done; done
echo "i4c same done $(date +%T)"
for m in q4 q36; do for p in a120000 a32000; do python3 turns.py $m $p; done; done
for m in q4 q36; do python3 busy.py $m; done
echo "i4c done $(date +%T)"
