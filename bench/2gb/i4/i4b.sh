#!/bin/bash
# i4b.sh - item 4's measurements, part 2, with ~/2gbvram/i4/build: p2 without the draft, a profile of decode at 119,960 tokens,
# the kernels' benches, and the quality gate for both models.  About an hour.
W=~/2gbvram; cd $W/i4 || exit 1
until grep -q "^i4a done" i4a.txt; do sleep 5; done
Q4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf; Q36=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; Q2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
plain() { local n=$1 m=$2; shift 2; ENGINE=$W/i4/build/strata-fourgbvram MODEL=$m $W/bench/ebench.sh warmup $n 1 $W/prompts/plong.ids --max-new 8 "$@" > /dev/null
  for r in 1 2 3; do for b in rf i4; do ENGINE=$W/$b/build/strata-fourgbvram MODEL=$m $W/bench/ebench.sh i4-plain $n/p2/$b $r $W/prompts/p2.ids --max-new 128 --no-draft "$@" > /dev/null; done; done; }
plain q36-q2kxl $Q2; plain q36-q4km $Q36 --dense-type q5_k
I=/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter
for m in q36 q4; do [ $m = q4 ] && plain q4 $Q4
  for b in rf i4; do for n in 1 65; do rm -f end-$m-$b-$n.*; PREFIX="nsys profile --trace=cuda --sample=none --cpuctxsw=none -o $W/i4/end-$m-$b-$n" python3 sess.py run $m prof-$b-$n $b $n 1 a120000 STRATA_WAY=whole > end-$m-$b-$n.txt 2>&1; nice $I -i end-$m-$b-$n.qdstrm > /dev/null 2>&1; done
    echo "== $m $b"; python3 prof.py end-$m-$b-1.nsys-rep end-$m-$b-65.nsys-rep 64; python3 line.py end-$m-$b-65.nsys-rep 2> /dev/null | tail -1; done; done > profiles64.txt
for b in rf i4; do echo "== $b"; python3 pieces.py end-q36-$b-65.sqlite; done > pieces.txt
( exec 9<>$W/bench.lock; flock 9; for b in rf i4 rf i4; do echo "== $b"; for t in pascal_launches qsa; do $(find $W/$b/build -name fourgbvram_${t}_test -type f | head -1) --bench | grep -E "attend|queries"; done; done ) > benches.txt 2>&1
$W/bench/gate_build.sh i4 q4-iq2xs; $W/bench/gate_build.sh i4 q4km-q5k
echo "i4b done $(date +%T)"
