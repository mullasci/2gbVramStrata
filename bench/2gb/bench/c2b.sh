#!/bin/bash
# c2b.sh LABEL - a section 13 build: the tests and the MMQ engine (bin/strata-fourgbvram.LABEL), the tests, both
# benches, one decode of p2.  Logs c2/LABEL-*; c2/LABEL.done at the end.
L=$1; W=~/2gbvram; N=$W/c2
rm -f $N/$L.done
cd $W/2gbVramStrata || exit 1
exec 9>$W/bench.lock; flock 9
t0=$(date +%s)
cmake --build build-sm61 -j20 --target pascal_mmvq_parity fourgbvram_pascal_launches_test > $N/$L-build-tests.log 2>&1
echo "exit $? after $(( $(date +%s) - t0 )) s" >> $N/$L-build-tests.log
t0=$(date +%s)
cmake --build build-sm61-mmq -j20 --target strata-fourgbvram > $N/$L-build-mmq.log 2>&1
echo "exit $? after $(( $(date +%s) - t0 )) s" >> $N/$L-build-mmq.log
cp build-sm61-mmq/strata-fourgbvram $W/bin/strata-fourgbvram.$L
cd build-sm61
: > $N/$L-test.log
for t in pascal_mmvq_parity fourgbvram_pascal_launches_test; do
  echo "== $t" >> $N/$L-test.log; timeout 900 ./$t >> $N/$L-test.log 2>&1; echo "== $t exit $?" >> $N/$L-test.log
done
./pascal_mmvq_parity --bench > $N/$L-bench-mmvq.log 2>&1
./fourgbvram_pascal_launches_test --bench > $N/$L-bench-launches.log 2>&1
cd $W
M=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
$W/bin/strata-fourgbvram.$L --model $M --tokens "$(cat prompts/p2.ids)" --max-new 128 > $N/$L-quick.out 2> $N/$L-quick.err
touch $N/$L.done
