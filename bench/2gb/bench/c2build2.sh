#!/bin/bash
# c2build2.sh - section 13's second build (the Pascal pair): keep the first engine as bin/strata-fourgbvram.c2a, build
# the tests and the MMQ engine again, run the tests and both benches, then one decode of p2 with each binary.
W=~/2gbvram; N=$W/c2
rm -f $N/BUILD2_DONE
cd $W/2gbVramStrata || exit 1
exec 9>$W/bench.lock; flock 9
cp build-sm61-mmq/strata-fourgbvram $W/bin/strata-fourgbvram.c2a
t0=$(date +%s)
cmake --build build-sm61 -j20 --target pascal_mmvq_parity fourgbvram_pascal_launches_test > $N/build2-tests.log 2>&1
echo "exit $? after $(( $(date +%s) - t0 )) s" >> $N/build2-tests.log
t0=$(date +%s)
cmake --build build-sm61-mmq -j20 --target strata-fourgbvram > $N/build2-mmq.log 2>&1
echo "exit $? after $(( $(date +%s) - t0 )) s" >> $N/build2-mmq.log
cp build-sm61-mmq/strata-fourgbvram $W/bin/strata-fourgbvram.c2b
cd build-sm61
: > $N/test2.log
for t in pascal_mmvq_parity fourgbvram_pascal_launches_test; do
  echo "== $t" >> $N/test2.log; timeout 900 ./$t >> $N/test2.log 2>&1; echo "== $t exit $?" >> $N/test2.log
done
./pascal_mmvq_parity --bench > $N/bench-mmvq.log 2>&1
./fourgbvram_pascal_launches_test --bench > $N/bench-launches.log 2>&1
cd $W
M=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
for b in m3c c2a c2b; do
  $W/bin/strata-fourgbvram.$b --model $M --tokens "$(cat prompts/p2.ids)" --max-new 128 > $N/quick-$b.out 2> $N/quick-$b.err
done
touch $N/BUILD2_DONE
