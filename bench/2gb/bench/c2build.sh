#!/bin/bash
# c2build.sh - more card-side kernels (section 13): the tests, then the MMQ engine, under the box lock.  Logs in c2/.
W=~/2gbvram; N=$W/c2
mkdir -p $N; rm -f $N/BUILD_DONE
cd $W/2gbVramStrata || exit 1
exec 9>$W/bench.lock; flock 9
t0=$(date +%s)
cmake --build build-sm61 -j20 --target pascal_mmvq_parity fourgbvram_pascal_launches_test mmvq_il_parity mmvq_multi_parity quant_selftest > $N/build-tests.log 2>&1
echo "exit $? after $(( $(date +%s) - t0 )) s" >> $N/build-tests.log
t0=$(date +%s)
cmake --build build-sm61-mmq -j20 --target strata-fourgbvram > $N/build-mmq.log 2>&1
echo "exit $? after $(( $(date +%s) - t0 )) s" >> $N/build-mmq.log
cd build-sm61
for t in fourgbvram_pascal_launches_test pascal_mmvq_parity; do
  echo "== $t" >> $N/test.log; timeout 900 ./$t >> $N/test.log 2>&1; echo "== $t exit $?" >> $N/test.log
done
touch $N/BUILD_DONE
