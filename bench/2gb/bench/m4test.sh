#!/bin/bash
# m4test.sh - the kernel tests after the Pascal products: build them, then run them, under the box lock.  Log: m4c/test.log
cd ~/2gbvram/2gbVramStrata || exit 1
L=~/2gbvram/m4c/test.log; rm -f ~/2gbvram/m4c/TEST_DONE
exec 9>~/2gbvram/bench.lock; flock 9
cmake --build build-sm61 -j20 --target pascal_mmvq_parity mmvq_il_parity mmvq_multi_parity quant_selftest > ~/2gbvram/m4c/test-build.log 2>&1
echo "build exit $?" > $L
cd build-sm61
for t in pascal_mmvq_parity mmvq_multi_parity mmvq_il_parity quant_selftest; do
  echo "== $t" >> $L
  timeout 900 ./$t >> $L 2>&1; echo "== $t exit $?" >> $L
done
touch ~/2gbvram/m4c/TEST_DONE
