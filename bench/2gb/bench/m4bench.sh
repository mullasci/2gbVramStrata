#!/bin/bash
# m4bench.sh - build the Pascal parity test, check it and time the kernels (--bench), under the box lock
cd ~/2gbvram/2gbVramStrata || exit 1
L=~/2gbvram/m4c/bench.log; rm -f ~/2gbvram/m4c/BENCH_DONE
exec 9>~/2gbvram/bench.lock; flock 9
cmake --build build-sm61 -j20 --target pascal_mmvq_parity > ~/2gbvram/m4c/bench-build.log 2>&1
echo "build exit $?" > $L
cuobjdump --dump-resource-usage build-sm61/CMakeFiles/strata_kernels.dir/src/kernels/cuda/native_mmvq.cu.o 2>/dev/null | grep -A1 "pmv" | grep -E "Function|REG" | paste - - | sed -E "s/^.*pmv([0-9]k[0-9]*[^ ]*)EEEv.*REG:([0-9]+).*LOCAL:([0-9]+).*/\1 reg \2 local \3/" >> $L
./build-sm61/pascal_mmvq_parity >> $L 2>&1; echo "parity exit $?" >> $L
./build-sm61/pascal_mmvq_parity --bench >> $L 2>&1; echo "bench exit $?" >> $L
touch ~/2gbvram/m4c/BENCH_DONE
