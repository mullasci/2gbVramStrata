#!/bin/bash
# m3build.sh - the M3 merge's builds, under the box's lock: the MMQ engine, then Strata's own engine and the CPU tests
cd ~/2gbvram/2gbVramStrata || exit 1
rm -f ~/2gbvram/m3-build.done
exec 9>~/2gbvram/bench.lock; flock 9
t0=$(date +%s)
cmake --build build-sm61-mmq -j10 --target strata-fourgbvram > ~/2gbvram/m3-build-mmq.log 2>&1; echo "exit $? after $(( $(date +%s) - t0 )) s" >> ~/2gbvram/m3-build-mmq.log
t0=$(date +%s)
cmake --build build-sm61 -j10 --target strata-fourgbvram fourgbvram_cpu_x4_test quant_selftest fourgbvram_workers_test > ~/2gbvram/m3-build-own.log 2>&1; echo "exit $? after $(( $(date +%s) - t0 )) s" >> ~/2gbvram/m3-build-own.log
touch ~/2gbvram/m3-build.done
