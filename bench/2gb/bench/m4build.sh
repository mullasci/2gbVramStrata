#!/bin/bash
# m4build.sh - the card-side builds (Pascal products), under the box lock: the MMQ engine, then Strata own engine
cd ~/2gbvram/2gbVramStrata || exit 1
rm -f ~/2gbvram/m4c/build.done
exec 9>~/2gbvram/bench.lock; flock 9
t0=$(date +%s)
cmake --build build-sm61-mmq -j20 --target strata-fourgbvram > ~/2gbvram/m4c/build-mmq.log 2>&1; echo "exit $? after $(( $(date +%s) - t0 )) s" >> ~/2gbvram/m4c/build-mmq.log
t0=$(date +%s)
cmake --build build-sm61 -j20 --target strata-fourgbvram quant_selftest > ~/2gbvram/m4c/build-own.log 2>&1; echo "exit $? after $(( $(date +%s) - t0 )) s" >> ~/2gbvram/m4c/build-own.log
touch ~/2gbvram/m4c/build.done
