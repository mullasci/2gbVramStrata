#!/bin/bash
exec 9>~/2gbvram/bench.lock; flock 9
cd ~/2gbvram/2gbVramStrata && cmake --build build-sm61 --target mmvq_il_parity -j 20 > ~/2gbvram/m4c/build_il.log 2>&1
echo "exit $?" >> ~/2gbvram/m4c/build_il.log
touch ~/2gbvram/m4c/BUILD_IL_DONE
