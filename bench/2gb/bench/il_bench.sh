#!/bin/bash
exec 9>~/2gbvram/bench.lock; flock 9
cd ~/2gbvram/2gbVramStrata/build-sm61
MMVQ_IL_TMIN=1 MMVQ_IL_TMAX=2 ./mmvq_il_parity --bench --emit-table > ~/2gbvram/m4c/il_bench.txt 2>&1
echo "exit $?" >> ~/2gbvram/m4c/il_bench.txt
touch ~/2gbvram/m4c/IL_DONE
