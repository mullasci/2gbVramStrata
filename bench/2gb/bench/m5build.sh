#!/bin/bash
# m5build.sh - the working tree's engine (MMQ build) and logits dump; log m5/build*.log; then m5/BUILT (exit codes)
W=~/2gbvram; N=$W/m5; cd $W/2gbVramStrata || exit 1
rm -f $N/BUILT
t0=$(date +%s)
nice -n 5 cmake --build build-sm61-mmq -j16 --target strata-fourgbvram > $N/build-mmq.log 2>&1; a=$?
nice -n 5 cmake --build build-sm61 -j16 --target fourgbvram_logits_dump > $N/build-dump.log 2>&1; b=$?
echo "engine $a dump $b after $(( $(date +%s) - t0 )) s" > $N/BUILT
