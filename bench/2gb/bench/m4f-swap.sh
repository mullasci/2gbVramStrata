#!/bin/bash
# m4f-swap.sh - when m4f.sh has done chunk cpp (10 rows in kl.tsv), stop its process group and run m4f2.sh on the rest.
N=~/2gbvram/m4f
until [ "$(cut -f1 $N/kl.tsv | grep -c "^cpp$")" -ge 10 ]; do sleep 5; done
kill -- -420445 2>/dev/null; sleep 5
pgrep -g 420445 > /dev/null && { sleep 10; kill -9 -- -420445 2>/dev/null; }
rm -f $N/eng-*.f32 $N/ref.f32 $N/ref-q4.f32
echo "$(date "+%F %T") m4f.sh stopped after chunk cpp: m4f2.sh takes shell en de zh json" >> $N/log.txt
exec ~/2gbvram/bench/m4f2.sh shell en de zh json
