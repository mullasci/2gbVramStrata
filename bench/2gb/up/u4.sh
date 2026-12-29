#!/bin/bash
# U4, Qwen4 only: the CPU's experts before (OLD) and with the unpacked rows for two tokens and the PolyStrata project's kernels from three on
# (NEW).   u4.sh OLD NEW PART ...
#   prof   the CPU's time a call while c3 is read (STRATA_CPU_PROF)      try    c3 with other shares for the CPU, one run
#   read   prompts of 2,541 and 3,940 tokens, three runs                 long   31,960 tokens, three runs; LISTS chooses the settings
#   write  answers after short prompts and, from saved sessions, after 120,000 tokens, three runs            (suites up-u4old, up-u4new, i4)
W=~/2gbvram; O=$1 N=$2; shift 2; cd "$(dirname "$0")" || exit 1; T=./tiles2.sh; [ -x $T ] || T=./tiles.sh; export STRATA_SNAP_PLACES=1
Q4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
both() { local s; for s in old new; do local e=$O; [ $s = new ] && e=$N; echo "[$s]"; $T $e up-u4$s q4 "$@"; done; }
for p in "$@"; do echo "$(date +%T) $p"; case $p in
prof) for e in $O $N; do flock $W/bench.lock env STRATA_CPU_PROF=1 $e --model $Q4 --tokens @$W/m7/c3.ids --max-new 1 --max-context 40960 2>&1 | grep -E "CPU_PROF|prompt [0-9]+ tokens" | cut -c1-600; done ;;
try)  both c3 9 one one@0.7 one@0.75 16,32 16,32@0.7 16,32@0.75 16,32@0.8 ;;
read) for r in 1 2 3; do both "plong c3" $r ${LISTS:-one 16,32 16,32@0.7}; done ;;
long) for r in 1 2 3; do both a32000 $r ${LISTS:-16,32}; done ;;
write) for s in old new; do e=$O; [ $s = new ] && e=$N; mkdir -p $W/u4$s; ln -sfn "$(dirname $e)" $W/u4$s/build; done
      for r in 1 2 3; do for s in old new; do flock $W/bench.lock true; W4=$W/u4$s/build/strata-fourgbvram; exec 9<>$W/bench.lock; flock 9
        for q in p1 p2 p3 s1 c1 c2 c3; do f=$W/m7/$q.ids; [ -e $f ] || f=$W/m5/$q.ids; ENGINE=$W4 MODEL=$Q4 ./ebench-locked.sh up-u4$s write/$q $r $f --max-new 128 | tail -n 1; done; flock -u 9; exec 9>&-; done; done
      for s in old new; do python3 $W/i4/sess.py run q4 u4-$s u4$s 128 3 a120000; done ;;
esac; done
