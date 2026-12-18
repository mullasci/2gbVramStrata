#!/bin/bash
# c2prof.sh LABEL - after c2b.sh LABEL: nvprof GPU trace of p2 drafted, 64 tokens, with bin/strata-fourgbvram.LABEL, and
# its analysis.  Out: c2/LABEL-trace.csv, c2/LABEL-prof.txt; c2/LABEL.prof.done.
L=$1; W=~/2gbvram; N=$W/c2
cd $W || exit 1
exec 9>$W/bench.lock; flock 9
M=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file $N/$L-trace.csv \
  $W/bin/strata-fourgbvram.$L --model $M --tokens "$(cat prompts/p2.ids)" --max-new 64 > $N/$L-prof.out 2> $N/$L-prof.err
TPS=$(grep -o "generated 64 tokens [0-9.]*" $N/$L-prof.err | awk '{print $4}')
SPAN=$(python3 -c "print(round(64 / $TPS * 0.95, 3))")
{ tail -1 $N/$L-prof.err; echo "span $SPAN s"; python3 bench/trace_an.py $N/$L-trace.csv $SPAN 64; python3 bench/kshape.py $N/$L-trace.csv $SPAN; } > $N/$L-prof.txt 2>&1
touch $N/$L.prof.done
