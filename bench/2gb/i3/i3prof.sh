#!/bin/bash
# item 3: where Qwen4's prompt read spends its time; an 8,192-token prompt (the first of n32000.ids), 1 token out
set -u
W=~/2gbvram; R=$W/i3; mkdir -p $R; cd $W/m5
E=${E:-$W/ag/build/strata-fourgbvram}; M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
python3 -c "
ids=open('long/n32000.ids').read().replace(',',' ').split(); open('$R/p8k.ids','w').write(','.join(ids[:8192]))"
exec 9>"$W/bench.lock"; flock 9
for tag in ${TAGS:-prof}; do
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -lms 500 > $R/$tag.gpu &
  mon=$!
  (sleep 30; top -b -d 5 -n 6 | grep -E "^%Cpu|strata" ) > $R/$tag.top &
  STRATA_CPU_PROF=1 /usr/bin/time -v $E --model $M --tokens @$R/p8k.ids --max-new 1 --max-context 32768 ${ARGS:-} > $R/$tag.out 2> $R/$tag.err
  echo "$tag exit $?"
  kill $mon; wait 2>/dev/null
  grep -E "^prompt |prompt batches|cpu prof|^cpu" $R/$tag.err | head -20
  awk -F, '{u+=$1; n++} END {print "gpu util mean", u/n}' $R/$tag.gpu
done
