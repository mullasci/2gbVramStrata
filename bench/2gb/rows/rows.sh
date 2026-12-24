#!/bin/bash
# rows.sh - a copy of a token's input row for each expert task (src: this repository at the commit measured) against the engine
# before it (~/2gbvram/i4r/build, f721f129): the build, the unit test on this CPU, the same bits (bits.py), decode at depth
# (rows.py: five runs without the draft, where a process may be slow from start to end, three with it) and on short prompts, does an
# answer depend on anything but its request (i4/same.py, i4/busy.py), and the quality gate.  It holds bench.lock from the first line
# to the last, so scripts that take it themselves run through nolock.py or without that line.  Each model's series starts with the
# other one's files out of the page cache (drop.py); do not log in while the timed runs go on.  About two hours.  Log rows.txt.
# On 24 December a first build, which copied the rows of prompt batches too, made the runs at depth, same.py, busy.py and the gate; the
# short prompts, bits.py and one more run at each depth (SUITE=rows-final) were made again with the commit's (Appendix Y).
W=~/2gbvram; D=$W/rows; cd $D || exit 1; export PYTHONPATH=$W/pylib
say() { echo "$(date "+%F %T") $*"; }
exec 9<>$W/bench.lock; flock 9; say "start $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epb $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
./build.sh || { say "stopped"; exit 1; }
./unit.sh
sed '/flock 9/d' $W/bench/ebench.sh > ebench-locked.sh; sed '/flock 9/d' $W/bench/gate_build.sh > gate-locked.sh; chmod +x ebench-locked.sh gate-locked.sh
Q4="$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"; Q36="$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"; P="a32000 a64000 a120000"
python3 bits.py i4r rows 2>&1; say "bits done"
cases() { local c=; for p in $P; do c=$c,$1/$p; done; echo ${c#,}; }
for m in q4 q36; do M=$Q4 a= f=${Q4%1-of*}?-of-00002.gguf o=$Q36 n=q36; [ $m = q36 ] && M=$Q36 a="--dense-type q5_k" o=$f f=$Q36 n=q4
    python3 drop.py $o $W/i4/sess/$n*.sess; cat $f $W/i4/sess/$m-a*.sess $W/i4/sess/${m}n-a*.sess > /dev/null   # what this model reads
    build/strata-fourgbvram --model $M $a --tokens @$W/prompts/plong.ids --max-new 8 > /dev/null 2>&1; say "$m warm: exit $?"
    python3 rows.py $(cases ${m}n) 5 i4r,rows; python3 rows.py $(cases $m) 3 i4r,rows; say "$m at depth done"
    for r in 1 2 3; do for p in p1 p2 p3 plong; do for b in i4r rows; do g=128; [ $p = plong ] && g=64
        ENGINE=$W/$b/build/strata-fourgbvram MODEL=$M ./ebench-locked.sh rows-short2 $m/$p/$b $r $W/prompts/$p.ids --max-new $g $a | tail -1
        [ $p = plong ] || ENGINE=$W/$b/build/strata-fourgbvram MODEL=$M ./ebench-locked.sh rows-short2 ${m}n/$p/$b $r $W/prompts/$p.ids --max-new $g $a --no-draft | tail -1
    done; done; done; say "$m short done"
done
export BUILD=rows
for m in q4 q36; do python3 nolock.py $W/i4/same.py $m a120000 2>&1; python3 nolock.py $W/i4/busy.py $m 2>&1; done; say "same and busy done"
for g in q4-iq2xs q4km-q5k; do ./gate-locked.sh rows $g; done
say "done"
