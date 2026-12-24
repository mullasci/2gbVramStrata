#!/bin/bash
# i4d.sh - item 4's measurements, part 3, with the commit's own build and after i4c.sh.  First what does not measure speed:
# Qwen4's quality gate, and Qwen3.6's sessions without its draft.  Then, once other programs leave the CPU alone: Qwen4 with its
# draft again, both builds in turn (runs 5 to 7); a fourth run for each of the three that had found the model's file partly out
# of the page cache; decode without the draft; the other Qwen4 files, which fill the card further, one run each; and the whole
# prompts, as item 3 measured the build before (bench/2gb/i3/i3long.sh).  About five and a half hours.
W=~/2gbvram; cd $W/i4 || exit 1; unset BUILD
until grep -q "^i4c done" i4c.txt; do sleep 5; done
grep -qE "DIFFER|FAIL|build exit [1-9]|Traceback|^ERR" i4c.txt && { echo "i4d stopped: a check failed"; exit 1; }
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf; Q36=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
eb() { ENGINE=$W/$1/build/strata-fourgbvram MODEL=$M $W/bench/ebench.sh $2 $3 $4 $5 --max-new $6 "${@:7}" | tail -1; }
P=a32000,a64000,a120000
$W/bench/gate_build.sh i4r q4-iq2xs
echo "i4d gate done $(date +%T)"
python3 sess.py make q36n i4r
until [ "$(cut -d. -f1 /proc/loadavg)" -lt 2 ]; do sleep 10; done
echo "i4d timed runs start $(date +%T)"
python3 sess.py turn q4 warm i4r 2048 1 a32000 > /dev/null
for r in 5 6 7; do for b in rf i4r; do RUN=$r python3 sess.py run q4 $b $b 128 1 $P; done; done
for r in 5 6 7; do for p in p1 p2 p3 c3 plong; do for b in rf i4r; do f=$W/prompts/$p.ids; [ -s $f ] || f=$W/m7/$p.ids; g=128; [ $p = plong ] && g=64; eb $b i4-short q4/$p/$b $r $f $g; done; done; done
eb rf i4-plain q4/p2/rf 4 $W/prompts/p2.ids 128 --no-draft; eb i4r i4-plain q4/p2/i4 4 $W/prompts/p2.ids 128 --no-draft
for r in 1 2 3; do RUN=$r python3 sess.py run q4n rf rf 128 1 $P; RUN=$r python3 sess.py run q4n i4 i4r 128 1 $P; done
echo "i4d Qwen4 done $(date +%T)"
python3 sess.py turn q36 warm i4r 2048 1 a32000 > /dev/null
export RUN=4; python3 sess.py run q36 rf rf 128 1 a64000; python3 sess.py run q36 i4 i4r 128 1 a64000
python3 sess.py turn q36 rf rf 2048 1 a32000,a64000; python3 sess.py turn q36 i4 i4r 2048 1 a32000,a64000; unset RUN
for r in 1 2 3; do RUN=$r python3 sess.py run q36n rf rf 128 1 $P; RUN=$r python3 sess.py run q36n i4 i4r 128 1 $P; done
echo "i4d Qwen3.6 done $(date +%T)"
for f in UD-Q2_K_XL UD-Q3_K_XL UD-Q4_K_M; do for t in "warm $W/prompts/plong.ids" "p2 $W/prompts/p2.ids" "p5k $W/m5/long/p5k.ids" "plong $W/prompts/plong.ids"; do set -- $t
  ENGINE=$W/i4r/build/strata-fourgbvram MODEL=$W/models/Qwen4-35B-A3B-$f-00001-of-00002.gguf $W/bench/ebench.sh i4-others q4-$f/$1 1 $2 --max-new 64 --dense-type q5_k | tail -1; done; done
echo "i4d other files done $(date +%T)"
E=$W/i4r/build/strata-fourgbvram; L=$W/m5/long
sed "s|R=\$W/i3/long|R=\$W/i4/long|" $W/i3/i3long.sh > i4long.sh; chmod +x i4long.sh
PLAN=$(for m in q4 q36; do a="--model $M"; [ $m = q36 ] && a="--model $Q36 --dense-type q5_k"; echo "$m-new-4k|$E|$a|$W/i3/p4k.ids|3"; for n in 32 64 120; do echo "$m-new-${n}k|$E|$a|$L/n${n}000.ids|3"; done; done) ./i4long.sh
echo "i4d done $(date +%T)"
