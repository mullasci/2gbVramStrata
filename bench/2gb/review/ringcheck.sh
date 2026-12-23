#!/bin/bash
# the head ring, started again at each request: (1) history: ringhist.py with the new build, a request before and after others; (2) one request a
# process, the new build against the old: the same tokens and the same logits (--top-probs), p1-p3, c1, s1; (3) speed:
# 3 runs each, interleaved, new and old.  Usage: ringcheck.sh hist|same|speed
W=~/2gbvram; D=$W/rf/check; mkdir -p $D; cd $D
N=$W/rf/build/strata-fourgbvram; O=$W/i3/build/strata-fourgbvram; M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
case $1 in
hist) python3 $W/review/ringhist.py rf ;;
same) exec 9<>$W/bench.lock; flock 9
  for p in p1 p2 p3 c1 s1; do f=$W/prompts/$p.ids; [ -s $f ] || f=$W/m7/$p.ids
    for b in new old; do e=$N; [ $b = old ] && e=$O
      $e --model $M --tokens @$f --max-new 64 --max-context 8192 --top-probs 5 > $p-$b.out 2> $p-$b.err; done
    cmp -s $p-new.out $p-old.out && t=same || t=DIFFER
    diff <(grep "^top " $p-new.err) <(grep "^top " $p-old.err) > /dev/null && l=same || l=DIFFER
    echo "$p: tokens $t, top-5 probabilities $l ($(grep -c "^top " $p-new.err) steps), $(tr ',' '\n' < $p-new.out | wc -l) tokens"
  done ;;
speed) for r in 1 2 3; do for p in p1 p2 p3 c3; do f=$W/prompts/$p.ids; [ -s $f ] || f=$W/m7/$p.ids
    ENGINE=$N MODEL=$M $W/bench/ebench.sh ring-fix $p/new $r $f --max-new 128 > /dev/null
    ENGINE=$O MODEL=$M $W/bench/ebench.sh ring-fix $p/old $r $f --max-new 128 > /dev/null; done; done ;;
esac
echo "$1 done $(date +%T)"
