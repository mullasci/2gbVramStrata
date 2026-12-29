#!/bin/bash
# U5 further: Qwen3.6 in windows of 2 and 3 (short prompts), and Qwen4 with the card's own settings after long prompts, window 2 against the
# new default of 3.   u5d.sh ENGINE q36|q4long RUNS     (suite up-u5)
W=~/2gbvram; export ENGINE=$1; exec 9<> $W/bench.lock; cd "$(dirname "$0")" || exit 1
one() { flock 9; ./ebench-locked.sh up-u5 "$@" | tail -n 1; flock -u 9; }
for r in $(seq "$3"); do case $2 in
q36) export MODEL=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf STRATA_SNAP_PLACES=1; for p in p1 p2 p3 plong; do f=$W/prompts/$p.ids
     for w in 2 3; do one q36-$p/$w $r $f --max-new 128 --dense-type q5_k --window $w; done; done ;;
q4long) export MODEL=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf; for p in plong a32000 a64000 a120000; do f=$W/m7/$p.ids; [ -e $f ] || f=$W/prompts/$p.ids
     for w in 2 3; do one $p/$w $r $f --max-new 128 --max-context 131072 $([ $w = 2 ] && echo --window 2); done; done ;;
esac; done
