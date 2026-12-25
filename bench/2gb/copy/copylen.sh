#!/bin/bash
# copylen.sh PART... - the copy test at other lengths and in other readings of the same conversation (copylen.py), after copydeep.sh: from which length on does
# Qwen3.6 copy wrongly, how much does another reading change, and do attention caches in 16 bits help?  2,048 of their cells on the card but in `rings`, as in
# 16 bits 4,096 go to RAM.  Log len.txt.  Parts, and their minutes on the ML350:
#   steps    the eight lengths, read in steps, in 8 and in 16 bits: how likely the right token is at seven places; in 16 bits the nine greedy copies too   (90)
#   whole    every token of four right copies at the four shortest lengths, in 8 and in 16 bits                                                            (76)
#   once     the full length read in one go, and the nine greedy copies                                                                                    (38)
#   rings    `whole` in 8 bits with 4,096 cells on the card, and with none                                                                                 (95)
#   q4       `once` with Qwen4                                                                                                                             (33)
#   again    from copydeep.sh's saved conversation, but the agent reads the file again right before it writes it: the nine greedy copies                   (13)
#   q4steps  `steps` with Qwen4 in 8 bits, with the nine greedy copies                                                                                     (39)
W=~/2gbvram; H=$W/copy; T=${TREE:-$H/src}; B=${BUILD_NAME:-i5f}; M=$W/models; Q36=$M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; Q4="$M/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf $M/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf"
cd $T/bench/2gb/copy || exit 1; export PYTHONPATH=$W/pylib
say() { echo "$(date "+%F %T") $*"; }
model() { [ "$IN" = $1 ] && return; IN=$1; exec 9<>$W/bench.lock; flock 9   # the page cache holds one model's files
    if [ $1 = q36 ]; then python3 $W/rows/drop.py $Q4; cat $Q36 > /dev/null; else python3 $W/rows/drop.py $Q36; cat $Q4 > /dev/null; fi; flock -u 9; }
run() { model $1; say "$*"; python3 copylen.py run $1 $B "${@:2}"; echo "exit $?"; }
for part in "$@"; do
    case $part in
    steps) run q36 q8_0 -- --kv-resident 2048; run q36 fp16 --copies -- --kv-resident 2048
        python3 copylen.py table q36-q8_0 q36-fp16; python3 copydeep.py table q36-fp16 ;;
    whole) for kv in q8_0 fp16; do run q36 $kv --after 0,1,2,4 --whole -- --kv-resident 2048; python3 copylen.py take q36 $H/whole-q36-$kv.tsv $kv --record; done ;;
    once) run q36 q8_0 --after 21 --copies --name once -- --kv-resident 2048; python3 copydeep.py table q36-q8_0-once ;;
    rings) for r in "ring4096 4096" "noring 0"; do set -- $r; run q36 q8_0 --after 0,1,2,4 --whole --name $1 -- --kv-resident $2; python3 copylen.py take q36 $H/whole-q36-q8_0-$1.tsv q8_0-$1 --record; done ;;
    q4) run q4 q8_0 --after 21 --copies --name once -- --kv-resident 2048; python3 copydeep.py table q4-q8_0-once ;;
    again) model q36; say again; python3 copydeep.py run q36 $B --again --seeds 0; echo "exit $?"; python3 copydeep.py table q36-again ;;
    q4steps) run q4 q8_0 --copies -- --kv-resident 2048; python3 copylen.py table q4-q8_0; python3 copydeep.py table q4-q8_0 ;;
    *) echo "no part $part"; exit 2 ;;
    esac
done
say "done: $*"
