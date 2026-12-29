#!/bin/bash
# The engine as decided on 29 December (size classes 16,32 and a CPU share of 0.70 as a small card's defaults, U4's CPU products, U5):
# decide.sh BUILD BEFORE TREE     PARTS chooses.  Log decide.txt.
#   BUILD   the decided engine's build folder     BEFORE   U5's (b96ecb55)     TREE   the source whose server and scripts to use
#   unit    the CPU products' test                                                                                         1 min
#   bits    the defaults against BEFORE given the same settings by hand: the same tokens and probabilities, both models   10 min
#   read    prompts of 2,541 and 3,940 tokens, 3 runs each, BEFORE and BUILD in turn, no settings given (suites up-dec0, up-dec1)   20 min
#   same    an answer from a checkpoint against the same read from the start, both models                                 15 min
#   gate    the quality gate, both models                                                                                 27 min
W=~/2gbvram; D=$(realpath "$1") O=$(realpath "$2") R=$(realpath "$3"); cd "$(dirname "$0")" || exit 1; export PYTHONPATH=$W/pylib
mkdir -p $W/dec $W/decold/build; ln -sfn $D $W/dec/build
printf '#!/bin/bash\nSTRATA_FOURGBVRAM_STAGED_TILES=16,32 exec %s "$@" --cpu-share 0.7\n' $O/strata-fourgbvram > $W/decold/build/strata-fourgbvram; chmod +x $W/decold/build/strata-fourgbvram
for p in ${PARTS:-unit bits read same gate}; do echo "$(date "+%F %T") $p"; case $p in
unit) flock $W/bench.lock $D/fourgbvram_cpu_experts_test 2>&1 | tail -n 3 ;;
bits) flock $W/bench.lock python3 $R/bench/2gb/rows/bits.py decold dec ;;
read) for r in 1 2 3; do for m in q36 q4; do ./tiles.sh $O/strata-fourgbvram up-dec0 $m "plong c3" $r default; ./tiles.sh $D/strata-fourgbvram up-dec1 $m "plong c3" $r default; done; done ;;
same) for m in q36 q4; do python3 $R/bench/2gb/ck/same_from_start.py $m dec; done ;;
gate) for m in q4km-q5k q4-iq2xs; do TREE=$R bash $R/bench/2gb/bench/gate_build.sh dec $m; done ;;
esac; done 2>&1 | tee -a decide.txt; echo "$(date "+%F %T") done" | tee -a decide.txt
