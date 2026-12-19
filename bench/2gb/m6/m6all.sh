#!/bin/bash
# m6all.sh - M6 in a row: the build, m6r.sh on UD-IQ2_XS (plain, guesses, STRATA_MTP_HNORM=whole; 3 runs), then
# plain against guesses on the other Qwen4 sizes, whose dense weights fit the card as Q5_K (3 runs each), then the long
# contexts (m6long.sh). STEPS picks: build, iq2, sizes, long. Log m6all.txt.
cd ~/2gbvram/m6
S=${STEPS:-build iq2 sizes long}
if [[ " $S " == *" build "* ]]; then
    ./build.sh || exit 1
    grep -q "^built" build.txt || { echo "build failed"; exit 1; }
fi
[[ " $S " == *" iq2 "* ]] && RUNS=3 CFGS="plain draft whole" MODEL=UD-IQ2_XS ./m6r.sh
if [[ " $S " == *" sizes "* ]]; then
    for q in UD-Q2_K_XL UD-Q3_K_XL UD-Q4_K_M; do
        WARM=1 RUNS=3 CFGS="plain draft" MODEL=$q EXTRA="--dense-type q5_k" ./m6r.sh
    done
fi
[[ " $S " == *" long "* ]] && ./m6long.sh
echo "all done $(date)"
