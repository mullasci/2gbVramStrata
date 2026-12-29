#!/bin/bash
# U3: reading prompts, 3 runs each in turn, both models: today ("one"), the size classes, those with a larger share for the CPU, and the newer
# kernels with the size classes.   u3.sh ENGINE NEW-ENGINE     (suites up-u3 and up-u3new; about two hours)
cd "$(dirname "$0")" || exit 1; T=./tiles2.sh; [ -x $T ] || T=./tiles.sh
for r in 1 2 3; do for p in plong c3 a32000; do
  $T "$1" up-u3 q36 $p $r one 16,32 16,32@0.7 16,32@0.75; STRATA_MMQ_WIDTH=max $T "$2" up-u3new q36 $p $r 16,32
  $T "$1" up-u3 q4 $p $r one 16,32 16,32@0.7;             STRATA_MMQ_WIDTH=max $T "$2" up-u3new q4 $p $r 16,32
done; done
