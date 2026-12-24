#!/bin/bash
# i5.sh - item 5, all of it, in the order it ran on 24 December: A3, A1 and D2 (i5a.sh), E2 (e2.sh), A3 with the server's
# "warm_start" (i5w.sh), and the check of the fix of what A1 found (noring.sh, a1f.sh), with every row into bench.db.  The builds:
# ~/2gbvram/rf (1f9281f9), i4r (f721f129), i4f (the same with a first version of the fix, never committed) and i5f (this commit, its
# tree in i5f/src); src is this repository at f721f129 with this commit's bench/agentic/agentic.py.  About five hours.
cd ~/2gbvram/i5 || exit 1
./i5a.sh > i5a.txt 2>&1
for t in a1 a3 d2; do python3 ../ag/ag_record.py i5-$t $t.jsonl "" $t; done
[ -s e2.ids ] || PYTHONPATH=~/2gbvram/pylib python3 e2text.py src
./e2.sh > e2.out 2>&1
python3 e2sum.py e2 --db > e2/tables.md
./i5w.sh > i5w.txt 2>&1
./noring.sh > noring.txt 2>&1
./a1f.sh > a1f.txt 2>&1
echo "i5 done $(date +%T)"
