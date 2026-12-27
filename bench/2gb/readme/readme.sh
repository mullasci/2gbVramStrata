#!/bin/bash
# readme.sh README [BENCH-README] - does the README work as written?  Takes the commands out of its "Try it" and runs them in an empty folder: clone, build,
# tokenizer, server, quality gate, the engine's tests.  Changed on the way only: /models and /path/to, to this machine's folders.  Holds
# bench.lock.  FROM=3 goes on from step 3 in the folder of the run before.  Log readme.txt; every step's output in out/.
set -u
W=~/2gbvram; H=$W/readme; D=$H/try; mkdir -p $H/out $H/blocks $H/models; exec > >(tee -a $H/readme.txt) 2>&1
FROM=${FROM:-1}; [ $FROM = 1 ] && [ -e $D ] && { echo "$D is there already: move it away first"; exit 1; }; mkdir -p $D
curl -s -o /dev/null http://127.0.0.1:8080/ && { echo "port 8080 is taken"; exit 1; }
say() { echo "$(date "+%F %T") $*"; }
ln -sfn $W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf $H/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
(cd $H/blocks && rm -f -- *.bash *.json && python3 $H/blocks.py "$1" "## Try it"); sed -i "s|/models/|$H/models/|g; s|/path/to/2gbVramStrata|$D/2gbVramStrata|g" $H/blocks/*.*
step() { local t0=$SECONDS; say "step $1 ($2)"; (cd "$3" && bash -e -o pipefail $H/blocks/$1.bash) > $H/out/$1.txt 2>&1; local rc=$?; say "step $1: exit $rc, $((SECONDS - t0)) s: $(tail -n 1 $H/out/$1.txt | cut -c1-160)"; return $rc; }
S=$D/2gbVramStrata
[ $FROM -gt 1 ] || step 1 "the source" $D || exit 1
exec 9<>$W/bench.lock; flock 9
[ $FROM -gt 2 ] || step 2 "the build" $S || exit 1
step 3 "the tokenizer" $S || exit 1
cp $H/blocks/4.json $S/strata.json
(cd $S && . .venv/bin/activate && exec setsid bash $H/blocks/5.bash) > $H/out/5.txt 2>&1 < /dev/null & srv=$!
for _ in $(seq 180); do curl -s -m 5 http://127.0.0.1:8080/v1/models > $H/out/models.json && break; kill -0 $srv 2> /dev/null || break; sleep 5; done
say "step 5: the server says $(head -c 200 $H/out/models.json); the web page: $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/)"
step 6 "the quality gate" $S; grep -E '[0-9]+ ?/ ?[0-9]+' $H/out/6.txt | tail -n 2
kill -TERM -- -$srv; sleep 10; kill -KILL -- -$srv 2> /dev/null; wait $srv
for _ in $(seq 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] && break; sleep 2; done
say "the server is stopped; the card holds $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) MiB"
step 7 "the engine's tests" $S; grep -E 'tests passed|Failed|Not Run|Timeout' $H/out/7.txt | tail -n 12
(cd $H/blocks && mkdir -p b && cd b && rm -f -- * && python3 $H/blocks.py ${2:-$S/bench/2gb/README.md} "## The binaries" && sed -i "s|/path/to/llama.cpp|$D/llama.cpp|" 1.bash && cp 1.bash ../b1.bash)
step b1 "the two builds of bench/2gb/README.md" $S; (cd $S && ls -la build-sm61/strata-fourgbvram build-sm61-mmq/strata-fourgbvram)
say "readme.sh done"
