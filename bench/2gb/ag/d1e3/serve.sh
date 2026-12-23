#!/bin/bash
# the server for D1/E3, reachable from the PC; runs until ~/2gbvram/ag/d1e3/RUN is removed
cd ~/2gbvram/2gbVramStrata
export PYTHONPATH=$HOME/2gbvram/pylib
D=~/2gbvram/ag/d1e3
touch $D/RUN
sed "s|~/|$HOME/|g" $D/strata.json > $D/strata.here.json   # the server takes whole paths
exec 9>$HOME/2gbvram/bench.lock; flock 9
setsid python3 -m serve.server --engine strata --config $D/strata.here.json --port 8097 --host 0.0.0.0 > $D/server.log 2>&1 < /dev/null &
P=$!
while [ -e $D/RUN ] && kill -0 $P 2>/dev/null; do sleep 10; done
kill -- -$P 2>/dev/null; sleep 20; kill -9 -- -$P 2>/dev/null
echo "serve done $(date)" >> $D/server.log
