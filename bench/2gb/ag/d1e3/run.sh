#!/bin/bash
# D1 x3 then E3 x3 for Qwen4 against ag/d1e3/serve.sh on the box, one client at a time: run it once, in the foreground
S=C:/Users/marco/AppData/Local/Temp/claude/s/450162337818/scratchpad/q4d1e3
R=C:/Users/marco/OneDrive/Documents/DevelopmentStuff/2gbVramStrata
B="ssh -o BatchMode=yes -o ConnectTimeout=30 mullasci@172.16.1.85"
say(){ echo "$(date '+%F %T') $*" | tee -a $S/log.txt; }
# (the gate ran before this, see gate.sh)
timeout 60 $B 'cd ~/2gbvram/ag/d1e3 && setsid -f bash -c "./serve.sh > serve.out 2>&1" < /dev/null > /dev/null 2>&1'
for i in $(seq 1 90); do curl -s -m 5 http://172.16.1.85:8097/v1/models > /dev/null && break; sleep 10; done
say "server up"
for set in d1 e3; do for run in 1 2 3; do
  say "$set run $run start"
  (cd $R && python bench/agentic/claude_tasks.py --base-url http://172.16.1.85:8097 --model qwen4 --set $set --out $S/$set-r$run.jsonl) >> $S/$set-r$run.txt 2>&1
  say "$set run $run exit $? passed $(grep -c '"pass": true' $S/$set-r$run.jsonl)/$(wc -l < $S/$set-r$run.jsonl)"
done; done
timeout 60 $B 'rm -f ~/2gbvram/ag/d1e3/RUN'
say "done"
