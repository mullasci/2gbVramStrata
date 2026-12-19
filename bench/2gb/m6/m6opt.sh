#!/bin/bash
# m6opt.sh - M6's VRAM options (CONFIGS: lines of name|env|flags), one run each: the 5,068-token prompt (prompt read) and p2 (decode, 128 tokens).
set -u
W=~/2gbvram; E=$W/m6/build/strata-fourgbvram; R=$W/m6/opt; mkdir -p $R; LOG=$R/log.txt
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG"; }
(
exec 9>"$W/bench.lock"; flock 9
while IFS='|' read -r name envs args; do
    for p in p5k p2; do
        ids=$W/m5/$p.ids; [ $p = p5k ] && ids=$W/m5/long/p5k.ids
        n=128; [ $p = p5k ] && n=32
        d=$R/$name-$p; mkdir -p $d
        env $envs $E --model $M --tokens @$ids --max-new $n $args > $d/out 2> $d/err
        say "$name $p rc $? | $(grep -o "no VRAM for a recorded.*from here on" $d/err | head -1) | $(grep -E "^prompt " $d/err | cut -c1-200)"
    done
done <<L
${CONFIGS:-plain|X=1|--no-draft
draft-h8k|X=1|--head-rows 8192}
L
say done
)
