#!/bin/bash
# m4f.sh - M4's last measurements (18 December 2026), the committed engine with the fixed CPU share (way-fix):
#  A. suite m4-final: Qwen3.6 UD-Q4_K_M and UD-Q3_K_M, --dense-type q5_k against q6_k with the head's first 131,072
#     rows on the card (the least a draft allows), p1-p3 drafted, p2 plain, the long prompt; 3 runs, warm-up per model.
#  B. KL on a longer, more varied text: 8 chunks of up to 2,000 tokens (code in 4 languages, English, German and
#     Chinese prose, tool-call JSON), each position's logits one token at a time: the engine's 5 variants against
#     llama.cpp 3cf0325 on the CPU (Q4_K_M for all; each file's own for Q3_K_M and Q2_K_XL).  m4f/kl.tsv.
# Log m4f/log.txt; then m4f/DONE.
set -u
W=~/2gbvram; N=$W/m4f; LOG=$N/log.txt; R=$W/2gbVramStrata
mkdir -p "$N"; rm -f "$N/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
CPU=/sys/devices/system/cpu/cpu0
guard() { [ "$(cat $CPU/cpufreq/scaling_governor)" = performance ] && [ "$(cat $CPU/power/energy_perf_bias)" = 0 ] || { say "STOP: governor or bias changed"; exit 1; }; }
E=$W/bin/strata-fourgbvram.way-fix; EB=bench/ebench.sh
Q6="--dense-type q6_k --head-rows 131072"; Q5="--dense-type q5_k"; PLAIN="--no-draft --no-gpu-experts"
cd "$W" || exit 1
guard; say "A. m4-final"
for m in Q4_K_M Q3_K_M; do
    M=$W/models/Qwen3.6-35B-A3B-UD-$m.gguf; t=$(echo $m | tr 'A-Z' 'a-z' | tr -d '_')
    ENGINE=$E MODEL=$M $EB warmup "p2/$t-q6k" 1 prompts/p2.ids --max-new 128 $Q6 >> "$LOG" 2>&1
    for run in 1 2 3; do
        guard
        for p in p1 p2 p3; do
            ENGINE=$E MODEL=$M $EB m4-final "$p/$t-q5k" $run prompts/$p.ids --max-new 128 $Q5
            ENGINE=$E MODEL=$M $EB m4-final "$p/$t-q6k" $run prompts/$p.ids --max-new 128 $Q6
        done
        ENGINE=$E MODEL=$M $EB m4-final "p2/$t-q5k-plain" $run prompts/p2.ids --max-new 128 $Q5 $PLAIN
        ENGINE=$E MODEL=$M $EB m4-final "p2/$t-q6k-plain" $run prompts/p2.ids --max-new 128 $Q6 $PLAIN
        ENGINE=$E MODEL=$M $EB m4-final "plong/$t-q5k" $run prompts/plong.ids --max-new 64 $Q5
        ENGINE=$E MODEL=$M $EB m4-final "plong/$t-q6k" $run prompts/plong.ids --max-new 64 $Q6
    done >> "$LOG" 2>&1
done
say "A done"

guard; say "B. the KL corpus"
LL=$W/m4/llref; KL=$W/m4/klcmp; D=$R/build-sm61/fourgbvram_logits_dump
MQ4=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; MQ3=$W/models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf; MQ2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
C=$N/corpus; mkdir -p "$C"
python3 - "$R" "$C" <<'PY'
import sys, pathlib
R, C = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
src = {  # chunk: (files, byte offset into their concatenation); each long enough for 2,000 tokens or near
    "py": (["tools/vram_planner.py"], 6000), "cuda": (["src/kernels/cuda/pascal_mmvq.cuh"], 2000),
    "cpp": (["src/fourgbvram/qwen35.cpp"], 20000), "shell": (["setup.sh", "update.sh", "stop-server.sh", "docker-entrypoint.sh"], 0),
    "en": (["docs/FAQ.md"], 0), "de": (["docs/i18n/README.de.md"], 0), "zh": (["docs/i18n/README.zh-CN.md"], 0),
    "json": (["serve/fixtures/rcall_specimens.json"], 0)}
for k, (files, off) in src.items():
    t = "".join((R / f).read_text(encoding="utf-8", errors="replace") for f in files if (R / f).exists())
    (C / f"{k}.txt").write_text(t[off:off + 24000], encoding="utf-8")
PY
printf "chunk\ttokens\tvariant\treference\tsummary\n" > "$N/kl.tsv"
for k in py cuda cpp shell en de zh json; do
    guard
    (
        exec 9>"$W/bench.lock"; flock 9
        $LL "$MQ4" --tokenize "$C/$k.txt" 2>/dev/null | python3 -c "
import sys; ids=[x for x in sys.stdin.read().replace(',', ' ').split() if x.strip()][:2000]
open('$C/$k.ids','w').write(','.join(ids)); open('$C/$k-rest.ids','w').write(','.join(ids[1:])); print(len(ids))" > "$C/$k.n"
        FIRST=$(cut -d, -f1 "$C/$k.ids")
        for v in q4km-q5k q4km-q6k q3km-q5k q3km-q6k q2kxl; do
            case $v in
                q4km-q5k) M=$MQ4; A=$Q5;; q4km-q6k) M=$MQ4; A=$Q6;; q3km-q5k) M=$MQ3; A=$Q5;; q3km-q6k) M=$MQ3; A=$Q6;; q2kxl) M=$MQ2; A="";;
            esac
            o=$N/dump-$v; rm -rf "$o"; mkdir -p "$o"; t0=$(date +%s)
            $D "$M" --tokens "$FIRST" --decode "@$C/$k-rest.ids" --out "$o" --max-context 4096 $A > "$o/stdout.txt" 2> "$o/stderr.txt"
            rc=$?
            cat "$o/prompt_logits.f32" "$o/decode_logits.f32" > "$N/eng-$v.f32" 2>/dev/null; rm -f "$o"/*.f32
            say "$k: engine $v exit $rc after $(( $(date +%s) - t0 )) s"
        done
        for ref in Q4_K_M Q3_K_M Q2_K_XL; do
            t0=$(date +%s)
            $LL $W/models/Qwen3.6-35B-A3B-UD-$ref.gguf --logits "$C/$k.ids" "$N/ref.f32" 0 > "$N/ref-$k-$ref.log" 2>&1
            say "$k: llama.cpp $ref reference exit $? after $(( $(date +%s) - t0 )) s"
            case $ref in Q4_K_M) vs="q4km-q5k q4km-q6k q3km-q5k q3km-q6k q2kxl";; Q3_K_M) vs="q3km-q5k q3km-q6k";; Q2_K_XL) vs="q2kxl";; esac
            for v in $vs; do
                s=$($KL "$N/ref.f32" "$N/eng-$v.f32" "$C/$k.ids" 248320)
                printf "%s\t%s\t%s\t%s\t%s\n" "$k" "$(cat "$C/$k.n")" "$v" "$ref" "$s" >> "$N/kl.tsv"
                say "$k: $v vs llama.cpp $ref: $s"
            done
            if [ $ref = Q4_K_M ]; then cp "$N/ref.f32" "$N/ref-q4.f32"; fi
            if [ $ref = Q3_K_M ]; then
                s=$($KL "$N/ref-q4.f32" "$N/ref.f32" "$C/$k.ids" 248320)
                printf "%s\t%s\t%s\t%s\t%s\n" "$k" "$(cat "$C/$k.n")" "llama.cpp-Q3_K_M" "Q4_K_M" "$s" >> "$N/kl.tsv"
            fi
            if [ $ref = Q2_K_XL ]; then
                s=$($KL "$N/ref-q4.f32" "$N/ref.f32" "$C/$k.ids" 248320)
                printf "%s\t%s\t%s\t%s\t%s\n" "$k" "$(cat "$C/$k.n")" "llama.cpp-Q2_K_XL" "Q4_K_M" "$s" >> "$N/kl.tsv"
            fi
        done
        rm -f "$N"/eng-*.f32 "$N/ref.f32" "$N/ref-q4.f32"
    )
done
say "B done"
touch "$N/DONE"
