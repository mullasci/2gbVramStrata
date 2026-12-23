#!/bin/bash
# m5a2.sh - M5's reference, second try: the split file's pre-tokenizer name patched in place ("qwen4", which this
# llama.cpp does not know, to "qwen2": only llama.cpp's own tokenizing reads it, and it is not used); the prompts
# tokenized by tools/strata_tokenizer.py (pre qwen4, the repo's reference); llama.cpp's 128 greedy tokens for each.
set -u
W=~/2gbvram; N=$W/m5; LOG=$N/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
Q=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf
python3 - "$Q" <<'PY' >> "$LOG" 2>&1
import sys, struct
p = sys.argv[1]
with open(p, "r+b") as f:
    head = f.read(1 << 20)
    key = b"tokenizer.ggml.pre"
    at = head.find(struct.pack("<Q", len(key)) + key)
    assert at > 0, "no pre key"
    v = at + 8 + len(key)
    t, n = struct.unpack("<IQ", head[v:v + 12])
    s = head[v + 12:v + 12 + n]
    print("pre was", t, n, s)
    if s == b"qwen4":
        f.seek(v + 12)
        f.write(b"qwen2")
        print("pre is now qwen2")
PY
for p in p1 p2 p3; do
    PYTHONPATH=$W/pylib:$W/2gbVramStrata/tools python3 - "$N/$p.txt" "$N/$p.ids" <<'PY' 2>> "$LOG"
import os
import sys, strata_tokenizer as ST
t = ST.Tokenizer.from_gguf(os.path.expanduser("~/2gbvram/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"))
ids = t.encode(open(sys.argv[1]).read(), parse_special=True)
open(sys.argv[2], "w").write(",".join(map(str, ids)))
PY
    say "$p: $(tr ',' '\n' < "$N/$p.ids" | wc -l) tokens: $(cat "$N/$p.ids")"
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES="" nice -n 5 "$N/llgen" "$Q" --gen "$N/$p.ids" 128 "$N/ref-$p.f32" > "$N/ref-$p.ids" 2> "$N/ref-$p.err"
    say "$p: llama.cpp 128 tokens, exit $? after $(( $(date +%s) - t0 )) s: $(cut -c1-200 "$N/ref-$p.ids")"
done
PYTHONPATH=$W/pylib:$W/2gbVramStrata/tools python3 - "$N" <<'PY' >> "$LOG" 2>&1
import os
import sys, strata_tokenizer as ST
t = ST.Tokenizer.from_gguf(os.path.expanduser("~/2gbvram/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"))
for p in ("p1", "p2", "p3"):
    s = open(f"{sys.argv[1]}/ref-{p}.ids").read().strip()
    if s:
        print(f"--- {p}: {t.decode([int(x) for x in s.split(',')])!r}")
PY
touch "$N/DONE_A"
