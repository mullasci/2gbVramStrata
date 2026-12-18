#!/bin/bash
# fetch_queue.sh - the downloads the next milestones need, one after another, after the Qwen3.6 UD-Q2_K_XL download.
# Each file is checked against the size and SHA-256 setup.py pins and marked FILE.ok; a rerun skips what is done.
set -u
cd ~/2gbvram/models
log=~/2gbvram/models/fetch.log
say() { echo "$(date "+%F %T") $*" >> "$log"; }
Q36="https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d"
Q4="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c"

get() {   # URL FILE SIZE|- SHA256|-
    local url=$1 f=$2 size=$3 sha=$4 t0=$(date +%s) have
    if [ -f "$f.ok" ]; then say "$f: already verified"; return 0; fi
    say "$f: start (${size} bytes)"
    for attempt in 1 2 3 4 5 6; do
        have=$(stat -c %s "$f" 2>/dev/null || echo 0)
        [ "$size" != "-" ] && [ "$have" = "$size" ] && break
        curl -fL -C - --retry 5 --retry-delay 30 -sS -o "$f" "$url" && break
        say "$f: curl stopped (attempt $attempt), again in 120 s"; sleep 120
    done
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$size" != "-" ] && [ "$have" != "$size" ]; then say "$f: FAILED, $have of $size bytes"; return 1; fi
    if [ "$sha" = "-" ]; then
        say "$f: $have bytes in $(( $(date +%s) - t0 )) s, sha256 $(sha256sum "$f" | cut -c1-64) (nothing pinned to check)"
        touch "$f.ok"; return 0
    fi
    if echo "$sha  $f" | sha256sum -c --quiet - 2>/dev/null; then
        touch "$f.ok"; say "$f: OK, $have bytes in $(( $(date +%s) - t0 )) s"
    else
        say "$f: SHA-256 MISMATCH"; return 1
    fi
}

say "queue: waiting for the Qwen3.6 UD-Q2_K_XL download to end"
while pgrep -f "curl -fL -C - --retry 5 --retry-delay 10 -sS -o Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf" > /dev/null; do sleep 60; done
say "queue: starting"
# M1 benchmark gate: llama.cpp at the commit setup.py pins
get "https://github.com/ggml-org/llama.cpp/archive/3cf03257f219afbe7334045ff7c6a06ac68c627d.zip" \
    ../llama.cpp-3cf0325.zip - -
# M3: requantized dense on the Q3 size
get "$Q36/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf" Qwen3.6-35B-A3B-UD-Q3_K_M.gguf 17104402720 \
    8966dd0cd8c543c4228490a2a8b0e0814fc4f1e6a8e199ceed4de6754ae7b8e1
# M5/M6: Qwen4. Shard 2 is the PLE n-gram table, the same file under every size
get "$Q4/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf" Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf 11520258240 \
    419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
get "$Q4/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf" Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf 12954108000 \
    790e2aa968be66f52fd0a0c0d34d41f7f4c1695e63bdb6e72212027076a2b155
# M3 comparisons: the Q4 size, the same Q8_0 dense as Q3_K_M
get "$Q36/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" Qwen3.6-35B-A3B-UD-Q4_K_M.gguf 22663387424 \
    0b21525e972670ed59e1812e170b27c26355381f0656ecc4e25617ece7dac58b
# M5: Qwen4 whose dense part does not fit the card as stored (31 of 40 layers): the spill path
get "$Q4/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf 19360743520 \
    8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810
[ -f Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf.ok ] && ln -sf Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf \
    Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf && say "Qwen4 UD-Q3_K_XL shard 2: linked to the IQ2_XS one (same SHA-256)"
say "queue: done"
