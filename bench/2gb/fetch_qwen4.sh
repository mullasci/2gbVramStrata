#!/bin/bash
# fetch_qwen4.sh - the other Qwen4 sizes for M5 and its MTP block for M6 (18 December 2026), one after another, each
# checked against the size and SHA-256 of Unsloth's repo at the revision setup.py pins, then marked FILE.ok; a rerun
# skips what is done.  Shard 2 of every size from IQ1 to Q4 is the same PLE n-gram table: linked to the IQ2_XS one.
set -u
cd ~/2gbvram/models
log=~/2gbvram/models/fetch.log
say() { echo "$(date "+%F %T") $*" >> "$log"; }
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
link2() {   # SIZE: shard 2 of a size, the IQ2_XS one
    ln -sf Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf "Qwen4-35B-A3B-$1-00002-of-00002.gguf" \
        && say "Qwen4 $1 shard 2: linked to the IQ2_XS one (same SHA-256)"
}
say "qwen4 queue: starting ($(df -h . | tail -1 | awk '{print $4}') free)"
get "$Q4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf 23664328800 \
    d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433 && link2 UD-Q4_K_M
get "$Q4/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf" Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf 16161538144 \
    f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406 && link2 UD-Q2_K_XL
mkdir -p MTP
get "$Q4/MTP/README.md" MTP/README.md 2261 -
get "$Q4/MTP/graft_mtp.py" MTP/graft_mtp.py 4067 -
get "$Q4/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf 2006805984 \
    09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6
get "$Q4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf" MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf 1578429920 \
    7f8c0bb48b83d2cb25bc97d1106c6d751a8be588ef8dd4a109b18b15e86e33aa
say "qwen4 queue: done ($(df -h . | tail -1 | awk '{print $4}') free)"
