"""eparse.py SUITE TEST RUN EXIT PEAK_MIB WALL_MS RAW GOVERNOR MODEL ARGS PROMPT - one strata-fourgbvram run (RAW.out,
RAW.err) as the JSON record record.py stores: tps is the decode rate the engine reports (its first token excluded),
threads from --threads, and in extra the prompt rate, the experts' split, the guesses, STRATA_VRAM_DUMP's breakdown
and the answer's token ids with a short hash, to see that the runs of a test answered alike.  RAW.io, if it is there,
holds what the process read from the disk (disk_mib) and what tells how busy other programs were meanwhile (others, in
CPU threads).
"""
import hashlib
import json
import os
import re
import shlex
import sys
import time

suite, test, run, rc, peak, ms, raw, gov, model, args, prompt = sys.argv[1:12]
rec = {"time": time.strftime("%F %T"), "suite": suite, "tool": "strata-fourgbvram", "test": test, "run": int(run),
       "exit": int(rc), "peak_mib": int(peak), "wall_ms": int(ms), "governor": gov, "model": model, "args": args,
       "raw": raw.rsplit("/", 1)[-1], "prompt": prompt}
a = shlex.split(args)
if "--threads" in a:
    rec["threads"] = int(a[a.index("--threads") + 1])
err = open(raw + ".err", encoding="utf-8", errors="replace").read()
out = open(raw + ".out", encoding="utf-8", errors="replace").read().strip()

LINE = re.compile(
    r"prompt (\d+) tokens ([\d.]+) tok/s, generated (\d+) tokens ([\d.]+) tok/s \((\w+)\); experts from VRAM ([\d.]+)%, "
    r"CPU experts ([\d.]+) ms/token, router wait ([\d.]+) ms/token, (\d+) experts swapped into VRAM, (\d+) experts "
    r"uploaded ahead for (\d+) uses, (\d+) left out, (\d+) of (\d+) guessed tokens right")
m = LINE.search(err)
if m:
    g = m.groups()
    rec.update(n_prompt=int(g[0]), prompt_tps=float(g[1]), n_gen=int(g[2]), tps=float(g[3]), finish=g[4],
               experts_vram_pct=float(g[5]), cpu_experts_ms=float(g[6]), router_wait_ms=float(g[7]),
               swapped=int(g[8]), ahead_sent=int(g[9]), ahead_used=int(g[10]), left_out=int(g[11]),
               guessed_right=int(g[12]), guessed=int(g[13]))
else:
    last = [l for l in err.strip().splitlines() if l.strip()]
    rec["error"] = (last[-1] if last else "no summary line")[:300]
d = re.search(r"STRATA_VRAM_DUMP: (.*)", err)
if d:
    for k, v in re.findall(r"(\w+)=([\d.]+)", d.group(1)):
        if k in ("dense_total_mib", "draft_dense_mib", "scratch_few_mib", "kv_vram_mib", "kv_host_mib", "exp_at_mib",
                 "cached_experts", "free_mib", "stage_bytes_mib"):
            rec["dump_" + k] = float(v)
if "no VRAM for a recorded launch" in err:
    rec["graphs_off"] = True
if os.path.exists(raw + ".io"):   # ebench.sh: the process's disk blocks (512 bytes) and seconds: user, system, elapsed; then
    *_, own, all_cpu = [l.split() for l in open(raw + ".io")]   # the whole machine's CPU time, in 1/100 s
    blocks, user, system, wall = map(float, own)
    rec["disk_mib"] = int(blocks) >> 11
    rec["others"] = round((int(all_cpu[0]) / 100 - user - system) / wall, 2)
if out and re.fullmatch(r"[\d,]+", out):
    rec["out_tokens"] = out
    rec["out_hash"] = hashlib.sha1(out.encode()).hexdigest()[:10]
print(json.dumps(rec))
