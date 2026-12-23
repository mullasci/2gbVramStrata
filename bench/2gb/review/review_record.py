"""review_record.py [--dry] - the review's runs into bench.db: llama.cpp with its own MTP draft (review/llspec/all.txt, suite review-llspec) and
llama.cpp on the CPU alone (review/cpuonly.txt, suite review-cpuonly).  --dry prints."""
import json, pathlib, re, subprocess, sys, time
H = pathlib.Path.home() / "2gbvram"; dry = "--dry" in sys.argv; n = 0
def put(rec):
    global n; n += 1
    if dry: print(json.dumps(rec))
    else: subprocess.run([sys.executable, str(H / "bench/record.py")], input=json.dumps(rec), text=True, check=True)
base = {"tool": "llama.cpp", "governor": "performance", "model": "Qwen3.6-35B-A3B-UD-Q2_K_XL", "llama_cpp": "3cf0325"}
seen = set()
for l in (H / "review/llspec/all.txt").read_text().splitlines():
    m = re.match(r"n(\d) (p\d) run (\d) \| \S+ rc (\d+) base \d+ peak (\d+) MiB \|(?: decoded\s+(\d+) tokens in\s+([\d.]+) seconds, speed:\s+([\d.]+) t/s)?", l)
    if not m or m.group(1, 2, 3) in seen: continue
    seen.add(m.group(1, 2, 3)); d, p, run, rc, peak, gen, sec, tps = m.groups()
    raw = H / f"review/llspec/m{d}-{p}-r{run}.err"
    when = time.strftime("%F %T", time.localtime(raw.stat().st_mtime))
    acc = re.search(r"accept\s+=\s+([\d.]+)%", raw.read_text(errors="replace"))
    put({**base, "time": when, "accepted_pct": float(acc.group(1)) if acc and rc == "0" else None, "suite": "review-llspec", "test": f"{p}/mtp-draft{d}", "run": int(run), "exit": int(rc),
         "tps": float(tps) if tps else None, "peak_mib": int(peak), "n_gen": int(gen) if gen else None, "error": None if rc == "0" else "out of VRAM",
         "args": f"llama-speculative-simple -ngl 99 -ot exps=CPU -otd exps=CPU -ub 128 -fa on -t 10 --spec-type draft-mtp --spec-draft-n-max {d}"})
for test, pat in (("pp512", r"pp512 \|\s+([\d.]+) ± ([\d.]+)"), ("tg64", r"tg64 \|\s+([\d.]+) ± ([\d.]+)")):
    m = re.search(pat, (H / "review/cpuonly.txt").read_text())
    put({**base, "time": "2026-12-23 09:12:19", "suite": "review-cpuonly", "test": test, "run": 1, "exit": 0, "tps": float(m.group(1)),
         "threads": 10, "reps": 3, "stddev": float(m.group(2)), "args": "llama-bench -ngl 0 -t 10 -p 512 -n 64 -r 3 -fa on, CUDA_VISIBLE_DEVICES empty"})
print(n, "rows", file=sys.stderr)
