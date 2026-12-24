"""i3_record.py [--dry] LOG - item 3's runs from i3long.sh's log (suite i3-long) or i3var.sh's (suite i3-var) into
bench.db (record.py), one row a run: the time it ended, tok/s, prompt tok/s, peak VRAM and, from i3long.sh, the guesses
right, the peak RSS, the answer's start and two signs of a disturbed run: disk_mib, what the process read from the disk,
and others, how many CPU threads other programs kept busy meanwhile.  --dry prints the rows instead."""
import json
import pathlib
import re
import subprocess
import sys

dry = "--dry" in sys.argv
log = pathlib.Path([a for a in sys.argv[1:] if a != "--dry"][0]).resolve()
suite = f"{log.parent.parent.name}-long" if log.parent.name == "long" else "i3-var"   # i3/long, i4/long
Q4, Q36 = "Qwen4-35B-A3B-UD-IQ2_XS", "Qwen3.6-35B-A3B-UD-Q4_K_M"
head = re.compile(r"^(\S+ \S+) (\S+) run (\d+): exit (\d+), peak (\d+) MiB(?:, RSS (\d+) MiB)? \| (.*?)(?: \| (?:answer|out) ?(.*))?$")
gov, n = "", 0
for line in log.read_text(encoding="utf-8").splitlines():
    if m := re.search(r" start gov (\S+) epb (\S+)", line):
        gov = m.group(1)
    m = head.match(line)
    if not m:
        continue
    when, tag, run, rc, peak, rss, stats, answer = m.groups()
    raw = log.parent / f"{tag}-{run}" / "err" if suite.endswith("-long") else log.parent / "var" / f"{tag}-{run}" / "err"
    disk = others = None
    if raw.exists():   # the log cut the statistics line short; /usr/bin/time -v counts the disk's blocks of 512 bytes
        lines = raw.read_text(encoding="utf-8", errors="replace").splitlines()
        stats = next((l for l in reversed(lines) if l.startswith("prompt ")), stats)
        disk = next((int(l.split()[-1]) >> 11 for l in lines if l.strip().startswith("File system inputs:")), None)
        last = lambda start: next((l.split()[-1] for l in reversed(lines) if l.strip().startswith(start)), None)
        if last("CPU time of the whole machine"):
            wall = sum(float(x) * 60 ** i for i, x in enumerate(reversed(last("Elapsed").split(":"))))
            others = round((int(last("CPU time of the whole")) / 100 - float(last("User time")) - float(last("System time"))) / wall, 2)
    num = lambda pattern: (lambda f: float(f.group(1)) if f else None)(re.search(pattern, stats))
    guessed = re.search(r"(\d+) of (\d+) guessed tokens right", stats)
    n_prompt, n_gen = num(r"prompt (\d+) tokens"), num(r"generated (\d+) tokens")
    rec = {"time": when, "suite": suite, "tool": "strata-fourgbvram", "test": tag, "run": int(run), "exit": int(rc),
           "tps": num(r"generated \d+ tokens ([0-9.]+) tok/s"), "peak_mib": int(peak), "governor": gov,
           "n_prompt": n_prompt and int(n_prompt), "n_gen": n_gen and int(n_gen), "model": Q36 if tag.startswith("q36") else Q4,
           "prompt_tps": num(r"prompt \d+ tokens ([0-9.]+) tok/s"), "rss_mib": int(rss) if rss else None,
           "guesses_right": int(guessed.group(1)) if guessed else None, "guesses": int(guessed.group(2)) if guessed else None,
           "answer": answer, "stats": stats, "disk_mib": disk, "others": others}
    if rec["n_gen"] == 1:
        rec["tps"] = None   # one token out: there is no decode rate
    if dry:
        print(json.dumps(rec))
    else:
        subprocess.run([sys.executable, str(pathlib.Path.home() / "2gbvram/bench/record.py")], input=json.dumps(rec),
                       text=True, check=True)
    n += 1
print(f"{n} rows ({suite}){' (dry run)' if dry else ' recorded'}", file=sys.stderr)
