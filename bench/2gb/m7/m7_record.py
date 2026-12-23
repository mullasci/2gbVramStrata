"""m7_record.py SUITE LOG - the head ring's runs from m7r.sh's or m7long.sh's log into bench.db (record.py), one row a
run that ended (exit 0): tok/s, prompt tok/s, the guesses right, the answer against plain greedy's, peak VRAM and RSS
(m7long.sh only)."""
import json, os, re, subprocess, sys

suite, log = sys.argv[1], sys.argv[2]
gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
pat = re.compile(r"^(\S+ \S+) (\S+) (plain|ring0|ring1k|ring) run (\d+): exit (\d+), (\S+) as plain"
                 r"(?:, peak (\d+) MiB, RSS (\d+) MiB)? \| (.*)$")
args = {"plain": "--no-draft", "ring0": "--head-ring 0", "ring": "", "ring1k": "--head-ring 1024"}
n = 0
for line in open(log):
    m = pat.match(line.rstrip("\n"))
    if not m or m.group(5) != "0":
        continue
    t, test, cfg, run, rc, same, peak, rss, stats = m.groups()
    g = lambda r: (re.search(r, stats) or [None, None])[1]
    guessed = re.search(r"(\d+) of (\d+) guessed tokens right", stats)
    rec = {"suite": suite, "tool": "strata-fourgbvram", "test": test, "run": int(run), "exit": 0,
           "tps": float(g(r"generated \d+ tokens ([0-9.]+) tok/s") or 0), "peak_mib": int(peak) if peak else None,
           "n_prompt": int(g(r"prompt (\d+) tokens") or 0), "n_gen": int(g(r"generated (\d+) tokens") or 0),
           "governor": gov, "model": "Qwen4-35B-A3B-UD-IQ2_XS", "args": args[cfg], "variant": cfg,
           "prompt_tps": float(g(r"prompt \d+ tokens ([0-9.]+) tok/s") or 0),
           "guesses_right": int(guessed.group(1)) if guessed and cfg != "plain" else None,
           "guesses": int(guessed.group(2)) if guessed and cfg != "plain" else None, "same_as_plain": same,
           "time": t, "rss_mib": int(rss) if rss else None, "stats": stats}
    subprocess.run(["python3", os.path.expanduser("~/2gbvram/bench/record.py")], input=json.dumps(rec), text=True, check=True)
    n += 1
print("%d rows recorded (suite %s)" % (n, suite))
