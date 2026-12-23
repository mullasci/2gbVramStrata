"""m6_record.py SUITE LOG [SINCE] - M6's runs from m6r.sh's or m6long.sh's log into bench.db (record.py), one row a
run that ended (exit 0): tok/s, prompt tok/s, the guesses right, tokens against plain decoding, peak VRAM, RSS, the
answer. SINCE ("YYYY-MM-DD HH:MM:SS") skips older lines."""
import json, os, re, subprocess, sys

suite, log = sys.argv[1], sys.argv[2]
since = sys.argv[3] if len(sys.argv) > 3 else ""
gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
pat = re.compile(r"^(\S+ \S+) (?:(\S+) )?(\S+) (draft|plain|whole) run (\d+): exit (\d+), peak (\d+) MiB(?:, RSS (\d+) MiB)?"
                 r"(?:, tokens vs plain: (\S+))? \| (.*)$")
n = 0
for line in open(log):
    m = pat.match(line.rstrip("\n"))
    if not m or m.group(1) < since or m.group(6) != "0":
        continue
    t, model, test, cfg, run, rc, peak, rss, same, rest = m.groups()
    stats = rest.split(" | answer ")[0]
    g = lambda r: (re.search(r, stats) or [None, None])[1]
    guessed = re.search(r"(\d+) of (\d+) guessed tokens right", stats)
    rec = {"suite": suite, "tool": "strata-fourgbvram", "test": test, "run": int(run), "exit": 0,
           "tps": float(g(r"generated \d+ tokens ([0-9.]+) tok/s") or 0), "peak_mib": int(peak),
           "n_prompt": int(g(r"^prompt (\d+) tokens") or 0), "n_gen": int(g(r"generated (\d+) tokens") or 0),
           "governor": gov, "model": "Qwen4-35B-A3B-" + (model or "UD-IQ2_XS"),
           "args": {"draft": "", "plain": "--no-draft", "whole": "STRATA_MTP_HNORM=whole"}[cfg],
           "variant": cfg, "prompt_tps": float(g(r"^prompt \d+ tokens ([0-9.]+) tok/s") or 0),
           "guesses_right": int(guessed.group(1)) if guessed else None,
           "guesses": int(guessed.group(2)) if guessed else None, "same_as_plain": same, "time": t,
           "rss_mib": int(rss) if rss else None, "stats": stats}
    if " | answer " in rest:
        rec["answer"] = rest.split(" | answer ", 1)[1]
    subprocess.run(["python3", os.path.expanduser("~/2gbvram/bench/record.py")], input=json.dumps(rec), text=True, check=True)
    n += 1
print("%d rows recorded (suite %s)" % (n, suite))
