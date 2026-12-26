"""ag_record.py SUITE JSONL MODEL [TEST ...] - agentic.py's lines into bench.db (record.py), one row a line of a model whose file name has MODEL: tps is the
decode rate where the line has one; the whole line goes in extra."""
import json, os, subprocess, sys
suite, path, model, tests = sys.argv[1], sys.argv[2], sys.argv[3], set(sys.argv[4:])
gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
PARTS = {"a1": ("where", "ctx"), "a3": ("turn",), "a3w": ("step",), "b3": ("step", "turn"), "copy": ("file", "form", "seed")}   # what else tells a test's lines apart
n = 0
for line in open(path):
    d = json.loads(line)
    if (tests and d.get("test") not in tests) or model not in (d.get("model") or ""):
        continue
    rec = {"suite": suite, "tool": "agentic.py", "test": "-".join(str(d[k]) for k in ("test", "mode", "prompt", "depth", *PARTS.get(d["test"], ())) if d.get(k)),
           "run": int(d.get("run") or 1), "exit": 0, "tps": d.get("decode_tok_s"), "governor": gov,
           "model": d.get("model"), "args": d.get("engine"), "time": d.get("time"), "line": d}
    subprocess.run(["python3", os.path.expanduser("~/2gbvram/bench/record.py")], input=json.dumps(rec), text=True, check=True)
    n += 1
print("%d rows recorded (suite %s)" % (n, suite))
