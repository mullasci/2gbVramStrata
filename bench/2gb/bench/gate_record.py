"""gate_record.py JSON NAME MODEL ARGS - run.py's result, one row an attempt in bench.db (suite m4-gate)."""
import json, os, subprocess, sys
path, name, model, extra = sys.argv[1:]
d = json.load(open(path))
gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
n = 0
for row in d["rows"]:
    for i, a in enumerate(row["attempts"], 1):
        u = a.get("usage") or {}
        rec = {"suite": "m4-gate", "tool": "strata-fourgbvram", "test": row["id"], "run": i,
               "exit": 0 if a["pass"] else 1, "model": os.path.basename(model), "args": extra, "governor": gov,
               "wall_ms": int(a["seconds"] * 1000), "n_prompt": u.get("prompt_tokens"),
               "n_gen": u.get("completion_tokens"), "variant": name, "pass": a["pass"],
               "reasoning_chars": a["reasoning_chars"], "answer": a["answer"][:400]}
        subprocess.run(["python3", os.path.expanduser("~/2gbvram/bench/record.py")], input=json.dumps(rec), text=True,
                       check=True)
        n += 1
print("%s: %d/%d every attempt, %d/%d at least once; %d rows recorded" %
      (name, d["passed"], d["total"], d["passed_any"], d["total"], n))
for row in d["rows"]:
    u = row["attempts"][0].get("usage") or {}
    print(" ", row["id"], "%d/%d" % (row["passes"], len(row["attempts"])),
          [a["seconds"] for a in row["attempts"]], u.get("prompt_tokens"), u.get("completion_tokens"))
