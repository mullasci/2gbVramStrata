"""rows.py CASES ROUNDS BUILDS - decode of 128 greedy tokens from item 4's saved sessions (i4/sess.py), the builds in turn (the
other first in every second round), a process each: CASES is MODEL/PROMPT,... (q4, q36; q4n, q36n without the draft), BUILDS folders of ~/2gbvram.  STRATA_CPU_PROF=1 gives the
CPU's part of a token and how fast its first products read the weights.  A line and a bench.db row (suite rows, or SUITE) a run.  The caller
holds bench.lock (rows.sh)."""
import collections, os, re, statistics as st, sys
args = sys.argv[1:]
W = os.path.expanduser("~/2gbvram")
sys.argv[1:] = ["none"]
exec(open(f"{W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0])
fcntl.flock = lambda *_: None
cases, rounds, builds = args[0].split(","), int(args[1]), args[2].split(",")
base = int(os.environ.get("RUN", "1")); out = collections.defaultdict(list)
for run in range(base, base + rounds):
    for case in cases:
        model, prompt = case.split("/")
        for b in builds if run % 2 else builds[::-1]:
            e = Engine(model, b, [("STRATA_CPU_PROF", "1")], (), f"rows-{model}-{prompt}-{b}-{run}")
            e.ask(f"RESTORE {S}/{model}-{prompt}.sess", "RESTORED"); r = e.gen(128, prompt); peak = e.end()
            err = open(e.err, errors="replace").read(); cpu = float(re.findall(r"CPU experts ([\d.]+) ms/tok", err)[-1]); gu = float(re.search(r"gate/up ([\d.]+) GB/s", err)[1])
            out[case, b].append(r["tps"])
            say(f"{case} {b} run {run}: {r['tps']:.2f} tok/s, {r['right']}/{r['guessed']} right, the CPU's part {cpu} ms a token, gate and up {gu} GB/s a thread, {sha(r['tokens'])}, peak {peak} MiB, {e.disk} MiB from disk, others {r['others']}")
            rec = {"time": time.strftime("%F %T"), "suite": os.environ.get("SUITE", "rows"), "tool": "strata-fourgbvram", "test": f"{model}/{prompt}/{b}", "run": run, "exit": 0, "tps": r["tps"], "peak_mib": peak,
                   "governor": open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip(), "n_prompt": r["prompt"], "n_gen": r["n"], "model": MODELS[model][1], "args": "STRATA_CPU_PROF=1", "build": b,
                   "cpu_ms": cpu, "gate_up_gbs": gu, "guessed_right": r["right"], "guessed": r["guessed"], "decode_ms": r["ms"], "ids_sha": sha(r["tokens"]), "disk_mib": e.disk, "others": r["others"], "session": True}
            subprocess.run([sys.executable, f"{W}/bench/record.py"], input=json.dumps(rec), text=True, check=True)
for (case, b), v in out.items(): print(f"{case:12} {b:5}: {' / '.join(f'{x:.1f}' for x in v)}  mean {st.mean(v):.2f}", flush=True)
