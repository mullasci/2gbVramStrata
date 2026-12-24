"""sess.py - item 4's runs from saved sessions: a long prompt is read once and saved (SAVE), then every decode run is a
process of its own that brings it back (RESTORE) in seconds and goes on from its last token.

  sess.py make MODEL [BUILD]        reads a32000, a64000 and a120000 in one process (each goes on from what they share with
                                    the one before), saves each as i4/sess/MODEL-<prompt>.sess, and writes the answer decoded
                                    there and then, for comparison with the restored ones
  sess.py run MODEL TEST BUILD N RUNS PROMPT,... [ENV=VALUE ...] [-- ENGINE-ARGS...]
                                    RUNS processes a prompt, N greedy tokens each; a line and a bench.db row a run (suite i4)
  sess.py turn MODEL TEST BUILD NEW RUNS PROMPT,... [ENV=VALUE ...] [-- ENGINE-ARGS...]
                                    the same, but a chat's next turn: NEW tokens of source code after the prompt and one token of
                                    its answer, read, and one token out (suite i4-turn: how fast new text is read at that depth)
PREFIX in the environment goes before the engine's command (nsys profile ...).
MODEL: q4 (Qwen4 UD-IQ2_XS) or q36 (Qwen3.6 UD-Q4_K_M, q5_k); q4n, q36n: without the draft.  BUILD: a folder of ~/2gbvram with build/strata-fourgbvram.
Holds bench.lock for each process.
"""
import fcntl, hashlib, json, os, subprocess, sys, time

W = os.path.expanduser("~/2gbvram"); D = f"{W}/i4"; S = f"{D}/sess"
MODELS = {"q4": (["--model", f"{W}/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"], "Qwen4-35B-A3B-UD-IQ2_XS"),
          "q36": (["--model", f"{W}/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "--dense-type", "q5_k"], "Qwen3.6-35B-A3B-UD-Q4_K_M")}
MODELS.update({k + "n": (v[0] + ["--no-draft"], v[1]) for k, v in list(MODELS.items())})   # without the draft: sessions of their own
PROMPTS = ("a32000", "a64000", "a120000")
ids = lambda p: open(f"{W}/m7/{p}.ids").read().strip()


def disk_mib(pid):
    """what a process has read from the disk: hundreds of MiB say the model's file was not all in the page cache"""
    try: return next(int(l.split()[1]) for l in open(f"/proc/{pid}/io") if l.startswith("read_bytes:")) >> 20
    except (OSError, StopIteration): return None


def cpu_s(pid):
    """seconds of CPU used so far: by everything on the machine, and by one process"""
    f = open("/proc/stat").readline().split()[1:4], open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[11:13]
    return [sum(map(int, x)) / os.sysconf("SC_CLK_TCK") for x in f]


class Engine:
    def __init__(self, model, build, env=(), args=(), log="engine"):
        self.lock = open(f"{W}/bench.lock", "a")
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        self.vram = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "50"], stdout=subprocess.PIPE, text=True)
        self.t0 = time.time()
        os.makedirs(f"{D}/log", exist_ok=True)
        self.err = f"{D}/log/{log}.err"
        self.p = subprocess.Popen([*os.environ.get("PREFIX", "").split(), os.environ.get("ENGINE", f"{W}/{build}/build/strata-fourgbvram"), *MODELS[model][0], "--serve", "--max-context", "131072", "--threads", "10", *args],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(self.err, "w"), text=True, bufsize=1, env={**os.environ, **dict(env)})
        self.until("READY")

    def until(self, *ends):
        for line in self.p.stdout:
            k = line.split(" ", 1)[0].strip()
            if k in ends or k in ("ERR", "SERR", "FATAL"):
                if k not in ends: sys.exit(f"{line.strip()}  ({self.err})")
                return line.split()
        sys.exit(f"the engine ended ({self.err})")

    def ask(self, line, *ends):
        self.p.stdin.write(line + "\n"); self.p.stdin.flush()
        return self.until(*ends)

    def gen(self, n, prompt, opts="temperature=0", then=()):
        """a request, timed by the engine; others: how many CPU threads the machine's other programs kept busy meanwhile"""
        t0, c0 = time.time(), cpu_s(self.p.pid)
        self.p.stdin.write(f"GEN {n} {opts} {','.join([ids(prompt), *map(str, then)])}\n"); self.p.stdin.flush()
        t = []
        for line in self.p.stdout:
            f = line.split()
            if f[0] == "T": t.append(int(f[1]))
            elif f[0] == "DONE":   # generated, prompt, prompt ms, decode ms, finish, accepted, offered, reused
                (all0, own0), (all1, own1) = c0, cpu_s(self.p.pid)
                return {"others": round((all1 - all0 - own1 + own0) / (time.time() - t0), 2), "tokens": t, "n": int(f[1]), "prompt": int(f[2]), "prompt_ms": float(f[3]), "ms": float(f[4]), "finish": f[5],
                        "right": int(f[6]), "guessed": int(f[7]), "reused": int(f[8]), "tps": round(1000 * (int(f[1]) - 1) / float(f[4]), 3) if float(f[4]) else 0}
            elif f[0] in ("ERR", "FATAL"): sys.exit(line)

    def end(self):
        self.disk = disk_mib(self.p.pid)
        self.p.stdin.write("QUIT\n"); self.p.stdin.close()
        try: self.p.wait(60)
        except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
        self.vram.terminate()
        peak = max([int(x) for x in self.vram.stdout.read().split() if x.isdigit()] or [0])
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        return peak


sha = lambda t: hashlib.sha1(",".join(map(str, t)).encode()).hexdigest()[:10]
say = lambda *a: print(time.strftime("%F %T"), *a, flush=True)

if sys.argv[1] == "make":
    model, build = sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "rf"
    os.makedirs(S, exist_ok=True)
    e = Engine(model, build, log=f"make-{model}")
    say(f"{model}: ready")
    for p in PROMPTS:
        r = e.gen(1, p)
        say(f"{model} {p}: {r['prompt']} tokens, {r['reused']} of them kept, read in {r['prompt_ms'] / 1000:.0f} s ({(r['prompt'] - r['reused']) / r['prompt_ms'] * 1000:.1f} tok/s)")
        f = e.ask(f"SAVE {S}/{model}-{p}.sess", "SAVED")
        r = e.gen(256, p)
        json.dump(r, open(f"{S}/{model}-{p}.json", "w"))
        say(f"{model} {p}: saved {int(f[2]) >> 20} MiB in {float(f[3]) / 1000:.1f} s; decoded there: {r['n']} tokens at {r['tps']} tok/s, {r['right']} of {r['guessed']} guesses right, {sha(r['tokens'])}, kept {r['reused']}")
    say(f"{model}: peak {e.end()} MiB")
else:
    turn = sys.argv[1] == "turn"
    model, test, build, n, runs, prompts, *rest = sys.argv[2:]
    args = rest[rest.index("--") + 1:] if "--" in rest else []
    env = [x.split("=", 1) for x in (rest[:rest.index("--")] if "--" in rest else rest)]
    base = int(os.environ.get("RUN", "1"))   # the first run's number, for builds that take turns
    for run in range(base, base + int(runs)):
        for p in prompts.split(","):
            e = Engine(model, build, env, args, f"{model}-{test}-{p}-{run}")
            f = e.ask(f"RESTORE {S}/{model}-{p}.sess", "RESTORED")
            if turn:
                first = json.load(open(f"{S}/{model}-{p}.json"))["tokens"][0]
                new = ids("a120000").split(",")[5000:5000 + int(n)]
                r = e.gen(1, p, then=[first, *new]); peak = e.end()
                read = r["prompt"] - r["reused"]; tps = round(1000 * read / r["prompt_ms"], 2)
                say(f"{model} {p} turn {test} run {run}: {read} new tokens read in {r['prompt_ms'] / 1000:.1f} s, {tps:.1f} tok/s, next token {r['tokens']}, peak {peak} MiB, {e.disk} MiB from disk, others {r['others']} threads")
                rec = {"time": time.strftime("%F %T"), "suite": "i4-turn", "tool": "strata-fourgbvram", "test": f"{model}/{p}/{test}", "run": run, "exit": 0, "peak_mib": peak,
                       "governor": open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip(), "n_prompt": r["prompt"], "n_gen": 1, "model": MODELS[model][1],
                       "args": " ".join([f"{k}={v}" for k, v in env] + args), "build": build, "prompt_tps": tps, "read": read, "prompt_ms": r["prompt_ms"], "next": r["tokens"], "disk_mib": e.disk, "others": r["others"], "session": True}
                subprocess.run([sys.executable, f"{W}/bench/record.py"], input=json.dumps(rec), text=True, check=True)
                continue
            r = e.gen(int(n), p)
            peak = e.end()
            want = json.load(open(f"{S}/{model}-{p}.json"))["tokens"] if os.path.exists(f"{S}/{model}-{p}.json") else []
            m = min(len(want), len(r["tokens"])); same = next((i for i in range(m) if want[i] != r["tokens"][i]), m)
            say(f"{model} {p} {test} run {run}: {r['n']} tokens {r['tps']:.2f} tok/s, {r['right']}/{r['guessed']} right, {sha(r['tokens'])}, as when read: {same}/{m}, restored in {float(f[3]) / 1000:.1f} s, peak {peak} MiB, {e.disk} MiB from disk, others {r['others']} threads")
            rec = {"time": time.strftime("%F %T"), "suite": "i4", "tool": "strata-fourgbvram", "test": f"{model}/{p}/{test}", "run": run, "exit": 0, "tps": r["tps"], "peak_mib": peak,
                   "governor": open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip(), "n_prompt": r["prompt"], "n_gen": r["n"], "model": MODELS[model][1],
                   "args": " ".join([f"{k}={v}" for k, v in env] + args), "build": build, "guessed_right": r["right"], "guessed": r["guessed"], "decode_ms": r["ms"], "ids_sha": sha(r["tokens"]), "as_read": f"{same}/{m}", "disk_mib": e.disk, "others": r["others"], "session": True}
            subprocess.run([sys.executable, f"{W}/bench/record.py"], input=json.dumps(rec), text=True, check=True)
