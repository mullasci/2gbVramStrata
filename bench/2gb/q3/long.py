"""long.py BUILD [xl,iq2] - Qwen4 UD-Q3_K_XL and UD-IQ2_XS at 119,960 tokens (a120000), as i4/sess.py runs it (q4km-q6: UD-Q4_K_M with
--dense-q6-mib 62): one process reads the prompt from its first token (one run), saves the session and decodes 128 tokens there; then three
processes bring it back and decode the same 128.  BUILD: a folder of ~/2gbvram with build/strata-fourgbvram.  Rows in bench.db, suite q3-long;
sessions in SESS (the big disk); the answer's tokens in long-FILE.json.  bench.lock is held for a process; ../rows/nolock.py runs this under a
lock that the caller holds, so that no other test comes between.  25 to 30 minutes a file."""
import os, sys
build, files = sys.argv[1], (sys.argv[2:] or ["xl,iq2"])[0].split(","); sys.argv = ["sess.py", "none"]; W = os.path.expanduser("~/2gbvram"); g = {}
exec(open(f"{W}/i4/sess.py").read().split('if sys.argv[1] == "make":')[0], g); json, sha, say = g["json"], g["sha"], g["say"]
g["D"] = f"{W}/q3"; S = os.environ.get("SESS", "/mnt/AI-models/2gbvram/q3"); os.makedirs(S, exist_ok=True); P = "a120000"
Q = "Qwen4-35B-A3B-UD-"; M = {"xl": (Q + "Q3_K_XL", ["--dense-type", "q5_k"]), "iq2": (Q + "IQ2_XS", []), "q4km-q6": (Q + "Q4_K_M", ["--dense-type", "q5_k", "--dense-q6-mib", "62"])}
g["MODELS"].update({k: (["--model", f"{W}/models/{n}-00001-of-00002.gguf", *a], n) for k, (n, a) in M.items()})


def record(m, test, run, e, peak, r, **more):
    rec = {"time": g["time"].strftime("%F %T"), "suite": "q3-long", "tool": "strata-fourgbvram", "test": f"{m}/{P}/{test}", "run": run, "exit": 0, "tps": r["tps"], "peak_mib": peak, "n_prompt": r["prompt"], "n_gen": r["n"],
           "governor": open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip(), "model": M[m][0], "args": " ".join(M[m][1]), "build": os.path.basename(os.path.realpath(f"{W}/{build}/build")), "guessed_right": r["right"], "guessed": r["guessed"],
           "decode_ms": r["ms"], "ids_sha": sha(r["tokens"]), "disk_mib": e.disk, "others": r["others"], **more}
    g["subprocess"].run([sys.executable, f"{W}/bench/record.py"], input=json.dumps(rec), text=True, check=True)


for m in files:
    e = g["Engine"](m, build, log=f"long-{m}"); e.gen(1, "c3"); disk0 = g["disk_mib"](e.p.pid); say(f"{m}: ready, warmed with c3")   # the file in the page cache
    a = e.gen(1, P); read = a["prompt"] - a["reused"]; tps = round(1000 * read / a["prompt_ms"], 2); disk = g["disk_mib"](e.p.pid) - disk0
    say(f"{m}: {read} of {a['prompt']} tokens read in {a['prompt_ms'] / 1000:.0f} s, {tps} tok/s, {disk} MiB from disk, others {a['others']} threads")
    f = e.ask(f"SAVE {S}/{m}-{P}.sess", "SAVED"); r = e.gen(128, P); first = r["tokens"]; peak = e.end()
    say(f"{m}: saved {int(f[2]) >> 20} MiB; there {r['tps']} tok/s, {r['right']}/{r['guessed']} right, {sha(first)}, peak {peak} MiB"); json.dump(r, open(f"{W}/q3/long-{m}.json", "w"))
    record(m, "read", 1, e, peak, r, prompt_tps=tps, prompt_ms=a["prompt_ms"], read=read, disk_read_mib=disk, others_read=a["others"])
    for run in (1, 2, 3):
        e = g["Engine"](m, build, log=f"long-{m}-{run}"); e.ask(f"RESTORE {S}/{m}-{P}.sess", "RESTORED"); r = e.gen(128, P); peak = e.end()
        say(f"{m} run {run}: {r['tps']} tok/s, {r['right']}/{r['guessed']} right, {'the same tokens' if r['tokens'] == first else 'OTHER TOKENS'} as when read, peak {peak} MiB, {e.disk} MiB from disk, others {r['others']} threads")
        record(m, "decode", run, e, peak, r, session=True, as_read=r["tokens"] == first)
say("done")
