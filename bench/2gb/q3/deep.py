"""deep.py BUILD [xl,iq2] - long.py's decode runs again with nothing between them: bench.lock is held for a whole file's runs, and a first run,
not counted, brings the file into the page cache.  Three runs a file, runs 11 to 13 of the test decode (suite q3-long).  4 minutes a file."""
import fcntl, os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "long.py")).read().split("for m in files:")[0]; exec(src)
lock = open(f"{W}/bench.lock", "a"); real = fcntl.flock
for m in files:
    real(lock, fcntl.LOCK_EX); g["fcntl"].flock = lambda *_: None; first = None
    for run in (0, 11, 12, 13):
        e = g["Engine"](m, build, log=f"deep-{m}-{run}"); e.ask(f"RESTORE {S}/{m}-{P}.sess", "RESTORED"); d = g["disk_mib"](e.p.pid); r = e.gen(128, P); d = g["disk_mib"](e.p.pid) - d; peak = e.end(); first = first or r["tokens"]
        say(f"{m} run {run}: {r['tps']} tok/s, {r['right']}/{r['guessed']} right, {sha(r['tokens'])}, peak {peak} MiB, {e.disk} MiB from disk, {d} of them while decoding, others {r['others']} threads")
        if run: record(m, "decode", run, e, peak, r, session=True, as_read=r["tokens"] == first, disk_decode_mib=d)
    real(lock, fcntl.LOCK_UN)
say("done")
