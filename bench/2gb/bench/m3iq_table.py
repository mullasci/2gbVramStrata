"""m3iq_table.py [SUITE] - suite m3-iq's runs from results/bench.db as the tables of docs/BENCH-2GB.md, section 10."""
import json, sqlite3, sys
suite = sys.argv[1] if len(sys.argv) > 1 else "m3-iq"
db = sqlite3.connect("results/bench.db")
rows = db.execute("SELECT test, run, tps, peak_mib, extra FROM runs WHERE suite=? ORDER BY test, run", (suite,)).fetchall()
by = {}
for test, run, tps, peak, extra in rows:
    x = json.loads(extra or "{}")
    by.setdefault(test, []).append((run, tps, peak, x))
def mean(v): return sum(v) / len(v)
base = {}
for test in sorted(by):
    rs = by[test]
    t = [r[1] for r in rs]
    m = mean(t)
    p, kind = test.split("/")
    if kind == "base": base[p] = (m, rs)
for test in sorted(by, key=lambda s: (s.split("/")[0], ["base", "unpack", "unpack-off"].index(s.split("/")[1]))):
    rs = by[test]
    p, kind = test.split("/")
    t = [r[1] for r in rs]
    m = mean(t)
    spread = (max(t) - min(t)) / m * 100
    vs = "=" if kind == "base" else "%+.1f%%" % ((m / base[p][0] - 1) * 100) if p in base else "?"
    cpu = ", ".join("%.1f" % r[3].get("cpu_experts_ms", float("nan")) for r in rs)
    rw = ", ".join("%.1f" % r[3].get("router_wait_ms", float("nan")) for r in rs)
    ptps = " / ".join("%.1f" % r[3].get("prompt_tps", float("nan")) for r in rs)
    hashes = {r[3].get("out_hash") for r in rs}
    bh = {r[3].get("out_hash") for r in base[p][1]} if p in base else set()
    g = " / ".join("%s/%s" % (r[3].get("guessed_right"), r[3].get("guessed")) for r in rs)
    peaks = ", ".join(str(r[2]) for r in rs)
    print("| %s | %s | %.2f | %.1f%% | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        test, " / ".join("%.2f" % v for v in t), m, spread, vs, cpu, rw, ptps, g, peaks,
        "yes" if len(hashes) == 1 else "no", "yes" if hashes == bh else "no"))
