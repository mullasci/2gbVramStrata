"""prof.py A B TOKENS - what profile B's TOKENS more tokens cost on the card: its kernels and copies less profile A's, ms and MB a
token (nsys .nsys-rep files; exported to sqlite once).  The kernels of recorded launches (CUDA graphs) are not in a profile."""
import collections, os, sqlite3, subprocess, sys
def load(rep):
    db = rep.rsplit(".", 1)[0] + ".sqlite"
    if not os.path.exists(db): subprocess.run(["nsys", "export", "--type=sqlite", "-o", db, rep], check=True, capture_output=True)
    c = sqlite3.connect(db); k = collections.Counter(); n = collections.Counter()
    for name, dur, cnt in c.execute("select s.value, sum(end-start), count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName group by 1"): k[name] += dur / 1e6; n[name] += cnt
    kinds = {1: "copy H2D", 2: "copy D2H", 8: "copy D2D"}
    for kind, dur, by, cnt in c.execute("select copyKind, sum(end-start), sum(bytes), count(*) from CUPTI_ACTIVITY_KIND_MEMCPY group by 1"):
        k[kinds.get(kind, f"copy {kind}")] += dur / 1e6; n[kinds.get(kind, f"copy {kind}")] += cnt; k[kinds.get(kind, f"copy {kind}") + " MB"] += by / 1e6
    return k, n
a, b, per = sys.argv[1], sys.argv[2], float(sys.argv[3])
(ka, na), (kb, nb) = load(a), load(b)
d = {x: (kb[x] - ka[x]) / per for x in kb}; tot = sum(v for x, v in d.items() if not x.startswith("copy"))
print(f"kernels {tot:.1f} ms a token, copies {sum(v for x, v in d.items() if x.startswith('copy') and not x.endswith('MB')):.1f} ms")
for x, v in sorted(d.items(), key=lambda t: -t[1])[:22]: print(f"  {v:8.2f} {'MB' if x.endswith('MB') else 'ms'}  {(nb[x] - na[x]) / per:7.1f} x  {x}")
