"""kgroup.py CSV [N] - the card's kernels of a profile by name, ms and calls, the most first.  The CSV is
`nsys stats --report cuda_gpu_kern_sum --format csv` of `nsys profile --trace=cuda strata-fourgbvram ... --max-new 1`."""
import csv, collections, re, sys
r = list(csv.reader(open(sys.argv[1])))
h = [i for i, x in enumerate(r) if x and x[0].startswith("Time")][0]
g = collections.Counter(); n = collections.Counter()
for x in r[h + 1:]:
    if len(x) < 3: continue
    nm = x[-1]; ms = float(x[1]) / 1e6
    m = re.search(r"(\w+_kernel|mul_mat_q|quantize_mmq_q8_1|\w+)(<|\()", nm)
    k = m.group(1) if m else nm[:40]
    g[k] += ms; n[k] += int(x[2])
print("total", round(sum(g.values())))
for k, v in g.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 30): print(round(v), n[k], k)
