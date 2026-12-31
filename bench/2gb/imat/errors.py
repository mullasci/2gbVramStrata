#!/usr/bin/env python3
"""errors.py MODEL.gguf DENSE.TXT [OUT.TSV] - what better rounding is worth on a model's real matrices, without running the model: every matrix that
--dense-type quantizes again, rounded in five ways, and the error its output gets on inputs of the size imat.py wrote for each column.
  Q5_K now      ggml's reference, as the engine does       Q5_K fine   the finer search of ggml's quantizer for importance data, without data
  Q5_K weighed  the same with the data                     Q6_K, Q6_K weighed   one bit more
The squared errors are given against "Q5_K now".  OUT.TSV gets a line a matrix: its columns and rows, its output squared, and the squared
errors, for picking the matrices worth another bit.  THREADS in the environment (10).  Needs weigh.so beside it and bench/q4split.py."""
import array, collections, ctypes, math, os, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.expanduser("~/2gbvram/bench"), os.path.join(H, "..", "bench")]
import q4split as q
WAYS = [("Q5_K now", 13, 0), ("Q5_K fine", 13, 1), ("Q5_K weighed", 13, 2), ("Q6_K", 14, 0), ("Q6_K weighed", 14, 2)]


def importance(path):
    out = {}
    for line in open(path):
        name, n, count, *w = line.split(); assert len(w) == int(n), name; out[name] = array.array("f", map(float, w))
    return out


if __name__ == "__main__":
    lib = ctypes.CDLL(os.path.join(H, "weigh.so")); kv, tensors, data = q.parse(sys.argv[1]); imp = importance(sys.argv[2]); t0 = time.time()
    ints = lambda v: (ctypes.c_int * len(v))(*v); E = collections.defaultdict(list); left = []; size = collections.Counter()
    tsv = open(sys.argv[3], "w") if len(sys.argv) > 3 else None
    if tsv: print("matrix", "columns", "rows", "output", *(n for n, *_ in WAYS), sep="\t", file=tsv)
    with open(sys.argv[1], "rb") as f:
        for name, dims, t, off in tensors:
            if name not in imp or t not in (1, 8, 30): continue
            rows = math.prod(dims[1:]); f.seek(data + off); src = f.read(q.nbytes(t, dims)); out = (ctypes.c_double * (len(WAYS) + 1))()
            w = imp[name]; assert len(w) == dims[0], name
            rc = lib.weigh_errors(t, src, ctypes.c_int64(dims[0]), ctypes.c_int64(rows), (ctypes.c_float * len(w)).from_buffer(w), len(WAYS), ints([x[1] for x in WAYS]), ints([x[2] for x in WAYS]), out, int(os.environ.get("THREADS", "10")))
            assert rc == 0, name
            if tsv: print(name, dims[0], rows, *("%.6g" % x for x in out), sep="\t", file=tsv)
            E[name.split(".", 2)[2].rsplit(".", 1)[0]].append(list(out)); size[name.split(".", 2)[2].rsplit(".", 1)[0]] += math.prod(dims)
    print("| Matrices | How many | Weights, millions | Error of the output now | " + " | ".join(n for n, *_ in WAYS[1:]) + " |\n|---|---:|---:|---:|" + "---:|" * (len(WAYS) - 1))
    def row(name, v, n):
        r = [sum(x[k] / x[1] for x in v) / len(v) for k in range(2, len(WAYS) + 1)]
        print(f"| {name} | {len(v)} | {n / 1e6:.0f} | {100 * sum(math.sqrt(x[1] / x[0]) for x in v) / len(v):.2f}% | " + " | ".join("%.3f" % x for x in r) + " |")
    for k in sorted(E): row(k, E[k], size[k])
    row("all", [x for v in E.values() for x in v], sum(size.values())); print(f"{time.time() - t0:.0f} s; importance data without a matrix to round here: {len(imp) - sum(map(len, E.values()))}")
