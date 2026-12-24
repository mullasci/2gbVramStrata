"""densefile.py SRC OUT - a model in one GGUF file (Qwen3.6) with the matrices that --dense-type q5_k quantizes again in that Q5_K, by the
engine's own quantizer, and everything else as it is: review/kl4/q4parts.py's variant dense-q5_k for a file of one part."""
import ctypes, os, sys, time
sys.path.insert(0, os.path.expanduser("~/2gbvram/review/kl4"))
import q4parts as p
q = p.q; src, out = sys.argv[1:]; t0 = time.time()
kv, tensors, data = q.parse(src)
plan = [(n, dims, 13 if p.DENSE.match(n) and t == 8 else t, t, data + off) for n, dims, t, off in tensors]
h, offs, size = p.header([x[:3] for x in plan], kv)
lib = ctypes.CDLL(os.path.expanduser("~/2gbvram/review/kl4/convert.so")); changed = 0
with open(src, "rb") as s, open(out, "wb") as f:
    f.write(h)
    for (name, dims, to, t, at), off in zip(plan, offs):
        f.seek(len(h) + off)
        left = q.nbytes(t, dims)
        if to != t:
            s.seek(at); buf = ctypes.create_string_buffer(q.nbytes(to, dims)); a, b = q.row_bytes(t, dims[0]), q.row_bytes(to, dims[0])
            rc = lib.convert_rows(t, to, s.read(left), buf, *map(ctypes.c_int64, (dims[0], left // a, a, b)))
            assert rc == 0, (name, rc)
            f.write(buf.raw); changed += 1; continue
        f.flush()
        while left:
            n = os.sendfile(f.fileno(), s.fileno(), at, left)
            assert n > 0, name
            at, left = at + n, left - n
        f.seek(0, 2)
    f.truncate(len(h) + size)
print(f"{len(plan)} tensors, {changed} quantized again, {(len(h) + size) / 2**30:.2f} GiB, {time.time() - t0:.0f} s")
