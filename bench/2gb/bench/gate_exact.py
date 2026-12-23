"""gate_exact.py VEC_ENG VEC_LL - layer 0's hyper-connection gate of the 4th token computed exactly (float64, the
weights dequantized from the GGUF), against the engine's and llama.cpp's: which of the two is nearer.
   xn (identical in both) -> down = W_down xn (Q8_0 rows 0..255 of hc_attn_down_inject) -> lo = silu(down / 4)
   -> gate = W_up lo (Q6_K hc_attn_up)."""
import array, math, os, struct, sys
sys.path.insert(0, os.path.expanduser("~/2gbvram/bench"))
import gguf_reader as G

VE, VL = sys.argv[1:3]
PATH = os.path.expanduser("~/2gbvram/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf")
g = G.GGUFFile(PATH)
T = {t.name: t for t in g.tensors}


def raw(name, nbytes):
    t = T[name]
    with open(PATH, "rb") as f:
        f.seek(g.data_start + t.offset)
        return f.read(nbytes)


def f16(b, o):
    return struct.unpack_from("<e", b, o)[0]


def q8_0_rows(name, n_in, rows):
    b = raw(name, rows * n_in // 32 * 34)
    out = []
    for r in range(rows):
        row = []
        base = r * n_in // 32 * 34
        for k in range(n_in // 32):
            o = base + k * 34
            d = f16(b, o)
            q = struct.unpack_from("<32b", b, o + 2)
            row.extend(d * x for x in q)
        out.append(row)
    return out


def q6_k_rows(name, n_in, rows):
    nb = n_in // 256
    b = raw(name, rows * nb * 210)
    out = []
    for r in range(rows):
        row = [0.0] * n_in
        for k in range(nb):
            o = (r * nb + k) * 210
            ql = b[o:o + 128]
            qh = b[o + 128:o + 192]
            sc = struct.unpack_from("<16b", b, o + 192)
            d = f16(b, o + 208)
            y = k * 256
            for half in range(2):
                qlo, qho, so = 64 * half, 32 * half, 8 * half
                for l in range(32):
                    i = l // 16
                    q1 = ((ql[qlo + l] & 0xF) | (((qh[qho + l] >> 0) & 3) << 4)) - 32
                    q2 = ((ql[qlo + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4)) - 32
                    q3 = ((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) - 32
                    q4 = ((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) - 32
                    row[y + l] = d * sc[so + i] * q1
                    row[y + l + 32] = d * sc[so + i + 2] * q2
                    row[y + l + 64] = d * sc[so + i + 4] * q3
                    row[y + l + 96] = d * sc[so + i + 6] * q4
                y += 128
        out.append(row)
    return out


def load(p):
    a = array.array("f")
    with open(p, "rb") as f:
        a.frombytes(f.read())
    return list(a)


xn = load(f"{VE}/pos3-blk0-hc_norm.f32")
t_di, t_up = T["blk.0.hc_attn_down_inject.weight"], T["blk.0.hc_attn_up.weight"]
print("types", t_di.type_name, t_di.shape, t_up.type_name, t_up.shape)
W_down = q8_0_rows("blk.0.hc_attn_down_inject.weight", 8192, 256)
down = [math.fsum(w * x for w, x in zip(row, xn)) for row in W_down]
lo = [(v / 4) / (1 + math.exp(-(v / 4))) for v in down]
W_up = q6_k_rows("blk.0.hc_attn_up.weight", 256, 8192)
gate = [math.fsum(w * x for w, x in zip(row, lo)) for row in W_up]
ge, gl = load(f"{VE}/pos3-blk0-hc_gate.f32"), load(f"{VL}/hc_gate-0.f32")
de = load(f"{VE}/pos3-blk0-hc_down.f32")[:256]
norm = math.sqrt(sum(v * v for v in gate))
for who, v in (("engine", ge), ("llama.cpp", gl)):
    err = math.sqrt(sum((a - b) ** 2 for a, b in zip(v, gate)))
    print(f"gate: {who:9s} vs exact: rel L2 {err / norm:.5f}")
nd = math.sqrt(sum(v * v for v in down))
print(f"down: engine vs exact: rel L2 {math.sqrt(sum((a - b) ** 2 for a, b in zip(de, down))) / nd:.5f}")
lo_max = max(abs(v) for v in lo)
print(f"lo: max |lo| {lo_max:.3f}, rms {math.sqrt(sum(v * v for v in lo) / len(lo)):.3f} (one Q8_K scale for all 256)")
