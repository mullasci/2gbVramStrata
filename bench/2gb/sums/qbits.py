"""qbits.py NEW OLD - qbits.cu's two files: the integers and the scales must be the same to the bit, and each sum of NEW must be the 16-bit
float of scale times the integers' sum (in 32-bit floats, or a step beside it: the scale is stored in 16 bits).  Exit 0 if so."""
import struct, sys
a, b = (open(p, "rb").read() for p in sys.argv[1:3]); assert len(a) == len(b)
half = lambda x: struct.unpack("<e", x)[0]
at = bad = 0
while at < len(a):
    ty, cols, by, n = struct.unpack_from("<4i", a, at); assert a[at:at + 16] == b[at:at + 16]; at += 16
    x, y = a[at:at + n], b[at:at + n]; at += n
    kind = 32 if ty in (2, 3, 7, 12, 13, 19) else 16 if ty == 10 else 0
    ints = scales = sums = blocks = 0; worst = old = 0.0
    for o in range(0, n - 128 * 144, 144):
        blocks += 1; X, Y = x[o:o + 144], y[o:o + 144]; ints += X[16:] != Y[16:]; q = struct.unpack("<128b", X[16:])
        if not kind: scales += X[:16] != Y[:16]; continue
        S = [(4 * i, 4 * i + 2, 32 * i, 32) for i in range(4)] if kind == 32 else [(2 * (i // 4), 4 + 2 * i, 16 * i, 16) for i in range(6)]
        for d, s, i, w in S:
            scales += X[d:d + 2] != Y[d:d + 2]; D, V = half(X[d:d + 2]), half(X[s:s + 2]); want = D * sum(q[i:i + w])
            e = abs(V - want) / max(abs(want), 1e-6) if want or V else 0.0; worst = max(worst, e); sums += e > 2e-3; old = max(old, abs(half(Y[s:s + 2]) - want) / (D or 1))
    bad += ints + scales + sums
    print(f"type {ty:2} {cols} {'by ids  ' if by else 'straight'}: {blocks} blocks, integers differ in {ints}, scales in {scales}, sums off in {sums} (at most {worst:.5f}); the old sums were off by up to {old:.2f} scales")
print("as it should be" if not bad else f"{bad} WRONG"); sys.exit(bool(bad))
