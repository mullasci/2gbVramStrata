# sim.py - of each answer's tokens, the share the card's head rows hold when it is picked: the first N ids (static),
# or the first B ids and a ring of N - B slots with the context's tokens (prompt, then answer), first seen first out.
import sys, os, collections
def ids(f): return [int(x) for x in open(f).read().replace(",", " ").split()]
M = os.path.expanduser("~/2gbvram")
cases = [(f"p{i}", f"{M}/m5/p{i}.ids", f"{M}/m6/m6r/UD-IQ2_XS-p{i}-plain-1/out") for i in (1, 2, 3)] + \
        [(f"c{i}", f"{M}/m7/c{i}.ids", f"{M}/m7/c{i}.plain.out") for i in (1, 2, 3)]
def ring(prompt, ans, N, B):
    slots = N - B; q = collections.deque(); have = set(); hit = 0
    def add(t):
        if t < B or t in have: return
        if len(q) == slots: have.discard(q.popleft())
        q.append(t); have.add(t)
    for t in prompt: add(t)
    for t in ans:
        hit += t < B or t in have
        add(t)
    return hit / len(ans)
for N in (8192, 16384, 40960):
    print(f"N={N}")
    for name, p, a in cases:
        P, A = ids(p), ids(a)
        row = [f"static {sum(t < N for t in A)/len(A):.0%}"]
        for B in (N // 2, N - 2048, N - 1024):
            row.append(f"B={B} {ring(P, A, N, B):.0%}")
        print(f"  {name} ({len(P)}+{len(A)}): " + "  ".join(row))
