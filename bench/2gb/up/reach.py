#!/usr/bin/env python3
"""U6 without the card: which of the answers' tokens can Qwen4's draft guess at all?  The card holds the head's rows of the first 6,144
ids and of the last 2,048 other tokens of the context (the head ring, M7).  `more`: with a 2-bit copy of N rows on top, the next ids.
reach.py (on the ML350)"""
import collections
import glob
import os

M = os.path.expanduser("~/2gbvram")


def ids(f):
    return [int(x) for x in open(f).read().replace(",", " ").split()]


def reach(prompt, ans, more):
    ring, have, hit = collections.deque(), set(), 0
    first = 6144 + more

    def add(t):
        if t < 6144 or t in have:
            return
        if len(ring) == 2048:
            have.discard(ring.popleft())
        ring.append(t), have.add(t)
    for t in prompt:
        add(t)
    for t in ans:
        hit += t < first or t in have
        add(t)
    return hit / len(ans)


tot = collections.Counter()
print("prompt | tokens | reachable now | + 16,384 rows | + 32,768 | + 65,536 | all: 100%")
for name in ("p1", "p2", "p3", "c1", "c2", "c3", "s1", "a32000", "a64000", "a120000"):
    p = next(f for f in (f"{M}/m5/{name}.ids", f"{M}/m7/{name}.ids") if os.path.exists(f))
    outs = [f for s in ("i4-ring-q4", "ring-fix", "m7r-ring", "m7s-ring", "m7long-ring", "m7-ring", "sums") for f in
            glob.glob(f"{M}/results/raw/{s}*{name}*-r1-*.out")] or glob.glob(f"{M}/results/raw/*q4*{name}*-r1-*.out")
    outs = [o for o in outs if len(ids(o)) >= 60] if outs else []
    if not outs:
        print(name, "no output kept"); continue
    a = ids(outs[0]); r = [reach(ids(p), a, m) for m in (0, 16384, 32768, 65536)]
    print(f"{name} | {len(a)} | " + " | ".join(f"{x:.0%}" for x in r) + f" | {os.path.basename(outs[0])}")
    for k, x in enumerate(r):
        tot[k] += x * len(a)
    tot["n"] += len(a)
print("all | %d | " % tot["n"] + " | ".join(f"{tot[k] / tot['n']:.1%}" for k in range(4)))
