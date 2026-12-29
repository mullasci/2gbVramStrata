#!/usr/bin/env python3
"""Patches a copy of the engine to count, for the prompt's batches (32 rows and more), how many tokens each of the CPU's experts has:
uses.patch.py SRC.  At its end the engine prints "uses:" and, for 1 to 32 tokens (32: and more), the experts with that many."""
import sys
p = sys.argv[1] + "/src/fourgbvram/cpu_experts.cpp"
s = open(p).read()
a = "    const int n_run = (int) run.size();\n    run.push_back(n);\n"
assert s.count(a) == 1 and "STRATA uses" not in s
s = s.replace(a, a + """    static struct Uses { std::atomic<long long> n[33] = {}; ~Uses() { std::fprintf(stderr, "uses:"); for (int k = 1; k <= 32; ++k) std::fprintf(stderr, " %lld", n[k].load()); std::fprintf(stderr, "\\n"); } } count;   // STRATA uses
    if (rows >= 32) for (int u = 0; u < n_run; ++u) ++count.n[std::min(32, run[(size_t) u + 1] - run[(size_t) u])];
""")
open(p, "w").write(s)
