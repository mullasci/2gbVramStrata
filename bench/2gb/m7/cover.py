# cover.py ORDER OUTFILES... - of the tokens of each answer, the share among the first N ids and among ORDER's first N
import sys, os
sys.path.insert(0, os.path.expanduser("~/2gbvram/2gbVramStrata/tools"))
import strata_tokenizer as ST
tok = ST.Tokenizer.from_dir(os.path.expanduser("~/2gbvram/tok/qwen36/tokenizer"))
order = [int(x) for x in open(sys.argv[1]).read().split()]
for f in sys.argv[2:]:
    ids = [int(x) for x in open(f).read().replace(",", " ").split()]
    row = [os.path.basename(os.path.dirname(f)), str(len(ids))]
    for N in (8192, 16384, 32768, 65536):
        s = set(order[:N])
        row.append(f"{N}: id<N {sum(i < N for i in ids)/len(ids):.0%} ranked {sum(i in s for i in ids)/len(ids):.0%}")
    print(" | ".join(row))
