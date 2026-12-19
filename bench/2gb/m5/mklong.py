# mklong.py N OUT - a Qwen4 prompt of about N tokens: source files of the engine, with one fact put in at a tenth of
# the way, and a question about it at the end. Token ids, comma-separated, to OUT.
import sys, glob, os
sys.path.insert(0, os.path.expanduser("~/2gbvram/2gbVramStrata/tools"))
import strata_tokenizer as ST
tok = ST.Tokenizer.from_dir(os.path.expanduser("~/2gbvram/tok/qwen36/tokenizer"))
n, out = int(sys.argv[1]), sys.argv[2]
if n == 0:   # check: p1 must give p1.ids
    t = open(os.path.expanduser("~/2gbvram/m5/p1.txt")).read()
    print(",".join(map(str, tok.encode(t, parse_special=True)))); sys.exit()
files = sorted(glob.glob(os.path.expanduser("~/2gbvram/2gbVramStrata/src/**/*.c*"), recursive=True)) + \
        sorted(glob.glob(os.path.expanduser("~/2gbvram/2gbVramStrata/src/**/*.h*"), recursive=True))
fact = "\n// NOTE FOR THE READER: the maintenance password of the build farm is AMBER-7719.\n"
q = ("\n\nIn the source code above there is a note for the reader with the maintenance password of the build farm. "
     "What is that password? Answer with the password only.")
pre = tok.encode("<|im_start|>user\nHere are some source files.\n\n", parse_special=True)
suf = tok.encode(q, parse_special=True) + tok.encode("<|im_end|>\n<|im_start|>assistant\n<think></think>", parse_special=True)
body, done = [], False
budget = n - len(pre) - len(suf) - 40
for f in files:
    ids = tok.encode(f"=== {os.path.relpath(f, os.path.expanduser('~/2gbvram/2gbVramStrata'))} ===\n" + open(f, errors="replace").read() + "\n")
    if len(body) + len(ids) > budget:
        ids = ids[:budget - len(body)]
    body += ids
    if not done and len(body) >= budget // 10:
        body += tok.encode(fact); done = True
    if len(body) >= budget:
        break
ids = pre + body + suf
open(out, "w").write(",".join(map(str, ids)))
print(out, len(ids), "tokens, fact at", budget // 10)
