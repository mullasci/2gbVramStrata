# mkagent.py N OUT - a long coding prompt of about N tokens for Qwen4: the engine's source files (as mklong.py takes
# them), then a task on one of the first of them: rewrite src/artifact/gguf_reader.cpp with better error messages.
# Token ids, comma-separated, to OUT.
import sys, glob, os
sys.path.insert(0, os.path.expanduser("~/2gbvram/2gbVramStrata/tools"))
import strata_tokenizer as ST
tok = ST.Tokenizer.from_dir(os.path.expanduser("~/2gbvram/tok/qwen36/tokenizer"))
n, out = int(sys.argv[1]), sys.argv[2]
R = os.path.expanduser("~/2gbvram/2gbVramStrata")
files = sorted(glob.glob(f"{R}/src/**/*.c*", recursive=True)) + sorted(glob.glob(f"{R}/src/**/*.h*", recursive=True))
task = ("\n\nRewrite src/artifact/gguf_reader.cpp from the files above so that every error it throws names the file "
        "and the byte offset where reading failed. Keep its interface. Show the complete new file.")
pre = tok.encode("<|im_start|>user\nHere are some source files of a project.\n\n", parse_special=True)
suf = tok.encode(task) + tok.encode("<|im_end|>\n<|im_start|>assistant\n<think></think>\n", parse_special=True)
body = []
budget = n - len(pre) - len(suf) - 40
for f in files:
    ids = tok.encode(f"=== {os.path.relpath(f, R)} ===\n" + open(f, errors="replace").read() + "\n")
    if len(body) + len(ids) > budget:
        ids = ids[:budget - len(body)]
    body += ids
    if len(body) >= budget:
        break
ids = pre + body + suf
open(out, "w").write(",".join(map(str, ids)))
print(out, len(ids), "tokens")
