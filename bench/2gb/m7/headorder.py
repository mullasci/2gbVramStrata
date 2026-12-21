# headorder.py OUT [MB] - the vocabulary's tokens by how often they occur in a corpus of code and English (llama.cpp's
# sources and docs, Python's standard library), the special tokens first. One id a line to OUT.
import sys, os, glob, collections, random
sys.path.insert(0, os.path.expanduser("~/2gbvram/2gbVramStrata/tools"))
import strata_tokenizer as ST
tok = ST.Tokenizer.from_dir(os.path.expanduser("~/2gbvram/tok/qwen36/tokenizer"))
out = sys.argv[1]; budget = float(sys.argv[2] if len(sys.argv) > 2 else 12) * 1e6
H = os.path.expanduser("~/2gbvram/llama.cpp")
files = []
for ext in ("cpp", "h", "c", "cu", "py", "md", "sh", "json", "cmake", "txt"):
    files += glob.glob(f"{H}/**/*.{ext}", recursive=True)
files += glob.glob("/usr/lib/python3.14/**/*.py", recursive=True)
files = [f for f in files if "/test" not in f.lower() or f.endswith(".md")]
random.Random(7).shuffle(files)
c = collections.Counter(); size = 0; n = 0
for f in files:
    try: t = open(f, errors="replace").read()
    except Exception: continue
    if len(t) > 200_000: t = t[:200_000]
    c.update(tok.encode(t)); size += len(t); n += 1
    if size >= budget: break
special = sorted(set(tok.special_tokens.values()))
sp = set(special)
order = special + [i for i, _ in c.most_common() if i not in sp]
open(out, "w").write("\n".join(map(str, order)) + "\n")
print(f"{n} files, {size/1e6:.1f} MB, {sum(c.values())} tokens, {len(c)} distinct, {len(special)} special", file=sys.stderr)
