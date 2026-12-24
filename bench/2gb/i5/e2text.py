"""e2text.py - E2's text: the first 2,048 tokens of eight source files in seven languages, one after another in one context
(16,384 tokens), each under a line with its path, as a coding agent reads files; no chat around it.  Writes e2.ids and
e2.files (a file's first row and its path).  The files: llama.cpp's at 3cf0325 and this repository's at 87a82fbb."""
import os, pathlib, sys
W = pathlib.Path(os.path.expanduser("~/2gbvram")); L = W / "llama.cpp"; R = pathlib.Path(sys.argv[1])   # this repository's tree
sys.path.insert(0, str(R / "tools"))
import strata_tokenizer as ST
t = ST.Tokenizer.from_dir(str(W / "tok/qwen4/tokenizer"))
FILES = [("C++", L, "common/sampling.cpp"), ("Python", L, "gguf-py/gguf/vocab.py"), ("C", L, "ggml/src/ggml-alloc.c"), ("shell", L, "ci/run.sh"),
         ("TypeScript", L, "tools/ui/src/lib/services/chat.service.ts"), ("CUDA", R, "src/kernels/cuda/pascal_mmvq.cuh"),
         ("Kotlin", L, "examples/llama.android/lib/src/main/java/com/arm/aichat/internal/gguf/GgufMetadataReaderImpl.kt"), ("Python", R, "serve/server.py")]
ids, rows = [], []
for lang, root, name in FILES:
    v = t.encode(f"=== {name} ===\n" + (root / name).read_text(encoding="utf-8"))
    assert len(v) > 2100, (name, len(v))
    rows.append(f"{len(ids)}\t{lang}\t{'llama.cpp' if root == L else 'this repository'}\t{name}"); ids += v[:2048]
assert len(ids) == 16384 and not any(x >= 248044 for x in ids), "a special token"
pathlib.Path("e2.ids").write_text(",".join(map(str, ids)) + "\n"); pathlib.Path("e2.files").write_text("\n".join(rows) + "\n")
print(len(ids), "tokens"); print("\n".join(rows)); print(repr(t.decode(ids[2040:2060])))
