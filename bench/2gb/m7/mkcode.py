# mkcode.py - three coding prompts (a source file and a task), Qwen chat format with an empty think block:
# c1 C++ unit tests, c2 Python refactor, c3 explain and find bugs. Token ids to c1.ids c2.ids c3.ids.
import sys, os
sys.path.insert(0, os.path.expanduser("~/2gbvram/2gbVramStrata/tools"))
import strata_tokenizer as ST
tok = ST.Tokenizer.from_dir(os.path.expanduser("~/2gbvram/tok/qwen36/tokenizer"))
L = os.path.expanduser("~/2gbvram/llama.cpp")
cases = {
 "c1": (f"{L}/src/llama-sampler.cpp", 9000, "Write GoogleTest unit tests for the top-k and top-p samplers in the file above. Show the complete test file."),
 "c2": ("/usr/lib/python3.14/textwrap.py", 9000, "Refactor the TextWrapper class above: add type hints to every method and split _wrap_chunks into smaller helper methods. Show the new code."),
 "c3": (f"{L}/common/arg.cpp", 9000, "Explain what the code above does, then list concrete bugs or risky spots you can find, citing the function names."),
}
for k, (f, chars, task) in cases.items():
    src = open(f, errors="replace").read()[:chars*3]
    ids = tok.encode("<|im_start|>user\n```\n" + src + "\n```\n\n" + task + "<|im_end|>\n<|im_start|>assistant\n<think></think>\n", parse_special=True)
    if len(ids) > 4200:
        body = tok.encode(src)[:3900]
        ids = tok.encode("<|im_start|>user\n```\n", parse_special=True) + body + tok.encode("\n```\n\n" + task + "<|im_end|>\n<|im_start|>assistant\n<think></think>\n", parse_special=True)
    open(os.path.expanduser(f"~/2gbvram/m7/{k}.ids"), "w").write(",".join(map(str, ids)))
    print(k, len(ids))
