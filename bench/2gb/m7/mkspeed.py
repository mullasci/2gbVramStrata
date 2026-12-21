# mkspeed.py - upstream's speed prompt (bench/speed/prompt.txt, about 1,900 tokens) as one chat turn in Qwen's format
# with an empty think block, as p1-p3 and c1-c3. Token ids to ~/2gbvram/m7/s1.ids.
import sys, os
R = os.path.expanduser("~/2gbvram/2gbVramStrata")
sys.path.insert(0, R + "/tools")
import strata_tokenizer as ST
tok = ST.Tokenizer.from_dir(os.path.expanduser("~/2gbvram/tok/qwen36/tokenizer"))
text = open(R + "/bench/speed/prompt.txt", encoding="utf-8").read()
ids = tok.encode("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think></think>\n", parse_special=True)
open(os.path.expanduser("~/2gbvram/m7/s1.ids"), "w").write(",".join(map(str, ids)))
print("s1", len(ids))
