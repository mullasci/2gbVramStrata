#!/bin/bash
# llama.cpp 3cf0325 with its MTP draft, Qwen3.6 UD-Q2_K_XL, p1-p3, drafts of 1-3, 3 interleaved runs
W=~/2gbvram; cd $W/review/llspec; : > all.txt
for run in 1 2 3; do for n in 1 2 3; do for p in p1 p2 p3; do
  r=$(./ll.sh m$n-$p-r$run Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf $W/prompts/$p.txt --spec-type draft-mtp --spec-draft-n-max $n -otd exps=CPU)
  echo "n$n $p run $run | $(echo "$r" | head -1) | $(echo "$r" | grep -E ' decoded' | sed 's/.*decoded/decoded/') | $(echo "$r" | grep -E 'accept  ' | sed 's/.*accept/accept/')" >> all.txt
done; done; done
echo done >> all.txt
