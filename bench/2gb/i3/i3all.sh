#!/bin/bash
# item 3's measurement: the new build (i3) three times everywhere, the old one (ag) three times at 4k and 32k and once
# at 64k and 120k (M5/M6 recorded three runs of those); Qwen4 UD-IQ2_XS and Qwen3.6 UD-Q4_K_M with --dense-type q5_k.
W=~/2gbvram; L=$W/m5/long
A=$W/ag/build/strata-fourgbvram; B=$W/i3/build/strata-fourgbvram
Q4="--model $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
Q36="--model $W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --dense-type q5_k"
P4=$W/i3/p4k.ids
export PLAN="q4-new-4k|$B|$Q4|$P4|3
q4-old-4k|$A|$Q4|$P4|3
q4-new-32k|$B|$Q4|$L/n32000.ids|3
q4-old-32k|$A|$Q4|$L/n32000.ids|3
q4-new-64k|$B|$Q4|$L/n64000.ids|3
q4-old-64k|$A|$Q4|$L/n64000.ids|1
q4-new-120k|$B|$Q4|$L/n120000.ids|3
q4-old-120k|$A|$Q4|$L/n120000.ids|1
q36-new-4k|$B|$Q36|$P4|3
q36-old-4k|$A|$Q36|$P4|3
q36-new-32k|$B|$Q36|$L/n32000.ids|3
q36-old-32k|$A|$Q36|$L/n32000.ids|3
q36-new-64k|$B|$Q36|$L/n64000.ids|3
q36-old-64k|$A|$Q36|$L/n64000.ids|1
q36-new-120k|$B|$Q36|$L/n120000.ids|3
q36-old-120k|$A|$Q36|$L/n120000.ids|1"
$W/i3/i3long.sh
