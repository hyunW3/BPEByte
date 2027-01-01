#!/bin/bash
# 1B AUNet S-NIAH with an inference-time patch cap (no retraining): same pairs and scorer as the paper S-NIAH
# (scripts/niah/score_probe_pairs.py). base = the unpatched paper checkpoint through the patched tree
# (cap fields absent -> identical boundaries).
#   run_niah1b.sh <J from make_cap_1b.sh> <out dir> <paper consolidated dir> <S-NIAH pairs jsonl>     (4 GPUs)
J=$1; O=$2; C=$3; P=$4; HERE="$(cd "$(dirname "$0")" && pwd)"; A=${AUNET_ROOT:-$(cd "$HERE/../../.." && pwd)}; PY=${PY:-python}
cd $J/lingua_cap; export PYTHONPATH=$PWD AUNET_ROOT=$A; mkdir -p $O
run(){ CUDA_VISIBLE_DEVICES=$1 $PY $A/scripts/niah/score_probe_pairs.py --family aunet --tag $2 --ckpt $3 \
  --pairs $P --out $O/cells_$2.jsonl --items_out $O/$2_items.jsonl > $O/$2.log 2>&1; echo "$2 exit=$?" >> $O/done.log; }
( run 0 aunet1b_base $C; run 0 aunet1b_wcap9 $J/ck1b/aunet1b_wcap9/consolidated ) &
run 1 aunet1b_bcap9 $J/ck1b/aunet1b_bcap9/consolidated &
run 2 aunet1b_wcap8 $J/ck1b/aunet1b_wcap8/consolidated &
run 3 aunet1b_bcap10 $J/ck1b/aunet1b_bcap10/consolidated &
wait; echo ALL_DONE >> $O/done.log
