#!/bin/bash
# 1B AUNet with an inference-time cap of 4 (fixed 4 B / regex 4 chars), no retraining: Despace with the protocol of
# run_despace1b.sh (eval_robustness_aunet2_paper4.yaml, despace_mc, limit 2000, DESPACE_FULL/ANSWER/BITS=1) and
# S-NIAH-1/2/3 with the scorer of run_niah1b.sh.
#   run_cap4_1b.sh <J from make_cap_1b.sh> <out dir> <S-NIAH pairs jsonl>     (4 GPUs)
J=$1; O=$2; P=$3; HERE="$(cd "$(dirname "$0")" && pwd)"; A=${AUNET_ROOT:-$(cd "$HERE/../../.." && pwd)}; PY=${PY:-python}
cd $J/lingua_cap; export PYTHONPATH=$PWD AUNET_ROOT=$A; mkdir -p $O/despace $O/niah
desp(){  # gpu tag
  ( export DESPACE_TASKS=hellaswag,arc_easy,arc_challenge,piqa DESPACE_FULL=1 DESPACE_ANSWER=1 DESPACE_BITS=1 DESPACE_PROBS=""
    mkdir -p $O/despace/$2
    CUDA_VISIBLE_DEVICES=$1 $PY -m torch.distributed.run --nproc-per-node 1 --master-port $((29640 + $1)) -m apps.aunet.eval \
      config=apps/aunet/configs/eval_robustness_aunet2_paper4.yaml "harness.tasks=[despace_mc]" ckpt_dir=$J/ck1b/$2/consolidated dump_dir=$O/despace/$2 \
      harness.include_path=$J/lingua_cap/eval_tasks > $O/despace/$2.log 2>&1; echo "despace $2 exit=$?" >> $O/done.log ); }
niah(){  # gpu tag
  CUDA_VISIBLE_DEVICES=$1 $PY $A/scripts/niah/score_probe_pairs.py --family aunet --tag $2 --ckpt $J/ck1b/$2/consolidated \
    --pairs $P --out $O/niah/cells_$2.jsonl --items_out $O/niah/$2_items.jsonl > $O/niah/$2.log 2>&1; echo "niah $2 exit=$?" >> $O/done.log; }
desp 0 aunet1b_bcap4 & desp 1 aunet1b_wcap4 & niah 2 aunet1b_bcap4 & niah 3 aunet1b_wcap4 &
wait; echo ALL_DONE >> $O/done.log
