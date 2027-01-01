#!/bin/bash
# Few-shot probe campaign (tests 1 -> 3 -> 4) for Llama 1.8B vs root_greedy vs AU-Net2 (1.3B).
# usage: run_fewshot_probe.sh <gpu> [phase ...]   (phases: 1 3 4; default all, in that order)
# Outputs: $OUT/<model>/<task>/k{k}_s{seed}_{variant}.jsonl and posloss_k5_s1234.jsonl (resumable).
set -u
GPU=${1:-2}; shift || true
PHASES=${*:-"1 3 4"}
ROOT=/path/to/workspace/AUNet
OUT=${OUT:-$ROOT/reports/fewshot_probe}
CK=$ROOT/main/main/1.3B
PROBE=$(cd "$(dirname "$0")" && pwd)/fewshot_probe.py
PORT=${PORT:-29741}
cd $ROOT/lingua
export LD_LIBRARY_PATH=$ROOT/lingua/.venv/lib/python3.12/site-packages/nvidia/cusparselt/lib
export HF_DATASETS_TRUST_REMOTE_CODE=1 PYTHONPATH=$ROOT/lingua CUDA_VISIBLE_DEVICES=$GPU

MODELS="llama root_greedy aunet2"
declare -A FAM=([llama]=main [root_greedy]=aunet [aunet2]=aunet)
declare -A CKPT=([llama]=$CK/llama_1.8B_paper/checkpoints/0000060000/consolidated
                 [root_greedy]=$CK/bpebyte_br_greedy_root_1.3B/checkpoints/0000180000/consolidated
                 [aunet2]=$CK/aunet2_1.3B/checkpoints/0000180000/consolidated)
declare -A MAXTOK=([llama]=2048 [root_greedy]=16384 [aunet2]=16384)  # = the canonical eval configs

probe() {  # model log args...
  local m=$1 log=$2; shift 2
  echo "[$(date +%T)] $m $*" | tee -a $OUT/campaign.log
  .venv/bin/python -m torch.distributed.run --nproc-per-node 1 --master-port $PORT $PROBE \
    --family ${FAM[$m]} --ckpt_dir ${CKPT[$m]} --max_tokens ${MAXTOK[$m]} --out_dir $OUT/$m "$@" \
    >> $OUT/logs/$m.$log.log 2>&1
  echo "[$(date +%T)] $m exit=$?" | tee -a $OUT/campaign.log
}

mkdir -p $OUT/logs
SMALL=arc_easy,arc_challenge,boolq,piqa,winogrande
for ph in $PHASES; do
  for m in $MODELS; do
    case $ph in
      1) C=0:1234:gold,1:1234:gold,3:1234:gold,5:1234:gold,5:1:gold,5:2:gold
         probe $m p1 --tasks $SMALL --conds $C
         probe $m p1 --tasks hellaswag --conds $C --limit 3000 ;;
      3) probe $m p3 --tasks boolq --conds 0:1234:contentfree,5:1234:contentfree,5:1:contentfree,5:2:contentfree
         probe $m p3 --mode posloss --tasks boolq,arc_easy,piqa,hellaswag,winogrande --k 5 --seed 1234 --limit 500 ;;
      4) C=5:1234:randlabel,5:1234:wronglabel,5:1234:typo
         probe $m p4 --tasks $SMALL --conds $C
         probe $m p4 --tasks hellaswag --conds $C --limit 3000 ;;
    esac
  done
  echo "[$(date +%T)] PHASE $ph DONE" | tee -a $OUT/campaign.log
done
