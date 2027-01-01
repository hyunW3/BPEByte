#!/bin/bash
# Prompt-Boundary-Problem suite on the 4 models (1 GPU each, parallel), BEFORE 760M training:
#   pbp     -> Exp 1 cut-point BPC invariance (en_space) + Exp 3 multilingual/code strata
#              (code_space, zh_char). delta_bpc: ~0 for byte models, >0 for BPE (Llama).
#   pbp_mc  -> Exp 2 MCQ adversarial prompt-boundary. delta_acc: 0 for byte, <0 for BPE.
# Scored via wrap.loglikelihood (not lm-eval tasks); curated items, so harness.limit is irrelevant.
# Idempotent: skips a model whose evals_pbp/results.json exists.
set -u
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate
export TMPDIR=/var/tmp
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 RAYON_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
ROOT=/path/to/workspace/AUNet/runs
L=/tmp/run_pbp.log
TASKS="[pbp,pbp_mc]"
# Corpus-scale refresh: (re)generate en_space cut-points from DCLM via pbp_gen, then append curated
# code/zh strata (no local corpus for those). eval_pbp.load_items auto-uses runs/pbp_items.jsonl.
ITEMS="${ROOT}/pbp_items.jsonl"
B=/path/to/workspace/AUNet
if [ ! -s "$ITEMS" ]; then
  echo "[$(date '+%F %T')] generating corpus PBP items -> $ITEMS" | tee -a $L
  python -m apps.aunet.data.pbp_gen --tokenizer $B/tokenizer/llama3/tokenizer.model \
    --data $B/data/dclm_baseline_1.0_2shards_shuffled --stratum en_space --max-items 2000 --out "$ITEMS" >>$L 2>&1
  python3 -c "import json;from apps.aunet.eval_pbp import PBP_ITEMS;f=open('$ITEMS','a');[f.write(json.dumps(i,ensure_ascii=False)+chr(10)) for i in PBP_ITEMS if i.get('stratum') in ('code_space','zh_char')]" >>$L 2>&1
fi
echo "[$(date '+%F %T')] PBP suite: tasks=${TASKS} items=$(wc -l <"$ITEMS" 2>/dev/null) (en corpus + curated code/zh)" | tee -a $L
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{c++} END{print c+0}')" -eq 0 ]; do sleep 30; done

eval_aunet () { local GPU=$1 PORT=$2 RR=$3 CACHE=/var/tmp/pbp_$(basename $3)
  [ -f "${RR}/evals_pbp/results.json" ] && { echo "skip $(basename $3) (done)" | tee -a $L; return; }
  CUDA_VISIBLE_DEVICES=${GPU} TMPDIR=/var/tmp TORCHINDUCTOR_CACHE_DIR=${CACHE}/i TRITON_CACHE_DIR=${CACHE}/t \
    torchrun --nproc-per-node 1 --master-port ${PORT} -m apps.aunet.eval config=apps/aunet/configs/eval_full_5bench_b200.yaml \
    harness.tasks="${TASKS}" \
    ckpt_dir="${RR}/checkpoints/0000180000" dump_dir="${RR}/evals_pbp" > "${RR}/evals_pbp.log" 2>&1
  echo "[$(date '+%F %T')] DONE pbp $(basename ${RR}) exit=$?" | tee -a $L; }

( RR="${ROOT}/llama_1B_dm10"; [ -f "${RR}/evals_pbp/results.json" ] || {
  CACHE=/var/tmp/pbp_llama
  CUDA_VISIBLE_DEVICES=0 TMPDIR=/var/tmp TORCHINDUCTOR_CACHE_DIR=${CACHE}/i TRITON_CACHE_DIR=${CACHE}/t \
    torchrun --nproc-per-node 1 --master-port 29894 -m apps.main.eval config=apps/main/configs/eval_llama_1B_b200.yaml \
    harness.tasks="${TASKS}" \
    ckpt_dir="${RR}/checkpoints/0000030000" dump_dir="${RR}/evals_pbp" > "${RR}/evals_pbp.log" 2>&1
  echo "[$(date '+%F %T')] DONE pbp llama exit=$?" | tee -a $L; } ) &
eval_aunet 1 29895 "${ROOT}/aunet2_1.3B" &
eval_aunet 2 29896 "${ROOT}/bpebyte_br_bt_online_1.3B" &
eval_aunet 3 29897 "${ROOT}/bpebyte_br_greedy_root_1.3B" &
wait
echo "[$(date '+%F %T')] PBP SUITE COMPLETE" | tee -a $L
