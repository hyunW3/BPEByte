#!/bin/bash
# HellaSwag-style MMLU (mmlu_text: score the full answer TEXT, pure cloze) for the three
# 1.3B-scale models, at 0-shot then 5-shot. Single-GPU (GPU3) sequential queue so it coexists
# with the running training job without oversubscribing memory. Idempotent: skips dump dirs
# whose results.json already exists.
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate
export TMPDIR=/var/tmp OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=3
RUNROOT=/path/to/workspace/AUNet/runs

# model | run-dir | eval-app | config | ckpt-step
MODELS=(
  "byte_root_greedy|bpebyte_br_greedy_root_1.3B|apps.aunet.eval|apps/aunet/configs/eval_full_5bench_b200.yaml|0000180000"
  "aunet2|aunet2_1.3B|apps.aunet.eval|apps/aunet/configs/eval_full_5bench_b200.yaml|0000180000"
  "llama|llama_1.8B_paper|apps.main.eval|apps/main/configs/eval_llama_1B_b200.yaml|0000060000"
)
PORT=29570
for shot in 0 5; do
  for m in "${MODELS[@]}"; do
    IFS='|' read -r name rdir app cfg step <<< "$m"
    RUN=$RUNROOT/$rdir
    CKPT=$RUN/checkpoints/$step
    DUMP=$RUN/evals_mmlu_text_${shot}shot
    PORT=$((PORT+1))
    if [ -f "$DUMP/results.json" ]; then echo "skip $name ${shot}shot (done)"; continue; fi
    echo "=== $(date +%H:%M:%S) $name ${shot}shot -> $DUMP ==="
    torchrun --nproc-per-node 1 --master-port $PORT -m $app config=$cfg \
      harness.tasks="[mmlu_text]" harness.num_fewshot=$shot \
      harness.include_path=/path/to/workspace/AUNet/lingua/eval_tasks \
      validation=null ckpt_dir="$CKPT" dump_dir="$DUMP" \
      > "${DUMP}.log" 2>&1 && echo "  done $name ${shot}shot" || echo "  FAILED $name ${shot}shot (see ${DUMP}.log)"
  done
done
echo "MMLU_TEXT_QUEUE_COMPLETE"
