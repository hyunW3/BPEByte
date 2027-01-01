#!/bin/bash
# BPEByte root_greedy 1.3B — full 1B-scale comparison eval suite (4-GPU single node). Idempotent: skips groups whose
# results.json exists. validation=null skips the val-perplexity loop (not needed; it ZeroDivisions on
# 0 val chunks before writing results.json). CUTE uses the 'cute' sentinel (wired in both eval apps).
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate
export TMPDIR=/var/tmp OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
RUN=/path/to/workspace/AUNet/runs/bpebyte_br_greedy_root_1.3B
export TORCHINDUCTOR_CACHE_DIR=$RUN/.cache/torchinductor TRITON_CACHE_DIR=$RUN/.cache/triton
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
LATEST=$(ls -1 $RUN/checkpoints/ | sort -n | tail -1); CKPT=$RUN/checkpoints/$LATEST
echo "Evaluating $RUN @ $LATEST"
EVAL_GROUPS=(
 "evals_5bench|[hellaswag,arc_easy,boolq,piqa,winogrande]|"
 "evals_mmlu_arcc|[arc_challenge,mmlu]|"
 "evals_cute|[cute]|"
 "evals_noise|[hellaswag_noise,phonology_g2p]|harness.limit=2000"
 "evals_pbp|[pbp,pbp_mc]|"
 "evals_typo_ds|[boolq,boolq_typo,piqa,piqa_typo,arc_easy,arc_easy_typo,arc_challenge,arc_challenge_typo]|harness.limit=2000"
 "evals_typo|[hellaswag,hellaswag_typo]|harness.limit=2000"
)
for g in "${EVAL_GROUPS[@]}"; do
  IFS='|' read -r dump tasks extra <<< "$g"
  [ -f "$RUN/$dump/results.json" ] && { echo "skip $dump (done)"; continue; }
  echo "=== $dump : $tasks ==="
  torchrun --nproc-per-node 4 --master-port 29524 -m apps.aunet.eval config=apps/aunet/configs/eval_full_5bench_b200.yaml \
    harness.tasks="$tasks" $extra validation=null ckpt_dir="$CKPT" dump_dir="$RUN/$dump" \
    > "$RUN/$dump.log" 2>&1 && echo "  done $dump" || echo "  FAILED $dump (see $RUN/$dump.log)"
done
echo "ALL eval groups attempted for $RUN"
