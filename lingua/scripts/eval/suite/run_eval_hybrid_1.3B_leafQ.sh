#!/bin/bash
# BPEByte hybrid 1.3B — full suite under the HYBRID-NATIVE regime:
# QUESTION/context tokenized offline-leaf (prefill), ANSWER tokenized online root-greedy (decode).
# = offline_question_loglikelihood=true + force_bpe_online_mode=greedy + BPE tokenizer.
# (The plain full suite scores the hybrid as root_greedy; this is the correct hybrid instantiation.)
# Dense 2/GPU (MAX=8). Results -> $RUN/leafQ/<group>/<task> ; merged to <group>/results.json.
set -u
cd /path/to/workspace/AUNet/lingua && source .venv/bin/activate
export TMPDIR=/path/to/workspace/AUNet/../tmp OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1
RUN=/path/to/workspace/AUNet/runs/1.3B/hybrid_1p3B_leaf_B3
CFG=apps/aunet/configs/eval_full_5bench_b200.yaml
TOK=/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model; INC=/path/to/workspace/AUNet/lingua/eval_tasks
LATEST=$(ls -1 $RUN/checkpoints/ | sort -n | tail -1); CKPT=$RUN/checkpoints/$LATEST
Q="offline_question_loglikelihood=true regex_bpe_tokenizer_path=$TOK force_bpe_online_mode=greedy"
echo "leafQ eval $RUN @ $LATEST (offline-leaf question / root-greedy answer, 2/GPU)"
JOBS=(
 "evals_cute|cute|" "evals_mmlu_arcc|mmlu|" "evals_noise|hellaswag_noise|harness.limit=2000"
 "evals_typo|hellaswag_typo|harness.limit=2000" "evals_typo_ds|arc_challenge_typo|harness.limit=2000"
 "evals_typo_ds|boolq_typo|harness.limit=2000" "evals_typo_ds|piqa_typo|harness.limit=2000"
 "evals_typo_ds|arc_easy_typo|harness.limit=2000" "evals_typo_ds|boolq|harness.limit=2000"
 "evals_typo_ds|piqa|harness.limit=2000" "evals_typo_ds|arc_easy|harness.limit=2000"
 "evals_typo_ds|arc_challenge|harness.limit=2000" "evals_pbp|pbp|" "evals_pbp|pbp_mc|"
 "evals_noise|phonology_g2p|harness.limit=2000" "evals_typo|hellaswag|harness.limit=2000"
 "evals_5bench|hellaswag|" "evals_5bench|arc_easy|" "evals_5bench|boolq|"
 "evals_5bench|piqa|" "evals_5bench|winogrande|" "evals_mmlu_arcc|arc_challenge|"
 "evals_mmlu_text|mmlu_text|"
)
NGPU=4; MAX=8; i=0
for j in "${JOBS[@]}"; do
  IFS='|' read -r group task extra <<< "$j"
  od="$RUN/leafQ/$group/$task"; mkdir -p "$RUN/leafQ/$group"
  [ -f "$od/results.json" ] && { echo "skip $group/$task"; i=$((i+1)); continue; }
  while [ "$(jobs -rp | wc -l)" -ge "$MAX" ]; do wait -n; done
  gpu=$(( i % NGPU )); port=$(( 29700 + i ))
  inc=$INC; [ "$task" = mmlu_text ] && inc=$INC/mmlu_text
  ( CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc-per-node 1 --master-port $port -m apps.aunet.eval \
      config=$CFG harness.tasks="[$task]" $extra validation=null $Q ckpt_dir="$CKPT" dump_dir="$od" \
      harness.include_path=$inc > "$RUN/leafQ/$group/$task.log" 2>&1 ) &
  i=$(( i + 1 ))
done
wait
python3 - "$RUN/leafQ" <<'PY'
import json,os,sys,glob
R=sys.argv[1]
for g in sorted(glob.glob(f"{R}/evals_*")):
    if not os.path.isdir(g): continue
    parts=sorted(glob.glob(f"{g}/*/results.json"))
    if not parts: continue
    m={"results":{},"configs":{},"versions":{},"n-shot":{},"n-samples":{}}; base=None
    for p in parts:
        d=json.load(open(p)); base=base or d
        for k in m: m[k].update(d.get(k,{}))
    json.dump({**{k:v for k,v in (base or {}).items() if k not in m}, **m}, open(f"{g}/results.json","w"))
    print(f"merged {os.path.basename(g)}: {len(m['results'])} tasks")
PY
echo "LEAFQ DONE"
