#!/bin/bash
# BPEByte hybrid 1.3B — full model_results_1.3B suite, DENSE packing.
# Each of the 7 groups is split into per-task jobs (22 total); jobs run single-GPU (--nproc 1),
# 16-CONCURRENT (=4 procs/GPU across 4 B200 GPUs), big/slow tasks front-loaded onto separate GPUs.
# After all finish, per-task results.json are MERGED into each group's results.json (doc-compatible).
# compile disabled (forward-only; instant start, no /tmp-noexec/compile races). Idempotent per task.
set -u
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate
export TMPDIR=/path/to/workspace/tmp OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1
RUN=/path/to/workspace/AUNet/runs/1.3B/hybrid_1p3B_leaf_B3
CFG=apps/aunet/configs/eval_full_5bench_b200.yaml
LATEST=$(ls -1 $RUN/checkpoints/ | sort -n | tail -1); CKPT=$RUN/checkpoints/$LATEST
echo "Evaluating $RUN @ $LATEST (dense: 4 procs/GPU x 4 GPUs = 16 concurrent)"
# group|task|extra   (big/slow first so they land on separate GPUs early)
JOBS=(
 "evals_cute|cute|"
 "evals_mmlu_arcc|mmlu|"
 "evals_noise|hellaswag_noise|harness.limit=2000"
 "evals_typo|hellaswag_typo|harness.limit=2000"
 "evals_typo_ds|arc_challenge_typo|harness.limit=2000"
 "evals_typo_ds|boolq_typo|harness.limit=2000"
 "evals_typo_ds|piqa_typo|harness.limit=2000"
 "evals_typo_ds|arc_easy_typo|harness.limit=2000"
 "evals_typo_ds|boolq|harness.limit=2000"
 "evals_typo_ds|piqa|harness.limit=2000"
 "evals_typo_ds|arc_easy|harness.limit=2000"
 "evals_typo_ds|arc_challenge|harness.limit=2000"
 "evals_pbp|pbp|"
 "evals_pbp|pbp_mc|"
 "evals_noise|phonology_g2p|harness.limit=2000"
 "evals_typo|hellaswag|harness.limit=2000"
 "evals_5bench|hellaswag|"
 "evals_5bench|arc_easy|"
 "evals_5bench|boolq|"
 "evals_5bench|piqa|"
 "evals_5bench|winogrande|"
 "evals_mmlu_arcc|arc_challenge|"
)
NGPU=4; MAX=8; i=0
for j in "${JOBS[@]}"; do
  IFS='|' read -r group task extra <<< "$j"
  od="$RUN/$group/$task"; mkdir -p "$RUN/$group"
  [ -f "$od/results.json" ] && { echo "skip $group/$task (done)"; i=$((i+1)); continue; }
  while [ "$(jobs -rp | wc -l)" -ge "$MAX" ]; do wait -n; done
  gpu=$(( i % NGPU )); port=$(( 29600 + i ))
  echo "launch [$group/$task] GPU$gpu port$port"
  ( CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc-per-node 1 --master-port $port -m apps.aunet.eval \
      config=$CFG harness.tasks="[$task]" $extra validation=null ckpt_dir="$CKPT" dump_dir="$od" \
      > "$RUN/$group/$task.log" 2>&1 ) &
  i=$(( i + 1 ))
done
wait
echo "all per-task jobs done; merging into group results.json"
python3 - "$RUN" <<'PY'
import json,os,sys,glob
RUN=sys.argv[1]
for gdir in sorted(glob.glob(f"{RUN}/evals_*")):
    if not os.path.isdir(gdir): continue
    parts=sorted(glob.glob(f"{gdir}/*/results.json"))
    if not parts: continue
    m={"results":{},"configs":{},"versions":{},"n-shot":{},"n-samples":{}}
    base=None
    for p in parts:
        d=json.load(open(p)); base=base or d
        for k in m: m[k].update(d.get(k,{}))
    out={**{k:v for k,v in (base or {}).items() if k not in m}, **m}
    json.dump(out, open(f"{gdir}/results.json","w"))
    print(f"merged {os.path.basename(gdir)}: {len(m['results'])} task-entries from {len(parts)} jobs")
PY
echo "DONE"
