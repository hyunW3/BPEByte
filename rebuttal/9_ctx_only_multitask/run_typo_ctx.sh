#!/usr/bin/env bash
# Context-only Typo for the three matched 1B models: the clean tasks plus <task>_typoctx (8 variants per task, the
# seeds of typoboth, so the perturbed context is byte-identical to the context of the main-table Typo run) on
# HellaSwag / ARC-Easy / ARC-Challenge / PIQA, first 2,000 items, with per-item samples.
# Needs eval_typo_ds.py of this folder (adds the <task>_typoctx / <task>_typoopt sentinels) in place of
# lingua/apps/aunet/eval_typo_ds.py; the script builds a patched copy of lingua under $OUT/lingua_region.
#   AUNET_ROOT=<repo root> CKPT_ROOT=<dir with the 1B runs> bash run_typo_ctx.sh <out_dir> [gpus="0 1 2"]
# Output: <out_dir>/trio_typoctx_<model>/results.json  (robust_avg_holm.py reads runs/robustness_typoleet_region/).
# The base config of each model is the config.yaml dumped by its main robustness run
# ($AUNET_ROOT/runs/robustness_paper1p3b_ext/<model>/config.yaml, see scripts/probes/ROBUSTNESS_PAPER.md).
set -u
O=${1:?out dir}; GPUS=${2:-0 1 2}
A="${AUNET_ROOT:?set AUNET_ROOT to the repository root}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-python}
M=${CKPT_ROOT:-$A/main/main/1.3B}
declare -A CK=([llama]=$M/llama_1.8B_paper/checkpoints/0000060000/consolidated
               [aunet]=$M/aunet2_1.3B/checkpoints/0000180000/consolidated
               [bpebyte]=$M/bpebyte_br_greedy_root_1.3B/checkpoints/0000180000/consolidated)
declare -A APP=([llama]=apps.main.eval [aunet]=apps.aunet.eval [bpebyte]=apps.aunet.eval)
mkdir -p "$O/logs"
LW=$O/lingua_region
if [ ! -d "$LW" ]; then
  mkdir -p "$LW"
  ( cd "$A/lingua" && tar cf - --exclude=.venv --exclude=__pycache__ . ) | ( cd "$LW" && tar xf - )
  cp "$HERE/eval_typo_ds.py" "$LW/apps/aunet/eval_typo_ds.py"
fi
run(){ local g=$1 a=$2
  [ -s "$O/trio_typoctx_$a/results.json" ] && return 0
  "$PY" - "$A/runs/robustness_paper1p3b_ext/$a/config.yaml" "$O/trio_typoctx_$a.yaml" "$O/trio_typoctx_$a" <<'PYEOF'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); c["name"] = c["name"] + "_typoctx"; c["dump_dir"] = sys.argv[3]
c["harness"]["tasks"] = ["hellaswag", "arc_easy", "arc_challenge", "piqa",
                         "hellaswag_typoctx", "arc_easy_typoctx", "arc_challenge_typoctx", "piqa_typoctx"]
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False)
PYEOF
  ( cd "$LW" && CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$LW \
      "$PY" -m torch.distributed.run --nproc-per-node 1 --master-port $((29950 + g)) -m ${APP[$a]} \
      config="$O/trio_typoctx_$a.yaml" ckpt_dir=${CK[$a]} dump_dir="$O/trio_typoctx_$a" ) > "$O/logs/trio_typoctx_$a.log" 2>&1
  echo "trio_typoctx $a exit=$? out=$([ -s "$O/trio_typoctx_$a/results.json" ] && echo ok || echo MISSING)" >> "$O/done.log"; }
set -- $GPUS
i=0
for a in llama aunet bpebyte; do
  g=${@:$((i % $# + 1)):1}; i=$((i + 1))
  run "$g" "$a" &
  [ $((i % $#)) -eq 0 ] && wait
done
wait
