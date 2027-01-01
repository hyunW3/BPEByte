#!/bin/bash
# Evaluate a BPEByte ONLINE checkpoint on HellaSwag + ARC-Easy via single-letter LIKELIHOOD:
#   *_gen_ll  -> score P(letter | prompt), argmax over A/B/C/D  (loglikelihood acc; no generation)
# Loglikelihood scoring needs no decode, so it works even if the online bt decode is flaky.
# Tasks/config: apps/aunet/configs/eval_gen_mc_ll_b200.yaml.
#
# Usage:
#   bash scripts/eval/suite/eval_bpebyte_online.sh <checkpoint_dir> [<checkpoint_dir> ...] [-- extra cli overrides]
#
# A <checkpoint_dir> is a step dir holding params.json + *.pth, e.g.
#   runs/bpebyte_br_bt_online_1.3B/checkpoints/0000180000
# Results + per-sample logs land in <checkpoint_dir>/eval_hs_arc/ (results.json).
#
# ENV: activates ./.venv if present (B200 uv venv). On a conda host (e.g. gpu-node, README
# Section 1) activate first:  conda activate aunet_eval_cu121  &&  bash scripts/eval/suite/eval_bpebyte_online.sh ...
#
# Examples:
#   bash scripts/eval/suite/eval_bpebyte_online.sh runs/bpebyte_br_bt_online_1.3B/checkpoints/0000180000
#   bash scripts/eval/suite/eval_bpebyte_online.sh .../0000120000 .../0000180000        # several steps, sequential
#   NPROC=8 bash scripts/eval/suite/eval_bpebyte_online.sh <ckpt>                       # 2 ranks/GPU on the 4-GPU node
#   bash scripts/eval/suite/eval_bpebyte_online.sh <ckpt> -- harness.limit=20           # quick smoke (20 ex/task)
set -euo pipefail

# Repo root = the lingua dir this script lives in (resolve symlinks, run-from-anywhere).
REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
cd "$REPO"
# Activate the local uv venv if present (B200 host). Otherwise assume the caller already
# activated their env -- on a conda host run `conda activate aunet_eval_cu121` first.
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

# Keep Triton/Inductor caches on the project fs (default TMPDIR is noexec here).
# runs/ lives next to the lingua checkout (AUNet/runs), i.e. the repo's parent.
CACHE=$(dirname "$REPO")/runs/.cache
export TORCHINDUCTOR_CACHE_DIR="$CACHE/torchinductor" TRITON_CACHE_DIR="$CACHE/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

CFG=apps/aunet/configs/eval_gen_mc_ll_b200.yaml
NPROC=${NPROC:-4}        # ranks; >4 oversubscribes the 4 GPUs (rank->GPU wraps, lingua/distributed.py)
PORT=${PORT:-29517}

# Split positional checkpoint dirs from any trailing CLI overrides (after a literal `--`).
CKPTS=(); EXTRA=(); seen_sep=0
for a in "$@"; do
  if [ "$a" = "--" ]; then seen_sep=1; continue; fi
  if [ "$seen_sep" -eq 1 ]; then EXTRA+=("$a"); else CKPTS+=("$a"); fi
done
if [ "${#CKPTS[@]}" -eq 0 ]; then
  echo "usage: [NPROC=N] [PORT=P] $0 <checkpoint_dir> [more...] [-- cli overrides]" >&2
  exit 1
fi

rc_any=0
for CKPT in "${CKPTS[@]}"; do
  CKPT=${CKPT%/}
  if [ ! -f "$CKPT/params.json" ]; then
    echo "!! skip $CKPT : no params.json -- point at a step dir like .../checkpoints/0000180000" >&2
    rc_any=1; continue
  fi
  DUMP=$CKPT/eval_hs_arc
  echo "===== $(date) BPEByte-online eval  ckpt=$CKPT  nproc=$NPROC  dump=$DUMP  extra=${EXTRA[*]} ====="
  # Override the config's hardcoded include_path with this checkout's eval_tasks so the custom
  # gen_mc tasks register regardless of where the repo lives (host-agnostic; the config's path
  # is a B200 absolute path).
  torchrun --nproc-per-node "$NPROC" --master-port "$PORT" -m apps.aunet.eval \
      config="$CFG" ckpt_dir="$CKPT" dump_dir="$DUMP" \
      harness.include_path="$REPO/eval_tasks" "${EXTRA[@]}"
  echo "===== $(date) DONE  ckpt=$CKPT  results -> $DUMP/results.json ====="
done
exit "$rc_any"
