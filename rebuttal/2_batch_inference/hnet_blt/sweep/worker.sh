#!/bin/bash
# worker.sh <gpu> <jobs.tsv> <raw dir>: claim jobs one at a time (mkdir lock), run each in a fresh process on <gpu>
# once the GPU holds no other compute process; record co-tenants seen during the run (as the byte-model sweep).
set -u
G=$1; JOBS=$2; RAW=$3
H="$(cd "$(dirname "$0")/.." && pwd)"
# X = external-model root as in inference_speed/blt/run_ci_decode.sh (X/blt_official = facebookresearch/blt checkout,
# X/extra_site = its extra site-packages, X/blt_weights = BLT-1B weights). HNET_REPO = released hnet repository.
# PY_HNET / PY_BLT = Python environments with mamba-ssm + flash-attn (H-Net) and xformers (BLT).
# BLT with gattn=flash (jobs_bltflash.tsv, jobs_blt161flash.tsv) also needs flash_attn in PY_BLT: either install it
# there or point FLASH_SITE at a directory holding the unpacked flash_attn wheel; with xformers 0.0.32 and
# flash_attn 2.8.3 export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 (xformers serves the prefill only).
X=${X:-/path/to/workspace/AUNet/runs/ext_ci}
mkdir -p "$RAW"
desc(){ local c; for c in $(pgrep -P $1); do echo -n "$c "; desc $c; done; }
while IFS=$'\t' read -r tag fam args; do
  [ -f "$RAW/$tag.json" ] && continue
  mkdir "$RAW/$tag.lock" 2>/dev/null || continue
  while [ -n "$(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 20; done
  echo "$tag start gpu$G $(date +%T)"
  if [ "$fam" = hnet ]; then
    ( cd "$H" && exec env CUDA_VISIBLE_DEVICES=$G HNET_REPO=${HNET_REPO:-/path/to/workspace/hnet} OUT=$RAW/$tag.json \
        ${PY_HNET:-python} hnet_batched.py $args ) > "$RAW/$tag.log" 2>&1 &
  else
    ( cd "$H" && exec env CUDA_VISIBLE_DEVICES=$G PYTHONPATH=${FLASH_SITE:+$FLASH_SITE:}$X/extra_site:$X/blt_official BLT_WEIGHTS=$X/blt_weights HF_HUB_OFFLINE=1 OUT=$RAW/$tag.json \
        ${PY_BLT:-python} blt_batched.py $args ) > "$RAW/$tag.log" 2>&1 &
  fi
  me=$!
  while kill -0 $me 2>/dev/null; do
    ds=" $me $(desc $me) "
    for p in $(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader); do
      [[ "$ds" == *" $p "* ]] || echo "$tag: gpu$G pid $p $(ps -o user=,comm= -p $p) $(date +%T)" >> "$RAW/cotenant.log"
    done
    sleep 10
  done
  wait $me; rc=$?
  echo "$tag exit $rc $(date +%T)"
  [ $rc -ne 0 ] && echo "$tag exit $rc" >> "$RAW/failed.log"
done < "$JOBS"
echo "worker gpu$G done $(date)"
