#!/bin/bash
# worker.sh <gpu> <jobs.tsv> <raw dir>: claim jobs one at a time (mkdir lock), run each in a fresh process on
# <gpu> once the GPU holds no other compute process, record co-tenants seen during the run.
set -u
G=$1; JOBS=$2; RAW=$3
D="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-python}
export AUNET_CKPT_ROOT=${AUNET_CKPT_ROOT:-/path/to/workspace/AUNet/main/main/1.3B}
export REAL_TEXT=${REAL_TEXT:-/path/to/workspace/AUNet/reports/bpb_windows.jsonl}
export AUNET_TOK=${AUNET_TOK:-/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model}
LINGUA=${LINGUA:-$D/../../../lingua}
mkdir -p "$RAW"
desc(){ local c; for c in $(pgrep -P $1); do echo -n "$c "; desc $c; done; }
while IFS=$'\t' read -r tag args; do
  [ -f "$RAW/$tag.json" ] && continue
  mkdir "$RAW/$tag.lock" 2>/dev/null || continue
  while [ -n "$(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 20; done
  echo "$tag start gpu$G $(date +%T)"
  ( cd "$D" && exec env CUDA_VISIBLE_DEVICES=$G DK=${DK:-1} PYTHONPATH=$LINGUA OUT=$RAW/$tag.json \
      $PY dk_run.py bench_batched.py $args ) > "$RAW/$tag.log" 2>&1 &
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
