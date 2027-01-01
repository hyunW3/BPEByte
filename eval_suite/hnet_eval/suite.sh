#!/usr/bin/env bash
# Full H-Net eval suite for one model on one GPU. Reproduces every H-Net number in the paper.
#   bash hnet_eval/suite.sh hnet_2stage_XL 0 out/hnet_2stage_XL
# Parallelize the two variants by launching this twice on different GPUs.
set -eu
MODEL="${1:?model name, e.g. hnet_2stage_XL}"
GPU="${2:-0}"
OUT="${3:-out/$MODEL}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$(python3 -c "import sys; sys.path.insert(0,'$HERE'); import paths; print(paths.HNET_PYTHON)")"
export HF_DATASETS_TRUST_REMOTE_CODE=1
mkdir -p "$OUT"
run() { echo ">>> $MODEL $1"; CUDA_VISIBLE_DEVICES=$GPU "$PY" "$HERE/hnet_eval/run.py" --model "$MODEL" "${@:2}"; }

run params            --axis params            --out "$OUT/params.json"
run downstream-0      --axis downstream --num_fewshot 0 --tasks hellaswag arc_easy arc_challenge piqa winogrande boolq mmlu_text --out "$OUT/downstream_0shot.json"
run downstream-3      --axis downstream --num_fewshot 3 --tasks hellaswag arc_easy arc_challenge piqa winogrande boolq --out "$OUT/downstream_3shot.json"
run downstream-5      --axis downstream --num_fewshot 5 --tasks hellaswag arc_easy arc_challenge piqa winogrande --batch_size 4 --out "$OUT/downstream_5shot.json"
run noise             --axis noise             --limit 500 --batch_size 6 --out "$OUT/noise.json"
run typo              --axis typo              --limit 500 --batch_size 6 --out "$OUT/typo.json"
run despace           --axis despace           --limit 500 --batch_size 4 --out "$OUT/despace.json"
run formatted_string  --axis formatted_string  --batch_size 6 --out "$OUT/formatted_string.json"
run retrieval         --axis retrieval         --batch_size 6 --out "$OUT/retrieval.json"
run cute              --axis cute              --batch_size 6 --max_len 1024 --out "$OUT/cute.json"
run bpb               --axis bpb               --batch_size 6 --max_len 4096 --out "$OUT/bpb.json"
run throughput        --axis throughput        --batch_size 8 --max_len 8192 --out "$OUT/throughput.json"
echo "=== $MODEL suite complete -> $OUT ==="
