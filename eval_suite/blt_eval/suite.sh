#!/usr/bin/env bash
# Full BLT-1B eval suite on one GPU. BLT's context is 4096 bytes, so max_len=4096 and
# five-shot BoolQ/MMLU are omitted (they would be truncated).
#   bash blt_eval/suite.sh <ckpt_dir> <entropy_ckpt_dir> <gpu> out/blt_1b
set -eu
CKPT="${1:?consolidated BLT ckpt dir}"
ENT="${2:?entropy patcher ckpt dir}"
GPU="${3:-0}"
OUT="${4:-out/blt_1b}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$(python3 -c "import sys; sys.path.insert(0,'$HERE'); import paths; print(paths.BLT_PYTHON)")"
export HF_DATASETS_TRUST_REMOTE_CODE=1 BLT_SUPPRESS_ATTN_ERROR=1
mkdir -p "$OUT"
run() { echo ">>> blt-1b $1"; CUDA_VISIBLE_DEVICES=$GPU "$PY" "$HERE/blt_eval/run.py" \
          --ckpt_dir "$CKPT" --entropy_ckpt_dir "$ENT" "${@:2}"; }

run params            --axis params            --max_len 4096 --out "$OUT/params.json"
run downstream-0      --axis downstream --num_fewshot 0 --max_len 4096 --tasks hellaswag arc_easy arc_challenge piqa winogrande boolq mmlu_text --out "$OUT/downstream_0shot.json"
run downstream-3      --axis downstream --num_fewshot 3 --max_len 4096 --tasks hellaswag arc_easy arc_challenge piqa winogrande boolq --out "$OUT/downstream_3shot.json"
run downstream-5      --axis downstream --num_fewshot 5 --max_len 4096 --tasks hellaswag arc_easy arc_challenge piqa winogrande --batch_size 8 --out "$OUT/downstream_5shot.json"
run noise             --axis noise             --limit 500 --max_len 4096 --batch_size 8 --out "$OUT/noise.json"
run typo              --axis typo              --limit 500 --max_len 4096 --batch_size 8 --out "$OUT/typo.json"
run despace           --axis despace           --limit 500 --max_len 4096 --batch_size 8 --out "$OUT/despace.json"
run formatted_string  --axis formatted_string  --max_len 4096 --batch_size 8 --out "$OUT/formatted_string.json"
run retrieval         --axis retrieval         --max_len 4096 --batch_size 8 --out "$OUT/retrieval.json"
run cute              --axis cute              --max_len 4096 --batch_size 16 --out "$OUT/cute.json"
run bpb               --axis bpb               --max_len 4096 --batch_size 8 --out "$OUT/bpb.json"
run throughput        --axis throughput        --max_len 4096 --batch_size 16 --out "$OUT/throughput.json"
echo "=== blt-1b suite complete -> $OUT ==="
