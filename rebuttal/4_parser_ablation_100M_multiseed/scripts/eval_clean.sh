#!/usr/bin/env bash
# Clean evaluation of 100M parser-ablation runs (Table 4 columns): held-out BPB / bytes-per-patch on the 320 DCLM
# windows (heldout_fmha_pairs.py) and 0-shot downstream on full sets with log_samples (Avg = HS / ARC-E / PIQA acc_norm).
# Same scoring as the seed-777 arms; tokenizer / flags are chosen from the BASE arm name (seed suffix stripped).
#   GPU_POOL="0 1" ARMS="rg_lzw_s778 rg_lzw_s779" ./eval_clean.sh
# Environment: AUNET_ROOT, PY, S (ablation root: configs/, runs/, tokenizer_extra/), TOK_DIR (main tokenizers),
#   WINDOWS (bpb_windows.jsonl), L (code tree; default = the 100M snapshot; cap arms: a tree patched by
#   ../../3_AUNet_capped/patch_maxlen.py), TASKS (default the 6 benchmarks; the cap arms used [hellaswag,arc_easy,piqa]).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
AUNET_ROOT=${AUNET_ROOT:-$(cd "$HERE/../../.." && pwd)}
S=${S:-/path/to/workspace/ablation}; TOK_DIR=${TOK_DIR:-/path/to/home/AUNet/tokenizer}; PY=${PY:-python}
L=${L:-$AUNET_ROOT/analysis/parser_ablation_100M/lingua_snapshot}
WINDOWS=${WINDOWS:-/path/to/workspace/AUNet/reports/bpb_windows.jsonl}
GPU_POOL=(${GPU_POOL:?})
ARMS=(${ARMS:?})
TASKS=${TASKS:-"[hellaswag,arc_easy,arc_challenge,boolq,piqa,winogrande]"}
ACFG=$AUNET_ROOT/lingua/apps/aunet/configs/eval_full_5bench_b200.yaml
INC=$L/eval_tasks
C=${OUT:-$S/ci}; OUT=$C/eval; HO=$C/heldout
mkdir -p "$OUT" "$HO"
cd "$L"
export TMPDIR=${TMPDIR:-/var/tmp} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

base() { local b=${1%_300M}; echo "${b%_s[0-9][0-9][0-9]}"; }
ckpt_of() { echo "$S/runs/$1/checkpoints/$(printf %010d "$(awk '/^steps:/{print $2; exit}' "$S/configs/$1.yaml")")"; }
tok_of() {
  case $(base "$1") in
    rg_llama3_V32k)  echo "$S/tokenizer_extra/llama3_V32k.model" ;;
    rg_gpt2)         echo "$S/tokenizer_extra/gpt2/tokenizer.json" ;;
    rg_qwen2)        echo "$TOK_DIR/qwen2/tokenizer.json" ;;
    rg_randtrie_mcr) echo "$S/tokenizer_extra/randtrie_V44500_s0.model" ;;
    rg_o200k)        echo "$S/tokenizer_extra/o200k/o200k_base.tiktoken" ;;
    rg_lzw)          echo "$S/tokenizer_extra/lzw_V74600.model" ;;
    rg_lz78)         echo "$S/tokenizer_extra/lz78_V90500.model" ;;
    *)               echo "$TOK_DIR/llama3/tokenizer.model" ;;
  esac
}
extra_of() {
  case $(base "$1") in stride*|aunet*) echo ""; return ;; esac   # train-config regex (stride / AUNet word rule), nothing to force
  echo "greedy_question_loglikelihood=true regex_bpe_tokenizer_path=$(tok_of "$1") force_bpe_online_mode=greedy"
}
ho_tok() { case $(base "$1") in rg_o200k) tok_of "$1" ;; *) echo "" ;; esac; }
run_arm() {  # arm gpu
  local arm=$1 g=$2 ck; ck=$(ckpt_of "$arm")
  if [ ! -f "$OUT/$arm/results.json" ]; then   # downstream first: it also writes checkpoints/<step>/consolidated/
    CUDA_VISIBLE_DEVICES=$g "$PY" -m torch.distributed.run --nproc-per-node 1 --master-port $((29950 + g)) \
      -m apps.aunet.eval config=$ACFG harness.tasks=$TASKS validation=null harness.log_samples=true \
      ckpt_dir="$ck" dump_dir="$OUT/$arm" harness.include_path=$INC $(extra_of "$arm") \
      > "$OUT/$arm.log" 2>&1
    [ -f "$OUT/$arm/results.json" ] && echo "$(date '+%F %T') DONE downstream $arm" \
      || echo "$(date '+%F %T') FAILED downstream $arm"
  fi
  if [ ! -f "$HO/$arm.jsonl" ]; then
    CUDA_VISIBLE_DEVICES=$g "$PY" "$HERE/heldout_fmha_pairs.py" "$ck/consolidated" "$WINDOWS" "$arm" \
      "$HO/$arm.jsonl" $(ho_tok "$arm") > "$HO/$arm.log" 2>&1 \
      && echo "$(date '+%F %T') heldout $arm $(tail -1 "$HO/$arm.log" | cut -c1-200)" \
      || echo "$(date '+%F %T') FAILED heldout $arm"
  fi
}
for i in "${!ARMS[@]}"; do run_arm "${ARMS[$i]}" "${GPU_POOL[$((i % ${#GPU_POOL[@]}))]}"; done
