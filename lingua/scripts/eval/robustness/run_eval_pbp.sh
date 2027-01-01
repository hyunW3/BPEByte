#!/bin/bash
# Run the Prompt Boundary Problem (PBP) eval on a trained checkpoint.
# Ref: arXiv:2506.14123; design + examples in repo-root Prompt_boundary_problem_example.md.
#
#   bash scripts/eval/robustness/run_eval_pbp.sh <ckpt_folder> [items_jsonl] [ngpu]
#
#   <ckpt_folder> ($1)  step checkpoint dir (must contain params.json), e.g.
#                       .../runs/<model>/checkpoints/0000180000
#   [items_jsonl] ($2)  optional JSONL of {stratum,prefix,boundary,word} from pbp_gen.py.
#                       Empty -> curated eval_pbp.PBP_ITEMS, UNLESS PBP_GEN=1 (see below).
#   [ngpu]        ($3)  GPUs for torchrun (default: 1 — PBP is loglikelihood-only, light).
#
# Auto-detects the model family from params.json (aunet/byte vs main/Llama) and runs both
# sentinels: `pbp` (Exp A/C, cut-point BPC) + `pbp_mc` (Exp B, MCQ boundary). Run it on the
# byte ckpt AND the Llama ckpt to get the comparison (byte delta~=0 vs Llama gap).
#
# Optional corpus-scale item generation (CPU, no torchrun). Set PBP_GEN=1 with $2 empty:
#   PBP_TOKENIZER  (default tokenizer/llama3/tokenizer.model)  — the BPE victim vocab
#   PBP_DATA_EN    (default data/dclm_baseline_1.0_2shards_shuffled)
#   PBP_DATA_CODE  (optional code corpus dir/jsonl/txt)        — adds code_space stratum
#   PBP_DATA_ZH    (optional Chinese corpus dir/jsonl/txt)     — adds zh_char stratum
#   PBP_MAX_ITEMS  (default 2000 per stratum)
# -> writes <run>/pbp_items.jsonl and evaluates against it.
set -e
ROOT=/path/to/workspace/AUNet
cd "$ROOT/lingua"
source .venv/bin/activate
# torch.compile / triton caches on the project FS (default TMPDIR is noexec here)
export TORCHINDUCTOR_CACHE_DIR="$ROOT/runs/.cache/torchinductor"
export TRITON_CACHE_DIR="$ROOT/runs/.cache/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

CKPT="${1:?usage: run_eval_pbp.sh <ckpt_folder> [items_jsonl] [ngpu]}"
ITEMS="${2:-}"
NGPU="${3:-1}"
PORT=29533
PARAMS="$CKPT/params.json"
RUN_DIR="$(cd "$CKPT/../.." && pwd)"          # .../runs/<model>

if [ ! -f "$PARAMS" ]; then echo "ERROR: no params.json in $CKPT"; exit 1; fi

# --- detect model family ---
if grep -q '"dimensions"' "$PARAMS"; then
  APP=aunet; MOD=apps.aunet.eval; CFG=apps/aunet/configs/robustness_legacy/eval_pbp_b200.yaml
else
  APP=main;  MOD=apps.main.eval;  CFG=apps/main/configs/robustness_legacy/eval_pbp_llama_1.8B_b200.yaml
fi
IS_BPE=0; grep -q '"bpe_br"' "$PARAMS" && IS_BPE=1

echo "############################################################"
echo "# eval-pbp  ckpt=$CKPT"
echo "#           app=$APP  bpebyte=$IS_BPE  ngpu=$NGPU"
echo "#           run_dir=$RUN_DIR"
echo "############################################################"

# --- 0) optional corpus-scale cut-point generation (CPU) ---
if [ -z "$ITEMS" ] && [ "${PBP_GEN:-0}" = "1" ]; then
  TOK="${PBP_TOKENIZER:-$ROOT/tokenizer/llama3/tokenizer.model}"
  DATA_EN="${PBP_DATA_EN:-data/dclm_baseline_1.0_2shards_shuffled}"
  MAXI="${PBP_MAX_ITEMS:-2000}"
  ITEMS="$RUN_DIR/pbp_items.jsonl"
  echo "### [0] generating cut-point items -> $ITEMS  (tokenizer=$TOK)"
  rm -f "$ITEMS"
  python -m apps.aunet.data.pbp_gen --tokenizer "$TOK" --stratum en_space \
      --data "$DATA_EN" --max-items "$MAXI" --out "$ITEMS"
  [ -n "$PBP_DATA_CODE" ] && python -m apps.aunet.data.pbp_gen --tokenizer "$TOK" --stratum code_space \
      --data "$PBP_DATA_CODE" --max-items "$MAXI" --out "$ITEMS"
  [ -n "$PBP_DATA_ZH" ]   && python -m apps.aunet.data.pbp_gen --tokenizer "$TOK" --stratum zh_char \
      --data "$PBP_DATA_ZH" --max-items "$MAXI" --out "$ITEMS"
  echo "### [0] items: $(wc -l < "$ITEMS") lines"
fi
ITEMARG=""; [ -n "$ITEMS" ] && ITEMARG="pbp_items_path=$ITEMS"

# --- 1) PBP eval: pbp (Exp A/C) + pbp_mc (Exp B) ---
echo "### [1] PBP eval -> $RUN_DIR/eval_pbp   (items=${ITEMS:-curated})"
torchrun --nproc-per-node "$NGPU" --master-port "$PORT" -m "$MOD" \
    config="$CFG" ckpt_dir="$CKPT" dump_dir="$RUN_DIR/eval_pbp" \
    "harness.tasks=[pbp,pbp_mc]" $ITEMARG

echo "### DONE. results: $RUN_DIR/eval_pbp/results.json"
echo "    Summarize / compare byte-vs-Llama:"
echo "      python $ROOT/runs/pbp_table.py <byte_run_dir> <llama_run_dir>"
echo "    (byte delta_bpc~=0 vs Llama delta_bpc>0 — run this on both ckpts first)"
