#!/bin/bash
# Reproduce the paper's latency numbers (Prefill ms/KiB, Decode ms/byte) on one GPU, sequentially.
# Every run is checked for co-tenancy: any other process on the GPU during a run is written to
# $OUT_DIR/cotenant.log -> discard that run. Decode is CPU-launch bound, so also keep the host quiet.
#
#   GPU=0 OUT_DIR=$PWD/latency_out bash run_all.sh            # all
#   ONLY="decode_bpebyte prefill_aunet" GPU=0 bash run_all.sh  # a subset
#   RELEASED=1 GPU=0 bash run_all.sh                           # also time the released H-Net / BLT paths
#
# Value <- run name (result file $OUT_DIR/<name>.json). The prefill runs give the paper's prefill column. The decode
# runs use scaled dot-product attention (SDPA) in the main / global network and AUNet's released rule (decode values
# of the submitted version); the paper's current decode numbers put every model on flash_attn_with_kvcache and are
# measured by rebuttal/2_batch_inference (B=1), see README.md.
#   Transformer / AUNet / BPEByte prefill  <- prefill_{llama,aunet,bpebyte}   (compile+graph, varlen trunk; Llama compile)
#   Transformer / AUNet / BPEByte decode   <- decode_{llama,aunet,bpebyte}    (compile+tc+ring; Llama compile;
#                                             AUNet uses its official regex boundary rule)
#   H-Net prefill  <- hnet_prefill   (released code, packed varlen path)
#   H-Net decode   <- hnet_decode    (released modules as CUDA graphs, hnet/hnet_fast.py)
#   BLT prefill    <- blt_prefill_th{1.33,1.60}  (released code + torch.compile per block)
#   BLT decode     <- blt_decode_th{1.33,1.60}   (KV-cached decoder, compile + CUDA graph, blt/blt_graph.py;
#                                                 also compares logits with the released cacheless path)
#
# Paths (all overridable):
#   AUNET_ROOT       repository root (default: parent of this directory)
#   LINGUA_DIR       lingua tree whose model code matches the checkpoints (PYTHONPATH for the matched models)
#   PY_LINGUA        python with torch + xformers for Transformer / AUNet / BPEByte
#   AUNET_CKPT_ROOT  dir holding bpebyte_br_greedy_root_1.3B/, aunet2_1.3B/, llama_1.8B_paper/
#   REAL_TEXT        bpb_windows.jsonl (320 held-out DCLM windows)      AUNET_TOK  llama3 tokenizer.model
#   PY_HNET, HNET_REPO, HF_HUB_DIR       H-Net env (mamba_ssm, causal_conv1d, flash_attn), repo, HF cache
#   PY_BLT, BLT_PYTHONPATH, BLT_WEIGHTS  official facebookresearch/blt env, its PYTHONPATH, weights dir (blt_1b/, entropy/)
set -u
B="$(cd "$(dirname "$0")" && pwd)"
GPU="${GPU:?set GPU}"
OUT_DIR="${OUT_DIR:-$PWD/latency_out}"; mkdir -p "$OUT_DIR"
AUNET_ROOT="${AUNET_ROOT:-$(cd "$B/.." && pwd)}"
LINGUA_DIR="${LINGUA_DIR:-$AUNET_ROOT/lingua}"
PY_LINGUA="${PY_LINGUA:-python}"
PY_HNET="${PY_HNET:-python}"
PY_BLT="${PY_BLT:-python}"
export HNET_REPO="${HNET_REPO:-/path/to/hnet}"
BLT_PYTHONPATH="${BLT_PYTHONPATH:-/path/to/blt}"
export AUNET_CKPT_ROOT REAL_TEXT AUNET_TOK HF_HUB_DIR BLT_WEIGHTS 2>/dev/null
DEC="prompt_bytes=3839 stride=8192 n_prompts=3 weights=ckpt free=0"   # BOS + 3839 B + 256 B = 4096 B (BLT context)
TH="1.335442066192627 1.6093749"                                      # released / compression-matched BLT threshold

others(){ nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -vx "$1"; }
run(){  # name, then the command
  local name=$1; shift
  if [ -n "${ONLY:-}" ] && ! grep -qw "$name" <<<"$ONLY"; then return; fi
  while [ -n "$(others none)" ]; do echo "[$name] GPU $GPU busy, waiting"; sleep 30; done
  echo "[$name] start $(date)"
  env CUDA_VISIBLE_DEVICES="$GPU" OUT="$OUT_DIR/$name.json" "$@" > "$OUT_DIR/$name.log" 2>&1 &
  local me=$!
  while kill -0 $me 2>/dev/null; do
    for p in $(others $me); do echo "$name: pid $p on GPU $GPU at $(date)" >> "$OUT_DIR/cotenant.log"; done
    sleep 15
  done
  wait $me; echo "[$name] exit $? $(date)"
}
L=(env PYTHONPATH="$LINGUA_DIR" "$PY_LINGUA")
BLT=(env PYTHONPATH="$BLT_PYTHONPATH" HF_HUB_OFFLINE=1 "$PY_BLT")

# ---- matched models. prefill: ~72 KiB real DCLM, warmup 8 + 30. decode: batch 1, teacher-forced, same text for every model
run prefill_bpebyte "${L[@]}" "$B/bench_prefill_opt.py" family=bpebyte weights=ckpt llama=0 variants=compile+graph trunks=varlen
run prefill_aunet   "${L[@]}" "$B/bench_prefill_opt.py" family=aunet   weights=ckpt llama=0 variants=compile+graph trunks=varlen
run prefill_llama   env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${L[@]}" "$B/bench_prefill_opt.py" weights=ckpt bpebyte=0 llama_variants=compile
run decode_bpebyte  "${L[@]}" "$B/bench_fast_decode.py" family=bpebyte steps=256 $DEC modes=compile+tc+ring
run decode_aunet    "${L[@]}" "$B/bench_fast_decode.py" family=aunet   steps=256 $DEC aunet_boundary=official modes=compile+tc+ring
run decode_llama    "${L[@]}" "$B/bench_fast_decode.py" family=llama   steps=57  $DEC modes=compile

# ---- H-Net 1-stage XL: released packed prefill; decode with the released modules captured as CUDA graphs
run hnet_prefill env "$PY_HNET" "$B/hnet/bench_ext_hnet.py" models=hnet_1stage_XL packed=1 decode=0
run hnet_decode  env "$PY_HNET" "$B/hnet/hnet_fast.py" prefill=0 OUT="$OUT_DIR/hnet_decode.json"

# ---- BLT-1B (official bytelatent code, xformers windows): compiled prefill; KV-cached graph decoder
for th in $TH; do
  t=${th:0:4}
  run blt_prefill_th$t "${BLT[@]}" "$B/blt/blt_prefill_opt.py" threshold=$th buckets=18 compile=compile OUT="$OUT_DIR/blt_prefill_th$t.json"
  run blt_decode_th$t  "${BLT[@]}" "$B/blt/check_cached.py" impl=compile_graph threshold=$th check_prompts=1 OUT="$OUT_DIR/blt_decode_th$t.json"
done

# ---- optional: the released (unoptimized) external paths, i.e. H-Net 9.36 and BLT 147.8 ms/byte decode
if [ "${RELEASED:-0}" = 1 ]; then
  run hnet_released env "$PY_HNET" "$B/bench_ext_hnet.py" models=hnet_1stage_XL steps=256 prompt_bytes=3839 stride=8192 n_prompts=3
  run blt_released "${BLT[@]}" "$B/bench_ext_blt.py" thresholds=1.335442066192627,1.6093749 steps=256 prompt_bytes=3839 stride=8192 n_prompts=3
fi
echo "done; co-tenancy log: $OUT_DIR/cotenant.log (empty = clean)"
