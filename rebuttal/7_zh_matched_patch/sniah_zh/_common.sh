# Shared setup for run_sniah_zh.sh / run_probe.sh (sourced). Needs: GPU, RUN; optional: STEP, CKPT, FAMILY, ZH_RUNS,
# SNIAH_ITEMS. Activate the lingua environment (lingua/setup/create_env.sh) before calling.
Z="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AUNET_ROOT:-$(cd "$Z/../../.." && pwd)}"
LINGUA="${AUNET_LINGUA:-$ROOT/lingua}"
D="${ZH_RUNS:-/path/to/workspace/zh_runs}"
GPU=${GPU:?set GPU}; RUN=${RUN:?set RUN (a run directory under ZH_RUNS)}
STEP="${STEP:-$(ls "$D/$RUN/curve_ckpts" | grep -E '^[0-9]+$' | sort -n | tail -1)}"
CKPT="${CKPT:-$D/$RUN/curve_ckpts/$STEP}"
ITEMS="${SNIAH_ITEMS:-$Z/items_zh.jsonl}"
# byte models score 8,192 bytes; the Transformer's 2,482-token window needs max_tokens >= 2,482
FAMILY="${FAMILY:-byte}"; [[ "$RUN" == transformer* ]] && FAMILY=transformer
if [ "$FAMILY" = transformer ]; then ENTRY=apps.main.eval; EXTRA="generator.max_tokens=2560"
else ENTRY=apps.aunet.eval; EXTRA="generator.max_tokens=8192"; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$LINGUA${PYTHONPATH:+:$PYTHONPATH}"
[ -n "$STEP" ] || { echo "no checkpoint step under $D/$RUN/curve_ckpts (set STEP or CKPT)" >&2; exit 1; }
[ -s "$ITEMS" ] || { echo "items file $ITEMS missing: run dump_items_zh.py first" >&2; exit 1; }

# lm-eval reads the items path from the task YAML: write a copy with the real path into <out>/tasks
render_task() {  # $1 = output directory
  mkdir -p "$1/tasks"
  python3 - "$Z/sniah_zh.yaml" "$ITEMS" "$1/tasks/sniah_zh.yaml" <<'PY'
import sys
src, items, dst = sys.argv[1:4]
t = open(src, encoding="utf-8").read()
ph = "/path/to/workspace/sniah_zh/items_zh.jsonl"
assert ph in t, "placeholder path not found in sniah_zh.yaml"
open(dst, "w", encoding="utf-8").write(t.replace(ph, items))
PY
}
