#!/bin/bash
# Parallel pre-warm of the segmentation caches the packer uses (byte-model loglikelihood evals).
# GPU-free. One precompute per (byte model x eval) -> seg_cache/<model>_<eval>.pkl, the EXACT path
# pack_evals.sh sets as REGEX_SEG_CACHE, so the packer's eval jobs are 100% cache-hits (validated:
# byte-for-byte match with the real eval). Llama is BPE (no RegexPool) -> skipped.
# Idempotent: skips a cache that already exists and is non-empty.
set -u
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate
export TMPDIR=/var/tmp OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 RAYON_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
ROOT=/path/to/workspace/AUNet/runs
PROCS=${PROCS:-48}
L=/tmp/run_precompute.log
mkdir -p "${ROOT}/seg_cache"
declare -A DIR=( [aunet2]=aunet2_1.3B [onlinebt]=bpebyte_br_bt_online_1.3B [rootgreedy]=bpebyte_br_greedy_root_1.3B )
# "cache all prompts": one comprehensive cache per byte model covering EVERY loglikelihood task the
# evals use (5bench + mmlu/arc_c + hellaswag typo/noise + downstream typo + pbp). Generation-only
# tasks (cute/g2p/mbpp/humaneval) don't use the prefill segmenter, so they're excluded.
ALL="[hellaswag,arc_easy,boolq,piqa,winogrande,mmlu,arc_challenge,hellaswag_typo,hellaswag_noise,boolq_typo,piqa_typo,arc_easy_typo,arc_challenge_typo,pbp,pbp_mc]"
INC="${ROOT%/runs}/lingua/eval_tasks"
echo "[$(date '+%F %T')] precompute ALL-PROMPTS pre-warm start (procs=$PROCS)" | tee -a $L
for m in onlinebt aunet2 rootgreedy; do   # online-bt first (heaviest segmentation -> biggest win)
  ck="${ROOT}/${DIR[$m]}/checkpoints/0000180000"
  out="${ROOT}/seg_cache/${m}.pkl"
  [ -s "$out" ] && { echo "[$(date '+%F %T')] skip ${m} (exists)" | tee -a $L; continue; }
  echo "[$(date '+%F %T')] precompute ALL ${m} -> $out" | tee -a $L
  REGEX_SEG_CACHE="$out" python3 -m apps.aunet.precompute_segcache ckpt_dir="$ck" \
    tasks="$ALL" limit=2000 procs=$PROCS include_path="$INC" >> $L 2>&1 \
    && echo "[$(date '+%F %T')] done ${m} ($(python3 -c "import pickle;print(len(pickle.load(open('$out','rb'))))" 2>/dev/null) entries)" | tee -a $L \
    || echo "[$(date '+%F %T')] FAILED ${m}" | tee -a $L
done
echo "[$(date '+%F %T')] PRECOMPUTE COMPLETE" | tee -a $L
