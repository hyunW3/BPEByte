#!/bin/bash
# 100M parser ablation: paper robustness axes (PBP / Noise / Typo / Despace) + S-NIAH (+ optional clean
# downstream `ds` and held-out BPB `heldout`), the same protocol as the 1B robustness table.
#   run_robustness.sh "<gpus>" "<runs>"        e.g. run_robustness.sh "0 1 2 3" "rg_lzw_s778 aunet_snap_s779"
# Stage `despacefull` (not in the default STAGES) = Despace on the full HellaSwag / ARC-Easy / PIQA item sets
# (harness.limit=100000; despace_mc falls back to 2,000 items when the limit is null), output <OUT>/despacefull/<run>.
# Model / tokenizer / generator / eval.py = the 100M snapshot tree (EVAL_TREE, see make_eval_tree.sh).
# Perturbation modules (eval_noise / eval_typo_ds / eval_despace_mc / eval_pbp_mc) = the release lingua/
# (the paper's 1B robustness code), copied into EVAL_TREE by make_eval_tree.sh.
# Per-arm scoring flags = ../eval_clean.sh extra_of() (greedy_question_loglikelihood + the arm's patch vocabulary).
# Environment:
#   AUNET_ROOT  release root;  PY  python;  EVAL_TREE  tree from make_eval_tree.sh (cap arms: the patched tree)
#   CKPT        <CKPT>/<run>/<step>/{consolidated/,params.json}   (100M step 0000053504)
#   TOK_DIR     main tokenizers (llama3/tokenizer.model, qwen2/tokenizer.json)
#   TOK_EXTRA   ablation vocabularies (llama3_V32k.model, o200k/o200k_base.tiktoken, randtrie_V44500_s0.model, lzw_V74600.model, ...)
#   NIAH_PAIRS  S-NIAH pair file (scripts/niah: niah_data.py -> dump_sniah_pairs.py; S-NIAH-1/2/3 x 0.5k-4k x 250)
#   WINDOWS     held-out DCLM windows (bpb_windows.jsonl);  OUT  output root;  STAGES  default "noise_pbp typo despace niah"
set -uo pipefail
GPUS=$1; ARMS=$2
PY=${PY:-python}; L=${EVAL_TREE:?}; OUT=${OUT:-$PWD/out}; LOGS=${LOGS:-$OUT/logs}
CKPT=${CKPT:?}; TOK_DIR=${TOK_DIR:?}; TOK_EXTRA=${TOK_EXTRA:?}; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p $OUT/locks $LOGS
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T4=hellaswag,arc_easy,arc_challenge,piqa
ACFG=$AUNET_ROOT/lingua/apps/aunet/configs/eval_full_5bench_b200.yaml
base() { local b=${1%_300M}; echo "${b%_s77[0-9]}"; }
ckstep() { case $1 in *_300M) echo 0000120752 ;; *) echo 0000053504 ;; esac; }
tok_of() {   # seed suffix stripped: rg_lzw_s778 -> lzw vocabulary
  case $(base "$1") in
    rg_llama3_V32k)  echo "$TOK_EXTRA/llama3_V32k.model" ;;
    rg_gpt2)         echo "$TOK_EXTRA/gpt2/tokenizer.json" ;;
    rg_qwen2)        echo "$TOK_DIR/qwen2/tokenizer.json" ;;
    rg_randtrie_mcr) echo "$TOK_EXTRA/randtrie_V44500_s0.model" ;;
    rg_o200k)        echo "$TOK_EXTRA/o200k/o200k_base.tiktoken" ;;
    rg_lzw)          echo "$TOK_EXTRA/lzw_V74600.model" ;;
    rg_lz78)         echo "$TOK_EXTRA/lz78_V90500.model" ;;
    *)               echo "$TOK_DIR/llama3/tokenizer.model" ;;
  esac
}
extra_of() {
  case $(base "$1") in stride*|lb_aunet_100M|aunet*) echo ""; return ;; esac
  echo "greedy_question_loglikelihood=true regex_bpe_tokenizer_path=$(tok_of "$1") force_bpe_online_mode=greedy"
}
ho_tok() { case $(base "$1") in stride*|lb_aunet_100M|aunet*) echo "" ;; *) tok_of "$1" ;; esac; }
tasks_of() {
  case $1 in
    noise_pbp) echo "[$T4,hellaswag_noise,arc_easy_noise,arc_challenge_noise,piqa_noise,pbp_mc]" ;;
    typo)      echo "[$T4,hellaswag_typoboth,arc_easy_typoboth,arc_challenge_typoboth,piqa_typoboth]" ;;
    despace)   echo "[despace_mc]" ;;
    despacefull) echo "[despace_mc]" ;;
    ds)        echo "[hellaswag,arc_easy,arc_challenge,piqa]" ;;   # full sets, no limit
    pbp)       echo "[pbp_mc]" ;;                                  # per-item PBP rerun (PBP_BITS=1)
  esac
}
run_job() {  # arm stage gpu
  local arm=$1 st=$2 g=$3 ck=$CKPT/$1/$(ckstep $1) o=$OUT/$2/$1
  if [ "$st" = niah ]; then
    [ -s $OUT/niah/$arm.items.jsonl ] && return 0
    mkdir -p $OUT/niah
    ( cd $L && CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$L AUNET_TOK=$(tok_of $arm) \
      $PY $AUNET_ROOT/scripts/niah/score_probe_pairs.py --family aunet --tag $arm --ckpt $ck/consolidated \
        --tok_path $(tok_of $arm) --pairs ${NIAH_PAIRS:?} \
        --out $OUT/niah/cells.jsonl --items_out $OUT/niah/$arm.items.jsonl ) > $LOGS/niah_$arm.log 2>&1
    return
  fi
  if [ "$st" = heldout ]; then   # held-out BPB (needs consolidated/ from a prior eval)
    [ -s $OUT/heldout/$arm.jsonl ] && return 0; mkdir -p $OUT/heldout
    local cd_=$ck/consolidated
    if [ -n "$(ho_tok $arm)" ]; then
      # the loader opens the tokenizer path stored in params.json before any override -> params-patched copy
      cd_=$OUT/ckpt_ho/$arm/$(ckstep $arm)/consolidated; mkdir -p $cd_
      ln -sf $ck/consolidated/consolidated.pth $cd_/consolidated.pth
      sed -e "s#/path/to/home/AUNet/tokenizer/#$TOK_DIR/#g" -e "s#/path/to/workspace/ablation/tokenizer_extra/#$TOK_EXTRA/#g" \
          $ck/consolidated/params.json > $cd_/params.json
    fi
    ( cd $L && CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$L $PY $HERE/../heldout_fmha_pairs.py $cd_ ${WINDOWS:?} $arm \
        $OUT/heldout/$arm.jsonl $(ho_tok $arm) ) > $LOGS/heldout_$arm.log 2>&1
    return
  fi
  [ -f $o/results.json ] && return 0
  mkdir -p $o
  LIM="harness.limit=2000"; [ "$st" = ds ] && LIM="harness.limit=null"; DT=$T4
  [ "$st" = despacefull ] && { LIM="harness.limit=100000"; DT=hellaswag,arc_easy,piqa; }
  ( cd $L && CUDA_VISIBLE_DEVICES=$g DESPACE_TASKS=$DT PBP_MC_TASKS=$T4 DESPACE_BITS=1 DESPACE_PROBS="" DESPACE_FULL=1 DESPACE_ANSWER=1 PBP_BITS=1 \
    $PY -m torch.distributed.run --nproc-per-node 1 --master-port $((${PORT_BASE:-29840} + g)) \
      -m apps.aunet.eval config=$ACFG \
      harness.tasks=$(tasks_of $st) $LIM harness.log_samples=true validation=null \
      harness.include_path=$L/eval_tasks ckpt_dir=$ck dump_dir=$o $(extra_of $arm) ) > $LOGS/${st}_$arm.log 2>&1
}
worker() {  # gpu
  local g=$1 arm st
  for st in ${STAGES:-noise_pbp typo despace niah}; do
    for arm in $ARMS; do
      mkdir $OUT/locks/${st}_$arm 2>/dev/null || continue
      echo "$(date '+%F %T') GPU$g START $st $arm"
      run_job $arm $st $g
      echo "$(date '+%F %T') GPU$g END   $st $arm exit=$?"
    done
  done
}
for g in $GPUS; do worker $g & sleep 5; done
wait
echo "$(date '+%F %T') ALL_DONE"
