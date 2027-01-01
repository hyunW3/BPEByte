#!/usr/bin/env bash
# rg_o200k eval on gpu-node, same code/venv versions/config as svt_downstream_queue.sh.
set -uo pipefail
J=/path/to/tmp; A=/path/to/workspace/AUNet
V=$A/lingua/.venv; PY=$V/bin/python
export LD_LIBRARY_PATH=$(ls -d $V/lib/python3.12/site-packages/nvidia/*/lib | tr '\n' :)${LD_LIBRARY_PATH:-}
export TMPDIR=$J/tmpdir TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $TMPDIR $J/eval
CK=/path/to/tmp/ck_local/0000053504; TOK=/path/to/tmp/o200k/o200k_base.tiktoken
cd $J/svt/lingua
CUDA_VISIBLE_DEVICES=0 $PY -m torch.distributed.run --nproc-per-node 1 --master-port 29900 \
  -m apps.aunet.eval config=apps/aunet/configs/eval_full_5bench_b200.yaml \
  "harness.tasks=[hellaswag,arc_easy,arc_challenge,boolq,piqa,winogrande]" validation=null \
  ckpt_dir="$CK" dump_dir="$J/eval/rg_o200k" harness.include_path=$A/lingua/eval_tasks \
  greedy_question_loglikelihood=true regex_bpe_tokenizer_path=$TOK force_bpe_online_mode=greedy \
  > $J/eval/downstream.log 2>&1
echo "downstream rc $?"; wait
