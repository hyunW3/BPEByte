#!/bin/bash
# γ10 scale ladder, 760M Llama (Transformer) (dim 1536, 24 layers).
# 26600 steps x global batch 576 x 2048 tokens, lr 0.0056 cosine (warmup 2660), 4 GPUs.
# Config: apps/main/configs/llama_760M_g10.yaml (training host paths; dump_dir /path/to/workspace/AUNet/runs/cmp_g10/llama_760M).
# The checkpoint in the scale table: /path/to/workspace/AUNet/main/main/760M/llama_760M
#   bash scripts/train/scale_g10/760M/train_llama_760M.sh                 # from the lingua root or anywhere
#   RUN_DIR=/path/to/run bash scripts/train/scale_g10/760M/train_llama_760M.sh   # write (and resume) elsewhere
#   ... any extra key=value is passed to train.py, e.g. data.root_dir=/path/to/data
cd "$(dirname "$0")/../../.."   # lingua root
source .venv/bin/activate
export TMPDIR=/var/tmp
torchrun --nproc-per-node 4 --master-port 29631 -m apps.main.train \
    config=apps/main/configs/llama_760M_g10.yaml ${RUN_DIR:+dump_dir=$RUN_DIR checkpoint.path=$RUN_DIR/checkpoints} "$@"
