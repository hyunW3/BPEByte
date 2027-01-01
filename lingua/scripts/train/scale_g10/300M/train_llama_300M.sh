#!/bin/bash
# γ10 scale ladder, 300M Llama (Transformer) (dim 1280, 15 layers).
# 13000 steps x global batch 512 x 2048 tokens, lr 0.003 cosine (warmup 440), 4 GPUs.
# Config: apps/main/configs/llama_300M_g10.yaml (training host paths; dump_dir /path/to/home/AUNet/runs/cmp_g10/llama_300M).
# The checkpoint in the scale table: /path/to/workspace/AUNet/main/main/300M/llama_300M_g10
#   bash scripts/train/scale_g10/300M/train_llama_300M.sh                 # from the lingua root or anywhere
#   RUN_DIR=/path/to/run bash scripts/train/scale_g10/300M/train_llama_300M.sh   # write (and resume) elsewhere
#   ... any extra key=value is passed to train.py, e.g. data.root_dir=/path/to/data
cd "$(dirname "$0")/../../.."   # lingua root
source .venv/bin/activate
export TMPDIR=/var/tmp
torchrun --nproc-per-node 4 --master-port 29621 -m apps.main.train \
    config=apps/main/configs/llama_300M_g10.yaml ${RUN_DIR:+dump_dir=$RUN_DIR checkpoint.path=$RUN_DIR/checkpoints} "$@"
