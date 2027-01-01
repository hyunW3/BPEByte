#!/bin/bash
# γ10 scale ladder, 100M AU-Net (word1) (dims [512, 768], layers [3, 10]).
# 3344 steps x global batch 768 x 8192 bytes, lr 0.002 cosine (warmup 334), 4 GPUs.
# Config: apps/aunet/configs/aunet_100M_word_g10.yaml (training host paths; dump_dir /path/to/workspace/AUNet/runs/cmp_g10/aunet_100M).
# The checkpoint in the scale table: /path/to/workspace/AUNet/main/main/100M/aunet_100M_g10
#   bash scripts/train/scale_g10/100M/train_aunet_100M.sh                 # from the lingua root or anywhere
#   RUN_DIR=/path/to/run bash scripts/train/scale_g10/100M/train_aunet_100M.sh   # write (and resume) elsewhere
#   ... any extra key=value is passed to train.py, e.g. data.root_dir=/path/to/data
cd "$(dirname "$0")/../../.."   # lingua root
source .venv/bin/activate
export TMPDIR=/var/tmp
torchrun --nproc-per-node 4 --master-port 29612 -m apps.aunet.train \
    config=apps/aunet/configs/aunet_100M_word_g10.yaml ${RUN_DIR:+dump_dir=$RUN_DIR checkpoint.path=$RUN_DIR/checkpoints} "$@"
