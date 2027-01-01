#!/bin/bash
# γ10 scale ladder, 300M BPEByte root_greedy (dims [512, 1280], layers [3, 13]).
# 9900 steps x global batch 768 x 8192 bytes, lr 0.0019 cosine (warmup 400), 4 GPUs.
# Config: apps/aunet/configs/bpebyte_300M_rg_g10.yaml (training host paths; dump_dir /path/to/home/AUNet/runs/cmp_g10/rg_300M).
# The checkpoint in the scale table: /path/to/workspace/AUNet/main/main/300M/rg_300M_g10
#   bash scripts/train/scale_g10/300M/train_rg_300M.sh                 # from the lingua root or anywhere
#   RUN_DIR=/path/to/run bash scripts/train/scale_g10/300M/train_rg_300M.sh   # write (and resume) elsewhere
#   ... any extra key=value is passed to train.py, e.g. data.root_dir=/path/to/data
cd "$(dirname "$0")/../../.."   # lingua root
source .venv/bin/activate
export TMPDIR=/var/tmp
torchrun --nproc-per-node 4 --master-port 29623 -m apps.aunet.train \
    config=apps/aunet/configs/bpebyte_300M_rg_g10.yaml ${RUN_DIR:+dump_dir=$RUN_DIR checkpoint.path=$RUN_DIR/checkpoints} "$@"
