#!/bin/bash
# γ10 scale ladder, 760M BPEByte root_greedy (dims [512, 1536], layers [3, 24]).
# 60600 steps x global batch 288 x 8192 bytes, lr 0.00165 cosine (warmup 6060), 4 GPUs.
# Config: apps/aunet/configs/bpebyte_root_greedy_760M_g10.yaml (training host paths; dump_dir /path/to/workspace/AUNet/runs/cmp_g10/rg_760M).
# The checkpoint in the scale table: /path/to/workspace/AUNet/main/main/760M/rg_760M
#   bash scripts/train/scale_g10/760M/train_rg_760M.sh                 # from the lingua root or anywhere
#   RUN_DIR=/path/to/run bash scripts/train/scale_g10/760M/train_rg_760M.sh   # write (and resume) elsewhere
#   ... any extra key=value is passed to train.py, e.g. data.root_dir=/path/to/data
cd "$(dirname "$0")/../../.."   # lingua root
source .venv/bin/activate
export TMPDIR=/var/tmp
torchrun --nproc-per-node 4 --master-port 29633 -m apps.aunet.train \
    config=apps/aunet/configs/bpebyte_root_greedy_760M_g10.yaml ${RUN_DIR:+dump_dir=$RUN_DIR checkpoint.path=$RUN_DIR/checkpoints} "$@"
