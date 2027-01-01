#!/bin/bash
# BPEByte root_greedy 760M (leak-free online byte-trie patches; trunk dim1536/24L) — 4-GPU single node.
# Mirrors train_aunet.sh. Config = paper-faithful scaling (lr 1.65e-3, 29.2k steps -> ~69B bytes).
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate

# torch.compile needs a short + exec-capable TMPDIR (see train_llama_760M.sh).
export TMPDIR=/var/tmp

model_path=/path/to/workspace/AUNet/runs/bpebyte_root_greedy_760M/checkpoints

# lingua auto-resumes from the latest checkpoint in dump_dir/checkpoints (no ckpt_dir arg).
LATEST=$(find "$model_path" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort -n | tail -1)
[ -n "$LATEST" ] && echo "Will auto-resume from: ${model_path}/${LATEST}" || echo "No checkpoint under ${model_path}; starting fresh."

torchrun --nproc-per-node 4 --master-port 29504 -m apps.aunet.train \
    config=apps/aunet/configs/bpebyte_root_greedy_760M_b200.yaml
