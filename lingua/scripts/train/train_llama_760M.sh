#!/bin/bash
# Llama 760M (GPT-3-Large shape, dim1536/24L/12H) training — 4-GPU single node.
# Mirrors train_llama_1B.sh. Config = paper-faithful scaling (lr 5.6e-3, 12.9k steps -> 15.2B tok).
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate

# torch.compile needs a short + exec-capable TMPDIR (/tmp is noexec here; the long lustre path
# overflows the AF_UNIX socket limit). /var/tmp is short and exec-capable.
export TMPDIR=/var/tmp

model_path=/path/to/workspace/AUNet/runs/llama_760M/checkpoints

# lingua auto-resumes from the latest checkpoint in dump_dir/checkpoints (no ckpt_dir arg).
LATEST=$(find "$model_path" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort -n | tail -1)
[ -n "$LATEST" ] && echo "Will auto-resume from: ${model_path}/${LATEST}" || echo "No checkpoint under ${model_path}; starting fresh."

torchrun --nproc-per-node 4 --master-port 29502 -m apps.main.train \
    config=apps/main/configs/llama_760M_b200.yaml
