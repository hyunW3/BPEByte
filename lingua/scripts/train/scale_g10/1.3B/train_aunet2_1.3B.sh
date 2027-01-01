#!/bin/bash
# AU-Net 2 1.3B (byte, word patches) training — 4-GPU single node (mirrors train_aunet.sh).
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate
# torch.compile needs a short + exec-capable TMPDIR (/tmp is noexec; long lustre path overflows AF_UNIX).
export TMPDIR=/var/tmp
model_path=/path/to/workspace/AUNet/runs/aunet2_1.3B/checkpoints
# lingua auto-resumes from the latest checkpoint in dump_dir/checkpoints (no ckpt_dir arg).
LATEST=$(find "$model_path" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort -n | tail -1)
[ -n "$LATEST" ] && echo "Will auto-resume from: ${model_path}/${LATEST}" || echo "No checkpoint under ${model_path}; starting fresh."
torchrun --nproc-per-node 4 --master-port 29512 -m apps.aunet.train \
    config=apps/aunet/configs/aunet2_1.3B_b200.yaml
