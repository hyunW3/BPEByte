#!/bin/bash
# Resume BPEByte br_bt 1.3B on local 4x B200 from the copied A100 checkpoint.
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate
export TMPDIR=/var/tmp   # /tmp is noexec on this node; needed for torch.compile

model_path=/path/to/workspace/AUNet/runs/bpebyte_br_bt_1.3B/checkpoints
LATEST=$(find "$model_path" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort -n | tail -1)
echo "Will auto-resume from: ${model_path}/${LATEST:-<none>}"

# 4-GPU B200. batch 6 x grad_acc 8 x 4 = global 192 (matches the A100 dataloader state).
torchrun --nproc-per-node 4 --master-port 29507 -m apps.aunet.train \
    config=apps/aunet/configs/bpebyte_br_bt_1.3B_resume.yaml
