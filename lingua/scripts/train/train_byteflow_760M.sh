#!/bin/bash
# ByteFlow 760M (coding-rate chunking; model-side boundaries; trunk dim1536/24L) — 4-GPU single node.
# Matched partner to train_bpebyte_root_greedy_760M.sh / train_aunet2_760M.sh (same backbone + budget).
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate

# torch.compile needs a short + exec-capable TMPDIR (see train_llama_760M.sh).
export TMPDIR=/var/tmp

model_path=/path/to/workspace/AUNet/runs/byteflow_760M/checkpoints

# lingua auto-resumes from the latest checkpoint in dump_dir/checkpoints (no ckpt_dir arg).
LATEST=$(find "$model_path" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort -n | tail -1)
[ -n "$LATEST" ] && echo "Will auto-resume from: ${model_path}/${LATEST}" || echo "No checkpoint under ${model_path}; starting fresh."

torchrun --nproc-per-node 4 --master-port 29520 -m apps.aunet.train \
    config=apps/aunet/configs/byteflow_760M_b200.yaml
