#!/bin/bash
# Train the paper-faithful Transformer 1.8B BPE baseline on 8x A100-80GB (gpu-node).
# Run ON gpu-node. arXiv 2506.14761 Table 10/11 "Transformer 1B BPE".
# global batch = batch 4 x grad_acc 8 x 8 gpus x seq 4096 = 1,048,576 tokens/step (paper-exact).
cd /path/to/home/AUNet/lingua
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
source .venv/bin/activate
# /tmp is exec-capable on this node, so it works for torch.compile / triton caches.
export TMPDIR=/tmp

model_path=/path/to/home/AUNet/runs/llama_1.8B_paper/checkpoints
# lingua auto-resumes from the newest checkpoint in dump_dir/checkpoints if present.
LATEST=$(find "$model_path" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort -n | tail -1)
if [ -n "$LATEST" ]; then
    echo "Will auto-resume from: ${model_path}/${LATEST}"
else
    echo "No checkpoint found under ${model_path}; starting fresh."
fi

torchrun --nproc-per-node 8 --master-port 29506 -m apps.main.train \
    config=apps/main/configs/llama_1.8B_a100.yaml
