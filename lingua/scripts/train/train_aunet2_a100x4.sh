#!/bin/bash
# Train AU-Net 2 1.3B on 4x A100-80GB (gpu-node). Third arm of the matched 1.3B comparison.
# Global batch identical to the B200 run: 4 x 8192 x 4 gpus x grad_acc 12 = 1,572,864 bytes/step.
# Warmup 18000 = 10% of steps (B200 run used 10000); see the config header.
cd /path/to/home/AUNet/lingua
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
# Use the venv's torchrun by ABSOLUTE PATH. `source activate` silently no-ops under a
# non-interactive tmux shell, which on 2026-08-10 launched a run under /tools/anaconda3
# (torch 2.10.0) instead of the venv (torch 2.7.0) that every prior run on this node used.
VENV=/path/to/home/AUNet/lingua/.venv
source "$VENV/bin/activate" 2>/dev/null || true
# NB: $VENV/bin/torchrun is UNUSABLE -- the venv was copied from the B200 node and its console
# scripts still carry a /path/to/workspace shebang ("bad interpreter"). Invoke the module instead.
[ -x "$VENV/bin/python" ] || { echo "FATAL: $VENV/bin/python missing"; exit 1; }
TORCHRUN="$VENV/bin/python -m torch.distributed.run"
echo "interpreter: $("$VENV/bin/python" -c 'import sys,torch;print(sys.executable,"torch",torch.__version__)')"
export TMPDIR=/tmp

# Pin to 4 GPUs. Adjust if another arm is already occupying these.
export CUDA_VISIBLE_DEVICES=0,1,2,3

model_path=/path/to/home/AUNet/runs/aunet2_1.3B_a100x4/checkpoints
LATEST=$(find "$model_path" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort -n | tail -1)
if [ -n "$LATEST" ]; then
    echo "Will auto-resume from: ${model_path}/${LATEST}"
else
    echo "No checkpoint found under ${model_path}; starting fresh."
fi

$TORCHRUN --nproc-per-node 4 --master-port 29532 -m apps.aunet.train \
    config=apps/aunet/configs/aunet2_1.3B_a100x4.yaml
