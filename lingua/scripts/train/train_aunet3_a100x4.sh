#!/bin/bash
# Train BPEByte root_greedy 1.3B on 4x A100-80GB (gpu-node). Run ON gpu-node.
# Global batch is identical to the B200 run: 8 x 6 x 4 = 192 seq x 8192 = 1,572,864 bytes/step.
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
# /tmp is exec-capable on this node, so it works for torch.compile / triton caches.
export TMPDIR=/tmp

# GPU 4-7: the Transformer run uses 0-3 on the same node, so keep them separate (2026-08-21).
# The caller decides which 4 GPUs to use. The watcher (queue_aunet3_wait.sh) picks cards that are actually idle
# and passes them as GPUS; on either gpu-node / gpu-node, and not necessarily 4-7.
# Default is 4-7 (based on the gpu-node where BPEByte uses 0-3).
export CUDA_VISIBLE_DEVICES=${GPUS:-4,5,6,7}

model_path=/path/to/home/AUNet/runs/aunet3_1.3B_a100x4/checkpoints
LATEST=$(find "$model_path" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort -n | tail -1)
if [ -n "$LATEST" ]; then
    echo "Will auto-resume from: ${model_path}/${LATEST}"
else
    echo "No checkpoint found under ${model_path}; starting fresh."
fi

$TORCHRUN --nproc-per-node 4 --master-port ${MASTER_PORT:-29540} -m apps.aunet.train \
    config=apps/aunet/configs/aunet3_1.3B_a100x4.yaml
