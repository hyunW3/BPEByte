#!/bin/bash
# Train the paper-faithful Transformer 1.8B BPE baseline on 4x A100-80GB.
# Run ON gpu-node (GPU 0-3). arXiv 2506.14761 Table 10/11 "Transformer 1B BPE".
# /home is the same NFS as gpu-node, so the config, venv and data are shared and the
# chunk selection is identical (00/01/02/03) -- steps 59589 needs no re-measurement.
# Global batch identical to the B200 config: 4 x 4096 x 4 gpus x grad_acc 16 = 1,048,576 tok/step.
# Steps 59589 (not the paper's 60000): byte-matched to the byte models' 283.0157B TEXT bytes at
# the measured 4.52938 B/tok on gpu-node's 4 consumed chunks. Expected ~236 h (~9.9 days).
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

# gpu-node GPU 0-3 (4-7 are occupied by another job). BPEByte runs on gpu-node GPU 0-3,
# a different node, so there is no contention.
export CUDA_VISIBLE_DEVICES=0,1,2,3

model_path=/path/to/home/AUNet/runs/llama_1.8B_a100x4/checkpoints
# lingua auto-resumes from the newest checkpoint in dump_dir/checkpoints if present.
LATEST=$(find "$model_path" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort -n | tail -1)
if [ -n "$LATEST" ]; then
    echo "Will auto-resume from: ${model_path}/${LATEST}"
else
    echo "No checkpoint found under ${model_path}; starting fresh."
fi

$TORCHRUN --nproc-per-node 4 --master-port 29531 -m apps.main.train \
    config=apps/main/configs/llama_1.8B_a100x4.yaml
