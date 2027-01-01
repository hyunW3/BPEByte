#!/usr/bin/env python3
"""BPB_train column of tab:bpb_readouts for the three matched 1B models.

Uses collect_bpb.bpb() (the function behind the scaling table): mean of the training `loss/out`
over the last 200 logged steps of each run's metrics.jsonl, divided by ln2 (byte models) or by
ln2 * 4.5483 bytes/token (Transformer). Expected output: 0.8404 / 0.8662 / 0.8578.

    RUNS_ROOT=<dir holding the run dirs> python scripts/probes/bpb/train_bpb_readout.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_bpb import bpb  # noqa: E402

RUNS = [("Transformer", "llama_1.8B_paper", True), ("AUNet", "aunet2_1.3B", False),
        ("BPEByte", "bpebyte_br_greedy_root_1.3B", False)]

if __name__ == "__main__":
    for label, run, llama in RUNS:
        v, step = bpb(run, llama)
        print(f"{label:12s} {run:30s} step={step}  BPB_train={v}")
