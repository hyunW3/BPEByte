# Bits per byte of the matched 1B models

Reproduces the BPB column of `tab:main_robust` and both columns of `tab:bpb_readouts` (Appendix "BPB Computation").

* **BPB_held-out** (0.886 / 0.936 / 0.908): `bpb_windows_local.py` scores each of the 320 fixed held-out DCLM windows
  (`reports/bpb_windows.jsonl`, 3,840 bytes each, 1,228,802 bytes) teacher-forced, BPB = -sum log p / (ln 2 * bytes):
  ```bash
  python scripts/probes/bpb/bpb_windows_local.py --family subword --ckpt <Transformer consolidated> --tag Transformer --out reports/bpb_results.jsonl
  python scripts/probes/bpb/bpb_windows_local.py --family aunet   --ckpt <AUNet | BPEByte consolidated> --tag BPEByte --out reports/bpb_results.jsonl
  ```
  `build_windows.py` contains the window protocol (`cut_windows`: non-overlapping 3,840-byte windows of the
  concatenated held-out documents, cut back to a UTF-8 character boundary) and builds the extra domains
  (Telugu, code, graded despace, random) used by `scripts/probes/compression_stability.py`; it reuses the English
  file as is.
* **BPB_train** (0.840 / 0.866 / 0.858): `RUNS_ROOT=<runs> python scripts/probes/bpb/train_bpb_readout.py`, i.e.
  `collect_bpb.bpb()`: mean training `loss/out` over the last 200 logged steps of each run's `metrics.jsonl`,
  / ln 2 (bytes) or / (ln 2 * 4.5483 bytes per token) for the Transformer.
* `plot_bpb_paper.py`: training-BPB curves (EMA, alpha = 0.01) up to the common 283.1 GB endpoint.
