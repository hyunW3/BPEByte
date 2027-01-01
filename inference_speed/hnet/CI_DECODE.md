# H-Net decode: 5-repeat CI of the CUDA graph path over the public modules (2026-10-09)

Follows the decode protocol of `../ci_2026-10-07` (raw results not included): bs1, BOS + 3,839 B prompt, teacher-forced 256 steps × 3 prompts + 1 warmup. Each repeat is a fresh process on the same GPU 2, with no other processes on the GPU. The script is `hnet_fast.py` (copy of `../hnet_breakdown/`) in `prefill=0` mode.

| | ms/byte per repeat | mean ± 95% CI |
|---|---|---|
| CUDA graph (paper value) | 1.980, 1.979, 1.985, 1.998, 1.998 | **1.99 ± 0.01** |
| public `step()` (same run) | 9.38, 9.40, 9.34, 9.18, 9.51 | 9.36 ± 0.15 (10-07 CI: 9.55 ± 0.20) |

- Consistency: in all 5 repeats the per-step logits of the graph path and the public `step()` are identical: max|Δ| 0, argmax 100%, boundary agreement 100%. Boundary rate is 0.302.
- Structure: run graph A (embed → encoder → routing), then the host reads the boundary (1 sync). On a boundary run graph B1 (main → dechunk → decoder → head), otherwise B0 (dechunk → decoder → head).
