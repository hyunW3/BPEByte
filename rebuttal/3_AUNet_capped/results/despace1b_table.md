| Condition | B/patch | clean (4 tasks) | after despace (both) | **Despace \|Δ\| (paper definition)** | Δ vs AUNet | Δ vs BPEByte | context only (4 tasks) | HS context only | Δ HS vs BPEByte |
|---|---:|---:|---:|---:|---|---|---:|---:|---|
| AUNet 1B (paper) | 4.89 | 58.3 | 35.0 | 23.3 | — | +6.6 [+5.1, +8.0]* | -16.0 | -18.1 | -10.0 [-12.3, -7.8]* |
| BPEByte 1B (paper) | 4.64 | 58.8 | 42.1 | 16.7 | -6.6 [-8.0, -5.1]* | — | -7.9 | -8.1 | — |
| AUNet 1B re-evaluated (no cap) | 4.89 | 58.3 | 35.0 | 23.3 | +0.0 [+0.0, +0.0] | +6.6 [+5.1, +8.0]* | -16.0 | -18.1 | -10.0 [-12.3, -7.8]* |
| + inference-time fixed cap 10 B | 4.68 | 57.9 | 34.7 | 23.1 | -0.2 [-1.1, +0.7] | +6.4 [+4.9, +7.7]* | -16.0 | -18.9 | -10.8 [-12.9, -8.3]* |
| + inference-time fixed cap 9 B | 4.55 | 57.1 | 34.9 | 22.2 | -1.1 [-2.0, -0.2]* | +5.5 [+4.0, +6.9]* | -15.6 | -17.9 | -9.9 [-12.1, -7.5]* |
| + inference-time regex cap 9 chars | 4.68 | 56.2 | 34.7 | 21.6 | -1.8 [-2.9, -0.7]* | +4.8 [+3.3, +6.4]* | -15.4 | -17.4 | -9.3 [-11.6, -6.8]* |
| + inference-time regex cap 8 chars | 4.53 | 54.5 | 34.2 | 20.3 | -3.1 [-4.3, -1.9]* | +3.5 [+2.0, +5.1]* | -14.6 | -18.1 | -10.1 [-12.4, -7.6]* |

re-evaluation (no cap) vs paper per-item: identical=True, flips(clean+both)=0
