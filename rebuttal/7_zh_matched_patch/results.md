# Chinese (fineweb2-zh, 300M): AUNet with a Fixed Pattern matched to BPEByte's patch length

GPT-2 Medium trunk (1024 x 24) for every model, the same 50 GB of text. The AUNet (Fixed Pattern) run closes patches
every 3 and 4 bytes in turn (3,4,3,4,3, repeated: 17 bytes / 5 patches = 3.40 bytes per patch) and is retrained with
BPEByte's trunk cap (2,944 patches), data and seed, so only the patching rule differs. Values are those of the paper
(table "Chinese results including AUNet, at two scales", 300M block, and the S-NIAH-zh paragraph).

## BPB and downstream accuracy (0-shot; `acc_norm` for C3 / HellaSwag-zh, `acc` for XWinograd-zh)

| Model | B/patch | BPB | C3 | HellaSwag | XWinograd | Avg |
|---|---|---|---|---|---|---|
| Transformer (BPE) | 3.53 | 1.015 | 46.1 | 34.9 | 67.5 | 49.5 ± 1.5 |
| AUNet (space) | 21.25 | 1.490 | 37.2 | 29.1 | 53.8 | 40.0 ± 1.6 |
| AUNet (Fixed Pattern) | 3.40 | 1.125 | 46.6 | 34.1 | 64.1 | 48.3 ± 1.5 |
| BPEByte | 3.43 | 1.068 | 46.0 | 33.8 | 67.5 | 49.1 ± 1.5 |

## Robustness: |ΔAcc| (points), mean over C3 and HellaSwag-zh

| Model | Noise | Typo | Homophone | Glyph | Script | Zero-width | Avg |
|---|---|---|---|---|---|---|---|
| Transformer (BPE) | 4.8 ± 0.7 | 7.5 ± 1.0 | 3.2 ± 0.6 | 3.2 ± 0.8 | 4.2 ± 0.6 | 8.2 ± 1.0 | 5.2 ± 0.6 |
| AUNet (space) | 2.2 ± 0.5 | 3.7 ± 1.0 | 1.4 ± 0.5 | 1.4 ± 0.7 | 1.8 ± 0.5 | 2.4 ± 1.0 | 2.1 ± 0.5 |
| AUNet (Fixed Pattern) | 4.1 ± 0.6 | 6.8 ± 1.0 | 3.0 ± 0.6 | 3.1 ± 0.8 | 4.2 ± 0.5 | 3.8 ± 0.8 | 4.2 ± 0.5 |
| BPEByte | 4.0 ± 0.7 | 6.8 ± 1.0 | 3.3 ± 0.6 | 2.9 ± 0.8 | 3.8 ± 0.5 | 1.3 ± 0.8 | 3.7 ± 0.5 |

± is the half-width of a 95% paired-bootstrap interval (2,000 resamples; `zh_paired_bootstrap.py`).

## S-NIAH-zh: exact-match accuracy (%)

Task value = mean over the 1k / 2k / 4k / 8k-byte cells (250 items each; 3,000 items in total). ± is the half-width of a
95% paired-bootstrap interval (2,000 resamples; `sniah_zh/summarize_zh.py`).

| Model | S-NIAH-1 (noise + number) | S-NIAH-2 (text + number) | S-NIAH-3 (text + UUID) | Avg |
|---|---|---|---|---|
| Transformer (BPE) | 93.4 ± 1.4 | 74.1 ± 2.5 | 69.4 ± 2.7 | 79.0 ± 1.3 |
| AUNet (space) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.1 ± 0.1 | 0.0 ± 0.1 |
| AUNet (Fixed Pattern) | 24.7 ± 2.5 | 26.8 ± 2.5 | 7.9 ± 1.6 | 19.8 ± 1.3 |
| BPEByte | 98.8 ± 0.7 | 84.0 ± 2.3 | 62.4 ± 3.0 | 81.7 ± 1.3 |

Per context length (%, bytes including BOS):

| Model | S1/1k | S1/2k | S1/4k | S1/8k | S2/1k | S2/2k | S2/4k | S2/8k | S3/1k | S3/2k | S3/4k | S3/8k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Transformer (BPE) | 99 | 100 | 99 | 76 | 91 | 84 | 78 | 44 | 81 | 75 | 72 | 50 |
| AUNet (space) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| AUNet (Fixed Pattern) | 47 | 27 | 22 | 2 | 55 | 31 | 16 | 5 | 18 | 8 | 4 | 2 |
| BPEByte | 100 | 100 | 98 | 97 | 89 | 85 | 83 | 79 | 78 | 64 | 63 | 45 |
