# Transformer row for the S-NIAH needle-value table (`tab:niah_aunet`)

**Reviewer question.** The main-text needle-value table compares only AUNet and BPEByte. How does the matched
Transformer behave on the same needle values?

**Answer.** The table now has a Transformer row for each of the six needle values, scored on the same items with
the same teacher-forced exact match. The Transformer has no drop beyond 512 bytes: it stays at 91–100% for
every value. BPEByte is close to it except on 32 random letters (38.9 vs 95.2 beyond 512 B) and is higher on UUIDs
(93.6 vs 91.4).

## Distance definition

The submitted table binned items by (1 − depth) × context length, the distance from the needle to the end of the
haystack. The question and the value add 120–170 bytes, so part of its 256–512 bin lies beyond the 512-byte
window of the byte-level encoder and decoder. The revised table uses the exact distance in the scored text,
answer start − needle value start, and splits it at 512 bytes.

## Files

| Path | Content |
|---|---|
| `scripts/make_table3_transformer.py` | reads `reports/niah/needle_variants/summary.json` and writes the files below |
| `table3_revised.md` | exact distance (`tbins`); columns `<512`, `>=512`, `All` are the paper table |
| `table3_submitted.md` | distance to the end of the haystack (`bins`), as in the submitted version |
| `table3_transformer.csv` | both definitions with item counts per bin |

The items, scoring and `summary.json` come from `scripts/niah/needle_variants/` (steps 1–4 of its README); the
Transformer is model `llama` there. `make_needle_variant_tables.py` in that folder writes the LaTeX table.

## Commands

```bash
export AUNET_ROOT=/path/to/workspace/AUNet            # data root holding reports/niah/needle_variants/
PYTHONPATH=lingua python scripts/niah/needle_variants/needle_variants_summary.py
python scripts/niah/needle_variants/needle_variants_true_dist.py          # adds "tbins" to summary.json
python rebuttal/5_table3_transformer/scripts/make_table3_transformer.py   # table3_*.md, table3_transformer.csv
PAPER_DIR=<paper dir> python scripts/niah/needle_variants/make_needle_variant_tables.py   # tables/niah_aunet.tex
```

## Result (exact distance; accuracy in %)

| Needle value | Model | B/patch | ≥4B (%) | <512 | ≥512 | All |
|---|---|---:|---:|---:|---:|---:|
| 7-digit number (S-NIAH-2) | Transformer | – | – | 99.7 | 99.8 | 99.8 |
| | AUNet | 2.3 | 0.0 | 100.0 | 98.9 | 99.3 |
| | BPEByte | 2.3 | 0.0 | 100.0 | 100.0 | 100.0 |
| UUID (S-NIAH-3) | Transformer | – | – | 98.2 | 91.4 | 93.6 |
| | AUNet | 2.4 | 26.0 | 94.5 | 36.5 | 55.5 |
| | BPEByte | 1.6 | 0.4 | 99.7 | 93.6 | 95.6 |
| 32 random digits | Transformer | – | – | 100.0 | 100.0 | 100.0 |
| | AUNet | 2.9 | 0.0 | 97.9 | 91.2 | 93.4 |
| | BPEByte | 2.7 | 0.0 | 99.4 | 98.1 | 98.5 |
| 32 random letters | Transformer | – | – | 98.2 | 95.2 | 96.2 |
| | AUNet | 32.0 | 100.0 | 13.1 | 0.0 | 4.4 |
| | BPEByte | 2.0 | 3.7 | 92.3 | 38.9 | 56.8 |
| BPE-token groups (7×4) | Transformer | – | – | 91.6 | 91.1 | 91.3 |
| | AUNet | 4.9 | 100.0 | 92.8 | 87.2 | 89.1 |
| | BPEByte | 2.5 | 35.8 | 97.0 | 87.2 | 90.5 |
| Random-letter groups (7×4) | Transformer | – | – | 99.4 | 94.9 | 96.4 |
| | AUNet | 4.9 | 100.0 | 94.6 | 31.7 | 52.8 |
| | BPEByte | 1.9 | 3.8 | 98.2 | 83.5 | 88.4 |

B/patch and ≥4B describe the byte parser on the needle value and do not apply to the Transformer. `All` is the
mean of the four context-length cells.
