# S-NIAH needle-value variants

Reproduces `tab:niah_aunet` (main text; Transformer / AUNet / BPEByte on six needle values). The scripts also
write `tab:niah_variants`, `tab:niah_value_examples` and `tab:niah_variants_dist`, which were part of the submitted
appendix and are not in the revised paper.

Every item is an S-NIAH-3 item of the final S-NIAH set (essay haystack, 0.5k/1k/2k cells and the fit-4k cell,
250 items per cell, depth (i+0.5)/250, seed 0) with only the needle value (and the noun naming it) changed;
the 7-digit (S-NIAH-2) and UUID (S-NIAH-3) rows are the final S-NIAH runs themselves.

| Step | Command |
|---|---|
| 1. items | `python dump_needle_variants.py --variants letters32,digits32,uuid_space,hex32_sp4 --out $AUNET_ROOT/reports/niah/needle_variants/items.jsonl` and `--variants tok4,rand4,rand4x4,rand4x5,tok4x11 --out .../items_v2.jsonl` |
| 2. scoring (GPU) | `bash run_needle_variants.sh` (`analysis/sniah_repetitive/scripts/score_items.py`, teacher-forced greedy exact match) |
| 3. summary | `PYTHONPATH=lingua python needle_variants_summary.py` -> `reports/niah/needle_variants/summary.json` (accuracy by distance bin and length, B/patch, >=4B share), then `python needle_variants_true_dist.py` (adds the exact-distance bins `tbins`) |
| 4. tables | `python make_needle_variant_tables.py` (`tab:niah_aunet`, `tab:niah_variants`) |

Inputs: `scripts/niah/niah_data.py` (essay pool, keys, instruction), `vocab4.txt` (the 4,117 four-letter
lowercase ASCII tokens of the Llama-3 vocabulary, used by `tok4`), the final S-NIAH pairs
(`reports/niah/sniah123_n250_final_pairs.jsonl`) and per-item scores (`reports/niah/final/<model>_items.jsonl`)
for the 7-digit and UUID rows. Set `AUNET_ROOT` (data root), `PAPER_DIR` (output) and `AUNET_TOK`
(Llama-3 `tokenizer.model`).

Distance in `tab:niah_aunet` is the exact number of bytes from the start of the needle value to the start of the
answer in the scored text (`tbins`), split at 512 bytes, the window of the byte-level encoder and decoder. The
other tables use `bins`, (1 - depth) x cell length, binned <256 / 256-512 / >=512 bytes: this is the distance to
the end of the haystack and is 120-170 bytes shorter than the exact distance. `rebuttal/5_table3_transformer/`
lists the table under both definitions.
