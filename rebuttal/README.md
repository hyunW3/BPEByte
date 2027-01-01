# Additional experiments (author response)

Code, resolved configs and summary tables for the experiments added during the author response. Each folder
has a README with the question it answers, the exact commands, which script produces which number, and a
results table. Everything reuses the release code; differences are shipped as drop-in files or a patch script,
as described in each README. Paths use the release placeholders (`/path/to/workspace`, `/path/to/home`).

| Folder | Question | Code it builds on |
|---|---|---|
| `0_incremental_regex/` | Is AUNet's slower decode an implementation artifact? An incremental (`min_tail`) regex boundary, its exactness check (0 mismatches / 11.0M bytes), decode latency, despaced worst case, host syncs per step | `inference_speed/` (superset copies of `fast_decode.py`, `bench_fast_decode.py`) |
| `1_eval_choices_main_text/` | Why HS / ARC-E are capped at 2,000 items and WinoGrande is excluded from robustness; robustness on the full HS / ARC-E sets (`full_sets/`) | existing configs, `scripts/probes/paper_robustness_tables.py` |
| `2_batch_inference/` | Decode latency (batch 1) and batched decode throughput (B up to 96) for Transformer, BPEByte, AUNet, H-Net, BLT, with FlashAttention + KV cache in every main / global network | `0_incremental_regex/decode/fast_decode.py`, `inference_speed/{hnet,blt}/` |
| `3_AUNet_capped/` | Does a patch-length cap make AUNet as robust as OnlineBPE? 100M x 3 seeds (caps 9 B / 8 chars and 4 B / 4 chars), 1B inference-time cap | `patch_maxlen.py` applied to `analysis/parser_ablation_100M/lingua_snapshot` or `lingua/` |
| `4_parser_ablation_100M_multiseed/` | Table 4 (100M parser / vocabulary ablation) with seeds 777/778/779, plus robustness (incl. full-set Despace) and S-NIAH | `analysis/parser_ablation_100M/lingua_snapshot` (unchanged) |
| `5_table3_transformer/` | Transformer row for the S-NIAH needle-value table; exact needle-to-answer distance | `scripts/niah/needle_variants/` |
| `6_sniah_en_setup/` | The S-NIAH-1/2/3 protocol in one place, with a minimal self-contained copy of the code | `scripts/niah/`, `analysis/sniah_repetitive/scripts/score_items.py` |
| `7_zh_matched_patch/` | On Chinese, is AUNet's deficit due to rule-based patching or only to its long patches? AUNet with a Fixed Pattern at BPEByte's patch length: Chinese S-NIAH generator and scorer, paired bootstrap for the Chinese tables | `lingua/` (unchanged); S-NIAH protocol of `scripts/niah/` |
| `9_ctx_only_multitask/` | Does the BPEByte vs AUNet comparison hold with context-only perturbations and with BoolQ? Holm-corrected paired tests | `scripts/probes/` loaders; drop-in `eval_typo_ds.py` |

Set `AUNET_ROOT` to the repository root (see the top-level README). The 100M folders (3, 4) share the training,
evaluation and robustness scripts in `4_parser_ablation_100M_multiseed/scripts/`.

## Paper tables added or changed in the revision

| Paper table | Code |
|---|---|
| `tab:niah_aunet` (needle values, with Transformer) | `scripts/niah/needle_variants/` (`needle_variants_true_dist.py`, `make_needle_variant_tables.py`), `5_table3_transformer/` |
| `tab:parser_ablation_100m` (three seeds) | `4_parser_ablation_100M_multiseed/scripts/table4_seeds.py`, `paper_tables.py` |
| `tab:parser_robust_seeds` | `4_parser_ablation_100M_multiseed/scripts/robust_seeds_table.py`, `paper_tables.py`; Despace: `3_AUNet_capped/scripts/despacefull_table.py` |
| `tab:aunet_capped` | `3_AUNet_capped/scripts/{bpp_bench,despacefull_table,table2_def_1b}.py` |
| `tab:parser_ablation_full` (95% CIs) | `analysis/parser_ablation_100M/scripts/{ci_parser_ablation,make_full_table_tex}.py` |
| `tab:latency` (decode), `tab:decode_flash`, `tab:batched` | `2_batch_inference/` (`batched/sweep/launch_flash.sh`, `hnet_blt/sweep/`; `results/flash_ci.md`), `0_incremental_regex/` |
| `tab:ctx_only` | top: `9_ctx_only_multitask/robust_avg_holm.py`; bottom: `1_eval_choices_main_text/full_sets/` |
| `tab:sig_holm` (21 tests) | `scripts/probes/matched_holm5.py` |
| `tab:boolq_robust` | `scripts/probes/boolq_both/{boolq_ctx_ci,make_boolq_table}.py`; tests: `9_ctx_only_multitask/boolq_ctx_holm.py` |
