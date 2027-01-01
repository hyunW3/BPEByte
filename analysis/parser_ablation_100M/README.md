# 100M parser / vocabulary ablation (Table "Ablation studies at 100M BPEByte", Table "integer strides")

All arms train the same 100M BPEByte model (dims [512, 768], layers [3, 10], 98.6M params,
DCLM-Baseline 2 shards, 53,504 steps x 48 x 8,192 bytes, seed 777) and differ **only** in
`data.regex` (the patch-boundary rule or the OnlineBPE vocabulary).

## Code

`lingua_snapshot/` is the exact lingua code these runs were trained and evaluated with. It is an
earlier snapshot than `../../lingua/` and additionally contains the fixed-stride patcher
(`apps/aunet/data/regex_cutting.py`, strategy `stride`) and the boundary-offset placements
(`bpe_online_placement: root1 | root2`). Use it as `PYTHONPATH` / working directory for this
ablation:

```bash
cd analysis/parser_ablation_100M/lingua_snapshot
torchrun --nproc-per-node 2 -m apps.aunet.train config=../configs/<arm>.yaml
```

## Configs (`configs/`) -> table rows

| Table row | config | `data.regex` difference |
|---|---|---|
| OnlineBPE (Llama 3, 128K) | `rg_snapshot_repro.yaml` | baseline: online greedy, root placement |
| boundary +1 / +2 | `rg_off1.yaml`, `rg_off2.yaml` | `bpe_online_placement: root1` / `root2` |
| Fixed Pattern | `stride4p57.yaml` | `strategy: {stride: 4.57@1}` (alternating 5/4-byte patches) |
| integer strides (appendix) | `stride4.yaml`, `stride5.yaml` | `stride: 4@1`, `stride: 5@1` |
| Llama 3 (32K) | `rg_llama3_V32k.yaml` | first 32,768 ranks of the Llama 3 vocabulary |
| Qwen3 (152K) | `rg_qwen2.yaml` | Qwen2 `tokenizer.json` (identical vocabulary, merges and pre-tokenizer to Qwen3) |
| GPT-2 (50K) (appendix) | `rg_gpt2.yaml` | GPT-2 `tokenizer.json` |
| LZ78 vocab (appendix) | `rg_lz78.yaml` | LZ78 dictionary, 90,500 entries (`rebuttal/4_parser_ablation_100M_multiseed/scripts/build_lz_dict.py --algo lz78`) |
| GPT-4o (200K) | `rg_o200k.yaml` | `o200k_base.tiktoken` |
| N-gram vocab | `rg_randtrie_mcr.yaml` | random byte-n-gram trie, 44,500 entries |

Placeholder paths: `/path/to/home/AUNet/{data,tokenizer}` = data and tokenizer roots of the main
setup; `/path/to/workspace/ablation/{runs,tokenizer_extra}` = output and extra-vocabulary roots.

## Vocabularies (not shipped; licenses of the source tokenizers apply)

```bash
# Llama 3 32K: nested sub-vocabulary = the first 32,768 lines of the tiktoken file
head -n 32768 tokenizer/llama3/tokenizer.model > tokenizer_extra/llama3_V32k.model
# N-gram vocab: byte n-grams at uniformly random DCLM positions, Llama 3 length distribution
python scripts/build_random_trie.py --corpus <dclm chunk.jsonl> --n_vocab 44500 --seed 0 \
       --out tokenizer_extra/randtrie_V44500_s0.model
# GPT-4o: o200k_base.tiktoken from the public tiktoken release; Qwen: Qwen2 tokenizer.json from the Hub
```

## Evaluation and tables

* held-out BPB on the 320 DCLM windows with the training forward: `scripts/heldout_fmha.py <ckpt> <windows.jsonl> <tag> <out.json> [tokenizer]`
* 0-shot HellaSwag / ARC-E / PIQA: `scripts/svt_downstream_queue.sh` (each arm scored with its own patch tokenizer)
* tables: `scripts/make_summary.py`, `scripts/svt_tables.py`
* full table with 95% confidence intervals (`tab:parser_ablation_full`): see below
* sanity tests: `scripts/test_placement.py`, `scripts/test_randtrie.py`, `scripts/test_svt.py`

## Full table with confidence intervals (`tab:parser_ablation_full`)

Every seed-777 arm is re-evaluated with item-level logging, and values get a paired bootstrap interval
(B = 2,000, seed 0; accuracy resampled over items, BPB over the 75 held-out batches of 2 × 8,192 B, the same
resample for every arm, so the difference to OnlineBPE is paired).

```bash
R4=rebuttal/4_parser_ablation_100M_multiseed/scripts
S=/path/to/workspace/ablation GPU_POOL="0" ARMS="rg_snapshot_repro rg_off1 ... rg_lz78" bash $R4/eval_clean.sh   # -> $S/ci/{downstream,heldout}
python scripts/ci_parser_ablation.py --results results --pack $S/ci/downstream     # lm-eval outputs -> results/downstream/<arm>.json
cp $S/ci/heldout/*.jsonl results/heldout/
python scripts/ci_parser_ablation.py --results results                             # -> results/ci.json, results/ci.md
python scripts/make_full_table_tex.py --ci results/ci.json --out parser_ablation_full.tex
```

The LZW config (`rg_lzw.yaml`) and the whitespace-rule AUNet (`aunet_snap_s777.yaml`; the table's AUNet row was
trained with the same configuration) are in `rebuttal/4_parser_ablation_100M_multiseed/configs/`. The integer-stride
rows of the paper table (`stride4.yaml`, `stride5.yaml`) are single evaluations taken from `scripts/make_summary.py`.
