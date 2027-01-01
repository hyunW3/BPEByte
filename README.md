# BPEByte: Reusing BPE Vocabulary Priors for Robust Patching in Hierarchical Byte-Level Language Models

Official code of the paper by Hyunwoong Bae\*, Jihwan Kwak\* and Taesup Moon (\*equal contribution).

| | |
|---|---|
| Paper | [arXiv:2612.49633](https://arxiv.org/abs/2612.49633) |
| Pretrained weights (matched 1B models) | [BPEByte](https://huggingface.co/hyunw3/bpebyte-1b) · [AUNet](https://huggingface.co/hyunw3/aunet-1b) · [Transformer](https://huggingface.co/hyunw3/transformer-1b) ([collection](https://huggingface.co/collections/hyunw3/bpebyte)) |
| Quick start | each weight repository ships `load_model.py` and a usage snippet (LM Evaluation Harness compatible) |

```bibtex
@article{bae2026bpebyte,
  title   = {BPEByte: Reusing BPE Vocabulary Priors for Robust Patching in Hierarchical Byte-Level Language Models},
  author  = {Bae, Hyunwoong and Kwak, Jihwan and Moon, Taesup},
  journal = {arXiv preprint arXiv:2612.49633},
  year    = {2026}
}
```

This repository contains training, evaluation,
data pre-processing, the perturbation generators, the external-model (H-Net, BLT)
inference paths behind the latency numbers, and the scripts that build the paper's
tables and figures. Code outside `rebuttal/` is the code of the submitted version, with the table generators
updated to the revised paper; `rebuttal/` holds the experiments added in the revision
(`rebuttal/README.md` maps each new or changed table to its code). The current decode-latency
and batched-throughput tables come from `rebuttal/0_incremental_regex/` and
`rebuttal/2_batch_inference/`.

Machine-specific absolute paths are placeholders (`/path/to/workspace`, `/path/to/home`,
`/path/to/tmp`). Scripts resolve the repository through `AUNET_ROOT`; set it once:

```bash
export AUNET_ROOT=$(pwd)                                   # repository root
export AUNET_TOK=$AUNET_ROOT/tokenizer/llama3/tokenizer.model
```

No model weights, tokenizer files or generated datasets are shipped; every perturbed
prompt is regenerated from seeded scripts.

```
.
├── lingua/            training + evaluation framework (fork of Meta Lingua)
│   ├── setup/         environment, DCLM download/shard (fixed seed), tokenizer fetch
│   ├── lingua/        core library (on-the-fly packing data loader, FSDP, checkpointing)
│   ├── apps/main/     subword Transformer train / eval
│   ├── apps/aunet/    AUNet + BPEByte: model (hierarchical.py), OnlineBPE parser
│   │                  (data/byte_trie.py, data/regex_cutting.py), train / eval, generator,
│   │                  robustness generators (eval_noise, eval_typo_ds, eval_despace_mc, eval_pbp_mc)
│   ├── apps/*/configs/paper/   the configs dumped by the paper's 1B training runs
│   ├── apps/*/configs/legacy/  exploratory runs not used in the paper
│   ├── eval_tasks/    lm-eval task YAMLs used by the evaluation configs
│   └── scripts/       train / eval launchers (train_main/, eval/robustness/)
├── scripts/
│   ├── niah/          S-NIAH generators (seeded), pair dumps, scoring, tables; needle_variants/
│   ├── probes/        robustness drivers + table generators (ROBUSTNESS_PAPER.md), bpb/, patch_stats/,
│   │                  boolq_both/, format_mc/, std_bench/, downstream_per_task/,
│   │                  ext_ci/ (external models on the official BLT / H-Net code)
│   └── fflm/          shared model loaders used by niah/ and probes/
├── eval_suite/        H-Net and BLT harness code shared by ext_ci/
├── inference_speed/   prefill latency (run_all.sh), batch-1 H-Net / BLT optimized decode paths and their checks
├── analysis/          appendix analyses (see table below)
└── rebuttal/          experiments added in the revision (see rebuttal/README.md)
```

## 1. Environments

```bash
cd lingua && bash setup/create_env.sh     # Python 3.12, PyTorch 2.7.0+cu128, xformers 0.0.30; pins in requirements.txt
                                          # decode benchmarks also need flash-attn 2.8.3 (XFORMERS_IGNORE_FLASH_VERSION_CHECK=1)
```

The external references use their own environments, matching the versions we ran:

| Model | Code | Environment |
|---|---|---|
| H-Net | `goombalab/hnet` @ `3673fe1` | Python 3.13, torch 2.10.0+cu126, mamba-ssm 2.3.1, causal-conv1d 1.6.1, flash-attn 2.8.3, lm-eval 0.4.10, transformers 5.6.1 |
| BLT | `facebookresearch/blt` (`bytelatent`) @ `9774ed4` | Python 3.12, torch 2.8.0, xformers 0.0.32.post1, lm-eval 0.4.11, datasets 3.6.0 |

Point the scripts at them with `PY_HNET` / `HNET_REPO` and `PY_BLT` / `BLT_PYTHONPATH`
(the BLT repository root on `PYTHONPATH`), and `BLT_WEIGHTS` (directory with `blt_1b/`
and `entropy/` from `facebook/blt-1b` and `facebook/blt-entropy`).

## 2. Data and tokenizer

```bash
cd lingua
python setup/download_prepare_hf_data.py dclm_baseline_1.0_2shards <memory_GB> --data_dir $AUNET_ROOT/data --seed 42
python setup/download_tokenizer.py llama3 $AUNET_ROOT/tokenizer --api_key <HF_TOKEN>
```

This produces `data/dclm_baseline_1.0_2shards_shuffled/`, the source name used by every
training config. Sequences are packed on the fly by `lingua/lingua/data.py`; the OnlineBPE
trie is built at start-up from the tokenizer vocabulary.

## 3. Training (matched 1B models)

```bash
cd lingua
torchrun --nproc-per-node 4 -m apps.aunet.train config=apps/aunet/configs/bpebyte_root_greedy_1.3B_b200.yaml   # BPEByte
torchrun --nproc-per-node 4 -m apps.aunet.train config=apps/aunet/configs/aunet2_1.3B_b200.yaml               # AUNet
torchrun --nproc-per-node 4 -m apps.main.train  config=apps/main/configs/llama_1.8B_b200.yaml                 # Transformer
```

`apps/*/configs/paper/{bpebyte_1.3B,aunet_1.3B,transformer_1.8B}.yaml` are the configs dumped
by the training runs themselves. The byte models ran on 4 GPUs (BPEByte 24 x 8,192 B x grad-acc 2,
AUNet 12 x 8,192 B x grad-acc 4, i.e. 1.57M bytes/step, 180k steps); the Transformer ran on
8 GPUs (4 x 4,096 tokens x grad-acc 8 = 2^20 tokens/step, 60k steps). The `*_b200.yaml` launch
configs above reproduce the same effective batch on 4 GPUs (Transformer: grad-acc 16).
Override paths on the command line, e.g. `data.root_dir=... dump_dir=... data.tokenizer.path=...`
(byte models: `data.regex.bpe_tokenizer_path=...`).

## 4. Evaluation

Scoring of all byte models uses the generator in `apps/aunet/generate.py`
(`PackedHierarchicalCausalTransformerGenerator`), unchanged from the AU-Net release; scored
evaluations are likelihood- or argmax-based forward passes.

| Paper result | Code |
|---|---|
| Downstream 0/3/5-shot (main table, per-task tables) | `apps.aunet.eval` / `apps.main.eval` with `eval_full_5bench_b200.yaml`; CIs: `scripts/probes/ci_main_table.py`, `ci_downstream5.py`, `downstream_per_task/` |
| Robustness: Noise / Typo / Despace / PBP | `lingua/scripts/eval/robustness/queue_robustness_paper.sh` + `eval_robustness_<model>_paper4.yaml`; Typo both-region (the script also runs Leet, which is not in the revised paper): `scripts/probes/run_typoleet_both.sh`; tables: `paper_robustness_tables.py`, `robustness_bootstrap_ci.py` (see `scripts/probes/ROBUSTNESS_PAPER.md`); context-only and + BoolQ: `rebuttal/9_ctx_only_multitask/`; full HS / ARC-E sets: `rebuttal/1_eval_choices_main_text/full_sets/` |
| BoolQ robustness | `scripts/probes/boolq_both/` |
| Despace removal-rate sweep (submitted version only) | `scripts/probes/run_despace_grid.sh`, `analysis/despace_p_sweep/` |
| Despace boundary ladder / recall quartiles | `analysis/despace_boundary/` |
| S-NIAH (main table, appendix, heatmap) | `scripts/niah/niah_data.py` -> `dump_sniah_pairs.py` -> `analysis/sniah_repetitive/scripts/score_items.py`; `make_sniah_table.py`, `plot_sniah_heatmap.py`; self-contained copy of the protocol: `rebuttal/6_sniah_en_setup/` |
| S-NIAH needle-value table | `scripts/niah/needle_variants/`, `rebuttal/5_table3_transformer/` |
| BLT on S-NIAH (long patches) | `analysis/sniah_repetitive/` |
| Held-out / train BPB | `scripts/probes/bpb/` |
| Patch statistics, in-vocabulary share, histograms | `scripts/probes/patch_stats/`, `analysis/patch_stats/`, `analysis/invocab/`, `analysis/parsing_limitations/` |
| LAMBADA (submitted version only) | `scripts/probes/std_bench/`, `scripts/probes/std_bench/lambada_gpt3/`, `lingua/eval_tasks/lambada_gpt3/` |
| Pairwise Holm-corrected tests (21 tests) | `scripts/probes/matched_holm5.py` |
| 100M parser / vocabulary ablation | `analysis/parser_ablation_100M/` (own training-code snapshot + per-arm configs; CIs: `scripts/ci_parser_ablation.py`); three seeds and robustness: `rebuttal/4_parser_ablation_100M_multiseed/`; capped AUNet: `rebuttal/3_AUNet_capped/` |
| Chinese S-NIAH, CIs of the Chinese tables | `rebuttal/7_zh_matched_patch/` |
| BLT threshold calibration (1.61) | `scripts/probes/ext_ci/calibrate_blt_threshold.py`, `make_blt_threshold_appendix.py` |
| External references (all axes) | `scripts/probes/ext_ci/run_ext.py --family {blt_official,hnet} --axis {downstream,noise,typo,typoboth,despace,sniah,bpb,pbp}` |
| Parameter counts | `analysis/ext_params/` |
| Parsing-boundary examples | `analysis/boundary_examples/` |
| Trie memory / parse cost | `analysis/trie_footprint/` |
| Latency: prefill | `inference_speed/` (`README.md`; section 5) |
| Latency: decode, batched throughput | `rebuttal/2_batch_inference/` (`batched/sweep/launch_flash.sh`, `hnet_blt/sweep/`; `results/flash_ci.md`) |
| AUNet incremental boundary rule: exactness on 11M bytes, CPU cost | `rebuttal/0_incremental_regex/` |

BLT is always run with the official `bytelatent` code, its sliding windows applied by the
`xformers` kernels, batch size 1, threshold 1.335442066192627 (released) or 1.6093749
(compression-matched).

Environment variables that change evaluation behaviour (paper settings in brackets):
`DESPACE_FULL` [1 for the full-removal Despace column], `DESPACE_PROBS` [0.1,0.2,0.4,0.7 for the
graded sweep], `DESPACE_ANSWER` [1], `DESPACE_TASKS` [set by the drivers], `EVAL_SUITE`
[`$AUNET_ROOT/eval_suite`], `AUNET_LINGUA` [`$AUNET_ROOT/lingua`]. `BT_COMMIT_MARGIN` and
`REGEX_SEG_CACHE` are not used by the paper's models.

## 5. Latency

```bash
GPU=0 OUT_DIR=$PWD/latency_out PY_LINGUA=... PY_HNET=... HNET_REPO=... PY_BLT=... BLT_PYTHONPATH=... \
  BLT_WEIGHTS=... AUNET_CKPT_ROOT=... REAL_TEXT=... AUNET_TOK=... bash inference_speed/run_all.sh
CI_OUT=$PWD/latency_ci GPU=0 ... bash inference_speed/run_ci.sh      # 5 repetitions -> mean +- 95% CI
```

`run_all.sh` / `run_ci.sh` give the prefill column (`inference_speed/README.md` maps each number to a
script). Decode numbers use batch size 1, teacher-forced decoding of 256 bytes after a 3,839-byte prompt, with
`torch.compile`, CUDA graphs and KV caches, and FlashAttention with a KV cache (`flash_attn_with_kvcache`) in
every model's main / global network. They are the `B=1` jobs of `rebuttal/2_batch_inference/`, which also gives
the batched throughput. AUNet is reported with an incremental version of its regex rule
(`RegexMinTailBoundary`, verified identical to the released rule on 11.0M bytes in
`rebuttal/0_incremental_regex/`) and with the released rule. H-Net decode captures the released modules as
CUDA graphs (`hnet/hnet_fast.py`; logits identical to the released `step()`); BLT decode adds KV caches to the
released modules and weights (`blt/blt_cached.py`, `blt/blt_graph.py`; `blt/check_cached.py` compares each
step's logits with the released cacheless path). `RELEASED=1` additionally times the released H-Net / BLT
implementations. The `decode_*` runs of `run_all.sh` are the SDPA decoders of the submitted version.

## Not included

* Model checkpoints, tokenizer files and generated evaluation data (regenerated by the scripts).
* The training configurations, data preparation and evaluation tasks of the Chinese (fineweb2-zh) and HG38 (DNA)
  experiments; these will be added. The Chinese S-NIAH generator and scorer and the paired-bootstrap script for the Chinese tables
  are in `rebuttal/7_zh_matched_patch/`.
* A script for the inference GFLOPs / byte row of the matched-conditions table.
* The script that sampled the 320 held-out DCLM windows (`scripts/probes/bpb/build_windows.py` documents
  the protocol and reuses the window file), and the script that produced the H-Net / BLT rows of the
  parsing-boundary examples (`analysis/boundary_examples/boundary5_starts.json` ships those rows).

## License

`lingua/` is a fork of Meta Lingua and keeps its BSD-3-Clause license (`lingua/LICENSE`);
`apps/aunet/` builds on the AU-Net release in the same framework. All other code in this
repository is released under the same BSD-3-Clause terms. External code is used, not
vendored: H-Net (`goombalab/hnet`, MIT), BLT (`facebookresearch/blt`, BSD-3-Clause; the
weights are under the FAIR Noncommercial Research License), LM Evaluation Harness (MIT).
The retrieval tasks re-implement the RULER protocol (Apache-2.0).
