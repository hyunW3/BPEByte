# AUNet with a maximum patch length (100M multi-seed, 1B inference-time cap)

**Reviewer question.** Does OnlineBPE's robustness come from the BPE prior, or only from avoiding long patches?
Would AUNet with a patch-length cap match it?

**Answer.**
- **100M, retrained with a cap.** We capped AUNet's patch length so that its B/patch (4.53–4.54) matches
  OnlineBPE (4.58), using either a fixed 9-byte cap or a regex cap of 8 characters. With context-only despacing
  (HS + ARC-E), both capped arms still drop significantly more than OnlineBPE in each of the 3 seeds.
- **Parsers that do not use whitespace.** These are indistinguishable from OnlineBPE on Despace, whether they are
  BPE-based or not (boundary +1/+2, other BPE vocabularies, Fixed Pattern / N-gram / LZW). So Despace robustness
  comes from boundaries that do not depend on whitespace.
- **What the BPE prior adds.** It is needed for held-out BPB (non-BPE parsers: +0.05) and for retrieval
  (S-NIAH 28.8 vs 79.2).
- **1B, cap applied at inference time only.** The cap does not repair AUNet's Despace deficit or its UUID
  failure (S-NIAH-3).
- **Cap 4 (paper table `tab:aunet_capped`).** A cap of 4 bytes / 4 characters makes AUNet's patches on despaced
  input as short as OnlineBPE's (3.5–3.6 B/patch). Retrained at 100M, it leaves the Despace drop and UUID recall
  at AUNet's level; applied to the 1B AUNet at inference, it lowers clean accuracy while the accuracy on despaced
  input stays at 34.8 (BPEByte: 42.1).

## Code change: `patch_maxlen.py`

`patch_maxlen.py` adds two optional `RegexArgs` fields to `apps/aunet/data/regex_cutting.py`. The default `None`
keeps the original behavior.

| Field | Effect |
|---|---|
| `word_max_chars: L` | regex cap: the word end pattern becomes `(?:\S{1,L-1}\s\|\S{L}\|\s{L}){gs}` |
| `max_patch_bytes: K` | fixed cap: patches longer than K bytes are split every K bytes, including the open tail |

`regex_cutting.py` is the only file that differs. Apply it to a copy of the code tree:

```bash
python patch_maxlen.py <tree>/apps/aunet/data/regex_cutting.py
```

- **100M arms:** the tree is `analysis/parser_ablation_100M/lingua_snapshot`. For evaluation, use
  `../4_parser_ablation_100M_multiseed/scripts/robustness/make_eval_tree.sh <dir> --cap`.
- **1B inference-time cap:** the tree is the release `lingua/` (`scripts/make_cap_1b.sh`).

The patched trees reproduce the trees used for the runs exactly, apart from comments.

## Arms and configs (`configs/`, resolved, 100M)

| Arm | Config | Cap | Seeds |
|---|---|---|---|
| AUNet + fixed cap 9 B | `aunet_bcap9.yaml`, `aunet_bcap9_s778.yaml`, `aunet_bcap9_s779.yaml` | `max_patch_bytes: 9` | 777 / 778 / 779 |
| AUNet + regex cap 8 chars | `aunet_wcap8.yaml`, `_s778`, `_s779` | `word_max_chars: 8` | 777 / 778 / 779 |
| AUNet + fixed cap 10 B | `aunet_bcap10.yaml` | `max_patch_bytes: 10` | 777 |
| AUNet + regex cap 9 chars | `aunet_wcap9.yaml` | `word_max_chars: 9` | 777 |
| AUNet + fixed cap 4 B | `aunet_bcap4.yaml`, `_s778`, `_s779` | `max_patch_bytes: 4` | 777 / 778 / 779 |
| AUNet + regex cap 4 chars | `aunet_wcap4.yaml`, `_s778`, `_s779` | `word_max_chars: 4` | 777 / 778 / 779 |

- AUNet without a cap and all OnlineBPE / Table 4 arms are in `../4_parser_ablation_100M_multiseed/configs/`.
- The cap configs equal `aunet_snap_s777.yaml` except for name, paths and the cap field (`scripts/gen_maxlen_cfgs.py`).
- The seed copies are made by `scripts/gen_cap_seed_cfgs.py`, with the same seed rule as the Table 4 replicates.

## Commands

```bash
M=../4_parser_ablation_100M_multiseed/scripts
bash $M/robustness/make_eval_tree.sh $W/cap_tree --cap
# 100M: train, clean metrics, robustness + S-NIAH (+ A5000 clean ds / heldout)
L=$W/cap_tree CFG_DIR=$PWD/configs GPUS=0,1 bash $M/train.sh aunet_bcap9_s778
L=$W/cap_tree TASKS="[hellaswag,arc_easy,piqa]" GPU_POOL="0" ARMS="aunet_bcap9 aunet_bcap9_s778 aunet_bcap9_s779" bash $M/eval_clean.sh
EVAL_TREE=$W/cap_tree STAGES="noise_pbp typo despace niah ds heldout" OUT=$W/out ... \
  bash $M/robustness/run_robustness.sh "0 1 2 3" "aunet_bcap9 aunet_bcap9_s778 aunet_bcap9_s779 aunet_wcap8 aunet_wcap8_s778 aunet_wcap8_s779"
# 100M tables (run from $W, which holds out/)
python scripts/despace_cap_seeds.py $W/out        # Despace drops / S-NIAH with paired CIs -> results/despace_cap_seeds.json
python scripts/cap_a100.py $S/ci                  # B/patch, BPB, Avg of the cap arms      -> results/cap_a100_seeds.json
python scripts/seed_table.py                      # per-seed Delta vs OnlineBPE (reads out/)
# 1B, inference-time cap (paper checkpoint aunet2_1.3B step 180000, no retraining)
bash scripts/make_cap_1b.sh $W/cap1b $C1B                         # $C1B = .../aunet2_1.3B/checkpoints/0000180000/consolidated
bash scripts/run_despace1b.sh $W/cap1b $W/despace1b $C1B
bash scripts/run_niah1b.sh $W/cap1b $W/niah1b $C1B <S-NIAH pairs>
python scripts/despace1b_table.py $W/despace1b <paper 1B despace_mc runs, {aunet,bpebyte}/results.json>   # results/despace1b_table.md
python scripts/despace3_table.py $W/despace1b <same>                                                       # results/despace3_table.json
```

### Paper table `tab:aunet_capped` (cap 4, full-set Despace)

```bash
M=../4_parser_ablation_100M_multiseed/scripts
# 100M: train the cap-4 arms as above (configs/aunet_{b,w}cap4*.yaml), then Despace on the full HellaSwag /
# ARC-Easy / PIQA sets and S-NIAH for every run of the table (OnlineBPE, Fixed Pattern, N-gram, AUNet, cap 4)
EVAL_TREE=$W/cap_tree STAGES="despacefull niah" OUT=$W/out ... bash $M/robustness/run_robustness.sh "0 1 2 3" "<runs>"
python scripts/despacefull_table.py $W/out/despacefull --robust ../4_parser_ablation_100M_multiseed/results/robust_seeds_table.json \
       --niah $W/out/niah --out results/despacefull_100m.json          # Clean / Despaced / Delta / UUID, mean +- sd over seeds
# B/patch on the Despace inputs, clean / despaced (CPU; run from the patched tree)
cd $W/cap_tree && python $OLDPWD/scripts/bpp_bench.py $AUNET_ROOT/reports/patch_stats/texts.jsonl bpp_100m.json \
       OnlineBPE=<rg_snapshot_repro config.yaml> AUNet=<aunet_snap_s777 config.yaml> bcap4=<aunet_bcap4.yaml> wcap4=<aunet_wcap4.yaml> ...
# 1B: cap 4 at inference (make_cap_1b.sh also writes aunet1b_bcap4 / aunet1b_wcap4)
bash scripts/run_cap4_1b.sh $W/cap1b $W/cap4_1b <S-NIAH pairs>
python scripts/table2_def_1b.py <paper 1B despace_mc runs> $W/cap4_1b/despace \
       --niah bpebyte=<bpebyte_items.jsonl> aunet=<aunet_items.jsonl> bcap4=$W/cap4_1b/niah/aunet1b_bcap4_items.jsonl wcap4=$W/cap4_1b/niah/aunet1b_wcap4_items.jsonl \
       --bpp bpebyte=bpp_1b.json:BPEByte aunet=bpp_1b.json:AUNet bcap4=bpp_1b.json:bcap4 wcap4=bpp_1b.json:wcap4 \
       --out results/cap_1b_main_def.json
```

| Table column | Script | Definition |
|---|---|---|
| B/patch (clean / despaced) | `scripts/bpp_bench.py` (texts: `scripts/probes/patch_stats/export_texts.py`; full sets: `scripts/export_fullset_texts.py`) | pooled bytes / patches on context + gold answer of the Despace items; 100M block: HS / ARC-E / PIQA, 1B block: plus ARC-C |
| 100M Clean / Despaced / Δ | `scripts/despacefull_table.py` | full HS / ARC-E / PIQA sets, `acc_norm`, 3-task mean, mean ± sd over 3 seeds |
| 100M UUID | same (`--robust`, `--niah`) | S-NIAH-3 exact match, mean ± sd over 3 seeds |
| 1B Clean / Despaced / Δ | `scripts/table2_def_1b.py` | protocol of the main robustness table (4 tasks, first 2,000 items); ± = 95% item-bootstrap half-width |
| 1B UUID | same (`--niah`) | S-NIAH-3 exact match over 1,000 items; ± = 95% item-bootstrap half-width |

## Results

**100M, 3 seeds.** Despace drop = perturbed − clean (pp); Δ = paired difference vs OnlineBPE of the same seed,
seed mean [95% item-bootstrap CI]. `*` means the CI excludes 0, and k/3 is the number of seeds with the same sign.

| Boundary rule | B/patch | HS+ARC-E context-only drop | Δ | Despace both (4 tasks) | Δ | S-NIAH | held-out BPB |
|---|---:|---:|---|---:|---|---:|---:|
| OnlineBPE (Llama 3, 128K) | 4.58 | −2.7 ± 0.6 | — | −3.7 ± 0.6 | — | 79.2 ± 2.5 | 1.1070 |
| boundary +1 | 4.58 | −2.8 ± 0.4 | −0.1 [−1.1, +0.9] | −4.5 ± 0.6 | −0.8 [−1.7, +0.1] | 84.0 ± 1.4 | 1.1185 |
| BPE vocab: Llama 3 32K / GPT-4o | 4.25–4.63 | −2.6 ± 0.6 | +0.1 [−0.7, +0.9] | −4.2 ± 0.3 | −0.5 [−1.2, +0.2] | 84.1 ± 0.9 | 1.1077 |
| non-BPE: Fixed Pattern / N-gram / LZW | 4.56–4.78 | −3.2 ± 0.4 | −0.5 [−1.5, +0.5] | −3.5 ± 0.4 | +0.2 [−0.6, +1.1] | 28.8 ± 2.4 | 1.157–1.160 |
| AUNet (whitespace) | 4.89 | −6.5 ± 1.0 | **−3.8 [−5.0, −2.5]* 3/3** | −5.2 ± 1.0 | −1.5 [−2.4, −0.5]* | 71.1 ± 2.9 | 1.1121 |
| AUNet + fixed cap 9 B | 4.54 | −6.0 ± 0.8 | **−3.3 [−4.5, −2.0]* 3/3** | −4.8 ± 0.3 | −1.1 [−2.0, −0.1]* | 71.4 ± 1.8 | 1.1117 |
| AUNet + regex cap 8 chars | 4.53 | −5.0 ± 0.5 | **−2.3 [−3.5, −1.1]* 3/3** | −5.4 ± 0.7 | −1.7 [−2.6, −0.7]* | 62.5 ± 1.3 | 1.1136 |

For the AUNet arms, "Despace both" is significant only in seed 779 when each seed is tested separately (1/3). The
three AUNet arms cannot be told apart on that metric. S-NIAH-3 (UUID) is 28.3 / 30.5 / 30.7 for AUNet /
cap 9 B / regex cap 8, against 57.8 for OnlineBPE.

**1B, inference-time cap** (paper AUNet checkpoint; Despace on 4 tasks; Δ by paired item bootstrap):

| Condition | B/patch | Clean | After despace (both) | Despace \|Δ\| | Δ \|Δ\| vs BPEByte | S-NIAH-3 |
|---|---:|---:|---:|---:|---|---:|
| AUNet 1B (paper) | 4.89 | 58.3 | 35.0 | 23.3 | +6.6 [+5.1, +8.0]* | 55.5 |
| BPEByte 1B (paper) | 4.64 | 58.8 | 42.1 | 16.7 | — | – |
| + fixed cap 10 B | 4.68 | 57.9 | 34.7 | 23.1 | +6.4 [+4.9, +7.7]* | 52.0 |
| + fixed cap 9 B | 4.55 | 57.1 | 34.9 | 22.2 | +5.5 [+4.0, +6.9]* | 51.9 |
| + regex cap 9 chars | 4.68 | 56.2 | 34.7 | 21.6 | +4.8 [+3.3, +6.4]* | 6.1 |
| + regex cap 8 chars | 4.53 | 54.5 | 34.2 | 20.3 | +3.5 [+2.0, +5.1]* | 4.4 |

- **|Δ| shrinks only because clean accuracy falls.** Accuracy after despacing stays at 34.2–35.0, and the gap
  to BPEByte (42.1) remains.
- **Re-evaluation check.** Re-evaluating the uncapped checkpoint through the patched tree reproduces the paper's
  per-item results exactly (0 flipped items).
- **Why S-NIAH-3 does not recover.** AUNet already cuts UUIDs into 2.37 B/patch with its digit/punctuation
  rule, so a length cap does not change UUID boundaries. The regex cap introduces boundaries inside UUIDs that
  training never produced.

**Cap 4 (`tab:aunet_capped`).** B/patch is clean / despaced. 100M: mean ± sd over three seeds, Despace on the full
HS / ARC-E / PIQA sets. 1B: ± is the 95% item-bootstrap half-width, protocol of the main robustness table.

| Parser | B/patch | Clean | Despaced | Δ | UUID |
|---|---:|---:|---:|---:|---:|
| *100M, trained with the rule* | | | | | |
| OnlineBPE | 4.57 / 3.68 | 41.8 ± 0.3 | 36.2 ± 0.2 | 5.6 ± 0.4 | 57.8 ± 2.7 |
| Fixed Pattern | 4.42 / 4.39 | 41.1 ± 0.1 | 36.2 ± 0.1 | 4.9 ± 0.1 | 20.7 ± 0.9 |
| N-gram vocab | 4.45 / 3.34 | 40.9 ± 0.2 | 36.2 ± 0.6 | 4.7 ± 0.4 | 15.4 ± 2.0 |
| AUNet | 4.84 / 18.95 | 43.1 ± 0.1 | 36.5 ± 1.0 | 6.5 ± 1.1 | 28.3 ± 0.9 |
| + fixed cap 9 B | 4.62 / 7.25 | 42.9 ± 0.2 | 36.4 ± 0.3 | 6.5 ± 0.3 | 30.5 ± 1.0 |
| + regex cap 8 chars | 4.53 / 6.17 | 43.2 ± 0.4 | 36.2 ± 0.2 | 7.0 ± 0.5 | 30.7 ± 1.3 |
| + fixed cap 4 B | 2.99 / 3.60 | 42.7 ± 0.3 | 36.4 ± 0.8 | 6.4 ± 1.1 | 32.5 ± 2.4 |
| + regex cap 4 chars | 3.32 / 3.53 | 42.7 ± 0.5 | 36.1 ± 0.2 | 6.6 ± 0.5 | 34.3 ± 1.8 |
| *1B, cap applied at inference* | | | | | |
| BPEByte | 4.63 / 3.71 | 58.8 ± 1.1 | 42.1 ± 1.1 | 16.7 ± 1.3 | 95.6 ± 1.3 |
| AUNet | 4.89 / 18.83 | 58.3 ± 1.1 | 35.0 ± 1.1 | 23.3 ± 1.4 | 55.5 ± 3.1 |
| + fixed cap 4 B | 2.99 / 3.60 | 49.8 ± 1.1 | 34.8 ± 1.0 | 15.0 ± 1.3 | 27.8 ± 2.8 |
| + regex cap 4 chars | 3.32 / 3.53 | 44.2 ± 1.1 | 34.8 ± 1.1 | 9.5 ± 1.3 | 0.2 ± 0.3 |

Per-seed values are in `results/despacefull_100m.json` and `results/cap_1b_main_def.json`. The B/patch values in
the first table of this section are measured on held-out DCLM text; those here are measured on the Despace inputs.
