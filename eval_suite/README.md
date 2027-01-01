# Byte-model evaluation suite (H-Net · BLT)

Scores external byte-level reference models on the **byte-identical prompts, tasks, and
perturbations** used for the matched trio (Llama / AU-Net / BPEByte), so their numbers
drop straight into the paper. The shared eval logic lives in `common/`; each model family
supplies only a thin harness (model forward) + throughput/param bench.

```
eval_suite/
├── paths.py            # single source of truth: AU-Net tasks/pairs/windows, repos, venvs
├── common/
│   ├── compat.py       # lm-eval 0.4.10 shims (TaskManager.load, tolerant task_index)
│   └── axes.py         # downstream · noise · typo · despace · formatted_string ·
│                       #   retrieval · cute · bpb   (each takes an LM harness)
├── hnet_eval/               # H-Net (cartesia-ai/hnet_{1,2}stage_XL)
│   ├── harness.py  bench.py  run.py  suite.sh
└── blt_eval/           # BLT (facebook/blt-1b)
    ├── harness.py  bench.py  run.py  suite.sh
```

## What each harness must expose
The shared axes call an `lm` object with:
- `loglikelihood` / `generate_until` — the lm-eval `LM` interface (downstream, robustness, CUTE);
- `score_pairs(list[(ctx, cont)]) -> list[(sum_logprob, is_greedy)]` where `is_greedy`
  is exact-match (formatted-string, NoLiMa/MK-NIAH retrieval, BPB);
- `.batch_size`.

## Environments (harnesses are venv-bound)
- **H-Net** — `paths.HNET_PYTHON` (conda `spacebyte`: torch + mamba-ssm + `hnet` package).
- **BLT** — `paths.BLT_PYTHON` (the BLT repo `.venv`: the flex/xformers torch build;
  export `BLT_SUPPRESS_ATTN_ERROR=1`).

Override any location with the env vars in `paths.py` (`AUNET_ROOT`, `HNET_REPO`, `BLT_REPO`, …).

## Run
Full suite (one model, one GPU) — reproduces every paper number for that model:
```bash
# H-Net (launch the two variants on different GPUs to parallelize)
bash hnet_eval/suite.sh hnet_2stage_XL 0 out/hnet_2stage_XL
bash hnet_eval/suite.sh hnet_1stage_XL 1 out/hnet_1stage_XL

# BLT
bash blt_eval/suite.sh <consolidated_ckpt_dir> <entropy_ckpt_dir> 0 out/blt_1b
```

A single axis:
```bash
$HNET_PY hnet_eval/run.py --model hnet_2stage_XL --axis despace --limit 500 --out out/despace.json
$BLT_PY  blt_eval/run.py  --ckpt_dir ... --entropy_ckpt_dir ... --axis cute --out out/cute.json
```

## Axes → paper
| axis | metric | paper location |
|------|--------|----------------|
| `downstream` (0/3/5-shot) | acc/acc_norm, 5-task avg | `tab:main_13b`, `tab:blt_downstream`, `tab:downstream_3shot` |
| `noise` `typo` `despace`   | \|ΔAcc\| vs clean        | `tab:main_13b` robustness block |
| `formatted_string`         | S-NIAH-3 UUID exact-match | `tab:main_13b` (Formatted-string) |
| `retrieval`                | NoLiMa literal/paraphrase | `tab:ext_retrieval` |
| `cute`                     | 14-subtask exact-match    | `tab:blt_probes` |
| `bpb`                      | bits/byte (OOD)           | `tab:main_13b` (reported "--") |
| `throughput` `params`      | forward bps · trunk size  | `tab:throughput_1b`, `tab:main_13b` G.Trans., `tab:hnet_params` |

PBP is `0.00` by construction for a byte model (the two prompt-cut conditions produce
identical bytes) and is not re-run.

## Reproduced results (1B scale, this suite)

All on byte-identical prompts to the matched trio (Llama / AU-Net / BPEByte). BPB on the
DCLM windows is out-of-distribution for these externals (different training corpus) and
enters the paper as "--"; MMLU is the full-test cloze form (§`app:protocol`).

**Performance** (downstream = 5-task avg; MMLU 0-shot):

| Model | 0-shot | 3-shot | 5-shot | MMLU | BPB (OOD) | Params (trunk) |
|---|---|---|---|---|---|---|
| H-Net 1-stage XL | 59.2 | 61.9 | 62.6 | 33.4 | 1.04 | 1.27B (24L d2048) |
| H-Net 2-stage XL | 61.7 | 63.3 | 64.1 | 33.8 | 1.03 | 1.60B (27L d2048) |
| BLT-1B           | 59.1 | 59.4 | 57.2 | 34.9 | 1.48 | 4.63B (1.28B, 25L) |

**Robustness / retrieval / character** (\|ΔAcc\| ↓; Formatted-string, NoLiMa, CUTE = acc ↑):

| Model | PBP | Noise | Typo | Despace | Fmt-str | NoLiMa lit/par | CUTE |
|---|---|---|---|---|---|---|---|
| H-Net 1-stage XL | 0.00 | 19.3 | 7.7 | 14.6 | 0.84 | 0.733 / 0.453 | 16.0 |
| H-Net 2-stage XL | 0.00 | 20.3 | 6.1 | 14.3 | 0.81 | 0.800 / **0.627** | 22.2 |
| BLT-1B           | 0.00 | 16.1 | 5.2 | 6.8  | 0.11 | 0.760 / 0.493 | 34.5 |

Reads: the two H-Net variants track their size — 1-stage (0.96× BPEByte) sits with the
trio, 2-stage (1.21×) tops downstream — with strong Formatted-string and a best-in-table
NoLiMa paraphrase (2-stage 0.627), but only mid-pack Noise/Despace. BLT is the most
tokenization-robust but collapses on exact-string recall. H-Net CUTE (n=500) is mid-pack (1s 16.0 / 2s 22.2), below BLT's 34.5.
