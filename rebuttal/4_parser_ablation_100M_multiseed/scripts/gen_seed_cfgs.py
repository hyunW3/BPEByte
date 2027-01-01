"""Seed replicates of the 100M parser ablation (tab:parser_ablation_100m).

Run with S = the ablation root (configs/, runs/, tokenizer_extra/):  python gen_seed_cfgs.py
Reads configs/<arm>.yaml (the exact seed-777 configs) and writes configs/<arm>_s<seed>.yaml.

What a "seed" changes (snapshot code, apps/aunet/train.py):
  * model.seed -> torch.manual_seed before model.init_weights()  (weight init)
  * data.seed  -> data-order / shuffling RNG                     (data order)
  * seed       -> torch.manual_seed before model build (no effect on init by itself)
The seed-777 runs use seed 777 / model.seed 42 / data.seed 42. All three are changed together, and
within one replicate every arm shares the same init seed and data order (paired across arms).
Nothing else changes: name, dump_dir and checkpoint.path follow the new run folder.
"""
import copy
import os

import yaml

S = "/path/to/workspace/ablation"
SEEDS = {778: 43, 779: 44}        # top-level seed -> model.seed = data.seed
ARMS = [  # tier 1 = arms of tab:parser_ablation_100m; tier 2 = appendix-only arms
    "rg_snapshot_repro", "rg_off1", "rg_off2", "stride4p57",
    "rg_llama3_V32k", "rg_o200k", "rg_randtrie_mcr", "rg_lzw",
    "rg_qwen2", "rg_gpt2", "rg_lz78", "stride4", "stride5",
]


def base_cfg(arm):
    if arm == "rg_o200k":
        # the seed-777 o200k run was trained on another node (different absolute paths); its config
        # equals rg_snapshot_repro except for the vocabulary, so derive it from that baseline
        c = yaml.safe_load(open(f"{S}/configs/rg_snapshot_repro.yaml"))
        c["data"]["regex"]["bpe_tokenizer_path"] = f"{S}/tokenizer_extra/o200k/o200k_base.tiktoken"
        return c
    return yaml.safe_load(open(f"{S}/configs/{arm}.yaml"))


for arm in ARMS:
    for seed, sub in SEEDS.items():
        c = copy.deepcopy(base_cfg(arm))
        assert c["seed"] == 777 and c["model"]["seed"] == 42 and c["data"]["seed"] == 42, arm
        run = f"{arm}_s{seed}"
        c["name"] = f"svt_{run}_100M"
        c["dump_dir"] = f"{S}/runs/{run}"
        c["checkpoint"]["path"] = f"{S}/runs/{run}/checkpoints"
        c["seed"] = seed
        c["model"]["seed"] = sub
        c["data"]["seed"] = sub
        out = f"{S}/configs/{run}.yaml"
        if os.path.exists(out):
            old = yaml.safe_load(open(out))
            assert old == c, f"{out} exists and differs; refusing to overwrite"
            continue
        with open(out, "w") as f:
            yaml.safe_dump(c, f, sort_keys=False)
        print(run, c["data"]["regex"]["strategy"], c["data"]["regex"]["bpe_tokenizer_path"],
              c["data"]["regex"]["bpe_online_placement"], "seeds", seed, sub, sub)
