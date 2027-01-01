"""AUNet (whitespace / word rule) arms on the SNAPSHOT code, for the parser-ablation seed study.

Run with S = the ablation root:  python gen_aunet_cfgs.py
  100M: aunet_snap_s777 / _s778 / _s779   (seed/model.seed/data.seed = 777/42/42, 778/43/43, 779/44/44)
Each config = the OnlineBPE config (configs/rg_snapshot_repro.yaml) with ONLY data.regex switched to the AUNet word rule of
lb_aunet_100M (word1: 1@1, no BPE tokenizer, offline, bt, before_root). The seed-777 AUNet in the
paper table (lb_aunet_100M) was trained on the 07-09 code; aunet_snap_s777 retrains it on the
snapshot code that every other arm uses. No word/patch cap (word_max_chars exists only in a tree patched by 3_AUNet_capped/patch_maxlen.py).
"""
import copy
import os

import yaml

S = "/path/to/workspace/ablation"
SUB = {777: 42, 778: 43, 779: 44}
AUNET_REGEX = {"strategy": {"word1": "1@1"}, "bpe_tokenizer_path": None, "bpe_online": False,
               "bpe_online_mode": "bt", "bpe_online_placement": "before_root"}

jobs = [(f"aunet_snap_s{s}", "rg_snapshot_repro", s) for s in (777, 778, 779)]
for run, src, seed in jobs:
    c = copy.deepcopy(yaml.safe_load(open(f"{S}/configs/{src}.yaml")))
    assert c["seed"] == 777 and c["model"]["seed"] == 42 and c["data"]["seed"] == 42, src
    c["name"] = f"svt_{run}"
    c["dump_dir"] = f"{S}/runs/{run}"
    c["checkpoint"]["path"] = f"{S}/runs/{run}/checkpoints"
    c["seed"], c["model"]["seed"], c["data"]["seed"] = seed, SUB[seed], SUB[seed]
    c["data"]["regex"]["strategy"] = {}          # replace, do not merge (drop bpe_br)
    c["data"]["regex"].update(copy.deepcopy(AUNET_REGEX))
    out = f"{S}/configs/{run}.yaml"
    if os.path.exists(out):
        assert yaml.safe_load(open(out)) == c, f"{out} exists and differs; refusing to overwrite"
        continue
    with open(out, "w") as f:
        yaml.safe_dump(c, f, sort_keys=False)
    print(run, "from", src, "seeds", seed, SUB[seed], "steps", c["steps"], "dims", c["model"]["dimensions"],
          "regex", c["data"]["regex"]["strategy"])
