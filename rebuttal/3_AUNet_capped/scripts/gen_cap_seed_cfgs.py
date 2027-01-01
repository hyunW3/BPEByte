"""Seed replicates of the AUNet cap arms (caps 9 B / 8 chars and 4 B / 4 chars), same rule as gen_seed_cfgs.py of the multi-seed session:
s778 = seed/model.seed/data.seed 778/43/43, s779 = 779/44/44 (seed 777 = the existing arm, 777/42/42 = aunet_snap_s777)."""
import yaml
S = "/path/to/workspace/ablation"
for arm in ("aunet_bcap9", "aunet_wcap8", "aunet_bcap4", "aunet_wcap4"):
    base = yaml.safe_load(open(f"{S}/configs/{arm}.yaml"))
    for s, ms in ((778, 43), (779, 44)):
        c = yaml.safe_load(yaml.safe_dump(base)); n = f"{arm}_s{s}"
        c["name"] = f"svt_{n}_100M"; c["dump_dir"] = f"{S}/runs/{n}"; c["checkpoint"]["path"] = f"{S}/runs/{n}/checkpoints"
        c["seed"] = s; c["model"]["seed"] = ms; c["data"]["seed"] = ms
        yaml.safe_dump(c, open(f"{S}/configs/{n}.yaml", "w"), sort_keys=False); print(n, c["seed"], c["model"]["seed"], c["data"]["seed"])
