"""AU-Net patch-length cap arms (2026-11-25): RESOLVED config of the 100M AUNet run, only name/dump_dir/
checkpoint/regex change (as gen_svt_cfgs.py does for the ablation arms). The base was the resolved config of the
paper-table 100M AUNet; apart from name/dump_dir/checkpoint it is identical to
4_parser_ablation_100M_multiseed/configs/aunet_snap_s777.yaml, which is read here."""
import copy, os, yaml
S = "/path/to/workspace/ablation"
HERE = os.path.dirname(os.path.abspath(__file__))
base = yaml.safe_load(open(os.path.join(HERE, "..", "..", "4_parser_ablation_100M_multiseed", "configs", "aunet_snap_s777.yaml")))
ARMS = {
    "aunet_bcap9": {"max_patch_bytes": 9},     # fixed 9-byte split; 4.547 B/patch on held-out DCLM (~4.5 target)
    "aunet_wcap8": {"word_max_chars": 8},      # regex quantifier cap; 4.534 B/patch on held-out DCLM (~4.5 target)
    "aunet_wcap9": {"word_max_chars": 9},     # regex quantifier cap; 4.678 B/patch on held-out DCLM (BPEByte-matched)
    "aunet_bcap10": {"max_patch_bytes": 10},  # fixed 10-byte split; 4.684 B/patch on held-out DCLM
    "aunet_bcap4": {"max_patch_bytes": 4},    # fixed 4-byte split; 3.01 B/patch on held-out DCLM (matches OnlineBPE on despaced input)
    "aunet_wcap4": {"word_max_chars": 4},     # regex quantifier cap; 3.40 B/patch on held-out DCLM
}
for arm, rx in ARMS.items():
    c = copy.deepcopy(base)
    c["name"] = f"svt_{arm}_100M"
    c["dump_dir"] = f"{S}/runs/{arm}"
    c["checkpoint"]["path"] = f"{S}/runs/{arm}/checkpoints"
    c["data"]["regex"].update(rx)
    yaml.safe_dump(c, open(f"{S}/configs/{arm}.yaml", "w"), sort_keys=False)
    print(arm, c["data"]["regex"]["strategy"], rx)
