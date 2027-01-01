"""S-NIAH-1 2k/4k, BLT released patcher vs max_patch_length cap, per-item correctness (official bytelatent, bs=1)."""
import json, sys, os


def main():
    sys.path.insert(0, "/path/to/workspace/AUNet/scripts/probes/ext_ci")
    from run_ext import build_blt_official
    lm = build_blt_official(os.path.abspath("blt_weights"), 4096)
    recs = [r for r in map(json.loads, open(sys.argv[2])) if r["cell"] in ("sniah1/2048", "sniah1/4096")]
    out = {}
    for cap in [int(x) if x != "none" else None for x in sys.argv[1].split(",")]:
        lm.patcher.max_patch_length = cap
        got = lm.score_pairs([(r["prompt"], " " + r["values"][0]) for r in recs])
        per = {}
        for r, (_lp, g) in zip(recs, got):
            per.setdefault(r["cell"], []).append(int(g))
        out[str(cap)] = per
        print("max_patch_length", cap, {c: sum(v) / len(v) for c, v in per.items()}, flush=True)
    json.dump({"per_item": out}, open(sys.argv[3], "w"))


if __name__ == "__main__":
    main()
