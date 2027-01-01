"""S-NIAH-1 with BLT's released patcher vs a max_patch_length cap (official bytelatent, bs=1).
Diagnostic: is BLT's S-NIAH-1 deficit caused by the very long entropy patches on the repetitive haystack?"""
import json, sys, os, statistics as st
from collections import defaultdict


def main():
    sys.path.insert(0, "/path/to/workspace/AUNet/scripts/probes/ext_ci")
    from run_ext import build_blt_official
    lm = build_blt_official(os.path.abspath("blt_weights"), 4096)
    recs = [json.loads(l) for l in open(sys.argv[2] if len(sys.argv) > 2 else "sniah1_pairs.jsonl")]
    out = {}
    for cap in [int(x) if x != "none" else None for x in sys.argv[1].split(",")]:
        lm.patcher.max_patch_length = cap
        got = lm.score_pairs([(r["prompt"], " " + r["values"][0]) for r in recs])
        per = defaultdict(list)
        for r, (_lp, g) in zip(recs, got):
            per[r["cell"]].append(int(g))
        out[str(cap)] = {c: st.mean(v) for c, v in sorted(per.items())}
        print("max_patch_length", cap, {c: round(v, 3) for c, v in out[str(cap)].items()}, flush=True)
    json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else "out/maxpatch_sniah1.json", "w"), indent=1)


if __name__ == "__main__":
    main()
