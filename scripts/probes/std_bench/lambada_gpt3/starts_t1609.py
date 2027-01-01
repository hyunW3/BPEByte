"""patch_starts.py --model blt at both thresholds (same entropies): 1.3354 must reproduce starts_blt.json."""
import json, os, sys
# usage: starts_t1609.py <starts_blt.json of patch_starts.py --model blt> <out dir>   (BLT env, GPU)
REF, T, O = sys.argv[1], sys.argv[2], os.environ.get("LAMBADA_TMP", "/tmp/lambada_gpt3")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], "--tmp", O]
sys.path.insert(0, HERE)
import patch_starts as P
import measure_blt as MB, torch
X = P.texts()
patcher, thr0 = MB.load_patcher(torch.float32)
THR = {"blt": thr0, "blt_t1609": 1.6093749403933089}
res = {k: {"ids": X["ids"], "tgt_byte": X["tgt_byte"], "threshold": v, "std": [], "gpt3": []} for k, v in THR.items()}
for f in ("std", "gpt3"):
    for t in X[f]:
        ids = [MB.BOS] + [b + MB.OFFSET for b in t.encode()]
        ent = MB.entropies(patcher, [ids], 512)[0]
        for k, v in THR.items():
            res[k][f].append(MB.byte_starts(ent, len(ids) - 1, v))
ref = json.load(open(REF))
print("theta 1.34 reproduces starts_blt.json:", all(res["blt"][f] == ref[f] for f in ("std", "gpt3")))
for k in THR:
    json.dump(res[k], open(f"{T}/starts_{k}.json", "w"))
