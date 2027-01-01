#!/usr/bin/env python3
"""Score S-NIAH items (dump_items.py output) with one model: is_greedy exact match.

For each item the model is teacher-forced on prompt + answer (answer = " " + value) and the item is
correct iff every answer token is the argmax prediction (lm-eval `is_greedy`, as for LAMBADA) --
the same decision as greedy decoding reproducing the value verbatim. One forward pass per item.
Essential copy of analysis/sniah_repetitive/scripts/score_items.py (gen items only).

Families and environments (see ../README.md, "Models and environments"):
  llama | aunet | bpebyte   lingua venv (PYTHONPATH=lingua): fflm build_generator + EvalHarnessLM
  blt                       bytelatent env: run_ext.build_blt_official (official xformers, 512 B windows,
                            batch 1, max 4096 B -- longer inputs are left-truncated silently)
  hnet                      H-Net env: run_ext.build_hnet_lm (max_len 8192)

  python score_items.py --family bpebyte --items items.jsonl --out scored/bpebyte.jsonl
"""
import argparse, json, os, sys, time
from pathlib import Path

L = Path(os.environ.get("AUNET_ROOT", "/path/to/workspace/AUNet"))
CKPT = {"llama": "main/main/1.3B/llama_1.8B_paper/checkpoints/0000060000/consolidated",
        "aunet": "main/main/1.3B/aunet2_1.3B/checkpoints/0000180000/consolidated",
        "bpebyte": "main/main/1.3B/bpebyte_br_greedy_root_1.3B/checkpoints/0000180000/consolidated"}


class Req:                         # minimal lm-eval Instance stand-in: .args = (context, continuation)
    def __init__(self, ctx, cont):
        self.args = (ctx, cont)


def build(a):
    if a.family in CKPT:
        sys.path.insert(0, str(L / "lingua"))
        sys.path.insert(0, str(L / "scripts/fflm"))
        from fflm_probe import build_generator, DEFAULT_TOK
        fam = "subword" if a.family == "llama" else "aunet"
        ckpt = a.ckpt or str(L / CKPT[a.family])
        gen, _ = build_generator(fam, ckpt, DEFAULT_TOK, 8192)
        if fam == "subword":
            from apps.main.eval import EvalHarnessLM
        else:
            from apps.aunet.eval import EvalHarnessLM
        return EvalHarnessLM(gen)
    sys.path.insert(0, os.environ.get("RUN_EXT_DIR", str(L / "scripts/probes/ext_ci")))
    import run_ext
    if a.family == "blt":
        return run_ext.build_blt_official(a.blt_weights, 4096, a.threshold)
    return run_ext.build_hnet_lm(batch_size=8, max_len=8192)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["llama", "aunet", "bpebyte", "blt", "hnet"], required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None, help="override consolidated ckpt dir (llama/aunet/bpebyte)")
    ap.add_argument("--blt_weights", default=os.environ.get("BLT_WEIGHTS", os.path.expanduser("~/blt_weights")))
    ap.add_argument("--threshold", type=float, default=1.335442066192627,
                    help="BLT entropy threshold: released 1.3354 or compression-matched 1.6093749403933089")
    ap.add_argument("--chunk", type=int, default=2000, help="requests per loglikelihood call")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items)]
    lm = build(a)
    reqs = [Req(it["prompt"], it.get("answer", " " + it["value"])) for it in items]
    t0, res = time.time(), []
    for s in range(0, len(reqs), a.chunk):
        res.extend(lm.loglikelihood(reqs[s:s + a.chunk]))        # [(sum loglik, is_greedy), ...]
        print(f"  {min(s + a.chunk, len(reqs))}/{len(reqs)}  {time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for it, (ll, greedy) in zip(items, res):
            rec = {k: it.get(k) for k in ("task", "cond", "length", "depth", "key")}
            rec.update(exact=int(bool(greedy)), loglik=float(ll), family=a.family)
            f.write(json.dumps(rec) + "\n")
    print("wrote", a.out, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
