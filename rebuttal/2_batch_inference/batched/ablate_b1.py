"""Why is the batched decoder at B=1 faster than the batch-1 paper decoder for the byte models?

Runs bench_batched.py (B=1, timing on) under the BD_* switches of batched_decode.py, then in the same
process times (CUDA events, 100 replays after 10 warm-up) the batched decoder's two graphs (K=0: local
step, K=1: trunk step) and the batch-1 paper decoder's two graphs (byte, patch).

  DK=0 python dk_run.py ablate_b1.py family=bpebyte   (+ BD_UP=paper etc. in the environment)
"""
import json, os, runpy, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
sys.argv = ["bench_batched.py", "B=1", "prompt_bytes=3839", "stride=8192", "steps=256", "n_batches=3"] + args
g = runpy.run_path(os.path.join(HERE, "bench_batched.py"), run_name="__main__")
FastBPEByte = g["FastBPEByte"]


def time_graph(gr, n=100):
    for _ in range(10):
        gr.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(n):
        gr.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


out = {"switches": {k: os.environ.get(k) for k in ("BD_UP", "BD_TRUNK_ATTN", "BD_LOCAL", "BD_FUSE", "DK")},
       "batched_ms_per_byte": g["res"]["timing"]["ms_per_byte_per_stream"],
       "batched_trunk_step_ms": g["res"]["timing"]["ms_trunk_step"],
       "batched_local_step_ms": g["res"]["timing"]["ms_local_step"]}
with torch.inference_mode():
    obj = g["obj"]
    obj.load([list(p) for p, _ in g["batches"][0]], g["prefill"])
    out["batched_graph_local_ms"] = time_graph(obj.graphs.graphs[0])
    out["batched_graph_trunk_ms"] = time_graph(obj.graphs.graphs[1])
    bs1 = FastBPEByte(g["gen"], g["pool"], mode="compile", trunk_compact=True, local_ring=True,
                      trunk_cap=g["TRUNK_CAP"], parser_factory=g["make_parser"])
    g["run_bs1"](g["batches"][0][0], bs1)          # captures the paper graphs
    p, _ = g["batches"][0][0]
    g["prefill"](p)
    bs1.load_from_prefill(list(p))
    out["paper_graph_byte_ms"] = time_graph(bs1.graphs.graphs["byte"])
    out["paper_graph_patch_ms"] = time_graph(bs1.graphs.graphs["patch"])
print("ABLATE " + json.dumps(out), flush=True)
if os.environ.get("OUT_ABL"):
    json.dump(out, open(os.environ["OUT_ABL"], "w"), indent=1)
