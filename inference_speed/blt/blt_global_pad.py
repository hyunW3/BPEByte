"""BLT-1B global Transformer: padded rows (18 x 1984, what the released batched forward runs on the
prefill text) vs rows at the mean patch count (18 x 1125, a proxy for packing the real patches without
padding: same linear work as packing, attention per row). Eager and with torch.compile per block.
Run as blt_headroom.py."""
import os, socket, statistics, sys, json
import torch
A = dict(a.split("=", 1) for a in sys.argv[1:])
W = os.environ.get("BLT_WEIGHTS", "/path/to/workspace/AUNet/runs/ext_ci/blt_weights")
from bytelatent.model.blt import ByteLatentTransformer
from bytelatent.distributed import DistributedArgs
da = DistributedArgs(); da.configure_world()
if not torch.distributed.is_initialized():
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    torch.distributed.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    torch.cuda.set_device(0)
g = ByteLatentTransformer.from_pretrained(f"{W}/blt_1b", local_files_only=True).to("cuda", torch.bfloat16).eval().global_transformer


def t(L, warm=8, it=20):
    h = torch.randn(18, L, g.dim, device="cuda", dtype=torch.bfloat16); tok = torch.zeros(18, L, dtype=torch.long, device="cuda")
    f = lambda: g(embeds=h, tokens=tok)
    for _ in range(warm):
        f()
    torch.cuda.synchronize(); ts = []
    for _ in range(it):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); f(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.mean(ts)


out = {}
with torch.inference_mode():
    out["eager_padded_1984"], out["eager_mean_1125"] = t(1984), t(1125)
for b in g.layers:
    b.compile(dynamic=True)
with torch.inference_mode():
    out["compile_padded_1984"], out["compile_mean_1125"] = t(1984, warm=12), t(1125, warm=12)
print(json.dumps({k: round(v, 1) for k, v in out.items()}))
if A.get("OUT"):
    json.dump(out, open(A["OUT"], "w"), indent=1)
