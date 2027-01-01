"""BLT-1B prefill with the official code unchanged: (1) torch.compile per Transformer block of the global
Transformer, local encoder/decoder and the entropy model, (2) less padding of the global
sequence by running the 18 rows in buckets of similar patch count (rows sorted by patch count after the
entropy model runs once on all 18 rows). Each row's computation is unchanged; logits are checked per row
against the paper path (eager, one batch of 18).
Timing (CUDA events, warmup 8 + 30) covers entropy model + patcher + all bucket forwards, as the paper does.
Run: CUDA_VISIBLE_DEVICES=2 PYTHONPATH=<ext_ci>/extra_site:<ext_ci>/blt_official HF_HUB_OFFLINE=1 \
     /path/to/workspace/venvs/vllm011/bin/python blt_prefill_opt.py [modes=...] [OUT=...]
"""
import json, os, socket, statistics, sys

import torch

A = dict(a.split("=", 1) for a in sys.argv[1:])
W = A.get("weights", os.environ.get("BLT_WEIGHTS", "/path/to/workspace/AUNet/runs/ext_ci/blt_weights"))
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TH = float(A.get("threshold", 1.335442066192627))
BSZ, SEQ, WARM, ITERS = 18, 4096, int(A.get("warmup", 8)), int(A.get("iters", 30))
BUCKETS = [x if x == "auto" else int(x) for x in A.get("buckets", "18,9,6,3,2,1,auto").split(",")]
SLACK = float(A.get("slack", 1.10))  # auto: new bucket once a row has > SLACK x the bucket's first patch count
COMPILE = A.get("compile", "both")  # eager | compile | both

from bytelatent.model.blt import ByteLatentTransformer
from bytelatent.transformer import LMTransformer
from bytelatent.data.patcher import PatcherArgs, entropy
from bytelatent.distributed import DistributedArgs

da = DistributedArgs(); da.configure_world()
if not torch.distributed.is_initialized():
    import socket as _s
    with _s.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    torch.distributed.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    torch.cuda.set_device(0)
model = ByteLatentTransformer.from_pretrained(f"{W}/blt_1b", local_files_only=True).to("cuda", torch.bfloat16).eval()
ent = LMTransformer.from_pretrained(f"{W}/entropy", local_files_only=True).to("cuda", torch.bfloat16).eval()
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
a64 = lambda n: ((n + 63) // 64) * 64
patcher = PatcherArgs(threshold=TH, realtime_patching=False, patching_device="cuda").build()
patcher.entropy_model = ent
rows = torch.tensor([[b + 4 for b in big[i * SEQ:(i + 1) * SEQ]] for i in range(BSZ)], device="cuda")


def pad64(pl):
    P = int((pl > 0).sum(1).max())
    pl = pl[:, :P]
    return torch.cat([pl, pl.new_zeros(pl.shape[0], a64(P) - P)], dim=1) if a64(P) > P else pl


@torch.inference_mode()
def prefill(bucket, keep=False):
    e = entropy(ent(rows)).to(torch.float32)
    pl, _ = patcher.patch(rows, include_next_token=False, entropies=e)
    if bucket != "auto" and bucket >= BSZ:
        o = model(rows, patch_lengths=pad64(pl))
        return o if keep else None
    n = (pl > 0).sum(1)
    order = torch.argsort(n).tolist()  # one host read, like the paper path's own syncs
    if bucket == "auto":
        nl = n.tolist(); groups, cur = [], []
        for r in order:
            if cur and nl[r] > SLACK * nl[cur[0]]:
                groups.append(cur); cur = []
            cur.append(r)
        groups.append(cur)
    else:
        groups = [order[s:s + bucket] for s in range(0, BSZ, bucket)]
    outs = {}
    for idx in groups:
        o = model(rows[idx], patch_lengths=pad64(pl[idx]))
        if keep:
            for j, r in enumerate(idx):
                outs[r] = o[j]
    return torch.stack([outs[r] for r in range(BSZ)]) if keep else None


def ev_time(fn, warm=WARM):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(ITERS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.mean(ts), ts


with torch.inference_mode():
    ref = prefill(BSZ, keep=True).float()
    e = entropy(ent(rows)).to(torch.float32)
    pl, _ = patcher.patch(rows, include_next_token=False, entropies=e)
    cnt = (pl > 0).sum(1).tolist()
out = {"gpu": torch.cuda.get_device_name(), "threshold": TH, "patches_per_row": cnt, "results": {}}
print("patches/row", sorted(cnt), flush=True)


def run(tag):
    for b in BUCKETS:
        with torch.inference_mode():
            t, ts = ev_time(lambda: prefill(b), warm=WARM + (6 if tag == "compile" else 0))
            o = prefill(b, keep=True).float()
        d = {"ms": t, "ms_per_kib": t / 72, "iters": ts, "max_abs_vs_paper": (o - ref).abs().max().item(),
             "argmax_agree_vs_paper": (o.argmax(-1) == ref.argmax(-1)).float().mean().item()}
        out["results"][f"{tag}_bucket{b}"] = d
        print(f"[{tag} bucket={b!s:>4}] {t:7.1f} ms  {t / 72:5.2f} ms/KiB  max|d| {d['max_abs_vs_paper']:.3f}  "
              f"argmax {d['argmax_agree_vs_paper']:.4f}", flush=True)


if COMPILE in ("eager", "both"):
    run("eager")
if COMPILE in ("compile", "both"):
    import torch._dynamo
    torch._dynamo.config.recompile_limit = 256
    torch._dynamo.config.cache_size_limit = 256
    for m in (ent, model.global_transformer, model.local_encoder, model.local_decoder):
        for blk in m.layers:
            blk.compile(dynamic=True)
    run("compile")
if A.get("OUT"):
    json.dump(out, open(A["OUT"], "w"), indent=1)
