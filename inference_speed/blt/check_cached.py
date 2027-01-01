"""Correctness + speed of blt_cached.CachedBLT against the released cacheless path.

Reference per step = what generate_nocache computes: entropies of the whole prefix, patcher with
include_next_token=True semantics, full BLT forward, last logits. (As in bench_ext_blt.py the prefix is right-
padded with BOE to a multiple of 128 for the xformers/flex kernels; padding is to a128(len+1) so the boundary
of the next position is always decided, which equals include_next_token=True.)
Protocol: BOS + 3839 B prompt, teacher-forced 256 steps, prompts at stride 8192 of bpb_windows.jsonl.
"""
import json, os, socket, statistics, sys, time
import torch

A = dict(a.split("=", 1) for a in sys.argv[1:])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W = os.environ.get("BLT_WEIGHTS", "/path/to/workspace/AUNet/runs/ext_ci/blt_weights")
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TH = float(A.get("threshold", 1.335442066192627))
PB, STEPS, NP, STRIDE = 3839, int(A.get("steps", 256)), int(A.get("n_prompts", 3)), 8192
CHECK = int(A.get("check_prompts", 1))

from bytelatent.model.blt import ByteLatentTransformer
from bytelatent.transformer import LMTransformer
from bytelatent.data.patcher import PatcherArgs, entropy
from bytelatent.distributed import DistributedArgs
from blt_cached import CachedBLT
from blt_graph import GraphBLT
from blt_graph import CompiledGraphBLT
IMPL = {'eager': CachedBLT, 'graph': GraphBLT, 'compile_graph': CompiledGraphBLT}[A.get('impl', 'eager')]

da = DistributedArgs(); da.configure_world()
if not torch.distributed.is_initialized():
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    torch.distributed.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    torch.cuda.set_device(0)
model = ByteLatentTransformer.from_pretrained(f"{W}/blt_1b", local_files_only=True).to("cuda", torch.bfloat16).eval()
ent = LMTransformer.from_pretrained(f"{W}/entropy", local_files_only=True).to("cuda", torch.bfloat16).eval()
patcher = PatcherArgs(threshold=TH, realtime_patching=False, patching_device="cuda").build()
patcher.entropy_model = ent
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
a128 = lambda n: ((n + 127) // 128) * 128
a64 = lambda n: ((n + 63) // 64) * 64


@torch.inference_mode()
def reference(toks, cur_len):
    n = a128(cur_len + 1)
    cur = toks[:, :cur_len]
    cur = torch.cat([cur, cur.new_zeros(1, n - cur_len)], dim=1)
    e = entropy(ent(cur)).to(torch.float32)
    pl, _ = patcher.patch(cur, include_next_token=False, entropies=e)
    P = pl.shape[1]
    if a64(P) > P:
        pl = torch.cat([pl, pl.new_zeros(1, a64(P) - P)], dim=1)
    pid = torch.cumsum(pl[0], 0)
    nxt_boundary = bool((pid == cur_len).any())          # a patch ends right before position cur_len
    return model(cur, patch_lengths=pl)[0, cur_len - 1].float(), nxt_boundary


out = {"impl": A.get("impl", "eager"), "threshold": TH, "gpu": torch.cuda.get_device_name()}
# ---------------- correctness ----------------
chk = []
for k in range(1, 1 + CHECK):
    seq = [1] + [b + 4 for b in big[k * STRIDE:k * STRIDE + PB + STEPS]]
    toks = torch.tensor([seq], device="cuda")
    dec = IMPL(model, ent, patcher, TH)
    lg0 = dec.prefill(toks[:, :PB + 1]).float()[0]
    r0, _ = reference(toks, PB + 1)
    mx, ag, bag, diffs = (lg0 - r0).abs().max().item(), int(lg0.argmax() == r0.argmax()), 0, []
    for i in range(STEPS - 1):
        lg, b = dec.step(toks[:, PB + 1 + i:PB + 2 + i])
        r, rb = reference(toks, PB + 2 + i)
        d = (lg[0] - r).abs().max().item(); diffs.append(d)
        mx = max(mx, d); ag += int(lg[0].argmax() == r.argmax()); bag += int(b == rb)
    c = {"prompt": k, "max_abs_dlogit": mx, "median_abs_dlogit": statistics.median(diffs),
         "argmax_agree": ag / STEPS, "boundary_agree": bag / (STEPS - 1)}
    chk.append(c); print("[check]", c, flush=True)
out["check"] = chk
# ---------------- timing ----------------
walls, nb = [], 0
for k in range(NP + 1):
    seq = [1] + [b + 4 for b in big[k * STRIDE:k * STRIDE + PB + STEPS]]
    toks = torch.tensor([seq], device="cuda")
    dec = IMPL(model, ent, patcher, TH)
    dec.prefill(toks[:, :PB + 1])
    torch.cuda.synchronize()
    for i in range(STEPS):
        t0 = time.perf_counter()
        lg, b = dec.step(toks[:, PB + 1 + i:PB + 2 + i])
        int(lg.argmax())
        if k > 0:
            walls.append((time.perf_counter() - t0) * 1e3); nb += int(b)
out["decode_cached_" + A.get("impl", "eager")] = {"ms_per_byte": statistics.mean(walls), "median_ms": statistics.median(walls),
                              "boundary_rate": nb / len(walls), "steps": len(walls)}
print("[decode cached " + A.get("impl", "eager") + "]", out["decode_cached_" + A.get("impl", "eager")], flush=True)
if A.get("OUT"):
    json.dump(out, open(A["OUT"], "w"), indent=1)
