"""BLT-1B (official facebookresearch/blt + released weights) per-component latency breakdown.

Same inputs/settings as ../scripts/bench_ext_blt.py (paper protocol, xformers 512-byte local windows,
per-row entropies, released threshold 1.335):
  prefill: 18 x 4096 B real DCLM, bf16, warmup 8 + 30. Components timed with CUDA events around the
           entropy model, the patcher, every helper the BLT forward calls (hash n-gram embeddings,
           patch ids, cross-attention masks, ...) and the local encoder / global Transformer / local decoder.
           Kernel families from torch.profiler.
  decode : the released (cacheless) path, bs1: per byte, entropy model + patcher + full forward over the
           prefix (BOS + 3839 B + i). Components with a cuda sync around each; GPU busy from the profiler.
  floor  : per-byte compute floor of a cached decoder, i.e. each network run on ONE new position
           (entropy model, local encoder, local decoder per byte; global Transformer per patch), timed
           eager and as a CUDA graph, without attention over a cache (window 512 / patch cache are small).
Run (bytelatent env):
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=<ext_ci>/extra_site:<ext_ci>/blt_official HF_HUB_OFFLINE=1 \
    /path/to/workspace/venvs/vllm011/bin/python profile_blt_components.py [OUT=...]
"""
import json, os, socket, statistics, sys, time
from collections import defaultdict

import torch

A = dict(a.split("=", 1) for a in sys.argv[1:])
W = A.get("weights", os.environ.get("BLT_WEIGHTS", "/path/to/workspace/AUNet/runs/ext_ci/blt_weights"))
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TH = float(A.get("threshold", 1.335442066192627))
BSZ, SEQ = 18, 4096
WARM, ITERS = int(A.get("warmup", 8)), int(A.get("iters", 30))
PB, STEPS, NP, STRIDE = 3839, int(A.get("steps", 32)), int(A.get("n_prompts", 2)), 8192

import bytelatent.model.blt as bltmod
from bytelatent.model.blt import ByteLatentTransformer
from bytelatent.transformer import LMTransformer
from bytelatent.data.patcher import PatcherArgs, entropy
from bytelatent.distributed import DistributedArgs

da = DistributedArgs(); da.configure_world()
if not torch.distributed.is_initialized():
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    torch.distributed.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    torch.cuda.set_device(0)
model = ByteLatentTransformer.from_pretrained(f"{W}/blt_1b", local_files_only=True).to("cuda", torch.bfloat16).eval()
ent = LMTransformer.from_pretrained(f"{W}/entropy", local_files_only=True).to("cuda", torch.bfloat16).eval()
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
a64 = lambda n: ((n + 63) // 64) * 64
a128 = lambda n: ((n + 127) // 128) * 128
patcher = PatcherArgs(threshold=TH, realtime_patching=False, patching_device="cuda").build()
patcher.entropy_model = ent


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def layers(m):
    return len(m.layers) if hasattr(m, "layers") else None


arch = {}
for name, m in (("entropy_model", ent), ("local_encoder", model.local_encoder),
                ("global_transformer", model.global_transformer), ("local_decoder", model.local_decoder)):
    arch[name] = {"params_M": round(nparams(m) / 1e6, 1), "layers": layers(m), "dim": getattr(m, "dim", None)}
arch["hash_embeddings_params_M"] = round(sum(nparams(e) for e in model.encoder_hash_tok_embedding) / 1e6, 1)
arch["cross_attn"] = {"encoder": model.cross_attn_encoder, "decoder": model.cross_attn_decoder,
                      "k": model.cross_attn_k, "flex": model.cross_attn_use_flex_attention}
print("arch", json.dumps(arch), flush=True)

# ---------------- instrumentation ----------------
REC, MODE, ON = defaultdict(list), ["event"], [False]


def timed(name, f):
    def g(*a, **k):
        if not ON[0]:
            return f(*a, **k)
        if MODE[0] == "event":
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); o = f(*a, **k); e.record(); REC[name].append((s, e))
        else:
            torch.cuda.synchronize(); t = time.perf_counter(); o = f(*a, **k); torch.cuda.synchronize()
            REC[name].append((time.perf_counter() - t) * 1e3)
        return o
    return g


for fn in ("get_blt_input", "patch_ids_from_lengths", "cross_attn_mask", "compute_hash_embeddings", "downsample",
           "decoder_patch_ids_from_lengths"):
    if hasattr(bltmod, fn):
        setattr(bltmod, fn, timed(fn, getattr(bltmod, fn)))
for name, m in (("local_encoder", model.local_encoder), ("global_transformer", model.global_transformer),
                ("local_decoder", model.local_decoder)):
    m.forward = timed(name, m.forward)
ent_fwd = timed("entropy_model", ent.forward); ent.forward = ent_fwd
patch_fn = timed("patcher.patch", patcher.patch); patcher.patch = patch_fn


def totals(n):
    if MODE[0] == "event":
        return {k: sum(s.elapsed_time(e) for s, e in v) / n for k, v in REC.items()}
    return {k: sum(v) / n for k, v in REC.items()}


@torch.inference_mode()
def patch(toks):
    e = entropy(ent(toks)).to(torch.float32)
    pl, _ = patcher.patch(toks, include_next_token=False, entropies=e)
    P = pl.shape[1]
    if a64(P) > P:
        pl = torch.cat([pl, pl.new_zeros(pl.shape[0], a64(P) - P)], dim=1)
    return pl


def fam(n):
    n = n.lower()
    if "flash" in n or "fmha" in n or "cutlass" in n and "attention" in n or "attention" in n:
        return "attention"
    if "gemm" in n or "gemv" in n or "sm80_xmma" in n or "ampere" in n or "cublas" in n or "matmul" in n:
        return "GEMM"
    if "embedding" in n or "index" in n or "gather" in n or "scatter" in n:
        return "embedding/index/gather"
    if "sort" in n or "cumsum" in n or "scan" in n or "nonzero" in n or "where" in n:
        return "sort/scan/nonzero"
    if "memcpy" in n or "memset" in n or "copy" in n:
        return "copy/memcpy"
    if "norm" in n:
        return "norm"
    return "elementwise/other"


def kernels(prof, n):
    f = defaultdict(float); top = defaultdict(float); cnt = 0
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA:
            t = (ev.device_time if hasattr(ev, "device_time") else ev.cuda_time) / 1e3 / n
            f[fam(ev.name)] += t; top[ev.name[:80]] += t; cnt += 1
    return ({k: round(v, 2) for k, v in sorted(f.items(), key=lambda x: -x[1])},
            [(k, round(v, 2)) for k, v in sorted(top.items(), key=lambda x: -x[1])[:12]], cnt / n)


out = {"gpu": torch.cuda.get_device_name(), "threshold": TH, "arch": arch}

# ---------------- prefill ----------------
rows = torch.tensor([[b + 4 for b in big[i * SEQ:(i + 1) * SEQ]] for i in range(BSZ)], device="cuda")
full = lambda: model(rows, patch_lengths=patch(rows))
with torch.inference_mode():
    pl = patch(rows)
    npatch = float((pl > 0).sum(1).float().mean())
    for _ in range(WARM):
        full()
    torch.cuda.synchronize()
    ts = []
    for _ in range(ITERS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); full(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    tot = statistics.mean(ts)
    REC.clear(); ON[0] = True; ts2 = []
    for _ in range(ITERS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); full(); e.record(); torch.cuda.synchronize(); ts2.append(s.elapsed_time(e))
    comp = totals(ITERS); ON[0] = False
    # patcher.patch includes nothing of the entropy model here (entropies are passed in)
    comp["(unattributed)"] = statistics.mean(ts2) - sum(comp.values())
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            full()
        torch.cuda.synchronize()
    kf, top, kc = kernels(prof, 3)
out["prefill"] = {"bytes_per_patch": SEQ / npatch, "patches_per_row": npatch, "total_ms": tot, "ms_per_kib": tot / 72,
                  "instrumented_ms": statistics.mean(ts2), "components_ms": {k: round(v, 2) for k, v in comp.items()},
                  "kernel_family_ms": kf, "top_kernels": top, "kernels_per_forward": kc}
print(f"[prefill] {SEQ / npatch:.2f} B/patch, total {tot:.1f} ms ({tot / 72:.2f} ms/KiB), instrumented {statistics.mean(ts2):.1f}", flush=True)
for k, v in comp.items():
    print(f"    {k:28s} {v:8.1f} ms  {100 * v / statistics.mean(ts2):5.1f}%", flush=True)
print("    kernels:", kf, flush=True)
print("    top:", top[:8], flush=True)
del rows
torch.cuda.empty_cache()

# ---------------- decode (released cacheless path) ----------------
MODE[0] = "sync"; REC.clear()
walls, ns = [], 0
with torch.inference_mode():
    for k in range(NP + 1):
        seq = [1] + [b + 4 for b in big[k * STRIDE:k * STRIDE + PB + STEPS]]
        toks = torch.tensor([seq], device="cuda")
        for i in range(STEPS):
            cur_len = 1 + PB + i
            cur = toks[:, :cur_len]
            if a128(cur_len) > cur_len:
                cur = torch.cat([cur, cur.new_full((1, a128(cur_len) - cur_len), 0)], dim=1)
            ON[0] = k > 0
            torch.cuda.synchronize(); t0 = time.perf_counter()
            int(model(cur, patch_lengths=patch(cur))[0, cur_len - 1].argmax())
            ON[0] = False
            if k > 0:
                walls.append((time.perf_counter() - t0) * 1e3); ns += 1
    comp = totals(ns)
    seq = [1] + [b + 4 for b in big[STRIDE:STRIDE + PB + 1]]
    cur = torch.tensor([seq + [0] * (a128(len(seq)) - len(seq))], device="cuda")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            int(model(cur, patch_lengths=patch(cur))[0, len(seq) - 1].argmax())
        torch.cuda.synchronize()
    kf, top, kc = kernels(prof, 5)
out["decode_nocache"] = {"ms_per_byte": statistics.mean(walls), "steps": ns,
                         "components_ms_per_byte": {k: round(v, 2) for k, v in comp.items()},
                         "gpu_busy_ms_per_byte": round(sum(kf.values()), 2), "kernel_family_ms": kf,
                         "kernels_per_byte": kc, "top_kernels": top}
print(f"[decode nocache] {statistics.mean(walls):.1f} ms/byte, GPU busy {sum(kf.values()):.1f} ms/byte, kernels/byte {kc:.0f}", flush=True)
for k, v in comp.items():
    print(f"    {k:28s} {v:8.2f} ms/byte", flush=True)
print("    kernels:", kf, flush=True)
if A.get("OUT"):
    json.dump(out, open(A["OUT"], "w"), indent=1)
