"""How much of H-Net's gap to optimized BPEByte is engineering (eager/padding) rather than architecture?

  prefill: 9 x 8192 B, released forward in mask (paper) / packed (varlen) mode, eager and with
           torch.compile on every SwiGLU MLP (main + byte stacks). The BPEByte number used compile.
  decode : bs1 cached step. Eager vs CUDA-graph replay of the byte-resolution Isotropic stacks
           (encoder.step / decoder.step, 4 Mamba2 layers each) and the main network's per-call
           eager wall vs GPU time.

Run: HNET_REPO=/path/to/workspace/hnet $PY_HNET hnet_opt_headroom.py [model=hnet_1stage_XL] [OUT=...]
"""
import glob, json, os, statistics, sys, time

import torch

A = dict(a.split("=", 1) for a in sys.argv[1:])
REPO = os.environ.get("HNET_REPO", "/path/to/workspace/hnet")
sys.path.insert(0, REPO)
from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig
from hnet.models.mixer_seq import HNetForCausalLM

TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
HUB = os.environ.get("HF_HUB_DIR", "/path/to/workspace/.cache/huggingface/hub")
NAME = A.get("model", "hnet_1stage_XL")
BSZ, SEQ, WARM, ITERS = 9, 8192, int(A.get("warmup", 8)), int(A.get("iters", 30))
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()

cfg = json.load(open(f"{REPO}/configs/{NAME}.json"))
cfg["ssm_cfg"], cfg["attn_cfg"] = SSMConfig(**cfg["ssm_cfg"]), AttnConfig(**cfg["attn_cfg"])
model = HNetForCausalLM(HNetConfig(**cfg), device="cuda", dtype=torch.bfloat16)
wp = glob.glob(f"{HUB}/models--cartesia-ai--{NAME}/snapshots/*/{NAME}.pt")[0]
model.load_state_dict(torch.load(wp, map_location="cuda", weights_only=False))
model.eval()
bb = model.backbone
out = {"gpu": torch.cuda.get_device_name(), "model": NAME}


def ev_time(fn, warm=WARM, iters=ITERS):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.mean(ts)


def all_blocks(h):
    if h.is_innermost:
        return list(h.main_network.layers)
    return list(h.encoder.layers) + list(h.decoder.layers) + all_blocks(h.main_network)


# ---------------- prefill ----------------
if A.get("prefill", "1") == "1":
    rows = torch.tensor([list(big[i * SEQ:(i + 1) * SEQ]) for i in range(BSZ)], device="cuda")
    mask = torch.ones_like(rows, dtype=torch.bool)
    pre = {}
    with torch.inference_mode():
        ref = model(rows, mask=mask).logits.float()
        for mode, kw in (("mask", dict(mask=mask)), ("packed", dict(mask=None))):
            pre[f"{mode}_eager"] = ev_time(lambda: model(rows, **kw))
            print(f"prefill {mode} eager: {pre[f'{mode}_eager']:.1f} ms", flush=True)
    for blk in all_blocks(bb):
        if blk.mlp is not None:
            blk.mlp.compile(dynamic=True)
    with torch.inference_mode():
        for mode, kw in (("mask", dict(mask=mask)), ("packed", dict(mask=None))):
            try:
                pre[f"{mode}_compile_mlp"] = ev_time(lambda: model(rows, **kw), warm=12)
                diff = (model(rows, **kw).logits.float() - ref).abs().max().item()
                pre[f"{mode}_compile_mlp_maxdiff"] = diff
                print(f"prefill {mode} compile(SwiGLU): {pre[f'{mode}_compile_mlp']:.1f} ms (max|dlogit| {diff:.3f})", flush=True)
            except Exception as ex:  # noqa
                pre[f"{mode}_compile_mlp"] = f"failed: {type(ex).__name__}: {str(ex)[:200]}"
                print(pre[f"{mode}_compile_mlp"], flush=True)
    for k in list(pre):
        if isinstance(pre[k], float) and "diff" not in k:
            pre[k + "_per_kib"] = pre[k] / 72
    out["prefill"] = pre
    del rows, mask, ref
    torch.cuda.empty_cache()

# ---------------- decode headroom ----------------
PB = 3839
seq = [254] + list(big[8192:8192 + PB + 256])
prompt = torch.tensor([seq[:PB + 1]], device="cuda")
cache = model.allocate_inference_cache(1, PB + 1 + 256 + 8, dtype=torch.bfloat16)
dec = {}
with torch.inference_mode():
    model(prompt, mask=torch.ones_like(prompt, dtype=torch.bool), inference_params=cache)
    for i in range(32):
        model.step(torch.tensor([[seq[PB + 1 + i]]], device="cuda"), cache)
    torch.cuda.synchronize()

    def wall(fn, n=200):
        for _ in range(10):
            fn()
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1e3 / n

    def gpu_ms(fn, n=20):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
        return sum((ev.device_time if hasattr(ev, "device_time") else ev.cuda_time) for ev in prof.events()
                   if ev.device_type == torch.autograd.DeviceType.CUDA) / 1e3 / n

    x_in = torch.randn(1, 1, bb.d_model, device="cuda", dtype=torch.bfloat16)
    for tag, iso, st in (("encoder", bb.encoder, cache.encoder_state), ("decoder", bb.decoder, cache.decoder_state)):
        f = lambda: iso.step(x_in, st)
        eager, gpu = wall(f), gpu_ms(f)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                f()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y = f()
        graph = wall(lambda: g.replay())
        dec[f"{tag}_step_eager_ms"], dec[f"{tag}_step_gpu_ms"], dec[f"{tag}_step_graph_ms"] = eager, gpu, graph
        print(f"decode {tag}.step (4 Mamba2): eager {eager:.3f} ms, GPU busy {gpu:.3f} ms, CUDA graph {graph:.3f} ms", flush=True)
        del g

    mnet, mst = bb.main_network, cache.main_network_state
    iso_st = mst.main_network_state if getattr(mst, "main_network_state", None) is not None else mst
    hm = torch.randn(1, 1, bb.d_model, device="cuda", dtype=torch.bfloat16)

    def main_step():
        o = mnet.step(hm, mst)
        iso_st.seqlen_offset -= 1  # keep the KV cache position fixed
        return o
    dec["main_step_eager_ms"], dec["main_step_gpu_ms"] = wall(main_step, n=100), gpu_ms(main_step)
    print(f"decode main.step: eager wall {dec['main_step_eager_ms']:.3f} ms, GPU busy {dec['main_step_gpu_ms']:.3f} ms", flush=True)
out["decode"] = dec
if A.get("OUT"):
    json.dump(out, open(A["OUT"], "w"), indent=1)
