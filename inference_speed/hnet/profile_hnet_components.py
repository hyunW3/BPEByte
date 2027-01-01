"""H-Net (Cartesia released 1-stage / 2-stage XL) per-component latency breakdown.

Same inputs as bench_ext_hnet.py (paper protocol):
  prefill : 9 x 8192 B real DCLM, bf16, released forward. Two modes:
            mask   = what the paper timed (padded B x L, ChunkLayer pads every row to the max chunk count)
            packed = released varlen path (mask=None -> cu_seqlens, flash varlen, no padding)
            Components timed with CUDA events wrapped around each submodule (no extra syncs);
            kernel-level split (torch.profiler) by kernel family.
  decode  : bs1, BOS + 3839 B prompt, teacher-forced 256 steps x 3 prompts (+1 warmup), released step().
            (a) clean wall time per step, split by boundary / non-boundary step;
            (b) per-component wall time with a cuda sync around every component (launch + sync cost
                lands in the component that incurs it);
            (c) torch.profiler: kernels per step and GPU-busy time per step vs wall.

Run: HNET_REPO=/path/to/workspace/hnet $PY_HNET profile_hnet_components.py [models=hnet_1stage_XL] OUT=...
"""
import glob, json, os, statistics, sys, time
from collections import defaultdict

import torch
import torch.nn as nn

A = dict(a.split("=", 1) for a in sys.argv[1:])
REPO = os.environ.get("HNET_REPO", "/path/to/workspace/hnet")
sys.path.insert(0, REPO)
from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig
from hnet.models.mixer_seq import HNetForCausalLM
from hnet.models.hnet import HNet
from hnet.modules.isotropic import Isotropic
from hnet.modules.dc import RoutingModule, ChunkLayer, DeChunkLayer

TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
HUB = os.environ.get("HF_HUB_DIR", "/path/to/workspace/.cache/huggingface/hub")
NAMES = A.get("models", "hnet_1stage_XL,hnet_2stage_XL").split(",")
BSZ, SEQ = 9, 8192
WARM, ITERS = int(A.get("warmup", 8)), int(A.get("iters", 30))
PB, STEPS, NP = int(A.get("prompt_bytes", 3839)), int(A.get("steps", 256)), int(A.get("n_prompts", 3))
STRIDE = int(A.get("stride", 8192))
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()


def load(name):
    cfg = json.load(open(f"{REPO}/configs/{name}.json"))
    cfg["ssm_cfg"], cfg["attn_cfg"] = SSMConfig(**cfg["ssm_cfg"]), AttnConfig(**cfg["attn_cfg"])
    m = HNetForCausalLM(HNetConfig(**cfg), device="cuda", dtype=torch.bfloat16)
    wp = glob.glob(f"{HUB}/models--cartesia-ai--{name}/snapshots/*/{name}.pt")[0]
    m.load_state_dict(torch.load(wp, map_location="cuda", weights_only=False))
    return m.eval()


def component_modules(model):
    """Leaf components (non-overlapping): name -> module."""
    comps = {"embed": model.embeddings, "lm_head": model.lm_head}

    def walk(h, tag):
        if h.is_innermost:
            comps[f"{tag}main"] = h.main_network
            return
        comps[f"{tag}encoder"] = h.encoder
        comps[f"{tag}residual_proj"] = h.residual_proj
        comps[f"{tag}routing"] = h.routing_module
        comps[f"{tag}chunk"] = h.chunk_layer
        walk(h.main_network, f"{tag}s{h.main_network.stage_idx}.")
        comps[f"{tag}dechunk"] = h.dechunk_layer
        comps[f"{tag}decoder"] = h.decoder

    walk(model.backbone, "s0.")
    return comps


def params_of(m):
    return sum(p.numel() for p in m.parameters())


class Instr:
    """Wraps forward/step of each component. mode='event' (no sync) or 'sync' (sync + wall clock)."""

    def __init__(self, comps, mode):
        self.mode, self.on, self.rec = mode, False, defaultdict(list)
        self.orig = []
        for name, mod in comps.items():
            for meth in ("forward", "step"):
                if not hasattr(mod, meth) or (meth == "step" and isinstance(mod, (nn.Embedding, nn.Linear))):
                    continue
                f = getattr(mod, meth)
                self.orig.append((mod, meth, f))
                setattr(mod, meth, self._wrap(name, f))

    def _wrap(self, name, f):
        def g(*a, **k):
            if not self.on:
                return f(*a, **k)
            if self.mode == "event":
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record(); o = f(*a, **k); e.record()
                self.rec[name].append((s, e))
            else:
                torch.cuda.synchronize(); t = time.perf_counter()
                o = f(*a, **k)
                torch.cuda.synchronize()
                self.rec[name].append((time.perf_counter() - t) * 1e3)
            return o
        return g

    def remove(self):
        for mod, meth, f in self.orig:
            if meth in mod.__dict__:
                del mod.__dict__[meth]

    def totals(self):
        if self.mode == "event":
            return {k: sum(s.elapsed_time(e) for s, e in v) for k, v in self.rec.items()}
        return {k: sum(v) for k, v in self.rec.items()}


def kernel_family(n):
    n = n.lower()
    if "flash" in n or "fmha" in n:
        return "attention (flash)"
    if "chunk" in n and ("scan" in n or "state" in n or "cumsum" in n or "bmm" in n) or "ssd" in n or "selective" in n:
        return "mamba2 SSD scan"
    if "causal_conv1d" in n or "conv1d" in n:
        return "mamba2 causal conv1d"
    if "gemm" in n or "gemv" in n or "cutlass" in n or "sm80_xmma" in n or "ampere" in n and "gemm" in n or "matmul" in n:
        return "GEMM/GEMV"
    if "rms" in n or "layer_norm" in n or "layernorm" in n:
        return "norm (triton)"
    if "rotary" in n:
        return "rotary"
    if "sort" in n or "gather" in n or "scatter" in n or "index" in n or "nonzero" in n or "cumsum" in n or "masked" in n:
        return "index/sort/gather"
    if "memcpy" in n or "memset" in n:
        return "memcpy/memset"
    return "elementwise/other"


def kernel_table(prof, n_iter):
    fam = defaultdict(float); cnt = defaultdict(int); top = defaultdict(float)
    for ev in prof.events():
        if ev.device_type != torch.autograd.DeviceType.CUDA:
            continue
        t = ev.device_time / 1e3 if hasattr(ev, "device_time") else ev.cuda_time / 1e3
        fam[kernel_family(ev.name)] += t / n_iter
        cnt[kernel_family(ev.name)] += 1
        top[ev.name[:90]] += t / n_iter
    return ({k: round(v, 3) for k, v in sorted(fam.items(), key=lambda x: -x[1])},
            {k: round(v / n_iter, 2) for k, v in cnt.items()},
            [(k, round(v, 3)) for k, v in sorted(top.items(), key=lambda x: -x[1])[:15]])


out = {"gpu": torch.cuda.get_device_name(), "args": A}
for name in NAMES:
    model = load(name)
    comps = component_modules(model)
    d = {"params_M": {k: round(params_of(m) / 1e6, 2) for k, m in comps.items()}}
    rows = torch.tensor([list(big[i * SEQ:(i + 1) * SEQ]) for i in range(BSZ)], device="cuda")

    # ---------------- chunk statistics ----------------
    with torch.inference_mode():
        o = model(rows, mask=torch.ones_like(rows, dtype=torch.bool))
    stats = []
    for bp in o.bpred_output:
        nb = bp.boundary_mask.sum(-1).float()
        stats.append({"chunks_per_row_mean": nb.mean().item(), "chunks_per_row_max": nb.max().item(),
                      "in_len": bp.boundary_mask.shape[-1]})
    d["chunk_stats"] = stats
    print(f"[{name}] chunks/row per stage: {stats}", flush=True)
    del o

    # ---------------- prefill: total + component (events) ----------------
    if A.get("prefill", "1") == "1":
        modes = {"mask": dict(mask=torch.ones_like(rows, dtype=torch.bool)), "packed": dict(mask=None)}
        for mode, kw in modes.items():
            fn = lambda: model(rows, **kw)
            with torch.inference_mode():
                for _ in range(WARM):
                    fn()
                torch.cuda.synchronize()
                ts = []
                for _ in range(ITERS):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
                tot = statistics.mean(ts)
                ins = Instr(comps, "event"); ins.on = True
                ts2 = []
                for _ in range(ITERS):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); fn(); e.record(); torch.cuda.synchronize(); ts2.append(s.elapsed_time(e))
                comp = {k: v / ITERS for k, v in ins.totals().items()}
                ins.remove()
                comp["(unattributed)"] = statistics.mean(ts2) - sum(comp.values())
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for _ in range(5):
                        fn()
                    torch.cuda.synchronize()
            fam, _, top = kernel_table(prof, 5)
            d[f"prefill_{mode}"] = {"ms": tot, "ms_per_kib": tot / (BSZ * SEQ / 1024),
                                    "ms_instrumented": statistics.mean(ts2),
                                    "components_ms": {k: round(v, 2) for k, v in comp.items()},
                                    "kernel_family_ms": fam, "top_kernels_ms": top}
            print(f"[{name}] prefill[{mode}] {tot:.1f} ms ({tot / 72:.2f} ms/KiB)", flush=True)
            for k, v in comp.items():
                print(f"    {k:22s} {v:8.1f} ms  {100 * v / statistics.mean(ts2):5.1f}%", flush=True)
            print("    kernels:", fam, flush=True)
        torch.cuda.empty_cache()
    del rows

    # ---------------- decode ----------------
    def run_decode(instr=None, prof_steps=None):
        walls, bnd = [], []
        for k in range(NP + 1):
            seq = [254] + list(big[k * STRIDE:k * STRIDE + PB + STEPS])
            prompt = torch.tensor([seq[:PB + 1]], device="cuda")
            cache = model.allocate_inference_cache(1, PB + 1 + STEPS + 8, dtype=torch.bfloat16)
            with torch.inference_mode():
                model(prompt, mask=torch.ones_like(prompt, dtype=torch.bool), inference_params=cache)
                for i in range(STEPS):
                    tok = torch.tensor([[seq[PB + 1 + i]]], device="cuda")
                    if instr is not None:
                        instr.on = k > 0
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    o = model.step(tok, cache)
                    int(o.logits[0, -1].argmax())
                    if k > 0:
                        walls.append((time.perf_counter() - t0) * 1e3)
                        bnd.append(bool(o.bpred_output[0].boundary_mask.item()))
                    if instr is not None:
                        instr.on = False
        return walls, bnd

    walls, bnd = run_decode()
    wb = [w for w, b in zip(walls, bnd) if b]; wn = [w for w, b in zip(walls, bnd) if not b]
    dd = {"ms_per_byte": statistics.mean(walls), "boundary_rate": sum(bnd) / len(bnd),
          "boundary_step_ms": statistics.mean(wb), "nonboundary_step_ms": statistics.mean(wn),
          "boundary_step_median": statistics.median(wb), "nonboundary_step_median": statistics.median(wn)}
    print(f"[{name}] decode {dd['ms_per_byte']:.2f} ms/byte, boundary rate {dd['boundary_rate']:.3f}, "
          f"boundary step {dd['boundary_step_ms']:.2f} ms, non-boundary {dd['nonboundary_step_ms']:.2f} ms", flush=True)

    ins = Instr(comps, "sync")
    walls2, bnd2 = run_decode(instr=ins)
    ins.remove()
    n = len(walls2)
    dd["instrumented_ms_per_byte"] = statistics.mean(walls2)
    dd["components_ms_per_byte"] = {k: round(v / n, 3) for k, v in ins.totals().items()}
    # per-call means split for main network (only called on boundary steps)
    dd["calls_per_byte"] = {k: round(len(v) / n, 3) for k, v in ins.rec.items()}
    print(f"    instrumented {dd['instrumented_ms_per_byte']:.2f} ms/byte", flush=True)
    for k, v in dd["components_ms_per_byte"].items():
        print(f"    {k:22s} {v:7.3f} ms/byte  (calls/byte {dd['calls_per_byte'][k]})", flush=True)

    # kernels & GPU busy per step (profile prompt 1 only)
    seq = [254] + list(big[STRIDE:STRIDE + PB + STEPS])
    prompt = torch.tensor([seq[:PB + 1]], device="cuda")
    cache = model.allocate_inference_cache(1, PB + 1 + STEPS + 8, dtype=torch.bfloat16)
    with torch.inference_mode():
        model(prompt, mask=torch.ones_like(prompt, dtype=torch.bool), inference_params=cache)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA,
                                                torch.profiler.ProfilerActivity.CPU]) as prof:
            nb = 0
            for i in range(STEPS):
                tok = torch.tensor([[seq[PB + 1 + i]]], device="cuda")
                o = model.step(tok, cache)
                int(o.logits[0, -1].argmax())
                nb += int(o.bpred_output[0].boundary_mask.item())
            torch.cuda.synchronize()
    fam, cnt, top = kernel_table(prof, STEPS)
    dd["profile"] = {"gpu_busy_ms_per_byte": round(sum(fam.values()), 3),
                     "kernels_per_byte": round(sum(cnt.values()), 1),
                     "kernel_family_ms_per_byte": fam, "kernel_count_per_byte": cnt, "top_kernels": top,
                     "sync_ops_per_byte": round(sum(1 for ev in prof.events() if ev.name in (
                         "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync")) / STEPS, 1)}
    print(f"    GPU busy {dd['profile']['gpu_busy_ms_per_byte']} ms/byte, kernels/byte "
          f"{dd['profile']['kernels_per_byte']}, sync-ish ops/byte {dd['profile']['sync_ops_per_byte']}", flush=True)
    print("    kernels:", fam, flush=True)
    d["decode"] = dd
    out[name] = d
    del model, cache
    torch.cuda.empty_cache()
    if A.get("OUT"):
        json.dump(out, open(A["OUT"], "w"), indent=1)
