"""H-Net 1-stage XL with the same kind of engineering BPEByte got in the paper (released weights, same math).

prefill (9 x 8192 B real DCLM, warmup 8 + 30, CUDA events):
  mask_eager      released forward, mask=ones (paper number; ChunkLayer pads every row to the max chunk count)
  packed_eager    released forward, mask=None (released varlen path, no padding)
  packed_compile  + torch.compile on every main-Transformer Block (MHA + SwiGLU; flash/Triton kernels stay opaque).
                  Mamba2 blocks are left eager: dynamo fails inside mamba_ssm's Triton SSD path.
decode (bs1, BOS + 3839 B prompt, teacher-forced 256 steps x 3 prompts + 1 warmup, wall per step incl. syncs):
  released        model.step() (paper number)
  graph           3 CUDA graphs per step, released modules unchanged:
                    A  = embed -> encoder.step (Mamba2 x4) -> residual_proj -> routing.step
                    host reads the boundary bit (sync 1)
                    B1 = main.step (Transformer x24, KV cache position as a tensor: lengths_per_sample)
                         -> dechunk -> residual -> decoder.step -> lm_head -> argmax       (boundary byte)
                    B0 = dechunk (EMA carry) -> residual -> decoder.step -> lm_head -> argmax (other bytes)
                    host reads argmax (sync 2)
                  boolean-mask indexing of ChunkLayer.step / DeChunkLayer.step is replaced by the
                  branch-specific equivalent (same arithmetic), which is what makes capture possible.
  Correctness: per-step logits of graph vs released step (max|d|, argmax agreement, boundary agreement).

Run: CUDA_VISIBLE_DEVICES=0 HNET_REPO=/path/to/workspace/hnet $PY_HNET hnet_fast.py [OUT=...] [prefill=1] [decode=1]
"""
import dataclasses, glob, json, os, statistics, sys, time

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
PB, STEPS, NP, STRIDE = 3839, int(A.get("steps", 256)), int(A.get("n_prompts", 3)), 8192
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()

cfg = json.load(open(f"{REPO}/configs/{NAME}.json"))
assert len(cfg["arch_layout"]) == 3 and len(cfg["arch_layout"][1]) == 1, "graph decode written for 1-stage"
cfg["ssm_cfg"], cfg["attn_cfg"] = SSMConfig(**cfg["ssm_cfg"]), AttnConfig(**cfg["attn_cfg"])
model = HNetForCausalLM(HNetConfig(**cfg), device="cuda", dtype=torch.bfloat16)
wp = glob.glob(f"{HUB}/models--cartesia-ai--{NAME}/snapshots/*/{NAME}.pt")[0]
model.load_state_dict(torch.load(wp, map_location="cuda", weights_only=False))
model.eval()
bb = model.backbone
out = {"gpu": torch.cuda.get_device_name(), "model": NAME, "host": os.uname().nodename}


def dump():
    if A.get("OUT"):
        json.dump(out, open(A["OUT"], "w"), indent=1)


def ev_time(fn, warm=WARM, iters=ITERS):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.mean(ts)


# ============================== decode ==============================
def tensors_of(o, acc):
    if isinstance(o, torch.Tensor):
        acc.append(o)
    elif dataclasses.is_dataclass(o):
        for f in dataclasses.fields(o):
            tensors_of(getattr(o, f.name), acc)
    elif isinstance(o, dict):
        for v in o.values():
            tensors_of(v, acc)
    elif isinstance(o, (list, tuple)):
        for v in o:
            tensors_of(v, acc)
    return acc


def prefill_cache(seq):
    prompt = torch.tensor([seq[:PB + 1]], device="cuda")
    cache = model.allocate_inference_cache(1, PB + 1 + STEPS + 8, dtype=torch.bfloat16)
    model(prompt, mask=torch.ones_like(prompt, dtype=torch.bool), inference_params=cache)
    return cache


class GraphStep:
    def __init__(self, cache):
        self.c = cache
        self.mp = cache.main_network_state.main_network_state  # IsotropicInferenceParams of the main Transformer
        self.mp.lengths_per_sample = torch.full((1,), self.mp.seqlen_offset, dtype=torch.int32, device="cuda")
        self.last = cache.dechunk_state.last_value
        self.tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        snap = [(t, t.clone()) for t in tensors_of(cache, [])]
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):  # warm up (Triton autotune, allocator) outside capture
            for _ in range(2):
                o = self._a(); self._b(True, *o); self._b(False, *o)
        torch.cuda.current_stream().wait_stream(s)
        self.pool = torch.cuda.graph_pool_handle()
        self.ga = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.ga, pool=self.pool):
            self.a_out = self._a()
        self.gb = {}
        self.b_out = {}
        for b in (True, False):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self.b_out[b] = self._b(b, *self.a_out)
            self.gb[b] = g
        for t, v in snap:  # undo the state the warm-up/capture runs wrote
            t.copy_(v)
        torch.cuda.synchronize()

    def _a(self):
        h = model.embeddings(self.tok)
        h = bb.encoder.step(h, self.c.encoder_state)
        res = bb.residual_proj(h.to(dtype=bb.residual_proj.weight.dtype))
        bp = bb.routing_module.step(h, self.c.routing_module_state)
        return h, res, bp.boundary_prob, bp.boundary_mask

    def _b(self, boundary, h, res, bprob, bmask):
        if boundary:  # ChunkLayer.step == identity for bs1 boundary; DeChunkLayer.step with p = boundary prob
            hi, _ = bb.main_network.step(h, self.c.main_network_state)
            self.mp.lengths_per_sample.add_(1)
            p = bprob[:, -1].clamp(min=1e-4, max=1 - 1e-4).to(hi.dtype)
            result = p * hi.squeeze(1) + (1 - p) * self.last
        else:         # p = 0, current = 0  ->  result = last
            p = torch.zeros(1, device="cuda", dtype=self.last.dtype)
            result = p * torch.zeros_like(self.last) + (1 - p) * self.last
        self.last.copy_(result)
        hs = result.unsqueeze(1)
        sel = bprob.max(dim=-1).values.unsqueeze(-1)
        hs = bb.residual_func(hs.to(dtype=res.dtype), res, sel).to(hs.dtype)
        hs = bb.decoder.step(hs, self.c.decoder_state)
        logits = model.lm_head(hs)
        return logits, logits[0, -1].argmax()

    def step(self, tok_dev):
        self.tok.copy_(tok_dev)
        self.ga.replay()
        b = bool(self.a_out[3].item())
        self.gb[b].replay()
        return self.b_out[b], b


if A.get("decode", "1") == "1":
    dec = {}
    with torch.inference_mode():
        # ---- correctness on prompt 1 ----
        seq = [254] + list(big[STRIDE:STRIDE + PB + STEPS])
        toks = torch.tensor(seq, device="cuda")
        cache = prefill_cache(seq)
        ref, rb = [], []
        for i in range(STEPS):
            o = model.step(toks[PB + 1 + i].view(1, 1), cache)
            ref.append(o.logits[0, -1].float().clone()); rb.append(bool(o.bpred_output[0].boundary_mask.item()))
        del cache
        cache = prefill_cache(seq)
        gs = GraphStep(cache)
        mx, agree, bagree = 0.0, 0, 0
        for i in range(STEPS):
            (lg, am), b = gs.step(toks[PB + 1 + i].view(1, 1))
            lg = lg[0, -1].float()
            mx = max(mx, (lg - ref[i]).abs().max().item())
            agree += int(lg.argmax().item() == ref[i].argmax().item()); bagree += int(b == rb[i])
        dec["check"] = {"max_abs_dlogit": mx, "argmax_agree": agree / STEPS, "boundary_agree": bagree / STEPS}
        print(f"[check] graph vs released step: max|dlogit| {mx:.4f}, argmax agree {agree / STEPS:.4f}, "
              f"boundary agree {bagree / STEPS:.4f}", flush=True)
        del gs, cache
        torch.cuda.empty_cache()

        # ---- timing ----
        for mode in ("released", "graph"):
            walls, bnd = [], []
            for k in range(NP + 1):
                seq = [254] + list(big[k * STRIDE:k * STRIDE + PB + STEPS])
                toks = torch.tensor(seq, device="cuda")
                cache = prefill_cache(seq)
                gs = GraphStep(cache) if mode == "graph" else None
                torch.cuda.synchronize()
                for i in range(STEPS):
                    t = toks[PB + 1 + i].view(1, 1)
                    t0 = time.perf_counter()
                    if gs is None:
                        o = model.step(t, cache)
                        int(o.logits[0, -1].argmax()); b = None
                    else:
                        (lg, am), b = gs.step(t)
                        int(am.item())
                    if k > 0:
                        walls.append((time.perf_counter() - t0) * 1e3)
                        if b is not None:
                            bnd.append(b)
                del gs, cache
                torch.cuda.empty_cache()
            dec[mode] = {"ms_per_byte": statistics.mean(walls), "median_ms": statistics.median(walls), "steps": len(walls)}
            if bnd:
                wb = [w for w, x in zip(walls, bnd) if x]; wn = [w for w, x in zip(walls, bnd) if not x]
                dec[mode].update(boundary_rate=sum(bnd) / len(bnd), boundary_step_ms=statistics.mean(wb),
                                 nonboundary_step_ms=statistics.mean(wn))
            print(f"[decode {mode}] {dec[mode]}", flush=True)
    out["decode"] = dec
    dump()

# ============================== prefill ==============================
if A.get("prefill", "1") == "1":
    rows = torch.tensor([list(big[i * SEQ:(i + 1) * SEQ]) for i in range(BSZ)], device="cuda")
    mask = torch.ones_like(rows, dtype=torch.bool)
    pre = {}
    with torch.inference_mode():
        ref = model(rows, mask=mask).logits.float()
        for mode, kw in (("mask_eager", dict(mask=mask)), ("packed_eager", dict(mask=None))):
            pre[mode] = ev_time(lambda: model(rows, **kw))
            print(f"[prefill {mode}] {pre[mode]:.1f} ms ({pre[mode] / 72:.2f} ms/KiB)", flush=True)
    # Mamba2 blocks do not trace (dynamo fails inside mamba_ssm's Triton SSD path); they are Triton-fused already
    blocks = list(bb.main_network.main_network.layers)
    for blk in blocks:
        blk.compile(dynamic=True)
    with torch.inference_mode():
        for mode, kw in (("packed_compile", dict(mask=None)), ("mask_compile", dict(mask=mask))):
            try:
                pre[mode] = ev_time(lambda: model(rows, **kw), warm=12)
                d = (model(rows, **kw).logits.float() - ref).abs()
                pre[mode + "_maxdiff"] = d.max().item()
                pre[mode + "_argmax_agree"] = (model(rows, **kw).logits.argmax(-1) == ref.argmax(-1)).float().mean().item()
                print(f"[prefill {mode}] {pre[mode]:.1f} ms ({pre[mode] / 72:.2f} ms/KiB), max|dlogit| "
                      f"{pre[mode + '_maxdiff']:.3f}, argmax agree {pre[mode + '_argmax_agree']:.4f}", flush=True)
            except Exception as ex:  # noqa
                pre[mode] = f"failed: {type(ex).__name__}: {str(ex)[:300]}"
                print(pre[mode], flush=True)
    for k in list(pre):
        if isinstance(pre[k], float) and "_" in k and not k.endswith(("maxdiff", "agree")):
            pre[k + "_ms_per_kib"] = pre[k] / 72
    out["prefill"] = pre
    dump()
