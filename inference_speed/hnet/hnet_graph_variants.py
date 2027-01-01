"""H-Net 1-stage XL decode: split CUDA graphs (hnet_fast.py) vs one graph for the whole step.

  split        graph A (embed..routing) -> host reads boundary (sync) -> graph B1/B0 -> host reads argmax (sync)
  fused_oracle one graph per branch covering the whole step (A+B1 or A+B0); the branch is taken from the
               boundaries of a previous exact run, so there is no mid-step sync. Upper bound for a single
               graph with an on-device conditional node (not exposed by torch 2.10).
  always_main  one graph, no host branch: the main Transformer runs on every byte; its KV write is kept only
               on boundary bytes (lengths_per_sample += boundary) and the dechunk weight p is 0 otherwise,
               so the output is the released one. Real single-graph implementation.
Protocol as hnet_fast.py: BOS + 3839 B prompt, teacher-forced 256 steps x 3 prompts (+1 warmup), wall per step
incl. one argmax read. Correctness: per-step logits vs released step() on prompt 1.
Run: CUDA_VISIBLE_DEVICES=2 HNET_REPO=/path/to/workspace/hnet $PY_HNET hnet_graph_variants.py [OUT=...]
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
NAME = "hnet_1stage_XL"
PB, STEPS, NP, STRIDE = 3839, int(A.get("steps", 256)), int(A.get("n_prompts", 3)), 8192
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
cfg = json.load(open(f"{REPO}/configs/{NAME}.json"))
cfg["ssm_cfg"], cfg["attn_cfg"] = SSMConfig(**cfg["ssm_cfg"]), AttnConfig(**cfg["attn_cfg"])
model = HNetForCausalLM(HNetConfig(**cfg), device="cuda", dtype=torch.bfloat16)
wp = glob.glob(f"{HUB}/models--cartesia-ai--{NAME}/snapshots/*/{NAME}.pt")[0]
model.load_state_dict(torch.load(wp, map_location="cuda", weights_only=False))
model.eval()
bb = model.backbone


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


class Graphs:
    def __init__(self, cache, mode):
        self.c, self.mode = cache, mode
        self.mp = cache.main_network_state.main_network_state
        self.mp.lengths_per_sample = torch.full((1,), self.mp.seqlen_offset, dtype=torch.int32, device="cuda")
        self.last = cache.dechunk_state.last_value
        self.tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        fns = {"split": {"a": self._a, True: lambda: self._b(True, *self.a_out), False: lambda: self._b(False, *self.a_out)},
               "fused_oracle": {True: lambda: self._b(True, *self._a()), False: lambda: self._b(False, *self._a())},
               "always_main": {"one": lambda: self._b_always(*self._a())}}[mode]
        snap = [(t, t.clone()) for t in tensors_of(cache, [])]
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                if mode == "split":
                    self.a_out = self._a()
                for f in fns.values():
                    f()
        torch.cuda.current_stream().wait_stream(s)
        pool = torch.cuda.graph_pool_handle()
        self.g, self.o = {}, {}
        for k, f in fns.items():  # "a" first for split: B graphs read A's static outputs
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                o = f()
            if k == "a":
                self.a_out = o
            self.g[k], self.o[k] = g, o
        for t, v in snap:
            t.copy_(v)
        torch.cuda.synchronize()

    def _a(self):
        h = model.embeddings(self.tok)
        h = bb.encoder.step(h, self.c.encoder_state)
        res = bb.residual_proj(h.to(dtype=bb.residual_proj.weight.dtype))
        bp = bb.routing_module.step(h, self.c.routing_module_state)
        return h, res, bp.boundary_prob, bp.boundary_mask

    def _tail(self, result, res, bprob):
        self.last.copy_(result)
        hs = result.unsqueeze(1)
        sel = bprob.max(dim=-1).values.unsqueeze(-1)
        hs = bb.residual_func(hs.to(dtype=res.dtype), res, sel).to(hs.dtype)
        hs = bb.decoder.step(hs, self.c.decoder_state)
        logits = model.lm_head(hs)
        return logits, logits[0, -1].argmax(), self._bm

    def _b(self, boundary, h, res, bprob, bmask):
        self._bm = bmask
        if boundary:
            hi, _ = bb.main_network.step(h, self.c.main_network_state)
            self.mp.lengths_per_sample.add_(1)
            p = bprob[:, -1].clamp(min=1e-4, max=1 - 1e-4).to(hi.dtype)
            result = p * hi.squeeze(1) + (1 - p) * self.last
        else:
            p = torch.zeros(1, device="cuda", dtype=self.last.dtype)
            result = p * torch.zeros_like(self.last) + (1 - p) * self.last
        return self._tail(result, res, bprob)

    def _b_always(self, h, res, bprob, bmask):
        self._bm = bmask
        hi, _ = bb.main_network.step(h, self.c.main_network_state)
        self.mp.lengths_per_sample.add_(bmask.to(torch.int32))  # non-boundary KV slot is overwritten next time
        p = torch.where(bmask, bprob[:, -1].clamp(min=1e-4, max=1 - 1e-4), 0.0).to(hi.dtype)
        cur = torch.where(bmask[:, None], hi.squeeze(1), torch.zeros_like(hi.squeeze(1)))
        result = p * cur + (1 - p) * self.last
        return self._tail(result, res, bprob)

    def step(self, tok_dev, oracle_b=None):
        self.tok.copy_(tok_dev)
        if self.mode == "split":
            self.g["a"].replay()
            b = bool(self.a_out[3].item())
            self.g[b].replay()
            return self.o[b]
        k = oracle_b if self.mode == "fused_oracle" else "one"
        self.g[k].replay()
        return self.o[k]


res = {"gpu": torch.cuda.get_device_name(), "host": os.uname().nodename}
with torch.inference_mode():
    # reference boundaries/logits from the released step(), every prompt
    ref_b, ref_l = {}, {}
    for k in range(NP + 1):
        seq = [254] + list(big[k * STRIDE:k * STRIDE + PB + STEPS])
        toks = torch.tensor(seq, device="cuda")
        cache = prefill_cache(seq)
        ref_b[k], ref_l[k] = [], []
        for i in range(STEPS):
            o = model.step(toks[PB + 1 + i].view(1, 1), cache)
            ref_b[k].append(bool(o.bpred_output[0].boundary_mask.item()))
            if k == 1:
                ref_l[k].append(o.logits[0, -1].float().clone())
        del cache
    for mode in ("split", "fused_oracle", "always_main"):
        walls, mx, agree, bagree = [], 0.0, 0, 0
        for k in range(NP + 1):
            seq = [254] + list(big[k * STRIDE:k * STRIDE + PB + STEPS])
            toks = torch.tensor(seq, device="cuda")
            cache = prefill_cache(seq)
            gs = Graphs(cache, mode)
            torch.cuda.synchronize()
            for i in range(STEPS):
                t = toks[PB + 1 + i].view(1, 1)
                t0 = time.perf_counter()
                lg, am, bm = gs.step(t, ref_b[k][i])
                int(am.item())
                if k > 0:
                    walls.append((time.perf_counter() - t0) * 1e3)
                if k == 1:
                    l = lg[0, -1].float()
                    mx = max(mx, (l - ref_l[1][i]).abs().max().item())
                    agree += int(l.argmax().item() == ref_l[1][i].argmax().item())
                    bagree += int(bool(bm.item()) == ref_b[1][i])
            del gs, cache
            torch.cuda.empty_cache()
        res[mode] = {"ms_per_byte": statistics.mean(walls), "median_ms": statistics.median(walls),
                     "check": {"max_abs_dlogit": mx, "argmax_agree": agree / STEPS, "boundary_agree": bagree / STEPS}}
        print(f"[{mode}] {res[mode]}", flush=True)
    res["boundary_rate"] = statistics.mean(x for k in range(1, NP + 1) for x in ref_b[k])
if A.get("OUT"):
    json.dump(res, open(A["OUT"], "w"), indent=1)
