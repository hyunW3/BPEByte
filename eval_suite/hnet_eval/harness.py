"""H-Net (Cartesia) LM harness for the eval suite.

Byte-level (vocab 256, BOS=254). H-Net's forward accepts a padded batch with a
boolean `mask`; every stage is causal, so right-padding never changes real-position
logits. Standard next-token logits: logits[:, t] predicts token t+1.

Run in the H-Net env (paths.HNET_PYTHON), which has the `hnet` package + mamba-ssm.
"""
import sys

import torch
from lm_eval.api.model import LM

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(
    __import__("os").path.abspath(__file__))))  # eval_suite root
import paths  # noqa: E402
sys.path.insert(0, paths.HNET_REPO)  # the `hnet` package lives in the model repo

import json, urllib.request  # noqa: E402
try:  # goombalab layout (hnet/config_hnet.py)
    from hnet.config_hnet import AttnConfig, HNetConfig, SSMConfig  # noqa: E402
    from hnet.mixer_seq import HNetForCausalLM  # noqa: E402
except ModuleNotFoundError:  # current checkout nests them under hnet/models/
    from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig  # noqa: E402
    from hnet.models.mixer_seq import HNetForCausalLM  # noqa: E402

BOS = 254
DEVICE, DTYPE = "cuda", torch.bfloat16
CONFIG_URL = "https://raw.githubusercontent.com/goombalab/hnet/main/configs/{name}.json"


def build_hnet(name="hnet_2stage_XL"):
    """Load a released Cartesia H-Net (weights from HF hub, config from goombalab/hnet)."""
    from huggingface_hub import hf_hub_download
    wp = hf_hub_download(f"cartesia-ai/{name}", filename=f"{name}.pt")
    cfg = json.loads(urllib.request.urlopen(CONFIG_URL.format(name=name)).read().decode())
    cfg["ssm_cfg"] = SSMConfig(**cfg.get("ssm_cfg", {}))
    cfg["attn_cfg"] = AttnConfig(**cfg.get("attn_cfg", {}))
    model = HNetForCausalLM(HNetConfig(**cfg), device=DEVICE, dtype=DTYPE)
    model.load_state_dict(torch.load(wp, map_location=DEVICE, weights_only=True), strict=False)
    model.eval()
    return model


class HNetHarness(LM):
    def __init__(self, model, batch_size=8, max_len=8192):
        super().__init__()
        self.model, self.batch_size, self.max_len = model, batch_size, max_len
        self._device, self._rank, self._world_size = DEVICE, 0, 1

    @staticmethod
    def _enc(s):
        return list(s.encode("utf-8"))

    @torch.inference_mode()
    def _score_batch(self, batch):
        """batch: list[(ctx, cont)] -> list[(sum_logprob, is_greedy)]."""
        enc = []
        for ctx, cont in batch:
            ctx_ids = [BOS] + self._enc(ctx)
            full = [BOS] + self._enc(ctx + cont)
            if len(full) > self.max_len:                       # left-truncate, keep continuation
                drop = len(full) - self.max_len
                full = [BOS] + full[drop + 1:]
                ctx_ids = [BOS] + ctx_ids[drop + 1:] if len(ctx_ids) > drop + 1 else [BOS]
            enc.append((ctx_ids, full))
        L = max(len(f) for _, f in enc)
        toks = torch.zeros((len(enc), L), dtype=torch.long, device=DEVICE)
        mask = torch.zeros((len(enc), L), dtype=torch.bool, device=DEVICE)
        for i, (_, f) in enumerate(enc):
            toks[i, :len(f)] = torch.tensor(f, device=DEVICE)
            mask[i, :len(f)] = True
        logp = torch.log_softmax(self.model(toks, mask=mask).logits.float(), dim=-1)
        out = []
        for i, (ctx_ids, full) in enumerate(enc):
            c0, c1 = len(ctx_ids), len(full)
            tgt = torch.tensor(full[c0:c1], device=DEVICE)
            lp = logp[i, torch.arange(c0 - 1, c1 - 1, device=DEVICE)]
            out.append((float(lp.gather(-1, tgt.unsqueeze(-1)).sum().item()),
                        bool((lp.argmax(-1) == tgt).all().item())))
        return out

    def score_pairs(self, pairs):
        """Public batched wrapper over _score_batch (for the pairs/BPB axes)."""
        out = []
        for i in range(0, len(pairs), self.batch_size):
            out.extend(self._score_batch(pairs[i:i + self.batch_size]))
        return out

    def loglikelihood(self, requests):
        pairs = [r.args for r in requests]
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        res = [None] * len(pairs)
        for b in range(0, len(order), self.batch_size):
            idxs = order[b:b + self.batch_size]
            for i, s in zip(idxs, self._score_batch([pairs[i] for i in idxs])):
                res[i] = s
        return res

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError

    @torch.inference_mode()
    def _generate_batch(self, prompts, until, max_gen_toks):
        cap = self.max_len - max_gen_toks - 1
        ptoks = [([BOS] + self._enc(p))[-cap:] for p in prompts]
        plen = [len(t) for t in ptoks]
        start, end, bs = min(plen), max(plen) + max_gen_toks, len(ptoks)
        toks = torch.zeros((bs, end), dtype=torch.long, device=DEVICE)
        real = torch.zeros((bs, end), dtype=torch.bool, device=DEVICE)
        for i, t in enumerate(ptoks):
            toks[i, :len(t)] = torch.tensor(t, device=DEVICE); real[i, :len(t)] = True
        full = torch.ones((bs, end), dtype=torch.bool, device=DEVICE)
        for curr in range(start, end):
            nxt = self.model(toks[:, :curr], mask=full[:, :curr]).logits[:, curr - 1].argmax(-1)
            toks[:, curr] = torch.where(real[:, curr], toks[:, curr], nxt)
        outs = []
        for i, t in enumerate(ptoks):
            s = bytes(b for b in toks[i, len(t):len(t) + max_gen_toks].tolist() if b < 254).decode("utf-8", "ignore")
            for u in until:
                j = s.find(u)
                if j >= 0:
                    s = s[:j]
            outs.append(s)
        return outs

    def generate_until(self, requests):
        from collections import defaultdict
        groups = defaultdict(list)
        for i, req in enumerate(requests):
            gk = req.args[1] or {}
            u = gk.get("until", ["\n"]) or ["\n"]
            u = [u] if isinstance(u, str) else list(u)
            groups[(tuple(u), int(gk.get("max_gen_toks", 32)))].append(i)
        res = [None] * len(requests)
        for (u, mgt), idxs in groups.items():
            idxs.sort(key=lambda i: len(requests[i].args[0]))
            for b in range(0, len(idxs), self.batch_size):
                chunk = idxs[b:b + self.batch_size]
                for i, o in zip(chunk, self._generate_batch([requests[i].args[0] for i in chunk], list(u), mgt)):
                    res[i] = o
        return res
