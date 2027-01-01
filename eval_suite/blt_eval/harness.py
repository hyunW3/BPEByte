"""BLT (Byte Latent Transformer) LM harness for the eval suite.

BLT's shipped `bytelatent.eval` wires the model into a flat-transformer generator and
crashes, so we drive BLT's real forward path directly:
    patch_lengths, _ = patcher.patch(tokens, include_next_token=False)  # rows sum to seq_len
    logits = model(tokens, patch_lengths=patch_lengths)                 # [bs, seq, vocab]
    logits[:, t] predicts token t+1
and implement lm-eval scoring on top. BLT's flex-attention cross-attn over-indexes
unless byte length is a multiple of 128 and patch count a multiple of 64, so batches are
right-padded with boe_id (a valid embedding index; pad_id is -1). Padding is trailing +
causal, so real-position logits are unchanged.

Run in the BLT venv (paths.BLT_PYTHON) with the flex/xformers env from the BLT repo.
"""
import sys

import torch
from lm_eval.api.model import LM

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(
    __import__("os").path.abspath(__file__))))  # eval_suite root
import paths  # noqa: E402
sys.path.insert(0, paths.BLT_REPO)  # bytelatent package lives in the model repo

from bytelatent.distributed import DistributedArgs, setup_torch_distributed  # noqa: E402
from bytelatent.generate import load_consolidated_model_and_tokenizer  # noqa: E402


def build_blt(ckpt_dir, entropy_ckpt_dir, max_len=8192):
    """Load the consolidated BLT model + tokenizer + realtime entropy patcher."""
    da = DistributedArgs(); da.configure_world()
    if not torch.distributed.is_initialized():
        setup_torch_distributed(da)
    model, tokenizer, train_cfg = load_consolidated_model_and_tokenizer(ckpt_dir)
    pa = train_cfg.data.patcher_args.model_copy(deep=True)
    pa.realtime_patching = True
    pa.entropy_model_checkpoint_dir = entropy_ckpt_dir
    return model, tokenizer, pa.build()


class BLTHarness(LM):
    def __init__(self, model, tokenizer, patcher, batch_size=16, max_len=8192):
        super().__init__()
        self.model, self.tokenizer, self.patcher = model, tokenizer, patcher
        self.batch_size, self.max_len = batch_size, max_len
        self._device, self._rank, self._world_size = "cuda", 0, 1

    @torch.inference_mode()
    def _row_entropies(self, toks):
        """Per-row next-byte entropies for [bs, Np].

        BLT's `calculate_entropies` flattens [bs, seq] and re-chunks into rows of the entropy
        model's max_length (8192): a no-op in training (rows already are max_length), but in
        batched eval it concatenates the batch into one stream, so a row's patch boundaries
        depend on its batch-mates. Measured at threshold 2.85 on 16 HellaSwag requests:
        128 patches at bs=1 vs 569 at bs=8 over identical bytes. Running the entropy model
        directly on [bs, Np] keeps rows independent (and skips the 8192 padding).
        """
        from bytelatent.data.patcher import entropy
        return entropy(self.patcher.entropy_model(toks)).to(dtype=torch.float32)

    @torch.inference_mode()
    def _score_batch(self, batch):
        """batch: list[(ctx, cont)] -> list[(sum_logprob, is_greedy)]."""
        a128 = lambda n: ((n + 127) // 128) * 128
        a64 = lambda n: ((n + 63) // 64) * 64
        boe = self.tokenizer.boe_id
        enc = []
        for ctx, cont in batch:
            ctx_ids = self.tokenizer.encode(ctx, add_bos=True, add_eos=False)
            full = self.tokenizer.encode(ctx + cont, add_bos=True, add_eos=False)
            if len(full) > self.max_len:
                drop = len(full) - self.max_len
                full = full[drop:]
                ctx_ids = ctx_ids[drop:] if len(ctx_ids) > drop else ctx_ids[:1]
            enc.append((ctx_ids, full))
        Np = a128(max(len(f) for _, f in enc))
        toks = torch.full((len(enc), Np), boe, dtype=torch.long, device="cuda")
        for i, (_, f) in enumerate(enc):
            toks[i, :len(f)] = torch.tensor(f, device="cuda")
        pl, _ = self.patcher.patch(toks, include_next_token=False,
                                   entropies=self._row_entropies(toks))
        P, Pp = pl.shape[1], a64(pl.shape[1])
        if Pp > P:
            pl = torch.cat([pl, torch.zeros((len(enc), Pp - P), dtype=pl.dtype, device="cuda")], dim=1)
        logp = torch.log_softmax(self.model(toks, patch_lengths=pl).float(), dim=-1)
        out = []
        for i, (ctx_ids, full) in enumerate(enc):
            c0, c1 = len(ctx_ids), len(full)
            tgt = torch.tensor(full[c0:c1], device="cuda")
            lp = logp[i, torch.arange(c0 - 1, c1 - 1, device="cuda")]
            out.append((float(lp.gather(-1, tgt.unsqueeze(-1)).sum().item()),
                        bool((lp.argmax(-1) == tgt).all().item())))
        return out

    def score_pairs(self, pairs):
        out = []
        for i in range(0, len(pairs), self.batch_size):
            out.extend(self._score_batch(pairs[i:i + self.batch_size]))
        return out

    def loglikelihood(self, requests):
        return self.score_pairs([r.args for r in requests])

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError

    @torch.inference_mode()
    def _generate_batch(self, prompts, until, max_gen_toks):
        a128 = lambda n: ((n + 127) // 128) * 128
        a64 = lambda n: ((n + 63) // 64) * 64
        boe = self.tokenizer.boe_id
        cap = self.max_len - max_gen_toks - 1
        ptoks = [self.tokenizer.encode(p, add_bos=True, add_eos=False)[-cap:] for p in prompts]
        plen = [len(t) for t in ptoks]
        start, end, bs = min(plen), max(plen) + max_gen_toks, len(ptoks)
        toks = torch.full((bs, end), boe, dtype=torch.long, device="cuda")
        real = torch.zeros((bs, end), dtype=torch.bool, device="cuda")
        for i, t in enumerate(ptoks):
            toks[i, :len(t)] = torch.tensor(t, device="cuda"); real[i, :len(t)] = True
        for curr in range(start, end):
            Np = a128(curr); cur = toks[:, :curr]
            if Np > curr:
                cur = torch.cat([cur, torch.full((bs, Np - curr), boe, dtype=torch.long, device="cuda")], dim=1)
            pl, _ = self.patcher.patch(cur, include_next_token=False,
                                       entropies=self._row_entropies(cur))
            P, Pp = pl.shape[1], a64(pl.shape[1])
            if Pp > P:
                pl = torch.cat([pl, torch.zeros((bs, Pp - P), dtype=pl.dtype, device="cuda")], dim=1)
            nxt = self.model(cur, patch_lengths=pl)[:, curr - 1].argmax(-1)
            toks[:, curr] = torch.where(real[:, curr], toks[:, curr], nxt)
        outs = []
        for i, t in enumerate(ptoks):
            s = self.tokenizer.decode(toks[i, len(t):len(t) + max_gen_toks].tolist())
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
