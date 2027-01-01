"""BLT-specific benches: forward throughput (base transformer + entropy patcher) and
parameter accounting (global latent trunk vs byte<->patch interface)."""
import time

import torch


def throughput(model, tokenizer, patcher, bsz=16, seqlen=4096, iters=30, warmup=8):
    """Forward ms (base + entropy patcher) + bytes/s at BLT's context. Run on an idle GPU."""
    boe = tokenizer.boe_id
    a128 = lambda n: ((n + 127) // 128) * 128
    Np = a128(seqlen)
    toks = torch.full((bsz, Np), boe, dtype=torch.long, device="cuda")
    toks[:, :seqlen] = torch.randint(0, 254, (bsz, seqlen), device="cuda")
    with torch.inference_mode():
        pl, _ = patcher.patch(toks, include_next_token=False)
        for _ in range(warmup):
            model(toks, patch_lengths=pl)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(iters):
            model(toks, patch_lengths=pl)
        torch.cuda.synchronize()
        base_ms = (time.time() - t0) / iters * 1000.0
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(iters):
            patcher.patch(toks, include_next_token=False)
        torch.cuda.synchronize()
        patch_ms = (time.time() - t0) / iters * 1000.0
    ms = base_ms + patch_ms
    kb = bsz * seqlen / 1024.0
    return {"batch": bsz, "seqlen": seqlen, "kb_per_fwd": round(kb, 1),
            "base_ms": round(base_ms, 1), "patcher_ms": round(patch_ms, 1),
            "forward_ms": round(ms, 1), "ms_per_kb": round(ms / kb, 2),
            "bps_fwd": round(bsz * seqlen / (ms / 1000.0))}


def params(model):
    """Total params + global latent trunk (the deep transformer stack), from the live model."""
    named = list(model.named_parameters())
    total = sum(p.numel() for _, p in named)
    # BLT's latent trunk = the global transformer's layers (exclude local enc/dec + hash n-gram)
    trunk = sum(p.numel() for n, p in named
                if ("global" in n or ".layers." in n) and "local" not in n and "ngram" not in n.lower())
    return {"total": total, "trunk": trunk}
