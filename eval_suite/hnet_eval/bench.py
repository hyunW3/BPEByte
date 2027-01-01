"""H-Net-specific benches that don't fit the shared LM interface: forward throughput
and module-level parameter accounting (global-transformer trunk vs dense interface)."""
import glob
import re
import time

import torch


def throughput(model, bsz=8, seqlen=8192, iters=30, warmup=8):
    """Forward ms + bytes/s at a GPU-saturating batch (run on an idle GPU)."""
    toks = torch.randint(0, 254, (bsz, seqlen), dtype=torch.long, device="cuda")
    mask = torch.ones((bsz, seqlen), dtype=torch.bool, device="cuda")
    with torch.inference_mode():
        for _ in range(warmup):
            model(toks, mask=mask)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(iters):
            model(toks, mask=mask)
        torch.cuda.synchronize()
        ms = (time.time() - t0) / iters * 1000.0
    kb = bsz * seqlen / 1024.0
    return {"batch": bsz, "seqlen": seqlen, "kb_per_fwd": round(kb, 1),
            "forward_ms": round(ms, 1), "ms_per_kb": round(ms / kb, 2),
            "bps_fwd": round(bsz * seqlen / (ms / 1000.0))}


def params(name):
    """Trunk (deepest main_network) vs interface vs embedding, from the released .pt."""
    wp = glob.glob(f"/path/to/home/.cache/huggingface/hub/models--cartesia-ai--{name}/snapshots/*/{name}.pt")[0]
    sd = torch.load(wp, map_location="cpu", weights_only=True)
    total = sum(v.numel() for v in sd.values())
    maxd = max(k.count("main_network") for k in sd)
    trunk = sum(v.numel() for k, v in sd.items() if k.count("main_network") == maxd and "routing" not in k)
    embed = sum(v.numel() for k, v in sd.items() if k.startswith(("embeddings", "lm_head")))
    layers = {int(m.group(1)) for k in sd if k.count("main_network") == maxd
              for m in [re.search(r"\.layers\.(\d+)\.", k)] if m}
    return {"total": total, "trunk": trunk, "trunk_layers": len(layers) or None,
            "interface": total - trunk - embed, "embed": embed}
