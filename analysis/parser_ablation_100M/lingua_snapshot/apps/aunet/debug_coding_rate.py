# Standalone debugger for the ByteFlow coding-rate chunker (CPU, no model, instant).
# Run under VS Code ("ByteFlow chunker — standalone") to step through _score / the selection
# rule / _marginal_exact / _ema_tau on a tiny structured tensor.
#   python -m apps.aunet.debug_coding_rate [mode]     (default l2_quantile)
import sys
import torch
from apps.aunet.coding_rate import CodingRateArgs, CodingRateChunker

mode = sys.argv[1] if len(sys.argv) > 1 else "global_topk"
torch.manual_seed(0)
B, T, d = 2, 128, 64


def make_h():
    # structured input: a NEW high-energy direction every ~5 bytes ("token starts", high coding
    # rate), low-energy redundant continuation elsewhere -> boundaries should land near the starts.
    cur = torch.randn(d)
    rows = []
    for i in range(T):
        if i % 5 == 0:
            v = torch.randn(d)
            cur = v / v.norm() * 3.0          # surprising: high ||h||, new direction
        else:
            cur = 0.75 * cur + 0.1 * torch.randn(d)   # redundant: low ||h||, same direction
        rows.append(cur.clone())
    return torch.stack(rows).unsqueeze(0).repeat(B, 1, 1) + 0.05 * torch.randn(B, T, d)  # [B,T,d]


args = CodingRateArgs(enabled=True, mode=mode, target_ratio=4.5, window=32)
chunker = CodingRateChunker(args, d_local=d)
chunker.train()
for _ in range(40):                        # warm up the EMA-quantile tau on the SAME distribution
    chunker(make_h(), nb_levels=1)

h = make_h()
level_mask = chunker(h, nb_levels=1)       # <-- BREAKPOINT here; step into _score / selection
rate = (level_mask > 0).float().sum(1).mean().item()
print(f"mode={mode}  score_type={chunker.score_type}  rank_based={chunker.rank_based}")
print(f"boundaries/seq={rate:.1f}  bytes/chunk={T/max(rate,1e-9):.2f}  (target {args.target_ratio})")
print("boundary byte positions (seq 0):", (level_mask[0] > 0).nonzero().flatten().tolist())
