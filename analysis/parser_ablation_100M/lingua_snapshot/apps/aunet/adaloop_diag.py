"""Where does each arm's gain actually land? (plan section 17)

    .venv/bin/python -m apps.aunet.adaloop_diag --scale 30M

Scores the repo's fixed held-out split (reports/bpb_windows.jsonl, 320 windows / 1,228,802 bytes)
teacher-forced, keeps the PER-BYTE loss, and splits it two ways:

  by INPUT position   -- did the byte that RECEIVED the extra depth predict better?
  by TARGET byte      -- is the byte being predicted the first byte of a new patch?

Both groupings use the same causal OnlineBPE parse the models were trained on, so "boundary" here
means exactly what `level_mask` meant during training.

For a looped arm it also scores h1 / h2 / h3 separately at routed positions: if recursion is doing
what it is supposed to, loss should fall monotonically with each extra pass.

Reads the archived model-only checkpoints under
PoC/loopedBPEByte/training/checkpoints/<scale>/<arm>/, so it needs no training state.
"""

import argparse
import json
import math
import os

import torch
from omegaconf import OmegaConf

from apps.aunet.hierarchical import HierarchicalArgs, HierarchicalTransformer
from apps.aunet.data.regex_cutting import RegexArgs, RegexPool

CKPTS = "/path/to/workspace/AUNet/PoC/loopedBPEByte/training/checkpoints"
WINDOWS = "/path/to/workspace/AUNet/reports/bpb_windows.jsonl"
TOKENIZER = "/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model"
BOS, LN2 = 256, math.log(2)


def build(arm_dir, device="cuda"):
    cfg = OmegaConf.load(os.path.join(arm_dir, "params.json"))
    args = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(HierarchicalArgs()), cfg.model))
    if args.max_seqlens[0] < 0:
        args.max_seqlens[0] = cfg.data.seq_len
    args.vocab_size = 258
    m = HierarchicalTransformer(args)
    m.load_state_dict(torch.load(os.path.join(arm_dir, "model.pth"), map_location="cpu"))
    return m.to(device).to(torch.bfloat16).eval(), args


def parser():
    a = RegexArgs()
    a.strategy = {"bpe_br": "1@1"}
    a.bpe_tokenizer_path = TOKENIZER
    a.bpe_online = True
    a.bpe_online_mode = "greedy"
    a.bpe_online_placement = "root"      # boundary = FIRST byte of the next patch
    return RegexPool(a)


def windows(rp, limit=None):
    """(input ids, level_mask over inputs, target bytes, boundary-of-target) per window."""
    out = []
    for line in open(WINDOWS):
        w = json.loads(line)
        text = w["text"]
        by = list(text.encode())
        lm = rp.online_levels_mask(text, add_bos=1, add_eos=0)      # aligned to [BOS] + bytes
        ids = [BOS] + by
        assert len(lm) == len(ids), (len(lm), len(ids))
        out.append((torch.tensor(ids[:-1]), torch.tensor(lm[:-1]),
                    torch.tensor(ids[1:]), torch.tensor(lm[1:])))
        if limit and len(out) >= limit:
            break
    return out


@torch.no_grad()
def score(model, args, wins, device="cuda", hidden=False):
    """Per-byte nats. `hidden` also returns per-recursion losses for a looped model."""
    per_byte, in_b, tgt_b = [], [], []
    rec = []
    for ids, lm, tgt, tb in wins:
        ids, lm, tgt = ids[None].to(device), lm[None].to(device), tgt[None].to(device)
        logits = model(ids, lm.clone(), tgt, torch.zeros_like(lm),
                       return_logits=True, attn_impl="sdpa")
        nll = torch.nn.functional.cross_entropy(
            logits[0].float(), tgt[0], reduction="none")
        per_byte.append(nll.cpu())
        in_b.append(lm[0].cpu() > 0)
        tgt_b.append(tb > 0)

        if hidden and model.loop_routing:
            from apps.aunet.looped import looped_forward, routing_mask
            x = model.embed_bytes(ids)
            if model.loop_routing == "learned":
                # a learned router's mask is not a function of level_mask -- ask the router,
                # which needs h^(1), so run the first pass to get it
                h1 = model.trunk(x, attn_impl="sdpa")
                b = model.loop_router(h1)[2]
            else:
                b = routing_mask(model.loop_routing, lm)
            _, hs = looped_forward(model.trunk, x, b, model.loop_non_boundary_depth,
                                   model.loop_boundary_depth, attn_impl="sdpa",
                                   gate=model.loop_gate, collect_hidden=True)
            ls = []
            for h in hs:
                lg = model.vocab(model.vocab_norm(h))
                ls.append(torch.nn.functional.cross_entropy(
                    lg[0].float(), tgt[0], reduction="none").cpu())
            rec.append((torch.stack(ls), b[0].cpu()))
    return (torch.cat(per_byte), torch.cat(in_b), torch.cat(tgt_b), rec)


@torch.no_grad()
def depth_sweep(model, wins, device="cuda"):
    """Score ONE trained checkpoint at inference depths 1..D (plan item: loopbpe-inference_d).

    Depth d means: routed bytes take h_d, everything else still takes h1 -- i.e. the recursion is
    TRUNCATED at inference, the routing is unchanged. d = boundary_depth reproduces training; d = 1
    is the same weights with the loop switched off entirely. This is the deployment knob: how much
    of the gain survives if you cannot afford the full loop?
    """
    from apps.aunet.looped import looped_forward, routing_mask
    D = model.loop_boundary_depth
    tot = [0.0] * D
    nb = 0
    for ids, lm, tgt, _ in wins:
        ids, lm, tgt = ids[None].to(device), lm[None].to(device), tgt[None].to(device)
        b = routing_mask(model.loop_routing, lm)
        x = model.embed_bytes(ids)
        _, hs = looped_forward(model.trunk, x, b, model.loop_non_boundary_depth, D,
                               attn_impl="sdpa", gate=model.loop_gate,
                               kv_mode=model.loop_kv_mode, collect_hidden=True)
        for d in range(D):
            out = torch.where(b.unsqueeze(-1), hs[d], hs[0])
            lg = model.vocab(model.vocab_norm(out))
            tot[d] += torch.nn.functional.cross_entropy(
                lg[0].float(), tgt[0], reduction="sum").item()
        nb += tgt.shape[1]
    return [t / nb / LN2 for t in tot], nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="30M")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--depth-sweep", action="store_true",
                    help="score each looped arm at inference depth 1..D instead of the group split")
    a = ap.parse_args()

    root = os.path.join(CKPTS, a.scale)
    arms = a.arms or sorted(d for d in os.listdir(root)
                            if os.path.exists(os.path.join(root, d, "model.pth")))
    rp = parser()
    wins = windows(rp, a.limit)
    nb = sum(len(w[2]) for w in wins)
    print(f"{len(wins)} windows, {nb:,} predicted bytes, held-out DCLM\n")

    if a.depth_sweep:
        print(f"{'arm':<14} {'trained D':>9}   " + "  ".join(f"{'d='+str(i+1):>8}" for i in range(3)))
        print("-" * 52)
        for arm in arms:
            model, _ = build(os.path.join(root, arm))
            if not model.loop_routing:
                del model; torch.cuda.empty_cache(); continue
            bpbs, nb = depth_sweep(model, wins)
            cells = "  ".join(f"{v:>8.4f}" for v in bpbs)
            print(f"{arm:<14} {model.loop_boundary_depth:>9}   {cells}")
            del model
            torch.cuda.empty_cache()
        print("\nd = inference recursion depth at ROUTED bytes; un-routed always take h1.")
        print("d = trained depth reproduces training; d = 1 is the loop switched off.")
        return

    res = {}
    for arm in arms:
        model, args = build(os.path.join(root, arm))
        looped = bool(model.loop_routing)
        nll, ib, tb, rec = score(model, args, wins, hidden=looped)
        res[arm] = dict(nll=nll, in_b=ib, tgt_b=tb, rec=rec, looped=looped)
        del model
        torch.cuda.empty_cache()

    ib = res[arms[0]]["in_b"]
    tb = res[arms[0]]["tgt_b"]
    share_in = ib.float().mean().item()
    print(f"routed (input) positions: {share_in*100:.1f}% of bytes")
    base = res.get("base")
    if base is not None:
        lb = base["nll"]
        print(f"loss carried by routed positions:      {lb[ib].sum()/lb.sum()*100:.1f}%")
        print(f"loss carried by patch-START targets:   {lb[tb].sum()/lb.sum()*100:.1f}%"
              f"   ({tb.float().mean()*100:.1f}% of bytes)\n")

    hdr = (f"{'arm':<12} {'BPB':>8} {'routed':>8} {'un-routed':>10} "
           f"{'Δrouted':>9} {'Δun-routed':>11} {'Δ from routed':>14}")
    print(hdr); print("-" * len(hdr))
    for arm in arms:
        r = res[arm]
        n = r["nll"]
        bpb = n.mean().item() / LN2
        rb, ub = n[ib].mean().item() / LN2, n[~ib].mean().item() / LN2
        d_r = d_u = frac = float("nan")
        if base is not None and arm != "base":
            lb = base["nll"]
            d_r = (n[ib].mean() - lb[ib].mean()).item() / LN2
            d_u = (n[~ib].mean() - lb[~ib].mean()).item() / LN2
            tot = (n.sum() - lb.sum()).item()
            frac = (n[ib].sum() - lb[ib].sum()).item() / tot * 100 if tot != 0 else float("nan")
        print(f"{arm:<12} {bpb:>8.4f} {rb:>8.4f} {ub:>10.4f} "
              f"{d_r:>9.4f} {d_u:>11.4f} {frac:>13.0f}%")

    print("\nrouted / un-routed columns are BPB within that group; Δ is against base.")
    print("'Δ from routed' = what share of the arm's TOTAL loss change came from routed bytes.")

    for arm in arms:
        r = res[arm]
        if not r["rec"]:
            continue
        L = torch.cat([x[0] for x in r["rec"]], dim=1)
        B = torch.cat([x[1] for x in r["rec"]])
        print(f"\n{arm}: loss at ROUTED positions after each recursion")
        for i in range(L.shape[0]):
            print(f"   h{i+1}: {L[i][B].mean().item()/LN2:.4f} BPB")
        print(f"   (un-routed positions use h1 and are unaffected)")

    if a.out:
        rows = []
        for arm in arms:
            n = res[arm]["nll"]
            rows.append(dict(arm=arm, bpb=n.mean().item() / LN2,
                             bpb_routed=n[ib].mean().item() / LN2,
                             bpb_unrouted=n[~ib].mean().item() / LN2))
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
