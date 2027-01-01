# Muon — momentum-orthogonalised updates for 2D hidden weights.
#
# Jordan et al. 2024 (nanoGPT speedrun) and the Moonlight/Kimi scaling report. The update for a
# matrix parameter is its momentum buffer passed through a Newton-Schulz orthogonalisation, which
# equalises the singular values before the step. Everything that is NOT a hidden 2D matrix
# (embeddings, the output head, norms, scalars) stays on AdamW — orthogonalising those is not
# what the method is for and hurts.
#
# FSDP2 note: parameters arrive as DTensors sharded on dim 0. Newton-Schulz needs the WHOLE
# matrix, so each rank all-gathers (`full_tensor()`), runs the identical deterministic iteration,
# and slices its own shard back out. Every rank computes the same thing, so no extra
# synchronisation is needed and the result is bit-identical across ranks. The matrices here are
# at most 768x2048, i.e. ~6 MB in fp32, so the gather is cheap.
import torch
from torch import Tensor


@torch.no_grad()
def newton_schulz(G: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Quintic Newton-Schulz iteration -> approximately orthogonal matrix with the same shape.

    The (a, b, c) coefficients are the speedrun's: they do not converge to exact orthogonality
    but push every singular value into roughly [0.7, 1.3] in five steps, which is what the
    update needs. Runs in bfloat16 — the iteration is numerically forgiving and this is the
    hot path.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(0) > G.size(1)
    if transposed:                      # iterate on the short side
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Muon for 2D params, AdamW for the rest — one optimizer so the LR schedule stays single.

    param_groups carry `use_muon`. The AdamW group keeps its own lr (`adamw_lr_ratio` of the
    Muon lr) because the two rules need different scales; the LambdaLR scheduler multiplies both
    groups by the same factor, so the ratio is preserved through the schedule.
    """

    def __init__(self, muon_params, adamw_params, lr=2e-2, momentum=0.95,
                 nesterov=True, ns_steps=5, adamw_lr_ratio=0.1, betas=(0.9, 0.95),
                 eps=1e-8, weight_decay=0.1):
        groups = [
            dict(params=list(muon_params), use_muon=True, lr=lr, momentum=momentum,
                 nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay),
            dict(params=list(adamw_params), use_muon=False, lr=lr * adamw_lr_ratio,
                 betas=betas, eps=eps, weight_decay=weight_decay),
        ]
        super().__init__(groups, dict(lr=lr))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                self._step_muon(group)
            else:
                self._step_adamw(group)
        return loss

    def _step_muon(self, group):
        lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            is_dtensor = hasattr(g, "full_tensor")
            if is_dtensor:                          # DTensor under FSDP2
                g = g.full_tensor()
            st = self.state[p]
            if "momentum_buffer" not in st:
                st["momentum_buffer"] = torch.zeros_like(g)
            buf = st["momentum_buffer"]
            buf.mul_(mom).add_(g)
            upd = g.add(buf, alpha=mom) if group["nesterov"] else buf
            upd = newton_schulz(upd, steps=group["ns_steps"])
            # keep the update's scale comparable across shapes (speedrun's rule)
            upd = upd * max(1.0, upd.size(0) / upd.size(1)) ** 0.5
            upd = upd.to(p.dtype)
            if is_dtensor:
                # Re-shard the full update exactly the way p is sharded, instead of doing the
                # offset arithmetic by hand — distribute_tensor owns that rule, and getting it
                # wrong would silently apply the wrong rows to each rank.
                from torch.distributed.tensor import distribute_tensor
                upd = distribute_tensor(upd, p.device_mesh, p.placements)
            p.mul_(1 - lr * wd).add_(upd, alpha=-lr)

    def _step_adamw(self, group):
        lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
        b1, b2 = group["betas"]
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            st = self.state[p]
            if "step" not in st:
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(g)
                st["exp_avg_sq"] = torch.zeros_like(g)
            st["step"] += 1
            m, v = st["exp_avg"], st["exp_avg_sq"]
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            bc1 = 1 - b1 ** st["step"]
            bc2 = 1 - b2 ** st["step"]
            denom = (v / bc2).sqrt_().add_(eps)
            p.mul_(1 - lr * wd).addcdiv_(m / bc1, denom, value=-lr)


def split_params_for_muon(model):
    """2D hidden weights -> Muon; embeddings, output head, norms and scalars -> AdamW."""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_embed = ("tok_embeddings" in name or "hash_ngram" in name
                    or name.endswith("vocab.weight") or "pos_encoding" in name)
        if p.ndim == 2 and not is_embed:
            muon.append(p)
        else:
            adamw.append(p)
    return muon, adamw
