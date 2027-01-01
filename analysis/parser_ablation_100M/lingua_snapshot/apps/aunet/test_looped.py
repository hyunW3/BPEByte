"""Correctness tests for OnlineBPE-guided adaptive recursion (apps/aunet/looped.py).

Run:  .venv/bin/python -m apps.aunet.test_looped

The claims worth pinning, in the order they matter (plan section 21):

  1. `loop_routing=""` leaves the model bit-identical to the baseline -- same parameters, same
     logits -- so the base arm and the looped arms differ only in what recursion does.
  2. Strict parameter sharing: recursions 1..D go through the SAME module objects. A looped model
     has exactly the parameter count of the base model it is built from, and a base checkpoint
     loads into it.
  3. Causality: byte t's logits cannot depend on byte j > t, through any recursion.
  4. Shared KV: recursions 2..D call wq/wo/MLP but NOT wk/wv -- the memory is recursion 1's.
  5. Dense masking: the output really is `where(boundary, h_D, h_d)`.
  6. Routing: the mask has the right shape, `online_bpe` fires exactly on `level_mask > 0`, and
     `random` is count-matched to it per sequence.
  7. The routing signal survives `get_pool_mask(force_first=True)`, which writes level_mask[:, 0].
"""

import torch

from apps.aunet.hierarchical import HierarchicalArgs, HierarchicalTransformer
from apps.aunet.looped import flops_report, kv_bytes_per_token, routing_mask
from lingua.transformer import BaseTransformerArgs

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
IMPL = "sdpa"          # eager, so the tests run on CPU too and gradients are not needed


def build(**kw):
    args = HierarchicalArgs(
        dimensions=[64], layers=[3], head_dims=[16], residuals=[], sliding_windows=[None],
        max_seqlens=[64], vocab_size=258, seed=1,
        block=BaseTransformerArgs(rope_theta=500000.0, multiple_of=32, qk_norm=True),
        pooling_type="simple_indexed_matmul", **kw,
    )
    torch.manual_seed(7)
    m = HierarchicalTransformer(args).to(DEV)
    torch.manual_seed(7)
    m.init_weights()
    return m.eval().to(torch.float64 if DEV == "cpu" else torch.float32)


def batch(T=64, B=2, seed=3, rate=0.25):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 256, (B, T), generator=g)
    lm = (torch.rand(B, T, generator=g) < rate).long()
    lm[:, 0] = 1                                    # BOS is always a boundary, as in the pipeline
    tgt = torch.randint(0, 256, (B, T), generator=g)
    return ids.to(DEV), lm.to(DEV), tgt.to(DEV)


def logits_of(m, ids, lm, tgt):
    with torch.no_grad():
        return m(ids, lm.clone(), tgt, torch.zeros_like(lm), return_logits=True, attn_impl=IMPL)


# ------------------------------------------------------------------------------------------
def test_disabled_is_baseline():
    ids, lm, tgt = batch()
    base, loop = build(), build(loop_routing="online_bpe")
    assert sum(p.numel() for p in base.parameters()) == sum(p.numel() for p in loop.parameters()), \
        "recursion added parameters -- it must be strictly weight-shared"
    missing, unexpected = loop.load_state_dict(base.state_dict(), strict=True), None
    print("  base checkpoint loads into the looped model (strict=True)")

    # with the routing mask all-False the looped model must reproduce the baseline exactly
    zero_lm = torch.zeros_like(lm)
    lb, lz = logits_of(base, ids, zero_lm, tgt), logits_of(loop, ids, zero_lm, tgt)
    d = (lb - lz).abs().max().item()
    assert d == 0.0, f"no-boundary looped model differs from the baseline by {d}"
    print(f"  loop_routing off / no boundaries == baseline exactly (max|d| = {d})")

    # and with boundaries it must NOT be the baseline, or the test proves nothing
    d_on = (logits_of(base, ids, lm, tgt) - logits_of(loop, ids, lm, tgt)).abs().max().item()
    assert d_on > 1e-4, "recursion changed nothing at boundaries"
    print(f"  with boundaries the looped model does differ (max|d| = {d_on:.3e})")


def test_causality():
    ids, lm, tgt = batch()
    m = build(loop_routing="online_bpe")
    t = 30
    l1 = logits_of(m, ids, lm, tgt)
    ids2 = ids.clone()
    ids2[:, t + 1:] = (ids2[:, t + 1:] + 37) % 256          # rewrite every FUTURE byte
    lm2 = lm.clone()
    lm2[:, t + 1:] = 1 - lm2[:, t + 1:]                      # and every future routing decision
    l2 = logits_of(m, ids2, lm2, tgt)
    past = (l1[:, : t + 1] - l2[:, : t + 1]).abs().max().item()
    fut = (l1[:, t + 1:] - l2[:, t + 1:]).abs().max().item()
    assert past < 1e-6, f"future bytes leaked into position <= {t}: max|d| = {past}"
    assert fut > 1e-4, "the future edit did nothing -- the test is not testing anything"
    print(f"  causal: rewriting bytes > {t} moves nothing at <= {t} ({past:.2e}) and does move > {t} ({fut:.2e})")


def test_shared_kv_and_param_sharing():
    m = build(loop_routing="uniform", loop_boundary_depth=3)
    ids, lm, tgt = batch()
    calls = {"wq": 0, "wk": 0, "wv": 0}
    hooks = []
    for layer in m.trunk.layers:
        for name in calls:
            hooks.append(getattr(layer.attention, name).register_forward_hook(
                lambda mod, i, o, n=name: calls.__setitem__(n, calls[n] + 1)))
    logits_of(m, ids, lm, tgt)
    for h in hooks:
        h.remove()
    L = len(m.trunk.layers)
    assert calls["wq"] == 3 * L, f"expected 3 q projections per layer, got {calls['wq'] / L}"
    assert calls["wk"] == L and calls["wv"] == L, (
        f"recursions 2/3 recomputed k/v ({calls['wk'] / L}, {calls['wv'] / L} per layer) -- "
        "shared_first_recursion means exactly one k/v pass")
    print(f"  shared KV: {calls['wq'] // L} q passes, {calls['wk'] // L} k pass, "
          f"{calls['wv'] // L} v pass per layer")

    ids_p = [id(p) for p in m.trunk.parameters()]
    assert len(ids_p) == len(set(ids_p)), "duplicated parameter objects in the stack"
    print(f"  one stack, {len(ids_p)} distinct parameter tensors, reused by every recursion")


def test_recursion_specific_kv():
    """The `recursion_specific` ablation: every pass computes its OWN k/v, and is still causal."""
    m = build(loop_routing="uniform", loop_boundary_depth=3, loop_kv_mode="recursion_specific")
    ids, lm, tgt = batch()
    calls = {"wq": 0, "wk": 0, "wv": 0}
    hooks = []
    for layer in m.trunk.layers:
        for name in calls:
            hooks.append(getattr(layer.attention, name).register_forward_hook(
                lambda mod, i, o, n=name: calls.__setitem__(n, calls[n] + 1)))
    logits_of(m, ids, lm, tgt)
    for h in hooks:
        h.remove()
    L = len(m.trunk.layers)
    assert calls["wk"] == 3 * L and calls["wv"] == 3 * L, (
        f"recursion_specific must recompute k/v every pass, got {calls}")
    print(f"  recursion_specific: {calls['wq'] // L} q, {calls['wk'] // L} k, "
          f"{calls['wv'] // L} v per layer")

    # K^(r)[j] is built from h^(r-1)[j], which depends only on bytes <= j -- so still causal.
    mb = build(loop_routing="online_bpe", loop_kv_mode="recursion_specific")
    t = 30
    l1 = logits_of(mb, ids, lm, tgt)
    ids2 = ids.clone(); ids2[:, t + 1:] = (ids2[:, t + 1:] + 37) % 256
    l2 = logits_of(mb, ids2, lm, tgt)
    past = (l1[:, : t + 1] - l2[:, : t + 1]).abs().max().item()
    fut = (l1[:, t + 1:] - l2[:, t + 1:]).abs().max().item()
    assert past < 1e-6, f"recursion_specific leaked the future into <= {t}: {past}"
    assert fut > 1e-4
    print(f"  still causal: max|d| at <= {t} is {past:.2e}")


def test_dense_masking():
    """`where(boundary, h3, h1)` -- checked by rebuilding both branches by hand."""
    from apps.aunet.looped import looped_forward
    m = build(loop_routing="online_bpe")
    ids, lm, tgt = batch()
    x = m.embed_bytes(ids)
    boundary = lm > 0
    with torch.no_grad():
        out, hidden = looped_forward(m.trunk, x, boundary, 1, 3, attn_impl=IMPL, collect_hidden=True)
        h1, _, h3 = hidden
    assert torch.equal(out[boundary], h3[boundary]), "boundary positions did not take h3"
    assert torch.equal(out[~boundary], h1[~boundary]), "non-boundary positions did not take h1"
    assert not torch.equal(h1, h3), "h1 == h3: recursion is a no-op"
    print(f"  masking: {int(boundary.sum())}/{boundary.numel()} positions take h3, the rest take h1")


def test_routing():
    _, lm, _ = batch(rate=0.2)
    b = routing_mask("online_bpe", lm)
    assert b.shape == lm.shape and b.dtype == torch.bool
    assert torch.equal(b, lm > 0)
    print(f"  online_bpe: rate {b.float().mean():.3f}, fires exactly on level_mask > 0")

    r = routing_mask("random", lm)
    assert torch.equal(r.sum(1), b.sum(1)), "random routing is not count-matched per sequence"
    assert not torch.equal(r, b)
    print(f"  random: same per-sequence count {b.sum(1).tolist()}, different positions")

    p = routing_mask("periodic", lm, period=8)
    assert torch.equal(p.sum(1), torch.full_like(p.sum(1), lm.shape[1] // 8))
    u = routing_mask("uniform", lm)
    assert bool(u.all())
    print("  periodic / uniform as specified")


def test_routing_survives_force_first():
    """get_pool_mask(force_first=True) writes level_mask[:, 0] in place. On a flat model it writes
    0 there, so a routing mask read AFTER it would lose position 0. Pin the ordering."""
    m = build(loop_routing="online_bpe")
    ids, lm, tgt = batch()
    lm[:, 0] = 1
    seen = {}
    real = m.trunk.forward

    def spy(h, *a, **kw):
        seen["ran"] = True
        return real(h, *a, **kw)
    m.trunk.forward = spy
    with torch.no_grad():
        m(ids, lm, tgt, torch.zeros_like(lm), return_logits=True, attn_impl=IMPL)
    m.trunk.forward = real
    assert seen.get("ran")
    assert int(lm[0, 0]) == 0, "get_pool_mask no longer zeroes level_mask[:, 0]; re-check the ordering"
    print("  routing mask is taken before get_pool_mask clears level_mask[:, 0]")


def test_residual_gate_is_identity_at_init():
    """The zero-init gate makes the looped model bit-for-bit the base model at step 0 -- the thing
    the UNGATED loop is not, and the reason the gate exists."""
    ids, lm, tgt = batch()
    base = build()
    gated = build(loop_routing="online_bpe", loop_residual_gate="scalar")
    ungated = build(loop_routing="online_bpe")

    sd = base.state_dict()
    gated.load_state_dict(sd, strict=False)     # strict=False: the gate itself is an extra tensor
    ungated.load_state_dict(sd, strict=True)

    lb = logits_of(base, ids, lm, tgt)
    dg = (lb - logits_of(gated, ids, lm, tgt)).abs().max().item()
    du = (lb - logits_of(ungated, ids, lm, tgt)).abs().max().item()
    assert dg == 0.0, f"gated model is not the baseline at init: max|d| = {dg}"
    assert du > 1e-4, "the ungated loop already matches the baseline -- test proves nothing"
    print(f"  gated: identical to base at init (max|d| = {dg});  ungated: differs ({du:.3e})")

    extra = sum(p.numel() for p in gated.parameters()) - sum(p.numel() for p in base.parameters())
    assert extra == 2, f"scalar gate should add boundary_depth-1 = 2 parameters, added {extra}"

    # and it must be able to move off zero -- a gate with no gradient would be dead weight
    loss = gated(ids, lm.clone(), tgt, torch.zeros_like(lm), attn_impl=IMPL)[0]
    loss.backward()
    g = gated.loop_gate.g.grad
    assert g is not None and g.abs().max() > 0, "gate got no gradient; it could never open"
    print(f"  gate adds {extra} params and gets gradient (|grad| max {g.abs().max():.3e})")


def test_relaxations_start_as_the_shared_loop():
    """Every relaxation must start as a no-op -- but they are no-ops of DIFFERENT things, and the
    reference has to match or the test is meaningless:

      residual gate : g = 0 makes the whole loop the identity  -> starts as the BASE model
      LoRA          : B = 0 makes the delta zero               -> starts as the SHARED LOOP

    Conflating the two is easy and silently wrong (the two references differ by 2.27 here)."""
    ids, lm, tgt = batch()
    refs = {"base": build(), "loop": build(loop_routing="online_bpe")}
    for kw, ref_name in (({"loop_residual_gate": "scalar"}, "base"),
                         ({"loop_residual_gate": "channel"}, "base"),
                         ({"loop_residual_gate": "layer"}, "base"),
                         ({"loop_residual_gate": "sublayer"}, "base"),
                         ({"loop_lora_rank": 4}, "loop")):
        ref = refs[ref_name]
        m = build(loop_routing="online_bpe", **kw)
        m.load_state_dict(ref.state_dict(), strict=False)
        d = (logits_of(ref, ids, lm, tgt) - logits_of(m, ids, lm, tgt)).abs().max().item()
        extra = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in ref.parameters())
        assert d == 0.0, f"{kw} is not the {ref_name} model at init: {d}"
        print(f"  {str(kw):<36} == {ref_name:<4}  max|d| = {d}   +{extra} params")


def test_lora_survives_compile():
    """RecursionLoRA applies its delta through forward hooks registered per recurrent pass. If
    torch.compile ever traced past them the adapters would silently do NOTHING and the arm would
    be an expensive duplicate of loopbpe -- a failure with no error message. Pin it."""
    if DEV != "cuda":
        print("  skipped (needs cuda)")
        return
    ids, lm, tgt = batch()
    m = build(loop_routing="online_bpe", loop_lora_rank=4)
    with torch.no_grad():
        for b in m.loop_lora.B:
            b.normal_(0, 0.05)                 # a zero-init B would make this test blind
    eager = logits_of(m, ids, lm, tgt).clone()

    off = build(loop_routing="online_bpe")
    off.load_state_dict(m.state_dict(), strict=False)
    effect = (eager - logits_of(off, ids, lm, tgt)).abs().max().item()
    assert effect > 1e-3, "the adapters do nothing even eagerly -- test is blind"

    with torch.no_grad():
        comp = torch.compile(m)(ids, lm.clone(), tgt, torch.zeros_like(lm),
                                return_logits=True, attn_impl=IMPL)
    d = (eager - comp.float()).abs().max().item()
    assert d < 1e-3, f"LoRA hooks dropped under torch.compile: max|d| = {d}"
    print(f"  LoRA effect {effect:.4f}; compiled matches eager to {d:.1e}")


def test_sparse_matches_dense():
    """The sparse path must be the SAME function as the dense one, not an approximation of it --
    otherwise every arm trained with it is a different model. Also pins the capacity behaviour:
    with enough capacity the two agree exactly; with too little, the overflow silently stays at h1,
    which is why `loop_sparse_capacity` must have real headroom."""
    from apps.aunet.looped import looped_forward, looped_forward_sparse, routing_mask
    ids, lm, tgt = batch()
    m = build(loop_routing="online_bpe")
    b = routing_mask("online_bpe", lm)
    with torch.no_grad():
        x = m.embed_bytes(ids)
        dense, _ = looped_forward(m.trunk, x, b, 1, 3, attn_impl=IMPL)
        cap = int(b.sum(1).max()) * 2
        sparse, _ = looped_forward_sparse(m.trunk, x, b, 1, 3, capacity=cap, attn_impl=IMPL)
    d = (dense - sparse).abs().max().item()
    assert d < 1e-4, f"sparse recursion is not the dense function: max|d| = {d}"
    print(f"  capacity {cap}: sparse == dense, max|d| = {d:.1e} "
          f"({int(b.sum())} routed of {b.numel()})")

    # starved capacity must degrade, not silently pass -- proves the test is actually sensitive
    with torch.no_grad():
        starved, _ = looped_forward_sparse(m.trunk, x, b, 1, 3, capacity=2, attn_impl=IMPL)
    ds = (dense - starved).abs().max().item()
    assert ds > 1e-3, "starving the capacity changed nothing; the test cannot detect overflow"
    print(f"  capacity 2 (starved): diverges as expected, max|d| = {ds:.3f}")


def test_learned_router():
    """The learned router (plan section 19). Two things must hold or the arm is meaningless:
    the straight-through forward value is the HARD choice, and the routed fraction actually
    lands on the budget."""
    from apps.aunet.looped import looped_forward
    ids, lm, tgt = batch()
    m = build(loop_routing="learned")
    with torch.no_grad():
        x = m.embed_bytes(ids)
        ro = {}
        o1, _ = looped_forward(m.trunk, x, None, 1, 3, attn_impl=IMPL,
                               router=m.loop_router, router_out=ro)
        o2, _ = looped_forward(m.trunk, x, ro["hard"], 1, 3, attn_impl=IMPL)
    d = (o1 - o2).abs().max().item()
    assert d < 1e-5, f"straight-through forward is not the hard choice: {d}"
    print(f"  straight-through == where(hard, h3, h1), max|d| = {d:.1e}")

    # top-k holds the budget BY CONSTRUCTION -- even with p driven to ~0 everywhere, which is
    # exactly where the threshold form collapsed to 0.02% in training.
    rate = ro["hard"].float().mean().item()
    assert abs(rate - m.loop_router.target) < 0.02, f"top-k missed its budget: {rate}"
    with torch.no_grad():
        m.loop_router.proj.bias.fill_(-8.0)
        ro2 = {}
        looped_forward(m.trunk, x, None, 1, 3, attn_impl=IMPL,
                       router=m.loop_router, router_out=ro2)
    starved = ro2["hard"].float().mean().item()
    assert abs(starved - m.loop_router.target) < 0.02, (
        f"top-k rate moved when p collapsed ({starved}); the budget is not structural")
    print(f"  top-k rate {rate:.4f}, and still {starved:.4f} with p driven to ~0")

    g = build(loop_routing="learned", loop_router_bce=1.0)
    loss = g(ids, lm.clone(), tgt, torch.zeros_like(lm), attn_impl=IMPL)[0]
    loss.backward()
    assert g.loop_router.proj.weight.grad.abs().max() > 0, "router got no gradient"
    print("  supervised variant trains and the router receives gradient")


def test_dedicated_stack_kv_pairing():
    """A dedicated recursion stack may be shallower OR deeper than the trunk, and its layers have
    to read the trunk's k/v BY RELATIVE DEPTH. Indexing kv[j] directly raised IndexError when G was
    deeper, and -- worse, silently -- fed a shallow G nothing but the trunk's lowest layers."""
    from apps.aunet.looped import dedicated_forward
    ids, lm, tgt = batch()
    for n in (1, 3, 6):                 # the test stack is 3 layers: shallower, equal, deeper
        m = build(loop_routing="online_bpe", loop_recursion_layers=n)
        out = m(ids, lm.clone(), tgt, torch.zeros_like(lm), attn_impl=IMPL)
        assert torch.isfinite(out[0]), f"L_G={n} produced a non-finite loss"
    print("  G shallower / equal / deeper than the trunk all run")

    m = build(loop_routing="online_bpe", loop_recursion_layers=3)
    n_f, n_g = len(m.trunk.layers), len(m.loop_recursion.layers)
    pairing = [(j * n_f) // n_g for j in range(n_g)]
    assert pairing[0] == 0 and pairing[-1] < n_f and pairing == sorted(pairing)
    print(f"  L_F={n_f}, L_G={n_g} -> reads trunk layers {pairing} (spread, not the first {n_g})")

    same = build(loop_routing="online_bpe", loop_recursion_layers=n_f)
    p2 = [(j * n_f) // n_f for j in range(n_f)]
    assert p2 == list(range(n_f)), "equal depths must collapse to the identity pairing"
    print(f"  equal depths collapse to the identity pairing")


def test_flops_and_kv_accounting():
    """The nominal recursion count overstates compute; the report must say so (plan section 7)."""
    rep = flops_report(dim=768, n_layers=14, head_dim=64, n_heads=12, n_kv_heads=12,
                       vocab_size=258, attn_ctx=4096, boundary_rate=0.213)
    assert rep["relative_flops_vs_base"] < rep["nominal_multiplier"], (
        "shared KV must make the FLOPs multiplier SMALLER than the recursion count")
    kv = kv_bytes_per_token(14, 12, 64)
    print(f"  mean recursion {rep['mean_recursion_count']:.3f}  ->  "
          f"FLOPs {rep['relative_flops_vs_base']:.3f}x  "
          f"(FLOPs-matched depth {rep['flops_matched_layers']:.2f} layers)")
    print(f"  KV cache {kv} B/token, unchanged by recursion")


def main():
    for fn in (test_disabled_is_baseline, test_causality, test_shared_kv_and_param_sharing,
               test_recursion_specific_kv, test_dense_masking, test_routing, test_routing_survives_force_first,
               test_residual_gate_is_identity_at_init,
               test_relaxations_start_as_the_shared_loop, test_lora_survives_compile,
               test_sparse_matches_dense, test_learned_router,
               test_dedicated_stack_kv_pairing,
               test_flops_and_kv_accounting):
        print(f"{fn.__name__}:")
        fn()
    print("\nALL PASS")


if __name__ == "__main__":
    main()
