"""Boundary / patch-length statistics for the despace-MC robustness probe (AU-Net vs BPEByte).

Replays the EXACT (context, continuation) pairs eval_despace_mc scores and runs them through each
checkpoint's own RegexPool (the same `get_levels_mask` call the default loglikelihood path makes on
BOS+context+continuation), without loading any weights. For every (model, task, variant, region) it
reports how despacing changes the patching the model sees:

  bytes, patches, bytes/patch     -- stage-2 sequence length and compression
  byte-weighted patch length      -- mean length of the patch a random byte sits in
  p50/p90/p99/max, frac>=8/16/32  -- patch-length distribution
  cut recall / precision vs clean -- boundaries projected onto the SPACE-FREE skeleton (identical for
                                     clean and despaced text), so "did this clean boundary survive
                                     despacing" needs no alignment
  Jaccard of patch sets vs clean  -- fraction of skeleton patches (start,end) shared with clean

Regions: ctx (prompt), ans (continuation incl. its leading space), all. A patch is assigned to the
region of its first byte. The BOS slot is excluded everywhere.

Placement: a mask=1 at byte i means "cut AFTER i" for the word/end placement (AU-Net) and "cut BEFORE
i" for bpe_online_placement=root (BPEByte). Both are converted to cut-between-bytes before measuring.

With --bits <dir> (a DESPACE_BITS=1 eval dump holding <arm>/results.json), also bins items by their
context cut recall and reports clean->variant accuracy per bin (does boundary loss predict failure?).

    PYTHONPATH=<lingua> python apps/aunet/despace_patch_stats.py --out <dir> [--bits <dir>] \
        --model aunet=<consolidated> --model bpebyte=<consolidated>

Env: same DESPACE_TASKS / DESPACE_PROBS / DESPACE_ANSWER / DESPACE_FULL / DESPACE_SEED as the eval.
"""
import argparse
import json
import os
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from apps.aunet.data.regex_cutting import RegexArgs, RegexPool
from apps.aunet.eval_despace_mc import DESPACE_TASKS, VARIANT_SPEC, VARIANTS, _build, _items_for
from apps.aunet.generate import dataclass_from_dict
from lingua.tokenizer import build_tokenizer

SPACE = (0x20, 0x09)
_POOL = _TOK = _CUT_AFTER = None


def _init(params_path):
    global _POOL, _TOK, _CUT_AFTER
    p = json.load(open(params_path))
    args = dataclass_from_dict(RegexArgs, p["data"]["regex"], strict=False)
    _POOL = RegexPool(args)
    _TOK = build_tokenizer(p["data"]["tokenizer"]["name"], p["data"]["tokenizer"]["path"])
    online_root = getattr(args, "bpe_online", False) and getattr(args, "bpe_online_placement", "") == "root"
    _CUT_AFTER = not online_root


def _segment(ctx, cont):
    """-> (text bytes, ctx byte count, sorted cut positions c meaning 'cut between byte c-1 and c')."""
    toks = _TOK.encode(ctx + cont, add_bos=True, add_eos=False)
    mask = _POOL.get_levels_mask(toks)
    nb = 0
    while nb < len(toks) and toks[nb] >= 256:              # peel BOS (its own slot, not text)
        nb += 1
    body = toks[nb:]
    m = mask[nb:]
    n = len(body)
    shift = 1 if _CUT_AFTER else 0
    cuts = sorted({i + shift for i, b in enumerate(m) if b and 0 < i + shift < n})
    n_ctx = len(ctx.encode("utf-8"))
    return body, n_ctx, cuts


def _skeleton_cuts(body, cuts):
    """Project byte cuts onto the space-free skeleton: cut k = between skeleton chars k-1 and k."""
    pre = np.zeros(len(body) + 1, dtype=np.int64)          # pre[i] = #non-space bytes in body[:i]
    pre[1:] = np.cumsum([b not in SPACE for b in body])
    tot = int(pre[-1])
    return {int(pre[c]) for c in cuts if 0 < pre[c] < tot}, tot


def _patches(n, cuts):
    edges = [0] + cuts + [n]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]


def _item_stats(job):
    """All variants for one item: per (variant, choice) raw measurements."""
    task, idx, item = job
    out = {}
    for v in VARIANTS:
        rows = []
        for ctx, cont in _build(item, v, idx):
            body, n_ctx, cuts = _segment(ctx, cont)
            pats = _patches(len(body), cuts)
            sk, sk_len = _skeleton_cuts(body, cuts)
            pre = np.zeros(len(body) + 1, dtype=np.int64)
            pre[1:] = np.cumsum([b not in SPACE for b in body])
            sk_ctx = int(pre[n_ctx])
            rows.append({
                "n": len(body), "n_ctx": n_ctx,
                "len_ctx": [e - s for s, e in pats if s < n_ctx],
                "len_ans": [e - s for s, e in pats if s >= n_ctx],
                "sk": sk, "sk_ctx": sk_ctx, "sk_len": sk_len,
                "sk_pat": _sk_patches(sk, sk_len),
            })
        out[v] = rows
    # skeleton comparison vs clean (same choice index; skeletons are identical by construction)
    res = {}
    for v, rows in out.items():
        agg = []
        for r, c in zip(rows, out["clean"]):
            assert r["sk_len"] == c["sk_len"], "despace must only delete spaces"
            reg = {}
            for name, lo, hi in (("ctx", 0, c["sk_ctx"]), ("ans", c["sk_ctx"], c["sk_len"]),
                                 ("all", 0, c["sk_len"])):
                ci = {k for k in c["sk"] if lo < k < hi}
                vi = {k for k in r["sk"] if lo < k < hi}
                cp = {p for p in c["sk_pat"] if lo <= p[0] < hi}
                vp = {p for p in r["sk_pat"] if lo <= p[0] < hi}
                reg[name] = (len(ci & vi), len(ci), len(vi), len(cp & vp), len(cp | vp))
            agg.append({"n": r["n"], "n_ctx": r["n_ctx"], "len_ctx": r["len_ctx"],
                        "len_ans": r["len_ans"], "cmp": reg})
        res[v] = agg
    return task, idx, res


def _sk_patches(sk, sk_len):
    e = [0] + sorted(sk) + [sk_len]
    return {(e[i], e[i + 1]) for i in range(len(e) - 1)}


def _summ(lengths, n_bytes, n_items):
    L = np.asarray(lengths, dtype=np.float64)
    if L.size == 0:
        return {}
    return {
        "bytes_per_item": n_bytes / n_items, "patches_per_item": L.size / n_items,
        "bytes_per_patch": L.sum() / L.size, "byte_weighted_len": float((L * L).sum() / L.sum()),
        "p50": float(np.percentile(L, 50)), "p90": float(np.percentile(L, 90)),
        "p99": float(np.percentile(L, 99)), "max": int(L.max()),
        "frac_ge8": float((L >= 8).mean()), "frac_ge16": float((L >= 16).mean()),
        "frac_ge32": float((L >= 32).mean()),
        "bytes_in_ge16": float(L[L >= 16].sum() / L.sum()),
    }


def aggregate(per_item):
    """per_item[task][idx][variant] -> rows. Choice-level pooling; items weight equally per task."""
    table = {}
    hist = {}
    for task in list(per_item) + ["avg"]:
        for v in VARIANTS:
            L = {"ctx": [], "ans": [], "all": []}
            nb = {"ctx": 0, "ans": 0, "all": 0}
            cmp = defaultdict(lambda: np.zeros(5))
            n_seq = 0
            tasks = [task] if task != "avg" else list(per_item)
            for t in tasks:
                for idx, res in per_item[t].items():
                    for r in res[v]:
                        n_seq += 1
                        L["ctx"] += r["len_ctx"]; L["ans"] += r["len_ans"]
                        L["all"] += r["len_ctx"] + r["len_ans"]
                        nb["ctx"] += r["n_ctx"]; nb["ans"] += r["n"] - r["n_ctx"]; nb["all"] += r["n"]
                        for reg, x in r["cmp"].items():
                            cmp[reg] += np.asarray(x)
            for reg in ("ctx", "ans", "all"):
                s = _summ(L[reg], nb[reg], max(n_seq, 1))
                keep, nc, nv, pint, puni = cmp[reg]
                s.update({"cut_recall": keep / nc if nc else None,
                          "cut_precision": keep / nv if nv else None,
                          "patch_jaccard": pint / puni if puni else None,
                          "n_seq": n_seq})
                table[f"{task}/{v}/{reg}"] = s
            if task == "avg":
                c = np.bincount(np.minimum(np.asarray(L["ctx"], dtype=np.int64), 64), minlength=65)
                hist[v] = c.tolist()
    return table, hist


# The paper's metric convention for the robustness axes: acc_norm on HellaSwag/ARC, acc on PIQA/BoolQ.
PAPER_METRIC = {"hellaswag": "acc_norm", "arc_easy": "acc_norm", "arc_challenge": "acc_norm",
                "piqa": "acc", "boolq": "acc"}


def flip_by_recall(per_item, bits_results, variants, metric="acc_norm", nbins=4):
    """Does boundary loss predict failure? Per item, cut recall vs clean over the region the variant
    corrupts (ctx / ans / all; pooled over choices). Quartiles are taken WITHIN each task (recall
    levels differ a lot by task, which would otherwise confound bins with task difficulty), then the
    same quartile is pooled across tasks. Spearman(recall, variant-minus-clean `metric`) likewise is
    computed per task and n-weighted. metric="paper" uses PAPER_METRIC per task."""
    out = {}
    for v in variants:
        if v == "clean":
            continue
        _, dctx, dans = VARIANT_SPEC[v]
        reg = "all" if (dctx and dans) else ("ctx" if dctx else "ans")
        acc = defaultdict(lambda: np.zeros(4))   # bin -> [n, sum recall, clean, variant]
        rho, rho_n = 0.0, 0
        for task, items in per_item.items():
            b = bits_results.get(f"despace_mc_{task}_{v}", {}).get("bits")
            b0 = bits_results.get(f"despace_mc_{task}_clean", {}).get("bits")
            if not b or not b0:
                continue
            mk = PAPER_METRIC[task] if metric == "paper" else metric
            rec, c0, c1 = [], [], []
            for idx in sorted(items):
                if idx >= len(b[mk]):
                    continue
                k = sum(r["cmp"][reg][0] for r in items[idx][v]); n = sum(r["cmp"][reg][1] for r in items[idx][v])
                if n == 0:
                    continue
                rec.append(k / n); c0.append(b0[mk][idx]); c1.append(b[mk][idx])
            if len(rec) < nbins:
                continue
            rec, c0, c1 = map(np.asarray, (rec, c0, c1))
            rk = _avg_rank(rec)
            bins = np.minimum((rk * nbins / len(rec)).astype(int), nbins - 1)
            for i in range(nbins):
                sel = bins == i
                acc[i] += [sel.sum(), rec[sel].sum(), c0[sel].sum(), c1[sel].sum()]
            if rec.std() > 0 and (c1 - c0).std() > 0:
                rho += len(rec) * float(np.corrcoef(rk, _avg_rank(c1 - c0))[0, 1]); rho_n += len(rec)
        if not acc:
            continue
        rows = [{"quartile": i + 1, "n": int(x[0]), "mean_recall": x[1] / x[0],
                 "clean": x[2] / x[0], "variant": x[3] / x[0],
                 "delta": (x[3] - x[2]) / x[0]} for i, x in sorted(acc.items()) if x[0]]
        out[v] = {"region": reg, "metric": metric,
                  "spearman_recall_vs_flip": rho / rho_n if rho_n else None, "bins": rows}
    return out


def _avg_rank(x):
    """0-based ranks with ties averaged."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(len(x))
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def report(summary):
    """Markdown tables: per region, one row per (model, variant); 'avg' pools all tasks' choices."""
    cols = [("B/item", "bytes_per_item", 1), ("patches", "patches_per_item", 1),
            ("B/patch", "bytes_per_patch", 2), ("bw-len", "byte_weighted_len", 1),
            ("p90", "p90", 0), ("max", "max", 0), (">=16", "frac_ge16", 3),
            ("cut R", "cut_recall", 3), ("cut P", "cut_precision", 3), ("patch J", "patch_jaccard", 3)]
    lines = []
    for task in list(summary["tasks"]) + ["avg"]:
        for reg in ("ctx", "ans", "all"):
            lines += [f"\n### {task} / {reg}\n", "| model | variant | " + " | ".join(c[0] for c in cols) + " |",
                      "|---" * (len(cols) + 2) + "|"]
            for m, d in summary["models"].items():
                for v in summary["variants"]:
                    s = d["table"].get(f"{task}/{v}/{reg}", {})
                    cells = ["-" if s.get(k) is None else (f"{s[k]:.{p}f}" if p else f"{s[k]:.0f}")
                             for _, k, p in cols]
                    lines.append(f"| {m} | {v} | " + " | ".join(cells) + " |")
    for m, d in summary["models"].items():
        for metric, per_v in d.get("recall_vs_acc", {}).items():
            for v, r in per_v.items():
                sp = r["spearman_recall_vs_flip"]
                lines += [f"\n### {m} / {v}: {r['region']} cut-recall within-task quartile vs {metric} "
                          f"(spearman recall~delta = {'-' if sp is None else f'{sp:+.3f}'})\n",
                          "| quartile | n | mean recall | clean | variant | delta |", "|---|---|---|---|---|---|"]
                lines += [f"| Q{b['quartile']} | {b['n']} | {b['mean_recall']:.3f} | {b['clean']:.3f} | "
                          f"{b['variant']:.3f} | {b['delta']:+.3f} |" for b in r["bins"]]
    return "\n".join(lines) + "\n"


BYV_COLS = ["bytes_per_item", "patches_per_item", "bytes_per_patch", "byte_weighted_len", "p50", "p90",
            "p99", "max", "frac_ge8", "frac_ge16", "frac_ge32", "bytes_in_ge16", "cut_recall",
            "cut_precision", "patch_jaccard"]
ACC_COLS = ["acc", "acc_norm", "delta_acc", "delta_acc_norm"]


def write_by_variant(summary, out):
    """Variant-major records: one row per (model, variant, task, region) with the variant's spec
    (removal prob, which regions are despaced), patch stats, patch-count change vs clean and, where
    the bits eval scored that variant, its accuracy. -> patch_stats_by_variant.{csv,md}."""
    import csv
    rows = []
    for m, d in summary["models"].items():
        for v in summary["variants"]:
            prob, dctx, dans = VARIANT_SPEC[v]
            for t in list(summary["tasks"]) + ["avg"]:
                acc = d.get("acc", {}).get(f"{t}/{v}", {})
                for reg in ("ctx", "ans", "all"):
                    s = d["table"].get(f"{t}/{v}/{reg}", {})
                    c = d["table"].get(f"{t}/clean/{reg}", {})
                    rel = (s["patches_per_item"] / c["patches_per_item"] - 1
                           if s.get("patches_per_item") and c.get("patches_per_item") else None)
                    rows.append({"model": m, "variant": v, "p": prob, "despace_ctx": int(dctx),
                                 "despace_ans": int(dans), "task": t, "region": reg,
                                 **{k: s.get(k) for k in BYV_COLS}, "patches_rel_clean": rel,
                                 **{k: acc.get(k) for k in ACC_COLS}})
    with open(os.path.join(out, "patch_stats_by_variant.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def fmt(x, p=2, sign=False, scale=1):
        return "-" if x is None else (f"{x * scale:+.{p}f}" if sign else f"{x * scale:.{p}f}")
    lines = ["# Despace patch statistics by variant\n",
             "All tasks pooled (choice-level); accuracy = macro avg over tasks, only where the bits eval "
             "scored the variant. Regions: ctx = prompt, ans = continuation, all = both. cut R/P and "
             "patch J are vs clean on the space-free skeleton.\n"]
    for v in summary["variants"]:
        prob, dctx, dans = VARIANT_SPEC[v]
        where = "+".join(n for n, f in (("ctx", dctx), ("ans", dans)) if f) or "none"
        lines += [f"\n## {v}  (p={prob:g}, despaced: {where})\n",
                  "| model | region | patches | vs clean | B/patch | bw-len | p90 | max | >=16 | cut R | cut P | patch J |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        avg = [r for r in rows if r["variant"] == v and r["task"] == "avg"]
        for r in avg:
            lines.append(f"| {r['model']} | {r['region']} | {fmt(r['patches_per_item'], 1)} | "
                         f"{fmt(r['patches_rel_clean'], 1, True, 100)}% | {fmt(r['bytes_per_patch'])} | "
                         f"{fmt(r['byte_weighted_len'], 1)} | {fmt(r['p90'], 0)} | {fmt(r['max'], 0)} | "
                         f"{fmt(r['frac_ge16'], 3)} | {fmt(r['cut_recall'], 3)} | "
                         f"{fmt(r['cut_precision'], 3)} | {fmt(r['patch_jaccard'], 3)} |")
        accs = [r for r in avg if r["region"] == "all" and r["acc"] is not None]
        if accs:
            lines += ["", "| model | acc | acc_norm | Δacc | Δacc_norm |", "|---|---|---|---|---|"]
            lines += [f"| {r['model']} | {fmt(r['acc'], 1, scale=100)} | {fmt(r['acc_norm'], 1, scale=100)} | "
                      f"{fmt(r['delta_acc'], 1, True, 100)} | {fmt(r['delta_acc_norm'], 1, True, 100)} |"
                      for r in accs]
    open(os.path.join(out, "patch_stats_by_variant.md"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=<consolidated ckpt dir>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--bits", default=None, help="despace eval dump dir with <name>/results.json")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = {t: _items_for(t, a.limit) for t in DESPACE_TASKS}
    jobs = [(t, i, it) for t, its in items.items() for i, it in enumerate(its)]
    summary = {"tasks": DESPACE_TASKS, "variants": list(VARIANTS),
               "n_items": {t: len(v) for t, v in items.items()}, "models": {}}
    for spec in a.model:
        name, ck = spec.split("=", 1)
        per_item = defaultdict(dict)
        with Pool(a.workers, initializer=_init, initargs=(os.path.join(ck, "params.json"),)) as pool:
            for task, idx, res in pool.imap_unordered(_item_stats, jobs, chunksize=8):
                per_item[task][idx] = res
        table, hist = aggregate(per_item)
        m = {"ckpt": ck, "table": table, "ctx_len_hist_avg": hist}
        rb = os.path.join(a.bits, name, "results.json") if a.bits else None
        if rb and os.path.exists(rb):
            bits_res = json.load(open(rb))["results"]
            m["recall_vs_acc"] = {k: flip_by_recall(per_item, bits_res, VARIANTS, metric=k)
                                  for k in ("acc", "acc_norm", "paper")}
            m["acc"] = {f"{t}/{v}": {k: x for k, x in bits_res[f"despace_mc_{t}_{v}"].items() if k != "bits"}
                        for t in list(DESPACE_TASKS) + ["avg"] for v in VARIANTS
                        if f"despace_mc_{t}_{v}" in bits_res}
        summary["models"][name] = m
        print(f"[{name}] done", flush=True)
    json.dump(summary, open(os.path.join(a.out, "patch_stats.json"), "w"), indent=1)
    open(os.path.join(a.out, "patch_stats.md"), "w").write(report(summary))
    write_by_variant(summary, a.out)
    print(os.path.join(a.out, "patch_stats.json"))


if __name__ == "__main__":
    main()
