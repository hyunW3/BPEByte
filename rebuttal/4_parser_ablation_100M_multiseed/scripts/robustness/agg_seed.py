"""100M parser ablation: paper robustness axes (PBP/Noise/Typo/Despace) + S-NIAH, with paired bootstrap CIs.

Axis definitions follow scripts/probes/paper_robustness_tables.py (the 1B main table):
  tasks T4 = HellaSwag / ARC-E / ARC-C / PIQA; metric acc_norm (PIQA acc); PBP acc on every task.
  Noise  : mean over the 5 strategies, region "both"        (<t>_noise_<s>_both)
  Typo   : mean over 4 edits x {char, word}, region "both"  (<t>_typoboth_<op>_<lvl>)
  Despace: all spaces removed from context and options      (despace_mc_<t>_despaceall vs _clean)
  PBP    : canonical -> shifted space                        (pbp_mc_<t>_{canonical,space})
  axis value = mean over the four tasks of |perturbed - clean| (pp).
S-NIAH: exact recall, mean of S-NIAH-1/2/3 over 0.5k/1k/2k/4k (250 items per cell).
CIs: paired item bootstrap (B=2000, seed 0) with the same item indices for every arm; Delta = arm - OnlineBPE.
PBP per-item from the PBP_BITS=1 rerun (out/pbp/<arm>), identical aggregate values to the first run.

  python aggregate.py --out_dir <dir with {noise_pbp,typo,despace}/<arm>/results.json, niah/<arm>.items.jsonl>
"""
import argparse, collections, json, os, statistics as st
import numpy as np

T4 = ("hellaswag", "arc_easy", "arc_challenge", "piqa")
NOISE = ("antspeak", "drop", "randomcase", "repeat", "uppercase")
TYPO = [f"{o}_{l}" for o in ("delete", "swap", "key", "insert") for l in ("char", "word")]
ARMS = [  # (arm, label, group)
    ("rg_snapshot_repro", "OnlineBPE (Llama 3, 128K)", "Boundary rule"),
    ("rg_off1", "boundary +1", "Boundary rule"),
    ("rg_off2", "boundary +2", "Boundary rule"),
    ("stride4p57", "Fixed Pattern", "Boundary rule"),
    ("lb_aunet_100M", "AUNet (whitespace)†", "Boundary rule"),
    ("aunet_wcap9", "AUNet + regex cap 9", "Boundary rule"),
    ("aunet_bcap10", "AUNet + fixed cap 10 B", "Boundary rule"),
    ("lb_rg_100M", "OnlineBPE (Llama 3, 128K)†", "Boundary rule"),
    ("rg_llama3_V32k", "Llama 3 (32K)", "OnlineBPE vocabulary"),
    ("rg_gpt2", "GPT-2 (50K)", "OnlineBPE vocabulary"),
    ("rg_qwen2", "Qwen3 (152K)", "OnlineBPE vocabulary"),
    ("rg_o200k", "GPT-4o (200K)", "OnlineBPE vocabulary"),
    ("rg_randtrie_mcr", "N-gram vocab (44.5K)", "OnlineBPE vocabulary"),
    ("rg_lzw", "LZW vocab (74.6K)", "OnlineBPE vocabulary"),
    ("rg_lz78", "LZ78 vocab (90.6K)", "OnlineBPE vocabulary"),
]
BASE = "rg_snapshot_repro"
AXES = ("pbp", "noise", "typo", "despace")
KEYS = ("clean", "pbp", "noise", "typo", "despace", "niah")


def metric(t, axis):
    return "acc" if (axis == "pbp" or t == "piqa") else "acc_norm"


def per_item(samples, key, m):
    return {s["doc_id"]: float(s[m]) for s in samples.get(key, [])}


def load_arm(od, arm):
    """axis -> task -> (clean[n], pert[n]) per-item arrays on a common item order."""
    out = {}
    f = {s: f"{od}/{s}/{arm}/results.json" for s in ("noise_pbp", "typo", "despace")}
    if os.path.exists(f["noise_pbp"]):
        j = json.load(open(f["noise_pbp"])); S = j.get("samples", {}); R = j["results"]
        out["noise"], out["pbp"] = {}, {}
        for t in T4:
            m = metric(t, "noise"); c = per_item(S, t, m); ids = sorted(c)
            P = [per_item(S, f"{t}_noise_{s}_both", m) for s in NOISE]
            if c and all(P):
                out["noise"][t] = (np.array([c[i] for i in ids]), np.array([st.mean(p[i] for p in P) for i in ids]))
            pc, pp = R.get(f"pbp_mc_{t}_canonical"), R.get(f"pbp_mc_{t}_space")
            if pc and pp:
                out["pbp"][t] = (pc["acc"], pp["acc"])
    if os.path.exists(f["typo"]):
        j = json.load(open(f["typo"])); S = j.get("samples", {}); out["typo"] = {}
        for t in T4:
            m = metric(t, "typo"); c = per_item(S, t, m); ids = sorted(c)
            P = [per_item(S, f"{t}_typoboth_{v}", m) for v in TYPO]
            if c and all(P):
                out["typo"][t] = (np.array([c[i] for i in ids]), np.array([st.mean(p[i] for p in P) for i in ids]))
    if os.path.exists(f["despace"]):
        R = json.load(open(f["despace"]))["results"]; out["despace"] = {}
        for t in T4:
            m = metric(t, "despace"); c, p = R.get(f"despace_mc_{t}_clean"), R.get(f"despace_mc_{t}_despaceall")
            if c and p and "bits" in c:
                out["despace"][t] = (np.array(c["bits"][m], float), np.array(p["bits"][m], float))
    pf = f"{od}/pbp/{arm}/results.json"   # per-item PBP rerun (PBP_BITS=1); replaces the aggregate-only values
    if os.path.exists(pf):
        R = json.load(open(pf))["results"]; out["pbp"] = {}
        for t in T4:
            c, p = R.get(f"pbp_mc_{t}_canonical"), R.get(f"pbp_mc_{t}_space")
            if c and p and "bits" in c:
                out["pbp"][t] = (np.array(c["bits"]["acc"], float), np.array(p["bits"]["acc"], float))
    nf = f"{od}/niah/{arm}.items.jsonl"
    if os.path.exists(nf) and os.path.getsize(nf):
        cells = collections.defaultdict(list)
        for l in open(nf):
            r = json.loads(l); cells[r["cell"]].append(r["exact"])
        out["niah"] = {k: np.array(v, float) for k, v in cells.items()}
    return out


def value(A, k, bi=None):
    """statistic k for arm data A; bi = bootstrap indices {(axis|'niah', task|cell): idx} or None."""
    if k == "niah":
        d = A.get("niah")
        if not d or len(d) < 12:
            return None
        per = collections.defaultdict(list)
        for c, v in d.items():
            per[c.split("/")[0]].append(100 * (v[bi[("niah", c)]] if bi else v).mean())
        return float(np.mean([np.mean(v) for v in per.values()]))
    ax = "noise" if k == "clean" else k
    d = A.get(ax)
    if not d or len(d) < 4:
        return None
    vals = []
    for t in T4:
        c, p = d[t]
        if ax == "pbp" and np.ndim(c) == 0:   # aggregate-only fallback: point value, no CI
            if bi:
                return None
            vals.append(100 * abs(p - c)); continue
        ii = bi[(ax, t)] if bi else slice(None)
        vals.append(100 * c[ii].mean() if k == "clean" else 100 * abs(p[ii].mean() - c[ii].mean()))
    return float(np.mean(vals))


def niah_tasks(A):
    d = A.get("niah") or {}
    per = collections.defaultdict(list)
    for c, v in d.items():
        per[c.split("/")[0]].append(100 * v.mean())
    return {k: float(np.mean(v)) for k, v in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    data = {arm: load_arm(a.out_dir, arm) for arm, _, _ in ARMS}
    base = data[BASE]
    sizes = {}
    for arm_d in data.values():   # item counts per (axis, task) / niah cell (identical across arms)
        for ax in ("pbp", "noise", "typo", "despace"):
            for t, (c, _) in arm_d.get(ax, {}).items():
                if np.ndim(c):
                    sizes[(ax, t)] = len(c)
        for c, v in arm_d.get("niah", {}).items():
            sizes[("niah", c)] = len(v)
    rng = np.random.default_rng(0)
    BI = [{key: rng.integers(0, n, n) for key, n in sorted(sizes.items())} for _ in range(a.B)]
    base_pt = {k: value(base, k) for k in KEYS}
    base_b = {k: [value(base, k, bi) for bi in BI] for k in KEYS} if base else {}
    out = {}
    for arm, label, grp in ARMS:
        A = data[arm]
        if not A:
            continue
        r = {k: value(A, k) for k in KEYS}
        ci, dl = {}, {}
        for k in KEYS:
            if r[k] is None:
                continue
            xs = np.array([value(A, k, bi) for bi in BI])
            lo, hi = np.percentile(xs, [2.5, 97.5]); ci[k] = float((hi - lo) / 2)
            if arm != BASE and base_pt.get(k) is not None:
                ds = xs - np.array(base_b[k])
                dlo, dhi = np.percentile(ds, [2.5, 97.5])
                dl[k] = [float(r[k] - base_pt[k]), float(dlo), float(dhi)]
        ax4 = [r[x] for x in AXES]
        r["avg4"] = float(np.mean(ax4)) if all(v is not None for v in ax4) else None
        out[arm] = {"label": label, "group": grp, **r, "niah_tasks": niah_tasks(A), "ci": ci, "delta": dl}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    f = lambda v, nd=1: "--" if v is None else f"{v:.{nd}f}"
    print(f"{'arm':30} {'clean':>6} {'PBP':>5} {'Noise':>6} {'Typo':>6} {'Desp':>6} {'Avg':>5} {'SNIAH':>6}  S1/S2/S3")
    for arm, r in out.items():
        nt = r["niah_tasks"]
        print(f"{r['label'][:30]:30} {f(r['clean']):>6} {f(r['pbp'],2):>5} {f(r['noise']):>6} {f(r['typo']):>6} "
              f"{f(r['despace']):>6} {f(r['avg4']):>5} {f(r['niah']):>6}  "
              + "/".join(f(nt.get(k)) for k in ("sniah1", "sniah2", "sniah3")))


if __name__ == "__main__":
    main()
