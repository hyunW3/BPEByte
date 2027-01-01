#!/usr/bin/env python3
"""Analyze probe.jsonl files (probe_sniah_zh.py): where the teacher-forced copy first fails and what is predicted.
  ZH_RUNS=<dir with the run directories> python analyze_probe.py
"""
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from zh_models import RUNS as D, MODELS as _MODELS  # noqa: E402
MODELS = [(lab, run) for lab, run, _, _ in _MODELS]
HEX = set("0123456789abcdef-")


def load(run):
    d = f"{D}/{run}/sniah_zh_probe"
    if not os.path.isdir(d): return None
    s = sorted(os.listdir(d))[-1]; p = f"{d}/{s}/probe.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def ch(b):
    return chr(b) if 32 <= b < 127 else ("\\n" if b == 10 else f"0x{b:02x}")


for lab, run in MODELS:
    R = load(run)
    if R is None: continue
    print(f"\n==================== {lab} ({run}) ====================")
    # 1. accuracy per condition (base cells vs controls)
    by = collections.defaultdict(list)
    for r in R: by[r["cond"]].append(r)
    conds = sorted(by, key=lambda c: (c.split("/")[0], c.split("/")[1].isdigit() is False, c.split("/")[1].zfill(6)))
    print("cond            acc   first-fail position histogram (0 = first answer unit; % of failures)")
    for c in conds:
        rs = by[c]; acc = np.mean([r["exact"] for r in rs]); ff = [r["first_fail"] for r in rs if r["first_fail"] >= 0]
        n = rs[0]["n_units"] if rs else 0
        h = collections.Counter(min(f, 9) for f in ff)
        hs = " ".join(f"{k}{'+' if k == 9 else ''}:{100 * h[k] / max(1, len(ff)):.0f}" for k in sorted(h))
        print(f"{c:14s} {100 * acc:5.1f}  n_units={n:<3d} {hs}")
    # 2. what is predicted at the first failing position (byte models: top-1 byte)
    if "top3" in R[0]:
        for task in ["sniah1", "sniah2", "sniah3"]:
            fails = [r for r in R if r["task"] == task and r["cond"].split("/")[1].isdigit() and r["first_fail"] >= 0]
            cnt = collections.Counter(); kinds = collections.Counter()
            for r in fails:
                b = r["top3"][r["first_fail"]][0][0]; gold = r["units"][r["first_fail"]]
                cnt[ch(b)] += 1
                if chr(b) in HEX and b < 128: kinds["other value char (wrong digit/hex)"] += 1
                elif b >= 0x80: kinds["non-ASCII (CJK / full-width) lead byte"] += 1
                else: kinds["other ASCII"] += 1
            print(f"\n{task}: {len(fails)} failures; top-1 byte at first failure: " +
                  ", ".join(f"{k!r}:{v}" for k, v in cnt.most_common(8)))
            print("   kinds: " + ", ".join(f"{k}={100 * v / max(1, len(fails)):.0f}%" for k, v in kinds.items()))
            # is the wrong digit a value digit that appears in the needle at a NEIGHBOURING position (misaligned copy)?
            shift = collections.Counter()
            for r in fails:
                i = r["first_fail"]; b = r["top3"][i][0][0]; v = r["value"]
                if not (chr(b) in HEX): continue
                pred = chr(b)
                hits = [j - i for j in range(len(v)) if v[j] == pred and j != i]
                shift["copies a value char from offset " + (f"{min(hits, key=abs):+d}" if hits else "none")] += 1
            if shift: print("   wrong value-char source: " + ", ".join(f"{k}={v}" for k, v in shift.most_common(6)))
    # 3. log p(gold) at the first answer unit, exact vs not, and mean logp by position
    base = [r for r in R if r["cond"].split("/")[1].isdigit()]
    lp0 = np.array([r["logp"][0] for r in base])
    print(f"\nmean log p(gold) at answer unit 0: {lp0.mean():.2f}   P(argmax correct at unit 0) = "
          f"{100 * np.mean([r['greedy'][0] for r in base]):.1f}%")
    for task in ["sniah1", "sniah2", "sniah3"]:
        rs = [r for r in base if r["task"] == task]; n = rs[0]["n_units"]
        g = np.array([r["greedy"] for r in rs if r["n_units"] == n])
        print(f"{task}: per-position argmax-correct %: " + " ".join(f"{100 * x:.0f}" for x in g.mean(0)[:40]))
