#!/usr/bin/env python3
"""Per-cell / per-task S-NIAH accuracy and depth breakdown from score_items.py outputs.

  python summarize.py scored/*.jsonl            # one file per model (tag = file stem)

Prints, per model: accuracy for every (task, length) cell with a 95% item-bootstrap CI, the task mean over
the 4 lengths (= tab:sniah_full "Mean"), the 3-task mean (= main-table S-NIAH column, original haystacks),
and accuracy by needle-depth quintile (depth 0 = prompt start; the query is at the end).
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    rng = np.random.default_rng(0)
    for p in sys.argv[1:]:
        cells = defaultdict(list)
        for l in open(p):
            r = json.loads(l)
            cells[(r["task"], int(r["length"]))].append((r["depth"], r["exact"]))
        tasks = sorted({t for t, _ in cells})
        lens = sorted({n for _, n in cells})
        print(f"\n== {Path(p).stem}")
        print("task      " + "".join(f"{n:>20}" for n in lens) + "      mean")
        task_means = []
        for t in tasks:
            row, accs = [], []
            for n in lens:
                x = np.array([ok for _, ok in cells[(t, n)]], float)
                bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                accs.append(x.mean())
                row.append(f"{x.mean():.3f} [{lo:.2f},{hi:.2f}]")
            task_means.append(np.mean(accs))
            print(f"{t:10s}" + "".join(f"{c:>20}" for c in row) + f"{np.mean(accs):10.3f}")
        print(f"3-task mean (main-table S-NIAH column): {np.mean(task_means):.3f}")
        print("depth quintile     0.0-0.2  0.2-0.4  0.4-0.6  0.6-0.8  0.8-1.0")
        for t in tasks:
            for n in lens:
                b = defaultdict(list)
                for d, ok in cells[(t, n)]:
                    b[min(int(d * 5), 4)].append(ok)
                print(f"{t}/{n:<10}" + "".join(f"{np.mean(b[k]):9.2f}" for k in range(5)))


if __name__ == "__main__":
    main()
