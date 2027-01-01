#!/usr/bin/env python3
"""BPB (bits-per-byte, ↓ better) per (model, scale), from each run's metrics.jsonl.

Runs are taken from scaling_data.csv (the downstream table) so BPB comes from the SAME
checkpoints/runs as the accuracy figures. BPB = tail-mean(loss/out over last 200 logged
steps) / (ln2 · bytes_per_token). bytes_per_token = 1 for byte models, 4.5483 for Llama
(subword) so both are comparable per byte. Writes scaling_bpb.csv.
"""
import csv, json, math, os, statistics, argparse, collections

RUNS_ROOT = os.environ.get("RUNS_ROOT", "/path/to/workspace/AUNet/runs")
HERE = os.path.dirname(os.path.abspath(__file__))
BYTES_PER_LLAMA_TOK = 4.5483
SCALE_PARAMS = {"100M": 100e6, "300M": 300e6, "760M": 760e6, "1.3B": 1300e6}


def run_from_source(src):
    """.../<run>/<eval_subdir>[/<step>]/results.json -> <run> (relative to runs/)."""
    parts = src.split("/")
    for i, c in enumerate(parts):
        if c.startswith(("eval", "dstream")):
            return "/".join(parts[:i])
    return "/".join(parts[:-1])


def bpb(run_rel, llama):
    f = os.path.join(RUNS_ROOT, run_rel, "metrics.jsonl")
    if not os.path.exists(f):
        return None, None
    rows = [(x["global_step"], x["loss/out"])
            for x in (json.loads(l) for l in open(f))
            if x.get("loss/out") and x.get("global_step")]
    if not rows:
        return None, None
    rows.sort()
    den = math.log(2) * (BYTES_PER_LLAMA_TOK if llama else 1)
    return round(statistics.mean(r[1] for r in rows[-200:]) / den, 4), rows[-1][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_in", default=os.path.join(HERE, "scaling_data.csv"))
    ap.add_argument("--csv_out", default=os.path.join(HERE, "scaling_bpb.csv"))
    a = ap.parse_args()

    # per (model, scale): the run dir used most often in the downstream table
    runs = collections.defaultdict(collections.Counter)
    for row in csv.DictReader(open(a.csv_in)):
        runs[(row["model"], row["scale"])][run_from_source(row["source"])] += 1

    rows = []
    for (model, scale), counter in sorted(runs.items()):
        run_rel = counter.most_common(1)[0][0]
        b, step = bpb(run_rel, llama=(model == "llama"))
        if b is None:
            continue
        rows.append([model, scale, f"{SCALE_PARAMS[scale]:.0f}", b, step, run_rel])

    with open(a.csv_out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "scale", "params", "bpb", "laststep", "run"])
        w.writerows(rows)
    print(f"wrote {a.csv_out}  ({len(rows)} cells)\n")

    print("=== BPB (↓ better) — scale × model ===")
    MODELS = ["llama", "aunet(word)", "bpebyte_rg", "hybrid"]
    d = {(r[0], r[1]): r[3] for r in rows}
    print("  scale |" + "".join(f" {m:>13s}" for m in MODELS))
    for s in SCALE_PARAMS:
        print(f"  {s:5s} |" + "".join(
            f" {d[(m, s)]:13.4f}" if (m, s) in d else f" {'.':>13s}" for m in MODELS))


if __name__ == "__main__":
    main()
