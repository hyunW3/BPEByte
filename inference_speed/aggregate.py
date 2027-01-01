"""Latency CI from R independent repetitions (rep*/), in the units of tab:throughput_1b.

Per repetition each model gives one prefill value (ms/KiB = mean forward ms / input KiB) and one decode value
(ms/byte). CI = mean over reps +- t_{0.975,R-1} * sd / sqrt(R)  (between-run CI: process restart, compile,
graph capture, clocks). For reference, 'within' is the half-width of a 95% bootstrap over the timed iterations
(prefill) / decode steps of rep 1 alone, i.e. timing jitter only.
"""
import glob, json, math, os, random, statistics, sys

D = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()   # directory holding rep1/, rep2/, ... (run_ci.sh CI_OUT)
KIB_BYTE, KIB_LLAMA = 72.0, 69.8   # 9x8192 B; Llama 4x4096 tokens cover 69.8 KiB (as in the paper)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
B1335, B1609 = "1.335442066192627", "1.6093749"


def J(rep, name):
    p = f"{rep}/{name}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def extract(rep):
    """{model: {"prefill": (value, samples, scale), "decode": (value, samples, scale)}}; samples -> value = mean*scale."""
    r = {}
    for fam, m in (("bpebyte", "BPEByte"), ("aunet", "AUNet")):
        d = J(rep, f"prefill_{fam}")
        if d and "ms" in d["bpebyte"].get("varlen", {}).get("compile+graph", {}):
            x = d["bpebyte"]["varlen"]["compile+graph"]
            r.setdefault(m, {})["prefill"] = (x["ms"] / KIB_BYTE, x["ms_iters"], 1 / KIB_BYTE)
        d = J(rep, f"decode_{fam}")
        if d:
            x = d["modes"]["compile+tc+ring"]
            r.setdefault(m, {})["decode"] = (x["ms_per_byte"], x["walls"], len(x["walls"]) / x["emitted"])
    d = J(rep, "prefill_llama")
    if d and "ms" in d["llama"].get("compile", {}):
        x = d["llama"]["compile"]
        r.setdefault("Transformer", {})["prefill"] = (x["ms"] / KIB_LLAMA, x["ms_iters"], 1 / KIB_LLAMA)
    d = J(rep, "decode_llama")
    if d:
        x = d["modes"]["compile"]
        r.setdefault("Transformer", {})["decode"] = (x["ms_per_byte"], x["walls"], len(x["walls"]) / x["emitted"])
    d = J(rep, "hnet") or J(rep, "hnet_released")      # released path (run_all.sh RELEASED=1 writes hnet_released.json)
    if d and "hnet_1stage_XL" in d:
        x = d["hnet_1stage_XL"]
        r["H-Net"] = {"prefill": (x["prefill_ms"] / x["kib"], x["prefill_iters"], 1 / x["kib"]),
                      "decode": (x["decode_ms_per_byte"], x["decode_walls"], 1.0)}
    d = J(rep, "blt") or J(rep, "blt_released")
    if d:
        for th, m in ((B1335, "BLT (θ=1.34)"), (B1609, "BLT (θ=1.61)")):
            p, q = d["prefill"].get(th, {}), d["decode"].get(th, {})
            if "total_ms" in p:
                r.setdefault(m, {})["prefill"] = (p["total_ms"] / p["kib"], p["total_iters"], 1 / p["kib"])
            if "walls" in q:
                r.setdefault(m, {})["decode"] = (q["ms_per_byte"], q["walls"], 1.0)
    return r


def within(samples, scale, B=2000):
    rng = random.Random(0)
    bs = sorted(statistics.mean(rng.choices(samples, k=len(samples))) * scale for _ in range(B))
    return (bs[int(0.975 * B) - 1] - bs[int(0.025 * B)]) / 2


reps = sorted(glob.glob(f"{D}/rep*"), key=lambda p: int(p.rsplit("rep", 1)[1]))
per = [extract(p) for p in reps]
order = ["Transformer", "AUNet", "BPEByte", "BLT (θ=1.34)", "BLT (θ=1.61)", "H-Net"]
paper = {"Transformer": (11.9, 1.91), "AUNet": (10.2, 3.87), "BPEByte": (11.0, 2.22),
         "BLT (θ=1.34)": (43.8, 144.3), "BLT (θ=1.61)": (39.2, 130.8), "H-Net": (15.5, 9.78)}
out, lines = {}, ["| model | stage | paper | mean over reps | 95% CI ± (between runs) | R | per-rep values | within-run ± (rep 1) |",
                  "|---|---|---|---|---|---|---|---|"]
for m in order:
    for k, stage in enumerate(("prefill", "decode")):
        vals = [p[m][stage][0] for p in per if m in p and stage in p[m]]
        if not vals:
            continue
        R = len(vals)
        mu = statistics.mean(vals)
        hw = T975[R - 1] * statistics.stdev(vals) / math.sqrt(R) if R > 1 else float("nan")
        first = next(p[m][stage] for p in per if m in p and stage in p[m])
        w = within(first[1], first[2])
        out.setdefault(m, {})[stage] = {"mean": mu, "ci95_halfwidth": hw, "R": R, "per_rep": vals,
                                        "within_run_halfwidth": w, "paper": paper[m][k]}
        unit = "ms/KiB" if stage == "prefill" else "ms/B"
        lines.append(f"| {m} | {stage} ({unit}) | {paper[m][k]} | {mu:.3f} | {hw:.3f} | {R} | "
                     f"{', '.join(f'{v:.2f}' for v in vals)} | {w:.3f} |")
json.dump(out, open(f"{D}/latency_ci.json", "w"), indent=1, ensure_ascii=False)
open(f"{D}/latency_ci.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
