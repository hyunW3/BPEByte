#!/usr/bin/env python3
"""Adds "tbins" to reports/niah/needle_variants/summary.json: exact match by the exact needle-to-answer distance
(answer start - needle value start, in bytes of the scored text), binned <256 / 256-512 / >=512 and <512 / >=512_.
tab:niah_aunet uses "<512" and ">=512" of these bins (the byte-level encoder and decoder attend over the last
512 bytes).

The "bins" written by needle_variants_summary.py use (1 - depth) x cell length, i.e. the distance to the end of
the haystack; the question and the value itself add 120-170 bytes, so about 60% of that nominal 256-512 bin lies
beyond 512 bytes. This script asserts that "bins" is reproduced from the items, then writes "tbins" for every key
in place. Run it after needle_variants_summary.py (which rewrites summary.json without "tbins").

  AUNET_ROOT=<data root> python scripts/niah/needle_variants/needle_variants_true_dist.py
"""
import json, os, collections

L = os.environ.get("AUNET_ROOT", "/path/to/workspace/AUNet")
D = f"{L}/reports/niah/needle_variants"
S = json.load(open(f"{D}/summary.json"))
items = {}
for f in ("items.jsonl", "items_v2.jsonl"):
    for q in map(json.loads, open(f"{D}/{f}")):
        items[q["key"]] = q
cnt = collections.Counter()
for q in map(json.loads, open(f"{L}/reports/niah/sniah123_n250_final_pairs.jsonl")):
    if q["probe"] in ("sniah2", "sniah3"):
        t = {"sniah2": "num7", "sniah3": "uuid"}[q["probe"]]; Ln = int(q["cell"].split("/")[1])
        i = cnt[q["cell"]]; cnt[q["cell"]] += 1
        items[f"{t}/{Ln}/{i}"] = {"task": t, "length": Ln, "depth": (i + 0.5) / 250, "prompt": q["prompt"], "value": q["values"][0]}
sc = {}
for m in ("aunet", "bpebyte", "llama"):
    for f in (f"out/{m}.jsonl", f"out/{m}_v2.jsonl"):
        for r in map(json.loads, open(f"{D}/{f}")):
            sc[(m, r["key"])] = r["exact"]
    for r in map(json.loads, open(f"{L}/reports/niah/final/{m}_items.jsonl")):
        if r["cell"].startswith(("sniah2/", "sniah3/")):
            t = {"sniah2": "num7", "sniah3": "uuid"}[r["cell"].split("/")[0]]
            sc[(m, f"{t}/{int(r['cell'].split('/')[1])}/{round(r['depth'] * 250 - 0.5)}")] = r["exact"]
B = lambda d: "<256" if d < 256 else "256-512" if d < 512 else ">=512"
for key in S:
    t, m = key.split("|"); nb, tb = collections.defaultdict(list), collections.defaultdict(list)
    for k, q in items.items():
        if q["task"] != t:
            continue
        e = sc[(m, k)]; p = q["prompt"].encode(); v = q["value"].encode()
        assert p.count(v) == 1, k
        td = len(p) + 1 - p.index(v)                   # the scored answer is " " + value right after the prompt
        nb[B((1 - q["depth"]) * q["length"])].append(e)
        tb[B(td)].append(e); tb["<512" if td < 512 else ">=512_"].append(e)
    for x in ("<256", "256-512", ">=512"):
        assert len(nb[x]) == S[key]["bins"][x][1] and abs(sum(nb[x]) / len(nb[x]) - S[key]["bins"][x][0]) < 1e-9, (key, x)
    S[key]["tbins"] = {x: [sum(v) / len(v), len(v)] for x, v in tb.items()}
    print(key, {x: round(100 * v[0], 1) for x, v in S[key]["tbins"].items()})
json.dump(S, open(f"{D}/summary.json", "w"), indent=1)
