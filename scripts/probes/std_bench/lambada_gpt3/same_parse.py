"""Same parse column of tab:lambada_gpt3 (b): share of the 500 items whose answer-word segmentation is identical in
the standard and cloze 5-shot prompts ("strict": cuts at or after the answer start).
  python same_parse.py $LAMBADA_TMP/starts_{llama,aunet,bpebyte,blt,blt_t1609,hnet}.json"""
import json, os, sys
O = os.environ.get("LAMBADA_TMP", "/tmp/lambada_gpt3")
std = json.load(open(f"{O}/lambada_prompts.json"))["5"]; g3 = json.load(open(f"{O}/gpt3_prompts5.json"))["5"]
def rel(R, f, k, variant):
    t = R["tgt_byte"][f][k]
    s = set(R[f][k]) | {0}
    if variant == "strict":   # starts at or after the target start (incl. whether the target opens a patch)
        return tuple(sorted(x - t for x in s if x >= t))
    return tuple(sorted(x - t for x in s if x > t))       # cuts inside the answer only
for p in sys.argv[1:]:
    R = json.load(open(p)); n = len(R["ids"])
    for i, k in zip(R["ids"], range(n)):
        assert std[i]["target"] == g3[i]["target"]
    for v in ("strict", "inner"):
        same = sum(rel(R, "std", k, v) == rel(R, "gpt3", k, v) for k in range(n))
        npat = {f: sum(len([x for x in set(R[f][k]) if x > R["tgt_byte"][f][k]]) + 1 for k in range(n)) / n for f in ("std", "gpt3")}
        print(p.split("/")[-1], v, f"same {same/n:.1%}", {f: round(x, 2) for f, x in npat.items()}, R.get("threshold"))
