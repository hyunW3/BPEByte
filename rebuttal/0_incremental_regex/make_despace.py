"""Despaced decode input: the benchmark text (bpb_windows.jsonl windows joined by newlines) with every
whitespace character removed, written as one document.   python make_despace.py <bpb_windows.jsonl> <out.jsonl>"""
import json, sys
text = "\n".join(json.loads(l)["text"] for l in open(sys.argv[1]))
with open(sys.argv[2], "w") as f:
    f.write(json.dumps({"text": "".join(text.split())}) + "\n")
