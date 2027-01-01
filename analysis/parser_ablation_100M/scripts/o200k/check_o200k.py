import itertools, json, sys
sys.path.insert(0, sys.argv[1])
from apps.aunet.data.regex_cutting import RegexArgs
from apps.aunet.data.data import tokenize
A = "/path/to/workspace/AUNet"
def online(p): return dict(strategy={"bpe_br": "1@1"}, bpe_tokenizer_path=p, bpe_online=True,
                           bpe_online_mode="greedy", bpe_online_placement="root", bpe_context_prefix=0)
ARMS = {"qwen2": online(f"{A}/tokenizer/qwen2/tokenizer.json"),
        "o200k": online(sys.argv[2])}
docs = [json.loads(l) for l in open(f"{A}/reports/bpb_windows.jsonl")]
print(len(docs), "windows", list(docs[0].keys()))
for name, kw in ARMS.items():
    nb = npatch = 0; mx = 0
    for tn, _ in tokenize(((d, None) for d in docs), add_bos=True, add_eos=True, tokenizer_type="bytes", regex=RegexArgs(**kw)):
        m = tn[1]; nb += m.shape[0] - 2; npatch += int((m > 0).sum()) - 1
    print(f"{name}: bytes/patch = {nb/npatch:.3f}")
