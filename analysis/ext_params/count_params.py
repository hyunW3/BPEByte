#!/usr/bin/env python3
"""tab:ext_params: parameter counts (millions) of the matched Transformer / BPEByte and the released BLT / H-Net.

Breakdown, as in the table:
  Global model  the d=2048 trunk: Transformer `layers` (25), BPEByte `trunk.layers` (25),
                BLT `global_transformer` (25), H-Net `backbone.main_network.main_network` (24 layers)
  Local         everything else: Transformer token embedding + output matrix (+ final norm);
                BPEByte byte embedding / output, byte-level encoder and decoder, pooling transitions;
                BLT local encoder, local decoder, hash n-gram embeddings, plus the separate entropy model
                that sets its patch boundaries; H-Net encoder / decoder, routing module, residual projection,
                byte embedding and LM head
Matched models are built on the meta device from their training configs (no weights, no GPU). BLT is read
from the safetensors headers of the released weights (no torch needed); H-Net from the released .pt.

    PYTHONPATH=lingua python analysis/ext_params/count_params.py \
        [--blt <dir with blt_1b/ and entropy/ (model.safetensors)>] [--hnet <hnet_1stage_XL.pt>]
"""
import argparse
import collections
import json
import math
import os
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CFG_TRANSFORMER = REPO / "lingua/apps/main/configs/llama_1.8B_b200.yaml"
CFG_BPEBYTE = REPO / "lingua/apps/aunet/configs/bpebyte_root_greedy_1.3B_b200.yaml"
LLAMA3_VOCAB = 128256          # Llama-3 tokenizer n_words (the Transformer's untied embedding / output size)


def _args(train_mod, cfg_path):
    from omegaconf import OmegaConf
    from lingua.args import dataclass_from_dict
    cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
    return dataclass_from_dict(train_mod.TrainArgs, cfg, strict=False)


def matched_transformer(vocab_size):
    import torch
    import apps.main.train as T
    from apps.main.transformer import LMTransformer
    a = _args(T, CFG_TRANSFORMER)
    if a.model.vocab_size < 0:
        a.model.vocab_size = vocab_size
    with torch.device("meta"):
        m = LMTransformer(a.model)
    g = sum(p.numel() for n, p in m.named_parameters() if n.startswith("layers."))
    tot = sum(p.numel() for p in m.parameters())
    return {"global": g, "local": tot - g, "total": tot, "layers": len(m.layers)}


def matched_bpebyte():
    import torch
    import apps.aunet.train as T
    from apps.aunet.hierarchical import HierarchicalTransformer
    from lingua.tokenizer import build_tokenizer
    a = _args(T, CFG_BPEBYTE)
    if a.model.vocab_size < 0:                                   # as validate_train_args
        a.model.vocab_size = build_tokenizer(a.data.tokenizer.name, a.data.tokenizer.path).n_words
    if a.model.max_seqlens[0] < 0:
        a.model.max_seqlens[0] = a.data.seq_len
    with torch.device("meta"):
        m = HierarchicalTransformer(a.model)
    g = sum(p.numel() for n, p in m.named_parameters() if n.startswith("trunk.layers."))
    tot = sum(p.numel() for p in m.parameters())
    return {"global": g, "local": tot - g, "total": tot, "layers": a.model.layers[-1]}


def _safetensors_sizes(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return {k: math.prod(v["shape"]) for k, v in h.items()}


def blt(weights_dir):
    main = _safetensors_sizes(Path(weights_dir) / "blt_1b/model.safetensors")
    ent = _safetensors_sizes(Path(weights_dir) / "entropy/model.safetensors")
    g = sum(v for k, v in main.items() if k.startswith("global_transformer."))
    layers = len({k.split(".")[2] for k in main if k.startswith("global_transformer.layers.")})
    by = collections.Counter(k.split(".")[0] for k in main)
    tot = sum(main.values()) + sum(ent.values())
    return {"global": g, "local": tot - g, "total": tot, "layers": layers,
            "detail": {**{k: sum(v for kk, v in main.items() if kk.split(".")[0] == k) for k in by},
                       "entropy_model": sum(ent.values())}}


def hnet(pt_path):
    import torch
    sd = torch.load(pt_path, map_location="cpu", mmap=True, weights_only=True)
    if "model" in sd and not hasattr(sd["model"], "shape"):
        sd = sd["model"]
    pre = "backbone.main_network.main_network."
    g = sum(v.numel() for k, v in sd.items() if k.startswith(pre))
    layers = len({k[len(pre):].split(".")[1] for k in sd if k.startswith(pre + "layers.")})
    tot = sum(v.numel() for v in sd.values())
    return {"global": g, "local": tot - g, "total": tot, "layers": layers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blt", default=os.environ.get("BLT_WEIGHTS"), help="dir with blt_1b/ and entropy/")
    ap.add_argument("--hnet", default=os.environ.get("HNET_PT"), help="hnet_1stage_XL.pt (cartesia-ai/hnet_1stage_XL)")
    ap.add_argument("--vocab_size", type=int, default=LLAMA3_VOCAB)
    a = ap.parse_args()
    cols = {"Transformer": matched_transformer(a.vocab_size), "BPEByte": matched_bpebyte()}
    if a.blt:
        cols["BLT"] = blt(a.blt)
    if a.hnet:
        cols["H-Net"] = hnet(a.hnet)
    M = lambda x: f"{x / 1e6:,.1f}"
    print(f"{'(M params)':24s}" + "".join(f"{k:>14s}" for k in cols))
    print(f"{'Global model (d=2048)':24s}" + "".join(f"{M(v['global']):>14s}" for v in cols.values()))
    print(f"{'  # layers':24s}" + "".join(f"{v['layers']:>14d}" for v in cols.values()))
    print(f"{'Local encoder/decoder':24s}" + "".join(f"{M(v['local']):>14s}" for v in cols.values()))
    print(f"{'Total':24s}" + "".join(f"{M(v['total']):>14s}" for v in cols.values()))
    if "BLT" in cols:
        print("BLT local detail (M):", {k: round(v / 1e6, 2) for k, v in cols["BLT"]["detail"].items() if k != "global_transformer"})


if __name__ == "__main__":
    main()
