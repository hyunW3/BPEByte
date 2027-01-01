# Parameter counts

Reproduces `tab:ext_params` (millions of parameters: global d=2048 trunk, local encoder/decoder, total).

```bash
PYTHONPATH=lingua python analysis/ext_params/count_params.py \
  --blt <dir with blt_1b/ and entropy/ from facebook/blt-1b, facebook/blt-entropy> \
  --hnet <hnet_1stage_XL.pt from cartesia-ai/hnet_1stage_XL>
```

Runs on CPU: the matched models are built on the meta device from their training configs, BLT is read from
the safetensors headers, H-Net from its released state dict. BLT's local part includes its hash n-gram
embeddings (3,072.0 M) and the separate entropy model (99.5 M). Output: Transformer 1,284.6 / 525.3 / 1,809.9;
BPEByte 1,284.6 / 39.6 / 1,324.2; BLT 1,284.6 / 3,348.8 / 4,633.4; H-Net 1,214.4 / 56.5 / 1,270.8 (the table's
H-Net local 56.4 is its total minus global after rounding).
