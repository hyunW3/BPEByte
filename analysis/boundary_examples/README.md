# Parsing-boundary examples

Reproduces `fig:boundary_examples_hs` and `fig:boundary_examples_arc` (LaTeX figures).

```bash
python analysis/boundary_examples/make_boundary_examples.py analysis/boundary_examples/boundary5_starts.json paper/figure_appendix
```

`boundary5_starts.json` holds, for one HellaSwag and one ARC-Easy item, the patch start offsets of every model:
Transformer (`Llama`, Llama-3 token starts), AUNet (`AU-Net`), BPEByte, H-Net (router boundaries), BLT at the
released threshold (`BLT-rel`) and at theta = 1.61 (`BLT-t1609`). The static rows equal
`scripts/probes/compression_stability.build_parser` (llama / aunet / bpebyte); the H-Net and BLT rows come from the
same patchers as `scripts/probes/patch_stats/measure_hnet.py` / `measure_blt.py`.
`parse_boundaries_draw.py` draws the static parsers' boundaries on these texts as a PNG/PDF overview.
