# Inference latency (batch 1)

Prefill and decode benchmarks of the 1B models on one idle GPU (bfloat16, one RTX A5000 for the reported
numbers), the optimized H-Net / BLT decode paths, and their checks against the released implementations.

```bash
GPU=0 OUT_DIR=$PWD/latency_out PY_LINGUA=... PY_HNET=... HNET_REPO=... PY_BLT=... BLT_PYTHONPATH=... \
  BLT_WEIGHTS=... AUNET_CKPT_ROOT=... REAL_TEXT=... AUNET_TOK=... bash run_all.sh   # one repetition, all models
CI_OUT=$PWD/latency_ci GPU=0 ... bash run_ci.sh                                    # 5 repetitions
python aggregate.py $PWD/latency_ci                                                # mean ± 95% CI (matched models)
GPU=0 HNET_REPO=... PY_HNET=... bash hnet/run_ci_prefill.sh                        # H-Net prefill, 5 repetitions
GPU=0 BLT_PYTHONPATH=... PY_BLT=... bash blt/run_ci_prefill.sh                     # BLT prefill, 5 repetitions per threshold
```

`run_all.sh` documents every path variable and which result file holds which value.

## Paper numbers -> code

| Number | Code |
|---|---|
| Prefill column of the latency table: Transformer, AUNet, BPEByte | `run_ci.sh` (runs `prefill_{llama,aunet,bpebyte}` of `run_all.sh`, script `bench_prefill_opt.py`) -> `aggregate.py` |
| Prefill column: H-Net, BLT (θ=1.34, 1.61) | `hnet/run_ci_prefill.sh` (`hnet/bench_ext_hnet.py packed=1`), `blt/run_ci_prefill.sh` (`blt/blt_prefill_opt.py compile=compile`): five per-repetition values each; mean ± t(0.975, 4)·sd/√5 over them (same formula as `aggregate.py`, which covers the matched models and the released H-Net / BLT paths only) |
| Decode column of the latency table, the decode-latency table (Decode / Global / Local / Rate), batched throughput | `rebuttal/2_batch_inference/` (FlashAttention in every model's main / global network; batch-1 values are its `B=1` jobs). Those decoders are built on `fast_decode.py`, `hnet/hnet_fast.py` and `blt/blt_graph.py` of this folder |
| Released H-Net `step()`: 9.36 ms/byte | `hnet/run_ci_decode.sh` (`hnet/hnet_fast.py prefill=0` times the released `step()` and the CUDA-graph step in one process and compares their logits at every step) |
| Released BLT (no cached decoder): 147.8 ms/byte | `RELEASED=1 bash run_ci.sh` (`blt_released`, `bench_ext_blt.py`) |
| Correctness of the cached BLT decoder against the released cacheless path | `blt/check_cached.py` (`check_prompts=1`; also run by `blt/run_ci_decode.sh`), `blt/boundary_margin.py` |
| CPU cost of the AUNet boundary rule, exactness of the incremental rule | `rebuttal/0_incremental_regex/` |

## Decode paths in this folder

The `decode_*` runs of `run_all.sh` measure the batch-1 decoders with PyTorch's scaled dot-product attention
in the main / global network (H-Net: its released FlashAttention kernel) and AUNet's released boundary rule.
They gave the decode values of the submitted version (Transformer 1.92, BPEByte 2.23, AUNet 3.86, H-Net 1.99,
BLT 4.07 / 3.71 ms/byte). The current tables put every model on `flash_attn_with_kvcache` and add the
incremental AUNet rule; see `rebuttal/2_batch_inference/README.md` for those commands. The notes in `hnet/` and
`blt/` (`README.md`, `CI_DECODE.md`, `README_kvcache.md`, `README_prefill.md`) describe how the optimized
H-Net / BLT paths were derived and refer to the values of the submitted version.

| File | Content |
|---|---|
| `fast_decode.py`, `bench_fast_decode.py` | Transformer / AUNet / BPEByte batch-1 decoders (`torch.compile`, CUDA graphs, patch-aware KV caches) and their benchmark |
| `bench_prefill_opt.py` | Transformer / AUNet / BPEByte prefill (variable-length packed main network) |
| `hnet/hnet_fast.py` | H-Net step restructured into CUDA graphs over the released modules; `hnet/hnet_graph_variants.py`, `hnet/hnet_opt_headroom.py`, `hnet/profile_hnet_components.py`: breakdowns |
| `blt/blt_cached.py`, `blt/blt_graph.py` | KV-cached BLT decoder over the released modules and weights (eager; CUDA graph; compile + CUDA graph) |
| `blt/blt_prefill_opt.py` | BLT prefill with `torch.compile` per block; `blt/blt_headroom.py`, `blt/profile_blt_components.py`, `blt/blt_global_pad.py`, `diag_blt_bpatch.py`: breakdowns |
| `bench_ext_hnet.py`, `bench_ext_blt.py` | the released H-Net / BLT paths, unmodified |
| `run_all.sh`, `run_ci.sh`, `aggregate.py`, `{hnet,blt}/run_ci_*.sh` | drivers (fresh process per model, co-tenancy log) and the CI aggregation |
