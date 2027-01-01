# BLT-1B KV-cache decoder (2026-10-09)

The official `facebookresearch/blt` (9774ed4) has no cached decoder for BLT. Its only generation function is `generate_nocache`, which reruns the entropy model and the full BLT forward on the whole prefix for every byte. Here we implement a KV-cache decoder that uses the official modules and weights unchanged. gpu-node RTX A5000 GPU 2, threshold 1.335, bf16.

## Results (paper decode protocol: BOS + 3,839 B prompt, teacher-forced 256 steps × 3 prompts + 1 warmup)

| Path | ms/byte | argmax agreement vs. public path | boundary agreement |
|---|---:|---:|---:|
| Public `generate_nocache` style (paper value) | 147.8 ± 1.1 | — | — |
| KV cache, eager (`blt_cached.CachedBLT`) | 20.4 | 100% (2 prompts × 256) | 99.6% |
| KV cache + CUDA graph (`blt_graph.GraphBLT`) | **5.85** | 100% (2 × 256) | 99.6% |
| KV cache + compile + CUDA graph (`blt_graph.CompiledGraphBLT`) | **4.13** | 99.6% (1 × 256) | 99.6% |

For reference: under the same protocol, BPEByte is 2.23 and H-Net 1.99 ms/byte.

- There is one boundary mismatch per prompt (1 of 255). In both cases the public path's entropy was 0.0005 and 0.0073 away from θ. The difference from the cached step (0.008, 0.031) is 1–4 bf16 ulps around 1.33 (spacing 0.0078) (`boundary_margin.json`). That is, bf16 rounding flips the decision; near such points the max logits difference grows to 3.7 (median 0.08).
- The public path itself reaches only 99.76% argmax agreement when merely the batch composition changes (`../blt_breakdown`). The cached path's deviation is within this range.
- The host must read the boundary decision (entropy > θ), so there are 2 syncs per byte (boundary, argmax), the same as the H-Net graph path.

## Implementation

The official patcher's boundary rule (`include_next_token=True` in generate_nocache): position p≥2 starts a patch when entropy(p−1) > θ. The logits of byte t are produced by cross-attending to the global output of patch `patch_id(t+1) − 1`. Hence the step processing byte t is:

1. Entropy model step: 14 layers, 512 B window KV cache. Its result decides the boundary at t+1.
2. Local encoder step: hash n-gram (3–8 B) embeddings, 1 layer, window KV cache. The result is appended to the open patch buffer.
3. On a boundary: max-pool the open patch → projection (2 slots) → cross-attn to form the global input. Run a 25-layer global step (patch-level causal KV cache) and the decoder slot projection, then open a new patch.
4. Local decoder step: all 9 layers with cross-attn (current slot) and window KV cache, producing logits.

Details:
- **Prefill:** run the official forward once and record post-RoPE K/V of every layer via the `kv_cache` hook of `bytelatent.base_transformer.Attention`. Only completed patches are kept in the global cache; byte hiddens of the open patch are taken from the encoder output.
- **Faithful to the official behavior:** CrossAttention returns `x + attn` and the caller adds `x` again; we reproduce this as-is.
- **CUDA graph version:**
  - Window caches become 512-slot rings.
  - The global cache (1,536 slots) and the open patch (256 bytes) are handled with masks.
  - Positions and counts are kept as GPU tensors.
  - Hash prime powers are precomputed.
  - Graphs: A (entropy + encoder) → read boundary → B1 (patch summary + global + decoder) or B0 (decoder).
- **Compile version:** only the block step and cross-attn functions are compiled. Hash integer ops are excluded because inductor/Triton cannot compile them.

## Files

| File | Contents |
|---|---|
| `blt_cached.py` | eager KV-cache decoder (`CachedBLT`) |
| `blt_graph.py` | CUDA graph (`GraphBLT`), compile + graph (`CompiledGraphBLT`) |
| `check_cached.py` | per-step consistency with the public path + speed (`impl=eager\|graph\|compile_graph`) |
| `boundary_margin.py`, `boundary_margin.json` | entropy margin at boundary-mismatch positions (JSON not included) |
| `full_{eager,graph,compile_graph}.{json,log}` | results (raw results not included) |

Run: `CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$X/extra_site:$X/blt_official HF_HUB_OFFLINE=1 /path/to/workspace/venvs/vllm011/bin/python check_cached.py impl=graph OUT=...` (`X=/path/to/workspace/AUNet/runs/ext_ci`)
