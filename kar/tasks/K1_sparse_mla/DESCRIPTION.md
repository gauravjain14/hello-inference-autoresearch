# K1: sparse MLA attention on DeepSeek-V4.1's native cache rows (H200, sm_90a)

Make `kernel_fn(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale)` as fast as possible
on one H200. It replaces the Hopper stand-in that today runs every attention layer of DeepSeek-V4.1-Flash in our
Resin engine: torch Q-RoPE, a TileLang gather of every selected cache row into a fresh BF16 buffer (~640 KB per query
row per layer), the FlashMLA 15f13e5 sm90 sparse *prefill* kernel over that buffer, then torch inverse RoPE. That is
~25 launches and ~2x the HBM traffic per layer. The engine calls this once per layer per step (40 target layers + 3
draft layers), for decode/verify (DSpark K=5: 6 query rows per request, 1-64 requests per GPU), for the draft pass,
and for prefill chunks of 2,048 tokens.

## What it computes (reference.py is the contract)

For each query row r (64 heads, head_dim 512; keys and values are the same 512-wide latent row, one KV head):

1. Q-RoPE: rotate q[r, h, 448:512] as 32 complex pairs (adjacent elements, not NeoX halves) by
   cos_sin[positions[r]] = (cos x32 | sin x32), in fp32, rounded to BF16.
2. Keys: the rows `win_idx[r]` (128 sliding-window rows, FP8 cache) followed by `ext_idx[r]` (extra rows: the
   indexer's top-512 compressed rows from the FP4 cache, the DSpark draft rows from an FP8 cache, or none when
   `ext_idx.shape[1] == 0`). -1 means "no key". Row i of a cache view `c` is `c[i // c.shape[1], i % c.shape[1], 0]`;
   cache views are strided page views (`c.stride(0)` > page bytes, nonzero storage offset), as in the engine's slab pool.
   * FP8 row, 528 B: 512 e4m3 values, then 16 UE8M0 exponent bytes, value = e4m3 * 2^(byte - 127) per 32 values.
   * FP4 row, 288 B: 256 bytes of packed e2m1 (low nibble = even element; codes 0-7 = 0, .5, 1, 1.5, 2, 3, 4, 6,
     bit 3 = sign), then 32 e4m3 scales, one per 16 values.
   Both dequantize **exactly** into BF16.
3. Sparse attention with an attention sink: s = q.k * scale (fp32); p = exp(s - m);
   out = sum p v / (sum p + exp(sink[h] - m)). A row with no valid key outputs 0.
4. The output is rounded to BF16, then inverse RoPE (same rotation, -sin) on the last 64 features in fp32, rounded
   to BF16. Output: BF16 [rows, 64, 512] (the engine views it as [rows, 8 groups, 4096] for O-A).

Precision rule (accumulation stated explicitly, project fidelity gate: whole-engine KL < 1e-5 against vLLM): FP32
accumulation of Q.K^T and of P.V, FP32 softmax statistics, BF16 operands (Q after RoPE, K/V dequantized exactly),
P rounded to BF16 for the PV MMA. That is exactly the checkpoint's own `sparse_attn` TileLang kernel (BF16 q/kv
shared tiles, FP32 acc_s/acc_o, BF16 acc_s_cast); split-KV partials must be combined in FP32. No quantization
beyond that: no FP8 Q or P, no FP16/BF16 accumulation. The evaluator's error-ratio test (mean error <= the limit in task.toml
times the reference's own error) enforces it; a flash-attention kernel with BF16 P measures about 1.25-1.35x.

## Shapes (shapes.py)

Scored: verify at 1, 8, 32, 64 requests x 6 rows (C1 layers: 128 FP4 rows per page; C2: 64), a DSpark draft pass
(FP8 extra cache, 6 valid draft rows), and a 2,048-row prefill chunk at 64K context. Nearby shapes cover SWA-only
layers, odd row counts, early positions (window partly -1, fewer than 512 compressed rows), CUDA-graph padding rows
with no key at all, a near one-hot softmax (q x 8), and a dominant sink.

The floor (opmodel.py) is max(bytes / bandwidth, flops / BF16 tensor-core peak): each distinct cache row read once,
q in, output out, and 64 x 512 x 4 flops per valid (row, key) pair. Verify at batch >= 8 and prefill are
tensor-core bound (64 heads share each key: ~400 flop/byte); verify at batch 1 is latency bound.

## How the engine will use it (the contract beyond the numbers)

* Same signature; must be capturable in a CUDA graph (decode runs as one graph per step); no host syncs, no
  allocation-dependent results, works for any rows >= 1 and any page stride/offset.
* **PDL:** the engine launches with programmatic dependent launch. Put `griddepcontrol.wait` before the first read
  of q/indices (anything an upstream kernel writes) and `griddepcontrol.launch_dependents` as early as safe. Both are
  no-ops without the launch attribute, so they cost nothing here.
* Workspace for split-KV partials is fine (allocate per call with torch, or keep a per-shape buffer that is fully
  rewritten each call; the evaluator calls twice on the same buffers and replays graphs on new data).

## What we expect an aggressive Hopper kernel to look like (hints, not rules)

* One CTA per (query row, key split). The 64 heads are exactly a WGMMA M=64 tile: S[64, Bk] = Q[64, 512] K^T,
  O[64, 512] += P[64, Bk] V. Q (64 KB BF16) stays in shared memory for the whole CTA.
* A producer warp(group) gathers rows by index straight from the native cache (each row is contiguous: one
  `cp.async.bulk` of 528/288 B, or 16-B `cp.async`), and dequantizes FP8/FP4 -> BF16 into a swizzled smem K/V tile
  (one tile serves as both K and V). No BF16 gather buffer in HBM.
* Two consumer warpgroups (O is 64 x 512 fp32 = 128 KB of accumulators: split the 512 V columns 2 x 256), online
  softmax in registers, P to BF16 for the PV WGMMA. Pipeline gather/dequant of tile i+1 under the MMAs of tile i.
* Q-RoPE in the prologue (in smem), normalization + BF16 rounding + inverse RoPE in the epilogue.
* Split-KV + combine for small batches (verify at batch 1 is 6 rows x 640 keys); the combine can live in the same
  kernel (last CTA of a row) or a tiny second kernel. Prefill (2,048 rows, heavily shared keys) wants L2 locality:
  neighbouring rows read nearly the same keys.
* Prior art: FlashMLA 15f13e5 `csrc/sm90/decode/sparse_fp8` (an sm90 sparse decode for the older 584 B MODEL1 row,
  h64, split-KV) and its sm90 sparse prefill (~600+ TFLOPs on H800).

## Assumptions

* Shapes, formats and semantics come from the engine (`engine/resin/models/cuda/resin_models_cuda/deepseek_v41/`:
  `attention.py`, `hopper.py`, `cache.py`, `batch.py`) and its sm90 op tests (`tests/test_deepseek_v41_hopper_gpu.py`,
  `test_hopper_attention`), which compare against the checkpoint's `inference/model.py` / `kernel.py` math.
* DSpark K=5 (6 verify rows per request), as lane A's time accounting uses (AgentX golden setting).
* Compressed selections: a base of 512 rows per request, each later query row replacing 64 of them (consecutive
  query rows select similar keys); prefill rows pick 512 of a shared hot set of a quarter of the history (4,096-32,768 rows). Contexts 32K-128K.
* The FP8 output cast (block-32 UE8M0) that the Blackwell kernel fuses into its epilogue is not part of this task's
  output: the comparison needs a continuous output. On Hopper the block-32 cast moves into the O-A GEMM prologue
  (task K3); the engine-side fused variant is checked by an engine op test.
* Baseline = the fp32 reference. The stand-in's own time and error on these exact inputs are measured in the engine
  image (`kar/engine_bench.py`) and recorded in the lane-K ledger; kernels are compared to it there.
