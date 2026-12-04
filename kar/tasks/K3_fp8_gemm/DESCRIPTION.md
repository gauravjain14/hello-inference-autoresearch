# K3: block-32 FP8 projections with a fused RMSNorm prologue, dense and grouped O-A (H200, sm_90a)

Make `kernel_fn(x, x_scale, norm_w, w, s, eps)` as fast as possible on one H200 (`x_scale` is an empty uint8 tensor
unless `x` arrives prequantized as float8_e4m3fn, see below). It is every FP8 projection of
DeepSeek-V4.1-Flash in our Resin engine: per attention layer the merged Q-A + KV projection (after `attn_norm`), Q-B
(merged with the indexer's Q-B on the 8 index layers, after `q_norm`), the grouped O-A einsum and O-B; per MoE layer
the shared expert's w1 | w3 (after `ffn_norm`) and w2. Attention is replicated on all 4 DP ranks, so every GPU streams
all of these weights every step: ~7.0 GB of FP8 per verify step (40 target + 3 DSpark draft layers), ~1.5 ms at
4.8 TB/s.

It replaces the Hopper stand-in: a quack RMSNorm kernel (BF16 round trip), then per projection the checkpoint's
TileLang `act_quant` (one launch, FP8 + scales round trip) and its reference block-32 `fp8_gemm` (block_M 32, no TMA,
no warp specialization); O-A keeps `wo_a` dequantized to BF16 (2x the bytes, +1.44 GB per GPU) and runs
`act_quant(inplace)` + a BF16 `bmm`. Blackwell runs DeepGEMM `fp8_fp4_gemm_nt` and an FP8 `fp8_einsum` for O-A.

## What it computes (reference.py is the contract)

Inputs: `x` BF16 [M, G, K]; `norm_w` BF16 [K] (the RMSNorm weight) or an empty tensor (no norm); `w` e4m3
(`torch.float8_e4m3fn`) [G, N, K], the checkpoint's weight (K contiguous); `s` uint8 [G, ceil(N/32), K/32], the
checkpoint's UE8M0 block scales as bytes (scale = 2^(byte - 127) for a 32 x 32 block of w; torch 2.5 has no
`float8_e8m0fnu`, the engine's tensors hold the same bytes); `eps` = 1e-20 (the checkpoint's `norm_eps`).

For every row (m, g):

    v  = x[m, g]                                        (BF16)
    if norm:  v = bf16( v * rsqrt(mean(v^2) + eps) * norm_w )     fp32 math, rounded to BF16 (quack / checkpoint RMSNorm)
    q  = act_quant(v): per 32 consecutive K values, scale = 2^ceil(log2(max(amax, 1e-4) / 448)) (UE8M0),
         q = e4m3_rne(v / scale) * scale              (the checkpoint's act_quant(x, 32, "ue8m0"), exact)
    out[m, g, :] = bf16( q . W[g]^T )                  W[g] = e4m3 x 2^(s - 127) per 32 x 32 block, FP32 accumulation

Output BF16 [M, G, N]. G = 1 for the dense projections, G = 8 for O-A (the attention output [M, 64, 512] viewed as
[M, 8, 4096]; group g uses rows g*1024 .. g*1024+1023 of the checkpoint's `wo_a` [8192, 4096]).

**Precision rule** (task.toml `[rules] precision`): exactly the checkpoint's recipe and nothing else.
* The RMSNorm runs in FP32 (any reduction order, ~1e-6 relative is plenty) and its output is **rounded to BF16 before
  the cast**: the checkpoint and the engine quantize the BF16 norm output. Casting the fp32 normed values straight to
  FP8 changes ~1 activation in 32 by a full e4m3 step (canary `fp32_norm_cast`: ~10x the reference's error).
* The activation cast is bit-exact `act_quant` (amax clamp 1e-4, power-of-two scale by exponent bits, e4m3 RNE).
* FP32 accumulation. With FP8 WGMMA, promote every K = 32 step into FP32 registers with its scale product
  sa[m] * sb[n-block] (both scales change every 32 K, and Hopper's FP8 MMA accumulates internally with reduced
  precision); or dequantize to BF16 (exact for both operands) and run BF16 WGMMA with FP32 accumulation.
* No other quantization: no BF16 split-K partials (canary `bf16_splitk`, ~2x), no FP8/BF16 intermediate outputs,
  no skipped activation cast (canary `no_act_quant`, ~18x). BF16 output rounded once.

Error test: mean error <= 1.5x and max error <= 4x the reference's own error against `exact` (fp64; BF16 output
rounding: 1.66e-3 rel. L2, 1.8-2.2e-3 with a norm), and every element within 0.1 + 0.02 |exact|. Simulated on these
inputs: FP8 MMA with per-32 promotion (14-bit internal accumulation) and BF16 MMA on dequantized operands both measure
1.00x mean and max; with only 10 internal bits it would measure 1.65-2.2x.

## Shapes (shapes.py)

M = batch per DP rank x 6 verify rows (DSpark K = 5): 6, 48, 192, 384; prefill chunks of 2,048. Floors at
4.8 TB/s and 1,979 dense FP8 TFLOP/s (kar uses measured peaks):

| shape | w | M | G | N | K | norm | read MB | write MB | GFLOP | us @BW | us @FP8 | flop/B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qakv_b1_m6 (Q-A+KV) | 1 | 6 | 1 | 1792 | 5120 | attn_norm | 9.26 | 0.02 | 0.11 | 1.9 | 0.1 | 12 |
| qb_b1_m6 (Q-B) | 2 | 6 | 1 | 32768 | 1280 | q_norm | 42.00 | 0.39 | 0.50 | 8.8 | 0.3 | 12 |
| oa_b1_m6 (O-A) | 2 | 6 | 8 | 1024 | 4096 | - | 33.98 | 0.10 | 0.40 | 7.1 | 0.2 | 12 |
| ob_b8_m48 (O-B) | 2 | 48 | 1 | 5120 | 8192 | - | 42.77 | 0.49 | 4.03 | 9.0 | 2.0 | 93 |
| w13_b8_m48 (shared w1 \| w3) | 2 | 48 | 1 | 4608 | 5120 | ffn_norm | 24.12 | 0.44 | 2.26 | 5.1 | 1.1 | 92 |
| qbidx_b32_m192 (Q-B + index Q-B) | 1 | 192 | 1 | 36864 | 1280 | q_norm | 47.73 | 14.16 | 18.12 | 12.9 | 9.2 | 293 |
| oa_b32_m192 | 2 | 192 | 8 | 1024 | 4096 | - | 46.17 | 3.15 | 12.88 | 10.3 | 6.5 | 261 |
| w2_b32_m192 (shared w2) | 1 | 192 | 1 | 5120 | 2304 | - | 12.69 | 1.97 | 4.53 | 3.1 | 2.3 | 309 |
| ob_b64_m384 | 2 | 384 | 1 | 5120 | 8192 | - | 48.28 | 3.93 | 32.21 | 10.9 | 16.3 | 617 |
| qakv_b64_m384 | 1 | 384 | 1 | 1792 | 5120 | attn_norm | 13.13 | 1.38 | 7.05 | 3.0 | 3.6 | 486 |
| qb_prefill_m2048 | 1 | 2048 | 1 | 32768 | 1280 | q_norm | 47.23 | 134.22 | 171.80 | 37.8 | 86.8 | 947 |

Weights follow each projection's share of the per-step weight stream (Q-B 27%, O-B 26%, O-A 21%, w13 15%, w2 7%,
Q-A+KV 6%). Decode up to M = 48 is pure weight streaming; M = 192 sits just under the FP8 ridge (~410 flop/B) but past
the BF16 one (~205), and M = 384 and prefill are FP8-compute bound: BF16-dequant MMA costs up to 2x from M = 192 up. Nearby shapes
(checked, not timed): M = 1 Q-A+KV, M = 7 w2, M = 33 O-A, a small N = 384 / K = 512 normed projection, M = 521 Q-B,
and two edge-row shapes (zeros, x2^16 / x2^8, x2^-20, a 3000 outlier, a zero 32-block, alternating x256 blocks), one
with and one without a norm.

## How the engine will use it (the contract beyond the numbers)

* Same signature; CUDA-graph capturable (decode is one graph per step); no host syncs; any M >= 1; no state kept
  between calls (the evaluator refreshes inputs in place, so nothing may be cached by pointer).
* **PDL:** the engine launches with programmatic dependent launch. `griddepcontrol.wait` before the first read of
  `x` (written by the previous kernel); weights, scales and `norm_w` are constant, so a kernel may start streaming
  weights into shared memory before the wait. `griddepcontrol.launch_dependents` as early as safe. Both are no-ops
  without the launch attribute.
* Weights stay in the checkpoint layout (a load-time repack would be allowed in the engine, but this task times the
  checkpoint layout, so a repack must pay for itself here). In the engine `x` for Q-B is the first 1,280 columns of
  the [M, 1792] Q-A+KV output (row stride 1,792): accepting a row stride costs nothing with TMA.
* Workspace for split-K partials is fine (FP32, allocated per call or fully rewritten each call); the reduction must
  stay FP32.

## What we expect an aggressive Hopper kernel to look like (hints, not rules)

* **Decode (M <= 48): a weight-streaming GEMV-like GEMM.** Swap A/B: weight rows are the WGMMA M side (64-row tiles over
  N; one weight scale per 32 rows), the 6-48 token rows are WGMMA N (pad 6 to 8). Persistent, warp-specialized:
  a TMA producer warp with a 4-8 stage ring of 64 x 128-256 B weight tiles, consumer warpgroups issuing
  `wgmma.m64nNk32.e4m3` and folding each K = 32 result into FP32 registers with sa * sb. Saturating HBM is the whole
  game at M = 6: 9-48 MB in 2-10 us means every SM busy from the first microsecond. Q-A+KV (N = 1792) has only 28
  64-row tiles: split K (FP32 partials) to fill 132 SMs. O-A (G = 8) is 8 independent GEMMs in one launch.
* **RMSNorm prologue.** A row's block scales depend on rstd and on the BF16 rounding, so the row's sum of squares must
  be known before any of its tiles is cast. x is tiny (M x K x 2 B: 60 KB at M = 6, 3.9 MB at M = 384) and L2-resident,
  so each CTA can read its rows once, compute rstd, and cast the whole [M, K] activation block to FP8 + UE8M0 scales
  into shared memory (M = 6, K = 5120: 30 KB) before its weight loop; or one cooperative pre-pass writes FP8 + scales
  once and the GEMM consumes them (PDL hides the boundary). Keep the norm-output BF16 rounding (one `cvt.rn.bf16`).
* **M = 192-2048: a real FP8 GEMM.** 128 x 128-256 tiles, two consumer warpgroups (ping-pong or cooperative), TMA
  multicast of the activation tile across a cluster, per-32 promotion (one FMA per accumulator per K = 32 step; at
  K = 32 granularity the promotion cost matters: keep the scale product in a register, unroll), TMA store epilogue
  (Q-B prefill writes 134 MB of output, more than its weights).
* **Prior art:** DeepGEMM sm90 `sm90_fp8_gemm_1d2d` (FP8 WGMMA with promotion; the sgl-project fork has `SF_GRAN=32`
  and UE8M0 scales), CUTLASS 3.x blockwise-scaled FP8 GEMM (`KernelTmaWarpSpecializedCooperativeFP8BlockScaledAccum`,
  scale granularity K = 32), and our own Blackwell reference path (DeepGEMM `fp8_fp4_gemm_nt`, `fp8_einsum`).

## Lead's notes after lane M's decode profile (2026-12-02)

* Low-N FP8 GEMMs are 44-51% of the remaining decode busy time on the truncated model (~70 us per projection
  against single-digit-us floors). Two levers this task now measures:
  * **Prequantized inputs** (`*_fp8in` shapes, `x` float8_e4m3fn + `x_scale` UE8M0 bytes): when the producer's
    epilogue already emits block-32 FP8 (O-A -> O-B, attention -> O-A, SwiGLU -> w2), the GEMM reads 1 B per input
    element and skips the cast. Same numerics as quantizing the BF16 values.
  * **PDL participation**: weights and their scales do not depend on the upstream kernel. Issue the weight TMA loads
    (fill the pipeline) *before* `griddepcontrol.wait`, and only wait before touching `x`: the weight stream then
    overlaps the previous kernel's tail. Call `griddepcontrol.launch_dependents` once the last weight tile is in
    flight so the next projection can start prefetching its own weights.

## Assumptions

* Semantics and shapes from the engine (`engine/resin/models/cuda/resin_models_cuda/deepseek_v41/`: `hopper.py`
  `fp8_block32_linear`, `HopperOutputProjection`, `dequantize_block32`, `fake_quant_fp8_block32`; `kernels.py`
  `act_quant`, `fp8_gemm`; `linear.py` `PreparedLinear`, `SharedExpert`; `attention.py` `_prepare_attention_hopper`,
  `project_input`, `finish_output`; `model.py` `Block.forward`, `Attention`, `Indexer`; `resin/backend/layers.py`
  `RMSNorm` -> quack on sm90), the fixture config (`tests/fixtures/deepseek_v41/`: dim 5120, q_lora_rank 1280,
  64 x 512 heads, index 32 x 128 on layers 2, 8, 14, 20, 24, 28, 32, 36, o_groups 8 x o_lora_rank 1024, moe_inter
  2304, norm_eps 1e-20) and the sm90 op tests (`test_fp8_block32_linear`, `test_prepared_linear_merge_and_head`,
  `test_output_projection`).
* Norm placement: `attn_norm` feeds the merged Q-A+KV GEMM; `q_norm` (width 1280) runs on the Q-A slice of that
  output and feeds Q-B (+ index Q-B); `ffn_norm` feeds the shared expert (and the gate and routed experts); O-A, O-B
  and w2 have no norm. In the engine the `attn_norm` output is also read by the compressor (layers 2, 8, 14, 20) and
  the indexer's `weights_proj` (8 index layers), and the `ffn_norm` output by the MoE gate and K4 (which applies the
  same act_quant to it), so a fused prologue there must also emit those (BF16 rows, or FP8 + scales for K4) or the
  norm stays separate on those paths. This task times the projection alone.
* Shared expert w1 | w3 merged into one N = 4608 projection ([w1 (gate) | w3 (up)], the order Blackwell's mega-MoE
  concatenates); today's sm90 engine runs w1 and w3 as two separate PreparedLinear calls.
* O-A's input is the BF16 attention output (K1's output stays BF16 on Hopper) and O-A's output is BF16, as in the
  checkpoint reference (O-A BF16, then O-B's act_quant). Blackwell emits O-A as FP8 + scales for O-B; moving that cast
  into the O-A epilogue changes the rounding point (no BF16 rounding before the cast), so it is not part of this task.
* `exact` keeps the model's own roundings: the norm output rounded to BF16 (exactly from fp64) and the block-32 FP8
  cast. The lead's brief asked for no BF16 rounding of the norm output in `exact`; measured, that makes the
  reference itself 1.6e-2 rel. L2 from exact (BF16 values sit on e4m3 ties 1 time in 16), fail its own elementwise
  check (max error 0.2), and hide GEMM-precision faults on the norm shapes (a BF16 split-K measured 1.01x there).
* Midpoint rule (reference.py): where the fp32-noise sliver (2^-16 relative) around the fp64 norm output straddles a
  BF16 rounding boundary whose sides cast to different e4m3 values (~4 activations in 10,000), exact takes the midpoint
  of the two e4m3 values. Without it, a correct kernel whose fp32 norm differs in the last bits hits random full-step
  flips the reference does not have (measured: max error ratio up to 5.1, false rejects); with it, 0 false rejects in
  30 seeds x 7 norm shapes x 2 norm orders. A block whose scale itself is decided by fp32 noise (its amax at exactly
  7 x 2^j) is not handled (about 1 block in 2 million).
* Inputs: e4m3 weights from randn x 96 (block amax ~384 of 448, as a checkpoint quantizer produces), UE8M0 block
  scales spread over 2^6 around a per-K base that keeps outputs O(1); norm weights U(0.5, 1.5); activations per
  inputs.py (pre-norm residual rows with per-channel and per-row scales, clamped SwiGLU outputs for w2, ...).
* The generic low-precision canary (every floating input rounded to e4m3) is rejected on the norm and edge shapes
  (~35x mean error) but passes the plain no-norm shapes: rounding BF16 x to e4m3 before a power-of-two block-scaled
  e4m3 cast is nearly a no-op. The three task canaries cover the remaining cheats.
* Baseline = the fp32 reference. The stand-in (`kar/bench/standins_k3.py`) is timed and checked on these inputs in the
  engine image (`kar/engine_bench.py K3_fp8_gemm standins_k3:k3_standin`); its measured ratios set the final limits.
