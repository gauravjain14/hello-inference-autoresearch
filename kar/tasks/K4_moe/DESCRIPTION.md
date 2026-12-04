# K4: DeepSeek-V4.1-Flash routed experts on one EP rank, MXFP4 x MXFP8 (H200, sm_90a)

Make `kernel_fn(x, idx, w, w13, s13, w2, s2, start)` as fast as possible on one H200. It is the routed-expert work
of one MoE layer on one GPU of our 4x H200 Resin engine (attention DP 4 x expert parallel 4): the rows the EP
all-to-all delivers to this rank, run through the rank's 96 of 384 experts, weighted and summed per row. It replaces
the stage-1 Hopper stand-in: an MXFP8 fake-quant of the input (clone + quant kernel), then FlashInfer 0.7.1's SM90
CUTLASS **W4A16** fused MoE (FP4 weights converted to BF16 in the mainloop, BF16 SwiGLU intermediate, ~5 kernels).
The engine runs this 40 times per step (+3 DSpark layers with 128 experts, top-3). From 16 concurrent requests up,
a K=5 verify step touches nearly every local expert of every layer: the step floor is the 74 GB/GPU expert-weight
stream (15.4 ms of the ~19 ms decode floor), so this kernel decides the decode throughput of the whole engine.

**Two layouts, one kernel** (winner pass, `docs/winner_pass_hopper.md` L2/L7 in the main tree):
* **EP4** (high concurrency): this GPU owns 96 whole experts; rows with a local expert arrive by all-to-all.
* **Expert TP, ETP4** (low concurrency, `etp_*` shapes): every GPU holds the same 576-column slice of the 2304
  intermediate columns of all 384 experts (W13 = [up slice | gate slice], W2 = the matching 576 input columns), every
  node token arrives (all-gather), and the GPU returns its fp32 partial sums (reduce-scatter afterwards). HBM
  streaming is perfectly balanced (EP4 at c1 leaves ~1.4-1.6x max/mean imbalance between GPUs, and the slowest GPU
  sets the step). The slice width is `w13.shape[1] // 2` (576; Resin's current 128-aligned split is 640/640/512/512,
  a nearby shape); MXFP8 blocks of 32 stay inside a slice, so the numerics are the same recipe.

## What it computes (reference.py is the contract)

Inputs: `x` BF16 [R, 5120] (post-norm hidden rows), `idx` int32 [R, 6] (global expert ids; only
start <= id < start + 96 are this rank's), `w` fp32 [R, 6] routing weights, the rank's experts in the checkpoint's
packed layout: `w13` uint8 [96, 4608, 2560] (two e2m1 per byte, low nibble = even input; rows 0-2303 = up (w3),
2304-4607 = gate (w1)), `s13` uint8 [96, 4608, 160] (UE8M0: scale = 2^(byte-127) per 32 inputs of a row),
`w2` uint8 [96, 5120, 1152], `s2` uint8 [96, 5120, 72].

For each row r and each local route k (expert e = idx[r,k] - start):

    xq = MXFP8(x[r])                       block 32 over the 5120 inputs, UE8M0 scale = 2^ceil(log2(amax/448)), e4m3
    h  = xq . W13[e]^T                     fp32 accumulation, rounded to BF16 (keeping fp32 is allowed)
    a  = silu(min(h_gate, 10)) * clamp(h_up, -10, 10) * w[r,k]        fp32, rounded to BF16 (fp32 allowed)
    aq = MXFP8(a)                          block 32 over the 2304 intermediates
    out[r] += (aq . W2[e]^T)               fp32 accumulation, rounded to BF16 per expert (fp32 allowed)

Output fp32 [R, 5120]; rows whose experts are all on other ranks give 0. Under ETP, `inter` = the slice width, the
partial y is not rounded to BF16, and nothing else changes.

Precision rule (accumulation stated explicitly; project fidelity gate: whole-engine KL < 1e-5 against vLLM): FP32
accumulation in both GEMMs and in the cross-expert combine. The checkpoint's MXFP8 activations go into **both** GEMMs; FP4 weights are exact in e4m3 (and in
BF16) once the UE8M0 scale is applied separately. FP32 accumulation: Hopper's FP8 WGMMA accumulates with reduced
precision internally, and the block scales of A and B change every 32 K, so promote each K=32 MMA step into FP32
registers with its scale product (or dequantize to BF16 and run BF16 WGMMA). The error-ratio test (1.5x the
reference's own error vs an fp64 evaluation) is tighter than the W4A16 stand-in, which skips the intermediate
MXFP8 rounding (2.7e-2 rel. L2 from this reference).

## Shapes (shapes.py)

`tokens` = tokens on the whole node in one step; this rank receives the ~82% that have a local expert. Scored (EP4): one
request on the node (6 tokens, ~5 local experts), 1 / 8 / 32 / 64 requests per DP rank x 6 verify rows (25, 85, 96,
96 active experts), and prefill (2,048 tokens: one DP rank prefilling; 8,192: all four). Scored (ETP4): 6 / 24 / 192
/ 768 node tokens over all 384 experts' 576-column slices (~33 / ~120 / ~370 / 384 active experts, 4.7 MB each). Nearby shapes: other ranks'
expert ranges, odd row counts, SwiGLU clamping, and rows with no local expert.

Floor (opmodel.py): every active expert's packed weights + scales read once (18.75 MB per expert), the input rows,
the fp32 output; 70.8 MFLOP per local route on FP8 tensor cores. Decode is weight-bandwidth bound at every batch;
prefill at 8,192 tokens is near the ridge.

## How the engine will use it

* Same signature, CUDA-graph capturable (decode runs in one graph per step), no host syncs (lint rules in
  task.toml also forbid the usual host-sync calls): the per-expert row
  grouping (counting sort / prefix sums over `idx`) must happen on the device.
* **PDL**: `griddepcontrol.wait` before the first read of x/idx/w (written by the all-to-all), and
  `griddepcontrol.launch_dependents` as early as safe. No-ops here without the launch attribute.
* Weights stay in the checkpoint layout (no per-call repacking; a one-time repack at load would be allowed in the
  engine, but this task times the kernel on the checkpoint layout, so a layout change must pay for itself here).

## What we expect an aggressive Hopper kernel to look like (hints)

* Decode (5-25 rows per expert at most): a weight-streaming kernel. Swap A/B: weights are the M side (64-row WGMMA
  tiles over the 4608 / 5120 output rows), the expert's few token rows are N (8-32). Persistent CTAs over
  (expert, N-tile) work items, TMA-fed 4-6 stage pipeline over K, FP4 -> FP8/BF16 conversion in registers, UE8M0
  scales applied per K=32 step. Saturating HBM (~4.3-4.5 TB/s) is the whole game: no expert read twice, no idle SMs
  when only ~5 experts are active (split the 4608 rows and K across many CTAs).
* Fuse the pipeline: device-side routing -> per-expert row lists -> GEMM1 (+ SwiGLU + weight + MXFP8 quant of `a` in
  the epilogue) -> GEMM2 -> weighted combine into `out` (fp32 atomics or a deterministic per-row reduction). The
  stand-in runs ~5-7 kernels plus the input quant; one or two launches is the target.
* Prefill (32-128 rows per expert): a grouped GEMM with real M; FP8 WGMMA with per-32 promotion, warp-specialized
  producer (TMA weights + gather rows) and two consumer warpgroups.

## Assumptions

* Semantics from the engine's `experts.py` (RoutedExperts.local), `hopper.py` (`w4a16_moe`, `ref_moe_reference`)
  and the sm90 op test `test_w4a16_moe`, which follow the checkpoint's `inference/model.py`.
* Routing: Gumbel top-6 with a mildly skewed expert popularity (log-normal, sigma 0.5), fixed per shape; this rank
  owns experts [start, start + 96). Weights: uniform random e2m1 codes, UE8M0 scales 2^-9..2^-5 (2^-6..2^-2 for
  the clamp edge), routing weights positive and summing to 1.5 (route_scale).
* The gate (sqrt-softplus scores, bias top-6, normalization) stays at reference precision (FP32 GEMM and FP32
  top-k: flipped expert choices dominate the KL gate), and it, the EP all-to-all and the shared expert are not in
  this task: the gate runs before the all-to-all on the source rank, and the shared expert (FP8 dense, task K3) is
  overlapped on a side stream by the engine.
* Baseline = the fp32 reference; the stand-in's time on these inputs is measured in the engine image.
