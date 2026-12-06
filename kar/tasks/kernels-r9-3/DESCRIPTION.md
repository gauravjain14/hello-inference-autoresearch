# Qwen4 GDN decode layer (H200, sm_90a)

One Gated DeltaNet layer of Qwen/Qwen4-35B-A3B-FP8 for one decode token per row; 30 of the model's 40 layers are
this op, so a decode step runs it 30 times. `reference.py` states the math and every rounding point; `baseline.py` is
the engine's chain before this task (four BF16 projections, Triton conv step, Triton recurrence split over V in
blocks of 32, a torch gated RMSNorm of about ten launches, out_proj).

Shapes: decode at 1, 8 and 16 rows (the served workload's concurrency 1, 8, 16; b16 is the target regime).

## Speed of light (calculated, H200 4.36 TB/s measured read bandwidth)
Bytes per call: 50.6 MB merged in_proj + 16.8 MB out_proj (BF16) + 4 MiB state read/written per row (FP32 [32, 128,
128]) + conv windows. b1: ~71.5 MB -> ~16.4 us; b16: ~134 MB -> ~31 us. FLOPs are negligible (2 x 16 x 2048 x 16448 =
1.1 GFLOP at b16). The op is a bandwidth problem at every shape.

## How to look for the faster kernel
1. Roofline first: each call's bytes and FLOPs over its measured time against the GPU's peak. A call at a small
   fraction of peak is a large target, never "at the limit".
2. Specialize regions: where a mask, bias or scale is the identity over a large region, loop that region without it.
3. Compose: the plain part on the best vendor or library kernel in the image (cuBLAS, CUTLASS, FlashInfer), the
   special part on a custom kernel, merged exactly (split-K sums for GEMMs).
4. Read what the reference engines run for the same op on the same GPU before writing (vLLM's
   fused_recurrent_gated_delta_rule / FLA, SGLang's GDN decode kernels).
5. Few rows want wide grids: at decode sizes a kernel is latency-bound; split a grid of one program per row over
   columns too (same arithmetic, same bits), and fuse only steps with no grid-wide dependency between them.

Ideas specific to this op: the two GEMVs are 94% of the bytes at b1 -- a split-K GEMV over all 132 SMs at >3.5 TB/s is
the main lever; the conv step can live in the GEMV epilogue (each channel's window belongs to one column); the gated
norm needs the whole 128-wide V row of a head (one program per (row, head), or a split over V with an exact
two-pass sum of squares); the state traffic (4 MiB per row) dominates at b16, so state must be read and written
exactly once.
