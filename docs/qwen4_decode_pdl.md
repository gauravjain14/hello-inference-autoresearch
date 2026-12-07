# Qwen4 decode: fused MoE + PDL chain (lane step-r10-2, 2026-12-06)

Change: the 3-kernel MoE decode from kernels-r7-2 (`52ced307ca`, confirmed g-kernels-r7-2-44 at +30.0%, blocked by
review F1/F2), with the review findings fixed, plus programmatic dependent launch (PDL) on every decode edge whose
predecessor is one of our Triton kernels: `mix_up -> router -> w13 -> w2 -> next inject_norm` (4 per layer, 160 per
step). Switches: `RESIN_QWEN4_MOE_DECODE=fused`, `RESIN_QWEN4_DECODE_PDL=1` (arc_engine.json).

## Measured (j-step-r10-2-4, commit 57dedbb)
H200, torch 2.11.0+cu128, Triton 3.6.0. Eight layers of the decode chain (fused HC, then MoE; distinct expert
weights per layer, far beyond L2) captured in one CUDA graph; us per layer, median of 60 replays (min).

| rows | reference MoE | fused | fused + PDL | kernels per layer (ref -> fused) |
|---|---|---|---|---|
| 1 | 141.5 (140.9) | 51.6 (51.1) | 51.4 (50.5) | 64 -> 7 |
| 8 | 194.1 (190.0) | 114.8 (113.7) | 113.9 (113.2) | 63 -> 7 |
| 16 | 231.1 (226.5) | 142.4 (140.8) | 141.2 (140.2) | 63 -> 7 |

Per step (40 layers): the fused MoE saves 3.6 / 3.2 / 3.6 ms; PDL a further 0.006 / 0.036 / 0.048 ms.

Checks in the same job: fused MoE vs the engine reference at 1/3/8/16 rows; the chain (3 layers sharing one set of
counters) bit-identical eager / eager+PDL / graph / graph+PDL at 1/8/16 rows, counters zero afterwards. A copy of
moe_decode.py whose router never resets its counter faulted (cudaErrorInvalidAddressSpace): caught.
Negative control n-step-r10-2-2 (CPU): the PDL contract test fails when the router reads x before its gdc_wait.

## HC down projection in our own kernel, weights before the wait (lane step-r18-1, 2026-12-07)
The HC's `[down; inject]` GEMM was cuBLAS (gemv + splitKreduce: no PDL wait or trigger), so no weight could stream
across it. `hyper.down_projection` is a split-K GEMV (17 n-blocks x 16 K-slices, FP32 partials, the last program of
each block sums them in split order: deterministic) and `mix_up` now loads its [64 features x 256] up-weight tile
before `gdc_wait` and does one dot for all four streams. Measured with `kar/bench/qwen4_hyper_prefetch_check.py`
(8 layers HC -> fused MoE, PDL on, one CUDA graph; us per layer, median of 60 replays):

| rows | old (cuBLAS + 4-dot mix_up) | ours | ours, mix weight loaded after the wait |
|---|---|---|---|
| 1 | 53.5 (j-step-r18-1-5) | 52.4 | 54.2 |
| 3 | 77.2 | 73.4 | 75.7 |
| 8 | 113.7 | 110.3 | 112.5 |
| 16 | 144.1 | 139.7 | 141.6 |

A first version that loaded the up weight as a transposed [256 x 64] tile ran mix_up at 24 us instead of 8.6
(j-step-r18-1-1): load weight tiles row-major and transpose for the dot. 8 warps for mix_up was slower than 4.

## What PDL buys here, and why so little
Predicted 2-10 us per layer, measured 0.15-1.2 (miss). Inside a CUDA graph the gap between two dependent kernel
nodes is already short, and only the router has a sizeable weight load it can issue before its wait (w13 and w2
address experts the router picks; inject_norm's norm weight is 16 KB). Every other predecessor in the chain is a
cuBLAS GEMM or an ATen op, which never executes the grid-dependency wait or trigger (KB
general/pattern/pdl-dependents-need-the-wait-h200), so those edges stay ordinary. A larger PDL win needs the
GEMMs themselves in our own kernels (then the next layer's weights can stream before each wait).
