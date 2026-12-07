# Qwen4 prefill hyper-connection step (H200, sm_90a)

One hyper-connection (HC) of Qwen/Qwen4-35B-A3B-FP8 over a prompt chunk of T tokens: the previous block's gated
residual add, then the gated low-rank mix that produces the next block's input. A prefill forward runs it 81 times
(attention and MLP HC of 40 layers + the final mixer). `reference.py` states the math and every BF16 rounding point;
`baseline.py` is the engine's op today (torch on BF16 tensors: FP32 full-tensor copies for the grouped norm, three
cuBLAS GEMMs, ~25 launches); `good/fused.py` is a plain 2-Triton-kernel + cuBLAS version.

Shapes: T = 2048 (one prompt of the served ISL) and T = 8192 (the packed chunk of the prefill regime, the target).

## Speed of light (calculated; H200 measured 4.36 TB/s HBM read, 777.7 TFLOP/s BF16 dense)
T = 8192: compulsory bytes 168 MB read (hyper, output) + 8.4 MB weights + 168 MB packed write = 344 MB -> 79 us;
FLOPs 2 x 8192 x 8192 x (260 + 256) = 69.3 GFLOP -> 89 us. The op is compute-bound at the tensor-core peak and
memory-bound only just below it, so a fused kernel must keep both GEMMs on wgmma-class throughput while streaming
the residual once. A design that stores the normed streams and re-reads them twice adds 384 MB (~88 us).

## How to look for the faster kernel
1. Roofline first: each call's bytes and FLOPs over its measured time against the GPU's peak. A call at a small
   fraction of peak is a large target, never "at the limit".
2. Specialize regions: where a mask, bias or scale is the identity over a large region, loop that region without it.
3. Compose: the plain part on the best vendor or library kernel in the image (cuBLAS, CUTLASS), the special part on a
   custom kernel, merged exactly (split-K sums for GEMMs).
4. Read what the reference engines run for the same op on the same GPU before writing (vLLM's GatedResidual is
   torch ops: vllm/models/qwen4_exp/common/hyperconnection.py).
5. Few rows want wide grids; prompt-sized blocks want GEMM tiles that reuse each weight tile over many rows.

Ideas specific to this op: the down GEMM (N = 260) needs the whole 8192-wide normed row, and its norm scale is a
per-(row, stream) scalar, so the norm can be applied in the GEMM's A-tile load (rsqrt computed in the same pass
that writes the new hyper); the up GEMM has K = 256, so one row block's silu(down) fits in shared memory and the up
tile, sigmoid, product with normed and the 4-stream mean are one epilogue per (row block, 2048-column block) --
the 4 streams of one column are 4 B-tile rows 2048 apart; the inject weights (4 columns of the down GEMM) cost
nothing extra in that GEMM.
