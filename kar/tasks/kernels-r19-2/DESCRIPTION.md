# Qwen4-35B-A3B-FP8 Fused QSA Prefill (H200 SM90)

Fused QSA prefill for one full-attention layer:
1. Block-key pool (4 tokens, FP32 mean -> BF16) + one-centered RMSNorm -> BF16 + partial NeoX RoPE -> BF16.
2. BF16 Tensor-Core (FP32 accum) Q@K^T + ReLU + 4-head sum + causal mask + exact FP32 top-512 block selection.
3. Direct-unit / Q-grouped WGMMA block-sparse GQA attention (16 Q heads, 2 KV heads, D=256) + tail tokens + fused BF16 `sigmoid(gate)` epilogue.

Methods:
1. Roofline first: judge every call by bytes/s and FLOP/s against H200 measured peaks (4.36 TB/s HBM, 777.7 TFLOP/s BF16 TC, 50 MB L2).
2. Specialize regions: causal skip past max_complete; direct-unit split-KV / fused-gate for short cached tails (Q <= 512) and Q-grouped WGMMA for large Q > 512.
3. Keep `scores_buf` L2-resident (<= 16 MB) between WGMMA scoring and vectorized deterministic radix top-k.
4. Use `do_not_specialize` on all runtime integer/stride arguments so arbitrary shapes incur zero runtime Triton JIT stalls.
5. Few rows want wide grids: adaptive `BM=16` + runtime `num_splits` targeting >= 264 CTAs on 132 SMs.
