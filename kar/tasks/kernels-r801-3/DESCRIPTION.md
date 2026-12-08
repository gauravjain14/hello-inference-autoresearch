# Qwen4-35B-A3B-FP8 QSA Prefill Pipeline (H200 SM90)

## Operation
End-to-end QSA (query-selected block-sparse) prefill attention for one full-attention layer of Qwen/Qwen4-35B-A3B-FP8:
1. **Block keys**: pool 4 consecutive raw BF16 index keys (128-d) from Resin's paged `index_rows` -> FP32 mean -> BF16 round -> one-centered RMSNorm (FP32 variance/scale, BF16 out) -> partial NeoX RoPE (64-d, BF16 math) at block start positions `4*b`.
2. **Causal block scoring & top-512**: for each sparse query `i` at position `p_i`, compute `score[i, b] = sum_{h=0}^{3} relu(q_{i,h} . k_b) / sqrt(128)` in FP32 accumulation for `b < (p_i + 1) // 4` (`-inf` otherwise), and select top `min(512, num_blocks)` block indices.
3. **Block-sparse attention + sigmoid gate**: attend `query [N, 16, 256]` (GQA=8, `KV_HEADS=2`, `D=256`, `scale=1/16`) over each query's selected 4-token blocks plus its `(p_i + 1) % 4` tail tokens directly from 128-token KV units (`keys`, `values`, `units`), online softmax in FP32, P rounded to BF16 for P@V, output rounded to BF16 and multiplied by BF16 `sigmoid(gate)`.

## Precision Rules
- Accumulation is FP32 wherever the reference accumulates in FP32 (block-key pooling mean, RMSNorm variance & scale, QSA index dot products and ReLU-sum scores, attention QK^T / online softmax / P@V).
- Keep the checkpoint's BF16 rounding points (pooled key, normed key, rotary terms, attended output, sigmoid gate).
- No lossy weight or KV narrowing.

## How to Look for the Faster Kernel
1. Roofline first: judge each stage by achieved GB/s and TFLOP/s against H200 peaks (4.36 TB/s HBM, 777.7 TFLOP/s BF16 TC).
2. Specialize regions: skip the upper causal triangle in scoring; handle strictly causal tiles without masking.
3. Compose & fuse: eliminate intermediate `[N, 4, NB]` per-head scores, `sparse_pages` (17.86M int32 scatter), and separate `sigmoid_gate`.
4. Share KV across adjacent queries: group `G` consecutive queries via sorted block union + bitmask so `G * 8` query heads reuse each KV block load and hit full Hopper 64-row wgmma tiles, with `kv_head`-major scheduling keeping all 37.75 MB of one KV head resident in H200's 50 MB L2 cache.
5. Check CUDA-graph capture safety and PDL (`griddepcontrol`) readiness.
