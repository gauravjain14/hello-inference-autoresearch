# Qwen4 QSA sparse decode attention + sigmoid gate (H200, sm_90a)

One call is the attention of one of Qwen4-35B-A3B's 10 full-attention layers in one decode step, after the indexer
has picked its blocks: per row, the top `min((p+1)//4, 512)` 4-token blocks (`selected`, best first; the rest of the
row is garbage) plus the tail block `(p+1)//4` holding `(p+1)%4` tokens; 16 query heads over 2 KV heads (GQA 8),
head dim 256, BF16 KV in 128-token pages (`units` maps a row's page to its KV unit: keys of 128 tokens, then values);
then `out = bf16(bf16(attention) * bf16(sigmoid(gate)))`. See reference.py for the exact math and inputs.py for the
layout. The engine runs this inside a CUDA graph captured per (batch, width): no host syncs, no data-dependent host
shapes.

## What the engine does today and what it costs

`indexing.sparse_pages` turns the selected ids into a CSR of 4-token pages (~15 PyTorch launches per layer), then
FlashInfer's FA2 paged decode runs with split-KV disabled (the graph is planned once, so it cannot re-split per step):
one program per (row, KV head), i.e. **2 programs on 132 SMs at batch 1**, then two launches for the sigmoid gate.
Measured (run qwen4-35b-a3b-fp8-h200x1-1205-033736, time accounting, decode b1 @4k): attention kernels 0.1087 ms per
step = 10.9 us per layer; floor 0.0192 ms per step (1.9 us per layer). FlashInfer is not in kar's image, so
baseline.py is the PyTorch reference; compare candidates with the 10.9 us above.

## Bytes and floors (calculated, opmodel.py)

Batch 1 at position ~2176: 2,052 tokens x 2 KV heads x 256 x (K + V) x 2 B = 4.2 MB -> 0.96 us at 4.36 TB/s.
Batch 16: 67 MB -> 15.4 us. FLOPs are small (2 x 2 x 2052 x 16 x 256 = 34 MFLOP per row): memory bound everywhere.

## How to look for the faster kernel

1. Roofline first: bytes / time against 4.36 TB/s. At batch 1 the call is latency bound: count programs vs 132 SMs.
2. Specialize regions: only the tail entry needs a per-token mask; the 512 selected blocks are full 4-token blocks.
3. Compose: split-KV partials merged exactly by log-sum-exp (FP32), the gate in the merge's epilogue.
4. Reference engines: vLLM's qwen4_exp (staged read-only under the run's checkpoint_meta/reference_code,
   vllm/models/qwen4_exp/nvidia/model.py) for how it runs the same op.
5. Few rows want wide grids: split each row's 513 entries over programs; GQA: one program serves all 8 query heads
   of a KV head so each K/V byte is read once.
