# Stage 1 perf notes (lane A): what the Hopper stand-ins leave on the table

Appended as lane A goes; stage 2 starts from this list. Rough numbers are marked "est."; measured ones name their
run. Nothing here was tuned in stage 1. Config unless noted: 4x H200, ADP4/EP4, DSpark K=3, prefill chunk 2,048,
`max_batch_size` 32 per DP rank, decode in full CUDA graphs, prefill in Resin's "breakable" graphs.

## 0. Things stage 1 deliberately did NOT lock in

* Cache formats are the native V4.1 ones (528 B FP8 SWA rows, 288 B FP4 compressed rows, 68 B FP4 index rows, same
  slab geometry). No Hopper-only format to migrate away from; a native sm90 decode/indexer kernel drops straight in.
* Decode is one CUDA graph per step (draft + verify + DSpark commit + sampling), stand-ins included: eager and graph
  outputs are bit-identical (ledger `smoke_graph_vs_eager`). Nothing in the stand-ins syncs the host, so PDL and a
  persistent/megakernel decode remain possible.
* Reversible choices: `wo_a` held in BF16 (+1.44 GB/GPU) only because O-A has no sm90 FP8 einsum yet; FlashInfer MoE
  runs with `use_fused_finalize=False` (deterministic; the fused finalize uses atomics) - flip for speed.

## 1. Per decode step: launches, host work, graph coverage

* Launches: see the node census (section 5, smoke `--census`). Structure per target layer (est.): HC mixes x2
  (TF32 prenorm GEMM + reduce + Sinkhorn + torch collapse/expand), attention (merged Q-A/KV act-quant + GEMM, norm,
  fused KV store, Q-B act-quant + GEMM, torch RoPE, 2 gathers, index math, sparse attention, inverse RoPE,
  fake-quant + BF16 bmm for O-A, act-quant + GEMM for O-B), MoE (torch gate ~10 ops, shared expert 3 GEMMs + 3
  act-quants + SwiGLU ops, EP dispatch, fake-quant, id remap, CUTLASS MoE ~5 kernels, combine), plus indexer work on
  8 layers and Engram on 2. Order of magnitude: ~100 kernels per layer, ~4-5k per verify pass, plus the 3-layer
  draft and two vocab heads. Every boundary is a launch gap the graph hides on the CPU side but not on the GPU side
  (no PDL anywhere in the stand-ins).
* Host per step: decode itself is one graph replay, but Resin's `DistributedEngine` holds collective driver votes
  every step (`has_work`, `phase` in `resin/backend/distributed.py`) and stages plan inputs into the graph buffers.
  These are the "zero-host-overhead scheduler" targets.
* Measured (run `20261201-204126-full`, batch 1 per DP rank, natural acceptance): 256 greedy tokens in 4.3-4.9 s, i.e.
  ~52-60 tok/s per request with K=3. With 2.5-2.6 tokens per verify step (run `20261201-210645-full`), that is
  ~45 ms per decode step at batch 1, against a ~3 ms bandwidth floor (PLAN.md). Next measurement for stage 2: a
  per-phase timeline of one step (draft / verify / commit+sampling; Resin has `profile_graph_phases`).
* GSM8K throughput (run `20261201-210645-full`, 64 concurrent chat requests over 4 DP ranks): 1,319 requests in 6.1
  minutes of requesting (~3.6 req/s), not tuned.

## 2. Fusion boundaries and round trips the stand-ins force (by K-item)

* **K1 attention (decode/verify/draft).** Each query row gathers 128 SWA + 512 compressed rows (or the draft rows)
  into a fresh BF16 buffer: ~640 KB written and re-read per query row per layer (est. 128 verify rows x 40 layers ->
  ~3.3 GB of extra HBM traffic per step at batch 32). Q-RoPE and inverse O-RoPE are separate torch op chains (fp32
  temporaries); the output is BF16, then fake-quantized by a separate `act_quant`, then a BF16 `bmm` with BF16 `wo_a`
  (2x the bytes of FP8). The Blackwell kernel does RoPE + attention + inverse RoPE + FP8 cast in one launch and O-A
  reads FP8. Fusion target: native-row sparse decode (FP8/FP4 dequant in the producer warps), RoPE in prologue,
  inverse RoPE + block-32 FP8 cast in the epilogue, O-A fused or FP8.
* **K1 attention (prefill).** Resin re-gathers the whole compressed history to BF16 every prefill chunk for every
  owner (`prefill_inputs`): at 114K context that is ~114 MB per C1 owner per chunk, 56 chunks.
* **K2 indexer.** Index Q: torch RoPE + FP4 fake-quant materialized as BF16. Logits: dense over
  `max_seq_len / ratio` columns (131K for C1) written to HBM as BF16 (256 KB per query row per index layer), then
  read again by top-k; CED consumers additionally build a [rows, width] bool candidate mask and score the full history
  instead of the 16K candidate positions. The Triton kernel is one (query row, 64-key tile) program with no reuse of
  the FP4 K tile across the K+1 verify rows of a request. Targets: K reuse across a request's rows, fused top-k
  (or at least a compact candidate-space logits buffer), sparse-candidate kernel, RoPE+quant fused into the Q-B GEMM
  epilogue.
* **K3 FP8 GEMMs.** Every FP8 projection is two launches (TileLang `act_quant` then `fp8_gemm`), and the GEMM is the
  checkpoint's reference tile (block_M 32, no TMA, no warp specialization). Targets: norm+quant fused into the GEMM
  prologue (RMSNorm -> block-32 cast -> GEMM), sgl DeepGEMM-style sm90 block-32 GEMM, merged projections already in
  place (Q-A+KV, Q-B+index Q-B).
* **K4 MoE.** Fake-quant of the input is a clone + `act_quant` (extra read/write of the hidden), then W4A16 converts
  FP4->BF16 inside the mainloop; the gate is ~10 separate torch ops in FP32; the shared expert runs as 3 separate
  FP8 GEMM pairs; EP dispatch and combine are separate from the GEMMs. Targets: MXFP4 x MXFP8 grouped GEMM,
  gate + top-k + dispatch + grouped GEMM + combine as one pipeline, shared expert fused/overlapped (Resin has a
  `decode_overlap_stream` hook), two-batch overlap of the all-to-all.
* **HC.** Non-lazy shifted HC: prenorm TF32 GEMM + reduction + Sinkhorn + collapse + expand as separate launches,
  twice per layer, with the 4-stream residual (4 x 5120 BF16 per token) round-tripping HBM each time. The fused
  `mega_mhc` transition is sm100-only (K5).
* **Engram (host).** Unsorted, undeduplicated UVA row gathers (264 B rows, 4 KB pages, no huge pages) of 48 rows per
  token per Engram layer; layer 1's fetch is on the critical path. Op test: 15.5 GB/s effective on a 1 GiB table;
  full-size (203 GB) rate not yet isolated.

## 3. Not graph-captured

* Prefill attention, indexer, cache stores, compressor state updates and Engram hashing run eagerly between
  Resin's prefill graph regions (by Resin's design); with the stand-ins that is many small torch ops per layer per
  chunk. Kernel census of one eager prefill: section 5.
* Vision tower (not exercised here).

## 4. Startup (not a serving cost, but it gates every experiment)

* Run `20261201-204126-full`: load 353 s (86.95 GB/GPU of weights + 202.8 GB host Engram read once at 1.13 GB/s and
  registered in ~41 s per rank), CUDA-graph capture 302 s (decode shapes for batch 1..32 plus prefill regions).

## 5. Measured census

Smoke `20261201-212524-full-census` (app `ap-GcIavaYdeEPviQ4QYiqMKo`, 1x H200): real weights of layers 0-2 only
(dense SWA layer, Engram layer, C2 compressor + indexer layer), no EP, no DSpark, every captured graph kept and its
nodes counted with `cudaGraphGetNodes`.

* **Decode graph, 3 layers + embed/head/sampling: 510-516 nodes** (489-494 kernels, 16-18 memcpy, 3-6 memset) for
  batch 1-4. That is ~150 launches per layer; extrapolated to the 40 target layers, ~6,000 kernel nodes per
  non-speculative decode step before DSpark's 3 draft layers, second head and commit. At ~2-4 us of GPU-side
  launch/tail gap per dependent kernel (no PDL) that is ~12-24 ms per step of pure gaps: the single largest
  stage-2 lever for low-batch decode.
* **Prefill FFN graph region: 51-52 kernels** per layer region (gate, shared expert, fake quant, routing, CUTLASS
  MoE), independent of the token bucket.
* **One eager prefill, 2,565 tokens (2 chunks), 3 layers: 1,834 CUDA kernels, 109 distinct, 5 host syncs.** GPU
  time by kernel: CUTLASS W4A16 grouped GEMM 36.7 ms (18 calls), TileLang block-32 `fp8_gemm` 20.2 ms (57 calls),
  torch binary elementwise 6.7 ms, host-UVA Engram `_lookup` 4.2 ms (3 calls), torch reductions 2.5 ms, 240 small
  elementwise kernels 2.2 ms, `act_quant` 0.9 ms (75 calls), FlashMLA sm90 sparse attention 0.8 ms, Triton FP4
  indexer logits 0.7 ms. So for prefill the stand-in MoE GEMM and the reference FP8 GEMM are the first two targets
  (K4, K3), and the ~60% of launches that are tiny torch ops (RoPE, index math, gate, HC collapse/expand) are the
  fusion targets.
* **Host Engram at full size**: each `_lookup` gathers 2,565 x 24 rows x 264 B (16 MB) from the 98 GB host table in
  ~1.4 ms, ~11.6 GB/s effective with unsorted rows on 4 KB pages (vs 15.5 GB/s on a 1 GiB table).
