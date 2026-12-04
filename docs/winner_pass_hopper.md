# Winner pass: DeepSeek-V4.1-Flash on 4x H200 for InferenceX AgentX

Independent review, 2026-12-01. The question: what would a joint team (SGLang, vLLM, TensorRT-LLM, Baseten,
DeepSeek infra) do to make this model as fast as possible on exactly 4x H200 SXM for AgentX. I wrote this without
looking at any existing plan in this repo. I made no GPU runs, so every gain below is an estimate from rooflines and
from published InferenceX data. Each estimate says where it comes from and how sure I am.

Inputs I read:
- The checkpoint's reference code and config (`runs/dsv41-h200/artifacts/lane_a/ckpt_text/inference/{config.json,model.py}`).
- The InferenceX recipes and `nvidia-master.yaml` at `third_party/InferenceX` (b4e8310), and the published results in
  `data/infx/dsv41flash_benchmarks.json`. That file has 245 runs, all hardware.
- The AgentX harness FAQ (`third_party/agentx-harness/docs/benchmark-modes/semianalysis-agentx-faq.md`).
- The DeepGEMM, FlashMLA, DeepSelect, TileKernels, FlashInfer 0.7.1 and resin source trees in `third_party/`.
- Public pages: the vLLM V4.1 blog and recipe, the SGLang V4.1 cookbook, Baseten's deepseek-ultrafast, the SemiAnalysis
  TileRT article, the DeepInfer coverage, and arXiv 2611.00495 on megakernels.

---

## 0. TL;DR

**Where the time goes on H200 for this model:**
1. **Decode streams weights.**
   - Routed experts are 288.8 GB in MXFP4, which is 72.2 GB per GPU at any 4-way split.
   - Once about 30 or more requests decode in the same step, almost every expert is touched, so each step reads about
     80 GB per GPU. That sets a floor of about 19 ms per step at 4.2 TB/s, which caps one user at about 185 tok/s.
   - At c1 a step touches only about 7% of the experts, about 8 GB per GPU. The floor is then about 1.9 ms, or about
     1,800 tok/s/user.
   - Today's vLLM step at c1 takes **10.4 ms** (mean ITL 2.96 ms x AL 3.51). That is 5x above the floor.
2. **Throughput per GPU is mostly fixed by think time.**
   - AgentX counts every input token, cached or not, and replays recorded think times of about 15-18 s between turns.
   - So throughput per GPU is roughly c x 140k / (16.5 s + e2e) / 4. Once the server keeps up, y at a given c barely
     moves.
   - The real contest is three things: not collapsing, interactivity (x) at each c, and how far c can go before the
     node saturates.
3. **The c128 collapse is a capacity bug, not a speed limit.**
   - Server GPU cache hits fell from 0.96 to 0.30 because TP4 replicates the KV, and the indexer buffer and graphs
     leave about 15 GiB of pool per GPU.
   - KV is 890 B/token, so a 142k-token context is only 126 MB.
   - Attention data parallelism plus a host tier (3 TB holds about 3.4 billion tokens) makes thrashing impossible.
4. **The newest V4.1 kernels are Blackwell-only.**
   - FlashMLA dropped Hopper on 2026-09-30.
   - DeepGEMM's Mega MoE, Mega mHC, Mega Gate, FP8xFP4 GEMM and sparse MQA logits all assert SM100.
   - FlashInfer's DSv4.1 decode is SM100-only. DeepInfer targets SM100 and Ascend.
   - H200 engines run on fallbacks today (Marlin MXFP4xBF16, generic sparse attention). A Hopper-native kernel set is
     the biggest single engineering item.

**Top 10 levers, ranked.** Details are in section 3.

| # | Lever | Main regime | Expected effect |
|---|---|---|---|
| 1 | No-thrash KV design: DP attention, 3 TB host KV tier, no materialized indexer buffer, anti-thrash admission | c >= 96 | c128 from collapse (10.5k) to ~180k tok/s/GPU; extends the curve to c256+ |
| 2 | Hopper MXFP4 MoE kernels at >= 85% of HBM bandwidth with bit-faithful numerics, in a TP-MoE layout | all | decode step 1.5-2.5x faster at every c |
| 3 | Hopper port of V4.1 sparse attention (FP4 C-KV + FP8 SWA) and the FP4 indexer (exact FP8 transcode, fused streaming top-k, sequence-split) | all; TTFT | removes fallback kernels; frees 8 GiB/GPU; 2-4x on attention/indexer time |
| 4 | Latency-chain engineering: full fusion plan, PDL everywhere, persistent megakernel decode with cross-layer weight prefetch | c1-c16 | c1 step 10.4 ms to ~3-4 ms (interactivity ~900 at c1 vs 312) |
| 5 | NVLink collectives: one-shot / NVLS all-reduce on symmetric memory, fused into GEMM epilogues with mHC + RMSNorm + FP8 fake-quant | c1-c32 | ~110 collectives/step at c1 from ~15-20 µs to ~3-5 µs each: saves ~1.2-1.6 ms per c1 step |
| 6 | Scheduling of prefill against decode, by regime: compute-bound prefill bursts (or SM-partitioned prefill) at low D; stall-free mixed steps sized to the compute ridge at high D | c8-c256; TTFT | p90 ITL at c16-c64 up 2-4x; prefill ~free inside weight-bound steps |
| 7 | Parallel layout per regime: TP-MoE (not EP), TP attention at low c, DP attention at high c, hybrid with multicast-replicated KV; no PP; no TBO in weight-bound decode | all | 10-40% depending on point |
| 8 | Host path: Rust front end, incremental tokenization and templating, zero-sync overlap scheduling with spec-decode state on the device, full-step CUDA graphs with no eager fallback | TTFT; c8-c128 | c1 TTFT 0.45 s to ~0.1-0.15 s; +5-15% ITL mid-c |
| 9 | Session-affine, context-weighted routing over DP ranks with cheap KV migration (126 MB in ~0.4 ms over NVLink, ~2.5 ms from host) | c >= 32 | stops cache misses from routing; balances DP ranks; protects p90 TTFT |
| 10 | Overlap MoE communication with compute at high c (Hopper analogue of Mega MoE: chunked AG/RS overlapped with the grouped GEMM, weights read once per step) | c >= 128 | hides ~2 GB/step of NVLink traffic (~5 ms of a ~25-35 ms step) |

**Estimated best curve on 4x H200 (world-class team).** Details and uncertainty are in section 5.

| c | Today (vLLM 0.33 TP4): tok/s/GPU @ p90 tok/s/user | World-class estimate | Notes |
|---|---|---|---|
| 1 | 5,635 @ 312 | ~8,000 @ ~900 (700-1,150) | y is bounded by think time; x roughly 3x |
| 4 | 8,305 @ 244 | ~10,000 @ ~850 | |
| 16 | 26,463 @ 114 | ~33,000 @ ~650 (500-800) | prefill stalls dominate today's p90 |
| 32 | 49,432 @ 70 | ~64,000 @ ~350 (250-550) | start of the knee |
| 64 | 65,283 @ 39 | ~105,000 @ ~150 (120-200) | knee: experts go from ~30% to 100% touched |
| 128 | 10,517 @ 26 (TTFT p90 732 s) | ~185,000 @ ~115 (100-145) | collapse removed |
| 256 | not run | ~350,000 @ ~85 (65-130) | about 50% of node compute goes to prefill |
| 320+ | not run | saturates at ~370-420k @ 50-60 | compute-bound on prefill plus verify |

At matched interactivity, the world-class curve gives about 7x the throughput at 100 tok/s/user and about 10x at
300 tok/s/user. For comparison, stock SGLang on 4x B200 published 192k @ 178 (c128) and 365k @ 110 (c256). A
world-class H200 engine would roughly match those y values and reach about 60-70% of their x.

---

## 1. Ground truth: what this model and workload cost on H200

### 1.1 Model facts that matter for speed (from `config.json` and `model.py`)

**Backbone shape.**
- dim 5120; 40 layers; 64 heads; head_dim 512 (64 of them RoPE); q_lora 1280; o_groups 8; o_lora 1024; SWA window 128.
- MoE: 384 routed experts (top-6) plus 1 shared expert, inter 2304. One expert is 35.4M params, or 18.8 MB in MXFP4
  (E2M1 plus one UE8M0 scale per 32).
- Routed experts total 543.6B params, which is 288.8 GB.

**Causal encoder-decoder (CED).**
- Layers 0-19 are the encoder. Layers 20-39 take their global KV from layer 20's input (`kv_source_layers` = [2, 8, 14, 20]).
- With bounded replay, prefill runs only the encoder over prompt tokens, plus layer 20's compressor. That is about
  7.8B active params per prompt token.
- Decoder layers run on only the last ~128-140 tokens.
- Decode runs all 40 layers: 16B active, about 32 GFLOP per token.

**CSA2 compressed sparse attention.**
- Layers 0-1 are SWA only. Layers 2-19 use ratio-2 compressed KV. Layers 20-39 use ratio-1 KV from layer 20.
- Each query attends to 128 SWA keys plus top-512 compressed keys (640 in total).
- Attention costs 64 x 640 x 512 x 4 = 84 MFLOP per query token per layer.

**Indexer.**
- 32 heads x 128 dims, FP4 q and k, so 8,192 FLOP per (query, key).
- Full-scan layers 2, 8 and 14 each score ctx/2 keys. Layer 20 scores ctx keys and builds a 2,048-block (16,384-position)
  candidate pool. Layers 24, 28, 32 and 36 score only those candidates. The other layers reuse indices.
- At 142k context that is about 420k keys per query token: 3.4 GFLOP and 28.6 MB of index keys per decode step per
  request.

**KV per token: 890 B.**
- Layer 20: 288 B (main, FP4 with E4M3 scale per 16) plus 68 B (index key) = 356 B.
- Layers 2, 8, 14: 3 x (288 + 68) / 2 = 534 B.
- SWA is not persisted. It costs 40 x 128 x 528 B = 2.7 MB per live request.

**mHC.**
- The residual stream is 4 x 5120.
- Each sublayer does a 24 x 20480 fp32 "mixes" GEMV, 20 Sinkhorn iterations on 4x4, and pre/post/comb mixing.
- That is 80 small, latency-bound stages per step.

**Engram.**
- Layers 1 and 14. Each token looks up 24 rows of 256 FP8 values plus 8 scales (264 B), which is 6.3 KB per token per
  layer.
- The tables are 196B params, about 202 GB.
- Then a 6144 -> 25600 FP8 projection (157M params per layer) and a gated add.
- The hash depends only on token IDs, so it can be computed before the forward pass starts.

**DSpark.**
- 3 draft blocks with 128 experts each (top-3), reading layers 37-39 inputs. About 14B params, roughly 7.6 GB.
- A 5-position block, then a 5-step sequential Markov head (rank 256, 66 MB in bf16), sharing the 1.32 GB bf16 LM head.

**Reference numerics: the KL target.**
- Every FP8 or FP4 linear first fake-quantizes its activation to FP8 E4M3 with one UE8M0 scale per 32 elements, and
  accumulates in fp32.
- The router runs in fp32 (sqrt-softplus, bias picks experts, weights come from raw scores, x1.5).
- Row-parallel all-reduces sum in fp32.
- The indexer fake-quantizes q and k to FP4 (block 32, UE8M0).
- The output projection fake-quantizes o to FP8 before a bf16 `wo_a`.

**Weights per GPU** (Engram tables in host memory):

| Item | TP-attention layout | DP-attention layout |
|---|---|---|
| Routed experts (any 4-way split) | 72.2 GB | 72.2 GB |
| Attention projections (FP8) | 1.54 GB (heads split; wq_a/wkv replicated) | 5.06 GB (replicated) |
| Shared expert (FP8, TP-split) | 0.35 GB | 0.35 GB |
| Gate (bf16) + mHC (fp32), replicated | 0.32 GB | 0.32 GB |
| LM head (vocab-parallel), Engram wkv, indexer, compressors | ~0.5 GB | ~0.8 GB |
| DSpark (experts split; attention replicated under DP) | ~1.9 GB | ~2.2 GB |
| Total | ~77 GB | ~81 GB |

That leaves about 45-50 GB per GPU for KV, activations and graphs. At 890 B/token, 40 GB holds 45M tokens per GPU.

### 1.2 Workload facts (derived from the published InferenceX runs)

Throughput per GPU counts input plus output tokens. Input includes cached prefix tokens: mean input is about 285k at
c1 and 130-170k at c >= 16. Requests are paced by recorded think time, measured end of one turn to start of the next.

| Quantity | Value (source: derived from `dsv41flash_benchmarks.json`) |
|---|---|
| Think time per turn | ~6.5 s at c1 (the harness caps whole-system idle at 10 s); 15-18 s for c >= 4 |
| Uncached ("new") prompt tokens per request | 4,000-5,400 (cache hit 0.96-0.98 when the cache holds) |
| Output tokens per request | mean ~1,960 at c1 (sampling noise); ~1,000 for c >= 16 (ignore_eos) |
| Requests actually decoding at once (D) | far below c: ~1 at c16, ~5 at c48 on GB300; D grows when decode is slow |

So: **throughput per GPU ≈ c x I / (T_think + e2e) / 4.**
- At c128 with e2e 6-10 s, that gives 180-200k.
- At c64, vLLM's e2e of 20 s is why it reaches only 65k. At e2e 6 s it would reach about 115k.

**Subagents.**
- They are fresh-context spawns. They share the system and tool prefix: cache busting inserts a marker at the first
  user message, so everything before it is common.
- They count against their parent's lane, and fan-out bursts push in-flight requests above c.

**Generated tokens are never re-sent.** The next turn carries the trace's recorded assistant text, not our output.
Only prompt KV gets reused, so the SWA state worth keeping is the one at the end of the prompt.

### 1.3 Rooflines on H200

Hardware assumptions:
- 4.8 TB/s HBM (4.0-4.4 TB/s achievable when streaming); 989 TF dense BF16; 1,979 TF FP8; no FP4 MMA.
- 50 MB L2; 132 SMs.
- NVLink 4 through NVSwitch: 450 GB/s per direction per GPU (~370 achievable), with NVLS/multimem on HGX. Check that
  multicast works in a 4-of-8 Modal container.
- PCIe Gen5: ~50 GB/s per GPU to host, possibly shared by two GPUs behind one switch.

**Decode, per GPU per step, k = 5 (6 verify tokens per request).**
- Expert coverage: n = D x 6 tokens, each picking 6 of 384 experts, touch a fraction g(n) = 1 - (1 - 6/384)^(~0.8 n)
  of experts. The 0.8 factor is my guess at token-to-token routing correlation.
- g(6) ≈ 7%, g(24) ≈ 27%, g(48) ≈ 47%, g(96) ≈ 73%, g(192) ≈ 95%.
- c1, D = 1: experts ~4.5-5 GB + non-expert ~3.3 GB (TP) ≈ 8 GB, which is **1.9 ms at 4.2 TB/s**. Today: 10.4 ms.
- D >= 32: ~72 GB experts + 3.5-8 GB other ≈ 76-80 GB, which is **18-19 ms**. That caps one user at about
  3.51 / 0.019 = 185 tok/s, and you cannot beat it without changing the weights (forbidden).
- Compute ridge: BF16 at 206 FLOP/B means about 55 tokens per expert per step (FP8: about 110). That is about 3,500
  (FP8: 7,000) tokens per step before MoE stops being weight-bound. Decode alone never gets there (D x 6 ≤ 1,000), so
  **at high D, prefill tokens ride along inside the weight stream almost for free**.

**Prefill, per new token at ~142k context.**
- About 15.6 GF of GEMMs (encoder only) + 1.5 GF attention + 1.75 GF indexer ≈ 19 GF.
- That is ~7-10 µs of node time per token (BF16-exact MoE at 60-70% of peak). A 5k-token turn costs ~40-50 ms of node
  time.
- A cold 142k prompt costs ~1.0-1.5 s.

**The knee.** Per-step cost rises steeply with D: from 7% of experts at D = 1 to 100% by D ≈ 32. Slower decode raises
D, which slows decode further. On H200 that loop bites between c32 and c96. Anything that shortens the full-expert
step (kernel bandwidth efficiency, fewer non-expert bytes, fewer stalls) moves the knee right.

### 1.4 Where today's best loses (vLLM 0.33, TP4)

- **c1:** 10.4 ms per step against a ~2 ms floor. The losses are fallback kernels, ~700 kernel boundaries,
  ~110 NCCL-class collectives, and host work.
  - TTFT 0.45 s mean, of which the GPU part should be ~60-80 ms. The rest is tokenizing and templating a 285k-token
    message array on every request, prefix hashing, and replay.
- **c16:** mean ITL 6.0 ms gives a step of 21 ms, while D is only ~3-4 (a ~6 ms floor). p90 is 8.75 ms because
  4,096-token prefill chunks at 150k context stall every decoder.
- **c64:** e2e 20 s lengthens the cycle, so y is only 65k. At this D the step should be ≤ 20 ms; it runs 68 ms
  (19.5 ms x 3.51).
- **c128:** server GPU cache hit 0.297 (theoretical 0.949), mean new tokens per request 63k instead of 5k, TTFT p90
  732 s. That is a KV thrash collapse in a ~15 GiB/GPU replicated pool. The indexer's [4096 x 1M] bf16 logits buffer
  alone is 8 GiB per GPU.

---

## 2. Gates and things not to do

### 2.1 The KL gate (< 1e-5 per token) shapes kernel design

Treat these as hard requirements:

- **Reproduce the reference's fake-quant points exactly.**
  - FP8 activation quantization with block 32 and UE8M0 scales, before every FP8 or FP4 linear.
  - FP4 q and k quantization in the indexer.
  - FP8 quantization of o before `wo_a`.
  - On Hopper the bit-faithful path is: round activations to the FP8 grid, dequantize both operands to BF16 exactly
    (E2M1 x 2^k and E4M3 x 2^k are both exact in BF16), then BF16 MMA with fp32 accumulation. Products are exact; only
    summation order differs. That is typically KL around 1e-7 or below.
  - Marlin-style W4A16 *without* the FP8 activation rounding is a numerically different model. If the reference
    engine rounds activations to FP8, that difference may or may not stay under 1e-5. Measure it, don't assume.
- **The router must be fp32 with the reference's formula.** Expert-choice flips are the main source of large per-token
  KL, so never compute gate logits in bf16.
- **All-reduce sums in fp32** where the reference does (row-parallel outputs and the MoE output). A bf16 reduction
  halves NVLink bytes but adds rounding. Measure the KL before using it.
- **Bounded replay is not equivalent to full 40-layer prefill**, per both the SGLang cookbook and resin's README.
  - It is on by default in vLLM and SGLang and is DeepSeek's own (DeepInfer) behavior, so the reference engine
    probably uses it. Confirm which mode the KL reference ran, and match it.
- **Build a KL harness first.**
  - Teacher-force the reference's logits over a few hundred AgentX-like prompts, at long context.
  - Gate every kernel swap on mean and p99 per-token KL, and on routing agreement. Keep a ledger of each numeric
    substitution.
- **Run the GSM8K gate with real DSpark verification** (probabilistic draft, block rejection), not the forced-AL path.

### 2.2 Non-levers and rule violations (a world-class team would *not* do these)

- **Skipping draft computation, or verifying only up to the forced acceptance length.**
  - Under forced AL the emitted tokens don't depend on draft quality, so this would "work". It also breaks the
    benchmark's premise.
  - The same goes for quantizing the draft more aggressively than the checkpoint, or swapping DSpark for another
    method.
- **Lossy KV or weight compression of any kind** beyond the checkpoint recipe: FP4 SWA, FP8 LM head, INT4 experts.
- **Pipeline parallelism.** In weight-bound decode each micro-batch re-reads that stage's weights, so the bytes per
  output token grow with the micro-batch count. At c1 the stages serialize.
- **Disaggregating by GPU.**
  - The non-Engram weights are about 306 GB. A 2+2 split needs 153 GB per GPU, more than 141 GB. A 1-GPU prefill
    instance is impossible.
  - Prefill and decode can only be separated in time or across SMs on the same GPUs.
- **Two-batch overlap (TBO) for weight-bound decode.**
  - Each micro-batch streams the same ~72 GB of experts separately. L2 at 50 MB cannot hold even one layer's experts
    (~1.8 GB per GPU).
  - Use TBO only where a step is compute- or communication-bound (big prefill steps). See L10.
- **Turning DSpark off at high c.** The SGLang cookbook does this for Blackwell high-throughput recipes. On H200 decode
  is weight-bound, so 3.51 tokens per weight pass beats 1 everywhere.

---

## 3. Ranked levers

Expected gains are stated for this workload on 4x H200 against today's vLLM TP4 baseline unless noted. "KL" means risk
to the per-token KL gate.

### L1. Capacity: a KV design that cannot thrash

- **What:**
  - (a) Attention DP over the 4 GPUs for c >= ~64, so KV is not replicated. That is ~45M tokens per GPU, or 180M on
    the node, against ~17M today.
  - (b) A pinned host KV tier, write-back after every prompt prefill, keyed by the radix or page hash.
    - 3 TB is about 3.4 billion tokens, more than everything an hour at c256 produces (~180M new tokens, about
      160 GB). Nothing ever needs recomputing.
    - Reload costs 126 MB per 142k context: ~2.5 ms over PCIe, ~0.4 ms from a peer over NVLink.
  - (c) Fuse indexer scoring with a streaming top-k so the [batched_tokens x max_model_len] logits buffer
    (8-16 GiB per GPU) is never allocated.
  - (d) Admission control: never evict a session prefix whose owner is in think time while host capacity exists.
    Spill to host instead of dropping. Cap decode admission before the pool would thrash.
  - (e) Pin shared global prefixes (system and tool blocks) and replicate them on every DP rank.
- **Regime:** c >= 96 (essential); also p90 TTFT at all c.
- **Gain:**
  - c128 goes from 10.5k tok/s/GPU (thrash) to ~180-195k (think-time bound: 128 x 138k / (16.5 + ~7) / 4).
  - It extends the curve to c256-c320 (~350-420k).
  - Freeing the indexer buffer alone adds ~50% to the vLLM TP4 pool.
- **Verify:**
  - Log `server_gpu_cache_hit_rate` and the CPU-tier hit rate against `theoretical_cache_hit_rate` (0.95-0.97). The
    gap should stay under 0.01.
  - Track new tokens per request (should stay ~5k) and the KV pool occupancy trace across the hour.
- **Prior art:**
  - SGLang HiCache (<https://lmsys.org/blog/2025-09-10-sglang-hicache/>), used in the B200/B300 DPA recipes with
    `hicache-ratio 4, write_back`.
  - Mooncake (<https://arxiv.org/abs/2407.00079>), LMCache (<https://github.com/LMCache/LMCache>).
  - Baseten deepseek-ultrafast keeps per-conversation KV in host memory and moves it on every request
    (<https://github.com/basetenlabs/deepseek-ultrafast>).
  - vLLM V4.1 blog (DEP2 for capacity: <https://vllm.ai/blog/2026-10-07-deepseek-v41-flash>).
- **Risks:**
  - Host-tier bugs (stale pages, races with SWA tails) can silently corrupt context. Hash-verify on reload in tests.
  - PCIe contention if other tenants share the switch.
  - KL: none, since caching is exact. But replay versus stored SWA tails must match the reference mode (L11).

### L2. Hopper-native MXFP4 MoE kernels at the HBM roofline, with exact numerics

- **What:**
  - **Decode** (1-60 tokens per expert): a persistent split-K grouped GEMV/GEMM in the Marlin style.
    - It streams FP4 nibbles and UE8M0 scales with TMA and dequantizes to BF16 in registers. The E2M1 lookup uses
      `prmt`; the UE8M0 scale is applied by adding to the exponent field, which is exact.
    - The input is the FP8-grid-rounded activation (bit-faithful to the reference) and accumulation is fp32.
    - Target ≥ 85% of 4.8 TB/s. The w13 GEMM is fused with SwiGLU (the clamps), the routing weight, and FP8 rounding
      for w2. The shared expert (FP8) runs as a co-scheduled task in the same launch.
  - **Prefill or mixed steps** (≥ 50 tokens per expert): a WGMMA grouped GEMM.
    - Baseline: BF16 with exact dequant, about 600-700 TF.
    - Optional FP8 WGMMA where it can be made exact (L19).
- **Regime:** every point. Experts are 60-90% of decode bytes and about 55% of prefill FLOPs.
- **Gain:**
  - c1: experts take ~1.1 ms of a ~3 ms target step. A stock Marlin-MoE-class kernel at ~60% of bandwidth spends
    ~1.8 ms.
  - At high D (72 GB per GPU per step): 17.2 ms at 4.2 TB/s against ~25-30 ms at 2.5-3 TB/s. That is a 1.5-1.8x
    faster step where it matters most.
  - Moves the knee right.
- **Verify:**
  - A kernel microbenchmark sweeping tokens-per-expert from 1 to 128, reporting achieved GB/s against an
    `nvbandwidth` copy baseline.
  - Nsight `dram__throughput`.
  - The KL harness, comparing MoE outputs bitwise against a BF16-dequant reference GEMM.
- **Prior art:**
  - Marlin (<https://github.com/IST-DASLab/marlin>) and vLLM's MoE-Marlin MXFP4 path.
  - Machete, Hopper mixed-input GEMM
    (<https://neuralmagic.com/blog/introducing-machete-a-mixed-input-gemm-kernel-optimized-for-nvidia-hopper-gpus/>).
  - CUTLASS example 55, Hopper mixed-dtype GEMM
    (<https://github.com/NVIDIA/cutlass/tree/main/examples/55_hopper_mixed_dtype_gemm>).
  - DeepGEMM SM90 FP8 grouped GEMMs (<https://github.com/deepseek-ai/DeepGEMM>).
- **Risks:**
  - Register pressure at N = 576 per GPU shard.
  - TMA box alignment for 32-element scales.
  - KL: low if the FP8 activation rounding is reproduced. Without it, unknown (section 2.1).

### L3. Hopper port of V4.1 sparse attention and the FP4 indexer

- **What:**
  - **Sparse MLA decode and prefill kernels** for the V4.1 cache formats: FP8 SWA rows of 528 B (512 E4M3 + 16 UE8M0)
    and FP4 compressed rows of 288 B (E2M1 + E4M3 per 16).
    - Dequantize to BF16 in SMEM and run BF16 WGMMA.
    - Use FlashMLA's Hopper "crossover" trick: a 2-CTA cluster shares dequantized KV through distributed shared
      memory, so dequant cost is halved.
    - Pack (heads x verify tokens) into M: 16 heads x 6 tokens under TP4, 64 x 6 under DP.
    - Fuse q-RoPE, attention with sink, inverse RoPE on O, and the FP8 rounding of O (FlashMLA's
      fused-norm-rope-attn-rope-cast design).
  - **Indexer.**
    - Transcode FP4 q and k to E4M3 with one fp32 scale per token by folding the per-32 exponents. This is exact
      whenever a token's block exponents span ≤ ~6 binades, which is near certain after `k_norm`. Check at write time,
      with a fallback.
    - That allows DeepGEMM's existing SM90 FP8 MQA-logits kernels (paged and non-paged), or a custom kernel fused with
      ReLU x weights.
    - Fuse block-max (layer 20's candidates) and a **streaming top-512** (DeepSelect-style radix select) into the
      scorer so logits are never materialized.
  - **Sequence-split the indexer across GPUs** under TP:
    - Each rank scores a quarter of the keys with all 32 heads, takes a local top-512, all-gathers 4 x 512
      (score, idx) per query and merges.
    - The global top-k equals the top-k of the union of local top-k's.
    - The reference instead all-reduces full score vectors: 6 x 285k x 4 B = 6.8 MB per layer at c1.
- **Regime:** all. Prefill indexer cost grows with context (TTFT); decode attention is ~5-10% of the step at high D.
- **Gain:**
  - Removes the 8 GiB buffer (counted in L1).
  - 2-4x on attention and indexer time against fallbacks.
  - Long-context prefill: the vLLM blog reports sparse-logits kernels giving 1.43x at 512k and 2x at 1M on GB300. On
    H200 the indexer is ~10% of prefill FLOPs at 142k and ~25% at 500k.
- **Verify:**
  - Per-layer kernel benchmarks at 64k, 256k and 1M context, against the reference top-k sets. Index-set agreement
    should be 100% except ties.
  - TTFT at c1 on long sessions.
- **Prior art:**
  - FlashMLA Hopper FP8 sparse decode deep dive: 410 TF on H800 with crossover
    (`third_party/FlashMLA/docs/20250929-hopper-fp8-sparse-deep-dive.md`). The last Hopper-capable commit is
    <https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7>.
  - DeepGEMM `sm90_fp8_mqa_logits`.
  - DeepSelect (<https://github.com/deepseek-ai/DeepSelect>).
  - resin's paged FP4 indexer and CED candidate scoring (<https://github.com/ekzhang/resin>).
- **Risks:**
  - The transcode is exact only under the exponent-span condition. Fall back to a BF16-dequant scorer when it fails.
  - Top-k ties change index sets, which has tiny KL impact.
  - The 2-CTA crossover needs at least 2 head groups. Under TP4 there are only 16 heads per GPU, so pack verify tokens
    into M instead.

### L4. Latency-chain engineering for low-concurrency decode: fusion, PDL, persistent megakernel

- **What:** The c1 step is a chain of about 700 dependent stages: 40 layers x ~15 stages, plus the draft (3 layers,
  5 Markov steps, sampling, acceptance). Three escalating steps:
  - (a) A **fusion plan** that cuts it to ~9 kernels per layer (see the fusion map below).
  - (b) **PDL** on every kernel, so each kernel's prologue, including the weight TMA loads (which don't depend on the
    previous kernel's output), overlaps the predecessor's tail.
  - (c) A **persistent decode megakernel**:
    - Tile-level tasks with in-kernel NVLink communication.
    - The next layer's attention and shared weights stream while the current all-reduce resolves.
    - Routed-expert loads are issued the moment top-k is known.
- **Regime:** c1-c16 (D ≤ ~4), where fixed latency is 40-70% of the step.
- **Gain:**
  - Budget for a c1 step: bandwidth ~1.9 ms; kernel boundaries ~1-2 ms in graphs today; collectives 0.4-2 ms;
    draft/sample/accept ~0.3 ms.
  - (a)+(b) reach ~4-4.5 ms; (c) reaches ~3-3.5 ms. That is p90 interactivity of about 700 → 900-1,150 tok/s/user,
    against 312 today.
  - Context: TileRT's persistent engine holds the best c1 marks on GB300 (1,515-1,724 tok/s/user at TP8-24). Baseten's
    TP4 GB300 engine steps in 3.3 ms, or about 1,060 tok/s at AL 3.51.
- **Verify:**
  - Nsight Systems timeline of one c1 step: count kernels, measure gaps between them, and compare achieved DRAM
    bandwidth with the byte budget.
  - The target is at least 55% of the bandwidth floor.
- **Prior art:**
  - TileRT (<https://github.com/tile-ai/TileRT>); SemiAnalysis on its persistent engine
    (<https://newsletter.semianalysis.com/p/ultra-high-interactivity-on-nvidia>).
  - Hazy Research "No Bubbles" Llama megakernel on H100 (<https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>).
  - Mirage persistent kernel (<https://github.com/mirage-project/mirage>).
  - PDL (<https://docs.nvidia.com/cuda/cuda-c-programming-guide/#programmatic-dependent-launch-and-synchronization>).
  - The counterpoint: arXiv 2611.00495 found PDL alone gave 5.7% on an H100 megakernel and that megakernel gains
    shrink once bandwidth saturates (<https://arxiv.org/abs/2611.00495>).
- **Risks:**
  - High engineering cost: the megakernel is weeks of work.
  - Grid-barrier deadlocks with NCCL or host-fetch overlap. resin hit exactly this between DeepGEMM grid sync and
    asynchronous Engram fetches.
  - KL: none if the math is unchanged.

**Fusion map** (decode). Savings are per c1 step and approximate.

| Fused kernel | Replaces | Saving |
|---|---|---|
| AR(prev sublayer, fp32) + hc_post + hc_mixes (RMS over 4x5120, 24x20480 GEMV, 20 Sinkhorn iterations) + hc_pre + RMSNorm + FP8 rounding | 6-8 kernels and 1 collective | ~10-15 µs per sublayer, so ~1 ms per step |
| wq_a + wkv + indexer weights_proj + compressor wkv/wgate on one input | 3-5 GEMVs | ~3 µs per layer |
| q_norm + wq_b + indexer wq_b + q RoPE + FP4 rounding of the indexer q | 3-4 kernels | ~3 µs per layer |
| KV store: kv_norm + RoPE + FP8 quant + SWA ring write; compressor pool + norm + RoPE + FP4 quant + C-KV write + index-key path | 6-10 kernels | ~5 µs per source layer |
| Indexer scoring + candidate block-max + streaming top-k | 3-4 kernels plus a materialized buffer | ~10-20 µs per indexer layer |
| Sparse attention + O inverse RoPE + FP8 rounding | 3 kernels | ~3 µs per layer |
| wo_a (block-diagonal, FP8 storage, dequantized in-kernel) chained into wo_b, with the AR in the epilogue | 2-3 kernels and 1 collective | ~5 µs per layer |
| Router: fp32 GEMV + sqrt-softplus + bias + top-6 + renorm x1.5 + token permute (Mega-Gate equivalent) | 4-6 kernels | ~5 µs per layer |
| Shared + routed experts (w13 + SwiGLU clamps + routing weight + FP8 rounding + w2 + combine) with the AR/RS in the epilogue | 4-6 kernels | ~10 µs per layer |
| Engram: hash (at step start) + UVA gather (prefetched) + dequant + wkv + gate + residual add | 5+ kernels and 1 collective | ~20 µs per Engram layer |
| LM head + temperature + Gumbel-max/top-p sampling without materializing logits; acceptance and KV commit on device | 4-6 kernels and a host sync | ~30-60 µs per step |
| DSpark: main_proj + norm + embed; the 5-step Markov loop as one kernel with its 16.5 MB weight shard resident in L2 | ~25 kernels | ~50-100 µs per step |

### L5. NVLink collectives: low-latency, fused, fewer of them

- **What:**
  - A c1 step under TP4 has about 110 collectives: 80 layer all-reduces, embedding, LM-head all-gather, Engram, and
    the draft's.
  - Replace NCCL ring (~15-25 µs each at 60-120 KB) with:
    - one-shot push all-reduce on **symmetric memory**, with lamport flags (no barrier);
    - or **NVLS multimem** (`multimem.ld_reduce` + `multimem.st`, in-switch reduction, fp32 add);
    - both fused into the producer GEMM's epilogue (write partial sums straight into peers' buffers) and the
      consumer's prologue (the reduction plus the mHC/norm/quant fusion in L4).
  - Fewer collectives: use the sequence-split indexer (L3) and shard Engram wkv by hc copy.
- **Regime:** c1-c32, latency-bound. At high c, NVLS cuts all-reduce traffic by about a third.
- **Gain:** 110 x (15-20 → 3-5 µs) ≈ 1.2-1.6 ms off a c1 step, which is 25-40% of the target step. Smaller at high c,
  where the payload dominates.
- **Verify:**
  - Microbenchmark all-reduce latency at 60 KB, 1 MB and 10 MB: NCCL, custom one-shot, NVLS.
  - Confirm NVLS multicast works in the Modal 4-GPU container (`cuMulticastCreate` succeeds; NCCL_NVLS_ENABLE=1 and
    the NCCL log shows NVLS).
- **Prior art:**
  - FlashInfer `trtllm_allreduce_fusion`, with patterns `kARResidualRMSNorm[FP8Quant]`
    (`third_party/flashinfer-0.7.1/flashinfer/comm/trtllm_ar.py`).
  - vLLM custom all-reduce; TensorRT-LLM lamport one-shot all-reduce.
  - PyTorch SymmetricMemory (<https://docs.pytorch.org/docs/stable/symmetric_memory.html>).
  - PTX multimem (<https://docs.nvidia.com/cuda/parallel-thread-execution/>).
  - DeepGEMM Mega MoE, which overlaps NVLink with compute on symmetric memory (SM100 only).
- **Risks:**
  - An all-reduce with an fp32 sum but a different order from NCCL changes the low bits, so check KL.
  - NVLS may be unavailable on Modal, in which case fall back to one-shot.
  - Lamport buffers need careful reuse across CUDA graph replays.

### L6. Scheduling prefill against decode, by regime (the p90 ITL and TTFT lever)

- **What:** Disaggregating by GPU is impossible (section 2.2), so separate prefill and decode in time or across SMs,
  and choose the policy by D:
  - **Low D (≤ ~8 decoders).**
    - A prefill chunk of more than ~100 tokens touches all 384 experts, which turns a ~3-6 ms decode step into a
      ≥ 17 ms full weight stream.
    - So do **not** piggyback small chunks. Run each request's new tokens (~5k) as one compute-bound burst
      (~40-50 ms), at a controlled cadence (`prefill-decode-interval`-style).
    - Or run prefill **concurrently on an SM partition** (green contexts or a persistent-kernel SM split): decode is
      bandwidth-bound and needs fewer SMs; prefill is compute-bound.
  - **High D (≥ ~30).** Every step streams all experts anyway. Fill each step with prefill tokens up to the compute
    ridge (~2-3k tokens per step in BF16) with stall-free batching. The prefill is then nearly free in bandwidth.
  - **TTFT policy.** Shortest-new-tokens first with aging (cold 50-150k first turns must not starve). Context-parallel
    prefill for large cold prompts (L12).
- **Regime:** c8-c256 for p90 ITL; TTFT everywhere.
- **Gain:**
  - c16: p90 from 114 to ~500-650. Today's p90 versus mean gap (114 vs 166) is the stall signature; the
    bandwidth-floor step at D ≈ 1-3 is 3-5 ms.
  - c64-c256: absorbing ~40-60k new tokens/s inside weight-bound steps keeps the step at ~20-30 ms instead of
    alternating 17 ms decode with 40+ ms prefill steps.
- **Verify:**
  - Per-step trace with its prefill-token count, decode-token count and duration.
  - Per-request ITL histograms. The p90/mean ITL ratio should be ≥ 0.8.
- **Prior art:**
  - SARATHI-Serve stall-free batching (<https://arxiv.org/abs/2403.02310>).
  - POD-Attention (<https://arxiv.org/abs/2410.18038>); NanoFlow intra-device overlap (<https://arxiv.org/abs/2408.12757>).
  - semi-PD (<https://arxiv.org/abs/2504.19867>).
  - CUDA green contexts (<https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html>).
  - SGLang's `prefill-decode-interval` and `shortest-prefill-first` (B300 recipes); DistServe
    (<https://arxiv.org/abs/2401.09670>).
- **Risks:**
  - SM partitioning reduces peak bandwidth for decode, so measure the bandwidth versus SM-count curve.
  - Prefill bursts can still bunch up. An SLO-aware scheduler that tracks each request's running ITL is needed to
    protect p90.
  - KL: none.

### L7. Parallel layout per regime: TP-MoE, TP or DP attention, a hybrid; no EP, PP or TBO in decode

- **What and why:**
  - **MoE.** Use expert tensor parallelism: every GPU holds 1/4 of every expert's 2304 columns (576 per GPU),
    gate/up sharded identically for a local SwiGLU, w2 row-parallel.
    - Bytes per GPU equal EP's at high D and are *perfectly balanced* at every D.
    - EP4 at c1 sends 24-28 experts to 4 GPUs with ~1.4-1.6x max/mean imbalance, which directly lengthens the step.
    - EP plus EPLB hot-expert replication costs ~19 MB x 40 layers per replica and only fights a problem TP-MoE
      doesn't have.
    - EP's real advantage is multi-node scale; on 4 NVLink GPUs it buys nothing for decode.
  - **Attention.** This is MLA-style with one KV latent, so head-TP replicates KV. At 890 B/token that is affordable
    with a host tier.
    - Per GPU per step, TP reads ~3.5 GB of non-expert weights plus ~27-57 MB per decoding request (gathered KV for
      its 16 heads plus a quarter of the index keys). DP reads ~8 GB plus ~12-20 MB per request on average. On bytes
      alone, TP wins up to D ≈ 120+.
    - TP's costs: (i) ~3x more NVLink traffic (two fp32 all-reduces per layer, versus DP + TP-MoE's FP8 all-gather
      plus fp32 reduce-scatter); (ii) prefill steps with thousands of tokens make TP all-reduces prohibitive
      (~7 GB per step).
    - So: **TP attention + TP-MoE for c ≤ ~32; DP attention + TP-MoE for c ≥ ~64**, chosen per InferenceX point.
  - **Hybrid (stretch).** Keep replicated attention weights (+3.9 GB per GPU) and replicate KV with NVLS multicast
    stores (KV writes are tiny).
    - Then decode tokens use head-TP (each GPU reads only its slice) and prefill tokens use DP or sequence-split, in
      the same step.
  - **No PP.** No TBO in weight-bound decode (see 2.2); TBO is acceptable in large prefill or mixed steps that are
    compute- or communication-bound.
- **Regime:** all.
- **Gain:**
  - c1-c16: TP-MoE over EP4 is about 20-30% on the expert part. TP attention over DP saves ~4.5 GB per step, ~1 ms.
  - c ≥ 64: DP attention is required for capacity (L1) and communication.
  - Hybrid: +5-10% at c32-c128.
- **Verify:**
  - Measure step time against D for each layout at fixed context and k = 5, using a synthetic decode harness with
    natural routing on AgentX prompts.
  - Find the TP/DP crossover in D.
- **Prior art:**
  - The vLLM V4.1 blog (TP4 for low latency, DEP for throughput).
  - resin, whose runner requires `attn_tp = 1` for its one-KV-head implementation and offers both TP and EP expert
    backends.
  - DeepSeek EPLB (<https://github.com/deepseek-ai/EPLB>); DeepSeek-V3 report on redundant experts
    (<https://arxiv.org/abs/2412.19437>).
  - LMSYS large-scale EP and TBO (<https://lmsys.org/blog/2025-05-05-large-scale-ep/>).
- **Risks:**
  - TP-MoE's 576-wide shard is awkward for some kernels: the SGLang cookbook notes per-partition intermediate must be a
    multiple of 128, and 576 is not. A custom kernel avoids this.
  - Layout switching between concurrency points is fine, since each point is a separate run.
  - KL: fp32 reduction semantics, as in L5.

### L8. Host path: front end, tokenization, scheduler, CUDA graphs

- **What:**
  - **A Rust/C++ front end** (vLLM has a Rust front end; there is the `fastokens` tokenizer backend; DeepSeek's
    `deepseek-recipe` Rust renderer).
  - **Incremental tokenization and templating per session.** Each request carries the *whole* 140-300k-token message
    array. Cache token IDs per message-prefix hash and tokenize only new messages; check offline that this equals
    full tokenization on all 393 sessions.
  - **Prefix matching** with page hashes in native code.
  - **An overlap scheduler** that plans step N+1 while N runs, with no host sync per step.
    - Spec-decode acceptance, KV commit and rollback, and page-table updates all stay on the device.
    - Plan for k+1 positions and let the device apply the accepted count.
  - **Full-step CUDA graphs** (draft + verify + sample + accept) for every decode batch bucket and every k.
    - Piecewise graphs for mixed steps: layers 0-20 on the full batch, 21-39 on the trimmed batch (vLLM).
    - **Never fall back to eager.** The SGLang H200 recipe OOMed when verify exceeded the captured batch.
    - Pre-JIT every DeepGEMM-style shape before warmup.
  - NUMA and CPU pinning; GC off in the hot loop.
- **Regime:** TTFT at all c; ITL at c8-c128, where the host plans big batches.
- **Gain:**
  - c1 TTFT from 0.45 s mean (0.56 s p90) to ~0.10-0.15 s. Tokenizing ~285k tokens alone is ~60-140 ms per request in
    Python.
  - resin measured host coordination at 60.9 ms per engine step against 21.6 ms of device time (batch 8, B300) before
    overlap. Its overlap work cut kernels per forward from 5,116 to 1,436.
  - Expect +5-15% ITL at mid c and the removal of tail stalls.
- **Verify:**
  - Front-end and scheduler time per request and per step (py-spy; Nsight with NVTX).
  - Tokenization equality tests.
  - Graph-replay coverage: zero eager steps.
- **Prior art:**
  - SGLang zero-overhead overlap scheduler; vLLM async scheduling and Rust front end.
  - resin's Rust engine (`third_party/resin/docs/scheduler.md`, `cuda-graphs.md`).
  - deepseek-recipe (named in the model card).
- **Risks:**
  - A tokenization mismatch at message boundaries means wrong tokens, which hurts KL and accuracy. Keep
    full-tokenization as a verification path.
  - Graph memory overhead. Share memory pools.

### L9. Session-affine, context-weighted routing with cheap KV migration (DP attention)

- **What:**
  - Route by session (x-correlation-id) to the DP rank holding the prefix, but weigh load by decode tokens plus a
    context-length-weighted attention cost plus pending prefill.
  - When the preferred rank is overloaded, **migrate the KV** rather than recompute: a peer NVLink copy of 126 MB per
    142k context is ~0.4 ms; host is ~2.5 ms.
  - Send subagents (fresh contexts) to the least-loaded rank.
  - Replicate global hot prefixes on all ranks.
- **Regime:** c >= 32 under DP attention.
- **Gain:**
  - With c64 split over 4 ranks (~16 sessions each), Poisson imbalance makes the busiest rank ~1.3-1.5x average. In
    lockstep MoE the slowest rank sets the step: about 5-15%.
  - Removes cache misses caused by routing, which protects p90 TTFT.
- **Verify:** Per-rank decode tokens and attention time per step; distribution of cache hits by rank.
- **Prior art:**
  - The B300 recipe already uses sglang-router `consistent_hashing` on correlation IDs.
  - Dynamo KV router (<https://github.com/ai-dynamo/dynamo>).
  - Baseten moves KV instead of using prefix-aware routing.
- **Risks:** Race conditions during migration. KL: none.

### L10. MoE communication/compute overlap at high concurrency (Hopper Mega MoE analogue)

- **What:**
  - With DP attention and TP-MoE, each layer all-gathers FP8 activations and reduce-scatters fp32 partial sums.
  - At 2,500 mixed tokens per step that is ~47 MB per layer per GPU, ~1.9 GB per step, about **5 ms at 370 GB/s**.
  - Overlap it inside the MoE kernel: chunk tokens; start the GEMM on locally resident tokens while remote chunks
    arrive through symmetric memory; push partial sums to their owners from the epilogue.
  - The weights are still read once per step (unlike TBO).
  - Use NVLS for the gather and reduction where available.
- **Regime:** c >= 128 (mixed prefill + decode steps of ~20-35 ms).
- **Gain:** Hides most of the ~5 ms, about 10-20% of the step at high c, so roughly 10-20% more interactivity there or
  ~10% more headroom in c.
- **Verify:** Step traces with and without overlap; NVLink utilization counters.
- **Prior art:**
  - DeepGEMM Mega MoE (SM100, `third_party/DeepGEMM/README.md`).
  - Flux (<https://arxiv.org/abs/2406.06858>), Comet (<https://arxiv.org/abs/2502.19811>).
  - Triton-distributed (<https://github.com/ByteDance-Seed/Triton-distributed>).
- **Risks:** SM contention between communication and GEMM warps (the megakernel paper's warning about reserved SMs
  adding GEMM waves). KL: none if the fp32 reduction is kept.

### L11. CED-aware prefill: bounded replay, stored SWA tails, and skipping the decoder on non-final chunks

- **What:**
  - Run layers 0-19 (plus layer 20's compressor) on every new token. Run layers 21-39 only on the final ~128-140
    tokens of the request's last chunk.
  - Store the **SWA ring and compressor partial state at each prompt end**: ~2.7 MB per session, in host. The next turn
    then resumes without replay.
  - Do not cache decode-generated KV for reuse. The replay re-sends trace text, not our output.
- **Regime:** TTFT and high-c compute.
- **Gain:**
  - Prefill FLOPs per token drop from ~32 to ~16 GF (about 2x). vLLM reports ~30% TTFT gain end to end.
  - SWA tails save the ~128-token replay, ~1-3 ms per turn.
- **Verify:** TTFT and prefill tokens/s with each mode on and off.
- **Prior art:**
  - DeepInfer's approximate SWA reconstruction (resin README).
  - SGLang `enable-decoder-swa-bounded-replay` and `swa-prefix-tails`; the vLLM V4.1 blog.
- **Risks:**
  - **KL: medium.** Bounded replay is not bit-equivalent to a full 40-layer prefill. Match the reference engine's mode.
    If the reference uses full prefill, this lever may be unavailable. Find out first.
  - Stored tails must be bit-identical to what replay or prefill would produce in the reference mode.

### L12. Chunked and context-parallel prefill for long, cold prompts

- **What:**
  - Once the indexer buffer is gone (L3), chunk size is bounded by activations, not a 1M-wide buffer. Use 8-32k for
    cold prompts (H200 recipes are stuck at 4,096).
  - On H200 a 4k chunk is already compute-bound (4096 x 19 GF ≈ 78 TF is about 30 ms, against a 17 ms expert stream),
    so bigger chunks are mostly about fewer passes and less scheduler overhead.
  - Under DP attention, split a large cold prompt **across all 4 ranks by sequence** for its attention, indexer and
    projection work (KV all-gathered: 89 MB per 100k tokens). Otherwise one rank does all ~9.8 GF per token of attention-side work
    while the others wait.
- **Regime:** p90 TTFT at c >= 16 (cold first turns of recycled sessions) and very long sessions (up to 1M).
- **Gain:** Cold 100k-token TTFT from about 2 s on one DP rank to about 0.6-0.8 s. This mostly moves p90 TTFT.
- **Verify:** TTFT broken down by new-token bucket; look at the p90 tail.
- **Prior art:**
  - resin context parallelism ("CP partitions query attention while retaining replicated KV").
  - The vLLM/SGLang DCP/PCP options in the InferenceX metrics (`dcp_size`, `pcp_size`).
- **Risks:** Complexity in the DP scheduler. KL: summation order only.

### L13. Engram: host tables done right, with lookups prefetched off the critical path

- **What:**
  - One pinned, **huge-page-backed** host copy per NUMA node (2 x 202 GB, within the 3 TB cap), mapped into all GPUs
    through UVA. No per-rank sharding and no collective per Engram layer.
  - Compute n-gram hashes when token IDs become known:
    - verify tokens at the end of the draft;
    - prefill chunks one chunk ahead.
  - Issue both layers' gathers (24 rows x 264 B per token per layer) at step start, so layer 1 never waits on PCIe.
  - Fuse dequant, wkv, gate and add.
  - At c ≤ 16 there is an alternative: tables row-sharded in HBM (50 GB per GPU) with peer reads. The SGLang
    `lookup: peer_read` option is bitwise identical. This is viable because KV is small there.
- **Regime:** c1-c8 latency; prefill throughput.
- **Gain:**
  - Removes ~20-60 µs of exposed PCIe latency per step at c1, plus the per-layer collective.
  - vLLM reports up to 10x faster prefill lookups with transparent huge pages.
- **Verify:** Exposed Engram time in the c1 trace should be ~0. Measure prefill lookup GB/s.
- **Prior art:**
  - vLLM V4.1 blog (asynchronous Engram prefetch, THP).
  - SGLang `engram-config` placement and lookup options.
  - Engram reference (<https://github.com/deepseek-ai/Engram>).
- **Risks:**
  - IOMMU/ATS translation overhead on 200 GB host tables.
  - NUMA cross-socket latency.
  - Grid-barrier conflicts with asynchronous fetches inside a megakernel (resin hit this).
  - KL: none, since lookups are exact.

### L14. Draft length per concurrency, draft/verify pipelining, DSpark fusion

- **What:**
  - **Choose k per concurrency point.**
    - In weight-bound decode, tokens per weight pass is AL(k), so k = 5 (3.51) wins whenever steps are bandwidth-bound.
      My model says that holds through c ≈ 192.
    - At compute saturation (c ≥ 256) verify FLOPs per output token matter: 6/3.51 = 1.71 at k = 5, 1.53 at k = 4,
      1.38 at k = 3. So sweep k ∈ {3, 4, 5}. The model shows k = 4 a few percent ahead at c256-c320, within its error.
  - **Two-group pipelining at c2-c16.** Run group A's draft while group B verifies.
    - At small D the two groups touch nearly disjoint experts: g(12) ≈ 2 x g(6). Splitting costs little extra
      bandwidth and hides the ~0.3 ms draft and dependency bubble.
    - Turn it off at high D.
  - **DSpark fusion:** the Markov 5-step loop in one kernel with its weights in L2; the draft LM head fused with
    sampling.
- **Regime:** k everywhere; pipelining at c2-c16.
- **Gain:**
  - k = 5 against k = 3 is +6-10% interactivity at c1 by my model.
  - Pipelining: +5-15% at c2-c16. Fusion: ~0.1-0.2 ms per step at c1.
- **Verify:** AgentX sweeps at each c for k ∈ {3, 4, 5}. A per-step trace with and without group pipelining.
- **Prior art:**
  - SmartSpec, goodput-driven speculation length (<https://arxiv.org/abs/2406.14066>).
  - SpecDec++ (<https://arxiv.org/abs/2405.19715>).
  - InferenceX recipes (k is the only DSpark knob).
- **Risks:**
  - Rule interpretation: per-point k is explicitly allowed. **Per-step dynamic k is a grey area; ask before using
    it.**
  - Follow the golden-AL measurement's convention for whether k < 5 truncates the 5-block or runs a shorter block.

### L15. mHC: fused Sinkhorn and lazy "shifted HC"

- **What:**
  - A fused kernel: RMS over the 4 x 5120 stream, the 24 x 20480 fp32 (or TF32, matching the reference) mixes GEMV,
    20 Sinkhorn iterations, and pre/post/comb split and apply. Folded into the all-reduce epilogue (L5).
  - In prefill, carry residual updates lazily across sublayers (resin's "lazy shifted HC"). Materialize the 4x stream
    only for Engram, DSpark taps and the output.
- **Regime:** c1 latency (80 instances per step); prefill memory traffic (the 4x residual is ~40 KB per token per
  sublayer).
- **Gain:** ~0.3-0.6 ms per c1 step; ~5% of prefill time.
- **Prior art:**
  - DeepGEMM Mega mHC (SM100) and `sm90_tf32_hc_prenorm_gemm` (exists for SM90).
  - TileKernels mHC kernels (SM90-capable; <https://github.com/deepseek-ai/TileKernels>).
  - vLLM's mHC multistream (~4% at TP4).
- **Risks:**
  - **KL:** the reference's prenorm reduction order. resin matched DeepInfer's fixed 16-way prenorm reduction for
    bitwise slicing. Mismatched TF32 versus fp32 paths could exceed 1e-5. Test.

### L16. Sampling and acceptance on the device

- **What:**
  - LM-head GEMM fused with temperature, top-p and Gumbel-max sampling (the reference samples by Gumbel-max), with no
    fp32 logits materialized.
  - Forced or real acceptance, KV commit and rollback, and next-step metadata all on the device, in the graph.
- **Regime:** c1-c16.
- **Gain:** ~50-100 µs per step plus the removed host sync. Enables L8's overlap.
- **Prior art:**
  - FlashInfer sorting-free sampling (<https://flashinfer.ai/2025/03/10/sampling.html>).
  - DeepSelect's sampling top-k path.
- **Risks:** RNG stream semantics differ from the reference; only distributional equivalence matters for KL.

### L17. Expert prefetch to L2 by pre-gating prediction (low c)

- **What:**
  - Apply layer L+1's router to layer L's hidden state (approximate: the residual stream drifts slowly) and issue
    `cp.async.bulk.prefetch.L2` for the predicted top experts' shards. At c1 that is ~4.7 MB per expert per GPU; L2
    is 50 MB.
  - The real routing is still computed exactly. This is a prefetch only.
- **Regime:** c1-c4, inside the megakernel or PDL setup.
- **Gain:** Hides part of the router-to-expert-load bubble per layer (~5-10 µs), about 5-10% at c1. Uncertain;
  prediction accuracy has to be measured.
- **Prior art:** Pre-gated MoE (<https://arxiv.org/abs/2308.12066>) and offloading-era expert prediction work.
- **Risks:** L2 pollution evicting useful lines. KL: none.

### L18. Lossless weight compression (speculative)

- **What:**
  - Entropy-code the routed-expert UE8M0 scales (1/17 of expert bytes, highly regular) and possibly the E2M1 nibbles,
    whose value histogram is non-uniform.
  - Decode in SMEM inside the MoE kernel.
  - This cuts HBM bytes in weight-bound steps.
- **Regime:** c ≥ 32 (weight-bound).
- **Gain:** 3-10% fewer bytes if decode keeps up at ~4 TB/s equivalent. Very uncertain.
- **Prior art:** DFloat11, lossless dynamic-length float compression for decode (<https://arxiv.org/abs/2504.11651>).
- **Risks:** Decode compute may cost more than it saves. KL: none (lossless).

### L19. Exact FP8 WGMMA paths for prefill compute

- **What:**
  - Weights: fold the per-32 UE8M0 scales into E4M3 values relative to one scale per 128-K block. This is exact when
    the block's exponent spread is ≤ ~6 binades; check offline per block and fall back otherwise.
  - Activations: per-32 promotion after each k32 WGMMA. FP32 FMAs on CUDA cores scale and accumulate.
  - This raises prefill MoE and dense GEMMs above the BF16 ceiling when the CUDA-core promotion cost allows.
- **Regime:** high c (compute-saturated), TTFT for cold prompts.
- **Gain:** If FP8 reaches ~1.0-1.2 PF effective against ~0.65 for BF16, prefill compute is 1.5x faster, which moves
  the saturation point from c ≈ 256-320 to ≈ 320-400. Uncertain: per-32 promotion may eat most of the gain.
- **Prior art:** DeepGEMM SM90 FP8 GEMMs (1x128 promotion); DeepSeek-V3 fine-grained FP8.
- **Risks:**
  - **KL:** exact only under the fold conditions. Activation promotion order differs from BF16-dequant accumulation.
    Small, but test.

### L20. CUDA graph coverage and memory for mixed steps

- **What:**
  - Bucketed graphs for (decode batch) x (prefill chunk bucket) mixed steps. Breakable prefill graphs around variable
    attention and indexer work.
  - Shared graph memory pools; capture before warmup.
- **Regime:** c32-c256.
- **Gain:** Removes launch-bound gaps in mixed steps. vLLM reports 30-40% less prefill compute time with decoder
  graphs, and up to 12% slowdown on short prompts without them.
- **Risks:** Graph memory competing with KV. Address churn from host-tier reloads (graphs must use fixed buffers).

### L21. Memory hygiene

- **What:**
  - Don't load the vision encoder (`language-model-only`).
  - Keep `wo_a` in FP8 storage instead of dequantized BF16: saves 1.3 GB at DP.
  - Single allocation pools with 2 MB pages; activation buffers reused across layers; draft and target workspaces
    shared.
- **Gain:** 2-5 GB per GPU more KV, plus a few percent bandwidth where BF16 copies of FP8 weights were being read.
- **Risks:** None material.

### L22. Long-context awareness

- **What:**
  - Balance DP ranks by total context, not request count.
  - Give 500k-1M-token sessions shorter prefill chunks.
  - Cap per-step indexer work with the hierarchical candidate pool (already in the model).
- **Gain:** p90 ITL protection. At 1M context a verify step adds ~0.3 ms of indexer work on its rank.
- **Risks:** None.

### L23. Pre-stage KV during think time

- **What:**
  - Sessions idle for ~15-18 s between turns. When the cache has spilled to host, restage the session's prefix into
    the owning rank's HBM ahead of time, triggered by subagent joins and the parent's turn pattern.
- **Gain:** Small, since reloads are already ~2.5 ms. It matters only if the host tier is under heavy PCIe load.
- **Risks:** Wasted HBM.

### L24. SLO-aware batch composition for p90

- **What:**
  - Track each request's running TPOT. When a prefill burst is due, protect requests near the p90 threshold:
    schedule it at the most favorable moment, or ahead of their completion.
  - Keep long-context decoders apart from prefill-heavy steps when possible.
- **Gain:** p90 versus mean interactivity gap from about 0.7-0.8 up to 0.85-0.9 at c16-c128.
- **Prior art:** SLO-aware schedulers (DistServe-family goodput scheduling).
- **Risks:** Starvation; needs aging.

### L25. Process, NUMA and power hygiene

- **What:**
  - Pin scheduler and tokenizer workers and the Engram replica per NUMA node.
  - Raise OS socket buffers at high c (the harness FAQ notes `SO_RCVBUF=0` behavior).
  - Batch SSE writes per step (don't change token timing).
  - Watch power: mixed BF16-heavy steps can near the 700 W TDP and clocks dip ~5-10%. On Modal you can't change
    clocks, but you can watch for it.
- **Gain:** A few percent; it removes tail outliers.

---

## 4. Top 10, summarized with confidence

| Rank | Lever | Where it moves the curve | Confidence in direction | Confidence in size |
|---|---|---|---|---|
| 1 | L1 no-thrash KV (DP capacity, host tier, no indexer buffer, admission control) | c >= 96: 10x-plus at c128; opens c256+ | very high | high |
| 2 | L2 Hopper MXFP4 MoE at HBM roofline, exact numerics | all c: 1.5-2.5x step | very high | medium |
| 3 | L3 Hopper sparse attention + FP4 indexer port, streaming top-k, sequence-split | all c, TTFT | high | medium |
| 4 | L4 fusion, PDL, megakernel | c1-c16 x-axis: ~3x | high | medium (megakernel effort and payoff uncertain) |
| 5 | L5 fused low-latency NVLink collectives | c1-c32: ~1.2-1.6 ms per step | high | medium (NVLS availability on Modal unknown) |
| 6 | L6 regime-aware prefill/decode separation | p90 ITL at c8-c256, TTFT | very high | medium |
| 7 | L7 layout: TP-MoE; TP attention at low c and DP at high c; hybrid | all | high | medium |
| 8 | L8 host path, tokenization, overlap scheduling, graphs | TTFT, mid c | very high | medium |
| 9 | L9 session-affine, context-weighted routing with KV migration | c >= 32 | high | low-medium |
| 10 | L10 MoE comm/compute overlap at high c | c >= 128 | medium-high | low-medium |

Also required but not ranked as speed levers: the KL harness and bit-faithful numerics (section 2.1) and L11 bounded
replay. Without L11 at the reference's mode, prefill costs 2x.

---

## 5. Estimated best achievable curve

**Method** (script at `/tmp/claude-1000/-home-gaurav-Work-Compilers-sglang-serving/ff49bdd5-f607-4d2d-80f2-2ee88c5ba5d1/scratchpad/curve2.py`
and `curve3.py`; it may be cleared on reboot, and the equations are restated here):
- Closed loop: throughput per GPU = c x (I + O) / (T + TTFT + O/v) / 4, with T, I and O per c taken from the published
  runs in section 1.2.
- Requests decoding at once: D = c x (O/v) / cycle.
- Step time:
  - Low-D mode: max(bytes(D)/BW, verify FLOPs/C) + fixed, with prefill run as compute-bound bursts taking a time
    share ρ = P x 19 GF / C.
  - High-D mode: max(full-expert bytes/BW + fixed, (verify FLOPs + prefill FLOPs per step)/C + fixed); whichever gives
    the higher v.
- bytes(D) = non-expert (3.5 GB TP or 8 GB DP) + 72.2 GB x g(6D) + draft experts.
- Two parameter sets:
  - **Ideal:** 4.2 TB/s, fixed 1.0 → 2.0 ms, C = 2.6 PF per node, k = 5.
  - **World-class realistic:** 3.4 TB/s, fixed 1.6 → 3.0 ms, C = 1.8 PF, 5k new tokens per request.
- p90 interactivity is taken as 0.85 x mean.

| c | Today: vLLM TP4 tok/s/GPU @ p90 tok/s/user (p90 TTFT) | World-class estimate: tok/s/GPU @ p90 tok/s/user | Ideal bound | Notes |
|---|---|---|---|---|
| 1 | 5,635 @ 312 (0.56 s) | ~7,700-8,300 @ 700-1,150 (TTFT p90 ~0.2-0.3 s) | 8,350 @ ~950-1,250 | y is capped by think time (~6.5 s); x depends on the megakernel |
| 2 | 5,969 @ 268 | ~7,300-7,600 @ 700-1,100 | 7,600 @ ~945 | lower mean input (187k) than c1 |
| 4 | 8,305 @ 244 | ~9,900-10,100 @ 650-950 | 10,100 @ ~940 | |
| 8 | 14,510 @ 182 | ~16,800-17,200 @ 600-900 | 17,200 @ ~935 | |
| 16 | 26,463 @ 114 (0.73 s) | ~33,000 @ 500-800 | 33,900 @ ~920 | prefill stalls are today's limiter |
| 32 | 49,432 @ 70 | ~63,000-68,000 @ 250-550 | 67,600 @ ~575 | knee starts; very sensitive to the D feedback loop |
| 64 | 65,283 @ 39 (1.97 s) | ~100,000-113,000 @ 120-200 | 113,000 @ ~195 | experts ~100% touched; step ~18-20 ms |
| 96 | not run | ~140,000 @ 110-150 | — | |
| 128 | 10,517 @ 26 (732 s) | ~180,000-195,000 @ 100-145 (p90 TTFT ~0.8-1.5 s) | 195,000 @ ~145 | collapse removed by L1 |
| 192 | not run | ~280,000-300,000 @ 95-140 | 307,000 @ ~141 | |
| 256 | not run | ~330,000-410,000 @ 65-135 | 418,000 @ ~138 | prefill ~40-55% of node compute |
| 320-384 | not run | saturates ~370-420k @ 45-60 | ~500-550k @ ~100-135 | compute-bound (prefill + verify); try k = 4 |

**How to read it:**
- **The y-axis at fixed c is mostly set by the harness's think time.** Gains in y come from not collapsing and from
  reaching higher c. Gains in x come from the decode step.
- **Matched-interactivity comparison** (what the Pareto chart shows):
  - At ≥ 100 tok/s/user, today's best is ~26k (c16); the estimate is ~180k (c128). That is about 7x.
  - At ≥ 300 tok/s/user, today's best is 5.6k (c1); the estimate is ~60k (c32). That is about 10x.
- **Uncertainty:**
  - y is ±15% at fixed c, driven by T and I.
  - x is ±30% at c32-c96, because the expert-coverage feedback is steep and my 0.8 routing-correlation factor is a
    guess. Measure g(n) on AgentX prompts first.
  - c1 x depends heavily on how far L4 goes (700 with PDL and fusion, about 1,100 with a megakernel).
  - The saturation point (c256-c384) depends on L19 and on prefill kernel efficiency.
- **Cross-check against other hardware:**
  - 4x B200 stock SGLang published 192k @ 178 (c128) and 365k @ 110 (c256); 4x GB300 vLLM published 396k @ 160 (c256).
  - B200 has 1.67x H200's bandwidth and ~2.3x its FP8 (9x for FP4 MoE), so a world-class H200 engine matching those y
    values at 60-80% of their x is consistent with think-time-bound y and weight-bound x.

---

## 6. What I would measure first (cheap, de-risks the ranking)

1. **The KL harness**, built against the actual reference engine and its prefill mode.
   - Measure KL for: bounded replay on/off; Marlin W4A16 with and without FP8 activation rounding; bf16 versus fp32
     all-reduce; FP8-transcoded indexer.
   - This decides which fast paths are legal. About 1 day.
2. **Expert coverage g(n)** on AgentX prompts (routing traces from the reference) for n = 6 to 600, plus routing skew
   per layer.
   - It sets the knee, decides EP versus TP-MoE beyond theory, and calibrates the curve.
3. **Microbenchmarks on the Modal 4x H200 container.**
   - HBM streaming GB/s.
   - NVLink one-shot, NCCL and NVLS all-reduce latency at 60 KB, 1 MB and 10 MB; whether multicast works at all.
   - PCIe host-to-device GB/s per GPU with all 4 GPUs loading at once (host-tier and Engram budget).
4. **One c1 step and one c64 step of the current best engine under Nsight**, attributing time against the byte budget
   in section 1.3 (kernels, gaps, collectives, host).
5. **A c128 run with DP attention plus host tier on an existing engine** (SGLang `enable-dp-attention` +
   `enable-hierarchical-cache` with TP-MoE or EP), before any kernel work. This should confirm that L1 alone takes c128
   from ~10k to ~150k+.
