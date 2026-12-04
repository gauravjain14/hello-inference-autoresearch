# K2: the FP4 indexer with fused top-k on DeepSeek-V4.1's native index-K pages (H200, sm_90a)

Make `kernel_fn(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates)` as
fast as possible on one H200. It replaces the Hopper stand-in that today runs every indexer layer of DeepSeek-V4.1-Flash
in our Resin engine: torch RoPE and a TileLang FP4 fake-quant of the index query (materialized as BF16), a Triton
kernel with one program per (query row, 64-key tile) that re-reads every key for each of the 6 verify rows of a request
and writes a dense [rows, capacity] logits buffer, then DeepSelect top-k over that buffer (CED consumers first mask it
down to the 2,048 candidate blocks; the CED source also runs a block max and a top-2048). That dense buffer is what
this task removes: in vLLM's H100 recipe the [batched tokens x max_model_len] indexer logits take 8-16 GiB per GPU,
which comes straight out of the KV pool (winner pass L1(c) and L3). Scoring is fused with a streaming selection here,
and no mode returns logits. The engine calls the indexer 8 times per decode step (3 dense C2 layers, the C1 candidate
source, 4 CED consumers), for decode/verify (DSpark K=5: 6 rows per request, 1-64 requests per GPU) and for prefill
chunks of 2,048 tokens.

## What it computes (reference.py is the contract)

Rows are `batch` requests x `next_n` consecutive rows (row r belongs to request r // next_n; its rows share one
block-table row). For each row r, with 32 heads and head_dim 128:

1. **Index query (fused prologue).** `q[r]` is the BF16 index Q-B output [32, 128]. Rotate dims 64..127 as 32
   adjacent (re, im) pairs by `cos_sin[positions[r]]` = (cos x32 | sin x32), computing exactly
   `re' = fmaf(x0, cos, -(x1 * sin))`, `im' = fmaf(x0, sin, x1 * cos)` in fp32 and rounding each to BF16 (RNE); dims
   0..63 pass through. Then FP4 fake quantization per 32 values: `amax = max(|x|, 6 * 2^-126)`,
   `s = 2^ceil(log2(amax * (1/6)))` (exact power of two; amax = 6 * 2^k gives s = 2^k), `qi = e2m1_rne(x / s) * s`
   with e2m1 = {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to the even code. This rounding chain is the model's (the checkpoint's
   `apply_rotary_emb` + `fp4_act_quant`, bit-identical to the Blackwell fused transform), so it is fixed bit-for-bit:
   another fp32 rounding of RoPE flips an FP4 value now and then, which is a ~1e-2 error. Use explicit
   `__fmaf_rn` / `__fmul_rn` (nvcc's default contraction may pick `fma(-x1, sin, x0 * cos)` instead).
2. **Keys.** Key t of row r is token t of its request: page `block_table[r, t // T]`, slot `t % T`,
   T = `index_cache.shape[1]` (64 for C2 layers, 128 for C1). A page is T x 68 contiguous bytes: T x 64 bytes of
   packed e2m1 (byte i of a token: element 2i in the low nibble, 2i+1 in the high one; bit 3 = sign), then T x 4 UE8M0
   bytes (one per 32 elements, scale 2^(byte - 127)). Keys dequantize exactly. `index_cache` is a strided view
   `[pages, T, 1, 68]` uint8 of a larger slab (page stride > T x 68, nonzero storage offset), as in the engine.
3. **Logits (never stored).** `logit[r, t] = sum_h weights[r, h] * relu(qi[r, h] . k[t])` with BF16 `weights` (already
   scaled by 128^-0.5 x 32^-0.5 = 2^-6, as the engine passes them), fp32 math. Visible keys:
   * dense layers (`candidates.shape == (rows, 0)`): every key t < `lengths[r]`;
   * CED consumers (`candidates` int32 `[rows, 2048]`, block size 8): keys `8 * candidates[r, j] + o` (o < 8) with
     the candidate >= 0 and the key < `lengths[r]`. Candidate order is the caller's (DeepSelect returns ascending ids
     with a -1 tail; the "messy" nearby shape shuffles them and adds ids past the length).
4. **Outputs: the selections, as values.**
   * Every mode: the top-512 logits of each row over its visible keys, **sorted descending**, fp32 `[rows, 512]`,
     padded with `torch.finfo(torch.float32).min` where fewer than 512 keys are visible.
   * The CED source (`source=True`, dense, C1 layer 20) also returns its candidate blocks' scores: blocks are 8
     consecutive keys (block i = keys 8i..8i+7), a block's score is the max visible logit in it, the row's last visible
     block (ceil(length / 8) - 1) scores `torch.finfo(torch.float32).max` (the engine's +inf: it is always selected),
     and those are the top-2048 block scores sorted descending, padded like the top-512. The source returns ONE
     fp32 tensor `[rows, 512 + 2048]`: the top-512 logits, then the top-2048 block scores.
   * The **indices** (top-512 key positions, and the source's 2,048 candidate block ids) are the engine kernel's real
     output, written alongside. kar does not compare them: ties (equal logits) make index sets legitimately differ.
     Sorted values are tie-robust (sorting is 1-Lipschitz: a selection that differs only among near-equal logits moves
     each sorted value by at most the logit error), so kar checks the values elementwise; the indices are validated by
     the engine's op test (`test_topk_and_candidates`: set equality on tie-free inputs).
   * Engine variant: -inf / +inf instead of the two finite stand-ins (the evaluator rejects non-finite values).

**Precision rule:** the index query exactly as above; q.k accumulated in fp32, either as FP8 MMAs on the e2m1 codes
(exact in e4m3) with the UE8M0 scales applied when each 32-element partial is promoted to fp32, or as BF16 MMAs on
exactly dequantized values, or any rearrangement that stays exact; relu, the head-weighted sum and the selections on
fp32 logits. No other rounding: no BF16/FP16/FP8 scores, weighted scores, logits or selected values. The math is exact
up to fp32 summation order, so the reference is ~1e-8 relative from fp64. Measured locally (worst output of each
shape): reordered fp32 accumulation (per-32 partials, tree or sequential-FMA head sums) 0.95-1.3x the reference's mean
error and at most 2.3x its max; BF16 logits (the stand-in's default) or BF16 per-head scores (the checkpoint's own
precision) 3e4-1e6x; a different RoPE rounding ~6e5x on the "rope" nearby shape; FP8-rounded inputs (kar's canary)
3e6x or more.

## Shapes (shapes.py)

Scored: verify (next_n 6) at 1, 8, 32, 64 requests on C2 dense layers (32K-128K context, so 16K-64K keys), the C1
source at 8 and 64 requests, CED consumers at 1, 8, 32, 64 requests (2,048 candidate blocks = 16,384 keys per row
whatever the context), and one 2,048-row prefill chunk at 64K for C2 dense and for CED. Request contexts in a batch are
ragged (up to 25% shorter than the shape's). Weights follow the per-step call counts (3 C2, 1 source, 4 CED).
Nearby: one page (tiny cache: fewer than 512 keys), a plain-decode source (next_n 1, fewer than 512 keys and 2,048
blocks), source and dense CUDA-graph padding rows (length 0, table -1, candidates -1), next_n 7, a 300-row prefill,
CED with fewer than 2,048 valid blocks (-1 tail), CED with shuffled / -1 / past-the-length candidates, CED padding
rows, a 200-row CED prefill, and three value edges: q heads at 2^40 and 2^-40 (FP16 overflows; logits stay O(1)),
q on FP4 rounding ties with amax = 6 * 2^k and 3 * 2^k plus all-zero blocks and heads, and q heads built so that any
other RoPE rounding flips an FP4 value. Bytes a kernel must not use (unused pages, slots past a request's last key,
gaps between pages) hold 0xFF, whose UE8M0 scale is 2^128: a kernel that lets an invisible key into a selection
produces inf/NaN.

The floor (opmodel.py) is max(bytes / bandwidth, flops / FP8 tensor peak): every visible key read once per request
(its rows share it), q, weights, positions, lengths, the cos/sin row of each position, the used block-table entries
and the candidate lists in; rows x 512 (+ 2,048 for the source) fp32 values out; 32 x 128 x 2 tensor flops per
visible (row, key) pair. With no logits buffer every scored shape is tensor-bound at nominal H200 rates (CED decode
only just: ~720 flop/B per key against a ~410 flop/B ridge, less the candidate lists). Floors run from ~1 us (one
request) to ~90 us (verify b64 C2, 128K), ~180 us (source b64, 128K) and ~270 us (prefill C2).

## How the engine will use it (the contract beyond the numbers)

* Same signature, `next_n` and `source` static per CUDA graph; capturable; no host syncs, no data-dependent grid or
  allocation; any rows >= 1, any page stride/offset, any lengths in [0, pages x T].
* **PDL:** the engine launches with programmatic dependent launch. Put `griddepcontrol.wait` before the first read of
  q, weights, positions, lengths, block_table or candidates (upstream kernels write them; the index cache of the
  current step too) and `griddepcontrol.launch_dependents` as early as safe. Both are no-ops without the attribute.
* No [rows, history] buffer of any kind, logits or block scores: per-row state is O(512 + 2,048) values, and split
  partials (below) are O(splits x 512) per row. Workspace allocated per call or kept per shape is fine.
* The engine reads the indices: top-512 as int32 key positions sorted ascending with a -1 tail (what `topk_indices`
  returns today, then mapped to cache rows by `compressed_indices`), and for the source the 2,048 block ids sorted
  ascending with a -1 tail (the next CED consumers' `candidates`). The engine-side kernel also writes those; the
  values returned here are what kar can check.

## What we expect an aggressive Hopper kernel to look like (hints, not rules)

* **Scoring needs no reduction across keys** (no softmax): each logit depends on one key, so the history can be split
  over CTAs freely; only the selection has to merge.
* **K reuse:** per-request CTA groups own key tiles of one request and score each tile for all next_n x 32
  (row, head) pairs from shared memory: 192 MMA columns in verify. One page's values and scales are two contiguous TMA
  boxes (T x 64 B and T x 4 B at offset T x 64).
* **Layout for the head sum:** keys on WGMMA's M (A = key tile from smem, 64 keys per warpgroup), (row, head) on N
  (B = the query tile, N = 192). Each thread's accumulator holds 8 of a row's 32 heads (2 adjacent columns per 8-column
  chunk), so the weighted head sum is in-thread FMAs plus two quad shuffles, with relu and the weights in registers.
* **Streaming top-512:** keep a per-row running threshold (the current 512th value) in shared memory; a tile's logits
  below it are dropped in registers, the rest go to a per-row candidate buffer that is compacted by a radix select
  (DeepSelect-style: histogram the high bits of the fp32 key, pick the bucket holding rank 512, refine) when it fills.
  Most keys of a long history fall below the threshold after the first few tiles, so selection work shrinks to a
  compare per logit.
* **Split-K over the history** for small batches (one request at 32K-128K keys must cover 132 SMs): each split keeps
  its own top-512 (and the source its own block maxima and top-2048), then a small merge kernel (or the last CTA of a
  row) selects the top-512 of the union of the splits' top-512s, which is exact. A block never straddles a split if
  splits are multiples of 8 keys, so the source's block max needs no cross-split combine.
* **CED source:** the block max over 8 keys is a max over 8 consecutive accumulator rows (keys on M), forced to +inf
  for the row's last visible block, followed by the same streaming select with k = 2,048 over ceil(length / 8)
  block scores.
* **FP8 vs BF16 MMA:** FP8 WGMMA (k32 = exactly one scale block) on e2m1 codes widened to e4m3 gives exact per-block
  partial sums (multiples of 1/4 below 1,152; exact even under a 12-14-bit truncating accumulator model), but each
  promotion is an fp32 FMA per accumulator element with scale sk[key, b] x sq[col, b]: ~8-12 CUDA-core flops per 256
  tensor flops, about as long as the MMA itself at 67 vs 1,979 TFLOP/s. Folding q's block scales into its e4m3
  operand (code x 2^(e_b - e_max), exact while the gap is <= 6) leaves one per-key scale per block. Folding both
  sides into one fp32 scale per token and per head (the winner pass's L3 transcode, which then runs DeepGEMM-style
  FP8 MQA logits) keeps the operands exact, but the K = 128 chain then accumulates blocks of different exponents in
  one FP8 accumulator: in that 14-bit model it stays exact only while the combined block-exponent spread is within
  ~2 (at a spread of 4, 5% of sums are off by ~1e-5 relative, which the error ratio rejects; the "huge" nearby shape
  has a 2^10 spread). Such a path needs an exactness check and a fallback. BF16 WGMMA on exactly dequantized values
  needs no promotion and runs at half the FP8 rate. Measure both; widening FP4 keys to FP8/BF16 is register/LUT work
  in the producer warps (no FP4 hardware on sm_90).
* **Prologue:** RoPE + FP4 fake quant of the CTA's 6 x 32 x 128 query values is ~24K elements: compute it per CTA
  into shared memory (cheaper than a separate launch), or once per request in a cluster.
* **CED consumers:** each row has its own 2,048 blocks, but a request's rows share most of them (here ~2,047 + 5 x 256
  distinct per request). Blocks never straddle a page (8 divides T): each is 512 B of values + 32 B of scales. Either
  score each row's own blocks (32 columns per key, L2 absorbs the 6x re-reads) or score the union per request at
  N = 192 and mask the columns of rows that did not select the block (sorted lists merge; the general case needs a
  block -> row bitmap).
* Prior art: DeepGEMM `sm90_fp8_paged_mqa_logits` (FP8 index keys with fp32 per-token scales, next_n rows per request;
  same scoring structure), the sm100 `fp8_fp4_paged_mqa_logits` / `fp8_fp4_paged_sparse_mqa_logits` (FP4 keys, CED
  semantics), and DeepSelect (radix-select top-k, used by the engine today).

## Assumptions

* Formats and semantics come from the engine (`engine/resin/models/cuda/resin_models_cuda/deepseek_v41/`: `hopper.py`
  `hopper_paged_index`, `fp4_paged_mqa_logits`, `candidate_mask`, `topk_indices`; `indexer.py` (the Blackwell
  DeepGEMM path); `kernels.py` `fp4_act_quant`; `cache.py` (68 B index rows, page-wide sections, slab offsets);
  `batch.py` (per-row block tables, `klen = (position + 1) // ratio`); `upstream/candidate_blocks.py`
  (`candidate_block_max`: block max, last valid block +inf), `upstream/cache_common.py`) and the config
  (`index_n_heads` 32, `index_head_dim` 128, `index_topk` 512, `candidate_topk_blocks` 2048, `candidate_block_size` 8,
  compress ratio 2 for layers 2-19 and 1 for 20-39, index-K owners 2, 8, 14, 20, CED source 20, consumers 24-36).
* **Selections, not logits.** Per the winner pass (L1(c), L3), the kernel fuses scoring with its top-k so no
  [rows, max_model_len] buffer exists; the compared outputs are the selected values, sorted. Top-k sets are compared
  by the engine's op test, not here. Rows with fewer visible keys (or blocks) than k pad with finfo(float32).min, the
  value the engine's -inf masking turns into here; the engine's selection returns -1 indices for them.
* **Precision vs the checkpoint.** The checkpoint's own Indexer (`inference/model.py`) computes
  `einsum("bshd,btd->bsht", q, index_k)` on BF16 tensors (per-head scores rounded to BF16), then `relu_() * weights`
  and the head sum in BF16. This task keeps per-head scores, relu, the weighted head sum and the selections in fp32,
  at least the checkpoint's precision, as the project's fidelity gate requires (flipped top-k choices dominate its
  KL). The checkpoint's precision measures ~1e6x this reference's mean error, so it fails here by design.
* **Weights.** `weights_proj` is a BF16 Linear; its BF16 output times 128^-0.5 x 32^-0.5 is the same BF16 value scaled
  by exactly 2^-6 (the Python constant rounds to 2^-6 in fp32), in the checkpoint, the Blackwell path and the Hopper
  stand-in alike. The task passes the scaled BF16 weights, as the engine does.
* **RoPE rounding.** The checkpoint (`apply_rotary_emb`: torch complex multiply, which CUDA compiles to the fused
  multiply-adds above; checked bit-identical on 4M random pairs) and the Blackwell fused transform
  (`upstream/cuda/fused_transform.py`, `T.ieee_fmaf`) agree; the Hopper stand-in's `rope_tail` (two rounded products,
  then a rounded add/sub) differs in 24% of fp32 results and 2e-5 of BF16 values. It flipped no FP4 q value on any
  scored shape here, but it fails the "rope" nearby shape. The rule follows the model, not the stand-in.
* **FP4 cast.** e2m1 round-to-nearest-even, as CUDA's `__nv_cvt_float_to_fp4(..., cudaRoundNearest)` that TileLang's
  cast lowers to; the "ties" nearby shape pins it (the stand-in run in the engine image confirms it on hardware).
  UE8M0 byte 0 (2^-127) never occurs: the store's amax floor keeps scale bytes >= 1 (the Triton stand-in would read
  byte 0 as 0).
* **Workload model.** DSpark K=5 (6 verify rows per request), as lane A's accounting uses. Ragged request contexts
  `ctx - (b * 7919) % (ctx // 4 + 1)`. CED overlap: each later verify row swaps 256 of its request's 2,047 shared
  blocks; a prefill chunk's rows pick 2,047 of a 3,072-block hot set; the row's last visible block is always a
  candidate (`candidate_block_max` scores it +inf). The real overlap between consecutive rows is not measured yet.
* **Page geometry.** The engine's slab stride (202,752 B) and the index-section offsets of layers 8 (C2) and 20 (C1)
  when the pool fits in 512 MB; larger pools use a packed stride (page + 1,536 B, offset 768) to keep each input set
  under ~1 GB (the largest, source b64 at 128K, is ~0.7 GB). kar's correctness runs pass these strided views; its
  timed runs clone the inputs first (`clone_args`), which packs the pool (page stride T x 68, offset 0).
* The C1 source at prefill (2,048 rows x 64K keys: 1.1 TFLOP, ~20 s for the fp64 exact reference) is not scored;
  prefill C2 and prefill CED stand for prefill.
* The op model counts the relu'd weighted head sum as fp32 flops and not the selection (about a compare per logit);
  neither sets the floor. It is exact for every scored shape (checked against the generated tensors); for the "messy"
  nearby shape it ignores the removed candidates. `kar validate` warns that some scored shapes read under half their
  input bytes: the cos/sin table spans every position up to the context (as the engine's does), page pools keep 25%
  spare pages, and CED reads only the candidate blocks of a history that is all in the cache. Those bytes are not
  compulsory.
* Baseline = the fp32 reference (it holds one chunk of logits at a time and is graph-capturable). The stand-in's own
  time and error on these inputs come from the engine image (`kar/bench/run_bench.py` with
  `kar/bench/standins_k2.py`: `k2_standin_bf16` as the engine runs today, `k2_standin_fp32` with fp32 logits). Its
  time includes writing and re-reading the dense logits buffer, DeepSelect, and for the source `candidate_block_max`.
  Locally its fp32 formula matches the reference to summation order (ratio 1.0 except the "rope" shape) and its BF16
  logits measure 3e4-1e6x the reference's mean error.
