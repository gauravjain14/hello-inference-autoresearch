# Lane K notes: kernel internals for K1-K4 (coordination with lanes A and M)

Lane K owns the insides of the four Hopper kernels; lane M owns everything between kernels (PDL launch attributes,
glue fusion, scheduler, graph structure). This file is where call-signature changes are announced.

## Status (updated as runs land)

| Task | kar task | Stand-in on the task's inputs (H200, engine image) | kar run |
| --- | --- | --- | --- |
| K1 sparse MLA | `kar/tasks/K1_sparse_mla` | verify b1/b8/b32/b64: 96 / 182 / 498 / 911 us; draft b32: 149 us; prefill 2048 at 8k/32k/64k/114k (runner path, re-gather): 1.20 / 1.22 / 1.38 / 1.56 ms; mean error ratio <= 1.33 | interim Triton kernel merged to main (33 / 61 / 182 / 270 us verify, prefill 1.32-1.37 ms); kar run K1-r5 queued after K2 |
| K4 MoE | `kar/tasks/K4_moe` | c1 / b1 / b8 / b32 / b64: 142 / 305 / 881 / 1,170 / 1,793 us; prefill 2,048 / 8,192 tokens: 2.29 / 7.96 ms; mean error ratio 1.6-2.4 vs the checkpoint math (skips the MXFP8 intermediate) | K4-r4 paused (kar stop) after surveys; resumes after K1 |
| K3 FP8 GEMM | `kar/tasks/K3_fp8_gemm` (prequantized-input mode, PDL weight prefetch) | Q-A+KV m6 81 us, Q-B m6 40 us, O-A m6 37 us, O-B m48 130 us, shared w13 m48 86 us, O-B m384 294 us, Q-B m2048 1.13 ms; ratio 1.00 (it is the reference math) | validated; not yet run (after K4 in the lead's order) |
| K2 indexer | `kar/tasks/K2_indexer` (fused top-k in every mode, no dense logits buffer, checkpoint RoPE) | engine (BF16 logits): verify b64/128k 3.9 ms, source b64 8.0 ms, CED b64 7.9 ms, prefill 2,048 at 64k 11.2 ms (C2) / 22.6 ms (CED); FP32-logit variant similar | K2-r2 running (wall 9 h): best c0001 8.6x the fp32 reference, 2.0% of SOL |

## Interfaces (planned; final versions land with each integration commit)

* **K1** keeps `attention.fused_attention(...)` and `hopper.hopper_fused_attention(...)` signatures. Decode, verify
  and draft call the new kernel on the native cache rows directly. Prefill stops gathering BF16 rows: `prefill_inputs`
  will translate its window/compressed indices into native cache-row indices (a few int gathers, shared across the
  layers of a chunk) and call the same kernel. Output stays BF16 `[rows, groups, 4096]`; the block-32 FP8 cast moves
  into the O-A GEMM prologue (K3), so the attention -> O-A boundary is BF16 on Hopper.
* **K4** keeps `RoutedExperts.local(hidden, indices, weights)`. Experts stay in the checkpoint layout (no FlashInfer
  SM90 interleave at load). Output fp32 partials as today when EP dispatch is on.
* **PDL**: every lane-K kernel executes `griddepcontrol.wait` before its first read of upstream outputs and
  `griddepcontrol.launch_dependents` as early as is safe. Both are no-ops unless the launch carries the
  programmatic-stream-serialization attribute; turning that on is lane M's call (each kernel's launcher takes a
  `pdl` flag).

## Fidelity gate (lead, 2026-12-01 ~22:40): whole-engine KL (k3) < 1e-5 against vLLM

Accumulation precision of each lane-K kernel, written into each kar task's `[rules] precision`:

* **K1**: FP32 Q.K^T, FP32 softmax statistics, FP32 P.V with P rounded to BF16, BF16 Q/K/V operands (K/V dequantized
  exactly from FP8/FP4 rows). This is the checkpoint's own `sparse_attn` kernel (inference/kernel.py: BF16 q/kv tiles,
  FP32 acc_s/acc_o, BF16 acc_s_cast). Split-KV partials combine in FP32. kar limit: mean error ratio 1.35 / max 2.0,
  at the stand-in's measured level (1.33 / 1.70).
* **K4**: FP32 accumulation in both GEMMs (FP8 WGMMA promoted per K=32 block, or BF16 WGMMA on exact dequant), FP32
  SwiGLU and expert combine. Operands are the recipe: MXFP8 activations into both GEMMs, FP4 e2m1 + UE8M0/32 weights
  (exact in e4m3). The router is not in the kernel and stays FP32 torch. kar limit 1.5 / 4.0, tighter than the W4A16
  stand-in (mean ratio up to 2.45; it skips the checkpoint's MXFP8 intermediate).
* **K2** (task in progress): FP32 per-head scores, relu and head-weighted sum; FP32 logits into top-k (the
  checkpoint's own Indexer rounds per-head scores to BF16; we keep FP32). Indexer top-k stays at reference precision.
* **K3** (task in progress): FP32 accumulation (per-K32 promotion or BF16 MMA on exact dequant); block-32 UE8M0 FP8
  activations and 32x32-block FP8 weights are the recipe, nothing beyond.
* No quantization beyond the checkpoint recipe in any lane-K kernel. Ledger records carry mean/max relative error
  against an fp64 evaluation (`mean_rel`, `max_rel`, `rel_l2_vs_exact`).

## Winner pass (lead, 2026-12-01 ~23:10)

* **K4 expert-TP variant**: added to the K4 task before any agent work (run K4-r1 stopped during init, K4-r2 runs
  the extended task). ETP4 shapes: every GPU holds a 576-column slice of all 384 experts and returns fp32 partials.
  The FlashInfer stand-in cannot run 576-wide slices (it needs K % 128 == 0 for w2), which is why Resin's current
  ETP split is 128-aligned (640/640/512/512); the K4 kernel needs only 32-alignment, so the engine can move to 576 x 4
  (`expert_intermediate_shard` alignment) once K4 lands.
* **K2 without the dense logits buffer**: the K2 task is being revised so every mode fuses the top-k (sorted top-512
  scores compared by kar; indices checked by an engine op test), the CED source also emits the top-2048 block maxima,
  consumers score only candidate positions. No `[batched_tokens, max_len]` buffer.

## Incident: two drivers on K2-r2 (2026-12-02 03:54-04:50)

* What happened: while yielding to lane A's gates I replaced the resume watcher. The old watcher had already started
  a K2-r2 driver at 03:54 (after gate 4's lease was released); killing the watcher's shell left that driver running as
  an orphan. The new watcher only checked the gate lease (not the lease log's `want` records) and started a second
  driver on the same run folder at 04:42, so K2-r2 had two drivers and held 2 of the 5 GPUs while lane A's gate 5
  want (`lane_a-full-20261202-042323-full`, open since 04:23) waited.
* Stopped both with `kar stop` (04:5x); both processes exited and both leases were released; gate 5 acquired at
  04:53:08.
* Damage check of kar/runs/K2-r2: every kar ledger hash chain verifies (bounds, cost, hypotheses, interventions,
  lanes, messages, notes, test_runs, tries); state.json is consistent (cycle 1, best c0000, no submissions yet:
  only the baseline candidate exists); surveys L01-L02 and plan L03 closed under the first driver; build lanes L04-L06
  are open with no holder and will be re-issued on resume. Cost of the overlap: duplicate agent sessions and GPU time
  for ~10 minutes, no corrupted state.
* Fixes: `kar/gate_wait.py` now blocks while any gate (>= 4 GPUs or lane_a-full-*) holds the GPUs **or has an open
  want** in the lease log, and resumes only after 60 s with neither. `kar/bin/drive_once` runs a driver under an
  exclusive flock per run folder (kar/runs/.locks/<run>.lock) and refuses when the lock is held or any
  `kar run <run>` process is alive (tested: a second driver is refused with rc 3). `kar/bin/resume_after_gate` uses
  both, between every step, and never kills a parent without its children.

## How the pipeline runs unattended, and how a winner gets integrated

* `kar/bin/resume_after_gate` (running) drives K2-r2, then K1-r5 (fresh run; the seed hand-off `kar/bin/seed_k1` posts
  the interim Triton kernel to its team), then resumes K4-r4, each through `kar/run_yielding.py`: one driver per run
  folder (flock), `kar stop` (resumable) whenever a lane A gate or a lane-m-* want would fit only without lane K's
  GPU, restart when it would not. Logs: `kar/logs/K2-r2-resume.log`, `K1-r5.log`, `K4-r4-resume.log`.
* Integrating a winner: `kar report RUN` re-measures the best and writes REPORT.md; the kernel is
  `RUN/candidates/<best>/kernel.py` with the task's kernel_fn signature. Copy it to
  `engine/resin/models/cuda/resin_models_cuda/deepseek_v41/sm90/{k1_sparse_mla,k4_moe}.py` (K2/K3 need a dispatch in
  hopper.py like `native_sparse_attention` / `native_moe`), run the op tests from the main tree with
  `ARC_ENGINE_ROOT=<lane-k>/engine/resin python -m infra.h200.launch optests -k "k1_native or k4_native or ..."`,
  bench against the stand-in with `kar/engine_bench.py <task> standins:<adapter>`, commit, send the lead the hash.
* Spend so far (modal billing, lags ~1 h): $20.51 of $100.

## K1 interim kernel notes (moved out of the source per the code-quality rules)

* `sm90/k1_sparse_mla.py` (origin: ours, lane K Triton seed). The UNCHAIN branch trick measured 5x faster on the
  local sm_89 card during development; on H200 the kernel times are in the kar ledger (verify 33 / 61 / 182 / 270 us
  at b1 / b8 / b32 / b64, prefill 1.32-1.37 ms per 2,048-row chunk).

## K1 independent review (2026-12-02, kar/review, ce03ce6) and follow-ups

* Blocker (fixed by lane M's becb90f, cherry-picked as adbceaa): `prefill_native_rows` raised IndexError on empty row
  tables (bounded-replay chunks ending before swa_start; one-token C2 prefills).
* K1 is default off again (91d27bd): `ARC_HOPPER_ATTN=native` enables it; one default for the flag.
* Negative control on H200: planted storage-offset and dense-page-stride bugs fail `test_k1_native_attention`
  (rel L2 ~1.0); a planted int32 address bug passes it (pools < 5 MB) and fails only the reviewer's > 2 GiB probe.
* Open (lane K): extend the op test to call `prefill_native_rows` against `prefill_inputs`, add a > 2 GiB pool case,
  128-row FP4 pages and the unaligned load path; make the test force `ARC_HOPPER_ATTN=native` so it runs while the
  flag is off; host-side shape/dtype checks in the kernel wrapper; log (not swallow) an import failure in
  `_k1_kernel`; replace the capability table with a shared-memory query; move tuning globals into the launcher.

## vLLM v0.33.0 Hopper prefill attention: what it is, the port, measurements (2026-12-02)

What vLLM runs on H200 (vllm/vllm-openai:v0.33.0, vllm 0.33.0, torch 2.14.0+cu130; files tarred out of the image by
`kar/vllm_attn_bench.py source`, diffed against the local 0.34.0 reading copy):
* Path: `vllm/models/deepseek_v41/nvidia/flashmla.py` `DeepseekV4FlashMLAAttention._forward_prefill`. Per layer and
  prefill chunk (up to 4 requests): `dequantize_and_gather_k_cache` of the layer's WHOLE compressed history
  `[0, seq_len // ratio)` and of the window rows (`gather_len = query_len + min(prefix, 127)`) into one BF16
  workspace; `combine_topk_swa_indices` (top-k first, then window, -1 padded to a multiple of 128, plus lengths);
  FlashMLA `flash_mla_sparse_fwd` with `attn_sink` and `topk_length`. Nothing is reused between layers or chunks: the
  history is re-gathered every layer of every chunk (cheap: 9-51 us at 8k-114k, CuteDSL).
* Kernel: `vllm._flashmla_C` built from vllm-project/FlashMLA@e2afa5fd (pinned in vllm's
  cmake/external_projects/flashmla.cmake at v0.33.0). sm90 sparse prefill = `legacy/sm90/prefill/sparse/phase1.cuh`,
  which for 64/128 heads equals deepseek-ai/FlashMLA@15f13e5 `csrc/sm90/prefill/sparse/phase1.cuh` (our
  `flash_mla_sm90`) except namespaces and includes; topk_length already exists in 15f13e5. New in the fork: a
  small-head kernel (`sparse_attn_fwd_small_heads_kernel<512, *, 16|32>`) that vLLM uses when the TP shard has
  8/16/32 heads (`_prefill_num_heads`); our reference run is TP4, i.e. 16 heads per GPU. Precision as the
  checkpoint's sparse_attn: BF16 Q/KV tiles, FP32 scores/softmax/accumulation, P rounded to BF16, BF16 output.
* KV records on sm90: V4 (584 B: 448 FP8 + 64 BF16 RoPE dims, UE8M0 per 64) for the window AND the compressed cache
  (`_use_v41_mxfp8_kv_record()` is sm100-only; NVFP4 compressed is the sm100 mega-attention backend). So vLLM's H200
  deployment keeps compressed KV at FP8 with BF16 RoPE, not the checkpoint's FP4 rows; Resin keeps the V4.1 records.
* RoPE: Q-RoPE inside the fused KV-insert CUDA op (`fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`, which also
  writes a head-padded Q copy); inverse RoPE inside the O-A input quantization (`wo_a.grouped_forward`).

The port (93ee07f): `engine/resin/models/cuda/resin_models_cuda/deepseek_v41/sm90/vllm_sparse_prefill.py`, selected
by `ARC_HOPPER_ATTN_PREFILL=vllm` (default off; model.py branch, not with context parallelism). vLLM's V4.1-record
Triton gathers (528 B MXFP8, 288 B NVFP4; vLLM's path when CuteDSL is absent / for NVFP4) and combine kernel verbatim
(block-table width made a runtime argument), page tables built once per chunk from Resin's row maps, Q-RoPE and
inverse RoPE as Triton kernels (fp32 math as hopper.rope_tail), FlashMLA via `flash_mla_sm90` (same kernel source,
so no image layer). Heads outside 64/128 are zero-padded (15f13e5 has no small-head kernel). The probe also left a
copy of vLLM's `_flashmla_C.abi3.so` (torch stable ABI, cu13) in the kernel volume at
`vendor/vllm-v0.33.0-flashmla-e2afa5fd/`; nothing uses it.

Op test `test_vllm_attn_prefill_port` (H200): 4 cases (C1 mid-sequence, C2 first chunk with 4 padding rows, SWA-only,
bounded replay) through the engine glue: rel L2 2.11e-3..2.27e-3 vs the reference (stand-in on the same rows
2.07e-3..2.27e-3), padding rows exactly 0, CUDA-graph replay bit-identical. Negative control: a window or compressed
page table shifted by one page gives rel L2 0.50..1.35, failing the 1e-2 tolerance (asserted in the test).

Review fixes (batch-3 review, FIX FIRST): (1) window keys below `swa_start` are now hidden in the combine kernel (an
extra lower bound vLLM does not have); before, a chunk straddling swa_start (swa_replay_mode mask) and the compact
mode's placeholder row read window slots below swa_start. Two new cases, `c1_mask_straddle` and
`c2_compact_placeholder`, match the reference at rel L2 2.20e-3 / 2.23e-3; the old combine (lower bound dropped) gives
0.27 / 0.098 on them and fails. (2) `hopper.vllm_prefill_attention` resolves the module and flash_mla_sm90 once, when
Hopper attention is prepared; an import failure keeps the default prefill path with a RuntimeWarning. (3) NOTICE
entry pinned to vllm 4ba787ec9959e566d3b587a796dff07673324da5 (tag v0.33.0; the image reports g4ba787ec9) and
vllm-project/FlashMLA e2afa5fd8c220fbd05fe03fc24c9d5e64c24641b. (5) model.py no longer imports the Triton module.

Per-op times, H200, one layer, 2,048-row prefill chunk (kar K1 inputs; one CUDA graph per call, L2 flushed):

| chunk (2,048 rows, 64 heads) | (a) vLLM in its image: total [16-head TP4 shard] | gather / combine / FlashMLA | (b) port | port: gather / combine + Q-RoPE / FlashMLA + inv. RoPE | (c) stand-in (runner path, eager) | (d) native Triton |
| --- | --- | --- | --- | --- | --- | --- |
| 8k C1 | 355 [382] us | 16.5 / 13.3 / 339 | 442 us | 22 / 77 / 344 | 1,281 us | 1,306 us |
| 32k C2 | 358 [387] us | 19.7 / 13.8 / 338 | 446 us | 25 / 79 / 342 | 1,253 us | 1,308 us |
| 64k C1 | 380 [404] us | 37.0 / 13.8 / 345 | 485 us | 59 / 76 / 350 | 1,395 us | 1,343 us |
| 114k C1 | 409 [428] us | 58.6 / 13.9 / 351 | 525 us | 87 / 84 / 358 | 1,566 us | 1,371 us |

Verify (6 rows x batch 1 / 8 / 32 / 64 at 32k C1 / 32k C1 / 64k C2 / 128k C1): (a) vLLM routes verify rows to its FP8
sparse decode kernel (`flash_mla_with_kvcache`, V4 records): 21 / 37 / 83 / 127 us; (b) n/a (the port is the
prefill path, as in vLLM); (c) stand-in forced (`standins_vllm_attn:k1_standin_flashmla`; plain `standins:k1_standin`
now reaches K1 native through hopper): 98 / 182 / 499 / 913 us; (d) native: 33 / 61 / 182 / 270 us.

Every port and native row passes kar's checks (mean error ratio 1.28-1.29, rel L2 2.2e-3); results in
`kar/results/vllm_attn_a1.json` and `kar/results/bench_K1_sparse_mla_*vllm*.json`. Reading: the FlashMLA kernel is
the same speed in both builds (339-351 vs 342-358 us incl. our inverse RoPE) and runs at ~500 TFLOPs (172 GFLOP);
the stand-in loses ~0.9 ms per layer to its glue (torch RoPE, unique/searchsorted remaps, TileLang gathers, eager),
not to the kernel. The port's extra ~90-115 us over vLLM is the Q copy with RoPE (~63 us; vLLM fuses it into the KV
insert, outside (a)), the Triton NVFP4 history gather (vLLM's CuteDSL reads V4 FP8 records), and the inverse RoPE.
Under TP4 vLLM's small-head kernel needs 368 us for a quarter of the heads, i.e. 4.3x the GPU time per token of h64.

Share of the 7x cold-prefill gap (17 AgentX prompts, 3.52 M tokens): vLLM TP4 at 34.1 k tok/s does a 2,048-token
chunk in 60 ms on 4 GPUs = 240 GPU-ms; ours (ADP4, 4.85 k tok/s) takes 1.69 s per chunk on one rank. Attention x 43
layers per chunk: stand-in 54-67 ms, native 56-59 ms, port 19-23 ms, vLLM h64 15-18 ms (vLLM's own TP4 shard: 4 GPUs
x 16-18 ms = 66-74 GPU-ms). Our attention is 3-4% of our chunk time and costs about what vLLM's TP4 attention costs
per token; the port would save ~35-45 ms of the ~1,450 GPU-ms per-chunk gap (2.5-3%). Attention prefill is not where
the 7x is.

## Format lever (not adopted): vLLM's FP8-rows-with-BF16-RoPE KV record

vLLM v0.33.0 on H200 stores both the SWA and the compressed KV as FP8 records with BF16 RoPE dims, not the
checkpoint's FP4 (288 B) compressed rows. Its decode kernel on that record measured 21 / 37 / 83 / 127 us (verify
b1/b8/b32/b64) against our native FP4/FP8-row kernel's 33 / 61 / 182 / 270 us. It is a different cache record: more
bytes per token (capacity) and different numerics. Recorded as a separate lever in the `levers` ledger stream; it is
measured under the KL gate and capacity before any adoption, never adopted silently. K1's kar target is to beat
vLLM's decode times on the checkpoint's own rows.
