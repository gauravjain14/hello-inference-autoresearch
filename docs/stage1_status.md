# Stage 1 status: Resin DeepSeek-V4.1-Flash on 4x H200 (sm_90a)

Lane A, 2026-12-01/02. Goal of this stage: correct and measurable on Hopper with stand-in kernels; no
optimization. Every number below comes from a ledger entry in `runs/dsv41-h200/ledger/lane_a.jsonl`.

## 1. What runs

* **The full DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash`, snapshot `314113f8`) serves on 4x H200 with the
  requested mesh: attention DP 4 x EP 4** (no mesh change needed), DSpark speculative decoding (K=3, real
  verification), CUDA-graph decode, Engram tables in one shared host copy. 128K context (131,072) per request.
* The checkpoint matches Resin's pinned `-1017` exactly at the config level (`config.json` and `inference/config.json`
  identical to Resin's fixtures; the tensor names and dtypes follow the same inference-format layout, and every tensor
  the module tree expects is present with a matching shape: 25,233 tensors / 86.95 GB per EP4 rank), so the loader
  needed no adaptation; `-1017` was not downloaded.
* OpenAI API: `/v1/chat/completions` (Resin's native frontend) and `/v1/completions` with token-id or text prompts,
  `logprobs` and `prompt_logprobs` (vLLM-shaped response; `infra/h200/arc_v41_proxy.py`). `prompt_logprobs` over HTTP
  carries the actual token only (Resin's HTTP scores have no prompt top-k); the parity pass uses the Engine API, which
  also returns the prompt top-1. Checked in run 1: chat `17 * 23` -> `391`; token-id completion with prompt
  logprobs; text completion; `/v1/models`; an oracle row over HTTP.
* Stand-ins for every Blackwell-only operator, each with a numerical test on 1x H200 (section 3), and graph replay
  bit-identical to eager on a truncated real-weight model (section 6.1).
* Entry points: `python -m infra.h200.launch {check,optests,smoke,full,lmeval-selftest}`.

## 2. Image (`arc-resin-h200`)

Defined in `infra/h200/resin_app.py`, launched through `infra/h200/launch.py` (GPU lease + ledger). It follows Resin's
own recipe (`engine/resin/deploy/modal_image.py`) and the same `uv.lock`:

| Component | Revision | Notes |
| --- | --- | --- |
| Base | `nvidia/cuda:13.3.1-devel-ubuntu22.04`, Python 3.12, gcc-13, Rust | as Resin |
| Resin | vendored `157eb81` + lane A commits | Rust core installed in the image; `resin_models_cuda` and `deploy/` mounted live |
| torch / triton | 2.15.0+cu132 / 3.9.0 | from `uv.lock` |
| DeepGEMM | `1fc9c669` | JIT; sm90 BF16, TF32 HC prenorm paths used |
| DeepSelect | `bfa4507d`, rebuilt for **sm_90a only** | needed an empty `lspci` shim + `DEEP_SELECT_BUILD_TARGET_PLATFORM=CUDA`, register-spill check disabled, single `setup.py bdist_wheel` (uv's two-phase build stamped two different datetime versions) |
| FlashMLA | **`15f13e5`** built as `flash_mla_sm90` (sm_90a) | pinned `2e5429fc` is sm100-only and is not installed; CUDA 13 needed the CCCL include dir (`targets/x86_64-linux/include/cccl`) that later FlashMLA revisions add |
| FlashInfer | 0.7.1 + cubin 0.7.1 + jit-cache 0.7.1+cu130 | SM90 CUTLASS W4A16 MoE |
| TileLang / TileKernels | 0.1.14 / 1.0.0 | portable as expected |
| lm-eval | `b315ef3b` (InferenceX pin), own venv with CPU torch + transformers (InferenceX installs `lm-eval[api,hf]`) | GSM8K; InferenceX `gsm8k.yaml` and lm-eval patch copied to `infra/h200/evals/` |

Env: `TORCH_CUDA_ARCH_LIST=9.0a`, `FLASHINFER_CUDA_ARCH_LIST=9.0a`, JIT caches (DeepGEMM, TileLang, Triton, FlashInfer)
on volume `arc-resin-h200-kernels`. `check_image` imports every library (ledger `image_build_check`).

## 3. Stand-ins for the Blackwell-only operators

Code: `engine/resin/models/cuda/resin_models_cuda/deepseek_v41/hopper.py` (dispatch in `attention.py`, `indexer.py`,
`linear.py`, `experts.py`, `cuda.py`). Tests: `engine/resin/models/cuda/tests/test_deepseek_v41_hopper_gpu.py`,
25/25 pass on 1x NVIDIA H200 (op-test runs `20261201-203053` and `20261201-203310`). Each test compares against an
independent torch implementation of the checkpoint's own reference math (`inference/model.py`, `inference/kernel.py`).
Errors are relative L2 unless marked.

| Blackwell op (sm100) | Hopper stand-in | Measured error vs reference |
| --- | --- | --- |
| **K1** FlashMLA fused Q-RoPE + sparse attention + inverse O-RoPE + FP8 cast, prefill and decode, native 528 B FP8 SWA / 288 B FP4 compressed rows, attention sink | torch Q-RoPE; TileLang `unpack_kv` gathers the native cache rows to BF16 (bit-exact vs torch dequant); FlashMLA `15f13e5` sm90 `flash_mla_sparse_fwd` (h64, d512, sink, top-k padded to 128); torch inverse O-RoPE. Output stays BF16 (no FP8 cast: O-A fake-quantizes, see K3) | kernel 2.2e-3 (top-k 128 and 640); full stand-in decode 2.2e-3, prefill 2.2e-3; empty rows exactly 0 |
| **K2** DeepGEMM `fp8_fp4_paged_mqa_logits` (FP4 Q/K, varlen) and `fp8_fp4_paged_sparse_mqa_logits` (CED) | index Q: torch RoPE + TileLang FP4 fake-quant (the reference's own rounding). Triton FP4 paged MQA logits reading the native 68 B index rows (block-wide value/scale sections). CED consumers: dense logits with non-candidate blocks set to -inf (the reference's formulation). DeepSelect sm90 top-k; TileLang `candidate_block_max` | logits 6e-8 (exact up to summation order), -inf mask identical; DeepSelect top-512 sets equal torch; CED selections equal the reference on 6/6 rows (tie-free inputs) |
| **K3** DeepGEMM block-32 `fp8_fp4_gemm_nt` (all FP8 projections) | checkpoint TileLang `act_quant` (UE8M0, block 32) + block-32 `fp8_gemm` | 1.6e-3 at M = 1, 7, 256, 2048 (BF16 output rounding); merged Q-A/KV 1.7e-3 |
| **K3** DeepGEMM `fp8_einsum` O-A with FP8 epilogue | `wo_a` dequantized to BF16 once (as `convert.py` does), block-32 fake quantization of the attention output, BF16 `bmm` | 1.7e-3 |
| **K4** FlashInfer TRT-LLM-gen MXFP8 x MXFP4 routed MoE | FlashInfer 0.7.1 SM90 CUTLASS **W4A16** MXFP4 fused MoE (SwiGLU alpha 1, beta 0, limit 10, no bias, EP via sentinel expert ids, deterministic finalize). Input fake-quantized to MXFP8 first | 3.7e-3 vs the reference with a BF16 intermediate; **2.7e-2 vs the full reference**, which also rounds the SwiGLU output to MXFP8 before `w2` (the stand-in keeps it BF16, i.e. it is more precise than the reference) |
| `QueryProjection` permute (FlashMLA sm100) | not needed: plain head layout, Q-B and index Q-B still merged | (exercised by K3 merged test) |
| DeepSelect sm100 build | same source rebuilt for sm_90a | see K2 |

Already sm90-capable and verified on H200 along the way: DeepGEMM sm90 BF16 GEMM with FP32 output (vocab head 2.5e-7,
compressor 2.7e-6) and BF16 output (indexer, C1 compressor, 1.7e-3); TF32 HC prenorm 2.1e-4; TileLang Sinkhorn 1.5e-7
(max abs); TileKernels mHC post 1.7e-3 and Engram gate 1.7e-3; TileLang fused norm/RoPE/FP8 KV store: bit-exact.

## 4. Host-resident Engram

Code: `deepseek_v41/engram_host.py`, `engram.py` (`ParallelEngramEmbedding(host=True)`), `model.py`/`cuda.py`
(`engram_placement`, default `host` on sm90, override `RESIN_ENGRAM_PLACEMENT`).

* The two tables (2 x 384M rows x (256 B FP8 + 8 B UE8M0) = **202.8 GB**) are never allocated on the GPU. Rank 0
  creates one anonymous shared-memory file per tensor (`memfd_create`), streams the checkpoint bytes into it with 16
  parallel `readinto` workers, and publishes `(pid, fd)`; the other ranks map the same pages through
  `/proc/<pid>/fd/<fd>`. One copy per node.
* Each rank `cudaHostRegister`s the mapping (portable + mapped) and wraps the device pointer as a CUDA tensor via
  `__cuda_array_interface__`. The unchanged Triton FP8 row gather (`embedding_cuda.py`) reads host memory directly,
  so the fetch hooks at `model.py` (`EngramRuntime.fetch` / `embed_hook`) work unchanged, including inside CUDA
  graphs, and no NCCL owner lookup is used (`ShardedEmbeddingLookup` is skipped in host mode).
* Op test (1 GiB table, 98,304 random rows x 264 B): bit-exact vs a GPU-resident gather, 1.67 ms per lookup
  (15.5 GB/s effective). Full size: 202.8 GB read once in 179 s and registered in ~41 s per rank (section 5); a
  2,565-token prefill gathers from the 98 GB table at ~11.6 GB/s effective (`docs/stage1_perf_notes.md` section 5).

## 5. Memory on 4x H200 (EP4, attention replicated)

Redone for 4x H200 from the checkpoint's own tensor headers (`runs/dsv41-h200/artifacts/lane_a/tensors.json`, all
96,085 tensors). An H200 reports 143,771 MiB (150.8 GB) to the runtime.

| Per GPU | GB | Basis |
| --- | --- | --- |
| Routed experts, FP4 + UE8M0/32 (EP4: 96 of 384 main, 32 of 128 DSpark) | 74.00 | 296.0 GB total / 4 |
| Attention (43 layers incl. DSpark), FP8 except `wo_a` | 4.09 | replicated (MLA, attn_tp = 1) |
| `wo_a` as BF16 (Hopper O-A stand-in) | 2.88 | 1.44 GB FP8 dequantized once; +1.44 GB vs Blackwell |
| Shared experts FP8 | 1.52 | |
| Embedding + vocab head BF16 | 2.65 | head is FP32 at load (+1.3 GB transient) |
| Vision tower + aligner | 0.97 | |
| Engram `wkv` + gates, HC, norms, DSpark heads | 0.86 | |
| Merged-projection copies (Q-A+KV, Q-B+index Q-B) | ~0.4 | estimate |
| **Weights** | **~87.4** | vs ~48.9 GB/GPU on 8x H100 (EP8) |
| Engram tables | **0** | 202.8 GB in one shared host copy per node |

Without the host move, row-sharded Engram would add 50.7 GB/GPU (total ~138 GB of 150.8 GB), leaving almost no KV.

**Measured** (full run `20261201-204126-full`, every rank): 25,233 tensors / 86.95 GB loaded per GPU; after weight
preparation 59.4 GB free of 150.1 GB. With `gpu_memory_utilization=0.85` the KV pool is **36.9 GB per GPU = 11,294
parent slabs of 3.24 MB** (the slab geometry is unchanged from Blackwell: FP4 index rows and native cache rows are
kept). At prefill chunk 2,048 a request reserves ~35 ring slabs (113.5 MB) plus one compressed slab per 2,048
tokens, so the KV-only bound is ~114 concurrent 128K-token requests per GPU (~456 per node) or ~320 short ones per
GPU; the run caps decode at `max_batch_size=32` per DP rank. Host side: 202.8 GB of Engram tables read once by rank 0
in 179 s (1.13 GB/s from the Modal volume), `cudaHostRegister` ~41 s per rank; total load 353 s, graph capture 302 s.

## 6. Correctness

### 6.1 Truncated real-checkpoint smoke (1x H200)

Layers 0-2 of the real checkpoint (Engram layer 1 from host memory, C2 compressor/indexer source layer 2, all 384
experts on one GPU), via the runner's inference-override test hook (`RESIN_V41_INFERENCE_OVERRIDES`). Prompts of 37,
2,565 and 6,155 tokens (1-4 prefill chunks of 2,048), prompt logprobs plus 24 greedy tokens each.

* Load 133 s, of which the 98.3 GB Engram table read took 86 s (1.14 GB/s from the Modal volume) and
  `cudaHostRegister` 9.7 s. CUDA-graph capture 87 s.
* Captured decode graphs vs eager decode (`--decode-graph disabled`): greedy ids identical and max |delta logprob|
  = 0.0 on all three prompts (ledger `smoke_graph_vs_eager`). The stand-ins are graph-safe.

### 6.2 Full model on 4x H200: teacher-forced parity against the vLLM oracle

Run `20261201-204126-full` (Modal app `ap-GGFMB3sRivg7CIx4Et0acY`, 4x NVIDIA H200, driver 620.70.06): ADP4/EP4,
DSpark K=3, context 131,072, prefill chunk 2,048, `swa_replay_mode=off` (full-history execution, like the oracle),
Engram on the host. Oracle: `arc-results:/vllm_ref/20261201-200057-oracle-c1/oracle.json` (vLLM v0.33.0, TP4, no
speculation). Token ids are the oracle's own `prompt_ids`; vLLM's greedy continuations are recovered by re-encoding
its text and accepted only when the per-token strings match (19 of 21 rows; two rows re-encode to one token fewer
and are compared on their prompt only). Report: `parity_report.json` in the run directory.

| Metric | Ours vs vLLM | vLLM vs vLLM (same ids, two requests) |
| --- | --- | --- |
| Prompt tokens, mean \|delta logprob\| (152,722 tokens, 21 rows) | **0.276** | - |
| Prompt top-1 agreement | **89.4%** | - |
| Shared 7,260-token prefix of `long8k` / `long120k`: mean \|delta\| | 0.407 (vs the `long8k` request) | **0.328** |
| Same prefix: top-1 agreement | 84.8% | **87.1%** |
| 6 duplicate chat prompts (`_off` = `_on` ids): mean \|delta\| | ours vs ours: 0.0 on 4 rows (same batch), 0.19-0.21 on 2 rows batched next to long prompts | **0.18-0.37** |
| vLLM greedy continuation, teacher forced: mean \|delta\| (4,672 tokens) | **0.041** | - |
| ... top-1 agreement (our argmax == vLLM's greedy token) | **96.8%** | - |
| Greedy generation (real DSpark K=3 verification): matching leading tokens | median **46**, mean 42 of 192-256; 0/21 rows fully equal | duplicates: median 58 ([26, 76, 50, 108, 66, 5]); 0/6 identical |

Reading:
* vLLM's own oracle does not reproduce itself: the same token ids in two requests differ by 0.18-0.37 mean
  |delta logprob| and never produce the same greedy text. Our differences to vLLM are of the same size (0.41 vs 0.33
  on the shared prefix; 84.8% vs 87.1% top-1), so this metric is at vLLM's reproducibility floor. The excess
  (~0.08 nats, ~2 points of top-1) is consistent with the known numeric differences of the stand-ins (BF16 MoE
  intermediate, BF16 attention output) and with vLLM's own Hopper kernels.
* Differences scale with surprisal: tokens vLLM gives logprob > -0.1 differ by 0.013 on average; tokens below -10
  differ by 1.2. This is the signature of a near-tie/routing-sensitivity floor (top-6 of 384 experts per layer,
  top-512 indexer selection), not of a broken operator; a broken operator would also move the confident tokens.
* Our engine is bit-deterministic for a fixed batch composition (shared prefix: 0.0 difference; same-batch
  duplicates identical, including greedy text). Batch composition changes results through the EP MoE (expert row
  counts select GEMM tiles), 0.19-0.21 on the two affected rows; vLLM is non-deterministic even without that.
* The 113,953-token prompt (C1 index over the full history, CED candidates, 56 prefill chunks) agrees as well as the
  short ones: 0.231 mean |delta|, 91.1% top-1, 30 greedy tokens equal.

### 6.3 Reproducibility across runs

Run `20261201-210645-full` (app `ap-tT1pPsFutuA7uTPfI3U3C6`, a fresh 4x H200 container) repeated the parity pass:
all 21 rows bit-identical to run 1 (teacher-forced logprobs, prompt top-1 and greedy tokens; max |delta| = 0.0), so
the summary numbers in 6.2 are identical for both runs. DSpark K=3 during the parity greedy pass: 54.6% / 50.5% of
drafts accepted on the two drivers that ran the long prompts, 2.64 / 2.52 tokens per verify step.

### 6.4 GSM8K (5-shot, greedy, exact match) with real speculative verification

InferenceX's own task file (`infx/evals/gsm8k.yaml`) and lm-eval pin (`b315ef3b`, InferenceX's sitecustomize patch),
`local-chat-completions` against our `/v1/chat/completions`, `--apply_chat_template`, concurrency 64, the full test
split, server with DSpark K=3 natural verification (not synthetic acceptance), Resin's default (non-thinking) chat
rendering.

| | strict-match | flexible-extract | n |
| --- | --- | --- | --- |
| **Resin on 4x H200 (stand-ins)** | **0.9682 +/- 0.0048** | 0.9674 +/- 0.0049 | 1,319 |
| InferenceX floor (`thresholds.yaml`) | 0.90 (`default`; there is no `dsv41flash` entry, `dsv4` is 0.91) | | |

1,319 questions took 6.4 minutes (first 100: 0.99). Results: `arc-results:/lane_a/full/20261201-210645-full/gsm8k/`
(per-sample log included); local copy `runs/dsv41-h200/artifacts/lane_a/full2/gsm8k_results.json`.

### 6.5 Spend

Lane A Modal spend for 2026-12-01/02 (UTC day), `infra/h200/spend.py`: **$14.51** of the $90 budget (H200 $11.31,
CPU $1.59, memory $1.60): 2 full 4x H200 runs (~20 and ~19 GPU-minutes x 4), 3 op-test runs, 4 truncated 1x H200
smokes, image builds, an lm-eval self-test.

## 7. Left for kernel work (K1-K4)

Each stand-in is correct but leaves the structure the Blackwell path gets from fused kernels. What the kernel lane
should replace, in the order the scope doc recommends:

* **K1 sparse MLA decode on the native V4.1 cache rows.** Today every decode/verify query row gathers its 128 SWA rows
  and 512 (or draft) compressed rows into a fresh BF16 buffer (`unpack_kv`, ~640 KB per query row) and runs the
  FlashMLA 15f13e5 sm90 *prefill* kernel over it. Needed: an sm90 decode kernel that reads 528 B FP8/UE8M0-32 and
  288 B FP4/E4M3-16 rows directly (FlashMLA 15f13e5 `csrc/sm90/decode/sparse_fp8` dequant stage, which only knows the
  584 B MODEL1 row), split-KV + combine, with Q-RoPE, inverse O-RoPE and the block-32 FP8 output cast fused (the
  stand-in does these in torch and leaves the output BF16). Same kernel serves the DSpark draft cache.
* **K2 FP4 indexer logits + sparse candidate path.** The Triton stand-in is one (query row, 64-key tile) program
  with two 32x64x64 `tl.dot`s, no reuse of K across the query rows of a request, and it writes dense logits over the
  full `max_seq_len/ratio` width. CED consumers (layers 24/28/32/36) score the full history and then mask; the sm100
  path scores only the 2,048x8 candidate positions in compact form. Needed: an sm90 paged MQA logits kernel on FP4
  (68 B) index rows with K reuse across queries and BF16 output, plus a gather-by-candidate variant
  (`fp8_fp4_paged_sparse_mqa_logits` semantics) so consumers stop doing dense work.
* **K3 block-32 FP8 GEMM.** All FP8 projections run the checkpoint's TileLang `fp8_gemm` (block_M 32, no TMA, no
  warp specialization), with a separate `act_quant` launch per call. Needed: sm90 block-32 FP8 GEMM (starting point:
  sgl-project DeepGEMM `sm90_fp8_gemm_1d2d` with `SF_GRAN=32`), fused activation cast, and a grouped O-A variant so
  `wo_a` can return to FP8 (frees 1.44 GB/GPU) with an FP8 block-32 output epilogue feeding O-B.
* **K4 FP4 x FP8 MoE.** The W4A16 CUTLASS MoE converts FP4 to BF16 in the mainloop and keeps the SwiGLU intermediate
  in BF16 (more precise than the reference, 2.7e-2 rel. difference). Needed for speed and exact reference numerics:
  MXFP4 x MXFP8 grouped GEMM on sm90 (per-32 activation scales folded per K-step), then a fused EP
  dispatch/GEMM/combine.
* Smaller items: host Engram gathers are unsorted/undeduplicated 4 KB-page reads (K6); HC transitions are unfused
  (K5); prefill re-gathers the full compressed history as BF16 every chunk (K7).
