# Porting Resin's DeepSeek-V4.1-Flash runner to 8x H100 80GB (sm_90): scope and porting map

Date: 2026-12-01. Read-only scoping. Nothing was run on a GPU.

## Revisions examined

| What | Where (local) | Revision |
| --- | --- | --- |
| Resin | `third_party/resin` | `157eb81` |
| DeepGEMM | `third_party/DeepGEMM` (cloned) | `1fc9c669` (pin in `models/cuda/pyproject.toml:39`) |
| FlashMLA | `third_party/FlashMLA` (cloned, full history) | `2e5429fc` (pin, `pyproject.toml:41`); older `15f13e5` read with `git show` |
| DeepSelect | `third_party/DeepSelect` (cloned) | `bfa4507d` (pin, `pyproject.toml:40`) |
| TileKernels | `third_party/TileKernels` (cloned) | checked out at `36d9e45` (2026-04-23). The pin is the PyPI sdist `tile_kernels==1.0.0`, uploaded 2026-04-23 (`uv.lock:3966-3973`). The repo has no tags, so mapping 1.0.0 to `36d9e45` is by date. |
| FlashInfer | `third_party/flashinfer-0.7.1` (shallow clone of tag `v0.7.1`) | pin `flashinfer-python==0.7.1` (`pyproject.toml:23`) |
| Cross-references (read only) | `~/Work/inference/inference-observe/.venvs/{vllm,sglang}` | vLLM 0.34.0, SGLang 0.5.23, sgl_deep_gemm 0.2.3.post2 |
| InferenceX H100 recipes | `third_party/InferenceX/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/{vllm,sglang}/h100-fp4-mtp/agentic.yaml` | as checked out |

Paths below are relative to `third_party/resin/models/cuda/resin_models_cuda/deepseek_v41/` unless they name a repository.

---

## 1. Summary

1. **The runner has no sm_90 path today.** Some gates are explicit: `cuda.py:185-186` raises "requires Blackwell", the GPU tests skip below CC 10 (`models/cuda/tests/test_deepseek_v41_kernels_gpu.py:9-11`), and `deploy/models.py:494-504` pins the preset to B300. The fused attention, both indexer logits kernels, the routed-MoE kernels (both backends), the HC transition and the block-32 FP8 projections only exist for sm_100/sm_103 at the pinned revisions.
2. **The pinned FlashMLA cannot even be built for Hopper.** It sets `CUDA_ARCHS = ["sm_100a", "sm_103a"]` (`FlashMLA/setup.py:27`). Commit `07a1089` ("Add kernels for DeepSeek v4.1") deleted the whole `csrc/sm90/` tree. The previous revision, `15f13e5`, still has sm_90a sparse decode and sparse prefill kernels. Its sparse prefill takes BF16 KV and supports d_qk=512, h_q=64, attention sink and topk_length, so it can be reused for prefill. Its decode kernel reads the older "MODEL1" 584-byte KV row, not V4.1's 528-byte FP8 row or 288-byte FP4 row.
3. **Some pieces are already Hopper-ready, and some need only small changes:**
   - The shared Resin runtime (scheduler, graphs, sampling, EP transport) already runs GPT-OSS on SM90.
   - FlashInfer 0.7.1 has an SM90 MXFP4-weight x BF16-activation (W4A16) fused MoE. Resin already wraps it for GPT-OSS (`gpt_oss/flashinfer.py:130-406`).
   - DeepGEMM sm90 kernels already cover BF16 GEMMs, the TF32 HC prenorm GEMM and the FP8 paged MQA logits.
   - TileKernels 1.0 declares SM90 support.
   - DeepSelect's source looks sm90-capable; only its sm_90a build line is commented out.
4. **Memory.** These figures are computed from tensor shapes and are not measured.
   - **Weights:** the non-Engram weights take **~48.9 GB per GPU** under EP8 (or EP4 x ETP2). Of that, 37.0 GB is FP4 routed experts, and attention is replicated on every rank (attn_tp must be 1).
   - **Engram on GPU** (row-sharded) adds **25.3 GB/GPU**. That leaves ~5 GB of KV at a 128K max length and none at 1M. In practice it does not fit.
   - **Engram on the host:** the backbone fits on the GPU with **~24-31 GB/GPU of KV**. That is roughly 90-115 concurrent 128K requests per GPU, or 13-15 requests at 1M.
   - **Two Resin-specific costs on H100:**
     - The SWA/compressor ring buffers reserve `(prefill_chunk + ~256)/128` slabs per request. That is 113 MB per request at chunk 2048, so keep the prefill chunk at 2048 or below.
     - The compressed-KV slab is only 56% used, so the effective cost is 1,584 B/token rather than the logical 890.
5. **Host Engram lookup traffic is small.**
   - **Per token:** 12,672 B (2 Engram layers x 24 rows x 264 B).
   - **Per decode step:** B x (K+1) x 12.7 KB per GPU. That is 6.5 MB at B=128 and K=3. Draft passes do not touch Engram.
   - **Per prefill chunk:** 26 MB at a 2048-token chunk.
   - **Implementation:** both vLLM and SGLang do this with UVA zero-copy gathers from pinned, cudaHostRegister'd host memory. The UVA read rate on H100, which has no ATS, is the unmeasured risk.
6. **What kar would take on (real kernel work):**
   - K1: sm90 sparse MLA decode on the native V4.1 KV formats.
   - K2: sm90 FP4 indexer logits, plus the CED sparse-candidate variant.
   - K3: sm90 block-32 FP8 GEMM, including the O-A einsum with an FP8 epilogue. A block-32 sm90 kernel already exists in the sgl-project DeepGEMM fork.
   - K4: an MXFP4 x MXFP8 grouped MoE GEMM, or a fused EP MoE, for Hopper.
   - K5: a fused HC transition.

---

## 2. Blackwell-specific dependencies in the runner path, and their sm_90 status

Legend for the sm_90 column: **Yes** means the pinned revision has a usable sm_90 path; **Partial** means it has an sm_90 path with a different ABI, format or constraints; **No** means it has none.

### 2.1 Gates and build plumbing

| Item | Where | sm_90 at pin | What to do |
| --- | --- | --- | --- |
| Runner capability gate | `cuda.py:185-186` | No (hard error) | Allow (9,0), force `expert_backend="flashinfer"`, reject `deepgemm` on sm90 (the DeepGEMM check is at `cuda.py:111-126`). Mechanical. |
| GPU test gate | `models/cuda/tests/test_deepseek_v41_kernels_gpu.py:9-11` (skip if CC<10) | No | Add sm90 test variants. |
| Deploy preset | `deploy/models.py:196-224` (B300, EP4, `expert_backend="deepgemm"`); `deploy/models.py:494-504` (only gpt_oss may override to H100/H200) | No | Add an H100 preset. Mechanical. |
| FlashMLA build | `FlashMLA/setup.py:27` (`sm_100a`, `sm_103a`), NVCC >= 13.1 assert | No | Vendor the sm90 sources from FlashMLA `15f13e5`. Its `setup.py:36-46` builds `sm_90a` by default. |
| DeepSelect build | `DeepSelect/setup.py:119-127`: the `sm_90a` gencode is commented out "to speed up compilation" | Partial (source only) | Uncomment and rebuild. The kernels use only sm90-class TMA, cluster and `st.async` primitives (`csrc/cuda_kernels/v3*/topk_select.cuh` include `cute/arch/copy_sm90_tma.hpp` and `cluster_sm90.hpp`). Untested on sm90. |

### 2.2 Dense projections (DeepGEMM `1fc9c669`)

The checkpoint's dense weights are FP8 E4M3 with 32x32 UE8M0 block scales (`models/cuda/tests/fixtures/deepseek_v41/config.json`, `quantization_config`: `weight_block_size [32,32]`, `scale_fmt ue8m0`).

| Call site | Library function and Blackwell feature | sm_90 at pin | Port option |
| --- | --- | --- | --- |
| `PreparedLinear.__init__`: `deep_gemm.transform_sf_into_required_layout(..., recipe=(1,1,32))` (`linear.py:135`) | Packs UE8M0 scales into the int32 TMA layout | **No.** On SM90, `layout.hpp:37-43` only accepts FP32 scales with gran_k=128. The (INT, 1, 32) packed path is SM100 only (`layout.hpp:46-55`). | See next row. |
| `PreparedLinear.forward`: `deep_gemm.fp8_fp4_gemm_nt(..., recipe=(1,1,32))` (`linear.py:180-182`). Used by fused Q-A+KV, Q-B (+index Q-B), O-B, shared experts, Engram `wkv`, DSpark `main_proj` and indexer `wq_b`. | `sm100_fp8_fp4_gemm_1d1d` uses tcgen05/UMMA/TMEM with block-scaled MMA (79 tcgen05/UMMA/TMEM references and 8 `mxf8f6f4`/block-scale references in `sm100_fp8_fp4_gemm_1d1d.cuh`) | **No.** `gemm.hpp:117-131`: sm90 dispatch requires FP32 scales with gran_k=128 (`sm90_fp8_gemm_1d1d`/`1d2d`). A lossless requantization from block-32 to block-128 is not possible in general. | (a) Functional now: skip `prepare_linear` on sm90 and keep `Linear.forward` (`linear.py:74-87`). That path is the checkpoint-reference TileLang `act_quant` plus a block-32 `fp8_gemm` (`kernels.py:122`, `kernels.py:330`). It is portable but slow. (b) Performance: port the sgl-project DeepGEMM fork's `sm90_fp8_gemm_1d2d` with `SF_GRAN=32`. Seen locally in sgl_deep_gemm 0.2.3.post2 at `include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh:48-74`; it is dense-only, "Block32 currently supports dense GEMM with aligned N tiles". (c) Dequantize to BF16 and use DeepGEMM sm90 `bf16_gemm_nt`. That costs +~7.4 GB/GPU and twice the weight bytes in memory-bound decode. |
| `PreparedLinear` with BF16 weights: `deep_gemm.bf16_gemm_nt` (`linear.py:171`). Used by C1/C2 compressor, indexer `weights_proj`/`wk`, vocab head (FP32 output) and Markov head. | `sm100_bf16_gemm` | **Yes.** `gemm.hpp:526-529` dispatches `sm90_bf16_gemm` and allows FP32 D. | None. |
| `QueryProjection`: `flash_mla...permute_q_b_proj` (`attention.py:93-100`) | FlashMLA sm100 kernel. The permuted layout exists only for the fused attention kernel. | **No** (sm100-only build) | Skip the permutation on sm90 and keep the plain head layout. Mechanical. |
| `OutputProjection` (O-A, grouped 8 x 1024): `mega_moe.prepare_weights` then `transform_sf(..., (1,32))` (`attention.py:139`, `mega_moe.py:18-30`), `flash_mla...permute_wv_proj` (`attention.py:140`), and `deep_gemm.fp8_einsum("bhr,hdr->bhd")` writing an FP8 (values, packed UE8M0) pair (`attention.py:163-179`) | `sm100_fp8_bmm` with an FP8-cast epilogue | **No.** `einsum.hpp:224` requires arch 10 for an FP8 output (`sfd`). sm90 `fp8_bmm` requires gran_k 128 (`einsum.hpp:246`). | Functional: dequantize `wo_a` to BF16 (+1.44 GB/GPU) and use DeepGEMM sm90 `einsum` `bhr,hdr->bhd` (`einsum.hpp:60-90` dispatches `sm90_bf16_bhr_hdr_bhd`), then the TileKernels block-32 cast or BF16 O-B. Performance: kar K3. |

### 2.3 Attention (FlashMLA `2e5429fc`)

| Call site | Library function and Blackwell feature | sm_90 at pin | Port option |
| --- | --- | --- | --- |
| `fused_attention(prefill=True)`: `fused_norm_rope_attn_rope_cast.prefill` on BF16 KV gathered by `prefill_inputs`/`unpack_kv` (`attention.py:38-81, 264-300`) | Fused Q-RoPE, sparse attention, inverse O-RoPE and FP8 block-32 cast. Uses tcgen05/TMEM and a 2-CTA cluster for H128. | **No.** "Only support sm100 / sm103" (`FlashMLA/flash_mla/fused_norm_rope_attn_rope_cast.py:37`). `TORCH_CHECK(is_sm100f)` at `FlashMLA/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp:54-56`. | **Reuse FlashMLA `15f13e5` `flash_mla_sparse_fwd`.** It is sm_90a; see `git show 15f13e5:csrc/api/sparse_fwd.h` lines 113-131 (sm90a allowed, d_qk 512/576, d_v 512) and 192-220 (h_q 64/128), and `csrc/sm90/prefill/sparse/instantiations/phase1_k512{,_topklen}.cu`. It takes BF16 KV, attn_sink and topk_length, which matches Resin's gathered-BF16 prefill. Add separate TileLang kernels for Q-RoPE, inverse O-RoPE and the block-32 FP8 output cast. The in-repo `upstream/cuda/fused_transform.py` already implements RoPE and cast stages. Mostly mechanical. |
| `fused_attention(prefill=False)`: `...decode` on the paged SWA FP8 cache plus `extra_k_cache` (compressed FP4, or the draft cache) (`attention.py:302-313`). Also DSpark draft (`model.py:1057-1084`). | Same fused kernel, V4.1 formats: 528-B rows (512 FP8 + 16 UE8M0, block 32) and 288-B rows (512 e2m1 + 32 E4M3, block 16). See `cache.py:22`, `FlashMLA/tests/quant.py:8-23`. | **No.** `fused_norm_rope_attn_rope_cast_fwd.cpp:215-216`. | **`15f13e5`'s sm90 sparse decode** (`csrc/sm90/decode/sparse_fp8`, MODEL1 h64/h128 instantiations) supports extra_k_cache, attn_sink and topk_length. It reads only the MODEL1 584-B row: 448 FP8 + 64 BF16 RoPE + 7 scales + pad (`git show 15f13e5:csrc/api/sparse_decode.h` lines 288-297). Two options. (a) Functional: write the caches in a MODEL1-like format on Hopper and reuse the kernel unchanged. That roughly doubles compressed-KV bytes (288 to 584 per row) and needs a MODEL1 store kernel. (b) kar K1: change the kernel's dequant stage (`components/dequant.h`) to read V4.1 FP8/UE8M0-32 and FP4/E4M3-16 rows. |
| `store_attention_kv`, `pack_kv` (`attention.py:14-20, 233-261`) | In-repo TileLang (`upstream/cuda/fused_transform.py`) | **Yes** (portable; see 2.6) | None. |

### 2.4 Indexer (DeepGEMM `1fc9c669`, DeepSelect `bfa4507d`)

| Call site | Library function and Blackwell feature | sm_90 at pin | Port option |
| --- | --- | --- | --- |
| Dense paged logits: `deep_gemm.fp8_fp4_paged_mqa_logits` (`indexer.py:182-191`), with `get_paged_mqa_logits_metadata` (`indexer.py:171-176`). Inputs: **FP4** Q and K, MX (int32 packed UE8M0) scales, varlen `indices`, BF16 weights; output BF16 on sm100. Index K rows are 68 B (`cache.py:23`). | `sm100_paged_mqa_logits` (tcgen05, FP4 block-scaled MMA) | **Partial.** sm90 handles FP8 only and requires all of: `qk_dtype == kFloat8_e4m3fn`; no Q scale (`is_mx_sf == (arch==10)`); a per-token FP32 K scale (132-B rows); FP32 weights; FP32 logits; `block_kv == 64`; a **non-varlen** ABI (2-D context lens `[batch, next_n]`, no indices); and 32 or 64 heads. V4.1 has `index_n_heads=32`. See `attention.hpp:18-44, 136-172, 174-280`. | **Functional:** switch Hopper to an FP8 index-K cache. The format already exists upstream as `FP8_FLOAT32_SF_INDEX_KV_FORMAT` (`upstream/cache_common.py:137-145`), 132 B/row. It still fits the existing slab packing (see 3.3). Quantize index Q to FP8 per (token, head) and fold that scale into FP32 weights. Adapt to the non-varlen ABI: for verify, batch=B and next_n=K+1; for prefill, use per-row block tables, or gather K into contiguous rows and call `fp8_fp4_mqa_logits` (`attention.hpp:67-133`, sm90 FP8 path). Handle `block_kv`: either split ratio-1 128-row pages into 64-row [values][scales] sub-blocks, or patch the sm90 assert to accept 128. vLLM also defaults to an FP8 indexer K cache on NVIDIA (`vllm/v1/attention/backends/mla/indexer.py:67-75`). Numerics change (FP8 instead of FP4), so selections will not match B300 bit for bit. **Performance:** kar K2. |
| CED sparse consumers (layers 24, 28, 32, 36): `get_paged_sparse_mqa_logits_metadata` and `fp8_fp4_paged_sparse_mqa_logits` (`indexer.py:148-167`) | `sm100_sparse_mqa_logits` (46 tcgen05/UMMA/TMEM references) | **No.** `attention.hpp:344, 414` assert arch 10. | Functional: compute dense logits, then set positions outside the 2048x8 candidate blocks to -inf before top-k. This is semantically equivalent but does dense work over the full history. Performance: kar K2 (an sm90 gather-by-candidate kernel). |
| `candidate_block_max` (`indexer.py:194`; TileLang in `upstream/cuda/candidate_blocks.py`) | Portable TileLang | Yes, but `upstream/candidate_blocks.py:143` asserts BF16 logits | Cast the sm90 FP32 logits to BF16, or patch DeepGEMM to emit BF16. Mechanical. |
| `deep_select.interface.topk` (`indexer.py:90, 194-217`) | DeepSelect CUDA | Partial (see 2.1) | Enable `sm_90a` in the build, then validate. |

### 2.5 Routed and shared experts

| Call site | Library function and Blackwell feature | sm_90 at pin | Port option |
| --- | --- | --- | --- |
| `expert_backend="flashinfer"`: `fp4_fused_moe` calls `flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe` (`gemm.py:67-97`, from `experts.py:351`); weight prep uses `shuffle_matrix_a`/`block_scale_interleave` (`gemm.py:101-150`) | TRT-LLM-gen MXFP8 x MXFP4 cubins: `get_trtllm_moe_sm100_module()` (`flashinfer-0.7.1/flashinfer/fused_moe/core.py:6708`; JIT spec `fused_moe_trtllm_sm100` at `flashinfer/jit/fused_moe.py:331-339`) | **No** | Use FlashInfer 0.7.1 `cutlass_fused_moe` on SM90. Three variants exist: **(i) W4A16 MXFP4, BF16 activations** (`csrc/fused_moe/cutlass_backend/flashinfer_cutlass_fused_moe_binding.cu:238-247, 1527-1531`). Resin's GPT-OSS already uses it (`gpt_oss/flashinfer.py:130-406`), and InferenceX's SGLang H100 recipe uses the equivalent Marlin W4A16 (`sglang/h100-fp4-mtp/agentic.yaml:29-31`). (ii) "Humming" MXFP4 x FP8 with per-tensor online activation quantization (`binding.cu:204-221`; `core.py:1509-1512`). (iii) MXFP4 x MXFP8 post-MMA, which matches the Blackwell recipe, but is compiled out with `#if 0` on SM90 (`binding.cu:182-201`). **Recommended functional path: (i).** Use SwiGLU alpha=1, beta=0, limit=10 (the reference is `experts.py:68-76`), no biases, top-k 6 (DSpark layers: 3) and 48 local experts. Check the `[up | gate]` row order (`experts.py:180-198`) against the SM90 interleave. |
| `RoutedExperts.local` activation cast: `act_quant(hidden, 32, "ue8m0")` (`experts.py:350`) | Portable TileLang | Yes | Not needed for W4A16. |
| `expert_backend="deepgemm"`: `bf16_mega_gate` (`experts.py:381`), `transform_weights_for_mega_moe` (`experts.py:443, 457`; UTCCP scale transposes at `DeepGEMM/deep_gemm/mega/__init__.py:146-164`), `SymmBuffer`, `fp8_fp4_mega_moe` (`mega_moe.py:66, 216`) | Persistent tcgen05 kernels using grid barriers and torch symmetric memory | **No.** See `mega_gate.hpp:158-159`, `mega_moe.hpp:256-277`. | Not needed for a port. A fused sm90 EP MoE is kar K4. The sgl-project DeepGEMM fork has `sm90_fp8_mega_moe.cuh`, but it takes FP8 weights; expanding the FP4 experts to FP8 would need ~74 GB/GPU. |
| EP dispatch/combine: `ExpertParallelDispatch._fixed` uses FlashInfer `moe_a2a_*` over `SymmDeviceMemory` (`resin/backend/expert_parallel.py:153-210`, `resin/backend/cuda/expert_parallel.py:19-120`, `resin/backend/cuda/shared_workspace.py:17-50`) | Legacy MNNVL all-to-all | **Yes.** The legacy target has no arch-specific flags (`flashinfer/jit/comm.py:319-345`). Resin's GPT-OSS SM90 runner uses the same dispatcher (`gpt_oss/mxfp4.py:145`). | None. Single-node NVLink only (`shared_workspace.py:28-33`). |
| Shared expert (`linear.py:214-227`) and gate (`model.py:139-177`, plain torch) | FP8 block-32 via `PreparedLinear` | See 2.2 | Same as 2.2. |

### 2.6 HC, Engram, TileKernels, in-repo TileLang, Triton, cuTile

| Item | Where | sm_90 at pin | Notes |
| --- | --- | --- | --- |
| HC prenorm GEMM `deep_gemm.tf32_hc_prenorm_gemm` | `hc.py:152` | **Yes** (`hyperconnection.hpp:47-49`, `sm90_tf32_hc_prenorm_gemm`) | Used by the non-lazy HC path (`model.py:588-636`), which is what the FlashInfer backend runs. |
| Fused HC transition `deep_gemm.mega_mhc` | `hc.py:203` | **No** (`mega_mhc.hpp:223`) | Only used when `lazy_hc` is on, which only the DeepGEMM backend sets (`model.py:805`). Performance: kar K5. |
| TileKernels 1.0: `mhc.post_kernel.mhc_post_fwd`, `mhc.norm_fn_kernel._mhc_pre_norm_fn_fwd_norm`, `engram.{fused_weight,engram_gate_fwd}`, `quant.per_token_cast` | `hc.py:109, 138`; `engram.py:251, 310`; `tilelang_kernels.py:11` | **Yes.** `TileKernels/README.md:22` says "NVIDIA SM90 or SM100". The kernels use `disable_tma=True` or no warp specialization (`tile_kernels/mhc/post_kernel.py:45-56`, `tile_kernels/quant/per_token_cast_kernel.py:15-16`). | The packed-UE8M0, TMA-aligned scale layout produced for DeepGEMM sm100 is unused on sm90. |
| In-repo TileLang: `kernels.py` (act/FP4 quant, block-32 FP8 GEMM, Sinkhorn, `unpack_kv`) and `upstream/cuda/*` (fused norm/RoPE/cast/store, compressor, batch metadata, KV-index conversion, candidate blocks) | `kernels.py:17-18` pass configs disable TMA lowering and warp specialization; similar pass configs in `upstream/cuda/compress.py:42-45`, `batch_metadata.py:14-16`, `candidate_blocks.py:17-20`, `get_kv_index.py:15-17` | **Yes, expected** | FP4 and E8M0 casts go through CUDA's `cuda_fp4.h`/`cuda_fp8.h`. Those headers fall back to software when the PTX `cvt...e2m1x2` is unavailable (local CUDA 12.9 `cuda_fp4.hpp:245-268`). TileLang wraps them (`tilelang/src/tl_templates/cuda/cuda_fp4.h:263-270` in local 0.1.12; the pin is 0.1.14). `T.pdl_sync` needs sm90 or newer. Not compiled or run here. |
| Engram FP8 row gather (Triton) | `embedding_cuda.py:10-50` | Yes | Portable. |
| Engram NCCL owner lookup | `embedding.py:13-142` | Yes | Portable. |
| Vision tower (torch SDPA) | `vision.py:78-80` | Yes | None. |
| cuTile (`cuda-tile 1.5.0`) | Only a FlashInfer dependency (`uv.lock:765-773, 990-998`); not imported anywhere under `deepseek_v41/` | n/a | None. |
| Shared runtime (RMSNorm, sampling/scoring CuTe DSL) | `resin/backend/layers.py:56` (Quack on SM90+); `resin/backend/cuda/_scoring_cutedsl.py:812-819` (handles major 9) | Yes | GPT-OSS on H100 exercises these. |

### 2.7 Blackwell features to replace, by kind

- **tcgen05 / UMMA / TMEM.** Every DeepGEMM `sm100_*` kernel the runner calls uses them: fp8_fp4 GEMM, mega-MoE, mega-gate, mega-mHC, both MQA logits kernels. Per-file reference counts are 42-79 (see 2.2 and 2.5). The FlashMLA V4.1 fused kernels and FlashInfer TRT-LLM-gen MoE use them too. On Hopper they become WGMMA with register accumulators and producer/consumer warpgroups.
- **Block-scaled MMA (MXFP4/MXFP8, `kind::mxf8f6f4`):** used by the FP8 x FP4 GEMM, mega-MoE and FP4 indexer logits. Hopper has neither FP4 tensor cores nor hardware block scales. FP4 operands must be dequantized to FP8 or BF16 in shared memory or registers. Block-32 scales mean a promotion every 32 K (one FP8 WGMMA k-step), or folding the scale before the MMA (FlashInfer's "Humming" pre-MMA E8M0 mode).
- **UE8M0 scales** are only a storage format. On sm90, convert them to FP32 exactly, at load time for weights or in the epilogue for activations.
- **NVFP4-style compressed KV** (e2m1 with an E4M3 scale per 16): it has to be dequantized in software inside an sm90 attention kernel (kar K1), or replaced by an FP8 format.

---

## 3. Memory budget on 8x H100 80GB

Assumptions:
- Usable HBM is 81,559 MiB = 85.52 GB.
- CUDA context, NCCL and library handles take ~1.5 GB per GPU (estimate).
- Config is the fixture `config.json`/`inference.json`: dim 5120, 40 layers plus 3 DSpark layers, 384 routed experts (DSpark 128), intermediate 2304, top-6.
- The per-component arithmetic is in two temporary scripts that may be cleaned up: `/tmp/claude-1000/-home-gaurav-Work-Compilers-sglang-serving/ff49bdd5-f607-4d2d-80f2-2ee88c5ba5d1/scratchpad/budget.py` and `/tmp/claude-1000/-home-gaurav-Work-Compilers-sglang-serving/ff49bdd5-f607-4d2d-80f2-2ee88c5ba5d1/scratchpad/kv.py`.

### 3.1 Weights per GPU (non-Engram)

Experts are never replicated: EP x expert_TP always spans the whole world (`third_party/resin/crates/resin-core/src/parallelism.rs`, `expert_tp()`). Attention and all dense weights are replicated on every rank, because MLA with one KV head requires `attn_tp=1` (`cuda.py:171-172`, `model.py:287-288`).

| Component | GB/GPU (EP8 or EP4 x ETP2) | Basis |
| --- | --- | --- |
| Routed experts, FP4 + UE8M0/32 | 37.00 | 384 experts x 18.80 MB (w1,w3 2x2304x5120 and w2 5120x2304 at 0.53125 B/param) x 40 layers / 8, plus DSpark 128 x 3 / 8 (`experts.py:122-178`) |
| Attention, 43 layers, FP8 | 5.45 | Q-A 5120x1280, KV 5120x512, Q-B 1280x32768, O-A 4096x8192, O-B 8192x5120 (`model.py:297-316`) |
| Shared experts, 43 layers, FP8 | 1.52 | `linear.py:214-219` |
| Embedding + vocab head, BF16 | 2.65 | 129280x5120 each. The head is FP32 in the checkpoint (`primitives.py:146-147`) and converted to BF16 (`linear.py:196-211`); peak at load is 2.65 GB FP32 plus the copy |
| Vision tower + aligner, BF16 | 0.97 | `vision.py:46-141` |
| Engram `wkv` x 2, FP8 | 0.31 | 6144 -> 25600 (`engram.py:239-242`) |
| Gates, HC, compressor, indexer, DSpark extras | 0.63 | |
| Merged-projection copies kept beside originals (estimate) | ~0.4 | `attention.py:205` concatenates Q-A+KV while `attn.wkv` stays for DSpark stores |
| **Total** | **~48.9 GB (45.6 GiB)** | |

Other meshes the runner supports (`cuda.py:80-82`):
- **EP2 x ETP4:** routed experts are 41.1 GB per GPU. The 18 aligned 128-units split 5/5/4/4, per `resin/backend/cuda/parallel.py:67-89`.
- **EP1 x ETP8:** 49.3 GB per GPU (split 3/18).
- **Best choices:** EP8 or EP4 x ETP2.
- **CP and attention replication** do not change weights, but they replicate KV (README line 82, "retaining replicated KV"). Unique KV capacity therefore divides by `cp x replication`. ADP8 maximizes aggregate KV; CP only buys prefill latency.
- **The DeepGEMM backend's ADP=EP=world_size mesh** (`cuda.py:113-125`) is moot on sm90.

Parameter check: non-Engram parameters come to ~566 B (557.2 B routed, including 13.6 B DSpark; ~0.5 B vision). Adding 196.6 B of Engram gives 763 B. The brief's "552 B backbone" matches this total once the DSpark experts and vision are excluded.

### 3.2 Engram placement

- **Tables:** 384,006,168 + 384,016,682 rows x (256 B FP8 + 8 B UE8M0) = **202.8 GB** (196.6 B params) (`engram.py:175-197`; fixture `engram_num_embeddings`).
- **Row-sharded on GPU** (current, `engram.py:184-195`; loader `weights.py:96-110`): **25.3 GB per GPU.** The NCCL owner lookup buffers on top are 8 x capacity x 24 x 256 x 2 B per Engram layer (`embedding.py:111-125`): ~0.2 GB per layer at a 2048-token chunk.
- **Host-resident:** 0 GB on the GPU. It needs 202.8 GB of pinned host RAM for one shared copy per node, or 406 GB for one copy per NUMA socket.

### 3.3 KV pool geometry (from `cache.py`)

**Slab geometry** (`cache.py:51-99`):
- Per 128-token page, the groups are:
  - WINDOW: 43 layers x 128 x 528 B = 2.906 MB.
  - COMPRESSED: shared C2 KV for layers 2, 8 and 14 plus C1 for layer 20, with index keys: 113,920 B, i.e. 890 B/token logical.
  - COMPRESSOR state (3 C2 sources x 128 x 4 KB): 1.57 MB.
  - TOKENS: 1 KB.
- Packings are 1/16/1/2048 and the alignment is 1,622,016 B, so **one parent slab = 3,244,032 B.**
- Compressed pages use 16 x 113,920 = 56% of a slab. **The effective long-context cost is 1,584 B/token.**
- With a Hopper FP8 index cache (132 B/row) a compressed page is 134,400 B. It still packs 16 per slab, so the FP8 indexer costs **no extra** memory under this geometry.

**Per-request fixed reservation.** The WINDOW and COMPRESSOR groups are sliding-window ring buffers (`third_party/resin/crates/resin-core/src/resources/paged_kv.rs:1426-1427`, `logical % page_count`), sized to hold one full prefill chunk of writes (`cache.py:94, 136, 142`; `third_party/resin/crates/resin-core/src/resources/kv.rs:150-171`):

| Prefill chunk P | Window slabs | Compressor slabs | Fixed per request (L >= P+128) |
| --- | --- | --- | --- |
| 1024 | 10 | 9 | 61.6 MB |
| 2048 | 18 | 17 | 113.5 MB |
| 4096 | 34 | 33 | 217.4 MB |
| 8192 (runner default, `cuda.py:100`) | 66 | 65 | 425.0 MB |

Each request also needs ceil(L/2048) compressed slabs.

### 3.4 Indexer and workspace buffers

These are transient but peak. They are allocated **after** `plan_cache_capacity` (`cuda.py:269-298` runs before the prefill graphs at `cuda.py:308-320`), so they must fit inside the `1 - gpu_memory_utilization` margin. The planner reads `mem_get_info` with no `empty_cache()` first, so allocator-cached temporaries left over from weight preparation also count as used.

| Buffer | Formula | 128K max len, P=2048 | 1M max len, P=2048 |
| --- | --- | --- | --- |
| Indexer logits, C2 layers (all P rows) | P x (max_len/2) x **4 B on sm90** (FP32; BF16 on sm100) (`indexer.py:179-191`, `model.py:224`) | 0.54 GB | 4.3 GB (8.6 GB at P=4096, which matches vLLM's "8 GiB at 4096" note, `vllm/h100-fp4-mtp/agentic.yaml:36-38`) |
| Indexer logits, decode/verify (C1 layer 20) | B(K+1) x max_len x 4 B | 0.27 GB (B=128, K=3) | 2.1 GB (B=128) |
| Prefill BF16 KV gather (all owners kept for the forward) | (3 x max_len/2 + max_len) x 1 KB (`attention.py:66-81`) | 0.34 GB | 2.7 GB |
| EP transport workspace | 8 x P x (10,288 + 20,480) B (`resin/backend/cuda/expert_parallel.py:57-62`) | 0.5 GB | 0.5 GB |
| Verify logits | B(K+1) x 129,280 x 4 B | 0.27 GB (B=128) | 0.27 GB |
| MoE (cutlass W4A16) workspace, activations, graph pools | not derivable from code; FlashInfer warns its workspace "can reach 10-20 GiB at large batch" (`core.py`, `cutlass_fused_moe` docstring) | ~3 GB placeholder, **measure** | ~3 GB placeholder |
| **Reserve to plan for** | | **~4.5-5 GB** | **~10-11 GB** |

### 3.5 Does it fit, and how much KV is left

These are KV-only limits per GPU under ADP8 x EP8 with K=3. They are also capped by `max_batch_size` and the graph shapes.

| Engram | Max len | P | Free after weights | Reserve | KV pool | Slabs | Requests @ 8K / 32K / 128K / 1M |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Host | 128K | 1024 | 35.1 GB | 4.1 | 31.0 GB | 9,543 | 414 / 272 / 114 / - |
| Host | 128K | 2048 | 35.1 | 4.6 | 30.4 | 9,382 | 240 / 183 / 94 / - |
| Host | 1M | 1024 | 35.1 | 8.3 | 26.7 | 8,240 | 358 / 235 / 99 / 15 |
| Host | 1M | 2048 | 35.1 | 10.7 | 24.3 | 7,500 | 192 / 147 / 75 / 13 |
| Host | 1M | 4096 | 35.1 | 15.5 | 19.5 | 6,021 | 84 / 72 / 45 / 10 |
| GPU | 128K | 1024 | 9.7 | 4.3 | 5.4 | 1,670 | 72 / 47 / 20 / - |
| GPU | 128K | 2048 | 9.7 | 5.0 | 4.7 | 1,447 | 37 / 28 / 14 / - |
| GPU | 1M | 1024 | 9.7 | 8.5 | 1.2 | 366 | 15 / 10 / 4 / 0 |
| GPU | 1M | 2048 | 9.7 | 11.2 | <0 | - | does not fit |

**Conclusions:**
- **Engram:** GPU-resident Engram technically fits at <=128K with a tiny batch, but leaves no headroom; the vLLM and SGLang H100 recipes offload it for this reason. **Put Engram on the host.** The backbone then fits GPU-resident with ~24-31 GB of KV per GPU.
- **Prefill chunk:** keep it at 1024-2048. The runner default of 8192 costs 425 MB of ring reservation per request plus a large indexer buffer.
- **Capacity levers in Resin itself (mechanical):**
  - **Shrink the rings after prefill:** shrink the WINDOW/COMPRESSOR rings to read-window plus (K+1) once a request's prefill finishes. That would take the fixed reservation from 35 slabs to ~4 at P=2048, which matters most for many short requests. It is a Rust KV-manager change.
  - **Re-pack the compressed group:** at 56% slab use, re-packing could raise long-context capacity by up to ~1.7x. The 1,622,016-B alignment comes from FlashMLA sm100's TMA constraint (`cache.py:73-80`), which an sm90 kernel may not share.

---

## 4. Host-resident Engram inside Resin

### 4.1 Where the hooks are

| Step | Location | What changes |
| --- | --- | --- |
| Construction and transport choice | `model.py:736-762`. The `ShardedEmbeddingLookup` NCCL transport is chosen when `device_domain.size > 1` (lines 745-752). | Add a `HostEngramLookup` with the same `prefetch(requests) -> hooks` interface. |
| Storage | `engram.py:175-197`. `ParallelEngramEmbedding` allocates row-sharded `nn.Parameter`s on the GPU because the model is built under `torch.device(cuda)` (`cuda.py:431`). | Create the parameters on meta/CPU. Map one shared host buffer: memfd or hugetlbfs, then `mmap` and `cudaHostRegister`, giving a UVA pointer. Every rank sees the full table (start=0, stop=rows), so no owner masking or collectives are needed. |
| Loader | `weights.py:96-110` slices `.engram.embed.` rows per rank and pads the last shard. | Stream full tables into the shared host mapping once per node, from one loader rank; the others only map it. Optionally interleave the 8 scale bytes into each 256-B row (264 B, padded to 272 or 288) so each row is one contiguous PCIe read. |
| Gather kernel | `engram.py:204-222` (`local`) calls the Triton `_lookup` (`embedding_cuda.py:10-50`), which reads separate weight and scale arrays. | Point it at UVA addresses. Sort or dedupe row ids per step. Both vLLM (`vllm/models/deepseek_v41/common/engram.py:513-606`, a `SORTED` UVA path) and SGLang (`sglang/srt/layers/engram.py:656-667`) sort because, without ATS, random rows of a table far larger than the GPU's translation reach miss on almost every row. Use 2 MB (THP) or hugetlb pages. |
| Fetch and consume | `EngramRuntime.fetch` (`engram.py:322-362`) issues all tables together. It is called in `Transformer._run` right after hashing (`model.py:878-883`). Layers wait via `embed_hook` (`model.py:938-945`). Idle ranks go through `model.py:837-845`. | Unchanged interface. With no NCCL inside the lookup, keep `overlap=True`. The mega-MoE reason for disabling overlap (`model.py:789-793`) does not apply on sm90. |
| Graph capture | `embedding.py:64-78` requires warm-up of its side stream and events before capture. | UVA reads are ordinary loads, so they are capturable. Warm-up rules stay the same. |
| Capacity plan | `cuda.py:269-298` | The host table no longer counts against HBM; this frees 25.3 GB per GPU. |
| Hashing | `NgramHash.forward` (`engram.py:151-172`) uses the TOKENS cache group. | Unchanged; it runs on the GPU. |

A scheduler-side CPU gather plus H2D copy, as SGLang's `EngramRowStager` does (`sglang/srt/layers/engram_staging.py:1-7, 78-80`), can only cover prefill. In DSpark decode, the verify tokens include drafts produced inside the same CUDA graph (`cuda.py:808-823`), so the host cannot know their hashes in advance. Decode therefore needs the in-graph UVA gather.

### 4.2 Lookup volume implied by the code and config

**Rows per token per Engram layer:** `hash_columns = (engram_max_ngram_size - 1) x engram_n_heads = 3 x 8 = 24` (`engram.py:238`). Each row is 256 B FP8 + 8 B UE8M0 = 264 B. There are 2 Engram layers, ids 1 and 14 (fixture config).

| Quantity | Value |
| --- | --- |
| Bytes read per token (raw) | 2 x 24 x 264 = **12,672 B** (~14-15 KB at 32/64-B access granularity with separate scale reads) |
| BF16 written to HBM per token | 2 x 24 x 256 x 2 = 24,576 B |
| Decode step per GPU (DSpark verify, K+1 tokens per request; drafts skip Engram because only target layers carry it, `model.py:753-755, 1087-1118`) | B x (K+1) x 12,672 B. K=3: B=32 gives 1.6 MB, B=64 gives 3.2 MB, B=128 gives 6.5 MB, B=256 gives 13 MB, spread over B x (K+1) x 48 random rows |
| Prefill, per token | 12,672 B. A chunk of 2048 is 26 MB; 4096 is 52 MB. Engram layers sit before the replay boundary, so every prefill token is looked up (`cuda.py:405-411`; README lines 87-89) |
| Time at 10-50 GB/s effective UVA (PCIe Gen5 x16; random-row rate on H100 **not measured**) | B=128, K=3 step: 0.13-0.65 ms. A 2048-token prefill chunk: 0.5-2.6 ms |

**Overlap:** layer 14's fetch overlaps 13 layers of compute. Layer 1's is mostly exposed, roughly half the bytes.

**Topology caveat (not verified):** on HGX H100 boards, GPU pairs may share a PCIe switch uplink, which would halve per-GPU host bandwidth.

---

## 5. Recommended port order and effort

"M" means mechanical (plumbing, adapters, reuse of an existing kernel). "K" means real kernel work, which is what kar would take on. Effort is in engineer-weeks, as a rough estimate.

### Phase 0: build and gates (M, ~1 week)
1. Arch gate, sm90 deploy preset and sm90 GPU test variants (2.1).
2. Build DeepSelect with `sm_90a`. Package FlashMLA `15f13e5`'s sm90 sources (`csrc/sm90/**`) as a separate extension, or vendor them into Resin. DeepGEMM `1fc9c669` and TileKernels 1.0 need no source change.

### Phase 1: functional H100 path (mostly M, ~6-9 weeks; items 3-7 can run in parallel)
3. **Host-resident Engram** (section 4). M, 1.5-2.5 wk. Do this first; without it there is no useful KV pool.
4. **Experts:** a W4A16 `cutlass_fused_moe` adapter cloned from `gpt_oss/flashinfer.py`, with the DeepSeek SwiGLU constants, no bias, top-6/top-3 and the gate/up order check. Keep FP32 partials through EP combine, as the GPT-OSS adapter does. M, 1-1.5 wk.
5. **Dense FP8 projections:** keep the unprepared `Linear` (TileLang block-32) on sm90. O-A uses a BF16-dequantized `wo_a` through DeepGEMM sm90 `einsum`. Drop the FlashMLA permutes. M, ~1 wk. Slow; replaced by K3.
6. **Indexer:**
   - FP8 index-K cache (`FP8_FLOAT32_SF_INDEX_KV_FORMAT`).
   - FP8 index Q with scale folded into FP32 weights.
   - DeepGEMM sm90 FP8 paged/non-paged MQA logits through a non-varlen adapter, plus the `block_kv=64` handling.
   - CED as dense logits plus candidate mask.
   - BF16 cast for `candidate_block_max`, and DeepSelect sm90.
   - Validate top-512 overlap against B300 or the CPU reference.
   - M, 1.5-2 wk.
7. **Attention:**
   - Prefill on FlashMLA `15f13e5` `flash_mla_sparse_fwd` (BF16 KV), with TileLang pre/post RoPE and the FP8 block-32 cast. M, 1-1.5 wk.
   - Decode, choose one:
     - (a) MODEL1-format caches plus `15f13e5`'s sm90 decode. M, 1.5-2 wk. Costs ~2x compressed-KV bytes.
     - (b) A BF16 gather of selected rows into the prefill kernel. Only viable for small batches.
8. **Memory settings:**
   - Prefill chunk <= 2048 and `gpu_memory_utilization` ~0.90-0.93.
   - `torch.cuda.empty_cache()` before `plan_cache_capacity`.
   - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, as both InferenceX H100 recipes set.
   - M, days.

### Phase 2: performance, the kar list (K)
| # | Kernel | Starting point | Effort |
| --- | --- | --- | --- |
| K1 | sm90 sparse MLA decode on the **native V4.1 cache**: 528-B FP8/UE8M0-32 SWA plus 288-B FP4/E4M3-16 compressed, H64, D=512, top-512 plus SWA window, attn_sink, split-KV with combine, fused Q-RoPE, inverse O-RoPE and FP8 block-32 output. Restores 288-B compressed KV and is the main decode lever. | FlashMLA `15f13e5` `csrc/sm90/decode/sparse_fp8` (MODEL1 h64); replace the dequant stage and add an FP4 producer | 3-5 wk |
| K2 | sm90 paged MQA logits for **FP4 index K** (68 B, UE8M0-32) with in-kernel e2m1 to e4m3 conversion and per-32 promotion, BF16 logits and the varlen ABI; **plus the CED sparse-candidate variant** | DeepGEMM `sm90_fp8_paged_mqa_logits.cuh`; sm100 `sm100_sparse_mqa_logits.cuh` for the semantics | 2-4 wk |
| K3 | sm90 **block-32 FP8 GEMM** for dense projections, and a batched O-A variant with an FP8 block-32 output epilogue | sgl-project DeepGEMM `sm90_fp8_gemm_1d2d.cuh` (`SF_GRAN=32`) | 1.5-3 wk (part M) |
| K4 | Hopper **MoE**: MXFP4 x MXFP8 (per-32 activation scale) grouped GEMM for prefill throughput; later a fused EP dispatch, GEMM and combine (an sm90 "mega-MoE") | FlashInfer SM90 mixed-input CUTLASS (`binding.cu:182-221`); sgl `sm90_fp8_mega_moe.cuh` for structure | 3-6 wk |
| K5 | Fused HC transition (post-mix, 16-split prenorm GEMM, Sinkhorn, RMSNorm, FP8 cast) for sm90 | TileKernels mHC kernels plus the `mega_mhc` semantics (`hc.py:176-228`) | 1-2 wk |
| K6 | Engram UVA gather tuning: sorted and deduped rows, interleaved scales, huge pages | vLLM/SGLang lookup kernels | ~1 wk |
| K7 (optional) | Sparse prefill reading FP8/FP4 paged KV directly, with no BF16 gather | K1 plus `15f13e5` prefill | 2-3 wk |

Suggested kar priority: **K1, then K2, then K3, then K4.** That order follows decode criticality and the fact that K1 and K2 also undo Phase-1 memory compromises. K5-K7 come after.

---

## 6. Unverified or estimated items

- No sm90 build or run was attempted. Every "Yes" or "expected" above is from source reading. In particular, these are not validated:
  - DeepSelect sm_90a.
  - TileLang FP4/E8M0 software casts on sm90.
  - FlashMLA `15f13e5` sm90 kernels against V4.1 shapes.
  - FlashInfer W4A16 limits for 48 local experts at top-6.
- Not measured, only estimated or placeholder: CUDA context/NCCL overhead (1.5 GB), MoE workspace and graph pools (~3 GB), and H100 UVA random-read bandwidth.
- The TileKernels pin is mapped to commit `36d9e45` by date only. The PyPI sdist was not downloaded.
- The FlashInfer `trtllm_fp4_block_scale_routed_moe` sm100-only status is inferred from its JIT module name and spec (`fused_moe_trtllm_sm100`). I did not trace the arch flags inside `gen_trtllm_gen_fused_moe_sm100_module`.
- Correction to the brief: the InferenceX SGLang H100 recipe uses `chunked-prefill-size: 4096` (`sglang/h100-fp4-mtp/agentic.yaml:36`). Its comment says a 2048 chunk failed latency coverage (lines 32-34).
- Bandwidth and capacity tables assume ADP8 x EP8 and DSpark K=3. Request counts are KV-only upper bounds.
