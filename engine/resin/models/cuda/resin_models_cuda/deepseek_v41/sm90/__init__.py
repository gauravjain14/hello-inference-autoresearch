"""Lane K's purpose-built Hopper (sm_90a) kernels for DeepSeek-V4.1, each the winner of a kar task
(kar/tasks/K* in the lane-k worktree) with the task's kernel_fn signature:

  k1_sparse_mla.kernel_fn(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale)
      sparse MLA attention on native FP8 (528 B) / FP4 (288 B) cache rows, Q-RoPE and inverse RoPE fused, BF16 out.
  k4_moe.kernel_fn(x, idx, w, w13, s13, w2, s2, start)
      routed experts (EP slice of whole experts, or expert-TP slices of all experts), MXFP4 x MXFP8, fp32 partials.
  k3_fp8_gemm.Fp8Block32Gemm(weight, scale)(x)
      block-32 FP8 projections, dense and the grouped O-A, BF16 out: one launch with the activation cast fused for
      decode-sized calls, exact BF16 copies and DeepGEMM's bf16_gemm_nt (cuBLASLt) for prefill-sized ones.

Ports of other engines' kernels, selected by flags and kept as baselines: vllm_sparse_prefill (vLLM's prefill
attention) and sgl_block32_gemm (sgl-project DeepGEMM's block-32 GEMM).

Every kernel executes griddepcontrol.wait / launch_dependents (programmatic dependent launch); they are no-ops unless
the launch carries the PDL attribute (lane M's switch).
"""
