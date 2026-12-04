# Lane brief: step structure: $LEVER

Target: phase **$PHASE** in regime **$REGIME**: $MEASURED ms measured vs $FLOOR ms floor (gap $GAP ms).
Like lane M: launch gaps and glue are the gap. In order of what the accounting shows:
- PDL (programmatic dependent launch / griddepcontrol) between every dependent kernel of the decode step.
- Full-step CUDA graphs, sampling and drafting included; no eager fallback on the hot path.
- Glue fusion: norm + quant into GEMM prologues, RoPE + KV store, activation into the MoE epilogue, sampling + logprob
  + top-k in one kernel, all-reduce + residual + norm (one-shot / NVLS on symmetric memory) when there is more than
  one GPU.
- A persistent per-layer or per-step megakernel with cross-layer weight prefetch at low concurrency.
Measure what you remove (kernel count and step time at batch 1 and at the workload's concurrency), commit, gate.
Count kernels per step, not only gaps: many tiny kernels can be the cost. Re-measure a stream overlap whenever one of
its kernels changes (two few-CTA kernels can run slower together). Time collectives inside the captured graph, and
compare collective rows only at the same overlap setting.
