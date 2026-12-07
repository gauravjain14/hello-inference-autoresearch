# Target: `qwen4-35b-a3b / h200x1 / fp8_tp1_32k`

100% autonomous discovery target for **Qwen4-35B-A3B-FP8** on **1× NVIDIA H200** (`TP1`, FP8, 32K context).

## Pure Autonomous Policy

- No hand-written model-specific kernels or overrides are injected into this target.
- All kernel, speculative-decoding (`r18`: batched `c=8/16` verify), and coupled GDN/conv1d/PLE prefix-cache checkpointing (`r19`) breakthroughs are discovered autonomously by Arc · Neon workers against live H200 gates.
