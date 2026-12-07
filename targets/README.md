# Arc · Neon Compiled Targets (`targets/`)

Unlike general-purpose serving engines (vLLM, SGLang) that force every model, GPU count, precision,
and context regime through one monolithic runtime with defensive abstractions, **Arc · Neon compiles
a dedicated, self-contained runtime target per `(model, hardware × count, precision_parallelism_ctx)`**.

## Repository Topology

```text
engine/resin/                          # Clean templatized base engine (shared starting template)
targets/
  <model>/
    <gpu>x<count>/
      <precision>_<parallelism>_<ctx>/
        target.json                    # Complete self-contained spec, env, scheduler, KV tier, formal gate
        policy.py                      # Target-local scheduling / KV-tier / memory-budget policy
        README.md                      # Bottlenecks eliminated, verified wins, deletion-safe notes
        [optional engine/kernel overrides owned solely by this target]
```

## Copy-Over-Couple Rule

- **Zero cross-target coupling:** A target directory may specialize or fork any part of Resin
  (scheduler, KV allocator, distributed collectives, fused kernels, CUDA graph capture) for its exact
  `(model, hardware, count, precision, parallelism, max_context)` point without risking regressions on
  any other target.
- **Reuse by copying:** When another target wants a policy, kernel, or distributed collective from an
  existing target, copy it into the new target directory so deleting or evolving one target never
  breaks another. Only genuinely universal, model-agnostic primitives belong in `engine/resin/`.

## Active Compiled Targets

| Target ID | Model | Hardware | Regime | Mode |
| --- | --- | --- | --- | --- |
| `deepseek-v4.1-flash/h200x4/fp8_tp4-ep4_1m` | DeepSeek-V4.1-Flash | `4× H200` | `FP8 · TP4+EP4 · 1M ctx` | `neon-tp4-v14` (Chunk 8K + 100 GiB Replicated TP4 Host-DRAM KV Tier) |
| `qwen4-35b-a3b/h200x1/fp8_tp1_32k` | Qwen4-35B-A3B-FP8 | `1× H200` | `FP8 · TP1 · 32K ctx` | 100% Autonomous Discovery (`r17`–`r19` live) |
