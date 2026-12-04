# Quantization as the owner's choice (lane G10)

Status: built and CPU-tested (Dec 2). Not yet run on a GPU. No existing model's default numerics change.

## What the owner sets

`fidelity.lossy` (default `false`). Lossy mode needs a task eval (`accuracy_eval` or the owner's own `evals`); without
one, the spec is refused. `fidelity.lossy_kl_budget` (nats) is optional.

* Off: any candidate that narrows numerics is rejected, and the reason names the change.
* On: such a candidate is judged on its **benchmark scores**, as every candidate is (docs/fidelity_gate.md). It is also
  rejected if no benchmark was compared against the reference. With a KL budget set, KL k3 above the starting engine's
  plus the budget raises an alert; without one, KL above `fidelity.threshold` does. Neither rejects (the owner's rule,
  Dec 3 2026; before, the budget was required, and going over it rejected). The budget is one total for every lossy change in the run. The `quant` lane is staffed only in this mode.

**What the score catches, and what it may miss.** On a small residual BF16 model (16-class task, 400 rows,
CPU), correct FP8 scored 0.775 against BF16's 0.7775, with KL 0.0045.

| Planted bug (load check bypassed) | Accuracy | KL |
| --- | --- | --- |
| one `down_proj` scale x4 | 0.7625 | 0.54 |
| every scale x448/240 (the E4M3FNUZ max) | 0.767 | 1.12 |
| every scale x8 | 0.760 | 120 |
| each scale on its neighbour's channel | 0.760 | 0.12 |

All four bugs passed the accuracy check of that time (its margin was about 4 points). Under the 0.5-point rule all four
fail: they score 1.05 to 1.75 points lower, and correct FP8 scores 0.25 lower and passes. A bug that moves fewer answers
could still pass on score; the engine's load check (below) and the KL alert are there for that.

## How the gate knows a candidate is lossy (`arc/numerics.py`)

The worker records `numerics = {"weights", "kv_cache"}` from the runner. A candidate is lossy if any entry has
fewer bits than the accepted engine's, or changes to a label the gate cannot read. A gate request from the `quant`
lane is always lossy.

## The engine lever: FP8 weights for BF16 checkpoints (`resin_models_cuda/fp8.py`)

* E4M3 weights with one scale per output channel, or per 128x128 block. Activations are scaled per token at run
  time (no calibration), or with one static scale per layer from `calibrate_input_scales`.
* On CUDA, channel scales run on `torch._scaled_mm` with row-wise scales (the call the engine already uses for
  ModelOpt FP8). On CPU, an emulation applies the same rounding. No block-scaled GEMM is wired on CUDA yet, so
  block mode is refused there.
* **Load check:** every layer's dequantized weight must be within `max_weight_error` (0.05) of its source. A
  correct FP8 layer measures about 0.027. The planted bugs measure 0.11 to 15. A failing layer stops the load, and
  the error names it.
* Defaults kept in BF16: `lm_head`, the vision tower, MTP, and layers whose shapes are not multiples of 16.
* Wiring: Qwen3.5's runner takes `weight_quantization` (default `None`). `deploy/models.py` takes it, and
  `kv_cache_dtype`, per preset or per call, for Qwen3.5 on CUDA only; other families refuse both. A lane sets either
  in `arc_engine.json`.
* KV cache: Qwen3.5 and Gemma 4 already default to an unscaled FP8 KV cache. That stays as it is. Per-head KV scales
  would need the attention kernels to take scales, so they are not built.

## GPU work (needs the lead's approval)

1. **Calibrate the KL budget**: on Qwen/Qwen3.5-9B and Qwen/Qwen3.8-27B (BF16), each on 1x H200, measure BF16,
   correct FP8, and the three planted bugs (one `down_proj` x4, every scale x448/240, every scale on its neighbour's
   channel) with the load check bypassed. Record the gate's KL k3 against the reference, full-vocabulary KL against
   BF16, top-1 agreement and GSM8K. The default budget goes between correct FP8's largest KL and the smallest bug's
   KL, with the numbers recorded here. `infra/launcher/fp8_calibrate.py` measures the KL half for any Hugging Face
   checkpoint, on CPU or CUDA, through the engine's own `fp8.py` (`--device cuda` runs `torch._scaled_mm`).
2. **Speed and quality**: the same two models, BF16 against `weight_quantization="fp8"`. Measure decode step time at
   c1 and c32 and the GSM8K delta. Pass means a step-time gain and an accuracy delta inside the gate.
3. Prerequisite: Resin has no CUDA preset for a BF16 Qwen3.5 checkpoint. `qwen38-27b` is NVFP4 on B200; the BF16
   27B preset is MLX only. The arc `resin` job needs one per model, and that is a qualification step the lead should
   assign.
