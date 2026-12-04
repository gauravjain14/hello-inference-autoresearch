# Lane brief: quantization, a lossy lever the owner allowed: $LEVER

Target: phase **$PHASE** in regime **$REGIME** (gap $GAP ms). $QUANT

How it is judged (docs/quantization.md): the worker records the runner's numerics (`weights`, `kv_cache`). Yours
are narrower than the accepted engine's, so the owner's permission is needed, and the gate judges your change on
**task accuracy**: its benchmark scores ($ACC_EVAL and the owner's own evals) against the reference's. KL is reported,
with an alert above the owner's KL budget when one is set. A wrong scale can keep the score, so check your scales
yourself and say how. A change with no benchmark score is rejected. Speed is judged as for every lever.

Levers, in the order to try:
- FP8 weights for a BF16 checkpoint: `"weight_quantization": "fp8"` in `arc_engine.json`, or a dict of settings
  (`granularity`: channel | block, `activations`: dynamic | static, `skip`: module-name parts kept in BF16,
  `max_weight_error`), see `engine/resin/models/cuda/resin_models_cuda/fp8.py`. Channel scales with dynamic
  per-token activations need no calibration and run on `torch._scaled_mm`. Wired for Qwen3.5 on CUDA
  (`deploy/models.py`); to extend it to another family, call `apply_weight_quantization` after the family's
  sharding and before its CUDA graphs.
- KV cache precision: `"kv_cache_dtype": "fp8" | "bfloat16"` in `arc_engine.json`, where the runner takes it.
- What to keep in BF16 (`skip`) and which activation scales to use. Every layer's weight error is checked at load,
  and a wrong scale fails the load.

Never change a checkpoint that is already quantized (its scales are the publisher's), and never change a family's
default numerics in `deploy/models.py` or a runner's defaults: the lever lives in `arc_engine.json`. State in the
commit message which layers are FP8, the scale granularity, and the activation scales. Change, commit, gate.
