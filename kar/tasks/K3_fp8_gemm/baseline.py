"""Baseline: the reference itself (fp32 torch: RMSNorm, block-32 fake quantization, weight dequantization to fp32 on
every call, fp32 bmm). The Hopper stand-in this kernel replaces (quack RMSNorm, then the checkpoint's TileLang
act_quant + block-32 fp8_gemm; act_quant + BF16 bmm on the BF16-dequantized wo_a for O-A) needs the engine image;
it is timed there on these same inputs (kar/bench/standins_k3.py, kar/engine_bench.py)."""
from reference import reference as kernel_fn  # noqa: F401
