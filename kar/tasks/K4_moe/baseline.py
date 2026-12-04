"""Baseline: the reference itself (fp32 torch, one expert at a time). The stand-in this kernel replaces (FlashInfer
0.7.1 SM90 CUTLASS W4A16 MXFP4 fused MoE after an MXFP8 fake-quant of the input; its SwiGLU intermediate stays BF16,
2.7e-2 rel. L2 from this reference) needs the engine image; it is timed there on these inputs (DESCRIPTION.md)."""
from reference import reference as kernel_fn  # noqa: F401
