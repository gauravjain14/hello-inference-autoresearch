"""Programmatic dependent launch for Inkling's Triton kernels (RESIN_INKLING_PDL=1).

Each entry kernel calls _gdc_wait() before it touches memory (the previous kernel's outputs) and
_gdc_launch_dependents() after its last statement; launched with launch_pdl=True, the next kernel's launch overlaps this
one's tail (and under CUDA-graph capture the edge is programmatic). Without the launch attribute both intrinsics are
no-ops, so the arithmetic is the same either way. The pattern of deepseek_v41/lane_m.py.
"""
from __future__ import annotations

import os

import triton

try:
    from triton.language.extra.cuda import gdc_launch_dependents as _gdc_launch_dependents
    from triton.language.extra.cuda import gdc_wait as _gdc_wait

    HAS_GDC = True
except Exception:  # noqa: BLE001
    HAS_GDC = False

    @triton.jit
    def _gdc_wait():
        pass

    @triton.jit
    def _gdc_launch_dependents():
        pass


PDL = "RESIN_INKLING_PDL"


def pdl_launch() -> dict:
    """The launch keyword for an Inkling Triton kernel: launch_pdl when RESIN_INKLING_PDL=1 (and Triton has it)."""
    return {"launch_pdl": True} if HAS_GDC and os.environ.get(PDL) == "1" else {}
