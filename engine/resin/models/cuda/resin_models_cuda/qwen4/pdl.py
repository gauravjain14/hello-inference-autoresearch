"""Programmatic dependent launch (PDL) for Qwen4's decode Triton kernels (RESIN_QWEN4_DECODE_PDL).

A kernel launched with ``launch_pdl=True`` may start while the kernel before it on the stream is still running
(after that kernel's ``gdc_launch_dependents``, or its exit). Each such kernel therefore calls ``gdc_wait`` before
its first read of anything an earlier kernel wrote and before its first write; only loads of weights (never written
during a step) may come before the wait. ``PDL_KERNELS`` in each kernel module lists its PDL kernels with the names
they may load before the wait, and tests/test_qwen4_moe_decode.py checks every listed kernel's source against it.
"""

from __future__ import annotations

import os

ENV = "RESIN_QWEN4_DECODE_PDL"
VALUES = ("0", "1")


def decode_pdl() -> bool:
    """Whether Qwen4 decode launches its chained Triton kernels with PDL (unset: off); unknown values are errors."""
    value = os.environ.get(ENV, "0")
    if value not in VALUES:
        raise ValueError(f"{ENV}={value!r}: expected one of {VALUES}")
    return value == "1"


__all__ = ["ENV", "VALUES", "decode_pdl"]
