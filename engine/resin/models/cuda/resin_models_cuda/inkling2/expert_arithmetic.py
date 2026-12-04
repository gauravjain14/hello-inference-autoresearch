"""Device selection of Inkling 2 packed-expert kernels and arithmetic.

The checkpoint declares NVFP4 W4A4 and MXFP8 W8A8 experts: block-scaled
weights and per-token quantized activations. Two GPU generations run them
differently.

- **Blackwell (SM100 and newer)** multiplies the block-scaled formats natively.
  Activations are quantized as the checkpoint declares. The `triton` backend
  uses `tl.dot_scaled`; `cute-dsl` uses SGLang's CuTe NVFP4 GEMM.
- **Hopper (SM90)** has no block-scaled MMA. The `humming` backend runs vLLM's
  Hopper expert GEMMs (`resin_models_cuda.humming_moe`), which widen each
  weight tile in registers. Activations stay BF16 (W4A16, W8A16): this is how
  vLLM runs Inkling 2 on Hopper, the fidelity reference there.

Selection depends only on compute capability and the requested backend, never
on the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Backend = Literal["triton", "cute-dsl", "humming"]
Activations = Literal["quantized", "bf16"]
BACKENDS: tuple[Backend, ...] = ("triton", "cute-dsl", "humming")


@dataclass(frozen=True)
class ExpertArithmetic:
    """The kernels and activation format one device runs packed experts with."""

    backend: Backend
    # "quantized": the checkpoint's NVFP4/MXFP8 activations; "bf16": W4A16/W8A16.
    activations: Activations


def select_arithmetic(
    capability: tuple[int, int], backend: Backend
) -> ExpertArithmetic:
    """The packed-expert arithmetic of a device and requested backend.

    The Blackwell backends quantize activations as the checkpoint declares;
    Humming keeps them BF16. Any other device and backend pair is refused.
    """
    if backend not in BACKENDS:
        raise ValueError(f"unsupported Inkling 2 expert backend: {backend}")
    major, minor = capability
    if major >= 10 and backend != "humming":
        return ExpertArithmetic(backend, "quantized")
    if major == 9 and backend == "humming":
        return ExpertArithmetic(backend, "bf16")
    if major < 9:
        raise ValueError(
            "Inkling 2 packed experts require Hopper (SM90) or Blackwell (SM100+), "
            f"got compute capability {major}.{minor}"
        )
    supported = "humming" if major == 9 else "triton or cute-dsl"
    raise ValueError(
        f"the {backend} Inkling 2 expert backend does not run on compute "
        f"capability {major}.{minor}; use {supported}"
    )


def resolve_backend(capability: tuple[int, int], requested: Backend) -> Backend:
    """The requested backend when the device runs it, else the device's own.

    A preset written for one GPU generation (for example `cute-dsl` on B300)
    then runs on another: Hopper resolves to `humming`, Blackwell to `triton`.
    """
    try:
        return select_arithmetic(capability, requested).backend
    except ValueError:
        if requested not in BACKENDS:
            raise
    return select_arithmetic(
        capability, "humming" if capability[0] == 9 else "triton"
    ).backend


__all__ = [
    "Activations",
    "BACKENDS",
    "Backend",
    "ExpertArithmetic",
    "resolve_backend",
    "select_arithmetic",
]
