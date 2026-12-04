"""The CUDA FP8 GEMM (``torch._scaled_mm``, row-wise scales) against the emulation."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from resin_models_cuda.fp8 import (
    Fp8Linear,
    Fp8Settings,
    calibrate_input_scales,
    prepare_fp8_modules,
)

# Resin's CUDA runners need Hopper or newer; row-wise _scaled_mm is not reliable below.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="requires a Hopper or newer CUDA device",
)


@pytest.mark.parametrize("activations", ["dynamic", "static"])
def test_cuda_gemm_matches_the_emulation(activations: str) -> None:
    torch.manual_seed(0)
    model = nn.Sequential()
    model.add_module("gate_proj", nn.Linear(1024, 768, bias=False))
    model.to("cuda", torch.bfloat16)
    prepare_fp8_modules(model, Fp8Settings(activations=activations))
    hidden = torch.randn(33, 1024, device="cuda", dtype=torch.bfloat16)
    if activations == "static":
        calibrate_input_scales(model, lambda: model(hidden))
    module = model.gate_proj

    output = module(hidden).float()
    emulated = Fp8Linear(module.weight.cpu(), module.weight_scale.cpu())
    if module.input_scale is not None:
        emulated.input_scale = module.input_scale.cpu()
        emulated.calibrated = True
    expected = emulated(hidden.cpu()).float()

    assert (output.cpu() - expected).norm() / expected.norm() < 1e-2


def test_block_scales_are_refused_on_cuda() -> None:
    model = nn.Sequential(nn.Linear(256, 256, bias=False)).to("cuda", torch.bfloat16)
    with pytest.raises(ValueError, match="block"):
        prepare_fp8_modules(model, Fp8Settings(granularity="block"))
