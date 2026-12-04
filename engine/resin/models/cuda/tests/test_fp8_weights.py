"""FP8 weights for BF16 checkpoints (resin_models_cuda/fp8.py), on CPU."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from resin_models_cuda.fp8 import (
    E4M3_MAX,
    Fp8Linear,
    Fp8QuantizationError,
    Fp8Settings,
    calibrate_input_scales,
    dequantize_weight,
    prepare_fp8_modules,
    quantize_weight,
    weight_error,
)


def _weight(rows: int = 256, columns: int = 384, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(rows, columns, generator=generator) * 0.02
    weight[3] *= 40.0  # one loud channel: a per-tensor scale would crush the others
    return weight.to(torch.bfloat16)


@pytest.mark.parametrize("granularity", ["channel", "block"])
def test_round_trip_stays_inside_e4m3_rounding_error(granularity: str) -> None:
    weight = _weight()
    quantized, scale = quantize_weight(weight, granularity=granularity, block=128)

    assert quantized.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.float32
    assert scale.shape == ((256, 1) if granularity == "channel" else (2, 3))
    restored = dequantize_weight(quantized, scale)
    error = (restored - weight.float()).norm() / weight.float().norm()
    assert error < 0.04
    assert quantized.float().abs().max() <= E4M3_MAX


def test_block_scales_cover_a_partial_last_block() -> None:
    weight = _weight(rows=200, columns=130)
    quantized, scale = quantize_weight(weight, granularity="block", block=128)

    assert scale.shape == (2, 2)
    restored = dequantize_weight(quantized, scale)
    assert (restored - weight.float()).norm() / weight.float().norm() < 0.04


def test_emulated_forward_matches_the_bf16_linear() -> None:
    linear = nn.Linear(384, 256, bias=False)
    linear.weight.data = _weight().float()
    hidden = torch.randn(5, 7, 384).to(torch.bfloat16)
    expected = linear.to(torch.bfloat16)(hidden).float()

    module = Fp8Linear.from_linear(linear, Fp8Settings())
    output = module(hidden)

    assert output.shape == (5, 7, 256) and output.dtype == torch.bfloat16
    assert (output.float() - expected).norm() / expected.norm() < 0.06


def test_a_wrong_scale_fails_the_weight_check() -> None:
    linear = nn.Linear(384, 256, bias=False)
    linear.weight.data = _weight().float()
    module = Fp8Linear.from_linear(linear, Fp8Settings())
    assert weight_error(linear.weight, module) < 0.04

    module.weight_scale.copy_(
        module.weight_scale.roll(1, dims=0)
    )  # each scale on its neighbour's channel
    assert weight_error(linear.weight, module) > 0.5


def test_prepare_replaces_linears_skips_the_listed_ones_and_reports() -> None:
    model = nn.Sequential()
    model.add_module("up_proj", nn.Linear(384, 256, bias=False))
    model.add_module("lm_head", nn.Linear(256, 512, bias=False))
    model.add_module(
        "odd", nn.Linear(384, 250, bias=False)
    )  # not a multiple of 16: no FP8 GEMM shape
    model.to(torch.bfloat16)

    report = prepare_fp8_modules(model, Fp8Settings())

    assert isinstance(model.up_proj, Fp8Linear)
    assert isinstance(model.lm_head, nn.Linear) and isinstance(model.odd, nn.Linear)
    assert report["layers"] == 1 and report["label"] == "fp8-channel-dynamic"
    assert dict(report["skipped"]) == {
        "lm_head": "skip list",
        "odd": "shape (250, 384) not a multiple of 16",
    }
    assert report["bytes_after"] < report["bytes_before"]
    assert report["worst_error"][0] == "up_proj" and report["worst_error"][1] < 0.04


def test_prepare_refuses_a_quantizer_that_produces_a_wrong_scale(monkeypatch) -> None:
    import resin_models_cuda.fp8 as fp8

    model = nn.Sequential()
    model.add_module("down_proj", nn.Linear(384, 256, bias=False))
    original = fp8.quantize_weight

    def too_small(
        weight, **kwargs
    ):  # a scale 8x too small: the loud values saturate at 448
        quantized, scale = original(weight, **kwargs)
        scale = scale / 8
        return (weight.float() / scale).clamp(-E4M3_MAX, E4M3_MAX).to(
            torch.float8_e4m3fn
        ), scale

    monkeypatch.setattr(fp8, "quantize_weight", too_small)
    with pytest.raises(Fp8QuantizationError, match="down_proj"):
        prepare_fp8_modules(model, Fp8Settings())


def test_static_activation_scales_come_from_calibration() -> None:
    model = nn.Sequential()
    model.add_module("q_proj", nn.Linear(384, 256, bias=False))
    model.to(torch.bfloat16)
    prepare_fp8_modules(model, Fp8Settings(activations="static"))
    batches = [torch.randn(4, 384).to(torch.bfloat16) * (i + 1) for i in range(3)]

    with pytest.raises(RuntimeError, match="calibrat"):
        model(batches[0])
    scales = calibrate_input_scales(model, lambda: [model(b) for b in batches])

    amax = max(b.float().abs().max().item() for b in batches)
    assert scales == {"q_proj": pytest.approx(amax / E4M3_MAX)}
    assert model.q_proj.input_scale.item() == pytest.approx(amax / E4M3_MAX)
    weight = dequantize_weight(model.q_proj.weight, model.q_proj.weight_scale)
    exact = batches[2].float() @ weight.t()  # the same weight, unrounded activations
    assert (model(batches[2]).float() - exact).norm() / exact.norm() < 0.06


def test_fast_accumulation_is_a_setting_the_module_carries() -> None:
    linear = nn.Linear(384, 256, bias=False)
    assert Fp8Linear.from_linear(linear, Fp8Settings()).fast_accum is True
    exact = Fp8Linear.from_linear(linear, Fp8Settings(fast_accum=False))
    assert exact.fast_accum is False


def test_settings_parse_from_a_runner_argument() -> None:
    assert Fp8Settings.parse(None) is None
    assert Fp8Settings.parse("fp8") == Fp8Settings()
    assert Fp8Settings.parse(
        {"granularity": "block", "skip": ["lm_head"]}
    ) == Fp8Settings(granularity="block", skip=("lm_head",))
    with pytest.raises(ValueError, match="weight_quantization"):
        Fp8Settings.parse("int4")
    with pytest.raises(ValueError, match="granularity"):
        Fp8Settings(granularity="tensor")


def test_a_runner_argument_converts_only_bf16_checkpoints() -> None:
    from resin_models_cuda.fp8 import apply_weight_quantization

    model = nn.Sequential()
    model.add_module("o_proj", nn.Linear(384, 256, bias=False))
    model.to(torch.bfloat16)

    assert apply_weight_quantization(model, None, checkpoint_quantized=False) is None
    assert isinstance(model.o_proj, nn.Linear)  # no argument: the checkpoint's numerics
    with pytest.raises(ValueError, match="already quantized"):
        apply_weight_quantization(model, "fp8", checkpoint_quantized=True)
    report = apply_weight_quantization(model, "fp8", checkpoint_quantized=False)
    assert report["label"] == "fp8-channel-dynamic" and isinstance(
        model.o_proj, Fp8Linear
    )
