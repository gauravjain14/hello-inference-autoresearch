"""FP8 (E4M3) weights for BF16 checkpoints: quantize at load, check every layer, run.

This is lossy. A deployment opts in per run (the Qwen3.5 runner's
``weight_quantization``); nothing here runs by default. Each weight gets one scale per
output channel, or one per ``block x block`` tile. Activations get one scale per token
at run time (no calibration needed), or one static scale per layer measured offline
with ``calibrate_input_scales``.

On CUDA, channel scales run on ``torch._scaled_mm`` with row-wise scales, the GEMM
that ModelOpt FP8 projections already use (``qwen3_5/quantization.py``). Elsewhere,
and for block scales, an emulation dequantizes the weight and applies the same
activation rounding. That emulation is how the CPU tests check numerics. No
block-scaled GEMM is wired on CUDA yet, so ``prepare_fp8_modules`` refuses block
scales there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448
_MIN_SCALE = 1e-12  # an all-zero channel still dequantizes to zero
_GEMM_ALIGNMENT = 16  # FP8 GEMMs need both feature counts to be multiples of this
_GRANULARITIES = ("channel", "block")
_ACTIVATIONS = ("dynamic", "static")


class Fp8QuantizationError(ValueError):
    """A layer's dequantized FP8 weight is farther from its source than allowed."""


@dataclass(frozen=True)
class Fp8Settings:
    """How BF16 linears become FP8; every field is a setting, not a constant."""

    granularity: str = (
        "channel"  # one scale per output channel, or per block x block tile
    )
    block: int = 128
    activations: str = (
        "dynamic"  # a scale per token at run time, or one per layer from calibration
    )
    skip: tuple[str, ...] = (
        "lm_head",
        "visual",
        "mtp",
    )  # module-name parts kept in BF16
    # Relative Frobenius error allowed per dequantized weight. E4M3 rounding alone
    # gives about 0.025; a scale on the wrong channel or a saturating scale gives far
    # more.
    max_weight_error: float = 0.05
    # _scaled_mm's fast accumulation (the engine's ModelOpt FP8 path uses it); turn it
    # off to measure what it costs in KL.
    fast_accum: bool = True

    def __post_init__(self) -> None:
        if self.granularity not in _GRANULARITIES:
            raise ValueError(
                f"granularity must be one of {_GRANULARITIES}, got {self.granularity!r}"
            )
        if self.activations not in _ACTIVATIONS:
            raise ValueError(
                f"activations must be one of {_ACTIVATIONS}, got {self.activations!r}"
            )
        if type(self.block) is not int or self.block <= 0:
            raise ValueError("block must be a positive integer")
        if not 0.0 < self.max_weight_error < 1.0:
            raise ValueError("max_weight_error must be between zero and one")
        object.__setattr__(self, "skip", tuple(self.skip))

    @property
    def label(self) -> str:
        """The numerics label a runner reports (``fp8-channel-dynamic``)."""
        return f"fp8-{self.granularity}-{self.activations}"

    @classmethod
    def parse(cls, value: Any) -> Fp8Settings | None:
        """A runner argument: None (keep the checkpoint's numerics), "fp8" (the
        defaults), or a dict of settings."""
        if value is None or isinstance(value, cls):
            return value
        if value == "fp8":
            return cls()
        if isinstance(value, dict):
            return cls(**value)
        raise ValueError(
            f"weight_quantization must be None, 'fp8' or FP8 settings, got {value!r}"
        )


def quantize_weight(
    weight: Tensor, *, granularity: str = "channel", block: int = 128
) -> tuple[Tensor, Tensor]:
    """E4M3 values and FP32 scales from each channel's (or tile's) absolute maximum."""
    source = weight.detach().float()
    if granularity == "channel":
        scale = (source.abs().amax(dim=1, keepdim=True) / E4M3_MAX).clamp(
            min=_MIN_SCALE
        )
        quantized = (source / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        return quantized, scale
    if granularity != "block":
        raise ValueError(
            f"granularity must be one of {_GRANULARITIES}, got {granularity!r}"
        )
    rows, columns = source.shape
    tile_rows, tile_columns = -(-rows // block), -(-columns // block)
    padded = F.pad(
        source, (0, tile_columns * block - columns, 0, tile_rows * block - rows)
    )
    tiles = padded.view(tile_rows, block, tile_columns, block)
    scale = (tiles.abs().amax(dim=(1, 3)) / E4M3_MAX).clamp(min=_MIN_SCALE)
    quantized = (
        (tiles / scale[:, None, :, None])
        .clamp(-E4M3_MAX, E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return quantized.view(tile_rows * block, tile_columns * block)[
        :rows, :columns
    ].contiguous(), scale


def dequantize_weight(quantized: Tensor, scale: Tensor, block: int = 128) -> Tensor:
    """FP32 weight from E4M3 values and channel scales ``[rows, 1]`` or tile scales
    ``[rows/block, columns/block]``."""
    rows, columns = quantized.shape
    if scale.shape == (rows, 1):
        return quantized.float() * scale
    expanded = scale.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
    return quantized.float() * expanded[:rows, :columns]


def _quantize_activations(
    matrix: Tensor, scale: Tensor | None
) -> tuple[Tensor, Tensor]:
    """E4M3 activations and their ``[tokens, 1]`` scales: per token, or one static
    scale for all."""
    if scale is None:
        scale = (matrix.abs().amax(dim=1, keepdim=True).float() / E4M3_MAX).clamp(
            min=_MIN_SCALE
        )
    else:
        scale = scale.reshape(1, 1).expand(matrix.shape[0], 1).contiguous()
    quantized = (
        (matrix.float() / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    )
    return quantized, scale


class Fp8Linear(nn.Module):
    """W8A8 linear over E4M3 weights with channel or block scales."""

    weight: Tensor
    weight_scale: Tensor
    input_scale: Tensor | None
    bias: Tensor | None

    def __init__(
        self,
        weight: Tensor,
        weight_scale: Tensor,
        bias: Tensor | None = None,
        *,
        block: int = 128,
        static: bool = False,
        fast_accum: bool = True,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.block = block
        self.fast_accum = fast_accum
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("bias", bias)
        self.register_buffer(
            "input_scale",
            torch.ones((), dtype=torch.float32, device=weight.device)
            if static
            else None,
        )
        self.calibrated = not static
        self.calibrating = False

    @classmethod
    def from_linear(cls, linear: nn.Linear, settings: Fp8Settings) -> Fp8Linear:
        quantized, scale = quantize_weight(
            linear.weight, granularity=settings.granularity, block=settings.block
        )
        bias = None if linear.bias is None else linear.bias.detach()
        return cls(
            quantized,
            scale,
            bias,
            block=settings.block,
            static=settings.activations == "static",
            fast_accum=settings.fast_accum,
        )

    @property
    def channelwise(self) -> bool:
        return self.weight_scale.shape == (self.out_features, 1)

    def forward(self, hidden: Tensor) -> Tensor:
        static = self.input_scale is not None and not self.calibrating
        if static and not self.calibrated:
            raise RuntimeError(
                "static FP8 activation scales need calibrate_input_scales first"
            )
        matrix = hidden.reshape(-1, self.in_features)
        quantized, scale = _quantize_activations(
            matrix, self.input_scale if static else None
        )
        if matrix.is_cuda and self.channelwise:
            if hidden.dtype != torch.bfloat16:
                raise TypeError("FP8 linears on CUDA take BF16 activations")
            output = torch._scaled_mm(
                quantized,
                self.weight.t(),
                scale_a=scale,
                scale_b=self.weight_scale.view(1, -1),
                out_dtype=torch.bfloat16,
                use_fast_accum=self.fast_accum,
            )
        else:  # the same rounding, dequantized: the CPU path and the CUDA reference
            weight = dequantize_weight(self.weight, self.weight_scale, self.block)
            output = ((quantized.float() * scale) @ weight.t()).to(hidden.dtype)
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output.view(*hidden.shape[:-1], self.out_features)


def weight_error(original: Tensor, module: Fp8Linear) -> float:
    """Relative Frobenius error of the module's dequantized weight vs the source."""
    source = original.detach().float()
    restored = dequantize_weight(module.weight, module.weight_scale, module.block)
    return float((restored - source).norm() / source.norm().clamp(min=_MIN_SCALE))


def _skipped(name: str, skip: tuple[str, ...]) -> bool:
    return any(part.startswith(prefix) for part in name.split(".") for prefix in skip)


def _replace(model: nn.Module, name: str, module: nn.Module) -> None:
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, module)


def prepare_fp8_modules(model: nn.Module, settings: Fp8Settings) -> dict[str, Any]:
    """Replace each plain ``nn.Linear`` with an ``Fp8Linear``, checking every layer's
    error; returns a report.

    Run it after tensor-parallel sharding, so shard code only ever sees BF16 linears.
    Raises
    ``Fp8QuantizationError`` naming each layer outside ``settings.max_weight_error``.
    """
    report: dict[str, Any] = {
        "label": settings.label,
        "layers": 0,
        "skipped": [],
        "bytes_before": 0,
        "bytes_after": 0,
        "worst_error": None,
    }
    failures = []
    for name, linear in list(model.named_modules()):
        if type(linear) is not nn.Linear:
            continue
        if _skipped(name, settings.skip):
            report["skipped"].append((name, "skip list"))
            continue
        shape = (linear.out_features, linear.in_features)
        if any(size % _GEMM_ALIGNMENT for size in shape):
            report["skipped"].append(
                (name, f"shape {shape} not a multiple of {_GEMM_ALIGNMENT}")
            )
            continue
        if settings.granularity == "block" and linear.weight.is_cuda:
            raise ValueError(
                "no block-scaled FP8 GEMM on CUDA yet; use granularity='channel'"
            )
        module = Fp8Linear.from_linear(linear, settings)
        error = weight_error(linear.weight, module)
        if not error <= settings.max_weight_error:  # NaN fails too
            failures.append(f"{name} ({error:.3f})")
        if report["worst_error"] is None or error > report["worst_error"][1]:
            report["worst_error"] = (name, error)
        report["layers"] += 1
        report["bytes_before"] += linear.weight.numel() * linear.weight.element_size()
        report["bytes_after"] += module.weight.numel() + module.weight_scale.numel() * 4
        _replace(model, name, module)
    if failures:
        raise Fp8QuantizationError(
            f"FP8 weights outside the error bound {settings.max_weight_error}: "
            + ", ".join(failures[:8])
        )
    return report


def apply_weight_quantization(
    model: nn.Module, value: Any, *, checkpoint_quantized: bool
) -> dict[str, Any] | None:
    """A runner's ``weight_quantization`` argument applied to a loaded model.

    None keeps the checkpoint's numerics. Otherwise the BF16 linears become FP8 (see
    ``Fp8Settings.parse``) and the report is returned. A checkpoint that is already
    quantized is refused: its scales are the publisher's, not ours to redo.
    """
    settings = Fp8Settings.parse(value)
    if settings is None:
        return None
    if checkpoint_quantized:
        raise ValueError(
            "weight_quantization converts BF16 checkpoints; this is already quantized"
        )
    report = prepare_fp8_modules(model, settings)
    if any(buffer.is_cuda for buffer in model.buffers()):
        torch.cuda.empty_cache()  # the freed BF16 weights go to the KV cache plan
    return report


def calibrate_input_scales(
    model: nn.Module, run: Callable[[], Any]
) -> dict[str, float]:
    """Set each static ``Fp8Linear``'s activation scale from the largest input it sees
    while ``run()`` executes."""
    targets = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, Fp8Linear) and module.input_scale is not None
    }
    seen = dict.fromkeys(targets, 0.0)

    def observe(name: str):
        def hook(module: nn.Module, args: tuple[Tensor, ...]) -> None:
            del module
            seen[name] = max(seen[name], float(args[0].detach().abs().max()))

        return hook

    handles = [
        module.register_forward_pre_hook(observe(name))
        for name, module in targets.items()
    ]
    for module in targets.values():
        module.calibrating = True
    try:
        run()
    finally:
        for handle in handles:
            handle.remove()
        for module in targets.values():
            module.calibrating = False
    if missing := [name for name, amax in seen.items() if amax == 0.0]:
        raise ValueError(f"no calibration input reached {missing[:8]}")
    scales = {}
    for name, module in targets.items():
        scales[name] = seen[name] / E4M3_MAX
        module.input_scale.fill_(scales[name])
        module.calibrated = True
    return scales


__all__ = [
    "E4M3_MAX",
    "Fp8Linear",
    "Fp8QuantizationError",
    "Fp8Settings",
    "apply_weight_quantization",
    "calibrate_input_scales",
    "dequantize_weight",
    "prepare_fp8_modules",
    "quantize_weight",
    "weight_error",
]
