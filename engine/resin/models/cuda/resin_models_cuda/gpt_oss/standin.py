"""GPT-OSS MXFP4 MoE in plain torch: the labelled stand-in where no native kernel is.

Used on GPUs without FlashInfer's SM90 mixed-input kernel (arch.expert_kernel_id),
so the model runs there instead of being refused. It is correct, not fast: it
keeps the checkpoint's MXFP4 bytes resident (same memory as the native path),
dequantizes each local expert to BF16 on every call and runs every local expert
on every token, weighting by a dense routing matrix. Shapes depend only on the
input shape and there is no host sync, so CUDA graphs can capture it. Replacing
it with a native kernel for the arch is a lever (deploy.models.FAMILY_KERNELS).

Semantics follow the checkpoint, as the native adapter does (flashinfer.py):
two E2M1 values per byte, low nibble first; one E8M0 scale (2 ** (s - 127)) per
32 inputs; gate rows even and up rows odd; SwiGLU with alpha 1.702, the gate
clamped above and the linear half clamped to +-limit, times (linear + 1). Each
GEMM accumulates in FP32 and rounds to BF16; bias, activation and the routed
sum run in FP32.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from resin_models_cuda.gpt_oss.arch import (
    NATIVE_MOE_ID,
    STANDIN_MOE_ID,
    expert_kernel_id,
)
from resin_models_cuda.gpt_oss.flashinfer import (
    FlashInferSM90MXFP4Kernel,
    MXFP4Config,
    MXFP4Weights,
)

KERNEL_ID = STANDIN_MOE_ID
_GROUP = 32
_ALPHA = 1.702
_E2M1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


def byte_table(device: torch.device | str | None = None) -> Tensor:
    """[256, 2] FP32: the two E2M1 values of each byte, low nibble first."""
    e2m1 = torch.tensor(_E2M1, dtype=torch.float32, device=device)
    codes = torch.arange(256, device=device)
    return torch.stack((e2m1[codes & 0x0F], e2m1[codes >> 4]), dim=-1)


def dequantize_mxfp4(
    blocks: Tensor, scales: Tensor, table: Tensor | None = None
) -> Tensor:
    """[..., K/2] uint8 E2M1 pairs, [..., K/32] uint8 E8M0 scales -> [..., K] BF16."""
    if table is None:
        table = byte_table(blocks.device)
    values = table[blocks.long()].flatten(-2).unflatten(-1, (-1, _GROUP))
    factor = torch.exp2(scales.float() - 127.0).unsqueeze(-1)
    return (values * factor).flatten(-2).to(torch.bfloat16)


@dataclass(frozen=True, slots=True)
class PreparedTorchMXFP4Weights:
    raw: MXFP4Weights
    table: Tensor
    config: MXFP4Config


class TorchMXFP4Kernel:
    """Same interface as FlashInferSM90MXFP4Kernel (KernelExperts drives both)."""

    kernel_id = KERNEL_ID

    def validate(self, config: MXFP4Config) -> None:
        if config.hidden_size % _GROUP or config.intermediate_size % _GROUP:
            raise ValueError("MXFP4 widths must be multiples of 32")

    def validate_device(self, device: torch.device) -> None:
        del device  # torch runs wherever the tensors are

    def prepare_weights(
        self, weights: MXFP4Weights, config: MXFP4Config
    ) -> PreparedTorchMXFP4Weights:
        self.validate(config)
        e, h, i = config.num_experts, config.hidden_size, config.intermediate_size
        shapes = {
            "gate_up": (e, 2 * i, h // 2),
            "down": (e, h, i // 2),
            "gate_up_scales": (e, 2 * i, h // _GROUP),
            "down_scales": (e, h, i // _GROUP),
            "gate_up_bias": (e, 2 * i),
            "down_bias": (e, h),
        }
        for name, expected in shapes.items():
            if tuple(getattr(weights, name).shape) != expected:
                raise ValueError(
                    f"{name} must have shape {expected}, "
                    f"got {tuple(getattr(weights, name).shape)}"
                )
        return PreparedTorchMXFP4Weights(
            weights, byte_table(weights.gate_up.device), config
        )

    def forward(self, hidden_states, selected_experts, expert_weights, weights):
        return self.forward_partial(
            hidden_states, selected_experts, expert_weights, weights
        ).to(torch.bfloat16)

    def forward_partial(
        self,
        hidden_states: Tensor,
        selected_experts: Tensor,
        expert_weights: Tensor,
        weights: PreparedTorchMXFP4Weights,
    ) -> Tensor:
        """FP32 routed sums; expert id num_experts (or weight 0) is inactive."""
        config, raw = weights.config, weights.raw
        if hidden_states.ndim != 2 or hidden_states.shape[1] != config.hidden_size:
            raise ValueError(
                f"hidden_states must have shape [tokens, {config.hidden_size}]"
            )
        tokens, experts = hidden_states.shape[0], config.num_experts
        active = (selected_experts >= 0) & (selected_experts < experts)
        slots = torch.where(active, selected_experts.long(), experts)
        routing = hidden_states.new_zeros((tokens, experts + 1), dtype=torch.float32)
        routing.scatter_add_(1, slots, expert_weights.float() * active)
        result = hidden_states.new_zeros(hidden_states.shape, dtype=torch.float32)
        limit = config.swiglu_limit
        for e in range(experts):
            w1 = dequantize_mxfp4(raw.gate_up[e], raw.gate_up_scales[e], weights.table)
            fc1 = (hidden_states @ w1.t()).float() + raw.gate_up_bias[e].float()
            gate = fc1[:, ::2].clamp(max=limit)
            linear = fc1[:, 1::2].clamp(min=-limit, max=limit)
            act = (gate * torch.sigmoid(_ALPHA * gate) * (linear + 1)).bfloat16()
            w2 = dequantize_mxfp4(raw.down[e], raw.down_scales[e], weights.table)
            fc2 = (act @ w2.t()).float() + raw.down_bias[e].float()
            result.addcmul_(routing[:, e : e + 1], fc2)
        return result


def expert_kernel(capability: tuple[int, int]):
    """The MoE kernel for a device: FlashInfer's SM90 kernel where it exists,
    else this stand-in (arch.expert_kernel_id decides)."""
    if expert_kernel_id(capability) == NATIVE_MOE_ID:
        return FlashInferSM90MXFP4Kernel()
    return TorchMXFP4Kernel()


__all__ = [
    "KERNEL_ID",
    "expert_kernel",
    "PreparedTorchMXFP4Weights",
    "TorchMXFP4Kernel",
    "byte_table",
    "dequantize_mxfp4",
]
