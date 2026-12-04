"""Which GPT-OSS kernels the runner picks for a device's compute capability.

No torch import: deploy.models.FAMILY_KERNELS states the same facts for
planning, and tests/test_gpt_oss_standin.py keeps the two in step.
"""

from __future__ import annotations

# flash-attn-4 4.0.0b40 has SM90 and SM100 forward kernels with learnable
# sinks and sliding windows (flash_fwd_sm90.py, flash_fwd_sm100.py).
FA4_MAJORS = frozenset({9, 10})
# FlashInfer's CUTLASS mixed-input MXFP4 MoE interleaves weights for SM90 only.
NATIVE_MOE_CAPABILITIES = frozenset({(9, 0)})
NATIVE_MOE_ID = "flashinfer_cutlass_sm90_mxfp4"
STANDIN_MOE_ID = "torch_mxfp4_bf16_standin"


def expert_kernel_id(capability: tuple[int, int]) -> str:
    """The MoE kernel for a device: the native one, else the labelled stand-in."""
    return (
        NATIVE_MOE_ID
        if tuple(capability) in NATIVE_MOE_CAPABILITIES
        else STANDIN_MOE_ID
    )


__all__ = [
    "FA4_MAJORS",
    "NATIVE_MOE_CAPABILITIES",
    "NATIVE_MOE_ID",
    "STANDIN_MOE_ID",
    "expert_kernel_id",
]
