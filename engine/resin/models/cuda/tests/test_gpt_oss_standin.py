"""The torch MXFP4 MoE stand-in matches a per-token reference of GPT-OSS's experts.

The reference follows OpenAI's gpt-oss torch implementation: low nibble first,
E8M0 scales (2 ** (s - 127)) per 32 inputs, gate rows even and up rows odd,
SwiGLU with alpha 1.702, the gate clamped above and the linear half clamped to
+-limit, then (linear + 1).
"""

import pytest
import torch

from resin_models_cuda.gpt_oss.flashinfer import MXFP4Config, MXFP4Weights
from resin_models_cuda.gpt_oss.standin import TorchMXFP4Kernel, dequantize_mxfp4

E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _reference_dequantize(blocks, scales):
    rows, half = blocks.shape
    out = torch.empty(rows, 2 * half)
    for r in range(rows):
        for b in range(half):
            byte = int(blocks[r, b])
            scale = 2.0 ** (int(scales[r, (2 * b) // 32]) - 127)
            out[r, 2 * b] = E2M1[byte & 15] * scale
            out[r, 2 * b + 1] = E2M1[byte >> 4] * scale
    return out


def _weights(config, generator):
    e, h, i = config.num_experts, config.hidden_size, config.intermediate_size

    def packed(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)

    def scales(*shape):
        return torch.randint(118, 124, shape, dtype=torch.uint8, generator=generator)

    def bias(*shape):
        return (torch.randn(shape, generator=generator) / 10).bfloat16()

    return MXFP4Weights(
        gate_up=packed(e, 2 * i, h // 2),
        down=packed(e, h, i // 2),
        gate_up_scales=scales(e, 2 * i, h // 32),
        down_scales=scales(e, h, i // 32),
        gate_up_bias=bias(e, 2 * i),
        down_bias=bias(e, h),
    )


def _reference(hidden, indices, weights, raw, config):
    out = torch.zeros(hidden.shape, dtype=torch.float32)
    for t in range(hidden.shape[0]):
        x = hidden[t].float()
        for k in range(indices.shape[1]):
            e = int(indices[t, k])
            if not 0 <= e < config.num_experts or float(weights[t, k]) == 0:
                continue
            w1 = _reference_dequantize(raw.gate_up[e], raw.gate_up_scales[e])
            w2 = _reference_dequantize(raw.down[e], raw.down_scales[e])
            h = w1 @ x + raw.gate_up_bias[e].float()
            gate = h[::2].clamp(max=config.swiglu_limit)
            linear = h[1::2].clamp(-config.swiglu_limit, config.swiglu_limit)
            act = gate * torch.sigmoid(1.702 * gate) * (linear + 1)
            y = w2 @ act + raw.down_bias[e].float()
            out[t] += float(weights[t, k]) * y
    return out


def test_dequantize_reads_the_low_nibble_first_with_e8m0_scales():
    blocks = torch.tensor([[0x21] + [0] * 15], dtype=torch.uint8)
    scales = torch.tensor([[128]], dtype=torch.uint8)
    values = dequantize_mxfp4(blocks, scales)
    assert values.dtype == torch.bfloat16
    assert values[0, :2].tolist() == [1.0, 2.0]  # (0.5, 1.0) x 2 ** (128 - 127)
    generator = torch.Generator().manual_seed(7)
    blocks = torch.randint(0, 256, (3, 32), dtype=torch.uint8, generator=generator)
    scales = torch.randint(100, 150, (3, 2), dtype=torch.uint8, generator=generator)
    torch.testing.assert_close(
        dequantize_mxfp4(blocks, scales).float(),
        _reference_dequantize(blocks, scales),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("tokens", [1, 5])
def test_standin_matches_the_per_token_reference(tokens):
    config = MXFP4Config(
        top_k=2, num_experts=4, hidden_size=64, intermediate_size=32, swiglu_limit=7.0
    )
    generator = torch.Generator().manual_seed(1729)
    raw = _weights(config, generator)
    kernel = TorchMXFP4Kernel()
    prepared = kernel.prepare_weights(raw, config)
    hidden = torch.randn(tokens, 64, generator=generator).bfloat16()
    indices = torch.stack(
        [torch.randperm(4, generator=generator)[:2] for _ in range(tokens)]
    ).int()
    weights = torch.rand(tokens, 2, generator=generator).softmax(-1)
    expected = _reference(hidden, indices, weights, raw, config)
    full = kernel.forward(hidden, indices, weights, prepared)
    assert full.dtype == torch.bfloat16 and full.shape == hidden.shape
    torch.testing.assert_close(full.float(), expected, rtol=2e-2, atol=2e-2)
    partial = kernel.forward_partial(hidden, indices, weights, prepared)
    assert partial.dtype == torch.float32
    torch.testing.assert_close(partial, expected, rtol=2e-2, atol=2e-2)


def test_partial_ignores_the_inactive_sentinel_and_zero_weights():
    config = MXFP4Config(
        top_k=2, num_experts=4, hidden_size=64, intermediate_size=32, swiglu_limit=7.0
    )
    generator = torch.Generator().manual_seed(3)
    raw = _weights(config, generator)
    kernel = TorchMXFP4Kernel()
    prepared = kernel.prepare_weights(raw, config)
    hidden = torch.randn(3, 64, generator=generator).bfloat16()
    indices = torch.tensor([[1, 4], [4, 4], [2, 3]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.0, 1.0]])
    out = kernel.forward_partial(hidden, indices, weights, prepared)
    expected = _reference(hidden, indices, weights, raw, config)
    assert not out[1].any()
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)


def test_loader_builds_the_native_kernel_only_where_it_exists():
    from resin_models_cuda.gpt_oss.flashinfer import FlashInferSM90MXFP4Kernel
    from resin_models_cuda.gpt_oss.standin import expert_kernel

    assert isinstance(expert_kernel((9, 0)), FlashInferSM90MXFP4Kernel)
    for capability in ((10, 0), (10, 3), (12, 0)):
        kernel = expert_kernel(capability)
        assert isinstance(kernel, TorchMXFP4Kernel)
        assert kernel.kernel_id == "torch_mxfp4_bf16_standin"
    assert expert_kernel((9, 0)).kernel_id == "flashinfer_cutlass_sm90_mxfp4"


def test_kernel_choice_follows_the_planning_table():
    """The runner's per-device choice agrees with deploy.models.kernel_plan."""
    from deploy.models import GPU_ARCH, kernel_plan
    from resin_models_cuda.gpt_oss import arch

    for gpu, target in GPU_ARCH.items():
        major, minor = (int(part) for part in target.rstrip("a").split("."))
        plan = kernel_plan("gpt-oss-20b", gpu)
        standin = {s["op"] for s in plan["standins"]}
        kernel_id = arch.expert_kernel_id((major, minor))
        assert (kernel_id == arch.STANDIN_MOE_ID) == ("moe" in standin), gpu
        native = {n["op"] for n in plan["native"]}
        assert (major in arch.FA4_MAJORS) == ("attention" in native), gpu
