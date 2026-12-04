"""The torch MXFP4 MoE stand-in on a GPU: CUDA graphs replay it across route changes."""

from __future__ import annotations

import pytest
import torch

from resin_models_cuda.gpt_oss.flashinfer import MXFP4Config, MXFP4Weights
from resin_models_cuda.gpt_oss.standin import TorchMXFP4Kernel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)


@pytest.mark.parametrize("num_tokens", [3, 2051])
def test_standin_graph_replays_active_and_idle_routes(num_tokens):
    device = torch.device("cuda")
    config = MXFP4Config(
        top_k=4, num_experts=4, hidden_size=128, intermediate_size=128, swiglu_limit=7.0
    )
    generator = torch.Generator(device=device).manual_seed(1729)

    def packed(*shape):
        return torch.randint(
            0, 256, shape, device=device, dtype=torch.uint8, generator=generator
        )

    def bias(*shape):
        return (
            torch.randn(shape, device=device, generator=generator) / 100
        ).bfloat16()

    kernel = TorchMXFP4Kernel()
    prepared = kernel.prepare_weights(
        MXFP4Weights(
            gate_up=packed(4, 256, 64),
            down=packed(4, 128, 64),
            gate_up_scales=torch.full((4, 256, 4), 120, device=device).byte(),
            down_scales=torch.full((4, 128, 4), 120, device=device).byte(),
            gate_up_bias=bias(4, 256),
            down_bias=bias(4, 128),
        ),
        config,
    )
    hidden = torch.randn(
        (num_tokens, 128), device=device, generator=generator
    ).bfloat16()
    indices = torch.arange(4, device=device, dtype=torch.int32).repeat(num_tokens, 1)
    probabilities = torch.randn(
        num_tokens, 4, device=device, generator=generator
    ).softmax(-1)
    output = torch.empty_like(hidden, dtype=torch.float32)

    def launch():
        output.copy_(kernel.forward_partial(hidden, indices, probabilities, prepared))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()

    original_indices = indices.clone()
    original_probabilities = probabilities.clone()
    for phase in range(3):
        if phase == 1:
            indices.fill_(config.num_experts)  # an EP owner with no active routes
            probabilities.zero_()
        else:
            indices.copy_(original_indices.roll(1, 1) if phase else original_indices)
            probabilities.copy_(original_probabilities)
        reference = kernel.forward_partial(hidden, indices, probabilities, prepared)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        if phase == 1:
            assert not output.any()
