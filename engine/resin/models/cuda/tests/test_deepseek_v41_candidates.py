"""Candidate wrapper allocates aligned scores for runtime context widths."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from resin_models_cuda.deepseek_v41.upstream import cuda


@pytest.mark.parametrize("block_size", [8, 16])
def test_candidate_output_alignment_and_valid_counts(monkeypatch, block_size):
    def factory(size):
        assert size == block_size

        def launch(logits, lengths, scores, counts):
            blocks = (logits.shape[1] + size - 1) // size
            assert scores.shape == (5, blocks)
            assert scores.stride(0) * scores.element_size() % 1024 == 0
            assert counts.numel() == 8
            counts[:5] = (lengths + size - 1) // size

        return launch

    operations = SimpleNamespace(candidate_block_max_tl=factory)
    monkeypatch.setattr(cuda, "candidate_blocks", operations, raising=False)
    path = (
        Path(__file__).parents[1]
        / "resin_models_cuda/deepseek_v41/upstream/candidate_blocks.py"
    )
    spec = importlib.util.spec_from_file_location("candidate_wrapper_test", path)
    assert spec is not None and spec.loader is not None
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    for width in (17, 16385):
        storage = torch.zeros(5, (width + 15) // 16 * 16, dtype=torch.bfloat16)
        lengths = torch.tensor(
            [0, 1, block_size + 1, width - 1, width], dtype=torch.int32
        )
        scores, counts = wrapper.candidate_block_max(
            storage[:, :width], lengths, block_size
        )
        blocks = (width + block_size - 1) // block_size
        assert scores.shape == (5, (blocks + 511) // 512 * 512)
        torch.testing.assert_close(counts, (lengths + block_size - 1) // block_size)


def test_fp4_paged_mqa_logits_without_triton_fill_the_torch_reference(monkeypatch):
    """hopper.fp4_paged_mqa_logits fills its padded output from the torch reference when Triton is unavailable (its
    kernel failed to import) instead of launching the missing kernel."""
    from resin_models_cuda.deepseek_v41 import hopper

    monkeypatch.setattr(hopper, "_fp4_paged_mqa_logits_kernel", None)
    generator = torch.Generator().manual_seed(0)
    pages, tokens, rows, heads, width = 4, 64, 3, 32, 200
    cache = torch.randint(
        0, 256, (pages, tokens, 1, 68), generator=generator, dtype=torch.uint8
    )
    # UE8M0 scales near 1 (exponent bias 127), after each page's packed FP4 values.
    cache.view(pages, -1)[:, tokens * 64 :] = torch.randint(
        118, 128, (pages, tokens * 4), generator=generator, dtype=torch.uint8
    )
    table = torch.tensor([[2, 0, 3, 1]] * rows, dtype=torch.int32)
    lengths = torch.tensor([0, 1, width], dtype=torch.int32)
    q = torch.randn(rows, heads, 128, generator=generator).bfloat16()
    weights = torch.randn(rows, heads, generator=generator).bfloat16()
    out = hopper.fp4_paged_mqa_logits(q, weights, cache, table, lengths, width)
    expected = hopper.fp4_paged_mqa_logits_reference(
        q, weights, cache, table, lengths, width
    )
    assert out.dtype == torch.bfloat16 and out.shape == (rows, width)
    assert out.stride(0) * out.element_size() % 1024 == 0
    assert torch.equal(out, expected.bfloat16())
    assert torch.isfinite(out[2]).all() and torch.isinf(out[0]).all()
