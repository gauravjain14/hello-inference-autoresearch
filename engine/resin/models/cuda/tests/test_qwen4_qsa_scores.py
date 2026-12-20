"""Qwen4's fused decode QSA block scores against the per-token reference path.

CPU: ``block_scores`` (PyTorch form) with ``index_page_rows`` addressing equals a
transcription of ``attention.block_keys`` (keys gathered token by token through
``index_key_rows``) scored as ``indexing.select_blocks`` does, and
``select_from_scores`` picks the same blocks. On a GPU the Triton kernel is compared
with the PyTorch form at the model's index geometry (4 heads x 128, rotary 64).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"qwen4_{name}_under_test", _ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


scores_ops = _load("qsa_scores")
indexing = _load("indexing")

PAGE, BLOCK, EPS = 128, 4, 1e-6
ROWS_PER_UNIT = 1024  # index rows per page id in the fake arena (room for 8 layers)


class _FakeCache:
    """Each row's 128-token pages map to shuffled page ids of one index arena."""

    def __init__(self, table: torch.Tensor, index_rows: torch.Tensor) -> None:
        self.table = table
        self.index_rows = index_rows

    def index_key_rows(self, layer: int, positions: torch.Tensor) -> torch.Tensor:
        pages = torch.gather(self.table, 1, torch.div(positions, PAGE, rounding_mode="floor"))
        return pages * ROWS_PER_UNIT + layer * PAGE + positions % PAGE


def _case(rows, num_blocks, *, heads, dim, rotary, device, seed=0, shift=0):
    generator = torch.Generator().manual_seed(seed)
    pages = -(-(num_blocks * BLOCK + shift) // PAGE)
    table = torch.randperm(rows * pages + 3, generator=generator)[: rows * pages].view(rows, pages)
    arena = (rows * pages + 3) * ROWS_PER_UNIT
    index_rows = torch.randn(arena, dim, generator=generator).to(torch.bfloat16)
    queries = torch.randn(rows, heads, dim, generator=generator).to(torch.bfloat16)
    positions = torch.randint(0, num_blocks * BLOCK, (rows,), generator=generator)
    positions[0] = 2  # a row with no complete block
    weight = (torch.randn(dim, generator=generator) * 0.1).to(torch.bfloat16)
    angles = torch.arange(num_blocks)[:, None] * BLOCK * torch.rand(rotary // 2, generator=generator)
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)
    tensors = (table, index_rows, queries, positions, weight, cos, sin)
    return tuple(t.to(device) for t in tensors)


def _reference_keys(cache, layer, num_blocks, weight, cos, sin, *, shift=0):
    """attention.block_keys, transcribed: token-by-token addressing."""
    rows = cache.table.shape[0]
    positions = (torch.arange(num_blocks * BLOCK) + shift).expand(rows, -1)
    raw = cache.index_rows[cache.index_key_rows(layer, positions)]
    pooled = raw.view(rows, num_blocks, BLOCK, -1).float().mean(2).to(raw.dtype)
    x = pooled.float()
    normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * (1.0 + weight.float())).to(
        pooled.dtype
    )
    rotary = cos.shape[-1]
    head, rest = normed[..., :rotary], normed[..., rotary:]
    first, second = head.chunk(2, dim=-1)
    return torch.cat((head * cos + torch.cat((-second, first), dim=-1) * sin, rest), dim=-1)


@pytest.mark.parametrize("shift", [0, 1])
@pytest.mark.parametrize("layer", [0, 3])
def test_scores_and_selection_match_reference(layer, shift):
    heads, dim, rotary, num_blocks, top = 2, 16, 8, 96, 8
    table, index_rows, queries, positions, weight, cos, sin = _case(
        3, num_blocks, heads=heads, dim=dim, rotary=rotary, device="cpu", seed=layer + 10 * shift,
        shift=shift,
    )
    cache = _FakeCache(table, index_rows)
    page_rows = scores_ops.index_page_rows(cache, 3, num_blocks, BLOCK, shift=shift)
    scores = scores_ops.block_scores(
        index_rows, page_rows, layer, queries, positions, weight, EPS, cos, sin, BLOCK,
        shift=shift,
    )
    keys = _reference_keys(cache, layer, num_blocks, weight, cos, sin, shift=shift)
    want = torch.relu(torch.bmm(queries.float(), keys.float().transpose(1, 2))).sum(1)
    want = want * (1.0 / math.sqrt(dim))
    complete = torch.div(positions + 1, BLOCK, rounding_mode="floor")
    want = torch.where(torch.arange(num_blocks) < complete[:, None], want, float("-inf"))
    assert torch.equal(scores, want)

    geometry = indexing.QsaGeometry(BLOCK, top, dim, 1.0, heads, 1, dim, 64)
    selected, counts = scores_ops.select_from_scores(scores, positions, BLOCK, top)
    want_selected, want_counts = indexing.select_blocks(queries, keys, positions, geometry)
    assert torch.equal(counts, want_counts)
    for row in range(3):
        count = int(counts[row])
        assert set(selected[row, :count].tolist()) == set(want_selected[row, :count].tolist())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs a GPU")
@pytest.mark.parametrize("shift", [0, 1])
@pytest.mark.parametrize("rows", [1, 16])
def test_triton_matches_torch_at_model_geometry(rows, shift):
    heads, dim, rotary, num_blocks = 4, 128, 64, 1024
    table, index_rows, queries, positions, weight, cos, sin = _case(
        rows, num_blocks, heads=heads, dim=dim, rotary=rotary, device="cuda", seed=rows + 10 * shift,
        shift=shift,
    )
    pages = -(-(num_blocks * BLOCK + shift) // PAGE)
    page_rows = _FakeCache(table, index_rows).index_key_rows(
        0, (torch.arange(pages, device="cuda") * PAGE).expand(rows, -1)
    )
    args = (index_rows, page_rows, 2, queries, positions, weight, EPS, cos, sin, BLOCK)
    got = scores_ops.block_scores(*args, shift=shift)
    want = scores_ops.block_scores_reference(*args, shift=shift)
    assert torch.equal(torch.isinf(got), torch.isinf(want))
    finite = torch.isfinite(want)
    torch.testing.assert_close(got[finite], want[finite], atol=5e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton/NVRTC kernels need a GPU")
@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize("rows", [1, 16])
def test_persistent_fill_invalid_and_radix_topk_graph_replay(rows, pdl):
    heads, dim, rotary, num_blocks, top = 4, 128, 64, 1029, 512  # non-multiple of 4, > 512 blocks
    table, index_rows, queries, positions, weight, cos, sin = _case(
        rows, num_blocks, heads=heads, dim=dim, rotary=rotary, device="cuda", seed=100 + rows, shift=0,
    )
    if rows == 16:
        positions[0] = 2      # 0 complete blocks
        positions[1] = 511    # 128 < 512 complete blocks
        positions[2] = 2047   # 512 == top
        positions[3] = 4115   # 1029 complete blocks (hits persistent loop)
    pages = -(-(num_blocks * BLOCK) // PAGE)
    page_rows = _FakeCache(table, index_rows).index_key_rows(
        0, (torch.arange(pages, device="cuda") * PAGE).expand(rows, -1)
    )
    ref_scores = scores_ops.block_scores_reference(
        index_rows, page_rows, 2, queries, positions, weight, EPS, cos, sin, BLOCK
    )
    want_sel = torch.topk(ref_scores, top, dim=-1).indices

    def run():
        sc = scores_ops.block_scores(
            index_rows, page_rows, 2, queries, positions, weight, EPS, cos, sin, BLOCK,
            fill_invalid=False, pdl=pdl, align_stride=4,
        )
        sel, _ = scores_ops.select_from_scores(sc, positions, BLOCK, top, pdl=pdl, return_counts=False)
        return sc, sel

    eager_sc, eager_sel = run()
    assert eager_sc.stride(0) % 4 == 0
    assert eager_sel.dtype == torch.int32
    for r in range(rows):
        comp = int(positions[r] + 1) // BLOCK
        if comp > 0:
            torch.testing.assert_close(eager_sc[r, :comp], ref_scores[r, :comp], atol=5e-2, rtol=2e-2)
        c = min(comp, top)
        if c > 0:
            got_list = eager_sel[r, :c].tolist()
            assert got_list == sorted(got_list)
            assert set(got_list) == set(want_sel[r, :c].tolist())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        run()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            _, graph_sel = run()
    torch.cuda.current_stream().wait_stream(stream)
    graph_sel.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_sel, eager_sel)
