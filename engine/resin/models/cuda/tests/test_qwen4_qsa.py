"""CPU checks of Qwen4's QSA block selection and 4-token page lists against a
direct transcription of the reference indexer, plus the n-gram context shifts."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# Load the torch-only index module by path: runs without the engine's native build.
_PATH = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4" / "indexing.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_indexing_under_test", _PATH)
indexing = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = indexing  # dataclasses resolve annotations via sys.modules
_SPEC.loader.exec_module(indexing)
QsaGeometry = indexing.QsaGeometry
select_blocks = indexing.select_blocks
sparse_pages = indexing.sparse_pages
ngram_token_shifts = indexing.ngram_token_shifts
decode_graph_widths = indexing.decode_graph_widths

# A KV unit holds 128 tokens of keys then 128 of values: 64 four-token page strides.
BLOCK, UNITS, PER_UNIT = 4, 12, 64


def _geometry(top_blocks: int) -> QsaGeometry:
    return QsaGeometry(BLOCK, top_blocks, 8, 1.0, 4, 1, 16, PER_UNIT)


class _FakeCache:
    """Identity page table: token t lives in slot t // 128 of one slab."""

    def __init__(self, rows: int) -> None:
        self.groups = (SimpleNamespace(slab_ids=torch.zeros(rows, 1)),)

    def kv_unit_pages(self, positions, layer):
        return torch.div(positions, 128, rounding_mode="floor") * UNITS + layer


def _tokens(indptr, indices, last, query):
    """Token positions one query attends, decoded from its 4-token page list."""
    start, end = int(indptr[query]), int(indptr[query + 1])
    tokens = []
    for entry in range(start, end):
        page = int(indices[entry])
        unit, block_in_page = divmod(page, PER_UNIT)
        slot = unit // UNITS
        count = int(last[query]) if entry == end - 1 else BLOCK
        base = slot * 128 + block_in_page * BLOCK
        tokens.extend(range(base, base + count))
    return sorted(tokens)


def _reference_tokens(scores_row, position, top_blocks):
    complete = (position + 1) // BLOCK
    chosen = torch.topk(scores_row[:complete], min(top_blocks, complete)).indices.tolist() if complete else []
    tokens = [block * BLOCK + j for block in chosen for j in range(BLOCK)]
    tokens.extend(range(complete * BLOCK, position + 1))
    return sorted(tokens)


@pytest.mark.parametrize("top_blocks", [3, 64])
def test_sparse_pages_match_reference(top_blocks):
    torch.manual_seed(0)
    positions = torch.tensor([0, 1, 2, 3, 4, 7, 9, 130, 257, 258, 300])
    num_blocks = (int(positions.max()) + 1) // BLOCK
    # Positive scores: no relu-zero ties, so top-k order is unambiguous.
    queries = torch.rand(len(positions), 2, 8) + 0.1
    keys = torch.rand(1, num_blocks, 8) + 0.1
    geometry = _geometry(top_blocks)
    selected, counts = select_blocks(queries, keys, positions, geometry)
    indptr, indices, last = sparse_pages(
        _FakeCache(1), selected, counts, positions, geometry
    )
    scores = torch.relu(torch.einsum("nhd,bd->nhb", queries, keys[0])).sum(1) / math.sqrt(8)
    for query, position in enumerate(positions.tolist()):
        expected = _reference_tokens(scores[query], position, top_blocks)
        assert _tokens(indptr, indices, last, query) == expected, position


def test_dense_window_keeps_every_token():
    positions = torch.arange(0, 40)
    geometry = _geometry(10)  # dense_limit = 42
    assert geometry.dense_limit() == 42
    num_blocks = 10
    selected, counts = select_blocks(
        torch.randn(40, 2, 8), torch.randn(1, num_blocks, 8), positions, geometry
    )
    indptr, indices, last = sparse_pages(_FakeCache(1), selected, counts, positions, geometry)
    for query, position in enumerate(positions.tolist()):
        assert _tokens(indptr, indices, last, query) == list(range(position + 1))


def _narrowest(widths, live_tokens):
    """The width the runner's ascending first-match picks for one live length."""
    return next(width for width in widths if width >= live_tokens)


def test_decode_graph_widths_track_live_context():
    widths = decode_graph_widths(40960)
    assert widths == (2560, 4608, 8192, 16384, 40960)
    assert decode_graph_widths(2048) == (2048,)
    assert decode_graph_widths(4608) == (2560, 4608)
    # ISL 2048 + OSL 256 replays the 2560 graph: 16x fewer scored blocks than 40960.
    assert _narrowest(widths, 2048 + 256) == 2560
    # A 4096-token prompt and its 256-token reply stay in one bucket.
    assert _narrowest(widths, 4096 + 256) == 4608
    # Every live length up to the context has a graph no wider than 2.5x it
    # (or the first bucket).
    for live in (*range(1, 40961, 97), 40960):
        assert _narrowest(widths, live) <= max(2560, 2.5 * live), live
    with pytest.raises(ValueError):
        decode_graph_widths(0)


def test_narrow_graph_width_selects_the_same_tokens():
    """A decode graph's width only adds masked blocks past every row's history."""
    torch.manual_seed(1)
    narrow, wide = 2560 // BLOCK, 8192 // BLOCK
    positions = torch.tensor([5, 255, 256, 1000, 2047, 2303, 2558, 2559])
    count = len(positions)
    queries = torch.rand(count, 2, 8) + 0.1
    keys = torch.rand(count, wide, 8) + 0.1
    geometry = _geometry(64)
    pages = []
    for blocks in (narrow, wide):
        selected, counts = select_blocks(queries, keys[:, :blocks], positions, geometry)
        indptr, indices, last = sparse_pages(
            _FakeCache(count), selected, counts, positions, geometry
        )
        pages.append([_tokens(indptr, indices, last, q) for q in range(count)])
    assert pages[0] == pages[1]


def test_ngram_shifts_follow_reference_segments():
    eos = 99
    tokens = torch.tensor([[5, 6, eos, 7, 8]])
    current, previous, second = ngram_token_shifts(tokens, torch.tensor([[eos, eos]]), eos)
    assert current.tolist() == [[5, 6, eos, 7, 8]]
    assert previous.tolist() == [[eos, 5, 6, eos, 7]]
    assert second.tolist() == [[eos, eos, 5, eos, eos]]
    # A continuation chunk carries the last two tokens as context.
    current, previous, second = ngram_token_shifts(torch.tensor([[7, 8]]), torch.tensor([[6, eos]]), eos)
    assert previous.tolist() == [[eos, 7]]
    assert second.tolist() == [[eos, eos]]
