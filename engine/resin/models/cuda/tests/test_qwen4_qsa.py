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


@pytest.mark.parametrize("top_blocks", [3, 10, 64])
def test_host_page_lengths_equal_device_csr(top_blocks):
    """The once-per-forward plan's host CSR must be exactly what each layer's
    sparse_pages writes, or the in-place page ids land under the wrong queries."""
    torch.manual_seed(1)
    positions = torch.tensor([0, 1, 2, 3, 4, 7, 9, 39, 40, 41, 42, 43, 130, 257, 258, 300])
    num_blocks = (int(positions.max()) + 1) // BLOCK
    geometry = _geometry(top_blocks)
    selected, counts = select_blocks(
        torch.randn(len(positions), 2, 8), torch.randn(1, num_blocks, 8), positions, geometry
    )
    indptr, indices, last = sparse_pages(_FakeCache(1), selected, counts, positions, geometry)
    top = min(top_blocks, num_blocks)
    host_indptr, host_last = indexing.host_page_lengths(positions.tolist(), BLOCK, top)
    assert host_indptr.dtype == torch.int32 and host_indptr.device.type == "cpu"
    assert host_indptr.tolist() == indptr.tolist()
    assert host_last.tolist() == last.tolist()
    # Every query's pages sit inside the compact prefix the plan covers.
    for query, position in enumerate(positions.tolist()):
        assert len(_tokens(indptr, indices[: int(host_indptr[-1])], last, query)) == min(
            position + 1, top * BLOCK + (position + 1) % BLOCK
        )


@pytest.mark.parametrize("context", [0, 1, 30, 41, 42, 43, 60])
@pytest.mark.parametrize("length", [1, 2, 5, 43, 80])
def test_dense_head_takes_exactly_the_whole_window_queries(context, length):
    """Head queries (dense prefill) keep every block; tail queries (QSA) do not."""
    geometry = _geometry(10)  # dense_limit = 42
    limit = geometry.dense_limit()
    head = indexing.dense_head_length(context, length, limit)
    positions = list(range(context, context + length))
    assert 0 <= head <= length
    assert all(p <= limit for p in positions[:head])
    assert all(p > limit for p in positions[head:])
    # Head queries' QSA page lists are their whole causal prefix (dense == QSA there).
    if head:
        heads = torch.tensor(positions[:head])
        num_blocks = (int(heads.max()) + 1) // BLOCK
        selected, counts = select_blocks(
            torch.randn(head, 2, 8), torch.randn(1, max(num_blocks, 1), 8), heads, geometry
        )
        indptr, indices, last = sparse_pages(_FakeCache(1), selected, counts, heads, geometry)
        for query, position in enumerate(heads.tolist()):
            assert _tokens(indptr, indices, last, query) == list(range(position + 1))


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
