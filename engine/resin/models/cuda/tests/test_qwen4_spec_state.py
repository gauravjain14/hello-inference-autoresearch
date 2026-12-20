"""CPU checks of Qwen4's speculative decoding index math (MTP chain drafter).

* ``indexing.state_after``: after a verify block the runner stores, per row, the
  sliding states (GDN convolution windows, PLE n-gram history and convolution
  window) as they were after the row's last accepted token; the reference is the
  plain token-by-token shift register.
* Verify attention: a block lists each cache row's T queries consecutively, and
  ``QsaSparseRun`` expands its per-row tables (index pages, KV units) with
  ``indexing.verify_rows``. Each verify query's block scores (``block_scores``,
  PyTorch form) must equal that query scored alone against its own row; the 4-token
  KV pages (``sparse_pages``) must come from its own row.
* MTP KV over a packed prompt (``packing.draft_prefill_plan``): the pass at position
  p reads the target stream at p and the token at p + 1, across chunk boundaries.
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"qwen4_spec_{name}_under_test", _ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


indexing = _load("indexing")
packing = _load("packing")
scores_ops = _load("qsa_scores")


# ----------------------------------------------------------------- committed state
def _stepwise(stored: torch.Tensor, columns: torch.Tensor, steps: int) -> torch.Tensor:
    """Shift ``steps`` new columns into a state of ``stored.shape[-1]`` columns."""
    state = stored
    for j in range(steps):
        state = torch.cat((state[..., 1:], columns[..., j : j + 1]), dim=-1)
    return state


@pytest.mark.parametrize(
    ("leading", "length", "tokens"),
    [((), 2, 3), ((5,), 9, 3), ((4, 6), 3, 4), ((4, 6), 3, 2)],
)
def test_state_after_matches_token_by_token_shift(leading, length, tokens):
    generator = torch.Generator().manual_seed(7)
    rows = 6
    stored = torch.randn((rows, *leading, length), generator=generator)
    columns = torch.randn((rows, *leading, tokens), generator=generator)
    accepted = torch.randint(0, tokens, (rows,), generator=generator)
    accepted[0], accepted[1] = 0, tokens - 1  # no draft kept; every draft kept
    window = torch.cat((stored, columns), dim=-1)
    got = indexing.state_after(window, accepted, length)
    for row in range(rows):
        # accepted drafts a: the anchor and a drafts were consumed (a + 1 tokens)
        want = _stepwise(stored[row], columns[row], int(accepted[row]) + 1)
        torch.testing.assert_close(got[row], want, rtol=0, atol=0)


def test_state_after_token_history_keeps_integer_ids():
    context = torch.tensor([[11, 12], [21, 22]])
    verified = torch.tensor([[1, 2, 3], [4, 5, 6]])
    got = indexing.state_after(torch.cat((context, verified), dim=1), torch.tensor([0, 2]), 2)
    assert got.tolist() == [[12, 1], [5, 6]]


# --------------------------------------------------------------- verify attention
PAGE, BLOCK, EPS = 128, 4, 1e-6
ROWS_PER_UNIT = 1024


class _IndexCache:
    """Each row's 128-token pages map to distinct page ids of one index arena."""

    def __init__(self, table: torch.Tensor, index_rows: torch.Tensor) -> None:
        self.table = table
        self.index_rows = index_rows

    def index_key_rows(self, layer: int, positions: torch.Tensor) -> torch.Tensor:
        pages = torch.gather(self.table, 1, torch.div(positions, PAGE, rounding_mode="floor"))
        return pages * ROWS_PER_UNIT + layer * PAGE + positions % PAGE


def test_verify_rows_lists_each_rows_queries_consecutively():
    table = torch.tensor([[10, 11], [20, 21], [30, 31]])
    assert indexing.verify_rows(table, 2).tolist() == [
        [10, 11], [10, 11], [20, 21], [20, 21], [30, 31], [30, 31]
    ]


@pytest.mark.parametrize("shift", [0, 1])
def test_verify_queries_score_their_own_rows_blocks(shift):
    """Verify block (T queries per row) == each query scored alone on its row."""
    generator = torch.Generator().manual_seed(3 + shift)
    rows, per_row, num_blocks, heads, dim, rotary, layer = 3, 3, 96, 2, 32, 16, 1
    pages = -(-(num_blocks * BLOCK + shift) // PAGE)
    table = torch.randperm(rows * pages + 2, generator=generator)[: rows * pages].view(rows, pages)
    index_rows = torch.randn(
        (rows * pages + 2) * ROWS_PER_UNIT, dim, generator=generator
    ).to(torch.bfloat16)
    cache = _IndexCache(table, index_rows)
    base = torch.tensor([200, 9, 301])
    positions = (base[:, None] + torch.arange(per_row)).reshape(-1)
    queries = torch.randn(rows * per_row, heads, dim, generator=generator).to(torch.bfloat16)
    weight = (torch.randn(dim, generator=generator) * 0.1).to(torch.bfloat16)
    angles = torch.arange(num_blocks)[:, None] * BLOCK * torch.rand(rotary // 2, generator=generator)
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)

    row_tables = scores_ops.index_page_rows(cache, rows, num_blocks, BLOCK, shift=shift)
    verify_tables = indexing.verify_rows(row_tables, per_row)
    got = scores_ops.block_scores(
        index_rows, verify_tables, layer, queries, positions, weight, EPS, cos, sin, BLOCK,
        shift=shift,
    )
    assert got.shape == (rows * per_row, num_blocks)
    for query in range(rows * per_row):
        row = query // per_row
        alone = scores_ops.block_scores(
            index_rows, row_tables[row : row + 1], layer, queries[query : query + 1],
            positions[query : query + 1], weight, EPS, cos, sin, BLOCK,
            shift=shift,
        )
        torch.testing.assert_close(got[query : query + 1], alone)


def test_verify_queries_read_their_own_rows_pages():
    """sparse_pages with T queries per row: query r * T + t uses row r's pages."""
    geometry = indexing.QsaGeometry(
        block=4, top_blocks=2, index_dim=8, softmax_scale=1.0,
        num_heads=2, num_kv_heads=1, head_dim=8, pages_per_unit=64,
    )
    rows, per_row = 3, 3

    def kv_unit_pages(positions, layer):
        assert positions.shape[0] == rows and layer == 0
        row = torch.arange(rows)[:, None]
        return 1000 * (row + 1) + torch.div(positions, 128, rounding_mode="floor")

    cache = SimpleNamespace(
        groups=(SimpleNamespace(slab_ids=torch.zeros(rows, 1)),), kv_unit_pages=kv_unit_pages
    )
    base = torch.tensor([200, 9, 130])
    positions = (base[:, None] + torch.arange(per_row)).reshape(-1)
    count = rows * per_row
    selected = torch.tensor([[0, 1]] * count)
    counts = torch.full((count,), 2)
    indptr, pages, _ = indexing.sparse_pages(cache, selected, counts, positions, geometry)
    for query in range(count):
        row = query // per_row
        listed = pages[int(indptr[query]) : int(indptr[query + 1])]
        units = torch.div(listed, geometry.pages_per_unit, rounding_mode="floor")
        assert ((units // 1000) == row + 1).all(), (query, listed.tolist())


# --------------------------------------------------------------- MTP prompt KV
@pytest.mark.parametrize(
    "rows",
    [
        [(0, 1)],  # single-token fresh prompt: no prefill MTP pass
        [(0, 5)],  # one fresh prompt
        [(3, 4)],  # a later chunk
        [(4096, 1)],  # single-token suffix after a prefix-cache hit
        [(0, 1), (7, 3), (0, 4), (2, 1)],  # fresh single token, chunks
        [(0, 3), (0, 1), (0, 6)],  # fresh rows with a 1-token row omitted
    ],
)
def test_draft_prefill_plan_pairs_stream_at_p_with_token_after(rows):
    """Every pass at logical position p reads the stream at p and the token at
    p + 1, writing shifted MTP physical slot p + 1 strictly inside each row's
    writable prefill lease [context, context + length - 1] (never touching
    shared prefix slots < context and never exceeding the prefill lease)."""
    contexts = [context for context, _ in rows]
    lengths = [length for _, length in rows]
    ends = list(itertools.accumulate(lengths))
    starts = [end - length for end, length in zip(ends, lengths, strict=True)]
    count, total = len(rows), ends[-1]
    token_row = [row for row, length in enumerate(lengths) for _ in range(length)]
    token_position = [
        contexts[row] + token - starts[row] for token, row in enumerate(token_row)
    ]
    plan = packing.draft_prefill_plan(starts, ends, contexts)

    previous = [(row, contexts[row] - 1) for row in range(count)]
    streams = previous + [(token_row[i], token_position[i]) for i in range(total)]
    ids = [(token_row[i], token_position[i]) for i in range(total)]

    expected_rows = tuple(
        row for row, (context, length) in enumerate(rows) if context > 0 or length > 1
    )
    assert plan.rows == expected_rows
    assert len(plan.spans) == len(plan.firsts) == len(plan.rows)
    assert len(plan.ids) == len(plan.streams) == len(plan.positions)
    if not expected_rows:
        assert plan.ids == ()
        return
    assert plan.spans[0][0] == 0 and plan.spans[-1][1] == len(plan.ids)
    seen = set()
    for span_index, (row, (first, last)) in enumerate(zip(plan.rows, plan.spans, strict=True)):
        assert plan.firsts[span_index] == max(contexts[row] - 1, 0)
        for entry in range(first, last):
            position = plan.positions[entry]
            assert position == plan.firsts[span_index] + entry - first
            assert ids[plan.ids[entry]] == (row, position + 1), (entry, plan)
            assert streams[plan.streams[entry]] == (row, position), (entry, plan)
            physical = position + 1
            assert contexts[row] <= physical < contexts[row] + lengths[row]
            seen.add((row, position))
        if span_index + 1 < len(plan.spans):
            assert plan.spans[span_index + 1][0] == last
    expected = {
        (row, position)
        for row in expected_rows
        for position in range(max(contexts[row] - 1, 0), contexts[row] + lengths[row] - 1)
    }
    assert seen == expected
    assert len(plan.ids) == len(expected)
