"""CPU checks of Qwen4's packed prompt forward against one forward per row.

Every place where packed rows could see each other or the wrong saved state is
compared with the per-row form it replaces: causal convolutions with a state prefix
(GDN short conv, PLE dilated conv), the n-gram shifts, each row's new state, and the
per-token page lookup that addresses KV / index-key writes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"qwen4_{name}_under_test", _ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


packing = _load("packing")
indexing = _load("indexing")
PackedRows = packing.PackedRows

# Lengths shorter than, equal to and longer than every state length, one-token rows.
ROW_LENGTHS = [(5, 1, 17, 2, 9, 1, 3)]


def _rows(lengths):
    rows, start = [], 0
    for length in lengths:
        rows.append((start, start + length))
        start += length
    return rows


@pytest.mark.parametrize("lengths", ROW_LENGTHS)
@pytest.mark.parametrize(("kernel", "dilation"), [(4, 1), (4, 3)])
def test_packed_causal_conv_matches_each_row(lengths, kernel, dilation):
    torch.manual_seed(0)
    channels = 6
    state = (kernel - 1) * dilation
    conv = torch.nn.Conv1d(
        channels, channels, kernel, groups=channels, dilation=dilation, bias=False
    ).double()
    rows = _rows(lengths)
    packed = PackedRows(rows, "cpu")
    tokens = torch.randn(1, packed.tokens, channels, dtype=torch.float64)
    states = torch.randn(len(rows), channels, state, dtype=torch.float64)
    with torch.no_grad():
        outputs, tails = packed.layout(state).causal_conv(tokens, states, conv)
        for row, (start, end) in enumerate(rows):
            # The per-row form (Qwen4 GDN / PLE prompt code before packing).
            window = torch.cat((states[row : row + 1], tokens[:, start:end].transpose(1, 2)), -1)
            expected = conv(window).transpose(1, 2)
            torch.testing.assert_close(outputs[:, start:end], expected, rtol=0, atol=1e-12)
            torch.testing.assert_close(tails[row], window[0, :, -state:], rtol=0, atol=0)


@pytest.mark.parametrize("lengths", ROW_LENGTHS)
def test_packed_ngram_shifts_match_each_row(lengths):
    eos = 7
    rows = _rows(lengths)
    packed = PackedRows(rows, "cpu")
    generator = torch.Generator().manual_seed(1)
    token_ids = torch.randint(0, 9, (1, packed.tokens), generator=generator)
    context = torch.randint(0, 9, (len(rows), 2), generator=generator)
    context[0] = eos  # a fresh row
    current, previous, second, history = packed.ngram_shifts(token_ids, context, eos)
    for row, (start, end) in enumerate(rows):
        ids = token_ids[:, start:end]
        expected = indexing.ngram_token_shifts(ids, context[row : row + 1], eos)
        for got, want in zip((current, previous, second), expected, strict=True):
            assert torch.equal(got[:, start:end], want)
        assert torch.equal(
            history[row], torch.cat((context[row], ids[0]))[-2:]
        )


def _one_row_locations(slab_ids, slotnums, first, positions, block):
    """``slab_locations`` for a one-row table (the per-row prompt path)."""
    logical = torch.div(positions, block, rounding_mode="floor")
    columns = logical - first
    width = slab_ids.shape[0]
    gather = columns.clamp(0, width - 1)
    valid = (columns >= 0) & (columns < width) & (positions >= 0)
    return (
        torch.where(valid, slab_ids[gather], 0),
        torch.where(valid, slotnums[gather], 0),
        torch.where(valid, positions.remainder(block), 0),
    )


def test_packed_token_locations_use_each_rows_page_table():
    block, width = 8, 4
    lengths = (11, 1, 20, 3)
    contexts = (0, 21, 5, 9)  # prompt chunks and a one-token row, mid-page starts
    first = torch.tensor([0, 1, 0, 1], dtype=torch.int32)  # rows that dropped a page
    rows = _rows(lengths)
    packed = PackedRows(rows, "cpu")
    # Distinct slabs and slots for every (row, column): any row mix-up shows.
    slab_ids = (torch.arange(len(rows) * width, dtype=torch.int32) + 3).view(len(rows), width)
    slotnums = (torch.arange(len(rows) * width, dtype=torch.int32) * 7 % 5).view(len(rows), width)
    group = SimpleNamespace(
        slab_ids=slab_ids, slotnums=slotnums, first_blocks=first, live_state=False
    )
    positions = torch.cat(
        [torch.arange(context, context + length) for context, length in zip(contexts, lengths)]
    )
    got = packing.packed_slab_locations(group, packed.token_rows, positions[None], block)
    for row, (start, end) in enumerate(rows):
        expected = _one_row_locations(
            slab_ids[row], slotnums[row], first[row].long(), positions[start:end], block
        )
        for value, want in zip(got, expected, strict=True):
            assert value.shape == (1, packed.tokens)
            assert torch.equal(value[0, start:end].long(), want.long())
    # Every token resolved inside its own row's lease (the check is not vacuous).
    assert bool((got[0] > 0).all())


def test_packed_rows_reject_gaps_and_empty_rows():
    with pytest.raises(ValueError):
        PackedRows([(0, 2), (3, 5)], "cpu")
    with pytest.raises(ValueError):
        PackedRows([(0, 2), (2, 2)], "cpu")
    with pytest.raises(ValueError):
        PackedRows([], "cpu")


def test_packed_conv_rejects_a_wrong_receptive_field():
    packed = PackedRows(_rows((4, 2)), "cpu")
    conv = torch.nn.Conv1d(2, 2, 4, groups=2, bias=False)
    with torch.no_grad(), pytest.raises(ValueError):
        packed.layout(2).causal_conv(torch.randn(1, 6, 2), torch.randn(2, 2, 2), conv)
