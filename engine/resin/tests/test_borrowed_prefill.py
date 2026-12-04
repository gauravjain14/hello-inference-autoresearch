"""The borrowed-prefill helper choice (CPU; runs without the compiled extension too).

``resin.backend.borrowed_prefill`` imports nothing from ``resin``. Where the
Rust extension is not built, this module loads it from its file in the source
tree.
"""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import pytest

try:
    from resin.backend import borrowed_prefill as borrowed_module
except ImportError:  # no compiled extension: the module's own file
    _PATH = Path(__file__).resolve().parents[1] / "resin" / "backend" / "borrowed_prefill.py"
    _SPEC = importlib.util.spec_from_file_location("_borrowed_prefill_under_test", _PATH)
    assert _SPEC is not None and _SPEC.loader is not None
    borrowed_module = importlib.util.module_from_spec(_SPEC)
    sys.modules[_SPEC.name] = borrowed_module  # dataclasses resolve the module by name
    _SPEC.loader.exec_module(borrowed_module)
BorrowedPrefill = borrowed_module.BorrowedPrefill
PrefillRecord = borrowed_module.PrefillRecord
assign_helpers = borrowed_module.assign_helpers

ON = BorrowedPrefill(threshold_tokens=8192)
IDLE = PrefillRecord(planned_tokens=0)


def owner(planned=2048, chunk=2048, context=100_000, uncached=50_000, key=7):
    return PrefillRecord(
        planned_tokens=planned, long_chunk=chunk, long_context=context, long_uncached=uncached, long_key=key
    )


def holding(key):
    return PrefillRecord(planned_tokens=0, copy_key=key)


def test_off_by_default():
    assert not BorrowedPrefill().enabled
    assert BorrowedPrefill().max_owners == 1
    assert assign_helpers([owner(), IDLE, IDLE, IDLE], BorrowedPrefill()) == {}


def test_idle_replicas_help_one_long_row():
    assert assign_helpers([IDLE, owner(), IDLE, IDLE], ON) == {1: (0, 2, 3)}


def test_rows_below_the_threshold_are_not_borrowed():
    assert assign_helpers([owner(uncached=8191), IDLE], ON) == {}
    assert assign_helpers([owner(uncached=8192), IDLE], ON) == {0: (1,)}


def test_replicas_with_their_own_prefill_never_help():
    busy = PrefillRecord(planned_tokens=64)
    assert assign_helpers([owner(), busy, busy, IDLE], ON) == {0: (3,)}


def test_segments_keep_the_minimum_row_count():
    # 600 rows: two segments of at least 256 rows, never three.
    assert assign_helpers([owner(planned=600, chunk=600), IDLE, IDLE, IDLE], ON) == {0: (1,)}
    assert assign_helpers([owner(planned=255, chunk=255), IDLE, IDLE], ON) == {}
    fine = BorrowedPrefill(threshold_tokens=8192, min_rows_per_rank=1)
    assert assign_helpers([owner(planned=255, chunk=255), IDLE, IDLE], fine) == {0: (1, 2)}


def test_max_helpers_caps_each_owner():
    capped = BorrowedPrefill(threshold_tokens=8192, max_helpers=1)
    assert assign_helpers([owner(), IDLE, IDLE, IDLE], capped) == {0: (1,)}


def test_a_helper_holding_another_rows_copy_cannot_help():
    assert assign_helpers([owner(key=7), holding(9), IDLE], ON) == {0: (2,)}
    assert assign_helpers([owner(key=7), holding(9)], ON) == {}


def test_a_helper_already_holding_the_copy_is_preferred():
    capped = BorrowedPrefill(threshold_tokens=8192, max_helpers=1)
    assert assign_helpers([owner(key=7), IDLE, IDLE, holding(7)], capped) == {0: (3,)}


def test_one_owner_per_step_by_default():
    records = [owner(planned=2048, key=1), IDLE, owner(planned=6144, key=2), IDLE, IDLE, owner(key=3)]
    assert assign_helpers(records, ON) == {2: (1, 3, 4)}


def test_owners_take_helpers_in_turn_largest_load_first():
    records = [
        owner(planned=2048, key=1),
        IDLE,
        owner(planned=6144, key=2),
        IDLE,
        IDLE,
        owner(planned=2048, context=400_000, key=3),
    ]
    three = BorrowedPrefill(threshold_tokens=8192, max_owners=3)
    # Order: replica 2 (most tokens), replica 5 (same tokens as 0, deeper history), replica 0.
    assert assign_helpers(records, three) == {2: (1,), 5: (3,), 0: (4,)}
    two = BorrowedPrefill(threshold_tokens=8192, max_owners=2)
    assert assign_helpers(records, two) == {2: (1, 4), 5: (3,)}


def test_every_helper_is_idle_eligible_and_used_once():
    rng = random.Random(0)
    for _ in range(500):
        records = []
        for _ in range(rng.randint(1, 8)):
            if rng.random() < 0.4:
                records.append(PrefillRecord(planned_tokens=0, copy_key=rng.choice([0, 0, 1, 2, 3])))
            else:
                chunk = rng.choice([0, 128, 512, 2048])
                planned = max(1, chunk + rng.choice([0, 64, 2048]))
                records.append(
                    PrefillRecord(
                        planned_tokens=planned,
                        long_chunk=chunk,
                        long_context=rng.randint(0, 10**6),
                        long_uncached=chunk + rng.randint(0, 50_000),
                        long_key=rng.choice([1, 2, 3]) if chunk else 0,
                    )
                )
        settings = BorrowedPrefill(threshold_tokens=rng.choice([1, 4096, 8192]), max_owners=rng.randint(1, 4))
        result = assign_helpers(records, settings)
        assert len(result) <= settings.max_owners
        helpers = [helper for chosen in result.values() for helper in chosen]
        assert len(helpers) == len(set(helpers))
        for owner_index, chosen in result.items():
            record = records[owner_index]
            assert record.long_uncached >= settings.threshold_tokens
            assert (len(chosen) + 1) * settings.min_rows_per_rank <= record.long_chunk
            assert list(chosen) == sorted(chosen)
            for helper in chosen:
                assert records[helper].planned_tokens == 0
                assert records[helper].copy_key in (0, record.long_key)
        assert result == assign_helpers(list(records), settings)  # same table, same answer


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold_tokens": 0},
        {"threshold_tokens": True},
        {"threshold_tokens": 8192, "min_rows_per_rank": 0},
        {"threshold_tokens": 8192, "max_owners": 0},
        {"threshold_tokens": 8192, "max_helpers": 0},
    ],
)
def test_settings_are_validated(kwargs):
    with pytest.raises(ValueError):
        BorrowedPrefill(**kwargs)


def test_records_are_validated():
    with pytest.raises(ValueError):
        PrefillRecord(planned_tokens=-1)
    with pytest.raises(ValueError):
        PrefillRecord(planned_tokens=100, long_chunk=200, long_uncached=200, long_key=1)
    with pytest.raises(ValueError):
        PrefillRecord(planned_tokens=200, long_chunk=200, long_uncached=100, long_key=1)
    with pytest.raises(ValueError):
        PrefillRecord(planned_tokens=200, long_chunk=200, long_uncached=200)  # a long row needs a key
    with pytest.raises(ValueError):
        PrefillRecord(planned_tokens=200, long_key=1)  # only a long row has a key
