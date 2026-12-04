"""K1's split plan (sm90/k1_sparse_mla.py) on the host, no GPU: the row-count-invariant plan of decode-sized calls.

A row's bits depend on K1's key partition (each split rounds P to BF16 against its own running max), so every call
with at most INVARIANT_ROWS rows must take the same partition for a given number of key tiles, while larger calls keep
the per-call plan. The GPU evidence is in test_lane_m_dp2iso_gpu.py.
"""

from __future__ import annotations

import pytest

k1 = pytest.importorskip("resin_models_cuda.deepseek_v41.sm90.k1_sparse_mla")

SMS = 132  # H200
TILES = (1, 2, 4, 5, 9, 20, 37)


# H200, one call of K1: the partitions within 1 us of the fastest measured one, by key tiles and row count (every
# partition of 4, 5 and 20 tiles timed at these row counts; kar/k1_plan_fit.py fits the cost constants to them).
MEASURED_FASTEST = {
    4: {1: {(4, 1)}, 2: {(4, 1)}, 4: {(4, 1)}, 8: {(4, 1)}, 12: {(4, 1)}, 16: {(4, 1)}, 24: {(4, 1)},
        32: {(4, 1), (2, 2)}, 48: {(2, 2)}, 64: {(1, 4), (2, 2)}, 96: {(1, 4)}, 128: {(1, 4)}, 256: {(1, 4)}},
    5: {1: {(5, 1)}, 2: {(5, 1)}, 4: {(5, 1)}, 8: {(5, 1)}, 12: {(5, 1)}, 16: {(5, 1)}, 24: {(3, 2), (5, 1)},
        32: {(3, 2)}, 48: {(2, 3)}, 64: {(2, 3), (1, 5)}, 96: {(1, 5)}, 128: {(1, 5)}, 256: {(1, 5)}},
    20: {1: {(10, 2)}, 2: {(10, 2)}, 4: {(10, 2)}, 8: {(10, 2), (7, 3)}, 12: {(10, 2), (7, 3)}, 16: {(7, 3)},
         24: {(5, 4)}, 32: {(4, 5)}, 48: {(2, 10)}, 64: {(2, 10)}, 96: {(1, 20)}, 128: {(1, 20)}, 256: {(1, 20)}},
}


@pytest.fixture
def settings():
    saved = (k1.PLAN_MODE, k1.INVARIANT_ROWS, k1.SPLIT_OVERRIDE)
    yield k1
    k1.PLAN_MODE, k1.INVARIANT_ROWS, k1.SPLIT_OVERRIDE = saved


def test_per_call_plan_is_a_measured_fastest_partition():
    for n_tiles, by_rows in MEASURED_FASTEST.items():
        for rows, fastest in by_rows.items():
            assert k1._plan(rows, n_tiles, SMS) in fastest, (n_tiles, rows)


def test_partitions_cover_every_tile_once():
    for n_tiles in range(1, 41):
        parts = k1._partitions(n_tiles)
        assert len(parts) == len(set(parts))
        for splits, tps in parts:
            assert (splits - 1) * tps < n_tiles <= splits * tps  # every split has a tile, together all tiles


@pytest.mark.parametrize("bound", [4, 8, 16, 32, 64, 96, 384])
def test_decode_sized_calls_share_one_partition_per_tile_count(settings, bound):
    settings.PLAN_MODE, settings.INVARIANT_ROWS, settings.SPLIT_OVERRIDE = "invariant", bound, None
    for n_tiles in TILES:
        plans = {settings._select_plan(rows, n_tiles, SMS) for rows in range(1, bound + 1)}
        assert len(plans) == 1, (bound, n_tiles, plans)
        assert plans == {settings._invariant_plan_for(bound, n_tiles, SMS)}
        assert plans.pop() in settings._partitions(n_tiles)
        for rows in (bound + 1, 2 * bound, 2048):  # larger calls (prefill chunks) keep the per-call plan
            assert settings._select_plan(rows, n_tiles, SMS) == settings._plan(rows, n_tiles, SMS)


def test_the_invariant_partition_minimises_the_worst_relative_cost_model_regret():
    for bound in (8, 32, 64, 96, 128):
        for n_tiles in TILES:
            sizes = range(1, bound + 1)

            def regret(part, sizes=sizes, n_tiles=n_tiles):
                return max(k1._plan_cost(r, *part, SMS) / k1._plan_cost(r, *k1._plan(r, n_tiles, SMS), SMS) - 1.0
                           for r in sizes)

            chosen = k1._invariant_plan_for(bound, n_tiles, SMS)
            assert regret(chosen) == min(regret(p) for p in k1._partitions(n_tiles))


@pytest.mark.parametrize("bound, n_tiles, measured_best", [
    # The fixed partition with the smallest worst relative regret over the measured row counts up to the bound
    # (MEASURED_FASTEST's timings); 20 tiles = 128 window + 512 top-k keys, 4 = the window alone, 5 = a draft call.
    (32, 20, (4, 5)), (64, 20, (4, 5)), (128, 20, (3, 7)), (256, 20, (3, 7)),
    (32, 4, (4, 1)), (64, 4, (2, 2)), (128, 4, (1, 4)),
    (32, 5, (3, 2)), (64, 5, (2, 3)), (128, 5, (1, 5)),
])
def test_the_invariant_partition_is_the_measured_best(bound, n_tiles, measured_best):
    assert k1._invariant_plan_for(bound, n_tiles, SMS) == measured_best


def test_rows_mode_and_split_override_keep_their_meaning(settings):
    settings.PLAN_MODE, settings.INVARIANT_ROWS, settings.SPLIT_OVERRIDE = "rows", 64, None
    for rows in (1, 8, 12, 64):
        assert settings._select_plan(rows, 20, SMS) == settings._plan(rows, 20, SMS)
    settings.SPLIT_OVERRIDE = 5
    assert {settings._select_plan(rows, 20, SMS) for rows in (1, 8, 12, 64, 2048)} == {(5, 4)}


def test_the_runner_bound_is_positive_and_an_environment_pin_wins(settings, monkeypatch):
    with pytest.raises(ValueError):
        settings.set_invariant_rows(0)
    monkeypatch.setattr(settings, "_PLANNED", False)
    monkeypatch.setattr(settings, "_INVARIANT_ROWS_PINNED", False)
    settings.set_invariant_rows(48)
    assert settings.INVARIANT_ROWS == 48
    monkeypatch.setattr(settings, "_INVARIANT_ROWS_PINNED", True)
    settings.set_invariant_rows(16)
    assert settings.INVARIANT_ROWS == 48


def test_the_bound_cannot_change_once_a_call_was_planned(settings, monkeypatch):
    """Graphs captured before keep their partition: a second runner with another bound must fail, not re-plan."""
    monkeypatch.setattr(settings, "_INVARIANT_ROWS_PINNED", False)
    monkeypatch.setattr(settings, "_PLANNED", False)
    settings.set_invariant_rows(64)
    monkeypatch.setattr(settings, "_PLANNED", True)
    settings.set_invariant_rows(64)  # the same bound again (a twin runner) is fine
    with pytest.raises(RuntimeError, match="already planned"):
        settings.set_invariant_rows(128)
    assert settings.INVARIANT_ROWS == 64
