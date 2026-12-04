"""Row-partitioned CP plans and their exchange (``cp_partition="rows"``), on CPU.

A fake process group plays every rank: its all-gather concatenates the padded
segments that each rank would contribute, so ``ChunkRows.gather`` is checked
against the full tensor it must rebuild, including uneven and empty segments.
"""

from types import SimpleNamespace

import pytest
import torch

from resin_models_cuda.deepseek_v41.context_parallel import (
    ChunkRows,
    retained_bounds,
    row_bounds,
)


class _AllRanks:
    """all_gather_into_tensor over precomputed per-rank padded segments."""

    def __init__(self, full, bounds):
        self.full, self.bounds = full, bounds
        self.calls = 0

    def all_gather_into_tensor(self, output, local, group=None):
        self.calls += 1
        capacity = local.shape[0]
        for rank, (start, stop) in enumerate(self.bounds):
            block = output[rank * capacity : (rank + 1) * capacity]
            block.zero_()
            block[: stop - start].copy_(self.full[0, start:stop])


def _plan(bounds, rank, full):
    group = SimpleNamespace(size=len(bounds), local_rank=rank, handle=None)
    return ChunkRows(bounds, rank, group, _AllRanks(full, bounds))


def test_row_bounds_are_contiguous_and_balanced():
    assert row_bounds(10, 4) == ((0, 2), (2, 5), (5, 7), (7, 10))
    assert row_bounds(1, 4) == ((0, 0), (0, 0), (0, 0), (0, 1))
    assert row_bounds(0, 2) == ((0, 0), (0, 0))
    for total in (1, 7, 2048, 2049):
        bounds = row_bounds(total, 4)
        assert bounds[0][0] == 0 and bounds[-1][1] == total
        assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
        assert max(b - a for a, b in bounds) - min(b - a for a, b in bounds) <= 1
    with pytest.raises(ValueError):
        row_bounds(-1, 2)
    with pytest.raises(ValueError):
        row_bounds(4, 0)


def test_short_chunks_run_on_the_last_rank():
    assert row_bounds(1023, 4, min_rows=256) == ((0, 0), (0, 0), (0, 0), (0, 1023))
    assert row_bounds(1024, 4, min_rows=256) == row_bounds(1024, 4)
    assert row_bounds(300, 2, min_rows=1) == ((0, 150), (150, 300))
    with pytest.raises(ValueError):
        row_bounds(8, 2, min_rows=0)


def test_retained_rows_stay_on_their_rank():
    bounds = row_bounds(2048, 4)  # 512 rows per rank
    # A 140-row replay suffix lies entirely on the last rank.
    assert retained_bounds(bounds, 1908) == ((0, 0), (0, 0), (0, 0), (0, 140))
    # A placeholder (the last row only).
    assert retained_bounds(bounds, 2047) == ((0, 0), (0, 0), (0, 0), (0, 1))
    # A suffix that crosses a segment boundary.
    assert retained_bounds(bounds, 1000) == ((0, 0), (0, 24), (24, 536), (536, 1048))
    full = torch.arange(2048.0)[None, :, None]
    for rank in range(4):
        rows = _plan(bounds, rank, full)
        kept = rows.retained_local(1000)
        local = rows.select(full)[:, kept.start : kept.stop]
        retained = rows.retain(1000)
        assert local.shape[1] == retained.local_rows
        assert torch.equal(local, full[:, 1000:][:, retained.start : retained.stop])


@pytest.mark.parametrize(
    "bounds",
    [
        row_bounds(10, 4),
        row_bounds(3, 4),  # empty segments
        ((0, 10), (10, 10)),  # every row on rank 0 (the single-rank reference split)
        ((0, 0), (0, 0), (0, 0), (0, 140)),  # a retained replay suffix
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gather_rebuilds_the_full_chunk_on_every_rank(bounds, dtype):
    total = bounds[-1][1]
    full = torch.randn(1, total, 3, 5).to(dtype)
    for rank in range(len(bounds)):
        rows = _plan(bounds, rank, full)
        assert rows.total == total
        assert rows.capacity == max(b - a for a, b in bounds)
        gathered = rows.gather(rows.select(full).clone())
        assert gathered.dtype == dtype
        assert torch.equal(gathered, full)


def test_every_rank_enters_the_gather_even_without_rows():
    bounds = ((0, 0), (0, 4))
    full = torch.randn(1, 4, 2)
    rows = _plan(bounds, 0, full)
    assert rows.local_rows == 0
    assert torch.equal(rows.gather(full[:, :0]), full)
    assert rows.distributed.calls == 1


def test_gather_rejects_a_segment_of_the_wrong_size():
    rows = _plan(row_bounds(8, 2), 0, torch.zeros(1, 8, 2))
    with pytest.raises(ValueError):
        rows.gather(torch.zeros(1, 3, 2))
    with pytest.raises(ValueError):
        rows.select(torch.zeros(1, 7, 2))


def _rows_runner(size, *, replay_start=None, context=0):
    pytest.importorskip("resin._resin")  # the runner module needs Resin's native core
    from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner

    runner = object.__new__(DeepSeekV41CudaRunner)
    runner.cp_partition, runner.cp_min_rows_per_rank = "rows", 256
    runner.parallel_groups = SimpleNamespace(cp=SimpleNamespace(size=size))
    runner._model = SimpleNamespace(prefill_boundary=20, layers=[None] * 40)
    runner._swa_replay_mode = "compact"
    runner._replay_start = lambda plan, slot, tokens: replay_start
    return runner, SimpleNamespace(context_lengths=[context])


def test_rows_ffn_demands_are_every_rank_segment_and_retained_rows():
    # 2,048 rows over 2 ranks; compact replay keeps rows 1,908.. (140 rows), all on rank 1.
    runner, plan = _rows_runner(2, replay_start=1908)
    assert runner._rows_segments(plan, 0, 2048) == ([1024, 1024], [0, 140])
    assert runner._rows_region_tokens(plan, [(0, 2048)]) == {range(0, 20): 1024, range(20, 40): 140}
    # A chunk below size x min_rows runs on the last rank; without replay every row is kept.
    runner, plan = _rows_runner(4)
    assert runner._rows_segments(plan, 0, 1000) == ([0, 0, 0, 1000], [0, 0, 0, 1000])
