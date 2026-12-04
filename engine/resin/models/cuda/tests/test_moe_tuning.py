"""CPU contracts of the measured MoE tuning table (resin_models_cuda.moe_tuning, setting ARC_MOE_TUNING_TABLE)."""

import json

import pytest

from resin_models_cuda import moe_tuning
from resin_models_cuda.moe_tuning import UNBOUNDED, Applied, splice

A = {"block_shape": (64, 128, 128), "warp_shape": (64, 32, 128), "use_stream_k": False}
B = {"block_shape": (16, 128, 128), "warp_shape": (16, 32, 128), "use_stream_k": False}
C = {"block_shape": (128, 128, 128), "warp_shape": (128, 32, 128), "use_stream_k": False}
M = {"block_shape": (32, 64, 128), "warp_shape": (32, 16, 128), "use_stream_k": False}


def _lookup(tuning, m):
    """Humming's rule: the entry with lower < m <= upper."""
    hits = [config for lower, upper, config in tuning if lower < m <= upper]
    assert len(hits) == 1, (m, tuning)
    return hits[0]


def _contiguous(tuning):
    return tuning[0][0] == 0 and tuning[-1][1] == UNBOUNDED and all(
        a[1] == b[0] for a, b in zip(tuning, tuning[1:]))


HEURISTIC = [[0, 64, B], [64, 1024, A], [1024, UNBOUNDED, C]]


def test_splice_replaces_only_the_measured_range():
    out = splice(HEURISTIC, [(32, 96, M)])
    assert _contiguous(out)
    for m in (1, 32, 97, 1024, 1025, 70000):
        assert _lookup(out, m) is _lookup(HEURISTIC, m)
    for m in (33, 64, 65, 96):
        assert _lookup(out, m) is M


def test_splice_of_nothing_is_the_heuristic_list_and_never_mutates_it():
    before = json.dumps(HEURISTIC)
    assert splice(HEURISTIC, []) == HEURISTIC
    splice(HEURISTIC, [(0, UNBOUNDED, M)])
    assert json.dumps(HEURISTIC) == before  # Humming lru-caches the list it returns


def test_splice_covering_whole_entries_and_the_tail():
    out = splice(HEURISTIC, [(0, 64, M), (2048, UNBOUNDED, A)])
    assert _contiguous(out)
    assert _lookup(out, 1) is M and _lookup(out, 64) is M and _lookup(out, 65) is A
    assert _lookup(out, 2048) is C and _lookup(out, 2049) is A


@pytest.mark.parametrize("bad", [[(10, 10, M)], [(-1, 5, M)], [(0, UNBOUNDED + 1, M)], [(0, 50, M), (40, 60, A)]])
def test_splice_refuses_empty_out_of_range_or_overlapping_ranges(bad):
    with pytest.raises(ValueError):
        splice(HEURISTIC, bad)


def _table(tmp_path, entries, device="NVIDIA H200", humming="0.1.19"):
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"schema": 1, "device": device, "humming": humming, "entries": entries}))
    return path


def _entry(lower, upper, config, layer="L13", batch_invariant=True, gemm="w13"):
    return {"gemm": gemm, "layer": layer, "batch_invariant": batch_invariant, "lower": lower, "upper": upper,
            "config": config, "us": 10.0, "heuristic_us": 12.0, "finding": f"moe-tile/{gemm}/{lower}-{upper}"}


def _run(table, layer="L13", batch_invariant=True, device="NVIDIA H200", humming="0.1.19"):
    applied = Applied()
    tuning = moe_tuning.measured_tuning(HEURISTIC, gemm="w13", layer=layer, batch_invariant=batch_invariant,
                                        device=device, humming=humming, table=table, applied=applied)
    return tuning, applied


def test_setting_off_is_the_heuristic_list(monkeypatch):
    monkeypatch.delenv(moe_tuning.SETTING, raising=False)
    assert moe_tuning.table_from_setting() is None
    tuning, applied = _run(None)
    assert tuning is HEURISTIC and applied == Applied()


def test_matching_entries_apply_and_are_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv(moe_tuning.SETTING, str(_table(tmp_path, [_entry(32, 96, M)])))
    table = moe_tuning.table_from_setting()
    tuning, applied = _run(table)
    assert _lookup(tuning, 50) == json.loads(json.dumps(M)) and _lookup(tuning, 97) is A  # as read from JSON
    assert applied.entries == [("w13", 32, 96, "moe-tile/w13/32-96")] and applied.sha256 == table.sha256


@pytest.mark.parametrize("change", [{"layer": "L2"}, {"batch_invariant": False}, {"device": "NVIDIA H100 80GB HBM3"},
                                    {"humming": "0.1.20"}])
def test_entries_for_another_layer_mode_gpu_or_humming_do_not_apply(tmp_path, change):
    table = moe_tuning.load(_table(tmp_path, [_entry(32, 96, M)]))
    tuning, applied = _run(table, **change)
    assert tuning is HEURISTIC and applied.entries == [] and applied.table == table.path


def test_unused_table_warns(tmp_path):
    table = moe_tuning.load(_table(tmp_path, [_entry(32, 96, M)]))
    _, applied = _run(table, layer="other")
    with pytest.warns(RuntimeWarning, match="no entry"):
        moe_tuning.warn_if_unused(table, applied, device="NVIDIA H200", humming="0.1.19")


@pytest.mark.parametrize("data", [
    {"schema": 2, "device": "x", "humming": "y", "entries": []},
    {"schema": 1, "device": "", "humming": "y", "entries": []},
    {"schema": 1, "device": "x", "humming": "y", "entries": [{"gemm": "w13"}]},
    {"schema": 1, "device": "x", "humming": "y", "entries": [_entry(0, 10, {"num_stages": 4})]},
    {"schema": 1, "device": "x", "humming": "y", "entries": [_entry(0, 50, M), _entry(40, 60, A)]},
])
def test_malformed_tables_raise(tmp_path, data):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        moe_tuning.load(path)


def test_a_missing_table_file_raises(tmp_path, monkeypatch):
    monkeypatch.setenv(moe_tuning.SETTING, str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        moe_tuning.table_from_setting()


def test_reduction_class_separates_what_can_change_rounding():
    same_k = dict(A, block_shape=(16, 64, 128), num_stages=5, num_ctas_per_sm=2)
    assert moe_tuning.reduction_class(A) == moe_tuning.reduction_class(same_k)
    for change in ({"use_stream_k": True}, {"use_f16_accum": True}, {"block_shape": (64, 128, 64)},
                   {"warp_shape": (64, 32, 64)}, {"mma_type": "mma"}):
        assert moe_tuning.reduction_class(A) != moe_tuning.reduction_class(dict(A, **change))


def test_a_bare_name_is_a_table_shipped_with_the_package(monkeypatch):
    """ARC_MOE_TUNING_TABLE=<file name> reads resin_models_cuda/tuning/<file name>: Inkling's measured H200 table loads,
    each entry inside Humming's last range (above 62,848 routes) and checked bit-identical when it was measured."""
    name = "inkling2_h200_humming-0.1.19.json"
    monkeypatch.setenv(moe_tuning.SETTING, name)
    table = moe_tuning.table_from_setting()
    assert table.path == str(moe_tuning.TABLES / name)
    assert table.device == "NVIDIA H200" and table.humming == "0.1.19"
    assert {e.gemm for e in table.entries} == {"w13", "w2"}
    for e in table.entries:
        assert (e.lower, e.upper) == (62848, 131072) and e.us < e.heuristic_us
        assert e.config["block_shape"][0] == 176 and not e.batch_invariant
        assert moe_tuning.reduction_class(e.config)[1:] == (64, 64, False, False)
