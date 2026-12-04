"""Hot-expert replication from measured routing counts (arc/planner/expert_placement.py)."""
from __future__ import annotations

import pytest

from arc.planner import expert_placement as ep


def test_a_hot_expert_is_replicated_onto_the_least_loaded_rank_and_its_load_split():
    counts = [100, 0, 10, 10, 10, 10, 10, 10]  # expert 0 (rank 0) is hot; 2 experts per rank
    lay = ep.plan_layer(counts, ranks=4, slots=1)
    assert lay["load_before"] == [100, 20, 20, 20]
    assert lay["replicas"][0]["expert"] == 0 and lay["replicas"][0]["to_rank"] in (1, 2, 3)
    assert max(lay["load_after"]) < max(lay["load_before"]) and lay["imbalance_after"] < lay["imbalance_before"]
    assert sum(lay["load_after"]) == pytest.approx(sum(lay["load_before"]))  # routes are moved, never lost


def test_a_balanced_layer_gets_no_replica_and_slots_bound_the_replicas():
    assert ep.plan_layer([5] * 8, ranks=4, slots=4)["replicas"] == []
    hot = [50, 40, 30, 20, 1, 1, 1, 1, 1, 1, 1, 1]
    assert len(ep.plan_layer(hot, ranks=4, slots=1)["replicas"]) <= 3
    many = ep.plan_layer(hot, ranks=4, slots=3)
    assert many["imbalance_after"] <= ep.plan_layer(hot, ranks=4, slots=1)["imbalance_after"]


def test_the_plan_scales_the_measured_skew_by_the_imbalance_it_keeps():
    p = ep.plan([[100, 0, 10, 10, 10, 10, 10, 10], [0] * 8], ranks=4, slots=1, measured_skew_ms=3.0)
    assert p["layers"][1] is None and 0 < p["kept_share"] < 1
    assert p["skew_ms_after_predicted"] == pytest.approx(3.0 * p["kept_share"], rel=1e-3)
    assert ep.replica_memory_gb(4, 43) == pytest.approx(3.04, abs=0.01)
