"""CPU contracts of how the Hopper MoE port (ARC_HOPPER_MOE=vllm) chooses its Humming kernel configs: Humming's
heuristic tuning lists by default, a measured table's entries when ARC_MOE_TUNING_TABLE names one. Humming is
replaced by a stub; the GPU side (each config's outputs) is tests/test_moe_tuning_gpu.py."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from resin_models_cuda import moe_tuning
from resin_models_cuda.moe_tuning import UNBOUNDED

SMALL = {"block_shape": [16, 128, 128], "warp_shape": [16, 32, 128], "use_stream_k": False}
LARGE = {"block_shape": [64, 128, 128], "warp_shape": [64, 32, 128], "use_stream_k": False}
MEASURED = {"block_shape": [32, 64, 128], "warp_shape": [32, 16, 128], "use_stream_k": False, "num_stages": 5}


class _Layer:
    def __init__(self, name):
        self.name = name

    def to_str(self):
        return self.name


@pytest.fixture
def humming(monkeypatch):
    """humming.tune.get_heuristics_config as a stub: one list per layer, recorded calls."""
    calls = []

    def get_heuristics_config(*, layer_config, use_f16_accum, use_batch_invariant, gemm_type):
        calls.append((layer_config.name, use_f16_accum, use_batch_invariant, gemm_type))
        return [[0, 256, SMALL], [256, UNBOUNDED, LARGE]]

    package, tune = ModuleType("humming"), ModuleType("humming.tune")
    tune.get_heuristics_config = get_heuristics_config
    package.tune = tune
    monkeypatch.setitem(sys.modules, "humming", package)
    monkeypatch.setitem(sys.modules, "humming.tune", tune)
    from resin_models_cuda.deepseek_v41 import vllm_moe

    monkeypatch.setattr(vllm_moe, "humming_version", lambda: "0.1.19")
    moe_tuning._load_once.cache_clear()
    return SimpleNamespace(calls=calls)


def _experts(deterministic=True):
    from resin_models_cuda.deepseek_v41.vllm_moe import VllmHummingExperts

    experts = object.__new__(VllmHummingExperts)  # the tuning choice alone: no weights, no GPU
    experts.w13_config, experts.w2_config = _Layer("L13"), _Layer("L2")
    experts.deterministic = deterministic
    return experts


def _write_table(tmp_path, entries, device="NVIDIA H200"):
    path = tmp_path / "moe_table.json"
    path.write_text(json.dumps({"schema": 1, "device": device, "humming": "0.1.19", "entries": entries}))
    return str(path)


def _entry(layer, lower, upper, batch_invariant=True):
    return {"gemm": layer, "layer": layer, "batch_invariant": batch_invariant, "lower": lower, "upper": upper,
            "config": MEASURED, "us": 80.0, "heuristic_us": 100.0, "finding": f"moe-tile/{layer}/{lower}-{upper}"}


def test_without_a_table_the_lists_are_humming_heuristics_as_vllm_asks_for_them(humming, monkeypatch):
    monkeypatch.delenv(moe_tuning.SETTING, raising=False)
    experts = _experts()
    w13, w2 = experts._tunings("NVIDIA H200")
    assert w13 == w2 == [[0, 256, SMALL], [256, UNBOUNDED, LARGE]]
    assert humming.calls == [("L13", False, True, "indexed"), ("L2", False, True, "indexed")]
    assert experts.tuning_applied == moe_tuning.Applied()


def test_a_table_replaces_only_its_measured_ranges_of_its_own_layer(humming, monkeypatch, tmp_path):
    monkeypatch.setenv(moe_tuning.SETTING, _write_table(tmp_path, [_entry("L13", 64, 128)]))
    experts = _experts()
    w13, w2 = experts._tunings("NVIDIA H200")
    assert w13 == [[0, 64, SMALL], [64, 128, MEASURED], [128, 256, SMALL], [256, UNBOUNDED, LARGE]]
    assert w2 == [[0, 256, SMALL], [256, UNBOUNDED, LARGE]]
    assert experts.tuning_applied.entries == [("w13", 64, 128, "moe-tile/L13/64-128")]


def test_entries_measured_in_the_other_mode_or_on_another_gpu_do_not_apply(humming, monkeypatch, tmp_path):
    monkeypatch.setenv(moe_tuning.SETTING, _write_table(tmp_path, [_entry("L13", 64, 128, batch_invariant=False)]))
    with pytest.warns(RuntimeWarning, match="no entry"):
        w13, _ = _experts(deterministic=True)._tunings("NVIDIA H200")
    assert w13 == [[0, 256, SMALL], [256, UNBOUNDED, LARGE]]
    monkeypatch.setenv(moe_tuning.SETTING, _write_table(tmp_path, [_entry("L13", 64, 128)], device="NVIDIA H100"))
    moe_tuning._load_once.cache_clear()
    with pytest.warns(RuntimeWarning, match="no entry"):
        w13, _ = _experts()._tunings("NVIDIA H200")
    assert w13 == [[0, 256, SMALL], [256, UNBOUNDED, LARGE]]


def test_the_tuning_entry_and_route_block_follow_the_spliced_list(humming, monkeypatch, tmp_path):
    from resin_models_cuda.deepseek_v41.vllm_moe import VllmHummingExperts

    monkeypatch.setenv(moe_tuning.SETTING, _write_table(tmp_path, [_entry("L13", 64, 128)]))
    w13, _ = _experts()._tunings("NVIDIA H200")
    assert VllmHummingExperts._block_size(w13, 100) == 32
    assert VllmHummingExperts._block_size(w13, 64) == 16 and VllmHummingExperts._block_size(w13, 300) == 64


# ARC_MOE_TILE_ROWS: what selects each call's tuning entry.


def test_tile_rows_setting(monkeypatch):
    from resin_models_cuda.deepseek_v41.vllm_moe import tile_rows

    monkeypatch.delenv("ARC_MOE_TILE_ROWS", raising=False)
    assert tile_rows() == "padded"  # vLLM's rule, the default
    monkeypatch.setenv("ARC_MOE_TILE_ROWS", "routed")
    assert tile_rows() == "routed"
    monkeypatch.setenv("ARC_MOE_TILE_ROWS", "real")
    with pytest.raises(ValueError, match="ARC_MOE_TILE_ROWS"):
        tile_rows()


def _planner(monkeypatch, tile_rows, capturing=False):
    """An EP4 rank (experts 96..191 of 384, top-6) whose plan records the route block it aligns to."""
    import torch

    from resin_models_cuda.deepseek_v41 import vllm_moe

    blocks = []

    def align(topk_ids, block_size, num_experts, expert_map, num_local, *, return_scatter_idx=False):
        blocks.append(block_size)
        out = (torch.zeros(1), torch.zeros(1), torch.zeros(1))
        return (*out, torch.zeros(1)) if return_scatter_idx else out

    monkeypatch.setattr(vllm_moe, "moe_align_block_size", align)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    experts = object.__new__(vllm_moe.VllmHummingExperts)
    experts.start, experts.num_local, experts.num_experts, experts.num_sms = 96, 96, 384, 132
    experts.expert_map = torch.full((384,), -1, dtype=torch.int32)
    tuning = [[0, 4, SMALL], [4, UNBOUNDED, LARGE]]  # block 16 up to 4 routes, 64 above
    experts.w13_tuning = experts.w2_tuning = tuning
    experts.tile_rows = tile_rows
    return experts, blocks


def _padded_receive():
    """A fixed-capacity receive buffer: 4 ranks x capacity 2 = 8 rows, one real row with 3 local routes; padding
    rows carry the id num_experts (384)."""
    import torch

    ids = torch.full((8, 6), 384, dtype=torch.int32)
    ids[0] = torch.tensor([100, 101, 150, 7, 300, 20])
    return ids


def test_padded_rule_counts_every_received_row(monkeypatch):
    experts, blocks = _planner(monkeypatch, "padded")
    plan = experts.plan(_padded_receive())
    assert plan.valid_shape_m == 12 and blocks == [64]  # ceil(8 * 6 * 96 / 384)


def test_routed_rule_counts_this_ranks_routes(monkeypatch):
    experts, blocks = _planner(monkeypatch, "routed")
    plan = experts.plan(_padded_receive())
    assert plan.valid_shape_m == 3 and blocks == [16]
    assert experts.local_routes(_padded_receive()) == 3


def test_routed_rule_keeps_the_padded_rule_while_a_graph_is_captured(monkeypatch):
    experts, blocks = _planner(monkeypatch, "routed", capturing=True)
    plan = experts.plan(_padded_receive())
    assert plan.valid_shape_m == 12 and blocks == [64] and experts.padded_in_capture == 1


def test_routed_rule_leaves_the_scatter_layout_on_the_padded_count(monkeypatch):
    """Humming's scatter layout switches above 2 x SMs routes on the received rows (vLLM's rule; it can change
    numerics), whatever rule picks the tuning entry."""
    import torch

    experts, _ = _planner(monkeypatch, "routed")
    ids = torch.full((48, 6), 384, dtype=torch.int32)  # 288 received routes > 264, none local but one
    ids[0, 0] = 100
    plan = experts.plan(ids)
    assert plan.valid_shape_m == 1 and plan.scatter_idx is not None
