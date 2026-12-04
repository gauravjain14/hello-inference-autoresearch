"""Per-operation FLOPs and bytes of Inkling's profiled steps (arc/planner/roofline_ops.py), and the research view's ops."""
from __future__ import annotations

from arc.planner import roofline_ops as RO

HW = {"hbm_read_tbs": {"value": 4.36}, "bf16_tflops": {"value": 777.7}, "fp8_tflops": {"value": 1417.0}}


def _by(ops):
    return {o["op"]: o for o in ops}


def test_decode_flops_follow_the_shapes():
    ops = _by(RO.decode_ops(1, 8192))
    # 8 global visits x 8 rows x 24 heads x 8,192 keys x 4 x 128
    assert ops["attention, global (target)"]["flops"] == 8 * 8 * 24 * 8192 * 512
    assert ops["attention, global (target)"]["bytes"] == 8 * 8192 * 4096  # K and V, 8 KV heads of 128, bf16
    # the window caps a local layer's keys at 1,024
    assert ops["attention, local (target)"]["flops"] == 40 * 8 * 24 * 1024 * 512
    # 48 visits x 8 rows x 8 routes x 2 x one expert's params
    assert ops["experts"]["flops"] == 48 * 8 * 8 * 2 * 7_962_624
    assert ops["vocabulary heads"]["flops"] == 2 * 201_024 * 2304 * 16
    for glue in ("loop, residual, conv and norms (target)", "verification, sampling and bookkeeping"):
        assert ops[glue]["flops"] == 0 and ops[glue]["bytes"] is None
    assert all(o["flops_label"] == "calculated" and o["bytes_label"] == "calculated" for o in ops.values())


def test_attention_intensity_is_rows_times_query_heads_per_kv_head():
    a = _by(RO.decode_ops(1, 227_000))["attention, global (target)"]
    assert a["flops"] / a["bytes"] == 8 * 3  # 8 rows x 24/8 query heads per KV head


def test_an_operation_with_its_measured_time_against_the_roof_at_its_intensity():
    op = {**_by(RO.decode_ops(1, 8192))["vocabulary heads"]}
    got = RO.with_time(op, 0.5, "split", HW)
    assert got["ms_label"] == "measured" and got["intensity_flop_per_byte"] == 8.0
    assert got["roof_tflops"] == round(8.0 * 4.36, 2)  # memory-bound: intensity x the read rate
    assert got["achieved_tflops"] == round(op["flops"] / 0.5e-3 / 1e12, 3) and got["above_roof"] is False
    fast = RO.with_time(op, 0.1, "split", HW)
    assert fast["pct_of_roof"] > 100 and fast["above_roof"] is True  # flagged: a mis-attributed site, never hidden
    none = RO.with_time(op, None, None, HW)
    assert none["ms_label"] == "not measured" and none["achieved_tflops"] is None
    # compute-bound: the precision's peak caps the roof
    assert RO.roof_tflops(HW, "fp8", 10_000.0) == 1417.0


def test_a_prompt_chunk_attends_causally_to_what_is_before_it():
    ops = _by(RO.prefill_ops(8192, 40960))
    pairs = 8192 * 40960 + 8192 * 8193 / 2
    assert ops["attention, global (target)"]["flops"] == round(8 * 24 * pairs * 512)
    assert ops["vocabulary head"]["flops"] == 2 * 201_024 * 2304  # the last token only


def test_the_research_view_has_no_per_operation_split_for_a_model_profiled_by_collective():
    from arc import research_view as V
    got = V.ops({"slug": "deepseek-v4-1-flash", "profile": "none-*"}, HW)
    assert got["steps"] == [] and "collective" in got["note"]


def test_deepseek_decode_flops_follow_the_shapes_on_one_gpu_of_cp4_ep4():
    from arc.planner import roofline as R
    ops = _by(RO.ds_decode_ops(1, 100_000))
    m = R.Model()
    f = m.flops_per_row()
    assert ops["dense projections"]["flops"] == round((40 * 6 + 3 * 5) * (f["attn"] + f["shared"]))  # every row on every GPU
    assert ops["experts"]["flops"] == round((40 * 6 * 6 + 3 * 5 * 3) * 2 * m.expert_params / 4)  # a quarter of the routes
    assert ops["indexer"]["flops"] == round(6 * 32768 * 100_000 / 4)  # its quarter of the context
    assert ops["all-reduce (experts' partial sums)"]["net_bytes"] > 0 and ops["all-reduce (experts' partial sums)"]["flops"] == 0


def test_the_research_view_sums_the_sites_each_deepseek_op_names_and_says_which_loads_are_missing(tmp_path, monkeypatch):
    import json

    from arc import research_view as V
    a = tmp_path / "runs" / "profile-dsv41-h200x4-1203" / "analysis"
    a.mkdir(parents=True)
    (a / "decode_sites_B-1.json").write_text(json.dumps({"D2 1 user @100k": {
        "dense projections, FP8 GEMM (block32)": [4.981, 253.5], "dense projections, per-step weight dequant + BF16 GEMM": [0.866, 91.7],
        "experts (Humming)": [2.387, 125.8], "a new site": [0.5, 3.0], "_span_ms_per_step": 14.35}}))
    monkeypatch.setattr(V, "_root", lambda: tmp_path)
    got = V.ops({"slug": "deepseek-v4.1-flash", "profile": "profile-dsv41-h200x4-*"}, HW)
    (st,) = got["steps"]
    by = _by(st["ops"])
    assert by["dense projections"]["ms"] == round(4.981 + 0.866, 4) and by["dense projections"]["ms_label"] == "measured"
    assert by["vocabulary head"]["ms"] is None and by["vocabulary head"]["ms_source"] == "no site of the split names it"
    assert st["sites_not_mapped"] == ["a new site"] and st["step_ms"] == 14.35
    assert got["note"] == "profiled at 1 user only; no 16-user window exists"
