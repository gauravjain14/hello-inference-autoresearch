"""The profile phase's pure code (no GPU, no Modal): scenarios, readers, split, limits, ranking, and today's DeepSeek
recording as the fixture it must reproduce (docs/profile_phase.md)."""
from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path

import pytest

from arc import profile_phase as P

FIXTURE = Path(__file__).parent / "fixtures" / "profile" / "deepseek_v41_d1_rank0.json.gz"
# measured 2026-12-03, app ap-Yq8pWPC0jHxaE1qJxyoTXd, rank 0, 79 decode steps, 1 user, overlap off (ms per step)
MEASURED = {"dense multiplies (FP8 GEMM: Triton _block32_gemm, TileLang fp8_gemm)": 5.212, "MoE experts (Humming)": 2.166, "sparse attention kernels": 1.772,
            "messages between GPUs (NCCL)": 1.711, "hyper-connections": 1.282, "MoE routing and bookkeeping": 1.177,
            "other matmuls (nvjet/cublas)": 0.785, "small glue (casts, fills, elementwise)": 0.693,
            "long-history search (indexer)": 0.326, "sampling and token choice": 0.279, "norms and KV writes": 0.249}


def kernel(start, dur, name=0, stream=7):
    return [start, dur, name, stream]


def recording(kernels, names=("ncclDevKernel_AllReduce", "humming_x"), graphs=2):
    return {"kernels": kernels, "names": list(names), "host_calls": {"cudaGraphLaunch": [graphs, 1000]}}


# ---------------------------------------------------------------------------------------------- scenarios


def test_the_owners_situations_are_all_there():
    s = P.scenarios(context=1_048_576, max_batch=32)
    ids = [x["id"] for x in s]
    assert ids == ["D1", "D2", "D3", "D4", "P1", "P2", "P3", "M1", "Q1", "T1"]
    by = {x["id"]: x for x in s}
    assert by["D1"]["batch"] == 1 and by["D1"]["prompt_tokens"] == 512  # single user, short
    assert by["D2"]["prompt_tokens"] == 100_000  # long
    assert by["D3"]["batch"] == by["D4"]["batch"] == 32  # max batch
    assert by["Q1"]["batch"] == 64  # more than fits, to see queueing
    assert {x["kind"] for x in s} == {"decode", "prefill", "mixed", "queue"}  # decode and reading are separate
    assert by["P2"]["windows"] == 3
    assert all(x["kind"] not in ("decode", "prefill") or x["prompt_tokens"] for x in s)


def test_long_prompts_follow_the_models_context_and_the_user_can_name_one():
    assert {x["id"]: x for x in P.scenarios(8192, 4)}["D2"]["prompt_tokens"] == int(0.9 * 8192)
    assert {x["id"]: x for x in P.scenarios(8192, 4, long_tokens=2000)}["P2"]["prompt_tokens"] == 2000
    with pytest.raises(ValueError, match="does not fit"):
        P.scenarios(8192, 4, long_tokens=9000)
    with pytest.raises(ValueError, match="too short"):
        P.scenarios(600, 4)


def test_number_formats_the_user_names_each_get_a_scenario_and_none_means_the_models_own():
    s = P.scenarios(65536, 8, dtypes=["bf16", "fp8"])
    assert [x["id"] for x in s if x["id"].startswith("T1")] == ["T1-bf16", "T1-fp8"]
    assert [x["dtype"] for x in s if x["id"] == "T1-bf16"] == ["bf16"]
    assert [x["dtype"] for x in P.scenarios(65536, 8) if x["id"] == "T1"] == ["the model's own"]


# ------------------------------------------------------------------------------------------------ splitting


def test_the_split_adds_up_and_counts_overlapping_streams_once():
    # two steps; kernel 1 runs on stream 7 for 100 ns, kernel 2 overlaps it on stream 9, then a 50 ns gap, then 100 more
    r = recording([kernel(0, 100, 0), kernel(50, 100, 1, 9), kernel(200, 100, 1), kernel(400, 100, 0)])
    s = P.split(r, steps=2, groups=P.load_groups())
    assert s["kernel_sum_ms"] == pytest.approx(400 / 1e6 / 2)
    assert s["busy_ms"] == pytest.approx((150 + 100 + 100) / 1e6 / 2)  # the overlap is counted once
    assert s["gap_ms"] == pytest.approx((50 + 100) / 1e6 / 2)
    assert s["span_ms"] == pytest.approx(500 / 1e6 / 2)
    assert s["ms_per_step"]["messages between GPUs (NCCL)"] == pytest.approx(200 / 1e6 / 2)
    assert s["kernels_per_step"] == 2 and s["streams"] == 2


def test_no_kernels_and_no_steps_do_not_divide_by_zero():
    assert P.split(recording([]), 5)["kernels"] == 0
    assert P.split(recording([kernel(0, 10)]), 0)["kernels"] == 0
    assert P.coverage_failures(P.split(recording([]), 5)) == ["no kernels recorded"]


def test_steps_come_from_graph_launches_or_are_unknown():
    assert P.steps_of(recording([], graphs=79)) == 79
    assert P.steps_of({"kernels": [], "names": []}) is None


def test_a_kernel_no_group_names_is_shown_by_its_own_name_and_fails_coverage():
    r = recording([kernel(0, 10, 0), kernel(20, 90, 1)], names=("ncclDevKernel_AllReduce", "brand_new_kernel_xyz"))
    s = P.split(r, 1)
    assert s["other_names"][0][0] == "brand_new_kernel_xyz"
    assert s["ms_per_step"]["other"] == pytest.approx(90 / 1e6)
    assert "brand_new_kernel_xyz" in P.coverage_failures(s)[0]
    assert P.coverage_failures(P.split(r, 1, P.load_groups() + [{"name": "new", "pattern": "xyz", "limit": "memory"}])) == []


def test_the_default_settings_dense_gemm_is_named():
    # measured 2026-12-03, job A-2 (setting gated): 14.4 ms of 30 per step in this kernel, which no group named then
    assert P.group_of("fp8_gemm_kernel__kernel", P.load_groups()).startswith("dense multiplies")
    assert P.group_of("_receive", P.load_groups()) == "MoE messages between GPUs (all-to-all)"


def test_groups_file_is_checked(tmp_path):
    bad = tmp_path / "g.json"
    bad.write_text('{"groups": [{"name": "a", "pattern": "(", "limit": "x"}]}')
    with pytest.raises(Exception):
        P.load_groups(bad)
    bad.write_text('{"groups": [{"name": "a", "pattern": "x", "limit": "x"}, {"name": "a", "pattern": "y", "limit": "x"}]}')
    with pytest.raises(ValueError, match="same name"):
        P.load_groups(bad)


def test_every_group_names_a_family_the_roofline_has():
    assert {g["limit"] for g in P.load_groups()} <= {"memory", "network", "none"}


# ------------------------------------------------------------------------------------- limits and ranking


ROOFLINE_ROW = {"id": "ADP4 + EP4/decode/1", "file": "r.json", "sha256": "ab" * 32,
                "bounds_ms": {"memory": {"value": 3.0, "formula": "bytes / bandwidth"}, "compute": {"value": 0.1},
                              "network": {"value": 0.5}}}


def test_lost_time_is_never_negative_and_no_row_means_not_calculated():
    rows = P.compare_with_limit({"messages between GPUs (NCCL)": 1.0, "MoE experts (Humming)": 2.0,
                                 "sampling and token choice": 0.5}, ROOFLINE_ROW, extra={"gaps between kernels": 0.7})
    by = {r["limit_row"]: r for r in rows}
    assert by["network"]["lost_ms"] == pytest.approx(0.5)
    assert by["memory"]["lost_ms"] == 0.0  # faster than its bound: 0, not a negative number
    assert by["none"]["limit_ms"] == 0.0 and by["none"]["lost_ms"] == pytest.approx(1.2)  # sampling + gaps
    assert "ADP4 + EP4/decode/1" in by["memory"]["basis"] and "bytes / bandwidth" in by["memory"]["basis"]
    none = P.compare_with_limit({"MoE experts (Humming)": 2.0}, None)
    assert none[0]["limit"] == "not calculated" and none[0]["lost_ms"] is None
    r = P.ranking(rows)
    assert [x["limit_row"] for x in r["ranked"]] == ["none", "network", "memory"]
    assert P.ranking(none)["not_calculated"] == [{"limit_row": "memory", "measured_ms": 2.0}]


def test_the_roofline_row_is_found_by_layout_phase_and_size(tmp_path):
    f = tmp_path / "roofline.json"
    rows = [{"id": "a", "split": {"tp": 1, "attn_dp": 4, "cp": 1, "chunk": 2048}, "phase": "decode", "users": 1},
            {"id": "b", "split": {"tp": 1, "attn_dp": 1, "cp": 4, "chunk": 4096}, "phase": "decode", "users": 1},
            {"id": "c", "split": {"tp": 1, "attn_dp": 1, "cp": 4, "chunk": 4096}, "phase": "prefill", "tokens": 100000}]
    f.write_text(json.dumps({"schema": "arc.roofline/1", "rows": rows}))
    assert P.roofline_row(f, {"attn_dp": 1, "cp": 4, "chunk": 4096}, "decode", 1)["id"] == "b"
    assert P.roofline_row(f, {"attn_dp": 1, "cp": 4, "chunk": 4096}, "prefill", 100000)["id"] == "c"
    assert P.roofline_row(f, {"attn_dp": 4, "cp": 1, "chunk": 2048}, "decode", 16) is None
    assert len(P.roofline_row(f, {"attn_dp": 4, "chunk": 2048}, "decode", 1)["sha256"]) == 64
    f.write_text(json.dumps({"schema": "other", "rows": []}))
    with pytest.raises(ValueError, match="schema"):
        P.roofline_row(f, {}, "decode", 1)


def test_the_real_deepseek_roofline_file_has_the_rows_the_first_jobs_need():
    real = Path(__file__).resolve().parents[2] / "runs" / "dsv41-h200" / "analysis" / "roofline.json"
    if not real.exists():
        pytest.skip("the roofline file is not in this checkout")
    for split in ({"attn_dp": 4, "cp": 1, "chunk": 2048}, {"attn_dp": 1, "cp": 4, "chunk": 4096}):
        assert P.roofline_row(real, split, "decode", 1)["bounds_ms"]["memory"]["label"] == "calculated"


def test_the_ranking_is_by_lost_milliseconds_not_by_size():
    rows = P.compare_with_limit({"messages between GPUs (NCCL)": 0.9, "MoE experts (Humming)": 4.0}, ROOFLINE_ROW)
    assert P.ranking(rows)["ranked"][0]["limit_row"] == "memory"  # 1.0 ms lost beats 0.4


def test_ranks_that_disagree_or_record_nothing_are_reported():
    ok = P.split(recording([kernel(0, 100)]), 1)
    slow = P.split(recording([kernel(0, 150)]), 1)
    assert P.compare_ranks([ok, copy.deepcopy(ok)]) == []
    assert any("differs by 50%" in x for x in P.compare_ranks([ok, slow]))
    assert any("recorded no kernels" in x for x in P.compare_ranks([ok, {"kernels": 0}]))


# ---------------------------------------------------------------------------- the DeepSeek fixture, from its recording


def test_the_phase_reproduces_the_measured_table_from_the_saved_recording():
    r = P.read_recording(FIXTURE)
    steps = P.steps_of(r)
    assert steps == 79
    s = P.split(r, steps)
    table = s["ms_per_step"]
    assert P.fixture_failures(table, MEASURED) == []
    assert s["kernel_sum_ms"] == pytest.approx(15.80, rel=P.FIXTURE_TOLERANCE)
    assert s["busy_ms"] == pytest.approx(14.11, rel=P.FIXTURE_TOLERANCE)
    assert s["gap_ms"] == pytest.approx(5.00, rel=P.FIXTURE_TOLERANCE)
    assert P.coverage_failures(s) == []


def test_the_fixture_check_notices_a_wrong_number():
    r = P.read_recording(FIXTURE)
    good = P.split(r, 79)["ms_per_step"]
    assert P.fixture_failures({**good, "MoE experts (Humming)": good["MoE experts (Humming)"] * 1.2}, MEASURED)
    half = copy.deepcopy(r)
    half["kernels"] = half["kernels"][::2]  # half of the kernels lost
    assert P.fixture_failures(P.split(half, 79)["ms_per_step"], MEASURED)
    assert P.fixture_failures(P.split(r, 70)["ms_per_step"], MEASURED)  # a wrong step count
    assert P.fixture_failures({}, {"x": 1.0}) == ["x: missing"]


def test_small_rows_get_an_absolute_tolerance():
    assert P.fixture_failures({"x": 0.05}, {"x": 0.04}) == []
    assert P.fixture_failures({"x": 0.08}, {"x": 0.04})
    assert P.fixture_failures({"x": 1.05}, {"x": 1.0}) == [] and P.fixture_failures({"x": 1.2}, {"x": 1.0})


# ----------------------------------------------------------------------------------------------- reading nsys


def nsys_file(path, kernels, strings, runtime=()):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, deviceId INTEGER, streamId INTEGER, "
               "demangledName INTEGER)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER)")
    db.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)", kernels)
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", runtime)
    db.commit()
    db.close()


def test_an_nsys_report_becomes_one_recording_per_gpu(tmp_path):
    path = tmp_path / "r.sqlite"
    nsys_file(path, [(100, 200, 0, 7, 1), (50, 90, 1, 7, 2), (300, 350, 0, 9, 1)],
              [(1, "humming_x"), (2, "ncclDevKernel"), (9, "cudaGraphLaunch_v10000")], [(0, 10, 9)])
    recs = P.read_nsys(path)
    assert len(recs) == 2  # two GPUs
    assert recs[0]["kernels"] == [[100, 100, 0, 7], [300, 50, 0, 9]]
    assert recs[1]["names"] == ["ncclDevKernel"]
    assert recs[0]["host_calls"] == {"cudaGraphLaunch_v10000": [1, 10]}
    assert len(P.read_nsys(path, device=1)) == 1


def test_an_nsys_report_without_kernels_is_an_empty_list(tmp_path):
    path = tmp_path / "r.sqlite"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE Other (x INTEGER)")
    db.commit()
    db.close()
    assert P.read_nsys(path) == []


# ------------------------------------------------------------------------- every situation in the owner's words


def test_the_default_plan_covers_every_situation_and_every_profiler():
    P.check_plan(P.scenarios(1_048_576, 32))
    P.check_plan(P.scenarios(8192, 4, dtypes=["bf16", "fp8"]))  # another model, two data types


@pytest.mark.parametrize("situation,removed", [
    ("max batch size", lambda s: [x for x in s if not (x["kind"] == "decode" and x["batch"] > 1)]),
    ("single user", lambda s: [x for x in s if not (x["kind"] == "decode" and x["batch"] == 1)]),
    ("short context", lambda s: [x for x in s if not (x["kind"] == "prefill" and x["prompt_tokens"] <= 512)]),
    ("long context", lambda s: [x for x in s if not (x["kind"] == "prefill" and x["prompt_tokens"] > 512)]),
    ("dtype", lambda s: [x for x in s if not x["id"].startswith("T1")]),
    ("prefill", lambda s: [x for x in s if x["kind"] != "prefill"]),
    ("decode", lambda s: [x for x in s if x["kind"] != "decode"]),
    ("queueing", lambda s: [x for x in s if x["kind"] != "queue"]),
    ("mixed", lambda s: [x for x in s if x["kind"] != "mixed"]),
])
def test_a_list_that_lost_a_situation_is_refused(situation, removed):
    with pytest.raises(P.PlanError):
        P.check_plan(removed(P.scenarios(65536, 8)))


def test_a_plan_that_drops_a_profiler_or_a_scenario_is_refused():
    s = P.scenarios(65536, 8)
    for tool in ("nsys", "ncu", "torch profiler"):
        with pytest.raises(P.PlanError, match=tool):
            P.check_plan(s, [(n, i, tuple(t for t in e if t != tool)) for n, i, e in P.JOB_PLAN])
    with pytest.raises(P.PlanError, match="in no job"):
        P.check_plan(s, [(n, tuple(i for i in ids if i != "Q1"), e) for n, ids, e in P.JOB_PLAN])
    with pytest.raises(P.PlanError, match="do not exist"):
        P.check_plan(s, list(P.JOB_PLAN) + [("E", ("Z9",), ())])


def test_a_record_must_fill_or_explain_every_section():
    full = {"split": {k: {"ms": 1.0} for k in P.SECTIONS}}
    assert P.missing_sections(full) == []
    full["split"]["memory"] = {"not_measured": "the allocator gave no numbers"}
    assert P.missing_sections(full) == []
    full["split"]["cpu"] = {}
    assert P.missing_sections(full) == ["cpu"]
    assert P.missing_sections({}) == list(P.SECTIONS)


def test_a_parallelism_row_is_found_by_layout_and_prompt_length(tmp_path):
    f = tmp_path / "parallelism.json"
    cell = lambda m: {"bounds_ms": {"memory": m, "compute": 0.1, "network": 0.03}, "projected_ms": 2 * m}  # noqa: E731
    rows = [{"id": "h200x4/SP4 x EP4", "split": {"tp": 1, "sp": 4, "dp": 1, "ep": 4, "pp": 1, "deep_ep": False, "cp_copy": False},
             "decode": {"1": cell(9.9)}, "decode_short": {"1": cell(9.9)}},
            {"id": "h200x4/CP4 x EP4", "split": {"tp": 1, "sp": 4, "dp": 1, "ep": 4, "pp": 1, "deep_ep": False, "cp_copy": True},
             "decode": {"1": cell(3.685)}, "decode_short": {"1": cell(3.649)}, "prefill": {"100000": cell(200.0)}},
            {"id": "h200x4/CP4 x EP4 (deep EP)", "split": {"tp": 1, "sp": 4, "dp": 1, "ep": 4, "pp": 1, "deep_ep": True},
             "decode": {"1": cell(1.0)}, "decode_short": {"1": cell(1.0)}}]
    f.write_text(json.dumps({"schema": "arc.parallelism/1", "analyses": [
        {"hardware": {"hbm_read_tbs": {"label": "measured"}}, "rows": rows}]}))
    split = {"attn_dp": 1, "cp": 4, "tp": 1, "ep": 4}
    short = P.limits_row(f, split, "decode", 1, 512)
    assert short["id"] == "h200x4/CP4 x EP4/decode_short/1" and short["bounds_ms"]["memory"]["value"] == 3.649
    assert short["bounds_ms"]["memory"]["inputs_label"] == "measured" and short["context_tokens"] == 1000
    assert P.limits_row(f, split, "decode", 1, 100_000)["bounds_ms"]["memory"]["value"] == 3.685
    assert P.limits_row(f, split, "prefill", 100_000)["bounds_ms"]["memory"]["value"] == 200.0
    assert P.limits_row(f, split, "decode", 32, 512) is None  # no row for 32 users
    assert P.limits_row(f, {**split, "attn_dp": 4, "cp": 1}, "decode", 1, 512) is None
    rows_ = P.compare_with_limit({"MoE experts (Humming)": 5.0}, short)
    assert rows_[0]["lost_ms"] == pytest.approx(5.0 - 3.649)


def test_resplit_regroups_the_same_raw_recording(tmp_path):
    import gzip
    rec = {"kernels": [[0, 1000, 0, 7], [2000, 3000, 1, 7]], "names": ["ncclDevKernel_x", "brand_new_gemm"], "host_calls": {}}
    raw = tmp_path / "raw"
    raw.mkdir()
    with gzip.open(raw / "prof_0_rank0.json.gz", "wt") as f:
        json.dump(rec, f)
    folder = tmp_path / "records"
    folder.mkdir()
    old = P.split(rec, 1)
    (folder / "D1.json").write_text(json.dumps({"scenario": {"id": "D1"}, "windows": [
        {"k": 0, "steps": 1, "recorded": {"ranks": [{"rank": 0, **old}]}}]}))
    groups = P.load_groups() + [{"name": "new gemm", "pattern": "brand_new_gemm", "limit": "memory"}]
    assert P.resplit(folder, raw, groups) == ["D1.json"]
    r = json.loads((folder / "D1.json").read_text())["windows"][0]["recorded"]["ranks"][0]
    assert r["ms_per_step"]["new gemm"] == pytest.approx(3000 / 1e6) and r["coverage_failures"] == []
    assert "other" in old["ms_per_step"]


def test_a_groups_kind_of_work_never_depends_on_the_scenario_or_a_later_rename():
    """2026-12-03: renaming the dense-multiply group moved 5.24 ms of job B's D1 from memory-bound to zero-bound, because the
    saved record had the old name and an unknown name fell to "none" without a word."""
    r = P.read_recording(FIXTURE)
    s = P.split(r, 79)
    dense = next(k for k in s["ms_per_step"] if k.startswith("dense multiplies"))
    assert s["family_of"][dense] == "memory"
    renamed = [dict(g, name="renamed " + g["name"]) for g in P.load_groups()]
    with_own = P.compare_with_limit(s["ms_per_step"], ROOFLINE_ROW, renamed, family_of=s["family_of"])
    assert {r["limit_row"]: round(r["measured_ms"], 3) for r in with_own} == {
        r["limit_row"]: round(r["measured_ms"], 3) for r in P.compare_with_limit(s["ms_per_step"], ROOFLINE_ROW)}
    with pytest.raises(ValueError, match="no kind of work"):
        P.compare_with_limit(s["ms_per_step"], ROOFLINE_ROW, renamed)  # no record mapping, unknown names: an error
    # the same group has the same kind of work whatever the scenario: 1 user or 32, short or long
    for size, prompt in ((1, 512), (32, 512), (1, 100_000), (32, 100_000)):
        rows = P.compare_with_limit({dense: 5.0}, {**ROOFLINE_ROW, "id": f"x/{size}/{prompt}"}, family_of=s["family_of"])
        assert [r["limit_row"] for r in rows] == ["memory"]


def test_the_workloads_loads_are_extra_decode_scenarios():
    s = P.scenarios(131072, 32, loads=[16, 4])
    extra = [x for x in s if x["id"].startswith("D3-")]
    assert [(x["id"], x["batch"]) for x in extra] == [("D3-4", 4), ("D3-16", 16)]
    P.check_plan(s)  # the plan runs them with D3
    assert [x["id"] for x in P.scenarios(131072, 32, loads=[1, 32])].count("D3-1") == 0  # 1 and max batch exist already
    with pytest.raises(ValueError, match="between 1 and the max batch"):
        P.scenarios(131072, 32, loads=[64])


NCU_CSV = """\
==PROF== Disconnected from process 99
"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","dram__bytes_read.sum","dram__bytes_write.sum","gpu__time_duration.sum","sm__ops_path_tensor_src_bf16_dst_fp32.sum","sm__ops_path_tensor_src_fp8.sum","smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"
"","","","","","","","","","","","byte","byte","nsecond","","","inst"
"0","99","python3","h","_block32_gemm_kernel","1","7","(128, 1, 1)","(132, 1, 1)","0","9.0","5,242,880","4,096","9,120","0","1,048,576","0"
"1","99","python3","h","_block32_gemm_kernel","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","2,621,440","4,096","5,000","0","524,288","0"
"2","99","python3","h","rmsnorm","1","7","(256, 1, 1)","(1, 1, 1)","0","9.0","14,336","14,336","2,000","0","0","n/a"
"""


def test_ncu_rows_are_summed_by_kernel_name_in_base_units():
    ks = P.read_ncu_csv(NCU_CSV)
    assert [k["name"] for k in ks] == ["_block32_gemm_kernel", "rmsnorm"]  # by time, longest first
    g = ks[0]
    assert g["launches"] == 2 and g["dram_read_bytes"] == 7_864_320 and g["duration_ns"] == 14_120
    assert g["tensor_ops_fp8"] == 1_572_864 and g["grid"] == ["(132, 1, 1)", "(66, 1, 1)"] and g["block"] == ["(128, 1, 1)"]
    assert "ffma_inst" not in ks[1]  # "n/a" is not a zero
    scaled = NCU_CSV.replace('"byte","byte","nsecond"', '"Kbyte","byte","usecond"')
    assert P.read_ncu_csv(scaled)[0]["dram_read_bytes"] == 7_864_320 * 1000
    with pytest.raises(ValueError, match="unit"):
        P.read_ncu_csv(NCU_CSV.replace('"byte","byte","nsecond"', '"furlong","byte","nsecond"'))
    with pytest.raises(ValueError, match="Kernel Name"):
        P.read_ncu_csv('"a","b"\n"",""\n')
    assert P.read_ncu_csv("") == []


def _trace():
    """K3's many-row path as a graphs-off trace would show it: three kernels launched under _dequant_path, one nvjet
    elsewhere (attention), and a torch kernel with no engine frame."""
    root = "/usr/local/lib/python3.12/site-packages"
    ev = [{"ph": "X", "cat": "python_function", "pid": 1, "tid": 1, "ts": 0, "dur": 1000,
           "name": f"/work/engine/resin/resin/backend/cuda/runner.py(80): _decode"},
          {"ph": "X", "cat": "python_function", "pid": 1, "tid": 1, "ts": 10, "dur": 100,
           "name": f"{root}/resin_models_cuda/deepseek_v41/linear.py(133): forward"},
          {"ph": "X", "cat": "python_function", "pid": 1, "tid": 1, "ts": 11, "dur": 90,
           "name": f"{root}/resin_models_cuda/deepseek_v41/sm90/k3_fp8_gemm.py(560): _dequant_path"},
          {"ph": "X", "cat": "python_function", "pid": 1, "tid": 1, "ts": 40, "dur": 20, "name": f"{root}/deep_gemm/__init__.py(9): bf16_gemm_nt"},
          {"ph": "X", "cat": "python_function", "pid": 1, "tid": 1, "ts": 200, "dur": 50,
           "name": f"{root}/resin_models_cuda/deepseek_v41/attention.py(228): project"},
          {"ph": "X", "cat": "python_function", "pid": 1, "tid": 1, "ts": 400, "dur": 50, "name": f"{root}/torch/nn/functional.py(1): softmax"}]
    for i, (t, name) in enumerate([(12, "_fake_quant_kernel"), (20, "_dequant_weight_kernel"), (45, "nvjet_sm90_tst_64x32"),
                                   (210, "nvjet_sm90_tst_64x32"), (410, "softmax_kernel")]):
        ev.append({"ph": "X", "cat": "cuda_runtime", "pid": 1, "tid": 1, "ts": t, "dur": 1, "name": "cuLaunchKernel",
                   "args": {"correlation": i}})
        ev.append({"ph": "X", "cat": "kernel", "pid": 0, "tid": 7, "ts": t + 5, "dur": 3 if i != 2 else 9, "name": name,
                   "args": {"correlation": i}})
    return {"traceEvents": ev}


def test_a_kernels_site_is_the_innermost_engine_function_that_launched_it():
    assert P.site_frame("/x/site-packages/resin_models_cuda/deepseek_v41/sm90/k3_fp8_gemm.py(576): _dequant_path") == \
        "resin_models_cuda/deepseek_v41/sm90/k3_fp8_gemm.py:_dequant_path"
    assert P.site_frame("/root/resin/resin/backend/cuda/runner.py(9): step") == "resin/backend/cuda/runner.py:step"
    assert P.site_frame("/x/site-packages/torch/nn/functional.py(1): softmax") is None
    s = P.sites_from_trace(_trace())["names"]
    k3 = "resin_models_cuda/deepseek_v41/sm90/k3_fp8_gemm.py:_dequant_path"
    assert list(s["_fake_quant_kernel"]["sites"]) == [k3] and list(s["_dequant_weight_kernel"]["sites"]) == [k3]
    nv = s["nvjet_sm90_tst_64x32"]["sites"]  # one name, two sites: K3's BF16 multiply (inside deep_gemm) and attention's
    assert set(nv) == {k3, "resin_models_cuda/deepseek_v41/attention.py:project"}
    assert nv[k3]["frames"][:2] == [k3, "resin_models_cuda/deepseek_v41/linear.py:forward"]
    assert list(s["softmax_kernel"]["sites"]) == ["resin/backend/cuda/runner.py:_decode"]  # torch frames are skipped


def test_sites_are_used_only_for_kernels_launched_the_same_way_with_graphs_on():
    s = P.sites_from_trace(_trace())
    graphed = {"_fake_quant_kernel": 2, "_dequant_weight_kernel": 2, "nvjet_sm90_tst_64x32": 4, "softmax_kernel": 6,
               "only_in_graph": 2}
    g = P.site_guard(s, 1, graphed, 2)
    names = {k["name"]: k for k in g["kernels"]}
    assert set(names) == {"_fake_quant_kernel", "_dequant_weight_kernel", "nvjet_sm90_tst_64x32"}
    nv = names["nvjet_sm90_tst_64x32"]["sites"]
    assert nv[0]["share_of_time"] == pytest.approx(0.75) and nv[0]["share_of_launches"] == 0.5  # K3's launch ran 9 of 12
    off = {u["name"]: u for u in g["unattributed"]}
    assert off["softmax_kernel"]["per_step_graphs_off"] == 1 and off["softmax_kernel"]["per_step_graphed"] == 3
    assert off["only_in_graph"]["per_step_graphs_off"] == 0
    assert P.site_guard(s, 0, graphed, 2)["error"]


def test_host_samples_are_counted_only_inside_gpu_idle_intervals():
    ms = 1_000_000
    kernels = [[0, 2 * ms, 0, 7], [1 * ms, 3 * ms, 1, 8],  # overlap on two streams: busy 0-4 ms
               [10 * ms, 1 * ms, 0, 7],                       # idle 4-10 ms
               [11 * ms + ms // 10, 1 * ms, 0, 7]]            # idle 11-11.1 ms: under the 0.5 ms threshold
    assert P.idle_intervals(kernels) == [(4 * ms, 10 * ms), (11 * ms, 11 * ms + ms // 10)]
    stacks = [["resin/engine.py:step", "server.py:loop"], ["resin/scheduler.py:plan", "resin/engine.py:step"]]
    samples = [[1 * ms, 0, 0], [5 * ms, 0, 1], [6 * ms, 0, 1], [7 * ms, 0, 0], [11 * ms + 50_000, 0, 1]]
    h = P.host_during_idle(kernels, samples, stacks, steps=2)
    assert h["idle_intervals"] == 1 and h["idle_ms_per_step"] == 3.0 and h["largest_ms"] == [6.0]
    assert h["samples"] == 5 and h["samples_in_idle"] == 3
    assert h["stacks"][0] == {"frames": stacks[1], "samples": 2, "share_of_idle_samples": pytest.approx(0.6667)}


def test_idle_is_split_at_the_launch_call_of_the_kernel_that_ends_it():
    ms = 1_000_000
    kernels = [[0, 1 * ms, 0, 7, 1], [5 * ms, 1 * ms, 0, 7, 2],   # idle 1-5 ms: launched at 4 ms -> 3 host, 1 queued
               [10 * ms, 1 * ms, 0, 7, 3],                         # idle 6-10 ms: launched at 2 ms -> 4 queued
               [20 * ms, 1 * ms, 0, 7, 9]]                         # idle 11-20 ms: no launch recorded
    launches = [[0, 1], [4 * ms, 2], [2 * ms, 3]]
    s = P.idle_split(kernels, launches, steps=2)
    assert s["idle_intervals"] == 3 and s["before_launch_ms_per_step"] == 1.5
    assert s["launched_not_started_ms_per_step"] == 2.5 and s["not_matched_ms_per_step"] == 4.5
    rec = {"kernels": [[0, 10, 0, 7, 1]] * 2, "names": ["k"], "host_calls": {}}
    assert P.split(rec, 1)["kernels"] == 2  # a fifth field (the correlation id) does not break the split


def test_idle_ended_by_a_copy_is_split_at_the_copy_call_and_named():
    """Inkling D4 (run 2): every large gap ended with the next step's input copy, whose call was not recorded, so the
    idle matched nothing. With copy calls recorded, the gap splits at the copy's call; the record names what ended it."""
    ms = 1_000_000
    names = ["graph_kernel", "Memcpy HtoD (Pinned -> Device)", "other"]
    kernels = [[0, 40 * ms, 0, 7, 1],                 # step N's graph
               [60 * ms, 1000, 1, 7, 2],              # idle 40-60 ms, ended by the input copy, called at 59 ms
               [61 * ms, 40 * ms, 0, 7, 3],           # step N+1's graph, launched before the copy ended: queued
               [110 * ms, ms, 2, 7, 4]]               # idle 101-110 ms ended by a kernel whose call is not recorded
    launches = [[0, 1], [59 * ms, 2], [59 * ms + 10, 3]]
    s = P.idle_split(kernels, launches, steps=2, names=names)
    assert s["before_launch_ms_per_step"] == 9.5 and s["not_matched_ms_per_step"] == 4.5
    assert s["before_launch_ended_by"] == [["Memcpy HtoD (Pinned -> Device)", 9.5]]
    assert s["not_matched_ended_by"] == [["other", 4.5]]
    assert "before_launch_ended_by" not in P.idle_split(kernels, launches, steps=2)  # without names, as before


def test_the_recorder_keeps_the_calls_that_put_work_on_the_gpu():
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "infra" / "launcher" / "profile_recorder.py"
    spec = importlib.util.spec_from_file_location("profile_recorder_under_test", path)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    kept = [n for n in ("cudaLaunchKernel", "cuLaunchKernelEx", "cudaGraphLaunch", "cudaMemcpyAsync", "cudaMemsetAsync",
                        "cudaEventSynchronize", "cudaStreamIsCapturing", "cudaEventRecordWithFlags") if R.GPU_WORK_CALL.search(n)]
    assert kept == ["cudaLaunchKernel", "cuLaunchKernelEx", "cudaGraphLaunch", "cudaMemcpyAsync", "cudaMemsetAsync"]


def test_the_split_keeps_every_kernel_names_own_time_for_joins_by_name(monkeypatch):
    rec = {"names": ["a", "b", "c"], "kernels": [[0, 2_000_000, 0, 7], [3_000_000, 1_000_000, 1, 7],
                                                  [5_000_000, 1_000_000, 1, 7], [7_000_000, 500_000, 2, 7]]}
    sp = P.split(rec, 2)
    assert sp["names_ms_per_step"] == {"a": {"ms": 1.0, "launches": 0.5}, "b": {"ms": 1.0, "launches": 1.0},
                                       "c": {"ms": 0.25, "launches": 0.5}}
    assert sum(v["ms"] for v in sp["names_ms_per_step"].values()) == pytest.approx(sp["kernel_sum_ms"])
    monkeypatch.setattr(P, "NAMES_KEPT", 1)
    top = P.split(rec, 2)["names_ms_per_step"]
    assert list(top) == ["a", "(rest)"] and top["(rest)"] == {"ms": 1.25, "launches": 1.5, "names": 2}


def test_the_split_leaves_out_kernels_of_the_settle_steps():
    rec = {"names": ["a"], "kernels": [[0, 500_000_000, 0, 7], [1_000_000_000, 1_000_000, 0, 7], [1_002_000_000, 1_000_000, 0, 7]]}
    whole, trimmed = P.split(rec, 3), P.split(rec, 2, trim_before_ns=900_000_000)
    assert trimmed["kernels"] == 2 and trimmed["busy_ms"] == 1.0 and trimmed["gap_ms"] == 0.5
    assert whole["largest_gaps_ms"][0] == 500.0 and trimmed["largest_gaps_ms"] == [1.0]
