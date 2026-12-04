"""The bring-up probe's code paths on CPU (infra/hwprobe.py): a GPU run measures the same way (docs/hardware_bringup.md).

    nice /home/gaurav/anaconda3/bin/python -m pytest arc/tests/test_hardware_probe.py -q
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from infra import hwprobe  # noqa: E402


def test_cpu_probe_measures_copy_bandwidth_bf16_gemm_and_two_rank_collectives(tmp_path, monkeypatch):
    monkeypatch.setenv("MKL_THREADING_LAYER", "GNU")  # conda's MKL refuses libgomp in spawned workers otherwise
    r = hwprobe.probe(quick=True, world=2, workdir=str(tmp_path), cpu=True)
    assert r["schema"] == hwprobe.SCHEMA and r["count"] == 2 and r["device"]["type"] == "cpu"
    h = r["hbm"]
    assert h["tbs"] == max(h["copy_tbs"], h["read_tbs"]) > 0 and h["bytes"] == hwprobe.QUICK["hbm_bytes"]
    assert r["gemm"]["bf16"]["supported"] and r["gemm"]["bf16"]["tflops"] > 0
    # no tensor cores on a CPU: a dtype the device lacks is never a number
    for d in ("fp8", "fp4"):
        assert r["gemm"][d] == {"supported": False, "why": "arch", "detail": f"{d} GEMM on cpu: no tensor cores"}
    c = r["collectives"]
    assert c["world"] == 2 and c["allreduce_gbs"] > 0 and c["alltoall_gbs"] > 0
    assert [row["bytes"] for row in c["by_size"]] == sorted(row["bytes"] for row in c["by_size"])


def test_one_device_has_no_collectives(tmp_path):
    assert hwprobe.probe(quick=True, world=1, workdir=str(tmp_path), cpu=True)["collectives"] is None


def test_an_arch_without_the_tensor_cores_says_so_without_running(monkeypatch):
    monkeypatch.setattr(hwprobe, "_cc", lambda dev: (9, 0))
    monkeypatch.setattr(hwprobe, "_hip", lambda: False)
    r = hwprobe.gemm(torch.device("cuda", 0), "fp4", 128, 0, 1)
    assert r["supported"] is False and r["why"] == "arch" and "9.0" in r["detail"]


def test_a_dtype_this_torch_build_cannot_run_is_a_stack_gap_not_a_number(monkeypatch):
    def boom(dtype, n, dev):
        raise RuntimeError("_scaled_mm: not built for this arch")
    monkeypatch.setattr(hwprobe, "_cc", lambda dev: (10, 0))
    monkeypatch.setattr(hwprobe, "_hip", lambda: False)
    monkeypatch.setattr(hwprobe, "_gemm_fn", boom)
    r = hwprobe.gemm(torch.device("cuda", 0), "fp4", 128, 0, 1)
    assert r == {"supported": False, "why": "stack", "detail": "RuntimeError: _scaled_mm: not built for this arch"}


# ---- v0.5: shapes, launch cost, host copies, all-gather and the smaller groups --------------------------------------------
def test_the_probe_measures_shapes_launch_cost_and_groups_on_cpu(tmp_path):
    from infra import hwprobe as H
    r = H.probe(quick=True, world=3, workdir=str(tmp_path), cpu=True)
    assert r["schema"] == "hwprobe/2"
    bf = r["gemm_shapes"]["bf16"]
    assert bf["supported"] and all(x["supported"] and x["us"] > 0 for x in bf["rows"])
    assert not r["gemm_shapes"]["fp8"]["supported"]  # a CPU has no FP8 tensor cores: said, never a number
    assert r["launch"]["host_us"] > 0 and r["launch"]["total_us"] >= r["launch"]["host_us"] * 0.5
    assert r["copies"] is None  # no GPU to copy to
    by = r["collectives"]["by_world"]
    assert set(by) == {"2", "3"} and all({"allreduce", "alltoall", "allgather"} <= set(x) for rows in by.values() for x in rows)


def test_the_findings_of_a_new_probe_hold_the_tables_and_an_old_probe_still_works():
    from arc import hwprofile as P
    p = {"hbm": {"tbs": 3.9, "method": "m"}, "gemm": {"bf16": {"supported": True, "tflops": 700.0, "method": "m"}},
         "collectives": {"allreduce_gbs": 300.0, "alltoall_gbs": 250.0, "allgather_gbs": 280.0, "method": "c", "at_bytes": 5, "by_world": {"2": [1]}},
         "launch": {"host_us": 4.0, "total_us": 6.0, "calls": 2000, "operation": "o", "method": "m"},
         "copies": {"h2d": [{"bytes": 9, "gbs": 25.0}], "d2h": [{"bytes": 9, "gbs": 24.0}], "method": "m"},
         "gemm_shapes": {"bf16": {"rows": [{"rows": 1}]}, "fp8": {"rows": []}}}
    f = P.from_probe(p)
    assert f["allgather_gbs"]["value"] == 280.0 and f["allreduce_gbs"]["table"] == {"2": [1]} and f["launch_host_us"]["value"] == 4.0
    assert f["h2d_gbs"]["value"] == 25.0 and f["bf16_tflops"]["table"] == [{"rows": 1}]
    old = {k: v for k, v in p.items() if k in ("hbm", "gemm")}
    assert set(P.from_probe(old)) == {"hbm_tbs", "bf16_tflops"}
    assert P.complete({q: {"value": 1} for q in ("hbm_tbs", "bf16_tflops", "fp8_tflops", "fp4_tflops", "allreduce_gbs", "alltoall_gbs")}, 4)


def test_every_finding_id_is_stable_and_ready_to_cite():
    from arc import hwprofile as P
    assert P.finding_id("H200", 4, "allgather_gbs") == "hw/h200x4/allgather_gbs" and P.finding_id("H200", 4, "h2d_gbs") == "hw/h200/h2d_gbs"
    assert set(P.datasheet("H200")) >= set(P.QUANTITIES)  # a quantity with no datasheet number is "unknown", never a KeyError


def test_read_and_copy_bandwidth_are_two_findings_with_their_kernels():
    from arc import hwprofile as P
    p = {"hbm": {"tbs": 4.35, "read_tbs": 4.35, "copy_tbs": 4.09, "bytes": 4294967296, "reps": 20, "method": "m"}}
    f = P.from_probe(p)
    assert f["hbm_read_tbs"]["value"] == 4.35 and "torch.sum" in f["hbm_read_tbs"]["note"]
    assert f["hbm_copy_tbs"]["value"] == 4.09 and "copy_" in f["hbm_copy_tbs"]["note"] and "written" in f["hbm_copy_tbs"]["note"]
    assert "copy bandwidth" not in P.QUANTITIES["hbm_tbs"][1]  # the old name said copy for a number that was the read


def test_small_message_times_become_findings_eager_and_graphed():
    from arc import hwprofile as P
    row = {"bytes": 4096, "allreduce": {"us": 40.0, "graph_us": 12.0}, "alltoall": {"us": 40.0, "graph_error": "x"}}
    p = {"collectives": {"allreduce_gbs": 1.0, "alltoall_gbs": 1.0, "method": "m", "at_bytes": 9, "by_size": [row], "by_world": {"4": [row]}}}
    f = P.from_probe(p)
    assert f["allreduce_us"]["value"] == 40.0 and f["allreduce_graph_us"]["value"] == 12.0 and "CUDA graph" in f["allreduce_graph_us"]["note"]
    assert f["alltoall_us"]["value"] == 40.0 and "alltoall_graph_us" not in f  # a graph that could not be captured is no number
    assert P.finding_id("H200", 4, "allreduce_graph_us") == "hw/h200x4/allreduce_graph_us"
