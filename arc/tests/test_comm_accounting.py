"""Comm accounting from synthetic per-rank recordings: four ranks, each on its own clock, with a known split of work."""
import pytest

from arc import comm_accounting as ca

MS = 1_000_000  # ns
A2A = "tensorrt_llm::kernels::moe_alltoall::moeA2ADispatchKernel"


def _ranks(compute_ms=(1.0, 1.2, 1.4, 1.6), transfer_ms=0.5, layers=2, steps=2, offsets_ms=(0, 13, 27, 41),
           hidden_allreduce=True):
    """Each layer: a compute kernel (rank r: compute_ms[r]) on stream 7, then an all-to-all dispatch that ends when the
    last rank arrives plus the transfer. Optionally an all-reduce on stream 9 fully under a compute kernel on stream 7.
    Every rank's clock is offset (no common clock)."""
    names = ["gemm_kernel", "tensorrt_llm::kernels::moe_alltoall::moeA2ADispatchKernel", "ncclDevKernel_AllReduce_Sum", "other_gemm"]
    recs = {}
    for r in range(4):
        ks, t = [], 0.0
        for _ in range(steps):
            for _ in range(layers):
                c = compute_ms[r]
                ks.append([int((t + offsets_ms[r]) * MS), int(c * MS), 0, 7])
                t += c
                d = (max(compute_ms) - c) + transfer_ms  # waits for the last rank, then the transfer
                ks.append([int((t + offsets_ms[r]) * MS), int(d * MS), 1, 7])
                t += d
            if hidden_allreduce:  # 0.2 ms all-reduce under a 0.3 ms compute kernel on another stream
                ks.append([int((t + offsets_ms[r]) * MS), int(0.3 * MS), 3, 7])
                ks.append([int((t + 0.05 + offsets_ms[r]) * MS), int(0.2 * MS), 2, 9])
                t += 0.3
        recs[r] = {"names": names, "kernels": ks}
    return recs


def test_skew_transfer_and_exposure_split_without_a_common_clock():
    acc = ca.account(_ranks(), steps=2)
    a2a = acc["collectives"][A2A]
    assert a2a["kind"] == "all_to_all" and a2a["calls_per_step"] == 2
    assert a2a["transfer_ms"] == pytest.approx(1.0, abs=1e-3)  # 2 layers x 0.5 ms
    assert a2a["wait_ms"][0] == pytest.approx(1.2, abs=1e-3) and a2a["wait_ms"][3] == pytest.approx(0.0, abs=1e-3)
    assert a2a["skew_ms"] == pytest.approx(2 * (1.6 - 1.3), abs=1e-3)  # max - mean of the compute before, per layer
    assert a2a["compute_before_ms"][3] > a2a["compute_before_ms"][0]
    assert a2a["exposed_transfer_ms"] == pytest.approx(1.0, abs=1e-3)  # nothing runs beside it
    ar = acc["collectives"]["ncclDevKernel_AllReduce_Sum"]
    assert ar["kind"] == "all_reduce" and all(v == pytest.approx(0.0, abs=1e-3) for v in ar["exposed_ms"].values())
    assert ar["exposed_transfer_ms"] == pytest.approx(0.0, abs=1e-3)  # hidden under compute: it costs the step nothing
    assert acc["per_step"]["skew_ms"] == pytest.approx(0.6, abs=1e-3)
    assert "not measured" in acc["under_bandwidth"]  # no message bytes given


def test_bus_bandwidth_floor_and_seconds_per_hour_with_bytes_and_a_probe():
    acc = ca.account(_ranks(hidden_allreduce=False), steps=2, probe={"alltoall_gbs": 300.0, "alltoall_graph_us": 0.0},
                     bytes_per_call={"all_to_all": 1_000_000}, weight=0.5, wall_ms=10.0)
    a2a = acc["collectives"][A2A]
    # 1 MB per rank per call, (n-1)/n of it on the bus: 750 kB in 0.5 ms = 1.5 GB/s; floor 2.5 us per call
    assert a2a["bus_gbs"] == pytest.approx(1.5, rel=1e-3) and a2a["floor_ms"] == pytest.approx(0.005, abs=1e-4)
    assert a2a["under_bandwidth_ms"] == pytest.approx(0.995, abs=1e-3)
    assert acc["under_bandwidth"] == "measured"
    lost = acc["lost_s_per_h"]
    assert lost["skew"] == pytest.approx(0.5 * 3600 * 0.6 / 10.0, rel=1e-3)
    assert lost["exposed_transfer"] == pytest.approx(0.5 * 3600 * 1.0 / 10.0, rel=1e-3)


def test_a_balanced_split_has_no_skew_and_one_rank_is_no_accounting():
    acc = ca.account(_ranks(compute_ms=(1.3, 1.3, 1.3, 1.3)), steps=2)
    assert acc["per_step"]["skew_ms"] == pytest.approx(0.0, abs=1e-3)
    assert all(v == pytest.approx(0.0, abs=1e-3) for v in acc["collectives"][A2A]["wait_ms"].values())
    assert "error" in ca.account({0: _ranks()[0]}, steps=2)


def test_collective_kinds_by_name():
    assert ca.kind_of("tensorrt_llm::kernels::moe_alltoall::moeA2ACombineKernel") == "all_to_all"
    assert ca.kind_of("ncclDevKernel_AllGather_RING_LL") == "all_gather"
    assert ca.kind_of("cross_device_reduce_1stage") == "all_reduce"
    assert ca.kind_of("ncclDevKernel_ReduceScatter_Sum") == "reduce_scatter"


def test_every_multi_gpu_profile_window_carries_its_comm_accounting(tmp_path):
    """The profile phase's analysis (infra/launcher/resin_app.py profile_analysis), on four ranks' recordings."""
    import gzip
    import json
    import os
    import sys
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "infra" / "launcher" / "resin_app.py").read_text()
    start = text.index("def sites_window(")
    end = text.index("@app.function", text.index("def profile_analysis("))
    ns: dict = {"sys": sys, "LIB": str(Path(__file__).resolve().parents[1]), "json": json, "Path": Path, "os": os}
    exec(text[start:end], ns)
    (tmp_path / "meta_0.json").write_text(json.dumps({"k": 0, "steps": 2}))
    for r, rec in _ranks().items():
        with gzip.open(tmp_path / f"prof_0_rank{r}.json.gz", "wt") as f:
            json.dump({**rec, "host_calls": {}, "started": 0, "stopped": 1, "rank": r, "window": 0}, f)
    (w,) = ns["profile_analysis"](str(tmp_path), 4)["windows"]
    acc = w["comm_split"]["accounting"]
    assert acc["per_step"]["skew_ms"] == pytest.approx(0.6, abs=1e-3) and acc["world"] == 4
    assert acc["collectives"][A2A]["exposed_transfer_ms"] == pytest.approx(1.0, abs=1e-3)


def test_the_engine_jobs_comm_windows_record_every_rank_and_account_each_regime(monkeypatch, tmp_path):
    """resin_worker.comm_window: the lead opens a recorder window on every rank and takes the regime's steps; another
    driver only takes the same steps; comm_results converts and accounts each window by its regime's name."""
    import sys
    import types
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))
    pytest.importorskip("torch")
    import resin_worker as rw
    from arc import comm_skew

    opened = []
    fake = types.ModuleType("profile_recorder")
    fake.window = lambda folder, k, world, run, meta: opened.append((k, meta["regime"])) or {**meta, **run(), "wall_s": 0.4,
                                                                                            "all_started": True, "all_stopped": True}
    fake.convert = lambda folder, windows, world: []
    monkeypatch.setitem(sys.modules, "profile_recorder", fake)
    monkeypatch.setitem(sys.modules, "comm_skew", comm_skew)
    monkeypatch.setitem(sys.modules, "comm_accounting", ca)
    monkeypatch.setattr(comm_skew, "load", lambda folder, k: _ranks())
    monkeypatch.setattr(rw, "COMM", {"folder": str(tmp_path), "world": 4, "k": 0, "windows": []})
    taken = []
    rw.comm_window("decode b6 @170k", lambda: taken.append("lead") or 2, lead=True)
    rw.comm_window("decode b6 @170k", lambda: taken.append("other driver") or 2, lead=False)
    rw.comm_window("prefill 4096 tok @77k", lambda: taken.append("lead") or 2, lead=True)
    assert opened == [(0, "decode b6 @170k"), (1, "prefill 4096 tok @77k")] and taken == ["lead", "other driver", "lead"]
    out = rw.comm_results(lead=True)
    acc = out["by_regime"]["decode b6 @170k"]
    assert out["missing"] == [] and acc["per_step"]["skew_ms"] == pytest.approx(0.6, abs=1e-3) and acc["world"] == 4
    assert rw.comm_results(lead=False) is None
    # a rank that stalls (profile_recorder's start and stop bounds) leaves the window without its recording: not accounted
    fake.window = lambda folder, k, world, run, meta: {**meta, **run(), "all_started": True, "all_stopped": False,
                                                       "stalled": {"2": {"window": k, "phase": "stop"}}}
    rw.comm_window("decode b1", lambda: 1, lead=True)
    out = rw.comm_results(lead=True)
    assert "stalled ['2']" in out["by_regime"]["decode b1"]["error"] and "per_step" in out["by_regime"]["decode b6 @170k"]
    monkeypatch.setattr(rw, "COMM", None)
    rw.comm_window("decode b1", lambda: taken.append("off") or 1, lead=True)
    assert taken[-1] == "lead"  # no comm windows asked: nothing runs


def _profile_res():
    """An engine measurement of one decode regime with its comm window accounted, and a traced transport site that
    counted the all-to-all kernel (36 rows of 5,120 bf16 per call; its workspace is the op's own state)."""
    acc = ca.account(_ranks(hidden_allreduce=False), steps=2)
    shapes = [{"name": "c0", "count": 2, "tensors": [{"name": "x0", "role": "in", "shape": [36, 5120], "dtype": "bf16"},
                                                     {"name": "x5", "role": "in", "shape": [4, 78_879_104], "dtype": "uint8"},
                                                     {"name": "y", "role": "out", "shape": [36, 5120], "dtype": "bf16"}]}]
    trace = {"sites": [{"site": "moe_a2a_transport", "family": "moe", "self": ["workspace"], "traced": True,
                        "regimes": {"decode b6 @170k": {"us": 3000.0, "calls": 2, "shapes": shapes, "counted": [A2A]}}}]}
    return {"step": {"regimes": [{"batch": 6, "context_tokens": 170_000, "wall_ms": 25.0}],
                     "comm": {"by_regime": {"decode b6 @170k": acc}}}, "trace": trace}


def test_the_kernel_loop_ranks_comm_skew_and_exposed_transfer_with_floors_from_bytes():
    from arc import kernel_loop, kernel_structural
    probe = {"source": "measured", "dram_gbs": 4000.0, "launch_us": 0.5, "alltoall_gbs": 283.7, "alltoall_graph_us": 20.0}
    p = kernel_loop.build_profile(_profile_res(), None, probe)
    by = {s["site"]: s for s in p["sites"]}
    skew, xfer = by["comm all_to_all skew"], by["comm all_to_all exposed transfer"]
    w = p["regimes"]["decode b6 @170k"]["weight"]
    assert skew["family"] == "comm" and skew["floor_us"] == 0.0 and skew["us"] == pytest.approx(w * 600.0, rel=1e-3)
    # 36 x 5,120 bf16 = 368,640 bytes per call, 3/4 of it on the bus at 283.7 GB/s: 0.97 us, under the 20 us latency
    assert xfer["floors"]["decode b6 @170k"] == pytest.approx(2 * 20.0, rel=1e-3)
    assert "moe_a2a_transport" in xfer["floor_basis"]["decode b6 @170k"]
    link = xfer["link"]["decode b6 @170k"][A2A]  # achieved: 368,640 bytes x 3/4 over the transfer of one call
    per_call = _profile_res()["step"]["comm"]["by_regime"]["decode b6 @170k"]["collectives"][A2A]
    assert link["transfer_us_per_call"] == pytest.approx(per_call["transfer_ms"] * 1e3 / per_call["calls_per_step"], rel=1e-3)
    assert link["bytes_per_call"] == 368_640 and link["bus_gbs"] == pytest.approx(
        368_640 * 0.75 / (link["transfer_us_per_call"] * 1e-6) / 1e9, rel=1e-2)
    assert link["peak_gbs"] == 283.7 and set(link["wait_ms"]) == {0, 1, 2, 3}
    assert skew["lost_s_per_h"] == pytest.approx(w * 3600 * 600.0 / 25_000.0, rel=1e-3)
    assert "comm_lost_s_per_h" in p and p["lost_s_per_h"] == pytest.approx(
        sum(s["lost_s_per_h"] for s in p["sites"] if s["family"] != "comm"), rel=1e-6)  # not added to the kernels' total
    assert "structural" in kernel_loop.KernelLoop.why_not(skew)  # ranked, never a kernel task
    levers = kernel_structural.propose(p, {}, {}, {})
    causes = [x["cause"] for x in levers]
    assert "comm_skew" in causes and "comm_overlap" in causes
    one = kernel_loop.build_profile(_profile_res(), None, {k: v for k, v in probe.items() if "alltoall" not in k})
    assert "missing" in {s["site"]: s for s in one["sites"]}["comm all_to_all exposed transfer"]["floor_basis"]["decode b6 @170k"]


def test_t5_fires_on_exposed_collective_time_in_a_profile(tmp_path):
    import json

    from arc import step_structure
    acc = ca.account(_ranks(hidden_allreduce=False), steps=2)  # 0.6 ms skew + 1.0 ms exposed transfer per step
    (tmp_path / "runs" / "profile-x" / "jobs").mkdir(parents=True)
    (tmp_path / "runs" / "profile-x" / "profile" / "P-1").mkdir(parents=True)
    (tmp_path / "runs" / "profile-x" / "jobs" / "P-1.json").write_text(json.dumps({"spec": {"model": "m"}, "setting": "s"}))

    def write(span_ms):
        (tmp_path / "runs" / "profile-x" / "profile" / "P-1" / "P2.json").write_text(json.dumps({"windows": [
            {"what": "prefill", "recorded": {"ranks": [{"span_ms": span_ms}], "comm_split": {"accounting": acc}}}]}))
    write(20.0)
    (t,) = step_structure.comm_t5_triggers("m", [tmp_path])
    assert t["type"] == "T5" and t["numbers"]["comm_exposed_ms_per_step"] == pytest.approx(1.6, abs=1e-3)
    assert "slowest rank" in t["text"] and t["signatures"][0]["sig"].endswith("|comm|exposed")
    write(200.0)  # 0.8% of the step: below the share
    assert step_structure.comm_t5_triggers("m", [tmp_path]) == []
    assert step_structure.comm_t5_triggers("other-model", [tmp_path]) == []


def test_a_local_combine_kernel_is_compute_and_the_a2a_kernels_are_collectives():
    from arc import comm_skew as cs
    for n in ("_k1_combine", "_moe_combine_rows", "dispatch_tokens_kernel"):
        assert not cs.COLLECTIVE.search(n), n
    for n in ("tensorrt_llm::kernels::moe_alltoall::moeA2ADispatchKernel", "moeA2ACombineKernel<bf16>",
              "moeA2ASanitizeExpertIdsKernel", "deep_ep::intranode::dispatch", "ncclDevKernel_AllReduce_Sum_f32_RING_LL",
              "cross_device_reduce_1stage"):
        assert cs.COLLECTIVE.search(n), n
    assert ca.kind_of("moeA2ACombineKernel<bf16>") == "all_to_all" and ca.kind_of("ncclDevKernel_AllReduce_Sum_f32") == "all_reduce"


def test_a_pdl_launched_collective_inside_its_dispatch_is_counted_once():
    """The profiling lane (2026-12-04, DeepSeek's prompt all-to-all): the sanitize kernel is PDL-launched inside the
    dispatch and absorbs the same wait, so per-name waits summed count rank 0's 500 us twice; the kind's totals take
    each rank's union of its all-to-all intervals."""
    us = 1000
    names = ["gemm_kernel", "a2a_dispatch_kernel", "a2a_sanitize_kernel"]
    recs = {0: {"names": names, "kernels": [[0, 1000 * us, 0, 7], [1000 * us, 600 * us, 1, 7], [1050 * us, 570 * us, 2, 8]]},
            1: {"names": names, "kernels": [[0, 1500 * us, 0, 7], [1500 * us, 100 * us, 1, 7], [1550 * us, 70 * us, 2, 8]]}}
    res = ca.account(recs, steps=1)
    per_name = sum(res["collectives"][n]["wait_ms"][0] for n in names[1:])
    assert per_name == pytest.approx(1.0)  # the double count the totals must not carry
    a2a = res["by_kind"]["all_to_all"]
    assert a2a["counted"].startswith("rank union")
    assert a2a["wait_ms"][0] == pytest.approx(0.5) and a2a["wait_ms"][1] == 0
    assert a2a["transfer_ms"] == pytest.approx(0.12) and a2a["comm_ms"] == {0: 0.62, 1: 0.12}
    assert a2a["overlapped_ms"][0] == pytest.approx(0.55) and a2a["overlapped_ms"][1] == pytest.approx(0.05)
    assert res["per_step"]["wait_ms"] == pytest.approx(0.25) and res["per_step"]["comm_ms"] == pytest.approx(0.37)


def test_the_kernel_loops_exposed_transfer_site_counts_overlapping_collectives_once():
    from arc import kernel_loop
    us = 1000
    names = ["gemm_kernel", "a2a_dispatch_kernel", "a2a_sanitize_kernel"]
    recs = {0: {"names": names, "kernels": [[0, 1000 * us, 0, 7], [1000 * us, 600 * us, 1, 7], [1050 * us, 570 * us, 2, 8]]},
            1: {"names": names, "kernels": [[0, 1500 * us, 0, 7], [1500 * us, 100 * us, 1, 7], [1550 * us, 70 * us, 2, 8]]}}
    acc = ca.account(recs, steps=1)
    named = sum(c["exposed_transfer_ms"] for c in acc["collectives"].values())
    assert named == pytest.approx(0.17)  # 0.1 + 0.07: the 0.05 ms both kernels spent together, twice
    sites = kernel_loop.comm_sites({"prefill": acc}, {"prefill": {"wall_us": 2000.0, "weight": 1.0}}, {}, {})
    exposed, = [s for s in sites if s["site"] == "comm all_to_all exposed transfer"]
    assert exposed["regimes"]["prefill"]["us"] == pytest.approx(acc["by_kind"]["all_to_all"]["exposed_transfer_ms"] * 1e3)
    assert exposed["regimes"]["prefill"]["us"] == pytest.approx(120.0)
