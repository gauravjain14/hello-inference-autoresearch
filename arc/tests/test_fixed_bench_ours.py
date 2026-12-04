"""The benchmark runner for our engine (arc/fixed_bench_run.py, engine "resin"), the time limits from the measured
warm-up, and a named setting chosen for a benchmark (infra/launcher/named_settings.py, job_resin). No GPU."""
from __future__ import annotations

import pytest

from arc import fixed_bench_run as fr
from arc import fixed_benchmark as fb
from infra.launcher import named_settings as ns

DS = {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "revision": "314113f8a7dadb388215396ba5fbee2c610a04d6",
      "hardware": {"gpu": "H200", "count": 4}, "workload": {"kind": "agentx", "mode": "official", "conc": [16]}}
INK = {**DS, "model": "thinkingmachines/Inkling-2-Mini", "hardware": {"gpu": "H200", "count": 1}}


def test_our_engine_runs_one_locked_job_per_load_forcing_the_files_length():
    jobs = fr.plan(DS, "resin", "fixed", [64, 16], setting="frozen-1203")
    assert [j["job"] for j in jobs] == ["resin", "resin"] and [j["params"]["conc"] for j in jobs] == [[16], [64]]
    p = jobs[0]["params"]
    assert (p["synthetic_al"], p["setting"], p["benchmark"], p["duration_s"]) == (3.51, "frozen-1203", "fixed", 3600)
    assert p["skip_accuracy"] is True and p["oracle_file"] is None and p["profile"] is False
    assert jobs[0]["label"] == "lane-bench-fixed-deepseek-v4.1-flash-resin-frozen-1203-c16"
    i = fr.plan(INK, "resin", "fixed", [16])[0]["params"]
    assert i["synthetic_al"] is None and i["setting"] is None  # Inkling: real acceptance, the setting in use
    assert fr.plan(DS, "resin", "v0", [16])[0]["params"]["synthetic_al"] is None


def test_a_setting_is_our_engines_and_other_engines_are_refused():
    with pytest.raises(fb.FixedBenchmarkError, match="our engine"):
        fr.plan(DS, "vllm", "fixed", [16], setting="frozen-1203")
    with pytest.raises(fb.FixedBenchmarkError, match="vllm .* or resin"):
        fr.plan(DS, "sglang", "fixed", [16])
    with pytest.raises(fb.FixedBenchmarkError):
        fr.plan({**DS, "workload": {**DS["workload"], "mode": "fast"}}, "resin", "fixed", [16])


def test_the_time_limit_is_worked_out_from_the_measured_parts():
    assert fr.warmup_requests(16) == 177  # counted in both runs' harness logs
    want = int(1.25 * (175 + 177 * 36.4 + 3600 + 1800))  # vLLM Inkling: its start and warm-up rate, measured
    assert fr.timeout_s(INK["model"], "vllm", 16) == want == 15_022
    assert fr.plan(INK, "vllm", "fixed", [16])[0]["params"]["timeout_s"] == want
    ours = int(1.25 * (2 * 139 + 177 * 60.7 + 3600 + 1800))  # two starts: the checks' and the load's fresh one
    assert fr.timeout_s(INK["model"], "resin", 16) == ours
    assert fr.timeout_s(DS["model"], "vllm", 1) == 9_000  # never under the old floor
    assert fr.timeout_s(INK["model"], "resin", 128) == 86_400  # never over Modal's limit


def test_a_named_setting_brings_its_own_split_and_gate():
    d = ns.find(DS["model"], "H200", 4)
    frozen = ns.topology(DS["model"], "H200", 4, {"attn_tp": 4}, "frozen-1203")
    assert {k: frozen[k] for k in ("attn_dp", "cp", "ep")} == d["settings"]["frozen-1203"]["layout"]
    assert ns.refusal(DS["model"], "H200", 4, 4, frozen, "frozen-1203") is None
    assert "has not passed its gate" in ns.refusal(DS["model"], "H200", 4, 4, frozen, "frozen-1203-a")
    assert "no setting 'nope'" in ns.refusal(DS["model"], "H200", 4, 4, frozen, "nope")
    default = ns.topology(DS["model"], "H200", 4, {"attn_tp": 1, "attn_dp": 4, "cp": 1, "ep": 4})
    assert ns.refusal(DS["model"], "H200", 4, 4, default) is None  # without a name: the one in use, as before


def test_a_setting_no_file_names_is_refused(monkeypatch, tmp_path):
    from arc.tests.test_engine_layout import _job
    _, res, _ = _job(monkeypatch, tmp_path, None, more={"setting": "release"})  # gpt-oss has no settings file
    assert "no settings file names this model" in res["error"]


class _Orch:
    """The orchestrator's surface that quality() uses: a recorded reference found (or not) by exact key."""

    def __init__(self, ref, ref_params=None):
        from types import SimpleNamespace
        self.ref, self.recs, self.jobs, self.resolved = ref, [], [], 0
        self.ref_params = ref_params or {}  # the reference settings the caller asks for: part of the exact key
        self.spec = SimpleNamespace(fidelity=SimpleNamespace(accuracy_tol=0.005))

    def resolve_reference(self):
        self.resolved += 1

    def reference_params(self):  # the run's own reference settings, asked for when the caller names none
        return dict(self.ref_params)

    def reused(self, kind, params):
        assert (kind, params) == ("reference", self.ref_params)
        return self.ref

    def reuse_key(self, kind, params):
        assert params == self.ref_params
        return {"kind": kind, "model": "m", "settings": {"gsm_max_tokens": params.get("gsm_max_tokens", 2048)}}

    def rec(self, stream, kind, **kw):
        self.recs.append((stream, kind, kw))

    def job(self, name, params, tag):
        self.jobs.append((name, params, tag))
        return {"accuracy": {"eval": "gsm8k", "acc": 0.9658, "n": 1319}, "app_id": "ap-x"}


def test_quality_runs_the_gate_checks_on_the_given_engine_against_a_reused_reference():
    from arc.orchestrator import ROOT as HOME
    o = _Orch({"oracle_file": "runs/q1/artifacts/reference/oracle.json", "accuracy": {"acc": 0.9666}, "reused_from": "v2"})
    res = fr.quality("q1", "frozen-1203", "/trees/bench", orch=o, log=lambda *_: None)
    (name, p, tag), = o.jobs
    assert name == "resin" and tag == "quality-frozen-1203" and p["conc"] == [] and p["resin_src"] == "/trees/bench"
    assert p["oracle_file"] == str(HOME / "runs/q1/artifacts/reference/oracle.json") and p["setting"] == "frozen-1203"
    assert "skip_accuracy" not in p and p["ref_accuracy"] == {"acc": 0.9666} and o.resolved == 1
    assert o.recs[-1][1] == "quality_done" and o.recs[-1][2]["reused_from"] == "v2" and not res.get("error")


def test_quality_reuses_only_the_reference_with_its_own_settings_and_grades_like_for_like():
    """The lead (2026-12-03 19:40): candidate and reference on the same prompts, template and answer limit; the
    reference's limit is part of its key, and the verdict is against that reference, saying which one it was."""
    ref = {"oracle_file": "runs/q1/artifacts/reference/oracle.json", "accuracy": {"acc": 0.9666, "n": 1319},
           "reused_from": "v2", "reuse_key_sha": "ba17c7d73d06"}
    o = _Orch(ref, {"gsm_max_tokens": 16384})
    fr.quality("q1", "frozen-1203", "/trees/bench", orch=o, log=lambda *_: None, ref_params={"gsm_max_tokens": 16384})
    done = o.recs[-1][2]
    assert done["reference"]["settings"] == {"gsm_max_tokens": 16384} and done["reference"]["key_sha"] == "ba17c7d73d06"
    assert done["verdict"]["pass"] is True and done["verdict"]["ref_acc"] == 0.9666 and "ref_floor" not in done
    assert "GSM8K limit 16384" in done["summary"] and "ba17c7d73d06" in done["summary"]


def test_quality_never_measures_the_reference_itself():
    o = _Orch(None)
    res = fr.quality("q1", "frozen-1203", "/trees/bench", orch=o, log=lambda *_: None)
    assert res["refused"] and o.jobs == [] and o.recs[-1][1] == "quality_refused" and res["key"]["kind"] == "reference"


def test_a_setting_waiting_for_its_gate_runs_only_as_a_labelled_benchmark_load():
    """Ported from lane-fixedbench-combined 866f3dc: a setting whose gate is waiting (release-rs) may run its scored-load
    measurement, labelled not counted until its gate passes; nothing else may run it."""
    d = ns.find(INK["model"], "H200", 1)
    assert d["settings"]["release-rs"]["gate"] == "waiting"
    topo = ns.topology(INK["model"], "H200", 1, {"attn_tp": 1, "attn_dp": 1, "cp": 1, "ep": 1}, "release-rs")
    assert "has not passed its gate" in ns.refusal(INK["model"], "H200", 1, 1, topo, "release-rs")
    assert ns.refusal(INK["model"], "H200", 1, 1, topo, "release-rs", gate_waiting_ok=True) is None
    j = fr.plan(INK, "resin", "fixed", [16], setting="release-rs", gate_waiting_ok=True)[0]
    assert j["params"]["gate_waiting_ok"] is True
    assert fr.plan(INK, "resin", "fixed", [16])[0]["params"]["gate_waiting_ok"] is False


def test_a_loads_queue_class_can_be_set_by_the_environment(monkeypatch):
    """ARC_FIXED_PRIORITY: a sweep's high-user loads wait at lane class (the owner, 2026-12-04 05:20)."""
    seen = {}

    def fake_lease(gpus, label, wait_s=0, poll_s=0, priority=None, lease_id=None):
        import contextlib

        seen["priority"] = priority

        @contextlib.contextmanager
        def cm():
            yield "lease-1"
        return cm()
    import arc.gpu_lease as gl
    monkeypatch.setattr(gl, "gpu_lease", fake_lease)
    monkeypatch.setenv("ARC_FIXED_PRIORITY", "lane")
    with fr._lease({"gpus": 1, "label": "lane-bench-fixed-x-c64"}, attach=False) as (lease, adopted):
        assert lease == "lease-1" and not adopted
    assert seen["priority"] == "lane"


def test_open_loads_per_label_and_a_stop_closes_only_its_own_start():
    rows = [{"kind": "load_start", "engine": "resin", "conc": 2, "label": "fsl-c2", "start_id": "a", "t": "1"},
            {"kind": "load_start", "engine": "resin", "conc": 2, "label": "tier-c2", "start_id": "b", "t": "2"},
            {"kind": "load_start", "engine": "vllm", "conc": 2, "label": "vllm-c2", "start_id": "c", "t": "3"},
            {"kind": "load_start", "engine": "vllm", "conc": 2, "label": "vllm-c2", "start_id": "d", "t": "4"},
            {"kind": "load_stopped", "engine": "resin", "conc": 2, "label": "fsl-c2", "start_id": "a"},
            {"kind": "load_stopped", "engine": "vllm", "conc": 2, "label": "vllm-c2", "start_id": "c"},
            {"kind": "load_stopped", "engine": "vllm", "conc": 2, "label": "vllm-c2", "start_t": "3"}]
    got = {(r["label"], r["start_id"]) for r in fr.open_loads(rows)}
    assert got == {("tier-c2", "b"), ("vllm-c2", "d")}  # the re-posted vLLM load stays open; fsl's stop leaves tier's
    legacy = rows[:2] + [{"kind": "load_done", "engine": "resin", "conc": 2}]  # an old record: no label, closes both
    assert fr.open_loads(legacy) == []


def test_a_stopped_load_records_load_stopped_with_its_start(monkeypatch):
    """A load stopped while it waits for its GPU: load_queued, then load_stopped naming it; never load_start."""
    recs = []
    jobs = fr.plan(INK, "resin", "fixed", [16], setting="release-rs", gate_waiting_ok=True)

    def waiting_lease(gpus, label, wait_s=0, poll_s=0, priority=None, lease_id=None):
        raise KeyboardInterrupt("signal 15")
    import arc.gpu_lease as gl
    monkeypatch.setattr(gl, "gpu_lease", waiting_lease)
    monkeypatch.setattr(fr, "_subprocess_job", lambda rid, j, attach=False: fr._lease(j, False).__enter__())
    try:
        fr.run("r", {"model": INK["model"], "hardware": INK["hardware"], "workload": INK["workload"]}, "resin", "fixed",
               [16], record=lambda stream, rec: recs.append(rec), read=lambda stream: [], setting="release-rs",
               gate_waiting_ok=True, fresh=True)
    except KeyboardInterrupt:
        pass
    assert [r["kind"] for r in recs] == ["load_queued", "load_stopped"]
    queued, stop = recs
    assert stop["start_id"] == queued["start_id"] == queued["want_id"] and stop["stage"] == "waiting for a GPU (never ran)"
    assert stop["why"] == "the runner was stopped" and stop["label"] == jobs[0]["label"]
    assert fr.open_loads(recs) == [] and fr.queued_loads(recs) == []


def test_a_load_is_queued_until_its_lease_and_measuring_after(monkeypatch):
    recs, seen = [], {}
    import contextlib
    import arc.gpu_lease as gl

    @contextlib.contextmanager
    def lease(gpus, label, wait_s=0, poll_s=0, priority=None, lease_id=None):
        seen["want"] = lease_id
        assert [r["kind"] for r in recs] == ["load_queued"] and fr.queued_loads(recs)  # queued while it waits
        yield lease_id
    monkeypatch.setattr(gl, "gpu_lease", lease)
    j = fr.plan(INK, "resin", "fixed", [16], setting="release-rs", gate_waiting_ok=True)[0]
    j.update(_start_id="w1", _on_leased=lambda: recs.append({"kind": "load_start", "engine": "resin", "conc": 16,
                                                             "label": j["label"], "start_id": "w1"}))
    recs.append({"kind": "load_queued", "engine": "resin", "conc": 16, "label": j["label"], "start_id": "w1"})
    with fr._lease(j, attach=False) as (lease_id, adopted):
        assert lease_id == "w1" == seen["want"] and not adopted
        assert [r["kind"] for r in recs] == ["load_queued", "load_start"]
        assert fr.queued_loads(recs) == [] and [r["start_id"] for r in fr.open_loads(recs)] == ["w1"]


def test_a_callers_own_job_is_queued_then_started_then_done():
    recs = []
    fr.run("r", {"model": INK["model"], "hardware": INK["hardware"], "workload": INK["workload"]}, "resin", "fixed", [16],
           job_fn=lambda rid, j: {"points": [], "error": "x"}, record=lambda stream, rec: recs.append(rec),
           read=lambda stream: [], setting="release-rs", gate_waiting_ok=True)
    assert [r["kind"] for r in recs] == ["load_queued", "load_start", "load_done"]
    assert fr.open_loads(recs) == [] and fr.queued_loads(recs) == []


def test_one_settings_result_never_closes_another_settings_load_at_the_same_users():
    """2026-12-04 06:12: fsl's 1-user load_done (no label then) closed fsl-tier's running 1-user load."""
    tier = "lane-bench-fixed-inkling-2-mini-resin-release-farfa-fsl-tier-c1"
    fsl = "lane-bench-fixed-inkling-2-mini-resin-release-farfa-fsl-c1"
    rows = [{"kind": "load_start", "engine": "resin", "conc": 1, "label": fsl, "t": "05:02"},
            {"kind": "load_start", "engine": "resin", "conc": 1, "label": tier, "t": "05:27"},
            {"kind": "load_done", "engine": "resin", "conc": 1, "named_setting": {"name": "release-farfa-fsl"}}]
    assert [r["label"] for r in fr.open_loads(rows)] == [tier]
    rows.append({"kind": "load_done", "engine": "resin", "conc": 1, "named_setting": {"name": "release-farfa-fsl-tier"}})
    assert fr.open_loads(rows) == []
    vllm = [{"kind": "load_start", "engine": "vllm", "conc": 1, "label": "x-vllm-c1-baseline", "t": "1"},
            {"kind": "load_done", "engine": "vllm", "conc": 1}]  # no setting: every start of its engine and load
    assert fr.open_loads(vllm) == []


def test_load_done_names_its_label_and_start():
    recs = []
    fr.run("r", {"model": INK["model"], "hardware": INK["hardware"], "workload": INK["workload"]}, "resin", "fixed", [16],
           job_fn=lambda rid, j: {"points": [], "error": "x"}, record=lambda stream, rec: recs.append(rec),
           read=lambda stream: [], setting="release-rs", gate_waiting_ok=True)
    done = recs[-1]
    assert done["kind"] == "load_done" and done["label"] == recs[0]["label"] and done["start_id"] == recs[0]["start_id"]
