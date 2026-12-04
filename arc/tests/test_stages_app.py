"""The owner's stages from a run's records: where each record goes, what each stage's state and number are, and who
counts as a person who had to step in."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from arc import kb, ledger, stages_app


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(kb, "load", lambda: [])  # no hardware measured unless a test says so
    monkeypatch.delenv("ARC_APP_HOMES", raising=False)
    monkeypatch.setattr(stages_app, "_worktrees", lambda: [])   # no other homes in a test unless it says so
    monkeypatch.setattr(stages_app, "_homes", None)
    monkeypatch.setattr(stages_app, "_index", None)
    monkeypatch.setattr(stages_app, "_ttl", {})
    monkeypatch.setattr(stages_app, "_per_model", {})
    stages_app._cache.clear()
    return "r-stages"


def _add(run, stream, rec):
    ledger.append(run, stream, rec)


def _by(run):
    return {s["id"]: s for s in stages_app.stages(run)["stages"]}


def _roofline(tmp_path, run, label="datasheet"):
    (tmp_path / "runs" / run / "analysis").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / run / "analysis" / "roofline.json").write_text(json.dumps({
        "generated": "2026-12-03T10:50:07-08:00", "commit": "38355a9", "model": {"name": "deepseek-ai/DeepSeek-V4.1-Flash"},
        "hardware": {"gpu": "H200", "count": 4, "quantities": {"hbm_tbs": {"value": 4.8, "label": label}}},
        "rows": [{"id": "CP4/decode/1", "layout": "CP4 + EP4 (ours)", "phase": "decode", "users": 1, "bound_ms": 3.3,
                  "binds": "memory", "measured_ms": {"value": None}},
                 {"id": "TP4/decode/1", "layout": "TP4 + EP4", "phase": "decode", "users": 1, "bound_ms": 1.9,
                  "binds": "memory", "measured_ms": {"value": None}}]}))


def _hw(*quantities):
    return [SimpleNamespace(id=f"hw/h200/{q}", kind="measurement", date="2026-12-03", measured_by="run x, bring-up probe",
                            evidence=[{"path": "runs/x/artifacts/hwprobe/hwprobe.json"}],
                            structured={"hw": {"quantity": q, "value": 4.36, "unit": "TB/s", "datasheet": 4.8}}) for q in quantities]


def test_every_record_lands_in_one_stage_or_is_counted_as_not_sorted(run):
    _add(run, "lane_a", {"t": "2026-12-01T21:01:22-08:00", "kind": "full_model_4xH200", "commit": "fdb99b6",
                         "gpus": ["H200"] * 4, "startup": {"ok": True, "minutes": 13.3}})
    _add(run, "kar", {"t": "2026-12-01T22:31:59-08:00", "kind": "kar_task", "id": "K1"})
    _add(run, "kar", {"t": "2026-12-02T09:01:34-08:00", "kind": "kernel_port", "id": "K1-prefill-vllm", "task": "K1"})
    _add(run, "lane_m", {"t": "2026-12-02T09:00:00-08:00", "kind": "tests_cputests"})
    d = stages_app.stages(run)
    by = {s["id"]: s for s in d["stages"]}
    assert by["v0"]["records"] == 1 and by["v0"]["state"] == "no_gate"  # records, but no gate recorded
    assert (by["v0"]["key"]["label"], by["v0"]["key"]["value"]) == ("Starts on Resin", "yes")
    assert "13.3 min" in by["v0"]["key"]["detail"] and by["v0"]["key"]["source"]["commit"] == "fdb99b6"
    assert by["v2"]["records"] == 2 and any(f["title"] == "Kernels worked on" and f["value"] == 1 for f in by["v2"]["findings"])
    assert by["v1"]["state"] == "not_started" and by["v1"]["key"] is None and by["v1"]["first"] is None
    assert d["unsorted"] == {"records": 1, "kinds": {"tests_cputests": 1}}
    assert d["by_app"] is False  # no spec.json: agents built it, not the app


def test_people_are_the_lead_and_the_owner_and_titles_drop_their_opening(run):
    _add(run, "decisions", {"t": "2026-12-03T02:16:00-08:00", "kind": "decision",
                            "summary": "Owner ~02:16: deadline moved to 06:30 am PST Dec 3; wants results that beat everyone."})
    _add(run, "decisions", {"t": "2026-12-02T12:30:00-08:00", "kind": "correction", "summary": "Lead: RETRACTION of the 11:25 decision record."})
    _add(run, "decisions", {"t": "2026-12-02T14:16:00-08:00", "kind": "observation", "summary": "Replay 140 c16 measured."})
    p = stages_app.stages(run)["people"]
    assert (p["count"], p["owner"], p["lead"]) == (2, 1, 1)
    assert p["items"][0]["by"] == "owner" and p["items"][0]["title"] == "Deadline moved to 06:30 am PST Dec 3"  # newest first
    assert p["items"][0]["text"].startswith("Owner ~02:16:")  # the full text stays for the reader who opens it
    assert p["items"][1]["title"] == "RETRACTION of the 11:25 decision record"


def test_a_development_benchmark_is_never_a_key_number_and_no_measurement_is_used_twice(run, tmp_path):
    """v3's number is the profile's idle time, v1's the biggest part of the step, v2's the speed of light: three
    different measurements. A 1,200 s benchmark result is no stage's number."""
    _add(run, "stack", {"t": "2026-12-03T07:56:24-08:00", "kind": "turn_overlap_result", "conc": 16,
                        "result": {"p90_intvty": 56.69, "tput_per_gpu": 15570.4}})
    assert _by(run)["v3"]["records"] == 1 and _by(run)["v3"]["key"] is None
    _add(run, "stack", {"t": "2026-12-03T10:57:14-08:00", "kind": "one_user_profile", "commit": "8c4b76e",
                        "overlap_off_tetris_10": {"step_ms": 18.3}, "overlap_on_tetris_10": {"step_ms": 13.8},
                        "decode_profile_ms_per_step_rank0": {"idle_between_kernels": 5.0, "dense_tilelang": 5.2, "nccl": 1.7}})
    _roofline(tmp_path, run)
    by = _by(run)
    assert (by["v1"]["key"]["value"], by["v1"]["key"]["label"]) == (5.2, "Biggest part: dense matmuls")
    assert by["v3"]["key"]["value"] == 5.0 and by["v3"]["key"]["label"] == "GPU idle per step"
    assert by["v2"]["key"]["value"] == round(100 * 3.3 / 13.8) and by["v2"]["key"]["unit"] == "%"
    v05 = by["v0.5"]["key"]
    assert (v05["value"], v05["kind"], v05["layout"]) == (3.3, "calculated", "CP4 + EP4")
    keys = [str(s["key"]["value"]) for s in by.values() if s["key"]]
    assert len(keys) == len(set(keys))
    assert "15570" not in json.dumps(stages_app.stages(run)["stages"])
    step = stages_app.stages(run)["step"]
    assert (step["measured"], step["bound"], step["layout"]) == (13.8, 3.3, "CP4 + EP4")


def test_hardware_switches_by_itself_when_the_gpu_is_measured_and_again_when_the_bounds_use_it(run, tmp_path, monkeypatch):
    _add(run, "stack", {"t": "2026-12-03T01:15:04-08:00", "kind": "layout_bench"})
    _roofline(tmp_path, run, "datasheet")
    assert _by(run)["v0.5"]["label"] == "Waiting on a measured H200"
    monkeypatch.setattr(kb, "load", lambda: _hw("hbm_tbs", "bf16_tflops"))
    stages_app._cache.clear()   # the page's cache follows the KB file; this test changes the KB without touching a file
    v05 = _by(run)["v0.5"]
    assert v05["label"] == "Waiting on bounds from the measured GPU"
    assert any(f["title"].startswith("Memory bandwidth") and f["kind"] == "measured" and f["note"] == "91% of the datasheet"
               for f in v05["findings"])
    _roofline(tmp_path, run, "measured")   # the roofline is redone with the measured values
    v05 = _by(run)["v0.5"]
    assert v05["state"] == "no_gate" and not v05["label"].startswith("Waiting")


def test_a_run_the_app_started_takes_its_states_from_its_phases_and_counts_only_outside_steps(run, tmp_path):
    (tmp_path / "runs" / run).mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / run / "spec.json").write_text(json.dumps({"model": "thinkingmachines/Inkling-2-Mini", "stage": "v0",
                                                                   "hardware": {"gpu": "H200", "count": 1}, "reference": "vllm"}))
    for ph in ("plan", "hardware", "reference", "calibration"):
        _add(run, "phases", {"t": "2026-12-03T12:12:12-08:00", "kind": "phase_skipped", "phase": ph, "summary": "not part of stage v0"})
    _add(run, "phases", {"t": "2026-12-03T12:12:13-08:00", "kind": "phase_done", "phase": "weights", "result": {"gb": 20.19}})
    _add(run, "phases", {"t": "2026-12-03T12:12:28-08:00", "kind": "phase_waiting", "phase": "engine", "summary": "waiting for 1 GPU(s): 4/6 leased"})
    _add(run, "decisions", {"t": "2026-12-03T12:12:28-08:00", "kind": "decision", "summary": "Stage v0: prefix caching off."})
    _add(run, "control", {"t": "2026-12-03T12:19:22-08:00", "kind": "run_failed", "summary": "engine: RuntimeError"})
    _add(run, "control", {"t": "2026-12-03T12:20:53-08:00", "kind": "resume_requested", "summary": "resumed from the launcher"})
    d = stages_app.stages(run)
    by = {s["id"]: s for s in d["stages"]}
    assert d["by_app"] and d["current"] == "v0" and d["meta"]["reference"] == "vllm"
    assert by["v0"]["state"] == "waiting" and by["v0"]["label"] == "Waiting for 1 GPU(s): 4/6 leased"
    assert all(by[s]["state"] == "skipped" for s in ("v0.5", "v1", "v2", "v3", "v4"))  # a stage-v0 run does v0 only
    assert by["v4"]["records"] == 0  # the run's own bookkeeping (run_failed in control) is no benchmark
    assert any(f["title"] == "Weights fetched" and f["value"] == 20.19 for f in by["v0"]["findings"])
    p = d["people"]  # the app's own decision is not a person's step; a resume from outside, with no account, is
    assert p["count"] == 1 and p["items"][0]["kind"] == "resume_requested" and p["after_launch"] == 1
    _add(run, "phases", {"t": "2026-12-03T12:30:00-08:00", "kind": "phase_running", "phase": "engine"})
    assert _by(run)["v0"]["state"] == "running"
    _add(run, "phases", {"t": "2026-12-03T12:40:00-08:00", "kind": "phase_failed", "phase": "engine", "summary": "worker ended"})
    assert _by(run)["v0"]["state"] == "failed"
    _add(run, "phases", {"t": "2026-12-03T12:50:00-08:00", "kind": "phase_done", "phase": "engine"})
    by = _by(run)  # the engine is done, the report is not: the stage is still going
    assert by["v0"]["state"] == "running" and by["v0"]["label"] == "In progress, 2 phases done" and by["v0"]["key"]["value"] == "yes"
    _add(run, "phases", {"t": "2026-12-03T12:51:00-08:00", "kind": "phase_done", "phase": "report"})
    assert _by(run)["v0"]["state"] == "done"


def test_interventions_count_once_each_and_a_note_can_strike_one_out(run, tmp_path):
    """As arc/runs.py interventions() reads them: each account, before or after launch; an operator_note marks one
    recorded in error; an operator record an account covers is not counted again."""
    (tmp_path / "runs" / run).mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / run / "spec.json").write_text(json.dumps({"model": "m/Inkling", "stage": "v0"}))
    who = "agent (the v0 agent)"
    for rec in ({"kind": "run_created"},                                                          # 0
                {"kind": "run_failed", "summary": "engine: worker ended"},                         # 1
                {"kind": "resume_requested", "summary": "resumed from the launcher"},              # 2
                {"kind": "operator_intervention", "who": who, "before_launch": True, "what": "Merged the release engine 0638c97",
                 "why": "the product refused Inkling on H200", "commit": "09ab313", "records": []},  # 3
                {"kind": "operator_intervention", "who": who, "before_launch": True, "what": "Wrote arc/support.py", "records": []},  # 4
                {"kind": "operator_intervention", "who": who, "before_launch": False, "what": "Resumed the run",
                 "records": [1, 2]},                                                               # 5
                {"kind": "operator_note", "who": who, "records": [4], "summary": "control#4 was recorded in error"},
                {"kind": "stop_requested", "summary": "stopped by hand"}):                         # 7: no account covers it
        _add(run, "control", {"t": "2026-12-03T12:50:30-08:00", **rec})
    p = stages_app.stages(run)["people"]
    assert (p["count"], p["before_launch"], p["after_launch"]) == (3, 1, 2)  # control#4 struck out by the note
    titles = {x["title"] for x in p["items"]}
    assert "Merged the release engine 0638c97" in titles and "Wrote arc/support.py" not in titles
    assert sum(x["kind"] == "resume_requested" for x in p["items"]) == 0  # the account of control#5 covers it
    loose = next(x for x in p["items"] if x["kind"] == "stop_requested")
    assert loose["when"] == "after launch" and "no account" in loose["text"]
    merged = next(x for x in p["items"] if x["title"].startswith("Merged"))
    assert merged["text"] == "Merged the release engine 0638c97. Why: the product refused Inkling on H200. Commit 09ab313."


def test_runs_in_another_home_are_listed_and_read_and_test_runs_are_not(run, tmp_path, monkeypatch):
    other = tmp_path / "other"
    for rid, spec in (("ink-1203-121212", {"model": "m/Inkling", "stage": "v0"}),
                      ("ink-1203-121121-dry", {"model": "m/Inkling", "stage": "v0", "dry_run": True})):
        (other / "runs" / rid / "ledger").mkdir(parents=True)
        (other / "runs" / rid / "spec.json").write_text(json.dumps(spec))
    (other / "runs" / "ink-1203-121212" / "ledger" / "phases.jsonl").write_text(
        json.dumps({"rec": {"t": "2026-12-03T12:12:13-08:00", "kind": "phase_start", "phase": "engine"}}) + "\n")
    assert stages_app.run_dir("ink-1203-121212") is None
    monkeypatch.setenv("ARC_APP_HOMES", str(other))
    assert [r["id"] for r in stages_app.runs()] == ["ink-1203-121212"]
    d = stages_app.stages("ink-1203-121212")
    assert d["by_app"] and not d["launcher_knows"] and _by("ink-1203-121212")["v0"]["state"] == "running"


def test_the_flagship_detail_is_built_once_until_its_ledger_changes(tmp_path, monkeypatch):
    """The run list and the run page both need the flagship's detail; it is rebuilt when a ledger file changes or
    after 10 s, not on every request (it took up to 6.6 s under load and made the report wait 7 s)."""
    from arc import app_api
    led = tmp_path / app_api.FLAGSHIP / "ledger"
    led.mkdir(parents=True)
    (led / "points.jsonl").write_text("{}\n")
    monkeypatch.setattr(app_api, "RUNS", tmp_path)
    built = []
    monkeypatch.setattr(app_api, "flagship_detail", lambda: built.append(1) or {"n": len(built)})
    app_api._detail_cache.clear()
    assert app_api.cached_flagship_detail() == {"n": 1} and app_api.cached_flagship_detail() == {"n": 1}
    (led / "points.jsonl").write_text("{}\n{}\n")   # a new record
    assert app_api.cached_flagship_detail() == {"n": 2}
    monkeypatch.setattr(app_api, "DETAIL_TTL_S", 0.0)
    assert app_api.cached_flagship_detail() == {"n": 3}


def test_the_ledger_route_reads_and_checks_the_ledger_once_until_it_changes(tmp_path, monkeypatch):
    """The report asks for several streams at once; each request used to read and check every record again."""
    from arc import app_api
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(app_api, "RUNS", tmp_path / "runs")
    ledger.append("r-led", "points", {"t": "2026-12-03T10:00:00-08:00", "kind": "agentx_point", "summary": "Point A"})
    ledger.append("r-led", "decisions", {"t": "2026-12-03T11:00:00-08:00", "kind": "decision", "summary": "Lead: go"})
    app_api._ledger_cache.clear()
    reads = []
    real = app_api._read_raw
    monkeypatch.setattr(app_api, "_read_raw", lambda rid, s: reads.append(s) or real(rid, s))
    a = app_api.run_ledger("r-led", stream=None, offset=0, limit=100, q=None)
    b = app_api.run_ledger("r-led", stream=["points"], offset=0, limit=100, q="point a")
    assert len(reads) == 2  # two streams, read once for both requests
    assert [r["summary"] for r in a["records"]] == ["Lead: go", "Point A"] and a["ok"] is True  # newest first, chain good
    assert [r["id"] for r in b["records"]] == ["points:0"] and "_text" not in b["records"][0]
    assert {s["name"]: s["records"] for s in a["streams"]} == {"decisions": 1, "points": 1}
    ledger.append("r-led", "points", {"t": "2026-12-03T12:00:00-08:00", "kind": "agentx_point", "summary": "Point B"})
    c = app_api.run_ledger("r-led", stream=["points"], offset=0, limit=100, q=None)
    assert [r["summary"] for r in c["records"]] == ["Point B", "Point A"]  # a new record is seen at once


def test_the_profile_shown_is_the_newest_with_bounds_and_a_relimit_reaches_the_run_page(run, tmp_path, monkeypatch):
    """A capture by another tool (nsys) has no bounds and must not replace the full profile; and when the profiler
    rewrites its records (a relimit), the run page's number follows without waiting for a ledger change."""
    import os
    _roofline(tmp_path, run)
    _add(run, "stack", {"t": "2026-12-03T01:15:04-08:00", "kind": "layout_bench"})
    base = tmp_path / "runs" / "profile-x" / "profile"
    job = {"checkpoint": "/hf/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/x", "gpus": ["NVIDIA H200"] * 4}

    def scenario(folder, rows, tool=None, mtime=0):
        (base / folder).mkdir(parents=True, exist_ok=True)
        (base / folder / "job_result.json").write_text(json.dumps(job))
        rec = {"scenario": {"id": "D1", "kind": "decode", "batch": 1, "prompt_tokens": 512}, "limits": [{"rank": 0, "limits_row": "h200x4/CP4 x EP4/decode_short/1", "rows": rows}],
               "windows": [{"step_ms": [14.4], "recorded": {"ranks": [{"rank": 0, "ms_per_step": {"dense": 10.4}}]}}], **({"tool": tool} if tool else {})}
        (base / folder / "D1.json").write_text(json.dumps(rec))
        os.utime(base / folder / "job_result.json", (mtime, mtime))
    scenario("B-1", [{"limit_row": "memory", "groups": ["dense"], "measured_ms": 10.4, "limit_ms": 3.649, "lost_ms": 6.75}], mtime=1000)
    scenario("D-nsys-2", [{"limit_row": "memory", "groups": ["dense"], "measured_ms": 10.4, "limit_ms": None, "lost_ms": None}], tool="nsys", mtime=2000)
    by = _by(run)
    assert by["v1"]["key"]["value"] == 6.75 and by["v1"]["key"]["label"] == "Biggest gap: memory-bound work"
    assert stages_app.profiles(run)["folder"].endswith("profile/B-1")
    scenario("B-1", [{"limit_row": "memory", "groups": ["dense"], "measured_ms": 10.4, "limit_ms": 3.649, "lost_ms": 6.7}], mtime=1000)
    (base / "B-1" / "D1.json").touch()   # rewritten by a relimit; job_result.json keeps its time
    assert _by(run)["v1"]["key"]["value"] == 6.7


def test_a_lease_belongs_to_a_run_only_by_its_exact_run_id():
    """Two jobs once showed as the Inkling results run's: the benchmark agent's lease and the 140817 run's engine."""
    from arc.inkling_app import lease_run
    runs = ["inkling-2-mini-h200x1-1203", "inkling-2-mini-h200x1-1203-140817", "qwen3-30b-a3b-instru-h200x1-1203-124809"]
    assert lease_run("lane-bench-fixed-inkling-2-mini-vllm-c16-baseline", runs) is None
    assert lease_run("run-inkling-2-mini-h200x1-1203-140817-engine", runs) == "inkling-2-mini-h200x1-1203-140817"
    assert lease_run("run-inkling-2-mini-h200x1-1203-engine", runs) == "inkling-2-mini-h200x1-1203"
    assert lease_run("run-qwen3-30b-a3b-instru-h200x1-1203-124809-g-port-r0-1-4", runs) == "qwen3-30b-a3b-instru-h200x1-1203-124809"
    assert lease_run("lane-profile-profile-dsv41-h200x4-1203-D-ncu-2.json", runs) is None


def test_how_a_run_ended_is_read_from_its_own_records_and_its_stage_from_its_spec(run, tmp_path):
    """A v0 run whose load overran with nothing measured ended with no measurement; a run that stops after the hardware
    probe is a v0.5 run and is done when it ends as its spec asks."""
    (tmp_path / "runs" / run).mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / run / "spec.json").write_text(json.dumps({"model": "m/Inkling", "stage": "v0", "hardware": {"gpu": "H200", "count": 1}}))
    _add(run, "phases", {"kind": "phase_done", "phase": "engine"})
    _add(run, "points", {"kind": "agentx_point", "role": "ours", "requests": 0, "valid": False, "warmup_records": 90, "warmup_errors": 90,
                         "invalid_reason": "load_overran: the load was still running at its limit, 5700 s after it started"})
    _add(run, "control", {"kind": "run_done", "summary": "stopping rule: incomplete"})
    d = stages_app.stages(run)
    v0 = next(s for s in d["stages"] if s["id"] == "v0")
    assert d["end"]["text"] == "Ended: no measurement, the warm-up did not finish" and "90 of 90 warm-up requests failed" in d["end"]["why"]
    assert (v0["state"], v0["label"]) == ("failed", "Ended: no measurement")
    assert (v0["key"]["label"], v0["key"]["value"], v0["key"]["note"]) == ("Starts on Resin", "yes", "v0 metrics: not measured")
    assert stages_app.run_stage({"stop_after": "hardware"}) == "v0.5" and stages_app.run_stage({"stage": "v0"}) == "v0"
    probe = "r-probe"
    (tmp_path / "runs" / probe).mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / probe / "spec.json").write_text(json.dumps({"model": "m/x", "stop_after": "hardware", "hardware": {"gpu": "H200", "count": 4}}))
    _add(probe, "phases", {"kind": "phase_done", "phase": "hardware"})
    _add(probe, "control", {"kind": "run_done", "summary": "stopped after hardware, as the spec asks: measured 4x H200: 4.347 TB/s"})
    v05 = next(s for s in stages_app.stages(probe)["stages"] if s["id"] == "v0.5")
    assert (v05["state"], v05["label"]) == ("done", "Done: stopped after hardware, as the spec asks")


def test_reading_a_runs_spend_creates_nothing(tmp_path, monkeypatch):
    """The run list reads every run's spend; a run that lives in another home must not get a folder here."""
    from arc import spend
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    assert spend.release_apps("a-run-elsewhere") == set()
    assert not (tmp_path / "runs").exists()


def test_homes_are_found_from_the_worktrees_and_the_live_copy_of_a_run_wins(run, tmp_path, monkeypatch):
    """No hand-kept list: every worktree of the main checkout that holds runs is a home (not one under the temp folder);
    ARC_APP_HOMES overrides; when a run is copied into several worktrees, the copy whose ledger changed last is used."""
    import os
    monkeypatch.setattr(stages_app, "_homes", None)
    monkeypatch.setattr(stages_app, "_index", None)
    monkeypatch.setattr(stages_app, "TMP", tmp_path / "tmpdir")
    v2, old, empty, test = tmp_path / "wt-v2", tmp_path / "wt-old", tmp_path / "wt-empty", tmp_path / "tmpdir" / "wt-test"
    for w, rid in ((v2, "ds-v2"), (old, "ds-v2"), (test, "ds-test")):
        (w / "runs" / rid / "ledger").mkdir(parents=True)
        (w / "runs" / rid / "ledger" / "phases.jsonl").write_text("")
    empty.mkdir()
    os.utime(old / "runs" / "ds-v2" / "ledger" / "phases.jsonl", (1000, 1000))   # an old committed copy
    os.utime(old / "runs" / "ds-v2" / "ledger", (1000, 1000))
    monkeypatch.setattr(stages_app, "_worktrees", lambda: [tmp_path, old, v2, empty, test])
    assert stages_app.homes() == [tmp_path, old, v2]
    assert stages_app.run_dir("ds-v2") == v2 / "runs" / "ds-v2"
    assert stages_app.run_dir("ds-test") is None
    monkeypatch.setenv("ARC_APP_HOMES", str(test))
    assert stages_app.homes() == [tmp_path, test]


def test_an_incomplete_stopping_rule_never_reads_as_done(run, tmp_path):
    (tmp_path / "runs" / run).mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / run / "spec.json").write_text(json.dumps({"model": "m/x", "stop_after": "plan", "hardware": {"gpu": "H200", "count": 1}}))
    _add(run, "phases", {"kind": "phase_done", "phase": "plan"})
    _add(run, "control", {"kind": "run_done", "summary": "stopping rule: incomplete"})
    v05 = _by(run)["v0.5"]
    assert (v05["state"], v05["label"]) == ("failed", "Ended: incomplete")


def test_a_runs_targets_come_from_the_ledger_copy_first_and_a_stage_counts_its_interventions(run, tmp_path):
    t = {"metric": "total_tok_s_gpu", "value": 26696, "unit": "tok/s/GPU", "better": "higher", "users": 16, "context": None,
         "benchmark": {"name": "InferenceX AgentX", "settings": {"seconds": 3600}}, "hardware": {"gpu": "H200", "count": 4},
         "model": "deepseek-ai/DeepSeek-V4.1-Flash", "source": "https://example.org/published", "date": "2026-12-01"}
    (tmp_path / "runs" / run).mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / run / "spec.json").write_text(json.dumps({"model": "m/x", "stage": "v0", "targets": [t]}))
    _add(run, "phases", {"kind": "phase_start", "phase": "engine"})
    d = stages_app.stages(run)
    assert d["targets"]["source"] == "the run's spec" and d["targets"]["items"][0]["value"] == 26696
    _add(run, "control", {"kind": "targets_set", "who": "the launcher", "at": "2026-12-03T17:00:00-08:00", "targets": [{**t, "value": 27000}]})
    _add(run, "control", {"kind": "resume_requested", "summary": "resumed"})
    d = stages_app.stages(run)
    assert d["targets"]["source"].startswith("ledger") and d["targets"]["items"][0]["value"] == 27000 and d["targets"]["who"] == "the launcher"
    assert {s["id"]: s["people"] for s in d["stages"]}["v0"] == 1 and sum(s["people"] for s in d["stages"]) == 1


def test_the_runs_page_sees_detached_jobs_and_leases_whose_owner_is_gone(tmp_path, monkeypatch):
    """A Modal job running without its driver, or a lease whose owner died (the 16:46 crash), must be visible."""
    import sys
    import time as _t
    import types
    from arc import app_api, spend
    fake = types.ModuleType("infra.launcher.detached")
    fake.open_calls = lambda homes: [{"record": "runs/r/jobs/engine/x.apps.jsonl", "app": "arc-run-r-resin", "app_id": "ap-1",
                                      "call_id": "fc-1", "driver_alive": False, "called_at": "2026-12-03 16:40:00",
                                      "runs_until_at_most": "2026-12-03 18:55:00"}]
    # `from infra.launcher import detached` takes the package's attribute when an earlier test in this process imported
    # the real module: replace both, or the result depends on which tests ran before this one
    import infra.launcher as launcher_pkg
    monkeypatch.setitem(sys.modules, "infra.launcher.detached", fake)
    monkeypatch.setattr(launcher_pkg, "detached", fake, raising=False)
    now = _t.time()
    monkeypatch.setattr(spend, "lease_rows", lambda p: [
        {"id": "a", "label": "run-r-engine", "gpus": 4, "start": now - 60, "end": None, "active": True, "lost": False},
        {"id": "b", "label": "lane-bench-x", "gpus": 1, "start": now - 3600, "end": None, "active": False, "lost": True},
        {"id": "c", "label": "old", "gpus": 1, "start": now - 3 * 86400, "end": None, "active": False, "lost": True},
        {"id": "d", "label": "done", "gpus": 1, "start": now - 600, "end": now - 300, "active": False, "lost": False}])
    d = app_api.detached_jobs()
    assert d["available"] and d["open_calls"][0]["driver_alive"] is False
    assert [x["id"] for x in d["leases"]] == ["a", "b"]   # held now, and lost today; not an old lost one, not a released one
    monkeypatch.setitem(sys.modules, "infra.launcher.detached", None)
    monkeypatch.delattr(launcher_pkg, "detached", raising=False)
    assert app_api.detached_jobs()["available"] is False


def test_the_latest_valid_fixed_benchmark_points_of_the_same_model_and_machine_are_found(run, tmp_path):
    """Tonight's fixed-benchmark point lives in another run (fixedbench-...): the page must show it, never an older one."""
    _roofline(tmp_path, run)   # the run's model and machine: DeepSeek-V4.1-Flash on 4x H200
    _add(run, "stack", {"kind": "layout_bench"})
    fb = "fixedbench-ds"
    (tmp_path / "runs" / fb).mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / fb / "spec.json").write_text(json.dumps({"model": "deepseek-ai/DeepSeek-V4.1-Flash", "hardware": {"gpu": "H200", "count": 4}}))
    _add(fb, "benchmark", {"t": "2026-12-03T15:57:31-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "vllm", "conc": 16,
                           "points": [{"conc": 16, "tput_per_gpu": 26702.1, "p90_intvty": 116.5, "p90_ttft": 0.724, "requests": 2515, "errors": 1, "valid": True}]})
    _add(fb, "benchmark", {"t": "2026-12-03T18:52:47-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "resin", "conc": 16,
                           "named_setting": {"name": "frozen-1203"},
                           "points": [{"conc": 16, "tput_per_gpu": 18206.4, "p90_ttft": 1.926, "p90_intvty": 42.02, "requests_finished": 2070,
                                       "requests_failed": 0, "valid": True, "fixed_benchmark": True}]})
    _add(fb, "benchmark", {"t": "2026-12-03T19:30:00-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "resin", "conc": 16,
                           "points": [{"conc": 16, "tput_per_gpu": 99999, "valid": False}]})   # not valid: never shown
    other = "fixedbench-other"
    (tmp_path / "runs" / other).mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / other / "spec.json").write_text(json.dumps({"model": "m/other", "hardware": {"gpu": "H200", "count": 4}}))
    _add(other, "benchmark", {"t": "2026-12-03T19:00:00-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "resin", "conc": 16,
                              "points": [{"conc": 16, "tput_per_gpu": 1.0, "valid": True}]})
    stages_app._index = None
    pts = stages_app.fixed_points(run)
    assert [(p["role"], p["tput_per_gpu"]) for p in pts] == [("reference", 26702.1), ("ours", 18206.4)]
    ours = pts[1]
    assert ours["run_id"] == fb and ours["setting"] == "frozen-1203" and ours["commit"] is None and ours["requests"] == 2070 and ours["mode"] == "official"


def test_time_accounting_marks_every_term_and_never_shows_an_inferred_or_missing_term_as_measured(run, tmp_path):
    """The owner's rule (Dec 3): each run's accounting shows every term marked measured or not; nothing inferred is
    presented as measured, a term nobody measured has no number, and a term the page does not know is not 'measured'."""
    _roofline(tmp_path, run)
    _add(run, "stack", {"kind": "layout_bench"})
    fb = "fixedbench-acct"
    (tmp_path / "runs" / fb / "analysis").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / fb / "spec.json").write_text(json.dumps({"model": "deepseek-ai/DeepSeek-V4.1-Flash", "hardware": {"gpu": "H200", "count": 4}}))
    side = lambda tput, read: {"label": "x", "ms_per_output_token": 12.668, "steady_ms_per_token": 10.594, "stalled_ms_per_token": 2.075,  # noqa: E731
                               "stalled_behind_a_prompt_ms_per_token": 2.068, "stalled_otherwise_ms_per_token": 0.007, "ttft_ms_per_output_token": 1.125,
                               "ttft_ms": {"mean": 1051.4, "p50": 548.7, "p90": 1924.5},
                               "ttft_parts_ms_mean": {"ttft": 1051.4, "http_ack": 1.9, "server_queue": "not measured", "server_prompt": 40.0, "unattributed": 1009.5},
                               "step_ms_at_batch": {"16": {"chunks": 10, "p50_ms": 45.7, "p90_ms": 76.8}}, "total_tok_s_per_gpu": tput,
                               "source": f"/x/autoresearch-claude-fbrun/runs/{fb}/artifacts/c16/aiperf_artifacts",
                               "server": {"read": read, "cache_hit_rate": 0.9, "acceptance_length": 3.5} if read else {"read": False},
                               "new_term_ms": 3.0}
    f = tmp_path / "runs" / fb / "analysis" / "time_accounting_c16_ours_vs_vllm.json"
    f.write_text(json.dumps({"ours": {**side(18206.4, False), "label": "ours"}, "ref": {**side(26696.0, True), "label": "vllm"}}))
    _add(fb, "accounting", {"t": "2026-12-03T18:54:32-08:00", "kind": "traffic_shares", "load": 16, "engine": "resin", "setting": "frozen-1203",
                            "time_accounting": f"runs/{fb}/analysis/time_accounting_c16_ours_vs_vllm.json"})
    _add(fb, "benchmark", {"t": "2026-12-03T18:52:47-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "resin", "conc": 16,
                           "named_setting": {"name": "frozen-1203"}, "synthetic_al": 3.51, "points": [{"conc": 16, "tput_per_gpu": 18206.4, "valid": True,
                                                                                 "acceptance_length": 3.511, "server_metrics": "resin"}]})
    stages_app._index = None
    [a] = stages_app.time_accounting(run)
    assert (a["run_id"], a["load"], a["setting"], a["t_basis"]) == (fb, 16, "frozen-1203", "the load's record")
    t = {x["key"]: x for x in a["terms"]}
    assert t["ms_per_output_token"]["ours"] == {"value": 12.668, "mark": "measured", "how": None}
    for k in ("steady_ms_per_token", "stalled_behind_a_prompt_ms_per_token", "stalled_otherwise_ms_per_token"):
        assert t[k]["ours"]["mark"] == "inferred"   # a rule splits the measured time: never "measured"
    assert t["ttft_ms_per_output_token"]["ours"]["mark"] == "worked out" and t["ttft_parts_ms_mean.unattributed"]["ours"]["mark"] == "worked out"
    assert t["ttft_parts_ms_mean.server_queue"]["ours"] == {"value": None, "mark": "not measured", "how": None}
    assert t["ttft_parts_ms_mean.server_prompt"]["ref"]["value"] == 40.0
    # the server's numbers: read for vLLM; ours from the load's own record when the file lacks them, else not measured
    assert t["server.cache_hit_rate"]["ref"]["mark"] == "measured" and t["server.cache_hit_rate"]["ours"]["value"] is None
    assert t["server.cache_hit_rate"]["ours"]["mark"] == "not measured"
    assert t["server.acceptance_length"]["ours"]["value"] == 3.511 and "load_done" in t["server.acceptance_length"]["ours"]["how"]
    assert "forced acceptance to 3.51" in t["server.acceptance_length"]["ours"]["how"]   # a forced number is never the model's own
    assert t["new_term_ms"]["ours"] == {"value": 3.0, "mark": "basis not stated", "how": None}   # unknown: shown, not as measured
    assert a["sources"]["ours"] == f"runs/{fb}/artifacts/c16/aiperf_artifacts"
    assert a["step_at_batch"] == [{"batch": 16, "ours": {"p50": 45.7, "p90": 76.8, "chunks": 10}, "ref": {"p50": 45.7, "p90": 76.8, "chunks": 10}}]
    other = "other-model-run"
    (tmp_path / "runs" / other).mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / other / "spec.json").write_text(json.dumps({"model": "m/other", "hardware": {"gpu": "H200", "count": 4}}))
    stages_app._index = None
    assert stages_app.time_accounting(other) == []   # another model's accounting is not this run's


def test_every_empty_box_takes_the_newest_evidence_of_another_run_labelled_or_says_what_is_in_progress():
    """The owner, Dec 3: 'There should be absolutely no missing information ... referenced. Not left empty.'"""
    own = {"run": "r1", "step": None, "stages": [
        {"id": "v0", "key": {"label": "Starts on Resin", "value": "not yet", "kind": "count"}},
        {"id": "v1", "key": None}, {"id": "v2", "key": None}, {"id": "v4", "key": None}]}
    ev = {"stages": {"v0": {"key": {"label": "Starts on Resin", "value": "yes", "kind": "measured"}, "run_id": "r0", "t": 1.0,
                            "setting": None, "run_stage": "v0"}},
          "step": {"step": {"label": "Decode step, 1 user", "measured": 8.8, "bound": 3.7}, "run_id": "r2", "t": 2.0, "setting": "release"},
          "pending": [{"stage": "v1", "what": "profile job D1", "run_id": "r1", "since": 3.0, "source": "jobs"}]}
    pts = [{"role": "ours", "conc": 16, "tput_per_gpu": 5055, "mode": "short (600 s)", "t": 5.0, "run_id": "rr", "commit": "0638c97"},
           {"role": "ours", "conc": 16, "tput_per_gpu": 99999, "mode": "short (600 s)", "t": 6.0, "run_id": "rr", "valid": False}]
    out = stages_app.with_evidence(own, ev, pts)
    s = {x["id"]: x for x in out["stages"]}
    assert s["v0"]["key"]["value"] == "yes" and s["v0"]["key"]["from"]["run"] == "r0" and s["v0"]["own_key"]["value"] == "not yet"
    assert out["step"]["measured"] == 8.8 and out["step"]["from"] == {"run": "r2", "t": 2.0, "setting": "release"}
    assert s["v1"]["pending"][0]["what"] == "profile job D1" and s["v1"]["gap"] is None          # in progress
    assert s["v2"]["gap"] == "nothing queued" and s["v2"]["pending"] == []                       # a red gap
    k = s["v4"]["key"]   # no standard result: the newest valid development result, said to be one; never the invalid one
    assert k["development"] and k["value"] == 5055 and "not the standard benchmark" in k["note"] and k["from"]["run"] == "rr"
    assert s["v4"]["gap"] == "nothing queued"   # a development result does not answer v4: nothing queued for the standard one
    assert own["stages"][0]["key"]["value"] == "not yet" and own["step"] is None   # the cached copy is never changed


def test_v0_latency_and_v3_host_time_come_from_any_run_of_the_model_with_their_run(monkeypatch):
    lat = [{"run_id": "fb", "t": 9.0, "engine": "resin", "conc": 16, "standard": True, "setting": "frozen-1203", "ttft_p90_s": 1.926,
            "itl_p90_ms": 23.8, "source": {"file": "runs/fb/ledger/benchmark.jsonl", "line": 6}},
           {"run_id": "r1", "t": 10.0, "engine": "resin", "conc": 16, "standard": False, "mode": "fast", "ttft_p90_s": 30.0,
            "itl_p90_ms": None, "source": {"file": "runs/r1/ledger/points.jsonl", "line": 1}},
           {"run_id": "fb", "t": 11.0, "engine": "vllm", "conc": 16, "standard": True, "ttft_p90_s": 0.7, "source": {"file": "x"}}]
    host = [{"run_id": "prof", "t": 5.0, "ms": 0.583, "what": "GPU idle between kernels", "source": {"file": "runs/prof/profile/D-nsys-2/tool_outputs.json"}},
            {"run_id": "eng", "t": 6.0, "ms": 0.0, "batch": 1, "what": "wall less busy", "source": {"file": "runs/eng/ledger/phases.jsonl"}}]
    monkeypatch.setattr(stages_app, "model_records", lambda run: {"latency": lat, "host": host})
    out = [{"id": "v0", "key": {"label": "Starts on Resin", "value": "yes", "kind": "measured", "note": "v0 metrics: not measured", "detail": ""},
            "findings": [{"title": "TTFT and ITL", "value": None, "note": "not measured yet"}]},
           {"id": "v3", "key": None, "findings": [{"title": "Host time per decode step", "value": None, "note": "not measured yet"}]}]
    stages_app._fill_measured("r1", out)
    f0, f3 = out[0]["findings"][0], out[1]["findings"][0]
    # the run's own measurement first (said to be a development run), never the reference's
    assert f0["value"] == 30.0 and f0.get("from") is None and "development run" in f0["note"]
    out2 = [{"id": "v0", "key": None, "findings": [{"title": "TTFT and ITL", "value": None, "note": "not measured yet"}]}]
    stages_app._fill_measured("r9", out2)   # a run with none of its own: the newest valid measurement of ours, with its run
    assert out2[0]["findings"][0]["value"] == 30.0 and out2[0]["findings"][0]["from"]["run"] == "r1"
    assert f3["value"] == 0.583 and f3["from"]["run"] == "prof"       # the profiler's measurement first
    assert out[1]["key"]["value"] == 0.583 and out[1]["key"]["from"]["run"] == "prof"


def test_runs_of_the_same_model_include_lane_folders_by_name_and_never_dry_runs(run, tmp_path):
    _roofline(tmp_path, run)   # DeepSeek-V4.1-Flash on 4x H200
    _add(run, "stack", {"kind": "layout_bench"})
    for rid, spec in (("profile-dsv41-h200x4-1203", None), ("ds-dry-1", {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "dry_run": True,
                                                                          "hardware": {"gpu": "H200", "count": 4}}),
                      ("ds-1x", {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "hardware": {"gpu": "H200", "count": 1}})):
        (tmp_path / "runs" / rid / "ledger").mkdir(parents=True, exist_ok=True)
        (tmp_path / "runs" / rid / "ledger" / "x.jsonl").write_text("")
        if spec:
            (tmp_path / "runs" / rid / "spec.json").write_text(json.dumps(spec))
    stages_app._index = None
    ids = [r for r, _ in stages_app._same_machine_runs(run)]
    assert "profile-dsv41-h200x4-1203" in ids and "ds-dry-1" not in ids and "ds-1x" not in ids


def test_a_quality_note_whose_measured_at_is_not_a_time_does_not_break_the_inkling_page():
    """Dec 3 20:10: benchmark_note records carry measured_at as the engine sizes (a dict); the summary read it as a time."""
    from arc import inkling_app
    assert inkling_app._ts({"context": 131072}) is None and inkling_app._ts(None) is None and inkling_app._ts(5.0) == 5.0


def test_a_quality_note_without_text_is_read_from_what_its_sessions_ran(tmp_path, monkeypatch):
    from arc import quality_app
    recs = [{"kind": "benchmark_note", "bench": "gsm8k", "text": "written note", "source": {"file": "a.md"}},
            {"kind": "benchmark_note", "bench": "gsm8k", "engine_commit": "b49eb730", "setting": None, "sessions": ["inkling-ours-1203-172707"],
             "measured_at": {"context": 131072, "max_batch": 64, "source": "infra/bench/inkling_resin.ENGINE"}},
            {"kind": "benchmark_note", "bench": "math500", "engine_commit": "b49eb730", "setting": None,
             "measured_at": {"context": 131072, "source": "infra/bench/inkling_resin.ENGINE"}}]
    monkeypatch.setattr(quality_app, "_recs", lambda run: recs)
    n = quality_app.scores("x")["notes"]
    assert n["gsm8k"]["text"] == "written note" and "engine b49eb730" in n["gsm8k"]["ran"]
    assert "no named setting" in n["math500"]["text"] and n["math500"]["source"] == "infra/bench/inkling_resin.ENGINE"


def test_the_v2_page_reads_the_kernel_loop_ranking_rounds_and_gaps_with_their_lines(run, tmp_path):
    from arc import stage_pages
    _roofline(tmp_path, run)
    _add(run, "kloop", {"t": "2026-12-03T14:38:43-08:00", "kind": "probe", "probe": {"source": "measured", "dram_gbs": 4365.9}})
    _add(run, "kloop", {"t": "2026-12-03T14:38:43-08:00", "kind": "profile", "id": "P0", "commit": "ba57f7b1",
                        "regimes": {"decode b1": {"wall_us": 14368.5, "weight": 0.2}},
                        "sites": [{"site": "small", "us": 10, "floor_us": 5, "lost_s_per_h": 1.0, "regimes": {"decode b1": {"us": 10, "weight": 0.2}}},
                                  {"site": "_block32_gemm_kernel", "family": "gemm", "us": 2015.73, "floor_us": 707.356, "ratio": 2.85,
                                   "lost_s_per_h": 325.56, "regimes": {"decode b1": {"us": 5097.243, "calls": 260.0, "weight": 0.2}}}]})
    _add(run, "kloop", {"t": "2026-12-03T15:00:00-08:00", "kind": "round_start", "round": 1, "profile": "P0", "picks": ["_block32_gemm_kernel"]})
    _add(run, "kloop", {"t": "2026-12-03T15:01:00-08:00", "kind": "task", "task": "kt-r1-a", "site": "_block32_gemm_kernel", "round": 1})
    _add(run, "kloop", {"t": "2026-12-03T15:30:00-08:00", "kind": "post", "task": "kt-r1-a", "site": "_block32_gemm_kernel", "verdict": "kept", "gain_pct": 12.5})
    _add(run, "gate", {"t": "2026-12-03T15:20:00-08:00", "kind": "gate_verdict", "agent": "kt-r1-a", "verdict": "pass"})
    _add(run, "kloop", {"t": "2026-12-03T14:38:44-08:00", "kind": "gap_stopped", "site": "small", "measured_us": 10, "floor_us": 0.0,
                        "lost_s_per_h": 1.0, "how": "too_small", "why": "under 10 s per hour"})
    stages_app._index = None
    d = stage_pages.v2(run)
    p = d["profiles"][0]
    assert [s["site"] for s in p["sites"]] == ["_block32_gemm_kernel", "small"]     # ranked by seconds lost per hour
    assert p["sites"][0]["regimes"]["decode b1"] == {"us": 5097.243, "calls": 260.0, "weight": 0.2}
    assert p["source"] == {"file": f"runs/{run}/ledger/kloop.jsonl", "line": 2, "kind": "profile"}
    t = d["rounds"][0]["tasks"][0]
    assert t["task"] == "kt-r1-a" and [s["kind"] for s in t["steps"]] == ["task", "post"] and t["steps"][1]["gain_pct"] == 12.5
    assert t["verdicts"][0]["verdict"] == "pass" and t["verdicts"][0]["source"]["file"].endswith("gate.jsonl")
    assert d["gaps"][0]["kind"] == "gap_stopped" and d["probe"]["rates"] == "measured"


def test_a_record_a_later_one_supersedes_is_not_read(tmp_path, monkeypatch):
    from arc import quality_app
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    ledger.append("q", "quality", {"kind": "benchmark_note", "bench": "config", "measured_at": {"context": 1}})
    bad = json.loads((tmp_path / "runs" / "q" / "ledger" / "quality.jsonl").read_text().splitlines()[-1])["sha"]
    ledger.append("q", "quality", {"kind": "benchmark_note", "bench": "config", "text": "the right note", "supersedes": [bad]})
    recs = quality_app.live("q", "quality")
    assert [r.get("text") for r in recs] == ["the right note"]


def test_steering_a_run_in_another_home_goes_through_that_homes_own_steering_code(run, tmp_path, monkeypatch):
    """A test home only (never a real run): the proxy reads the run's steering state and queues a signed request in its
    own control stream, with the operator token checked by the steering code; a wrong token is refused."""
    from arc import steer_proxy
    monkeypatch.setenv("ARC_CANONICAL", str(tmp_path))   # the test home's own operator settings (arc/canonical.py), not main's
    rid = "steer-test-run"
    d = tmp_path / "runs" / rid
    (d / "ledger").mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps({"model": "m/x", "hardware": {"gpu": "H200", "count": 1}}))
    _add(rid, "control", {"kind": "run_created", "created": 1.0})
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "operator_secret").write_text("s3cret")
    (tmp_path / "state" / "operator.json").write_text(json.dumps({"owners": ["tester"]}))
    stages_app._index = None
    v = steer_proxy.view(rid)
    assert v["status"] == 200 and v["body"]["paused"] is False and v["body"]["orchestrator_alive"] is False
    bad = steer_proxy.act(rid, "nudge", "wrong", {"by": "tester", "text": "look at the MoE kernel"})
    assert bad["status"] == 403
    ok = steer_proxy.act(rid, "nudge", "s3cret", {"by": "tester", "text": "look at the MoE kernel"})
    assert ok["status"] == 200 and ok["body"]["pending"] is True
    ctl = [json.loads(x)["rec"] for x in (d / "ledger" / "control.jsonl").read_text().splitlines()]
    assert any(r.get("action") == "nudge" or "nudge" in json.dumps(r) for r in ctl[1:])
    assert steer_proxy.act(rid, "launch", "s3cret", {"by": "tester"})["status"] == 404   # only the API's own actions
    s = steer_proxy.run_state(rid)
    assert s["status"] == "stopped" and s["orchestrator_alive"] is False and s["created"] == 1.0


def test_a_kernel_file_without_bandwidth_numbers_never_empties_the_v2_box(run, tmp_path):
    """Dec 3 20:42: an ncu-tensor pass wrote kernels.json with NaN times and no DRAM bytes; the box went empty."""
    _roofline(tmp_path, run)
    _add(run, "stack", {"kind": "layout_bench"})
    d = tmp_path / "runs" / run / "profile"
    (d / "D-ncu-metrics").mkdir(parents=True)
    (d / "D-ncu-metrics" / "kernels.json").write_text(json.dumps({"scenarios": ["D1"], "kernels": [
        {"name": "void humming<MmaOpClass, Shape<0u, 2304u, 2304u>>", "launches": 70, "duration_ns": 2714880.0, "dram_read_bytes": 5242021120.0, "dram_write_bytes": 184098560.0}]}))
    (d / "D-ncu-tensor").mkdir(parents=True)
    (d / "D-ncu-tensor" / "kernels.json").write_text('{"scenarios": ["D1"], "kernels": [{"name": "k", "launches": 1, "duration_ns": NaN, "tensor_ops_bf16": NaN}]}')
    import os, time as _t
    os.utime(d / "D-ncu-tensor" / "kernels.json", (_t.time() + 60, _t.time() + 60))   # the newer file
    stages_app._index = None
    stages_app._per_model.clear()
    kb = stages_app.kernel_bandwidth(run)
    assert kb and kb[0]["gb_s"] == 1999 and kb[0]["source"]["file"].endswith("D-ncu-metrics/kernels.json")
    assert stages_app._num(float("nan")) is None


def test_new_kernel_records_add_to_the_v2_box_and_never_blank_it(run, tmp_path):
    """The lead, Dec 3: new records add evidence and never blank a box. The box shows the gated settings and the
    newest bandwidth measurement; a newer kernels.json with bandwidth replaces it, one without (NaN) changes nothing."""
    import os
    import time as _t
    _roofline(tmp_path, run)   # DeepSeek-V4.1-Flash on 4x H200
    _add(run, "stack", {"kind": "layout_bench"})
    (tmp_path / "infra" / "launcher").mkdir(parents=True)
    (tmp_path / "infra" / "launcher" / "ds.json").write_text(json.dumps({"model": "deepseek-ai/DeepSeek-V4.1-Flash", "gpu": "H200", "count": 4,
        "settings": {"frozen-1203": {"gate": "passed", "gate_facts": "passed"}, "variant-x": {"gate": "failed", "gate_facts": {"status": "failed on GSM8K"}}}}))
    d = tmp_path / "runs" / run / "profile"

    def kfile(folder, kernels, age):
        (d / folder).mkdir(parents=True, exist_ok=True)
        f = d / folder / "kernels.json"
        f.write_text(json.dumps({"scenarios": ["D1"], "kernels": kernels}).replace("NaN_", "NaN").replace('"NaN"', "NaN"))
        os.utime(f, (_t.time() + age, _t.time() + age))

    def v2():
        stages_app._index = None
        stages_app._cache.clear()
        stages_app._per_model.clear()
        return next(s for s in stages_app.stages(run)["stages"] if s["id"] == "v2")

    kfile("A-ncu", [{"name": "void gemm<Shape<0u, 4096u, 2048u>>", "launches": 10, "duration_ns": 1e6, "dram_read_bytes": 1.0e9, "dram_write_bytes": 0.0}], 0)
    s = v2()
    assert s["key"]["label"] == "Settings gated" and s["key"]["value"] == 2
    bw = [f for f in s["findings"] if f["title"].endswith("memory bandwidth")]
    assert bw and bw[0]["note"].startswith("1,000 GB/s")
    kfile("B-ncu", [{"name": "void gemm<Shape<0u, 4096u, 2048u>>", "launches": 10, "duration_ns": 1e6, "dram_read_bytes": 2.0e9, "dram_write_bytes": 0.0}], 30)
    s = v2()   # a newer measurement: added, the settings still there
    assert s["key"]["value"] == 2 and [f for f in s["findings"] if f["title"].endswith("memory bandwidth")][0]["note"].startswith("2,000 GB/s")
    kfile("C-ncu-tensor", [{"name": "k", "launches": 1, "duration_ns": "NaN", "tensor_ops_bf16": "NaN"}], 60)
    s = v2()   # a newer file with no bandwidth numbers: nothing blanks
    assert s["key"]["value"] == 2 and [f for f in s["findings"] if f["title"].endswith("memory bandwidth")][0]["note"].startswith("2,000 GB/s")


def test_a_latency_is_paired_only_with_the_references_from_the_same_test(monkeypatch):
    """The lead, Dec 3: v0 metrics (speculative decoding off) are never set beside the reference's fixed-benchmark result
    (speculative decoding on): the reference from the same test, or that none exists; the fixed benchmark's own pair is
    shown beside it, labelled as a different test."""
    lat = [{"run_id": "v2run", "t": 10.0, "engine": "resin", "conc": 16, "standard": False, "test": "v0", "mode": "v0 metrics (speculative decoding off)",
            "ttft_p90_s": 1.542, "itl_p90_ms": 32.1, "source": {"file": "runs/v2run/ledger/benchmark.jsonl"}},
           {"run_id": "fb", "t": 9.0, "engine": "resin", "conc": 16, "standard": True, "test": "fixed", "ttft_p90_s": 1.926, "source": {"file": "x"}},
           {"run_id": "fb", "t": 8.0, "engine": "vllm", "conc": 16, "standard": True, "test": "fixed", "ttft_p90_s": 0.724, "source": {"file": "y"}}]
    monkeypatch.setattr(stages_app, "model_records", lambda run: {"latency": lat, "host": []})
    out = [{"id": "v0", "key": None, "findings": [{"title": "TTFT and ITL", "value": None, "note": "not measured yet"}]}]
    stages_app._fill_measured("r1", out)
    f = out[0]["findings"][0]
    assert f["value"] == 1.542 and f["test"] == "v0" and f["reference"] is None
    assert "no measurement from the same test" in f["note"] and "A different test, the fixed benchmark" in f["note"]
    assert f["fixed_pair"]["ours"]["ttft_p90_s"] == 1.926 and f["fixed_pair"]["reference"]["ttft_p90_s"] == 0.724


def test_quality_by_setting_keeps_each_config_apart_and_reads_the_registrys_release(run, tmp_path):
    """The lead, Dec 3: the release named by the registry (its engine, its setting), its gate on its own serving config,
    and every other setting's verdict labelled by the config it ran; an HTTP session is its setting's."""
    d = tmp_path / "runs" / run
    (d / "ledger").mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(json.dumps({"model": "thinkingmachines/Inkling-2-Mini", "hardware": {"gpu": "H200", "count": 1}}))
    (tmp_path / "infra" / "launcher").mkdir(parents=True)
    (tmp_path / "infra" / "launcher" / "ink.json").write_text(json.dumps({"model": "thinkingmachines/Inkling-2-Mini", "gpu": "H200", "count": 1, "settings": {
        "release": {"gate": "passed", "from": "engine b49eb730 (the launch candidate): its fixed-benchmark load (run fb-ink)",
                    "gate_facts": "on this entry's own serving config: sessions inkling-ours-release-1203-200948, inkling-ours-release-http-1203-205903"},
        "release-farloop": {"gate": "failed", "gate_facts": {"scores": {"gsm8k": {"files": ["inkling-ours-release-farloop-1203-180159.json"]}},
                                                             "serving_config_gate": {"scores": {"gsm8k": {"files": ["inkling-ours-release-farloop-1203-212142.json"]}}}}}}}))
    b = tmp_path / "runs" / "bench-1203"
    b.mkdir(parents=True)
    rows = lambda right, n: {"rows": [["q", 1 if i < right else 0, "stop", 10, 1] for i in range(n)]}  # noqa: E731
    (b / "graded-inkling-1203-210514.json").write_text(json.dumps({
        "inkling-ours-release-1203-200948|gsm8k|1": rows(9, 10), "inkling-ours-release-http-1203-205903|gsm8k|1": rows(9, 10),
        "inkling-vllm-1203-004737|gsm8k|1": rows(8, 10),
        "inkling-ours-release-farloop-1203-180159|gsm8k|1": rows(7, 10), "inkling-ours-release-farloop-1203-212142|gsm8k|1": rows(8, 10)}))
    stages_app._index = None
    reg = {g["name"]: g for g in stages_app.settings_registry(run)}
    assert reg["release"]["engine_commit"] == "b49eb730"
    assert set(reg["release"]["serving_sessions"]) == {"inkling-ours-release-1203-200948", "inkling-ours-release-http-1203-205903"}
    assert reg["release-farloop"]["serving_sessions"] == ["inkling-ours-release-farloop-1203-212142"]
    qs = stages_app.quality_sessions(run)
    by = {(q["setting"], q["bench"], q["config"]): q for q in qs}
    assert by[("release", "gsm8k", "release's own serving config")]["points"] == 10.0
    assert ("release", "gsm8k_http", "release's own serving config") in by                     # the HTTP session is release's
    assert by[("release-farloop", "gsm8k", "release-farloop's own serving config")]["points"] == 0.0
    assert by[("release-farloop", "gsm8k", "the bench harness's sizes with release-farloop's switches")]["points"] == -10.0


def test_a_fixed_benchmark_runs_own_loads_are_its_standard_results(tmp_path, monkeypatch):
    """The audit, Dec 3: fixedbench runs' own pages said "No standard result yet" while their ledgers held the loads."""
    from arc import runs as runs_mod
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(runs_mod, "RUNS", tmp_path / "runs")
    rid = "fixedbench-x"
    (tmp_path / "runs" / rid).mkdir(parents=True)
    (tmp_path / "runs" / rid / "spec.json").write_text(json.dumps({"model": "m/x", "reference": "vllm"}))
    ledger.append(rid, "benchmark", {"t": "2026-12-03T20:20:00-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "vllm", "conc": 16,
                                     "points": [{"conc": 16, "tput_per_gpu": 10585.1, "p90_intvty": 3.8, "p90_ttft": 203.7, "valid": True}]})
    ledger.append(rid, "benchmark", {"t": "2026-12-03T21:10:00-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "resin", "conc": 16,
                                     "named_setting": {"name": "release"},
                                     "points": [{"conc": 16, "tput_per_gpu": 4889.6, "p90_intvty": 1.95, "p90_ttft": 387.4, "valid": True}]})
    ledger.append(rid, "benchmark", {"t": "2026-12-03T21:30:00-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "resin", "conc": 16,
                                     "points": [{"conc": 16, "tput_per_gpu": 99999, "valid": False}]})
    p = runs_mod.pareto(rid)
    assert [x["tput_per_gpu"] for x in p["ours"]["history"]] == [4889.6] and p["ours"]["latest"][0]["setting"] == "release"
    assert [x["tput_per_gpu"] for x in p["reference"]["points"]] == [10585.1] and p["reference"]["points"][0]["mode"] == "official"
    assert p["comparison"][0]["tput_ratio"] == round(4889.6 / 10585.1, 3)


def test_a_runs_own_score_box_shows_the_newest_graded_session_of_the_same_benchmark_and_engine(run, tmp_path):
    """The audit loop, Dec 4 00:54: v4's "HumanEval, vllm" box showed the run's own score from Dec 3 04:55 while the order
    arms had graded a newer vLLM session of the same benchmark; and only the oldest four scores were shown."""
    d = tmp_path / "runs" / run
    (d / "ledger").mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(json.dumps({"model": "thinkingmachines/Inkling-2-Mini", "hardware": {"gpu": "H200", "count": 1}}))
    _add(run, "quality", {"t": "2026-12-03T04:55:00-08:00", "kind": "benchmark_score", "bench": "humaneval32k", "engine": "vllm nightly", "right": 153, "n": 164,
                          "source": {"file": "runs/bench-1203/graded-inkling-1203-045515.json"}})
    b = tmp_path / "runs" / "bench-combined"
    b.mkdir(parents=True)
    rows = lambda right, n: {"rows": [["q", 1 if i < right else 0, "stop", 10, 1] for i in range(n)]}  # noqa: E731
    (b / "graded-inkling-1204-004821.json").write_text(json.dumps({"he32-vllm-o1-1204-003616|humaneval32k|1": rows(159, 164),
                                                                   "he32-ours-release-o1-1204-001000|humaneval32k|1": rows(155, 164)}))
    stages_app._index = None
    v4 = _by(run)["v4"]
    (box,) = [f for f in v4["findings"] if f["title"].startswith("HumanEval at 32k, vllm")]
    assert box["value"] == round(100 * 159 / 164, 1) and "he32-vllm-o1-1204-003616" in box["note"]
    assert box["source"]["session"] == "he32-vllm-o1-1204-003616" and box["source"]["file"].endswith("graded-inkling-1204-004821.json")
    assert all("_score" not in f for f in v4["findings"])


def test_a_benchmark_judged_by_question_orders_shows_the_order_gates_verdict_and_keeps_the_one_run_as_history(run, tmp_path):
    """The lead, Dec 4: HumanEval at 32k and the 68 long prompts are judged by paired question orders (infra/bench/
    order_gate.py); the page read them as one run. Order sessions ("-o<k>") are their setting's, on its own serving config
    when their record read it back; the verdict has its orders, mean and bounds; the one-run comparison stays as history."""
    d = tmp_path / "runs" / run
    (d / "ledger").mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(json.dumps({"model": "thinkingmachines/Inkling-2-Mini", "hardware": {"gpu": "H200", "count": 1}}))
    b = tmp_path / "runs" / "bench-combined"
    b.mkdir(parents=True)
    rows = lambda right, n: {"rows": [["q", 1 if i < right else 0, "stop", 10, 1] for i in range(n)]}  # noqa: E731
    ours = {0: 155, 1: 156, 2: 154, 3: 155}
    ref = {0: 157, 1: 156, 2: 158, 3: 156}
    graded = {}
    for k in range(4):
        o = f"he32-ours-launch{'' if k == 0 else f'-o{k}'}-1204-01{k}000"
        v = f"he32-vllm{'' if k == 0 else f'-o{k}'}-1204-00{k}000"
        graded[f"{o}|humaneval32k|1"] = rows(ours[k], 164)
        graded[f"{v}|humaneval32k|1"] = rows(ref[k], 164)
        (b / f"{o}.json").write_text(json.dumps({"engine_commit": "abc1234", "config_check": {"ok": True}}))
    (b / "graded-inkling-1204-020000.json").write_text(json.dumps(graded))
    stages_app._index = None
    qs = [q for q in stages_app.quality_sessions(run) if q["bench"] == "humaneval32k"]
    assert len(qs) == 1 and qs[0]["setting"] == "launch" and qs[0]["config"] == "launch's own serving config"
    g = qs[0]["order_gate"]
    assert g["n"] == 4 and g["verdict"] in ("pass", "loss") and g["mean_points"] == round(sum((ours[k] - ref[k]) * 100 / 164 for k in range(4)) / 4, 3)
    assert qs[0]["result"] == {"pass": "pass", "loss": "fail"}[g["verdict"]]
    one = qs[0]["single_run"]   # the newest order of ours against the reference's same order
    assert one["ours"].endswith("-o3-1204-013000") and one["reference"].startswith("he32-vllm-o3")


def test_an_order_judged_row_on_the_inkling_page_shows_its_newest_paired_session_and_keeps_the_one_run_as_history(monkeypatch):
    """The lead, Dec 4 02:45: the Correctness tab's trace32k row showed a one-run session from Dec 3 07:16 while
    release-launch's paired orders o1-o4 were newer. An order-judged row shows its verdict's newest session (with every
    session it pairs, the mean and the bounds), and its one-run comparison as history."""
    from arc import inkling_app, quality_app
    stamp = lambda k: f"1204-0{k}0000"  # noqa: E731
    og = {"verdict": "pass", "settled": False, "n": 4, "mean_points": 1.47, "lower90": -0.5, "upper90": 3.4, "min_orders": 4,
          "sessions": {"ours": [{"order": k, "tag": f"trace-ours-launch-o{k}-{stamp(k)}", "right": 60 + k, "graded": f"g{k}.json",
                                 "t": stages_app._tag_time(f"x-{stamp(k)}")} for k in range(1, 5)],
                       "ref": [{"order": k, "tag": f"trace-vllm-o{k}-{stamp(k)}", "right": 60, "graded": f"r{k}.json",
                                "t": stages_app._tag_time(f"x-{stamp(k)}")} for k in range(1, 5)]}}
    one = {"points": -4.41, "result": "fail", "ours": "trace-ours-launch-o4-1204-040000", "reference": "trace-vllm-o4-1204-040000"}
    sess = {"bench": "trace32k", "in_gate": True, "points": -4.41, "result": "pass", "order_gate": og, "single_run": one,
            "ours": {"right": 64, "n": 68, "tag": "trace-ours-launch-o4-1204-040000", "file": "g4.json", "t": 1.0, "commit": "abc"},
            "reference": {"right": 60, "n": 68, "tag": "trace-vllm-o4-1204-040000", "file": "r4.json", "t": 1.0}}
    monkeypatch.setattr(quality_app, "scores", lambda run: {"rows": [], "notes": {}, "limit_points": 1.0, "close_points": 0.2})
    monkeypatch.setattr(inkling_app, "quality_by_setting", lambda: [{"setting": "launch", "config": ["launch's own serving config"], "sessions": [sess]}])
    (row,) = inkling_app._quality_fields()["quality"]["rows"]
    assert row["ours"]["tag"] == "trace-ours-launch-o4-1204-040000" and row["ours"]["sessions"] == [f"trace-ours-launch-o{k}-{stamp(k)}" for k in range(1, 5)]
    assert row["ours"]["measured_at"].startswith(f"{__import__('datetime').datetime.now().year}-12-04T04:00:00")
    assert row["diff"] == 1.47 and row["result"] == "pass" and row["one_run"] == one and row["order_gate"]["n"] == 4


def test_a_published_row_is_a_fixed_benchmark_reference_point_only_with_the_fixed_benchmarks_config():
    """The lead (2026-12-04): a published row recorded with the fixed benchmark's config is the same test's reference
    point, labelled published with its source; a row with another config (here a harness version nobody has diffed
    against ours, or 8 GPUs) is another test."""
    from arc import stages_app as S
    from arc.fixed_bench_run import REF_IMAGES
    ds = "deepseek-ai/DeepSeek-V4.1-Flash"
    row = {"t": "2026-12-04T09:16:44-0800", "kind": "reference_published", "engine": "vllm", "users": 4,
           "tput_per_gpu": 8304.8, "p90_intvty": 300.0, "p90_ttft": 0.567, "image": REF_IMAGES[ds],
           "harness": "agentx-harness 1.0.14", "trace": "semianalysis_cc_traces_weka_062126", "gpus": 4, "hardware": "h200",
           "precision": "fp4", "spec_method": "dspark", "draft_tokens": 5, "date": "2026-11-09",
           "source": "https://inferencex.example/api (row id 447779)"}
    p = S._published_point("fixedbench-x", 35, row, ds)
    assert (p["role"], p["conc"], p["mode"], p["published"], p["measured_on"]) == ("reference", 4, "official", True, "2026-11-09")
    assert "published by InferenceX" in p["settings"] and p["source"].endswith("from https://inferencex.example/api (row id 447779)")
    assert S._published_point("fixedbench-x", 35, {**row, "harness": "agentx-harness 1.0.12"}, ds) is None
    assert S._published_point("fixedbench-x", 35, {**row, "gpus": 8}, ds) is None
