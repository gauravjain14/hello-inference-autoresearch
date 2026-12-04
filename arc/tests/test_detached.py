"""A job's Modal app outlives its driver (infra/launcher/detached.py) and its container keeps what it has on the volume
(infra/launcher/outbox.py). No Modal here: the volume is a folder and the calls are fakes. The same path on Modal, with a
driver killed mid-run, is infra/launcher/detached_check.py."""
from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from arc import fixed_bench_run as fr
from arc.remote_end import note_event
from infra.launcher import detached, outbox


# ---- for other tests: a spawned call that has already returned, and no app stopped on Modal -------------------------
class Spawned:
    def __init__(self, res, call_id: str = "fc-test"):
        self.res, self.object_id = res, call_id

    def get(self, timeout=None):
        if isinstance(self.res, BaseException):
            raise self.res
        return self.res


def quiet_apps(monkeypatch) -> list:
    """No `modal app stop` from a test: the stops asked for are listed instead."""
    asked: list = []
    monkeypatch.setattr(detached, "end_app", lambda app_id: asked.append(("end", app_id)))
    monkeypatch.setattr(detached, "stop_app", lambda app_id, record, why: asked.append(("stop", app_id))
                        or (record and note_event(record, "stopped", app_id=app_id, why=why)))
    monkeypatch.setattr(detached, "_stream_logs", lambda app_id: None)
    monkeypatch.setattr(detached, "pull_work", lambda call_id, dest: {"complete": None, "why": "a test"})
    return asked


# ---- the container's side ------------------------------------------------------------------------------------------
class Folder:
    """A volume that is a folder; each commit notes which result files existed then."""

    def __init__(self, root: Path):
        self.root, self.commits = root, []

    def commit(self):
        calls = self.root / "calls"
        self.commits.append(sorted(str(p.relative_to(calls)) for p in calls.rglob("*") if p.is_file())
                            if calls.exists() else [])

    def read_file(self, path: str):
        p = self.root / path
        if not p.is_file():
            raise FileNotFoundError(path)
        yield p.read_bytes()

    def reload(self):
        pass

    def read_file_into_fileobj(self, path: str, fh) -> int:
        data = b"".join(self.read_file(path))
        fh.write(data)
        return len(data)


def test_the_container_keeps_its_progress_and_its_result_in_the_volume(tmp_path):
    vol = Folder(tmp_path)
    log = tmp_path / "server.log"

    @outbox.durable(vol, str(tmp_path), every_s=0.05)
    def job():
        report = {"points": [], "files": {}}
        outbox.watch(report)
        outbox.mirror(str(log))
        for i in range(3):
            report["points"].append({"conc": i})
            report["files"][f"c{i}/out.json"] = b"{}"
            log.write_text(f"line {i}\n")
            time.sleep(0.15)
        return report

    res = job()
    assert len(res["points"]) == 3 and outbox.CURRENT is None
    (box,) = (tmp_path / "calls").iterdir()
    assert json.loads((box / "result.json").read_text())["files_index"] == ["c0/out.json", "c1/out.json", "c2/out.json"]
    assert json.loads((box / "result.summary.json").read_text())["points"] == res["points"]
    assert (box / "logs" / "server.log").read_text() == "line 2\n" and (box / "started.json").exists()
    progress = [c for c in vol.commits if any(n.endswith("progress.json") for n in c) and
                not any(n.endswith("result.json") for n in c)]
    assert progress, "progress was committed while the job ran"
    first = next(i for i, c in enumerate(vol.commits) if any(n.endswith("result.summary.json") for n in c))
    assert not any(n.endswith("/result.json") for n in vol.commits[first]), "the summary is committed before the files"


def test_a_job_that_raises_leaves_its_error_and_raises_it(tmp_path):
    @outbox.durable(Folder(tmp_path), str(tmp_path), every_s=10)
    def job():
        raise RuntimeError("engine died")

    with pytest.raises(RuntimeError):
        job()
    (box,) = (tmp_path / "calls").iterdir()
    assert "engine died" in json.loads((box / "error.json").read_text())["error"]


def test_outside_a_durable_call_watch_and_mirror_do_nothing():
    outbox.watch({"points": []})
    outbox.mirror("/nowhere")
    assert outbox.CURRENT is None


# ---- the record: which call a driver may take up ---------------------------------------------------------------------
def _record(tmp_path, *events) -> Path:
    rec = tmp_path / "result.apps.jsonl"
    for e in events:
        note_event(rec, e[0], **(e[1] if len(e) > 1 else {}))
    return rec


CALL = ("called", {"app_id": "ap-1", "app": "arc-run-r-resin", "call_id": "fc-1"})


@pytest.mark.parametrize("after,how", [
    ([], "open"),
    ([("closed",), ("attached", {"call_id": "fc-1"})], "open"),  # the local context closed: the app goes on
    ([("collected", {"call_id": "fc-1", "out": "/x/result.json"})], "collected"),
    ([("stopped", {"app_id": "ap-1"})], "stopped"),
    ([("starting",)], "replaced"),  # a later start: this call is not the job's any more
])
def test_what_became_of_the_last_call(tmp_path, after, how):
    rec = _record(tmp_path, ("starting",), ("started", {"app_id": "ap-1"}), CALL, *after)
    ev, got = detached.last_call(rec)
    assert got == how and ev["call_id"] == "fc-1"
    assert (detached.attachable(rec) is not None) == (how == "open")
    assert detached.attachable(rec, "arc-run-r-other") is None  # another job's app is never taken up


def test_a_record_with_no_call_has_nothing_to_take_up(tmp_path):
    assert detached.last_call(_record(tmp_path, ("starting",), ("started", {"app_id": "ap-1"}))) == (None, None)
    assert detached.last_call(tmp_path / "none.jsonl") == (None, None)


# ---- the volume's copy, when Modal no longer has the result -----------------------------------------------------------
def _box(tmp_path, **files) -> Folder:
    d = tmp_path / "calls" / "fc-1"
    for name, data in files.items():
        p = d / name.replace("__", "/")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    return Folder(tmp_path)


def test_the_volume_gives_the_whole_result_with_its_files(tmp_path, monkeypatch):
    vol = _box(tmp_path, **{"result.json": {"points": [1], "files_index": ["c16/a.json"]}, "files__c16__a.json": b"A"})
    monkeypatch.setattr(detached, "_volume", lambda: vol)
    res = detached.from_volume("fc-1")
    assert res["points"] == [1] and res["files"] == {"c16/a.json": b"A"} and res["_how"] == "volume"


@pytest.mark.parametrize("files,want", [
    ({"result.summary.json": {"points": [1]}}, {"points": [1], "files": {}}),
    ({"error.json": {"error": "RuntimeError: x"}}, {"error": "RuntimeError: x"}),
    ({"progress.json": {"points": [1], "elapsed_s": 60}}, {"points": [1], "partial": True}),
    ({}, {}),
])
def test_the_volume_gives_what_the_container_got_to(tmp_path, monkeypatch, files, want):
    vol = _box(tmp_path, **files)
    monkeypatch.setattr(detached, "_volume", lambda: vol)
    res = detached.from_volume("fc-1")
    assert {k: res.get(k) for k in want} == want
    if not files:
        assert "neither Modal nor the volume" in res["error"]
    if "progress.json" in files:
        assert "did not finish" in res["error"] and res["_how"] == "partial"


# ---- the job's side: started detached, recorded, collected ------------------------------------------------------------
class FakeApp:
    name = "arc-run-r-dry"

    def __init__(self):
        self.asked = []

    @contextlib.contextmanager
    def run(self, **kw):
        self.asked.append(kw)
        try:
            yield SimpleNamespace(app_id="ap-1")
        except KeyboardInterrupt:  # as Modal's own context does: a stop ends the block quietly
            return


@pytest.fixture
def job(monkeypatch, tmp_path):
    from infra.launcher import job as J
    rec = tmp_path / "result.apps.jsonl"
    monkeypatch.setattr(J, "RECORD", rec)
    monkeypatch.setattr(J, "ATTACH", False)
    monkeypatch.setattr(J, "CALLED", [])
    asked = quiet_apps(monkeypatch)
    return SimpleNamespace(J=J, rec=rec, asked=asked)


def test_a_job_starts_its_app_detached_and_records_its_call(job):
    app = FakeApp()
    fn = SimpleNamespace(spawn=lambda *a, **k: Spawned({"points": [a, k]}, "fc-9"))
    res = job.J._call(app, fn, 16, mode="official")
    assert app.asked == [{"detach": True}]
    assert res["points"] == [(16,), {"mode": "official"}] and (res["app_id"], res["call_id"]) == ("ap-1", "fc-9")
    assert res["collected"] == "returned" and job.J.CALLED == ["fc-9"] and job.asked == [("end", "ap-1")]
    ev, how = detached.last_call(job.rec, app.name)
    assert ev["call_id"] == "fc-9" and ev["app_id"] == "ap-1" and ev["limit_s"] is None or isinstance(ev["limit_s"], int)
    assert how == "live" and detached.attachable(job.rec) is None  # its driver (this process) collects it


def test_a_stop_stops_the_detached_app_by_its_id(job):
    fn = SimpleNamespace(spawn=lambda *a, **k: Spawned(KeyboardInterrupt(), "fc-9"))
    res = job.J._call(FakeApp(), fn)
    assert res["interrupted"] is True and job.asked == [("stop", "ap-1")] and job.J.CALLED == []
    assert detached.last_call(job.rec)[1] == "stopped"


def test_the_function_s_own_error_is_raised_and_its_call_counts_as_collected(job, monkeypatch):
    fn = SimpleNamespace(spawn=lambda *a, **k: Spawned(RuntimeError("boom"), "fc-9"))
    monkeypatch.setattr(detached, "_remote", lambda e: True)  # as Modal raises it from the container
    with pytest.raises(RuntimeError):
        job.J._call(FakeApp(), fn)
    assert job.J.CALLED == ["fc-9"] and job.asked == [("end", "ap-1")]


def test_another_driver_attaches_and_collects_the_call(job, monkeypatch):
    import modal
    note_event(job.rec, "starting")
    note_event(job.rec, "started", app_id="ap-1")
    note_event(job.rec, "called", app_id="ap-1", app="arc-run-r-dry", call_id="fc-1")
    monkeypatch.setattr(job.J, "ATTACH", True)
    monkeypatch.setattr(modal.FunctionCall, "from_id", lambda cid: Spawned({"points": [cid]}, cid))
    res = job.J._call(FakeApp(), None)
    assert res["points"] == ["fc-1"] and res["collected"] == "returned" and job.J.CALLED == ["fc-1"]
    assert job.asked == [("end", "ap-1")]
    assert [e["event"] for e in detached._events(job.rec)][-1] == "attached"
    res = job.J._call(SimpleNamespace(name="arc-run-r-other"), None)  # another job's app: nothing to take up
    assert res["refused"] is True and "nothing to attach to" in res["error"]


def test_a_call_modal_dropped_is_taken_from_the_volume(job, monkeypatch, tmp_path):
    import modal
    note_event(job.rec, "called", app_id="ap-1", app="arc-run-r-dry", call_id="fc-1")
    monkeypatch.setattr(job.J, "ATTACH", True)

    class Gone:
        def get(self, timeout=None):
            raise modal.exception.OutputExpiredError("expired")
    monkeypatch.setattr(modal.FunctionCall, "from_id", lambda cid: Gone())
    vol = _box(tmp_path, **{"result.json": {"points": [7], "files_index": []}})
    monkeypatch.setattr(detached, "_volume", lambda: vol)
    res = job.J._call(FakeApp(), None)
    assert res["points"] == [7] and res["collected"] == "volume" and "_how" not in res


def test_a_failing_link_to_modal_is_tried_again(monkeypatch):
    monkeypatch.setattr(detached.time, "sleep", lambda s: None)
    tries = iter([ConnectionResetError("reset"), TimeoutError(), {"ok": 1}])

    class Flaky:
        def get(self, timeout=None):
            x = next(tries)
            if isinstance(x, BaseException):
                raise x
            return x
    assert detached.wait(Flaky(), "fc-1") == {"ok": 1}


# ---- the fixed-benchmark runner takes up what a dead runner left --------------------------------------------------------
DS = {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "revision": "314113f8a7dadb388215396ba5fbee2c610a04d6",
      "hardware": {"gpu": "H200", "count": 4}, "workload": {"kind": "agentx", "mode": "official", "conc": [16]}}


@pytest.fixture
def runner(monkeypatch, tmp_path):
    monkeypatch.setattr(fr, "CODE", tmp_path)
    (j,) = fr.plan(DS, "resin", "fixed", [16], "frozen-1203")
    d = tmp_path / "runs" / "r" / "jobs" / j["tag"]
    d.mkdir(parents=True)
    recs, ran = [], []
    monkeypatch.setattr(fr.ledger, "append", lambda rid, stream, rec: recs.append(rec))
    monkeypatch.setattr(fr.ledger, "read", lambda rid, stream: [r for r in recs])
    monkeypatch.setattr(fr, "_subprocess_job", lambda rid, j, attach=False: ran.append(attach) or {
        "app_id": "ap-1", "call_id": "fc-1", "collected": "returned", "points": [{"conc": 16, "valid": True}]})
    return SimpleNamespace(j=j, d=d, rec=d / "result.apps.jsonl", recs=recs, ran=ran, app=fr._job_app("r", j))


def test_a_load_left_running_is_taken_up_not_started_again(runner):
    note_event(runner.rec, "called", app_id="ap-1", app=runner.app, call_id="fc-1")
    assert fr.left_behind("r", runner.j, set())[0] == "attach"
    (out,) = fr.run("r", DS, "resin", "fixed", [16], setting="frozen-1203", log=lambda *a: None)
    assert runner.ran == [True] and runner.recs[0]["taken_up"] == {"how": "attach", "app_id": "ap-1", "call_id": "fc-1"}
    assert out["call_id"] == "fc-1" and out["measured"] == "measured"


def test_a_result_written_but_never_counted_is_counted_once(runner):
    (runner.d / "result.json").write_text(json.dumps({"app_id": "ap-1", "points": [{"conc": 16, "valid": True}]}))
    note_event(runner.rec, "called", app_id="ap-1", app=runner.app, call_id="fc-1")
    note_event(runner.rec, "collected", call_id="fc-1", out=str(runner.d / "result.json"))
    (out,) = fr.run("r", DS, "resin", "fixed", [16], setting="frozen-1203", log=lambda *a: None)
    assert runner.ran == [] and out["app_id"] == "ap-1" and runner.recs[0]["taken_up"]["how"] == "collected"
    fr.run("r", DS, "resin", "fixed", [16], setting="frozen-1203", log=lambda *a: None)  # counted now: a new start
    assert runner.ran == [False]


def test_fresh_starts_anew_whatever_was_left(runner):
    note_event(runner.rec, "called", app_id="ap-1", app=runner.app, call_id="fc-1")
    fr.run("r", DS, "resin", "fixed", [16], setting="frozen-1203", log=lambda *a: None, fresh=True)
    assert runner.ran == [False] and "taken_up" not in runner.recs[0]


# ---- a driver that still runs is never doubled; the lease a keeper holds is adopted --------------------------------
def test_a_call_whose_driver_still_runs_is_live_not_open(tmp_path):
    import os

    from arc.remote_end import born
    rec = _record(tmp_path, ("called", {"app_id": "ap-1", "call_id": "fc-1", "pid": os.getpid(), "born": born(os.getpid())}))
    assert detached.last_call(rec)[1] == "live" and detached.attachable(rec) is None
    rec2 = _record(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path,
                   ("called", {"app_id": "ap-1", "call_id": "fc-1", "pid": 999999, "born": "gone"}))
    assert detached.last_call(rec2)[1] == "open"
    note_event(rec2, "attached", call_id="fc-1", pid=os.getpid(), born=born(os.getpid()))
    assert detached.last_call(rec2)[1] == "live"  # an attached driver collects it


def test_the_runner_waits_for_a_live_driver_then_counts_its_result(runner, monkeypatch):
    import os

    from arc.remote_end import born
    monkeypatch.setattr(fr, "LIVE_POLL_S", 0)
    note_event(runner.rec, "called", app_id="ap-1", app=runner.app, call_id="fc-1", pid=os.getpid(),
               born=born(os.getpid()))
    (runner.d / "result.json").write_text(json.dumps({"app_id": "ap-1", "points": [{"conc": 16, "valid": True}]}))
    real, polls = detached.last_call, []

    def later(record, app=None):  # the live driver writes its result while the runner waits
        polls.append(1)
        if len(polls) == 3:
            note_event(runner.rec, "collected", call_id="fc-1", out=str(runner.d / "result.json"))
        return real(record, app)
    monkeypatch.setattr(detached, "last_call", later)
    (out,) = fr.run("r", DS, "resin", "fixed", [16], setting="frozen-1203", log=lambda *a: None)
    assert runner.ran == [] and out["app_id"] == "ap-1" and runner.recs[0]["taken_up"]["how"] == "collected"


def test_an_attach_adopts_the_lease_the_dead_runner_s_keeper_holds(monkeypatch, tmp_path):
    from arc import gpu_lease
    monkeypatch.setattr(gpu_lease, "LOG", tmp_path / "leases.jsonl")
    (tmp_path / "operator.json").write_text(json.dumps({"gpu_cap": 8}))
    monkeypatch.setattr(gpu_lease, "OPERATOR", tmp_path / "operator.json")
    j = {"gpus": 4, "label": "lane-bench-x-c16"}
    gpu_lease.hand_over("K1", 4, j["label"], __import__("os").getpid())  # a live keeper holds the load's lease
    with fr._lease(j, attach=True) as (lid, adopted):
        assert (lid, adopted) == ("K1", True) and gpu_lease.in_use() == 4  # not taken twice
    with fr._lease({**j, "label": "lane-bench-y-c16"}, attach=True) as (lid, adopted):
        assert not adopted and gpu_lease.in_use() == 8  # nobody held it: a new lease
    assert gpu_lease.in_use() == 4


def test_the_keeper_gets_its_own_scope_unless_turned_off(monkeypatch):
    from arc import remote_end
    monkeypatch.setattr(remote_end, "_SCOPES", [True])
    assert remote_end._own_scope("arc-keeper-x")[:3] == ["systemd-run", "--user", "--scope"]
    assert "--unit=arc-keeper-x" in remote_end._own_scope("arc-keeper-x")
    monkeypatch.setenv("ARC_KEEPER_SCOPE", "0")
    assert remote_end._own_scope("arc-keeper-x") == []
    monkeypatch.delenv("ARC_KEEPER_SCOPE")
    monkeypatch.setattr(remote_end, "_SCOPES", [False])  # no user manager here: as before
    assert remote_end._own_scope("arc-keeper-x") == []


# ---- the quality sessions (infra/bench/launch.py) ----------------------------------------------------------------------
def test_a_bench_session_runs_detached_with_a_keeper_and_can_be_collected_after_its_launcher_died(monkeypatch, tmp_path):
    from arc import gpu_lease, remote_end
    from infra.bench import launch
    monkeypatch.setattr(gpu_lease, "LOG", tmp_path / "leases.jsonl")
    monkeypatch.setattr(gpu_lease, "OPERATOR", tmp_path / "none.json")
    monkeypatch.setattr(launch, "OUT", tmp_path)
    monkeypatch.setattr(launch, "REC", tmp_path)  # this session's records (ARC_BENCH_OUT, else OUT)
    asked, kept = quiet_apps(monkeypatch), []
    monkeypatch.setattr(remote_end, "keep", lambda lease, gpus, label, app, record, run: kept.append((label, app)))
    app = FakeApp()
    fn = SimpleNamespace(spawn=lambda *a, **k: Spawned({"minutes": 1.0, "session": [a]}, "fc-7"))
    rec = launch.session(app, fn, ("t1", [], 0), 1, "t1", {"commit": "c"})
    assert app.asked == [{"detach": True}] and kept == [("lane-bench-t1", app.name)]
    assert rec["app_id"] == "ap-1" and rec["call_id"] == "fc-7" and rec["result"]["session"] == [("t1", [], 0)]
    assert detached.last_call(tmp_path / "t1.apps.jsonl")[1] == "collected"
    assert json.loads((tmp_path / "t1.json").read_text())["gpus"] == 1
    # a session whose launcher died: its call is open, and `attach` collects it
    import modal
    (tmp_path / "t2.json").write_text(json.dumps({"tag": "t2", "gpus": 1}))
    note_event(tmp_path / "t2.apps.jsonl", "called", app_id="ap-2", app="arc-bench", call_id="fc-8", pid=999999, born="x")
    monkeypatch.setattr(modal.FunctionCall, "from_id", lambda cid: Spawned({"minutes": 2.0}, cid))
    rec = launch.attach("t2")
    assert rec["result"]["minutes"] == 2.0 and rec["result"]["collected"] == "returned"
    assert kept[-1] == ("lane-bench-t2", "arc-bench") and gpu_lease.in_use() == 0
    assert detached.last_call(tmp_path / "t2.apps.jsonl")[1] == "collected"


def test_open_calls_list_what_nobody_collects_and_until_when_it_can_run(tmp_path):
    rec = tmp_path / "runs" / "r" / "jobs" / "c16" / "result.apps.jsonl"
    rec.parent.mkdir(parents=True)
    note_event(rec, "called", app_id="ap-1", app="arc-run-r-resin", call_id="fc-1", pid=999999, born="x", limit_s=3600)
    done = tmp_path / "runs" / "bench-1203" / "t.apps.jsonl"
    done.parent.mkdir(parents=True)
    note_event(done, "called", app_id="ap-2", call_id="fc-2")
    note_event(done, "collected", call_id="fc-2")
    (c,) = detached.open_calls([tmp_path])
    assert c["call_id"] == "fc-1" and c["driver_alive"] is False and c["runs_until_at_most"][:4] == "20" + c["called_at"][2:4]


# ---- every file comes home: whole folders, a manifest, a checked download --------------------------------------------
def test_a_mirrored_folder_reaches_the_volume_whole_with_a_manifest_and_comes_home_checked(tmp_path, monkeypatch):
    vol = Folder(tmp_path / "vol")
    work = tmp_path / "work"
    (work / "c16" / "aiperf_artifacts").mkdir(parents=True)
    (work / "oracle").mkdir()
    (work / "oracle" / "row0.npz").write_bytes(b"input")  # the job's own inputs: left out

    @outbox.durable(vol, str(tmp_path / "vol"), every_s=0.05)
    def job():
        outbox.mirror_dir(str(work), exclude=("oracle",))
        big = work / "c16" / "aiperf_artifacts" / "server_metrics_export.json"
        big.write_bytes(b"x" * 3_000_000)  # stands in for the ~85 MB export the 60 MB cap dropped
        (work / "worker.log").write_text("line\n")
        time.sleep(0.2)
        (work / "worker.log").write_text("line\nmore\n")  # changed after a progress copy: copied again
        return {"points": [1], "files": {}}

    job()
    (box,) = (tmp_path / "vol" / "calls").iterdir()
    res = json.loads((box / "result.json").read_text())
    man = json.loads((box / "work" / "manifest.json").read_text())
    assert res["work_manifest"] == "work/manifest.json" and res["work_files"] == 2
    assert {e["name"] for e in man["files"]} == {"c16/aiperf_artifacts/server_metrics_export.json", "worker.log"}
    assert (box / "work" / "worker.log").read_text() == "line\nmore\n"
    monkeypatch.setattr(detached, "_volume", lambda: Folder(tmp_path / "vol"))
    home = tmp_path / "home"
    got = detached.pull_work(box.name, home)
    assert got["complete"] is True and got["files"] == 2 and got["bytes"] == 3_000_000 + 10
    assert (home / "c16" / "aiperf_artifacts" / "server_metrics_export.json").stat().st_size == 3_000_000
    (box / "work" / "worker.log").write_text("changed on the way")  # a file that did not arrive whole
    got = detached.pull_work(box.name, tmp_path / "home2")
    assert got["complete"] is False and got["mismatched"][0]["name"] == "worker.log"
    assert not (tmp_path / "home2" / "worker.log").exists()  # never kept as if it were the file
    assert detached.pull_work("fc-none", tmp_path / "home3")["complete"] is None  # no manifest: older container code


def test_the_job_records_whether_every_file_came_home(monkeypatch, tmp_path):
    from infra.launcher import job as J
    monkeypatch.setattr(J, "SUMMARY", None)
    monkeypatch.setattr(detached, "pull_work", lambda call_id, dest: {"complete": False, "files": 3, "of": 4,
                                                                      "missing": [{"name": "x", "why": "gone"}]})
    res = J._keep(tmp_path, {"call_id": "fc-1", "points": [], "files": {}})
    assert res["files_complete"] is False and res["files_pulled"]["missing"][0]["name"] == "x"


def test_a_start_that_failed_because_the_code_changed_during_its_upload_is_started_again(job, monkeypatch):
    """2026-12-03 19:13: a file edited while the dry check's driver uploaded the code; Modal raised "... was modified
    during build process" before any app existed (the record: starting, start_failed), and the check saw no call."""
    import modal
    monkeypatch.setattr(detached, "START_RETRY_S", 0)
    tries = []

    class Flaky(FakeApp):
        @contextlib.contextmanager
        def run(self, **kw):
            tries.append(kw)
            if len(tries) == 1:
                raise modal.exception.ExecutionError("/x/infra/launcher/step_recorder.py was modified during build process.")
            yield SimpleNamespace(app_id="ap-2")
    fn = SimpleNamespace(spawn=lambda *a, **k: Spawned({"points": [1]}, "fc-2"))
    res = job.J._call(Flaky(), fn)
    assert len(tries) == 2 and res["app_id"] == "ap-2" and res["call_id"] == "fc-2"
    assert [e["event"] for e in detached._events(job.rec)][:4] == ["starting", "start_failed", "start_retry", "starting"]


def test_a_start_that_failed_otherwise_is_not_retried(job, monkeypatch):
    import modal
    monkeypatch.setattr(detached, "START_RETRY_S", 0)

    class Broken(FakeApp):
        @contextlib.contextmanager
        def run(self, **kw):
            raise modal.exception.ExecutionError("image build failed")
            yield
    with pytest.raises(modal.exception.ExecutionError):
        job.J._call(Broken(), SimpleNamespace(spawn=lambda *a, **k: Spawned({}, "fc-3")))
