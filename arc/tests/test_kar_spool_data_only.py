"""The data-only task layer (arc/kar_spool/data_only.py, task_meta.py), and `orchestrate --data-only` under lane P's
strict guard (arc/kar_guard.py: no import or compile of anything under the run folder or the lane's clone).

CPU only. The end-to-end tests start the launcher exactly as lane P's run_kar does
(`python -I kar_guard.py --forbid RUN_DIR --forbid CLONE -- launch.py orchestrate ...`), in a bubblewrap sandbox laid
out like kar's driver sandbox (product mode), on a signed task snapshot under RUN_DIR, against the fake orchestrator.
They need lane P's kar_guard.py and are skipped in trees without it.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kar_spool_data_only.py --basetemp=<fresh path>
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from arc import ledger
from arc.kar_spool import install

install.install()

from kar.backends import gate  # noqa: E402

from arc.kar_spool import credentials, data_only, mode, provenance, spool  # noqa: E402
from kar_spool_fake import FakeOrchestrator, new_key, sandbox_argv, sign  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KAR = Path(install.kar_repo())
TOY = KAR / "tasks" / "toy" / "rmsnorm"
RUN, AGENT = "r-data", "lane-k1"
GUARD = REPO / "arc" / "kar_guard.py"
LANE_P_NEST = REPO / "arc" / "sandbox_nest.py"
NEST = LANE_P_NEST if LANE_P_NEST.exists() else Path(__file__).with_name("kar_spool_nest_fake.py")
needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="needs bubblewrap")
needs_guard = pytest.mark.skipif(not GUARD.exists(), reason="needs lane P's arc/kar_guard.py")
SIDE_EFFECT = ("\nimport os as _os\ntry:\n"
               "    open({marker!r}, 'a').write({who!r} + ' ran, HOME=' + _os.environ.get('HOME', '') + '\\n')\n"
               "except OSError:\n    pass\n")


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "arc"
    for d in ("spool/" + AGENT, "ledger", "results/" + AGENT):
        (home / "runs" / RUN / d).mkdir(parents=True)
    (home / "runs" / RUN / "spec.json").write_text(json.dumps({"hardware": {"gpu": "H200", "count": 1}}))
    monkeypatch.setattr(ledger, "ROOT", home)
    monkeypatch.setattr(gate, "LOCKS", str(tmp_path / "locks"))
    monkeypatch.setattr(credentials, "config_files", lambda: [str(tmp_path / "no-home" / ".modal.toml")])
    for k, v in (("ARC_HOME", str(home)), ("ARC_RUN", RUN), ("ARC_AGENT", AGENT), (mode.ENV, "1")):
        monkeypatch.setenv(k, v)
    return home


@pytest.fixture
def key(home):
    return new_key(home / "runs" / RUN / "keys")


@pytest.fixture
def layer(monkeypatch):
    """The data-only layer installed in this process, and kar's own task lookups and lint back afterwards."""
    from kar.evaluate import lint
    from kar.task import spec
    monkeypatch.setattr(spec.Task, "attr", spec.Task.attr)
    monkeypatch.setattr(spec.Task, "activate", spec.Task.activate)
    monkeypatch.setattr(lint, "ast", lint.ast)
    data_only.install()


def toy_with_side_effects(folder: Path, marker: Path) -> Path:
    """kar's toy task, whose shapes.py and opmodel.py append a line naming their HOME to `marker` wherever they run
    with write access (the fake orchestrator's jobs run on this machine and may; kar's driver must never)."""
    shutil.copytree(TOY, folder, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("shapes.py", "opmodel.py"):
        with open(folder / name, "a") as f:
            f.write(SIDE_EFFECT.format(marker=str(marker), who=name))
    return folder


def sign_task(home: Path, key, folder: Path) -> None:
    manifest = provenance.manifest_of(folder)
    body = spool.canonical(manifest).encode()
    (folder / provenance.MANIFEST).write_text(json.dumps(manifest))
    (folder / provenance.SIG).write_text(key.sign(body).hex())
    ledger.append(RUN, "kar", sign({"kind": "kar_task", "request": "k-lane-k1-1", "agent": AGENT,
                                    "task_dir": os.path.relpath(folder.resolve(), home.resolve()),
                                    "manifest_sha256": spool.sha256(body)}, key))


# ---- the data and its checks ---------------------------------------------------------------------------------------

GOOD = {"task_sha": "a" * 64, "values": {"shapes.py:SCORED": [{"name": "s", "weight": 1, "args": {"n": 4}}]},
        "calls": {"opmodel.py:min_bytes": [{"args": {"n": 4}, "value": {"read": 8, "write": 8}}]}}


@pytest.mark.parametrize("bad", [
    [], {**GOOD, "extra": 1}, {**GOOD, "task_sha": "x"},
    {**GOOD, "values": {"shapes.py:SCORED": [{"name": "s", "args": {"n": {"nested": 1}}}]}},
    {**GOOD, "values": {"shapes.py:SCORED": [{"name": "s", "args": {"n": float("inf")}}]}},
    {**GOOD, "calls": {"opmodel.py:min_bytes": [{"args": {"n": 4}, "value": "8"}]}},
    {**GOOD, "calls": {"opmodel.py:min_bytes": [{"args": {"n": 4}, "value": 8, "code": "print(1)"}]}},
    {**GOOD, "values": {"shapes.py:SCORED": [{"name": "s", "args": {"n": 4}, "code": "print(1)"}]}},
])
def test_task_data_of_any_other_shape_is_refused(bad):
    data_only.validate(GOOD)
    with pytest.raises(data_only.DataOnlyRefused):
        data_only.validate(bad)


@needs_bwrap
def test_json_nested_too_deep_for_the_parser_is_refused(home, tmp_path, monkeypatch):
    """A job whose stdout is "[[[[...": the parser's RecursionError is a refusal, not a crash."""
    fake_meta = tmp_path / "task_meta.py"
    fake_meta.write_text("import sys\nsys.stdout.write('[' * 200000)\n")
    task = tmp_path / "task"
    shutil.copytree(TOY, task, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(data_only, "TASK_META", fake_meta)
    with pytest.raises(data_only.DataOnlyRefused, match="printed no JSON"):
        data_only.evaluate(task, [], str(NEST), str(KAR))


def test_kar_is_served_the_data_and_refused_everything_else(tmp_path, layer):
    from kar.task.spec import Task
    task = Task(root=str(tmp_path), name="t", entry="f", reference="reference.py:reference", baseline="b.py",
                inputs="inputs.py:make", shapes="shapes.py:SCORED")
    data_only.register(tmp_path, GOOD)
    assert task.shape_list("scored")[0]["args"] == {"n": 4}
    assert task.attr("opmodel.py:min_bytes")(n=4) == {"read": 8, "write": 8}
    with pytest.raises(data_only.DataOnlyRefused, match="not evaluated on"):
        task.attr("opmodel.py:min_bytes")(n=5)
    for code in ("reference.py:reference", "inputs.py:make", "score.py:score"):
        with pytest.raises(data_only.DataOnlyRefused, match="is task code"):
            task.attr(code)
    task.activate()
    assert str(tmp_path) not in sys.path


def test_lint_reads_candidates_as_data(tmp_path, layer):
    """kar's lint still parses (and judges) a candidate, under a neutral name that no compile hook mistakes for code."""
    from kar.evaluate import lint
    cand = tmp_path / "cand.py"
    cand.write_text("import os\nkernel_fn = 1\n")
    seen = []
    sys.addaudithook(lambda e, a: seen.append(a[1]) if e == "compile" and len(a) > 1 else None)
    from kar.task.spec import DEFAULT_RULES
    r = lint.lint(str(cand), dict(DEFAULT_RULES))
    assert not r["ok"] and any("os" in p for p in r["problems"]) and str(cand) not in seen


def test_the_layer_installs_only_over_the_kar_it_was_checked_against(tmp_path):
    """kar 0.3.0 with the pinned files passes; a kar with one pinned file changed, or another version, is refused, and
    so is install() itself, on a mutated copy of kar (in a process of its own)."""
    import kar
    data_only.check_kar(Path(kar.__file__).parent, kar.__version__)
    copy = tmp_path / "kar-copy"
    shutil.copytree(KAR, copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    with open(copy / "kar" / "task" / "spec.py", "a") as f:
        f.write("\n# a kar that reads task code somewhere else\n")
    with pytest.raises(data_only.DataOnlyRefused, match="task/spec.py differ"):
        data_only.check_kar(copy / "kar", kar.__version__)
    with pytest.raises(data_only.DataOnlyRefused, match="not the kar 0.3.0"):
        data_only.check_kar(Path(kar.__file__).parent, "0.4.0")
    code = ("from arc.kar_spool import data_only, install\ninstall.import_kar()\n"
            "try:\n    data_only.install()\nexcept data_only.DataOnlyRefused as e:\n    print('refused:', e)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, cwd=str(REPO),
                       env={**os.environ, "KAR_REPO": str(copy), "PYTHONDONTWRITEBYTECODE": "1"})
    assert r.stdout.startswith("refused:") and "task/spec.py differ" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("toml_extra, why", [('score = "score.py:score"', "its own score"),
                                             ('[judge]\nparse = "judge.py:parse"', "its own judge output parser")])
def test_a_task_with_its_own_score_or_judge_parser_is_refused(tmp_path, toml_extra, why):
    from kar.task import spec
    task = tmp_path / "task"
    shutil.copytree(TOY, task, ignore=shutil.ignore_patterns("__pycache__"))
    (task / "score.py").write_text("def score(times):\n    return 1.0\n")
    (task / "judge.py").write_text("def parse(text):\n    return {}\n")
    text = (task / "task.toml").read_text()      # a top-level key goes before the tables, a table after them
    text = f"{text}\n{toml_extra}\n" if toml_extra.startswith("[") else f"{toml_extra}\n{text}"
    (task / "task.toml").write_text(text)
    with pytest.raises(data_only.DataOnlyRefused, match=why):
        data_only.allowed_refs(spec.load(str(task)))


def test_the_data_holds_exactly_the_tasks_shape_lists_and_op_model(tmp_path):
    from kar.task import spec
    task = spec.load(str(TOY))
    shapes, ops = data_only.allowed_refs(task)
    meta = {"task_sha": "a" * 64, "values": {r: [] for r in shapes}, "calls": {r: [] for r in ops}}
    data_only.check_refs(meta, task)
    for spoiled in ({**meta, "values": {**meta["values"], "score.py:score": []}},
                    {**meta, "calls": {}}):
        with pytest.raises(data_only.DataOnlyRefused, match="not the task's shape lists"):
            data_only.check_refs(spoiled, task)


def test_a_changed_or_tampered_record_is_refused(tmp_path):
    data_only.record(tmp_path, GOOD)
    data_only.compare_recorded(tmp_path, GOOD)
    other = {**GOOD, "task_sha": "b" * 64}
    with pytest.raises(data_only.DataOnlyRefused, match="differs from what"):
        data_only.compare_recorded(tmp_path, other)
    rec = json.loads((tmp_path / data_only.RECORD).read_text())
    rec["meta"]["values"]["shapes.py:SCORED"][0]["args"]["n"] = 8          # a tampered copy
    (tmp_path / data_only.RECORD).write_text(json.dumps(rec))
    with pytest.raises(data_only.DataOnlyRefused, match="does not match its own hash"):
        data_only.compare_recorded(tmp_path, GOOD)


@needs_bwrap
def test_the_metadata_job_runs_the_task_where_it_cannot_write(home, tmp_path):
    marker = tmp_path / "ran.txt"
    task = toy_with_side_effects(tmp_path / "task", marker)
    meta = data_only.evaluate(task, [], str(NEST), str(KAR))
    assert [s["name"] for s in meta["values"]["shapes.py:SCORED"]][:2] == ["t1_h4096", "t16_h4096"]
    assert len(meta["calls"]["opmodel.py:min_bytes"]) == 10                # every scored and nearby shape
    assert not marker.exists()                                             # its writes failed: the view is read-only


@needs_bwrap
def test_a_task_printing_without_end_is_stopped_and_refused(home, tmp_path):
    """shapes.py writes 64 MB to stderr: the job is stopped past the limit, and this process never holds it."""
    import resource
    task = tmp_path / "task"
    shutil.copytree(TOY, task, ignore=shutil.ignore_patterns("__pycache__"))
    with open(task / "shapes.py", "a") as f:
        f.write("\nimport sys as _sys\nfor _ in range(64):\n    _sys.stderr.write('x' * (1 << 20))\n")
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with pytest.raises(data_only.DataOnlyRefused, match="printed more than") as e:
        data_only.evaluate(task, [], str(NEST), str(KAR))
    assert len(str(e.value)) < data_only.STDERR_TAIL + 200
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before < 16 << 10      # KB: well under 64 MB


RUNTIME = Path(f"/run/user/{os.getuid()}")      # visible in the view, as /run/arc is (the view's /tmp is fresh)
CONNECT = ("\nimport socket as _socket\n_s = _socket.socket(_socket.AF_UNIX)\ntry:\n    _s.connect({sock!r})\n"
           "    _reached = 'connected'\nexcept OSError:\n    _reached = 'refused'\nSCORED[0]['name'] = _reached\n")


@needs_bwrap
@pytest.mark.skipif(not RUNTIME.is_dir(), reason="needs a /run/user folder for the test's socket")
@pytest.mark.parametrize("hide, reached", [(True, "refused"), (False, "connected")])
def test_the_metadata_job_cannot_reach_the_model_socket(home, tmp_path, hide, reached):
    """A task whose shapes.py connects to the model-API socket; without the hide (the control) it connects."""
    import socket
    import threading
    import uuid
    sock = RUNTIME / f"kar-spool-test-{uuid.uuid4().hex[:8]}" / "model.sock"
    sock.parent.mkdir()
    srv = socket.socket(socket.AF_UNIX)
    srv.bind(str(sock))
    srv.listen(4)
    threading.Thread(target=lambda: [srv.accept() for _ in range(4)], daemon=True).start()
    task = tmp_path / "task"
    shutil.copytree(TOY, task, ignore=shutil.ignore_patterns("__pycache__"))
    with open(task / "shapes.py", "a") as f:
        f.write(CONNECT.format(sock=str(sock)))
    meta = data_only.evaluate(task, [], str(NEST), str(KAR), model_socket=str(sock) if hide else None)
    srv.close()
    assert meta["values"]["shapes.py:SCORED"][0]["name"] == reached


# ---- orchestrate --data-only, end to end under the guard -----------------------------------------------------------

def _orchestrate(home: Path, tmp_path: Path, run_dir: Path, cmd: str, minutes: float, data_only_flag=True):
    """As lane P's run_kar starts it: kar_guard forbids the run folder and the lane's clone."""
    run = home / "runs" / RUN
    (tmp_path / "clone").mkdir(exist_ok=True)
    (tmp_path / "sbhome").mkdir(exist_ok=True)
    ro = [REPO, run / "ledger", run / "keys", run / "results" / AGENT, run / "spec.json", tmp_path / "clone"]
    rw = [run / "spool" / AGENT, run_dir, tmp_path / "sbhome"]
    argv = sandbox_argv(ro, rw, {"HOME": tmp_path / "sbhome", "ARC_HOME": home, "ARC_RUN": RUN, "ARC_AGENT": AGENT,
                                 "KAR_REPO": KAR}, extra=["--ro-bind", str(KAR), str(KAR)])
    agent = "sh -c './lanes/{lane}/kar next > /dev/null 2>&1; sleep 2'"
    argv += ["--chdir", str(run_dir), sys.executable, "-I", str(GUARD), "--forbid", str(run_dir), "--forbid",
             str(tmp_path / "clone"), "--", str(REPO / "arc" / "kar_spool" / "launch.py"), "orchestrate",
             "--task", str(run_dir / "task"), "--run", str(run_dir / "run"), "--cmd", cmd, "--minutes", str(minutes),
             "--agent-cmd", agent, "--lanes", "1", *(["--data-only"] if data_only_flag else [])]
    r = subprocess.run(argv, capture_output=True, text=True, timeout=900, env={"PATH": "/usr/bin:/bin"})
    p = run_dir / "run" / "result.json"
    return r, (json.loads(p.read_text()) if p.exists() else None)


@needs_bwrap
@needs_guard
def test_init_and_a_short_run_under_the_guard_never_import_the_task(home, key, tmp_path):
    marker = tmp_path / "ran.txt"
    run_dir = home / "runs" / RUN / "kar" / AGENT / "rmsnorm-k1"
    sign_task(home, key, toy_with_side_effects(run_dir / "task", marker))
    with FakeOrchestrator(home, RUN, key, tmp_path / "scratch") as f:
        r, result = _orchestrate(home, tmp_path, run_dir, "init", 30)
        log = r.stdout + r.stderr
        assert r.returncode == 0 and result["status"] == "ok", log[-4000:]
        assert "INIT PASSED" in log and result["best"] and result["floor_us"] > 0 and result["ref_us"] > 0
        t0 = time.time()
        r2, result2 = _orchestrate(home, tmp_path, run_dir, "run", 1.0)
        log2 = r2.stdout + r2.stderr
        assert r2.returncode == 0 and result2["status"] == "ok", log2[-4000:]
        # the stand-in agent writes no plan, so kar may end the run itself before the minutes do
        assert result2["reason"] in (None, "stopped: the minutes ran out") and time.time() - t0 < 120
    served = list((run_dir / "run" / "ws" / "queue" / "in").glob("*/*.done.json"))
    assert served, "no agent request went through the split queue"
    for text in (log, log2):
        assert "AuthorCodeRefused" not in text and "kar_guard:" not in text        # the guard never fired
    driver_home = f"HOME={tmp_path / 'sbhome'}"
    assert driver_home not in (marker.read_text() if marker.exists() else "")     # no task code ran in the driver
    modes = {q["args"]["name"].split("-")[1] for q in f.requests}
    assert {"smoke", "check", "stress", "bench", "calibrate"} <= modes
    assert (run_dir / "run" / data_only.RECORD).exists()


@needs_bwrap
@needs_guard
def test_tampered_task_data_stops_the_next_driver(home, key, tmp_path):
    run_dir = home / "runs" / RUN / "kar" / AGENT / "rmsnorm-k2"
    sign_task(home, key, toy_with_side_effects(run_dir / "task", tmp_path / "ran.txt"))
    (run_dir / "run").mkdir(parents=True)
    data_only.record(run_dir / "run", {**GOOD, "task_sha": "c" * 64})       # what an earlier driver recorded
    r, result = _orchestrate(home, tmp_path, run_dir, "init", 5)
    assert r.returncode == 2 and result["status"] == "refused", r.stderr[-2000:]
    assert "differs from what" in result["reason"]


@needs_bwrap
@needs_guard
def test_a_task_with_its_own_score_is_refused_before_init(home, key, tmp_path):
    run_dir = home / "runs" / RUN / "kar" / AGENT / "rmsnorm-k4"
    task = toy_with_side_effects(run_dir / "task", tmp_path / "ran.txt")
    (task / "score.py").write_text("def score(times):\n    return 1.0\n")
    (task / "task.toml").write_text('score = "score.py:score"\n' + (task / "task.toml").read_text())
    sign_task(home, key, task)
    with FakeOrchestrator(home, RUN, key, tmp_path / "scratch") as f:
        r, result = _orchestrate(home, tmp_path, run_dir, "init", 5)
    assert r.returncode == 2 and result["status"] == "refused" and "its own score" in result["reason"], r.stderr
    assert f.requests == []                                                # nothing ran: refused before init


@needs_bwrap
@needs_guard
def test_without_the_layer_the_guard_refuses_the_task_import(home, key, tmp_path):
    """The control: the same signed snapshot without --data-only, so kar imports the task and the guard stops it."""
    marker = tmp_path / "ran.txt"
    run_dir = home / "runs" / RUN / "kar" / AGENT / "rmsnorm-k3"
    sign_task(home, key, toy_with_side_effects(run_dir / "task", marker))
    with FakeOrchestrator(home, RUN, key, tmp_path / "scratch"):
        r, result = _orchestrate(home, tmp_path, run_dir, "init", 5, data_only_flag=False)
    assert r.returncode != 0 and "AuthorCodeRefused" in (result or {}).get("reason", "") + r.stderr, r.stderr[-2000:]
    assert not marker.exists()
