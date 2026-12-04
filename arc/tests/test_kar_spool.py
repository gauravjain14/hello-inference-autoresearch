"""The arc-spool kar backend against a fake orchestrator (kar_spool_fake.py): CPU only, no Modal, no GPU. The last
section runs `kar eval` end to end, in-process and from a bubblewrap sandbox.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kar_spool.py
"""
from __future__ import annotations

import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from pathlib import Path

import pytest

from arc import ledger
from arc.kar_spool import install

install.install()

from kar.backends import gate, remote  # noqa: E402

from arc.kar_spool import backend as B  # noqa: E402
from arc.kar_spool import credentials, mode, spool  # noqa: E402
from kar_spool_fake import LIMITS, FakeOrchestrator, _swap_worker, new_key, sandbox_argv, sign, toy_job  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUN, AGENT = "r-test", "lane-k1"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An ARC home with one run and one agent's spool; HOME, kar's slot locks and the Modal config paths in tmp. Dev
    mode: the key folder here is read-only by its permissions, not by a mount (product mode has its own tests)."""
    home = tmp_path / "arc"
    (home / "runs" / RUN / "spool" / AGENT).mkdir(parents=True)
    (home / "runs" / RUN / "ledger").mkdir(parents=True)
    monkeypatch.setattr(ledger, "ROOT", home)
    monkeypatch.setattr(gate, "LOCKS", str(tmp_path / "locks"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(credentials, "config_files", lambda: [str(tmp_path / "home" / ".modal.toml")])
    for k in credentials.ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in (("ARC_HOME", str(home)), ("ARC_RUN", RUN), ("ARC_AGENT", AGENT), (mode.ENV, "1")):
        monkeypatch.setenv(k, v)
    return home


@pytest.fixture
def key(home):
    return new_key(home / "runs" / RUN / "keys")


@pytest.fixture
def fake(home, key, tmp_path):
    def start(**kw):
        return FakeOrchestrator(home, RUN, kw.pop("sign_key", key), tmp_path / f"scratch-{uuid.uuid4().hex[:6]}",
                                **kw)
    return start


def backend(**opts):
    return install.make({"kind": "arc-spool", "gpu": "H200", "poll_s": 0.05, **opts})


def requests(home):
    path = home / "runs" / RUN / "spool" / AGENT / "requests.jsonl"
    return [json.loads(ln) for ln in path.read_text().splitlines()] if path.exists() else []


# ---- the request ---------------------------------------------------------------------------------------------------

def good_args(root: Path) -> dict:
    (root / "job1").mkdir(parents=True, exist_ok=True)
    (root / "job1" / "a.txt").write_text("x")
    return {"name": "job1", "image": "cuda-torch", "inputs": ["job1"], "workdir": "job1", "command": ["python", "a"],
            "outputs": ["out/*.json"], "gpu": {"type": "H200", "count": 1}, "max_seconds": 900, "max_usd": 2.0,
            "env": {"KAR_SHAPE": "b32"}}


@pytest.mark.parametrize("change, why", [
    ({"name": "a b"}, "name"), ({"name": "x" * 65}, "name"), ({"image": ""}, "image"),
    ({"inputs": []}, "inputs"), ({"inputs": ["../job1"]}, "'..'"), ({"inputs": ["/etc"]}, "relative"),
    ({"inputs": ["nope"]}, "does not exist"), ({"workdir": "other"}, "workdir"),
    ({"command": []}, "command"), ({"command": ["python", 3]}, "command"), ({"command": ["x" * 4097]}, "command"),
    ({"outputs": ["../x"]}, "outputs"), ({"gpu": {"type": "H200", "count": 0}}, "gpu"),
    ({"max_seconds": 5}, "max_seconds"), ({"max_seconds": 3601}, "max_seconds"), ({"max_usd": 0}, "max_usd"),
    ({"inputs": ["./job1"]}, "'.'"), ({"command": ["-c", "x"]}, r"command\[0\]"),
    ({"command": ["A=b", "x"]}, r"command\[0\]"), ({"progress": "../p"}, "progress"), ({"cache": "yes"}, "cache"),
    ({"env": {"lower": "x"}}, "env name"), ({"env": {"HF_TOKEN": "x"}}, "credential"),
    ({"env": {"MY_API_KEY": "x"}}, "credential"), ({"env": {"DB_PASSWD": "x"}}, "credential"),
    ({"env": {"GCP_CREDS": "x"}}, "credential"), ({"env": {"SITE_COOKIE": "x"}}, "credential"),
    ({"env": {"PYTHONPATH": "/x"}}, "runtime"), ({"env": {"LD_PRELOAD": "x"}}, "runtime"),
    ({"env": {"MODAL_PROFILE": "x"}}, "runtime"), ({"env": {"NVIDIA_DRIVER_CAPABILITIES": "x"}}, "runtime"),
    ({"env": {"CUDA_VISIBLE_DEVICES": "1"}}, "runtime"), ({"env": {"PATH": "/x"}}, "runtime"),
    ({"env": {"HOME": "/x"}}, "runtime"), ({"env": {"TRITON_CACHE_DIR": "/x"}}, "runtime"),
    ({"env": {"X": "y" * 1025}}, "bytes"),
    ({"env": {f"V{i}": "1" for i in range(21)}}, "at most 20"),
])
def test_the_request_rules(tmp_path, change, why):
    args = good_args(tmp_path)
    spool.validate(args, tmp_path)
    with pytest.raises(spool.RequestError, match=why):
        spool.validate({**args, **change}, tmp_path)


@pytest.mark.parametrize("target", ["outside", "inside"])
def test_an_input_may_hold_no_link(tmp_path, target):
    """The orchestrator refuses links, so the request does too, wherever they point."""
    args = good_args(tmp_path / "inputs")
    (tmp_path / "outside").write_text("s")
    (tmp_path / "inputs" / "job1" / "link").symlink_to(tmp_path / "outside" if target == "outside" else "a.txt")
    with pytest.raises(spool.RequestError, match="is a link"):
        spool.validate(args, tmp_path / "inputs")


def test_backend_specs():
    assert install.parse_spec("arc-spool:H200:2", ["image=cuda-torch-prof", "max_usd=1.5", "env.KAR_X=1",
                                                   "run=r1", "agent=a1"]) == {
        "kind": "arc-spool", "gpu": "H200", "max_boxes": 2, "image": "cuda-torch-prof", "max_usd": 1.5,
        "env": {"KAR_X": "1"}, "run": "r1", "agent": "a1"}
    for bad in ("arc-spool", "arc-spool:", "arc-spool:H200:2:3"):
        with pytest.raises(ValueError):
            install.parse_spec(bad)
    with pytest.raises(ValueError, match="arc-spool takes"):
        install.parse_spec("arc-spool:H200", ["pip=torch"])
    # every other spec is kar's own, unchanged
    assert install.parse_spec("modal:H200:3", ["app=x"]) == install._kar_parse_spec("modal:H200:3", ["app=x"])
    assert install.make({"kind": "local", "gpu": 1}).describe() == "local GPU 1"


@pytest.mark.parametrize("named", ["local", "modal:H200", None])
def test_the_launcher_in_product_mode_runs_only_arc_spool(home, key, tmp_path, monkeypatch, named):
    """A command's --backend, or kar's own default (this machine's GPU) when none is named."""
    from arc.kar_spool import launch
    monkeypatch.delenv(mode.ENV)
    monkeypatch.setattr(install, "_only", None)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    # kar's checkout is writable here; the launcher's read-only check has its own test below
    monkeypatch.setattr(install, "require_read_only_kar", lambda: None)
    (tmp_path / "c.py").write_text((TOY / "baseline.py").read_text())
    argv = ["eval", str(TOY), str(tmp_path / "c.py"), "--out", str(tmp_path / "out")]
    with pytest.raises(ValueError, match=r"backend '(local|modal)' refused: this driver runs GPU jobs only through"):
        launch.main(argv + (["--backend", named] if named else []))
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"


def test_the_launcher_in_product_mode_refuses_a_writable_kar_checkout(home, key, tmp_path, monkeypatch, capsys):
    """kar's driver runs kar's code: in product mode its checkout must be on a read-only mount (here a writable
    copy)."""
    from arc.kar_spool import launch
    copy = tmp_path / "kar-copy"
    shutil.copytree(install.kar_repo(), copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    monkeypatch.delenv(mode.ENV)
    monkeypatch.setenv("KAR_REPO", str(copy))
    assert launch.main(["eval", str(copy / "tasks" / "toy" / "rmsnorm"), "c.py"]) == 2
    assert "is not on a read-only mount" in capsys.readouterr().err


def test_a_kar_with_another_backend_interface_is_refused():
    from types import SimpleNamespace
    from kar.backends import gate
    good = SimpleNamespace(make=lambda cfg=None, gpu=0: None, parse_spec=lambda text, opts=(): None)
    install.check_kar(good, remote, gate)
    for bad in (SimpleNamespace(make=lambda cfg=None: None, parse_spec=good.parse_spec),
                SimpleNamespace(make=good.make, parse_spec=lambda spec, options=(): None)):
        with pytest.raises(RuntimeError, match="backend interface changed"):
            install.check_kar(bad, remote, gate)
    with pytest.raises(RuntimeError, match="remote.pack_result"):
        install.check_kar(good, SimpleNamespace(pack=1, result=1, BackendError=1, HARNESS=1), gate)


def test_a_request_env_with_a_credential_is_refused_before_it_is_sent(home, key, tmp_path):
    with pytest.raises(remote.BackendError, match="credential"):
        backend(env={"HF_TOKEN": "x"}).run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30)
    assert requests(home) == []


# ---- a job's round trip --------------------------------------------------------------------------------------------

def test_a_job_round_trip_through_the_spool(home, fake, tmp_path):
    job = toy_job(tmp_path, "kernel = 'round trip'\n")
    with fake():
        res = backend().run(job, str(tmp_path / "job"), LIMITS, 30)
    assert res["status"] == "accept" and res["seen"] == "kernel = 'round trip'\n", res
    assert res["remote"] == {"name": "NVIDIA H200", "arch": "sm_90", "driver": "580.95.05"}
    assert res["smi_before"]["name"] == "NVIDIA H200" and res["spool"]["status"] == "ok"
    job_dir = Path(res["job_dir"])
    assert (job_dir / "supervisor.json").exists() and (job_dir / "progress").exists()
    trace = json.loads((job_dir / "spool.json").read_text())
    assert trace["answer"] == "verdict" and trace["request"] == "j-lane-k1-1" and trace["verdict"]["sig"]
    [line] = requests(home)
    args = line["args"]
    assert line["cmd"] == "job" and args["inputs_from"] == "spool" and args["outputs"] == ["job.tar.gz"]
    assert args["command"] == ["python", "kar_job_entry.py", "run", "bundle.tar.gz", "job.tar.gz"]
    assert args["image"] == "cuda-torch" and args["cache"] is False and args["progress"] == "kar_job/job/progress"
    assert args["max_seconds"] == 30 + 300
    assert args["max_usd"] == pytest.approx(0.67)          # the box's 330 + 150 s at $4.99/h, rounded up to the cent
    staged = home / "runs" / RUN / "spool" / AGENT / "inputs" / args["name"]
    with tarfile.open(staged / "bundle.tar.gz") as tf:
        names = tf.getnames()
        spec = json.load(tf.extractfile("spec.json"))
    assert {"kar/evaluate/worker.py", "kar/backends/supervise.py", "task/task.toml", "job/job.json"} <= set(names)
    assert any(n.startswith("files/00_cand_") for n in names) and spec["total_s"] == 30


def test_the_entry_runs_kars_supervisor_on_the_bundle(tmp_path):
    """job_entry.py without the orchestrator: the bundle in, kar's job folder out."""
    job = toy_job(tmp_path, "kernel = 2\n")
    bundle, _ = remote.pack(job, limits=LIMITS, total_s=30)
    work = tmp_path / "work"
    work.mkdir()
    (work / "bundle.tar.gz").write_bytes(bundle)
    _swap_worker(work / "bundle.tar.gz")
    r = subprocess.run([sys.executable, str(REPO / "arc" / "kar_spool" / "job_entry.py"), "run", "bundle.tar.gz",
                        "job.tar.gz"], cwd=work, capture_output=True, text=True, timeout=60,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stderr
    remote.unpack((work / "job.tar.gz").read_bytes(), str(tmp_path / "back"))
    res = remote.result(str(tmp_path / "back"))
    assert res["status"] == "accept" and res["seen"] == "kernel = 2\n", res


def _entry_with_hung_worker(tmp_path):
    """job_entry.py running a bundle whose worker hangs (writing hang.out) in its own session, as kar's does."""
    bundle, _ = remote.pack(toy_job(tmp_path, "FAKE_HANG = 1\n"), limits=LIMITS, total_s=60)
    work = tmp_path / "work"
    work.mkdir()
    (work / "bundle.tar.gz").write_bytes(bundle)
    _swap_worker(work / "bundle.tar.gz")
    p = subprocess.Popen([sys.executable, str(REPO / "arc" / "kar_spool" / "job_entry.py"), "run", "bundle.tar.gz",
                          "job.tar.gz"], cwd=work, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                         start_new_session=True)
    pid_file = work / "kar_job" / "job" / "worker.pid"     # the worker is running (its pid may be a namespace's)
    deadline = time.time() + 30
    while not (pid_file.exists() and pid_file.read_text()) and time.time() < deadline:
        time.sleep(0.05)
    return p, work


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_sigterm_stops_the_worker_before_the_folder_is_packed(tmp_path):
    """The orchestrator's SIGTERM reaches the entry's process group, not the worker's session: the entry stops the
    worker itself, then packs a folder nothing writes to any more."""
    p, work = _entry_with_hung_worker(tmp_path)
    assert len(_live_with(str(work))) >= 2                # the supervisor and the worker (and unshare)
    os.killpg(p.pid, signal.SIGTERM)
    assert p.wait(30) == 128 + signal.SIGTERM
    deadline = time.time() + 10
    while _live_with(str(work)) and time.time() < deadline:
        time.sleep(0.05)
    assert _live_with(str(work)) == []
    assert not (work / "job.tar.gz.part").exists()
    remote.unpack((work / "job.tar.gz").read_bytes(), str(tmp_path / "back"))
    assert "shape slow" in (tmp_path / "back" / "progress").read_text()
    assert (tmp_path / "back" / "hang.out").stat().st_size == (work / "kar_job" / "job" / "hang.out").stat().st_size


def _live_with(marker: str) -> list[int]:
    """Live processes whose command line holds `marker`."""
    out = []
    for name in os.listdir("/proc"):
        try:
            cmd = open(f"/proc/{name}/cmdline", "rb").read().decode(errors="replace")
            if marker in cmd and _alive(int(name)):
                out.append(int(name))
        except (OSError, ValueError):
            continue
    return out


def test_a_fork_chain_the_job_leaves_behind_is_dead_after_the_entry(tmp_path):
    """The worker leaves a chain that keeps forking a child and exiting: a /proc snapshot is stale by the time it is
    used, but the chain is in the job's PID namespace, which dies with the supervisor."""
    bundle, _ = remote.pack(toy_job(tmp_path, "FAKE_FORKS = 1\n"), limits=LIMITS, total_s=60)
    work = tmp_path / "work"
    work.mkdir()
    (work / "bundle.tar.gz").write_bytes(bundle)
    _swap_worker(work / "bundle.tar.gz")
    r = subprocess.run([sys.executable, str(REPO / "arc" / "kar_spool" / "job_entry.py"), "run", "bundle.tar.gz",
                        "job.tar.gz"], cwd=work, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=60,
                       capture_output=True, text=True)
    assert r.returncode == 0 and "no PID namespace" not in r.stderr and "prctl" not in r.stderr, r.stderr
    forks = work / "kar_job" / "job" / "forks.log"
    assert forks.exists() and forks.read_text().count("\n") >= 1          # the chain ran
    time.sleep(0.5)
    size = forks.stat().st_size
    time.sleep(1)
    assert forks.stat().st_size == size and _live_with(str(work)) == []


def test_without_a_pid_namespace_the_entry_says_so_and_still_stops_the_worker(tmp_path):
    """No `unshare` on PATH: the entry warns and freezes, then kills, the process tree."""
    bundle, _ = remote.pack(toy_job(tmp_path, "FAKE_HANG = 1\n"), limits=LIMITS, total_s=60)
    work = tmp_path / "work"
    work.mkdir()
    (work / "bundle.tar.gz").write_bytes(bundle)
    _swap_worker(work / "bundle.tar.gz")
    (tmp_path / "empty-bin").mkdir()
    p = subprocess.Popen([sys.executable, str(REPO / "arc" / "kar_spool" / "job_entry.py"), "run", "bundle.tar.gz",
                          "job.tar.gz"], cwd=work, start_new_session=True, stderr=subprocess.PIPE, text=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PATH": str(tmp_path / "empty-bin")})
    pid_file = work / "kar_job" / "job" / "worker.pid"
    deadline = time.time() + 30
    while not (pid_file.exists() and pid_file.read_text()) and time.time() < deadline:
        time.sleep(0.05)
    os.killpg(p.pid, signal.SIGTERM)
    _, err = p.communicate(timeout=30)
    assert p.returncode == 128 + signal.SIGTERM and "no PID namespace" in err, err
    deadline = time.time() + 10
    while _live_with(str(work)) and time.time() < deadline:
        time.sleep(0.05)
    assert _live_with(str(work)) == [] and (work / "job.tar.gz").exists()


def test_a_failed_prctl_is_reported_not_ignored(capsys):
    from types import SimpleNamespace
    from arc.kar_spool import job_entry
    assert job_entry.become_subreaper(SimpleNamespace(prctl=lambda *a: -1)) is False
    assert "prctl(PR_SET_CHILD_SUBREAPER) failed" in capsys.readouterr().err
    assert job_entry.become_subreaper(SimpleNamespace(prctl=lambda *a: 0)) is True


def test_sigterm_handling_tolerates_processes_that_are_gone(monkeypatch):
    """A SIGTERM after the job's processes ended (or while they end) is not an error."""
    from arc.kar_spool import job_entry
    gone = subprocess.Popen(["true"])
    gone.wait()
    monkeypatch.setattr(job_entry, "descendants", lambda pid: {gone.pid: "S"})
    monkeypatch.setattr(job_entry, "STOPPED", [])
    job_entry.on_sigterm(signal.SIGTERM, None)
    assert job_entry.STOPPED == [signal.SIGTERM]


# ---- the verdict ---------------------------------------------------------------------------------------------------

def test_a_verdict_signed_with_another_key_is_refused(home, fake, tmp_path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    with fake(sign_key=Ed25519PrivateKey.generate()):
        res = backend().run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30)
    assert res["status"] == "error" and "no valid signature" in res["reason"], res
    assert not (tmp_path / "job" / "result.json").exists()          # nothing from the job was unpacked
    trace = json.loads((tmp_path / "job" / "spool.json").read_text())
    assert trace["verdict"] is None and trace["answer"] == "error"   # nor any field of the unchecked verdict
    assert all(res["spool"][k] is None for k in ("status", "rc", "seconds", "usd", "simulated")), res["spool"]


@pytest.mark.parametrize("field", ["agent", "request_sha256", "inputs_sha256"])
def test_a_verdict_on_something_else_is_refused(home, fake, tmp_path, field):
    """(A verdict naming another request is never taken as this one's answer.)"""
    with fake(edit_verdict=lambda rec: {**rec, field: "something-else", "usd": 99.0}):
        res = backend().run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30)
    assert res["status"] == "error" and f"has {field} 'something-else'" in res["reason"], res
    assert res["spool"]["usd"] is None and json.loads((tmp_path / "job" / "spool.json").read_text())["verdict"] is None


def test_a_returned_file_that_differs_from_the_manifest_is_refused(home, fake, tmp_path):
    def tamper(rec):                     # an agent in the sandbox rewrites the returned job folder
        out = home / "runs" / RUN / "results" / AGENT / rec["request"] / "outputs" / "job.tar.gz"
        out.write_bytes(out.read_bytes() + b"x")
        return rec
    with fake(edit_verdict=tamper):
        res = backend().run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30)
    assert res["status"] == "error" and "do not match the verdict's manifest" in res["reason"], res


def test_product_mode_takes_the_run_and_key_from_the_sandbox_only(home, key, monkeypatch):
    monkeypatch.delenv(mode.ENV)
    for opt in ("home", "run", "agent", "verify_key"):
        with pytest.raises(remote.BackendError, match="only in dev mode"):
            backend(**{opt: "x"})


def test_product_mode_refuses_a_key_folder_read_only_by_permissions_only(home, key, monkeypatch):
    """The fixture's folder is chmod 555, which this process's uid could undo: not a read-only mount."""
    monkeypatch.delenv(mode.ENV)
    with pytest.raises(remote.BackendError, match="not on a read-only mount"):
        backend()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="needs bubblewrap")
@pytest.mark.parametrize("bind, accepted", [("--ro-bind", True), ("--bind", False)])
def test_product_mode_accepts_a_key_folder_on_a_read_only_mount(home, key, bind, accepted):
    keys = home / "runs" / RUN / "keys"
    code = ("import sys\nfrom arc.kar_spool import verdict\ntry:\n    verdict.load_key(sys.argv[1])\n"
            "    print('accepted')\nexcept verdict.VerdictError as e:\n    print('refused', e)")
    argv = sandbox_argv([REPO], [], {"PYTHONPATH": REPO}, extra=[bind, str(keys), str(keys)])
    r = subprocess.run(argv + [sys.executable, "-c", code, str(keys / "job_verdict.pub")], capture_output=True,
                       text=True, timeout=60, env={"PATH": "/usr/bin:/bin"})
    if accepted:
        assert r.stdout.startswith("accepted"), r.stdout + r.stderr
    else:
        assert r.stdout.startswith("refused") and "is not on a read-only mount" in r.stdout, r.stdout + r.stderr


def test_a_job_folder_holding_a_link_is_refused(home, fake, tmp_path):
    """Candidate code runs in the job and can leave a link in the job folder: the backend writes no link back."""
    with fake():
        res = backend().run(toy_job(tmp_path, "FAKE_LINK = 1\n"), str(tmp_path / "job"), LIMITS, 30)
    assert res["status"] == "error" and "not a regular file or a folder" in res["reason"], res
    assert not os.path.lexists(tmp_path / "job" / "result_link.json")


def _tar(entries: list[tuple[str, bytes | None, bytes]]) -> bytes:
    """A gzipped tar of (name, data or None for a folder, tar type)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data, typ in entries:
            ti = tarfile.TarInfo(name)
            ti.type = typ
            if typ == tarfile.SYMTYPE or typ == tarfile.LNKTYPE:
                ti.linkname = "/etc/passwd"
            ti.size = len(data or b"")
            tf.addfile(ti, io.BytesIO(data) if data else None)
    return buf.getvalue()


@pytest.mark.parametrize("entries, why", [
    ([("./evil", None, tarfile.SYMTYPE)], "not a regular file"),
    ([("./hard", None, tarfile.LNKTYPE)], "not a regular file"),
    ([("./dev", None, tarfile.CHRTYPE)], "not a regular file"),
    ([("../escape.txt", b"x", tarfile.REGTYPE)], "outside the job folder"),
    ([("/abs.txt", b"x", tarfile.REGTYPE)], "outside the job folder"),
    ([("./big.bin", b"x" * 2000, tarfile.REGTYPE)], "more than"),
    ([(f"./f{i}", b"x", tarfile.REGTYPE) for i in range(11)], "more than"),
])
def test_the_unpacker_refuses_an_unsafe_job_folder(tmp_path, entries, why):
    from arc.kar_spool import unpack
    with pytest.raises(unpack.UnpackError, match=why):
        unpack.unpack(_tar(entries), str(tmp_path / "job"), max_bytes=1000, max_files=10)
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path / "job" / "evil").exists()


def test_the_unpacker_never_writes_through_a_planted_link(tmp_path):
    from arc.kar_spool import unpack
    (tmp_path / "job").mkdir()
    (tmp_path / "job" / "result.json").symlink_to(tmp_path / "target.json")
    with pytest.raises(unpack.UnpackError, match="not empty"):
        unpack.unpack(_tar([("./result.json", b"{}", tarfile.REGTYPE)]), str(tmp_path / "job"))
    assert not (tmp_path / "target.json").exists()
    unpack.unpack(_tar([("./sub", None, tarfile.DIRTYPE), ("./sub/a.txt", b"a", tarfile.REGTYPE)]),
                  str(tmp_path / "fresh"))
    assert (tmp_path / "fresh" / "sub" / "a.txt").read_text() == "a"


def test_the_verdict_key_must_be_read_only(home, key):
    folder = home / "runs" / RUN / "keys"
    folder.chmod(0o755)
    with pytest.raises(remote.BackendError, match="writable"):
        backend()
    folder.chmod(0o555)
    backend()


# ---- time limits, cancellation, errors -----------------------------------------------------------------------------

def test_a_phase_over_its_limit_comes_back_as_kars_timeout(home, fake, tmp_path):
    t0 = time.time()
    with fake():
        res = backend().run(toy_job(tmp_path, "FAKE_HANG = 1\n"), str(tmp_path / "job"), {**LIMITS, "shape": 1}, 30)
    assert res["status"] == "timeout" and "phase 'shape slow' ran over its 1 s limit" in res["reason"], res
    assert "log_tail" in res and time.time() - t0 < 30


@pytest.mark.parametrize("collect", [True, False])
def test_the_orchestrators_time_limit(home, fake, tmp_path, collect):
    """The orchestrator stops the job (SIGTERM): the entry packs what the job wrote, and kar sees a timeout."""
    with fake(limit_s=3, collect_on_timeout=collect):
        res = backend().run(toy_job(tmp_path, "FAKE_HANG = 1\n"), str(tmp_path / "job"), LIMITS, 30)
    assert res["status"] == "timeout" and "stopped job j-lane-k1-1 at its 330 s limit" in res["reason"], res
    assert (tmp_path / "job" / "progress").exists() == collect
    if not collect:
        assert "nothing came back" in res["reason"]


def test_cancel_all_cancels_the_requests_in_flight(home, fake, tmp_path):
    hold = threading.Event()
    b = backend()
    out = {}
    with fake(hold=hold) as f:
        t = threading.Thread(target=lambda: out.update(res=b.run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS,
                                                                 30)))
        t.start()
        while not f.requests:
            time.sleep(0.05)
        b.cancel_all("kar stop")
        t.join(10)
        assert out["res"]["status"] == "error" and "cancelled: kar stop" in out["res"]["reason"], out
        deadline = time.time() + 10
        while not f.cancels and time.time() < deadline:
            time.sleep(0.05)
    assert f.cancels == ["j-lane-k1-1"]
    assert [r["cmd"] for r in requests(home)] == ["job", "cancel"]
    res = b.run(toy_job(tmp_path), str(tmp_path / "job2"), LIMITS, 30)          # a stopped backend sends nothing
    assert res["status"] == "error" and "cancelled before it was sent" in res["reason"]
    assert len(requests(home)) == 2


def test_a_request_that_does_not_start_within_wait_s_is_cancelled(home, fake, tmp_path):
    with fake(hold=threading.Event()) as f:
        res = backend(wait_s=0.5).run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30)
        deadline = time.time() + 10
        while not f.cancels and time.time() < deadline:
            time.sleep(0.05)
    assert res["status"] == "error" and "j-lane-k1-1 did not start within 0.5 s; cancelled it" in res["reason"], res
    assert f.cancels == ["j-lane-k1-1"]


def test_wait_s_bounds_only_the_wait_to_start(home, fake, tmp_path):
    """A job that started runs to its own limits: here kar's phase limit stops it after 2 s, past wait_s."""
    with fake() as f:
        res = backend(wait_s=1).run(toy_job(tmp_path, "FAKE_HANG = 1\n"), str(tmp_path / "job"),
                                    {**LIMITS, "shape": 2}, 30)
    assert res["status"] == "timeout" and "phase 'shape slow'" in res["reason"] and f.cancels == [], res


def test_a_crash_inside_the_job_is_kars_crashed(home, fake, tmp_path):
    with fake():
        res = backend().run(toy_job(tmp_path, "FAKE_CRASH = 1\n"), str(tmp_path / "job"), LIMITS, 30)
    assert res["status"] == "crashed" and "worker exited 3" in res["reason"], res


def test_a_failed_job_without_its_folder_is_an_error(home, fake, tmp_path):
    with fake(status=lambda args: "failed"):
        res = backend().run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30)
    assert res["status"] == "error" and "failed (exit None) without a job folder" in res["reason"], res


@pytest.mark.parametrize("how", ["refused", "over_budget"])
def test_a_refusal_or_no_budget_raises(home, fake, tmp_path, how):
    kw = {"refuse": lambda args: "image 'cuda-torch' is not in the catalog"} if how == "refused" \
        else {"status": lambda args: "over_budget"}
    with fake(**kw), pytest.raises(remote.BackendError, match="catalog" if how == "refused" else "over_budget"):
        backend().run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30)


def test_a_spool_that_cannot_be_written_is_an_error(home, key, tmp_path):
    path = home / "runs" / RUN / "spool" / AGENT / "requests.jsonl"
    path.write_text("")
    path.chmod(0o444)
    res = backend().run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30)
    assert res["status"] == "error" and "writing the spool request" in res["reason"], res


# ---- concurrency and info() ----------------------------------------------------------------------------------------

def test_max_boxes_caps_the_requests_in_flight(home, fake, tmp_path):
    hold = threading.Event()
    results = []
    with fake(hold=hold) as f:
        threads = [threading.Thread(target=lambda i=i: results.append(
            backend(max_boxes=2).run(toy_job(tmp_path, f"kernel = {i}\n"), str(tmp_path / f"job{i}"), LIMITS, 30)))
            for i in range(5)]
        for t in threads:
            t.start()
        time.sleep(1.5)
        assert len(f.requests) == 2                  # the other three wait for a slot, not in the spool
        hold.set()
        for t in threads:
            t.join(60)
    assert f.peak == 2 and len(f.requests) == 5
    assert sorted(r["status"] for r in results) == ["accept"] * 5


def test_a_profiled_job_runs_in_the_profiling_image(home, fake, tmp_path):
    with fake():
        res = backend().run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30, prefix_fn=lambda d: [])
    assert res["status"] == "accept"
    assert [r["args"]["image"] for r in requests(home)] == ["cuda-profile"]


def test_info_comes_from_the_runs_signed_gpu_record(home, fake, tmp_path):
    with fake() as f:
        backend().run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30)
        assert backend().info() == {"name": "NVIDIA H200", "arch": "sm_90", "driver": "580.95.05"}
    assert len(f.requests) == 1                       # the job's own; info() needed none


def test_info_ignores_an_unsigned_gpu_record(home, fake, tmp_path):
    ledger.append(RUN, "jobs", {"kind": "gpu_info", "gpu": [{"name": "NVIDIA H200", "driver": "1", "cc": "9.0"}],
                                "sig": "00" * 64})
    with fake() as f:
        assert backend().info()["driver"] == "580.95.05"
    assert len(f.requests) == 1                       # an info job


def test_info_ignores_a_signed_record_of_another_gpu(home, key, fake, tmp_path):
    ledger.append(RUN, "jobs", sign({"kind": "gpu_info", "gpu": [{"name": "NVIDIA B200", "driver": "1", "cc": "10.0"}]},
                                    key))
    with fake() as f:
        assert backend().info()["name"] == "NVIDIA H200"
    assert len(f.requests) == 1                       # an info job


def test_info_refuses_a_box_with_another_gpu(home, fake, tmp_path):
    with fake(), pytest.raises(remote.BackendError, match="ran on NVIDIA H200 .sm_90., not this run's H100"):
        backend(gpu="H100").info()


def test_info_never_reads_a_file_cache(home, fake, tmp_path):
    """The agents next to the driver can write ~/.cache: an earlier version's cache file there is not read."""
    import hashlib
    key = hashlib.sha256(repr(("H200", "cuda-torch", "python")).encode()).hexdigest()[:16]
    cache = tmp_path / "home" / ".cache" / "kar" / "backends" / f"arc_spool_{key}.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"name": "forged", "arch": "sm_100", "driver": "0"}))
    with fake():
        assert backend().info()["name"] == "NVIDIA H200"


def test_info_runs_one_job_and_then_reads_its_verdict(home, fake, tmp_path):
    with fake() as f:
        b = backend()
        assert b.info() == {"name": "NVIDIA H200", "arch": "sm_90", "driver": "580.95.05"}
        assert b.info() == b.info() and len(f.requests) == 1
        assert backend().info()["arch"] == "sm_90" and len(f.requests) == 1   # a new driver: the signed record
    [line] = requests(home)
    assert line["args"]["command"][1:] == ["kar_job_entry.py", "info", "info.json"]
    assert line["args"]["max_seconds"] == B.INFO_SECONDS


# ---- credentials ---------------------------------------------------------------------------------------------------

def test_refuses_to_start_when_modal_credentials_are_visible(home, key, tmp_path, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-x")
    with pytest.raises(remote.BackendError, match=r"\$MODAL_TOKEN_ID"):
        backend()
    monkeypatch.delenv("MODAL_TOKEN_ID")
    (tmp_path / "home").mkdir(exist_ok=True)
    (tmp_path / "home" / ".modal.toml").write_text("[x]\n")
    with pytest.raises(remote.BackendError, match=r"\.modal\.toml"):
        backend()


@pytest.mark.parametrize("what", ["state", "state/job_verdict_key"])
def test_refuses_to_start_when_the_orchestrators_state_is_visible(home, key, monkeypatch, what):
    """<ARC_HOME>/state holds the keys that sign verdicts; the lane's sandbox never mounts it."""
    (home / "state").mkdir()
    if what != "state":
        (home / what).write_text("00" * 32)
        (home / "state").chmod(0o311)        # the folder unreadable, the key file readable
    try:
        with pytest.raises(remote.BackendError, match=f"signing keys are visible to this process .*{what}"):
            backend()
    finally:
        (home / "state").chmod(0o755)


def test_refuses_to_start_when_the_state_under_ledger_root_is_visible(home, key, tmp_path, monkeypatch):
    """$ARC_HOME has no state folder, but the home arc.ledger was imported with does."""
    other = tmp_path / "other-home"
    (other / "state").mkdir(parents=True)
    monkeypatch.setattr(ledger, "ROOT", other)
    with pytest.raises(remote.BackendError, match="signing keys are visible to this process .*other-home/state"):
        backend()


def test_the_config_files_checked(monkeypatch, tmp_path):
    import pwd
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "elsewhere.toml"))
    assert credentials.config_files() == [str(tmp_path / ".modal.toml"),
                                          os.path.join(pwd.getpwuid(os.getuid()).pw_dir, ".modal.toml"),
                                          str(tmp_path / "elsewhere.toml")]


def test_the_launcher_refuses_to_start_with_credentials_visible(tmp_path):
    env = {**os.environ, "MODAL_TOKEN_ID": "ak-x", "PYTHONPATH": str(REPO)}
    r = subprocess.run([sys.executable, "-m", "arc.kar_spool.launch", "eval", "task", "c.py"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "refusing to start" in r.stderr and "$MODAL_TOKEN_ID" in r.stderr


def test_nothing_opens_modal_credentials_or_imports_modal(home, fake, tmp_path):
    """Audit hooks see every open() and import: a job, info() and the credential check open no Modal config and
    import no Modal client."""
    seen, watching = [], [True]

    def hook(event, args):
        if not watching[0]:
            return
        if event == "open" and str(args[0]).endswith(".modal.toml"):
            seen.append(("open", args[0]))
        elif event == "import" and str(args[0]).split(".")[0] == "modal":
            seen.append(("import", args[0]))

    sys.addaudithook(hook)                        # an audit hook cannot be removed; `watching` turns it off
    try:
        with fake():
            credentials.require_none()
            b = backend()
            assert b.run(toy_job(tmp_path), str(tmp_path / "job"), LIMITS, 30)["status"] == "accept"
            b.info()
    finally:
        watching[0] = False
    assert seen == []


# ---- end to end: `kar eval` on kar's toy task ----------------------------------------------------------------------
# kar's worker needs a CUDA GPU, so the fake orchestrator swaps it for a CPU stand-in (kar_spool_fake.FAKE_WORKER);
# everything else is kar's and ours: the CLI, the runner, lint, the bundle, the entry, the supervisor, the spool.

TOY = Path(install.kar_repo()) / "tasks" / "toy" / "rmsnorm"


def toy_candidates(folder: Path) -> list[Path]:
    folder.mkdir()
    base = (TOY / "baseline.py").read_text()
    (folder / "rms_accept.py").write_text(base)
    (folder / "rms_reject.py").write_text(base + "# FAKE_REJECT\n")
    return [folder / "rms_accept.py", folder / "rms_reject.py"]


def check_eval(code: int, out: str, fake_requests: list[dict]):
    assert code == 1, out                                         # one candidate rejected
    assert "rms_accept.py: accept" in out, out
    assert "rms_reject.py: reject at check: FAKE_REJECT: wrong output on t1_h4096" in out, out
    assert [r["args"]["name"].split("-")[1] for r in fake_requests] == ["smoke", "check", "smoke", "check"]


def test_kar_eval_through_the_spool(home, fake, tmp_path, capsys):
    from arc.kar_spool import launch
    cands = toy_candidates(tmp_path / "cands")
    with fake() as f:
        code = launch.main(["eval", str(TOY), *map(str, cands), "--backend", "arc-spool:H200",
                            "--backend-opt", "poll_s=0.05", "--out", str(tmp_path / "out")])
    check_eval(code, capsys.readouterr().out, f.requests)


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="needs bubblewrap")
def test_kar_eval_from_a_lane_like_sandbox(home, fake, tmp_path):
    """The product's shape: the launcher inside bubblewrap (no network, an environment built from scratch, nothing
    of the user's home: this machine's ~/.modal.toml is out of sight), the orchestrator outside."""
    cands = toy_candidates(tmp_path / "cands")
    run = home / "runs" / RUN
    (tmp_path / "sbhome").mkdir()
    (tmp_path / "out").mkdir()
    (run / "results" / AGENT).mkdir(parents=True)
    argv = sandbox_argv([install.kar_repo(), REPO, run / "ledger", run / "keys", run / "results" / AGENT,
                         tmp_path / "cands"],
                        [run / "spool" / AGENT, tmp_path / "sbhome", tmp_path / "out"],
                        {"HOME": tmp_path / "sbhome", "ARC_HOME": home, "ARC_RUN": RUN, "ARC_AGENT": AGENT,
                         "PYTHONPATH": REPO, "KAR_REPO": install.kar_repo()})
    argv += ["--chdir", str(tmp_path / "out"), sys.executable, "-m", "arc.kar_spool.launch", "eval", str(TOY),
             *map(str, cands), "--backend", "arc-spool:H200", "--backend-opt", "poll_s=0.05",
             "--out", str(tmp_path / "out")]
    with fake() as f:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=300, env={"PATH": "/usr/bin:/bin"})
    check_eval(r.returncode, r.stdout + r.stderr, f.requests)
