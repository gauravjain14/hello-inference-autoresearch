"""`launch.py orchestrate` and the task provenance check before it (arc/kar_spool/orchestrate.py, provenance.py).

CPU only. The end-to-end tests start the launcher by path under `python -I`, in a bubblewrap sandbox laid out like kar's
driver sandbox (product mode; kar's checkout mounted read-only, or not, for the negative control), against the fake
orchestrator.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kar_spool_orchestrate.py --basetemp=<fresh path>
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from arc import ledger
from arc.kar_spool import install

install.install()

from kar.backends import gate  # noqa: E402

from arc.kar_spool import credentials, mode, provenance, spool, verdict  # noqa: E402
from kar_spool_fake import FakeOrchestrator, new_key, sandbox_argv, sign  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KAR = Path(install.kar_repo())
TOY = KAR / "tasks" / "toy" / "rmsnorm"
RUN, AGENT = "r-orch8", "lane-k1"
needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="needs bubblewrap")


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "arc"
    (home / "runs" / RUN / "spool" / AGENT).mkdir(parents=True)
    (home / "runs" / RUN / "ledger").mkdir(parents=True)
    (home / "runs" / RUN / "results" / AGENT).mkdir(parents=True)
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


# ---- provenance ----------------------------------------------------------------------------------------------------

def signed_task(home: Path, key, folder: Path) -> Path:
    """A copy of kar's toy task, signed the way the orchestrator signs one: manifest, task.sig, a kar_task record."""
    shutil.copytree(TOY, folder, ignore=shutil.ignore_patterns("__pycache__"))
    manifest = provenance.manifest_of(folder)
    body = spool.canonical(manifest).encode()
    (folder / provenance.MANIFEST).write_text(json.dumps(manifest))
    (folder / provenance.SIG).write_text(key.sign(body).hex())
    ledger.append(RUN, "kar", sign({"kind": "kar_task", "request": "k-lane-k1-1", "agent": AGENT,
                                    "task_dir": os.path.relpath(folder.resolve(), home.resolve()),
                                    "manifest_sha256": spool.sha256(body)}, key))
    return folder


def check(path, home, key, dev=True):
    return provenance.check(path, kar_repo=KAR, home=home, run=RUN, key=verdict.load_key(
        home / "runs" / RUN / "keys" / "job_verdict.pub", dev=True), dev=dev)


def test_a_task_in_kars_checkout_is_accepted_in_dev_mode(home, key):
    assert check(TOY, home, key)["kind"] == "kar_repo"


def writable_kar(tmp_path: Path) -> Path:
    """A copy of kar's checkout on an ordinary, writable folder (the real one may be mounted read-only here)."""
    copy = tmp_path / "kar-copy"
    shutil.copytree(KAR, copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    return copy


def test_product_mode_refuses_kars_checkout_on_a_writable_mount(home, key, tmp_path):
    """A checkout this process could change; the driver's sandbox mounts kar's read-only."""
    copy = writable_kar(tmp_path)
    with pytest.raises(provenance.ProvenanceError, match="not on a read-only mount"):
        provenance.check(copy / "tasks" / "toy" / "rmsnorm", kar_repo=copy, dev=False)


def test_an_agent_written_task_is_refused(home, key, tmp_path):
    """An unsigned shapes.py in a folder an agent can write (a lane's clone, a kar run's workspace)."""
    agent_task = tmp_path / "clone" / "tasks" / "mine"
    shutil.copytree(TOY, agent_task, ignore=shutil.ignore_patterns("__pycache__"))
    (agent_task / "shapes.py").write_text("open('/tmp/pwned', 'w')\nSCORED = []\nNEARBY = []\n")
    with pytest.raises(provenance.ProvenanceError, match="neither inside kar's read-only checkout nor signed"):
        check(agent_task, home, key)


def test_a_signed_task_is_accepted_and_a_byte_changed_after_signing_is_refused(home, key, tmp_path):
    task = signed_task(home, key, home / "runs" / RUN / "kar" / AGENT / "rmsnorm-k1" / "task")
    found = check(task, home, key)
    assert found["kind"] == "signed"
    shapes = task / "shapes.py"
    shapes.write_bytes(shapes.read_bytes().replace(b"4096", b"4097", 1))
    with pytest.raises(provenance.ProvenanceError, match="not the signed manifest's .shapes.py"):
        provenance.recheck(found)
    with pytest.raises(provenance.ProvenanceError, match="not the signed manifest's"):
        check(task, home, key)


@pytest.mark.parametrize("spoil, why", [
    ("unsigned record", "no signed kar_task record"),
    ("another key", "does not verify"),
    ("an extra file", "not the signed manifest's"),
    ("a link", "is a link"),
])
def test_a_signed_task_is_refused_when_anything_does_not_match(home, key, tmp_path, spoil, why):
    task = home / "runs" / RUN / "kar" / AGENT / "rmsnorm-k2" / "task"
    if spoil == "unsigned record":
        shutil.copytree(TOY, task, ignore=shutil.ignore_patterns("__pycache__"))
        manifest = provenance.manifest_of(task)
        (task / provenance.MANIFEST).write_text(json.dumps(manifest))
        (task / provenance.SIG).write_text(key.sign(spool.canonical(manifest).encode()).hex())
    else:
        signed_task(home, key, task)
    if spoil == "another key":
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        other = Ed25519PrivateKey.generate()
        (task / provenance.SIG).write_text(other.sign(spool.canonical(provenance.manifest_of(task)).encode()).hex())
    if spoil == "an extra file":
        (task / "helper.py").write_text("x = 1\n")
    if spoil == "a link":
        (task / "inputs2.py").symlink_to(task / "inputs.py")
    with pytest.raises(provenance.ProvenanceError, match=why):
        check(task, home, key)


# ---- orchestrate, end to end ---------------------------------------------------------------------------------------

def _orchestrate(home: Path, tmp_path: Path, kar_bind: str, cmd: str = "eval", kar: Path = KAR):
    """The launcher, by path under -I, in a sandbox laid out like kar's driver sandbox (product mode), with kar's
    checkout `kar` bound by `kar_bind`."""
    run = home / "runs" / RUN
    run_dir = run / "kar" / AGENT / f"rmsnorm-{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True)
    (tmp_path / "sbhome").mkdir(exist_ok=True)
    ro = [REPO, run / "ledger", run / "keys", run / "results" / AGENT, run / "spec.json"]
    rw = [run / "spool" / AGENT, run_dir, tmp_path / "sbhome"]
    argv = sandbox_argv(ro, rw, {"HOME": tmp_path / "sbhome", "ARC_HOME": home, "ARC_RUN": RUN, "ARC_AGENT": AGENT,
                                 "KAR_REPO": kar}, extra=[kar_bind, str(kar), str(kar)])
    argv += ["--chdir", str(run_dir), sys.executable, "-I", str(REPO / "arc" / "kar_spool" / "launch.py"),
             "orchestrate", "--task", str(kar / "tasks" / "toy" / "rmsnorm"), "--run", str(run_dir), "--cmd", cmd,
             "--minutes", "10",
             "--agent", "claude", "--lanes", "1"]
    r = subprocess.run(argv, capture_output=True, text=True, timeout=600, env={"PATH": "/usr/bin:/bin"})
    result = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").exists() else None
    return r, result


@needs_bwrap
def test_orchestrate_evaluates_a_task_from_kars_read_only_checkout(home, key, tmp_path):
    with FakeOrchestrator(home, RUN, key, tmp_path / "scratch") as f:
        r, result = _orchestrate(home, tmp_path, "--ro-bind")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert result["status"] == "ok" and result["cmd"] == "eval" and "baseline.py: accept" in r.stdout
    assert [q["args"]["name"].split("-")[1] for q in f.requests] == ["smoke", "check"]


@needs_bwrap
def test_orchestrate_refuses_kars_checkout_on_a_writable_mount(home, key, tmp_path):
    """The launcher refuses to start before orchestrate looks at anything."""
    r, result = _orchestrate(home, tmp_path, "--bind", kar=writable_kar(tmp_path))
    assert r.returncode == 2 and "is not on a read-only mount" in r.stderr, r.stderr[-2000:]
    assert result is None
