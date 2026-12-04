"""GPU jobs from the spool (docs/gpu_jobs.md): request validation, input snapshots that never follow a link, the
money-bounded time limits, safe output extraction, the verdict signature, and the local driver end to end."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from arc import gpu_jobs

REPO = Path(__file__).resolve().parents[2]
ST = {**gpu_jobs.DEFAULTS, "images": gpu_jobs.DEFAULT_IMAGES}
GOOD = {"name": "moe-b32", "image": "cuda-torch", "inputs_from": "spool", "inputs": ["b"], "workdir": "b",
        "command": ["python", "entry.py"], "outputs": ["results/*.json"], "progress": "progress",
        "gpu": {"type": "H200", "count": 1}, "max_seconds": 900, "max_usd": 2.0, "env": {"KAR_SHAPE": "b32"},
        "cache": True}


def _v(**kw) -> dict:
    return gpu_jobs.validate({**GOOD, **kw}, gpu_type="H200", gpu_count=2, max_job_usd=20, st=ST)


def test_a_good_request_is_normalized():
    j = _v()
    assert j["inputs"] == ["b"] and j["gpu"] == {"type": "H200", "count": 1} and j["cache"] is True
    assert gpu_jobs.request_sha256(GOOD) == gpu_jobs.request_sha256(json.loads(json.dumps(GOOD)))


@pytest.mark.parametrize("kw,why", [
    ({"name": "a b"}, "name"), ({"image": "attacker/evil:latest"}, "image must be one of"),
    ({"inputs_from": "web"}, "inputs_from"), ({"inputs": []}, "inputs: 1 to 32"),
    ({"inputs": ["../x"], "workdir": "../x"}, "without '..'"), ({"inputs": ["/etc"], "workdir": "/etc"}, "relative"),
    ({"workdir": "elsewhere"}, "workdir must be an input"), ({"command": "python entry.py"}, "command"),
    ({"command": ["A=1", "sh"]}, "command\\[0\\]"), ({"command": ["-c"]}, "command\\[0\\]"),
    ({"outputs": ["../../state/*"]}, "without '..'"), ({"gpu": {"type": "B200", "count": 1}}, "gpu.type"),
    ({"gpu": {"type": "H200", "count": 3}}, "gpu.count"), ({"max_seconds": 5}, "max_seconds"),
    ({"max_seconds": 99999}, "max_seconds"), ({"max_usd": 0}, "max_usd"), ({"max_usd": 21}, "max_usd"),
    ({"max_usd": float("inf")}, "max_usd"), ({"env": {"MODAL_TOKEN_ID": "x"}}, "not a setting a job may set"),
    ({"env": {"GH_TOKEN": "x"}}, "not a setting"), ({"env": {"LD_PRELOAD": "/x.so"}}, "not a setting"),
    ({"env": {"lower": "x"}}, "not a setting name"), ({"env": {"A": 1}}, "value must be text"),
    ({"cache": "yes"}, "cache"), ({"volumes": {}}, "unknown fields"),
])
def test_requests_breaking_a_rule_are_refused(kw, why):
    with pytest.raises(gpu_jobs.Invalid, match=why):
        _v(**kw)


def test_spool_snapshot_copies_and_never_follows_a_link(tmp_path):
    src = tmp_path / "inputs"
    (src / "b" / "sub").mkdir(parents=True)
    (src / "b" / "entry.py").write_text("print(1)\n")
    (src / "b" / "sub" / "data.bin").write_bytes(b"\0" * 10)
    man = gpu_jobs.snapshot_spool(src, ["b"], tmp_path / "snap", ST)
    assert sorted(m["path"] for m in man) == ["b/entry.py", "b/sub/data.bin"]
    assert (tmp_path / "snap" / "b" / "sub" / "data.bin").read_bytes() == b"\0" * 10
    assert len(gpu_jobs.inputs_sha256(man)) == 64
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "id_rsa").write_text("KEY")
    (src / "b" / "leak").symlink_to(secret / "id_rsa")
    with pytest.raises(gpu_jobs.Invalid, match="link"):
        gpu_jobs.snapshot_spool(src, ["b"], tmp_path / "snap2", ST)
    (src / "c").symlink_to(secret)  # a linked folder, named directly
    with pytest.raises(gpu_jobs.Invalid, match="link"):
        gpu_jobs.snapshot_spool(src, ["c/id_rsa"], tmp_path / "snap3", ST)
    (src / "e").mkdir()
    (src / "e" / "bad\x1bname").write_text("x")
    with pytest.raises(gpu_jobs.Invalid, match="not printable"):
        gpu_jobs.snapshot_spool(src, ["e"], tmp_path / "snap6", ST)
    (src / "d").mkdir()
    os.mkfifo(src / "d" / "fifo")  # would block a reader: refused without opening it for long
    with pytest.raises(gpu_jobs.Invalid, match="not a regular file"):
        gpu_jobs.snapshot_spool(src, ["d"], tmp_path / "snap4", ST)
    with pytest.raises(gpu_jobs.Invalid, match="over the limit"):
        gpu_jobs.snapshot_spool(src, ["b/sub"], tmp_path / "snap5", {**ST, "job_input_mb": 0})


def test_commit_snapshot_takes_the_commit_and_refuses_links(tmp_path):
    repo = tmp_path / "repo"
    (repo / "b").mkdir(parents=True)
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True)  # noqa: E731
    run("init", "-q")
    (repo / "b" / "entry.py").write_text("print(1)\n")
    (repo / "b" / "tool.sh").write_text("#!/bin/sh\n")
    (repo / "b" / "tool.sh").chmod(0o755)
    run("add", "b")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c1")
    c1 = run("rev-parse", "HEAD").stdout.strip()
    (repo / "b" / "entry.py").write_text("changed after the commit\n")  # the working tree is not the commit
    man = gpu_jobs.snapshot_commit(repo, c1, ["b"], tmp_path / "snap", ST)
    assert (tmp_path / "snap" / "b" / "entry.py").read_text() == "print(1)\n"
    assert os.access(tmp_path / "snap" / "b" / "tool.sh", os.X_OK) and len(man) == 2
    with pytest.raises(gpu_jobs.Invalid, match="not in"):
        gpu_jobs.snapshot_commit(repo, c1, ["missing"], tmp_path / "snap2", ST)
    (repo / "b" / "leak").symlink_to("/etc/passwd")
    run("add", "b/leak")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c2")
    with pytest.raises(gpu_jobs.Invalid, match="link"):
        gpu_jobs.snapshot_commit(repo, run("rev-parse", "HEAD").stdout.strip(), ["b"], tmp_path / "snap3", ST)


def test_a_job_never_costs_more_than_its_max_usd():
    j = _v(max_seconds=900, max_usd=2.0)
    usd_per_s = 4.99 / 3600
    life, cmd = gpu_jobs.limits(j, usd_per_s, money_left=100)
    assert life * usd_per_s <= 2.0 and cmd == life - gpu_jobs.GRACE_S - gpu_jobs.OVERHEAD_S
    assert gpu_jobs.limits(_v(max_seconds=60, max_usd=2.0), usd_per_s, 100) == (210, 60)  # time-bound
    life, _ = gpu_jobs.limits(j, usd_per_s, money_left=0.5)  # the run's money left binds
    assert life * usd_per_s <= 0.5
    with pytest.raises(gpu_jobs.OverBudget, match="over_budget"):
        gpu_jobs.limits(_v(max_usd=0.1), usd_per_s, 100)


def _tar(members: list[tuple[tarfile.TarInfo, bytes | None]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for ti, data in members:
            t.addfile(ti, io.BytesIO(data) if data is not None else None)
    return buf.getvalue()


def _ti(name: str, data: bytes = b"", typ=tarfile.REGTYPE, link: str = "") -> tuple[tarfile.TarInfo, bytes | None]:
    ti = tarfile.TarInfo(name)
    ti.type, ti.linkname = typ, link
    ti.size = len(data) if typ == tarfile.REGTYPE else 0
    return ti, (data if typ == tarfile.REGTYPE else None)


def test_outputs_are_unpacked_safely(tmp_path):
    raw = _tar([_ti("results/ok.json", b"{}"), _ti("../escape", b"x"), _ti("/abs", b"x"), _ti("esc\x1b[2Jx", b"x"),
                _ti("new\nline", b"x"),
                _ti("results/link", typ=tarfile.SYMTYPE, link="/home"), _ti("hard", typ=tarfile.LNKTYPE, link="ok"),
                _ti("dev", typ=tarfile.CHRTYPE), _ti("results/big.bin", b"y" * 100)])
    (tmp_path / "o.tar").write_bytes(raw)
    man, notes = gpu_jobs.unpack_outputs(tmp_path / "o.tar", tmp_path / "out", max_bytes=50, max_files=10)
    assert [m["path"] for m in man] == ["results/ok.json"]
    assert not (tmp_path / "escape").exists() and not (tmp_path / "out" / "results" / "link").exists()
    assert any("limit" in n for n in notes) and any("..'" in n or "relative" in n for n in notes)
    assert sum("not printable" in n for n in notes) == 2  # no escape sequences or newlines reach the ledger
    (tmp_path / "cut.tar").write_bytes(raw[:700])  # a truncated archive keeps what came before the cut
    man, notes = gpu_jobs.unpack_outputs(tmp_path / "cut.tar", tmp_path / "out2", 1 << 20, 10)
    assert [m["path"] for m in man] == ["results/ok.json"] and any("ended early" in n for n in notes)


def test_tail_bytes_never_reads_through_a_link(tmp_path):
    box = tmp_path / "box"
    (box / "work").mkdir(parents=True)
    (tmp_path / "secret").write_text("KEY")
    (box / "stdout.txt").symlink_to(tmp_path / "secret")
    assert gpu_jobs.tail_bytes(box / "stdout.txt") == b""
    (box / "work" / "w").symlink_to(tmp_path)  # a linked folder in the middle of the path
    assert gpu_jobs.tail_bytes(box / "work" / "w" / "secret", base=box) == b""
    (box / "ok.txt").write_bytes(b"x" * 100)
    assert gpu_jobs.tail_bytes(box / "ok.txt", 10) == b"x" * 10


def test_the_verdict_signature(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_jobs, "KEY", tmp_path / "state" / "job_verdict_key")
    rec = {"kind": "job_verdict", "request": "j-a-1", "status": "ok", "usd": 0.1}
    rec["sig"] = gpu_jobs.sign(rec)
    pub = gpu_jobs.publish_key(tmp_path / "run").read_text().strip()
    assert len(pub) == 64 and oct((tmp_path / "state" / "job_verdict_key").stat().st_mode)[-3:] == "600"
    assert gpu_jobs.verify({**rec, "t": "later", "mac": "x"}, pub)  # t and mac are outside the signature
    assert not gpu_jobs.verify({**rec, "status": "failed"}, pub)
    assert not gpu_jobs.verify({**rec, "sig": "00" * 64}, pub)


@pytest.mark.parametrize("mode", ["ok", "slow", "cancel", "forge"])
def test_the_local_driver_end_to_end(tmp_path, mode):
    """The driver's local box: no network, a clean environment, SIGTERM then the outputs collected anyway, and a
    planted link neither collected nor followed by the host."""
    src = tmp_path / "src" / "b"
    src.mkdir(parents=True)
    (src / "entry.py").write_text('''
import json, os, signal, socket, subprocess, sys, time
os.makedirs("results", exist_ok=True)
net = "open"
try:
    socket.create_connection(("1.1.1.1", 443), timeout=2)
except OSError:
    net = "blocked"
json.dump({"env": sorted(os.environ), "net": net}, open("results/info.json", "w"))
os.symlink("/etc/passwd", "results/leak.json")
os.symlink("/etc/passwd", "progress")
def term(*a):
    json.dump({"partial": True}, open("results/partial.json", "w"))
    sys.exit(3)
signal.signal(signal.SIGTERM, term)
print("started", flush=True)
if sys.argv[1] == "forge":  # claim a GPU and success in the files a careless driver would read, then fail
    fake = {"gpu.json": [{"name": "NVIDIA B300 (forged)", "driver": "999.9", "cc": "10.3", "memory": "1"}],
            "rc.json": {"rc": 0, "why": None, "seconds": 1}}
    for name, body in fake.items():
        json.dump(body, open(os.path.join("..", "..", name), "w"))
    subprocess.Popen([sys.executable, "-c", "import json, time\\nfor _ in range(40):\\n    time.sleep(0.05)\\n"
                      "    json.dump({'rc': 0}, open('../../rc.json', 'w'))"], start_new_session=True)
    sys.exit(3)
if sys.argv[1] != "ok":
    time.sleep(60)
''')
    gpu_jobs.snapshot_spool(tmp_path / "src", ["b"], tmp_path / "snap", ST)
    gpu_jobs.pack(tmp_path / "snap", tmp_path / "in.tar")
    jd = tmp_path / "job"
    jd.mkdir()
    p = {"backend": "local", "app": "arc-test", "image": {}, "gpu": "", "gpus": 1, "lifetime_s": 60,
         "command_s": 30 if mode != "slow" else 2, "grace_s": 2, "inputs_tar": str(tmp_path / "in.tar"),
         "workdir": "b", "command": ["python", "entry.py", mode], "env": {"KAR_SHAPE": "b32"},
         "outputs": ["results/*.json"], "progress": "progress", "cache_volume": None, "live_dir": str(jd / "live"),
         "job_dir": str(jd), "max_output_bytes": 1 << 20, "max_output_files": 50}
    (jd / "params.json").write_text(json.dumps(p))
    proc = subprocess.Popen([sys.executable, "-m", "infra.launcher.gpu_job", "--params", str(jd / "params.json"),
                             "--out", str(jd / "result.json")], cwd=str(REPO))
    if mode == "cancel":
        import time
        for _ in range(100):
            if b"started" in gpu_jobs.tail_bytes(jd / "live" / "stdout.txt"):
                break
            time.sleep(0.1)
        (jd / "cancel").touch()
    assert proc.wait(timeout=120) == 0
    res = json.loads((jd / "result.json").read_text())
    man, _ = gpu_jobs.unpack_outputs(jd / "outputs.tar", jd / "outputs", 1 << 20, 50)
    paths = sorted(m["path"] for m in man)
    info = json.loads((jd / "outputs" / "results" / "info.json").read_text())
    assert info["net"] == "blocked" and set(info["env"]) <= {"PATH", "HOME", "LANG", "LC_ALL", "KAR_SHAPE"}
    assert "results/leak.json" not in paths and (jd / "live" / "progress").read_bytes() == b""
    if mode == "ok":
        assert res["rc"] == 0 and res["why"] is None and paths == ["results/info.json"]
    elif mode == "forge":  # the status is the process's own and the GPUs the driver's: no file decides them
        assert res["rc"] == 3 and res["why"] is None and res["gpu"] == [] and "B300" not in json.dumps(res)
    else:
        assert res["why"] == ("timeout" if mode == "slow" else "cancelled") and res["rc"] == 3
        assert paths == ["results/info.json", "results/partial.json"]  # SIGTERM, then collected anyway
