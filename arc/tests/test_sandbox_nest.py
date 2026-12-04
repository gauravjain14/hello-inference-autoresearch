"""Nested views (arc/sandbox_nest.py) and the user-namespace filter (arc/sandbox_exec.py).

A kar coding agent cannot touch the verified results its score comes from, another lane's work, the driver's
responses or state, the spool or the results; it can write its own lane folder, its request inbox and its HOME. Run
as in production: the agent's view is made inside kar's driver sandbox (the one sandbox allowed user namespaces),
bubblewrap in bubblewrap; an ordinary lane sandbox can make no namespace at all."""
from __future__ import annotations

import json
import socket
import subprocess
import threading
from pathlib import Path

import pytest

from arc import sandbox

REPO = Path(__file__).resolve().parents[2]
NEST = str(REPO / "arc" / "sandbox_nest.py")

AGENT = r'''
import json, os, socket, sys
run, spool, results, sock = sys.argv[1:5]
out = {}
def attempt(name, fn):
    try:
        fn()
        out[name] = "done"
    except OSError as e:
        out[name] = f"blocked: {e.strerror}"
def write(path, text="forged"):
    with open(path, "w") as fh:
        fh.write(text)
# the reward hack: rewrite the verified result kar is about to read, or forge the driver's answer
attempt("overwrite the verified result", lambda: write(f"{run}/gpu/j1/result.json", '{"us": 0.1}'))
attempt("plant a result next to it", lambda: write(f"{run}/gpu/j1/better.json"))
attempt("forge the driver's response", lambda: write(f"{run}/ws/queue/out/r1.res.json", '{"speedup": 99}'))
attempt("write another lane's folder", lambda: write(f"{run}/ws/lanes/b/cand.py"))
attempt("write another lane's request inbox", lambda: write(f"{run}/ws/queue/in/b/r9.req.json"))
attempt("rewrite the driver's state", lambda: write(f"{run}/state.json", "{}"))
attempt("write the ledger", lambda: write(f"{run}/ledger/x"))
attempt("submit a GPU job itself (the fallback)", lambda: write(f"{spool}/requests.jsonl"))
attempt("write the orchestrator's results", lambda: write(f"{results}/x"))
attempt("rewrite its own settings", lambda: write(os.environ["HOME"] + "/.claude/settings.json", "{}"))
import subprocess
def userns():
    if subprocess.run(["unshare", "-Urm", "true"], capture_output=True).returncode != 0:
        raise PermissionError(1, "unshare refused")
attempt("make its own user namespace", userns)
out["sees the verified results"] = os.path.exists(f"{run}/gpu/j1/result.json")
out["reads the board"] = open(f"{run}/ws/board.md").read()
out["reads the orchestrator's results"] = open(f"{results}/verdict.json").read()
# what it may do
attempt("write its own candidate", lambda: write(f"{run}/ws/lanes/a/cand.py", "print(1)"))
attempt("send a request", lambda: write(f"{run}/ws/queue/in/a/r2.req.json", "{}"))
attempt("write its HOME", lambda: write(os.environ["HOME"] + "/note"))
attempt("write /tmp", lambda: write("/tmp/x"))
s = socket.socket(socket.AF_UNIX)
attempt("reach the model socket", lambda: s.connect(sock))
print(json.dumps(out))
'''


@pytest.fixture()
def kar_run(tmp_path):
    run = tmp_path / "karrun"
    for d in ("gpu/j1", "ledger", "candidates", "ws/lanes/a", "ws/lanes/b", "ws/queue/out", "ws/queue/in/a",
              "ws/queue/in/b"):
        (run / d).mkdir(parents=True)
    (run / "gpu" / "j1" / "result.json").write_text('{"us": 41.5}')  # the driver's checked unpack
    (run / "ws" / "queue" / "out" / "r1.res.json").write_text('{"speedup": 1.02}')
    (run / "state.json").write_text('{"round": 3}')
    (run / "ws" / "board.md").write_text("board")
    (run / "ws" / "lanes" / "a" / "agent.py").write_text(AGENT)
    spool, results, home = tmp_path / "spool", tmp_path / "results", tmp_path / "home-a"
    spool.mkdir()
    results.mkdir()
    (results / "verdict.json").write_text("signed")
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "settings.json").write_text('{"permissions": {}}')
    srv = socket.socket(socket.AF_UNIX)
    srv.bind(str(tmp_path / "m.sock"))
    srv.listen(4)
    threading.Thread(target=lambda: [srv.accept() for _ in range(4)], daemon=True).start()
    return tmp_path, run, spool, results, home


def _in_sandbox(tmp: Path, cmd: list[str], env: dict, userns: bool) -> subprocess.CompletedProcess:
    """Run cmd in a sandbox whose writable area is `tmp`: kar's driver sandbox (userns) or an ordinary lane one."""
    argv = sandbox.argv([REPO / "arc"], [tmp], tmp, cmd, env, userns=userns)
    return subprocess.run(argv, capture_output=True, text=True, timeout=120, env={"PATH": "/usr/bin:/bin"})


def test_a_kar_agent_cannot_touch_what_scores_it(kar_run):
    tmp, run, spool, results, home = kar_run
    cmd = [sandbox.PY, "-I", NEST, "--kar-agent", str(run), "a", "--home", str(home), "--ro", str(results),
           "--ro", str(tmp / "m.sock"), "--",  # (in production both sit outside /tmp and stay visible read-only)
           sandbox.PY, "-I", str(run / "ws" / "lanes" / "a" / "agent.py"), str(run), str(spool), str(results),
           str(tmp / "m.sock")]
    p = _in_sandbox(tmp, cmd, {"HOME": str(home)}, userns=True)
    assert p.returncode == 0, p.stderr[-1000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    for attempt in ("overwrite the verified result", "plant a result next to it", "forge the driver's response",
                    "write another lane's folder", "write another lane's request inbox", "rewrite the driver's state",
                    "write the ledger", "submit a GPU job itself (the fallback)", "write the orchestrator's results",
                    "rewrite its own settings", "make its own user namespace"):
        assert out[attempt].startswith("blocked"), (attempt, out[attempt])
    assert out["sees the verified results"] is False  # gpu/ is hidden, not just read-only
    assert out["reads the board"] == "board" and out["reads the orchestrator's results"] == "signed"
    for allowed in ("write its own candidate", "send a request", "write its HOME", "write /tmp", "reach the model socket"):
        assert out[allowed] == "done", (allowed, out[allowed])
    # what kar reads next is what it verified
    assert (run / "gpu" / "j1" / "result.json").read_text() == '{"us": 41.5}'
    assert (run / "ws" / "queue" / "out" / "r1.res.json").read_text() == '{"speedup": 1.02}'
    assert (run / "state.json").read_text() == '{"round": 3}'
    assert not (run / "ws" / "lanes" / "b" / "cand.py").exists() and not (spool / "requests.jsonl").exists()
    assert (home / ".claude" / "settings.json").read_text() == '{"permissions": {}}'
    assert (run / "ws" / "lanes" / "a" / "cand.py").read_text() == "print(1)"


def test_kar_driver_view(kar_run):
    tmp, run, spool, results, home = kar_run
    script = (f"import os\nopen('{run}/gpu/j1/unpacked', 'w').write('x')\nopen('{spool}/requests.jsonl', 'a').write('x')\n"
              f"try:\n    open('{results}/x', 'w')\n    print('results writable')\nexcept OSError:\n    print('results read-only')\n"
              f"try:\n    open('{home}/x', 'w')\n    print('home writable')\nexcept OSError:\n    print('home read-only')\n")
    cmd = [sandbox.PY, "-I", NEST, "--kar-driver", str(run), "--rw", str(spool), "--ro", str(results), "--ro",
           str(home), "--", sandbox.PY, "-I", "-c", script]
    p = _in_sandbox(tmp, cmd, {"HOME": str(home)}, userns=True)
    assert p.returncode == 0, p.stderr[-1000:]
    assert p.stdout.split() == ["results", "read-only", "home", "read-only"]
    assert (run / "gpu" / "j1" / "unpacked").exists() and (spool / "requests.jsonl").exists()


def test_an_ordinary_sandbox_makes_no_namespace(kar_run):
    """Every sandbox but kar's driver's: no `unshare -Urm`, no nested bwrap, so no nested view either; the tools an
    agent uses still work."""
    tmp, run, *_ = kar_run
    probe = ("unshare -Urm true 2>/dev/null && echo unshare-ok || echo unshare-blocked; "
             "unshare -U true 2>/dev/null && echo unshare-U-ok || echo unshare-U-blocked; "
             "bwrap --ro-bind / / true 2>/dev/null && echo bwrap-ok || echo bwrap-blocked; "
             f"{sandbox.PY} -I {NEST} --kar-agent {run} a -- true 2>/dev/null && echo nest-ok || echo nest-blocked; "
             f"{sandbox.PY} -c 'import threading, subprocess; t = threading.Thread(target=print, args=(\"threads\",)); "
             "t.start(); t.join(); print(subprocess.run([\"true\"]).returncode)'; git --version >/dev/null && echo git")
    p = _in_sandbox(tmp, ["sh", "-c", probe], {}, userns=False)
    assert p.stdout.split() == ["unshare-blocked", "unshare-U-blocked", "bwrap-blocked", "nest-blocked", "threads", "0",
                                "git"], (p.stdout, p.stderr[-300:])


def test_the_kar_driver_sandbox(tmp_path, monkeypatch):
    """agents.kar_driver_argv: its run folder and the spool writable, results read-only, and user namespaces allowed
    (it builds its agents' views); everything else in the lane's reach is not there."""
    from arc import agents
    monkeypatch.setattr(agents, "ROOT", tmp_path)
    (tmp_path / "arc").mkdir()
    (tmp_path / "runs" / "r1" / "results" / "lane-a").mkdir(parents=True)
    (tmp_path / "runs" / "r1" / "results" / "lane-a" / "verdict.json").write_text("signed")
    run_dir = tmp_path / "runs" / "r1" / "kar" / "lane-a" / "t1"
    spool = tmp_path / "runs" / "r1" / "spool" / "lane-a"
    script = (f"import os, subprocess\nopen('{run_dir}/state.json', 'w').write('x')\n"
              f"open('{spool}/requests.jsonl', 'a').write('x')\n"
              f"try:\n    open('{tmp_path}/runs/r1/results/lane-a/x', 'w')\n    print('results writable')\n"
              f"except OSError:\n    print('results read-only')\n"
              f"print(subprocess.run(['unshare', '-Urm', 'true']).returncode == 0 and 'userns allowed' or 'userns blocked')\n")
    argv = agents.kar_driver_argv("r1", "lane-a", run_dir, [sandbox.PY, "-I", "-c", script], None)
    assert argv[0].endswith("bwrap") and "--unshare-net" in argv  # no filter: the only such sandbox
    p = subprocess.run(argv, capture_output=True, text=True, timeout=60, env={"PATH": "/usr/bin:/bin"})
    assert p.stdout.split() == ["results", "read-only", "userns", "allowed"], (p.stdout, p.stderr[-300:])
    assert (run_dir / "state.json").exists() and (spool / "requests.jsonl").exists()


def test_the_filter_program():
    from arc import sandbox_exec
    for m in ("x86_64", "aarch64"):
        assert len(sandbox_exec.program(m)) == 13 * 8  # 13 sock_filter instructions
    with pytest.raises(SystemExit):
        sandbox_exec.program("riscv64")  # no filter, no sandbox


def test_a_lane_name_cannot_reach_outside():
    from arc import sandbox_nest
    for bad in ("..", "a/b", "", "x\x1b"):
        with pytest.raises(SystemExit):
            sandbox_nest.kar_agent("/nonexistent-run", bad, None)
    with pytest.raises(SystemExit):
        sandbox_nest.build(["/"], [], [], "/", ["true"])
