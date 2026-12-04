"""The shared guard (arc.remote_end.guarded) in a real launcher process: a stand-in app, a real lease log and a pretend
Modal. The lease is freed only after Modal shows the app stopped, however the block ends and whatever signals arrive."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
INT, TERM, HUP = signal.SIGINT, signal.SIGTERM, signal.SIGHUP
MODAL = """#!{py}
import json, sys
from pathlib import Path
s = json.loads(Path({state!r}).read_text())
if sys.argv[1] == "container":
    print("[]")
elif sys.argv[2] == "stop":
    if not s.get("ignore_stop"):
        s["state"] = "stopped"
        Path({state!r}).write_text(json.dumps(s))
else:
    print(json.dumps([{{"app_id": "ap-1", "description": "arc-run-r-agentx", "state": s["state"],
                        "tasks": "0" if s["state"] == "stopped" else "1"}},
                      {{"app_id": "ap-2", "description": "other", "state": "ephemeral", "tasks": "1"}}]))
"""
LAUNCHER = """
import contextlib, os, signal, sys, time
{pre}
sys.path.insert(0, {repo!r})
from pathlib import Path
from arc import ledger, remote_end, gpu_lease
ledger.ROOT = Path({home!r}); gpu_lease.LOG = Path({home!r}) / "leases.jsonl"
gpu_lease.OPERATOR = Path({home!r}) / "none.json"
remote_end.MODAL, remote_end.POLL_S, remote_end.STOP_AFTER_S = {modal!r}, 0.05, 0
class App:
    name = "arc-run-r-agentx"
    @contextlib.contextmanager
    def run(self):
        try:
            yield type("Running", (), {{"app_id": "ap-1"}})
        except KeyboardInterrupt:
            print("app interrupted", flush=True)  # Modal closes the app and does not raise it on
{tweak}
try:
    with remote_end.guarded(gpu_lease.gpu_lease(1, "lab"), App(), label="lab", run="r") as running:
        print("held", flush=True)
        time.sleep({job_s!r})
        print("work done", flush=True)
    print("normal end", flush=True)
except KeyboardInterrupt:
    print("interrupted", flush=True)
finally:
    print("free" if gpu_lease.in_use() == 0 else "COUNTED", flush=True)
"""


@pytest.fixture
def home(tmp_path):
    state = tmp_path / "modal.json"
    state.write_text(json.dumps({"state": "stopped"}))
    exe = tmp_path / "modal"
    exe.write_text(MODAL.format(py=sys.executable, state=str(state)))
    exe.chmod(0o755)
    return tmp_path


def _set(home, **kw):
    (home / "modal.json").write_text(json.dumps({"state": "stopped", **kw}))


def _held(home):
    from arc import gpu_lease
    log = home / "leases.jsonl"
    if not log.exists():
        return 0
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    return sum(v["gpus"] for v in gpu_lease._active(rows).values())


def _start(home, job_s=30, pre="", tweak=""):
    code = LAUNCHER.format(repo=str(REPO), home=str(home), modal=str(home / "modal"), job_s=job_s, pre=pre, tweak=tweak)
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert p.stdout.readline() == "held\n"
    return p


def _send(p, *waves, every=0.05):
    for wave in waves:
        p.send_signal(signal.SIGSTOP)
        for s in wave:
            p.send_signal(s)
        p.send_signal(signal.SIGCONT)
        time.sleep(every)


def _end(p):
    return " ".join(p.communicate(timeout=60)[0].split()), p.returncode


def _held_until_stopped(home, p, s=1.2):
    """The lease stays counted while Modal lists the app running; then Modal shows it stopped."""
    time.sleep(s)
    assert p.poll() is None and _held(home) == 1, "the lease was freed while the app ran"
    _set(home)


def test_a_normal_end_asks_modal_and_frees_the_lease(home):
    assert _end(_start(home, job_s=0.2)) == ("work done normal end free", 0)


def test_a_normal_end_while_the_app_runs_waits_and_stops_it_by_id(home):
    _set(home, state="ephemeral", ignore_stop=True)
    p = _start(home, job_s=0.2)
    _held_until_stopped(home, p)
    assert _end(p) == ("work done normal end free", 0)


TOGETHER = {"TERM": (TERM,), "INT": (INT,), "HUP": (HUP,), "TERM+INT": (TERM, INT), "INT+HUP": (INT, HUP),
            "all": (INT, TERM, HUP), "INT+INT": (INT, INT)}


@pytest.mark.parametrize("name", TOGETHER)
def test_signals_during_the_job_stop_it_and_the_lease_waits_for_modal(home, name):
    _set(home, state="ephemeral", ignore_stop=True)
    p = _start(home)
    _send(p, TOGETHER[name], *[(INT, TERM, HUP)] * 5)
    _held_until_stopped(home, p)
    assert _end(p)[0] == "app interrupted interrupted free"


@pytest.mark.parametrize("name", TOGETHER)
def test_a_first_signal_during_the_check_after_a_normal_end_is_obeyed_after_it(home, name):
    _set(home, state="ephemeral", ignore_stop=True)
    p = _start(home, job_s=0.2)
    assert p.stdout.readline() == "work done\n"
    time.sleep(0.2)
    _send(p, TOGETHER[name])
    _held_until_stopped(home, p)
    assert _end(p)[0] in ("interrupted free", "app interrupted interrupted free")


def test_a_storm_of_signals_during_the_check(home):
    _set(home, state="ephemeral", ignore_stop=True)
    p = _start(home, job_s=0.2)
    assert p.stdout.readline() == "work done\n"
    _send(p, *[(INT, TERM, HUP)] * 100, every=0.01)
    _held_until_stopped(home, p, s=0.3)
    # under load the first signal can land after "work done" is printed but before the block ends: then it is raised in
    # the job, as it should be. Either way the lease waited for Modal.
    assert _end(p)[0] in ("interrupted free", "app interrupted interrupted free")


def test_a_launcher_killed_outright_leaves_the_lease_with_its_keeper(home):
    _set(home, state="ephemeral", ignore_stop=True)
    code = LAUNCHER.format(repo=str(REPO), home=str(home), modal=str(home / "modal"), job_s=30, pre="", tweak="")
    p = subprocess.Popen([sys.executable, "-c", code],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    assert p.stdout.readline() == "held\n"
    os.killpg(p.pid, signal.SIGKILL)
    p.wait()
    time.sleep(1.0)
    assert _held(home) == 1
    _set(home)
    end = time.time() + 15
    while time.time() < end and _held(home):
        time.sleep(0.1)
    assert _held(home) == 0


def test_an_old_copy_of_the_lease_module_is_refused_before_any_gpu_is_taken(home):
    code = LAUNCHER.format(repo=str(REPO), home=str(home), modal=str(home / "modal"), job_s=0.1, pre="",
                           tweak="del gpu_lease.GUARD_VERSION")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    log = home / "leases.jsonl"
    assert out.returncode != 0 and "old copy" in out.stderr, out.stderr[-500:]
    assert not log.exists() or '"acquire"' not in log.read_text()


def test_sigint_ignored_by_a_background_shell_is_still_obeyed(home):
    p = _start(home, pre="import signal; signal.signal(signal.SIGINT, signal.SIG_IGN)")
    _send(p, (INT,))
    assert _end(p)[0] == "app interrupted interrupted free"


def test_sighup_under_nohup_is_left_alone(home):
    p = _start(home, job_s=1.0, pre="import signal; signal.signal(signal.SIGHUP, signal.SIG_IGN)")
    _send(p, (HUP,))
    assert _end(p) == ("work done normal end free", 0)


def test_the_record_names_the_app_and_two_clear_looks(home):
    assert _end(_start(home, job_s=0.1))[1] == 0
    rec, = (home / "runs" / "r" / "jobs").glob("lab-*/result.apps.jsonl")
    events = [json.loads(x)["event"] for x in rec.read_text().splitlines()]
    assert events == ["starting", "started", "closed"]
    assert json.loads(rec.read_text().splitlines()[1])["app_id"] == "ap-1"


def test_a_signal_after_the_lease_is_taken_and_before_the_job_starts_stops_it_starting(home):
    """Lane S's case: keep() is slowed, and the signal comes during it."""
    tweak = ("_keep = remote_end.keep\n"
             "def keep(*a, **k):\n    print('keeping', flush=True); time.sleep(1.5); return _keep(*a, **k)\n"
             "remote_end.keep = keep")
    code = LAUNCHER.format(repo=str(REPO), home=str(home), modal=str(home / "modal"), job_s=30, pre="", tweak=tweak)
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert p.stdout.readline() == "keeping\n"
    _send(p, (TERM,))
    out, rc = _end(p)
    assert out == "interrupted free" and rc == 0, out  # "held" never printed: the job never started


@pytest.mark.parametrize("name", [None, "", "  ", 5])
def test_an_app_without_a_name_is_refused_before_any_gpu_is_taken(home, name):
    tweak = f"App.name = {name!r}"
    code = LAUNCHER.format(repo=str(REPO), home=str(home), modal=str(home / "modal"), job_s=0.1, pre="", tweak=tweak)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert out.returncode != 0 and "has no name" in out.stderr
    log = home / "leases.jsonl"
    assert not log.exists() or '"acquire"' not in log.read_text()
