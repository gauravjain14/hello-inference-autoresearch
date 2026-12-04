"""A load that never ends: the job gives up early and says where every rank was (proof B on 2026-12-03 held 4 GPUs for 43
minutes and left an empty log)."""
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _worker():
    spec = importlib.util.spec_from_file_location("rw_load", ROOT / "infra" / "launcher" / "resin_worker.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


STUCK = """
import json, sys, time
sys.path.insert(0, {here!r})
import importlib.util
s = importlib.util.spec_from_file_location("rw", {worker!r}); W = importlib.util.module_from_spec(s); s.loader.exec_module(W)
d, rank = sys.argv[1], int(sys.argv[2])
w = W.LoadWatch(d, rank, every_s=0.3)
if rank == 0:
    W.status(d + "/status.json", state="loading")
w.stage("importing")
w.stage("loading the model")
def reading_the_lookup_tables():
    time.sleep(60)
def waiting_for_rank_0():
    time.sleep(60)
(reading_the_lookup_tables if rank == 0 else waiting_for_rank_0)()
"""


def test_a_stuck_load_ends_early_and_says_where_every_rank_was(tmp_path, monkeypatch):
    from infra.launcher import resin_app as R
    src = tmp_path / "stuck.py"
    src.write_text(STUCK.format(here=str(ROOT), worker=str(ROOT / "infra" / "launcher" / "resin_worker.py")))
    procs = [subprocess.Popen([sys.executable, str(src), str(tmp_path), str(r)], stdout=subprocess.DEVNULL) for r in range(2)]
    try:
        t = time.time()
        state = R._wait_state(procs[0], str(tmp_path / "status.json"), time.time() + 50, load_limit_s=3.0)
        took = time.time() - t
        assert state["state"] == "loading" and state["load_stalled"] >= 3 and took < 15
        out = R.load_report(str(tmp_path))
    finally:
        for p in procs:
            p.kill()
            p.wait()
    assert sorted(out) == ["rank0", "rank1"]
    assert [s for s, _ in out["rank0"]["stages"]] == ["importing", "loading the model"]
    assert "reading_the_lookup_tables" in out["rank0"]["stack"] and "waiting_for_rank_0" in out["rank1"]["stack"]


def test_a_load_that_is_only_slow_is_not_cut(tmp_path):
    from infra.launcher import resin_app as R
    s = tmp_path / "status.json"
    p = subprocess.Popen([sys.executable, "-c", f"""
import json, time
open({str(s)!r}, 'w').write(json.dumps({{'state': 'loading'}})); time.sleep(1.0)
open({str(s)!r}, 'w').write(json.dumps({{'state': 'capturing'}})); time.sleep(3.0)
open({str(s)!r}, 'w').write(json.dumps({{'state': 'serving', 'ready_s': 4}})); time.sleep(30)"""])
    try:  # loading for 1 s of a 2 s limit, then 3 s of capturing: only the loading counts
        state = R._wait_state(p, str(s), time.time() + 20, load_limit_s=2.5)
    finally:
        p.kill()
        p.wait()
    assert state["state"] == "serving" and "load_stalled" not in state


def test_without_a_limit_nothing_changes(tmp_path):
    from infra.launcher import resin_app as R
    s = tmp_path / "status.json"
    s.write_text(json.dumps({"state": "loading"}))
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        t = time.time()
        state = R._wait_state(p, str(s), time.time() + 3)
        assert state == {"state": "loading"} and time.time() - t >= 2.5
    finally:
        p.kill()
        p.wait()


def test_the_limit_is_above_every_load_ever_seen_and_only_for_deepseek():
    from infra.launcher import resin_app as R
    assert set(R.LOAD_LIMIT_S) == {"deepseek_v41"}
    assert 2 * 542 <= R.LOAD_LIMIT_S["deepseek_v41"] <= 1800  # 542 s is the slowest load in our logs


def test_the_watch_cannot_fail_a_start(tmp_path, capsys):
    W = _worker()
    w = W.LoadWatch(str(tmp_path / "missing"), 3)
    w.stage("importing")
    w.done()
    assert "rank 3: importing" in capsys.readouterr().out


def test_a_worker_that_finished_loading_writes_no_more_stacks(tmp_path):
    W = _worker()
    w = W.LoadWatch(str(tmp_path), 0, every_s=0.2)
    w.stage("loading the model")
    time.sleep(0.5)
    w.done()
    size = (tmp_path / "load_rank0.stack").stat().st_size
    time.sleep(0.5)
    assert size > 0 and (tmp_path / "load_rank0.stack").stat().st_size == size


@pytest.mark.parametrize("stage", ["importing", "joining the other GPUs", "making the GPU groups", "loading the model", "capturing graphs"])
def test_the_worker_names_every_stage_of_its_load(stage):
    assert f'watch.stage("{stage}")' in (ROOT / "infra" / "launcher" / "resin_worker.py").read_text()


def test_the_read_check_counts_what_it_read(tmp_path):
    from infra.launcher import resin_app as R
    for i, n in enumerate((4096 * 8, 4096 * 3)):
        (tmp_path / f"m-{i}.safetensors").write_bytes(b"x" * n)
    out = R._read_speed(str(tmp_path), 1.0, threads=2, piece=4096)
    assert out["files"] == 2 and out["read_gb"] == 0.0 and out["seconds"] >= 0 and "error" not in out
    assert "error" in R._read_speed(str(tmp_path / "none"), 1.0)


def test_the_check_hands_its_extra_parts_to_the_container(monkeypatch):
    """job_check sends p["check"] on; without it the call is what it always was."""
    import contextlib
    from types import SimpleNamespace
    from infra.launcher import job, resin_app
    seen = []
    monkeypatch.setattr(job, "_env", lambda *a, **k: None)
    monkeypatch.setattr(job, "_model_meta", lambda *a, **k: {"resin": {"family": "deepseek_v41"}})
    from arc.tests.test_detached import Spawned, quiet_apps
    monkeypatch.setattr(job, "recorded", lambda app, rec: contextlib.nullcontext(SimpleNamespace(app_id="ap-x")))
    monkeypatch.setattr(resin_app, "check", SimpleNamespace(spawn=lambda *a, **k: Spawned(seen.append((a, k)) or {})))
    quiet_apps(monkeypatch)
    spec = SimpleNamespace()
    job.job_check("r", spec, {"which": "resin"})
    job.job_check("r", spec, {"which": "resin", "check": {"flags": {"A": "1"}, "read_gb": 1}})
    assert seen == [(("deepseek_v41",), {}), (("deepseek_v41",), {"flags": {"A": "1"}, "read_gb": 1})]


def test_the_stacks_the_stages_and_the_memory_go_to_the_jobs_own_output(tmp_path, capsys, monkeypatch):
    """A killed container loses its files: what it printed stays."""
    from infra.launcher import resin_app as R
    monkeypatch.setattr(R, "LOAD_TELL_S", 0.5)
    src = tmp_path / "stuck.py"
    src.write_text(STUCK.format(here=str(ROOT), worker=str(ROOT / "infra" / "launcher" / "resin_worker.py")))
    procs = [subprocess.Popen([sys.executable, str(src), str(tmp_path), str(r)], stdout=subprocess.DEVNULL) for r in range(2)]
    try:
        R._wait_state(procs[0], str(tmp_path / "status.json"), time.time() + 50, load_limit_s=6.0)
    finally:
        for p in procs:
            p.kill()
            p.wait()
    out = capsys.readouterr().out
    before = out.split("giving up")[0]
    assert before.count("[load] rank0: loading the model since") >= 2  # while it waits, not only at the end
    assert "reading_the_lookup_tables" in out and "waiting_for_rank_0" in out and "memory GB" in out
    assert "read None GB" not in out  # this machine counts reads


def test_a_report_that_fails_never_ends_the_wait(tmp_path, capsys, monkeypatch):
    from infra.launcher import resin_app as R
    monkeypatch.setattr(R, "load_report", lambda d: 1 / 0)
    R.print_load(str(tmp_path), 5.0)
    assert "report failed: ZeroDivisionError" in capsys.readouterr().out
    assert R._read_gb(None) is None and R._read_gb(999999999) is None and isinstance(R._memory_gb(), dict)


def test_a_rank_with_many_reader_threads_still_shows_its_main_thread(tmp_path, capsys):
    """The stack lists the main thread last; the 16 readers of the lookup tables come before it."""
    from infra.launcher import resin_app as R
    threads = "".join(f"Thread 0x{i:04x} (most recent call first):\n" + "".join(f'  File "r.py", line {j} in reading\n' for j in range(9)) for i in range(40))
    (tmp_path / "load_rank0.json").write_text(json.dumps({"rank": 0, "stage": "loading the model", "at_s": 1, "pid": 1}) + "\n")
    (tmp_path / "load_rank0.stack").write_text("Timeout (0:02:00)!\n" + threads + "Timeout (0:02:00)!\n" + threads
                                                + 'Thread 0x9999 (most recent call first):\n  File "m.py", line 1 in the_main_thread\n')
    R.print_load(str(tmp_path), 240.0)
    assert "the_main_thread" in capsys.readouterr().out
    assert "the_main_thread" in R.load_report(str(tmp_path))["rank0"]["stack"]


CHURN = """
import importlib, os, sys, tempfile, threading, time
import importlib.util
s = importlib.util.spec_from_file_location("rw", {worker!r}); W = importlib.util.module_from_spec(s); s.loader.exec_module(W)
d, every, seconds = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
w = W.LoadWatch(d, 0, every_s=every)
mods = tempfile.mkdtemp(dir=d); sys.path.insert(0, mods); stop = time.time() + seconds
def rec(n): return 0 if n == 0 else 1 + rec(n - 1)
def gen():
    for i in range(50):
        try: raise ValueError(i)
        except ValueError: yield i
def churn(k):
    i = 0
    while time.time() < stop:
        rec(200); sum(gen())
        if k == 0:
            name = "m%d_%d" % (os.getpid(), i)
            open(os.path.join(mods, name + ".py"), "w").write("X = [y for y in range(50)]\\n"); importlib.import_module(name)
        i += 1
ts = [threading.Thread(target=churn, args=(k,)) for k in range(6)]; [t.start() for t in ts]; [t.join() for t in ts]
w.done()
print("samples", open(os.path.join(d, "load_rank0.stack")).read().count("Timeout ("))
"""


def test_sampling_survives_threads_that_keep_changing_their_frames(tmp_path):
    """The old method (faulthandler.dump_traceback_later every 1 ms) crashed this load 7 of 7 times on 2026-12-03; sampled
    under the GIL it runs to the end."""
    src = tmp_path / "churn.py"
    src.write_text(CHURN.format(worker=str(ROOT / "infra" / "launcher" / "resin_worker.py")))
    p = subprocess.run([sys.executable, str(src), str(tmp_path), "0.001", "5"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    assert int(p.stdout.split()[-1]) > 10


def test_the_load_watch_never_reads_frames_without_the_gil():
    src = (ROOT / "infra" / "launcher" / "resin_worker.py").read_text()
    watch = src[src.index("class LoadWatch:"):src.index("\nclass ", src.index("class LoadWatch:") + 1)]
    assert "dump_traceback_later(" not in watch.replace("faulthandler.dump_traceback_later, whose", "")
    assert "sys._current_frames()" in watch


def test_a_rank_that_segfaults_leaves_the_call_that_crashed(tmp_path):
    """The proof C start died with exit code -11 and no stack (2026-12-03)."""
    src = tmp_path / "boom.py"
    src.write_text(f"""
import ctypes, importlib.util
s = importlib.util.spec_from_file_location("rw", {str(ROOT / "infra" / "launcher" / "resin_worker.py")!r})
W = importlib.util.module_from_spec(s); s.loader.exec_module(W)
W.trace_crashes()
def the_call_that_crashes():
    ctypes.string_at(0)
the_call_that_crashes()
""")
    p = subprocess.run([sys.executable, str(src)], capture_output=True, text=True, timeout=60)
    assert p.returncode == -11 and "Segmentation fault" in p.stderr and "the_call_that_crashes" in p.stderr


def test_the_worker_turns_crash_traces_on_before_it_imports_the_engine():
    text = (ROOT / "infra" / "launcher" / "resin_worker.py").read_text()
    body = text[text.index("def run_rank"):]
    assert body.index("trace_crashes()") < body.index("import torch")


def test_a_failed_start_keeps_where_every_rank_was_even_when_there_is_a_result(tmp_path):
    """Proof C: the worker wrote an error result, so the ranks' saved stacks were not collected."""
    src = (ROOT / "infra" / "launcher" / "resin_app.py").read_text()
    block = src[src.index("report.update(json.loads(Path(fleet.cfgs[0][\"result\"]).read_text()))"):]
    block = block[:block.index("measured, ready_s")]
    assert 'if report.get("error")' in block and 'report["load"] = load_report' in block
    assert block.index("except (OSError") < block.index('if report.get("error")')  # for a missing result and for an error result


def test_a_start_prints_where_it_is_while_it_captures_graphs_too(tmp_path, capsys, monkeypatch):
    from infra.launcher import resin_app as R
    monkeypatch.setattr(R, "LOAD_TELL_S", 0.4)
    s = tmp_path / "status.json"
    s.write_text(json.dumps({"state": "capturing"}))
    (tmp_path / "load_rank0.json").write_text(json.dumps({"rank": 0, "stage": "capturing graphs", "at_s": 385, "pid": 1}) + "\n")
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        state = R._wait_state(p, str(s), time.time() + 4, load_limit_s=2.0)
    finally:
        p.kill()
        p.wait()
    out = capsys.readouterr().out
    assert "rank0: capturing graphs since 385 s" in out and state == {"state": "capturing"}  # capturing has no limit of its own
