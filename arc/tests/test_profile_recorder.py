"""The profile recorder keeps every window it finished and never waits on a stalled rank twice (2026-12-04, DeepSeek T-1A:
its eager sites window did not stop on every rank, the later windows never started on them, and the recordings, all kept
for the end, were lost when the job reached its timeout).

The real recorder runs on a thread with a stand-in profiler (no GPU); other ranks are played by writing their files."""
import gzip
import importlib.util
import json
import threading
import time
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "infra" / "launcher" / "profile_recorder.py"


@pytest.fixture
def R(monkeypatch):
    spec = importlib.util.spec_from_file_location("profile_recorder_real", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, value in (("START_S", 1.0), ("STOP_S", 2.0), ("STALL_DUMP_S", 0.3), ("CONVERT_S", 30.0)):
        monkeypatch.setattr(mod, name, value)
    return mod


class Event:
    def __init__(self, name, start, dur, corr):
        self._n, self._s, self._d, self._c = name, start, dur, corr

    def device_type(self):
        return "DeviceType.CUDA"

    def name(self):
        return self._n

    def correlation_id(self):
        return self._c

    def start_ns(self):
        return self._s

    def duration_ns(self):
        return self._d

    def device_resource_id(self):
        return 7


class Profiler:
    """start/stop; its events as the torch profiler's kineto results. stop() waits on `hold` when one is given."""

    def __init__(self, hold: threading.Event | None = None):
        self.hold = hold
        self.profiler = type("K", (), {"kineto_results": type("E", (), {"events": lambda _: [
            Event("gemm", 2000, 50, 1), Event("norm", 1000, 20, 1)]})()})()

    def start(self):
        pass

    def stop(self):
        if self.hold is not None:
            self.hold.wait(10)


def test_each_window_is_written_on_its_rank_as_soon_as_it_stops(tmp_path, R):
    folder = str(tmp_path)
    R.start(folder, 0, profiler=lambda eager: Profiler())
    first = R.window(folder, 0, 1, lambda: {"steps": 2}, {"what": "decode"})
    # written before the window returned, long before the end's convert
    rec = json.loads(gzip.decompress((tmp_path / "prof_0_rank0.json.gz").read_bytes()))
    assert first["all_started"] and first["all_stopped"] and "stalled" not in first
    assert [rec["names"][k[2]] for k in rec["kernels"]] == ["norm", "gemm"]  # in time order
    assert (tmp_path / "converted_0_rank0").exists() is False and (tmp_path / "converted_0_0").exists()
    assert not (tmp_path / "stall_0_rank0.txt").exists()  # nothing stalled: no dump left behind
    R.window(folder, 1, 1, lambda: {"steps": 2}, {"what": "decode"})
    assert (tmp_path / "prof_1_rank0.json.gz").exists()
    assert R.convert(folder, 2, 1) == []
    trail = (tmp_path / "crash_rank0.txt").read_text()
    assert "recorder: window 1 written" in trail


def test_a_rank_that_does_not_stop_is_recorded_and_not_waited_for_again(tmp_path, R):
    folder = str(tmp_path)
    R.start(folder, 0, profiler=lambda eager: Profiler())
    # rank 1 starts window 0 and never stops it: its trail and the stacks its faulthandler dumped are what it left
    threading.Thread(target=lambda: (time.sleep(0.05), (tmp_path / "ready_0_1").touch()), daemon=True).start()
    (tmp_path / "crash_rank1.txt").write_text("13:09:16 follower: recorder starting\n13:09:17 recorder: window 0 stopping\n")
    (tmp_path / "stall_0_rank1.txt").write_text('Thread 0x1 (most recent call first):\n  File "nccl.py", line 9 in wait\n')
    t = time.time()
    first = R.window(folder, 0, 2, lambda: {"steps": 3}, {"what": "sites", "eager": True})
    assert time.time() - t < R.STOP_S + 1.5
    assert first["all_started"] and not first["all_stopped"]
    stall = first["stalled"]["1"]
    assert stall["phase"] == "stop" and stall["window"] == 0
    assert stall["last_lines"][-1].endswith("recorder: window 0 stopping")
    assert any("nccl.py" in line for line in stall["stacks"])
    assert R.stalled(folder)[1]["phase"] == "stop"
    # the next window: rank 1 is not waited for, the steps still run on the others, and the record names it again
    ran = []
    t = time.time()
    second = R.window(folder, 1, 2, lambda: ran.append(1) or {"steps": 2}, {"what": "decode"})
    assert time.time() - t < 1.0 and ran == [1]
    assert not second["all_started"] and "1" in second["stalled"] and "0" not in second["stalled"]
    assert (tmp_path / "prof_1_rank0.json.gz").exists()
    # the end's collection does not wait CONVERT_S for the stalled rank
    t = time.time()
    missing = R.convert(folder, 2, 2)
    assert time.time() - t < 2.0
    assert sorted(Path(p).name for p in missing) == ["converted_0_1", "converted_1_1"]


def test_a_rank_that_never_starts_is_recorded_with_its_last_lines(tmp_path, R):
    folder = str(tmp_path)
    R.start(folder, 0, profiler=lambda eager: Profiler())
    (tmp_path / "crash_rank1.txt").write_text("13:09:16 follower: recorder starting\n")
    rec = R.window(folder, 0, 2, lambda: {"steps": 1}, {"what": "decode"})
    assert not rec["all_started"] and rec["stalled"]["1"] == {
        "window": 0, "phase": "start", "last_lines": ["13:09:16 follower: recorder starting"]}
    assert (tmp_path / "prof_0_rank0.json.gz").exists()  # the rank that started is recorded all the same
    R.convert(folder, 1, 2)


def test_a_rank_stuck_stopping_dumps_its_threads_stacks(tmp_path, R):
    folder = str(tmp_path)
    hold = threading.Event()
    R.start(folder, 0, profiler=lambda eager: Profiler(hold))
    threading.Thread(target=lambda: (time.sleep(R.STALL_DUMP_S * 3), hold.set()), daemon=True).start()
    rec = R.window(folder, 0, 1, lambda: {"steps": 1}, {"what": "decode"})
    assert rec["all_stopped"]  # it got unstuck before STOP_S: the window is whole
    dump = (tmp_path / "stall_0_rank0.txt").read_text()
    assert "profile-recorder" in dump or "File" in dump  # faulthandler wrote the threads' stacks while it was stuck
    assert (tmp_path / "prof_0_rank0.json.gz").exists()
    R.convert(folder, 1, 1)


def test_the_app_says_where_a_stalled_rank_stopped():
    import sys

    text = (Path(__file__).resolve().parents[2] / "infra" / "launcher" / "resin_app.py").read_text()
    start, end = text.index("def _missing("), text.index("def profile_analysis(")
    ns: dict = {"Path": Path, "sys": sys}
    exec(text[start:end], ns)
    meta = {"stalled": {"1": {"window": 1, "phase": "stop", "last_lines": ["05:09 recorder: window 1 stopping"],
                              "stacks": ['File "nccl.py", line 9 in wait']}}}
    said = ns["_missing"]("/nonexistent", 2, 1, "prof", meta)
    assert said.startswith("stalled at window 1's stop") and "nccl.py" in said
    assert ns["_missing"]("/nonexistent", 2, 0, "prof", meta) == "no file"
