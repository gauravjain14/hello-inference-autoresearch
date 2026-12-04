"""The shared GPU lease log survives a write cut short (2026-12-03 15:52: the disk filled, the log ended in
'{"op": "acquire", "id": "ba1cb' with no newline, and every reader on the machine raised, so no agent could take a GPU).

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_gpu_lease_log.py
"""
from __future__ import annotations

import fcntl
import json
import threading

from arc import gpu_lease, spend

GOOD = json.dumps({"op": "release", "id": "a", "t": "x"})


def test_a_line_cut_short_is_not_a_record_and_stops_no_reader():
    assert gpu_lease.parse(GOOD + "\n" + '{"op": "acquire", "id": "ba1cb') == [json.loads(GOOD)]
    assert gpu_lease.parse('{"op": "acq\n' + GOOD + "\n") == [json.loads(GOOD)]


def test_the_next_writer_starts_a_line_of_its_own(tmp_path, monkeypatch):
    log = tmp_path / "gpu_leases.jsonl"
    log.write_text(GOOD + "\n" + '{"op": "acquire", "id": "ba1cb')
    monkeypatch.setattr(gpu_lease, "LOG", log)
    gpu_lease.release("b")
    assert [r["id"] for r in gpu_lease.parse(log.read_text())] == ["a", "b"] and log.read_text().endswith("\n")


def test_spend_reads_the_lease_log_under_its_lock(tmp_path, monkeypatch):
    """The spend check waits for a writer holding the lock: a line being appended is never read half-written."""
    log = tmp_path / "gpu_leases.jsonl"
    log.write_text(json.dumps({"op": "acquire", "id": "a", "gpus": 1, "label": "run-x-1", "pid": 1,
                               "t": "2026-12-03T15:00:00-0800"}) + "\n")
    monkeypatch.setattr(spend, "LEASE_LOG", log)
    fh = open(log, "a")
    fcntl.flock(fh, fcntl.LOCK_EX)
    fh.write('{"op": "release", "id": "a", "t": "2026')
    fh.flush()
    got = []
    t = threading.Thread(target=lambda: got.append(spend.lease_rows("run-x-")))
    t.start()
    t.join(0.5)
    assert t.is_alive() and not got
    fh.write('-12-03T15:01:00-0800"}\n')
    fh.flush()
    fcntl.flock(fh, fcntl.LOCK_UN)
    fh.close()
    t.join(5)
    assert got and got[0][0]["end"] is not None


def test_a_waiter_takes_freed_gpus_at_once_not_after_its_poll(tmp_path, monkeypatch):
    """Wake on change: a want waiting on a full cap acquires within a second or two of a release, though it polls every
    30 s (before: up to poll_s of idle GPUs per release, the capacity attribution's quiet period)."""
    import time
    log = tmp_path / "gpu_leases.jsonl"
    log.write_text("")
    monkeypatch.setattr(gpu_lease, "LOG", log)
    monkeypatch.setattr(gpu_lease, "cap", lambda: 1)
    got = {}
    with gpu_lease.gpu_lease(1, "lane-first", poll_s=0.1):
        def second():
            with gpu_lease.gpu_lease(1, "lane-second", poll_s=30.0):
                got["t"] = time.time()
        th = threading.Thread(target=second, daemon=True)
        th.start()
        time.sleep(1.0)  # the second wants and waits behind the first
        released = time.time()
    th.join(timeout=10)
    assert "t" in got and got["t"] - released < 3.0


def test_wait_for_change_returns_on_a_write_and_times_out_without_one(tmp_path, monkeypatch):
    import time
    log = tmp_path / "gpu_leases.jsonl"
    log.write_text("")
    monkeypatch.setattr(gpu_lease, "LOG", log)
    t0 = time.time()
    assert gpu_lease.wait_for_change(0.3, 0.05) is False and time.time() - t0 >= 0.3
    threading.Timer(0.2, lambda: gpu_lease.release("x")).start()
    t0 = time.time()
    assert gpu_lease.wait_for_change(5.0, 0.05) is True and time.time() - t0 < 2.0
