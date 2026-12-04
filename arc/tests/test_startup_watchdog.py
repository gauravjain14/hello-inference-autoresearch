"""The startup watchdog (infra/launcher/detached.Watchdog): a job whose function never begins (a container that fails
at import, restarted by Modal) is stopped by its app id and fails, saying why, instead of holding its GPU lease while
its driver waits (2026-12-04 02:56-03:26)."""
from __future__ import annotations

import pytest

from infra.launcher import detached as D


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _dog(monkeypatch, started: list, boxes: list, deadline=900):
    clock = Clock()
    monkeypatch.setattr(D, "_started", lambda call_id: started.pop(0) if started else False)
    monkeypatch.setattr(D, "_containers", lambda app_id: boxes.pop(0) if boxes else set())
    return D.Watchdog("ap-1", "fc-1", deadline_s=deadline, clock=clock, logs=(iter(()), None)), clock


def test_a_crash_loop_is_stopped_when_three_containers_came_and_none_began(monkeypatch):
    dog, clock = _dog(monkeypatch, [], [{"ta-1"}, {"ta-2"}, {"ta-3"}])
    dog.check()
    clock.t += D.WATCH_S
    dog.check()
    clock.t += D.WATCH_S
    with pytest.raises(D.StartupFailed, match="crash loop: 3 containers"):
        dog.check()


def test_no_heartbeat_by_the_deadline_is_stopped_even_with_no_container_seen(monkeypatch):
    dog, clock = _dog(monkeypatch, [], [], deadline=100)
    dog.check()
    clock.t += 120
    with pytest.raises(D.StartupFailed, match="did not begin within 100 s"):
        dog.check()


def test_once_the_function_began_the_watchdog_never_looks_again(monkeypatch):
    dog, clock = _dog(monkeypatch, [False, True], [{"ta-1"}, {"ta-2"}, {"ta-3"}, {"ta-4"}], deadline=10)
    dog.check()
    clock.t += D.WATCH_S
    dog.check()  # started.json is there now
    clock.t += 10_000
    for _ in range(5):
        dog.check()  # no raise however long or however many containers
    assert dog.started


def test_the_wait_stops_the_app_and_fails_the_job_when_the_watchdog_trips(monkeypatch):
    stopped = []
    monkeypatch.setattr(D, "stop_app", lambda app_id, record, why: stopped.append((app_id, why)))

    class Running:
        app_id = "ap-1"

    class Call:
        object_id = "fc-1"

        def get(self, timeout):
            raise TimeoutError()

    class Fn:
        def spawn(self, *a, **k):
            return Call()
    monkeypatch.setattr(D, "_started", lambda call_id: False)
    monkeypatch.setattr(D, "_containers", lambda app_id: {"ta-1", "ta-2", "ta-3"})
    monkeypatch.setattr(D, "_watch", lambda fc: True)
    with pytest.raises(D.StartupFailed):
        D.spawn_and_wait(Fn(), (), {}, Running(), "arc-run-x", None)
    assert stopped and stopped[0][0] == "ap-1" and "crash loop" in stopped[0][1]


def test_modals_own_reports_of_failed_starts_trip_it_at_once(monkeypatch):
    import time as _t
    clock = Clock()
    monkeypatch.setattr(D, "_started", lambda call_id: False)
    monkeypatch.setattr(D, "_containers", lambda app_id: set())
    lines = iter([x for _ in range(3) for x in ("ImportError: planted\n", "Function fu-1 failed during startup.\n",
                                                 "Runner failed with exception: ImportError('planted')\n")])
    dog = D.Watchdog("ap-1", "fc-1", deadline_s=900, clock=clock, logs=(lines, None))
    for _ in range(50):  # the reader thread counts them
        if dog.failed >= 3:
            break
        _t.sleep(0.01)
    with pytest.raises(D.StartupFailed, match="Modal reported 3 failed container starts"):
        dog.check()


def test_a_call_without_a_heartbeat_keeps_the_crash_loop_rules_but_not_the_deadline(monkeypatch):
    """infra/bench sessions do not write started.json: their watchdog never trips on the no-heartbeat deadline (a
    30-minute session would be stopped at START_DEADLINE_S), and still trips on containers that come and go."""
    from infra.launcher import detached as D
    t = [0.0]
    monkeypatch.setattr(D, "_started", lambda call_id: False)
    seen = [set()]
    monkeypatch.setattr(D, "_containers", lambda app_id: seen[0])
    dog = D.Watchdog(None, "fc-x", deadline_s=float("inf"), clock=lambda: t[0])
    t[0] = 10 * D.START_DEADLINE_S
    dog.check()  # one container, long past the jobs' deadline: still waiting, no trip
    seen[0] = {"ta-1", "ta-2", "ta-3"}
    t[0] += 10 * D.WATCH_S
    try:
        dog.check()
        raise AssertionError("three containers without a start must trip")
    except D.StartupFailed as e:
        assert "crash loop" in str(e)
