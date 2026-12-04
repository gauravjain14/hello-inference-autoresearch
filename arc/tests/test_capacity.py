"""Capacity (arc/capacity.py): GPUs and their holders, the queue with the lease system's own reasons, reservations,
per-class totals and 24 hours of history, on a synthetic lease log."""
from __future__ import annotations

import os
from datetime import datetime
import time

import pytest

from arc import capacity as C
from arc import gpu_lease

NOW = time.mktime(time.strptime("2026-12-04T12:00:00", "%Y-%m-%dT%H:%M:%S"))
ME, DEAD = os.getpid(), 999_999_999


def t(min_ago: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(NOW - min_ago * 60))


def log():
    return [
        # 3 GPUs held now: a fixed-benchmark load (launch) since 2 h, a run job (run) since 1 h
        {"op": "want", "id": "a", "gpus": 2, "label": "lane-bench-fixed-inkling-2-mini-resin-s1-c16", "pid": ME, "t": t(121)},
        {"op": "acquire", "id": "a", "gpus": 2, "label": "lane-bench-fixed-inkling-2-mini-resin-s1-c16", "pid": ME, "t": t(120)},
        {"op": "acquire", "id": "b", "gpus": 1, "label": "run-dsv41-h200-j-ref", "pid": ME, "t": t(60)},
        # a finished lane lease: 4 GPUs for 30 min, 3 h ago
        {"op": "acquire", "id": "c", "gpus": 4, "label": "lane-x", "pid": DEAD, "t": t(200), "priority": "lane"},
        {"op": "release", "id": "c", "t": t(170)},
        # a lease whose holder died with no release line
        {"op": "acquire", "id": "d", "gpus": 1, "label": "lane-y", "pid": DEAD, "t": t(300), "priority": "lane"},
        {"op": "want", "id": "x", "gpus": 1, "label": "lane-y", "pid": DEAD, "t": t(290)},
        # waiting now: a 4-GPU lane want (40 min) and a 1-GPU run want (10 min) behind it
        {"op": "want", "id": "w4", "gpus": 4, "label": "lane-big", "pid": ME, "t": t(40), "priority": "lane"},
        {"op": "want", "id": "w1", "gpus": 1, "label": "run-small-j-x", "pid": ME, "t": t(10), "priority": "run"},
    ]


def test_holders_queue_reasons_and_reservations():
    s = C.snapshot(log(), NOW, limit=5)
    assert s["now"] == {**s["now"], "cap": 5, "in_use": 3, "free": 2}
    held = {h["id"]: h for h in s["now"]["held"]}
    assert held["a"]["class"] == "launch" and held["a"]["setting"] == "s1" and held["a"]["conc"] == 16
    assert held["a"]["held_h"] == 2.0 and held["b"]["run"] == "dsv41-h200" and held["b"]["class"] == "run"
    assert "d" not in held  # its holder is gone
    q = s["queue"]
    assert [w["id"] for w in q] == ["w4", "w1"]  # lane before run
    assert not q[0]["grantable_now"] and "2 GPU(s) free, 4 needed" in q[0]["why"]
    assert not q[1]["grantable_now"] and "reserve" in q[1]["why"]  # w4 waited past lane's 600 s: it reserves the 2
    assert q[0]["reserving"] and not q[1]["reserving"] and [w["id"] for w in s["reserving"]] == ["w4"]
    assert s["classes"]["lane"] == {"gpus_held": 0, "wants": 1, "gpus_wanted": 4}
    assert s["classes"]["launch"]["gpus_held"] == 2


def test_history_by_class_and_model_and_idle_while_waiting():
    h = C.history(log(), NOW, 24.0, limit=5)
    assert h["gpu_hours_by_class"]["launch"] == pytest.approx(4.0)  # 2 GPUs x 2 h
    assert h["gpu_hours_by_class"]["run"] == pytest.approx(1.0)
    # c: 4 x 0.5 h; d (holder gone, no release) to its holder's last sign of life: c's release, 130 min after d began
    assert h["gpu_hours_by_class"]["lane"] == pytest.approx(2.0 + 130 / 60, abs=1e-3)
    assert h["gpu_hours_by_model"]["thinkingmachines/Inkling-2-Mini"] == pytest.approx(4.0)
    assert h["gpu_hours_by_model"]["deepseek-ai/DeepSeek-V4.1-Flash"] == pytest.approx(1.0)
    assert h["no_release_count"] == 1 and h["no_release_holder_gone"][0]["id"] == "d"
    # wants open over the last 40 min with 2 GPUs free (5 - 3): 2 x 40/60; and want a's minute before its acquire,
    # with all 5 free: 5 x 1/60
    assert h["idle_gpu_hours_while_wants_waited"] == pytest.approx(2 * 40 / 60 + 5 / 60, abs=0.01)


def test_owner_of_labels():
    assert C.owner_of("lane-bench-fixed-inkling-2-mini-vllm-c64-baseline")["engine"] == "vllm"
    assert C.owner_of("run-deepseek-v4-1-flash-h200x4-1203-143750-j-kt")["run"] == "deepseek-v4-1-flash-h200x4-1203-143750"
    assert C.owner_of("saved-profile-dsv41-h200x4-1203-D-sites-1")["model"] == "deepseek-ai/DeepSeek-V4.1-Flash"


def test_the_route_reads_the_lease_log(tmp_path, monkeypatch):
    import json
    f = tmp_path / "gpu_leases.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in log()))
    monkeypatch.setattr(gpu_lease, "LOG", f)
    monkeypatch.setattr(gpu_lease, "cap", lambda: 5)
    from arc import app_api
    got = app_api.capacity_view(hours=24.0)
    assert got["now"]["cap"] == 5 and got["source"] == str(f) and got["history"]["hours"] == 24.0


def test_attribution_names_a_cause_for_every_idle_window():
    now = NOW

    def lines(small_at):
        return [
            {"op": "acquire", "id": "h", "gpus": 1, "label": "lane-h", "pid": ME, "t": t(120), "decision": {"free": 2}},
            {"op": "acquire", "id": "g", "gpus": 1, "label": "lane-g", "pid": ME, "t": t(119), "decision": {"free": 1}},
            {"op": "release", "id": "g", "t": t(60)},
            {"op": "want", "id": "big", "gpus": 2, "label": "lane-big", "pid": ME, "t": t(50), "priority": "lane"},
            {"op": "want", "id": "small", "gpus": 1, "label": "run-small-j-x", "pid": ME, "t": t(small_at),
             "priority": "run"},
            {"op": "acquire", "id": "small", "gpus": 1, "label": "run-small-j-x", "pid": ME, "t": t(small_at - 10 / 60)},
        ]
    # the small want comes 5 min after the big one, before the big one reserves: grantable, taken at its next poll
    a = C.attribute(lines(45), now, 24.0, limit=2)
    assert a["by_cause"]["no waiting want fits"]["gpu_hours"] == pytest.approx(5 / 60, abs=0.01)  # t-50..t-45
    assert a["by_cause"]["quiet period"]["gpu_hours"] == pytest.approx(10 / 3600, abs=0.001)
    # it comes 20 min after: the big lane want has waited past 600 s and reserves the free GPU
    b = C.attribute(lines(30), now, 24.0, limit=2)
    assert b["by_cause"]["a large want's reservation"]["gpu_hours"] == pytest.approx(10 / 3600, abs=0.001)
    assert all(w["cause"] in C.CAUSES for w in a["windows"] + b["windows"]) and set(C.FIXES) == set(C.CAUSES)
    assert a["cap"] == [{"from": a["cap"][0]["from"], "cap": 2}]  # inferred from the acquires' decisions


def test_a_lease_kept_after_its_apps_stopped_counts_as_held_by_a_keeper_while_wants_wait():
    """A 1-GPU cap: a lease is acquired at t-60, its job's app stops at t-40 (the keeper's release says so), and it is
    released at t-30; a want waits from t-50. The 10 min from the stop to the release are held-by-a-keeper GPU time."""
    from arc import remote_end
    stop = t(40)
    note = remote_end.release_note({"app": "arc-run-x", "seconds": 12.0, "looks": [
        {"apps": [{"app_id": "ap-1", "stopped_at": datetime.fromtimestamp(NOW - 40 * 60).astimezone().isoformat(
            sep=" ", timespec="seconds")}]}]})
    assert note["app_stopped_at"].startswith(stop) and "had stopped" in note["why"]
    lines = [
        {"op": "acquire", "id": "k", "gpus": 1, "label": "lane-k", "pid": ME, "t": t(60), "decision": {"free": 1}},
        {"op": "want", "id": "w", "gpus": 1, "label": "lane-w", "pid": ME, "t": t(50), "priority": "lane"},
        {"op": "release", "id": "k", "t": t(30), **note},
        {"op": "acquire", "id": "w", "gpus": 1, "label": "lane-w", "pid": ME, "t": t(30)},
    ]
    a = C.attribute(lines, NOW, 24.0, limit=1)
    k = a["held_by_a_stopped_apps_keeper"]
    assert k["gpu_hours"] == pytest.approx(10 / 60, abs=0.005) and k["leases"][0]["measured"] is True
    # a release that only says its apps had stopped counts from the acquire, as an upper bound
    old = [dict(r) for r in lines]
    old[2] = {"op": "release", "id": "k", "t": t(30), "why": "every app in its own record is stopped on Modal"}
    k2 = C.attribute(old, NOW, 24.0, limit=1)["held_by_a_stopped_apps_keeper"]
    assert k2["gpu_hours"] == pytest.approx(20 / 60, abs=0.005) and k2["leases"][0]["measured"] is False


def test_a_release_keeps_its_note_in_the_log(tmp_path, monkeypatch):
    from arc import gpu_lease
    monkeypatch.setattr(gpu_lease, "LOG", tmp_path / "l.jsonl")
    gpu_lease.release("a", why="keeper: stopped", app_stopped_at=None)
    assert gpu_lease.parse((tmp_path / "l.jsonl").read_text())[0] == {"op": "release", "id": "a", "why": "keeper: stopped",
                                                                      "t": gpu_lease.parse((tmp_path / "l.jsonl")
                                                                                           .read_text())[0]["t"]}


def test_the_cap_comes_from_the_decisions_then_the_operator_file(tmp_path, monkeypatch):
    from arc import gpu_lease
    op = tmp_path / "operator.json"
    op.write_text('{"gpu_cap": 4}')
    os.utime(op, (NOW - 3600, NOW - 3600))  # the cap was set to 4 an hour ago
    monkeypatch.setattr(gpu_lease, "OPERATOR", op)
    lines = [{"op": "acquire", "id": f"a{i}", "gpus": 1, "label": f"lane-{i}", "pid": ME, "t": t(180 - i)}
             for i in range(3)]  # 3 held at once, from 3 h ago
    lines += [{"op": "release", "id": "a2", "t": t(170)}, {"op": "acquire", "id": "a3", "gpus": 1, "label": "lane-3",
                                                           "pid": ME, "t": t(169)}] * 12  # 3 held 13 times
    caps = C.cap_history(lines, lambda pid, at: True)
    assert [c for _t0, c in caps] == [3, 4]  # before the file's change: the most held at once, often; then the file's
    lines.append({"op": "acquire", "id": "d", "gpus": 1, "label": "lane-d", "pid": ME, "t": t(10),
                  "decision": {"free": 1, "cap": 5}})
    assert C.cap_history(lines, lambda pid, at: True)[-1] == (C._t({"t": t(10)}), 5)  # stated by the lease system


def test_a_holder_that_never_released_is_bracketed_by_its_last_line_and_the_grants():
    """Cap 2. An orphan lease (holder dead, never released) from t-60; a 2-GPU want waits from t-50 and is granted at
    t-20, which proves the orphan had ended by then. Its last line says t-60: the most idle is 2 GPUs x 30 min (t-50..
    t-20, both free, the want grantable but not taken); the least is 1 GPU x 30 min (the orphan held its GPU until the
    grant, and the one free GPU fits no waiting want)."""
    lines = [
        {"op": "acquire", "id": "o", "gpus": 1, "label": "lane-o", "pid": DEAD, "t": t(60)},
        {"op": "want", "id": "w", "gpus": 2, "label": "lane-w", "pid": ME, "t": t(50), "priority": "lane"},
        {"op": "acquire", "id": "w", "gpus": 2, "label": "lane-w", "pid": ME, "t": t(20)},
    ]
    r = C.attribution_range(lines, NOW, 24.0, limit=2)
    assert r["range"]["idle_gpu_hours_while_wants_waited"] == [pytest.approx(0.5, abs=0.01),
                                                               pytest.approx(1.0, abs=0.01)]
    assert r["range"]["by_cause"]["no waiting want fits"][0] == pytest.approx(0.5, abs=0.01)
