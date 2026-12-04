"""launch.autoscaler() on a replayed load, Modal and leases stood in for: a scale-up takes its own lease (handed to a
keeper), measures its cold start and joins the pool only once checked; a refused lease is recorded and not retried
within the cooldown; a scale-down drains first, then stops the app, then releases the lease."""
from __future__ import annotations

import contextlib
import json

import pytest


class Stop(Exception):
    pass


@pytest.fixture
def world(monkeypatch, tmp_path):
    from arc import gpu_lease as GL, ledger, remote_end
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    rel = {"version": "rel-cur", "setting": "s", "engine_tree": str(tmp_path), "price": {}}
    f = launch.rel_file("rel-cur")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rel))
    ledger.append(launch.LINE, "releases", {"kind": "current", "version": "rel-cur", "url": "https://s",
                                            "app": launch.stable_app(), "rolled_out": True})
    w = {"t": 0.0, "events": [], "pool": [], "lease_ok": True, "loads": [], "polls": 0, "max_polls": 60, "leases": 0}
    monkeypatch.setattr(launch, "autoscale_conf", lambda model=None: {
        "min_replicas": 1, "max_replicas": 2, "target_ttft_p90_s": 3.0, "up_after_s": 60, "down_after_s": 300,
        "cooldown_s": 300, "lease_wait_s": 30, "drain_s": 120})
    monkeypatch.setattr(launch, "release_capacity", lambda rel, t, model=None: {"users": 16, "met": True, "why": "w"})
    monkeypatch.setattr(launch, "pool_get", lambda model=None: list(w["pool"]))
    monkeypatch.setattr(launch, "pool_set", lambda p, model=None: w.update(pool=list(p)) or w["events"].append(
        ("pool", [(r["name"], bool(r.get("draining"))) for r in p])))
    monkeypatch.setattr(launch, "_internal_key", lambda name: f"sk-{name}")

    @contextlib.contextmanager
    def lease(*a, **k):
        if not w["lease_ok"]:
            raise TimeoutError("no GPU")
        w["leases"] += 1
        w["events"].append("lease")
        yield f"L{w['leases']}"
        w["events"].append("lease_released")
    monkeypatch.setattr(GL, "gpu_lease", lease)
    monkeypatch.setattr(remote_end, "keep", lambda lease, gpus, label, app, rec, run: w["events"].append(("keep", app)))
    monkeypatch.setattr(remote_end, "note_event", lambda rec, ev, **kw: None)

    def deploy(f, engine, gpu, root, env):
        w["events"].append(("deploy", env["ARC_SERVE_APP"]))
        w["t"] += 200  # a cold start
        return {"rc": 0, "url": "https://r1", "tail": ""}
    monkeypatch.setattr(launch.R, "modal_deploy", deploy)
    monkeypatch.setattr(launch, "wait_ready", lambda url: 1.0)
    monkeypatch.setattr(launch, "app_id_of", lambda app: "ap-r1")
    monkeypatch.setattr(launch, "key_of", lambda n: "sk-smoke")
    for fn in ("checks", "engine_check"):
        monkeypatch.setattr(launch, fn, lambda *a, **k: {"ok": True})
    monkeypatch.setattr(launch, "smoke", lambda url, n: {"ok": True})
    monkeypatch.setattr(launch.subprocess, "run", lambda argv, **k: w["events"].append(("stop", argv[-1])))

    def load(url, key):
        t = w["t"]
        total = next(v for (start, v) in reversed(w["loads"]) if start <= t)
        names = ["r0", *[r["name"] for r in w["pool"] if not r.get("draining")]]
        draining = [r["name"] for r in w["pool"] if r.get("draining")]
        inflight = {"r0": total} if len(names) == 1 else {n: total / len(names) for n in names}
        for d in draining:
            inflight[d] = w.get("drain_left", 0)
            w["drain_left"] = max(0, w.get("drain_left", 0) - 1)
        return {"inflight": inflight, "total": total, "replicas": names, "draining": draining}
    monkeypatch.setattr(launch, "_load", load)

    def sleep(s):
        w["t"] += s
        w["polls"] += 1
        if w["polls"] > w["max_polls"]:
            raise Stop()
    w["run"] = lambda: _run(launch, w, sleep)
    w["records"] = lambda kind: [r for r in ledger.read(launch.LINE, "releases") if r["kind"] == kind]
    return w


def _run(launch, w, sleep):
    with pytest.raises(Stop):
        launch.autoscaler(poll_s=30, clock=lambda: w["t"], sleep=sleep)


def test_a_sustained_load_adds_a_replica_with_its_own_lease_keeper_cold_start_and_checks(world):
    world["loads"] = [(0, 30)]
    world["max_polls"] = 12
    world["run"]()
    up = world["records"]("scale_up")
    assert len(up) == 1 and up[0]["replica"] == "r1" and up[0]["cold_start_s"] == 200.0
    ev = world["events"]
    app = up[0]["app"]
    assert ev.index("lease") < ev.index(("keep", app)) < ev.index(("deploy", app)) < ev.index(("pool", [("r1", False)]))
    assert world["pool"][0]["token"] == "sk-replica" and world["pool"][0]["cold_start_s"] == 200.0


def test_a_refused_lease_is_recorded_and_waits_out_the_cooldown(world):
    world["loads"] = [(0, 30)]
    world["lease_ok"] = False
    world["max_polls"] = 20
    world["run"]()
    ref = world["records"]("scale_refused")
    assert len(ref) == 2 and "8-GPU cap" in ref[0]["summary"]  # at 60 s, then once the 300 s cooldown is over
    assert world["pool"] == [] and not any(isinstance(e, tuple) and e[0] == "deploy" for e in world["events"])


def test_a_load_that_falls_drains_the_replica_before_its_app_stops_and_its_lease_goes(world):
    world["loads"] = [(0, 30), (600, 2)]
    world["drain_left"] = 3  # three requests still in flight on r1 when it starts draining
    world["max_polls"] = 60
    world["run"]()
    down = world["records"]("scale_down")
    assert len(down) == 1 and down[0]["inflight_left"] == 0
    ev = world["events"]
    i_drain = ev.index(("pool", [("r1", True)]))
    i_stop = ev.index(("stop", down[0]["app"]))
    assert i_drain < i_stop < ev.index("lease_released") < ev.index(("pool", []))
    assert world["pool"] == []
