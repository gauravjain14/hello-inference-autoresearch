"""The GPU-fleet audit (the lead, 2026-12-04 06:4x, after a private test app ran an H200 for 65 minutes with no lease).

    python -m arc.gpu_fleet [--once] [--every 120] [--no-stop]

Every pass: every Modal container now running (Modal's own task list, and each task's GPU type and count from
TaskGetInfo), grouped by app; each app with GPUs matched to a live lease of the lease log (state/gpu_leases.jsonl):
  - by app id or app name from the lease's keeper (arc.remote_end keep: its spec names the app and the record whose
    "started" events carry the app id), read from the keeper processes on this computer;
  - the launch endpoint's app (launch.py current) by the warden's lease (lane-bench-launch-endpoint-serving), and any
    release app (arc-rel-*, or the stable one during a roll-out) while a launch deploy lease is held;
  - by name: the app is "arc-" + the lease's label (the jobs that name their app after their label).
A GPU app no lease matches is recorded (kind unleased_gpu) and its app is stopped, unless it is the current endpoint
or a job still inside its startup window (its first container started less than STARTUP_S ago: its keeper may not have
written its app id yet). The GPUs in use are counted against the operator's cap (arc.gpu_lease.cap()) every pass; above
it, kind gpu_over_cap. Each pass is a record (run gpu-fleet, stream audit, kind fleet_pass); then the alert rules for
these two kinds are evaluated at once (arc/alerts.py), so a change reaches the owner's subscriptions in the same pass.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from arc import ledger

RUN, STREAM = "gpu-fleet", "audit"
STARTUP_S = 900.0  # a job's first container may run this long before its keeper names its app id (detached.py's deadline)
EVERY_S = 120.0
SERVING_LABEL = "lane-bench-launch-endpoint-serving"  # the launch warden's lease: the current endpoint's container
DEPLOY_LABEL = "lane-bench-launch-endpoint"  # a launch deploy or roll-out: a release app's container
FLEET_KINDS = ("unleased_gpu", "gpu_over_cap", "crash_loop")


def modal_tasks() -> list[dict]:
    """Every container Modal lists now: {task_id, app_id, app, started_at (None while pending), gpus, gpu_type}."""
    import asyncio

    from modal.client import _Client
    from modal_proto import api_pb2

    async def go() -> list[dict]:
        c = await _Client.from_env()
        res = await c.stub.TaskList(api_pb2.TaskListRequest(environment_name=os.environ.get("MODAL_ENVIRONMENT", "main")))
        out = []
        for t in res.tasks:
            info = (await c.stub.TaskGetInfo(api_pb2.TaskGetInfoRequest(task_id=t.task_id))).info
            g = info.gpu_config
            out.append({"task_id": t.task_id, "app_id": t.app_id, "app": t.app_description,
                        "started_at": t.started_at or None, "gpus": int(g.count or 0) if g.gpu_type not in ("", "CPU") else 0,
                        "gpu_type": g.gpu_type or info.gpu_type or "CPU"})
        return out
    return asyncio.run(go())


def keeper_specs() -> list[dict]:
    """The specs of the lease keepers running on this computer (arc.remote_end keep <json>), from /proc."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in argv if a]
        if "arc.remote_end" in argv and "keep" in argv:
            try:
                out.append(json.loads(argv[argv.index("keep") + 1]))
            except (ValueError, IndexError):
                continue
    return out


def _started_ids(record: str | None) -> set[str]:
    ids = set()
    try:
        for ln in Path(str(record)).read_text().splitlines():
            e = json.loads(ln)
            if e.get("app_id"):
                ids.add(e["app_id"])
    except (OSError, ValueError, TypeError):
        pass
    return ids


def live_leases(specs: list[dict] | None = None) -> list[dict]:
    """The live leases: {id, label, gpus, app_ids, apps}, app ids and names from each lease's keeper."""
    from arc import gpu_lease
    with open(gpu_lease.LOG) as fh:
        active = gpu_lease._active(gpu_lease._read(fh))
    by_lease = {}
    for s in (keeper_specs() if specs is None else specs):
        e = by_lease.setdefault(s.get("lease"), {"app_ids": set(), "apps": set()})
        e["app_ids"] |= _started_ids(s.get("record"))
        if s.get("app"):
            e["apps"].add(str(s["app"]))
    return [{"id": k, "label": str(v.get("label") or ""), "gpus": int(v.get("gpus") or 1), "t": v.get("t"),
             "app_ids": sorted(by_lease.get(k, {}).get("app_ids", ())), "apps": sorted(by_lease.get(k, {}).get("apps", ()))}
            for k, v in active.items()]


# ---- crash loops (the lead, 2026-12-04 09:2x: lane-bench-moe-decode held an H200 from 08:52 to 09:14 while its
# container failed at startup 14 times, an import path bug, and nothing stopped it) --------------------------------
CRASH_FAILURES = 3      # failed container starts (Modal's own log line) that make a crash loop
NO_START_S = 600.0      # a lease this old whose app never had a container up STABLE_S is stuck at startup
STABLE_S = 120.0        # a container up this long has started (a crash-looping one dies at import, in seconds)
FAILED_START = ("failed during startup",)  # Modal's words, once per failed container start (detached.py)
ERROR_WORDS = ("Error", "error:", "Traceback", "No module named", "failed")


def startup_failures(app_id: str, timeout_s: float = 10.0) -> dict:
    """The failed container starts in an app's log (modal app logs, its backlog read for `timeout_s`) and the last
    error line, as Modal and the job wrote them."""
    import selectors
    from arc.release import MODAL
    p = subprocess.Popen([MODAL, "app", "logs", app_id], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ)
    failures, last, t0 = 0, None, time.time()
    try:
        while time.time() - t0 < timeout_s:
            if not sel.select(timeout=max(0.1, timeout_s - (time.time() - t0))):
                break
            line = p.stdout.readline()
            if not line:
                break
            if any(w in line for w in FAILED_START):
                failures += 1  # Modal's notice: counted, but the job's own error line is the one kept
            elif any(w in line for w in ERROR_WORDS):
                last = line.strip()[:400]
    finally:
        p.kill()
    return {"failures": failures, "last_error": last}


def app_created(app_ids: list[str]) -> dict[str, float]:
    """When Modal created each app (modal app list), epoch seconds."""
    from datetime import datetime

    from arc.release import MODAL
    rows = json.loads(subprocess.run([MODAL, "app", "list", "--json"], capture_output=True, text=True,
                                     timeout=120).stdout or "[]")
    out = {}
    for r in rows:
        if r.get("app_id") in app_ids and r.get("created_at"):
            try:
                out[r["app_id"]] = datetime.fromisoformat(str(r["created_at"])).timestamp()
            except ValueError:
                pass
    return out


def crash_loops(tasks: list[dict], leases: list[dict], endpoint: str | None, now: float, stable: set,
                failures_of, created: dict[str, float] | None = None) -> list[dict]:
    """The leased GPU apps in a crash loop now: CRASH_FAILURES or more failed starts in their log, or a lease older
    than NO_START_S whose app never had a container up STABLE_S (`stable`: the app ids seen started, kept by the
    caller across passes and updated here). Never the current endpoint (it is recorded, not stopped)."""
    apps: dict[str, dict] = {}
    for t in tasks:
        if t["gpus"] <= 0 and t.get("started_at"):
            continue  # a CPU container
        a = apps.setdefault(t["app_id"], {"app": t["app"], "app_id": t["app_id"], "tasks": []})
        a["tasks"].append(t)
        if t.get("started_at") and now - float(t["started_at"]) >= STABLE_S:
            stable.add(t["app_id"])
    out = []
    for a in apps.values():
        if a["app_id"] in stable:
            continue
        le = _match(a, leases, endpoint)
        if le is None:
            continue  # unleased: the unleased check's
        from datetime import datetime
        try:
            leased = datetime.strptime(str(le.get("t"))[:24], "%Y-%m-%dT%H:%M:%S%z").timestamp()
        except ValueError:
            leased = now
        # the later of its lease and the app's own creation: one lease can run several apps in turn
        age = now - max(leased, (created or {}).get(a["app_id"], leased))
        if age < STABLE_S:
            continue  # just leased: nothing to judge yet
        f = failures_of(a["app_id"])
        why = (f"{f['failures']} failed container starts" if f["failures"] >= CRASH_FAILURES else
               f"no container up {STABLE_S:.0f} s in {age:.0f} s of its lease" if age >= NO_START_S else None)
        if why:
            out.append({"app": a["app"], "app_id": a["app_id"], "lease": le["id"], "lease_label": le["label"],
                        "lease_age_s": round(age, 1), "failures": f["failures"], "last_error": f["last_error"],
                        "why": why, "action": "kept: the current endpoint" if a["app"] == endpoint else "stop"})
    return out


def _match(app: dict, leases: list[dict], endpoint: str | None) -> dict | None:
    name, aid = app["app"], app["app_id"]
    for le in leases:  # by app id first: several apps can share a name (two sessions of arc-bench-inkling)
        if aid in le["app_ids"]:
            return le
    for le in leases:
        if name in le["apps"]:
            return le
    for le in leases:
        if le["label"] == SERVING_LABEL and name == endpoint:
            return le
        if le["label"] == DEPLOY_LABEL and (name.startswith("arc-rel-") or name == endpoint):
            return le
    for le in leases:
        if le["label"] and name.removeprefix("arc-") == le["label"]:
            return le
    return None


def audit(tasks: list[dict], leases: list[dict], endpoint: str | None, cap: int, now: float | None = None) -> dict:
    """One pass, from Modal's tasks and the live leases (no side effects): per GPU app its lease or none, what to do
    with an unleased one, and the GPUs in use against the cap."""
    now = time.time() if now is None else now
    apps: dict[str, dict] = {}
    for t in tasks:
        if t["gpus"] <= 0 or not t.get("started_at"):  # CPU containers, and pending ones (no GPU yet)
            continue
        a = apps.setdefault(t["app_id"], {"app": t["app"], "app_id": t["app_id"], "gpus": 0, "containers": [],
                                           "gpu_type": t["gpu_type"], "first_started": t["started_at"]})
        a["gpus"] += t["gpus"]
        a["containers"].append(t["task_id"])
        a["first_started"] = min(a["first_started"], t["started_at"])
    rows, unleased = [], []
    for a in sorted(apps.values(), key=lambda a: a["first_started"]):
        le = _match(a, leases, endpoint)
        age = round(now - a["first_started"], 1)
        row = {**a, "running_s": age, "lease": (le or {}).get("id"), "lease_label": (le or {}).get("label")}
        if le is None:
            row["action"] = ("kept: the current endpoint" if a["app"] == endpoint else
                             "kept: inside its startup window" if age < STARTUP_S else "stop")
            unleased.append(row)
        rows.append(row)
    in_use = sum(a["gpus"] for a in apps.values())
    leased = sum(le["gpus"] for le in leases)
    return {"gpus_in_use": in_use, "leased_gpus": leased, "cap": cap, "over_cap": in_use > cap,
            "pending_gpu_containers": sum(1 for t in tasks if t["gpus"] > 0 and not t.get("started_at")),
            "apps": rows, "unleased": unleased}


def _endpoint() -> str | None:
    try:
        from infra.launcher import launch
        return launch.app_of(launch.current())
    except Exception:  # noqa: BLE001 - no endpoint known: none is spared by name
        return None


def stop_app(app_id: str) -> int:
    """`modal app stop` by app id (every container of the app ends; a stopped Server container would be replaced)."""
    from arc.release import MODAL
    return subprocess.run([MODAL, "app", "stop", "--yes", app_id], capture_output=True, text=True,
                          timeout=120).returncode


STABLE_SEEN: set = set()  # app ids seen with a container up STABLE_S (this process's passes)


def run_pass(stop: bool = True, tasks=None, leases=None, endpoint=None, cap=None, alert=True, now=None,
             failures_of=None) -> dict:
    """One audited pass: recorded, unleased apps stopped (when `stop`), the alert rules of its kinds evaluated."""
    from arc import gpu_lease
    tasks = modal_tasks() if tasks is None else tasks
    leases = live_leases() if leases is None else leases
    endpoint = _endpoint() if endpoint is None else endpoint
    res = audit(tasks, leases, endpoint, gpu_lease.cap() if cap is None else cap, now)
    res["stopped"] = []
    gpu_apps = sorted({t["app_id"] for t in tasks if t["gpus"] > 0})
    try:
        created = app_created(gpu_apps) if failures_of is None else {}
    except Exception:  # noqa: BLE001 - without creation times the lease's age is used
        created = {}
    res["crash_loops"] = crash_loops(tasks, leases, endpoint, time.time() if now is None else now, STABLE_SEEN,
                                     failures_of or startup_failures, created)
    for c in res["crash_loops"]:
        ledger.append(RUN, STREAM, {"kind": "crash_loop", **c, "summary": f"{c['app']} ({c['app_id']}, lease "
                                    f"{c['lease_label']}) is in a crash loop: {c['why']}; last error: "
                                    f"{c['last_error'] or 'none in its log'}; {c['action']}"[:900]})
        if stop and c["action"] == "stop":  # its lease goes when its owner sees the app end (or its keeper confirms it)
            res["stopped"].append({"app": c["app"], "app_id": c["app_id"], "rc": stop_app(c["app_id"]),
                                   "why": "crash loop"})
    for u in res["unleased"]:
        ledger.append(RUN, STREAM, {"kind": "unleased_gpu", **{k: u[k] for k in ("app", "app_id", "gpus", "containers",
                                                                                  "running_s", "action")},
                                    "summary": f"{u['app']} ({u['app_id']}) runs {u['gpus']} GPU(s) with no live "
                                               f"lease, for {u['running_s']:.0f} s: {u['action']}"})
        if stop and u["action"] == "stop":
            res["stopped"].append({"app": u["app"], "app_id": u["app_id"], "rc": stop_app(u["app_id"])})
    if res["over_cap"]:
        ledger.append(RUN, STREAM, {"kind": "gpu_over_cap", "gpus_in_use": res["gpus_in_use"], "cap": res["cap"],
                                    "leased_gpus": res["leased_gpus"],
                                    "summary": f"{res['gpus_in_use']} GPUs in use on Modal, above the cap of {res['cap']}"})
    ledger.append(RUN, STREAM, {"kind": "fleet_pass", "stop": stop, **res,
                                "summary": f"{res['gpus_in_use']} GPU(s) in use ({res['leased_gpus']} leased, cap "
                                           f"{res['cap']}); {len(res['unleased'])} unleased app(s); "
                                           f"{len(res['stopped'])} stopped"})
    if alert:
        try:
            from arc import alerts
            res["alerts"] = alerts.evaluate(observe_fn=lambda rule, now: alerts.observe(rule, now)
                                            if rule["alert"] in FLEET_KINDS else [])["changes"]
        except Exception as e:  # noqa: BLE001 - the pass is recorded; the alert evaluation's failure is said
            res["alerts_error"] = f"{type(e).__name__}: {e}"[:300]
    return res


def latest_pass() -> dict | None:
    return next((r for r in reversed(ledger.read(RUN, STREAM)) if r.get("kind") == "fleet_pass"), None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m arc.gpu_fleet")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=float, default=EVERY_S)
    ap.add_argument("--no-stop", action="store_true", help="record and alert only")
    a = ap.parse_args(argv)
    while True:
        try:
            r = run_pass(stop=not a.no_stop)
            print(json.dumps({k: r[k] for k in ("gpus_in_use", "leased_gpus", "cap", "over_cap", "unleased", "stopped")},
                             default=str), flush=True)
        except Exception as e:  # noqa: BLE001 - one failed pass is said; the next one runs
            print(f"[gpu-fleet] {type(e).__name__}: {e}"[:400], flush=True)
        if a.once:
            return
        time.sleep(a.every)


if __name__ == "__main__":
    main()
