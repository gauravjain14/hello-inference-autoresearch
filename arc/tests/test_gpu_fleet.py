"""The GPU-fleet audit (arc/gpu_fleet.py) on a fake Modal listing: every GPU container matched to a live lease, the
unleased ones recorded and stopped (never the endpoint, never a job inside its startup window), the cap counted."""
from __future__ import annotations

import json
import time

from arc import gpu_fleet as F

NOW = 1_800_000_000.0
ENDPOINT = "arc-inkling-2-mini"


def task(tid, app_id, app, gpus, age_s, gpu_type="H200"):
    return {"task_id": tid, "app_id": app_id, "app": app, "started_at": NOW - age_s if age_s is not None else None,
            "gpus": gpus, "gpu_type": gpu_type if gpus else "CPU"}


TASKS = [
    task("ta-s1", "ap-suite", "arc-suite", 0, 60),                                        # CPU: not counted
    task("ta-e", "ap-end", ENDPOINT, 1, 3600),                                            # the warden's lease
    task("ta-r", "ap-run", "arc-run-deepseek-v4-1-flash-h200x4-1204-060603-reference", 4, 900),  # its keeper, by id
    task("ta-n", "ap-named", "arc-run-inkling-2-mini-x", 1, 1200),                        # by name: arc- + label
    task("ta-x", "ap-stray", "arc-rel-3b57079d5ed8", 1, 3900),                            # no lease, an hour old
    task("ta-y", "ap-young", "arc-run-new-job", 1, 120),                                  # no lease yet: starting
    task("ta-p", "ap-pend", "arc-run-pending", 1, None),                                  # pending: no GPU yet
]
LEASES = [
    {"id": "l-w", "label": F.SERVING_LABEL, "gpus": 1, "app_ids": [], "apps": []},
    {"id": "l-r", "label": "run-deepseek-v4-1-flash-h200x4-1204-060603-reference", "gpus": 4,
     "app_ids": ["ap-run"], "apps": []},
    {"id": "l-n", "label": "run-inkling-2-mini-x", "gpus": 1, "app_ids": [], "apps": []},
]


def test_every_gpu_app_is_matched_to_its_lease_and_the_unleased_ones_get_their_action():
    r = F.audit(TASKS, LEASES, ENDPOINT, cap=8, now=NOW)
    by = {a["app_id"]: a for a in r["apps"]}
    assert set(by) == {"ap-end", "ap-run", "ap-named", "ap-stray", "ap-young"}  # CPU and pending ones are not GPUs in use
    assert (by["ap-end"]["lease"], by["ap-run"]["lease"], by["ap-named"]["lease"]) == ("l-w", "l-r", "l-n")
    assert {u["app_id"]: u["action"] for u in r["unleased"]} == {
        "ap-stray": "stop", "ap-young": "kept: inside its startup window"}
    assert (r["gpus_in_use"], r["leased_gpus"], r["over_cap"], r["pending_gpu_containers"]) == (8, 6, False, 1)


def test_the_endpoint_is_never_stopped_even_with_no_lease_and_a_ninth_gpu_is_over_the_cap():
    r = F.audit(TASKS + [task("ta-z", "ap-z", "arc-run-z", 1, 30)], [], ENDPOINT, cap=8, now=NOW)
    actions = {u["app"]: u["action"] for u in r["unleased"]}
    assert actions[ENDPOINT] == "kept: the current endpoint" and r["gpus_in_use"] == 9 and r["over_cap"] is True


def test_a_release_app_is_covered_while_a_launch_deploy_lease_is_held():
    deploy = [{"id": "l-d", "label": F.DEPLOY_LABEL, "gpus": 1, "app_ids": [], "apps": []}]
    r = F.audit([task("ta-x", "ap-stray", "arc-rel-3b57079d5ed8", 1, 3900)], deploy, ENDPOINT, cap=8, now=NOW)
    assert r["unleased"] == [] and r["apps"][0]["lease"] == "l-d"


def test_a_pass_records_itself_stops_the_stray_and_raises_the_alerts(monkeypatch, tmp_path):
    from arc import alerts, ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    stopped = []
    monkeypatch.setattr(F, "stop_app", lambda app_id: stopped.append(app_id) or 0)
    extra = [task("ta-z", "ap-z", "arc-run-z", 1, 30)]  # a 9th GPU: over the cap
    r = F.run_pass(stop=True, tasks=TASKS + extra, leases=LEASES, endpoint=ENDPOINT, cap=8, now=NOW)
    assert stopped == ["ap-stray"] and r["stopped"][0]["app"] == "arc-rel-3b57079d5ed8"
    kinds = [x["kind"] for x in ledger.read(F.RUN, F.STREAM)]
    assert kinds.count("unleased_gpu") == 3 and "gpu_over_cap" in kinds and kinds[-1] == "fleet_pass"
    fired = {(c["alert"], c["state"]) for c in r["alerts"]}
    assert ("unleased_gpu", "firing") in fired and ("gpu_over_cap", "firing") in fired
    states = {(x["alert"], x["state"]) for x in ledger.read(alerts.RUN, "alerts")}
    assert ("unleased_gpu", "firing") in states
    # the next pass is clean: both alerts resolve
    r2 = F.run_pass(stop=True, tasks=TASKS[:4], leases=LEASES, endpoint=ENDPOINT, cap=8, now=NOW)
    assert {(c["alert"], c["state"]) for c in r2["alerts"]} == {("unleased_gpu", "resolved"), ("gpu_over_cap", "resolved")}


def test_a_dry_pass_stops_nothing(monkeypatch, tmp_path):
    from arc import ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(F, "stop_app", lambda app_id: (_ for _ in ()).throw(AssertionError("stopped")))
    r = F.run_pass(stop=False, tasks=TASKS, leases=LEASES, endpoint=ENDPOINT, cap=8, alert=False, now=NOW)
    assert r["stopped"] == [] and ledger.read(F.RUN, F.STREAM)[-1]["stop"] is False


def test_a_keeper_names_its_lease_s_app_by_its_record(tmp_path, monkeypatch):
    from arc import gpu_lease
    rec = tmp_path / "result.apps.jsonl"
    rec.write_text(json.dumps({"event": "starting"}) + "\n" + json.dumps({"event": "started", "app_id": "ap-k"}) + "\n")
    monkeypatch.setattr(gpu_lease, "LOG", tmp_path / "leases.jsonl")
    (tmp_path / "leases.jsonl").write_text("")
    monkeypatch.setattr(gpu_lease, "_read", lambda fh: [])
    monkeypatch.setattr(gpu_lease, "_active", lambda recs: {"l-k": {"label": "lane-x", "gpus": 1}})
    got = F.live_leases([{"lease": "l-k", "app": "arc-run-lane-x", "record": str(rec)}])
    assert got == [{"id": "l-k", "label": "lane-x", "gpus": 1, "t": None, "app_ids": ["ap-k"], "apps": ["arc-run-lane-x"]}]


def lease_at(age_s, **kw):
    return {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(NOW - age_s)), **kw}


CRASH_LEASES = [{"id": "l-moe", "label": "lane-bench-moe-decode", "gpus": 1, "app_ids": ["ap-moe"], "apps": [],
                 **lease_at(1320)},
                {"id": "l-slow", "label": "run-x", "gpus": 1, "app_ids": ["ap-slow"], "apps": [], **lease_at(700)},
                {"id": "l-ok", "label": "run-ok", "gpus": 1, "app_ids": ["ap-ok"], "apps": [], **lease_at(900)},
                {"id": "l-new", "label": "run-new", "gpus": 1, "app_ids": ["ap-new"], "apps": [], **lease_at(60)},
                {"id": "l-w", "label": F.SERVING_LABEL, "gpus": 1, "app_ids": [], "apps": [], **lease_at(5000)}]
CRASH_TASKS = [task("ta-m", "ap-moe", "arc-bench-moe-decode", 1, 40),          # a fresh container of a crash loop
               task("ta-s", "ap-slow", "arc-run-x", 1, None),                  # pending for its whole lease
               task("ta-o", "ap-ok", "arc-run-ok", 1, 800),                     # up for 800 s: started
               task("ta-n", "ap-new", "arc-run-new", 1, 30),                    # just leased
               task("ta-e", "ap-end", ENDPOINT, 1, 50)]                         # the endpoint restarting


def failures(app_id):
    return {"ap-moe": {"failures": 14, "last_error": "ModuleNotFoundError: No module named 'kar.bench'"},
            "ap-end": {"failures": 5, "last_error": "OOM"}}.get(app_id, {"failures": 0, "last_error": None})


def test_crash_loops_are_found_by_failed_starts_or_no_start_and_never_a_started_or_new_app():
    stable = set()
    got = {c["app_id"]: c for c in F.crash_loops(CRASH_TASKS, CRASH_LEASES, ENDPOINT, NOW, stable, failures)}
    assert set(got) == {"ap-moe", "ap-slow", "ap-end"} and "ap-ok" in stable  # ap-new: just leased
    assert got["ap-end"]["action"] == "kept: the current endpoint"  # recorded and alerted, never stopped
    assert got["ap-moe"]["why"] == "14 failed container starts" and "No module named" in got["ap-moe"]["last_error"]
    assert got["ap-moe"]["action"] == "stop" and got["ap-slow"]["why"].startswith("no container up 120 s")
    ep = F.crash_loops(CRASH_TASKS, CRASH_LEASES + [{"id": "l-e", "label": "x", "gpus": 1, "app_ids": ["ap-end"],
                                                     "apps": [], **lease_at(400)}], ENDPOINT, NOW, set(), failures)
    assert next(c for c in ep if c["app_id"] == "ap-end")["action"] == "kept: the current endpoint"


def test_a_pass_stops_a_crash_loop_by_app_id_and_raises_the_alert(monkeypatch, tmp_path):
    from arc import ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(F, "STABLE_SEEN", set())
    stopped = []
    monkeypatch.setattr(F, "stop_app", lambda app_id: stopped.append(app_id) or 0)
    r = F.run_pass(stop=True, tasks=CRASH_TASKS, leases=CRASH_LEASES, endpoint=ENDPOINT, cap=8, now=NOW,
                   failures_of=failures)
    assert sorted(stopped) == ["ap-moe", "ap-slow"]
    loops = [x for x in ledger.read(F.RUN, F.STREAM) if x["kind"] == "crash_loop"]
    assert {x["app_id"] for x in loops} == {"ap-moe", "ap-slow", "ap-end"} and "No module named" in loops[0]["summary"]
    assert ("crash_loop", "firing") in {(c["alert"], c["state"]) for c in r["alerts"]}


def test_startup_failures_reads_the_app_s_log(monkeypatch, tmp_path):
    from arc import release
    fake = tmp_path / "modal"
    fake.write_text("#!/bin/sh\n"
                    "echo 'Function fu-1 failed during startup'\n"
                    "echo 'ModuleNotFoundError: No module named kar.bench'\n"
                    "echo 'Function fu-2 failed during startup'\n"
                    "echo 'Function fu-3 failed during startup'\n")
    fake.chmod(0o755)
    monkeypatch.setattr(release, "MODAL", str(fake))
    got = F.startup_failures("ap-x", timeout_s=5)
    assert got["failures"] == 3 and "No module named" in got["last_error"]


def test_an_app_is_matched_to_its_own_lease_by_id_before_another_lease_that_shares_its_name():
    leases = [{"id": "l-a", "label": "bench-a", "gpus": 1, "app_ids": ["ap-a"], "apps": ["arc-bench-inkling"]},
              {"id": "l-b", "label": "bench-b", "gpus": 1, "app_ids": ["ap-b"], "apps": ["arc-bench-inkling"]}]
    assert F._match({"app": "arc-bench-inkling", "app_id": "ap-b"}, leases, None)["id"] == "l-b"


def test_a_new_app_on_an_old_lease_is_judged_from_its_own_creation():
    leases = [{"id": "l-o", "label": "trace", "gpus": 1, "app_ids": ["ap-new"], "apps": [], **lease_at(750)}]
    tasks = [task("ta-1", "ap-new", "arc-bench-inkling", 1, 86)]
    got = F.crash_loops(tasks, leases, ENDPOINT, NOW, set(), lambda a: {"failures": 0, "last_error": None},
                        created={"ap-new": NOW - 100})
    assert got == []  # 100 s old: not yet 10 minutes without a start
    late = F.crash_loops(tasks, leases, ENDPOINT, NOW, set(), lambda a: {"failures": 0, "last_error": None},
                         created={"ap-new": NOW - 700})
    assert late and late[0]["why"].startswith("no container up")
