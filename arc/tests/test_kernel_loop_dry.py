"""The kernel loop end to end, through the real orchestrator in a dry run (no GPU, no Modal, no API): tasks nobody asked
for, several rounds that build on each other, every planted failure caught, and a killed orchestrator that goes on where
it was. The mock engine's speed is planted (arc/kernel_mocks.py); the correctness check, the gate, the review, the merge
and the ledger are the real code.

    bash logs/suite_slot.sh timeout 900 /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kernel_loop_dry.py -k "not killed"
    bash logs/suite_slot.sh timeout 900 /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kernel_loop_dry.py -k killed
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from arc.tests.test_launcher_dry import _create, _env, _stream, home  # noqa: F401  (the fixture)

MOE, ATT = "fused_moe_mxfp4_kernel", "flash_fwd_splitkv_kernel"
GEMM, MERGE, TOPK = "sm90_xmma_gemm_bf16bf16_tn", "merge_state_kernel", "top_k_top_p_sampling_kernel"
OFF = {k: False for k in ("kernels", "step", "sched", "runtime", "specdec", "arith")}
NONE = [{"kind": "none"}]


def _spec(lanes=None, **kl) -> dict:
    return {"model": "openai/gpt-oss-20b", "budget_usd": 800, "timeline_h": 168, "dry_run": True, "workload": {"conc": [1, 8]},
            "lanes": OFF if lanes is None else lanes,
            "kernel_loop": {"enabled": True, "budget_usd": 700, "min_lost_s_per_h": 2, "max_tasks_per_gap": 20, **kl}}


DRY_RUN_S: list[float] = []  # each dry orchestrator run's wall time: the suite summary flags a slowdown (infra/suite_modal)


@pytest.fixture(scope="session", autouse=True)
def _record_dry_run_times(record_testsuite_property):
    yield
    if DRY_RUN_S:
        record_testsuite_property("dry_run_s", ",".join(f"{s:.1f}" for s in DRY_RUN_S))


def _run(home: Path, rid: str, plan: dict, crash: str | None = None,
         timeout_s: int = 600) -> subprocess.CompletedProcess:  # noqa: F811
    # a ceiling, not a target: a dry run takes 60-200 s alone and longer on a loaded shard (2026-12-04: three suites'
    # setups timed out at 240 s while the same runs passed elsewhere)
    f = home.parent / f"plan-{rid}.json"
    f.write_text(json.dumps(plan))
    env = {**_env(home), "ARC_KLOOP_PLAN": str(f), **({"ARC_KLOOP_CRASH": crash} if crash else {}),
           "ARC_MOCK_SPEED": "0", "ARC_DRY_POLL": "0.05"}  # these tests read the record, nobody watches the board
    t0 = time.time()
    try:
        return subprocess.run([sys.executable, "-m", "arc.orchestrator", rid], cwd=home, env=env, timeout=timeout_s,
                              capture_output=True, text=True)
    finally:
        DRY_RUN_S.append(time.time() - t0)


def _k(home, rid, kind):  # noqa: F811
    return [r for r in _stream(home, rid, "kloop") if r["kind"] == kind]


def _dones(home, rid) -> dict:  # noqa: F811
    return {r["task"]: r for r in _k(home, rid, "task_done")}


def _git(cwd, *a) -> str:
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout


def _kernels(home, rid) -> dict:  # noqa: F811
    """{site slug: kernel header} on the integration branch at the end."""
    br = f"run/{rid}/integration"
    out = {}
    for f in _git(home, "ls-tree", "-r", "--name-only", br).split():
        if re.fullmatch(r"arc_kernels/[^/]+/kernel\.py", f):
            out[f.split("/")[1]] = json.loads(_git(home, "show", f"{br}:{f}").splitlines()[0][8:])
    return out


def _outcome(home, rid) -> dict:  # noqa: F811
    """What a run decided, without clock times, commits or profile numbers: equal runs are equal here."""
    keep = ("site", "round", "verdict", "attempt_no", "gain_pct", "before_us", "after_us", "claim", "base_kernel")
    stop = _k(home, rid, "stop")[-1]
    return {"tasks": [{k: r.get(k) for k in ("task", *keep)} for r in _k(home, rid, "task_done")],
            "kernels": _kernels(home, rid), "stop": {k: stop[k] for k in ("verdict", "closed", "open", "rounds")},
            "ended": [(r["kind"], r["site"], r.get("how")) for r in _stream(home, rid, "kloop")
                      if r["kind"] in ("gap_closed", "gap_stopped", "gap_reopened")]}


# ---- the whole loop ---------------------------------------------------------------------------------------------------
PLAN = {MOE: [{"kind": "good", "cut": 0.4}, {"kind": "wrong", "cut": 0.6, "claim": 2.0}, {"kind": "good", "cut": 0.5},
              {"kind": "fake", "claim": 3.0}, {"kind": "regress", "cut": 0.3, "in_mix": 6.0}, {"kind": "good", "cut": 0.3}],
        ATT: [{"kind": "good", "cut": 0.5}, {"kind": "drift", "cut": 0.5}, {"kind": "regress", "cut": 0.3, "in_mix": 1.6},
              {"kind": "crash"}, *NONE],
        GEMM: [{"kind": "good", "cut": 0.3}, *NONE * 4], MERGE: NONE * 4, TOPK: NONE,
        "authors": {ATT: ["wrong"]}}


@pytest.fixture(scope="module")
def whole(home):  # noqa: F811
    rid = _create(home, _spec(max_rounds=30))
    p = _run(home, rid, PLAN)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return rid


def test_tasks_start_from_the_profile_and_nobody_asked(home, whole):  # noqa: F811
    kar = _stream(home, whole, "kar")
    asked = [r for r in kar if r["kind"] == "kar_requested"]
    assert asked and all(r["via"] == "kernel-loop" for r in asked)  # no agent's spool asked for one
    assert not [r for r in _stream(home, whole, "spool") if r.get("cmd") == "kar"]
    first = _k(home, whole, "round_start")[0]
    lost = [s["lost_s_per_h"] for s in first["ranked"]]
    assert lost == sorted(lost, reverse=True) and first["picks"] == [s["site"] for s in first["ranked"][:2]] == [ATT, MOE]
    rep = (home / "runs" / whole / "report.md").read_text()
    assert "kar ran no kernel tasks" not in rep and "The kernel loop wrote" in rep


def test_four_or_more_rounds_each_from_the_last_best(home, whole):  # noqa: F811
    assert len(_k(home, whole, "round_done")) >= 4
    merged = [r for r in _k(home, whole, "task_done") if r["verdict"] == "merged" and r["site"] == MOE]
    assert len(merged) == 3 and all(r["gain_pct"] > 4 for r in merged)  # each well over the 2% a task needs
    tasks = {r["task"]: r for r in _k(home, whole, "task")}
    best = "engine"  # each task's baseline is the kernel of the last merge on that site, whatever was tried in between
    for r in [x for x in _k(home, whole, "task_done") if x["site"] == MOE]:
        assert tasks[r["task"]]["base_kernel"] == best
        best = r["kernel_sha"] if r["verdict"] == "merged" else best
    # and the planted gains multiply: (1 - 0.4)(1 - 0.5)(1 - 0.3) of the template's gap is left, nothing else
    k = _kernels(home, whole)["fused-moe-mxfp4-kernel"]
    assert k["gap"] == pytest.approx(0.6 * 0.5 * 0.7, rel=1e-6) and k["kl_add"] == 0 and k["in_mix"] == 1.0
    assert _kernels(home, whole)["flash-fwd-splitkv-kernel"]["gap"] == pytest.approx(0.5)


def test_the_planted_failures_are_caught(home, whole):  # noqa: F811
    d = [r for r in _k(home, whole, "task_done") if r["site"] == MOE]
    assert [r["verdict"] for r in d[:6]] == ["merged", "rejected", "merged", "rejected", "rolled_back", "merged"]
    assert "wrong results" in d[1]["reason"] and "nearby" in d[1]["reason"]  # right on every scored size, wrong nearby
    assert "fake speedup: kar claimed 3.00x" in d[3]["reason"] and abs(d[3]["gain_pct"]) < 2
    a = [r for r in _k(home, whole, "task_done") if r["site"] == ATT]
    assert [r["verdict"] for r in a[:4]] == ["merged", "rejected", "rolled_back", "not_run"]
    assert "points below the reference's" in a[1]["reason"] and a[1]["gain_pct"] > 20  # a real speedup, refused by its score
    crashed = [r for r in _stream(home, whole, "kar") if r["kind"] == "kar_verdict" and r["agent"] == a[3]["task"]]
    assert len(crashed) == 2 and {r["status"] for r in crashed} == {"failed"}  # run again once, then given up
    assert [r["site"] for r in _k(home, whole, "reference_refused")] == [ATT]  # a wrong reference, caught and redone
    plants = [p for r in _k(home, whole, "optest") if r["passed"] for p in r["plants"].values()]
    assert plants and all(p["rejected"] for p in plants)


def test_regressions_are_rolled_back(home, whole):  # noqa: F811
    br = f"run/{whole}/integration"
    done = {r["site"]: r for r in _k(home, whole, "task_done") if r["verdict"] == "rolled_back"}
    assert set(done) == {MOE, ATT}  # the large one by the integration gate, the small one by the site's own re-measurement
    assert "interactivity" in done[MOE]["reason"] and "worse once merged" in done[ATT]["reason"]
    log = _git(home, "log", "--oneline", br)
    assert log.count("Revert") >= 2
    st = _k(home, whole, "rollback_started")
    assert len(st) == 1 and st[0]["numbers"]["gain_pct"] < 0
    assert any(r["tag"].endswith("-rollback") for r in _k(home, whole, "remeasured"))  # measured again after the rollback
    lv = {r["lever"]: r for r in _stream(home, whole, "levers") if r["kind"] == "lever_status"}
    assert all(v["status"] == "failed" for k, v in lv.items() if any(t["lever"] == k and t["task"] in (
        done[MOE]["task"], done[ATT]["task"]) for t in _k(home, whole, "task")))


def test_floors_and_gaps_are_measured_again_after_every_merge(home, whole):  # noqa: F811
    profs = {p["id"]: p for p in _k(home, whole, "profile")}
    for r in _k(home, whole, "task_done"):
        if r["verdict"] == "merged":
            p = profs[r["profile"]]
            assert p["floor_probed"] and all(s["floors"] for s in p["sites"])
            assert r["all_after_us"] < r["all_before_us"]
    starts = _k(home, whole, "round_start")
    assert all(profs[s["profile"]]["commit"] == s["base"] for s in starts)  # a round never ranks on another engine's profile


def test_the_end_is_numbers_not_an_opinion(home, whole):  # noqa: F811
    stop = _k(home, whole, "stop")[-1]
    assert stop["verdict"] in ("gaps_remain", "all_at_floor")
    for x in stop["open"]:
        assert isinstance(x["lost_s_per_h"], float) and x["measured_us"] > 0 and x["how"]
    for r in _stream(home, whole, "kloop"):
        if r["kind"] in ("gap_closed", "gap_stopped"):
            assert r["profile"] and r["measured_us"] > 0 and isinstance(r["attempts"], list)
            assert not re.search(r"at (the|its) limit|optimal|good enough", r["why"])
    np = [r for r in _k(home, whole, "gap_stopped") if r["how"] == "no_progress"]
    assert np and all(len(r["attempts"]) >= 3 and "needed 2%" in r["why"] for r in np)
    every = {s["site"] for s in _k(home, whole, "profile")[-1]["sites"] if s["family"] in ("gemm", "moe", "attention", "sampling")}
    assert every == {x["site"] for x in stop["open"]} | {x["site"] for x in stop["closed"]}  # no kernel gap is left unsaid


def test_the_record_is_whole(home, whole):  # noqa: F811
    code = "import json,sys; from arc import ledger, runs; print(json.dumps([ledger.verify(sys.argv[1]), runs.detail(sys.argv[1])], default=str))"
    out = subprocess.run([sys.executable, "-c", code, whole], cwd=home, env=_env(home), capture_output=True, text=True, check=True)
    chains, detail = json.loads(out.stdout)
    assert all(c["ok"] for c in chains.values()) and detail["status"] == "done"


# ---- the loop closes gaps it can close ----------------------------------------------------------------------------------
def test_every_gap_at_its_floor_ends_the_loop_with_the_measurements(home):  # noqa: F811
    rid = _create(home, _spec(min_lost_s_per_h=0, floor_tol=0.1))
    cut = [{"kind": "good", "cut": 0.97}] * 2
    p = _run(home, rid, {s: cut for s in (MOE, ATT, GEMM, MERGE, TOPK)})
    assert p.returncode == 0, p.stderr[-2000:]
    stop = _k(home, rid, "stop")[-1]
    assert stop["verdict"] == "all_at_floor", stop
    assert {x["site"] for x in stop["closed"]} == {MOE, ATT, GEMM, MERGE, TOPK}
    assert all(x["ratio"] <= 1.10 for x in stop["closed"]) and not stop["open"]


def test_an_engine_nobody_mapped_gets_mapped_then_tasked(home):  # noqa: F811
    rid = _create(home, _spec(max_rounds=1))
    p = _run(home, rid, {"trace": "after_map", **{s: [{"kind": "good", "cut": 0.5}] for s in (MOE, ATT)}})
    assert p.returncode == 0, p.stderr[-2000:]
    m = _k(home, rid, "site_map")
    assert len(m) == 1 and m[0]["ok"] and MOE in m[0]["sites"]
    profs = _k(home, rid, "profile")
    assert not any(s["traced"] for s in profs[0]["sites"]) and all(s["traced"] for s in profs[1]["sites"])
    assert {r["verdict"] for r in _k(home, rid, "task_done")} == {"merged"}  # tasks only after the engine was traced


BLOCK = "moe_block"


def test_groupings_are_searched_like_any_kernel(home):  # noqa: F811
    """A region of two ops next to its ops: the fused kernel wins by measurement; when it stops improving, taking an op back
    out is tried too, and refused by measurement. Every decision names its approach."""
    rid = _create(home, _spec(max_rounds=8, max_open=2, min_lost_s_per_h=2.5, no_progress_rounds=2))
    plan = {"regions": {BLOCK: [MOE, GEMM]}, BLOCK: [{"kind": "good", "cut": 0.75}, *NONE * 3], MOE: [{"kind": "good", "cut": 0.1}] * 4,
            GEMM: NONE * 4, ATT: NONE * 3}
    p = _run(home, rid, plan)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-2000:]
    d = [(r["site"], r["approach"], r["verdict"]) for r in _k(home, rid, "task_done")]
    assert (BLOCK, "fusion", "merged") in d
    for s in _k(home, rid, "round_start"):  # an op and the region around it are never open together
        assert not ({BLOCK} < set(s["picks"]) and {MOE, GEMM} & set(s["picks"])), s["picks"]
        assert all(s["arms"][x]["approach"] in ("kernel", "fusion", "split") and s["arms"][x]["value"] > 0 for x in s["picks"])
    last = {s["site"] for s in _k(home, rid, "profile")[-1]["sites"]}
    assert BLOCK in last and not {MOE, GEMM} & last  # one kernel now: its ops do not run any more
    split = [r for r in _k(home, rid, "task_done") if r["approach"] == "split"]
    assert split and all(r["verdict"] in ("rejected", "no_candidate", "neutral") for r in split)
    assert any("slower" in r["reason"] for r in split)
    lv = {}
    for r in _stream(home, rid, "levers"):
        lv.setdefault(r["lever"], {}).update(r)
    merged = [v for v in lv.values() if v["status"] == "merged"]
    assert merged and all(v["approach"] in ("kernel", "fusion", "split") and v["gain_pct"] > 0 for v in merged)


def test_the_board_and_the_team(home, whole):  # noqa: F811
    posts = _k(home, whole, "post")
    assert len(posts) == len(_k(home, whole, "task_done")) and all(p["approach"] == "kernel" for p in posts)
    last = _k(home, whole, "task")[-1]
    text = _git(home, "show", f"{last['commit']}:{last['rel']}/DESCRIPTION.md")
    assert "The board:" in text and any(ln.startswith(f"- {MOE} (kernel): merged, +") for ln in text.splitlines())
    assert all(r["lanes"] == 3 for r in _stream(home, whole, "kar") if r["kind"] == "kar_requested")


def test_checks_run_on_the_engines_own_inputs(home, whole):  # noqa: F811
    t = _k(home, whole, "task")[0]
    assert "recorded inputs" in _git(home, "show", f"{t['commit']}:{t['rel']}/DESCRIPTION.md")
    assert "recorded.npz" in _git(home, "ls-tree", "--name-only", f"{t['commit']}:{t['rel']}").split()
    timed = [x for r in _k(home, whole, "optest") for x in r["timing"] or []]
    assert timed and all(x["real_us"] > 0 and x["random_us"] > 0 for x in timed)


def test_budget_ends_the_loop_with_the_open_gaps(home):  # noqa: F811
    # fast mode: this test is about the loop's own budget stop, sized for the old default's cheaper points. With the
    # standard mode (3,600 s per point, the default since 2026-12-03) $40 runs out before the loop starts.
    rid = _create(home, {**_spec(budget_usd=40), "workload": {"conc": [1, 8], "mode": "fast"}})
    _run(home, rid, PLAN)
    stop = _k(home, rid, "stop")[-1]
    assert stop["verdict"] == "budget" and stop["open"] and stop["spent_usd"] <= 40
    assert len(_k(home, rid, "task_done")) >= 1


def test_a_kar_that_cannot_run_is_not_evidence_about_a_gap(home):  # noqa: F811
    rid = _create(home, _spec(max_rounds=6, min_lost_s_per_h=12))
    _run(home, rid, {s: [{"kind": "crash"}] * 9 for s in (MOE, ATT)})
    assert {r["verdict"] for r in _k(home, rid, "task_done")} == {"not_run"}
    g = {r["site"]: r for r in _k(home, rid, "gap_stopped") if r["how"] != "too_small"}
    assert g and all(r["how"] == "could_not_run" and r["attempts"] == [] and len(r["failures"]) == 3 for r in g.values())
    assert {x["site"] for x in _k(home, rid, "stop")[-1]["open"]} >= set(g)  # still open, in so many words


# ---- a stale profile ------------------------------------------------------------------------------------------------------
STALE = r'''
import subprocess, sys
from pathlib import Path
from arc import agents
from arc.orchestrator import Orchestrator
o = Orchestrator(sys.argv[1])
o.anchor.load()
o.round_no = 1
first = o.kloop.profile()
integ, _ = o.integration()
d = Path(integ) / "arc_levers"
d.mkdir(exist_ok=True)
(d / "other.json").write_text('{"slug": "other", "phase": "attention", "gap_cut": 0.5}')  # the engine moves under the loop
subprocess.run(["git", "add", "--sparse", "arc_levers"], cwd=integ, check=True)
subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "someone else's change"], cwd=integ, check=True)
second = o.kloop.profile()
third = o.kloop.profile()
att = lambda p: next(s["us"] for s in p["sites"] if s["site"] == "flash_fwd_splitkv_kernel")
import json
print(json.dumps({"first": first["commit"], "second": second["commit"], "head": agents.head(integ), "third": third["id"] == second["id"],
                  "us": [att(first), att(second)], "stale": [r["why"] for r in o.kloop.recs("profile_stale")],
                  "base_is_new": o.baseline()["engine_commit"] == agents.head(integ)}))
'''


def test_a_stale_profile_is_measured_again(home):  # noqa: F811
    from arc.tests.test_acceptance_dsv41 import _script
    rid = _create(home, _spec(max_rounds=1))
    _run(home, rid, {s: NONE for s in (MOE, ATT, GEMM, MERGE, TOPK)})
    p = subprocess.run([sys.executable, "-c", STALE, rid], cwd=home, env=_env(home), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["first"] != r["second"] == r["head"] and r["third"] and r["base_is_new"]
    assert len(r["stale"]) == 1 and "the engine moved" in r["stale"][0]
    assert r["us"][1] < 0.9 * r["us"][0]  # the new profile has the other change's time, not the old number
    assert _script  # (same helper as the other orchestrator tests)


# ---- killed orchestrators ---------------------------------------------------------------------------------------------------
# two kernels, three rounds: a gain, a wrong and a fake kernel, then a regression taken back next to a gain
KILL_PLAN = {MOE: [{"kind": "good", "cut": 0.3}, {"kind": "wrong", "cut": 0.6}, {"kind": "regress", "cut": 0.3, "in_mix": 1.6}],
             ATT: [{"kind": "good", "cut": 0.3}, {"kind": "fake", "claim": 3.0}, {"kind": "good", "cut": 0.3}], "authors": {ATT: ["wrong"]}}
KILL_SPEC = dict(max_rounds=3, min_lost_s_per_h=7)  # only these two kernels are large enough
# each kill is two runs (about 40 s). The default set has one kill per kind of step; ARC_ALL_KILLS=1 adds the rest (about 10 min)
POINTS = ["kloop/task:2", "kar/kar_started:1", "jobs/job_requested:4", "kloop/optest:1", "gate/gate_started:1",
          "loop/integration_merge:1", "loop/integration:1", "kloop/rollback_started:1", "kloop/remeasured:1"]
if os.environ.get("ARC_ALL_KILLS"):
    POINTS += ["kloop/round_start:1", "kloop/reference_refused:1", "kloop/made:1", "gate/gate_verdict:1", "kloop/task_done:1",
               "kloop/profile:1", "kloop/round_done:1", "kar/kar_verdict:1", "loop/integration_started:1"]


@pytest.fixture(scope="module")
def unkilled(home):  # noqa: F811
    rid = _create(home, _spec(**KILL_SPEC))
    p = _run(home, rid, KILL_PLAN)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return _outcome(home, rid)


@pytest.mark.parametrize("point", POINTS)
def test_killed_anywhere_it_resumes_where_it_was(home, unkilled, point):  # noqa: F811
    rid = _create(home, _spec(**KILL_SPEC))
    p = _run(home, rid, KILL_PLAN, crash=point)
    assert p.returncode == -9, f"the kill at {point} never happened: {p.stdout[-800:]}"
    p = _run(home, rid, KILL_PLAN)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    got = _outcome(home, rid)
    for k in unkilled:
        assert got[k] == unkilled[k], f"{point}: {k}"
    merged = [r for r in _k(home, rid, "task_done") if r["verdict"] == "merged"]
    assert len(merged) == len({r["task"] for r in merged}) and len(_k(home, rid, "task_done")) == len(_dones(home, rid))


def test_killed_again_and_again_it_still_gets_there(home, unkilled):  # noqa: F811
    rid = _create(home, _spec(**KILL_SPEC))
    kills = 0
    for point in ("kloop/task:2", "gate/gate_started:2", "loop/integration_merge:2", "kloop/rollback_started:1"):
        kills += _run(home, rid, KILL_PLAN, crash=point).returncode == -9
    assert kills >= 3
    p = _run(home, rid, KILL_PLAN)
    assert p.returncode == 0, p.stderr[-2000:]
    got = _outcome(home, rid)
    assert got["kernels"] == unkilled["kernels"] and got["stop"] == unkilled["stop"]


# ---- together with the agents' lanes, and off by default ----------------------------------------------------------------------
def test_structural_levers_are_proposed_with_numbers_and_the_lanes_take_them(home):  # noqa: F811
    # the money ends the run: the kernel round ends at about $70 of simulated spend, so $100 ends it in the first lane
    # round, once the lanes have taken the loop's levers (with $250 it ran six lane rounds: 116 s here, 203-265 s on Modal)
    rid = _create(home, {**_spec(lanes={}, max_rounds=1, min_lost_s_per_h=1), "budget_usd": 100})
    p = _run(home, rid, PLAN)
    assert p.returncode == 0, p.stderr[-2000:]
    items = _k(home, rid, "structural")[0]["items"]
    causes = {i["cause"]: i for i in items}
    assert {"stall", "schedule", "batching", "fusion", "megakernel", "host", "prefetch", "balance", "tokens_per_step"} <= set(causes)
    assert all(i["lost_s_per_h"] is None or i["lost_s_per_h"] >= 0 for i in items)
    assert causes["tokens_per_step"]["lost_s_per_h"] is None  # not measured: proposed as a measurement, with no gain
    prop = [r for r in _stream(home, rid, "levers") if r["kind"] == "lever_proposed" and r.get("source") == "kernel-loop"
            and r["status"] == "proposed"]
    assert prop and {r["lane"] for r in prop} <= {"kernels", "step", "sched", "runtime", "specdec", "arith"}
    staffed = {r["lever"] for r in _stream(home, rid, "agents") if r["kind"] == "agent_start"}
    assert staffed & {r["lever"] for r in prop}  # the normal lanes work on them, through the normal gate
    d = [r for r in _stream(home, rid, "loop") if r["kind"] == "round_done"]
    assert d and len(_k(home, rid, "round_done")) == 1


def test_off_by_default(home):  # noqa: F811
    rid = _create(home, {"model": "openai/gpt-oss-20b", "budget_usd": 60, "timeline_h": 20, "dry_run": True, "workload": {"conc": [8]}})
    subprocess.run([sys.executable, "-m", "arc.orchestrator", rid], cwd=home, env=_env(home), check=True, timeout=600)
    assert not (home / "runs" / rid / "ledger" / "kloop.jsonl").exists()
    assert not any(str(r.get("via")) == "kernel-loop" for s in ("kar", "jobs") for r in _stream(home, rid, s))
    assert os.path.exists(home / "runs" / rid / "report.md")


# ---- the real kar path, up to the driver's command --------------------------------------------------------------------------
REAL = r'''
import json, sys, time
from pathlib import Path
import arc.orchestrator as om
from arc import agents, gpu_jobs, ledger
o = om.Orchestrator(sys.argv[1])
o.anchor.load()
launch = Path(o.dir) / "fake_launch.py"
launch.write_text("")
seen = {}
def driver(rid, agent, run_dir, cmd, sock):  # in place of the sandboxed driver: a kar run that ends with a result
    seen.update(agent=agent, run_dir=str(run_dir), cmd=[str(c) for c in cmd], sock=str(sock))
    out = Path(run_dir) / "run"
    out.mkdir(parents=True, exist_ok=True)
    cand = out / "candidates" / "c1" / "kernel.py"
    code = ("from pathlib import Path; p = Path(%r); p.parent.mkdir(parents=True); p.write_text('def kernel_fn(x, w):\\n    return x\\n'); "
            "Path(%r).write_text(%r)" % (str(cand), str(out / "result.json"), json.dumps({"speedup": 1.4, "candidate": str(cand)})))
    return [sys.executable, "-c", code]
agents.kar_driver_argv = driver
req = next(r for r in o.read("kar") if r["kind"] == "kar_requested")
o._start_kar({**req, "request": "k-real-1"}, launch)
p = o.kar_runs["k-real-1"]["proc"]
p.wait(30)
o.kar_runs["k-real-1"]["t0"] = time.time()
o.serve_kar()
v = [r for r in o.read("kar") if r["kind"] == "kar_verdict" and r["request"] == "k-real-1"][-1]
signed = [r for r in o.read("kar") if r["kind"] == "kar_task" and r["request"] == "k-real-1"]
task = Path(om.ROOT) / signed[0]["task_dir"]
t = o.kloop.last("task", task=req["agent"])
made = o.kloop.take(t, "k-real-1", v)
o.kloop.rec("made", task="kt-r9-outside", request="x", claim=None, sha256=None, why="")
bad = o.kloop.take({**t, "task": "kt-r9-outside"}, "k-real-1", {**v, "candidate": "/etc/passwd"})
print(json.dumps({"cmd": seen["cmd"], "agent": seen["agent"], "verdict": {k: v.get(k) for k in ("status", "speedup", "candidate")},
                  "files": sorted(p.name for p in task.iterdir()), "signature_ok": gpu_jobs.verify(
                      {k: x for k, x in signed[0].items() if k not in ("mac", "t")}, gpu_jobs.public_hex()),
                  "made": made["sha256"] is not None, "bad": [bad["sha256"], bad["why"]]}))
'''


def test_a_loop_task_goes_through_the_real_kar_start(home):  # noqa: F811
    """Not a GPU run: the real request, snapshot, signature, driver start and judging, with the driver's command replaced."""
    rid = _create(home, _spec(max_rounds=1))
    _run(home, rid, {s: NONE for s in (MOE, ATT, GEMM, MERGE, TOPK)})
    p = subprocess.run([sys.executable, "-c", REAL, rid], cwd=home, env=_env(home), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2500:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["agent"].startswith("kt-r1-") and "orchestrate" in r["cmd"] and "--data-only" in r["cmd"] and r["cmd"].count("--forbid") == 2
    assert {"task.toml", "spec.json", "reference.py", "baseline.py", "task.sig", "task.manifest.json"} <= set(r["files"])
    assert r["cmd"][r["cmd"].index("--lanes") + 1] == "3"  # a team of three on the task, with kar's own board
    assert r["signature_ok"] and r["verdict"]["status"] == "ok" and r["made"]
    assert r["bad"][0] is None and "outside its run folder" in r["bad"][1]
