"""A run never keeps a merge its integration gate did not decide (the lead, 2026-12-02): a stop, the budget, a yield
or a crash during a round's integration gate reverts that round's merges; a run killed mid-gate has them reverted on
resume; the steering merge lock ends with the abort, so the owner can veto again."""
from __future__ import annotations

from arc.tests.test_acceptance_dsv41 import _script, home  # noqa: F401  (the fixture)

SCENARIO = r'''
import subprocess
from pathlib import Path
import arc.orchestrator as om
from arc import agents, ledger, review, steering
review.status = lambda rid, v: {"clear": True, "blocking": [], "negative_control": "n/a", "accepted": []}
o.steer.propose_merge = lambda rnd, ready: ready
o.steer.acted = lambda *a, **k: None
o.round_no = 3
integ, branch = o.integration()
base = agents.head(integ)
lane, lbranch = agents.worktree(o.rid, "lane-x", base, sparse=o.sparse)
(Path(lane) / "lane_change.txt").write_text("a lane's gated change\n")
subprocess.run(["git", "add", "--sparse", "lane_change.txt"], cwd=lane, check=True)
subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "lane change"], cwd=lane, check=True)
v = {"lever": "L1: a gated lane change", "commit": agents.head(lane), "agent": "lane-x", "branch": lbranch,
     "verdict": "confirmed"}
o.set_lever(v["lever"], "confirmed", evidence="gated alone")
def stopped(*a, **k):
    raise om.Halt("stopped", "the owner pressed Stop during the integration gate")
o.engine_job = stopped
if MODE == "no_fix":  # the negative control: the old behaviour (nothing undone on a halt)
    o.abort_integration = lambda *a, **k: None
if MODE == "crash":  # killed mid-gate: no handler ran at all; the next orchestrator finds the open round
    o.abort_integration = lambda *a, **k: None
halted = None
try:
    o.integrate([v])
except om.Halt as h:
    halted = h.kind
if MODE == "crash":
    del o.abort_integration  # a fresh orchestrator's own method
    o.recover_integration()
tree = subprocess.run(["git", "ls-tree", "-r", "--name-only", "HEAD"], cwd=integ, capture_output=True, text=True).stdout
loop = [r["kind"] for r in ledger.read(o.rid, "loop")]
print(json.dumps({"halted": halted, "change_in_integration": "lane_change.txt" in tree.split(),
                  "loop": loop, "lever": o.lever_states()[v["lever"]].get("status"),
                  "lock": steering.merging(o.rid), "history_kept": base != agents.head(integ)}))
'''


def _run(home, mode):  # noqa: F811
    from arc.tests.test_launcher_dry import _create
    rid = _create(home, {"model": "openai/gpt-oss-20b", "dry_run": True, "workload": {"conc": [8]}})
    return _script(home, rid, f"MODE = {mode!r}\n" + SCENARIO)


def test_a_halt_during_the_integration_gate_reverts_the_rounds_merges(home):  # noqa: F811
    res = _run(home, "fix")
    assert res["halted"] == "stopped"
    assert not res["change_in_integration"]  # the ungated merge is gone from the integration branch
    assert res["history_kept"]  # by a revert commit: nothing rewritten or deleted
    assert res["loop"][-3:] == ["integration_started", "integration_merge", "integration_aborted"]
    assert res["lever"] == "confirmed"  # it integrates again later, or the owner vetoes it now
    assert res["lock"] == {}


def test_the_negative_control_keeps_the_ungated_merge_without_the_fix(home):  # noqa: F811
    res = _run(home, "no_fix")
    assert res["halted"] == "stopped" and res["change_in_integration"]  # the bug this guards against
    assert "integration_aborted" not in res["loop"]


def test_a_run_killed_mid_gate_has_the_merges_reverted_on_resume(home):  # noqa: F811
    res = _run(home, "crash")
    assert not res["change_in_integration"] and res["loop"][-1] == "integration_aborted"
    assert res["lever"] == "confirmed"
