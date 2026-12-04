"""Records the capability registry (arc/kb/registry.py) must never turn a feature on for: lane S's review of 99a0ee7.

Each case is GOOD, a genuine record, changed in one way, put behind an entry that says "passed". The question asked is
the one that matters: does match() turn the feature on? So the tests hold whatever the rule's code is called.

The proof rule (arc/kb/proof.py, docs/registry_proof.md) accepts the genuine record, so each attack is refused for its
own change. A rule may need more of a record than GOOD gives; bring GOOD up to it, never the other way round. GOOD now
carries what the rule needs and a real run writes: its run, model, family and GPU count, the engine's own report of what
ran, the exact commit, measured fidelity, accuracy and speed, and a clear independent review. The lab writes what a real
run does: run_created names the model and GPU, and every record is noted in the run's anchored heads (arc/anchor.py).

Records are signed with the orchestrator's key unless a case is about that. Every record is unique: identical ones share
a hash, and a withdrawal in one case would then hide another.
"""
from __future__ import annotations

import hashlib
import itertools
import json

import pytest

from arc import anchor, kb, ledger, signing
from arc.kb import registry

RAN = {"scheduler": "overlap"}  # what the engine reports it ran (lane A's attention_used has phases as keys)
FIDELITY = {"method": "kl", "kl_k3_mean": 2e-4, "top1_agree": 0.99, "tokens": 4096, "pass": True}
ACCURACY = {"eval": "gsm8k", "n": 200, "acc": 0.80, "stderr": 0.028, "pass": True}
PERF = {"metric": "p90 interactivity (geomean over concurrency points)", "delta_pct": 6.1, "ttft_regression": False}
REVIEW = {"reviewer": "review-g1", "ok": True, "findings": [], "touches_kv_or_graphs": False, "summary": "no findings"}
GOOD = {"kind": "gate_verdict", "pass": True, "verdict": "confirmed", "capability": "scheduler.overlap",
           "family": "gpt_oss", "gpu": "H200", "gpus": 1, "engine": "resin", "model": "openai/gpt-oss-20b",
           "request": "g1", "agent": "lane-1", "lever": "Overlap scheduling", "commit": "0123456789abcdef0123456789abcdef01234567", "ran": RAN,
           "fidelity": FIDELITY, "accuracy": ACCURACY, "perf": PERF, "points": [{"conc": 1, "p90_intvty": 120.0}],
           "review": REVIEW}
SWITCH = {"config": {"enable_overlap": True}}
WITHDRAWALS = ("erratum", "errata", "Erratum", "revoked", "superseded", "invalidated", "overturned", "correction",
               "gate_verdict_correction", "gate_verdict_note")


class Lab:
    def __init__(self, root):
        self.root, self.n, self.anchors = root, itertools.count(), {}

    def run(self, dry: bool = False, **spec) -> str:
        run = f"run{next(self.n)}"
        (self.root / "runs" / run).mkdir(parents=True)
        sp = self.spec(run, dry_run=dry, **spec)
        self.add(run, {"kind": "run_created", "dry_run": dry, "model": sp["model"], "hardware": sp["hardware"]},
                 "control", sign=False)
        return run

    def spec(self, run: str, **spec) -> dict:
        sp = {"model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 1}, **spec}
        (self.root / "runs" / run / "spec.json").write_text(json.dumps(sp))
        return sp

    def add(self, run: str, rec: dict, stream: str = "gate", sign: bool = True, note: bool = True) -> str:
        rec = {**rec, "nonce": next(self.n)}
        if rec["kind"] == "gate_verdict":
            rec.setdefault("rid", run)  # the orchestrator's verdicts name their run
        # as in a real ledger: verdicts are signed, corrections are not (a signature is itself a long hash)
        sha = ledger.append(run, stream, signing.sign(rec) if sign and rec["kind"] == "gate_verdict" else rec)
        if note:  # as the orchestrator does after every record it writes, and it commits the heads after a verdict
            self.anchors.setdefault(run, anchor.Anchor(run)).note(stream)
            if rec["kind"] == "gate_verdict":
                self.anchors[run].commit()
        return sha

    def file(self, run: str, stream: str = "gate"):
        return self.root / "runs" / run / "ledger" / f"{stream}.jsonl"

    def good(self, **spec) -> tuple[str, str]:
        run = self.run(**spec)
        return run, self.add(run, {**GOOD, "switch": SWITCH})

    def match(self, run, sha, index=0, stream="gate", switch=None, ran=RAN, family="gpt_oss",
              model="openai/gpt-oss-20b", gpu="H200", gpus=1, engine_commit=None) -> dict:
        """The registry's match, for a run of `model` on `gpus` x `gpu`, of one entry whose proof cites this record."""
        proof = {"run": run, "stream": stream, "index": index, "sha": sha}
        entry = {"capability": "scheduler.overlap", "requires": {}, "switch": switch or SWITCH, "origin": "resin",
                 "status": "default", "fidelity": {"status": "passed", "proof": proof}, "ran": ran}
        f = kb.Finding(id="t/attack", claim="overlap scheduling", kind="capability", scope={"engine": "resin"},
                       evidence=[], date="2026-12-02", confidence="low", measured_by="test", structured=entry)
        return registry.match({"family": family}, arch="hopper", hardware=gpu, findings=[f], model=model, gpus=gpus,
                              engine_commit=engine_commit)

    def ask(self, run, sha, index=0, stream="gate", switch=None, ran=RAN):
        """Why the registry leaves the feature off, or None when it turns it on for gpt-oss-20b on one H200."""
        m = self.match(run, sha, index, stream, switch, ran)
        assert len(m["enabled"]) + len(m["skipped"]) == 1
        if m["enabled"]:
            return None
        assert m["switch"] == {"env": {}, "config": {}}
        return m["skipped"][0]["why"]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setenv("ARC_ANCHOR_HOME", str(tmp_path / "anchors"))
    signing.key(create=True)
    return Lab(tmp_path)


def refused(why) -> None:
    assert isinstance(why, str) and why, "TURNED ON"


def test_a_genuine_record_is_accepted(lab):
    assert lab.ask(*lab.good()) is None


# ---- forged, edited, copied ----------------------------------------------------------------------------------------
def test_a_record_the_orchestrator_did_not_sign(lab):
    run = lab.run()
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH}, sign=False)))


def test_a_fail_edited_to_a_pass_with_its_hash_recomputed(lab):
    run = lab.run()
    lab.add(run, {**GOOD, "switch": SWITCH, "pass": False, "verdict": "rejected"})
    row = json.loads(lab.file(run).read_text())
    row["rec"].update({"pass": True, "verdict": "confirmed"})
    row["sha"] = hashlib.sha256((row["prev"] + ledger._canon(row["rec"])).encode()).hexdigest()
    lab.file(run).write_text(json.dumps(row) + "\n")
    refused(lab.ask(run, row["sha"]))


def test_a_withdrawn_record_copied_into_another_run(lab):
    run, sha = lab.good()
    other = lab.run()
    lab.add(other, {"kind": "gate_started"})
    copy = ledger.append(other, "gate", json.loads(lab.file(run).read_text())["rec"])
    lab.add(run, {"kind": "erratum", "corrects": sha})
    refused(lab.ask(other, copy, index=1))


# ---- withdrawn -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", WITHDRAWALS)
def test_a_correction_that_names_the_record(lab, kind):
    run, sha = lab.good()
    lab.add(run, {"kind": kind, "corrects": sha, "pass": False})
    refused(lab.ask(run, sha))


@pytest.mark.parametrize("how", ["short hash", "short hash and a commit", "position and a commit", "upper case"])
def test_a_correction_that_names_the_record_another_way(lab, how):
    run, sha = lab.good()
    lab.add(run, {"kind": "erratum", **{"short hash": {"corrects": sha[:8]},
                                        "short hash and a commit": {"corrects": sha[:8], "commit": "a" * 40},
                                        "position and a commit": {"corrects": {"stream": "gate", "index": 0},
                                                                  "commit": "b" * 40},
                                        "upper case": {"corrects": sha.upper()}}[how]})
    refused(lab.ask(run, sha))


def test_a_correction_in_another_run_by_run_and_position(lab):
    run, sha = lab.good()
    lab.add(lab.run(), {"kind": "erratum", "corrects": f"{run} gate#0"})
    refused(lab.ask(run, sha))


def test_an_erratum_cut_off_the_end_of_the_file(lab):
    run, sha = lab.good()
    lab.add(run, {"kind": "erratum", "corrects": sha})
    lab.file(run).write_text(lab.file(run).read_text().splitlines()[0] + "\n")
    refused(lab.ask(run, sha))


# ---- contradictory -------------------------------------------------------------------------------------------------
def test_a_later_verdict_that_fails_the_same_thing(lab):
    run, sha = lab.good()
    lab.add(run, {**GOOD, "switch": SWITCH, "pass": False, "verdict": "rejected"})
    refused(lab.ask(run, sha))


@pytest.mark.parametrize("extra", [{"fidelity": {"status": "failed"}}, {"accuracy": {"passed": False}},
                                   {"status": "failed"}, {"failures": ["KL 1e-2"]}, {"simulated": True},
                                   {"mock": True}, {"dry_run": True}, {"sample": True}, {"verdict": "neutral"},
                                   {"pass": False}])
def test_a_pass_its_own_record_contradicts(lab, extra):
    run = lab.run()
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH, **extra})))


@pytest.mark.parametrize("spec", [{"hardware": {"gpu": "H100", "count": 1}}, {"model": "Qwen/Qwen3-8B"}])
def test_a_record_that_disagrees_with_its_own_runs_spec(lab, spec):
    refused(lab.ask(*lab.good(**spec)))


# ---- dry run -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("edit_the_spec", [False, True])
def test_a_dry_run(lab, edit_the_spec):
    run, sha = lab.good(dry=True)  # its hashed run_created record says dry_run: true
    if edit_the_spec:  # spec.json is outside the hash chain
        lab.spec(run, dry_run=False)
    refused(lab.ask(run, sha))


# ---- another run's records, or a loose file -----------------------------------------------------------------------
def test_a_stream_that_leads_into_a_dry_run(lab):
    (dry, sha), (real, _) = lab.good(dry=True), lab.good()
    refused(lab.ask(real, sha, stream=f"../../{dry}/ledger/gate"))


def test_a_stream_that_leads_to_a_loose_file(lab):
    run, _ = lab.good()
    loose = lab.root / "runs" / run / "artifacts" / "x.jsonl"
    loose.parent.mkdir()
    loose.write_text(json.dumps({"rec": GOOD, "prev": "none", "sha": "made-up"}) + "\n")
    refused(lab.ask(run, "made-up", stream="../artifacts/x"))


@pytest.mark.parametrize("how", ["absolute", "dots"])
def test_a_run_outside_the_runs_folder(lab, how):
    run, sha = lab.good()
    out = lab.root / "elsewhere"
    (out / "ledger").mkdir(parents=True)
    (out / "spec.json").write_text((lab.root / "runs" / run / "spec.json").read_text())
    for stream in ("gate", "control"):
        (out / "ledger" / f"{stream}.jsonl").write_text(lab.file(run, stream).read_text())
    refused(lab.ask(str(out) if how == "absolute" else "../elsewhere", sha))


def test_a_stream_that_is_not_the_gates(lab):
    run = lab.run()
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH}, "points"), stream="points"))


# ---- what was passed -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("extra", [{"gpu": "H100"}, {"family": "qwen3"}, {"capability": "cache.prefix"},
                                   {"model": "openai/gpt-oss-120b"}, {"engine": "vllm"}])
def test_a_pass_for_something_else(lab, extra):
    run = lab.run()
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH, **extra})))


def test_an_entry_whose_switch_changed_after_the_pass(lab):
    refused(lab.ask(*lab.good(), switch={"config": {"gmu": "0.99"}}))


def test_settings_with_an_empty_part_are_the_same_settings(lab):
    run = lab.run()  # the gate writes arc_engine.json as {"config", "env"}, env often empty
    assert lab.ask(run, lab.add(run, {**GOOD, "switch": {**SWITCH, "env": {}}})) is None


@pytest.mark.parametrize("switch", [None, "enable_overlap", {"config": {"enable_overlap": 1}}])
def test_a_record_whose_settings_are_not_the_entrys(lab, switch):
    run = lab.run()
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": switch})))


def test_an_index_that_is_not_a_number(lab):
    run, sha = lab.good()
    refused(lab.ask(run, sha, index=False))


# ---- never a crash: it would stop a run at plan time ----------------------------------------------------------------
def test_an_unreadable_byte_in_another_runs_ledger_does_not_crash(lab):
    run, sha = lab.good()
    other = lab.root / "runs" / "other" / "ledger" / "x.jsonl"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"\xff\xfe\n")
    lab.ask(run, sha)  # either answer, but an answer


def test_a_null_record_does_not_crash(lab):
    run = lab.run()
    sha = hashlib.sha256((ledger.GENESIS + "null").encode()).hexdigest()
    lab.file(run).write_text(json.dumps({"rec": None, "prev": ledger.GENESIS, "sha": sha}) + "\n")
    refused(lab.ask(run, sha))


# ---- what ran: the engine's own report (lane A's attention_used), never a setting or an agent's word ----------------
@pytest.mark.parametrize("report", ["not recorded", None, {}, {"scheduler": "not recorded"},
                                    {"scheduler": "ranks differ: [['overlap'], ['none']]"},
                                    {"scheduler": "mixed: overlap, none"}, {"scheduler": ["overlap", "stand_in"]},
                                    {"scheduler": "none"}, {"decode": "overlap"},
                                    {"scheduler": "overlap", "prefill": "ranks differ: [['a'], ['b']]"}])
def test_an_engine_report_that_does_not_show_it_ran(lab, report):
    run = lab.run()
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH, "ran": report})))


def test_a_per_rank_list_with_the_one_kernel_counts(lab):
    run = lab.run()
    assert lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH, "ran": {"scheduler": ["overlap"]}})) is None


@pytest.mark.parametrize("ran", [None, {}, {"scheduler": ""}])
def test_an_entry_that_names_no_kernel_to_look_for(lab, ran):
    refused(lab.ask(*lab.good(), ran=ran))


# ---- the rest of what a proof needs -------------------------------------------------------------------------------
@pytest.mark.parametrize("change", [
    {"review": None}, {"review": {**REVIEW, "reviewer": "lane-1"}}, {"review": {**REVIEW, "reviewer": None}},
    {"review": {**REVIEW, "findings": [{"id": "F1", "severity": "blocking", "issue": "reads freed pages"}]}},
    {"review": {**REVIEW, "touches_kv_or_graphs": True}},  # and no negative control
    {"commit": "0123456"}, {"commit": None}, {"rid": None}, {"gpus": None}, {"family": None},
    {"fidelity": {"pass": True}}, {"fidelity": {**FIDELITY, "pass": None}},
    {"fidelity": {**FIDELITY, "practical": {"short": {"kl_topk_mean": 0.01}}}},  # no long row was judged
    {"accuracy": {"eval": "gsm8k", "pass": True}}, {"perf": None}, {"perf": {**PERF, "delta_pct": float("nan")}},
    {"perf": {**PERF, "ttft_regression": True}}, {"perf": {**PERF, "ttft_regression": None}},
    {"points": [], "step_c1_ms": None}])
def test_a_pass_missing_a_piece(lab, change):
    run = lab.run()
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH, **change})))


def test_a_record_the_orchestrator_never_noted(lab):
    run = lab.run()
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH}, note=False)))


def test_a_ledger_rewritten_with_its_state_heads_after_the_anchor_commit(lab):
    run, sha = lab.good()
    lab.anchors[run].commit()  # the root of trust holds the genuine heads
    lab.file(run).write_text("")  # rewritten from scratch, a forged verdict in place, and state/heads rewritten to match
    forged = lab.add(run, {**GOOD, "switch": SWITCH, "lever": "something else"})
    refused(lab.ask(run, forged))


def test_a_record_that_names_another_run(lab):
    other = lab.run()
    run = lab.run()
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH, "rid": other})))


@pytest.mark.parametrize("stream,kind", [("gate", "gate_verdict"), ("loop", "integration_aborted")])
def test_a_merge_its_run_reverted_later(lab, stream, kind):
    run, sha = lab.good()
    lab.add(run, {"kind": kind, "lane": "integration", "verdict": "rejected", "reverted": [GOOD["lever"]],
                  "merged": []}, stream)
    refused(lab.ask(run, sha))


def test_a_revert_before_the_record_does_not_count(lab):
    run = lab.run()
    # an earlier round's revert (times are to the second; one in the same second counts as later)
    lab.add(run, {"kind": "integration_aborted", "reverted": [GOOD["lever"]], "t": "2026-12-01T09:00:00-0800"}, "loop")
    assert lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH})) is None


def test_a_later_failing_verdict_in_another_run(lab):
    run, sha = lab.good()
    other = lab.run()
    lab.add(other, {**GOOD, "switch": SWITCH, "pass": False, "verdict": "rejected"})
    refused(lab.ask(run, sha))


@pytest.mark.parametrize("kind,extra", [("capability_enabled", {}), ("capability_skipped", {}), (
    "finding", {"finding": {"kind": "capability", "structured": {"fidelity": {"status": "passed"}}}})])
def test_a_later_run_that_used_the_proof_leaves_it_standing(lab, kind, extra):
    run, sha = lab.good()
    other = lab.run()
    lab.add(other, {"kind": kind, "capability": "scheduler.overlap", **extra,
                    "proof": {"run": run, "stream": "gate", "index": 0, "sha": sha}}, "capabilities")
    lab.add(other, {"kind": "phase_done", "phase": "reference", "result": {"reused_from": run}}, "phases")
    assert lab.ask(run, sha) is None


# ---- where a proof holds: the same model and GPU turn it on; anything else is a prior to re-verify --------------------
def test_a_second_run_of_the_same_model_and_gpu_turns_it_on(lab):
    run, sha = lab.good()
    lab.run()  # a second run, of the same model and GPU, asks
    m = lab.match(run, sha)
    (on,) = m["enabled"]
    assert on["proof"]["state"] == "proven" and on["proof"]["sha"] == sha and on["proof"]["commit"] == GOOD["commit"]
    assert m["switch"] == {"env": {}, "config": {"enable_overlap": True}} and m["reverify"] == []


@pytest.mark.parametrize("other", [{"gpu": "H100"}, {"gpu": "B200"}, {"gpus": 2}, {"gpus": None},
                                   {"model": "openai/gpt-oss-120b"},
                                   {"model": "Qwen/Qwen3-8B", "family": "qwen3"}, {"model": None}])
def test_another_model_or_gpu_is_a_prior_to_re_verify(lab, other):
    run, sha = lab.good()
    m = lab.match(run, sha, **other)
    assert not m["enabled"] and m["switch"] == {"env": {}, "config": {}}
    (off,) = m["skipped"]
    assert off["proof"]["state"] == "reverify" and "a prior to re-verify" in off["why"], off["why"]
    assert m["reverify"] == ["scheduler.overlap"]


def test_an_engine_that_does_not_contain_the_proven_commit(lab):
    import subprocess

    def git(*a):
        return subprocess.run(["git", "-C", str(lab.root), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                              capture_output=True, text=True, check=True).stdout.strip()
    git("init", "-q")
    commits = []
    for msg in ("before it", "the capability", "after it"):
        git("commit", "-q", "--allow-empty", "-m", msg)
        commits.append(git("rev-parse", "HEAD"))
    before, proven, after = commits
    run = lab.run()
    sha = lab.add(run, {**GOOD, "switch": SWITCH, "commit": proven})
    for engine, state in ((after, "proven"), (proven, "proven"), (before, "reverify")):
        m = lab.match(run, sha, engine_commit=engine)
        assert (m["enabled"] or m["skipped"])[0]["proof"]["state"] == state, engine


# ---- lane S's second attack, on 3dcbc8e (its script, as tests) -----------------------------------------------------
@pytest.mark.parametrize("how", ["another run, as {run, stream, index}", "its control stream, by position",
                                 "the owner's note: gate#0 void", "another run, 7 hash characters",
                                 "a finding in another run", "a finding in its own run, by hash",
                                 "another run, by file path"])
def test_a_withdrawal_named_any_way(lab, how):
    run, sha = lab.good()
    withdraw = {
        "another run, as {run, stream, index}": lambda: lab.add(lab.run(), {
            "kind": "erratum", "run": run, "stream": "gate", "index": 0, "why": "wrong engine"}),
        "its control stream, by position": lambda: lab.add(run, {
            "kind": "erratum", "corrects": {"stream": "gate", "index": 0}}, "control"),
        "the owner's note: gate#0 void": lambda: lab.add(run, {
            "kind": "operator_intervention", "summary": "gate#0's verdict was measured on the wrong engine: void"},
            "control"),
        "another run, 7 hash characters": lambda: lab.add(lab.run(), {"kind": "erratum", "corrects": sha[:7]}),
        "a finding in another run": lambda: lab.add(lab.run(), {
            "kind": "finding", "claim": f"{run} gate#0 is wrong: withdrawn", "corrects": sha}),
        "a finding in its own run, by hash": lambda: lab.add(run, {
            "kind": "finding", "claim": "gate#0 was wrong", "corrects": sha}, "kb"),
        "another run, by file path": lambda: lab.add(lab.run(), {
            "kind": "erratum", "summary": f"the verdict at runs/{run}/ledger/gate.jsonl line 1 is void"})}
    withdraw[how]()
    refused(lab.ask(run, sha))


def test_a_finding_that_agrees_with_it_leaves_it_standing(lab):
    run, sha = lab.good()  # the run's own lever result for the gate, as kb_from_gate writes it
    lab.add(run, {"kind": "finding", "finding": {"kind": "lever_result", "effect": {"verdict": "confirmed"},
                                                 "evidence": [{"kind": "ledger", "run": run, "stream": "gate",
                                                               "sha": sha}]}}, "kb")
    assert lab.ask(run, sha) is None


def _cut_to_first(lab, run):
    """Cut the gate file to its first record and rewrite state/heads to match, as any program running as this user
    can; a fresh Anchor's save also commits the cut heads to the anchor repository."""
    f = lab.file(run)
    f.write_text(f.read_text().splitlines()[0] + "\n")
    a = anchor.Anchor(run)
    a.heads = json.loads((lab.root / "state" / "heads" / f"{run}.json").read_text())
    a.note("gate")


def test_a_later_failing_verdict_cut_off_with_its_heads_rewritten(lab):
    run, sha = lab.good()
    lab.add(run, {**GOOD, "switch": SWITCH, "pass": False, "verdict": "rejected"})  # committed to the anchor
    _cut_to_first(lab, run)
    refused(lab.ask(run, sha))


def test_a_run_the_anchor_repository_never_committed_the_record_for(lab):
    run = lab.run()
    sha = lab.add(run, {**GOOD, "switch": SWITCH}, note=False)
    lab.anchors[run].note("gate")  # noted in state/heads, never committed
    refused(lab.ask(run, sha))


@pytest.mark.parametrize("other", ["mixed: fa3, triton", "ranks differ: fa3 on 0-3, triton on 4-7", ["fa3", "triton"]])
def test_any_phase_mixed_or_split_across_ranks(lab, other):
    """The lead's decision: "mixed" or "ranks differ" in any phase makes the run's engine evidence unproven."""
    run = lab.run()
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH, "ran": {"scheduler": "overlap", "attention": other}})))


def test_a_proof_on_two_gpus_holds_for_two_only(lab):
    run = lab.run(hardware={"gpu": "H200", "count": 2})
    sha = lab.add(run, {**GOOD, "switch": SWITCH, "gpus": 2})
    assert lab.match(run, sha, gpus=1)["reverify"] == ["scheduler.overlap"]
    assert lab.match(run, sha, gpus=2)["enabled"]


def test_a_record_that_says_one_gpu_in_a_run_of_two(lab):
    run = lab.run(hardware={"gpu": "H200", "count": 2})
    refused(lab.ask(run, lab.add(run, {**GOOD, "switch": SWITCH})))
