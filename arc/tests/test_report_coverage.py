"""A verdict says what it did not judge, next to the untouched record (arc/runs.coverage, fidelity_limits)."""
import json

import pytest

SHORT = {"short": {"rows": 18}, "long": None, "excluded": [{"row": "long8k"}, {"row": "long32k"}]}
FULL = {"short": {"rows": 8}, "long": {"rows": 8}, "excluded": []}


@pytest.mark.parametrize("fid,want", [(SHORT, "short rows only"), ({"practical": SHORT}, "long8k, reason not recorded; long32k"), (FULL, None),
                                      ({**FULL, "excluded": [{"row": "x"}]}, "some rows"), ({**FULL, "long": None}, "no long row"),
                                      ({"kl_k3_mean": 1}, None), ({}, None), (None, None)])
def test_coverage_is_read_from_the_result(fid, want):
    from arc import runs
    got = runs.coverage(fid)
    assert got is None if want is None else want in got


def test_the_report_gains_the_note_and_the_record_does_not_change(tmp_path, monkeypatch):
    from arc import ledger, runs
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    ledger.append("r", "loop", {"kind": "fidelity_accepted", "practical": SHORT})
    ledger.append("r", "gate", {"kind": "gate_verdict", "request": "g1", "lever": "mixed steps", "verdict": "neutral",
                                "fidelity": {"practical": SHORT}})
    ledger.append("r", "phases", {"kind": "phase_done", "phase": "reference",
                                  "result": {"skipped": [{"id": "long120k", "n_prompt": 135391}]}})
    before = {p.name: p.read_bytes() for p in (tmp_path / "runs/r/ledger").iterdir()}
    md = runs.report_markdown("r", "# old report\n")
    assert md.startswith("# old report\n") and md.count("short rows only") == 2 and "mixed steps: verdict neutral" in md
    assert "long120k (135,391 tokens)" in md
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "runs/r/ledger").iterdir()}


@pytest.fixture
def home(tmp_path, monkeypatch):
    from arc import ledger, runs
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(runs, "HF_HUB", tmp_path / "hub")
    return tmp_path


def _reference(home, rid, acc, ctx, job, model="m/M", dry=False):
    from arc import ledger
    ledger.append(rid, "phases", {"kind": "phase_done", "phase": "reference", "result": {
        "accuracy": {"acc": acc, "n": 200}, "serve_args": ["--max-model-len", str(ctx)], "app_id": job,
        "model_path": f"/v/hub/models--m--M/snapshots/{'a' * 40}"}})
    (home / "runs" / rid / "spec.json").write_text(
        json.dumps({"model": model, "hardware": {"gpu": "H200", "count": 1}, "dry_run": dry}))


def test_every_recorded_reference_score_of_this_model_is_shown(home):
    from arc import runs
    _reference(home, "a", 0.95, 131072, "j1")
    assert not [x for x in runs.fidelity_limits("a") if "GSM8K" in x]
    _reference(home, "b", 0.965, 1048576, "j2")
    _reference(home, "reused", 0.95, 131072, "j1")        # the same job, reused: one score
    _reference(home, "other", 0.5, 4096, "j3", model="m/Other")
    _reference(home, "dry", 0.1, 4096, "j4", dry=True)
    line, = [x for x in runs.fidelity_limits("b") if "GSM8K" in x]
    assert "0.95 (200 questions, 131,072-token context, run a); 0.965 (200 questions, 1,048,576-token context, run b)" in line
    assert "0.5" not in line and "0.1 " not in line and "reused" not in line


@pytest.mark.parametrize("template,want", [
    ("{% set e = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}", "0.9"),
    ("{{ messages }}", None), (None, None)])
def test_the_thinking_level_is_read_from_the_chat_template(home, template, want):
    from arc import runs
    _reference(home, "a", 0.95, 131072, "j1")
    if template:
        d = home / "hub" / "models--m--M" / "snapshots" / ("a" * 40)
        d.mkdir(parents=True)
        (d / "chat_template.jinja").write_text(template)
    got = [x for x in runs.fidelity_limits("a") if "thinking effort" in x]
    assert (len(got) == 1 and f"uses thinking effort {want} when a request sets none" in got[0]
            and "is not recorded" in got[0]) if want else got == []


CITE = {"run": "g", "stream": "gate", "index": 0, "sha": "b" * 64}


@pytest.mark.parametrize("enabled,proof,now,want", [
    (None, None, None, []), ([], None, None, ["The registry turned nothing on for this run: no capability was proven "
                                              "for its model and GPU."]),
    (["cache.prefix"], None, None, ["This run turned on cache.prefix with no proof in its records."]),
    (["cache.prefix"], {"sha": "x"}, None, ["This run turned on cache.prefix with no proof in its records."]),  # lane S
    (["cache.prefix"], CITE, "proven", []),
    (["cache.prefix"], CITE, "reverify", ["This run turned on cache.prefix; its proof does not hold now: why."]),
    (["cache.prefix"], CITE, "unproven", ["This run turned on cache.prefix; its proof does not hold now: why."])])
def test_what_is_proven_is_re_checked_with_the_registrys_rule(home, monkeypatch, enabled, proof, now, want):
    """A record that merely has a `proof` field proves nothing; a cited proof is checked again, for the run's own model
    and GPU, and one that no longer holds is said."""
    from arc import ledger, runs
    from arc.kb import proof as rule
    asked = []
    monkeypatch.setattr(rule, "check", lambda s, **kw: asked.append((s, kw)) or {"state": now, "why": "why"})
    _reference(home, "a", 0.95, 131072, "j1")
    (home / "runs" / "a" / "spec.json").write_text(json.dumps({"model": "m/M", "hardware": {"gpu": "H200", "count": 1}}))
    if enabled is not None:
        for c in enabled:
            ledger.append("a", "capabilities", {"kind": "capability_enabled", "capability": c, "switch": {"config": {"x": 1}},
                                                **({"proof": proof} if proof else {})})
        ledger.append("a", "capabilities", {"kind": "capability_plan", "enabled": enabled, "features": {"family": "f"}})
    got = runs.fidelity_limits("a")
    assert [x for x in got if "turned" in x] == want
    if now:
        ((s, kw),) = asked
        assert s["fidelity"]["proof"] == CITE and s["switch"] == {"config": {"x": 1}}
        assert {k: v for k, v in kw.items() if k != "corpus"} == {"family": "f", "model": "m/M", "gpu": "H200", "gpus": 1}


def test_the_capabilities_view_carries_each_proof_and_re_checks_the_enabled_ones(home, monkeypatch):
    """What the app reads: the proof state the registry gave each entry at plan time, and for what the run turned on,
    the state now (lane U shows them)."""
    from arc import ledger, runs
    from arc.kb import proof as rule
    monkeypatch.setattr(rule, "check", lambda s, **kw: {"state": "unproven", "why": "withdrawn since"})
    (home / "runs" / "a").mkdir(parents=True)
    (home / "runs" / "a" / "spec.json").write_text(json.dumps({"model": "m/M", "hardware": {"gpu": "H200", "count": 1}}))
    held = {"state": "proven", "why": "proven for m/M on 1x H200", **CITE}
    again = {"state": "reverify", "why": "proven for m/M on 1x B200: a prior to re-verify"}
    for rec in ({"kind": "capability_enabled", "capability": "a.b", "switch": {"config": {"x": 1}}, "proof": held},
                {"kind": "capability_enabled", "capability": "c.d", "switch": {}},
                {"kind": "capability_skipped", "capability": "e.f", "why": again["why"], "proof": again},
                {"kind": "capability_plan", "enabled": ["a.b", "c.d"], "reverify": ["e.f"], "features": {}}):
        ledger.append("a", "capabilities", rec)
    v = runs.capabilities_view("a")
    assert [(c["capability"], c["proof"], c["proof_now"]) for c in v["enabled"]] == [
        ("a.b", held, {"state": "unproven", "why": "withdrawn since"}), ("c.d", None, None)]
    assert v["skipped"][0]["proof"] == again and v["reverify"] == ["e.f"]


def test_the_longest_prompt_checked_is_read_from_the_oracle(home, monkeypatch):
    from arc import ledger, runs
    monkeypatch.setattr(runs, "ROOT", home)
    (home / "oracle.json").write_text(json.dumps({"rows": [{"n_prompt": 20}, {"n_prompt": 33000}]}))
    ledger.append("a", "phases", {"kind": "phase_done", "phase": "reference", "result": {"oracle_file": "oracle.json"}})
    ledger.append("b", "phases", {"kind": "phase_done", "phase": "reference", "result": {"oracle_file": "gone.json"}})
    assert "The longest prompt checked was 33,000 tokens." in runs.fidelity_limits("a")
    assert [x for x in runs.fidelity_limits("b") if "longest prompt" in x] == [
        "Could not be read from this run's records: the longest prompt (FileNotFoundError)."]


# ---- lane S's review of 34d6cb4 ------------------------------------------------------------------------------------
GOOD = {"model": "m/M", "hardware": {"gpu": "H200", "count": 1}, "dry_run": False}


@pytest.mark.parametrize("spec,phases", [
    ("[]", None), (json.dumps(GOOD), b'{"rec": {"kind": '), (json.dumps(GOOD), b"\xff\xfe\n"), ("{", None), (json.dumps(GOOD), b"[1]\n"),
    (json.dumps(GOOD), b'{"rec": {"kind": "phase_done", "phase": "reference", "result": "text"}}\n'),
    (json.dumps(GOOD), b'{"rec": {"kind": "phase_done", "phase": "reference", "result": {"accuracy": "n/a"}}}\n'),
    (json.dumps(GOOD), b'{"rec": {"kind": "phase_done", "phase": "reference", "result": {"accuracy": {"acc": 0.9}, "serve_args": 5}}}\n')])
def test_a_broken_run_never_breaks_another_runs_report_and_is_counted(home, spec, phases):
    from arc import runs
    _reference(home, "a", 0.95, 131072, "j1")
    _reference(home, "b", 0.965, 1048576, "j2")
    d = home / "runs" / "broken" / "ledger"
    d.mkdir(parents=True)
    (d.parent / "spec.json").write_text(spec)
    if phases:
        (d / "phases.jsonl").write_bytes(phases)
    got = runs.fidelity_limits("a")
    assert [x for x in got if "0.95 (200" in x and "0.965 (200" in x]
    assert "1 other run(s) could not be read, so their scores may be missing here." in got


BAD = {
    "skipped prompt without a size": ("phases", {"result": {"skipped": [{"id": "a"}]}}, "size not recorded"),
    "skipped is not records": ("phases", {"result": {"skipped": ["a"]}}, "could not be read"),
    "skipped is a number": ("phases", {"result": {"skipped": 5}}, "Could not be read"),
    "result is text": ("phases", {"result": "failed"}, "Could not be read"),
    "accuracy is text": ("phases", {"result": {"accuracy": "n/a"}}, "could not be read"),
    "serve_args is a number": ("phases", {"result": {"accuracy": {"acc": .9}, "serve_args": 5}}, "could not be read"),
    "oracle_file is a number": ("phases", {"result": {"oracle_file": 5}}, "Could not be read"),
    "oracle file is gone": ("phases", {"result": {"oracle_file": "gone.json"}}, "Could not be read"),
    "fidelity is a list": ("gate", {"fidelity": ["x"]}, None), "fidelity is text": ("gate", {"fidelity": "pass"}, None),
    "practical is text": ("gate", {"fidelity": {"practical": "x"}}, None),
    "excluded is a number": ("gate", {"fidelity": {"short": {}, "long": {"r": 1}, "excluded": 3}}, "could not be read"),
    "excluded holds text": ("gate", {"fidelity": {"short": {}, "long": {"r": 1}, "excluded": ["x"]}}, "a row that could not be read"),
    "enabled holds numbers": ("capabilities", {"enabled": [1]}, "turned on 1 with no proof"),
    "enabled is true": ("capabilities", {"enabled": True}, "Could not be read"),
}


@pytest.mark.parametrize("name", BAD)
def test_a_bad_record_is_shown_as_one_and_the_rest_of_the_report_stands(home, name):
    from arc import ledger, runs
    stream, rec, want = BAD[name]
    (home / "runs" / "a").mkdir(parents=True)
    (home / "runs" / "a" / "spec.json").write_text(json.dumps(GOOD))
    ledger.append("a", stream, {"kind": {"phases": "phase_done", "gate": "gate_verdict", "capabilities": "capability_plan"}[stream],
                                "phase": "reference", "lever": "L", "verdict": "neutral", **rec})
    got = runs.all_limits("a")
    assert want is None or [x for x in got if want in x], got
    assert got[0].startswith("kar ran no kernel tasks")  # the other parts are still there
    assert runs.report_markdown("a", "# old\n").startswith("# old\n")


@pytest.mark.parametrize("broken,kept", [("_kar_limits", "layout doubt"), ("_layout_limits", "kar line")])
def test_a_broken_part_of_the_limits_does_not_hide_the_other(home, monkeypatch, broken, kept):
    from arc import runs
    monkeypatch.setattr(runs, "_kar_limits", lambda rid: ["kar line"])
    monkeypatch.setattr(runs, "_layout_limits", lambda rid: ["layout doubt"])

    def boom(rid):
        raise ValueError("bad record")
    monkeypatch.setattr(runs, broken, boom)
    got = runs.all_limits("a")
    assert kept in got and [x for x in got if x.startswith("Could not be read") and "ValueError" in x]


def test_a_ledger_that_can_not_be_read_at_all_still_gives_a_report(home):
    from arc import runs
    d = home / "runs" / "a" / "ledger"
    d.mkdir(parents=True)
    for stream in ("phases", "gate", "loop", "kar", "capabilities"):
        (d / f"{stream}.jsonl").write_bytes(b"\xff\xfe\n")
    got = runs.all_limits("a")
    assert len(got) >= 6 and all(x.startswith("Could not be read from this run's records") for x in got)


@pytest.mark.parametrize("row,want,never", [
    ({"row": "x", "why": "timed out"}, "x, timed out", "20%"), ({"row": "x"}, "x, reason not recorded", "20%"),
    ({"row": "x", "ref_prompt_acc": 0.115, "ours_prompt_acc": 0.119}, "reference 0.115, ours 0.119", "20%")])
def test_a_left_out_row_is_given_only_the_reason_its_record_gives(row, want, never):
    from arc import runs
    got = runs.coverage({"short": {"r": 1}, "long": {"r": 1}, "excluded": [row]})
    assert want in got and never not in got


@pytest.mark.parametrize("x,want", [({"id": "p", "n_prompt": 900, "why": "engine error"}, "left out: engine error."),
                                    ({"id": "p", "n_prompt": 900}, "left out: the record gives no reason.")])
def test_a_left_out_prompt_is_given_only_the_reason_its_record_gives(home, x, want):
    from arc import ledger, runs
    ledger.append("a", "phases", {"kind": "phase_done", "phase": "reference", "result": {"skipped": [x]}})
    line, = [y for y in runs.fidelity_limits("a") if y.startswith("Prompt p (900 tokens)")]
    assert line.endswith(want) and "40,000" not in line


@pytest.mark.parametrize("fid,want", [
    ({"top1_agree": 0.9912, "kl_k3_mean": 0.004, "pass": False}, "0.9912, KL(k3) mean 4.00e-03; its check recorded a fail"),
    ({"top1_agree": 0.9912, "kl_k3_mean": 0.004, "pass": True}, "recorded a pass"), ({"note": "x"}, "not measured, KL(k3) mean not measured; no verdict"),
    ({"top1_agree": 0.0, "kl_k3_mean": 0.0, "tokens": 0, "pass": False}, "not measured"), ({"top1_agree": None}, "not measured"), ({"top1_agree": float("nan"), "kl_k3_mean": float("inf")}, "top-1 agreement not measured, KL(k3) mean not measured"),
    ({"top1_agree": True}, "top-1 agreement not measured")])
def test_a_number_that_was_not_measured_is_not_shown_as_zero(fid, want):
    from arc.orchestrator import fidelity_line
    assert want in fidelity_line(fid, 1e-5)


