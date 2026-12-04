"""The step-structure check (arc/step_structure.py) and the built-but-off audit (arc/switch_audit.py): the lead's
2026-12-04 02:47 additions, so the app notices a built switch like DeepSeek's PDL that no setting turns on."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arc import step_structure as S
from arc import switch_audit as A

ROOT = Path(__file__).resolve().parents[2]
DSV = "deepseek-ai/DeepSeek-V4.1-Flash"
D_NSYS_2 = Path("/home/gaurav/Work/Compilers/autoresearch-claude/runs/profile-dsv41-h200x4-1203/profile/D-nsys-2/"
                "step_structure.json")


def _rec():
    # two steps of a, b, c on one stream: 1 us idle before b, 3 us before c, then a 10 us idle to the next step
    names = ["a", "b", "c"]
    ks = []
    t = 0
    for _ in range(2):
        ks += [[t, 10_000, 0, 7], [t + 11_000, 10_000, 1, 7], [t + 24_000, 10_000, 2, 7]]
        t += 44_000
    return {"names": names, "kernels": ks}


def test_idle_between_consecutive_kernels_per_edge_and_per_step():
    st = S.structure(_rec(), 2)
    assert st["launches_per_step"] == 3.0 and st["idle_intervals_per_step"] == 2.5
    edges = {(e["prev"], e["next"]): e for e in st["edges"]}
    assert edges[("a", "b")]["idle_ms_per_step"] == 0.001 and edges[("b", "c")]["mean_idle_us"] == 3.0
    assert edges[("c", "a")]["idle_ms_per_step"] == 0.005  # one 10 us gap over two steps
    assert st["idle_ms_per_step"] == pytest.approx(0.009) and not st["pdl_in_trace"]


def test_coverage_from_the_engines_pdl_kernels_or_from_the_trace():
    st = S.structure(_rec(), 2)
    c = S.coverage(st, {"c"})
    assert c["covered_idle_ms_per_step"] == 0.003 and c["uncovered_idle_ms_per_step"] == 0.006
    rec = {**_rec(), "pdl": [False, True, False] * 2}  # the trace marks b's launches programmatic
    c2 = S.coverage(S.structure(rec, 2), set())
    assert c2["covered_edges_per_step"] == 1.0 and c2["pdl_from"].startswith("the trace")


def test_the_engine_declares_its_pdl_launches_with_their_switch():
    decl = {x["kernel"]: x for x in S.declared_pdl(ROOT / "engine" / "resin")}
    for k in ("_hc_transition_a_rows", "_router_chunk_logits", "_block32_gemm_kernel"):
        assert decl[k]["switch"] == "RESIN_M_PDL" and decl[k]["default"] == "0"
    assert "kernel" not in decl  # the helper's own parameter is not a kernel


def test_a_setting_that_turns_the_switch_on_covers_its_kernels(tmp_path):
    (tmp_path / "infra" / "launcher").mkdir(parents=True)
    (tmp_path / "infra" / "launcher" / "m.json").write_text(json.dumps({"model": "M", "settings": {
        "off": {"gate": "passed", "env": {}}, "on": {"gate": "passed", "env": {"RESIN_M_PDL": "1"}}}}))
    (tmp_path / "engine").symlink_to(ROOT / "engine")
    names = ["x", "_hc_transition_a_rows"]
    rec = {"names": names, "kernels": [[0, 1000, 0, 1], [101_000, 1000, 1, 1], [202_000, 1000, 0, 1],
                                       [303_000, 1000, 1, 1]]}
    st = S.structure(rec, 1)
    off, on = S.check(st, "M", "off", tmp_path), S.check(st, "M", "on", tmp_path)
    assert off["covered_edges_per_step"] == 0 and off["fires"]
    assert on["covered_edges_per_step"] == 2.0 and on["uncovered_idle_ms_per_step"] < off["uncovered_idle_ms_per_step"]


@pytest.mark.skipif(not D_NSYS_2.exists(), reason="the DeepSeek decode trace's structure is not on this machine")
def test_deepseek_decode_with_pdl_off_raises_the_step_lane_lever():
    """The lead's case: DeepSeek's decode (frozen-1203, RESIN_M_PDL unset) has no edge with PDL and measurable idle."""
    st = json.loads(D_NSYS_2.read_text())
    c = S.check(st, DSV, "frozen-1203", ROOT)
    assert st["launches_per_step"] == 1756.0 and c["covered_edges_per_step"] == 0.0 and c["fires"]
    assert c["uncovered_idle_ms_per_step"] == pytest.approx(0.5425, abs=1e-3)
    assert c["pdl_switches"] == [{"switch": "RESIN_M_PDL", "default": "0", "in_setting": "not set"}]
    records: list = []
    got = S.propose(DSV, lambda s, r: records.append((s, r)), lambda s: [], ROOT, [D_NSYS_2.parents[4]])
    assert got and records[0][1]["lane"] == "step" and records[0][1]["lever"] == S.LEVER
    assert "s per hour" in records[0][1]["evidence"] and "RESIN_M_PDL" in records[0][1]["evidence"]


def test_the_audit_finds_pdl_built_and_off_in_every_gated_deepseek_setting():
    a = A.audit(DSV, ROOT)
    off = {r["name"]: r for r in a["built_but_off"]}
    assert "RESIN_M_PDL" in off and off["RESIN_M_PDL"]["default"] == "0" and off["RESIN_M_PDL"]["lane"] == "step"
    assert any(e.get("kb") == "general/pattern/pdl-whole-chain" for e in off["RESIN_M_PDL"]["effects"])
    assert "RESIN_KF_HC_QUANT" in a["on_in_a_gated_setting"]  # frozen-1203 turns it on: not raised
    assert "RESIN_M_FUSED_HC" not in off  # on by default


def test_the_audit_raises_each_switch_once_as_a_candidate_lever(tmp_path):
    eng = tmp_path / "engine" / "resin" / "models" / "cuda" / "m"
    eng.mkdir(parents=True)
    (eng / "flags.py").write_text('_F = {\n    "fast": ("RESIN_FAST", "0"),\n    "safe": ("RESIN_SAFE", "1"),\n}\n'
                                  'X = os.environ.get("RESIN_MODE") == "1"  # RESIN_MODE=1: the other path\n')
    (tmp_path / "infra" / "launcher").mkdir(parents=True)
    (tmp_path / "infra" / "launcher" / "m.json").write_text(json.dumps({"model": "M", "must_stay_off": {}, "settings": {
        "g": {"gate": "passed", "env": {"RESIN_MODE": "1"}}, "w": {"gate": "waiting", "env": {"RESIN_FAST": "1"}}}}))
    (tmp_path / "docs").mkdir()
    a = A.audit("M", tmp_path)
    assert [r["name"] for r in a["built_but_off"]] == ["RESIN_FAST"] and a["on_in_a_gated_setting"] == ["RESIN_MODE"]
    assert a["built_but_off"][0]["ungated_settings_on"] == ["w"]
    rows: list = []
    read = lambda s: [r for st, r in rows if st == s]  # noqa: E731
    assert A.propose("M", lambda s, r: rows.append((s, r)), read, tmp_path) == [A.LEVER.format(name="RESIN_FAST")]
    assert A.propose("M", lambda s, r: rows.append((s, r)), read, tmp_path) == []
    assert rows[0][1]["source"] == "audit:built_but_off" and "ungated settings that do: w" in rows[0][1]["evidence"]


def test_t5_frames_the_step_against_the_hardware_not_the_reference(tmp_path):
    (tmp_path / "infra" / "launcher").mkdir(parents=True)
    (tmp_path / "infra" / "launcher" / "m.json").write_text(json.dumps({"model": "M", "settings": {
        "off": {"gate": "passed", "env": {}}}}))
    (tmp_path / "engine").symlink_to(ROOT / "engine")
    rec = {"names": ["x", "y"], "kernels": [[0, 1000, 0, 1], [101_000, 1000, 1, 1], [202_000, 1000, 0, 1]]}
    st = S.structure(rec, 1)
    text = S.hardware_text(st, S.check(st, "M", "off", tmp_path), "profile P (decode)", "M", layers=2)
    assert "against 0" in text and "fused minimum of 1" in text and "on 0.0 of 2.0 kernel-to-kernel edges" in text
    assert "1.5 per layer over 2 layers" in text and "reference" not in text.replace("no reference in them", "")


@pytest.mark.skipif(not D_NSYS_2.exists(), reason="the DeepSeek decode trace's structure is not on this machine")
def test_deepseek_decode_gives_a_t5_trigger():
    t = S.t5_triggers(DSV, ROOT, [D_NSYS_2.parents[4]])
    assert len(t) == 1 and t[0]["type"] == "T5" and t[0]["numbers"]["layers"] == 40
    assert t[0]["signatures"][0]["value"] == pytest.approx(0.5425, abs=1e-3)
