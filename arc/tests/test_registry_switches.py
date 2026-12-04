"""Every switch the engine declares is in the capability registry (the lead, 2026-12-04 03:05: builds follow the
template, so the template's registry must know every Resin switch: its scope, default, exactness evidence and measured
result). The same scan as the built-but-off audit (arc/switch_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

from arc import switch_audit as A
from arc.kb import registry

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engine" / "resin"


def _caps() -> list[dict]:
    rows = [json.loads(ln) for ln in (ROOT / "arc" / "kb" / "seed.jsonl").read_text().splitlines() if ln.strip()]
    return [r for r in rows if r.get("kind") == "capability"]


def _registered() -> dict[str, dict]:
    out = {}
    for r in _caps():
        for name in ((r.get("structured") or {}).get("switch") or {}).get("env") or {}:
            out[name] = r
    return out


def test_every_declared_switch_is_registered():
    missing = sorted(set(A.declared(ENGINE)) - set(_registered()))
    assert not missing, f"switches the engine declares with no capability in arc/kb/seed.jsonl: {missing}"


def test_every_resin_name_the_engine_reads_is_a_switch_or_named_as_not_one():
    """A new RESIN_* name cannot slip past the registry by being read in a form the scan does not know."""
    names = set()
    for f, _rel in A._files(ENGINE):
        text = f.read_text(errors="replace")
        if f.suffix == ".rs" and "#[cfg(test)]" in text:
            text = text.split("#[cfg(test)]", 1)[0]
        names |= set(A.NAME.findall(text))
    unknown = sorted(n for n in names - set(A.declared(ENGINE)) - set(A.NOT_SWITCHES)
                     if not n.startswith(A.TELEMETRY))
    assert not unknown, f"RESIN_* names read by the engine that are neither switches nor in NOT_SWITCHES: {unknown}"


def test_each_switch_entry_names_its_on_value_scope_and_default():
    decl, reg = A.declared(ENGINE), _registered()
    for name, d in decl.items():
        r = reg[name]
        s = r["structured"]
        assert not registry.validate(s), (name, registry.validate(s))
        assert s["switch"]["env"][name] == d["on"] or d["on"] == "(a value)", name
        assert s.get("default") == d["default"], name
        assert r["scope"].get("engine") == "resin" and r["evidence"], name
        if d["models"] != ["*"]:
            assert r["scope"].get("family"), name
        assert "measured" in s or "No measured lever_result on record" in r["claim"], name


def test_tonights_switches_off_main_are_registered_with_their_branch_commit():
    reg = _registered()
    for name in ("RESIN_RETRACT_RESTORE", "RESIN_KF_INKLING_ACTIVATE", "RESIN_INKLING_PDL", "ARC_MOE_TUNING_TABLE"):
        assert name in reg, name
    assert reg["RESIN_M_PDL"]["structured"]["status"] == "experimental"  # built, off in every setting
    assert reg["RESIN_INKLING_FAR_LOOP"]["structured"]["status"] == "rejected"
    caps = {r["structured"]["capability"]: r for r in _caps()}
    assert caps["cache.prefix.host_tier_write_through"]["condition"]["until"] == "scheduler.retract_restore"
    assert "cache.prefix.boundary_retention" in caps
