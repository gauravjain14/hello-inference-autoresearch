"""release-rs (docs/inkling_acceptance.md): release's serving config with speculative verification by rejection sampling,
switched on by the engine's own variable, waiting for its own gate."""
from infra.launcher import named_settings

MODEL = "thinkingmachines/Inkling-2-Mini"


def test_release_rs_is_release_with_rejection_sampling_and_waits_for_its_gate():
    s = named_settings.launch(MODEL, "H200", 1, show=True, name="release-rs")
    rel = named_settings.launch(MODEL, "H200", 1, show=True, name="release")
    assert s["engine"] == rel["engine"] and s["env"] == {"RESIN_SPEC_VERIFY": "rejection"}
    assert s["gate"] == "waiting"


def test_the_switch_names_the_engine_rule():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "engine/resin/resin/backend/cuda/verification.py"
    spec = importlib.util.spec_from_file_location("verification", path)
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    assert v.RULE_ENV == "RESIN_SPEC_VERIFY" and v.REJECTION == "rejection"
