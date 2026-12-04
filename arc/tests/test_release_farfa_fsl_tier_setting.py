"""release-farfa-fsl-tier on main's registry: the launch release (gate passed, 13,929.6 total tok/s per GPU, record 30)."""
from infra.launcher import named_settings

MODEL = "thinkingmachines/Inkling-2-Mini"


def test_fsl_tier_is_registered_passed_with_its_label_and_measured_engine():
    s = named_settings.find(MODEL, "H200", 1)["settings"]["release-farfa-fsl-tier"]
    assert s["gate"] == "passed" and s["label"] == "Fast attention + CPU cache" and len(s["label"]) <= 40
    assert s["engine_commits"]["measured"] == "284bcaba"
    assert "bounds -1.18 to +3.38" in s["gate_facts"] and "bounds -3.47 to +0.12" in s["gate_facts"]
    assert named_settings.refusal(MODEL, "H200", 1, 1, {}, "release-farfa-fsl-tier") is None
    fsl = named_settings.launch(MODEL, "H200", 1, show=True, name="release-farfa-fsl")
    tier = named_settings.launch(MODEL, "H200", 1, show=True, name="release-farfa-fsl-tier")
    assert tier["engine"] == {**fsl["engine"], "prefix_cache_storage_gb": 100, "prefix_cache_storage_policy": "write_through"}
    assert tier["env"] == {**fsl["env"], "RESIN_RETRACT_RESTORE": "1", "RESIN_KF_INKLING_ACTIVATE": "1",
                           "ARC_MOE_TUNING_TABLE": "inkling2_h200_humming-0.1.19.json"}
