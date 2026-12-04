"""release-farfa-fsl: the sixth launch candidate (release + rejection sampling + FAR_FA, SHEAR_BIAS, LOOP_MIX_ROWS,
SHEAR_PROJECT; no host tier)."""
from infra.launcher import named_settings

MODEL = "thinkingmachines/Inkling-2-Mini"


def test_release_farfa_fsl_is_release_launch_without_the_host_tier_and_with_the_four_switches():
    s = named_settings.launch(MODEL, "H200", 1, show=True, name="release-farfa-fsl")
    base = named_settings.launch(MODEL, "H200", 1, show=True, name="release-launch")
    assert s["env"] == {"RESIN_SPEC_VERIFY": "rejection", "RESIN_INKLING_FAR_FA": "1", "RESIN_INKLING_SHEAR_BIAS": "1",
                        "RESIN_INKLING_LOOP_MIX_ROWS": "1", "RESIN_INKLING_SHEAR_PROJECT": "1"}
    assert "prefix_cache_storage_gb" not in s["engine"] and base["engine"]["prefix_cache_storage_gb"] == 100
    assert {k: v for k, v in base["engine"].items() if not k.startswith("prefix_cache_storage")} == s["engine"]
    assert named_settings.refusal(MODEL, "H200", 1, 1, {}, "release-farfa-fsl") is None  # its gate passed (2026-12-04)
    facts = named_settings.find(MODEL, "H200", 1)["settings"]["release-farfa-fsl"]["gate_facts"]
    assert "bounds -3.30 to +0.56" in facts and "bounds -1.16 to +6.30" in facts


def test_the_setting_names_the_measured_and_the_guarded_engine():
    s = named_settings.find(MODEL, "H200", 1)["settings"]["release-farfa-fsl"]
    assert s["engine_commits"]["measured"] == "d968946a" and s["engine_commits"]["guarded"] == "9fe0d6a7"
    assert s["engine_commits"]["guarded_identity"] == "runs/bench-1203/fsl-guard-identity.json"
    assert "a807d8fb" in s["engine_commits"]["note"]
