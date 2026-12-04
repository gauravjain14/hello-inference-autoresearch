"""release-launch-farfa-shear3: the fifth launch candidate (release-launch + FAR_FA with the da89acf0 fix + SHEAR_BIAS on the measured shear pass (aa0e1395), far loop off)."""
from infra.launcher import named_settings

MODEL = "thinkingmachines/Inkling-2-Mini"


def test_release_launch_farfa_shear3_is_release_launch_with_both_switches():
    s = named_settings.launch(MODEL, "H200", 1, show=True, name="release-launch-farfa-shear3")
    base = named_settings.launch(MODEL, "H200", 1, show=True, name="release-launch")
    assert s["engine"] == base["engine"]
    assert s["env"] == {**base["env"], "RESIN_INKLING_FAR_FA": "1", "RESIN_INKLING_SHEAR_BIAS": "1"}
    assert "RESIN_INKLING_FAR_LOOP" not in s["env"] and s["gate"] == "stopped"  # superseded by release-farfa-fsl


def test_the_unfixed_build_is_invalid_and_refused_even_with_gate_waiting():
    why = named_settings.refusal(MODEL, "H200", 1, 1, {}, "release-launch-farfa-shear", gate_waiting_ok=True)
    assert why and "'invalid'" in why
    assert "'stopped'" in named_settings.refusal(MODEL, "H200", 1, 1, {}, "release-launch-farfa-shear3", gate_waiting_ok=True)
