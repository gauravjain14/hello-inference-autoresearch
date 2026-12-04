"""release-launch: the launch candidate's serving config (release + host tier + rejection sampling, far loop off)."""
from infra.launcher import named_settings

MODEL = "thinkingmachines/Inkling-2-Mini"


def test_release_launch_is_release_plus_the_tier_and_rejection_sampling_without_the_far_loop():
    s = named_settings.launch(MODEL, "H200", 1, show=True, name="release-launch")
    rel = named_settings.launch(MODEL, "H200", 1, show=True, name="release")
    tier = {"prefix_cache_storage_gb": 100, "prefix_cache_storage_policy": "write_through"}
    assert s["engine"] == {**rel["engine"], **tier}
    assert s["env"] == {"RESIN_SPEC_VERIFY": "rejection"} and "RESIN_INKLING_FAR_LOOP" not in s["env"]
    assert s["gate"] == "passed"  # 2026-12-04, the -1.0 rule: every check, its sessions named in gate_facts
    facts = named_settings.find(MODEL, "H200", 1)["settings"]["release-launch"]["gate_facts"]
    assert all(t in facts for t in ("inkling-ours-release-launch-1204-003051", "he32-ours-release-launch",
                                              "trace-ours-release-launch", "bounds -1.79 to +4.73"))
