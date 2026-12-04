"""The lock: the settings come from docs/benchmark_fixed.md, and every other run is refused (with the negative tests)."""
from __future__ import annotations

import pytest

from arc import fixed_benchmark as fb

GOOD = {"kind": "agentx", "mode": "official", "conc": [16, 1, 64], "duration_s": None, "arrival": "concurrency"}
ARGV = dict(url="http://x", model="m", tokenizer="t", out_dir="/o", metrics_url="http://x/metrics")


def test_the_file_states_the_values():
    s = fb.settings()
    assert (s["trace"], s["seconds"]) == (fb.DATASET, 3600)
    assert s["loads"] == [1, 2, 4, 8, 16, 32, 64, 128]
    assert len(s["file_sha256"]) == 64


def test_the_fixed_run_passes():
    assert fb.check_run(GOOD) == []
    assert fb.require_run(GOOD)["seconds"] == 3600


@pytest.mark.parametrize("change,word", [
    ({"mode": "fast"}, "mode"), ({"duration_s": 1200}, "measured time"), ({"duration_s": 3599}, "measured time"),
    ({"duration_s": 600}, "measured time"), ({"conc": [3]}, "loads"), ({"conc": [256]}, "loads"), ({"conc": []}, "loads"),
    ({"kind": "fixed", "isl": 1000, "osl": 100}, "not AgentX"), ({"arrival": "rate"}, "closed loop"),
    ({"lengths": [{"isl": 1}]}, "lengths"), ({"trace_name": "x"}, "trace_name"), ({"max_in_flight": 4}, "max_in_flight"),
])
def test_a_changed_run_is_refused(change, word):
    with pytest.raises(fb.FixedBenchmarkError, match=word):
        fb.require_run({**GOOD, **change})


def test_every_load_of_the_file_builds_a_command_that_passes_its_own_check():
    for c in fb.settings()["loads"]:
        a = fb.argv(conc=c, **ARGV)
        assert fb.check_argv(a) == []
        assert a[a.index("--benchmark-duration") + 1] == "3600"
        assert "--unsafe-override" not in a and "--warmup-requests-per-lane" not in a


@pytest.mark.parametrize("extra", [
    ["--unsafe-override"], ["--warmup-requests-per-lane", "1"], ["--max-context-length", "1000000"],
    ["--random-seed", "7"], ["--failed-request-threshold", "0.5"], ["--new-flag-nobody-knows"],
    ["--benchmark-duration", "600"]])
def test_a_command_with_one_more_flag_is_refused(extra):
    assert fb.check_argv([*fb.argv(conc=16, **ARGV), *extra])


@pytest.mark.parametrize("flag,value", [("--benchmark-duration", "1200"), ("--concurrency", "3"),
                                        ("--public-dataset", "semianalysis_cc_traces_weka_062126_256k")])
def test_a_command_with_another_value_is_refused(flag, value):
    a = fb.argv(conc=16, **ARGV)
    a[a.index(flag) + 1] = value
    assert fb.check_argv(a)


def test_a_missing_flag_or_another_program_is_refused():
    a = fb.argv(conc=16, **ARGV)
    i = a.index("--public-dataset")
    assert fb.check_argv(a[:i] + a[i + 2:])
    assert fb.check_argv(["/opt/agentx/bin/aiperf", *a[1:]])


def test_argv_refuses_a_load_that_is_not_in_the_file():
    with pytest.raises(fb.FixedBenchmarkError):
        fb.argv(conc=3, **ARGV)


def test_a_changed_file_changes_the_lock():
    text = fb.FILE.read_text().replace("3,600 s per load", "600 s per load")
    assert fb.settings(text)["seconds"] == 600
    a = fb.argv(conc=16, **ARGV)  # built from the real file
    assert any("duration" in w for w in fb.check_argv(a, text))


def test_the_harness_s_own_validity_mark():
    assert fb.valid_by_harness(42, 1, None, 0) == (True, [])  # 2.3% failed: InferenceX allows 10%
    assert fb.valid_by_harness(90, 10, None, 0)[0]  # exactly 10% passes (inclusive)
    assert not fb.valid_by_harness(89, 11, None, 0)[0]
    assert not fb.valid_by_harness(42, 1, None, 1)[0]
    assert not fb.valid_by_harness(0, 0, None, 0)[0]
    assert not fb.valid_by_harness(100, 0, 0.90, 0)[0]


DS_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def _published(**kw):
    from arc.fixed_bench_run import REF_IMAGES
    return {"kind": "reference_published", "engine": "vllm", "users": 1, "tput_per_gpu": 5635.4, "p90_intvty": 312.5,
            "image": REF_IMAGES[DS_MODEL], "harness": "agentx-harness 1.0.14", "trace": "semianalysis_cc_traces_weka_062126",
            "gpus": 4, "hardware": "h200", "precision": "FP4", "spec_method": "dspark", "draft_tokens": 5, **kw}


def test_a_published_row_recorded_with_the_fixed_benchmarks_config_is_the_same_test():
    """The lead (2026-12-04): InferenceX's vLLM TP4 rows ran the fixed benchmark (same image digest, harness version,
    trace, 4x H200, FP4, DSpark with 5 drafts), so such a row is the same test's reference; any other is another test."""
    assert fb.settings()["harness"] == "agentx-harness 1.0.14"
    assert fb.machine(DS_MODEL) == {"gpus": 4, "gpu": "H200", "spec_method": "dspark", "draft_tokens": 5}
    assert fb.published_differs(_published(), DS_MODEL) == []


def test_a_published_row_on_another_machine_or_image_or_without_its_harness_is_another_test():
    assert fb.published_differs(_published(gpus=8), DS_MODEL) == ["gpus 8, the fixed benchmark's is 4"]
    sg = fb.published_differs(_published(image="lmsysorg/sglang:nightly@sha256:b4f0"), DS_MODEL)
    assert len(sg) == 1 and sg[0].startswith("image 'lmsysorg/sglang")
    bare = _published()
    for k in ("harness", "trace", "spec_method", "draft_tokens"):
        bare.pop(k)
    assert fb.published_differs(bare, DS_MODEL) == ["harness not recorded", "trace not recorded",
                                                     "spec_method not recorded", "draft_tokens not recorded"]
    assert fb.published_differs(_published(draft_tokens=3), DS_MODEL) == ["draft_tokens 3, the fixed benchmark's is 5"]
    # Inkling has no InferenceX config: no published row of it can be the fixed benchmark's test
    assert "the fixed benchmark states no precision for thinkingmachines/Inkling-2-Mini" in fb.published_differs(
        _published(), "thinkingmachines/Inkling-2-Mini")


def test_a_harness_version_proved_equivalent_is_the_same_test_and_no_other_is():
    """The lead (2026-12-04): InferenceX's TP4 rows ran agentx-harness 1.0.13. The two wheels were diffed
    (docs/agentx_harness_1.0.13_vs_1.0.14.md): no change to the requests, their timing or the metrics, so 1.0.13 counts
    as the file's 1.0.14. A version nobody has diffed stays a difference."""
    assert fb.published_differs(_published(harness="agentx-harness 1.0.13"), DS_MODEL) == []
    assert fb.published_differs(_published(harness="agentx-harness 1.0.12"), DS_MODEL) == [
        "harness 'agentx-harness 1.0.12', the fixed benchmark's is 'agentx-harness 1.0.14'"]
    for (_other, mine), why in fb.HARNESS_SAME.items():
        assert mine == fb.settings()["harness"] and (fb.ROOT / why.split(":")[0]).exists()
