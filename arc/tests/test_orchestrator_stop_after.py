"""A run can end after a named phase: for a hardware probe, or any analysis that needs no more (spec.stop_after)."""
import pytest

from arc.spec import RunSpec


def test_the_setting_is_accepted_only_for_real_phases_and_is_off_by_default():
    base = {"model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 1}}
    assert RunSpec.model_validate(base).stop_after is None
    assert RunSpec.model_validate({**base, "stop_after": "hardware"}).stop_after == "hardware"
    with pytest.raises(Exception):
        RunSpec.model_validate({**base, "stop_after": "loop"})


def test_the_orchestrator_reads_it_after_the_phase_is_recorded():
    src = __import__("pathlib").Path(__import__("arc.orchestrator", fromlist=["x"]).__file__).read_text()
    i = src.index("self.spec.stop_after == name")
    before = src[:i]
    assert before.rindex("self.after_phase(name, res, sha)") > before.rindex("phase_start")  # the phase is recorded first
    assert "stopped after" in src[i:i + 400] and "return 0" in src[i:i + 600]
