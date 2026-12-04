"""The kernel loop's general methods (arc/kernel_tasks.py METHOD): every kar task's DESCRIPTION.md and the kernels
lane's brief carry them, the KB's general/ scope holds them with their evidence, and none names a model's answer."""
from __future__ import annotations

import json
import re
from pathlib import Path

from arc import kb, kernel_tasks
from arc.tests.test_kernel_v2 import PREP_REF, PREP_SITE, PROBE

# names and numbers that belong to one model's answer, never to the general method
FORBIDDEN = re.compile(r"rel_extent|inkling|\b1,?024\b", re.I)
METHOD_IDS = ("general/pattern/kernel-roofline-first", "general/pattern/kernel-region-specialization",
              "general/pattern/kernel-composition-exact-merge", "general/pattern/kernel-read-reference-first")


def _texts() -> dict[str, str]:
    files = kernel_tasks.write(PREP_SITE, task="t", attempt_no=0, base_commit="", profile="P", probe=PROBE,
                               baseline="from reference import reference as kernel_fn\n", base_kernel="",
                               reference=PREP_REF, arch="sm_90", measured={})
    brief = (Path(kernel_tasks.__file__).resolve().parent / "briefs" / "kernels.md").read_text()  # this checkout's
    method = brief[brief.index("How to look for the faster kernel"):brief.index("Checks:")]
    seed = {f.id: f for f in kb.load(include_store=False)}
    return {"METHOD": kernel_tasks.METHOD, "DESCRIPTION.md": files["DESCRIPTION.md"], "kernels.md": method,
            **{i: json.dumps({"claim": seed[i].claim, "condition": seed[i].condition}) for i in METHOD_IDS}}


def test_every_kernel_task_and_the_lane_brief_carry_the_four_methods():
    t = _texts()
    assert kernel_tasks.METHOD in t["DESCRIPTION.md"]
    for text in (t["METHOD"], t["kernels.md"]):
        for word in ("Roofline", "Specialize regions", "Compose", "reference engines"):
            assert word in text, word
        assert "log-sum-exp" in text and "split-K" in text and "at the limit" in text


def test_the_methods_are_general_findings_with_evidence():
    seed = {f.id: f for f in kb.load(include_store=False)}
    for i in METHOD_IDS:
        f = seed[i]
        assert kb.validate(f) == [] and f.scope == {} and "pattern" in f.topics and f.evidence, i


def test_no_method_names_a_model_specific_answer():
    for name, text in _texts().items():
        assert not FORBIDDEN.search(text), (name, FORBIDDEN.search(text).group(0))
