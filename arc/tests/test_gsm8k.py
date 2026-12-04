"""The launcher's GSM8K scorer (infra/launcher/gsm8k.py): the same function scores the reference and every candidate,
so what it reads as the answer decides every accuracy gate."""
from __future__ import annotations

import pytest

from infra.launcher import gsm8k as G

GOLD = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips.\n#### 72"


def test_the_gold_answer_is_the_number_after_the_marker():
    assert G.gold(GOLD) == "72"
    assert G.gold("so #### 1,000") == "1000" and G.gold("#### -3") == "-3" and G.gold("#### 2.50") == "2.5"
    assert G.gold("no answer here") is None


@pytest.mark.parametrize("text,answer", [
    ("48 + 24 = 72.\n#### 72", "72"),
    ("The answer is 72.", "72"),  # no marker: the last number
    ("#### 1,250", "1250"),
    ("She pays $18.00 in total.", "18"),  # 18.00 and 18 are the same answer
    ("#### 70\nWait, recount: 48 + 24.\n#### 72", "72"),  # the last marker
    ("<|channel|>analysis<|message|>maybe 70, or #### 71<|end|><|start|>assistant<|channel|>final<|message|>"
     "48 + 24 = 72\n#### 72<|return|>", "72"),  # gpt-oss: only the final channel
    ("I am not sure.", None),
])
def test_the_answer_read_from_a_response(text, answer):
    assert G.extract(text) == answer


def test_after_the_marker_the_last_number_counts_as_documented():
    # the module's stated rule (the last number after the last '####'), pinned: a change to it changes every
    # reference accuracy, so it must be a decision, not a side effect
    assert G.extract("#### 72 clips (48 in April, 24 in May)") == "24"


def test_scores_count_right_wrong_and_unanswered_rows():
    s = G.score(["72", "5", "10", None], ["#### 72", "#### 6", "no idea", "#### 3"])
    assert (s["n"], s["acc"], s["no_answer"], s["correct"]) == (4, 0.25, 1, [1, 0, 0, 0])
    assert s["stderr"] == pytest.approx((0.25 * 0.75 / 4) ** 0.5, abs=1e-4)
    assert G.score([], [])["stderr"] is None


def test_the_prompt_asks_for_the_marker_the_scorer_reads():
    m = G.messages("  What is 2 + 2?  ")
    assert m == [{"role": "user", "content": "What is 2 + 2?" + G.INSTRUCTION}] and "####" in G.INSTRUCTION


def test_the_answer_limit_is_the_models_own_and_part_of_the_reference_key(tmp_path):
    """DeepSeek-V4.1-Flash reasons before it answers: at 2,048 tokens its reference cut 29 of 1,319 answers off (0.9591
    against the quality basis's 0.9666 at 16,384). The reference job asks for the model's own limit, and a reference
    answered under another limit is a different reuse key, so it is never reused as if it were the same measurement."""
    from arc import reuse
    from arc.orchestrator import Orchestrator
    from arc.spec import RunSpec
    assert G.max_tokens("deepseek-ai/DeepSeek-V4.1-Flash") == 16384 and G.max_tokens("openai/gpt-oss-20b") == G.MAX_TOKENS
    keys = {}
    for model, own in (("deepseek-ai/DeepSeek-V4.1-Flash", None), ("deepseek-ai/DeepSeek-V4.1-Flash", 2048),
                       ("openai/gpt-oss-20b", None)):
        o = Orchestrator.__new__(Orchestrator)
        o.spec = RunSpec.model_validate({"model": model, "fidelity": {"gsm8k_max_tokens": own}})
        p = o.reference_params()
        keys[(model, own)] = reuse.key_sha(reuse.key("reference", o.spec, "r", "img", tmp_path, p))
        assert p == ({} if (own or G.max_tokens(model)) == G.MAX_TOKENS else {"gsm_max_tokens": 16384})
    # the default limit adds nothing to the key, so references made before the limit existed still match their own
    assert keys[("deepseek-ai/DeepSeek-V4.1-Flash", None)] != keys[("deepseek-ai/DeepSeek-V4.1-Flash", 2048)]
    o.spec = RunSpec.model_validate({"model": "deepseek-ai/DeepSeek-V4.1-Flash", "fidelity": {"gsm8k_max_tokens": 2048}})
    assert reuse.key("reference", o.spec, "r", "img", tmp_path, {})["settings"]["gsm_max_tokens"] == 2048


def test_the_limits_are_the_quality_benchmarks_own():
    import importlib.util
    from pathlib import Path
    path = Path(G.__file__).parents[1] / "bench" / "render.py"
    if not path.exists():
        pytest.skip("no quality benchmark in this checkout (infra/bench)")
    spec = importlib.util.spec_from_file_location("bench_render", path)
    render = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(render)
    names = {"deepseek-ai/DeepSeek-V4.1-Flash": "dsv41", "thinkingmachines/Inkling-2-Mini": "inkling"}
    assert {m: render.LIMITS[k]["gsm8k"] for m, k in names.items()} == G.MODEL_MAX_TOKENS


def test_a_reference_answered_under_another_limit_is_measured_again_before_the_engine(tmp_path, monkeypatch):
    import json
    import arc.orchestrator as om
    from arc.spec import RunSpec
    monkeypatch.setattr(om, "ROOT", tmp_path)
    (tmp_path / "runs/r/artifacts/reference").mkdir(parents=True)
    (tmp_path / "runs/r/artifacts/reference/gsm8k.json").write_text(json.dumps({"max_tokens": 2048}))
    first = {"gsm8k_file": "runs/r/artifacts/reference/gsm8k.json", "reference_engine": {"engine": "vllm"},
             "accuracy": {"eval": "gsm8k", "acc": 0.9591, "n": 1319}}
    o = om.Orchestrator.__new__(om.Orchestrator)
    o.spec = RunSpec.model_validate({"model": "deepseek-ai/DeepSeek-V4.1-Flash"})
    recs, jobs, after = [], [], []
    phases = [first]
    o.result = lambda phase: phases[-1] if phase == "reference" else None
    o.rec = lambda stream, kind, **kw: recs.append((stream, kind, kw)) or "sha"
    o.reused = lambda kind, params: None
    o.job = lambda name, params, tag: jobs.append((name, params, tag)) or {
        "accuracy": {"eval": "gsm8k", "acc": 0.97, "n": 1319, "truncated": 1}, "gsm8k_file": "x"}
    o.after_phase = lambda name, res, sha: after.append((name, res))
    o.reference_at_own_settings()
    assert jobs == [("reference", {"gsm_max_tokens": 16384, "job_suffix": "limit16384"}, "reference-limit16384")]
    done = [kw for s, k, kw in recs if k == "phase_done"]
    assert done and done[0]["phase"] == "reference" and done[0]["replaces_limit"] == 2048 and after[0][0] == "reference"
    assert done[0]["result"]["reference_engine"] == {"engine": "vllm"}  # the engine that served it, carried over
    phases.append({**first, "gsm8k_file": "runs/r/artifacts/reference-limit16384/gsm8k.json"})  # now at its own limit
    (tmp_path / "runs/r/artifacts/reference-limit16384").mkdir(parents=True)
    (tmp_path / "runs/r/artifacts/reference-limit16384/gsm8k.json").write_text(json.dumps({"max_tokens": 16384}))
    o.reference_at_own_settings()
    assert len(jobs) == 1  # once: a reference at the run's own limit is kept
    phases.append({"accuracy": {}})  # a limit it cannot read (a dry run's reference): nothing to do
    o.reference_at_own_settings()
    assert len(jobs) == 1
