"""Custom accuracy evals (infra/launcher/evals.py): rows, graders, the two built-ins, and the paired decision rule;
a harmless change passes at the stated rate and a planted regression is rejected (simulated, CPU)."""
from __future__ import annotations

import json
import random

import pytest

from infra.launcher import evals as E


# ---- rows and graders -----------------------------------------------------------------------------------------------
def test_rows_are_checked_line_by_line():
    rows = E.parse_rows('{"prompt": "2+2?", "expected": "4"}\n\n{"messages": [{"role": "user", "content": "hi"}], '
                        '"expected": "^h", "grader": "regex"}\n')
    assert [r["grader"] for r in rows] == ["exact", "regex"] and [r["id"] for r in rows] == ["row0", "row1"]
    for bad, msg in (('{"expected": 1}', "line 1: needs a 'prompt'"), ('{"prompt": "x"}', "needs 'expected'"),
                     ('{"prompt": "x", "expected": 1, "grader": "llm_judge"}', "unknown grader 'llm_judge'"),
                     ('{"prompt": "x", "expected": "(", "grader": "regex"}', "not a regular expression"),
                     ('{"prompt": "x", "expected": 1}\nnot json', "line 2: not JSON"), ("", "no rows")):
        with pytest.raises(ValueError, match=msg):
            E.parse_rows(bad)


@pytest.mark.parametrize("grader,text,expected,row,ok", [
    ("exact", "  Paris. ", "paris", {}, True),
    ("exact", "<think>maybe Lyon</think>Paris<|im_end|>", "Paris", {}, True),  # reasoning and end tokens dropped
    ("exact", "<|channel|>analysis<|message|>Lyon?<|end|><|start|>assistant<|channel|>final<|message|>Paris<|return|>",
     ["Paris", "Paris, France"], {}, True),  # gpt-oss: only the final channel counts
    ("exact", "Paris, France", "Paris", {}, False),
    ("contains", "The capital is PARIS.", "paris", {}, True),
    ("regex", "order #A-1234 shipped", r"#A-\d{4}\b", {}, True),
    ("regex", "<think>#A-1234</think>none", r"#A-\d{4}", {}, False),  # a pattern seen only in the reasoning fails
    ("numeric", "so the total is 1,250.", "1250", {}, True),
    ("numeric", "#### 3.14159", 3.14, {"tol": 0.01}, True),
    ("numeric", "#### 3.2", 3.14, {"tol": 0.01}, False),
    ("numeric", "no idea", 4, {}, False),
])
def test_graders(grader, text, expected, row, ok):
    assert E.GRADERS[grader](text, expected, row) is ok


@pytest.mark.parametrize("text", [
    '<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "Paris"}<|call|>',  # gpt-oss
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',  # Qwen
    '{"name": "get_weather", "parameters": {"city": "paris"}}',  # Llama 3
    '[TOOL_CALLS][{"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\"}"}]',  # Mistral, arguments as a string
    '<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{"city": "Paris"}\n```<｜tool▁call▁end｜>',  # DeepSeek
    '<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"city": "Paris"}<|tool_call_end|>',  # Kimi
])
def test_tool_calls_are_read_in_each_templates_format(text):
    assert E.grade_tool_call(text, {"name": "get_weather", "arguments": {"city": "Paris"}}, {})


@pytest.mark.parametrize("text", ['It is sunny in Paris {"city": "Paris"}',  # JSON but no call
                                  '{"name": "get_weather", "arguments": {"city": "Lyon"}}',  # wrong argument
                                  '{"name": "get_stock_price", "arguments": {"city": "Paris"}}',  # wrong tool
                                  '{"name": "get_weather", "arguments": {"city": "Par'])  # cut off
def test_a_wrong_or_missing_tool_call_fails(text):
    assert not E.grade_tool_call(text, {"name": "get_weather", "arguments": {"city": "Paris"}}, {})


def test_the_builtins_are_small_deterministic_and_answerable():
    needle = E.needle_rows([500, 2000])
    assert len(needle) == 8 and needle == E.needle_rows([500, 2000])
    for r in needle:
        assert r["expected"] in r["prompt"] and r["grader"] == "contains"
    assert 1600 <= len(needle[0]["prompt"]) <= 2400 and len(needle[-1]["prompt"]) >= 8000  # ~4 characters a token
    tools = E.tool_call_rows()
    assert len(tools) == 12 and all(E.template_kwargs(r)["tools"] for r in tools)
    right = [json.dumps({"name": r["expected"]["name"], "arguments": r["expected"]["arguments"]}) for r in tools]
    assert E.score("tools", tools, right)["acc"] == 1.0


# ---- the decision rule --------------------------------------------------------------------------------------------
def test_the_sign_test_is_exact():
    assert E.sign_p(0, 0) == 1.0
    assert E.sign_p(5, 0) == 1 / 32
    assert E.sign_p(3, 2) == pytest.approx(16 / 32)


def test_the_stricter_bound_decides_and_is_named():
    ref = [1] * 150 + [0] * 50
    # 6 lost, 0 gained: 3% net > 2% tolerance, and p = 1/64 <= 0.05: both
    d = E.paired_check(ref, [0] * 6 + [1] * 144 + [0] * 50, 0.02, 0.05)
    assert not d["pass"] and d["bound"] == "both"
    # 5 lost, 0 gained: 2.5% > 2% tolerance, p = 1/32 <= 0.05: both; at tolerance 10% the sign test alone rejects
    d = E.paired_check(ref, [0] * 5 + [1] * 145 + [0] * 50, 0.10, 0.05)
    assert not d["pass"] and d["bound"] == "sign test" and "sign test p=0.0312 <= 0.05 is the stricter" in d["why"]
    # 12 lost, 6 gained: 3% net > 2%, but p = 0.12: the tolerance alone rejects
    d = E.paired_check(ref, [0] * 12 + [1] * 138 + [1] * 6 + [0] * 44, 0.02, 0.05)
    assert not d["pass"] and d["bound"] == "tolerance" and "your tolerance is the stricter" in d["why"]
    d = E.paired_check(ref, [0] * 3 + [1] * 147 + [1] * 2 + [0] * 48, 0.02, 0.05)
    assert d["pass"] and (d["losses"], d["wins"], d["allowed_rows"]) == (3, 2, 4)
    assert not E.paired_check(ref, ref[:-1], 0.02, 0.05)["pass"]  # rows must line up


# ---- simulated on CPU: the stated rates --------------------------------------------------------------------------
def _trial(rng, n, flip, loss=0.0):
    """One reference and one candidate pass over n rows. Each row has its own chance q of being answered right; the
    candidate re-decodes a `flip` share of rows (a harmless change: the new answer is right with the same q, so a
    flipped row is as likely won as lost) and, for a planted regression, also loses a `loss` share of right rows."""
    ref, cand = [], []
    for _ in range(n):
        q = rng.choice((0.98, 0.9, 0.7, 0.3))
        r = int(rng.random() < q)
        c = int(rng.random() < q) if rng.random() < flip else r
        if c and rng.random() < loss:
            c = 0
        ref.append(r)
        cand.append(c)
    return ref, cand


@pytest.mark.parametrize("n,flip", [(30, 0.1), (200, 0.05), (200, 0.2), (1000, 0.1)])
def test_a_harmless_change_passes_the_statistical_rule_at_least_1_minus_alpha(n, flip):
    rng, trials = random.Random(n * 1000 + int(flip * 100)), 600
    passed = sum(E.paired_check(*_trial(rng, n, flip), tol=1.0, alpha=0.05)["pass"] for _ in range(trials))
    assert passed / trials >= 0.94  # stated: >= 0.95; 600 trials put the estimate within about 1 point


@pytest.mark.parametrize("n,loss", [(200, 0.08), (1000, 0.03)])
def test_a_planted_regression_is_rejected_by_the_default_rule(n, loss):
    rng, trials = random.Random(n + int(loss * 1000)), 300
    rejected = sum(not E.paired_check(*_trial(rng, n, 0.05, loss), tol=0.02, alpha=0.05)["pass"] for _ in range(trials))
    assert rejected / trials >= 0.95


# ---- before any run: is an eval big enough for the user's tolerance? ----------------------------------------------
def _harmless(rng, n, discord):
    """A harmless change as the size check models it: each row discordant with chance `discord`, lost or won alike."""
    ref, cand = [], []
    for _ in range(n):
        u, same = rng.random(), int(rng.random() < 0.8)
        r, c = (1, 0) if u < discord / 2 else (0, 1) if u < discord else (same, same)
        ref.append(r)
        cand.append(c)
    return ref, cand


@pytest.mark.parametrize("n,tol", [(12, 0.02), (200, 0.02), (600, 0.02), (60, 0.10)])
def test_the_computed_wrong_fail_rate_matches_the_rule_simulated(n, tol):
    rng, trials = random.Random(n), 2000
    sim = sum(not E.paired_check(*_harmless(rng, n, 0.08), tol, 0.05)["pass"] for _ in range(trials)) / trials
    assert abs(E.harmless_fail_rate(n, tol, 0.05, 0.08) - sim) < 0.025


def test_the_smallest_size_keeps_wrong_fails_at_the_stated_rate():
    need = E.min_rows(0.02, 0.05)
    assert 400 < need < 700
    assert E.harmless_fail_rate(need, 0.02, 0.05) <= 0.05 < E.harmless_fail_rate(need // 2, 0.02, 0.05)
    assert E.min_rows(0.0, 0.05) is None  # a tolerance of 0 fails about half of all harmless changes at any size


def test_a_small_eval_is_named_with_its_rate_and_the_owners_two_choices():
    d = E.size_check("needle", 12, 0.02, 0.05)
    assert d["too_small"] and 0.2 < d["wrong_fail"] < 0.35
    assert d["text"].startswith("needle: this eval is too small for your tolerance: expect wrong fails up to 27%")
    assert d["text"].endswith(f"add rows to at least {d['min_rows']:,}, or accept (accept_small)")
    ok = E.size_check("needle", 12, 0.02, 0.05, accepted=True)
    assert ok["text"].endswith("accepted by the owner; the rule is unchanged") and ok["wrong_fail"] == d["wrong_fail"]
    big = E.size_check("faq", 2000, 0.02, 0.05)
    assert not big["too_small"] and "fails at most 4.2% of the time" in big["text"]
    assert "raise your tolerance above 0" in E.size_check("faq", 50, 0.0, 0.05)["text"]


def test_the_candidate_job_gets_the_references_eval_prompts(tmp_path):
    from infra.launcher import job
    (tmp_path / "oracle.json").write_text("{}")
    sets = {"sets": [{"name": "mine", "rows": [{"id": "q", "expected": "4"}], "prompt_ids": [[1, 2]],
                      "ref_correct": [1]}]}
    (tmp_path / "evals.json").write_text(json.dumps(sets))
    files, gsm, evals = job._load_oracle(str(tmp_path / "oracle.json"))
    assert files == {"oracle.json": b"{}"} and gsm == {} and evals == sets
    (tmp_path / "evals.json").rename(tmp_path / "evals.kept.json")  # a reference measured before evals existed
    assert job._load_oracle(str(tmp_path / "oracle.json"))[2] == {}
