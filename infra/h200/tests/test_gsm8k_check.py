"""CPU tests for the h200 gate's GSM8K scorer: the lm-eval task's answer extraction and match rules
(evals/gsm8k.yaml) and the gate's check on its scores (gate_verdict.gsm8k_check)."""
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gate_verdict import GSM8K_FLOOR, gsm8k_check  # noqa: E402

TASK = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "evals", "gsm8k.yaml")))


def _strict(response: str) -> str:
    """lm-eval 0.4's RegexFilter with the task's strict-match settings (findall, group_select, take_first); lm_eval
    itself does not import on this machine (its transformers import needs a working flash_attn)."""
    f = next(x for x in TASK["filter_list"] if x["name"] == "strict-match")["filter"][0]
    m = re.findall(f["regex_pattern"], response)
    if not m:
        return "[invalid]"
    m = m[f["group_select"]]
    if isinstance(m, tuple):
        m = [x for x in m if x][0]
    return m.strip()


def _match(pred: str, target: str) -> bool:
    """lm-eval's exact_match with the task's regexes_to_ignore and ignore_case, applied to both sides."""
    metric = TASK["metric_list"][0]
    for rx in metric["regexes_to_ignore"]:
        pred, target = re.sub(rx, "", pred), re.sub(rx, "", target)
    if metric["ignore_case"]:
        pred, target = pred.lower(), target.lower()
    return pred == target


GOLD = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips.\n#### 72"


def test_strict_match_reads_the_number_after_the_last_marker():
    assert _match(_strict("48 + 24 = 72.\n#### 72"), GOLD)
    assert _match(_strict("#### 70\nWait, recount.\n#### 72"), GOLD)  # group_select -1: the last marker wins
    assert _match(_strict("#### 72."), GOLD)  # a trailing period is ignored
    assert _match(_strict("#### 1,000"), "so #### 1000")  # thousands separators are ignored


def test_strict_match_fails_answers_without_the_exact_format():
    assert _strict("The answer is 72.") == "[invalid]"  # no marker: wrong under strict-match, whatever the number
    assert _strict("#### $72") == "[invalid]"  # a currency sign right after the marker is not captured
    assert not _match(_strict("#### 72.5"), GOLD)


def _full(score, err=0.005, n=1319):
    return {"gsm8k": {"scores": {"exact_match,strict-match": score, "exact_match_stderr,strict-match": err},
                      "n_samples": n}}


def test_the_gate_passes_at_or_above_the_floor_and_the_accepted_engines_lower_ci():
    before = _full(0.9689, 0.0048)
    assert gsm8k_check(_full(0.9674), before)["pass"]
    c = gsm8k_check(_full(0.955), before)  # below 0.9689 - 1.96 x 0.0048 = 0.9595
    assert not c["pass"] and c["ci95_before"] == [0.9595, 0.9783]
    assert not gsm8k_check(_full(GSM8K_FLOOR - 0.01, 0.005), _full(GSM8K_FLOOR - 0.01, 0.005))["pass"]  # floor
    assert not gsm8k_check(_full(0.97), None)["pass"]  # no accepted engine to compare with: not passed
    assert not gsm8k_check({"gsm8k": {}}, before)["pass"]  # not measured
