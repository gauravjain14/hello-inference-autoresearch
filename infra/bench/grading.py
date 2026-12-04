"""Grading: the same code for every engine (CPU container). Writes one row per question and pass."""
from __future__ import annotations

import glob
import json
import os
import re

RUNS = "/results/bench/runs"
NUM_STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def final_text(model: str, text: str) -> str | None:
    """The answer part. Inkling writes thinking first, then its answer after <|content_text|>; without that marker the
    answer was never reached (the token limit came first), which counts as wrong."""
    if model != "inkling":
        return text
    if "<|content_text|>" not in text:
        return None
    return text.rsplit("<|content_text|>", 1)[1].split("<|end_message|>")[0].split("<|content_model_end_sampling|>")[0]


def _num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").rstrip(".")
    try:
        v = float(s)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return s


def gsm8k_strict(text: str, gold: str) -> bool:
    """lm-eval's `strict-match` for InferenceX's task file: the first '#### number', compared without commas."""
    m = NUM_STRICT.findall(text)
    if not m:
        return False
    norm = lambda s: re.sub(r"\.$", "", re.sub(r",|\$", "", s)).lower()  # noqa: E731
    return norm(m[0]) == norm(gold)


def gsm8k_last(text: str, gold: str) -> bool:
    """infra/launcher/gsm8k.py's rule: the last number after the last '####', else the last number."""
    if "####" in text:
        text = text.rsplit("####", 1)[1]
    m = NUM.findall(text)
    return bool(m) and _num(m[-1]) == _num(gold)


def _boxed(text: str) -> str | None:
    k = text.rfind("\\boxed")
    if k < 0:
        return None
    i = text.find("{", k)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 1:j]
    return None


def math_ok(text: str, gold: str) -> bool:
    from math_verify import parse, verify
    b = _boxed(text)
    if b is None:
        return False
    if b.strip() == gold.strip():
        return True
    try:
        return bool(verify(parse(f"${gold}$", parsing_timeout=None), parse(f"\\boxed{{{b}}}", parsing_timeout=None),
                           timeout_seconds=None))
    except Exception:  # noqa: BLE001
        return False


def mmlu_ok(text: str, gold: str) -> bool:
    m = re.findall(r"answer is \**\(?\**([A-J])\b", text) or re.findall(r"[aA]nswer:\s*\**\(?([A-J])\b", text)
    if not m:
        m = re.findall(r"\\boxed\{\(?(?:\\text\{)?\(?([A-J])", text)
    return bool(m) and m[-1] == gold


def program(text: str, gold: dict) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = next((b for b in reversed(blocks) if f"def {gold['entry_point']}" in b), None)
    if code is None:
        if f"def {gold['entry_point']}" in text and not blocks:
            code = text
        elif blocks:
            code = gold["prompt"] + blocks[-1]
        else:
            return None
    head = gold["prompt"].split("def ")[0]  # the task's own imports and helpers before the first function
    helper = gold["prompt"][:gold["prompt"].rfind(f"def {gold['entry_point']}")]  # earlier helper functions, if any
    return (helper if "def " in helper else head) + "\n" + code + "\n\n" + gold["test"] + f"\n\ncheck({gold['entry_point']})\n"


def long_ok(task: str, text: str, gold) -> bool:
    if task == "codes":
        m = re.findall(r"CODES:\s*(.*)", text)
        return bool(m) and re.findall(r"\d{7}", m[-1]) == gold
    if task == "trace":
        m = re.findall(r"VARS:\s*(.*)", text)
        return bool(m) and sorted(set(re.findall(r"\b[A-H][J-R][S-Z]\b", m[-1]))) == gold
    m = re.findall(r"VALUE:\s*\W*([0-9a-f]{12})", text)
    return bool(m) and m[-1] == gold


def grade_rows(model: str, bench: str, rows: list[dict], gold: dict, code_map) -> list[dict]:
    out, jobs = [], []
    for r in rows:
        q = gold[r["id"]]
        text = None if "error" in r else final_text(model, r["text"])
        g = {"id": r["id"], "finish": r.get("finish"), "n_out": r.get("n_out"), "answered": text is not None,
             "meta": q["meta"], "error": r.get("error")}
        t = text or ""
        if bench == "gsm8k":
            g["ok_strict"] = gsm8k_strict(t, q["gold"])
            g["ok"] = g["ok_strict"] if model == "dsv41" else gsm8k_last(t, q["gold"])
        elif bench == "math500":
            g["ok"] = math_ok(t, q["gold"])
        elif bench == "mmlu_pro":
            g["ok"] = mmlu_ok(t, q["gold"])
        elif bench == "long":
            g["ok"] = long_ok(q["meta"]["task"], t, q["gold"])
        elif bench == "humaneval":
            p = program(t, q["gold"]) if text is not None else None
            g["ok"] = False
            if p:
                jobs.append({"id": r["id"], "program": p})
        out.append(g)
    if jobs:
        ok = {}
        for res in code_map([jobs[i:i + 10] for i in range(0, len(jobs), 10)]):
            if isinstance(res, list):
                ok.update({x["id"]: x["ok"] for x in res})
        for g in out:
            if g["id"] in ok:
                g["ok"] = ok[g["id"]]
        missing = [j["id"] for j in jobs if j["id"] not in ok]
        if missing:
            raise RuntimeError(f"{len(missing)} programs were not run: {missing[:5]}")
    return out


def grade_runs(model: str, tags: list[str], code_map) -> dict:
    suite = json.load(open(f"/results/bench/suite/{model}.json"))
    report = {}
    for tag in tags:
        for path in sorted(glob.glob(f"{RUNS}/{tag}/*.pass*.jsonl")):
            name, pas = re.match(r"(.+)\.pass(\d+)\.jsonl", os.path.basename(path)).groups()
            bench = {"trace32k": "long", "humaneval32k": "humaneval"}.get(name, name)  # a variant: the same questions and grading, another limit
            rows = [json.loads(x) for x in open(path)]
            rows.sort(key=lambda r: r["i"])
            gold = {r["id"]: r for r in suite[bench]}
            graded = grade_rows(model, bench, rows, gold, code_map)
            report[f"{tag}|{name}|{pas}"] = {
                "rows": [[g["id"], int(bool(g["ok"])), g["finish"], g["n_out"], int(g["answered"])] for g in graded],
                "n": len(graded), "of": len(suite[bench]) if bench == name else len(rows), "errors": sum(g["error"] is not None for g in graded),
                "cut_off": sum(g["finish"] == "length" for g in graded),
                "acc": sum(bool(g["ok"]) for g in graded) / max(1, len(graded))}
    return report
