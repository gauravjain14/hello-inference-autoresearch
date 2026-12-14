"""The accuracy eval: a fixed GSM8K subset, scored identically for the reference and every candidate (stdlib only).

The subset is the first N rows of the GSM8K test split (deterministic). Prompts are rendered once, on the reference
side, with the checkpoint's own chat template; candidates decode the identical token ids greedily. The answer is the
last number after the last '####' in the final-answer text, else the last number in it.
"""
from __future__ import annotations

import math
import re

FULL = 1319  # questions in the GSM8K test split
MAX_TOKENS = 2048  # the answer-length limit of a model the table below does not name
# Models whose answers run long (their chat template reasons first): the quality benchmark's own limit for GSM8K
# (infra/bench/render.py LIMITS), so the app's reference answers as long as the quality basis did. At 2,048 tokens
# DeepSeek-V4.1-Flash's reference cut 29 of 1,319 answers off (run deepseek-v4-1-flash-h200x4-1203-143750: 0.9591,
# against the basis's 0.9666 at 16,384, where 1 was cut off).
MODEL_MAX_TOKENS = {
    "deepseek-ai/DeepSeek-V4.1-Flash": 16384,
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": 16384,
    "thinkingmachines/Inkling-2-Mini": 8192,
}


def max_tokens(model: str) -> int:
    """The GSM8K answer-length limit for a model (MODEL_MAX_TOKENS, else MAX_TOKENS)."""
    return MODEL_MAX_TOKENS.get(model, MAX_TOKENS)
SECONDS_PER_QUESTION = 0.2  # measured: 200 questions in 16-39 s at 64 concurrent (reference and Resin, Dec 2026 runs)
INSTRUCTION = "\nSolve the problem. Give your final answer as a number after '####'."
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
FINAL_MARKERS = ("<|channel|>final<|message|>",)  # gpt-oss harmony: the final channel


def messages(question: str) -> list[dict]:
    return [{"role": "user", "content": question.strip() + INSTRUCTION}]


def gold(answer: str) -> str | None:
    tail = answer.split("####")[-1]
    m = NUM.findall(tail)
    return _norm(m[-1]) if m else None


def _norm(s: str) -> str:
    s = s.replace(",", "").rstrip(".")
    try:
        v = float(s)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return s


def extract(text: str) -> str | None:
    for mk in FINAL_MARKERS:
        if mk in text:
            text = text.rsplit(mk, 1)[1]
    if "####" in text:
        text = text.rsplit("####", 1)[1]
    m = NUM.findall(text)
    return _norm(m[-1]) if m else None


def blank(text: str) -> bool:
    """Whether an answer is empty once special tokens (<|...|>, </s>) are taken out."""
    return not re.sub(r"<\|[^|<>]*\|>|</?s>", "", text).strip()


def score(golds: list[str | None], texts: list[str]) -> dict:
    preds = [extract(t) for t in texts]
    ok = [int(p is not None and p == g) for p, g in zip(preds, golds)]
    n = len(ok)
    acc = sum(ok) / n if n else 0.0
    return {"eval": "gsm8k", "n": n, "acc": round(acc, 4),
            "stderr": round(math.sqrt(acc * (1 - acc) / n), 4) if n else None,
            "no_answer": sum(p is None for p in preds), "empty": sum(blank(t) for t in texts), "correct": ok}
