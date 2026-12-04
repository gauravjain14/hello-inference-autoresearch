"""The benchmark questions: which rows, the exact chat messages, the token limit, and the long-prompt generator.

Everything is fixed by seeds, so both engines get the same questions in the same order. Prompts are rendered to token
ids once per model and both engines are sent those ids (infra/bench/render.py). Grading is in infra/bench/grade.py.
"""
from __future__ import annotations

import random

SEED = 20261203

MATH_TAIL = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
MMLU_HEAD = ("The following is a multiple choice question about {category}. Think step by step and then finish your "
             "answer with \"The answer is (X)\" where X is the correct letter choice.\n\n")
HUMANEVAL_HEAD = ("Write a complete Python solution for the task below. Return the whole function, including its "
                  "signature and any imports it needs, in one ```python code block.\n\n")


def math500(rows: list[dict]) -> list[dict]:
    return [{"id": f"math500/{r['unique_id']}", "messages": [{"role": "user", "content": r["problem"] + MATH_TAIL}],
             "gold": r["answer"], "meta": {"level": r["level"], "subject": r["subject"]}} for r in rows]


def mmlu_pro(rows: list[dict], n: int) -> list[dict]:
    """A fixed random subset, in one random order over all 14 subjects."""
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    out = []
    for r in rows[:n]:
        options = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r["options"]))
        text = MMLU_HEAD.format(category=r["category"]) + f"Question: {r['question']}\nOptions:\n{options}\n"
        out.append({"id": f"mmlu_pro/{r['question_id']}", "messages": [{"role": "user", "content": text}],
                    "gold": r["answer"], "meta": {"category": r["category"]}})
    return out


def humaneval(rows: list[dict]) -> list[dict]:
    return [{"id": r["task_id"], "messages": [{"role": "user", "content": HUMANEVAL_HEAD + "```python\n" + r["prompt"] +
                                               "\n```"}],
             "gold": {"prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"]}} for r in rows]


# ---- long prompts --------------------------------------------------------------------------------------------------
ADJ = "amber brisk calm dusty eager faint gentle hollow ivory jolly keen lofty mellow noble opal proud quiet rustic".split()
NOUN = "anchor bridge candle desert engine forest garden harbor island jungle kettle lantern meadow needle orchard".split()


def _filler(texts: list[str], rng: random.Random, count, target: int) -> list[str]:
    """Shuffled GSM8K training questions with their worked answers, until `target` tokens."""
    order = list(range(len(texts)))
    rng.shuffle(order)
    out, n = [], 0
    for i in order * 4:
        out.append(texts[i])
        n += count(texts[i]) + 1
        if n >= target:
            return out
    raise ValueError("not enough filler")


def _place(filler: list[str], inserts: list[str], rng: random.Random) -> str:
    """Put each insert at a random place, keeping the inserts in their own order."""
    spots = sorted(rng.sample(range(len(filler) + 1), len(inserts)))
    parts, k = [], 0
    for i, para in enumerate(filler):
        while k < len(inserts) and spots[k] == i:
            parts.append(inserts[k])
            k += 1
        parts.append(para)
    parts += inserts[k:]
    return "\n\n".join(parts)


def long_prompts(filler_texts: list[str], count, lengths: dict[int, int]) -> list[dict]:
    """Three tasks at each length (`lengths`: tokens -> questions per task):
    codes   eight access codes are hidden in the text; four are asked for, all four must be right
    trace   a variable is copied along a chain of five names (with three other chains); list every name with its value
    lookup  a list of random key: value pairs fills the whole prompt; give the value of one key
    """
    out = []
    for length, per_task in lengths.items():
        for task in ("codes", "trace", "lookup"):
            for i in range(per_task):
                rng = random.Random(f"{SEED}/{task}/{length}/{i}")
                budget = length - 400
                if task == "codes":
                    names = rng.sample([f"{a} {n}" for a in ADJ for n in NOUN], 8)
                    codes = [str(rng.randrange(1_000_000, 10_000_000)) for _ in names]
                    doc = _place(_filler(filler_texts, rng, count, budget),
                                 [f"Note: the access code of the {n} is {c}." for n, c in zip(names, codes)], rng)
                    asked = rng.sample(range(8), 4)
                    q = ("The text above contains notes with access codes. Give the access codes of "
                         + ", ".join(f"the {names[k]}" for k in asked)
                         + ", in that order. End with one line: CODES: code, code, code, code")
                    gold = [codes[k] for k in asked]
                elif task == "trace":
                    letters = rng.sample([a + b + c for a in "ABCDEFGH" for b in "JKLMNPQR" for c in "STUVWXYZ"], 20)
                    chains = [letters[k * 5:k * 5 + 5] for k in range(4)]
                    values = [str(rng.randrange(10_000, 100_000)) for _ in chains]
                    lines = []
                    cursors = [0] * 4
                    while any(c < 5 for c in cursors):
                        k = rng.choice([k for k in range(4) if cursors[k] < 5])
                        ch, p = chains[k], cursors[k]
                        lines.append(f"Set VAR {ch[p]} = " + (values[k] if p == 0 else f"VAR {ch[p - 1]}") + ".")
                        cursors[k] += 1
                    doc = _place(_filler(filler_texts, rng, count, budget), lines, rng)
                    q = ("The text above contains variable assignments of the form 'Set VAR X = ...'. Which variables "
                         f"end up with the value {values[0]}? There are five of them, directly or by copying. "
                         "End with one line: VARS: name, name, name, name, name")
                    gold = sorted(chains[0])
                else:
                    lines, n = [], 0
                    while n < budget:
                        line = f"{rng.getrandbits(48):012x}: {rng.getrandbits(48):012x}"
                        lines.append(line)
                        n += count(line) + 1
                    key, value = rng.choice(lines).split(": ")
                    doc = "\n".join(lines)
                    q = (f"The list above has one 'key: value' pair on each line. What is the value of the key {key}? "
                         "End with one line: VALUE: value")
                    gold = value
                head = "Read the following text. A question about it comes at the end.\n\n"
                out.append({"id": f"long/{length}/{task}/{i}",
                            "messages": [{"role": "user", "content": head + doc + "\n\n" + q}],
                            "gold": gold, "meta": {"task": task, "length": length}})
    random.Random(SEED).shuffle(out)  # mixed lengths and tasks, so a prefix of the set is a fair sample
    return out
