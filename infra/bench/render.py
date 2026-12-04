"""Builds the question set for one model and renders every prompt to token ids (runs inside a CPU container)."""
from __future__ import annotations

import json
import random
import sys

DATA = "/results/bench/data"
LC_GSM8K = "/results/lane_a/full/20261202-211424-full/gsm8k/samples_gsm8k_2026-12-03T05-42-03.850921.jsonl"
SIZES = {"mmlu_pro": 1000, "long": {8000: 32, 32000: 24, 100000: 12}}
LIMITS = {
    "dsv41": {"gsm8k": 16384, "math500": 4096, "mmlu_pro": 2048, "humaneval": 2048, "long": 512},
    "inkling": {"gsm8k": 8192, "math500": 16384, "mmlu_pro": 8192, "humaneval": 8192, "long": 8192},
}


def _rows(name: str) -> list[dict]:
    return [json.loads(x) for x in open(f"{DATA}/{name}.jsonl")]


def build(model: str, render, count, gsm8k_rows: list[dict]) -> dict:
    """{bench: [{id, ids, max_tokens, gold, meta}]}; `render(messages) -> token ids`, `count(text) -> tokens`."""
    import suite
    train = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in _rows("gsm8k_train")]
    benches = {"gsm8k": gsm8k_rows, "math500": suite.math500(_rows("math500")),
               "mmlu_pro": suite.mmlu_pro(_rows("mmlu_pro"), SIZES["mmlu_pro"]),
               "humaneval": suite.humaneval(_rows("humaneval")),
               "long": suite.long_prompts(train, count, SIZES["long"])}
    out = {}
    for name, rows in benches.items():
        out[name] = [{"id": r["id"], "ids": [int(x) for x in render(r["messages"])], "max_tokens": LIMITS[model][name],
                      "gold": r["gold"], "meta": r.get("meta") or {}} for r in rows]
        n = [len(r["ids"]) for r in out[name]]
        print(f"[render] {model} {name}: {len(n)} prompts, tokens min {min(n)} mean {sum(n) // len(n)} max {max(n)}",
              flush=True)
    for length in SIZES["long"]:
        n = [len(r["ids"]) for r in out["long"] if r["meta"]["length"] == length]
        print(f"[render] {model} long {length}: {len(n)} prompts, tokens {min(n)} to {max(n)}", flush=True)
    return out


def gsm8k_lmeval() -> list[dict]:
    """The 1,319 five-shot chat prompts lm-eval sent to our engine in the 0.9682 run (its own logged requests)."""
    out = []
    for line in open(LC_GSM8K):
        r = json.loads(line)
        if r["filter"] != "strict-match":
            continue
        msgs = json.loads(r["arguments"]["gen_args_0"]["arg_0"][0])
        out.append({"id": f"gsm8k/{r['doc_id']}", "messages": msgs, "gold": r["target"].split("####")[-1].strip()})
    assert len(out) == 1319
    return out


def gsm8k_zero_shot(instruction: str) -> list[dict]:
    """The zero-shot prompt of infra/launcher/gsm8k.py (Inkling's earlier runs), on the whole 1,319-question test set."""
    rows = [json.loads(x) for x in open(f"{DATA}/gsm8k_test.jsonl")]
    assert len(rows) == 1319
    return [{"id": f"gsm8k/{i}", "messages": [{"role": "user", "content": r["question"].strip() + instruction}],
             "gold": r["answer"].split("####")[-1].strip()} for i, r in enumerate(rows)]


def save(model: str, suite_dict: dict, extra: dict) -> dict:
    import hashlib
    import os
    os.makedirs("/results/bench/suite", exist_ok=True)
    body = json.dumps(suite_dict)
    path = f"/results/bench/suite/{model}.json"
    open(path, "w").write(body)
    info = {"path": path, "sha256": hashlib.sha256(body.encode()).hexdigest(),
            "sizes": {k: len(v) for k, v in suite_dict.items()},
            "prompt_tokens": {k: sum(len(r["ids"]) for r in v) for k, v in suite_dict.items()}, **extra}
    json.dump(info, open(f"/results/bench/suite/{model}.info.json", "w"), indent=1)
    return info
