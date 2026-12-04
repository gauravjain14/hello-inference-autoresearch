"""Build the fixed oracle prompt set (bench/oracle_prompts.jsonl).

It mixes short chat prompts (thinking off and on) with long raw-text prompts. The long ones are built from public
Apache-2.0 docs in third_party/, so sparse attention, the indexer and Engram get exercised at 8k-120k tokens.
Running it twice gives the same file.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "oracle_prompts.jsonl"

CHAT = [
    "Write a Python function that merges overlapping intervals and explain its complexity.",
    "Implement an LRU cache in Rust with O(1) get and put. Show the code only.",
    "A train leaves at 3:15 pm going 84 km/h; another leaves the same station at 4:00 pm going 105 km/h. When does the second catch up?",
    "Explain the difference between TCP congestion control algorithms Reno and BBR in five bullet points.",
    "Write a bash one-liner that finds the 10 largest files under the current directory, human-readable sizes.",
    "Given a SQL table orders(id, user_id, amount, created_at), write a query for each user's 3 most recent orders.",
    "What is the derivative of x^x? Show the steps.",
    "Translate to French: 'The inference engine schedules prefill and decode on the same GPU.'",
    "Write a CUDA kernel that computes a row-wise softmax for a [rows, 4096] float tensor, one block per row.",
    "Summarize the causes of the 2008 financial crisis in under 120 words.",
    "Refactor this into idiomatic Python: for i in range(len(xs)):\n    if xs[i] % 2 == 0:\n        out.append(xs[i]*xs[i])",
    "You are a coding agent. The test `test_parse_date` fails with ValueError on '2026-02-30'. Propose a fix and a test.",
]


def long_text(n_chars: int) -> str:
    srcs = sorted((ROOT / "third_party" / "resin" / "docs").glob("*.md")) + \
        sorted((ROOT / "third_party" / "InferenceX").glob("*.md")) + \
        sorted((ROOT / "third_party" / "resin" / "models" / "cuda" / "resin_models_cuda" / "deepseek_v41").glob("*.py"))
    buf = []
    total = 0
    while total < n_chars:
        for p in srcs:
            t = p.read_text(errors="ignore")
            buf.append(f"\n\n### FILE {p.name}\n{t}")
            total += len(t)
            if total >= n_chars:
                break
    return "".join(buf)[:n_chars]


def main():
    rows = []
    for i, q in enumerate(CHAT):
        rows.append({"id": f"chat{i:02d}_off", "messages": [{"role": "user", "content": q}],
                     "template_kwargs": {"thinking": False}, "max_tokens": 256})
    for i, q in enumerate(CHAT[:6]):
        rows.append({"id": f"chat{i:02d}_on", "messages": [{"role": "user", "content": q}],
                     "template_kwargs": {"thinking": True, "reasoning_effort": "high"}, "max_tokens": 256})
    for n_tok in (8_000, 32_000, 120_000):
        body = long_text(n_tok * 4)
        rows.append({"id": f"long{n_tok // 1000}k",
                     "messages": [{"role": "user", "content": body + "\n\nQuestion: list every file name above "
                                   "that defines a class, then say which one handles Engram."}],
                     "template_kwargs": {"thinking": False}, "max_tokens": 192})
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} prompts -> {OUT}")


if __name__ == "__main__":
    main()
