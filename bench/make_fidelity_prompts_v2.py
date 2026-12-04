"""Build the second fidelity prompt set (bench/fidelity_prompts_v2.jsonl): the 19 oracle prompts up to 8k tokens plus 44
short ones.

The decode-path fidelity check had 19 short rows, 12 of them chat pairs, which limits its power (lead, 2026-12-02).
The new rows are short (<= 8k tokens, cheap to score; the long instructions quote our own docs only) and spread over chat, code, math, long instructions and
multi-turn conversations, with thinking off and on. Rows keep the oracle schema's `messages` / `template_kwargs` /
`max_tokens`; the vLLM reference job tokenizes them with the model's chat template and records vLLM's own greedy
continuation. Running it twice gives the same file.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "fidelity_prompts_v2.jsonl"

CHAT = [
    "Explain how a bloom filter works and when it gives false positives.",
    "What are the trade-offs between optimistic and pessimistic locking in a database?",
    "Describe the water cycle to a ten-year-old in four sentences.",
    "Compare RAID 5 and RAID 10 for a write-heavy workload.",
    "Why does the sky look red at sunset? Keep it short.",
    "Give three arguments for and three against a four-day work week.",
    "What does a compiler's register allocator do, and why is it hard?",
    "Explain eventual consistency with one concrete example.",
    "Write a polite email declining a meeting invitation and proposing two other times.",
    "List the main differences between HTTP/2 and HTTP/3.",
]

CODE = [
    "Write a Python generator that yields the prime numbers below n using a segmented sieve.",
    "Implement binary search on a sorted list of integers in Go and handle the not-found case.",
    "Write a TypeScript function that deep-merges two plain objects without mutating either.",
    "Find the bug: def mean(xs): return sum(xs) / len(xs) - it crashes on some inputs. Fix it and add a test.",
    "Write a C function that reverses a singly linked list in place.",
    "Implement a thread-safe bounded queue in Java using ReentrantLock and two Conditions.",
    "Write a SQL query that returns the second highest salary per department from employees(id, dept, salary).",
    "Write a Rust function that parses '12h30m15s' style durations into seconds and returns a Result.",
    "Convert this recursive Fibonacci into an iterative one in Python and give its complexity:\n"
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)",
    "Write a Triton kernel that adds two float32 vectors of length n with a block size of 1024.",
    "Write a regular expression that matches ISO-8601 dates (YYYY-MM-DD) and explain each part.",
    "Write a minimal Dockerfile for a Python FastAPI app that runs as a non-root user.",
]

MATH = [
    "Solve for x: 3x + 7 = 2(x - 4) + 15. Show each step.",
    "A rectangle's length is 3 cm more than twice its width and its perimeter is 54 cm. Find its area.",
    "Prove that the sum of the first n odd numbers is n^2.",
    "What is the probability of rolling at least one six in four rolls of a fair die?",
    "Compute the integral of x * e^x dx.",
    "A shop discounts a jacket by 20%, then by another 15% of the reduced price. What is the total discount?",
    "How many ways can 5 people sit around a round table if rotations count as the same seating?",
    "Find all real solutions of x^2 - 5x + 6 = 0 and verify them.",
    "If a car's value falls 12% per year, after how many whole years is it worth less than half its price?",
    "Show that the square root of 2 is irrational.",
]

MULTI_TURN = [
    [{"role": "user", "content": "I'm planning a 3-day trip to Kyoto. What should I prioritise?"},
     {"role": "assistant", "content": "Day 1: Fushimi Inari early, then Gion. Day 2: Arashiyama bamboo grove and "
                                      "Tenryu-ji. Day 3: Kinkaku-ji and Nishiki market."},
     {"role": "user", "content": "Swap day 2 for something less crowded and explain why."}],
    [{"role": "user", "content": "Write a function that checks whether a string is a palindrome."},
     {"role": "assistant", "content": "def is_palindrome(s):\n    return s == s[::-1]"},
     {"role": "user", "content": "Make it ignore case and punctuation, and add three tests."}],
    [{"role": "user", "content": "What is 17 * 23?"},
     {"role": "assistant", "content": "17 * 23 = 391."},
     {"role": "user", "content": "Now explain a mental-math trick that gets there quickly."}],
    [{"role": "user", "content": "Summarise the CAP theorem."},
     {"role": "assistant", "content": "A distributed store cannot guarantee consistency, availability and "
                                      "partition tolerance all at once; during a partition it must give up "
                                      "consistency or availability."},
     {"role": "user", "content": "Give a real system that chooses availability and one that chooses consistency."}],
]

LONG_TASKS = [
    "Summarise the document above in eight bullet points for an engineer who has not read it.",
    "List every configuration option or environment variable mentioned above with a one-line description.",
    "Write five quiz questions with answers that test understanding of the document above.",
    "Identify three places where the document above is ambiguous and suggest clearer wording.",
    "Extract every function or class name mentioned above and group them by purpose.",
    "Write a short FAQ (six questions) for new users based only on the document above.",
    "Explain the main data flow described above as a numbered sequence of steps.",
    "Point out any statements above that depend on a specific hardware or software version.",
]


def doc_text(index: int, n_chars: int) -> str:
    """Our own documents only (lead, 2026-12-02): the vendored Resin docs in engine/resin/docs and this project's
    docs/, never another team's repository; a different starting file per task, n_chars long."""
    srcs = sorted((ROOT / "engine" / "resin" / "docs").glob("*.md")) + sorted((ROOT / "docs").glob("*.md"))
    srcs = srcs[index % len(srcs):] + srcs[:index % len(srcs)]
    buf, total = [], 0
    for p in srcs:
        t = p.read_text(errors="ignore")
        buf.append(f"\n\n### FILE {p.name}\n{t}")
        total += len(t)
        if total >= n_chars:
            break
    return "".join(buf)[:n_chars]


def main():
    # The oracle's 32k / 120k rows are left out: the fidelity KL gate covers prompts up to 8k tokens (long rows are
    # judged by parity top-1 on the oracle itself), and the 120k row quotes third-party files.
    rows = [json.loads(x) for x in (ROOT / "bench" / "oracle_prompts.jsonl").read_text().splitlines()
            if x.strip() and json.loads(x)["id"] not in ("long32k", "long120k")]
    off = {"thinking": False}
    on = {"thinking": True, "reasoning_effort": "high"}
    for group, prompts in (("chat", CHAT), ("code", CODE), ("math", MATH)):
        for i, q in enumerate(prompts):
            rows.append({"id": f"v2_{group}{i:02d}_{'on' if i % 3 == 2 else 'off'}",
                         "messages": [{"role": "user", "content": q}],
                         "template_kwargs": on if i % 3 == 2 else off, "max_tokens": 256})
    for i, messages in enumerate(MULTI_TURN):
        rows.append({"id": f"v2_multi{i:02d}_off", "messages": messages, "template_kwargs": off, "max_tokens": 256})
    for i, task in enumerate(LONG_TASKS):
        n_chars = (1_000, 2_000, 4_000, 6_000)[i % 4] * 4  # about 1k-6k tokens
        rows.append({"id": f"v2_long{i:02d}_off",
                     "messages": [{"role": "user", "content": doc_text(i, n_chars) + "\n\n" + task}],
                     "template_kwargs": off, "max_tokens": 256})
    # Stability rows for the chat02 position-33 case (lead, 2026-12-02; bistable in our engine): the same 69-token
    # prompt truncated to 34 and 40 tokens, and with its first token repeated (every position shifted by one).
    # If vLLM also flips here it is a property of the model; if it holds at every length, our numerics are less
    # robust at that position. Prompt ids come from the Dec 1 oracle (row 2, chat02_off).
    chat02 = json.loads((ROOT / "data" / "oracle" / "oracle_vllm_20261201.json").read_text())[2]
    assert chat02["id"] == "chat02_off" and len(chat02["prompt_ids"]) == 69
    ids = [int(x) for x in chat02["prompt_ids"]]
    for name, prompt in (("trunc34", ids[:34]), ("trunc40", ids[:40]), ("shift1", ids[:1] + ids)):
        rows.append({"id": f"v2_chat02_{name}", "prompt_ids": prompt, "max_tokens": 8})
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} prompts ({len(rows) - 19} new, 3 of them chat02 stability rows) -> {OUT}")


if __name__ == "__main__":
    main()
