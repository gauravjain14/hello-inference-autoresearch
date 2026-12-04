"""The benchmark-prompt step's own logic (infra/launcher/agentx_prompts.py) with stand-ins for the harness's
conversations and the model's tokenizer; the real run is measured against the trace in docs/profile_phase.md."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

import importlib.util  # noqa: E402

# loaded from its file, without putting infra/launcher on sys.path (its bare module names would shadow others' later)
_spec = importlib.util.spec_from_file_location(
    "agentx_prompts_under_test", Path(__file__).resolve().parents[2] / "infra" / "launcher" / "agentx_prompts.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


class Tok:
    """One token per word; the chat template joins role and content."""

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, tools=None):
        return " ".join(f"{m['role']}: {m['content']}" for m in msgs) + (" tools" if tools else "") + " assistant:"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}

    def decode(self, ids):
        return " ".join("w" for _ in ids)


def turn(words, max_tokens=0, reset=False, trace=("t", 0)):
    return types.SimpleNamespace(raw_messages=[{"role": "user", "content": " ".join(["x"] * words)}], raw_system=None,
                                 raw_tools=None, max_tokens=max_tokens, reset_context=reset,
                                 source_trace_id=trace[0], source_outer_idx=trace[1])


def conv(sid, turns):
    return types.SimpleNamespace(session_id=sid, turns=turns)


def test_a_later_request_holds_earlier_turns_and_replies_of_their_recorded_length_from_the_last_reset():
    tok = Tok()
    c = conv("c", [turn(10, max_tokens=5), turn(20, max_tokens=7), turn(30, reset=True, max_tokens=3), turn(4)])
    ids0, kind0 = A.request(tok, c, 0)
    assert kind0 == A.EXACT and len(ids0) == 1 + 10 + 1  # "user:", ten words, "assistant:"
    ids1, kind1 = A.request(tok, c, 1)
    assert kind1 == A.APPROX and len(ids1) == (1 + 10) + (1 + 5) + (1 + 20) + 1  # the reply: 5 words of filler
    ids3, _ = A.request(tok, c, 3)
    assert len(ids3) == (1 + 30) + (1 + 3) + (1 + 4) + 1  # turns before the reset are not in it


def test_exact_first_turns_come_first_and_later_turns_fill_in(monkeypatch):
    convs = [conv(f"f{i}", [turn(98 + i, trace=(f"f{i}", 0))]) for i in range(3)]          # first turns: 100-102 tokens
    convs += [conv("far", [turn(300, trace=("far", 0))])]                                    # a first turn, too long
    convs += [conv(f"l{i}", [turn(50, max_tokens=10, trace=(f"l{i}", 0)), turn(38, trace=(f"l{i}", 1))])
              for i in range(3)]                                                             # later turns: 102 tokens
    trace = {(f"f{i}", 0): 100 + i for i in range(3)} | {("far", 0): 302} | \
        {(f"l{i}", 0): 52 for i in range(3)} | {(f"l{i}", 1): 95 for i in range(3)}
    monkeypatch.setattr(A, "trace_inputs", lambda repo: trace)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: Tok())))
    out = A.prompts({"tokenizer": "x", "targets": [{"id": "100", "tokens": 100, "n": 5}]}, convs)
    picks = out["targets"]["100"]
    assert [p["kind"] for p in picks] == [A.EXACT] * 3 + [A.APPROX] * 2
    assert all(abs(p["built"] - 100) <= 5 for p in picks[:3]) and picks[3]["built"] == 1 + 50 + 1 + 10 + 1 + 38 + 1
    assert out["length_match"][A.EXACT][0][1] in (100, 101, 102) and out["length_match"][A.APPROX]
