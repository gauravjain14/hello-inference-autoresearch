"""Captured conversations are replayed as they were recorded, and a replay that was not is an error (infra/launcher/
replay.py). The numbers are those of 2026-12-03, when two speed gates replayed prompts 2.5 times too long."""
from __future__ import annotations

import json

import pytest

from arc import trace_schema
from infra.launcher import job, loadgen, replay

# one captured conversation: each request's whole prompt, and its reply
WHOLE = [(3114, 101), (3636, 95), (4093, 110), (4551, 120), (5135, 88), (5708, 140), (6368, 90)]


def captured(sid="a", base=0, turns=WHOLE, shared=4):
    rows, uniq = [], 1000 + base
    blocks = list(range(1, shared + 1))  # a shared system prompt
    for t, (n, out) in enumerate(turns):
        need = -(-n // 512)
        while len(blocks) < need:
            uniq += 1
            blocks = [*blocks, uniq]
        rows.append({"session_id": sid, "input_length": n, "output_length": out, "hash_ids": list(blocks[:need]),
                     **({"delay": 300.0} if t else {"timestamp": 0.0})})
        blocks = blocks[: n // 512]  # the last, partial block is not a whole block of the next turn
    return rows


def aiperf_sends(rows):
    """What aiperf does with a session's rows: every earlier turn and reply again, then this row's text."""
    total, out = {}, []
    for r in rows:
        sid = r["session_id"]
        prompt = total.get(sid, 0) + r["input_length"]
        out.append((sid, prompt))
        total[sid] = prompt + r["output_length"]
    return out


def export(rows, wobble=0):
    n = {}
    lines = []
    for sid, prompt in aiperf_sends(rows):
        t = n[sid] = n.get(sid, -1) + 1
        lines.append({"metadata": {"conversation_id": sid, "turn_index": t, "benchmark_phase": "profiling"},
                      "metrics": {"input_sequence_length": {"value": prompt + (wobble if t else 0)}}})
    return lines


@pytest.mark.parametrize("turns", ["auto", "whole"])
def test_every_replayed_prompt_is_the_recorded_one(turns):
    rows = captured("a") + captured("b", base=5000)
    sent, done = replay.new_parts(rows, turns)
    assert [p for _, p in aiperf_sends(sent)] == [r["input_length"] for r in rows]
    assert done["cut_to_new_part"] == 12 and done["started_anew"] == 0
    assert [r["input_length"] for r in sent[:3]] == [3114, 421, 362]
    assert sent[0]["hash_ids"] == rows[0]["hash_ids"] and sent[1]["delay"] == 300.0  # the first turn, and think times
    ids = [set(r["hash_ids"]) for r in sent]  # new text is new: no later turn shares a block with any other row
    assert all(not (a & b) for i, a in enumerate(ids) for b in ids[i + 1:] if i % 7 or ids.index(b) % 7)
    trace_schema.validate("".join(json.dumps(r) + "\n" for r in sent))  # aiperf's own rules still hold
    assert replay.check(export(sent), sent)[0] is None


def test_the_replay_of_2026_12_03_is_an_error():
    rows = captured()
    assert [p for _, p in aiperf_sends(rows)][:4] == [3114, 6851, 11039, 15700]  # 2 to 6 times too long
    sent, _ = replay.new_parts(rows)
    why, info = replay.check(export(rows), sent)  # the old way: the whole prompts were sent as new parts
    assert "not the recorded traffic: 6 of 7 prompts" in why and "turn 2: 6,851 tokens, 3,636 recorded" in why
    assert info["requests"] == 7 and info["off"] == 6


def test_the_check_allows_64_tokens_or_2_percent_and_no_more():
    sent, _ = replay.new_parts(captured())
    assert replay.check(export(sent, wobble=44), sent)[0] is None  # the largest seen live: replies cost a few tokens
    assert replay.check(export(sent, wobble=-64), sent)[0] is None
    assert "turn 2" in replay.check(export(sent, wobble=-80), sent)[0]
    long, _ = replay.new_parts(captured(turns=[(40_000, 100), (41_000, 100)]))
    assert replay.check(export(long, wobble=800), long)[0] is None  # 2% of 41,000 is 820
    assert replay.check(export(long, wobble=900), long)[0]


def test_nothing_matched_is_never_a_pass():
    sent, _ = replay.new_parts(captured())
    for lines in ([], [None, "x", {}], [{"metadata": {"conversation_id": "other", "turn_index": 0,
                                                       "benchmark_phase": "profiling"},
                                          "metrics": {"input_sequence_length": 5}}],
                  [{**export(sent)[0], "error": {"type": "X"}}]):
        assert "could not be checked" in replay.check(lines, sent)[0]


def test_a_trace_in_the_load_tools_own_form_is_left_alone():
    """aiperf's documented multi-turn form: later rows hold only the new part."""
    rows = [{"session_id": "s", "input_length": 300, "output_length": 40, "timestamp": 0},
            {"session_id": "s", "input_length": 150, "output_length": 20, "delay": 2},
            {"input_length": 900, "output_length": 5, "timestamp": 5, "hash_ids": [1, 2]}]
    sent, done = replay.new_parts(rows)
    assert sent == rows and done["cut_to_new_part"] == 0
    assert replay.expected(sent)["s"] == [300, 490]
    assert replay.check(export(rows[:2]), sent)[0] is None
    assert replay.new_parts(captured(), "new")[0] == captured()  # told so, whole-looking rows are left too
    with pytest.raises(ValueError):
        replay.new_parts(rows, "both")


def test_a_conversation_that_was_cut_short_starts_anew():
    rows = captured(turns=[(5000, 100), (5050, 100), (6000, 100)])  # the second prompt has no room for the first's reply
    sent, done = replay.new_parts(rows, "whole")
    assert done["started_anew"] == 1 and sent[1]["session_id"] == "a#1" and "delay" not in sent[1]
    assert sent[1]["input_length"] == 5050 and sent[2]["session_id"] == "a#1" and sent[2]["input_length"] == 850
    assert [p for _, p in aiperf_sends(sent)] == [5000, 5050, 6000]
    trace_schema.validate("".join(json.dumps(r) + "\n" for r in sent))
    assert replay.check(export(sent), sent)[0] is None


WORKLOAD = {"kind": "trace", "conc": [16], "turns": "whole"}


def _argv(tmp_path, rows, workload=WORKLOAD):
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return loadgen.argv(url="http://x", model="m", tokenizer="t", conc=16, duration=60, mode="fast", workload=workload,
                        context=None, out_dir=str(tmp_path / "c16" / "aiperf_artifacts"), metrics_url=None,
                        trace_file=str(trace))


def _came_home(tmp_path, lines):
    d = tmp_path / "c16" / "aiperf_artifacts"
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile_export.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_every_load_of_a_trace_is_given_its_new_parts(tmp_path):
    rows = captured()
    a = _argv(tmp_path, rows)
    sent = [json.loads(x) for x in open(a[a.index("--input-file") + 1])]
    assert [p for _, p in aiperf_sends(sent)] == [r["input_length"] for r in rows]
    assert [json.loads(x) for x in (tmp_path / "trace.jsonl").read_text().splitlines()] == rows  # as recorded
    assert _argv(tmp_path, rows) == a  # each point prepares it again, from the recording, never from the prepared one
    assert loadgen.replayed(["agentx", "run"]) is None


def test_a_load_that_replayed_other_traffic_is_not_a_measurement(tmp_path, monkeypatch):
    rows = captured()
    a = _argv(tmp_path, rows)
    sent = [json.loads(x) for x in open(a[a.index("--input-file") + 1])]

    def point(lines):
        _came_home(tmp_path, lines)
        monkeypatch.setattr(loadgen, "ready", lambda *a, **k: None)
        monkeypatch.setattr(loadgen, "run", lambda *a_, **k: {"rc": 0, "minutes": 1.0, "stdout": "", "tail": "",
                                                              "failure": None, "replay": loadgen.replayed(a)})
        srv = loadgen.Server(lambda n: (None, 0.0), lambda p: None, "h", ["h"], {"allowance_s": 10})
        return loadgen.run_point(srv, 16, str(tmp_path / "c16"), lambda d: a, lambda d, r: {"conc": 16, "valid": True},
                                 duration_s=60, container_end=1e12)
    good = point(export(sent))
    assert good["valid"] and good["replay"]["requests"] == 7 and good["replay"]["why"] is None
    bad = point(export(rows))  # what aiperf did on 2026-12-03
    assert not bad["valid"] and "not the recorded traffic: 6 of 7" in bad["invalid_reason"]
    none = point([])
    assert not none["valid"] and "could not be checked" in none["invalid_reason"]
    res = {"points": [good, bad]}
    job._replay_error(res)
    assert res["error"].startswith("c16: the replay was not the recorded traffic")
    ok = {"points": [good]}
    job._replay_error(ok)
    assert "error" not in ok


def test_a_trace_the_harness_did_not_prepare_is_never_a_pass(tmp_path):
    assert "not one this harness prepared" in loadgen.replayed(
        ["x", "--custom-dataset-type", "mooncake_trace", "--input-file", "/tmp/other.jsonl", "--output-artifact-dir", "/tmp"])["why"]


def test_both_engines_and_the_diagnostic_pass_load_through_it():
    """Every place that loads a trace calls loadgen.argv and loadgen.run; nothing else names the dataset type."""
    import ast
    from pathlib import Path
    root = Path(job.__file__).resolve().parents[2]
    named = [f.relative_to(root).as_posix() for d in ("arc", "infra", "bench") for f in (root / d).rglob("*.py")
             if "tests" not in f.parts and any(isinstance(n, ast.Constant) and n.value == "mooncake_trace"
                                               for n in ast.walk(ast.parse(f.read_text())))]
    assert named == ["infra/launcher/loadgen.py"]
    for f in ("infra/launcher/resin_app.py", "infra/launcher/vllm_app.py"):
        assert "loadgen.argv(" in (root / f).read_text()


def test_a_measurement_of_the_old_replay_is_never_reused(monkeypatch):
    from pathlib import Path

    from arc import reuse
    from arc.spec import RunSpec
    text = "".join(json.dumps(r) + "\n" for r in captured())
    spec = RunSpec.model_validate({"model": "m/m", "workload": {"kind": "trace", "conc": [4], "trace_jsonl": text}})
    key = lambda: json.dumps(reuse.key("calibration", spec, "rev", "img", Path("."), {}), sort_keys=True, default=str)  # noqa: E731
    now = key()
    assert replay.RULE in now
    monkeypatch.setattr(replay, "RULE", "an older rule")
    assert key() != now
    one_turn = "".join(json.dumps(r) + "\n" for r in captured()[:1])  # never replayed wrongly: still reusable
    spec = RunSpec.model_validate({"model": "m/m", "workload": {"kind": "trace", "conc": [4], "trace_jsonl": one_turn}})
    assert "an older rule" not in key()


def test_captured_traffic_says_its_rows_are_whole():
    from arc.live import profile
    live = profile.build(captured(), source="live")
    assert profile.spec_workload(live, "x.jsonl").turns == "whole"
    assert profile.spec_workload({**live, "source": "upload"}, "x.jsonl").turns == "auto"
