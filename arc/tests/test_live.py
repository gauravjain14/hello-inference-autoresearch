"""The live loop on synthetic telemetry (docs/live_loop.md): profile, drift, the window rule and the re-run proposal.

Traffic is simulated as closed-loop sessions that write lane L1's request records (schema v1). The records become a
trace through a stand-in for L1's converter (arc/telemetry_trace.py, not on this branch yet) that follows its
documented rule. CPU only, offline.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_live.py
"""
from __future__ import annotations

import json
import math
import random

import pytest

from arc.live import drift, profile, proposal, records
from arc.live.watch import Watch
from arc.planner import api as plan_api
from arc.planner import workload
from arc.spec import RunSpec

W = 900.0  # one window, the default live.window_s
S = drift.Settings()

# closed-loop session shapes: first prompt, tokens each later turn adds besides the reply, reply, think time, turns
KINDS = {
    "chat": {"lanes": 40, "first": (400, 0.6), "add": (80, 0.6), "out": (250, 0.7), "think": (25.0, 0.6),
             "turns": (3, 6)},
    "agent": {"lanes": 16, "first": (20_000, 0.5), "add": (1_500, 0.7), "out": (400, 0.8), "think": (2.0, 0.5),
              "turns": (20, 40)},
    "agent_long_out": {"lanes": 16, "first": (20_000, 0.5), "add": (1_500, 0.7), "out": (2_400, 0.8),
                       "think": (2.0, 0.5), "turns": (20, 40)},
}


def _ln(rng: random.Random, med_sigma: tuple) -> float:
    med, sigma = med_sigma
    return med * math.exp(rng.gauss(0, sigma))


def _blocks(sid: str, n: int) -> list[str]:
    """Chained 512-token block ids of a session's prompt: a full block is the same at every later turn, the partial
    last block is not (as L1's salted chained hashes behave)."""
    full, rest = divmod(n, 512)
    return [f"{sid}-{i}" for i in range(full)] + ([f"{sid}-{full}-p{rest}"] if rest else [])


def simulate(kind: str, seed: int, t0: float, duration: float, slow: float = 1.0) -> list[dict]:
    """Request records of `duration` seconds of closed-loop traffic. slow: inter-token latency multiplier."""
    p, rng = KINDS[kind], random.Random(f"{kind}-{seed}")
    out = []
    for lane in range(p["lanes"]):
        t, k = t0 + rng.uniform(0, p["think"][0]), 0
        while t < t0 + duration:
            k += 1
            sid = f"{kind}-{seed}-{lane}-{k}"
            ctx, reused, parent, prev, root = max(16, round(_ln(rng, p["first"]))), 0, None, 0, None
            for _ in range(rng.randint(*p["turns"])):
                n_out = max(1, round(_ln(rng, p["out"])))
                uncached = ctx - reused
                itl = (12.0 + ctx / 20_000) * slow
                ttft = 0.03 + uncached * 3e-5
                e2e = ttft + n_out * itl / 1000
                h = f"{sid}-{len(out)}"
                root = root or h  # L1's session_hash: the hash of the conversation's first request
                out.append({"kind": "request", "v": 1, "settings_id": "s1", "engine_commit": "c0", "replica": 0,
                            "request_hash": h, "session_hash": root, "parent_hash": parent,
                            "arrived_at": t, "prompt_tokens": ctx,
                            "cached_tokens": reused, "reused_prefix_tokens": prev // 64 * 64,  # earlier prompts only
                            "prefix_blocks": _blocks(sid, ctx), "output_tokens": n_out, "max_tokens": None,
                            "finish_reason": "stop", "queue_s": 0.0, "ttft_s": ttft, "e2e_s": e2e,
                            "itl_ms": {"mean": itl, "p50": itl, "p90": itl * 1.2, "max": itl * 2},
                            "in_flight_at_arrival": 0})
                reused, parent, prev = ctx + n_out, h, ctx
                ctx = reused + max(1, round(_ln(rng, p["add"])))
                t += e2e + _ln(rng, p["think"])
                if t >= t0 + duration:
                    break
    out = [r for r in out if r["arrived_at"] < t0 + duration]
    ends = sorted(r["arrived_at"] + r["e2e_s"] for r in out)
    starts = sorted(r["arrived_at"] for r in out)
    import bisect
    for r in out:  # admitted and not finished at this arrival, this one excluded
        a = r["arrived_at"]
        r["in_flight_at_arrival"] = bisect.bisect_left(starts, a) - bisect.bisect_right(ends, a)
    return out


def to_trace(recs: list[dict], t0: float | None = None) -> list[dict]:
    """Stand-in for L1's arc/telemetry_trace.to_trace (schema v1's engine links): a request whose parent_hash is in
    the window continues that session, with delay = its arrival - the parent's finish; otherwise it starts one at
    its timestamp. hash_ids are prefix_blocks renumbered by first sight."""
    recs = sorted(recs, key=lambda r: r["arrived_at"])
    t0 = recs[0]["arrived_at"] if t0 is None and recs else t0
    finish, ids, rows = {}, {}, []
    for r in recs:
        finish[r["request_hash"]] = r["arrived_at"] + r["e2e_s"]
        hid = [ids.setdefault(b, len(ids)) for b in r["prefix_blocks"]]
        row = {"session_id": r["session_hash"], "input_length": r["prompt_tokens"], "output_length": r["output_tokens"],
               "hash_ids": hid}
        if r["parent_hash"] in finish:
            row["delay"] = round((r["arrived_at"] - finish[r["parent_hash"]]) * 1000, 3)
        else:
            row["timestamp"] = round((r["arrived_at"] - t0) * 1000, 3)
        rows.append(row)
    return rows


def window_lines(recs: list[dict], t0: float) -> list[dict]:
    return [r for r in recs if t0 <= r["arrived_at"] < t0 + W]


def reference_profile(kind: str = "chat", seed: int = 0, windows: int = 2) -> dict:
    recs = simulate(kind, seed, 0.0, windows * W)
    win = {"t0": 0.0, "t1": windows * W}
    p = profile.build(to_trace(recs, 0.0), source="live", records=recs, window=win)
    p["id"] = f"reference-{kind}"
    return p


PARENT = RunSpec(model="openai/gpt-oss-20b", hardware={"gpu": "H200", "count": 1}, budget_usd=40, dry_run=True,
                 workload={"kind": "agentx", "conc": [8]})


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    """Traces live under ARC_HOME's runs/ (the planner reads no other path): ARC_HOME is the test's own folder."""
    from arc.live import proposal as prop
    from arc.live import watch as wmod
    for mod in (plan_api, prop, wmod):
        monkeypatch.setattr(mod, "ROOT", tmp_path)


def watch(tmp_path, ref: dict | None = None, **kw) -> Watch:
    return Watch(ref or reference_profile(), S, convert=to_trace, out_dir=tmp_path / "runs" / "live-1" / "inputs",
                 parent_run="parent-1", parent=PARENT, live_run="live-1", parent_commit="c0", **kw)


def feed(w: Watch, schedule: list[tuple[str, int]], start: float = 10 * W, thin=None, garble=None) -> list[dict]:
    """Feed windows: (kind, seed) per window, each window simulated on its own. Returns every record written."""
    out = []
    for i, (kind, seed) in enumerate(schedule):
        t0 = start + i * W
        lines = simulate(kind, seed, t0, W)
        if thin:
            lines = thin(lines)
        if garble:
            lines = garble(lines, seed)
        out += w.ingest(lines, {"t0": t0, "t1": t0 + W})
    return out


def kinds(events: list[dict], kind: str) -> list[dict]:
    return [e for e in events if e["kind"] == kind]


# ---- settings and statistics ----------------------------------------------------------------------------------------
def test_thresholds_follow_from_the_settings():
    assert S.floor_n == 100  # p90 on at least 10 tail requests
    assert S.alpha_window == pytest.approx((900 / (30 * 86_400)) ** 0.5)
    assert S.long_share == pytest.approx(0.10)
    s2 = drift.Settings(hysteresis=3, false_trigger_days=7)
    assert s2.alpha_window == pytest.approx((900 / (7 * 86_400)) ** (1 / 3))


def test_ks_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    rng = random.Random(3)
    a = [rng.gauss(0, 1) for _ in range(400)]
    b = [rng.gauss(0.3, 1.2) for _ in range(300)]
    ref = stats.ks_2samp(a, b, method="asymp")
    assert drift.ks_distance(a, b) == pytest.approx(ref.statistic, abs=1e-12)
    assert drift.ks_pvalue(ref.statistic, 400, 300) == pytest.approx(ref.pvalue, rel=0.15)
    assert drift._z(0.975) == pytest.approx(1.959964, abs=1e-5)


def test_records_are_validated_and_every_rejection_counted():
    good = simulate("chat", 1, 0.0, 120)[:5]
    bad = [None, "not json", {"kind": "request", "v": 2}, {**good[0], "request_hash": "x1", "arrived_at": float("nan")},
           {**good[0], "request_hash": "x2", "prompt_tokens": -3}, {**good[0], "request_hash": "x3", "e2e_s": None},
           {**good[0], "request_hash": "x4", "cached_tokens": good[0]["prompt_tokens"] + 1},
           {**good[0], "request_hash": "x5", "output_tokens": "12"}, {**good[0], "request_hash": "x6", "max_tokens": 0},
           {**good[0], "request_hash": "x7", "itl_ms": {"mean": float("inf")}}, dict(good[1]),
           {**good[0], "request_hash": "x8", "prompt_tokens": True},
           {**good[0], "request_hash": "x9", "finish_reason": "abort"}, {"kind": "header", "v": 1}]
    c = records.clean(good + bad)
    assert len(c.records) == 5 and c.other == 1 and c.excluded == {"finish:abort": 1}
    assert c.rejected == {"not_a_record": 2, "schema_version": 1, "not_finite:arrived_at": 1,
                          "negative:prompt_tokens": 1, "missing:e2e_s": 1, "cached_gt_prompt": 1,
                          "type:output_tokens": 1, "output_gt_max_tokens": 1, "not_finite:itl_ms.mean": 1,
                          "duplicate": 1, "type:prompt_tokens": 1}


# ---- the profile ----------------------------------------------------------------------------------------------------
def test_profile_of_a_live_window_and_its_projections(tmp_path):
    recs = simulate("agent", 1, 0.0, W)
    trace = to_trace(recs, 0.0)
    p = profile.build(trace, source="live", records=recs, window={"t0": 0.0, "t1": W}, envelope={"max_prompt": 32_768})
    assert p["requests"] == len(recs) and p["arrival"]["kind"] == "closed"
    assert p["dims"]["prompt_tokens"]["p50"] > 20_000 and p["prefix_reuse"] > 0.8
    assert p["dims"]["think_s"]["p50"] == pytest.approx(2.0, rel=0.3)
    assert 0 < p["long_context"]["share"] < 1 and p["conc"] and all(c & (c - 1) == 0 for c in p["conc"])
    assert len(p["dims"]["prompt_tokens"]["sample"]) == profile.SAMPLE
    assert "sample" not in json.dumps(profile.public(p))
    # the planner reads the same trace into the same shape
    wl = workload.from_trace(trace)
    assert wl.at(64).isl == pytest.approx(p["shape"]["isl"])
    assert wl.at(1).think_s == pytest.approx(p["shape"]["think_s"])
    assert wl.at(1).prefix_hit == pytest.approx(profile.build(trace, source="upload")["shape"]["prefix_hit"])
    # the live reuse is the engine's (it saw the turns before the window); the trace alone can't see them
    assert p["shape"]["prefix_hit"] > wl.at(1).prefix_hit
    sw = profile.spec_workload(p, "runs/x/inputs/trace.jsonl")
    assert sw.kind == "trace" and sw.conc == p["conc"]


def test_planner_plans_a_trace_from_its_own_shape_not_agentx(tmp_path):
    trace = to_trace(simulate("chat", 2, 0.0, W), 0.0)
    (tmp_path / "runs" / "u").mkdir(parents=True)
    f = tmp_path / "runs" / "u" / "chat.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in trace) + "not json\n")
    req = plan_api.PlanRequest(model="openai/gpt-oss-20b", hardware={"gpu": "H200", "count": 1},
                               workload={"kind": "trace", "trace_file": str(f), "conc": [8]})
    plan = plan_api.plan(req)
    mean_in = sum(r["input_length"] for r in trace) / len(trace)
    assert plan["candidates"] and plan["workload"]["isl"] == round(mean_in)
    assert any("1 trace lines were not JSON objects" in a for a in plan["assumptions"])
    missing = plan_api.plan(plan_api.PlanRequest(model="openai/gpt-oss-20b", hardware={"gpu": "H200", "count": 1},
                                                 workload={"kind": "trace", "trace_file": "runs/u/no.jsonl"}))
    assert any("could not be read" in a for a in missing["assumptions"])
    outside = tmp_path / "elsewhere.jsonl"  # a readable file outside runs/ reads exactly as a missing one
    outside.write_text(f.read_text())
    far = plan_api.plan(plan_api.PlanRequest(model="openai/gpt-oss-20b", hardware={"gpu": "H200", "count": 1},
                                             workload={"kind": "trace", "trace_file": str(outside)}))
    assert far["assumptions"] == missing["assumptions"] and far["workload"] == missing["workload"]
    # a trace without think time (open loop, single turns) plans; it used to divide by zero
    (tmp_path / "runs" / "u" / "open.jsonl").write_text(
        "".join(json.dumps({"timestamp": 100 * i, "input_length": 2000, "output_length": 500}) + "\n"
                for i in range(50)) + json.dumps({"input_length": 5, "output_length": 1, "hash_ids": [[1]]}) + "\n")
    op = plan_api.plan(plan_api.PlanRequest(model="openai/gpt-oss-20b", hardware={"gpu": "H200", "count": 1},
                                            workload={"kind": "trace", "trace_file": "runs/u/open.jsonl"}))
    assert op["candidates"] and op["workload"]["isl"] == 2000 and op["workload"]["think_s"] == 0
    assert workload.trace_requests([{"input_length": 5, "output_length": 1, "hash_ids": [[1]]}])[1] == 1
    assert missing["workload"]["isl"] > 100_000  # AgentX's shapes (clipped to the model's context window)


# ---- drift ----------------------------------------------------------------------------------------------------------
def test_stable_traffic_never_triggers(tmp_path):
    w = watch(tmp_path)
    ev = feed(w, [("chat", s) for s in range(1, 13)])
    wins = kinds(ev, "window")
    assert len(wins) == 12 and all(x["trusted"] and x["enough"] for x in wins)
    assert not kinds(ev, "drift") and not kinds(ev, "proposal") and not any(x["drifted"] for x in wins)


def test_a_real_shift_triggers_once_and_proposes_once(tmp_path):
    w = watch(tmp_path)
    ev = feed(w, [("chat", 1), ("chat", 2), ("chat", 3)] + [("agent", s) for s in range(1, 9)])
    alerts = kinds(ev, "drift")
    assert len(alerts) == 1 and alerts[0]["title"] and alerts[0]["summary"] and "id" not in alerts[0]
    # every record has a stream, and what runs.alerts() reads is JSON without NaN
    assert all(drift.STREAM[e["kind"]] for e in ev if e["kind"] not in ("proposal",))
    json.dumps([e for e in ev if drift.STREAM.get(e["kind"]) == "alerts"], allow_nan=False)
    names = {m["name"] for m in alerts[0]["measures"]}
    assert {"prompt_tokens", "uncached_tokens"} <= names
    assert len(kinds(ev, "proposal")) == 1 and kinds(ev, "alert_updated")
    # the alert opens on the k-th drifting window, not before
    first = next(i for i, e in enumerate(ev) if e["kind"] == "drift")
    assert sum(1 for e in ev[:first] if e["kind"] == "window" and e["drifted"]) == S.hysteresis


def test_too_few_samples_never_trigger(tmp_path):
    w = watch(tmp_path)
    ev = feed(w, [("agent", s) for s in range(1, 11)], thin=lambda xs: xs[:60])
    wins = kinds(ev, "window")
    assert all(not x["enough"] and "too few requests" in x["why"] for x in wins)
    assert not kinds(ev, "drift") and not kinds(ev, "proposal")


def _garble(lines: list[dict], seed: int) -> list:
    """Three garbage records per good one, of every kind the engine or a broken pipe could produce."""
    rng, out = random.Random(seed), []
    for i, r in enumerate(lines):
        out.append(r)
        out.append(rng.choice([None, "torn line", {**r, "arrived_at": float("nan")}, {**r, "prompt_tokens": None},
                               {**r, "e2e_s": -1.0}, {**r, "cached_tokens": r["prompt_tokens"] + 5}, dict(r),
                               {**r, "v": 7}, {**r, "output_tokens": float("inf")}]))
        out.append({**r, "request_hash": f"g{i}", "prompt_tokens": "lots"})
        out.append({k: v for k, v in r.items() if k != "in_flight_at_arrival"} | {"request_hash": f"h{i}"})
    return out


def test_garbage_is_counted_and_never_triggers(tmp_path):
    w = watch(tmp_path)
    ev = feed(w, [("agent", s) for s in range(1, 7)], garble=_garble)  # the good records did shift
    wins = kinds(ev, "window")
    assert all(not x["trusted"] and x["loss_share"] > 0.7 for x in wins)
    assert not kinds(ev, "drift") and not kinds(ev, "proposal")
    degraded = kinds(ev, "telemetry_degraded")
    assert len(degraded) == 1 and degraded[0]["rejected"]["type:prompt_tokens"] > 0
    prof = kinds(ev, "profile")[0]["profile"]
    assert prof["rejected"]["missing:in_flight_at_arrival"] == prof["requests"]
    # trusted windows again: the degraded alert closes after k of them; a window of nothing but garbage never counts
    ev2 = feed(w, [("chat", 20), ("chat", 21)], start=30 * W)
    assert [e["why"] for e in kinds(ev2, "alert_closed")] == ["2 trusted windows in a row"]
    ev3 = w.ingest(["junk"] * 500 + [{"v": 1, "kind": "request"}] * 500, {"t0": 40 * W, "t1": 41 * W})
    assert not kinds(ev3, "drift") and kinds(ev3, "window")[0]["trusted"] is False


def test_unreadable_source_says_so_once(tmp_path):
    w = watch(tmp_path)
    ev = w.ingest(None, {"t0": 0, "t1": W}) + w.ingest(None, {"t0": W, "t1": 2 * W})
    assert [e["kind"] for e in ev] == ["live_unreadable"]
    ev = feed(w, [("chat", 1)])
    assert kinds(ev, "alert_closed")[0]["type"] == "live_unreadable"


def test_a_vetoed_profile_does_not_alert_again(tmp_path):
    w = watch(tmp_path)
    ev = feed(w, [("chat", 1)] + [("agent", s) for s in range(1, 7)])
    item = kinds(ev, "proposal")[0]["item"]
    closed = w.veto(item)
    assert closed == [{"kind": "alert_closed", "alert": kinds(ev, "drift")[0]["alert_id"], "type": "drift",
                       "why": "vetoed"}]
    ev = feed(w, [("agent", s) for s in range(10, 20)], start=40 * W)
    assert not kinds(ev, "drift") and not kinds(ev, "proposal")
    # traffic that differs from both the reference and the vetoed profile still alerts
    ev = feed(w, [("agent_long_out", s) for s in range(1, 7)], start=60 * W)
    assert len(kinds(ev, "drift")) == 1


def test_drift_clears_when_traffic_returns(tmp_path):
    w = watch(tmp_path)
    ev = feed(w, [("agent", s) for s in range(1, 5)] + [("chat", s) for s in range(1, 5)])
    assert len(kinds(ev, "drift")) == 1
    assert [e["why"] for e in kinds(ev, "alert_closed")] == ["drift_cleared"]


def test_engine_slower_than_its_baseline_on_the_same_traffic(tmp_path):
    base = simulate("chat", 0, 0.0, 2 * W)
    w = watch(tmp_path, baseline=base)
    ev = feed(w, [("chat", 1), ("chat", 2)])
    assert not kinds(ev, "regression")
    ev = feed(w, [("chat", s) for s in range(3, 6)], start=20 * W, )
    assert not kinds(ev, "regression")
    w2 = watch(tmp_path, baseline=base)
    ev = []
    for i, s in enumerate(range(1, 5)):
        t0 = 10 * W + i * W
        ev += w2.ingest(simulate("chat", s, t0, W, slow=1.10), {"t0": t0, "t1": t0 + W})
    reg = kinds(ev, "regression")
    assert len(reg) == 1 and not kinds(ev, "drift")
    v = drift.latency(base, simulate("chat", 9, 0.0, W, slow=1.10), S)
    assert v["regression"] and v["intvty_pct"] == pytest.approx(-9.1, abs=1.5)
    assert not drift.latency(base, simulate("chat", 9, 0.0, W, slow=1.01), S)["regression"]


# ---- the dry run: short chats to long agentic prompts ---------------------------------------------------------------
def test_dry_run_chats_to_agentic_proposes_a_rerun_the_planner_accepts(tmp_path):
    ref = reference_profile("chat")
    w = watch(tmp_path, ref)
    ev = feed(w, [("chat", 1), ("chat", 2)] + [("agent", s) for s in range(1, 9)])
    alert = kinds(ev, "drift")[0]
    props = kinds(ev, "proposal")
    assert len(props) == 1
    item = props[0]["item"]
    c = item["content"]
    assert item["id"] == "rerun-1" and item["type"] == "rerun" and c["alert"] == alert["alert_id"]
    spec = RunSpec.model_validate(c["spec"])
    assert spec.workload.kind == "trace" and spec.dry_run and spec.budget_usd == PARENT.budget_usd
    assert c["budget_source"] == "parent_default" and spec.origin.parent == "parent-1"
    assert spec.origin.live_run == "live-1" and spec.origin.alert == alert["alert_id"]
    assert spec.origin.proposal == "rerun-1"
    # the workload is the new traffic: its trace, re-profiled, is the proposal's profile
    assert spec.workload.trace_file.startswith("runs/live-1/inputs/")
    rows, bad = workload.trace_rows((tmp_path / spec.workload.trace_file).read_text())
    again = profile.build(rows, source="upload")
    assert bad == 0 and again["requests"] == c["requests"] == c["profile"]["requests"]
    for k in ("isl", "osl", "think_s"):
        assert again["shape"][k] == pytest.approx(c["profile"]["shape"][k])
    # the replay can't resend the context of sessions already running when the stretch began, so it reuses a little
    # less than the engine saw; the proposal names prefix_hit as approximate for this reason
    assert 0 <= c["profile"]["shape"]["prefix_hit"] - again["shape"]["prefix_hit"] < 0.03
    assert again["trace_sha256"] == c["profile"]["trace_sha256"]
    assert c["profile"]["shape"]["isl"] > 1.5 * ref["shape"]["isl"] and c["profile"]["arrival"]["kind"] == "closed"
    assert spec.workload.conc == c["profile"]["conc"]
    # the window rule: long enough to replay and not repeat a session at the highest concurrency point
    assert c["requests"] >= max(S.floor_n, max(spec.workload.conc) * PARENT.workload.duration / 60)
    # the planner accepts the child's plan, and plans it from the trace (not AgentX's shapes)
    plan = c["plan"]
    assert plan["accepted"] and plan["chosen"] and plan["candidates"] >= 1
    assert plan["workload"]["isl"] == round(c["profile"]["shape"]["isl"])
    assert plan["workload"]["isl"] < 100_000  # not AgentX's (over 100k tokens even clipped to this model)
    # no prompt capture: the numbers a replay gets only approximately are named
    # approving launches the trace inside the spec, so the launcher stores it with the child run
    launched = proposal.launch_spec(c)
    assert launched.workload.trace_file is None and len(launched.workload.trace_jsonl.splitlines()) == c["requests"]
    (tmp_path / spec.workload.trace_file).write_text("changed\n")
    with pytest.raises(ValueError, match="changed since it was proposed"):
        proposal.launch_spec(c)
    approx = {a["metric"] for a in c["approximate"]}
    assert c["approximate"] == proposal.approximate(False, plan["drafter"], plan["moe"])
    assert "prefix_hit" in approx and ("p90_intvty" in approx) == (plan["drafter"] or plan["moe"])


# ---- reading the engine's telemetry folder, the KB record, the parent-to-child link ---------------------------------
def _write(path, lines: list, newline_at_end: bool = True) -> None:
    path.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines) + ("\n" if newline_at_end
                                                                                             else ""))


def test_reading_a_window_from_the_telemetry_folder(tmp_path):
    req = tmp_path / "requests"
    req.mkdir()
    recs = simulate("chat", 1, 1000.0, 600)
    a, b = recs[: len(recs) // 2], recs[len(recs) // 2:]
    head = {"kind": "header", "v": 1, "stream": "requests", "started_at": 1000.0, "dropped_total": 2}
    _write(req / "requests-20261202T000000Z-r0-p1-0.jsonl",
           [head, *a, "{torn", {"kind": "request", "v": 1, "arrived_at": "soon"},
            {"kind": "footer", "v": 1, "closed_at": 1300.0, "records": len(a) + 2, "dropped_total": 5}])
    _write(req / "requests-20261202T000500Z-r0-p1-1.jsonl.part", [{**head, "started_at": 1300.0}, *b, '{"kind": "requ'],
           newline_at_end=False)
    lines = records.read_window(tmp_path, 1000.0, 1000.0 + W)
    c = records.clean(lines)
    assert len(c.records) == len(recs)  # the .part file's torn last line is not a record yet, and is not counted
    assert c.rejected == {"not_a_record": 1, "missing:request_hash": 1, "dropped_by_writer": 3}
    assert records.read_window(tmp_path, 1000.0 + W, 1000.0 + 2 * W) == []
    assert records.read_window(tmp_path / "missing", 0, W) is None


def test_a_profile_is_a_kb_measurement_with_its_ledger_evidence():
    from arc import kb
    p = reference_profile()
    f = profile.finding(p, "live-1", "a" * 64, previous="workload-profile:live-1:profile-1")
    assert kb.validate(f) == [] and f.kind == "measurement" and f.scope == {"workload": "live:live-1"}
    assert "sample" not in json.dumps(f.structured) and f.supersedes == ["workload-profile:live-1:profile-1"]
    assert profile.finding(p, "live-1", "a" * 64, sample=True).sample


def test_a_parent_run_lists_its_reruns(tmp_path, monkeypatch):
    from arc import runs
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    monkeypatch.setattr(runs, "created", lambda rid: {"child-a": 2.0, "child-b": 1.0}.get(rid, 0.0))
    for name, origin in (("child-a", {"parent": "p1", "proposal": "rerun-2"}), ("child-b", {"parent": "p1"}),
                         ("other", {"parent": "p2"}), ("plain", None)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "spec.json").write_text(json.dumps({"model": "a/b", "origin": origin}))
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "spec.json").write_text("{")
    assert [c["run"] for c in runs.children("p1")] == ["child-b", "child-a"]
    assert runs.children("p1")[1]["proposal"] == "rerun-2" and runs.children("nobody") == []


def test_the_reference_is_the_traffic_the_engine_was_measured_on():
    """aiperf's per-record export of a measured replay (AgentX's included) becomes the reference profile."""
    def rec(conv, turn, start_s, end_s, n_in, n_out, phase="profiling", **kw):
        return {"metadata": {"conversation_id": conv, "turn_index": turn, "benchmark_phase": phase,
                             "was_cancelled": False, "request_start_ns": int(start_s * 1e9),
                             "request_end_ns": int(end_s * 1e9)},
                "metrics": {"input_sequence_length": {"value": n_in, "unit": "tokens"},
                            "output_sequence_length": {"value": n_out, "unit": "tokens"}}, **kw}
    lines = [rec("a", 0, 0.0, 2.0, 10_000, 500), rec("b", 0, 1.0, 4.0, 3_000, 200),
             rec("a", 1, 5.0, 6.0, 11_000, 300),  # think 3 s; extends a's 10,500 tokens
             rec("a", 2, 7.0, 8.0, 9_000, 100),  # after compaction: reuses at most its own length
             rec("w", 0, 0.0, 1.0, 50, 1, phase="warmup"), rec("e", 0, 2.0, 3.0, 99, 9, error={"type": "X"}),
             rec("n", 0, 2.0, 3.0, float("nan"), 9), "junk"]
    rows, inflight, skipped = profile.from_aiperf(lines)
    assert skipped == 4 and [r["session_id"] for r in rows] == ["a", "b", "a", "a"]
    assert rows[2]["delay"] == pytest.approx(3000) and "timestamp" in rows[1]
    assert rows[2]["hash_ids"][:19] == rows[0]["hash_ids"][:19] and len(rows[2]["hash_ids"]) == 22
    assert profile.in_flight(inflight) == [1, 2, 1, 1]
    p = profile.build(rows, source="replay", records=inflight)
    reqs, _ = workload.trace_requests(rows)
    assert [q["reused"] for q in reqs] == [0, 0, 19 * 512, 17 * 512]  # the previous prompt's whole blocks only
    assert p["shape"]["think_s"] == pytest.approx(2.0) and p["arrival"]["kind"] == "closed"


def test_canary_verdict_for_the_release_step():
    cur = simulate("chat", 1, 0.0, W)
    same = simulate("chat", 2, 0.0, W)
    v = drift.canary_window(cur, same, S)
    assert v["trusted"] and v["no_worse"] and not v["regression"] and not v["error_rate_higher"]
    slow = drift.canary_window(cur, simulate("chat", 2, 0.0, W, slow=1.10), S)
    assert slow["regression"] and not slow["no_worse"] and "interactivity" in slow["why"]
    failing = [dict(r, finish_reason="error") if i % 5 == 0 else r for i, r in enumerate(same)]
    bad = drift.canary_window(cur, failing, S)
    assert bad["error_rate_higher"] and not bad["no_worse"] and "more failed requests" in bad["why"]
    few = drift.canary_window(cur, same[:20], S)
    assert not few["trusted"] and not few["no_worse"]
    assert drift.canary_window(cur, same, S, crashed=True)["why"] == "the canary crashed"


def test_an_open_alert_holds_only_what_the_window_rule_can_use(tmp_path):
    w = watch(tmp_path)
    feed(w, [("chat", 1)] + [("agent", s) for s in range(1, 13)])
    replay_s, need = w.need(w.windows)
    held = w.windows
    span = held[-1]["window"]["t1"] - held[0]["window"]["t0"]
    assert 2 <= len(held) < 12 and span >= 2 * replay_s and sum(len(x["records"]) for x in held) >= 2 * need
    assert w.select()["ok"]


# ---- review findings, each pinned -------------------------------------------------------------------------------------
KINDS["long_agent"] = {"lanes": 24, "first": (8_000, 0.5), "add": (1_200, 0.6), "out": (300, 0.7),
                       "think": (15.0, 0.4), "turns": (50, 90)}


def test_the_same_traffic_cut_into_windows_is_not_drift(tmp_path):
    """Long sessions cut by every window edge: reuse and session starts come from the engine, not the window."""
    recs = simulate("long_agent", 1, -4 * W, 12 * W)  # from 4 windows before t=0: past the sessions' warm-up
    recs = [r for r in recs if r["arrived_at"] >= 0]
    ref = profile.build(to_trace(recs, 0.0), source="live", records=recs, window={"t0": 0.0, "t1": 8 * W})
    ref["id"] = "reference-long"
    w = watch(tmp_path, ref)
    ev = []
    for i in range(8):
        t0 = i * W
        ev += w.ingest(window_lines(recs, t0), {"t0": t0, "t1": t0 + W})
    wins = kinds(ev, "window")
    assert all(x["enough"] and x["trusted"] for x in wins)
    assert not kinds(ev, "drift") and not any(x["drifted"] for x in wins)


def test_a_restart_keeps_its_alerts_and_ids(tmp_path):
    w = watch(tmp_path)
    ev = feed(w, [("chat", 1)] + [("agent", s) for s in range(1, 6)])
    first = kinds(ev, "drift")[0]["alert_id"]
    again = watch(tmp_path, state=json.loads(json.dumps(w.snapshot())))
    ev = feed(again, [("agent", s) for s in range(6, 10)], start=30 * W)
    assert not kinds(ev, "drift") and not kinds(ev, "proposal") and kinds(ev, "alert_updated")
    assert again.veto({"content": {"profile": {"id": "rerun-1-profile"}}})[0]["alert"] == first
    ev = feed(again, [("agent_long_out", s) for s in range(1, 6)], start=50 * W)
    new = kinds(ev, "drift")[0]["alert_id"]
    assert new != first and int(new.split("-")[1]) > int(first.split("-")[1])


def test_the_rerun_stretch_is_contiguous(tmp_path):
    w = watch(tmp_path)
    feed(w, [("chat", 1)] + [("agent", s) for s in range(1, 4)])
    assert w.windows
    w.ingest([None] * 50 + simulate("agent", 9, 20 * W, W)[:5], {"t0": 20 * W, "t1": 21 * W})  # untrusted
    assert w.windows == []
    feed(w, [("agent", 12)], start=21 * W)
    assert w.windows
    w.ingest(None, {"t0": 22 * W, "t1": 23 * W})  # unreadable: a gap too
    assert w.windows == []
    feed(w, [("agent", s) for s in range(10, 12)], start=23 * W)
    spans = [(x["window"]["t0"], x["window"]["t1"]) for x in w.windows]
    assert all(b[0] == a[1] for a, b in zip(spans, spans[1:]))


def test_a_ttft_only_regression_alerts():
    base = simulate("chat", 0, 0.0, 2 * W)
    live = [dict(r, ttft_s=r["ttft_s"] * 1.5) for r in simulate("chat", 3, 0.0, W)]
    v = drift.latency(base, live, S)
    assert v["regression"] and v["ttft_strata"] and "TTFT up" in v["why"]
    assert not drift.latency(base, simulate("chat", 3, 0.0, W), S)["regression"]


def test_a_vetoed_profile_too_small_to_compare_blocks_nothing(tmp_path):
    w = watch(tmp_path)
    small = profile.build(to_trace(simulate("agent", 1, 0.0, 60)[:30], 0.0), source="live", records=None)
    w.detector.acknowledge({**small, "id": "tiny"})
    ev = feed(w, [("agent", s) for s in range(1, 5)])
    assert len(kinds(ev, "drift")) == 1


def test_windows_with_no_records_raise_degraded_once(tmp_path):
    w = watch(tmp_path)
    ev = []
    for i in range(4):
        ev += w.ingest([], {"t0": i * W, "t1": (i + 1) * W})
    assert len(kinds(ev, "telemetry_degraded")) == 1 and "no records" in kinds(ev, "telemetry_degraded")[0]["summary"]
    assert not kinds(ev, "drift")


def test_live_settings_must_make_a_test():
    from pydantic import ValidationError

    from arc.spec import Live
    with pytest.raises(ValidationError, match="not longer than one"):
        Live(false_trigger_days=0.01)
    with pytest.raises(ValidationError, match="not longer than one"):
        Live(false_trigger_days=1, hysteresis=1, window_s=86_400)
    for ok in ({"hysteresis": 3}, {"hysteresis": 12}, {"window_s": 7200}, {"false_trigger_days": 1}):
        Live(**ok)


def test_reader_survives_rotation_and_counts_drops_once(tmp_path):
    req = tmp_path / "requests"
    req.mkdir()
    recs = simulate("chat", 1, 1000.0, 300)
    head = {"kind": "header", "v": 1, "started_at": 1000.0, "dropped_total": "x"}
    part = req / "requests-1000-r0-p1-ab12cd34-0.jsonl.part"
    _write(part, [head, *recs])
    real_read = records._file_lines

    def renamed_first(path):  # the writer closes the file between the listing and the read
        if path.name.endswith(".part") and path.exists():
            _write(path.with_name(path.name.removesuffix(".part")),
                   [head, *recs, {"kind": "footer", "v": 1, "closed_at": 1000.0 + W + 5, "dropped_total": 7}])
            path.rename(path.with_name(path.name + ".renamed-by-test"))
        return real_read(path)
    records._file_lines = renamed_first
    try:
        first = records.clean(records.read_window(tmp_path, 1000.0, 1000.0 + W))
    finally:
        records._file_lines = real_read
    assert len(first.records) == len(recs) and "dropped_by_writer" not in first.rejected
    second = records.clean(records.read_window(tmp_path, 1000.0 + W, 1000.0 + 2 * W))
    assert second.rejected == {"dropped_by_writer": 1}  # the header's count is not a number: one broken footer


def test_in_flight_counts_every_replica():
    recs = [{"arrived_at": 0.0, "e2e_s": 10.0, "in_flight_at_arrival": 0, "replica": 0},
            {"arrived_at": 1.0, "e2e_s": 10.0, "in_flight_at_arrival": 0, "replica": 1},
            {"arrived_at": 2.0, "e2e_s": 1.0, "in_flight_at_arrival": 1, "replica": 0},
            {"arrived_at": 20.0, "e2e_s": 1.0, "in_flight_at_arrival": 0, "replica": 1}]
    assert profile.in_flight(recs) == [1, 2, 3, 1]


def test_a_canary_with_its_own_release_id_is_compared():
    cur = simulate("chat", 1, 0.0, W)
    canary = [dict(r, settings_id="release-2") for r in simulate("chat", 2, 0.0, W)]
    assert drift.canary_window(cur, canary, S)["no_worse"]
    slow = [dict(r, settings_id="release-2") for r in simulate("chat", 2, 0.0, W, slow=1.3)]
    v = drift.canary_window(cur, slow, S)
    assert v["regression"] and not v["no_worse"]


def test_a_dropped_count_read_from_a_file_is_not_trusted():
    c = records.clean([{"kind": "dropped", "n": -150, "arrived_at": 1.0}, {"kind": "dropped", "n": "lots"},
                       records.Dropped(3)])
    assert c.rejected == {"unknown_kind": 2, "dropped_by_writer": 3}


def test_an_idle_writer_is_not_an_alert(tmp_path):
    w = watch(tmp_path)
    ev = []
    for i in range(4):
        ev += w.ingest([{"kind": "header", "v": 1}, {"kind": "footer", "v": 1}], {"t0": i * W, "t1": (i + 1) * W})
    assert not kinds(ev, "telemetry_degraded") and all("no traffic" in x["why"] for x in kinds(ev, "window"))


def test_a_plan_on_agentx_shapes_is_not_accepted_for_a_trace(tmp_path):
    spec = RunSpec.model_validate({**PARENT.model_dump(), "workload": {"kind": "trace", "trace_file": "/elsewhere.jsonl",
                                                                       "conc": [8]}})
    plan = proposal.check_plan(spec)
    assert plan["candidates"] and not plan["from_trace"] and not plan["accepted"]


def test_a_conversation_played_again_is_not_its_own_next_turn():
    """aiperf plays a corpus shorter than the run again: each play is a session of its own."""
    def line(play, t0):
        return {"metadata": {"conversation_id": "s1", "x_correlation_id": f"p{play}", "benchmark_phase": "profiling",
                             "request_start_ns": int(t0 * 1e9), "request_end_ns": int((t0 + 1) * 1e9)},
                "metrics": {"input_sequence_length": {"value": 1024}, "output_sequence_length": {"value": 10}}}
    rows, _, skipped = profile.from_aiperf([line(1, 10.0), line(2, 100.0)])
    assert not skipped and len({r["session_id"] for r in rows}) == 2
    assert all("delay" not in r for r in rows) and not set(rows[0]["hash_ids"]) & set(rows[1]["hash_ids"])
