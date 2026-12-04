"""The sched lane's diagnosis turns two measured loads into ordered levers, each with its rule (arc/sched_loop.py)."""
from arc import sched_loop


def _d(hit=0.208, ref_hit=0.216, pools=(2_025_566, 2_013_910), s=(0.505, 0.112), acc=(2.307, 3.051), reread=0.85):
    side = lambda h, p, a, r: {"cache_hit_rate": h, "pool": {"tokens": p}, "acceptance_length": a,
                               "load": {"stalls": {"share": {"reread": r}}}}
    return {"sides": {"ours": side(hit, pools[0], acc[0], reread), "ref": side(ref_hit, pools[1], acc[1], 0.9)},
            "compare": {"ours": {"s_per_1k": s[0]}, "ref": {"s_per_1k": s[1]}}}


def test_inkling_at_16_users_gives_the_order_the_lead_chose():
    names = [x["lever"] for x in sched_loop.propose(_d())]
    assert names[0].startswith("host-DRAM prefix tier") and names[1].startswith("KV capacity")
    assert any(n.startswith("prompt reading at depth") for n in names)
    assert names[-1].startswith("draft verification")


def test_with_more_capacity_than_the_reference_capacity_comes_before_a_tier():
    names = [x["lever"] for x in sched_loop.propose(_d(hit=0.3, ref_hit=0.6, pools=(1_000_000, 2_000_000)))]
    assert names[0].startswith("KV capacity") and names.index("KV capacity: KV dtype and pool size") < \
        [n.startswith("host-DRAM") for n in names].index(True)


def test_a_cache_that_hits_leaves_the_step_order_and_nothing_of_kv():
    names = [x["lever"] for x in sched_loop.propose(_d(hit=0.95, ref_hit=0.95, s=(0.1, 0.1), acc=(3.0, 3.0), reread=0.1))]
    assert names == ["mixed steps with a step-time budget"]


# ---- tonight's two loads as fixtures (fixtures/sched_loop_inkling_c16/SOURCE.json says where each came from) ----
import gzip  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from arc import fixed_bench_run as fbr  # noqa: E402
from arc.spec import RunSpec  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "sched_loop_inkling_c16"
RUN = "fixedbench-inkling-2-mini-h200x1-1203"
MODEL = "thinkingmachines/Inkling-2-Mini"
DRAFTS = "replies keep drafting while a prompt is read (drafts in mixed steps)"
ORDER = ["host-DRAM prefix tier (write_through)", "KV capacity: KV dtype and pool size",
         "KV retention: evict the conversation least likely to return", DRAFTS,
         "prompt reading at depth (attention kernel)", "draft verification: rejection sampling at temperature > 0"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The fixedbench run as the runner left it: its ledger, our job's result, both loads' records, vLLM's log line."""
    h, run = tmp_path / "home", tmp_path / "home" / "runs" / RUN
    (run / "ledger").mkdir(parents=True)
    (run / "spec.json").write_text((FIX / "spec.json").read_text())
    rows = json.loads((FIX / "load_done.json").read_text())
    (run / "ledger" / "benchmark.jsonl").write_text("".join(json.dumps(w) + "\n" for w in rows))
    (run / "jobs" / "fixed-resin-release-c16").mkdir(parents=True)
    (run / "jobs" / "fixed-resin-release-c16" / "result.json").write_text((FIX / "release_result.json").read_text())
    for name, art in (("release", "resin-fixed-resin-release-c16"), ("vllm", "agentx-fixed-c16")):
        d = run / "artifacts" / art / "c16" / "aiperf_artifacts"
        d.mkdir(parents=True)
        (d / "profile_export.jsonl").write_bytes(gzip.decompress((FIX / f"{name}_profile_export.jsonl.gz").read_bytes()))
        (d / "profile_export_aiperf.json").write_text("{}")
    (run / "artifacts" / "agentx-fixed-c16" / "server.log").write_text((FIX / "vllm_server.log").read_text())
    acc = json.loads((FIX / "accounting.json").read_text())
    (run / "ledger" / "accounting.jsonl").write_text("".join(json.dumps(w) + "\n" for w in acc))
    prof = h / "runs" / "profile-inkling2-mini-h200x1-1203"
    (prof / "jobs").mkdir(parents=True)
    (prof / "jobs" / "M1-cover-1.json").write_text((FIX / "profile_job_M1-cover-1.json").read_text())
    (prof / "profile" / "M1-cover-1").mkdir(parents=True)
    for name, rec in json.loads((FIX / "profile_M1-cover-1.json").read_text()).items():
        (prof / "profile" / "M1-cover-1" / name).write_text(json.dumps(rec))
    monkeypatch.setattr(fbr, "_checkouts", lambda home: [Path(home)])
    return h, {w["rec"]["engine"]: w["rec"] for w in rows}


class Ledger:
    def __init__(self):
        self.streams: dict[str, list] = {}

    def record(self, stream, rec):
        self.streams.setdefault(stream, []).append({"t": "2026-12-03T22:00:00-0800", **rec})

    def read(self, stream):
        return list(self.streams.get(stream, []))


def test_tonights_records_give_the_gaps_with_their_numbers(home):
    h, _ = home
    d = sched_loop.diagnose(MODEL, 16, "release", homes=[h])
    ours, ref = d["sides"]["ours"], d["sides"]["ref"]
    assert (ours["tput_per_gpu"], ref["tput_per_gpu"]) == (4889.6, 10585.1)
    assert ours["pool"]["tokens"] == 2_025_566 and ours["pool"]["parents"] == 2545 and ref["pool"]["tokens"] == 2_013_910
    assert (d["compare"]["ours"]["s_per_1k"], d["compare"]["ref"]["s_per_1k"]) == (0.505, 0.112)
    assert [x["lever"] for x in d["levers"]] == ORDER
    assert d["levers"][0]["first_because"] and all(x["rule"] for x in d["levers"])


def test_replies_without_drafts_in_mixed_steps_are_a_lever_sized_from_the_records(home):
    h, _ = home
    d = sched_loop.diagnose(MODEL, 16, "release", homes=[h])
    assert d["sides"]["ours"]["traffic"]["mixed_share"] == 0.9487
    assert {w["shape"] for w in d["profile"]} == {"M1@b12p106060", "M1@b1p666837", "M1@b4p298411", "M1@b7p337976",
                                                  "M1@b9p338353"}  # the traffic's own shapes, not the long-reply ones
    assert all(w["drafts_per_step"] == 0 for w in d["profile"])
    lv = next(x for x in d["levers"] if x["lever"] == DRAFTS)
    size = lv["size"]
    assert lv["lane"] == "sched" and size["covered_share"] == 0.8746 and size["acceptance_length"] == 2.307
    assert size["reply_rate_in_reads_x"] == 2.283  # 2.307 tokens per step for at most a decode step's time added
    assert size["throughput_pct"] == {"at_most": 2.87, "at_least": -0.89}
    assert "94.9% of busy time" in lv["why"] and "x2.283" in lv["why"]


def test_a_mixed_step_that_drafts_is_no_lever(home):
    h, _ = home
    d = sched_loop.diagnose(MODEL, 16, "release", homes=[h])
    d["profile"][0]["drafts_per_step"] = 6.5
    assert DRAFTS not in [x["lever"] for x in sched_loop.propose(d)]


def test_our_load_landing_records_the_ranked_levers_once_routed_to_their_lanes(home):
    h, rows = home
    led = Ledger()
    got = sched_loop.after_load(RUN, MODEL, 16, rows["resin"], led.record, led.read, homes=[h])
    assert got["proposed"] == ORDER
    recs = led.read("levers")
    assert [r["kind"] for r in recs] == ["lever_proposed"] * 6 and [r["rank"] for r in recs] == [1, 2, 3, 4, 5, 6]
    assert [r["lane"] for r in recs] == ["sched", "sched", "sched", "sched", "kernels", "specdec"]
    assert all(r["status"] == "proposed" and r["phase"] and "Rule:" in r["evidence"] for r in recs)
    assert "2.307" in recs[5]["evidence"] and "3.051" in recs[5]["evidence"]
    assert recs[0]["baseline"]["tput_per_gpu"] == 4889.6 and recs[0]["baseline"]["setting"] == "release"
    again = sched_loop.after_load(RUN, MODEL, 16, rows["resin"], led.record, led.read, homes=[h])
    assert again["proposed"] == [] and again["diagnosed_again"] == [] and len(led.read("levers")) == 6


def test_a_new_rule_reranks_the_levers_already_on_record(home, monkeypatch):
    h, rows = home
    led = Ledger()
    real = sched_loop.propose
    monkeypatch.setattr(sched_loop, "propose", lambda d: [x for x in real(d) if x["lever"] != DRAFTS])
    sched_loop.after_load(RUN, MODEL, 16, rows["resin"], led.record, led.read, homes=[h])
    monkeypatch.setattr(sched_loop, "propose", real)
    got = sched_loop.after_load(RUN, MODEL, 16, rows["resin"], led.record, led.read, homes=[h])
    assert got["proposed"] == [DRAFTS] and got["diagnosed_again"] == ORDER[4:]
    ranks = {k: v["rank"] for k, v in sched_loop.lever_states(led.read).items()}
    assert [ranks[x] for x in ORDER] == [1, 2, 3, 4, 5, 6]


def test_the_reference_landing_diagnoses_against_our_latest(home):
    h, rows = home
    led = Ledger()
    got = sched_loop.after_load(RUN, MODEL, 16, rows["vllm"], led.record, led.read, homes=[h])
    assert got["proposed"] == ORDER and got["measured"] == []


def _tried(home, factor_tput, factor_ttft, gate):
    h, rows = home
    led = Ledger()
    sched_loop.after_load(RUN, MODEL, 16, rows["resin"], led.record, led.read, homes=[h])
    sched_loop.attach(led.record, led.read, ORDER[0], "release-hosttier", "the sched lane")
    pt = dict(rows["resin"]["points"][0])
    pt.update(tput_per_gpu=round(pt["tput_per_gpu"] * factor_tput, 1), p90_ttft=pt["p90_ttft"] * factor_ttft)
    done = {**rows["resin"], "t": "2026-12-04T01:00:00-0800", "points": [pt],
            "named_setting": {"name": "release-hosttier", "gate": gate}}
    got = sched_loop.after_load(RUN, MODEL, 16, done, led.record, led.read, homes=[h])
    last = [r for r in led.read("levers") if r["lever"] == ORDER[0]][-1]
    return got, last


def test_a_lever_tried_as_a_setting_gets_its_measured_gain(home):
    got, last = _tried(home, 1.12, 0.8, "passed")
    assert got["measured"][0]["verdict"] == "confirmed" and last["status"] == "confirmed"
    assert last["outcome"]["delta_pct"]["tput_per_gpu"] == 12.0 and last["outcome"]["against"]["setting"] == "release"


def test_a_lever_past_proposed_keeps_its_outcome_as_its_evidence_when_diagnosed_again(home, monkeypatch):
    h, rows = home
    led = Ledger()
    sched_loop.after_load(RUN, MODEL, 16, rows["resin"], led.record, led.read, homes=[h])
    sched_loop.attach(led.record, led.read, ORDER[0], "release-hosttier", "the sched lane")
    real = sched_loop.propose
    monkeypatch.setattr(sched_loop, "propose", lambda d: [{**x, "why": x["why"] + " (again)"} for x in real(d)])
    got = sched_loop.after_load(RUN, MODEL, 16, rows["resin"], led.record, led.read, homes=[h])
    assert got["diagnosed_again"] == ORDER
    st = sched_loop.lever_states(led.read)
    assert st[ORDER[0]]["evidence"].startswith("tried as setting release-hosttier")
    assert st[ORDER[1]]["evidence"].endswith(".") and "(again)" in st[ORDER[1]]["evidence"]


def test_a_slower_lever_is_rejected_and_says_why(home):
    _, last = _tried(home, 0.95, 1.0, "passed")
    assert last["status"] == "rejected" and "throughput -5.0%" in last["outcome"]["why"]
    _, last = _tried(home, 1.05, 1.2, "passed")
    assert last["status"] == "rejected" and "p90 TTFT" in last["outcome"]["why"]


def test_a_gain_whose_gate_has_not_passed_stays_testing(home):
    _, last = _tried(home, 1.12, 1.0, "waiting")
    assert last["status"] == "testing" and "gate is waiting" in last["outcome"]["why"]


def _spec():
    return RunSpec.model_validate({"model": MODEL, "revision": "ed40e7da625f594fc9c4990f5f66be24873c22d7",
                                   "hardware": {"gpu": "H200", "count": 1},
                                   "workload": {"kind": "agentx", "mode": "official", "conc": [16]}}).model_dump()


def test_every_scored_load_is_diagnosed_and_a_failure_is_recorded_beside_it(home, monkeypatch):
    _, rows = home
    res = {k: rows["resin"].get(k) for k in ("app_id", "points", "named_setting", "engine_config")}
    calls = []
    monkeypatch.setattr(sched_loop, "after_load", lambda rid, model, load, done, record, read: calls.append(done["t"]))
    led = Ledger()
    fbr.run("r", _spec(), "resin", "fixed", [16], job_fn=lambda rid, j: res, log=lambda *a: None,
            record=led.record, read=led.read, setting="release")
    assert calls == ["2026-12-03T22:00:00-0800"]  # found by the time the ledger stamped on it
    fbr.run("r", _spec(), "resin", "fixed", [16], job_fn=lambda rid, j: res, log=lambda *a: None,
            record=led.record, read=led.read, setting="release", capture="full")
    fbr.run("r", _spec(), "resin", "fixed", [16], job_fn=lambda rid, j: res, log=lambda *a: None, record=led.record)
    assert len(calls) == 1  # a diagnostic load is never diagnosed; nor a caller's record without its read

    def boom(*a):
        raise RuntimeError("no records")
    monkeypatch.setattr(sched_loop, "after_load", boom)
    fbr.run("r", _spec(), "resin", "fixed", [16], job_fn=lambda rid, j: res, log=lambda *a: None,
            record=led.record, read=led.read, setting="release")
    bad = [r for r in led.read("benchmark") if r["kind"] == "levers_not_diagnosed"]
    assert len(bad) == 1 and "no records" in bad[0]["why"] and "levers" not in led.streams


# ---- another load profile: the e2e pair (fixtures/sched_loop_e2e_c16/SOURCE.json) ----
E2E = Path(__file__).parent / "fixtures" / "sched_loop_e2e_c16"


@pytest.fixture
def e2e(tmp_path):
    """The two arms as their jobs left them, in a checkout (the artifacts paths in each result are relative to it)."""
    (tmp_path / ".git").mkdir()
    paths = {}
    for side in ("ours", "ref"):
        r = json.loads((E2E / f"{side}_result.json").read_text())
        art = tmp_path / r["points"][0]["artifacts"]
        art.mkdir(parents=True)
        (art / "profile_export.jsonl").write_bytes(gzip.decompress((E2E / f"{side}_profile_export.jsonl.gz").read_bytes()))
        if side == "ours":
            (art / "server_metrics_export.json").write_text((E2E / "ours_server_metrics_export.json").read_text())
        else:
            (art.parent.parent / "server.log").write_text((E2E / "vllm_server.log").read_text())
        job = tmp_path / "runs" / "e2e" / "jobs" / side
        job.mkdir(parents=True)
        (job / "result.json").write_text(json.dumps(r))
        paths[side] = job / "result.json"
    return paths


def test_a_cache_that_never_matches_is_a_reuse_lever_not_a_capacity_one(e2e):
    d = sched_loop.diagnose_pair(e2e["ours"], e2e["ref"], "e2e 4096/512 c16")
    o = d["sides"]["ours"]
    assert o["prefix"]["hits"] == 0 and o["prefix"]["misses"] == 1018 and round(o["prefix"]["entries_mean"]) == 183
    names = [x["lever"] for x in d["levers"]]
    assert names[0] == "prefix reuse short of a prompt's end (repeated and partly shared prompts)"
    assert not any(n.startswith(("KV capacity", "KV retention", "host-DRAM")) for n in names)


def test_a_decode_step_much_slower_than_the_reference_is_a_lever(e2e):
    d = sched_loop.diagnose_pair(e2e["ours"], e2e["ref"], "e2e 4096/512 c16")
    lv = next(x for x in d["levers"] if x["lever"] == "decode step time (ITL x acceptance)")
    assert lv["lane"] == "step" and "37.8 ms" in lv["why"] and "20.6" in lv["why"] and "1.84x" in lv["why"]
    assert d["profile"] == "e2e 4096/512 c16"


def test_prefix_counters_read_the_csv_export_a_pulled_back_load_has(tmp_path):
    """A load pulled back from Modal has aiperf's CSV and not the JSON (agentx_metrics.export_metrics reads either):
    the e2e arm's prefix rows, verbatim from its CSV."""
    (tmp_path / "server_metrics_export.csv").write_text((E2E / "ours_server_metrics_export.csv").read_text())
    got = sched_loop.prefix_counters(tmp_path)
    assert got and got["hits"] == 0 and got["misses"] == 1018 and round(got["entries_mean"]) == 183
