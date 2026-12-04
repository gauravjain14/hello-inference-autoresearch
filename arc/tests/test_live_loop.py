"""The live loop end to end on synthetic traffic and a fake clock: it notices a change, re-tunes, canaries, promotes a
good release and takes a planted bad one out. No GPU, Modal or network; the ledger is the real one (a dry run's).

Each scenario runs in its own process with its own ARC_HOME, as a live run does, and prints what the ledger then holds.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
W = 180.0


# ---- inside the scenario's process -----------------------------------------------------------------------------------
def _traffic(kind: str, t0: float, t1: float, versions: dict, seed: int = 0, slow: dict | None = None,
             errors: dict | None = None) -> list[dict]:
    """Closed-loop request records in [t0, t1). versions: release id -> share of sessions. slow: release -> factor."""
    rng, out = random.Random(f"{kind}-{seed}-{t0}"), []
    users = {"chat": 8, "agent": 16}[kind]
    for u in range(users):
        t = t0 + rng.uniform(0, 2)
        while t < t1:
            v = rng.choices(list(versions), weights=list(versions.values()))[0]
            f = (slow or {}).get(v, 1.0)
            ctx = rng.randint(400, 900) if kind == "chat" else 2500 + rng.randint(300, 1200)
            root, parent, reused, prev = None, None, 0 if kind == "chat" else 2496, []
            for _ in range(1 if kind == "chat" else rng.randint(3, 7)):
                n_out = rng.randint(100, 200)
                itl = rng.gauss(9.0, 0.4) * f
                ttft = (0.06 + (ctx - reused) * 2e-5) * f * rng.uniform(0.9, 1.1)
                h = f"{seed}-{len(out)}-{u}-{t0}"
                root = root or h
                fail = rng.random() < (errors or {}).get(v, 0.0)
                blocks = [f"{root}-{i}" for i in range(ctx // 512)]
                out.append({"kind": "request", "v": 1, "settings_id": v, "engine_commit": "c0", "replica": 0,
                            "request_hash": h, "session_hash": root, "parent_hash": parent, "arrived_at": t,
                            "prompt_tokens": ctx, "cached_tokens": 0, "reused_prefix_tokens": reused,
                            "prefix_blocks": blocks, "output_tokens": n_out, "max_tokens": None,
                            "finish_reason": "error" if fail else "stop", "queue_s": 0.0, "ttft_s": ttft,
                            "e2e_s": ttft + n_out * itl / 1000,
                            "itl_ms": {"mean": itl, "p50": itl, "p90": itl * 1.1, "max": itl * 2},
                            "in_flight_at_arrival": users // 2})
                t += ttft + n_out * itl / 1000 + (0.05 if kind == "chat" else 0.3)
                parent, reused, ctx = h, ctx // 64 * 64, ctx + n_out + rng.randint(200, 700)
                if t >= t1:
                    break
    return out


class World:
    """A fake clock, a telemetry folder that fills as the clock moves, and the live loop under test."""

    def __init__(self, auto=True, deploy_on=True):
        from arc import ledger, release, runs
        from arc.live import profile as P
        from arc.live.loop import Live
        from arc.orchestrator import Orchestrator
        from arc.spec import RunSpec
        from arc.telemetry_trace import to_trace
        self.t = 1_000_000.0
        rows = [{"session_id": f"s{i}", "input_length": 600, "output_length": 150, "timestamp": i, "hash_ids": [i, i]}
                for i in range(4)]
        spec = RunSpec.model_validate({
            "model": "openai/gpt-oss-20b", "budget_usd": 100, "timeline_h": 100, "dry_run": True,
            "workload": {"kind": "trace", "conc": [8], "duration_s": 240,
                         "trace_jsonl": "".join(json.dumps(r) + "\n" for r in rows)},
            "release": {"deploy": deploy_on, "windows_k": 2},
            "live": {"enabled": True, "window_s": W, "min_replay_s": 360, "auto_rerun": auto, "auto_deploy": auto}})
        self.rid = runs.create(spec)
        self.o = Orchestrator(self.rid)
        self.o.anchor.load()
        self.o.deadline = float("inf")
        self.o.elapsed_h = lambda: 0.0
        self.image = {"builder": {}, "engine_source": {}, "locks": {}, "gpu": "H200:1"}
        self.A = self.release("rel-aaaaaaaaaaaa", {"prefix_cache": False})
        self.o.rec(release.STREAM, "deploy_started", deploy="d1", version=self.A["version"], mode="full", app="arc-a")
        self.o.rec(release.STREAM, "deploy_ready", deploy="d1", version=self.A["version"], url="https://a.invalid")
        self.o.rec(release.STREAM, "current", line=self.rid, version=self.A["version"], previous=None)
        self.folder = ledger.ROOT / "runs" / self.rid / "live" / "telemetry"
        (self.folder / "requests").mkdir(parents=True)
        ref = _traffic("chat", 0, 2 * W, {"rel-aaaaaaaaaaaa": 1})
        env = {"max_prompt": max(r["prompt_tokens"] for r in ref), "conc": [8]}
        self.ref = P.build(to_trace(ref), source="live", records=ref, envelope=env)
        self.ref["id"] = "reference"
        self.routes, self.reruns, self.results, self.kills = [], [], {}, {"all": None, "releases": {}}
        self.look_ok = True
        self.door = {"upstreams": {v: {"ready": True} for v in ("rel-aaaaaaaaaaaa", "rel-bbbbbbbbbbbb")}}
        self.n = 0
        self.env = env
        self.live = self.make()

    def make(self):
        from arc.live.loop import Live
        return Live(self.o, self, folder=self.folder, reference=self.ref, envelope=self.env, clock=lambda: self.t,
                    sleep=lambda s: None, rerun=self.rerun, rerun_result=lambda c: self.results.get(c),
                    deploy=self.deploy, look=lambda v: {"ok": self.look_ok}, routes=self.routes.append,
                    killed=lambda: self.kills, door=lambda: self.door)

    def release(self, version, settings):
        from arc import release
        rel = {"version": version, "line": self.rid, "model": "openai/gpt-oss-20b", "engine_commit": "c0",
               "engine_settings": settings, "measured_config": settings, "deployable": True, "image": self.image,
               "checkpoint_revision": "x", "resin_model": "gpt-oss-20b", "run": self.rid}
        if version not in release.state(self.o.read)["built"]:
            self.o.rec(release.STREAM, "release_built", **rel)
        return rel

    # the puller the loop is given
    def sync(self):
        from arc.live.pull import Synced
        return Synced()

    def rerun(self, item):
        self.reruns.append(item)
        return f"child-{len(self.reruns)}"

    def deploy(self, version):
        from arc import release
        st = release.state(self.o.read)
        self.o.rec(release.STREAM, "deploy_started", deploy="d2", version=version, mode="canary", app="arc-b")
        self.o.rec(release.STREAM, "deploy_ready", deploy="d2", version=version, url=f"https://{version}.invalid")
        self.o.rec(release.STREAM, "canary_started", version=version, against=st["current"], line=self.rid)
        return {"deployed": True, "mode": "canary", "url": f"https://{version}.invalid"}

    def serve(self, kind, seconds, **kw):
        """Traffic for a while: records appear in the folder, the loop turns every 30 s."""
        share = None
        if self.live.canary:
            share = self.live.canary["share"]
            versions = {self.A["version"]: 1 - share, self.live.canary["version"]: share}
        else:
            from arc import release
            versions = {release.state(self.o.read)["current"]: 1}
        t0, t1 = self.t, self.t + seconds
        recs = _traffic(kind, t0, t1, versions, seed=self.n, **kw)
        self.n += 1
        head = {"kind": "header", "v": 1, "dropped_total": 0}
        foot = {"kind": "footer", "v": 1, "records": len(recs), "dropped_total": 0, "closed_at": t1}
        (self.folder / "requests" / f"w{self.n}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in [head, *recs, foot]))
        while self.t < t1:
            self.t += 30
            self.live.tick()

    def child_done(self, child, winner, version=None):
        rel = None
        if winner:
            rel = {k: v for k, v in self.A.items()} | {"version": version, "engine_settings": winner,
                                                       "measured_config": winner}
        self.results[child] = {"winner": winner, "why": "p90 TTFT +40% faster" if winner else "no gain", "release": rel}

    def judge(self, kind, **kw):
        """Traffic until the canary is decided."""
        for _ in range(22):
            self.serve(kind, W, **kw)
            if not self.live.canary:
                return

    def canary(self):
        """Everything up to a canary in progress, by itself."""
        self.serve("chat", 3 * W)
        before = len([r for r in self.o.read("alerts") if r["kind"] == "drift"])
        for _ in range(12):
            self.serve("agent", W)
            if self.reruns:
                break
        assert before == 0 and self.reruns, "no re-run started"
        self.child_done("child-1", {"prefix_cache": True}, "rel-bbbbbbbbbbbb")
        self.serve("agent", 60)
        assert self.live.canary, "no canary"

    def facts(self):
        from arc import ledger, release
        st = release.state(self.o.read)
        rel = self.o.read("releases")
        al = self.o.read("alerts")
        return {"current": st["current"], "canary": (st["canary"] or {}).get("version"),
                "ended": [(r["result"], r["why"]) for r in rel if r["kind"] == "canary_ended"],
                "alerts": [r["kind"] for r in al], "reruns": len(self.reruns), "routes": self.routes,
                "stopped": [r["version"] for r in rel if r["kind"] == "release_stopped"],
                "states": [r["summary"] for r in self.o.read("live") if r["kind"] == "state"],
                "windows": [r["why"] for r in self.o.read("live") if r["kind"] == "window"],
                "canary_windows": [(r["trusted"], r["no_worse"], r["regression"], r["why"])
                                   for r in self.o.read("live") if r["kind"] == "canary_window"],
                "reference": self.live.watch.detector.reference.get("id"),
                "acknowledged": len(self.live.watch.detector.state["acknowledged"]),
                "chain": {s: ledger.verify_stream(self.rid, s) if hasattr(ledger, "verify_stream") else True
                          for s in ("live", "releases")},
                "proposal": ({"spec": self.reruns[0]["content"]["spec"]["workload"]["kind"],
                              "requests": self.reruns[0]["content"]["requests"],
                              "trace": self.reruns[0]["content"]["trace_file"]} if self.reruns else None)}


def s_good():
    w = World()
    w.canary()
    w.judge("agent")
    out = w.facts()
    for _ in range(3):  # the promoted engine's traffic is the reference now: the same traffic raises nothing
        w.serve("agent", W)
    return {**out, "after": w.facts()}


def s_bad():
    w = World()
    w.canary()
    w.judge("agent", slow={"rel-bbbbbbbbbbbb": 1.25})
    out = w.facts()
    for _ in range(4):  # the known traffic starts no second re-run
        w.serve("agent", W)
    return {**out, "after": w.facts()}


def s_errors():
    w = World()
    w.canary()
    w.judge("agent", errors={"rel-bbbbbbbbbbbb": 0.1})
    return w.facts()


def s_crash():
    w = World()
    w.canary()
    w.look_ok = False
    w.serve("agent", 120)
    return w.facts()


def s_kill():
    w = World()
    w.canary()
    w.kills = {"all": None, "releases": {"rel-bbbbbbbbbbbb": {"reason": "owner says no"}}}
    w.serve("agent", 30)
    return w.facts()


def s_drill():
    """The owner plants a bad release by hand: the loop deploys it as a canary and takes it out."""
    from arc import ledger, release
    w = World()
    w.serve("chat", 3 * W)
    release._git = lambda *a, **k: "c" * 40
    ledger.append(w.rid, "control", {"kind": "canary_requested", "settings": {"max_batch": 1}, "why": "planted",
                                     "by": "owner"})
    w.serve("chat", 30)
    bad = w.live.canary["version"]
    w.judge("chat", slow={bad: 1.5})
    w.serve("chat", W)
    return {**w.facts(), "bad": bad}


def s_rollback():
    """An operator's rollback by id wins over a canary in progress."""
    from arc import ledger
    w = World()
    w.canary()
    ledger.append(w.rid, "control", {"kind": "rollback_requested", "version": w.A["version"], "reason": "I say so",
                                     "by": "owner"})
    w.serve("agent", 60)
    return w.facts()


def s_rollback_later():
    """After a promotion, an operator's rollback to the old release moves the traffic and stops the one it left."""
    from arc import ledger
    w = World()
    w.canary()
    w.judge("agent")
    ledger.append(w.rid, "control", {"kind": "rollback_requested", "version": w.A["version"], "reason": "I say so",
                                     "by": "owner"})
    w.serve("agent", 60)
    return w.facts()


def s_no_gain():
    w = World()
    w.serve("chat", 3 * W)
    for _ in range(12):
        w.serve("agent", W)
        if w.reruns:
            break
    w.child_done("child-1", None)
    for _ in range(5):
        w.serve("agent", W)
    return w.facts()


def s_manual():
    """Nothing starts or deploys by itself unless the owner turned it on."""
    w = World(auto=False)
    w.serve("chat", 3 * W)
    for _ in range(8):
        w.serve("agent", W)
    return w.facts()


def s_deploy_off():
    w = World(deploy_on=False)
    w.serve("chat", 3 * W)
    for _ in range(12):
        w.serve("agent", W)
        if w.reruns:
            break
    w.child_done("child-1", {"prefix_cache": True}, "rel-bbbbbbbbbbbb")
    w.serve("agent", 120)
    return w.facts()


def s_restart():
    """A new process picks up where the last one stopped: the canary, its windows and its verdicts."""
    w = World()
    w.canary()
    for _ in range(6):
        w.serve("agent", W)
        if w.live.canary["verdicts"]:
            break
    before = len(w.live.canary["verdicts"])
    w.live = w.make()
    assert w.live.canary and len(w.live.canary["verdicts"]) == before
    w.live.restore_routes()  # seen live: a restart had sent all traffic back to the current release
    assert [u["id"] for u in w.routes[-1]] == ["rel-aaaaaaaaaaaa", "rel-bbbbbbbbbbbb"]
    w.judge("agent")
    return {**w.facts(), "before": before}


def s_down():
    w = World()
    w.serve("chat", 60)
    w.door = None
    w.serve("chat", 300)
    w.door = {"upstreams": {"rel-aaaaaaaaaaaa": {"ready": True}}}
    w.serve("chat", 60)
    return w.facts()


def s_child():
    """A re-run's own process: it measures, gates, signs the verdict and builds the release the loop then deploys."""
    from arc import ledger, signing
    from arc.live import retune
    w = World()
    src = ledger.ROOT / "src"
    src.mkdir()
    trace = ledger.ROOT / "mine.jsonl"
    trace.write_text("".join(json.dumps({"session_id": f"s{i}", "timestamp": i, "input_length": 3000, "output_length": 90,
                                         "hash_ids": [1, 2, 10 + i]}) + "\n" for i in range(200)))
    child = retune.static(w.rid, trace, None, conc=[8], seconds=120, run=False, src=src)
    sets = []

    def measure(settings, tag):
        sets.append(settings)
        on = settings.get("prefix_cache")
        return {"accuracy": {"eval": "gsm8k", "acc": 0.9, "n": 200}, "engine_config": {"prefix_cache": bool(on)},
                "points": [{"conc": 8, "p90_intvty": 80.0 if on else 50.0, "p90_ttft": 0.2 if on else 0.9,
                            "tput_per_gpu": 1.0, "valid": True}]}
    f = ledger.ROOT / "runs" / child / "retune_job.json"  # no reference questions here: the drill's mode, and it says so
    f.write_text(json.dumps({**json.loads(f.read_text()), "gate": "deployed_only"}))
    res = retune.Child(child).run(measure=measure)
    rel = [r for r in ledger.read(child, "releases") if r["kind"] == "release_built"]
    gate = [r for r in ledger.read(child, "gate") if r["kind"] == "gate_verdict"]
    out = json.loads((ledger.ROOT / "runs" / child / "retune.json").read_text())
    return {"winner": res["winner"], "first": sets[0], "line": rel[0]["line"], "parent": w.rid,
            "version": out["release"]["version"], "built": rel[0]["version"], "config": rel[0]["measured_config"],
            "signed": signing.verify(gate[0]), "rule": gate[0]["rule"], "owner_rule": out["owner_rule"]["pass"],
            "points": [r["kind"] for r in ledger.read(child, "tune")],
            "merged_engine": __import__("arc.release", fromlist=["x"]).gated_engine(
                lambda s: ledger.read(child, s))["commit"]}


def s_candidate():
    """Another engine commit, gated by its own process, then offered to the loop, canaried and promoted."""
    from arc import ledger, release
    from arc.live import retune
    w = World()
    w.serve("chat", 3 * W)
    src = ledger.ROOT / "src"
    src.mkdir()
    trace = ledger.ROOT / "mine.jsonl"
    trace.write_text("".join(json.dumps({"session_id": f"s{i}", "timestamp": i, "input_length": 600, "output_length": 90,
                                         "hash_ids": [10 + i, 1000 + i]}) + "\n" for i in range(200)))
    commit = "5a9873d" + "0" * 33
    scores = {"eval": "gsm8k", "n": 1319, "candidate_commit": "5a9873d", "candidate_right": 1272,
              "reference_right": 1270, "deployed_right": 1270, "source": "test"}
    child = retune.static(w.rid, trace, None, conc=[8], seconds=120, run=False, src=src,
                          more={"candidate": {"commit": commit, "src": str(src), "config": {}}, "scores": scores,
                                "gate": "owner_rule"})

    def measure(which, tag):
        fast = which == "candidate"
        return {"accuracy": {"eval": "gsm8k", "acc": 0.945, "n": 200}, "engine_config": {"prefix_cache": False},
                "points": [{"conc": 8, "p90_intvty": 80.0 if fast else 50.0, "p90_ttft": 0.2 if fast else 0.9,
                            "tput_per_gpu": 1.0, "valid": True}]}
    res = retune.Child(child).run(measure=measure)
    retune.offer(w.rid, child, res)
    w.live.rerun_result = w.live._rerun_result
    w.door["upstreams"][res["release"]["version"]] = {"ready": True}
    w.serve("chat", 60)
    started = w.live.canary and w.live.canary["version"]
    w.judge("chat")
    return {**w.facts(), "version": res["release"]["version"], "started": started, "commit": res["release"]["engine_commit"],
            "rule": ledger.read(child, "gate")[0]["rule"], "owner": ledger.read(child, "gate")[0]["owner_rule"]["n"]}


def s_gap():
    """The watcher was off for hours: it says so, and judges nothing from the time it did not watch."""
    w = World()
    w.serve("chat", 2 * W)
    w.t += 5 * 3600
    w.live = w.make()
    w.serve("chat", 2 * W)
    return w.facts()


def s_refused():
    """A candidate whose scores pass and whose speed does not: refused, and the record still says what its scores were."""
    from arc import ledger
    from arc.live import retune
    w = World()
    src = ledger.ROOT / "src"
    src.mkdir()
    trace = ledger.ROOT / "mine.jsonl"
    trace.write_text("".join(json.dumps({"session_id": f"s{i}", "timestamp": i, "input_length": 600, "output_length": 90,
                                         "hash_ids": [10 + i, 1000 + i]}) + "\n" for i in range(50)))
    scores = {"eval": "gsm8k", "n": 1319, "candidate_commit": "5a9873d", "candidate_right": 1271, "reference_right": 1270,
              "deployed_right": 1270, "source": "test"}
    child = retune.static(w.rid, trace, None, conc=[8], seconds=120, run=False, src=src,
                          more={"candidate": {"commit": "5a9873d" + "0" * 33, "src": str(src), "config": {}},
                                "scores": scores, "gate": "owner_rule"})

    def measure(which, tag):
        return {"engine_config": {}, "points": [{"conc": 8, "p90_intvty": 60.0 if which == "candidate" else 50.0,
                                                 "p90_ttft": 1.24 if which == "candidate" else 1.0, "tput_per_gpu": 1.0,
                                                 "valid": True}]}
    res = retune.Child(child).run(measure=measure)
    retune.offer(w.rid, child, res)
    return {"winner": res["winner"], "why": res["why"], "owner": res["owner_rule"], "release": res["release"],
            "offered": [r["kind"] for r in ledger.read(w.rid, "control") if r["kind"] == "candidate_offered"],
            "decision": ledger.read(child, "decisions")[-1]["summary"]}


def s_broken_deploy():
    """A deploy that breaks half-way (seen live): its app is stopped, the watch goes on, and the same traffic is judged on."""
    w = World()
    w.serve("chat", 3 * W)

    def broken(version):
        raise RuntimeError("NotFoundError: No associated app found")
    w.live.deploy = broken
    w.live.child = {"run": "child-1", "proposal": None, "t": w.t, "pid": None}
    w.child_done("child-1", {"prefix_cache": True}, "rel-bbbbbbbbbbbb")
    w.serve("chat", 2 * W)
    return w.facts()


def s_bad_request():
    from arc import ledger
    w = World()
    for bad in ({}, {"settings": "x"}, {"settings": {}}):
        ledger.append(w.rid, "control", {"kind": "canary_requested", **bad})
    w.serve("chat", 2 * W)
    return {**w.facts(), "answered": sum(1 for r in w.o.read("live") if r["kind"] == "canary_request_done")}


def s_end_breaks():
    """Ending a canary breaks once: the next window ends it."""
    w = World()
    w.canary()
    real, n = w.o.end_canary, []

    def once(*a, **k):
        n.append(1)
        if len(n) == 1:
            raise RuntimeError("the disk was full")
        return real(*a, **k)
    w.o.end_canary = once
    for _ in range(22):
        try:
            w.serve("agent", W, slow={"rel-bbbbbbbbbbbb": 1.5})
        except RuntimeError:
            pass  # the main loop counts it as one failed turn
        if not w.live.canary:
            break
    return {**w.facts(), "tries": len(n)}


def s_unreadable():
    from arc.live import pull
    w = World()
    w.serve("chat", 2 * W)

    def broken():
        raise pull.Unreadable("no network")
    w.sync = broken
    w.serve("chat", 5 * W)
    return w.facts()


# ---- the tests -------------------------------------------------------------------------------------------------------
@pytest.fixture
def play(tmp_path):
    def run(name: str) -> dict:
        env = {k: v for k, v in os.environ.items() if not k.startswith("ARC_")}
        env.update(ARC_HOME=str(tmp_path), ARC_ANCHOR_HOME=str(tmp_path / "anchors"), ARC_WT_ROOT=str(tmp_path / "wt"),
                   PYTHONPATH=str(REPO))
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), name], cwd=REPO, env=env, capture_output=True,
                           text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.splitlines()[-1])
    return run


def test_a_change_in_traffic_is_noticed_re_tuned_canaried_and_promoted(play):
    f = play("good")
    assert f["alerts"].count("drift") == 1 and f["reruns"] == 1
    assert f["proposal"]["spec"] == "trace" and f["proposal"]["requests"] > 300
    assert [r for r, _ in f["ended"]] == ["promoted"] and f["current"] == "rel-bbbbbbbbbbbb" and f["canary"] is None
    assert f["stopped"] == ["rel-aaaaaaaaaaaa"]
    shares = [sorted((u["id"], u["share"]) for u in r) for r in f["routes"]]
    assert shares[0][1][0] == "rel-bbbbbbbbbbbb" and 0 < shares[0][1][1] <= 0.5
    assert shares[-1] == [("rel-bbbbbbbbbbbb", 1.0)]
    assert f["reference"] == "rerun-1-profile"  # the traffic it was optimized for
    assert f["after"]["reruns"] == 1 and f["after"]["alerts"].count("drift") == 1


def test_a_planted_bad_release_is_rolled_back_and_starts_no_second_re_run(play):
    f = play("bad")
    assert [r for r, _ in f["ended"]] == ["rolled_back"] and "slower: p90 first token" in f["ended"][0][1]
    assert f["current"] == "rel-aaaaaaaaaaaa" and f["stopped"] == ["rel-bbbbbbbbbbbb"]
    assert [u["id"] for u in f["routes"][-1]] == ["rel-aaaaaaaaaaaa"]  # all traffic back on the engine that stays
    assert "rollback" in f["alerts"] and f["acknowledged"] == 1
    assert f["canary_windows"][-1][2] is True and sum(1 for x in f["canary_windows"] if x[2]) == 1  # the first verdict
    assert f["after"]["reruns"] == 1 and f["after"]["alerts"].count("drift") == 1


def test_a_canary_with_more_errors_is_rolled_back(play):
    f = play("errors")
    assert [r for r, _ in f["ended"]] == ["rolled_back"] and "error rate" in f["ended"][0][1] and "more failed requests" in f["ended"][0][1]
    assert f["current"] == "rel-aaaaaaaaaaaa"


def test_a_crashed_canary_is_taken_out_between_windows(play):
    f = play("crash")
    assert [r for r, _ in f["ended"]] == ["rolled_back"] and "crashed" in f["ended"][0][1]
    assert f["canary_windows"] == []


def test_the_kill_switch_takes_the_canary_out_at_once(play):
    f = play("kill")
    assert [r for r, _ in f["ended"]] == ["rolled_back"] and "owner says no" in f["ended"][0][1]
    assert f["current"] == "rel-aaaaaaaaaaaa"


def test_a_release_planted_by_hand_is_canaried_and_taken_out(play):
    f = play("drill")
    assert [r for r, _ in f["ended"]] == ["rolled_back"] and "regressed" in f["ended"][0][1]
    assert f["current"] == "rel-aaaaaaaaaaaa" and f["stopped"] == [f["bad"]]
    assert f["acknowledged"] == 0 and f["reruns"] == 0  # it says nothing about the traffic


def test_an_operators_rollback_wins_over_a_canary(play):
    f = play("rollback")
    assert f["current"] == "rel-aaaaaaaaaaaa" and f["canary"] is None
    assert any("operator's rollback" in s for s in f["states"])
    assert [u["id"] for u in f["routes"][-1]] == ["rel-aaaaaaaaaaaa"]


def test_an_operators_rollback_after_a_promotion_moves_the_traffic(play):
    f = play("rollback_later")
    assert [r for r, _ in f["ended"]] == ["promoted"] and f["current"] == "rel-aaaaaaaaaaaa"
    assert [(u["id"], u["share"]) for u in f["routes"][-1]] == [("rel-aaaaaaaaaaaa", 1)]
    assert f["stopped"] == ["rel-aaaaaaaaaaaa", "rel-bbbbbbbbbbbb"]


def test_a_re_run_with_no_gain_keeps_the_engine_and_is_not_repeated(play):
    f = play("no_gain")
    assert f["reruns"] == 1 and f["current"] == "rel-aaaaaaaaaaaa" and f["acknowledged"] == 1
    assert any("keeping it" in s for s in f["states"]) and f["ended"] == []


def test_nothing_starts_by_itself_unless_the_owner_turned_it_on(play):
    f = play("manual")
    assert f["alerts"].count("drift") == 1 and f["reruns"] == 0
    assert any("waits for the owner" in s for s in f["states"])


def test_with_deploys_off_a_gated_release_is_recorded_and_not_deployed(play):
    f = play("deploy_off")
    assert f["current"] == "rel-aaaaaaaaaaaa" and f["canary"] is None and f["routes"] == []
    assert any("release.deploy is off" in s for s in f["states"])


def test_a_restarted_loop_keeps_its_canary(play):
    f = play("restart")
    assert f["before"] >= 1 and [r for r, _ in f["ended"]] == ["promoted"]


def test_a_current_release_that_stops_answering_is_one_alert(play):
    f = play("down")
    assert f["alerts"].count("deploy") == 1 and any("answers again" in s for s in f["states"])


def test_a_re_run_measures_gates_signs_and_builds_a_release(play):
    f = play("child")
    assert f["first"] == {} and f["winner"] == {"prefix_cache": True} and f["signed"]
    assert f["line"] == f["parent"] and f["version"] == f["built"] and f["config"] == {"prefix_cache": True}
    assert "NOT the owner's rule" in f["rule"] and f["points"][0] == "gate_mode"
    assert f["points"][1] == "retune_point" and f["points"][-1] == "retune_confirm"
    assert f["owner_rule"] is None  # no reference questions in this test: said, never passed
    assert f["merged_engine"] is None  # a settings verdict is never taken for a merged engine's gate


def test_a_replay_at_a_concurrency_says_nothing_about_arrival_gaps(tmp_path, monkeypatch):
    """Seen live on 2026-12-03: one-turn sessions made a concurrency replay look open loop, and the gaps between its
    starts (the engine's own speed) raised a false drift."""
    from arc.live import loop
    f = tmp_path / "profile_export.jsonl"
    f.write_text("".join(json.dumps({"metadata": {"x_correlation_id": str(i), "benchmark_phase": "profiling",
                                                  "request_start_ns": i * 10**8, "request_end_ns": i * 10**8 + 10**9},
                                     "metrics": {"input_sequence_length": 600, "output_sequence_length": 100}}) + "\n"
                         for i in range(200)))
    res = {"artifacts": [str(f)], "points": [{"conc": 8}]}
    assert loop.reference_from(res)[0]["arrival"]["kind"] == "closed"
    assert loop.reference_from(res, "rate")[0]["arrival"]["kind"] == "open"


def test_another_engine_is_gated_by_the_owners_rule_offered_and_promoted(play):
    f = play("candidate")
    assert f["started"] == f["version"] == f["current"] and [r for r, _ in f["ended"]] == ["promoted"]
    assert f["commit"].startswith("5a9873d") and f["owner"] == 1319 and "the owner's rule" in f["rule"]
    assert f["reference"] == "reference" and f["acknowledged"] == 0  # it says nothing about the traffic


def test_a_watcher_that_was_off_for_hours_says_so_and_judges_nothing_of_it(play):
    f = play("gap")
    assert any("nothing was watched" in s for s in f["states"]) and len(f["windows"]) <= 4
    assert "telemetry_degraded" not in f["alerts"] and f["reruns"] == 0


def test_a_refused_candidate_is_not_offered_and_its_scores_stay_on_record(play):
    f = play("refused")
    assert f["winner"] is None and f["release"] is None and f["offered"] == [] and "TTFT x1.24" in f["why"]
    assert f["owner"]["pass"] is True and f["owner"]["n"] == 1319  # seen live: the record said "not compared"
    assert "the deployed engine stays" in f["decision"]


def test_a_deploy_that_breaks_leaves_nothing_running_and_the_watch_goes_on(play):
    f = play("broken_deploy")
    assert f["stopped"] == ["rel-bbbbbbbbbbbb"] and f["canary"] is None and f["current"] == "rel-aaaaaaaaaaaa"
    assert any("the deploy broke" in s for s in f["states"]) and len(f["windows"]) >= 4


def test_a_canary_request_that_cannot_be_read_is_answered_once(play):
    f = play("bad_request")
    assert f["answered"] == 3 and f["canary"] is None and f["windows"]


def test_ending_a_canary_that_breaks_is_tried_again(play):
    f = play("end_breaks")
    assert f["tries"] == 2 and f["canary"] is None and [r for r, _ in f["ended"]] == ["rolled_back"]


def test_traffic_that_cannot_be_read_is_said_and_starts_nothing(play):
    f = play("unreadable")
    assert "live_unreadable" in f["alerts"] and f["reruns"] == 0


if __name__ == "__main__":
    print(json.dumps(globals()[f"s_{sys.argv[1]}"](), default=str))
