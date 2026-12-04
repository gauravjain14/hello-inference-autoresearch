"""The settings re-run: the deployed engine, re-tuned on captured traffic, then gated (docs/live_loop.md).

    python -m arc.live.retune run <child run>                   (the live loop starts this when traffic has changed)
    python -m arc.live.retune static <run> --trace FILE         (the user's captured traffic: optimize for it)
    python -m arc.live.retune static <run> --telemetry FOLDER   (the same, from recorded traffic)
    python -m arc.live.retune engine <run> --commit C --scores FILE --telemetry FOLDER   (another engine commit: measured
                          on captured traffic beside the deployed one, gated, then given to the live loop as a canary)

A child run is an ordinary run whose spec names the run it came from (`origin`) and whose workload is the captured
trace. The job is always the same: measure the deployed engine on that traffic first, then settings near it, one change
at a time, the most promising first (what changed in the traffic says which). The best one that passes the gate
(arc/live/gate.py) is measured a second time; only a settings change that passes both times is released. Nothing is
deployed here.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from arc import config_search, ledger, release, runs
from arc.live import gate as G
from arc.live import measure as M
from arc.live import profile as P
from arc.spec import RunSpec


def candidates(current: dict, moved: list[str], lanes=lambda name: False) -> list[dict]:
    """Settings near the deployed ones, most promising first. `moved`: the traffic measures that changed
    (arc/live/drift.py). Only knobs the engine's job passes through today, with the values config_search names."""
    inf = [k for k in config_search.KNOBS if k.wired and not k.off and k.where == "config"
           and (k.lane is None or lanes(k.lane))]
    by = {k.name: k for k in inf}
    out: list[dict] = []

    def near(name: str, want=None) -> None:
        k = by.get(name)
        if k is None:
            return
        cur = current.get(name, k.default)
        vals = [v for v in k.values if v != cur]
        if want:
            vals = [v for v in vals if want(v, cur)]
        if not isinstance(cur, bool) and isinstance(cur, (int, float)):
            vals = sorted(vals, key=lambda v: abs(v - cur))[:1]
        for v in vals:
            if {name: v} not in [c["settings"] for c in out]:
                out.append({"settings": {name: v}, "numerics": k.numerics})
    if {"reuse_share", "uncached_tokens"} & set(moved):
        near("prefix_cache")
    if {"inflight", "inflight_envelope"} & set(moved):
        near("max_batch", lambda v, cur: v > cur)
    if {"prompt_tokens", "long_context_share", "uncached_tokens"} & set(moved):
        near("chunk", lambda v, cur: v < cur)
        near("chunk", lambda v, cur: v > cur)
    for name in by:  # then what nothing in the traffic points at
        near(name)
    return out


def search(current: dict, moved: list[str], measure, judge, *, max_jobs: int, log=lambda **k: None,
           lanes=lambda n: False) -> dict:
    """measure(settings, tag) -> job result; judge(cand, base) -> gate verdict. At most max_jobs measurements, the
    deployed engine's first and the winner's second one included."""
    base = measure({}, "deployed")
    log(kind="retune_point", tag="deployed", settings={}, **_short(base), summary="the deployed engine on this traffic: "
        + _say(base))
    if base.get("error"):
        return {"winner": None, "why": f"the deployed engine could not be measured: {base['error']}"[:400], "base": base}
    tried, n = [], 1
    for c in candidates(current, moved, lanes):
        if n + 1 >= max_jobs:  # the last one is for the second measurement
            break
        n += 1
        res = measure(c["settings"], f"try-{n - 1}")
        v = judge(res, base)
        tried.append({**c, "result": res, "verdict": v})
        log(kind="retune_point", tag=f"try-{n - 1}", settings=c["settings"], **_short(res), verdict=_verdict(v),
            summary=f"{c['settings']}: {'passed' if v['pass'] else 'refused'}: {v['reason']}; {_say(res)}"[:700])
    good = sorted([t for t in tried if t["verdict"]["pass"]], key=lambda t: -G.rank(t["verdict"]))
    if not good:
        return {"winner": None, "why": f"none of {len(tried)} settings passed the gate on this traffic", "base": base,
                "tried": tried}
    for best in good[:max(1, max_jobs - n)]:
        n += 1
        res = measure(best["settings"], f"again-{n - 1}")
        v = judge(res, base)
        log(kind="retune_confirm", tag=f"again-{n - 1}", settings=best["settings"], **_short(res), verdict=_verdict(v),
            summary=f"second measurement of {best['settings']}: {'passed' if v['pass'] else 'refused'}: {v['reason']}"[:700])
        if v["pass"]:
            return {"winner": best["settings"], "why": v["reason"], "base": base, "tried": tried, "result": res,
                    "first": best["result"], "verdict": v}
    return {"winner": None, "why": "the best settings passed the gate once but not twice", "base": base, "tried": tried}


def try_engine(measure, judge, *, log=lambda **k: None) -> dict:
    """One candidate engine against the deployed one: measure(which, tag) with "deployed" or "candidate". Measured twice,
    and both times it must pass."""
    base = measure("deployed", "deployed")
    log(kind="retune_point", tag="deployed", settings={}, **_short(base), summary="the deployed engine on this traffic: "
        + _say(base))
    if base.get("error"):
        return {"winner": None, "why": f"the deployed engine could not be measured: {base['error']}"[:400], "base": base}
    res = v = None
    for i in (1, 2):
        res = measure("candidate", f"candidate-{i}")
        v = judge(res, base)
        log(kind="retune_point" if i == 1 else "retune_confirm", tag=f"candidate-{i}", settings={}, **_short(res),
            verdict=_verdict(v), summary=f"the candidate engine, measurement {i}: {'passed' if v['pass'] else 'refused'}: "
                                         f"{v['reason']}; {_say(res)}"[:700])
        if not v["pass"]:
            return {"winner": None, "why": f"measurement {i}: {v['reason']}"[:600], "base": base,
                    "tried": [{"settings": {}, "verdict": v}], "result": res}
    return {"winner": {"engine_commit": True}, "why": v["reason"], "base": base, "result": res, "verdict": v,
            "tried": [{"settings": {}, "verdict": v}]}


def _short(res: dict) -> dict:
    return {"error": res.get("error"), "app_id": res.get("app_id"), "accuracy": res.get("accuracy"),
            "points": [{k: p.get(k) for k in ("conc", "p90_intvty", "p90_ttft", "tput_per_gpu", "requests", "errors",
                                              "valid")} for p in res.get("points") or []]}


def _verdict(v: dict) -> dict:
    return {k: v.get(k) for k in ("pass", "reason", "score", "speed")}


def _say(res: dict) -> str:
    if res.get("error"):
        return f"failed: {res['error']}"[:200]
    pts = ", ".join(f"c{p.get('conc')}: p90 TTFT {p.get('p90_ttft') or 0:.2f} s, p90 {p.get('p90_intvty') or 0:.0f} "
                    f"tok/s/user" for p in res.get("points") or [])
    return f"{pts}; score {(res.get('accuracy') or {}).get('acc')}"


class Child:
    """The child run being optimized: its own ledger, its own lock."""

    def __init__(self, rid: str):
        from arc.orchestrator import Orchestrator
        self.rid = rid
        self.lock = open(ledger.ROOT / "runs" / rid / "orchestrator.lock", "a+")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.o = Orchestrator(rid)
        self.o.anchor.load()
        ledger.append(rid, "control", {"kind": "orchestrator_start", "pid": os.getpid(), "summary": "settings re-run"})
        self.spec = self.o.spec
        self.job = json.loads((ledger.ROOT / "runs" / rid / "retune_job.json").read_text())

    def run(self, measure=None) -> dict:
        job, o, spec = self.job, self.o, self.spec
        o.rec("phases", "phase_start", phase="winner", summary=f"settings re-run for the traffic of {job['what']}")
        deployed = job["deployed"]
        src = Path(job["src"])

        cand = job.get("candidate")  # {"commit", "src", "config"}: another engine, not other settings

        def real(settings, tag: str) -> dict:
            o.check(o.price_h * 0.25)  # the budget, the timeline and a stop hold between measurements
            other = settings == "candidate"
            conf = {**deployed, **(cand["config"] if other else {} if settings == "deployed" else settings)}
            return M.measure(self.rid, spec, tag=tag, engine_config=conf, conc=spec.workload.conc,
                             duration_s=spec.workload.duration, src=Path(cand["src"]) if other else src,
                             # a candidate engine's benchmark is its own scores file; the job only times it
                             oracle_file=None if other else job.get("oracle_file"),
                             note=lambda s: o.rec("phases", "phase_running", phase="winner", summary=s))
        measure = measure or real
        mode, ref = job.get("gate") or "owner_rule", reference_correct(job.get("oracle_file"))
        o.rec("tune", "gate_mode", mode=mode, rule=G.MODES[mode], questions=len(ref or []),
              summary=f"{G.MODES[mode]}; {len(ref or [])} reference questions")
        try:
            log = lambda **k: o.rec("tune", **k)  # noqa: E731
            if cand:
                out = try_engine(measure, lambda c, b: G.gate(c, b, spec, mode=mode, ref_correct=ref, commit=cand["commit"],
                                                              scores=with_deployed(job.get("scores"), b)), log=log)
            else:
                out = search(deployed, job.get("moved") or [], measure,
                             lambda c, b: G.gate(c, b, spec, mode=mode, ref_correct=ref),
                             max_jobs=int(job.get("max_jobs") or 5), log=log, lanes=spec.lanes.enabled)
        except BaseException as e:
            o.rec("decisions", "decision", summary=f"the settings re-run stopped: {type(e).__name__}: {e}"[:600])
            self.result({"winner": None, "why": f"stopped: {type(e).__name__}: {e}"[:400]})
            raise
        rel = None
        if cand and out["winner"] and (bad := self.required(cand["commit"])):
            out.update(winner=None, why=f"refused: {bad}"[:600])
        refused = [t["verdict"].get("owner_rule") for t in out.get("tried") or [] if cand]  # its scores, though it was refused
        owner = ((out.get("verdict") or {}).get("owner_rule") or next((x for x in refused if x), None)
                 or G.against_reference(out.get("result") or out.get("base") or {}, ref))
        commit = cand["commit"] if cand else job["release"]["engine_commit"]
        if out["winner"]:
            v = out["verdict"]
            if cand:
                out["winner"] = {"engine_commit": commit, **cand["config"]}
            o.rec("gate", "gate_verdict", request=f"{self.rid}/retune", lane="integration", agent="settings re-run",
                  verdict="confirmed", merged=[], commit=commit, rule=G.MODES[mode],
                  reason=v["reason"], settings=out["winner"],
                  checks={k: x for k, x in v.items() if k not in ("pass", "reason")}, owner_rule=owner)
            changed = {k: x for k, x in out["winner"].items() if k != "engine_commit"}
            settings = {**(job["release"].get("engine_settings") or {}), **changed}
            rel = release.with_settings(job["release"], out["result"]["engine_config"], settings, run=self.rid,
                                        engine_commit=commit if cand else None,
                                        source=f"{'engine candidate' if cand else 'settings re-run'} {self.rid}",
                                        gates=[{"request": f"{self.rid}/retune", "lane": "integration",
                                                "verdict": "confirmed", "rule": G.MODES[mode], "owner_rule": owner,
                                                "commit": commit, "reason": v["reason"][:300],
                                                "signed": True}])
            o.rec(release.STREAM, "release_built", **rel, summary=f"release {rel['version']}: {out['winner']} over the "
                  f"deployed settings; {v['reason']}"[:600])
        res = {"winner": out["winner"], "why": out["why"], "release": rel, "owner_rule": owner,
               "points": {"deployed": _short(out.get("base") or {}), "winner": _short(out.get("result") or {})},
               "tried": [{"settings": t["settings"], "pass": t["verdict"]["pass"], "reason": t["verdict"]["reason"]}
                         for t in out.get("tried") or []]}
        o.rec("decisions", "decision", summary=(f"re-tuned: {out['winner']}: {out['why']}" if out["winner"] else
                                                f"the deployed {'engine stays' if cand else 'settings stay'}: {out['why']}")[:450] + f". {owner['why']}")
        o.rec("phases", "phase_done", phase="winner", result={k: res[k] for k in ("winner", "why")},
              summary=res["why"][:400])
        self.result(res)
        return res

    def required(self, commit: str, sleep=time.sleep) -> str | None:
        """The other benchmarks this candidate must pass (job["require"]: files in the scores' form), each by the owner's
        rule. One that is not there yet is waited for until job["require_until"]; then it counts as not passed. None:
        all passed; else why not."""
        o, until = self.o, float(self.job.get("require_until") or 0)
        for name in self.job.get("require") or []:
            f, told = Path(name), False
            while not f.exists() and time.time() < until:
                if not told:
                    told = True
                    o.rec("phases", "phase_waiting", phase="winner", summary=f"waiting for {f.name} before anything is released")
                o.check()
                sleep(5.0)
            try:
                scores = json.loads(f.read_text())
                v = G.from_scores(scores, commit)[0]
            except (OSError, ValueError, AttributeError) as e:
                v = {"pass": False, "why": f"{f.name} could not be read: {type(e).__name__}"}
            o.rec("tune", "required_score", file=f.name, verdict=v, summary=f"{f.name}: {v['why']}"[:600])
            if v["pass"] is not True:
                return f"{f.name}: {v['why']}"
        return None

    def result(self, res: dict) -> None:
        self.o.anchor.commit()
        f = ledger.ROOT / "runs" / self.rid / "retune.json"
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"t": time.time(), **res}, indent=1, default=str))
        tmp.replace(f)


def prepare(spec: RunSpec, *, rel: dict, src: Path, oracle_file: str | None, moved: list[str], what: str,
            max_jobs: int = 5, gate: str = "owner_rule", **more) -> str:
    """Create the child run and write what its process needs. `rel` is the release now deployed."""
    rid = runs.create(spec)
    (ledger.ROOT / "runs" / rid / "retune_job.json").write_text(json.dumps(
        {"release": rel, "deployed": deployed_config(rel), "src": str(src), "oracle_file": oracle_file, "moved": moved,
         "what": what, "max_jobs": max_jobs, "gate": gate, **more}, indent=1, default=str))
    return rid


def deployed_config(rel: dict) -> dict:
    """The settings the release serves with, as the engine job takes them (what the job works out itself is left out)."""
    return {k: v for k, v in (rel.get("measured_config") or {}).items()
            if k not in ("topology", "settings_source")}


def start(child: str) -> subprocess.Popen:
    d = ledger.ROOT / "runs" / child
    return subprocess.Popen([M.PY, "-m", "arc.live.retune", "run", child], cwd=str(M.CODE),
                            stdout=open(d / "orchestrator.log", "ab"), stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True,
                            env={**os.environ, "ARC_HOME": str(ledger.ROOT), "PYTHONUNBUFFERED": "1"})


def read_trace(trace: Path | None, telemetry: Path | None) -> tuple[list[dict], list[dict], dict]:
    """(trace rows, request records, what was refused) of captured traffic: a mooncake file, or recorded telemetry."""
    from arc.live import records
    from arc.live.watch import timed
    from arc.telemetry_trace import to_trace
    if trace is not None:
        return [json.loads(x) for x in trace.read_text().splitlines() if x.strip()], [], {}
    lines = records.read_all(telemetry)
    if lines is None:
        raise SystemExit(f"{telemetry} could not be read")
    c = records.clean(lines)
    if c.loss_share > 0.05:
        raise SystemExit(f"{c.loss_share:.0%} of the recorded requests can't be used ({dict(c.rejected)}): fix the "
                         "recording first")
    t0 = min((r["arrived_at"] for r in c.records), default=0.0)
    return timed(to_trace(c.records, t0), c.records, t0), c.records, dict(c.rejected)


def static(rid: str, trace: Path | None, telemetry: Path | None, *, conc: list[int] | None = None,
           seconds: int | None = None, max_jobs: int = 5, run: bool = True, src: Path | None = None,
           more: dict | None = None) -> str:
    """Static mode: the user hands in captured traffic and the deployed engine is optimized for it."""
    from arc.agents import worktree
    parent = RunSpec.model_validate_json((ledger.ROOT / "runs" / rid / "spec.json").read_text())
    rows, recs, refused = read_trace(trace, telemetry)
    if not rows:
        raise SystemExit("the captured traffic holds no usable request")
    prof = P.build(rows, source="upload" if trace else "live", records=recs, rejected=refused)
    st = release.state(lambda s: ledger.read(rid, s))
    ver = st["current"] or (list(st["built"])[-1] if st["built"] else None)
    if not ver:
        raise SystemExit(f"run {rid} has no release to optimize")
    rel = st["built"][ver]
    d = parent.model_dump()
    d["workload"] = {"kind": "trace", "conc": conc or prof["conc"] or parent.workload.conc,
                     "duration_s": seconds or parent.workload.duration,
                     "turns": "auto" if trace else "whole",  # recorded telemetry holds whole prompts
                     "trace_jsonl": "".join(json.dumps(r) + "\n" for r in rows),
                     "trace_name": (trace or telemetry).name}
    d["origin"] = {"parent": rid, "parent_commit": rel["engine_commit"], "profile": prof["trace_sha256"][:12]}
    d["note"] = f"static re-run of {rid} on captured traffic ({(trace or telemetry).name})"
    d["release"]["deploy"] = False
    spec = RunSpec.model_validate(d)
    if src is None:
        src, _ = worktree(rid, f"release-{ver}", rel["engine_commit"])
    child = prepare(spec, rel=rel, src=src, moved=list(P.DIMS), max_jobs=max_jobs, what=f"{len(rows)} captured requests",
                    **{"oracle_file": oracle(rid), "gate": parent.live.gate, **(more or {})})
    print(f"child run {child}", flush=True)
    if run:
        Child(child).run()
    return child


def with_deployed(scores: dict | None, base: dict) -> dict | None:
    """The scores, with the deployed engine's count when this run measured it on as many questions (the fullest set: the
    same questions, limit and grader as the scores) and the file names none. Otherwise they are left as they are, and
    the gate says that the deployed engine's score was not checked."""
    acc = base.get("accuracy") or {}
    if scores is None or scores.get("deployed_right") is not None or not acc.get("n") or acc["n"] != scores.get("n"):
        return scores
    return {**scores, "deployed_right": round(acc["acc"] * acc["n"]), "deployed_source": "measured in this run"}


def engine(rid: str, commit: str, scores: dict, trace: Path | None, telemetry: Path | None, *, config: dict | None = None,
           conc: list[int] | None = None, seconds: int | None = None, run: bool = True, require: list[Path] = (),
           require_until: float = 0.0) -> str:
    """Another engine commit for this line: gated on captured traffic beside the deployed engine, under the owner's
    rule with the benchmark scores given, and, when it passes, offered to the live loop as a canary."""
    full = release._git("rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}")
    if not full:
        raise SystemExit(f"{commit} is not a commit of this repository")
    from arc.agents import worktree
    src, _ = worktree(rid, f"candidate-{full[:12]}", full)
    known = {"oracle_file": None} if scores.get("deployed_right") is not None else {}  # its score is given: only time it
    child = static(rid, trace, telemetry, conc=conc, seconds=seconds, run=False,
                   more={**known, "candidate": {"commit": full, "src": str(src), "config": config or {}}, "scores": scores,
                         "gate": "owner_rule", "require": [str(Path(f).resolve()) for f in require],
                         "require_until": require_until})
    if run:
        offer(rid, child, Child(child).run())
    return child


def offer(rid: str, child: str, res: dict) -> None:
    """Tell the live loop of a child run that passed its gate; it deploys the release as a canary."""
    if res.get("release"):
        ledger.append(rid, "control", {"kind": "candidate_offered", "child": child,
                                       "version": res["release"]["version"], "by": "arc.live.retune engine",
                                       "summary": f"{res['release']['version']} from {child} passed its gate and is "
                                                  "offered as a canary"})


def reference_correct(oracle_file: str | None) -> list | None:
    """Which questions the reference engine answered right, in the order the engine job asks them."""
    if not oracle_file:
        return None
    try:
        return json.loads((Path(oracle_file).parent / "gsm8k.json").read_text()).get("ref_correct")
    except (OSError, ValueError):
        return None


def oracle(rid: str) -> str | None:
    """The reference's benchmark questions for this run: of the sets it has (artifacts/reference*), the one with the most
    GSM8K questions (the full 1,319 when it exists)."""
    sets = list((ledger.ROOT / "runs" / rid / "artifacts").glob("reference*/oracle.json"))
    return str(max(sets, key=lambda f: len(reference_correct(str(f)) or []))) if sets else None


def main(argv: list[str] | None = None) -> int:
    from arc import remote_end
    ap = argparse.ArgumentParser(prog="python -m arc.live.retune", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run").add_argument("child")
    s = sub.add_parser("static")
    s.add_argument("run")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--trace", type=Path)
    g.add_argument("--telemetry", type=Path)
    s.add_argument("--conc", type=int, nargs="+")
    s.add_argument("--seconds", type=int)
    s.add_argument("--max-jobs", type=int, default=5)
    s.add_argument("--src", type=Path)
    e = sub.add_parser("engine")
    e.add_argument("run")
    e.add_argument("--commit", required=True)
    e.add_argument("--scores", type=Path, required=True, help="the benchmark counts (arc/live/gate.py, from_scores)")
    h = e.add_mutually_exclusive_group(required=True)
    h.add_argument("--trace", type=Path)
    h.add_argument("--telemetry", type=Path)
    e.add_argument("--require", type=Path, action="append", default=[], help="another benchmark's scores file it must pass")
    e.add_argument("--require-until", type=float, default=0.0, help="wait for those files until this time (unix seconds)")
    e.add_argument("--config", default="{}", help="JSON settings over the deployed ones")
    e.add_argument("--conc", type=int, nargs="+")
    e.add_argument("--seconds", type=int)
    a = ap.parse_args(argv)
    remote_end.interrupt_on_sigterm()
    if a.cmd == "engine":
        engine(a.run, a.commit, json.loads(a.scores.read_text()), a.trace, a.telemetry, config=json.loads(a.config),
               conc=a.conc, seconds=a.seconds, require=a.require, require_until=a.require_until)
        return 0
    if a.cmd == "run":
        res = Child(a.child).run()
        print(json.dumps({k: res[k] for k in ("winner", "why", "tried")}, indent=1, default=str))
        return 0
    static(a.run, a.trace, a.telemetry, conc=a.conc, seconds=a.seconds, max_jobs=a.max_jobs, src=a.src)
    return 0


if __name__ == "__main__":
    sys.exit(main())
