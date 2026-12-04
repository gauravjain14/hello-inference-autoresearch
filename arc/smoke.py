"""The GPU smoke jobs' pass rules as code (docs/gpu_smoke.md, where each check is stated). Read-only: a run's ledger,
its spec and report, the GPU lease log, and a test job's result. Every check fails closed: one it can't evaluate (a
missing record, an unreadable file, an error) fails, with what it saw.

    from arc import smoke
    smoke.product(rid, expected_spec)                 # P0-P6, for a run of `gpu_smoke.py product`
    smoke.engine_tests(result, files, baseline)       # E0-E5, for a `gpu_smoke.py engine-tests` result
"""
from __future__ import annotations

import json
import math
import re

from arc import ledger, signing, spend
from arc.gpu_lease import LOG as LEASE_LOG
from arc.spec import RunSpec

GATE_VERDICTS = ("confirmed", "neutral", "rejected")  # "failed" means the gate measured nothing
CLEAN_ENDS = ("max_rounds", "at_floor", "no_open_levers")
BAD_ENDS = ("run_failed", "run_stopped", "run_refused", "run_budget", "run_timeline")
LOOKS = 2  # lane P's guard: clear looks in a row before a job counts as ended (arc/remote_end.py)
SPEC_KEYS = ("model", "hardware", "workload", "max_rounds", "dry_run")  # plus lanes.agents


def _check(name: str, what: str, fn) -> dict:
    try:
        ok, saw = fn()
    except Exception as e:  # noqa: BLE001 - a check that can't be evaluated fails
        ok, saw = False, f"could not check: {type(e).__name__}: {e}"
    return {"check": name, "what": what, "ok": bool(ok), "saw": str(saw)[:1500]}


def _verdict(checks: list[dict], **info) -> dict:
    return {"pass": bool(checks) and all(c["ok"] for c in checks), "checks": checks, **info}


def _pos(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _on(names, gpu: str, count: int | None = None) -> bool:
    """Every name is the run's GPU type (nvidia-smi's names, e.g. "NVIDIA H200"), and there are `count` of them."""
    return (isinstance(names, list) and bool(names) and all(gpu in str(n) for n in names)
            and (count is None or len(names) == count))


class _Streams(dict):
    def __init__(self, rid: str):
        super().__init__()
        self.rid = rid

    def __missing__(self, stream: str) -> list[dict]:
        return ledger.read(self.rid, stream)  # not cached: a stream that raises raises for each check that reads it


def _job_done(jobs: list[dict], tag: str) -> dict | None:
    done = [r for r in jobs if r.get("kind") == "job_done" and r.get("tag") == tag]
    return done[-1] if done else None


def _real_job(job: dict | None) -> tuple[bool, str]:
    if job is None:
        return False, "no job_done record"
    ok = job.get("rc") == 0 and bool(job.get("app_id")) and not job.get("mock") and not job.get("error")
    return ok, (f"job_done rc {job.get('rc')}, app_id {job.get('app_id')}, mock {job.get('mock')}, "
                f"error {job.get('error')}")


# ---- the product run (P0-P6) ---------------------------------------------------------------------------------------
def product(rid: str, expected: dict) -> dict:
    """The verdict on a `gpu_smoke.py product` run: {"pass", "checks": [{check, what, ok, saw}]}."""
    want = RunSpec.model_validate(expected).model_dump()
    try:
        stored = json.loads((ledger.ROOT / "runs" / rid / "spec.json").read_text())
    except (OSError, ValueError) as e:
        stored = {"hardware": {}, "error": f"spec.json: {type(e).__name__}: {e}"}
    gpu, count = stored["hardware"].get("gpu") or "", stored["hardware"].get("count")
    read = _Streams(rid)  # read when a check first needs a stream: one that can't be read fails those checks only

    def p0():
        diff = [k for k in SPEC_KEYS if stored.get(k) != want.get(k)]
        if (stored.get("lanes") or {}).get("agents") != want["lanes"]["agents"]:
            diff.append("lanes.agents")
        kinds = [(r.get("kind"), r.get("default")) for r in read["control"]]
        first_start = next((i for i, (k, _) in enumerate(kinds) if k == "orchestrator_start"), len(kinds))
        created = kinds[:1] == [("run_created", None)]
        api = ("priority_set", True) in kinds[:first_start]
        return (not diff and created and api,
                f"spec differs in {diff or 'nothing'}; run_created first: {created}; /v1/runs' default priority_set "
                f"before the orchestrator started: {api}")

    def p1():
        done = [r for r in read["phases"] if r.get("kind") == "phase_done" and r.get("phase") == "engine"]
        if not done:
            return False, "no phase_done for engine"
        res = done[-1].get("result") or {}
        job_ok, job_saw = _real_job(_job_done(read["jobs"], "engine"))
        pts = [p for p in read["points"] if p.get("role") == "ours" and p.get("round") == 0]
        pts_ok = bool(pts) and all(_on(p.get("gpu_names"), gpu) and _pos(p.get("p90_intvty")) for p in pts)
        dry = stored.get("dry_run") or any(r.get("dry") for r in read["control"]
                                           if r.get("kind") == "orchestrator_start")
        return (_on(res.get("gpus"), gpu, count) and job_ok and pts_ok and not dry,
                f"engine gpus {res.get('gpus')}; {job_saw}; {len(pts)} round-0 points "
                f"{[(p.get('conc'), p.get('p90_intvty'), p.get('gpu_names')) for p in pts][:4]}; dry {bool(dry)}")

    def gate_ok(v: dict) -> tuple[bool, str]:
        fid = v.get("fidelity") or {}
        kl = fid.get("kl_k3_mean")
        if not _finite(kl):
            kl = (((fid.get("practical") or {}).get("short")) or {}).get("kl_topk_mean")
        delta = (v.get("perf") or {}).get("delta_pct")
        pts = v.get("points") or []
        pts_ok = bool(pts) and all(_pos(p.get("p90_intvty")) and _pos(p.get("p90_ttft"))
                                   and _on(p.get("gpu_names"), gpu) for p in pts)
        job_ok, job_saw = _real_job(_job_done(read["jobs"], str(v.get("request"))))
        sig = signing.verify(v)
        ok = sig and v.get("verdict") in GATE_VERDICTS and _finite(kl) and _finite(delta) and pts_ok and job_ok
        shown = [tuple(p.get(k) for k in ("conc", "p90_intvty", "p90_ttft", "gpu_names")) for p in pts][:4]
        return ok, (f"{v.get('request')}: verdict {v.get('verdict')}, signed {sig}, KL {kl}, perf delta {delta}%, "
                    f"points (conc, p90_intvty, p90_ttft, gpu_names) {shown}; {job_saw}")

    def p2():
        vs = [r for r in read["gate"] if r.get("kind") == "gate_verdict"]
        seen = [gate_ok(v) for v in vs]
        return any(ok for ok, _ in seen), "; ".join(s for _, s in seen) or "no gate_verdict record"

    def p3():
        rep = [r for r in read["phases"] if r.get("kind") == "phase_done" and r.get("phase") == "report"]
        path = ledger.ROOT / "runs" / rid / "report.md"
        named = bool(rep) and (rep[-1].get("result") or {}).get("report") == f"runs/{rid}/report.md"
        text = path.read_text() if path.exists() else ""
        dry = "**Dry run.**" in text
        return (bool(text.strip()) and named and not dry and "Spend: $" in text,
                f"report.md {len(text)} chars; named by the report phase: {named}; dry banner: {dry}; "
                f"spend line: {'Spend: $' in text}")

    def p4():
        rep = [r for r in read["phases"] if r.get("kind") == "phase_done" and r.get("phase") == "report"]
        usd = (rep[-1].get("result") or {}).get("spend_usd") if rep else None
        leases = spend.lease_rows(f"run-{rid}-")
        gpu_h = sum(v["gpus"] * (v["end"] - v["start"]) / 3600 for v in leases if v["start"] and v["end"])
        held = [v["label"] for v in leases if v["active"] or v["lost"]]
        return (_pos(usd) and usd <= stored["budget_usd"] and bool(leases) and gpu_h > 0 and not held,
                f"report spend ${usd} of ${stored['budget_usd']}; {len(leases)} lease(s), {gpu_h:.3f} GPU-hours; "
                f"active or lost: {held or 'none'}")

    def p5():
        return leases_after_confirmed_end(rid, read["jobs"])

    def p6():
        ctl = [r.get("kind") for r in read["control"]]
        last = max([i for i, k in enumerate(ctl) if k == "orchestrator_start"] or [-1])
        after = ctl[last + 1:]
        bad = [k for k in after if k in BAD_ENDS]
        stops = [r for r in read["loop"] if r.get("kind") == "stop"]
        verdict = stops[-1].get("verdict") if stops else None
        rounds = [r.get("round") for r in read["loop"] if r.get("kind") == "round_done"]
        chains = ledger.verify(rid)
        broken = [s for s, v in chains.items() if not v["ok"]]
        return ("run_done" in after and not bad and verdict in CLEAN_ENDS and len(rounds) == 1 and not broken,
                f"after the last orchestrator_start: run_done {'run_done' in after}, bad ends {bad or 'none'}; "
                f"loop stop verdict {verdict}; rounds done {rounds}; broken ledger streams {broken or 'none'}")

    checks = [_check(n, w, f) for n, w, f in (
        ("P0", "launched through POST /v1/runs with the smoke's spec", p0),
        ("P1", "the engine phase ran on the real GPU", p1),
        ("P2", "at least one gate verdict with real numbers", p2),
        ("P3", "the report was written", p3),
        ("P4", "spend was recorded", p4),
        ("P5", "every GPU lease was released only after Modal confirmed the app stopped", p5),
        ("P6", "the run ended by its own rule, with an intact ledger", p6))]
    gates = [{k: v.get(k) for k in ("request", "verdict", "reason")} for v in read["gate"]
             if v.get("kind") == "gate_verdict"]
    return _verdict(checks, run=rid, gates=gates)


def _lease_lines() -> list[dict]:
    if not LEASE_LOG.exists():
        return []
    out = []
    for ln in LEASE_LOG.read_text().splitlines():
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def leases_after_confirmed_end(rid: str, jobs: list[dict]) -> tuple[bool, str]:
    """P5: every lease labelled run-<rid>-<tag> has a release line, and before it a `job_end_confirmed` (lane P's
    guard) for that tag's app: Modal's own looks, at least LOOKS of them, not a person's word, at or after the app's
    job_start."""
    prefix = f"run-{rid}-"
    leases: dict[str, dict] = {}
    for r in _lease_lines():
        if r.get("op") == "acquire" and str(r.get("label", "")).startswith(prefix):
            leases.setdefault(r["id"], {"label": r["label"], "release": None})
        elif r.get("op") == "release" and r.get("id") in leases:
            leases[r["id"]]["release"] = spend._ts(r.get("t"))
    if not leases:
        return False, f"no GPU lease labelled {prefix}*"
    confirms = [r for r in jobs if r.get("kind") == "job_end_confirmed"]
    if not confirms:
        return False, ("no job_end_confirmed record at all: the product under test does not confirm with Modal that a "
                       "job's app stopped before it frees the GPU (lane P's guard, arc/remote_end.py)")
    bad = []
    for lid, lease in leases.items():
        tag = lease["label"][len(prefix):]
        end = lease["release"]
        if end is None:
            bad.append(f"{lease['label']} ({lid}): no release line")
            continue
        starts = [r for r in jobs if r.get("kind") == "job_start" and r.get("tag") == tag
                  and (spend._ts(r.get("t")) or 0) <= end]
        if not starts:
            bad.append(f"{lease['label']} ({lid}): no job_start for tag {tag} before the release")
            continue
        app, t0 = starts[-1].get("app"), spend._ts(starts[-1].get("t")) or 0
        ok = [c for c in confirms if c.get("app") == app and t0 <= (spend._ts(c.get("t")) or -1) <= end
              and c.get("modal_gone") is True and not c.get("confirmed_from_this_computer")
              and len(c.get("looks") or []) >= LOOKS]
        if not ok:
            bad.append(f"{lease['label']} ({lid}): no job_end_confirmed for {app} from Modal's own looks between its "
                       f"job_start and the release")
    return not bad, (f"{len(leases)} lease(s); " + ("; ".join(bad) if bad else
                                                    "each released after Modal confirmed its app stopped"))


# ---- the engine's CUDA tests (E0-E5) -------------------------------------------------------------------------------
_SKIP = re.compile(r"^SKIPPED \[(\d+)\] (.+?\.py)(?::\d+)?:")


def per_file(results: list[str]) -> dict[str, dict[str, int]]:
    """pytest -rA result lines, counted per test file: {file: {passed, skipped, failed, error}}."""
    out: dict[str, dict[str, int]] = {}

    def add(f: str, k: str, n: int = 1) -> None:
        out.setdefault(f, {"passed": 0, "skipped": 0, "failed": 0, "error": 0})[k] += n
    for ln in results:
        m = _SKIP.match(ln)
        if m:
            add(m.group(2), "skipped", int(m.group(1)))
            continue
        word, _, rest = ln.partition(" ")
        k = {"PASSED": "passed", "FAILED": "failed", "ERROR": "error"}.get(word)
        if k:
            add(rest.split("::")[0].split(" ")[0], k)
    return out


def engine_tests(res: dict, files: list[str], baseline: dict | None, gpu: str = "H200") -> dict:
    """The verdict on a `gpu_smoke.py engine-tests` result (infra/launcher/resin_gpu_tests.py's, plus the tested
    commit, its clean flag, the lease id and lane P's confirmation)."""
    results = [str(x) for x in res.get("results") or []]
    counts = per_file(results)

    def e0():
        sha = str(res.get("src_commit") or "")
        return (bool(re.fullmatch(r"[0-9a-f]{40}", sha)) and res.get("src_clean") is True,
                f"commit {sha or None}; engine/resin clean: {res.get('src_clean')}")

    def e1():
        names = str(res.get("gpu") or "").splitlines()
        return names == [f"NVIDIA {gpu}"], f"nvidia-smi: {names}"

    def e2():
        last = " ".join(res.get("last") or [])
        bad = [ln for ln in results if ln.startswith(("FAILED", "ERROR"))]
        summary = bool(re.search(r"\b\d+ passed\b", last)) and not re.search(r"\b(failed|errors?)\b", last)
        return (res.get("rc") == 0 and not bad and summary,
                f"rc {res.get('rc')}; last line {last!r}; failed/error lines: {bad[:8] or 'none'}")

    def e3():
        missing = [f for f in files if sum((counts.get(f) or {}).get(k, 0) for k in ("passed", "skipped")) < 1]
        return bool(files) and not missing, f"{len(files)} files; with no result: {missing or 'none'}"

    def e4():
        passed = sum(c["passed"] for c in counts.values())
        if baseline is None:
            return passed >= 1, f"{passed} passed; no baseline yet (infra/launcher/gpu_smoke_baseline.json)"
        fewer = {f: (counts.get(f) or {}).get("passed", 0) for f, n in (baseline.get("passed") or {}).items()
                 if (counts.get(f) or {}).get("passed", 0) < n}
        return (passed >= 1 and not fewer,
                f"{passed} passed; files below the baseline's passed count: {fewer or 'none'}")

    def e5():
        end = res.get("job_end")
        if not end:
            return False, "no confirmation that the app stopped: lane P's guard is not wired into this job"
        looks = end.get("looks") or []
        confirmed_at = spend._ts(looks[-1].get("at")) if looks else None
        released = next((spend._ts(r.get("t")) for r in _lease_lines()
                         if r.get("op") == "release" and r.get("id") == res.get("lease_id")), None)
        ok = (end.get("modal_gone") is True and not end.get("confirmed_from_this_computer") and len(looks) >= LOOKS
              and confirmed_at is not None and released is not None and released >= confirmed_at)
        return ok, (f"modal_gone {end.get('modal_gone')}, {len(looks)} looks, by a person: "
                    f"{end.get('confirmed_from_this_computer')}; confirmed {confirmed_at}, lease released {released}")

    checks = [_check(n, w, f) for n, w, f in (
        ("E0", "the tested code is named", e0),
        ("E1", "it ran on the real GPU", e1),
        ("E2", "nothing failed", e2),
        ("E3", "every file ran", e3),
        ("E4", "not vacuous", e4),
        ("E5", "the GPU lease was released only after Modal confirmed the app stopped", e5))]
    return _verdict(checks, per_file=counts)
