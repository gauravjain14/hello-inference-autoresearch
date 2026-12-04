"""The GPU smoke jobs (docs/gpu_smoke.md): the product end to end on 1x H200, and the engine's CUDA tests on 1x H200.
Each ends in PASS (exit 0) or FAIL (exit 1) under the rules in arc/smoke.py, and writes its verdict, with every check
and what it saw, to state/gpu_smoke/<label>-<time>.json in the canonical checkout (ARC_HOME).

    /home/gaurav/anaconda3/bin/python -m infra.launcher.gpu_smoke product --label nightly-product
    /home/gaurav/anaconda3/bin/python -m infra.launcher.gpu_smoke engine-tests --label nightly-engine [--src WORKTREE]
    /home/gaurav/anaconda3/bin/python -m infra.launcher.gpu_smoke check <run id>     # the product rule again, later

`product` sends the settings' spec (infra/launcher/gpu_smoke.json) to the running launcher's POST /v1/runs, waits for
the run to end, and checks it. It never stops the run or signals a job: the spec's max_rounds ends it. Before it
creates anything, it refuses when the product under test can't pass: a launcher whose RunSpec has no max_rounds, or a
checkout without lane P's GPU guard (arc/remote_end.py). There is no override.
`engine-tests` runs every file the settings' globs match in <src>/engine/resin through
infra/launcher/resin_gpu_tests.py (the product image, a GPU lease) and checks the result.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # this checkout: settings and the engine-tests baseline
sys.path.insert(0, str(ROOT))

from arc import ledger, smoke, spend  # noqa: E402

SETTINGS = ROOT / "infra" / "launcher" / "gpu_smoke.json"
TERMINAL = ("done", "failed", "refused", "stopped", "over_budget", "timeline")  # arc.runs._status


def log(msg: str) -> None:
    print(f"[gpu_smoke {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _http(method: str, url: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def git_state(path: Path, *sub: str) -> dict:
    """The checkout's commit, and whether `sub` (or the whole tree) has no uncommitted change."""
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    st = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--", *sub], capture_output=True, text=True)
    return {"commit": head.stdout.strip() or None,
            "clean": head.returncode == 0 and st.returncode == 0 and not st.stdout.strip(),
            "changed": st.stdout.splitlines()[:20]}


def write(label: str, verdict: dict) -> Path:
    out = ledger.ROOT / "state" / "gpu_smoke" / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=1, default=str))
    return out


def show(verdict: dict, out: Path) -> int:
    for c in verdict["checks"]:
        log(f"{c['check']} {'ok  ' if c['ok'] else 'FAIL'} {c['what']}: {c['saw'][:400]}")
    log(f"{'PASS' if verdict['pass'] else 'FAIL'}: {out}")
    return 0 if verdict["pass"] else 1


# ---- the product -----------------------------------------------------------------------------------------------------
def product_refusals(url: str, home: Path) -> list[str]:
    """Why the product under test can't pass this smoke (nothing is created when there is any reason)."""
    why = []
    try:
        props = _http("GET", f"{url}/openapi.json")["components"]["schemas"]["RunSpec"]["properties"]
        if "max_rounds" not in props:
            why.append(f"the launcher at {url} has no max_rounds in its RunSpec: the run would not stop after one "
                       "round (merge it, then restart the launcher)")
    except (OSError, ValueError, KeyError) as e:
        why.append(f"the launcher at {url} did not answer with its OpenAPI: {type(e).__name__}: {e}")
    guard = home / "arc" / "remote_end.py"
    if not (guard.exists() and "def confirm(" in guard.read_text()):
        why.append(f"{home} has no GPU guard (arc/remote_end.py, lane P): no GPU job's app is confirmed stopped "
                   "before its lease is released, so check P5 cannot pass")
    return why


def wait_for_end(url: str, rid: str, wait_s: float, poll_s: float) -> dict | None:
    """The run's summary once it has ended and its orchestrator is gone; None if `wait_s` passed first (the run is
    left alone)."""
    t_end, last = time.time() + wait_s, None
    while time.time() < t_end:
        try:
            s = _http("GET", f"{url}/v1/runs/{rid}")
        except (OSError, ValueError) as e:  # a launcher restart: keep asking
            log(f"{rid}: launcher did not answer ({type(e).__name__}); asking again")
            s = None
        if s is not None:
            now = (s.get("status"), s.get("phase"))
            if now != last:
                log(f"{rid}: {now[0]} at {now[1]}: {str(s.get('headline') or '')[:200]}")
                last = now
            if s.get("status") in TERMINAL and not s.get("pid_alive"):
                return s
        time.sleep(poll_s)
    return None


def product(settings: dict, label: str, url: str | None = None) -> dict:
    cfg = settings["product"]
    url = (url or cfg["launcher"]).rstrip("/")
    home = ledger.ROOT
    started = time.time()
    base = {"kind": "product", "label": label, "launcher": url, "home": str(home), "spec": cfg["spec"],
            "product_code": git_state(home, "arc", "infra", "web", "engine"), "started": started}
    why = product_refusals(url, home)
    if why:
        return {**base, "pass": False, "refused": why,
                "checks": [{"check": "preflight", "what": "the product under test can pass", "ok": False,
                            "saw": "; ".join(why)}]}
    try:
        rid = _http("POST", f"{url}/v1/runs", cfg["spec"])["id"]
    except (OSError, ValueError, KeyError) as e:
        body = e.read().decode(errors="replace")[:1000] if isinstance(e, urllib.error.HTTPError) else ""
        return {**base, "pass": False, "checks": [{"check": "create", "what": "POST /v1/runs created the run",
                                                   "ok": False, "saw": f"{type(e).__name__}: {e} {body}"}]}
    log(f"created {rid} through POST {url}/v1/runs")
    stored = json.loads((home / "runs" / rid / "spec.json").read_text())
    if (stored.get("max_rounds"), stored.get("dry_run")) != (cfg["spec"].get("max_rounds"),
                                                              cfg["spec"].get("dry_run", False)):
        log(f"{rid}: spec.json has max_rounds {stored.get('max_rounds')}, dry_run {stored.get('dry_run')}: asking the "
            "run to stop before its GPU phases")
        _http("POST", f"{url}/v1/runs/{rid}/stop")
    end = wait_for_end(url, rid, cfg["wait_h"] * 3600, cfg["poll_s"])
    if end is None:
        v = {"pass": False, "checks": [{"check": "ended", "what": "the run ended within wait_h", "ok": False,
                                        "saw": f"still running after {cfg['wait_h']} h; left alone"}]}
    else:
        v = smoke.product(rid, cfg["spec"])
    return {**base, **v, "run": rid, "ended": time.time(), "minutes": round((time.time() - started) / 60, 1),
            "status": (end or {}).get("status"),  # billing lags about an hour: `check <run id>` later adds it
            "spend": spend.run_spend(rid, stored["hardware"]["gpu"], stored["budget_usd"], dry=stored["dry_run"],
                                     refresh=False)}


def check(settings: dict, rid: str) -> dict:
    stored = json.loads((ledger.ROOT / "runs" / rid / "spec.json").read_text())
    v = smoke.product(rid, settings["product"]["spec"])
    return {"kind": "product-check", "run": rid, **v,
            "spend": spend.run_spend(rid, stored["hardware"]["gpu"], stored["budget_usd"], dry=stored["dry_run"])}


# ---- the engine's CUDA tests -----------------------------------------------------------------------------------------
def select(src: Path, globs: list[str]) -> list[str]:
    """The test files the globs match under <src>/engine/resin, relative to it, sorted."""
    resin = src / "engine" / "resin"
    return sorted({str(p.relative_to(resin)) for g in globs for p in resin.glob(g) if p.is_file()})


def engine_tests(settings: dict, label: str, src: Path, write_baseline: bool = False) -> dict:
    from infra.launcher import resin_gpu_tests

    cfg = settings["engine_tests"]
    src = src.resolve()
    files = select(src, cfg["globs"])
    code = git_state(src, "engine/resin")
    log(f"{len(files)} test files at {code['commit']} (engine/resin clean: {code['clean']}); 1x {cfg['gpu']}")
    started = time.time()
    try:
        res = resin_gpu_tests.run(files, label, cfg["gpu"], int(cfg["timeout_s"]), src,
                                  file_s=int(cfg["file_timeout_s"]))
    except Exception as e:  # noqa: BLE001 - e.g. the function's timeout after a hung test: still a verdict, failing
        res = {"rc": None, "error": f"{type(e).__name__}: {e}"[:2000]}
    res.update(src_commit=code["commit"], src_clean=code["clean"])
    bpath = ROOT / cfg["baseline"]
    baseline = json.loads(bpath.read_text()) if bpath.exists() else None
    v = smoke.engine_tests(res, files, baseline, cfg["gpu"])
    out = {"kind": "engine-tests", "label": label, "src": str(src), "files": files, **v, "result": res,
           "minutes": round((time.time() - started) / 60, 1)}
    if write_baseline:
        out["baseline_written"] = save_baseline(bpath, v, code["commit"], label)
    return out


def save_baseline(path: Path, verdict: dict, commit: str | None, label: str) -> str:
    """Per-file passed counts from a result whose E0-E3 hold; never overwrites a baseline (an older one is renamed)."""
    held = {c["check"]: c["ok"] for c in verdict["checks"]}
    if not all(held.get(k) for k in ("E0", "E1", "E2", "E3")):
        return "refused: a baseline is written only from a result whose E0-E3 hold"
    if path.exists():
        path.rename(path.with_name(f"{path.stem}.{time.strftime('%Y%m%d-%H%M%S')}.json"))
    path.write_text(json.dumps({"from": label, "commit": commit, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                "passed": {f: c["passed"] for f, c in sorted(verdict["per_file"].items())}},
                               indent=1) + "\n")
    return str(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--settings", type=Path, default=SETTINGS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("product", help="the product end to end through POST /v1/runs")
    p.add_argument("--label", default="gpu-smoke-product")
    p.add_argument("--url", default=None, help="the launcher (default: the settings')")
    e = sub.add_parser("engine-tests", help="the engine's CUDA test files on 1x H200")
    e.add_argument("--label", default="gpu-smoke-engine-tests", help="the GPU lease label (the app is arc-<label>)")
    e.add_argument("--src", type=Path, default=ledger.ROOT, help="the checkout whose engine/resin is tested")
    e.add_argument("--write-baseline", action="store_true", help="record per-file passed counts (from E0-E3 held)")
    c = sub.add_parser("check", help="apply the product rule to an existing run")
    c.add_argument("run")
    a = ap.parse_args(argv)
    settings = json.loads(a.settings.read_text())
    if a.cmd == "product":
        v = product(settings, a.label, a.url)
        label = a.label
    elif a.cmd == "engine-tests":
        v = engine_tests(settings, a.label, a.src, a.write_baseline)
        label = a.label
    else:
        v = check(settings, a.run)
        label = f"check-{a.run}"
    return show(v, write(label, v))


if __name__ == "__main__":
    sys.exit(main())
