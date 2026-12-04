"""On Modal, CPU only: a job's driver killed mid-run loses nothing (infra/launcher/detached.py). Three cases, each with the
`dry` job (infra/launcher/dry_app.py) through infra/launcher/job.py as every job runs:

  killed    the driver is killed outright (SIGKILL to its process group, as systemd-oomd did on 2026-12-03 16:46);
            Modal still runs the app; the volume shows the job's progress after the kill; a new driver (--attach)
            collects the whole result from Modal; the app is stopped afterwards
  volume    the same, and the new driver takes the result from the volume (as when Modal has dropped the call)
  stopped   SIGTERM to the driver (a stop that is asked for): the app is stopped and the result says interrupted
  session   a quality session (infra/bench/launch.py) whose launcher is killed: its lease's keeper, in its own systemd
            scope, holds the lease while the app runs; `attach` adopts it and collects; the keeper then releases it

    /home/gaurav/anaconda3/bin/python -m infra.launcher.detached_check [--seconds 120] [--only killed,volume,stopped]

The verdict is printed and written to runs/detached-check-<time>/detached_check.json; each case is its own run
(runs/detached-check-<time>-<case>/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from arc import remote_end  # noqa: E402
from infra.launcher import detached, job  # noqa: E402

PY = sys.executable
SPEC = {"model": "Qwen/Qwen3-0.6B", "hardware": {"gpu": "H200", "count": 1}}
DRY = "infra/launcher/dry_app.py"  # the file the killed case edits during its launch (and restores)
BIG_MB = 70  # over loadgen.collect's 60 MB cap, under which aiperf's ~85 MB server export was dropped (2026-12-03)


def _driver(rid: str, d: Path, attach: bool = False, env: dict | None = None) -> subprocess.Popen:
    log = open(d / "job.log", "a")
    return subprocess.Popen([PY, "-m", "infra.launcher.job", "dry", "--run", rid, "--params", str(d / "params.json"),
                             "--out", str(d / "result.json"), *(["--attach"] if attach else [])], cwd=ROOT,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, **(env or {})})


def _until(what, limit_s: float, every_s: float = 2.0):
    t = time.time()
    while time.time() - t < limit_s:
        got = what()
        if got:
            return got
        time.sleep(every_s)
    return None


def _progress(call_id: str) -> dict | None:
    raw = detached._read(detached._volume(), f"calls/{call_id}/progress.json")
    return json.loads(raw) if raw else None


def _why_no_call(record: Path, d: Path, p: subprocess.Popen) -> dict:
    """What a driver that recorded no call left: its record's events, its exit code, and its result's error."""
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    return {"record": [e.get("event") for e in detached._events(record)], "driver_rc": p.poll(),
            "error": str(res.get("error"))[:300] if res else "no result written"}


def case(rid: str, name: str, seconds: int) -> dict:
    rid = f"{rid}-{name}"  # each case its own run: its own record, result and files
    d = ROOT / "runs" / rid / "jobs" / "dry"
    d.mkdir(parents=True, exist_ok=True)
    (d / "params.json").write_text(json.dumps({"spec": SPEC, "seconds": seconds, "step_s": 10, "big_mb": BIG_MB,
                                               "timeout_s": seconds + 600}))
    record = remote_end.record_of(d / "result.json")
    out: dict = {"case": name, "run": rid, "checks": []}

    def check(what: str, ok: bool, saw) -> None:
        out["checks"].append({"check": what, "ok": bool(ok), "saw": saw})

    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    committed = hashlib.sha256(subprocess.run(["git", "-C", str(ROOT), "show", f"{head}:{DRY}"], capture_output=True)
                               .stdout).hexdigest()
    p = _driver(rid, d)
    if name == "killed":  # the tree is edited while the job uploads its code: it must run the commit's code all the same
        _until(lambda: any(e.get("event") == "starting" for e in detached._events(record)), 120, 0.05)
        with open(ROOT / DRY, "a") as fh:
            fh.write("\n# edited during the launch by detached_check (restored after)\n")
    call = _until(lambda: detached.last_call(record)[0] or p.poll() is not None and "exited", 300)  # live while it runs
    if name == "killed":
        subprocess.run(["git", "-C", str(ROOT), "checkout", "--", DRY], check=True)
    call = call if isinstance(call, dict) else None
    check("the driver started the app detached and recorded its call", call,
          call or _why_no_call(record, d, p))
    if not call:
        p.kill()
        return out
    time.sleep(25)  # the job is mid-run: a point or two in
    sig = signal.SIGTERM if name == "stopped" else signal.SIGKILL
    os.killpg(p.pid, sig)
    p.wait(120)
    t_kill = time.time()
    check(f"the driver ended by {sig.name}", p.returncode is not None, p.returncode)
    if name == "stopped":
        res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
        check("the result says interrupted", res.get("interrupted") is True, res.get("error"))
        check("the record says the app was stopped", detached.last_call(record)[1] == "stopped", detached.last_call(record)[1])
        gone = _until(lambda: remote_end.by_id(call["app_id"]) in ("known", "unknown"), 180, 10)
        check("Modal shows no container of the app", gone, remote_end.by_id(call["app_id"]))
        return out
    alive = remote_end.by_id(call["app_id"])
    check("Modal still runs the app after the driver was killed", alive == "running", alive)
    seen = _until(lambda: (_progress(call["call_id"]) or {}).get("progress_t", 0) > t_kill and _progress(call["call_id"]),
                  120, 5)
    check("the volume shows the job's progress after the kill", seen,
          {k: (seen or {}).get(k) for k in ("elapsed_s",)} | {"points": len((seen or {}).get("points") or [])})
    q = _driver(rid, d, attach=True, env={"ARC_COLLECT_FROM": "volume"} if name == "volume" else None)
    q.wait(seconds + 900)
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    want = seconds // 10
    check("the new driver collected the whole result", q.returncode == 0 and len(res.get("points") or []) == want,
          {"rc": q.returncode, "points": len(res.get("points") or []), "want": want, "error": res.get("error")})
    check(f"it came {'from the volume' if name == 'volume' else 'from Modal'}",
          res.get("collected") == ("volume" if name == "volume" else "returned"), res.get("collected"))
    files = sorted((job.HOME / "runs" / rid / "artifacts" / "dry").glob("step-*.txt"))  # a run's files: its home
    check("the job's files came home", len(files) == want, len(files))
    check("the record says it was collected", detached.last_call(record)[1] == "collected", detached.last_call(record)[1])
    code = res.get("code") or {}
    check("the job ran the snapshot of the commit, not the live tree (its record says which)",
          (code.get("code") or {}).get("commit") == head and not (code.get("code") or {}).get("dirty")
          and res.get("code_sha256") == committed,
          {"commit": (code.get("code") or {}).get("commit"), "head": head, "ran_sha256": res.get("code_sha256"),
           "committed_sha256": committed})
    big = job.HOME / "runs" / rid / "artifacts" / "dry" / "big.bin"
    check(f"every file came home, checked: the {BIG_MB} MB one too (over the old 60 MB cap)",
          res.get("files_complete") is True and big.exists() and big.stat().st_size == BIG_MB << 20,
          {"files_complete": res.get("files_complete"), "pulled": res.get("files_pulled"),
           "big_bytes": big.stat().st_size if big.exists() else None})
    gone = _until(lambda: remote_end.by_id(call["app_id"]) in ("known", "unknown"), 180, 10)
    check("the app is stopped afterwards", gone, remote_end.by_id(call["app_id"]))
    return out





def session_case(rid: str, seconds: int) -> dict:
    """A quality session (infra/bench/launch.py) whose launcher is killed: its lease's keeper, in its own systemd scope,
    outlives it and holds the lease while the app runs; `attach` adopts that lease and collects; the keeper then
    releases it once Modal shows the app ended."""
    from arc import gpu_lease
    rid = f"{rid}-session"
    out = ROOT / "runs" / rid
    out.mkdir(parents=True, exist_ok=True)
    tag, app = "dry-session", f"arc-{rid}"[:63]
    record, label = out / f"{tag}.apps.jsonl", f"lane-bench-{tag}"
    res: dict = {"case": "session", "run": rid, "checks": []}

    def check(what: str, ok, saw) -> None:
        res["checks"].append({"check": what, "ok": bool(ok), "saw": saw})

    def driver(attach: bool) -> subprocess.Popen:  # the launcher's own command line: it runs from a snapshot
        return subprocess.Popen([PY, "-m", "infra.bench.launch", "attach" if attach else "dry-session", tag], cwd=ROOT,
                                stdout=open(out / "launch.log", "a"), stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, "ARC_JOB_APP": app, "ARC_JOB_TIMEOUT": "900", "ARC_BENCH_OUT": str(out),
                                     "ARC_DRY_SECONDS": str(seconds)})
    p = driver(False)
    call = _until(lambda: detached.last_call(record)[0], 300)
    check("the session started its app detached and recorded its call", call, call)
    if not call:
        p.kill()
        return res
    time.sleep(25)
    os.killpg(p.pid, signal.SIGKILL)
    p.wait(60)
    lease = (gpu_lease.held(label) or [{}])[0]
    unit = f"arc-keeper-{lease.get('id')}.scope"
    up = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True).stdout.strip()
    check("after the kill the lease is still held, by its keeper in its own scope", lease and up == "active",
          {"lease": lease, "unit": unit, "state": up})
    check("Modal still runs the app", remote_end.by_id(call["app_id"]) == "running", remote_end.by_id(call["app_id"]))
    q = driver(True)
    q.wait(seconds + 900)
    rec = json.loads((out / f"{tag}.json").read_text())
    got = rec.get("result") or {}
    check("attach adopted the kept lease and collected the whole result",
          q.returncode == 0 and len(got.get("points") or []) == seconds // 10 and gpu_lease.held(label)[:1] in ([], [lease]),
          {"rc": q.returncode, "points": len(got.get("points") or []), "collected": got.get("collected")})
    gone = _until(lambda: not gpu_lease.held(label), 300, 5)
    check("the keeper released the lease once Modal showed the app ended", gone, gpu_lease.held(label))
    left = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True).stdout.strip()
    check("and its scope is gone", left != "active", left)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--only", default="killed,volume,stopped,session")
    a = ap.parse_args()
    rid = f"detached-check-{time.strftime('%m%d-%H%M%S')}"
    cases = [session_case(rid, a.seconds) if name == "session" else case(rid, name, a.seconds)
             for name in a.only.split(",")]
    ok = all(c["ok"] for x in cases for c in x["checks"]) and all(x["checks"] for x in cases)
    verdict = {"pass": ok, "run": rid, "cases": cases}
    f = ROOT / "runs" / rid / "detached_check.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(verdict, indent=1, default=str))
    print(json.dumps(verdict, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
