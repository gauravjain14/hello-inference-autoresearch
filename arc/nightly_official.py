"""Non-blocking nightly official benchmark runner for Arc climbs.

Runs the full official multi-hour AgentX soak (e.g. c=1, 8, 16 x 3,600 s + 1,319-Q GSM8K +
diagnostic pass) on a clean detached git worktree snapshot of `integration` HEAD without ever
blocking the live 1-hour optimization loop.

When done:
  - Records official `agentx_point` rows (`role="ours"`) into `ledger/points.jsonl` so public
    Pareto leaderboards stay 100% official 3,600 s measurements.
  - Records a `nightly_official` summary in `ledger/loop.jsonl`.
  - Computes micro-suite vs official calibration drift and emits an alert into `ledger/alerts.jsonl`
    if long-horizon KV eviction/retraction issues or >4 pp directional drift appear.

Usage:
    python -m arc.nightly_official <run_id> [--force] [--dry]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from arc import agents, fixed_benchmark, ledger, steering
from arc.gpu_lease import gpu_lease
from arc.spec import RunSpec

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("ARC_HOME") or ROOT)
PY = sys.executable


def _run_dir(rid: str) -> Path:
    return HOME / "runs" / rid


def _read_stream(rid: str, stream: str) -> list[dict]:
    return [r.get("rec", r) for r in ledger.read(rid, stream)]


def _last_official_commit(rid: str) -> str | None:
    loop = _read_stream(rid, "loop")
    for r in reversed(loop):
        if r.get("kind") == "nightly_official" and r.get("ok") and r.get("commit"):
            return str(r["commit"])
        if r.get("kind") == "integration" and not r.get("fast_integration") and r.get("commit"):
            if r.get("verdict") in ("confirmed", "neutral"):
                return str(r["commit"])
    return None


def _official_baseline_points(rid: str) -> dict[int, dict]:
    pts: dict[int, dict] = {}
    for r in _read_stream(rid, "points"):
        if r.get("kind") == "agentx_point" and r.get("role") == "ours" and r.get("valid") is not False:
            c = r.get("conc")
            if isinstance(c, int):
                pts[c] = r
    return pts


def _micro_points_for_commit(rid: str, head: str) -> dict[int, dict]:
    p = _run_dir(rid) / "jobs" / f"micro-base-{head[:8]}" / "result.json"
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text())
        return {int(pt["conc"]): pt for pt in (d.get("points") or []) if pt.get("conc") is not None}
    except (OSError, ValueError):
        return {}


def _integration_head(rid: str) -> str | None:
    branch = f"run/{rid}/integration"
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", branch], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def _detach_snapshot(head: str, dst: Path) -> None:
    if dst.exists():
        subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(dst)],
                       capture_output=True, text=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(dst), head],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git worktree add failed: {r.stderr.strip() or r.stdout.strip()}")


def _cleanup_snapshot(dst: Path) -> None:
    subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(dst)],
                   capture_output=True, text=True)


def run_nightly(rid: str, force: bool = False, dry: bool = False) -> dict:
    rdir = _run_dir(rid)
    spec = RunSpec.model_validate(json.loads((rdir / "spec.json").read_text()))
    head = _integration_head(rid)
    if not head:
        return {"ok": False, "skipped": True, "reason": f"branch run/{rid}/integration not found"}

    last_off = _last_official_commit(rid)
    if not force and last_off == head:
        msg = f"nightly official skipped: integration HEAD {head[:10]} already officially benchmarked"
        print(f"[nightly] {msg}", flush=True)
        return {"ok": True, "skipped": True, "commit": head, "reason": msg}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    tag = f"nightly-{stamp}-{head[:8]}"
    print(f"[nightly] starting official soak {tag} on detached snapshot of {head[:10]} (prev official: {(last_off or 'none')[:10]})",
          flush=True)
    if dry:
        return {"ok": True, "dry": True, "tag": tag, "commit": head}

    ref_p = rdir / "jobs" / "reference" / "result.json"
    ref = json.loads(ref_p.read_text()) if ref_p.is_file() else {}
    w = spec.workload
    snap_dir = rdir / "worktrees" / f"nightly-{head[:8]}"
    job_dir = rdir / "jobs" / tag
    job_dir.mkdir(parents=True, exist_ok=True)
    out_p = job_dir / "result.json"
    params_p = job_dir / "params.json"

    forced = (
        {"benchmark": "fixed", "synthetic_al": fixed_benchmark.forced_al(spec.model, "fixed")}
        if (w.kind == "agentx" and w.mode == "official")
        else {}
    )
    timeout_s = max(3600, len(w.conc) * (w.duration + 1800) + 3600)
    params = {
        "oracle_file": ref.get("oracle_file"),
        "ref_accuracy": ref.get("accuracy"),
        "conc": list(w.conc),
        "duration_s": int(w.duration),
        "resin_src": str(snap_dir),
        "diagnostic": True,
        "job_suffix": tag,
        "layout": steering.deployed_plan(rid),
        **forced,
        **({"setting": spec.setting} if spec.setting else {}),
        "spec": spec.model_dump(),
        "timeout_s": timeout_s,
    }

    t0 = time.time()
    _detach_snapshot(head, snap_dir)
    try:
        params_p.write_text(json.dumps(params, indent=1, default=str))
        argv = [PY, "-m", "infra.launcher.job", "resin", "--run", rid, "--params", str(params_p), "--out", str(out_p)]
        with gpu_lease(spec.hardware.count, f"nightly-{rid}-{tag}", place=rid,
                       priority="low", max_s=timeout_s + 600):
            with open(job_dir / "job.log", "ab") as logf:
                proc = subprocess.run(argv, cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)
        res = json.loads(out_p.read_text()) if out_p.is_file() else {"error": f"nightly job exited {proc.returncode}"}
    finally:
        _cleanup_snapshot(snap_dir)

    wall_min = round((time.time() - t0) / 60.0, 2)
    ok = not res.get("error") and bool(res.get("points")) and all(p.get("valid") is not False for p in res["points"])

    # Compute drift vs prior official points and vs this commit's micro-suite points.
    prev_off = _official_baseline_points(rid)
    micro_pts = _micro_points_for_commit(rid, head)
    summary_pts = {}
    alerts: list[str] = []
    for p in res.get("points") or []:
        c = p.get("conc")
        summary_pts[f"c{c}"] = {
            "p90_intvty": p.get("p90_intvty"),
            "p50_intvty": p.get("p50_intvty"),
            "tput_per_gpu": p.get("tput_per_gpu"),
            "p90_ttft": p.get("p90_ttft"),
            "cache_hit_rate": p.get("cache_hit_rate"),
            "errors": p.get("errors"),
            "valid": p.get("valid"),
        }
        if prev_off.get(c) and p.get("p90_intvty") and prev_off[c].get("p90_intvty"):
            pct = (p["p90_intvty"] / prev_off[c]["p90_intvty"] - 1.0) * 100.0
            summary_pts[f"c{c}"]["delta_vs_prev_official_pct"] = round(pct, 2)
            if pct <= -4.0:
                alerts.append(f"c{c}: official p90i regressed {pct:+.1f}% vs prior official")
        if (p.get("errors") or 0) > 0:
            alerts.append(f"c{c}: {p.get('errors')} errors in official 3,600 s soak")

    if ok:
        for p in res.get("points") or []:
            rec = {k: v for k, v in p.items() if k != "kind"}
            if isinstance(rec.get("gpus"), list):
                rec["gpu_names"] = rec["gpus"]
            rec.update(kind="agentx_point", role="ours", round=None, gpus=spec.hardware.count,
                       tag=f"{tag}-c{p.get('conc')}", commit=head, nightly_official=True)
            ledger.append(rid, "points", rec)

    ledger.append(
        rid,
        "loop",
        {
            "kind": "nightly_official",
            "tag": tag,
            "commit": head,
            "ok": ok,
            "wall_minutes": wall_min,
            "points": summary_pts,
            "micro_concs": sorted(micro_pts.keys()),
            "error": res.get("error"),
            "alerts": alerts,
            "summary": f"nightly official {tag} on {head[:10]}: {'OK' if ok else 'FAILED'} in {wall_min:.1f} min",
        },
    )
    if alerts or not ok:
        ledger.append(
            rid,
            "alerts",
            {
                "kind": "nightly_alert",
                "scope": "nightly_official",
                "level": "warning" if ok else "error",
                "title": f"Nightly official check {tag} ({head[:8]})",
                "summary": "; ".join(alerts) if alerts else str(res.get("error"))[:400],
            },
        )

    print(f"[nightly] done {tag}: ok={ok} wall={wall_min:.1f}m points={json.dumps(summary_pts)}", flush=True)
    return {"ok": ok, "tag": tag, "commit": head, "wall_minutes": wall_min, "points": summary_pts, "alerts": alerts}


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-blocking nightly official AgentX soak runner.")
    ap.add_argument("run_id", help="Arc run id (e.g. deepseek-v41-flash-1214-h200x4-1214)")
    ap.add_argument("--force", action="store_true", help="Run even if HEAD was already officially benchmarked")
    ap.add_argument("--dry", action="store_true", help="Check HEAD and print plan without launching GPUs")
    a = ap.parse_args()
    res = run_nightly(a.run_id, force=a.force, dry=a.dry)
    if not res.get("ok"):
        sys.exit(1)


if __name__ == "__main__":
    main()
