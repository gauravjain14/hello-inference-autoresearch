"""Live compiled targets API backing `GET /app/targets` and `/home` live telemetry.

Discovers every leaf target under `targets/<model>/<gpu>x<count>/<regime>/target.json`,
validates its target-local `policy.py` (when present), lists its self-contained files,
and enriches each target with live verified H200 telemetry from `runs/`.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _run_target_policy(target_dir: Path) -> dict[str, Any]:
    policy_file = target_dir / "policy.py"
    if not policy_file.exists():
        return {"present": False, "valid": True, "errors": [], "params": {}}
    try:
        mod_name = f"_arc_target_policy_{abs(hash(str(policy_file)))}"
        spec = importlib.util.spec_from_file_location(mod_name, str(policy_file))
        if spec is None or spec.loader is None:
            return {"present": True, "valid": False, "errors": ["failed to load policy spec"], "params": {}}
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        policy = getattr(mod, "DEFAULT_POLICY", None)
        if policy is None:
            return {"present": True, "valid": False, "errors": ["DEFAULT_POLICY missing"], "params": {}}
        errs = list(policy.validate()) if callable(getattr(policy, "validate", None)) else []
        params = dataclasses.asdict(policy) if dataclasses.is_dataclass(policy) else {}
        return {"present": True, "valid": len(errs) == 0, "errors": errs, "params": params}
    except Exception as exc:  # noqa: BLE001
        return {"present": True, "valid": False, "errors": [f"{type(exc).__name__}: {exc}"], "params": {}}


def _target_files(target_dir: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for p in sorted(target_dir.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        try:
            text = p.read_text(errors="replace")
            lines = len(text.splitlines())
        except OSError:
            lines = 0
        files.append({
            "name": str(p.relative_to(target_dir)),
            "bytes": p.stat().st_size,
            "lines": lines,
        })
    return files


def _deepseek_live_telemetry() -> dict[str, Any]:
    ds_dir = ROOT / "runs" / "neon-dsv41"
    out: dict[str, Any] = {
        "official_c16": [],
        "active_sweep": None,
        "best_official_tput_per_gpu": 24664.2,
        "best_official_p50_intvty": 162.09,
        "best_official_p90_intvty": 71.51,
        "best_official_p50_ttft_ms": 402.0,
        "best_official_p90_ttft_ms": 1429.0,
        "best_official_cache_hit_rate": 0.9505,
        "best_official_requests": 2414,
        "best_official_errors": 0,
        "best_official_acceptance_length": 3.513,
        "best_setting": "neon-tp4-v13",
        "best_decode_b16_ms": 18.3136,
        "vllm_c16_tput_per_gpu": 26463.2,
        "vllm_c16_p90_intvty": 114.29,
        "vllm_c16_p50_intvty": 188.68,
        "vllm_c16_p50_ttft_ms": 275.0,
        "vllm_c16_p90_ttft_ms": 726.0,
        "vllm_decode_b16_ms": 20.96,
        "gsm8k_accuracy_pct": 97.27,
    }
    if not ds_dir.exists():
        return out

    # Scan verified GSM8K gate JSONs (prefer latest neon-tp4-v15-gsm8k.json)
    for gfp in sorted(ds_dir.glob("neon-tp4-*gsm8k*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        gd = _read_json(gfp)
        acc = (((gd or {}).get("result") or {}).get("accuracy") or {}).get("acc")
        if isinstance(acc, (int, float)) and acc > 0.5:
            out["gsm8k_accuracy_pct"] = round(float(acc) * 100.0, 2)
            break

    # Scan finalized official 3600s AgentX runs
    for fp in sorted(ds_dir.glob("neon-tp4-*agentx*.json")):
        if fp.name.endswith(".live.json"):
            continue
        data = _read_json(fp)
        if not data or not isinstance(data.get("result"), dict):
            continue
        pts = data["result"].get("points") or []
        for pt in pts:
            if int(pt.get("conc") or 0) == 16 and int(pt.get("duration_s") or 0) >= 3000 and pt.get("tput_per_gpu"):
                tput = float(pt["tput_per_gpu"])
                p50_ttft_ms = round(float(pt["p50_ttft"]) * 1000.0, 1) if pt.get("p50_ttft") is not None else None
                p90_ttft_ms = round(float(pt["p90_ttft"]) * 1000.0, 1) if pt.get("p90_ttft") is not None else None
                entry = {
                    "tag": data.get("tag") or fp.stem,
                    "setting": data.get("setting"),
                    "chunk": int((data.get("overrides") or {}).get("chunk") or 4096),
                    "host_tier_gb": float((data.get("overrides") or {}).get("prefix_cache_storage_gb") or 0),
                    "tput_per_gpu": round(tput, 1),
                    "output_tput_per_gpu": pt.get("output_tput_per_gpu"),
                    "p50_intvty": pt.get("p50_intvty"),
                    "p90_intvty": pt.get("p90_intvty"),
                    "p50_ttft_ms": p50_ttft_ms,
                    "p90_ttft_ms": p90_ttft_ms,
                    "p50_itl_ms": pt.get("p50_itl_ms"),
                    "cache_hit_rate": pt.get("cache_hit_rate"),
                    "acceptance_length": pt.get("acceptance_length"),
                    "requests": pt.get("requests"),
                    "errors": pt.get("errors", 0),
                    "ratio_vs_vllm": round(tput / 26463.2, 4),
                    "ended_at": data.get("ended_at"),
                }
                out["official_c16"].append(entry)
                if tput >= out["best_official_tput_per_gpu"] and int(entry["errors"] or 0) == 0:
                    out["best_official_tput_per_gpu"] = round(tput, 1)
                    out["best_setting"] = entry["tag"]
                    if entry["p50_intvty"] is not None:
                        out["best_official_p50_intvty"] = round(float(entry["p50_intvty"]), 2)
                    if entry["p90_intvty"] is not None:
                        out["best_official_p90_intvty"] = round(float(entry["p90_intvty"]), 2)
                    if p50_ttft_ms is not None:
                        out["best_official_p50_ttft_ms"] = p50_ttft_ms
                    if p90_ttft_ms is not None:
                        out["best_official_p90_ttft_ms"] = p90_ttft_ms
                    if entry["cache_hit_rate"] is not None:
                        out["best_official_cache_hit_rate"] = round(float(entry["cache_hit_rate"]), 4)
                    if entry["requests"] is not None:
                        out["best_official_requests"] = int(entry["requests"])
                    out["best_official_errors"] = int(entry["errors"] or 0)
                    if entry["acceptance_length"] is not None:
                        out["best_official_acceptance_length"] = round(float(entry["acceptance_length"]), 3)

    # Sort official progression chronologically (by ended_at or tag)
    out["official_c16"].sort(key=lambda e: str(e.get("ended_at") or e.get("tag") or ""))

    # Check most recent active live sweep (fresh within 10 min, not final, and finalized result JSON not yet written)
    live_files = sorted(ds_dir.glob("*.live.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for lf in live_files:
        age_s = time.time() - lf.stat().st_mtime
        tag_stem = lf.stem.removesuffix(".live")
        fin_data = _read_json(ds_dir / f"{tag_stem}.json")
        if fin_data and isinstance(fin_data.get("result"), dict):
            continue
        ld = _read_json(lf)
        if not ld or ld.get("final") or age_s > 600:
            continue
        sl = ld.get("since_last") or {}
        iv = max(1.0, float(ld.get("interval_s") or 180.0))
        pt = float(sl.get("prompt_tokens") or 0)
        vr = float((sl.get("spec") or {}).get("verify_rows") or 0)
        ac = float((sl.get("spec") or {}).get("accepted_tokens") or 0)
        gex = sl.get("gpu_execution_s") or {}
        prefill_s = float(gex.get("prefill") or 0)
        decode_s = float(gex.get("decode") or 0)
        out["active_sweep"] = {
            "tag": lf.stem.removesuffix(".live"),
            "conc": ld.get("conc", 16),
            "elapsed_s": int(ld.get("load_elapsed_s") or 0),
            "target_s": 3600,
            "recent_tput_per_gpu": round((pt + vr + ac) / iv / 4.0, 1),
            "recent_cache_hit_rate": sl.get("cached_token_share"),
            "kv_slab_use": (ld.get("metrics") or {}).get("kv_slab_use"),
            "host_tier_cached_tokens": ((ld.get("metrics") or {}).get("cached_tokens") or {}).get("host_tier", 0),
            "prefill_gpu_share": round(prefill_s / max(0.001, prefill_s + decode_s), 3),
            "age_s": round(age_s, 1),
        }
        break
    return out


def _qwen4_turbo_runs() -> list[dict[str, Any]]:
    """Scan strictly measured H200 Qwen4 Turbo compiled target runs."""
    tdir = ROOT / "runs" / "neon-qwen4-turbo"
    runs: list[dict[str, Any]] = []
    if not tdir.exists():
        return runs
    for fp in sorted(tdir.glob("turbo-v*/result.json")):
        data = _read_json(fp)
        if not data or not isinstance(data.get("points"), list) or not data["points"]:
            continue
        tag = fp.parent.name
        acc = data.get("accuracy") or {}
        step = data.get("step") or {}
        pts_map: dict[str, dict[str, Any]] = {}
        for pt in data["points"]:
            c = str(int(pt.get("conc") or 0))
            if c == "0":
                continue
            pts_map[c] = {
                "conc": int(c),
                "tput_per_gpu": round(float(pt.get("tput_per_gpu") or 0), 1),
                "output_tput_per_gpu": round(float(pt.get("output_tput_per_gpu") or 0), 1),
                "p50_intvty": round(float(pt.get("p50_intvty") or 0), 2),
                "p90_intvty": round(float(pt.get("p90_intvty") or 0), 2),
                "p50_ttft_ms": round(float(pt["p50_ttft"]) * 1000.0, 1) if pt.get("p50_ttft") is not None else None,
                "p90_ttft_ms": round(float(pt["p90_ttft"]) * 1000.0, 1) if pt.get("p90_ttft") is not None else None,
                "p50_itl_ms": round(float(pt.get("p50_itl_ms") or 0), 2),
                "cache_hit_rate": round(float(pt.get("cache_hit_rate") or 0), 4),
                "acceptance_length": round(float(pt.get("acceptance_length") or 0), 3),
                "requests": int(pt.get("requests") or 0),
                "errors": int(pt.get("errors") or 0),
            }
        # Extract measured b=1 and b=16 step latencies & tokens/step from step.regimes
        b1_ms = None
        b16_ms = None
        b1_tps = None
        b16_tps = None
        top_kernels_b1: list[dict[str, Any]] = []
        if isinstance(step, dict) and isinstance(step.get("regimes"), list):
            for reg in step["regimes"]:
                if not isinstance(reg, dict):
                    continue
                b = int(reg.get("batch") or 0)
                ms = reg.get("wall_ms")
                tps = reg.get("tokens_per_step")
                if b == 1 and isinstance(ms, (int, float)):
                    b1_ms = round(float(ms), 3)
                    b1_tps = round(float(tps), 2) if isinstance(tps, (int, float)) else None
                    top_kernels_b1 = [
                        {"name": str(k.get("name", "")), "us": round(float(k.get("us_per_step") or 0), 1), "calls": int(k.get("calls") or 0)}
                        for k in (reg.get("kernels") or [])[:6]
                    ]
                elif b == 16 and isinstance(ms, (int, float)):
                    b16_ms = round(float(ms), 3)
                    b16_tps = round(float(tps), 2) if isinstance(tps, (int, float)) else None
        runs.append({
            "tag": tag,
            "gsm8k_pct": round(float(acc["acc"]) * 100.0, 2) if isinstance(acc.get("acc"), (int, float)) else None,
            "gsm8k_n": acc.get("n"),
            "gsm8k_agree_pct": round(float(acc["agree_with_ref"]) * 100.0, 2) if isinstance(acc.get("agree_with_ref"), (int, float)) else None,
            "gsm8k_empty": acc.get("empty", 0),
            "b1_step_ms": b1_ms,
            "b1_tokens_per_step": b1_tps,
            "b16_step_ms": b16_ms,
            "b16_tokens_per_step": b16_tps,
            "top_kernels_b1": top_kernels_b1,
            "points": pts_map,
            "collected": data.get("collected"),
            "app_id": data.get("app_id"),
        })
    return runs


def _qwen4_live_telemetry(run_id: str, target_id: str = "") -> dict[str, Any]:
    rdir = ROOT / "runs" / run_id
    qdir = rdir / "ledger"
    is_131k = "131k" in target_id.lower() or run_id.endswith("234851")
    if is_131k:
        vllm_ref: dict[str, Any] = {
            "1": {"tput_per_gpu": 14107.1, "p90_intvty": 302.07, "p50_intvty": 347.13, "p50_ttft_ms": 159.0, "p90_ttft_ms": 290.0, "p50_itl_ms": 2.88, "cache_hit_rate": 0.9362, "acceptance_length": 2.284, "requests": 676, "mode": "official", "duration_s": 3600},
            "8": {"tput_per_gpu": 24389.9, "p90_intvty": 243.33, "p50_intvty": 323.99, "p50_ttft_ms": 159.0, "p90_ttft_ms": 294.0, "p50_itl_ms": 3.09, "cache_hit_rate": 0.9384, "acceptance_length": 2.277, "requests": 1249, "mode": "official", "duration_s": 3600},
            "16": {"tput_per_gpu": 34820.5, "p90_intvty": 198.4, "p50_intvty": 300.75, "p50_ttft_ms": 163.0, "p90_ttft_ms": 322.0, "p50_itl_ms": 3.33, "cache_hit_rate": 0.9338, "acceptance_length": 2.291, "requests": 1864, "mode": "official", "duration_s": 3600},
            "gsm8k_pct": 96.97,
        }
        turbo_runs: list[dict[str, Any]] = []
        best_turbo = None
    else:
        vllm_ref = {
            "1": {"tput_per_gpu": 2813.2, "p90_intvty": 331.62, "p50_intvty": 354.06, "p50_ttft_ms": 94.0, "p50_itl_ms": 2.82, "cache_hit_rate": 0.172, "requests": 147},
            "8": {"tput_per_gpu": 10328.1, "p90_intvty": 140.03, "p50_intvty": 154.61, "p50_ttft_ms": 113.0, "p50_itl_ms": 6.47, "cache_hit_rate": 0.436, "requests": 542},
            "16": {"tput_per_gpu": 14146.4, "p90_intvty": 94.42, "p50_intvty": 103.93, "p50_ttft_ms": 116.0, "p50_itl_ms": 9.62, "cache_hit_rate": 0.466, "requests": 744},
            "gsm8k_pct": 96.97,
        }
        turbo_runs = _qwen4_turbo_runs() if "qwen4" in target_id.lower() else []
        best_turbo = None
        if turbo_runs:
            valid_turbo = [
                r for r in turbo_runs
                if (r.get("points") or {}).get("16", {}).get("errors", 0) == 0
                and (r.get("points") or {}).get("16", {}).get("tput_per_gpu", 0) > 0
            ]
            if valid_turbo:
                best_turbo = max(valid_turbo, key=lambda r: float((r["points"].get("16") or {}).get("tput_per_gpu") or 0))

    out: dict[str, Any] = {
        "run_id": run_id,
        "round": 0,
        "v0_c16_tput_per_gpu": 34924.9 if is_131k else 3071.0,
        "best_c16_tput_per_gpu": 0.0,
        "best_c16_p90_intvty": 0.0,
        "best_c8_tput_per_gpu": 0.0,
        "best_c8_p90_intvty": 0.0,
        "best_c1_tput_per_gpu": 0.0,
        "best_c1_p90_intvty": 0.0,
        "best_c1_p50_intvty": 0.0,
        "best_gate_tag": None,
        "best_integration_c16_tput_per_gpu": 0.0,
        "best_integration_c16_p90_intvty": 0.0,
        "best_integration_tag": None,
        "latest_specdec_c16_tput_per_gpu": 0.0,
        "vllm_c16_tput_per_gpu": 34820.5 if is_131k else 14146.4,
        "vllm_ref": vllm_ref,
        "gsm8k_accuracy_pct": None,
        "gates_confirmed": 0,
        "gates_total": 0,
        "active_gate": None,
        "confirmed_gates": [],
        "milestones": [],
        "turbo_runs": turbo_runs,
        "best_turbo": best_turbo,
        "compiled_tag": best_turbo["tag"] if best_turbo else None,
        "compiled_best_c16_tput_per_gpu": (best_turbo["points"].get("16") or {}).get("tput_per_gpu") if best_turbo else None,
        "compiled_best_c8_tput_per_gpu": (best_turbo["points"].get("8") or {}).get("tput_per_gpu") if best_turbo else None,
        "compiled_best_c1_tput_per_gpu": (best_turbo["points"].get("1") or {}).get("tput_per_gpu") if best_turbo else None,
        "compiled_best_c1_p90_intvty": (best_turbo["points"].get("1") or {}).get("p90_intvty") if best_turbo else None,
        "compiled_best_c1_p50_intvty": (best_turbo["points"].get("1") or {}).get("p50_intvty") if best_turbo else None,
        "compiled_gsm8k_pct": best_turbo.get("gsm8k_pct") if best_turbo else None,
    }
    if not qdir.exists():
        return out

    # Latest round from loop.jsonl
    loop_f = qdir / "loop.jsonl"
    if loop_f.exists():
        for ln in reversed(loop_f.read_text(errors="replace").splitlines()):
            try:
                rec = json.loads(ln).get("rec") or {}
                if rec.get("round"):
                    out["round"] = int(rec["round"])
                    break
            except json.JSONDecodeError:
                continue

    # Gate counts & latest confirmed/running gate from gate.jsonl
    gate_f = qdir / "gate.jsonl"
    if gate_f.exists():
        started: dict[str, dict[str, Any]] = {}
        finished: set[str] = set()
        for ln in gate_f.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(ln).get("rec") or {}
            except json.JSONDecodeError:
                continue
            kind = rec.get("kind")
            req = str(rec.get("request") or "")
            if kind == "gate_started" and req:
                started[req] = rec
            elif kind == "gate_verdict" and req:
                finished.add(req)
                out["gates_total"] += 1
                if rec.get("verdict") == "confirmed" or rec.get("pass"):
                    out["gates_confirmed"] += 1
                    acc = (rec.get("accuracy") or {}).get("ours")
                    if isinstance(acc, (int, float)) and acc > 0.5:
                        out["gsm8k_accuracy_pct"] = round(float(acc) * 100.0, 2)
        in_flight = [v for k, v in started.items() if k not in finished]
        if in_flight:
            last = in_flight[-1]
            out["active_gate"] = {
                "request": last.get("request"),
                "agent": last.get("agent"),
                "started_at": last.get("t"),
            }

    # Scan points.jsonl for live peak c16 and c1 interactivity
    pts_f = qdir / "points.jsonl"
    if pts_f.exists():
        raw_pts: list[dict[str, Any]] = []
        for ln in pts_f.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(ln).get("rec") or {}
            except json.JSONDecodeError:
                continue
            if rec.get("engine") == "resin":
                raw_pts.append(rec)
        has_official_pts = any((r.get("mode") == "official" and r.get("valid") is not False) for r in raw_pts)
        best_c16 = out["best_c16_tput_per_gpu"]
        best_c1_p90 = out["best_c1_p90_intvty"]
        best_c1_p50 = out["best_c1_p50_intvty"]
        latest_c16 = out["latest_specdec_c16_tput_per_gpu"]
        for rec in raw_pts:
            if has_official_pts and rec.get("mode") != "official":
                continue
            conc = int(rec.get("conc") or 0)
            tput = rec.get("tput_per_gpu")
            p90 = rec.get("p90_intvty")
            p50 = rec.get("p50_intvty")
            if conc == 16 and isinstance(tput, (int, float)):
                latest_c16 = float(tput)
                if tput > best_c16:
                    best_c16 = float(tput)
            if conc == 1 and isinstance(p90, (int, float)) and p90 > best_c1_p90:
                best_c1_p90 = float(p90)
                if isinstance(p50, (int, float)):
                    best_c1_p50 = float(p50)
        out["best_c16_tput_per_gpu"] = round(best_c16, 1)
        out["latest_specdec_c16_tput_per_gpu"] = round(latest_c16, 1)
        out["best_c1_p90_intvty"] = round(best_c1_p90, 2)
        out["best_c1_p50_intvty"] = round(best_c1_p50, 2)

    # Scan confirmed gate & integration job result.json files directly so live peaks never lag points.jsonl
    confirmed_reqs: dict[str, dict[str, Any]] = {}
    if gate_f.exists():
        for ln in gate_f.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(ln).get("rec") or {}
            except json.JSONDecodeError:
                continue
            if rec.get("kind") == "gate_verdict" and rec.get("request"):
                req = str(rec["request"])
                if rec.get("verdict") == "confirmed" or rec.get("pass"):
                    confirmed_reqs[req] = rec
    jobs_dir = rdir / "jobs"
    loaded_confirmed: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = []
    for req, vrec in confirmed_reqs.items():
        res = _read_json(jobs_dir / req / "result.json")
        if not res or not isinstance(res.get("points"), list):
            continue
        is_off = any(
            pt.get("mode") == "official" and pt.get("valid") is not False and int(pt.get("errors") or 0) == 0
            for pt in res["points"]
        )
        loaded_confirmed.append((req, vrec, res, is_off))
    has_official_conf = any(is_off for _, _, _, is_off in loaded_confirmed)
    best_conf_c16 = 0.0
    for req, vrec, res, is_off in loaded_confirmed:
        pts_by_c: dict[int, dict[str, Any]] = {}
        for pt in res["points"]:
            c = int(pt.get("conc") or 0)
            if c > 0 and pt.get("valid") is not False and int(pt.get("errors") or 0) == 0:
                pts_by_c[c] = pt
        acc_val = (res.get("accuracy") or {}).get("acc") if isinstance(res.get("accuracy"), dict) else None
        acc_pct = round(float(acc_val) * 100.0, 2) if isinstance(acc_val, (int, float)) and acc_val > 0.5 else None
        c16 = pts_by_c.get(16) or {}
        c8 = pts_by_c.get(8) or {}
        c1 = pts_by_c.get(1) or {}
        entry = {
            "request": req,
            "commit": str(vrec.get("commit") or "")[:10],
            "lane": vrec.get("lane"),
            "mode": "official" if is_off else str((c16 or c8 or c1).get("mode") or "fast"),
            "timestamp": vrec.get("t"),
            "gsm8k_pct": acc_pct,
            "c1_tput_per_gpu": round(float(c1["tput_per_gpu"]), 1) if c1.get("tput_per_gpu") is not None else None,
            "c1_p90_intvty": round(float(c1["p90_intvty"]), 2) if c1.get("p90_intvty") is not None else None,
            "c8_tput_per_gpu": round(float(c8["tput_per_gpu"]), 1) if c8.get("tput_per_gpu") is not None else None,
            "c8_p90_intvty": round(float(c8["p90_intvty"]), 2) if c8.get("p90_intvty") is not None else None,
            "c16_tput_per_gpu": round(float(c16["tput_per_gpu"]), 1) if c16.get("tput_per_gpu") is not None else None,
            "c16_p90_intvty": round(float(c16["p90_intvty"]), 2) if c16.get("p90_intvty") is not None else None,
            "c16_p90_ttft_ms": round(float(c16["p90_ttft"]) * 1000.0, 1) if c16.get("p90_ttft") is not None else None,
            "c16_cache_hit_rate": round(float(c16["prefix_cache_hit_rate"]), 4) if c16.get("prefix_cache_hit_rate") is not None else None,
            "c16_acceptance_length": round(float(c16["acceptance_length"] if c16.get("acceptance_length") is not None else c16["accept_length"]), 3) if (c16.get("acceptance_length") is not None or c16.get("accept_length") is not None) else None,
        }
        out["confirmed_gates"].append(entry)
        # Strictly prevent short dev fast/micro gates from overwriting official 3,600 s headline fleet telemetry.
        if has_official_conf and not is_off:
            continue
        t16 = entry["c16_tput_per_gpu"] or 0.0
        if t16 > best_conf_c16:
            best_conf_c16 = t16
            out["best_c16_tput_per_gpu"] = t16
            out["best_c16_p90_intvty"] = entry["c16_p90_intvty"] or 0.0
            out["best_c8_tput_per_gpu"] = entry["c8_tput_per_gpu"] or 0.0
            out["best_c8_p90_intvty"] = entry["c8_p90_intvty"] or 0.0
            out["best_c1_tput_per_gpu"] = entry["c1_tput_per_gpu"] or 0.0
            out["best_c1_p90_intvty"] = entry["c1_p90_intvty"] or out["best_c1_p90_intvty"]
            if c1.get("p50_intvty") is not None:
                out["best_c1_p50_intvty"] = round(float(c1["p50_intvty"]), 2)
            out["best_gate_tag"] = req
            if acc_pct is not None:
                out["gsm8k_accuracy_pct"] = acc_pct
        if req.startswith("integration-") and t16 > (out["best_integration_c16_tput_per_gpu"] or 0.0):
            out["best_integration_c16_tput_per_gpu"] = t16
            out["best_integration_c16_p90_intvty"] = entry["c16_p90_intvty"] or 0.0
            out["best_integration_tag"] = req

    return out


def _run_vllm_ref(rdir: Path) -> dict[str, Any]:
    """Read live vLLM reference accuracy (reference/result.json) and calibration points from a run directory."""
    vref: dict[str, Any] = {}
    ref_res = _read_json(rdir / "jobs" / "reference" / "result.json") or {}
    acc = (ref_res.get("accuracy") or {}).get("acc") if isinstance(ref_res.get("accuracy"), dict) else None
    if isinstance(acc, (int, float)) and acc > 0.0:
        vref["gsm8k_pct"] = round(float(acc) * 100.0, 2)
        if isinstance(ref_res["accuracy"].get("n"), int):
            vref["gsm8k_n"] = ref_res["accuracy"]["n"]
    if ref_res.get("engine"):
        vref["engine"] = ref_res["engine"]

    def _add_pt(pt: dict[str, Any]) -> None:
        c = int(pt.get("conc") or 0)
        if c <= 0 or pt.get("valid") is False or int(pt.get("errors") or 0) > 0:
            return
        tput = pt.get("tput_per_gpu")
        if not isinstance(tput, (int, float)) or tput <= 0:
            return
        entry: dict[str, Any] = {"tput_per_gpu": round(float(tput), 1)}
        if isinstance(pt.get("output_tput_per_gpu"), (int, float)):
            entry["output_tput_per_gpu"] = round(float(pt["output_tput_per_gpu"]), 1)
        if isinstance(pt.get("p90_intvty"), (int, float)):
            entry["p90_intvty"] = round(float(pt["p90_intvty"]), 2)
        if isinstance(pt.get("p50_intvty"), (int, float)):
            entry["p50_intvty"] = round(float(pt["p50_intvty"]), 2)
        if isinstance(pt.get("p50_ttft"), (int, float)):
            entry["p50_ttft_ms"] = round(float(pt["p50_ttft"]) * 1000.0, 1)
        if isinstance(pt.get("p90_ttft"), (int, float)):
            entry["p90_ttft_ms"] = round(float(pt["p90_ttft"]) * 1000.0, 1)
        if isinstance(pt.get("p50_itl_ms"), (int, float)):
            entry["p50_itl_ms"] = round(float(pt["p50_itl_ms"]), 2)
        elif isinstance(pt.get("p50_itl"), (int, float)):
            entry["p50_itl_ms"] = round(float(pt["p50_itl"]) * 1000.0, 2)
        if isinstance(pt.get("p90_itl_ms"), (int, float)):
            entry["p90_itl_ms"] = round(float(pt["p90_itl_ms"]), 2)
        elif isinstance(pt.get("p90_itl"), (int, float)):
            entry["p90_itl_ms"] = round(float(pt["p90_itl"]) * 1000.0, 2)
        hit = pt.get("prefix_cache_hit_rate") if pt.get("prefix_cache_hit_rate") is not None else pt.get("cache_hit_rate")
        if isinstance(hit, (int, float)):
            entry["cache_hit_rate"] = round(float(hit), 4)
        if isinstance(pt.get("acceptance_length"), (int, float)):
            entry["acceptance_length"] = round(float(pt["acceptance_length"]), 3)
        if isinstance(pt.get("requests"), (int, float)):
            entry["requests"] = int(pt["requests"])
        if pt.get("mode"):
            entry["mode"] = str(pt["mode"])
        if isinstance(pt.get("duration_s"), (int, float)):
            entry["duration_s"] = int(pt["duration_s"])
        vref[str(c)] = entry

    jobs_dir = rdir / "jobs"
    if jobs_dir.exists():
        for jdir in sorted(jobs_dir.glob("calibration*")):
            cres = _read_json(jdir / "result.json") or {}
            for pt in cres.get("points") or []:
                if isinstance(pt, dict):
                    _add_pt(pt)
    pts_f = rdir / "ledger" / "points.jsonl"
    if pts_f.exists():
        for ln in pts_f.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(ln).get("rec") or {}
            except json.JSONDecodeError:
                continue
            if rec.get("engine") == "vllm" or rec.get("role") == "bar":
                _add_pt(rec)
    return vref


def targets_payload() -> dict[str, Any]:
    """Return full compiled targets payload for `GET /app/targets`."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from targets import list_targets

    raw_targets = list_targets()
    ds_live = _deepseek_live_telemetry()
    enriched: list[dict[str, Any]] = []

    for item in raw_targets:
        tdir = ROOT / item["path"]
        policy = _run_target_policy(tdir)
        files = _target_files(tdir)
        entry = {
            **item,
            "policy_validation": policy,
            "files": files,
        }
        if "deepseek" in str(item.get("target_id", "")).lower():
            if item.get("run_id"):
                rid = str(item["run_id"])
                rdir = ROOT / "runs" / rid
                entry["live_telemetry"] = _qwen4_live_telemetry(rid, str(item.get("target_id", "")))
                vref = _run_vllm_ref(rdir)
                entry["live_telemetry"]["v0_c16_tput_per_gpu"] = None
                entry["live_telemetry"]["vllm_ref"] = vref
                entry["live_telemetry"]["vllm_c16_tput_per_gpu"] = (vref.get("16") or {}).get("tput_per_gpu")
                eng_res = _read_json(rdir / "jobs" / "engine" / "result.json") or {}
                for pt in eng_res.get("points") or []:
                    if int(pt.get("conc") or 0) == 16 and pt.get("tput_per_gpu") is not None and int(pt.get("errors") or 0) == 0:
                        entry["live_telemetry"]["v0_c16_tput_per_gpu"] = round(float(pt["tput_per_gpu"]), 1)
            else:
                entry["live_telemetry"] = ds_live
            # Pull active launcher setting details
            ds_cfg = _read_json(ROOT / "infra" / "launcher" / "deepseek_v41.json") or {}
            sname = item.get("launcher_setting") or "neon-tp4-v14"
            setting = (ds_cfg.get("settings") or {}).get(sname) or {}
            entry["launcher_config"] = {
                "setting": sname,
                "label": setting.get("label"),
                "gate": "pending" if item.get("run_id") else setting.get("gate"),
                "engine": setting.get("engine") or {},
                "scheduler": setting.get("scheduler") or {},
                "decode_turns": setting.get("decode_turns"),
                "env_count": len(setting.get("env") or {}),
                "host_tier_flags": {
                    k: v
                    for k, v in (setting.get("env") or {}).items()
                    if any(
                        tok in k
                        for tok in (
                            "HOST_TIER",
                            "RESTORE",
                            "BOUNDARY",
                            "WINDOW_PUBLISH",
                            "CONTINUATION_TAIL",
                            "FAST_TP_CONTROL",
                            "METRICS_INTERVAL",
                        )
                    )
                },
            }
        elif "qwen4" in str(item.get("target_id", "")).lower():
            rid = str(item.get("run_id") or "qwen4-35b-a3b-fp8-h200x1-1207-125529")
            entry["live_telemetry"] = _qwen4_live_telemetry(rid, str(item.get("target_id", "")))
        enriched.append(entry)

    enriched.sort(key=lambda t: (int(t["display_order"]) if t.get("display_order") is not None else 99, str(t.get("target_id") or "")))

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "architecture": {
            "principle": "Copy-Over-Couple Per-Target Compilation",
            "base_template": "engine/resin/",
            "topology_pattern": "targets/<model>/<gpu>x<count>/<precision>_<parallelism>_<max_ctx>/",
            "contrast_vs_monolithic": (
                "General-purpose engines (vLLM, SGLang) force every model, GPU count, precision, and context regime "
                "through one monolithic runtime. Arc · Neon keeps engine/resin/ as a clean base template and compiles "
                "self-contained per-target directories with zero cross-target coupling — enabling bespoke schedulers, "
                "KV allocators, replicated collectives, and fused kernels per hardware point."
            ),
        },
        "summary": {
            "targets_total": len(enriched),
            "policies_valid": sum(1 for t in enriched if t["policy_validation"]["valid"]),
            "total_specializations": sum(len(t.get("specializations") or []) for t in enriched),
        },
        "targets": enriched,
        "live_pulse": {
            "deepseek": ds_live,
            "qwen4": _qwen4_live_telemetry("qwen4-35b-a3b-fp8-h200x1-1207-125529", "qwen4-35b-a3b/h200x1/fp8_tp1_32k"),
            "qwen4_agentx_131k": _qwen4_live_telemetry("qwen4-35b-a3b-fp8-h200x1-1207-234851", "qwen4-35b-a3b/h200x1/fp8_tp1_131k_agentx"),
        },
    }
