"""Closed-loop autonomous optimization driver for Arc Neon.

Turns `arc.neon_diag` from a passive diagnostician into an autonomous research loop:
  1. Diagnose the latest served run + step profile (guided by Knowledge Base history).
  2. Synthesize the next candidate named setting by merging top non-conflicting `config_patch`es.
  3. (Optional) Launch the candidate on Modal under the 4-GPU cap (`infra.bench.neon_ds_profile`).
  4. Evaluate before vs. after (overall AND steady-state `t > 300s` windows) against published targets.
  5. Automatically write confirmed wins and rejected regressions back into `state/kb.jsonl` with
     machine-readable `neon_rule` tags so future iterations and future models never repeat failures.

CLI:
    python -m arc.neon_autoloop plan --model deepseek-ai/DeepSeek-V4.1-Flash [--setting neon-tp4-v3]
    python -m arc.neon_autoloop evaluate --before runs/.../v2.json --after runs/.../v3.json [--record]
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

from arc import ledger, neon_diag


def _deep_merge_patch(setting: dict, patch: dict) -> dict:
    """Merge a diagnostic `config_patch` cleanly into a named setting dict."""
    out = copy.deepcopy(setting)
    for k, v in (patch or {}).items():
        if k in ("engine", "runner", "scheduler", "env", "layout") and isinstance(v, dict):
            cur = dict(out.get(k) or {})
            cur.update(v)
            out[k] = cur
        else:
            out[k] = copy.deepcopy(v)
    return out


def _apply_structural_consistency(setting: dict) -> dict:
    """Ensure merged patches never leave contradictory mixed_steps / decode_turns / prefill_budget fields."""
    out = copy.deepcopy(setting)
    runner = dict(out.get("runner") or {})
    sched = dict(out.get("scheduler") or {})
    eng = dict(out.get("engine") or {})
    mixed = bool(runner.get("mixed_steps")) or bool(sched.get("mixed_steps"))
    if runner.get("mixed_steps") is False or sched.get("mixed_steps") is False:
        # An explicit mixed_steps=False override wins over an older True in the sibling block.
        mixed = False
        runner["mixed_steps"] = False
        sched["mixed_steps"] = False
    if mixed:
        runner["mixed_steps"] = True
        sched["mixed_steps"] = True
        out["decode_turns"] = None
    else:
        runner["mixed_steps"] = False
        sched.pop("mixed_steps", None)
        if not out.get("decode_turns"):
            out["decode_turns"] = [10, True]
        chunk = int(eng.get("chunk") or 4096)
        if int(sched.get("prefill_budget_while_decoding") or 0) < chunk:
            sched["prefill_budget_while_decoding"] = chunk
    out["runner"] = runner
    out["scheduler"] = sched
    out["engine"] = eng
    return out


def synthesize_next_setting(
    base_name: str,
    base_setting: dict,
    diagnosis: dict,
    *,
    next_name: str | None = None,
) -> dict:
    """Build the next candidate setting dict directly from `neon_diag.diagnose_model()` output."""
    diags = list(diagnosis.get("diagnostics") or [])
    applied_codes: list[str] = []
    applied_levers: list[str] = []
    merged = copy.deepcopy(base_setting)

    # Apply patches from lowest-priority to highest-priority so high-severity patches always win conflicts.
    sev_rank = {"high": 0, "medium": 1, "low": 2, "ok": 3}
    patchable = [d for d in diags if isinstance((d.get("lever") or {}).get("config_patch"), dict)]
    patchable.sort(key=lambda d: -sev_rank.get(d.get("severity", "ok"), 3))

    for d in patchable:
        patch = d["lever"]["config_patch"]
        merged = _deep_merge_patch(merged, patch)
        applied_codes.append(str(d.get("code") or d.get("title") or "lever"))
        applied_levers.append(str(d["lever"].get("lever") or ""))

    merged = _apply_structural_consistency(merged)
    applied_codes.reverse()
    applied_levers.reverse()

    if not next_name:
        if "-v" in base_name and base_name.rsplit("-v", 1)[1].isdigit():
            prefix, num = base_name.rsplit("-v", 1)
            next_name = f"{prefix}-v{int(num) + 1}"
        else:
            next_name = f"{base_name}-auto1"

    merged["gate"] = "waiting"
    merged["label"] = (
        f"Auto candidate {next_name} (from {base_name}: "
        + (", ".join(applied_codes[:3]) if applied_codes else "no config changes")
        + ")"
    )
    merged["from"] = (
        f"Arc Neon autonomous synthesis from {base_name} "
        f"(kb_guided={bool(diagnosis.get('kb_guided'))}): "
        + "; ".join(applied_levers)
    )
    return {
        "base_setting": base_name,
        "next_setting": next_name,
        "changed": merged != base_setting and bool(applied_codes),
        "applied_codes": applied_codes,
        "applied_levers": applied_levers,
        "setting_spec": merged,
    }


def _load_run_summary(run_json: Path) -> dict:
    doc = json.loads(Path(run_json).read_text())
    pts = {int(p["conc"]): p for p in ((doc.get("result") or {}).get("points") or []) if p.get("conc")}
    art_dir = Path(run_json).parent / Path(run_json).stem
    windows: dict[int, dict] = {}
    metrics_by_conc: dict[int, dict] = {}
    if art_dir.is_dir():
        for conc in pts:
            tf = art_dir / f"c{conc}__aiperf_artifacts__profile_export.jsonl"
            if tf.is_file():
                w = neon_diag.analyze_trace_windows(tf)
                if w:
                    windows[conc] = w
            cf = art_dir / f"c{conc}__aiperf_artifacts__server_metrics_export.csv"
            if cf.is_file():
                m = neon_diag.parse_server_metrics_csv(cf)
                metrics_by_conc[conc] = {
                    "slabs": neon_diag.extract_slab_stats(m),
                    "steps": neon_diag.extract_step_stats(m),
                }
    return {
        "path": str(run_json),
        "tag": doc.get("tag"),
        "setting": doc.get("setting"),
        "overrides": doc.get("overrides") or {},
        "points": pts,
        "windows": windows,
        "metrics": metrics_by_conc,
    }


def evaluate_experiment(
    before_json: Path,
    after_json: Path,
    *,
    root: Path | None = None,
    record: bool = False,
) -> dict:
    """Compare before vs. after AgentX runs (overall + steady state), emit verdict, and optionally write KB lessons."""
    root = Path(root) if root else ledger.ROOT
    before = _load_run_summary(before_json)
    after = _load_run_summary(after_json)

    shared_concs = sorted(set(before["points"]) & set(after["points"]))
    comparisons: dict[int, dict] = {}
    beats_ref_all = True
    any_severe_regression = False
    any_clear_win = False

    for c in shared_concs:
        bp = before["points"][c]
        ap = after["points"][c]
        ref = neon_diag.PUBLISHED_VLLM_DSV41.get(c) or {}

        # Prefer steady-state window throughput when a 600s preview has ramp-up skew.
        bw = (before["windows"].get(c) or {}).get("steady_state")
        aw = (after["windows"].get(c) or {}).get("steady_state")
        b_tput = (bw["tput_per_gpu"] if (before["windows"].get(c) or {}).get("has_ramp_skew") and bw else bp.get("tput_per_gpu")) or 0.0
        a_tput = (aw["tput_per_gpu"] if (after["windows"].get(c) or {}).get("has_ramp_skew") and aw else ap.get("tput_per_gpu")) or 0.0
        tput_delta_pct = round(100.0 * (a_tput / b_tput - 1.0), 1) if b_tput > 0 else 0.0

        b_p90 = bp.get("p90_intvty") or 0.0
        a_p90 = ap.get("p90_intvty") or 0.0
        p90_delta_pct = round(100.0 * (a_p90 / b_p90 - 1.0), 1) if b_p90 > 0 else 0.0

        b_ttft = bp.get("p90_ttft")
        a_ttft = ap.get("p90_ttft")

        a_steps = (after["metrics"].get(c) or {}).get("steps") or {}
        a_slabs = (after["metrics"].get(c) or {}).get("slabs") or {}

        beats_tput = (a_tput >= ref["tput_per_gpu"]) if ref.get("tput_per_gpu") else True
        beats_p90 = (a_p90 >= ref["p90_intvty"]) if ref.get("p90_intvty") else True
        beats_ttft = (a_ttft <= ref["p90_ttft"]) if (ref.get("p90_ttft") and a_ttft is not None) else True
        beats_this = beats_tput and beats_p90 and beats_ttft
        if not beats_this:
            beats_ref_all = False

        if tput_delta_pct <= -15.0 or p90_delta_pct <= -25.0:
            any_severe_regression = True
        if tput_delta_pct >= 5.0 or p90_delta_pct >= 5.0:
            any_clear_win = True

        comparisons[c] = {
            "before_tput": round(b_tput, 1),
            "after_tput": round(a_tput, 1),
            "tput_delta_pct": tput_delta_pct,
            "before_p90_intvty": round(b_p90, 1),
            "after_p90_intvty": round(a_p90, 1),
            "p90_intvty_delta_pct": p90_delta_pct,
            "before_p90_ttft": b_ttft,
            "after_p90_ttft": a_ttft,
            "after_evictions": a_slabs.get("evictions"),
            "after_mean_mixed_ms": a_steps.get("mean_mixed_ms"),
            "beats_vllm_ref": beats_this,
        }

    if any_severe_regression:
        verdict = "rejected"
    elif any_clear_win:
        verdict = "confirmed"
    else:
        verdict = "neutral"

    # Detect specific reusable structural rules from the after-run failure or win.
    proposed_lessons: list[dict] = []
    after_ovr = after.get("overrides") or {}
    before_ovr = before.get("overrides") or {}
    after_mixed = bool((after_ovr.get("runner_options") or after_ovr.get("runner") or {}).get("mixed_steps")
                       or (after_ovr.get("scheduler") or {}).get("mixed_steps"))
    before_mixed = bool((before_ovr.get("runner_options") or before_ovr.get("runner") or {}).get("mixed_steps")
                        or (before_ovr.get("scheduler") or {}).get("mixed_steps"))

    rel_before = str(Path(before_json).resolve().relative_to(root.resolve())) if str(Path(before_json).resolve()).startswith(str(root.resolve())) else str(before_json)
    rel_after = str(Path(after_json).resolve().relative_to(root.resolve())) if str(Path(after_json).resolve()).startswith(str(root.resolve())) else str(after_json)

    c16 = comparisons.get(16)
    if verdict == "rejected" and after_mixed and not before_mixed and c16 and (c16.get("after_mean_mixed_ms") or 0) >= 120.0:
        proposed_lessons.append({
            "finding_id": f"neon-auto-{after['setting']}-mixed-steps-rejected",
            "claim": (
                f"Enabling mixed_steps=true in {after['setting']} regressed c16 throughput "
                f"{c16['before_tput']:.0f} -> {c16['after_tput']:.0f} tok/s/GPU ({c16['tput_delta_pct']:+.1f}%) "
                f"and p90 speed {c16['before_p90_intvty']:.1f} -> {c16['after_p90_intvty']:.1f} tok/s/user "
                f"(mean mixed step {c16['after_mean_mixed_ms']:.1f} ms). Keep mixed_steps=false and tune decode_turns."
            ),
            "lever_name": "coordinated mixed steps with bucket-aligned prefill budget",
            "verdict": "rejected",
            "metric": "tput_per_gpu_c16",
            "baseline": c16["before_tput"],
            "value": c16["after_tput"],
            "evidence_paths": [rel_before, rel_after],
            "features": ["multi_gpu", "moe", "sparse_mla", "drafter"],
            "conc": [16],
            "structured": {"neon_rule": "mixed_steps_rejected", "mean_mixed_ms": c16["after_mean_mixed_ms"]},
        })

    if verdict == "confirmed" and c16:
        proposed_lessons.append({
            "finding_id": f"neon-auto-{after['setting']}-confirmed",
            "claim": (
                f"{after['setting']} improved c16 from {before['setting']}: throughput "
                f"{c16['before_tput']:.0f} -> {c16['after_tput']:.0f} tok/s/GPU ({c16['tput_delta_pct']:+.1f}%), "
                f"p90 speed {c16['before_p90_intvty']:.1f} -> {c16['after_p90_intvty']:.1f} tok/s/user "
                f"({c16['p90_intvty_delta_pct']:+.1f}%)."
            ),
            "lever_name": f"autonomous iteration {after['setting']}",
            "verdict": "confirmed",
            "metric": "p90_intvty_c16",
            "baseline": c16["before_p90_intvty"],
            "value": c16["after_p90_intvty"],
            "evidence_paths": [rel_before, rel_after],
            "features": ["multi_gpu", "moe", "sparse_mla", "drafter"],
            "conc": shared_concs or [1, 16],
            "structured": {"neon_rule": "iteration_confirmed", "setting": after["setting"]},
        })

    recorded: list[dict] = []
    if record:
        for ls in proposed_lessons:
            recorded.append(neon_diag.record_learning(**ls, root=root))

    return {
        "before_setting": before["setting"],
        "after_setting": after["setting"],
        "verdict": verdict,
        "ready_for_quality_gate": bool(shared_concs) and beats_ref_all and verdict != "rejected",
        "comparisons": comparisons,
        "proposed_lessons": proposed_lessons,
        "recorded_lessons": recorded,
    }


def plan_next_iteration(model: str, setting: str | None = None, *, root: Path | None = None) -> dict:
    """Diagnose the current setting and synthesize the exact next setting ready for Modal launch."""
    root = Path(root) if root else ledger.ROOT
    diag = neon_diag.diagnose_model(model, setting=setting, root=root)
    base_name = diag.get("setting") or setting or "neon-tp4-v3"
    settings_file = root / "infra" / "launcher" / "deepseek_v41.json"
    base_spec: dict = {}
    if settings_file.is_file():
        all_settings = (json.loads(settings_file.read_text()).get("settings") or {})
        base_spec = all_settings.get(base_name) or {}
    synth = synthesize_next_setting(base_name, base_spec, diag)
    return {
        "model": model,
        "diagnosis_summary": {
            "source_run": diag.get("source_run"),
            "kb_guided": diag.get("kb_guided"),
            "diagnostic_codes": [d.get("code") for d in (diag.get("diagnostics") or []) if d.get("code")],
            "proposed_lever_count": len(diag.get("proposed_levers") or []),
        },
        **synth,
    }


def write_setting(name: str, spec: dict, *, root: Path | None = None) -> Path:
    """Persist a synthesized named setting into `infra/launcher/deepseek_v41.json`."""
    root = Path(root) if root else ledger.ROOT
    path = root / "infra" / "launcher" / "deepseek_v41.json"
    doc = json.loads(path.read_text())
    doc.setdefault("settings", {})[name] = spec
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return path


LEDGER_KEEP_KEYS = (
    "conc", "tput_per_gpu", "output_tput_per_gpu", "p50_ttft", "p90_ttft", "p50_itl", "p90_itl",
    "p50_intvty", "p90_intvty", "cache_hit_rate", "acceptance_length", "requests_finished",
    "requests_failed", "harness_rc", "harness_valid", "valid", "invalid_reason", "fixed_benchmark",
    "not_fixed_because", "server_metrics", "warmup_errors",
)


def record_official_run_to_ledger(
    run_json: Path,
    *,
    benchmark_run: str = "fixedbench-deepseek-v4-1-flash-h200x4-1203",
    root: Path | None = None,
) -> list[dict]:
    """Append verified official 3,600 s --fresh AgentX points from `run_json` into the hash-chained ledger.

    Refuses short previews (< 3,600 s), non-fresh runs, errored/invalid points, or settings that have not
    passed the quality gate (`gate == "passed"`).
    """
    root = Path(root) if root else ledger.ROOT
    doc = json.loads(Path(run_json).read_text())
    setting_name = doc.get("setting")
    if not setting_name:
        raise ValueError("run_json missing 'setting'")
    if int(doc.get("duration_s") or 0) < 3600:
        raise ValueError(f"refusing to record non-official duration_s={doc.get('duration_s')} (< 3600)")
    if not doc.get("fresh_per_load"):
        raise ValueError("refusing to record non-fresh run (fresh_per_load must be True)")

    settings_file = root / "infra" / "launcher" / "deepseek_v41.json"
    gate = ((json.loads(settings_file.read_text()).get("settings") or {}).get(setting_name) or {}).get("gate")
    if gate != "passed":
        raise ValueError(f"refusing to record ungated setting {setting_name!r} (gate={gate!r})")

    res = doc.get("result") or {}
    if doc.get("error") or res.get("error"):
        raise ValueError(f"refusing to record errored run: {doc.get('error') or res.get('error')}")
    points = res.get("points") or []
    if not points:
        raise ValueError("run_json contains no benchmark points")

    appended: list[dict] = []
    art_dir = Path(run_json).parent / Path(run_json).stem
    rel_art = (
        str(art_dir.resolve().relative_to(root.resolve()))
        if art_dir.is_dir() and str(art_dir.resolve()).startswith(str(root.resolve()))
        else None
    )
    for pt in points:
        if not pt.get("valid") or not pt.get("harness_valid") or int(pt.get("errors") or 0) > 0:
            raise ValueError(f"refusing to record invalid/errored point conc={pt.get('conc')}")
        clean_pt = {k: pt.get(k) for k in LEDGER_KEEP_KEYS}
        clean_pt["fixed_benchmark"] = True
        clean_pt["not_fixed_because"] = None
        clean_pt["invalid_reason"] = None
        rec = {
            "kind": "load_done",
            "benchmark": "fixed",
            "engine": "resin",
            "conc": int(pt["conc"]),
            "app_id": doc.get("app_id") or res.get("app_id"),
            "error": None,
            "points": [clean_pt],
            "ready_s": res.get("ready_s"),
            "serve_args": None,
            "image": None,
            "gpus": pt.get("gpu_names") or res.get("gpus") or ["NVIDIA H200"] * 4,
            "named_setting": {"name": setting_name, "gate": "passed"},
            "engine_config": res.get("engine_config") or doc.get("overrides") or {},
            "synthetic_al": (doc.get("overrides") or {}).get("synthetic_al", 3.51),
            "resin_src": str(root),
            "fresh_starts": res.get("fresh_starts") or [],
            "timeout_s": None,
            "minutes": res.get("minutes"),
            "wall_minutes": res.get("minutes"),
            "artifacts_dir": rel_art,
            "measured": "measured",
        }
        sha = ledger.append(benchmark_run, "benchmark", rec, root=root)
        appended.append({"conc": int(pt["conc"]), "sha": sha, "tput_per_gpu": clean_pt["tput_per_gpu"]})
    return appended


def launch_preview(setting_name: str, *, conc: str = "16,1", duration: int = 600, timeout: int = 5400, root: Path | None = None) -> int:
    """Run `infra.bench.neon_ds_profile` for a synthesized setting under the isolated 4-GPU cap."""
    root = Path(root) if root else ledger.ROOT
    cmd = [
        sys.executable, "-m", "infra.bench.neon_ds_profile",
        "--setting", setting_name,
        "--mode", "agentx",
        "--conc", conc,
        "--duration", str(duration),
        "--timeout", str(timeout),
    ]
    return subprocess.call(cmd, cwd=str(root))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan")
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    p.add_argument("--setting", default=None)
    p.add_argument("--write", action="store_true", help="write synthesized setting into deepseek_v41.json")

    ev = sub.add_parser("evaluate")
    ev.add_argument("--before", required=True)
    ev.add_argument("--after", required=True)
    ev.add_argument("--record", action="store_true", help="persist derived lessons to state/kb.jsonl")

    a = ap.parse_args(argv)
    if a.cmd == "plan":
        out = plan_next_iteration(a.model, setting=a.setting)
        if a.write and out["changed"]:
            write_setting(out["next_setting"], out["setting_spec"])
        print(json.dumps(out, indent=1))
    elif a.cmd == "evaluate":
        out = evaluate_experiment(Path(a.before), Path(a.after), record=a.record)
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
