"""Read-only endpoints the product app (app/, lane U) needs beyond lane P's /v1 API. Port 8441.

    python3 -m arc.app_api          # http://127.0.0.1:8461

The app reads launcher runs from /v1 (arc/api_v1.py, docs/api.md). This module adds only what /v1 can't serve:
  GET /app/health                  liveness
  GET /app/runs                    runs that are not launcher runs (today: the lead's DeepSeek run, dsv41-h200), as
                                   v1 RunSummary rows
  GET /app/runs/{id}               one such run in the v1 detail shape, plus `extras` (published reference curves,
                                   targets, correctness evidence) that only the lead's ledger records carry
  GET /app/runs/{id}/ledger        any run's ledger records with their hashes, each one re-verified (Audit tab)
  GET /app/live                    whether the inference-observe board (:18310) and collector (:18210) answer

Everything is derived from files on disk at read time: runs/<id>/ledger/*.jsonl (arc.ledger, hash-chained),
runs/dsv41-h200/levers.json, data/infx/dsv41flash_benchmarks.json, state/gpu_leases.jsonl and the shared billing
cache (state/billing_cache.json, never refreshed from here). Nothing here writes anything.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from arc import env as _arc_env  # noqa: F401  (auto-load ~/.config/arc/env)
from arc import local_guard
from arc import accounts, inflections, inkling_app, ledger, live2_app, oneuser_app, quality_app, spend, stages_app
from arc.spec import PHASE_TITLES, PHASES

HOST, PORT = "127.0.0.1", int(os.environ.get("ARC_APP_API_PORT", "8441"))
ROOT = ledger.ROOT
RUNS = ROOT / "runs"
FLAGSHIP = "dsv41-h200"
FLAGSHIP_START = "2026-12-01T19:30:00-0800"  # PLAN.md: this instance started 2026-12-01 19:30 PST
FLAGSHIP_BUDGET = 1000.0  # raised by the owner, 2026-12-03 00:26
H200_USD_PER_H = 4.99  # arc/spec.py GPUS["H200"] list price
# the labels of this run's own GPU jobs; other models' jobs (Inkling, gpt-oss, the launcher's runs) are not its work
FLAGSHIP_LEASE = re.compile(r"^(ds-|lane-bench-dsv41|lane[-_](a|c|d|k|k3|m)[-_]|vllm-ref)")
BOARD = "http://127.0.0.1:18310"
COLLECTOR = "http://127.0.0.1:18210"

app = FastAPI(title="arc app API", version="1")
app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://(127\.0\.0\.1|localhost)(:\d+)?",
                   allow_methods=["GET", "POST"], allow_headers=["*"])
app.add_middleware(accounts.Guard)  # members and roles, when accounts are on (arc/accounts.py, docs/accounts.md)
app.add_middleware(local_guard.LocalOnly)  # outermost: other websites can't drive this API through your browser


def _ts(s) -> float | None:
    if isinstance(s, (int, float)):
        return float(s)
    return spend._ts(s)


def _read_raw(rid: str, stream: str) -> list[dict]:
    """The stream's lines as stored ({rec, prev, sha}); never creates anything."""
    p = RUNS / rid / "ledger" / f"{stream}.jsonl"
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def _recs(rid: str, stream: str) -> list[dict]:
    return [r["rec"] for r in _read_raw(rid, stream)]


def _streams(rid: str) -> list[str]:
    d = RUNS / rid / "ledger"
    return sorted(p.stem for p in d.glob("*.jsonl")) if d.exists() else []


def _numeric_keys(o):
    """The record as its writer hashed it when a dict had integer keys: JSON turns them into strings on the way out,
    which sort differently. Only digit-string keys are converted back."""
    if isinstance(o, dict):
        return {(int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k): _numeric_keys(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_numeric_keys(v) for v in o]
    return o


def _link_ok(prev: str, row: dict) -> tuple[bool, bool]:
    """(the record's link verifies, it verifies only when hashed with its original integer keys). Uses the ledger's own
    row_check when it has one (lane P's fix); the fallback below is the same rule for a ledger module without it."""
    check = getattr(ledger, "row_check", None)
    if check is not None:
        res = check(prev, row)
        return res is not None, res == "numeric_keys"
    if row["prev"] != prev:
        return False, False
    if row["sha"] == hashlib.sha256((prev + ledger._canon(row["rec"])).encode()).hexdigest():
        return True, False
    try:
        alt = json.dumps(_numeric_keys(row["rec"]), sort_keys=True, separators=(",", ":"), default=str)
    except TypeError:  # mixed integer and string keys cannot be sorted: not this case
        return False, False
    return row["sha"] == hashlib.sha256((prev + alt).encode()).hexdigest(), True


_ledger_cache: dict[str, tuple[tuple, dict, list, dict]] = {}


def _ledger(rid: str) -> tuple[dict, list[dict], dict]:
    """The run's ledger read once and checked once: (chain per stream, every record with its link check, head of each
    stream), kept until a ledger file changes. The report asks for several streams at once, and each request used to
    read and check all 6 MB again (2 to 4 s each under load)."""
    d = RUNS / rid / "ledger"
    stamp = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in sorted(d.glob("*.jsonl"))) if d.exists() else ()
    hit = _ledger_cache.get(rid)
    if hit and hit[0] == stamp:
        return hit[1], hit[2], hit[3]
    chain, rows, heads = {}, [], {}
    for s in _streams(rid):
        raw = _read_raw(rid, s)
        prev, ok, numeric = ledger.GENESIS, True, 0
        for i, row in enumerate(raw):
            good, num = _link_ok(prev, row)
            numeric += 1 if (good and num) else 0
            ok = ok and good
            prev = row["sha"]
            r = row["rec"]
            rows.append({"id": f"{s}:{i}", "stream": s, "index": i, "t": _ts(r.get("t")), "kind": r.get("kind"),
                         "summary": str(r.get("summary") or r.get("reason") or r.get("lever") or r.get("text") or
                                        r.get("title") or "")[:300],
                         "sha": row["sha"], "prev": row["prev"], "ok": good, "numeric_keys": num, "rec": r,
                         "_text": json.dumps(r, default=str).lower()})
        chain[s] = {"ok": ok, "records": len(raw), **({"numeric_keys": numeric} if numeric else {})}
        heads[s] = raw[-1]["sha"] if raw else None
    rows.sort(key=lambda r: (r["t"] or 0, r["stream"], r["index"]), reverse=True)
    _ledger_cache[rid] = (stamp, chain, rows, heads)
    return chain, rows, heads


def _verify(rid: str) -> dict:
    return _ledger(rid)[0]


# ---- the lead's DeepSeek run (dsv41-h200) in the v1 shape --------------------------------------------------------
def _published() -> dict:
    """InferenceX's published curves on the same 4x H200 (TP4), from data/infx: the bar for this run."""
    infx_p = ROOT / "data/infx/dsv41flash_benchmarks.json"
    if not infx_p.is_file():
        return {}
    rows = json.loads(infx_p.read_text())
    out: dict[str, dict] = {}
    for r in rows:
        if r["hardware"] != "h200" or not r["benchmark_type"].startswith("agentic") or r.get("num_decode_gpu") != 4:
            continue
        m = r["metrics"]
        e = out.setdefault(r["framework"], {"engine": r["framework"], "date": r.get("date"), "image": r.get("image"),
                                             "tp": r.get("decode_tp"), "spec_method": r.get("spec_method"),
                                             "mode": "official", "points": []})
        e["points"].append({"conc": r["conc"], "p90_intvty": m.get("p90_intvty"), "tput_per_gpu": m.get("tput_per_gpu"),
                            "p90_ttft": m.get("p90_ttft"), "engine": r["framework"], "mode": "official",
                            "duration_s": 3600, "valid": True, "sample": False, "source": "InferenceX (published)",
                            "run_id": f"infx:{r.get('id')}", "date": r.get("date")})
    for e in out.values():
        e["points"].sort(key=lambda p: p["conc"])
    return out


def _point(r: dict, role: str) -> dict:
    mode = str(r.get("mode") or "")
    m = "official" if mode.startswith("official") else "fast" if mode.startswith("fast") else mode or None
    return {"conc": r.get("conc"), "p90_intvty": r.get("p90_intvty"), "tput_per_gpu": r.get("tput_per_gpu"),
            "p90_ttft": r.get("p90_ttft"), "engine": r.get("engine"), "mode": m, "mode_detail": r.get("mode"),
            "duration_s": 3600 if m == "official" else 1200 if m == "fast" else None, "valid": True,
            "tag": r.get("tag"), "t": _ts(r.get("t")), "sample": False, "role": role, "commit": r.get("commit"),
            "run_id": r.get("tag"), "app_id": r.get("app_id"),
            "summary": r.get("summary"), "settings": r.get("settings"),
            # a correction on record: what it says and when; the settings above are as first recorded
            "correction": {"why": r["corrected"], "t": _ts(r.get("corrected_t"))} if r.get("corrected") else None}


def _corrected(pts: list[dict]) -> list[dict]:
    """Points with their recorded corrections applied (kind agentx_point_correction: {tag, conc, mode, why}). The ledger
    is append-only: a wrong label stays on record, and the correction says what it should have been."""
    return inkling_app.corrected(pts)


def _flag_pareto() -> dict:
    # Both sides only from the fixed benchmark (the lead, 2026-12-04): its loads that count (launch.scored_load: measured
    # in full, not a diagnostic), and for the reference also published rows recorded with its own config. The run's own
    # points stream (agentx_point, ref_point) predates the fixed benchmark's lock: shorter or differently set runs, kept
    # in its ledger, never set beside the reference. v0 measurements are shown as mode "v0", labelled, never compared.
    fx = stages_app.fixed_points(FLAGSHIP)
    ref = [p for p in fx if p["role"] == "reference" and (p.get("published") or p.get("scored"))]
    ours_all = [p for p in fx if p["role"] == "ours" and p.get("scored")] + stages_app.v0_points(FLAGSHIP)
    latest: dict[tuple, dict] = {}
    first: dict[tuple, dict] = {}
    for p in sorted(ours_all, key=lambda p: p["t"] or 0):
        k = (p["conc"], p["mode"])
        latest[k] = p
        first.setdefault(k, p)
    return {"axes": {"x": "p90_intvty (tok/s/user)", "y": "tput_per_gpu (tok/s/GPU)"},
            "reference": {"engine": "vllm", "points": sorted(ref, key=lambda p: (p["conc"], p["mode"] or ""))},
            "ours": {"latest": sorted(latest.values(), key=lambda p: p["conc"]),
                     "first": sorted(first.values(), key=lambda p: p["conc"]), "history": ours_all},
            "candidates": [], "goal": {"kind": "pareto", "factor": 2.0, "target": None}}


LEVER_AREA = [  # first match wins; the lead's levers.json has no lane field
    (r"spec-dec|dspark|draft", "specdec"),
    (r"arithmetic", "arith"),
    (r"\bKL\b|fidelity|rope", "fidelity"),
    (r"^K\d|kernel|gemm|mla|indexer|megakernel", "kernels"),
    (r"runtime|host path|rust|c\+\+|step driver", "runtime"),
    (r"fused|fusion|all-reduce|overlap", "step"),
    (r"schedul|prefill|admission|routing|kv tier|kv design|host-dram|collapse", "sched"),
    (r"bring-up|engine|orchestrator|mesh|attention dp|expert tp", "engine"),
]


def _area(title: str) -> str:
    for pat, area in LEVER_AREA:
        if re.search(pat, title, re.I):
            return area
    return "engine"


def _ideas_time() -> float | None:
    """When the list of ideas was last changed (the file's own time: its entries carry none)."""
    try:
        return (RUNS / FLAGSHIP / "levers.json").stat().st_mtime
    except OSError:
        return None


def _flag_levers() -> list[dict]:
    p = RUNS / FLAGSHIP / "levers.json"
    rows = json.loads(p.read_text()) if p.exists() else []
    t = _ts(time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(p.stat().st_mtime))) if p.exists() else None
    return [{"lever": lv.get("lever"), "lane": _area(str(lv.get("lever") or "")), "status": lv.get("status"),
             "evidence": lv.get("evidence"), "owner": lv.get("owner"), "source": "levers.json (lead)",
             "est_gain_pct": None, "phase": None, "regime": None, "history": [], "updated": t} for lv in rows]


def _flag_kernels() -> list[dict]:
    """kar tasks: every kar_task record folds into its task (later fields win); shapes join before and after."""
    tasks: dict[str, dict] = {}
    for r in _recs(FLAGSHIP, "kar"):
        if r.get("kind") != "kar_task":
            continue
        t = tasks.setdefault(r["id"], {"id": r["id"]})
        for k, v in r.items():
            if v is not None and k not in ("kind",):
                t[k] = v
        t["t"] = _ts(r.get("t"))
    out = []
    for t in sorted(tasks.values(), key=lambda t: int(re.sub(r"\D", "", t["id"]) or 0)):
        before = t.get("ref_us") or t.get("standin_us") or {}
        after = t.get("best_us") if isinstance(t.get("best_us"), dict) else {}
        shapes = [{"shape": k, "ref_us": before.get(k), "best_us": after.get(k), "floor_us": None}
                  for k in list(before) + [k for k in after if k not in before]]
        gate = t.get("gate") or {}
        out.append({"id": t["id"], "task": t.get("task"), "op": t.get("title") or t.get("op"), "status": t.get("status"),
                    "ref_us": None, "best_us": None, "floor_us": t.get("floor_us") if not isinstance(
                        t.get("floor_us"), dict) else None, "speedup": None, "speedups": t.get("speedup")
                    if isinstance(t.get("speedup"), dict) else None, "gate": gate, "shapes": shapes,
                    "accumulation": t.get("accumulation"), "error": t.get("error"), "commit": t.get("commit"),
                    "note": t.get("note"), "t": t["t"], "sample": False})
    return out


def _rejoin(items) -> list[str]:
    """A gate's merged list as its items: some were written split at the commas inside their parentheses
    ("lane-k@58e3bb7(vLLM prefill attention", " default on)"); a piece that starts with a space continues the one before."""
    out: list[str] = []
    for m in items or []:
        m = str(m)
        if out and m[:1].isspace():
            out[-1] += "," + m
        else:
            out.append(m)
    return out


def _flag_gates() -> list[dict]:
    """The lead's gates on main: every gate_done (verdict, what it merged, the main commit, its checks), then any
    gate_start that has no gate_done yet (in progress)."""
    a = _recs(FLAGSHIP, "lane_a")
    out = []
    done_tags = set()
    for r in a:
        if r.get("kind") != "gate_done":
            continue
        tag = r.get("tag")
        done_tags.add(tag)
        d = r.get("details") or {}
        checks = d.get("checks") or r.get("checks") or {}
        gsm = checks.get("b_gsm8k") or checks.get("gsm8k")
        fid = checks.get("a_fidelity") or checks.get("fidelity_two_bin")
        merged = _rejoin(r.get("merged"))
        out.append({"request": tag, "lever": "; ".join(merged) or tag,
                    "merged": merged, "main_commit": r.get("main_commit"), "lane": "integration",
                    "state": "judged", "verdict": r.get("verdict"), "reason": r.get("summary"), "note": r.get("note"),
                    "requested": _ts(r.get("t")), "judged": _ts(r.get("t")),
                    "checks": {k: (v.get("pass") if isinstance(v, dict) else v) for k, v in checks.items()},
                    "accuracy": {"eval": "gsm8k", "acc": gsm.get("after"), "pass": gsm.get("pass"),
                                 "n": (gsm.get("n") or {}).get("effective") if isinstance(gsm.get("n"), dict) else gsm.get("n"),
                                 "stderr": gsm.get("stderr"), "before": gsm.get("before"), "floor": gsm.get("floor")}
                    if isinstance(gsm, dict) else None,
                    "fidelity": {"pass": fid.get("pass")} if isinstance(fid, dict) else None,
                    "point": checks.get("c_agentx_c16") if isinstance(checks.get("c_agentx_c16"), dict) else r.get("point")})
    for g in [r for r in a if r.get("kind") == "gate_start" and r.get("tag") not in done_tags]:
        notes = [{"t": _ts(r.get("t")), "text": r.get("note")} for r in a if r.get("kind") == "gate_note" and r.get("tag") == g.get("tag")]
        out.append({"request": g.get("tag"), "lever": "Integration batch: " + ", ".join(str(x).split(" (")[0] for x in g.get("includes") or []),
                    "merged": [], "lane": "integration", "state": "running", "verdict": None,
                    "reason": "In progress.", "requested": _ts(g.get("t")), "judged": None, "notes": notes})
    return out


_CHECK_NAMES = {"a_fidelity": "Fidelity against the gate's baseline", "d_anchor_drift": "Drift from the stage-1 anchor",
                "b_gsm8k": "GSM8K", "c_agentx_c16": "AgentX at 16 users", "op_tests": "Operator tests"}


def _flag_verdicts() -> list[dict]:
    """Lane A's explicit gate_verdict records, newest first: the only source of pass or fail for a fidelity or
    accuracy check. Each says what was judged, the overall verdict, what failed (positions, reasons), GSM8K when
    measured, and the decision."""
    out = []
    for r in _recs(FLAGSHIP, "lane_a"):
        if r.get("kind") != "gate_verdict" or not isinstance(r.get("pass"), bool):
            continue
        label = str(r.get("label") or "")
        short = label.split(" (")[0].split(" on ")[0].split(";")[0].strip()
        failing, gsm = [], None
        for c in r.get("checks") or []:
            if not isinstance(c, dict):
                continue
            name = _CHECK_NAMES.get(c.get("check"), str(c.get("check") or "").replace("_", " "))
            if c.get("check") == "b_gsm8k":
                gsm = {"after": c.get("after"), "before": c.get("before"), "pass": c.get("pass"),
                       "n": (c.get("n") or {}).get("effective") if isinstance(c.get("n"), dict) else c.get("n")}
            if c.get("pass") is False:
                fp = c.get("fixed_positions") or {}
                where = [f"row {p[0]}, position {p[1]}" for p in fp.get("gating_positions") or [] if isinstance(p, list) and len(p) >= 2]
                failing.append({"check": name, "where": where, "reasons": fp.get("reasons") or []})
        out.append({"t": _ts(r.get("t")), "label": label, "short": short, "pass": r["pass"], "commit": r.get("commit"),
                    "after_app": r.get("after_app"), "before_app": r.get("before_app"), "vllm_tag": r.get("vllm_tag"),
                    "failing": failing, "gsm8k": gsm, "decision": r.get("decision"), "summary": r.get("summary")})
    out.sort(key=lambda v: v["t"] or 0, reverse=True)
    return out


def _flag_correctness() -> dict:
    a = _recs(FLAGSHIP, "lane_a")
    out: dict = {"accuracy": [], "fidelity": [], "reference_floor": None, "tests": []}
    gsm = [r for r in a if r.get("kind") == "full_model_4xH200" and (r.get("gsm8k") or {}).get("scores")]
    if gsm:
        g = gsm[-1]["gsm8k"]
        out["accuracy"].append({"eval": "gsm8k", "label": "GSM8K (grade-school math)", "metric": "exact match, strict",
                                "n": (g.get("n_samples") or {}).get("effective"),
                                "acc": g["scores"].get("exact_match,strict-match"),
                                "stderr": g["scores"].get("exact_match_stderr,strict-match"),
                                "reference_acc": None, "floor": 0.90, "floor_source": "PLAN.md default floor",
                                "t": _ts(gsm[-1].get("t")), "commit": gsm[-1].get("commit")})
    par = [r for r in a if r.get("kind") == "parity_noise_floor_analysis"]
    if par:
        p = par[-1]
        o, v = p.get("ours_vs_vllm") or {}, p.get("vllm_vs_itself") or {}
        out["fidelity"] += [
            {"metric": "top1_prompt", "label": "Same top-1 token as vLLM", "unit": "pct", "better": "higher",
             "ours": o.get("prompt_top1_agreement"), "band": v.get("top1_agreement"),
             "band_label": "vLLM against itself", "n": o.get("prompt_tokens"),
             "detail": "prompt tokens; vLLM's band from a shared 7,260-token prefix scored twice"},
            {"metric": "dlogprob_prompt", "label": "Mean log-probability difference", "unit": "num", "better": "lower",
             "ours": o.get("prompt_mean_abs_dlogprob"), "band": v.get("mean_abs_dlogprob"),
             "band_label": "vLLM against itself", "n": o.get("prompt_tokens"),
             "detail": "mean |Δ logprob| on prompt tokens, against vLLM's oracle"},
            {"metric": "top1_continuation", "label": "Same top-1 token, on vLLM's own continuations", "unit": "pct",
             "better": "higher", "ours": o.get("gen_forced_top1_agreement"), "band": None, "band_label": None,
             "n": o.get("gen_forced_tokens"), "detail": "teacher-forced on vLLM's greedy continuations"},
        ]
        out["fidelity_note"] = p.get("note")
        out["fidelity_t"] = _ts(p.get("t"))
    kl = [r for r in a if r.get("kind") == "fidelity_stage1_baseline"]
    if kl:
        rep = kl[-1].get("report") or {}
        vv = ((rep.get("vllm_vs_vllm_duplicate_prompts") or {}).get("kl_two_bin_lower_bound") or {}).get("mean")
        out["fidelity"].append({"metric": "kl_duplicate", "label": "KL divergence on repeated prompts", "unit": "sci",
                                "better": "lower", "ours": kl[-1].get("same_rows_ours_vs_vllm_kl2_mean"), "band": vv,
                                "band_label": "vLLM against itself", "n": None,
                                "detail": "two-bin KL lower bound on the 6 duplicate oracle prompts"})
    fl = [r for r in a if r.get("kind") == "fidelity_vllm_floor"]
    if fl:
        f = fl[-1]
        out["reference_floor"] = {
            "label": "vLLM's own run-to-run variation (KL, top-64)", "t": _ts(f.get("t")),
            "prompt_kl_mean": (f.get("prompt_kl_top64_bins") or {}).get("mean"),
            "decode_kl_mean": ((f.get("decode_path") or {}).get("kl") or {}).get("mean"),
            "top1_agreement": f.get("top1_agreement"), "identical": f.get("bit_identical_positions"),
            "config": f.get("config")}
    for r in a + _recs(FLAGSHIP, "lane_m"):
        if r.get("kind") == "op_tests":
            rep = r.get("report") or []
            out["tests"].append({"t": _ts(r.get("t")), "name": "Operator tests", "selector": r.get("selector") or "all",
                                 "passed": r.get("rc") == 0, "checks": len(rep), "commit": r.get("commit"),
                                 "files": r.get("files")})
    out["tests"].sort(key=lambda x: x["t"] or 0)
    return out


def _latest_t(rid: str) -> float | None:
    ts = [_ts(r.get("t")) for s in _streams(rid) for r in _recs(rid, s)]
    ts = [t for t in ts if t]
    return max(ts) if ts else None


def _flag_spend(leases: list[dict]) -> dict:
    b = spend.billing(refresh=False)
    by_app: dict[str, float] = {}
    left: dict[str, float] = {}  # the apps of product runs, which have their own pages
    hourly: dict[float, float] = {}
    for r in b.get("rows") or []:
        name = str(r.get("description", ""))
        if not name.startswith(spend.OURS) or name.startswith("arc-run-"):
            if name.startswith("arc-run-"):
                left[name] = left.get(name, 0.0) + float(r.get("cost") or 0)
            continue
        c = float(r.get("cost") or 0)
        by_app[name] = by_app.get(name, 0.0) + c
        t = _ts(r.get("interval_start"))
        if t is not None:
            hourly[t] = hourly.get(t, 0.0) + c
    billed_through = max(hourly) + 3600 if hourly else None
    now = time.time()
    est = 0.0
    for v in leases:
        if not v["start"] or v["lost"]:
            continue
        a, e = max(v["start"], billed_through or 0), v["end"] or now
        if e > a:
            est += v["gpus"] * (e - a) / 3600 * H200_USD_PER_H
    billed = sum(by_app.values())
    series, acc = [], 0.0
    for t in sorted(hourly):
        acc += hourly[t]
        series.append({"t": t + 3600, "usd": round(acc, 2)})
    return {"budget_usd": FLAGSHIP_BUDGET, "billed_usd": round(billed, 2), "estimated_usd": round(est, 2),
            "total_usd": round(billed + est, 2), "billed_through": billed_through, "simulated": False,
            "by_app": {k: round(v, 3) for k, v in sorted(by_app.items(), key=lambda kv: -kv[1])}, "series": series,
            "rule": f"every app of ours whose name starts with arc- or lane-, for every model, except the {len(left)} apps of product runs (arc-run-), "
                    f"as billed; then leased GPU time after the last billed hour at ${H200_USD_PER_H} per H200-hour",
            "left_out": {"usd": round(sum(left.values()), 2), "apps": len(left),
                         "largest": [[k, round(v, 2)] for k, v in sorted(left.items(), key=lambda kv: -kv[1])[:3]]},
            "all_usd": round(billed + sum(left.values()), 2),
            "billing_age_s": round(now - b["t"]) if b.get("t") else None, "billing_error": b.get("error"),
            "has_lane_apps": any(str(r.get("description", "")).startswith("lane-") for r in b.get("rows") or [])}


def _flag_phases(pareto: dict, levers: list[dict], kernels: list[dict], gates: list[dict], alive: bool) -> list[dict]:
    """The lead runs this one by hand, so its phases come from the first ledger record that shows each one done."""
    pts, runs_, a = _recs(FLAGSHIP, "points"), _recs(FLAGSHIP, "runs"), _recs(FLAGSHIP, "lane_a")
    start = _ts(FLAGSHIP_START)
    # the lead's run predates the deployment planner (phase 0): its layout was chosen by hand, so that phase is left out
    ph = {n: {"name": n, "title": PHASE_TITLES[n], "state": "pending", "started": None, "ended": None, "summary": None,
              "derived": True} for n in PHASES if n != "plan"}
    full = [r for r in a if r.get("kind") == "full_model_4xH200" and r.get("parity")]
    if full:
        wl = ((full[0].get("startup") or {}).get("ranks") or {}).get("0", {}).get("weight_load") or {}
        host = sum(x.get("bytes") or 0 for x in wl.get("host_engram") or [])
        ph["feasibility"].update(state="done", started=start, ended=start, summary=(
            f"{wl.get('bytes', 0) / 1e9:.1f} GB of weights per GPU on 4× H200; {host / 1e9:.1f} GB of Engram tables kept "
            f"in host memory" if wl else "Fits on 4× H200"))
    done = [r for r in runs_ if r.get("kind") == "vllm_ref_done"]
    if done:
        snap = str((done[0].get("meta") or {}).get("model_path") or "").rstrip("/").split("/")[-1][:8]
        ph["weights"].update(state="done", started=start, ended=_ts(done[0].get("t")),
                             summary=f"Checkpoint {snap} in the shared weight cache" if snap else "In the weight cache")
    orc = [r for r in pts if r.get("kind") == "oracle_recorded"]
    if orc:
        n = ((done[0].get("meta") or {}).get("result") or {}).get("prompts") if done else None
        ph["reference"].update(state="done", started=_ts(runs_[0].get("t")) if runs_ else None, ended=_ts(orc[0].get("t")),
                               summary=f"vLLM recorded reference outputs and log-probabilities on {n} prompts, "
                                       f"up to 114k tokens long" if n else orc[0].get("summary"))
    cal = [r for r in pts if r.get("kind") == "ref_point" and str(r.get("mode", "")).startswith("official")]
    if cal:
        c = cal[0]
        pub = next((p for p in _published().get("vllm", {}).get("points", []) if p["conc"] == c.get("conc")), None)
        within = (f"; within {abs(c['tput_per_gpu'] / pub['tput_per_gpu'] - 1) * 100:.1f}% of the published "
                  f"{pub['tput_per_gpu']:,.0f}") if pub and pub.get("tput_per_gpu") and c.get("tput_per_gpu") else ""
        ph["calibration"].update(state="done", ended=_ts(c.get("t")),
                                 summary=f"vLLM on the official harness at {c.get('conc')} users: "
                                         f"{c.get('tput_per_gpu'):,.0f} tok/s per GPU at {c.get('p90_intvty'):.1f} tok/s per user"
                                         f"{within}",
                                 started=_ts(next((r.get("t") for r in runs_ if r.get("kind") == "vllm_ref_start"
                                                   and r.get("mode") == "agentx"), None)))
    if full:
        p = full[0]["parity"]
        ph["engine"].update(state="done", ended=_ts(full[0].get("t")), started=_ts(a[0].get("t")) if a else None,
                            summary=f"The full model serves on 4× H200 and picks the same top-1 token as vLLM on "
                                    f"{p['prompt_top1_agreement'] * 100:.1f}% of {p['prompt_tokens']:,} prompt tokens")
    # the phase's history: the run's first AgentX measurement from its own points stream, whatever its mode (it is not
    # set beside a reference here; the pareto above holds only the fixed benchmark's loads)
    ours = sorted((_point(r, "ours") for r in _corrected(pts) if r.get("kind") == "agentx_point"
                   and not str(r.get("engine") or "").lower().startswith(("vllm", "sglang"))), key=lambda o: o["t"] or 0)
    if ours:
        o = ours[0]
        ph["accounting"].update(state="done", ended=o["t"], summary=(
            f"First AgentX measurement: {o['tput_per_gpu']:,.0f} tok/s per GPU at {o['p90_intvty']:g} tok/s per user, "
            f"{o['conc']} concurrent users ({o['mode']} mode)"))
    cites = [lv for lv in levers if "winner pass" in str(lv.get("evidence") or "")]
    if cites:
        ph["winner"].update(state="done", summary=f"{len(cites)} planned optimizations come from the unanchored planning pass")
    kts = [k["t"] for k in kernels if k.get("t")]
    first_k = min(kts) if kts else None
    running_k = [k for k in kernels if k.get("status") == "running"]
    if kernels or gates:
        g = gates[-1] if gates else None
        bits = []
        if running_k:
            bits.append(f"Rewriting {len(running_k)} kernel{'s' if len(running_k) != 1 else ''} "
                        f"({', '.join(k['id'] for k in running_k)}).")
        if g and not g["verdict"]:
            bits.append(f"Integration gate {re.sub(r'^gate-batch', 'batch ', str(g['request']))} in progress, last update "
                        f"{time.strftime('%H:%M', time.localtime(g['updated']))}.")
        ph["loop"].update(state="running" if alive else "idle", started=first_k, summary=" ".join(bits) or None)
    return list(ph.values())


def flagship_detail() -> dict:
    pareto = _flag_pareto()
    levers = _flag_levers()
    kernels = _flag_kernels()
    gates = _flag_gates()
    leases = [v for v in spend.lease_rows("") if not v["label"].startswith("run-")]
    own = [v for v in leases if FLAGSHIP_LEASE.match(v["label"])]  # this run's own jobs, not other models' work
    jobs = [v for v in own if v["active"]]
    active = sum(v["gpus"] for v in jobs)
    last = _latest_t(FLAGSHIP)
    alive = active > 0
    phases = _flag_phases(pareto, levers, kernels, gates, alive)
    doing = ", ".join(f"{v['label']} on {v['gpus']} GPU{'s' if v['gpus'] != 1 else ''}" for v in jobs) or None
    for p in phases:  # what is running now, by its lease; older task records do not say that they still run
        if p["name"] == "loop" and p["state"] in ("running", "idle"):
            p["summary"] = f"Running {doing}." if doing else "No job is running."
    cur = next((p for p in phases if p["state"] in ("running", "waiting", "idle")), None) or \
        next((p for p in reversed(phases) if p["state"] != "pending"), phases[0])
    now = time.time()
    gpu_h = sum(v["gpus"] * ((v["end"] or now) - v["start"]) / 3600 for v in own if v["start"] and not v["lost"])
    chain = _verify(FLAGSHIP)
    conc = sorted({p["conc"] for p in pareto["ours"]["history"]}) or [16]
    spec = {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "revision": None, "hardware": {"gpu": "H200", "count": 4},
            "budget_usd": FLAGSHIP_BUDGET, "timeline_h": None,
            "workload": {"kind": "agentx", "mode": "fast", "conc": conc, "duration_s": None, "isl": None, "osl": None},
            "goal": {"kind": "pareto", "factor": 2.0, "target": None}, "reference": "vllm", "dry_run": False,
            "note": "The lead's run: DeepSeek-V4.1-Flash on 4x H200 against InferenceX's published H200 bar"}
    return {
        "api_version": "1.0", "source": "app_api", "id": FLAGSHIP, "model": spec["model"], "hardware": spec["hardware"],
        "budget_usd": FLAGSHIP_BUDGET, "timeline_h": None, "dry_run": False, "workload": spec["workload"],
        "reference": "vllm", "created": _ts(FLAGSHIP_START), "updated": last,
        "status": "running" if alive else "idle", "phase": cur["name"],
        "activity": doing,
        "ideas_updated": _ideas_time(), "phases": phases,
        "spend": _flag_spend(leases),
        "gpus": {"active": active, "gpu_hours": round(gpu_h, 2), "waiting": None},
        "agents": None, "pid_alive": alive, "headline": None, "round": None, "stop": None, "spec": spec,
        "links": {"self": f"/app/runs/{FLAGSHIP}", "board": f"{BOARD}/?plate=2"},
        "feasibility": None, "engine": None, "pareto": pareto, "accounting": {"rows": [], "summary": None, "round": None},
        "signals": None, "loop": {"rounds": [], "stop": None, "stop_rule": None},
        "levers": levers, "kernels": kernels, "gates": gates, "agents_list": [], "decisions": [],
        "ledger": {"ok": all(v["ok"] for v in chain.values()) if chain else None, "streams": chain},
        "extras": {
            "operator": "lead", "published": _published(),
            "published_source": "InferenceX dsv41flash-fp4-h200-*-agentic-dspark, TP4 on 4x H200 (data/infx)",
            "targets": [
                {"id": "T1", "kind": "curve", "factor": 2.0, "of": "vllm",
                 "text": "At least 2x vLLM throughput per GPU at every interactivity level"},
                {"id": "T2", "kind": "x_at_conc", "conc": 1, "x": 700.0,
                 "text": "At least 700 tok/s per user (p90) at 1 concurrent user"},
                {"id": "T3", "kind": "no_collapse", "conc": 128, "text": "No collapse up to 128 concurrent users"},
                {"id": "T4", "kind": "ttft", "text": "First token (p90) as fast as vLLM or faster at every load"}],
            "correctness": _flag_correctness(),
            "verdicts": _flag_verdicts(),
            "quality": quality_app.scores(FLAGSHIP),
            "oneuser": oneuser_app.oneuser(FLAGSHIP),
        },
    }


_detail_cache: dict[str, tuple[float, tuple, dict]] = {}
DETAIL_TTL_S = 10.0   # the pages poll every 15 s; a record written to the ledger refreshes it at once


def cached_flagship_detail() -> dict:
    """flagship_detail(), kept for up to 10 s, or until a file in the run's ledger changes. Building it reads every
    ledger stream (0.6 s on an idle machine, several seconds under load), and both the run list and the run page need it."""
    led = RUNS / FLAGSHIP / "ledger"
    stamp = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in sorted(led.glob("*.jsonl")))
    hit = _detail_cache.get(FLAGSHIP)
    if hit and hit[1] == stamp and time.time() - hit[0] < DETAIL_TTL_S:
        return hit[2]
    d = flagship_detail()
    _detail_cache[FLAGSHIP] = (time.time(), stamp, d)
    return d


def flagship_summary() -> dict:
    d = cached_flagship_detail()
    keep = ("api_version", "source", "id", "model", "hardware", "budget_usd", "timeline_h", "dry_run", "workload",
            "reference", "created", "updated", "status", "activity", "ideas_updated", "phase", "phases", "spend", "gpus", "agents", "pid_alive",
            "headline", "round", "stop", "links")
    s = {k: d[k] for k in keep}
    s["pareto"] = d["pareto"]  # small here; the list row derives its headline from it
    s["extras"] = {"published": d["extras"]["published"]}
    return s


# ---- routes ------------------------------------------------------------------------------------------------------
@app.get("/app/health")
def health() -> dict:
    return {"ok": True, "now": time.time()}


@app.get("/app/runs")
def runs_list() -> dict:
    out = []
    if (RUNS / FLAGSHIP / "ledger").exists():
        try:
            out.append(flagship_summary())
        except Exception as e:  # noqa: BLE001 (one unreadable run must not hide the page)
            out.append({"id": FLAGSHIP, "status": "failed", "error": f"{type(e).__name__}: {e}"[:300]})
    if (RUNS / inkling_app.RUN / "ledger").exists():
        try:
            out.append(inkling_app.summary())
        except Exception as e:  # noqa: BLE001
            out.append({"id": inkling_app.RUN, "status": "failed", "error": f"{type(e).__name__}: {e}"[:300]})
    return {"runs": out, "now": time.time()}


@app.get("/app/runs/{rid}")
def run_detail(rid: str) -> dict:
    if rid == inkling_app.RUN and (RUNS / rid / "ledger").exists():
        chain = _verify(rid)
        return inkling_app.detail({"ok": all(v["ok"] for v in chain.values()) if chain else None, "streams": chain})
    if rid != FLAGSHIP:
        raise HTTPException(404, f"no run {rid!r} here; launcher runs are served by /v1/runs/{rid}")
    return cached_flagship_detail()


@app.get("/app/runs/{rid}/ledger")
def run_ledger(rid: str, stream: list[str] | None = Query(None), offset: int = Query(0, ge=0),
               limit: int = Query(100, ge=1, le=2000), q: str | None = Query(None)) -> dict:
    """Ledger records newest first, each with its hashes and whether its link in the chain checks out."""
    if not re.fullmatch(r"[\w.\-]+", rid) or not (RUNS / rid / "ledger").exists():
        raise HTTPException(404, f"no run {rid!r}")
    chain, rows, heads = _ledger(rid)   # newest first, read and checked once until a ledger file changes
    if stream:
        rows = [r for r in rows if r["stream"] in stream]
    if q:
        ql = q.lower()
        rows = [r for r in rows if ql in r["_text"]]
    return {"id": rid, "ok": all(v["ok"] for v in chain.values()) if chain else None,
            "streams": [{"name": s, **v, "head": heads[s]} for s, v in chain.items()],
            "total": len(rows), "offset": offset,
            "records": [{k: v for k, v in r.items() if k != "_text"} for r in rows[offset:offset + limit]]}


@app.get("/app/runs/{rid}/live")
def run_live(rid: str) -> dict:
    """The live system's timeline (arc/live2_app.py), for the run whose engine it served."""
    if rid != inkling_app.RUN:
        raise HTTPException(404, f"no live system for {rid!r}")
    try:
        return live2_app.live()
    except (OSError, KeyError, ValueError) as e:
        raise HTTPException(503, f"the live system's records could not be read: {type(e).__name__}") from e


@app.get("/app/runs/{rid}/inflections")
def run_inflections(rid: str) -> dict:
    """The run's turning points (arc/inflections.py): decisions that changed the approach, as they reach the main
    deployment. Read from the ledger on every call, so a page that polls it is current."""
    if not re.fullmatch(r"[\w.\-]+", rid) or not (RUNS / rid / "ledger").exists():
        raise HTTPException(404, f"no run {rid!r}")
    return {**inflections.inflections(rid), "now": time.time()}


@app.get("/app/runs/{rid}/stages")
def run_stages(rid: str) -> dict:
    """The run sorted into the owner's stages v0 to v4 (arc/stages_app.py): each stage's records, times and one key
    number with its source, and the steps that needed a person. Cached until a ledger file changes."""
    if not re.fullmatch(r"[\w.\-]+", rid) or stages_app.run_dir(rid) is None:
        raise HTTPException(404, f"no run {rid!r}")
    lock = _stages_locks.setdefault(rid, threading.Lock())
    with lock:   # one computation per run at a time; an answer is kept STAGES_TTL_S while the run's own records stand
        own = stages_app.stages(rid)
        hit = _stages_hit.get(rid)
        if hit and hit[1] is own and time.time() - hit[0] < STAGES_TTL_S:
            return {**hit[2], "now": time.time()}
        pts = stages_app.fixed_points(rid) + results_points(rid)
        ev = stages_app.evidence(rid, own)
        # every box filled from the evidence join (from another run, labelled), the run's own key kept as own_key
        out = {**stages_app.with_evidence(own, ev, pts), "fixed_points": pts, "time_accounting": stages_app.time_accounting(rid), "evidence": ev}
        _stages_hit[rid] = (time.time(), own, out)
        return {**out, "now": time.time()}


STAGES_TTL_S = 15.0
_stages_locks: dict = {}
_stages_hit: dict = {}


@app.get("/app/runs/{rid}/steer")
def run_steer(rid: str) -> JSONResponse:
    """The run's steering state from its own home (arc/steer_proxy.py): proposals, pause, pending requests, nudges."""
    from arc import steer_proxy
    try:
        r = steer_proxy.view(rid)
    except FileNotFoundError:
        raise HTTPException(404, f"no run {rid!r}")
    return JSONResponse(r["body"], status_code=r["status"])


@app.get("/app/runs/{rid}/steer/run")
def run_steer_state(rid: str) -> dict:
    """What the app checks before a steering write: the run's status, phases and when it was made, from its ledger."""
    from arc import steer_proxy
    try:
        return steer_proxy.run_state(rid)
    except FileNotFoundError:
        raise HTTPException(404, f"no run {rid!r}")


@app.post("/app/runs/{rid}/steer/{path:path}")
def run_steer_act(rid: str, path: str, body: dict, x_arc_operator_token: str = Header("")) -> JSONResponse:
    """One steering request, checked and signed by the run's own home's steering code, queued in its control stream;
    the orchestrator applies it at its next checkpoint. Needs the operator token, as the launcher's API does."""
    from arc import steer_proxy
    try:
        r = steer_proxy.act(rid, path, x_arc_operator_token, body or {})
    except FileNotFoundError:
        raise HTTPException(404, f"no run {rid!r}")
    return JSONResponse(r["body"], status_code=r["status"])


@app.get("/app/models")
def models_list() -> dict:
    """The models the Results page covers, by slug (only those with run data on disk)."""
    from arc import model_results, stages_app
    models = [{"slug": k, "model": m, "run": r} for k, (m, r) in model_results.MODELS.items() if stages_app.run_dir(r) is not None]
    if not models:
        models = [{"slug": k, "model": m, "run": r} for k, (m, r) in model_results.MODELS.items()]
    return {"models": models}


@app.get("/app/models/{slug}/deployments")
def model_deployments(slug: str) -> dict:
    """A model's deployments (arc/deployments.py): versions, current, keys (names and ids only), price, usage."""
    from arc import deployments, model_results
    if slug not in model_results.MODELS:
        raise HTTPException(404, f"no model {slug!r}")
    return {**deployments.deployments(model_results.MODELS[slug][0]), "now": time.time()}


def _deploy_write(slug: str, f, *a, **kw) -> JSONResponse:
    from arc import deployments, model_results
    if slug not in model_results.MODELS:
        raise HTTPException(404, f"no model {slug!r}")
    try:
        return JSONResponse(f(model_results.MODELS[slug][0], *a, **kw))
    except deployments.Refused as e:
        return JSONResponse({"detail": e.why}, status_code=e.status)


@app.post("/app/models/{slug}/deployments/price")
def deploy_price(slug: str, body: dict, x_arc_operator_token: str = Header("")) -> JSONResponse:
    """The owner's price per 1M tokens (input, cached input, output), live in the gateway within a minute, recorded."""
    from arc import deployments
    return _deploy_write(slug, deployments.set_price, body or {}, x_arc_operator_token)


@app.post("/app/models/{slug}/deployments/keys")
def deploy_key_add(slug: str, body: dict, x_arc_operator_token: str = Header("")) -> JSONResponse:
    """A new client key, returned once."""
    from arc import deployments
    return _deploy_write(slug, deployments.add_key, body or {}, x_arc_operator_token)


@app.post("/app/models/{slug}/deployments/keys/{key_id}/revoke")
def deploy_key_revoke(slug: str, key_id: str, body: dict, x_arc_operator_token: str = Header("")) -> JSONResponse:
    from arc import deployments
    return _deploy_write(slug, deployments.revoke_key, key_id, body or {}, x_arc_operator_token)


@app.post("/app/models/{slug}/deployments/keys/{key_id}/limits")
def deploy_key_limits(slug: str, key_id: str, body: dict, x_arc_operator_token: str = Header("")) -> JSONResponse:
    """The owner's per-key limits (requests per minute, concurrent requests, tokens per day, dollars per day and month)."""
    from arc import deployments
    return _deploy_write(slug, deployments.set_limits, key_id, body or {}, x_arc_operator_token)


@app.post("/app/models/{slug}/deployments/swap")
def deploy_swap(slug: str, body: dict, x_arc_operator_token: str = Header("")) -> JSONResponse:
    """A swap to a setting the launch rule passes, as a recorded request the launch line carries out."""
    from arc import deployments
    return _deploy_write(slug, deployments.request_swap, body or {}, x_arc_operator_token)


@app.post("/app/models/{slug}/deployments/rollback")
def deploy_rollback(slug: str, body: dict, x_arc_operator_token: str = Header("")) -> JSONResponse:
    """A rollback to the version that served before the current one, as a recorded request."""
    from arc import deployments
    return _deploy_write(slug, deployments.request_swap, body or {}, x_arc_operator_token, rollback=True)


@app.get("/app/models/{slug}/research")
def model_research(slug: str) -> dict:
    """The model's research view, the same one GET /app/research/{slug} serves (arc/research_view.py over
    arc/model_research.py): goal, standing per load, now, experiment log, plan, the roofline and the headroom, what
    needs you, and whether it can ship."""
    from arc import model_results
    from arc import research_view as RV
    if slug not in model_results.MODELS or slug not in RV.MODELS:
        raise HTTPException(404, f"no model {slug!r}")
    return {**RV.research(slug), "now_t": time.time()}


@app.get("/app/models/{slug}/compare")
def model_compare(slug: str, a: str = Query(...), b: str = Query(...)) -> dict:
    """Two settings of one model side by side (arc/compare.py): each load of the sweep against the reference, quality,
    launch verdict, cost, and how their configurations differ."""
    from arc import compare, model_results
    if slug not in model_results.MODELS:
        raise HTTPException(404, f"no model {slug!r}")
    try:
        return compare.compare(slug, a, b)
    except KeyError as e:
        raise HTTPException(404, f"no setting {e.args[0]!r} for {slug}")


@app.get("/app/runs/{rid}/timeline")
def run_timeline_route(rid: str) -> dict:
    """A run's timeline in plain words (arc/run_timeline.py): what happened and when, its state now, what it does next,
    and the measurements operators asked for with where each stands."""
    from arc import run_timeline
    if not re.fullmatch(r"[\w.\-]+", rid):
        raise HTTPException(404, f"no run {rid!r}")
    try:
        return run_timeline.timeline(rid)
    except FileNotFoundError:
        raise HTTPException(404, f"no run {rid!r}")


@app.get("/app/runs/{rid}/agents")
def run_agents(rid: str) -> dict:
    """The agents at work on a run (arc/agents_view.py): lane, lever, state, spend, report, last action."""
    from arc import agents_view
    try:
        return {**agents_view.agents(rid), "now": time.time()}
    except FileNotFoundError:
        raise HTTPException(404, f"no run {rid!r}")


@app.get("/app/insights")
def app_insights() -> dict:
    """Live traffic on the launch endpoint (the gateway's meter), arc/insights.py."""
    from arc import insights
    return insights.insights()


@app.get("/app/research/{slug}")
def research_view(slug: str) -> dict:
    """The autoresearcher's research view of a model (arc/research_view.py): the goal, every load against vLLM and
    the worst one over time, what is being tested and by whom, the experiments, headroom, what needs the owner, and
    whether it ships; every field with its sources."""
    from arc import research_view as RV
    if slug not in RV.MODELS:
        raise HTTPException(404, f"no model {slug!r}; the models: {sorted(RV.MODELS)}")
    return RV.research(slug)


# ---- the launch endpoint's operator views (arc/endpoint_ops.py: the meter's records) ---------------------------------
def _endpoint_model(slug: str) -> str:
    from arc import model_results
    from infra.launcher import launch
    if slug not in model_results.MODELS:
        raise HTTPException(404, f"no model {slug!r}")
    model = model_results.MODELS[slug][0]
    if model != launch.MODEL:
        raise HTTPException(404, f"{model} has no launch endpoint")
    return model


@app.get("/app/models/{slug}/requests")
def endpoint_requests(slug: str, key: str | None = None, release: str | None = None, replica: str | None = None,
                      status: str | None = None, finish_reason: str | None = None, limited: bool | None = None,
                      since: str | None = None, until: str | None = None, before: str | None = None,
                      limit: int = 100) -> dict:
    """The endpoint's request log, newest first, filtered (no text: see the detail route)."""
    from arc import endpoint_ops as E
    _endpoint_model(slug)
    since_v = float(since) if since and since.replace(".", "", 1).isdigit() else since
    until_v = float(until) if until and until.replace(".", "", 1).isdigit() else until
    return {**E.request_log(E.records(), key, release, replica, status, finish_reason, limited, since_v, until_v,
                            before, limit), "now": time.time()}


@app.get("/app/models/{slug}/requests/{request_id}")
def endpoint_request(slug: str, request_id: str, x_arc_operator_token: str = Header(""), by: str = "") -> dict:
    """One request; its prompt and answer only when its key opted in to capture, within the text's retention, and
    to the operator (the token and an owner's name, as writes take them)."""
    from arc import endpoint_ops as E
    from infra.launcher import launch
    _endpoint_model(slug)
    operator = False
    if x_arc_operator_token:
        try:
            accounts.authorise(x_arc_operator_token, by, "reading a request's text")
            operator = True
        except PermissionError as e:
            raise HTTPException(403, str(e)) from e
    recs = E.records()
    r = E.request_detail(recs, request_id, launch.text_records() if operator else None, operator)
    if r is None:
        raise HTTPException(404, f"no request {request_id!r} in the meter")
    return r


@app.get("/app/models/{slug}/usage-export")
def endpoint_usage_export(slug: str, format: str = "json", since: str | None = None, until: str | None = None):
    """Requests, tokens and spend per key and UTC day, from the meter: JSON rows or CSV."""
    from fastapi.responses import PlainTextResponse
    from arc import endpoint_ops as E
    _endpoint_model(slug)
    if format not in ("json", "csv"):
        raise HTTPException(400, "format: json or csv")
    actor = ledger.ACTOR.get() or {}
    out = E.usage_export(E.records(), since, until, format, spend=actor.get("role") != "viewer")
    if format == "csv":
        return PlainTextResponse(out, media_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="{slug}-usage.csv"'})
    return {"rows": out, "columns": list(E.EXPORT_COLUMNS), "source": "the gateway's meter", "now": time.time()}


@app.get("/app/models/{slug}/slo")
def endpoint_slo(slug: str) -> dict:
    """The endpoint's SLO targets and its latest recorded pass (budgets, burn rates, what fires)."""
    from arc import endpoint_ops as E
    _endpoint_model(slug)
    return {"targets": E.slo_targets(), "latest": E.latest_slo(), "now": time.time()}


@app.post("/app/models/{slug}/slo")
def endpoint_slo_set(slug: str, body: dict, x_arc_operator_token: str = Header("")) -> dict:
    """Set the endpoint's SLO targets: {availability, ttft_p90_s, itl_p90_s, by, why} (the operator)."""
    from arc import endpoint_ops as E
    _endpoint_model(slug)
    who = _owner_write(x_arc_operator_token, body)
    try:
        return E.slo_set(body.get("availability"), body.get("ttft_p90_s"), body.get("itl_p90_s"), who,
                         str(body.get("why") or ""))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/app/runs/{rid}/comm")
def run_comm(rid: str) -> dict:
    """A run's collective communication, per recorded window (arc/comm_view.py)."""
    from arc import comm_view
    return {**comm_view.comm(rid), "now": time.time()}


@app.post("/app/models/{slug}/chat")
async def model_chat(slug: str, request: Request):
    """Try it (arc/try_it.py): stream the model's live endpoint's chat completion back to the page, with the owner's key
    added here (never sent to the browser), within this app's own limits."""
    from fastapi.responses import StreamingResponse
    from arc import model_results, try_it
    if slug not in model_results.MODELS:
        raise HTTPException(404, f"no model {slug!r}")
    model, run = model_results.MODELS[slug]
    live = model_results._live(run, model)
    url = live.get("url") if (live.get("live") or live.get("serving")) else None
    if not url:
        raise HTTPException(409, "no endpoint serves this model: the launch endpoint's newest record is not the current release")
    key = try_it.owner_key()
    if not key:
        raise HTTPException(503, "no owner key for the endpoint in state/launch_keys.json")
    try:
        payload = try_it.clean(await request.json())
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))
    wait = try_it.admit()
    if wait is not None:
        raise HTTPException(429, f"too many requests from the app: try again in {wait:g} s", headers={"Retry-After": str(int(wait) + 1)})
    return StreamingResponse(try_it.stream(url, key, payload, None), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/app/models/{slug}/results")
def model_results_route(slug: str) -> dict:
    """A model's results for the customer (arc/model_results.py): ours against the reference engine on the standard
    benchmark, every metric with its record, quality per setting, what the app did, what is live."""
    from arc import model_results
    try:
        return {**model_results.results(slug), "now": time.time()}
    except KeyError:
        raise HTTPException(404, f"no model {slug!r}")


@app.get("/app/models/{slug}/insights")
def model_insights_route(slug: str) -> dict:
    """The Insights screen (lane U): live traffic of the model's launch endpoint from the gateway's metering, per hour
    (requests, errors, new prompt tokens, context depth, output tokens, requests in flight, cache hit rate), latency
    percentiles, errors by status, cost per 1M tokens from the bill, and the traffic-shift status (arc/live/traffic.py)."""
    from arc import model_results
    from arc.live import traffic
    if slug not in model_results.MODELS:
        raise HTTPException(404, f"no model {slug!r}")
    return traffic.insights_for_model(model_results.MODELS[slug][0])


def _owner_write(token: str, body: dict) -> str:
    """A write route's check, as steering's (accounts.authorise): the signed-in member, or before accounts the operator
    token and an owner's name (`by`). Returns who."""
    try:
        return accounts.authorise(token, str((body or {}).get("by") or ""), "this write")
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e


# ---- accounts and roles (arc/accounts.py, docs/accounts.md) -----------------------------------------------------------
def _member() -> dict:
    a = ledger.ACTOR.get()
    if not (a and a.get("member")):
        raise HTTPException(401, "sign in: accounts are off until bootstrap, or no member is signed in")
    return a


def _denied(e: accounts.Denied):
    return HTTPException(e.status, str(e))


@app.get("/app/me")
def me() -> dict:
    """Who is signed in, their role and their tokens (ids only); accounts off: says so."""
    a = ledger.ACTOR.get()
    if not (a and a.get("member")):
        return {"signed_in": False, "accounts": accounts.enabled()}
    m = accounts.members().get(a["member"]) or {}
    return {"signed_in": True, "accounts": True, "member": accounts.public(m), "via": a.get("via"),
            "tokens": accounts.tokens_of(a["member"]),
            "redacted": "every spend, cost, price and bill field is left out for a viewer" if a["role"] == "viewer"
            else None}


@app.post("/app/me/tokens")
def me_token_create() -> dict:
    """A new personal token, shown once."""
    return accounts.create_token(_member()["member"])


@app.post("/app/me/tokens/{tid}/revoke")
def me_token_revoke(tid: str) -> dict:
    try:
        return accounts.revoke_token(_member()["member"], tid)
    except accounts.Denied as e:
        raise _denied(e) from e


@app.post("/app/session")
def session_start(body: dict) -> JSONResponse:
    """Sign in with a personal token: a session cookie (HttpOnly, SameSite=Strict, 12 h) and its CSRF value, which
    every write from the session sends as X-Arc-CSRF."""
    try:
        s = accounts.sign_in(str((body or {}).get("token") or ""))
    except accounts.Denied as e:
        raise _denied(e) from e
    r = JSONResponse({"member": s["member"], "csrf": s["csrf"], "expires_s": s["expires_s"]})
    r.set_cookie(accounts.COOKIE, s["session"], max_age=s["expires_s"], httponly=True, samesite="strict", path="/")
    return r


@app.post("/app/session/end")
def session_end(request: Request) -> JSONResponse:
    accounts.sign_out(request.cookies.get(accounts.COOKIE) or "")
    r = JSONResponse({"signed_out": True})
    r.delete_cookie(accounts.COOKIE, path="/")
    return r


@app.get("/app/org")
def org_view() -> dict:
    return {"org": accounts.org(), "accounts": accounts.enabled(), "roles": list(accounts.ROLES),
            "open_questions": "docs/accounts.md, Open questions for the owner"}


@app.post("/app/org")
def org_set(body: dict) -> dict:
    return {"org": accounts.set_org(str((body or {}).get("name") or ""), _member()["name"])}


@app.post("/app/org/bootstrap")
def org_bootstrap(body: dict, x_arc_operator_token: str = Header("")) -> dict:
    """The first admin, once, with the operator token; the legacy owners become engineers. Every token is shown once."""
    b = body or {}
    try:
        return accounts.bootstrap(x_arc_operator_token, str(b.get("email") or ""), str(b.get("name") or "owner"),
                                  str(b.get("org") or "default"))
    except accounts.Denied as e:
        raise _denied(e) from e


@app.get("/app/org/members")
def org_members() -> dict:
    return {"members": [accounts.public(m) for m in accounts.members().values()]}


@app.post("/app/org/members")
def org_member_add(body: dict) -> dict:
    """Add a member, active at once; their first token is shown once to the admin (no invitation mail)."""
    b = body or {}
    try:
        return accounts.add_member(str(b.get("email") or ""), str(b.get("name") or ""), str(b.get("role") or ""),
                                   _member()["name"])
    except accounts.Denied as e:
        raise _denied(e) from e


@app.post("/app/org/members/{mid}")
def org_member_change(mid: str, body: dict) -> dict:
    """Set a member's role ({"role"}), or remove them ({"remove": true}): their tokens and sessions stop at once."""
    b = body or {}
    try:
        return accounts.change_member(mid, _member()["name"], role=b.get("role"), remove=bool(b.get("remove")))
    except accounts.Denied as e:
        raise _denied(e) from e


@app.get("/app/audit")
def audit_view(since: str | None = None, member: str | None = None, run: str | None = None,
               limit: int = Query(500, ge=1, le=5000)) -> dict:
    """Every record a signed-in member's request wrote, across runs, each with its ledger line."""
    return {"records": accounts.audit(since, member, run, limit)}


@app.get("/app/openapi.json")
def openapi_all() -> dict:
    """One OpenAPI 3.1 document for every route the app's screens use: the launcher (/v1), this API (/app) and the
    launch endpoint, with the auth each needs (arc/openapi.py)."""
    from arc import openapi
    return openapi.document()


@app.get("/app/capacity")
def capacity_view(hours: float = Query(24.0, ge=1.0, le=24.0 * 14)) -> dict:
    """Every GPU and what holds it (class, run or setting, since when), the queue in the lease system's order with
    decide()'s reason for each want, reservations, per-class totals, and `hours` of history (GPU-hours by class and
    model, idle GPU-hours while wants waited), from state/gpu_leases.jsonl (arc/capacity.py)."""
    from arc import capacity
    return capacity.snapshot(hours=hours)


@app.get("/app/alerts")
def alerts_view() -> dict:
    """Alert rules (built-in and the owner's), every subject's current state (ok, firing, resolved), and the history
    of state changes, all from the ledger (arc/alerts.py; run app-alerts)."""
    from arc import alerts
    return alerts.view()


@app.post("/app/alerts")
def alerts_set_rule(body: dict, x_arc_operator_token: str = Header("")) -> dict:
    """Create or replace a rule: {by, why, alert, scope, target, window_min, param, enabled, id}."""
    from arc import alerts
    by = _owner_write(x_arc_operator_token, body)
    try:
        return alerts.set_rule({**body, "by": by})
    except alerts.Invalid as e:
        raise HTTPException(422, str(e))


@app.post("/app/alerts/evaluate")
def alerts_evaluate(body: dict, x_arc_operator_token: str = Header("")) -> dict:
    """Evaluate every rule now: the state changes, recorded and delivered."""
    from arc import alerts
    _owner_write(x_arc_operator_token, body)
    return alerts.evaluate()


@app.get("/app/notifications")
def notifications_view() -> dict:
    """Subscriptions (channel, URL, alert kinds; never their secrets) and the delivery log."""
    from arc import alerts
    return {"subscriptions": alerts.subscriptions(), "deliveries": alerts.deliveries(), "channels": alerts.CHANNELS,
            "now": time.time()}


@app.post("/app/notifications")
def notifications_subscribe(body: dict, x_arc_operator_token: str = Header("")) -> dict:
    """A subscription: {by, channel (webhook|slack|email), url, events, to}. Its signing secret is returned once."""
    from arc import alerts
    by = _owner_write(x_arc_operator_token, body)
    try:
        return alerts.subscribe({**body, "by": by})
    except alerts.Invalid as e:
        raise HTTPException(422, str(e))


@app.post("/app/notifications/{sid}")
def notifications_enable(sid: str, body: dict, x_arc_operator_token: str = Header("")) -> dict:
    """Turn a subscription off or on: {by, enabled}."""
    from arc import alerts
    by = _owner_write(x_arc_operator_token, body)
    try:
        return alerts.set_enabled(sid, bool(body.get("enabled")), by)
    except alerts.Invalid as e:
        raise HTTPException(404, str(e))


@app.get("/app/runs/{rid}/v2")
def run_v2(rid: str) -> dict:
    """The kernel loop as the v2 page reads it (arc/stage_pages.py): ranking, rounds, candidates, checks, verdicts, gaps."""
    from arc import stage_pages
    if stages_app.run_dir(rid) is None:
        raise HTTPException(404, f"no run {rid!r}")
    return {**stage_pages.v2(rid), "now": time.time()}


@app.get("/app/runs/{rid}/v3")
def run_v3(rid: str) -> dict:
    """The overhead loop as the v3 page reads it (arc/stage_pages.py): sites, drill-downs, lever gates."""
    from arc import stage_pages
    if stages_app.run_dir(rid) is None:
        raise HTTPException(404, f"no run {rid!r}")
    return {**stage_pages.v3(rid), "now": time.time()}


def results_points(rid: str) -> list[dict]:
    """The points of the results runs built by hand (the DeepSeek flagship, the Inkling results run) for a run of the same
    model on the same machine, standard and development alike, each with its run: a stage run's page shows them,
    labelled, instead of an empty box (a results run's own points too: its v4 answer is worked out from them)."""
    out = []
    for other, _d in stages_app._same_machine_runs(rid):
        if other not in (FLAGSHIP, inkling_app.RUN):
            continue
        try:
            p = run_detail(other).get("pareto") or {}
        except Exception:  # noqa: BLE001 - a results run that cannot be read must not take this run's page down
            continue
        for role, lst in (("ours", (p.get("ours") or {}).get("latest", []) + (p.get("ours") or {}).get("history", [])),
                          ("reference", (p.get("reference") or {}).get("points", []))):
            seen = set()
            for x in lst:
                k = (x.get("tag"), x.get("conc"), x.get("mode"), x.get("tput_per_gpu"))
                if k in seen:
                    continue
                seen.add(k)
                out.append({**x, "role": role, "run_id": other, "source": f"runs/{other}/ledger/points.jsonl"})
    return out


@app.get("/app/runs/{rid}/parallelism")
def run_parallelism(rid: str) -> dict:
    """The layout analysis for the v0.5 page (arc.parallelism/1): the run's own, else the newest for the same model on
    the same machine, named as such."""
    if not re.fullmatch(r"[\w.\-]+", rid) or stages_app.run_dir(rid) is None:
        raise HTTPException(404, f"no run {rid!r}")
    out = stages_app.parallelism(rid)
    if out is None:
        raise HTTPException(404, f"run {rid!r} has no layout analysis yet (artifacts/parallelism.json)")
    return out


@app.get("/app/runs/{rid}/profiles")
def run_profiles(rid: str) -> dict:
    """The profiler's scenarios for the v1 page: the newest profile of the same model on the same machine."""
    if not re.fullmatch(r"[\w.\-]+", rid) or stages_app.run_dir(rid) is None:
        raise HTTPException(404, f"no run {rid!r}")
    out = stages_app.profiles(rid)
    if out is None:
        raise HTTPException(404, f"no profile of this model on this machine yet (runs/<id>/profile/<batch>/)")
    return out


@app.get("/app/detached")
def detached_jobs() -> dict:
    """Modal calls nobody has collected or stopped, in every run home (infra/launcher/detached.py open_calls: whether a
    driver is alive, until when the app can run at most), and the GPU leases: the active ones, and those of the last
    24 hours whose owner is gone without releasing them. A job running without its driver or its lease shows here."""
    try:   # through sys.modules, so a checkout (or a test) without the module is answered, whatever was imported before
        detached = importlib.import_module("infra.launcher.detached")
    except ImportError:
        return {"available": False, "why": "infra/launcher/detached.py is not on this checkout yet", "open_calls": [],
                "leases": [], "now": time.time()}
    now = time.time()
    leases = [{k: r[k] for k in ("id", "label", "gpus", "start", "active", "lost")} for r in spend.lease_rows("")
              if r["active"] or (r["lost"] and r["start"] and now - r["start"] < 24 * 3600)]
    return {"available": True, "open_calls": detached.open_calls(stages_app.homes()), "leases": leases, "now": now}


@app.get("/app/stage-runs")
def stage_runs() -> dict:
    """The runs the stage page shows: the flagship runs, and every run the app started for a stage (in any home that
    ARC_APP_HOMES lists)."""
    with _runs_lock:   # one computation at a time; callers within RUNS_TTL_S share its answer
        if _runs_hit[0] is None or time.time() - _runs_hit[0] > RUNS_TTL_S:
            _runs_hit[:] = [time.time(), stages_app.runs()]
        return {"runs": _runs_hit[1], "now": time.time()}


def _warm_loop() -> None:
    """Keep every run's pages computed (ARC_APP_WARM=1): live runs write all the time, and a page asked for just after a
    write would otherwise pay for recomputing its model's runs (once up to a minute under load). A pass over the run list
    and each run's stages every WARM_S seconds; a cache hit costs little."""
    while True:
        try:
            ids = [r["id"] for r in stage_runs()["runs"]]
            for rid in ids:
                try:
                    run_stages(rid)
                except Exception:  # noqa: BLE001 - one run that cannot be read never stops the others
                    pass
        except Exception:  # noqa: BLE001
            pass
        time.sleep(WARM_S)


WARM_S = 20.0
if os.environ.get("ARC_APP_WARM") == "1":
    threading.Thread(target=_warm_loop, daemon=True, name="warm-pages").start()


RUNS_TTL_S = 10.0
_runs_lock = threading.Lock()
_runs_hit: list = [None, None]


def _up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.5) as r:
            return r.status < 500
    except urllib.error.HTTPError as e:  # it answered
        return e.code < 500
    except Exception:  # noqa: BLE001
        return False


@app.get("/app/live")
def live() -> dict:
    return {"board": {"url": BOARD, "up": _up(BOARD + "/")},
            "collector": {"url": COLLECTOR, "up": _up(COLLECTOR + "/")},
            "view": f"{BOARD}/?ws=ws://127.0.0.1:18210/ws", "now": time.time()}


_running_forge_cycles: dict[str, dict] = {}


@app.get("/app/forge/overview")
def forge_overview(
    hw: str = Query("H200"),
    model: str = Query("deepseek-ai/DeepSeek-V4.1-Flash"),
    gpus: int = Query(4, ge=1, le=256),
    interconnect: str = Query("nvlink"),
) -> dict:
    """Live v0->v4 lifecycle, SoL roofline, dynamic M1..M10 milestones, Oracle verdicts, Playbooks & Rule Engine."""
    from arc import autonomous_forge, forge_megakernel, midstate_oracle, roofline

    try:
        roofline.ensure_model_registered(model)
        ov = autonomous_forge.forge_overview(hw, model_id=model, max_gpus=gpus, interconnect=interconnect)
    except (KeyError, ValueError, LookupError) as exc:
        raise HTTPException(400, str(exc)) from exc
    oracle_history = []
    if forge_megakernel.FORGE_STATE_PATH.exists():
        try:
            oracle_history = json.loads(forge_megakernel.FORGE_STATE_PATH.read_text()).get("oracle_history") or []
        except (OSError, ValueError):
            oracle_history = []
    # Auto-ingest any recent Tier-1 Mid-State Oracle artifacts from state/resin_gpu_tests/
    seen_art = {h.get("source_artifact") for h in oracle_history if isinstance(h, dict)}
    gpu_test_dir = ROOT / "state" / "resin_gpu_tests"
    if gpu_test_dir.exists():
        cand_files = sorted(
            [*gpu_test_dir.glob("neon-*oracle*.json"), *gpu_test_dir.glob("forge-*.json")],
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        )[:12]
        for p in cand_files:
            rel = str(p.relative_to(ROOT))
            if rel in seen_art:
                continue
            try:
                v = midstate_oracle.parse_gpu_test_artifact(p)
                if v.checks:
                    oracle_history.insert(0, {**v.to_dict(), "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(p.stat().st_mtime))})
                    seen_art.add(rel)
            except Exception:  # noqa: BLE001
                continue
    # Include live & completed Forge coding-agent cycles (prioritize real non-dry-run runs over test dry runs)
    cycles = list(_running_forge_cycles.values())
    seen_cid = {c.get("cycle_id") for c in cycles}
    real_cycles: list[dict] = []
    dry_cycles: list[dict] = []
    if autonomous_forge.FORGE_RUNS_DIR.exists():
        for p in sorted(autonomous_forge.FORGE_RUNS_DIR.glob("*/cycle.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                rec = json.loads(p.read_text())
                if rec.get("cycle_id") in seen_cid:
                    continue
                if rec.get("dry_run"):
                    dry_cycles.append(rec)
                else:
                    real_cycles.append(rec)
            except (OSError, ValueError):
                pass
    cycles.extend((real_cycles or dry_cycles)[:12])
    from arc import cache_governor
    gov = cache_governor.governor_overview()
    return {
        **ov,
        "oracle_history": oracle_history,
        "cycles": cycles,
        "governor": gov,
        "formal_verification": gov.get("formal_verification"),
        "now": time.time(),
    }


@app.get("/app/governor/status")
def governor_status(refresh: bool = Query(False)) -> dict:
    """Autonomous Production Cache, Cost-Basis & Overload Governor + Tier 0.5 Formal Proof Certificate."""
    from arc import cache_governor
    return cache_governor.governor_overview(refresh_formal=refresh)


@app.post("/app/governor/policy")
async def governor_update_policy(req: Request) -> dict:
    """Update a deployment's live autonomous governor controls, gated by Tier 0.5 Z3 formal verification."""
    from arc import cache_governor
    body = await req.json()
    model = str(body.get("model") or "").strip()
    if not model:
        raise HTTPException(400, "model is required")
    patch = body.get("patch") if isinstance(body.get("patch"), dict) else body
    try:
        return cache_governor.update_policy_control(model, patch)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.post("/app/governor/simulate")
async def governor_simulate(req: Request) -> dict:
    """Simulate a production cache/overload regime through the autonomous governor & hysteresis engine."""
    from arc import cache_governor
    body = await req.json()
    scenario = str(body.get("scenario") or "sustained_overload").strip()
    return cache_governor.simulate_load_scenario(
        scenario,
        model=str(body.get("model") or "deepseek-ai/DeepSeek-V4.1-Flash"),
        sustained_windows=int(body.get("sustained_windows") or 3),
        kv_slab_use=body.get("kv_slab_use"),
        evictions=body.get("evictions"),
        p90_ttft_s=body.get("p90_ttft_s"),
        replica_hit_skew=body.get("replica_hit_skew"),
    )


@app.get("/app/formal/status")
def formal_status() -> dict:
    """Current Tier 0.5 Formal Verification Certificate (Cache/GDN/KV + Multi-Rank Collectives & Reordering)."""
    from arc import cache_governor
    return cache_governor.governor_overview(refresh_formal=False)["formal_verification"]


@app.post("/app/formal/verify")
def formal_verify_run() -> dict:
    """Execute the live Tier 0.5 Formal Verification suite (12 Z3 SMT UNSAT + 14 Canaries + PTX Scanner + 0-ULP Oracles)."""
    from arc import cache_governor
    return cache_governor.governor_overview(refresh_formal=True)["formal_verification"]


@app.get("/app/formal/collective")
def formal_collective_status() -> dict:
    """Multi-Rank Collective & Megakernel Reordering Formal Certificate + Static PTX Scanner + Tier 2.5 TensorLean hook."""
    from arc import cache_governor
    fv = cache_governor.governor_overview(refresh_formal=False)["formal_verification"]
    return fv.get("collective_verification") or {}


@app.post("/app/formal/scan")
async def formal_scan_kernel(req: Request) -> dict:
    """Run deterministic Static PTX / Triton / CUDA Determinism & Memory-Scope Scanner on candidate kernel source."""
    from arc import collective_verify
    body = await req.json()
    source = str(body.get("source") or "")
    filename = str(body.get("filename") or "<candidate.cu>")
    if not source.strip():
        raise HTTPException(400, "source is required")
    return collective_verify.scan_kernel_source(source, filename)


@app.get("/app/roadmap")
def roadmap_view() -> dict:
    """Published v1.0 launch checklist & prioritized P0/P1/P2 engineering roadmap."""
    from arc import roadmap
    return roadmap.roadmap_payload()


@app.get("/app/targets")
def targets_view() -> dict:
    """Compiled per-(model, hardware, count, regime) targets under targets/ with live H200 telemetry and policy validation."""
    from arc import targets_api
    return targets_api.targets_payload()


@app.get("/app/targets/{target_id:path}/forward-pass")
def target_forward_pass(target_id: str) -> dict:
    """Nsight-style CUPTI forward-pass operator timeline (Decode b=1/b=16 + Prefill) for a compiled target."""
    from arc import step_profiles
    tid = target_id.replace("~", "/")
    try:
        return step_profiles.forward_pass_for_target(tid)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/app/targets/{target_id:path}/evolution")
def target_evolution(target_id: str) -> dict:
    """Chronological profiling-driven discovery story (v1 -> shipped, including real dead-ends) for a target."""
    from arc import step_profiles
    tid = target_id.replace("~", "/")
    try:
        return step_profiles.evolution_for_target(tid)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/app/runs/{rid}/kernel-profiles")
def run_kernel_profiles_view(rid: str) -> dict:
    """Agent-written per-subsystem kernel profiles (`runs/<rid>/results/*/*/outputs/results/profile.json`)."""
    if not re.fullmatch(r"[\w.\-]+", rid):
        raise HTTPException(400, "invalid run id")
    from arc import step_profiles
    return step_profiles.run_kernel_profiles(rid)


_TRAFFIC_POLICY_DEFAULT = {
    "window_minutes": 30,
    "hysteresis_windows": 3,
    "shape_shift_ratio": 1.5,
    "canary_max_share_pct": 10,
    "auto_switch_existing_build": False,
    "auto_compile_new_regime": False,
    "require_human_approval": True,
    "accuracy_guard_pts": 0.5,
}


@app.get("/app/traffic-policy")
def get_traffic_policy() -> dict:
    """Read persisted traffic-drift observation window X and static-build switching policy."""
    p = ROOT / "state" / "traffic_policy.json"
    out = dict(_TRAFFIC_POLICY_DEFAULT)
    if p.is_file():
        try:
            saved = json.loads(p.read_text())
            if isinstance(saved, dict):
                out.update(saved)
        except (OSError, json.JSONDecodeError):
            pass
    return out


@app.post("/app/traffic-policy")
async def save_traffic_policy(req: Request) -> dict:
    """Persist user-configured traffic window X and regime build switching rules."""
    body = await req.json()
    cur = get_traffic_policy()
    if "window_minutes" in body:
        cur["window_minutes"] = max(5, min(1440, int(body["window_minutes"])))
    if "hysteresis_windows" in body:
        cur["hysteresis_windows"] = max(1, min(24, int(body["hysteresis_windows"])))
    if "shape_shift_ratio" in body:
        cur["shape_shift_ratio"] = round(max(1.1, min(10.0, float(body["shape_shift_ratio"]))), 2)
    if "canary_max_share_pct" in body:
        cur["canary_max_share_pct"] = max(1, min(50, int(body["canary_max_share_pct"])))
    for bkey in ("auto_switch_existing_build", "auto_compile_new_regime", "require_human_approval"):
        if bkey in body:
            cur[bkey] = bool(body[bkey])
    if "accuracy_guard_pts" in body:
        cur["accuracy_guard_pts"] = round(max(0.1, min(2.0, float(body["accuracy_guard_pts"]))), 2)
    cur["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    p = ROOT / "state" / "traffic_policy.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cur, indent=2) + "\n")
    return cur


@app.post("/app/forge/run-cycle")
async def forge_run_cycle(req: Request) -> dict:
    """Launch an autonomous ForgeMegakernel coding-agent cycle in an isolated git worktree."""
    from arc import autonomous_forge

    body = await req.json()
    proposal = str(body.get("proposal") or "").strip()
    if not proposal:
        raise HTTPException(400, "proposal is required")
    backend = str(body.get("backend") or "auto").strip()
    setting = str(body.get("setting") or "neon-tp4-v13").strip()
    dry_run = bool(body.get("dry_run", False))
    run_oracle = bool(body.get("run_oracle", False))
    max_attempts = max(1, min(3, int(body.get("max_attempts", 1))))

    if dry_run:
        return autonomous_forge.run_autonomous_cycle(
            proposal, backend=backend, setting_name=setting, dry_run=True
        )

    job_id = f"{proposal}-{time.strftime('%m%d-%H%M%S')}"
    stub = {
        "cycle_id": job_id,
        "proposal_id": proposal,
        "milestone": "Forge",
        "backend": backend,
        "dry_run": False,
        "status": "running",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "attempts": [],
    }
    _running_forge_cycles[job_id] = stub

    def _worker() -> None:
        try:
            res = autonomous_forge.run_autonomous_cycle(
                proposal, backend=backend, setting_name=setting,
                dry_run=False, run_oracle=run_oracle, max_attempts=max_attempts,
            )
            _running_forge_cycles.pop(job_id, None)
            _running_forge_cycles[res["cycle_id"]] = res
        except Exception as exc:  # noqa: BLE001
            stub["status"] = "error"
            stub["error"] = str(exc)

    threading.Thread(target=_worker, daemon=True, name=f"forge-{job_id}").start()
    return {"started": True, "cycle": stub}


@app.post("/app/forge/register-model")
async def forge_register_model(req: Request) -> dict:
    """Register ANY HuggingFace model live from its config.json and return instant v0.5 SoL + parallelism + M1..M10 plan."""
    from dataclasses import asdict
    from arc import forge_megakernel, roofline

    body = await req.json()
    model_id = str(body.get("model") or "").strip()
    if not model_id or "/" not in model_id:
        raise HTTPException(400, "model must be a HuggingFace repo ID like organisation/model")
    hw = str(body.get("hw") or "H200").strip()
    gpus = max(1, min(256, int(body.get("gpus", 4))))
    interconnect = str(body.get("interconnect") or "nvlink").strip()
    cfg = body.get("config")
    try:
        spec = (
            roofline.register_model_from_hf(model_id, cfg, persist=True)
            if isinstance(cfg, dict)
            else roofline.ensure_model_registered(model_id)
        )
        par = roofline.plan_parallelism(model_id, hw, max_gpus=gpus, interconnect=interconnect)
        milestones = forge_megakernel.synthesize_milestones(
            model_id=model_id, hw_name=hw, max_gpus=gpus, interconnect=interconnect
        )
    except (KeyError, ValueError, LookupError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "model": model_id,
        "spec": asdict(spec),
        "parallelism": par,
        "milestones": milestones,
        "models_supported": sorted(roofline.MODEL_SPECS.keys()),
    }


@app.get("/app/forge/cycle-diff")
def forge_cycle_diff(cycle_id: str = Query(...)) -> dict:
    """Inspect an autonomous Forge cycle's exact git diff, agent reasoning log, and brief."""
    from arc import autonomous_forge

    if "/" in cycle_id or ".." in cycle_id:
        raise HTTPException(400, "invalid cycle_id")
    try:
        return autonomous_forge.get_cycle_artifacts(cycle_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/app/forge/promote-cycle")
async def forge_promote_cycle(req: Request) -> dict:
    """Promote a verified worktree patch onto the checkout with automatic Tier-0 re-check & auto-revert on failure."""
    from arc import autonomous_forge

    body = await req.json()
    cycle_id = str(body.get("cycle_id") or "").strip()
    if not cycle_id or "/" in cycle_id or ".." in cycle_id:
        raise HTTPException(400, "valid cycle_id is required")
    return autonomous_forge.promote_cycle(cycle_id)


@app.post("/app/forge/contribute")
async def forge_contribute_to_main(req: Request) -> dict:
    """User-approved contribution of a verified agent kernel patch to `main` (shared Kernel Factory + KB)."""
    from arc import autonomous_forge

    body = await req.json()
    cycle_id = str(body.get("cycle_id") or "").strip()
    if not cycle_id or "/" in cycle_id or ".." in cycle_id:
        raise HTTPException(400, "valid cycle_id is required")
    return autonomous_forge.contribute_to_kernel_factory(
        cycle_id,
        contributor=str(body.get("contributor") or "user_deployment"),
        notes=str(body.get("notes") or ""),
    )


@app.get("/app/forge/loops")
def forge_loops(limit: int = Query(15, ge=1, le=100)) -> dict:
    """List autonomous multi-round Forge outer loops and their live step-by-step event traces."""
    from arc import autonomous_forge

    return {"loops": autonomous_forge.list_forge_loops(limit=limit)}


@app.post("/app/forge/loop/start")
async def forge_loop_start(req: Request) -> dict:
    """Start a hands-free multi-round Arc Forge outer loop (Diagnose -> Code -> Tier-0 -> Tier-1 Oracle -> Promote -> Synthesize v(N+1))."""
    import subprocess
    import sys

    from arc import autonomous_forge

    body = await req.json()
    setting = str(body.get("setting") or "neon-tp4-v13").strip()
    model = str(body.get("model") or "deepseek-ai/DeepSeek-V4.1-Flash").strip()
    hw = str(body.get("hw") or "H200").strip()
    backend = str(body.get("backend") or "auto").strip()
    max_rounds = max(1, min(10, int(body.get("max_rounds", 3))))
    max_attempts = max(1, min(3, int(body.get("max_attempts", 1))))
    policy = str(body.get("contribute_policy") or "ask").strip()
    if policy not in ("ask", "auto", "private"):
        policy = "ask"
    dry_run = bool(body.get("dry_run", False))
    run_oracle = bool(body.get("run_oracle", True))
    run_tier2 = bool(body.get("run_tier2", False))

    if dry_run:
        rec = autonomous_forge.run_autonomous_loop(
            setting_name=setting,
            model_id=model,
            hw_name=hw,
            backend=backend,
            max_rounds=max_rounds,
            max_attempts=max_attempts,
            dry_run=True,
            run_oracle=False,
            contribute_policy=policy,
        )
        return {"started": True, "mode": "dry_run", "loop": rec}

    cmd = [
        sys.executable, "-m", "arc.autonomous_forge", "loop",
        "--setting", setting,
        "--model", model,
        "--hw", hw,
        "--backend", backend,
        "--max-rounds", str(max_rounds),
        "--max-attempts", str(max_attempts),
        "--contribute-policy", policy,
    ]
    if not run_oracle:
        cmd.append("--no-oracle")
    if run_tier2:
        cmd.append("--tier2")
    proc = subprocess.Popen(
        cmd,
        cwd=str(autonomous_forge.ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return {"started": True, "mode": "live_detached", "pid": proc.pid, "setting": setting, "model": model, "max_rounds": max_rounds}


@app.get("/app/forge/parallelism")
def forge_parallelism(
    model: str = Query("deepseek-ai/DeepSeek-V4.1-Flash"),
    hw: str = Query("H200"),
    gpus: int = Query(4, ge=1, le=256),
    interconnect: str = Query("nvlink"),
    context_tokens: int = Query(100_000, ge=1024, le=1_048_576),
    decode_batch: int = Query(16, ge=1, le=512),
) -> dict:
    """Interactive v0.5 multi-axis parallelism planner (TP/CP/SP/DP/EP/Wide-EP/Deep-EP) across models & accelerators."""
    from arc import roofline

    try:
        roofline.ensure_model_registered(model)
        return roofline.plan_parallelism(
            model,
            hw,
            max_gpus=gpus,
            interconnect=interconnect,
            context_tokens=context_tokens,
            decode_batch=decode_batch,
        )
    except (KeyError, ValueError, LookupError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/app/forge/rules")
def forge_rules() -> dict:
    """Active versioned declarative rules and audit log."""
    from arc import rule_engine

    return rule_engine.load_rules()


@app.post("/app/forge/rules/test")
async def forge_rules_test(req: Request) -> dict:
    """Test (or apply, if apply=true) a rule update against the <1s targeted KB regression-replay gate."""
    from arc import rule_engine

    body = await req.json()
    rule_id = str(body.get("rule_id") or "").strip()
    if not rule_id:
        raise HTTPException(400, "rule_id is required")
    new_value = body.get("new_value")
    if body.get("apply"):
        return rule_engine.propose_rule_update(
            rule_id,
            new_value,
            reason=str(body.get("reason") or "UI/agent verified proposal"),
            evidence=list(body.get("evidence") or ["ui_verified"]),
            actor=str(body.get("actor") or "arc_ui"),
        )
    gate = rule_engine.replay_regression_gate(rule_id, new_value)
    return {"rule_id": rule_id, "new_value": new_value, "applied": False, "gate": gate}


@app.get("/app/forge/brief")
def forge_brief(
    proposal: str = Query(...),
    hw: str = Query("H200"),
    setting: str = Query("neon-tp4-v13"),
) -> dict:
    """Generate the complete autonomous ForgeMegakernel agent brief for a CUPTI-discovered proposal."""
    from arc import autonomous_forge, forge_megakernel

    fg = forge_megakernel.build_fusion_graph(setting_name=setting)
    prop = next((p for p in fg["proposals"] if p["proposal_id"] == proposal), None)
    if prop is None:
        raise HTTPException(404, f"unknown proposal {proposal!r}")
    return {"proposal": prop, "brief": autonomous_forge.build_coding_brief(prop, hw_name=hw)}


def main() -> None:
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
