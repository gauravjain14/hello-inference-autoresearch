"""The owner's stages (docs/researcher_spec.md, v0 to v4) for one run, read from its records.

Two kinds of run:
- a run the app started (it has a spec.json): its phase records say what is running, waiting, failed or done, and
  each phase belongs to a stage (PHASE_STAGE);
- a run agents built by hand (no spec.json, like dsv41-h200): every record kind belongs to at most one stage (KINDS),
  and a stage with records but no gate says so.

Each stage gets one number that answers its question (never a development benchmark number, never the same
measurement twice) and a short list of findings, each with a title, a number and its source. Kinds that fit no
stage are counted, never dropped. Steps that needed a person are the decisions and corrections in the run's
`decisions` stream. Hardware counts as measured when the KB holds measurements for the run's GPU (arc/kb, the
hw/<gpu>/... findings), so the page switches by itself when they land.

Runs in other homes (another worktree's runs/, such as the lane-v0 home) are read when ARC_APP_HOMES lists them
(paths separated by ':'). Nothing here writes anything."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime

from arc.quality_app import LIMIT_POINTS as QUALITY_POINTS  # the owner's quality rule, in points (one source)
from pathlib import Path

from arc import canonical, ledger

STAGES = [
    ("v0", "Does it run", "Can the engine run this model, and what had to be added?"),
    ("v0.5", "Hardware and layout", "What can the hardware do, and which parallel layout should we use?"),
    ("v1", "Profiles and gaps", "Where does the time go in each scenario, and which gaps are biggest?"),
    ("v2", "Kernels and fusions", "How close is the GPU work to its speed of light?"),
    ("v3", "CPU and runtime", "How much time per step is not GPU work?"),
    ("v4", "Benchmarks and live traffic", "How does the engine do on the fixed benchmark and on live traffic?"),
]
ORDER = [s for s, _, _ in STAGES]
KINDS = {
    "v0": ["image_build_check", "op_tests", "cpu_tests", "smoke_truncated_1gpu", "full_model_4xH200", "stack_smoke",
           "fidelity_stage1_baseline", "fidelity_vllm_reference", "fidelity_vllm_floor", "ckpt_inspect"],
    "v0.5": ["layout_bench", "layouts_ranked", "layout_ab_planned", "layout_verdict", "layout_ab_skipped",
             "layout_ab_failed", "layout_ab_setting", "layout_setting_proposed", "cp2_smoke", "cp2", "mixedcp_selftest_cpu", "roofline", "probe"],
    "v1": ["perf_census_truncated_1gpu", "time_accounting_timeline", "one_user_profile", "waiting_analysis",
           "agentx_scheduling_diagnosis", "decode_bench_truncated_1xH200", "sm_share_l3_truncated_1xH200",
           "decode_measurement", "io_observe_start", "io_observe_done", "io_observe_stopped", "causality_probe"],
    "v2": ["kar_task", "kernel_attempt", "kernel_attempt_correction", "kernel_port", "kernel_survey", "floor_measurement",
           "lane_k_engine_bench", "lane_k3_bench", "lane_k3_decode_bench", "lane_k_vllm_attn_bench", "lane_k_job_start",
           "lane_k_job_done", "lever"],
    "v3": ["smoke_graph_vs_eager", "turn_overlap_prediction", "turn_overlap_result", "turn_overlap_quality",
           "turn_overlap_quality_graded", "choice_rule", "choice_result", "mixed_step_truncated_1xH200",
           "mixed_step_dp2_2xH200", "milestone"],
    "v4": ["agentx_point", "ref_point", "agentx_point_correction", "oracle_recorded", "vllm_ref_start", "vllm_ref_done",
           "run_failed", "agentx_run", "benchmark_score", "benchmark_limit", "benchmark_note", "benchmark_stopped",
           "benchmark_mark", "oneuser_result", "external_numbers", "one_user_tetris_and_1m_prompt",
           "official_runs_stopped"],
}
STAGE_OF = {k: s for s, ks in KINDS.items() for k in ks}
# the app's own phases (arc/spec.py PHASES), each in the stage it serves
PHASE_STAGE = {"feasibility": "v0", "weights": "v0", "engine": "v0", "plan": "v0.5", "hardware": "v0.5",
               "accounting": "v1", "winner": "v2", "loop": "v2", "reference": "v4", "calibration": "v4",
               "release": "v4", "report": "v4", "profile": "v1"}
def run_stage(spec: dict) -> str | None:
    """The stage a run the app started is for: its spec's stage, or the stage of the phase it stops after (a run that
    stops after the hardware probe or the plan is a v0.5 run)."""
    return spec.get("stage") or PHASE_STAGE.get(spec.get("stop_after"))


def _end(control: list[dict], points: list[dict], stage: str | None = None) -> dict | None:
    """How a run the app started ended, from its own records: its stopping rule's word, and, for a stage measured with
    the benchmark (v0's TTFT and ITL, v4), whether its last point of ours measured anything (with the harness's own
    reason when it did not). A v0.5 run measures the hardware, not the benchmark."""
    done = [(i, r) for i, r in enumerate(control) if r.get("kind") == "run_done"]
    if not done:
        return None
    last_done_idx, last_done = done[-1]
    # If the run was resumed / restarted after the last run_done, it is active again — not ended.
    if any(r.get("kind") in ("resume_requested", "orchestrator_start") for r in control[last_done_idx + 1:]):
        return None
    if stage not in ("v0", "v4"):
        verdict = str(last_done.get("summary") or "").replace("stopping rule: ", "").split(":")[0].strip() or None
        ok = not str(verdict or "").startswith("incomplete")   # "incomplete" is the stopping rule saying it did not finish
        return {"verdict": verdict, "measured": ok, "text": f"Ended{f': {verdict}' if verdict else ''}", "why": None, "t": last_done.get("t")}
    ours = [r for r in points if r.get("kind") == "agentx_point" and r.get("role", "ours") == "ours"]
    last = ours[-1] if ours else None
    measured = bool(last and last.get("valid") is not False and (last.get("requests") or 0) > 0)
    text = "Ended"
    if not measured:
        text = "Ended: no measurement"
        if last and not last.get("requests") and last.get("warmup_records"):
            text += ", the warm-up did not finish"
    why = []
    if last and not measured:
        if last.get("invalid_reason"):
            why.append(str(last["invalid_reason"]))
        if last.get("warmup_errors"):
            why.append(f"{last['warmup_errors']} of {last.get('warmup_records')} warm-up requests failed")
    return {"verdict": str(last_done.get("summary") or "").replace("stopping rule: ", "") or None, "measured": measured,
            "text": text, "why": "; ".join(why) or None, "t": last_done.get("t")}


PEOPLE = ("decision", "correction")   # kinds in the `decisions` stream that are a person's step; observations are not
# in a run the app started, the app writes its own decisions: a person's step there is a decision signed by a person,
# or one of these requests from outside the app
OUTSIDE = ("resume_requested", "stop_requested", "priority_set")  # arc/runs.py OPERATOR_KINDS: control records an operator makes
GROUPS = {"dense_tilelang": "Dense matmuls", "moe_experts_humming": "MoE experts", "sparse_attention": "Sparse attention",
          "nccl": "Collectives (NCCL)", "hyper_connections": "Hyper-connections", "moe_routing": "MoE routing",
          "other_matmul": "Other matmuls"}
_cache: dict[str, tuple[tuple, dict]] = {}


TMP = Path(tempfile.gettempdir())   # worktrees under it are test checkouts, not homes
HOMES_TTL_S = 60.0
_homes: tuple[float, str, list[Path]] | None = None
_index: tuple[float, tuple, dict[str, Path]] | None = None


def _worktrees() -> list[Path]:
    """The main checkout's git worktrees (read only: `git worktree list`)."""
    try:
        out = subprocess.run(["git", "-C", str(ledger.ROOT), "worktree", "list", "--porcelain"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [Path(ln[len("worktree "):]) for ln in out.splitlines() if ln.startswith("worktree ")]


def homes() -> list[Path]:
    """Where runs live: this checkout, then every worktree of it that holds runs (runs/<id>/ledger), outside the temp
    folder, found with `git worktree list` (kept for a minute). ARC_APP_HOMES (paths separated by ':') overrides the
    discovery. Nothing here writes."""
    global _homes
    extra = [Path(p) for p in os.environ.get("ARC_APP_HOMES", "").split(":") if p.strip()]
    if extra:
        return [ledger.ROOT, *extra]
    if _homes and _homes[1] == str(ledger.ROOT) and time.time() - _homes[0] < HOMES_TTL_S:
        return _homes[2]
    found = [w for w in _worktrees() if w.resolve() != ledger.ROOT.resolve() and not str(w).startswith(str(TMP))
             and next((w / "runs").glob("*/ledger"), None) is not None]
    _homes = (time.time(), str(ledger.ROOT), [ledger.ROOT, *found])
    return _homes[2]


def _newest(led: Path) -> float:
    try:
        return max([f.stat().st_mtime for f in led.iterdir()] + [led.stat().st_mtime])
    except OSError:
        return 0.0


def run_index() -> dict[str, Path]:
    """Each run id's folder. A worktree can hold an old copy of a run (a branch that committed it); the copy whose
    ledger changed last is the live one."""
    global _index
    hs = tuple(homes())
    if _index and _index[1] == hs and time.time() - _index[0] < HOMES_TTL_S / 2:
        return _index[2]
    best: dict[str, tuple[float, Path]] = {}
    for h in hs:
        base = h / "runs"
        if not base.is_dir():
            continue
        for d in base.iterdir():
            if (d / "ledger").is_dir():
                t = _newest(d / "ledger")
                if d.name not in best or t > best[d.name][0]:
                    best[d.name] = (t, d)
    _index = (time.time(), hs, {k: v[1] for k, v in best.items()})
    return _index[2]


def run_dir(run: str) -> Path | None:
    d = run_index().get(run)
    if d is not None and (d / "ledger").is_dir():
        return d
    for h in homes():   # a run made since the index was built
        if (h / "runs" / run / "ledger").is_dir():
            return h / "runs" / run
    return None


def _t(s) -> float | None:
    if isinstance(s, (int, float)):
        return float(s)
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _read(d: Path, stream: str) -> list[dict]:
    out = []
    for ln in (d / "ledger" / f"{stream}.jsonl").read_text().splitlines():
        if ln.strip():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            out.append(r.get("rec", r))
    return out


def _words(rec: dict) -> str:
    for k in ("summary", "note", "what", "result", "decision", "title", "claim"):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return rec.get("kind", "record").replace("_", " ")


def _title(text: str) -> str:
    """A short title from a record's own words: without its 'Owner ~02:16:' or 'Lead (~10:22):' opening, up to the
    first stop, at most about 90 characters."""
    t = text.strip()
    m = re.match(r"(?:Owner|Lead)\b.{0,50}?:\s", t)   # the opening ends at the first colon followed by a space
    if m:
        t = t[m.end():]
    t = re.split(r"(?<=[A-Za-z0-9)\]'\"])[.;](?:\s|$)", t, maxsplit=1)[0].strip()
    if t.count("(") > t.count(")"):
        t = t[:t.rfind("(")].strip()
    if len(t) > 90:
        t = t[:90].rsplit(" ", 1)[0] + "…"
    return t[:1].upper() + t[1:] if t else text[:90]


def _who(rec: dict) -> str:
    by = str(rec.get("by") or "").lower()
    return "owner" if by == "owner" or _words(rec).startswith("Owner") else "lead"


def _actor(rec: dict) -> dict:
    """Who made an intervention: the member on the record (arc/accounts.py), else what a record of before accounts
    says."""
    a = rec.get("actor") if isinstance(rec.get("actor"), dict) else {}
    if a.get("member"):
        return {"member": a["member"], "name": a.get("name"), "role": a.get("role"), "via": a.get("via")}
    return {"legacy": a.get("legacy") or rec.get("by"),
            "note": f"recorded before accounts: by {a.get('legacy') or rec.get('by') or _who(rec)!r}"}


def _src(rec: dict, stream: str, **extra) -> dict:
    return {k: v for k, v in {"stream": stream, "kind": rec.get("kind"), "t": rec.get("t"), "commit": rec.get("commit"),
                               "app": rec.get("app_id"), **extra}.items() if v not in (None, "")}


def _f(title: str, value, unit: str | None, kind: str, source: dict, note: str | None = None) -> dict:
    return {"title": title, "value": value, "unit": unit, "kind": kind, "note": note, "source": source}


def _hardware(gpu: str | None, roof: dict | None) -> dict:
    """Measured hardware from the KB (newest finding per id), and what the roofline's bounds were computed from."""
    measured = []
    if gpu:
        try:
            from arc import kb
            for f in kb.load():
                hw = ((f.structured or {}).get("hw") or {}) if f.kind == "measurement" else {}
                if f.id.startswith(f"hw/{gpu.lower()}/") and isinstance(hw.get("value"), (int, float)):
                    measured.append({"id": f.id, "quantity": hw.get("quantity"), "value": hw["value"], "unit": hw.get("unit"),
                                     "datasheet": hw.get("datasheet"), "t": f.date, "by": f.measured_by,
                                     "evidence": (f.evidence or [{}])[0].get("path")})
        except Exception:  # noqa: BLE001  (a KB that cannot be read counts as not measured, never as an error page)
            measured = []
    q = (roof or {}).get("hardware", {}).get("quantities", {})
    labels = {v.get("label") for v in q.values() if isinstance(v, dict) and v.get("value") is not None}
    return {"gpu": gpu, "measured": measured, "roofline_from": "measured" if labels == {"measured"} else
            "datasheet" if "datasheet" in labels else None}


def _chosen(roof: dict | None) -> str | None:
    """The layout the engine runs: the roofline marks it '(ours)'."""
    for r in (roof or {}).get("rows", []):
        if "(ours)" in str(r.get("layout")):
            return r["layout"].replace(" (ours)", "")
    return None


def _row(roof: dict | None, layout: str | None, phase: str, size: int) -> dict | None:
    for r in (roof or {}).get("rows", []):
        if (r.get("phase") == phase and size in (r.get("users"), r.get("tokens"))
                and str(r.get("layout")).replace(" (ours)", "") == layout):
            return r
    return None


def _one_user(by: dict) -> dict | None:
    """The newest 1-user decode step measured on the engine as it runs (turn overlap on, where recorded)."""
    p = (by.get("one_user_profile") or [None])[-1]
    return p if p and (p.get("overlap_on_tetris_10") or {}).get("step_ms") else None


def _tetris(by: dict) -> str:
    """The context of the 1-user measurements: the Tetris prompt's length in and out, from the newest one-user result
    file that recorded it. Every step time on the page is shown with its context."""
    o = (by.get("oneuser_result") or [None])[-1]
    try:
        x = json.loads((ledger.ROOT / ((o or {}).get("source") or {})["file"]).read_text())
        t = x["overlap_on"]["tetris"][0]
        return f"Tetris prompt, {t['prompt_tokens']:,} tokens in, {t['tokens']:,} out (about {round(t['prompt_tokens'] + t['tokens'], -1):,} tokens of context at the end)"
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        return "Tetris prompt, context length not recorded"


def _analysis_file(d: Path, model: str | None, gpu: str | None, count: int | None) -> Path | None:
    """The run's own layout analysis (arc.parallelism/1); else the newest one for the same model on the same machine,
    in any home (a run built by hand has none of its own)."""
    own = d / "artifacts" / "parallelism.json"
    if own.exists():
        return own
    found = []
    for h in homes():
        for f in (h / "runs").glob("*/artifacts/parallelism.json"):
            try:
                spec = json.loads((f.parent.parent / "spec.json").read_text())
            except (OSError, ValueError):
                continue
            hw = spec.get("hardware") or {}
            if model and spec.get("model") == model and hw.get("gpu") == gpu and hw.get("count") == count:
                found.append(f)
    return max(found, key=lambda f: f.stat().st_mtime) if found else None


def _bound(af: Path | None, roof: dict | None, hw: dict) -> dict | None:
    """The 1-user decode bound for the layout the engine runs: from the layout analysis at its 1,000-token context
    (with its projection, which adds measured message times), else from the roofline file (whose context is not stated)."""
    try:
        a = json.loads(af.read_text())["analyses"][0] if af else None
        name = a["best"]["decode_short/1"]["engine_best"]
        row = next(r for r in a["rows"] if r["id"] == name)
        e = row["decode_short"]["1"]
        labels = {v.get("label") for v in (a.get("hardware") or {}).values() if isinstance(v, dict)}
        rel = str(af.relative_to(af.parents[3])) if len(af.parents) > 3 else str(af)
        return {"layout": row["name"], "bound": e["bound_ms"], "projected": e.get("projected_ms"), "binds": e.get("binds"),
                "messages_measured": e.get("messages_measured"), "context": "1,000 tokens", "row": name, "file": rel,
                "run": af.parents[1].name, "hardware": "measured" if "measured" in labels else "datasheet", "analysis": a}
    except (OSError, ValueError, KeyError, IndexError, StopIteration, TypeError):
        pass
    lay = _chosen(roof)
    r = _row(roof, lay, "decode", 1)
    if r:
        return {"layout": lay, "bound": r["bound_ms"], "projected": None, "binds": r.get("binds"), "context": "context not stated",
                "row": r["id"], "file": "analysis/roofline.json", "run": None, "hardware": hw.get("roofline_from"), "analysis": None}
    return None


def _findings(sid: str, by: dict, roof: dict | None, hw: dict, phases: list[dict], run: str, B: dict | None = None) -> list[dict]:
    """Short titled rows for a stage: each with its number and its source. Never a development benchmark number."""
    out: list[dict] = []
    last = lambda k: (by.get(k) or [None])[-1]  # noqa: E731
    roof_file = f"runs/{run}/analysis/roofline.json"
    if sid == "v0":
        ok = [r for r in by.get("full_model_4xH200", []) if (r.get("startup") or {}).get("ok")]
        if ok:
            out.append(_f(f"Full model starts on {len(ok[0].get('gpus') or [])} GPUs", ok[0]["startup"].get("minutes"), "min",
                          "measured", _src(ok[0], "lane_a")))
        ib = last("image_build_check")
        if ib:
            imp = ib.get("imports") or {}
            out.append(_f("Engine image: libraries that load", f"{sum(v == 'ok' for v in imp.values())} of {len(imp)}", None,
                          "measured", _src(ib, "lane_a", file=ib.get("artifact"))))
        for p in phases:
            if p.get("kind") == "phase_done" and p.get("phase") == "weights" and isinstance(p.get("result"), dict):
                out.append(_f("Weights fetched", p["result"].get("gb"), "GB", "measured", _src(p, "phases")))
            if p.get("kind") == "phase_failed":
                out.append(_f(f"{str(p.get('phase')).capitalize()} phase failed", None, None, "measured", _src(p, "phases"),
                              note=str(p.get("summary"))[:160]))
        out.append(_f("TTFT and ITL", None, None, "measured", {}, note="not measured yet"))
    if sid == "v0.5" and B and B.get("analysis"):
        a, src = B["analysis"], {"file": B["file"]}
        out.append(_f("Chosen layout (the best the engine runs)", B["layout"], None, "count", {**src, "row": B["row"]}))
        out.append(_f("Decode bound, 1 user, 1,000 tokens", B["bound"], "ms", "calculated", {**src, "row": B["row"], "binds": B["binds"],
                                                                                            "hardware": B["hardware"]}))
        if B.get("projected"):
            out.append(_f("Projected, adding measured message times", B["projected"], "ms", "calculated", {**src, "row": B["row"]},
                          note="messages measured" if B.get("messages_measured") else "message times from the datasheet"))
        row = next((r for r in a["rows"] if r["id"] == B["row"]), {})
        for label, sect, size in (("Decode bound, 16 users, 100,000 tokens", "decode", "16"),
                                  ("Prefill bound, 100,000 tokens", "prefill", "100000")):
            e = (row.get(sect) or {}).get(size)
            if e:
                out.append(_f(label, e["bound_ms"], "ms", "calculated", {**src, "row": B["row"], "binds": e.get("binds")}))
        fits = [r for r in a["rows"] if (r.get("fit") or {}).get("fits")]
        out.append(_f("Layouts analysed", len(a["rows"]), None, "count", src, note=f"{len(fits)} fit in memory"))
    elif sid == "v0.5":
        lay = _chosen(roof)
        if lay:
            out.append(_f("Chosen layout", lay, None, "count", {"file": roof_file, "marked": "(ours) in the roofline"}))
        for users in (1, 16):
            r = _row(roof, lay, "decode", users)
            if r:
                out.append(_f(f"Decode step bound, {users} user{'s' if users > 1 else ''}", r["bound_ms"], "ms", "calculated",
                              {"file": roof_file, "row": r["id"], "binds": r.get("binds"), "hardware": hw.get("roofline_from")}))
        r = _row(roof, lay, "prefill", 100000)
        if r:
            out.append(_f("Prefill bound, 100,000 tokens", r["bound_ms"], "ms", "calculated",
                          {"file": roof_file, "row": r["id"], "binds": r.get("binds"), "hardware": hw.get("roofline_from")}))
    if sid == "v0.5":
        names = {"hbm_tbs": "Memory bandwidth (HBM), measured", "bf16_tflops": "BF16 matmul, measured",
                 "fp8_tflops": "FP8 matmul, measured", "launch_host_us": "Host time to launch one kernel"}
        for m in hw.get("measured", []):
            if m["quantity"] in names:
                pct = f"{round(100 * m['value'] / m['datasheet'])}% of the datasheet" if m.get("datasheet") else None
                out.append(_f(names[m["quantity"]], m["value"], m["unit"], "measured",
                              {"kb": m["id"], "measured_by": m["by"], "date": m["t"], "file": m["evidence"]}, note=pct))
    if sid == "v1":
        p = last("one_user_profile")
        prof = (p or {}).get("decode_profile_ms_per_step_rank0") or {}
        for k, name in sorted(GROUPS.items(), key=lambda kv: -(prof.get(kv[0]) or 0)):
            if isinstance(prof.get(k), (int, float)):
                out.append(_f(f"{name}, per decode step, 1 user", prof[k], "ms", "measured",
                              _src(p, "stack", settings=p.get("mode"), rank="0"), note=_tetris(by)))
        w = last("waiting_analysis")
        if w and isinstance((w.get("ms_per_token") or {}).get("4:1 p50"), dict):
            x = w["ms_per_token"]["4:1 p50"]
            out.append(_f("Decode work per token, 16 users, p50", x.get("real"), "ms", "measured", _src(w, "stack"),
                          note=f"of {x.get('total')} ms per token; waiting {x.get('extra')} ms, stops {x.get('stops')} ms"))
    if sid == "v2":
        tried = [a for a in by.get("kernel_attempt", []) if a.get("us_m6_best_tuned_fp8") and a.get("floors_us_m6")]
        for a in tried[-1:]:
            best, floor = a.get("us_m6_best_tuned_fp8") or {}, a.get("floors_us_m6") or {}
            both = [k for k in best if isinstance(best.get(k), (int, float)) and isinstance(floor.get(k), (int, float))]
            if both:
                fl, me = sum(floor[k] for k in both), sum(best[k] for k in both)
                out.append(_f(f"{a.get('task')} FP8 matmuls (ours), speed of light", round(100 * fl / me), "%", "measured",
                              _src(a, "kar", file=a.get("results")),
                              note=f"floor {round(fl, 1)} us over {round(me, 1)} us measured, {len(both)} shapes"))
        for k in by.get("kernel_port", []):
            sh = (k.get("us_per_layer_chunk_2048") or {}).get("8k") or {}
            if sh.get("port") and sh.get("vllm"):
                out.append(_f(f"{k.get('task')} {str(k.get('op')).replace('_', ' ')}, ported from vLLM", sh["port"], "us",
                              "measured", _src(k, "kar"), note=f"vLLM's own kernel: {sh['vllm']} us (8k prompt, one layer chunk)"))
        tasks = sorted({r.get("id") for r in by.get("kar_task", []) if r.get("id")})
        if tasks:
            out.append(_f("Kernels worked on", len(tasks), None, "count", {"stream": "kar", "kind": "kar_task"},
                          note=f"{', '.join(tasks)}: {len(by.get('kernel_port', []))} ported, "
                               f"{len(by.get('kernel_attempt', []))} attempts of our own"))
    if sid == "v3":
        p = last("one_user_profile")
        prof = (p or {}).get("decode_profile_ms_per_step_rank0") or {}
        if isinstance(prof.get("idle_between_kernels"), (int, float)):
            out.append(_f("GPU idle between kernels, per decode step, 1 user", prof["idle_between_kernels"], "ms", "measured",
                          _src(p, "stack", settings=p.get("mode"), rank="0"), note=f"turn overlap off; {_tetris(by)}"))
        on, off = (p or {}).get("overlap_on_tetris_10") or {}, (p or {}).get("overlap_off_tetris_10") or {}
        if on.get("step_ms") and off.get("step_ms"):
            out.append(_f("Turn overlap: time it saves per decode step, 1 user", round(off["step_ms"] - on["step_ms"], 1), "ms",
                          "measured", _src(p, "stack"), note=f"{off['step_ms']} ms off, {on['step_ms']} ms on; {_tetris(by)}"))
        out.append(_f("Host time per decode step", None, None, "measured", {}, note="not measured yet"))
    if sid == "v4":
        from arc.quality_app import NAMES
        scores = [q for q in by.get("benchmark_score", []) if q.get("right") is not None and q.get("n")]
        own = lambda q: str(q.get("bench")).startswith(("long", "trace"))  # noqa: E731  (made here: not a standard benchmark)
        newest: dict = {}   # the newest score of each benchmark and engine (the audit, Dec 4: the oldest four were shown)
        for q in sorted(scores, key=lambda q: _t(q.get("t")) or 0):
            newest[(q.get("bench"), q.get("engine"), str(q.get("engine_commit") or "")[:7])] = q
        for q in sorted(newest.values(), key=lambda q: (own(q), -(_t(q.get("t")) or 0)))[:4]:
            f = _f(f"{QNAMES.get(q.get('bench')) or NAMES.get(q.get('bench'), q.get('bench'))}, {q.get('engine')} {str(q.get('engine_commit') or '')[:7]}".rstrip(),
                   round(100 * q["right"] / q["n"], 1), "%", "measured",
                   _src(q, "quality", file=(q.get("source") or {}).get("file")),
                   note="our own test, not a standard benchmark" if own(q) else f"{q['right']} of {q['n']} right")
            # what a newer graded session of the same benchmark and engine needs to replace it (_fill_quality_and_kernels)
            f["_score"] = {"bench": q.get("bench"), "ref": "vllm" in str(q.get("engine")).lower() or q.get("role") == "reference",
                           "commit": str(q.get("engine_commit") or "")[:7], "n": q["n"], "t": _t(q.get("t"))}
            out.append(f)
        o = last("oneuser_result")
        if o and (o.get("decode_tok_s") or {}).get("median"):
            f = _f("Tetris prompt test, 1 user: interactivity", round(o["decode_tok_s"]["median"], 1), "tok/s/user",
                   "measured", _src(o, "oneuser", file=(o.get("source") or {}).get("file")),
                   note="a separate, named test, not the fixed benchmark; no same-test reference")
            # a one-off scenario: neither vLLM nor InferenceX ran this prompt, so there is no number of theirs to set beside it
            f["test"] = "tetris-1-user"
            f["reference"] = {"engine": "vllm", "value": None,
                              "none_because": "a one-off scenario test (the Tetris prompt, 1 user): neither vLLM nor "
                                              "InferenceX has a run of the same prompt, so no same-test number exists"}
            out.append(f)
    return out[:9]


def _key(sid: str, by: dict, roof: dict | None, phases: list[dict], findings: list[dict], ctx: str = "",
         B: dict | None = None, prof: dict | None = None) -> dict | None:
    """One number per stage, the answer to its question: a short label, one short line, and the rest (detail) for the
    opened stage."""
    if sid == "v0":
        ok = [r for r in by.get("full_model_4xH200", []) if (r.get("startup") or {}).get("ok")]
        eng = [p for p in phases if p.get("phase") == "engine" and p.get("kind") == "phase_done"]
        if ok:
            return {"label": "Starts on Resin", "value": "yes", "kind": "measured", "note": "v0 metrics: not measured",
                    "detail": f"The full model starts in {ok[0]['startup'].get('minutes')} min. TTFT and ITL: not measured.",
                    "source": _src(ok[0], "lane_a")}
        if eng:
            return {"label": "Starts on Resin", "value": "yes", "kind": "measured", "note": "v0 metrics: not measured",
                    "detail": "The engine phase finished. TTFT and ITL: not measured.", "source": _src(eng[-1], "phases")}
        if any(PHASE_STAGE.get(p.get("phase")) == "v0" for p in phases):
            return {"label": "Starts on Resin", "value": "not yet", "kind": "count", "note": "engine bring-up not finished",
                    "source": {"stream": "phases"}}
    if sid == "v0.5" and not (B and B.get("own")) and (by.get("probe") or []):
        # a run that only probed the hardware: what it measured, from its own record
        p = by["probe"][-1]
        pr = p.get("probe") or {}
        hbm, bf16 = (pr.get("hbm") or {}).get("tbs"), ((pr.get("gemm") or {}).get("bf16") or {}).get("tflops")
        if hbm:
            return {"label": "Memory bandwidth, measured", "value": hbm, "unit": "TB/s", "kind": "measured",
                    "note": f"{pr.get('count')} GPU probe" + (f"; BF16 {bf16} TFLOP/s" if bf16 else ""),
                    "detail": f"The hardware probe on {pr.get('count')} GPUs ({p.get('summary')}).",
                    "source": _src(p, "hardware", file=p.get("artifact"))}
    if sid == "v0.5" and B:
        return {"label": "Decode bound, 1 user", "value": round(B["bound"], 2), "unit": "ms", "kind": "calculated",
                "layout": B["layout"], "note": f"{B['layout']}, {B['context']}",
                "detail": f"Bound for {B['layout']} from {B['file']}, with {B['hardware'] or 'unstated'} hardware values"
                          + (f"; projected {round(B['projected'], 2)} ms with measured message times" if B.get("projected") else "") + ".",
                "source": {"file": B["file"], "row": B["row"], "binds": B["binds"], "hardware": B["hardware"]}}
    if sid == "v1" and prof:
        gaps = [(sc, r) for sc in prof["scenarios"] for r in sc["rows"] if r.get("lost_ms") is not None]
        if gaps:
            sc, r = max(gaps, key=lambda x: x[1]["lost_ms"])
            ctx2 = f"{sc['batch']} user{'s' if sc['batch'] != 1 else ''}, {sc['prompt_tokens']:,}-token prompt"
            bctx = f" at {sc['bound_context']}" if sc.get("bound_context") else ""
            return {"label": f"Biggest gap: {r['name'].lower()}", "value": round(r["lost_ms"], 2), "unit": "ms", "kind": "measured",
                    "note": ctx2, "detail": f"Per step, {ctx2}: measured {r['measured_ms']:.2f} ms against a bound of {r['limit_ms']:.2f} ms{bctx} "
                                             f"(profile {prof['folder']}; bound from {sc.get('bound_file') or r['basis'] or 'the roofline file'}).",
                    "source": {"file": sc["file"], "measured": f"{r['measured_ms']:.2f} ms", "bound": f"{r['limit_ms']:.2f} ms, {r['basis']}"}}
    if sid == "v1":
        rows = [f for f in findings if f["title"].endswith("per decode step, 1 user") and isinstance(f["value"], (int, float))]
        if rows:
            f = max(rows, key=lambda f: f["value"])
            return {"label": f"Biggest part: {f['title'].split(',')[0].lower()}", "value": f["value"], "unit": "ms",
                    "kind": "measured", "note": f"per decode step, 1 user, {ctx}", "detail": f"Profile of one decode step, 1 user, {ctx}.",
                    "source": f["source"]}
    if sid == "v2":
        p = _one_user(by)
        if p and B:
            meas = p["overlap_on_tetris_10"]["step_ms"]
            return {"label": "Of speed of light", "value": round(100 * B["bound"] / meas), "unit": "%", "kind": "measured",
                    "note": f"decode step, 1 user, {ctx}",
                    "detail": f"Bound {round(B['bound'], 2)} ms ({B['context']}) divided by {meas} ms measured ({ctx}).",
                    "source": _src(p, "stack", measured=f"{meas} ms, {ctx}", bound=f"{round(B['bound'], 2)} ms, {B['context']}, {B['file']}")}
    if sid == "v3":
        f = next((f for f in findings if f["title"].startswith("GPU idle between kernels")), None)
        if f:
            return {"label": "GPU idle per step", "value": f["value"], "unit": "ms", "kind": "measured",
                    "note": f"1 user, overlap off, {ctx}", "detail": f"Decode step, 1 user, {ctx}.",
                    "source": f["source"]}
    return None


def _ended_state(end: dict) -> dict:
    """The stage of a run that has ended: done when it measured what the stage measures, else failed, in its words."""
    if end["measured"]:
        return {"state": "done", "label": "Done" + (f": {end['verdict']}" if end.get("verdict") else "")}
    return {"state": "failed", "label": end["text"].replace(", the warm-up did not finish", "")}  # e.g. "Ended: incomplete"


def _state(sid: str, recs: list[dict], phases: list[dict], skipped: set[str], hw: dict, by_app: bool, run_stage: str | None = None) -> dict:
    """One of: not_started, running, waiting, done, failed, no_gate, skipped; with a short label. A run the app
    started for one stage runs that stage's phases only: the other stages are not in it, and its stage is done when
    its last phase (the report) is done."""
    if by_app and run_stage:
        if sid != run_stage:
            return {"state": "skipped", "label": "Not in this run"}
        last: dict[str, dict] = {}
        for p in phases:
            last[p.get("phase")] = p
        live = [p for p in last.values() if p.get("kind") != "phase_skipped"]
        if not live:
            return {"state": "not_started", "label": "Not started"}
        w = next((p for p in live if p.get("kind") == "phase_waiting"), None)
        if w:
            t = _title(str(w.get("summary") or "its turn"))   # the record's own words, which say what it waits for
            return {"state": "waiting", "label": t if t.lower().startswith("waiting") else f"Waiting: {t}"}
        if any(p.get("kind") in ("phase_start", "phase_running") for p in live):
            return {"state": "running", "label": "Running"}
        if any(p.get("kind") == "phase_failed" for p in live):
            return {"state": "failed", "label": "Failed"}
        if (last.get("report") or {}).get("kind") == "phase_done":
            return {"state": "done", "label": "Done"}
        n = sum(p.get("kind") == "phase_done" for p in live)
        return {"state": "running", "label": f"In progress, {n} phase{'s' if n != 1 else ''} done"}
    if by_app:
        mine = [p for p in phases if PHASE_STAGE.get(p.get("phase")) == sid]
        names = {p.get("phase") for p in mine}
        if not names or names <= skipped:
            return {"state": "skipped" if names else "not_started", "label": "Not in this run" if names else "Not started"}
        last: dict[str, dict] = {}
        for p in mine:
            last[p.get("phase")] = p
        live = [p for p in last.values() if p.get("kind") != "phase_skipped"]
        if any(p.get("kind") == "phase_waiting" for p in live):
            w = next(p for p in live if p.get("kind") == "phase_waiting")
            t = _title(str(w.get("summary") or "its turn"))   # the record's own words, which say what it waits for
            return {"state": "waiting", "label": t if t.lower().startswith("waiting") else f"Waiting: {t}"}
        if any(p.get("kind") in ("phase_start", "phase_running") for p in live):
            return {"state": "running", "label": "Running"}
        if any(p.get("kind") == "phase_failed" for p in live):
            return {"state": "failed", "label": "Failed"}
        if live and all(p.get("kind") == "phase_done" for p in live):
            return {"state": "done", "label": "Done"}
    if not recs:
        return {"state": "not_started", "label": "Not started"}
    if sid == "v0.5" and hw.get("gpu"):
        if not hw.get("measured"):
            return {"state": "waiting", "label": f"Waiting on a measured {hw['gpu']}"}
        if hw.get("roofline_from") == "datasheet":
            return {"state": "waiting", "label": "Waiting on bounds from the measured GPU"}
    return {"state": "no_gate", "label": "No gate yet"}


def _interventions(ctl: list[dict]) -> list[dict]:
    """A run's interventions, as arc/runs.py interventions() reads them: each `operator_intervention` account (who, when,
    what, why, before or after launch), except one an `operator_note` marks as recorded in error; then each operator
    control record after launch that no account covers. Indexes are positions in the control stream."""
    erased = {i for r in ctl if r.get("kind") == "operator_note" for i in (r.get("records") or []) if isinstance(i, int)}
    told = [(i, r) for i, r in enumerate(ctl) if r.get("kind") == "operator_intervention" and i not in erased]
    cited = {j for _, r in told for j in (r.get("records") or []) if isinstance(j, int)}
    out = []
    for i, r in told:
        what, why, commit = str(r.get("what") or _words(r)).rstrip("."), r.get("why"), r.get("commit")
        text = what + "."
        if why:
            text += f" Why: {str(why).rstrip('.')}."
        if commit:
            text += f" Commit {commit}."
        out.append({"t": r.get("at") or r.get("t"), "by": str(r.get("who") or "not recorded"), "kind": "operator_intervention",
                    "when": "before launch" if r.get("before_launch") else "after launch", "title": _title(what), "text": text})
    for i, r in enumerate(ctl):
        if r.get("kind") in OUTSIDE and not r.get("default") and i not in cited and i not in erased:
            w = _words(r)
            out.append({"t": r.get("t"), "by": str(r.get("by") or "not recorded"), "kind": r["kind"], "when": "after launch",
                        "title": _title(w), "text": f"{w} (no account of it was recorded)"})
    return out


def parallelism(run: str) -> dict | None:
    """The layout analysis the v0.5 page shows: the run's own, else the newest for the same model on the same machine
    (named as such). Message lists are left out (the page shows their total time); runs_today is the newer name of a
    row's engine field."""
    d = run_dir(run)
    if d is None:
        return None
    spec = json.loads((d / "spec.json").read_text()) if (d / "spec.json").exists() else {}
    roof = json.loads((d / "analysis" / "roofline.json").read_text()) if (d / "analysis" / "roofline.json").exists() else {}
    hw = spec.get("hardware") or roof.get("hardware") or {}
    af = _analysis_file(d, spec.get("model") or (roof.get("model") or {}).get("name"), hw.get("gpu"), hw.get("count"))
    if af is None:
        return None
    doc = json.loads(af.read_text())
    a = doc["analyses"][0]
    rows = []
    for r in a["rows"]:
        row = {k: v for k, v in r.items() if k not in ("decode", "decode_short", "prefill", "engine")}
        row["runs_today"] = r.get("runs_today") or r.get("engine")
        for sect in ("decode", "decode_short", "prefill"):
            row[sect] = {size: {k: v for k, v in e.items() if k != "messages"} | {"message_count": sum(m.get("count") or 0 for m in e.get("messages") or [])}
                         for size, e in (r.get(sect) or {}).items()}
        rows.append(row)
    return {"file": str(af.relative_to(af.parents[3])), "run": af.parents[1].name, "own": af.parents[1] == d,
            "generated": doc.get("generated"), "commit": doc.get("commit"), "assumptions": doc.get("assumptions") or [],
            "nccl_check": {k: v for k, v in (doc.get("nccl_check") or {}).items() if k != "predicted"},
            "analysis": {"machine": a.get("machine"), "model": a.get("model"), "work_source": a.get("work_source"),
                         "hardware": a.get("hardware"), "best": a.get("best"), "rows": rows}}


ROW_NAMES = {"memory": "Memory-bound work", "network": "Messages between GPUs", "compute": "Compute-bound work",
             "none": "Work with no lower bound"}


def _bounded(folder: Path) -> bool:
    """A full profile: scenario records with the step split into kinds of work and their bounds. A folder from another
    tool (an nsys or ncu capture: its records name the tool) has none, and must not take the full profile's place."""
    for f in sorted(folder.glob("D*.json")) + sorted(folder.glob("P*.json")):
        try:
            x = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not x.get("tool") and any(r.get("limit_ms") is not None for lim in x.get("limits") or [] for r in lim.get("rows") or []):
            return True
    return False


def _profile_dir(model: str | None, gpu: str | None, count: int | None) -> Path | None:
    """The newest profiler folder (runs/<id>/profile/<batch>/ with job_result.json) for the same model on the same
    machine, in any home. The model is read from the job's checkpoint path, the machine from its GPU list."""
    found = []
    for h in homes():
        for jr in (h / "runs").glob("*/profile/*/job_result.json"):
            try:
                j = json.loads(jr.read_text())
            except (OSError, ValueError):
                continue
            m = re.search(r"models--([^/]+)", str(j.get("checkpoint") or ""))
            name = m.group(1).replace("--", "/", 1) if m else None
            gpus = j.get("gpus") or []
            if model and name == model and len(gpus) == count and all(str(gpu) in str(g) for g in gpus) and _bounded(jr.parent):
                found.append(jr.parent)
    return max(found, key=lambda f: (f / "job_result.json").stat().st_mtime) if found else None


def profiles(run: str) -> dict | None:
    """The v1 page's scenarios from the profiler's files: for each, the step's time by kernel group (on the GPU the
    profiler chose), the profiler's rows (memory-bound work, messages, work with no lower bound) with their bound and
    the time lost above it, and the measured step times."""
    d = run_dir(run)
    if d is None:
        return None
    spec = json.loads((d / "spec.json").read_text()) if (d / "spec.json").exists() else {}
    roof = json.loads((d / "analysis" / "roofline.json").read_text()) if (d / "analysis" / "roofline.json").exists() else {}
    hw = spec.get("hardware") or roof.get("hardware") or {}
    f = _profile_dir(spec.get("model") or (roof.get("model") or {}).get("name"), hw.get("gpu"), hw.get("count"))
    if f is None:
        return None
    j = json.loads((f / "job_result.json").read_text())
    out = []
    for sf in sorted(f.glob("D*.json")) + sorted(f.glob("P*.json")):
        x = json.loads(sf.read_text())
        w, lim = (x.get("windows") or [{}])[0], (x.get("limits") or [{}])[0]
        rank = next((r for r in (w.get("recorded") or {}).get("ranks", []) if r.get("rank") == lim.get("rank")), {})
        per = rank.get("ms_per_step") or {}
        steps = sorted(w.get("step_ms") or [])
        rows = [{"row": r.get("limit_row"), "name": ROW_NAMES.get(r.get("limit_row"), r.get("limit_row")),
                 "measured_ms": r.get("measured_ms"), "limit_ms": r.get("limit_ms"), "lost_ms": r.get("lost_ms"),
                 "basis": str(r.get("basis") or "").replace(str(ledger.ROOT) + "/", ""),
                 "groups": sorted([{"name": g, "ms": per.get(g)} for g in r.get("groups") or [] if per.get(g) is not None],
                                  key=lambda g: -g["ms"])} for r in lim.get("rows") or []]
        why = lim.get("why_no_limit")
        # the row the bound came from: the v0.5 layout analysis ("limits_row", after the profiler's relimit) or the
        # older roofline file ("roofline_row"); its section says the context the bound is for
        src = lim.get("limits_row") or lim.get("roofline_row")
        sect = str(src or "").split("/")
        ctx = ("1,000 tokens" if "decode_short" in sect else "100,000 tokens" if "decode" in sect
               else f"{int(sect[-1]):,} tokens" if "prefill" in sect and sect[-1].isdigit() else None)
        out.append({"id": (x.get("scenario") or {}).get("id"), **(x.get("scenario") or {}), "file": str(sf.relative_to(sf.parents[4])),
                    "steps": w.get("steps"), "step_ms_median": steps[len(steps) // 2] if steps else None, "rank": lim.get("rank"),
                    "kernels_per_step": rank.get("kernels_per_step"), "roofline_row": src, "bound_context": ctx,
                    "bound_file": str(lim.get("limits_file") or "").replace(str(ledger.ROOT) + "/", "") or None,
                    "no_bound": (str(why).split(" has no row for ")[0].replace(str(ledger.ROOT) + "/", "") + " has no row for this size yet")
                                if why and why != "None" else None,
                    "rows": rows})
    return {"folder": str(f.relative_to(f.parents[3])), "run": f.parents[1].name, "home": str(f.parents[3]),
            "made": datetime.fromtimestamp((f / "job_result.json").stat().st_mtime).astimezone().isoformat(timespec="seconds"),
            "app": j.get("app_id"), "minutes": j.get("minutes"), "setting": j.get("named_setting"),
            "layout": j.get("deployment", {}).get("cp") and f"CP{j['deployment']['cp']} x EP{j['deployment'].get('ep')}",
            "scenarios": out}


def _layout_text(topo: dict | None) -> str:
    """{"attn_tp": 1, "ep": 4, "cp": 4, ...} -> "CP4 x EP4" (the axes above 1), "1 GPU" when none."""
    parts = [f"{k.replace('attn_', '').upper()}{v}" for k, v in (topo or {}).items()
             if k in ("attn_dp", "attn_tp", "cp", "ep", "pp", "tp") and isinstance(v, int) and v > 1]
    return " x ".join(parts) or "1 GPU"


def v1_scenarios(d: Path) -> dict | None:
    """A stage-v1 run's own measurements against its own bounds (the orchestrator's artifacts/profile_summary.json:
    each window's driver step beside v0.5's bound for the shape that ran, for the engine's layout), what the run builds
    on (spec builds_on as resolved, stream control `builds_on`) and its open blocking gaps. None without a summary and
    without a basis record."""
    ctl = _read(d, "control") if (d / "ledger" / "control.jsonl").exists() else []
    basis = [r for r in ctl if r.get("kind") == "builds_on"]
    gaps: dict = {}
    for r in ctl:
        if r.get("kind") == "blocking_gap":
            gaps[r.get("id")] = {k: r.get(k) for k in ("id", "gap", "why", "t")}
        elif r.get("kind") == "blocking_gap_closed":
            gaps.pop(r.get("id"), None)
    f = d / "artifacts" / "profile_summary.json"
    try:
        summ = json.loads(f.read_text()) if f.exists() else None
    except (OSError, ValueError):
        summ = None
    if summ is None and not basis and not gaps:
        return None
    rows = []
    for s in (summ or {}).get("scenarios") or []:
        for w in s.get("windows") or []:
            b, step = w.get("bound") or {}, w.get("driver_step_ms_median")
            rows.append({"scenario": s.get("scenario"), "kind": s.get("kind"), "job": s.get("job"), "batch": s.get("batch_run"),
                         "prompt_tokens": s.get("prompt_tokens"), "window": w.get("what"), "k": w.get("k"),
                         "measured_ms": step, "busy_ms": w.get("gpu_busy_ms"), "bound_ms": b.get("bound_ms"),
                         "binds": b.get("binds"), "hardware": _hw_basis(b.get("hardware")),
                         "speed_of_light_pct": round(100 * b["bound_ms"] / step) if b.get("bound_ms") and step else None,
                         "source": {"file": s.get("file"), "what": "driver's median engine.step() wall time"},
                         "bound_source": {"file": f"runs/{d.name}/artifacts/profile_summary.json",
                                          "row": f"{s.get('scenario')} window {w.get('k')}",
                                          "how": "arc/planner/scenario_bounds.py bound() at the shape that ran",
                                          "layout": _layout_text((summ or {}).get("topology"))}})
    return {"builds_on": ({k: basis[-1].get(k) for k in ("v0", "v05", "who", "t", "why")} if basis else None),
            "blocking_gaps": list(gaps.values()), "layout": _layout_text((summ or {}).get("topology")),
            "setting": (summ or {}).get("setting"), "summary_file": f"runs/{d.name}/artifacts/profile_summary.json" if summ else None,
            "scenarios": rows}


def own_scenarios(d: Path) -> list[dict]:
    """A stage run's own measured step per scenario before its profile summary exists: the median step of each
    scenario file's first window (profile/<job>/<scenario>.json), against v0.5's bound for the batch that ran
    (artifacts/scenario_bounds.json: the scenario's row, or its shape at the users that ran). Same rows as v1_scenarios."""
    bf = d / "artifacts" / "scenario_bounds.json"
    try:
        bounds = json.loads(bf.read_text()) if bf.exists() else {}
    except (OSError, ValueError):
        bounds = {}
    rows = {r.get("id"): r for r in bounds.get("rows") or [] if isinstance(r, dict)}
    best: dict = {}
    for f in sorted((d / "profile").glob("*/*.json")) if (d / "profile").exists() else []:
        if f.name in ("tool_outputs.json", "kernels.json", "job_result.json"):
            continue
        try:
            x = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        sc = x.get("scenario") if isinstance(x, dict) else None
        sc = sc if isinstance(sc, dict) else {"id": sc}
        w = (x.get("windows") or [{}])[0] if isinstance(x.get("windows"), list) else {}
        steps = [v for v in (w.get("step_ms") or ((w.get("recorded") or {}).get("meta") or {}).get("step_ms") or []) if _num(v)]
        if not sc.get("id") or not steps:
            continue
        ran = ((x.get("batch_on_this_replica") or {}).get("ran")) or sc.get("batch")
        row = rows.get(sc["id"]) or {}
        b = row.get("bound") or {}
        shape = next((z for z in b.get("shapes") or [] if z.get("users") == ran), None)
        bound = shape.get("bound_ms") if shape else (b.get("bound_ms") if row.get("batch") == ran else None)
        med = round(sorted(steps)[len(steps) // 2] if len(steps) % 2 else sum(sorted(steps)[len(steps) // 2 - 1:len(steps) // 2 + 1]) / 2, 3)
        r = {"scenario": sc["id"], "kind": sc.get("kind") or row.get("kind"), "job": f.parent.name, "batch": ran, "prompt_tokens": sc.get("prompt_tokens"),
             "window": w.get("what"), "k": w.get("k"), "measured_ms": med, "busy_ms": None, "bound_ms": bound,
             "binds": (shape or b).get("binds"), "hardware": _hw_basis(b.get("hardware")),
             "speed_of_light_pct": round(100 * bound / med) if bound and med else None,
             "source": {"file": f"runs/{d.name}/{f.relative_to(d)}", "what": f"median of {len(steps)} engine steps, the window's driver timings"},
             "bound_source": {"file": f"runs/{d.name}/artifacts/scenario_bounds.json", "row": sc["id"] + (f" at {ran} users" if shape else ""),
                              "how": "arc/planner/scenario_bounds.py bound() at the shape that ran", "layout": _layout_text(bounds.get("topology"))},
             "t": f.stat().st_mtime}
        if sc["id"] not in best or len(steps) > best[sc["id"]][0]:
            best[sc["id"]] = (len(steps), r)
    return [r for _, r in best.values()]


def _hw_basis(hw: dict | None) -> str | None:
    """The hardware values a bound was calculated with: "measured" when every rate came from a measurement (a KB
    finding), "datasheet" otherwise, None when the bound does not say (older summaries)."""
    labels = [str((v or {}).get("label") or "") for v in (hw or {}).values()]
    if not labels:
        return None
    return "measured" if all("measured" in x for x in labels) else "datasheet"


def _v1_step(v1: dict | None) -> dict | None:
    """The speed-of-light panel of a v1 run: its one-user short decode step (D1) against its bound, else its first
    decode window with both numbers."""
    rows = [r for r in (v1 or {}).get("scenarios") or [] if r["kind"] == "decode" and r["measured_ms"] and r["bound_ms"]]
    r = next((r for r in rows if r["scenario"] == "D1"), rows[0] if rows else None)
    if r is None:
        return None
    users = f"{r['batch']} user{'s' if (r['batch'] or 1) != 1 else ''}"
    return {"label": f"Decode step, {users}", "measured": r["measured_ms"], "bound": r["bound_ms"], "projected": None,
            "context": f"{users}, {r['prompt_tokens']:,} tokens each, {v1.get('setting') or 'the run setting'} ({r['scenario']})",
            "bound_context": f"{users} at {r['prompt_tokens']:,} tokens", "layout": v1.get("layout"), "binds": r["binds"],
            "hardware": r["hardware"], "source": r["source"], "bound_source": r["bound_source"]}


_TTL_S = 30.0
_ttl: dict = {}


def _ttl_cached(fn):
    """Answers kept TTL_S seconds per checkout and arguments: every run's spec is read to find a model's runs, and the
    page asks for them several times a load."""
    def wrap(*a):
        k = (fn.__name__, str(ledger.ROOT), a)
        hit = _ttl.get(k)
        if hit and time.time() - hit[0] < _TTL_S:
            return hit[1]
        v = fn(*a)
        _ttl[k] = (time.time(), v)
        return v
    wrap.__name__ = fn.__name__
    wrap.__doc__ = fn.__doc__
    return wrap


# the two lookups every stages() call makes before its cache check (they read every run's profile and analysis files):
# kept TTL_S seconds per checkout and model, like the model's run list
_profile_dir = _ttl_cached(_profile_dir)
_analysis_file = _ttl_cached(_analysis_file)


_mhw_cache: dict = {}


def _model_hw(run: str, d: Path) -> tuple[str | None, str | None, int | None]:
    """A run's model id, GPU type and count (kept per spec and roofline file time: every page asks this of every run)."""
    try:
        k = (str(d), *((d / f).stat().st_mtime_ns if (d / f).exists() else 0 for f in ("spec.json", "analysis/roofline.json")))
    except OSError:
        k = None
    if k is not None and k in _mhw_cache:
        return _mhw_cache[k]
    v = _model_hw_read(run, d)
    if k is not None:
        _mhw_cache[k] = v
    return v


def _model_hw_read(run: str, d: Path) -> tuple[str | None, str | None, int | None]:
    """A run's model id, GPU type and count: its spec, else its roofline, else the Inkling results run built by hand."""
    try:
        spec = json.loads((d / "spec.json").read_text()) if (d / "spec.json").exists() else {}
        roof = json.loads((d / "analysis" / "roofline.json").read_text()) if (d / "analysis" / "roofline.json").exists() else {}
    except (OSError, ValueError):
        return None, None, None
    model = spec.get("model") or (roof.get("model") or {}).get("name")
    hw = spec.get("hardware") or roof.get("hardware") or {}
    if not model:   # the Inkling results run was built by hand: its model and machine are fixed (arc/inkling_app.py)
        from arc import inkling_app
        if run == inkling_app.RUN:
            model, hw = inkling_app.MODEL, {"gpu": "H200", "count": 1}
    if not model:   # a lane's run folder with no spec: its name says the model and machine (profile-dsv41-h200x4-1203)
        m = re.search(r"(?:^|-)(dsv41|deepseek-v4-1-flash|inkling-2-mini)-?(h\d+)x(\d+)", run)
        if m:
            model = {"dsv41": "deepseek-ai/DeepSeek-V4.1-Flash", "deepseek-v4-1-flash": "deepseek-ai/DeepSeek-V4.1-Flash",
                     "inkling-2-mini": "thinkingmachines/Inkling-2-Mini"}[m.group(1)]
            hw = {"gpu": m.group(2).upper(), "count": int(m.group(3))}
    return model, hw.get("gpu"), hw.get("count")


@_ttl_cached
def _same_machine_runs(run: str) -> list[tuple[str, Path]]:
    """The runs (this one included) of this run's model on this run's machine: model id, GPU type and count."""
    d = run_dir(run)
    if d is None:
        return []
    me = _model_hw(run, d)
    out = [(run, d)]
    for rid, rd in run_index().items():
        if rid != run and me[0] and not rid.endswith("-dry") and _model_hw(rid, rd) == me:
            try:   # a dry run simulates its numbers: never evidence for another run
                if (rd / "spec.json").exists() and json.loads((rd / "spec.json").read_text()).get("dry_run"):
                    continue
            except (OSError, ValueError):
                continue
            out.append((rid, rd))
    return out


def fixed_points(run: str) -> list[dict]:
    """Every valid fixed-benchmark point measured for this run's model on this run's machine, by any run (the fixed
    benchmark runs' ledger stream `benchmark`, kind load_done), in the shape of the run's own points: so the page can
    show the latest valid point for each engine and load, and say which run measured it and when. A published reference
    row (kind reference_published) whose recorded config is the fixed benchmark's (fixed_benchmark.published_differs)
    is the same test's reference too, labelled published with its source."""
    out = []
    runs = _same_machine_runs(run)
    model = _model_hw(*runs[0])[0] if runs else None
    for rid, rd in runs:
        if not (rd / "ledger" / "benchmark.jsonl").exists():
            continue
        for li, r in enumerate(_read(rd, "benchmark")):
            if r.get("kind") == "reference_published":
                pub = _published_point(rid, li, r, model)
                if pub:
                    out.append(pub)
                continue
            if r.get("kind") != "load_done" or r.get("benchmark") != "fixed":
                continue
            setting = (r.get("named_setting") or {}).get("name")
            for p in r.get("points") or []:
                if p.get("valid") is not True or p.get("fixed_benchmark") is False or not p.get("tput_per_gpu"):
                    continue
                out.append({"line": li + 1, "metrics": {k: p.get(k) for k in (   # every standard metric the load recorded
                                "tput_per_gpu", "output_tput_per_gpu", "p50_intvty", "p90_intvty", "p50_ttft", "p90_ttft", "p50_itl", "p90_itl",
                                "cache_hit_rate", "acceptance_length") if _num(p.get(k)) is not None},
                            "measured_note": r.get("measured"), "scored": _scored(r), "server_metrics": p.get("server_metrics"),"engine": "resin" if r.get("engine") == "resin" else r.get("engine"), "role": "ours" if r.get("engine") == "resin" else "reference",
                            "conc": p.get("conc"), "tput_per_gpu": p.get("tput_per_gpu"), "output_tput_per_gpu": p.get("output_tput_per_gpu"),
                            "p90_intvty": p.get("p90_intvty"), "p90_ttft": p.get("p90_ttft"), "valid": True, "mode": "official",
                            "duration_s": 3600, "t": _t(r.get("t")),   # one tag per load: two settings' loads at one concurrency are two points
                            "tag": f"{rid}, {r.get('engine')} {p.get('conc')} users{f', setting {setting}' if setting else ''}, record {li + 1}",
                            "run_id": rid, "app_id": r.get("app_id"), "commit": r.get("commit"),   # the runner records no commit yet
                            "setting": setting, "engine_src": Path(r["resin_src"]).name if r.get("resin_src") else None,
                            "forced_acceptance": r.get("synthetic_al"),
                            "settings": f"fixed benchmark{f', setting {setting}' if setting else ''}",
                            "requests": p.get("requests_finished", p.get("requests")), "errors": p.get("requests_failed", p.get("errors")),
                            "note": r.get("measured") or None, "source": f"runs/{rid}/ledger/benchmark.jsonl (load_done)"})
    if model == "deepseek-ai/DeepSeek-V4.1-Flash":
        out.extend(_neon_dsv41_points())
    # one measurement recorded in two runs (a stage run that copied a fixed-benchmark load) counts once: the fixed-benchmark run's
    seen: dict = {}
    for x in sorted(out, key=lambda x: (not str(x["run_id"]).startswith("fixedbench"), x["t"] or 0)):
        seen.setdefault((x["role"], x["conc"], x["tput_per_gpu"], x.get("p90_ttft")), x)
    return sorted(seen.values(), key=lambda x: x["t"] or 0)


def _neon_dsv41_points() -> list[dict]:
    """Verified Arc · Neon AgentX points recorded in runs/neon-dsv41/*-agentx-*.json (Dec 4–6 TP4+EP4 runs).
    Official 3600s loads carry mode='official'; shorter 600s sweep loads carry mode='official_600s' with duration_s=600
    so callers and the UI always distinguish window length honestly."""
    neon_dir = ledger.ROOT / "runs" / "neon-dsv41"
    if not neon_dir.is_dir():
        return []
    out: list[dict] = []
    keys = ("tput_per_gpu", "output_tput_per_gpu", "p50_intvty", "p90_intvty", "p50_ttft", "p90_ttft",
            "p50_itl", "p90_itl", "cache_hit_rate", "acceptance_length")
    for f in sorted(neon_dir.glob("*-agentx-*.json")):
        if f.name.endswith(".live.json"):
            continue
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        setting = d.get("setting")
        pts = ((d.get("result") or {}).get("points")) or []
        if not setting or not pts:
            continue
        ts_raw = d.get("ended_at") or d.get("started_at")
        ts_iso = (str(ts_raw).replace(" ", "T") + "-08:00") if ts_raw and "T" not in str(ts_raw) and "+" not in str(ts_raw) else ts_raw
        ts = _t(ts_iso) or f.stat().st_mtime
        for idx, p in enumerate(pts):
            if p.get("valid") is not True or not _num(p.get("tput_per_gpu")):
                continue
            dur = int(p.get("duration_s") or d.get("duration_s") or 0)
            is_full = dur >= 3000
            conc = p.get("conc")
            note = "measured (3600s official)" if is_full else f"measured ({dur}s AgentX sweep)"
            metrics = {k: p.get(k) for k in keys if _num(p.get(k)) is not None}
            out.append({
                "line": None,
                "metrics": metrics,
                "measured_note": note,
                "scored": is_full,
                "server_metrics": p.get("server_metrics"),
                "engine": "resin",
                "role": "ours",
                "conc": conc,
                "tput_per_gpu": p.get("tput_per_gpu"),
                "output_tput_per_gpu": p.get("output_tput_per_gpu"),
                "p90_intvty": p.get("p90_intvty"),
                "p90_ttft": p.get("p90_ttft"),
                "valid": True,
                "mode": "official" if is_full else "official_600s",
                "duration_s": dur or 600,
                "t": ts + idx * 0.001,
                "tag": f"neon-dsv41/{f.stem}, resin {conc} users, setting {setting} ({dur}s)",
                "run_id": f"neon-dsv41/{f.stem}",
                "app_id": d.get("app_id"),
                "commit": None,
                "setting": setting,
                "engine_src": None,
                "forced_acceptance": (d.get("overrides") or {}).get("synthetic_al"),
                "settings": f"fixed benchmark ({dur}s), setting {setting}",
                "requests": p.get("requests_finished", p.get("requests")),
                "errors": p.get("requests_failed", p.get("errors")),
                "note": note,
                "source": f"runs/neon-dsv41/{f.name}",
            })
    return out


def _scored(r: dict) -> bool:
    """A load that counts, as infra/launcher/launch.scored_load and the sweep count it: measured in full (not
    "measured, partial"), not a diagnostic or capture load."""
    from arc import sweep
    return r.get("measured") == "measured" and sweep.key_of(r) is not None


def v0_points(run: str) -> list[dict]:
    """The app's v0 measurements (kind v0_point: the same harness, trace, time and loads with speculative decoding off)
    of this model on this machine, as points of mode "v0": shown labelled, never set beside the fixed benchmark's
    reference (docs/benchmark_fixed.md, Two named benchmarks)."""
    out = []
    for rid, rd in _same_machine_runs(run):
        if not (rd / "ledger" / "benchmark.jsonl").exists():
            continue
        for li, r in enumerate(_read(rd, "benchmark")):
            p = r.get("point") if r.get("kind") == "v0_point" and not r.get("error") else None
            if not isinstance(p, dict) or p.get("valid") is not True or _num(p.get("tput_per_gpu")) is None:
                continue
            spec = "speculative decoding off (no drafting)" if not r.get("draft_tokens") else f"{r.get('draft_tokens')} draft tokens"
            out.append({"conc": p.get("conc"), "tput_per_gpu": p.get("tput_per_gpu"), "output_tput_per_gpu": p.get("output_tput_per_gpu"),
                        "p90_intvty": p.get("p90_intvty"), "p90_ttft": p.get("p90_ttft"), "engine": "resin", "role": "ours",
                        "mode": "v0", "mode_detail": f"v0 metrics, {spec}", "duration_s": p.get("duration_s"), "valid": True,
                        "t": _t(r.get("t")), "tag": f"{rid}, {r.get('tag')}, record {li + 1}", "run_id": rid, "app_id": None,
                        "commit": r.get("commit"), "setting": (r.get("named_setting") or {}).get("name"),
                        "settings": f"v0 metrics: {spec}; not the fixed benchmark, never compared with its reference",
                        "requests": p.get("requests"), "errors": p.get("errors"), "sample": False,
                        "source": f"runs/{rid}/ledger/benchmark.jsonl (v0_point)"})
    return out


def _published_point(rid: str, li: int, r: dict, model: str | None) -> dict | None:
    """A published reference row as the fixed benchmark's reference point, or None when its recorded config is not the
    fixed benchmark's (another test: compared on its own basis, never beside a fixed-benchmark number)."""
    from arc import fixed_benchmark as fb
    conc = r.get("conc", r.get("users"))
    if not model or not isinstance(conc, int) or _num(r.get("tput_per_gpu")) is None:
        return None
    try:
        if fb.published_differs(r, model):
            return None
    except Exception:  # noqa: BLE001 - a row the check cannot read is not shown as the same test
        return None
    keys = ("tput_per_gpu", "output_tput_per_gpu", "p90_intvty", "p90_ttft", "median_ttft")
    return {"line": li + 1, "metrics": {k: r.get(k) for k in keys if _num(r.get(k)) is not None},
            "engine": r.get("engine"), "role": "reference", "conc": conc, "tput_per_gpu": r.get("tput_per_gpu"),
            "output_tput_per_gpu": r.get("output_tput_per_gpu"), "p90_intvty": r.get("p90_intvty"),
            "p90_ttft": r.get("p90_ttft"), "valid": True, "mode": "official", "duration_s": 3600, "t": _t(r.get("t")),
            "published": True, "published_source": r.get("source"), "measured_on": r.get("date"),
            "tag": f"{rid}, {r.get('engine')} {conc} users, published by InferenceX, record {li + 1}",
            "run_id": rid, "app_id": None, "commit": None, "setting": None, "engine_src": None, "forced_acceptance": None,
            "settings": "fixed benchmark, published by InferenceX", "requests": r.get("requests"), "errors": None,
            "note": r.get("summary"), "measured_note": None, "server_metrics": None,
            "source": f"runs/{rid}/ledger/benchmark.jsonl (reference_published), from {r.get('source')}"}


# ---------- time accounting of a fixed-benchmark load (arc/time_accounting.py), each term marked ----------
# How each term of arc.time_accounting is found. "measured": read from the harness's or the server's own records;
# "worked out": arithmetic on measured numbers only; "inferred": a rule decides what the measured time is called (the
# time is measured, the split or the cause is not); "not measured": no record has it, and no number is shown.
# A key this table does not know is shown as "basis not stated", never as measured (the owner's rule, Dec 3).
_SPLIT = "split from the measured reply time by a rule: the part of a chunk gap above 2x the request's own median gap counts as stopped"
ACCOUNTING_TERMS = [  # (group, key path, label, unit, mark, how)
    ("per_token", "ms_per_output_token", "Reply time per output token", "ms", "measured",
     "client side: each request's time after its first token over its output tokens after the first, summed over requests"),
    ("per_token", "steady_ms_per_token", "Steady decode", "ms", "inferred", _SPLIT + "; the rest of each gap is steady"),
    ("per_token", "stalled_behind_a_prompt_ms_per_token", "Stopped behind another request's prompt", "ms", "inferred",
     _SPLIT + "; the cause is inferred: another measured request was reading its prompt at that moment"),
    ("per_token", "stalled_otherwise_ms_per_token", "Stopped, no prompt in flight", "ms", "inferred", _SPLIT + "; no other request was reading a prompt"),
    ("per_token", "ttft_ms_per_output_token", "First token, spread over the output tokens", "ms", "worked out",
     "the measured TTFT of every request, summed, over the output tokens after the first"),
    ("ttft", "ttft_ms.p50", "TTFT p50", "ms", "measured", "client side, the harness's time to first token"),
    ("ttft", "ttft_ms.p90", "TTFT p90", "ms", "measured", "client side, the harness's time to first token"),
    ("ttft", "ttft_parts_ms_mean.ttft", "TTFT, mean", "ms", "measured", "client side, the harness's time to first token"),
    ("ttft", "ttft_parts_ms_mean.http_ack", "Request sent to acknowledged", "ms", "measured", "client side: the harness's request start to its acknowledgement"),
    ("ttft", "ttft_parts_ms_mean.server_queue", "Waiting in the server's queue", "ms", "measured", "the server's own metrics (vLLM request_queue_time, ours queue_time)"),
    ("ttft", "ttft_parts_ms_mean.server_prompt", "Reading the prompt on the server", "ms", "measured", "the server's own metrics (vLLM request_prefill_time)"),
    ("ttft", "ttft_parts_ms_mean.unattributed", "Rest of TTFT, not attributed", "ms", "worked out",
     "TTFT less the parts above that were measured: what it was spent on is not measured"),
    ("load", "tokens_per_chunk", "Output tokens per streamed chunk", "", "measured", "client side: output tokens over chunks received"),
    ("load", "chunk_gap_p50_ms", "Gap between chunks, p50", "ms", "measured", "client side"),
    ("load", "in_flight_decoding.mean", "Requests decoding, mean", "", "measured", "client side: requests past their first token, sampled every 0.5 s"),
    ("load", "in_flight_reading_prompt.mean", "Requests reading a prompt, mean", "", "measured", "client side: requests before their first token, sampled every 0.5 s"),
    ("load", "requests", "Requests measured", "", "measured", "the harness's profiling requests"),
    ("load", "total_tok_s_per_gpu", "Total tok/s/GPU", "tok/s/GPU", "measured", "the harness"),
    ("load", "output_tok_s_per_gpu", "Output tok/s/GPU", "tok/s/GPU", "measured", "the harness"),
    ("server", "server.cache_hit_rate", "Prefix cache hit rate", "", "measured", "the server's own metrics, read by the harness"),
    ("server", "server.acceptance_length", "Acceptance length", "tokens", "measured", "the server's own metrics, read by the harness"),
]
_KNOWN_SIDE = {"label", "source", "server", "error", "step_ms_at_batch", "decoding_per_10_min", "ttft_ms", "ttft_parts_ms_mean",
               "in_flight_decoding", "in_flight_reading_prompt", "output_tokens_after_first", "output_tokens", "input_tokens",
               "window_s", "stalled_ms_per_token"}


def _rel(p) -> str | None:
    """A harness folder named from the home it is in (homes are worktrees: the path past autoresearch-claude*/)."""
    return re.sub(r"^.*/autoresearch-claude[^/]*/", "", str(p)) if p else None


def _at(side: dict, path: str):
    v = side
    for k in path.split("."):
        v = v.get(k) if isinstance(v, dict) else None
    return v


def _cell(side: dict | None, path: str, mark: str) -> dict:
    """One engine's value of a term: a number only when the record has one; a server term counts only when the
    server's metrics were read; an explicit {"value", "measured", "how"} from the runner wins."""
    v = _at(side or {}, path)
    if isinstance(v, dict) and "value" in v:
        m = "measured" if v.get("measured") is True else "not measured" if v.get("value") is None else (v.get("mark") or "inferred")
        return {"value": v.get("value"), "mark": m, "how": v.get("how")}
    if path.startswith("server.") and not (side or {}).get("server", {}).get("read"):
        return {"value": None, "mark": "not measured", "how": "the server's metrics were not read for this load"}
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return {"value": None, "mark": "not measured", "how": v if isinstance(v, str) and v != "not measured" else None}
    return {"value": v, "mark": mark, "how": None}


def time_accounting(run: str) -> list[dict]:
    """Where each fixed-benchmark load's time went, ours against the reference, for this run's model on this run's
    machine: every term with its value per engine and its mark (measured, worked out, inferred, not measured). The
    loads are the ones a ledger record points to (stream accounting, field time_accounting) and the files in the
    runs' analysis folders; the newest load first."""
    out, seen = [], set()
    for rid, rd in _same_machine_runs(run):
        home = rd.parent.parent
        refs = []
        if (rd / "ledger" / "accounting.jsonl").exists():
            refs = [r for r in _read(rd, "accounting") if r.get("time_accounting")]
        files = {str((home / r["time_accounting"]).resolve()): r for r in refs if (home / r["time_accounting"]).exists()}
        for f in sorted((rd / "analysis").glob("time_accounting*.json")) if (rd / "analysis").exists() else []:
            files.setdefault(str(f.resolve()), None)
        done = [r for r in _read(rd, "benchmark") if r.get("kind") == "load_done"] if (rd / "ledger" / "benchmark.jsonl").exists() else []
        for f, rec in files.items():
            if f in seen:
                continue
            seen.add(f)
            try:
                d = json.loads(Path(f).read_text())
            except (OSError, ValueError):
                continue
            ours, ref = d.get("ours") or {}, d.get("ref") or {}
            m = re.search(r"/c(\d+)(/|$)", str(ours.get("source") or "")) or re.search(r"_c(\d+)_", Path(f).name)
            load = (rec or {}).get("load") or (int(m.group(1)) if m else None)
            setting = (rec or {}).get("setting")
            when = [r for r in done if r.get("engine") == "resin" and str(r.get("conc")) == str(load) and not r.get("error")
                    and (not setting or (r.get("named_setting") or {}).get("name") == setting)]
            terms = [{"group": g, "key": k, "label": lab, "unit": u, "how": how, "ours": _cell(ours, k, mk), "ref": _cell(ref, k, mk)}
                     for g, k, lab, u, mk, how in ACCOUNTING_TERMS]
            # the server's numbers the file lacks but the load's own record has (the runner read the server's metrics)
            pt = next((p for p in (when[-1].get("points") or []) if str(p.get("conc")) == str(load)), {}) if when else {}
            for t in terms:
                k = t["key"].removeprefix("server.")
                if t["group"] == "server" and t["ours"]["value"] is None and isinstance(pt.get(k), (int, float)):
                    forced = when[-1].get("synthetic_al") if k == "acceptance_length" else None
                    t["ours"] = {"value": pt[k], "mark": "measured", "how": f"the server's own metrics ({pt.get('server_metrics') or 'engine'}), "
                                 f"from the load's record: runs/{rid}/ledger/benchmark.jsonl, load_done"
                                 + (f"; the load forced acceptance to {forced} (synthetic_al), so this is not the model's own acceptance" if forced else "")}
            for side_name, side in (("ours", ours), ("ref", ref)):
                for k, v in side.items():
                    if k not in _KNOWN_SIDE and not any(t["key"] == k for t in terms):
                        t = {"group": "other", "key": k, "label": k.replace("_", " "), "unit": "", "how": None,
                             "ours": {"value": None, "mark": "not measured", "how": None}, "ref": {"value": None, "mark": "not measured", "how": None}}
                        terms.append(t)
                    t = next((t for t in terms if t["key"] == k), None)
                    if t and t["group"] == "other":
                        num = isinstance(v, (int, float)) and not isinstance(v, bool)
                        t[side_name] = {"value": v if num else None, "mark": "basis not stated" if num else "not measured", "how": None}
            step = {}
            for side_name, side in (("ours", ours), ("ref", ref)):
                for b, x in (side.get("step_ms_at_batch") or {}).items():
                    step.setdefault(int(b), {})[side_name] = {"p50": x.get("p50_ms"), "p90": x.get("p90_ms"), "chunks": x.get("chunks")}
            out.append({"run_id": rid, "file": os.path.relpath(f, home), "load": load, "setting": setting,
                        "ours_label": ours.get("label") or "ours", "ref_label": ref.get("label") or "reference",
                        "t": _t(when[-1]["t"]) if when else Path(f).stat().st_mtime, "t_basis": "the load's record" if when else "the file was written",
                        "app_id": (rec or {}).get("app_id"), "terms": terms,
                        "sources": {"ours": _rel(ours.get("source")), "ref": _rel(ref.get("source"))},
                        "step_at_batch": [{"batch": b, **v} for b, v in sorted(step.items())],
                        "step_how": "client side: the median gap between streamed chunks while B requests were decoding; not the engine's own step time",
                        "gaps": d.get("gaps_ms_per_output_token") or [], "server_read": {"ours": bool((ours.get("server") or {}).get("read")),
                                                                                         "ref": bool((ref.get("server") or {}).get("read"))}})
    return sorted(out, key=lambda x: -(x["t"] or 0))


# ---------- the evidence join: every box shows the best applicable evidence, from any run (the owner, Dec 3) ----------
# "There should be absolutely no missing information. If other variants are measured before, if parts of other
# versions exist before, they should be shown in any run - referenced. Not left empty." For each stage's key and for
# the speed of light: this run's own measured value wins; else the newest one any run of the same model on the same
# machine measured, in any home, labelled with its run, setting and time. A box with nothing anywhere says what the
# app is doing to get it (a started load, job or phase with no result yet), or that nothing is queued.
_NOT_EVIDENCE = {None, "", "not yet", "not measured", "none"}
PENDING_HOURS = 24   # a start older than this with no result is not "in progress": it shows as a gap


def _is_evidence(k: dict | None) -> bool:
    return bool(k) and (k.get("value") if not isinstance(k.get("value"), str) else k.get("value").strip().lower()) not in _NOT_EVIDENCE


def _setting_of(s: dict) -> str | None:
    v1 = s.get("v1") or {}
    return v1.get("setting") or (s.get("meta") or {}).get("setting")


def _when(s: dict, sid: str) -> float | None:
    st = next((x for x in s.get("stages") or [] if x["id"] == sid), None)
    return (st or {}).get("last") or (s.get("meta") or {}).get("created")


def _created(d: Path, spec: dict) -> float | None:
    """When a run was made: its run_created record, else its spec file's time (a run built by hand: None)."""
    if (d / "ledger" / "control.jsonl").exists():
        made = next((r for r in _read(d, "control") if r.get("kind") == "run_created"), None)
        if made:
            return made.get("created") or _t(made.get("t"))
    return (d / "spec.json").stat().st_mtime if spec else None


def _num(x) -> float | None:
    """A finite number, or None (a NaN or an infinity in a record is not a measurement)."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        import math
        return float(x) if math.isfinite(x) else None
    return None


def _latency_of(rid: str, rd: Path) -> list[dict]:
    """A run's measured TTFT and ITL: its fixed-benchmark loads (benchmark stream) and its load points (points stream),
    TTFT in s and ITL in ms, each with its engine, load, whether it is the standard benchmark, its time and record."""
    out = []
    if (rd / "ledger" / "benchmark.jsonl").exists():
        for i, r in enumerate(_read(rd, "benchmark")):
            if r.get("kind") == "v0_point" and isinstance(r.get("point"), dict) and not r.get("error"):
                p = r["point"]   # the app's own v0 measurement (stage v0's metrics), not the fixed benchmark's setting
                if p.get("valid") is not False and _num(p.get("p90_ttft")) is not None:
                    itl = lambda k: _num(p.get(k)) * 1e3 if _num(p.get(k)) is not None else None  # noqa: E731  (s -> ms)
                    spec = "speculative decoding off" if not r.get("draft_tokens") else f"{r.get('draft_tokens')} draft tokens"
                    out.append({"run_id": rid, "t": _t(r.get("t")), "engine": "resin", "conc": p.get("conc"), "standard": False, "test": "v0",
                                "setting": (r.get("named_setting") or {}).get("name"), "mode": f"v0 metrics ({spec})",
                                "ttft_p50_s": _num(p.get("p50_ttft")), "ttft_p90_s": _num(p.get("p90_ttft")),
                                "itl_p50_ms": itl("p50_itl"), "itl_p90_ms": itl("p90_itl"), "valid": True,
                                "source": {"file": f"runs/{rid}/ledger/benchmark.jsonl", "line": i + 1, "kind": "v0_point"}})
                continue
            if r.get("kind") != "load_done":
                continue
            for p in r.get("points") or []:
                if p.get("valid") is not True or _num(p.get("p90_ttft")) is None:
                    continue
                itl = lambda k: _num(p.get(k)) * 1e3 if _num(p.get(k)) is not None else None  # noqa: E731  (s -> ms)
                out.append({"run_id": rid, "t": _t(r.get("t")), "engine": r.get("engine"), "conc": p.get("conc"), "standard": True, "test": "fixed",
                            "setting": (r.get("named_setting") or {}).get("name"), "ttft_p50_s": _num(p.get("p50_ttft")),
                            "ttft_p90_s": _num(p.get("p90_ttft")), "itl_p50_ms": itl("p50_itl"), "itl_p90_ms": itl("p90_itl"),
                            "source": {"file": f"runs/{rid}/ledger/benchmark.jsonl", "line": i + 1, "kind": "load_done"}})
    if (rd / "ledger" / "gate.jsonl").exists():   # a gate's own load points (gate_verdict points[]): our candidate's
        for i, r in enumerate(_read(rd, "gate")):
            for p in r.get("points") or [] if isinstance(r.get("points"), list) else []:
                if not isinstance(p, dict) or _num(p.get("p90_ttft")) is None or p.get("valid") is False:
                    continue
                out.append({"run_id": rid, "t": _t(r.get("t")), "engine": "resin", "conc": p.get("conc"),
                            "standard": str(p.get("mode") or "").startswith("official"), "test": "gate", "setting": r.get("commit"), "mode": p.get("mode") or "gate",
                            "ttft_p50_s": _num(p.get("p50_ttft")), "ttft_p90_s": _num(p.get("p90_ttft")),
                            "itl_p50_ms": _num(p.get("p50_itl_ms")), "itl_p90_ms": _num(p.get("p90_itl_ms")),
                            "source": {"file": f"runs/{rid}/ledger/gate.jsonl", "line": i + 1, "kind": r.get("kind")}})
    if (rd / "ledger" / "points.jsonl").exists():
        for i, r in enumerate(_read(rd, "points")):
            if _num(r.get("p90_ttft")) is None or str(r.get("kind", "")).endswith("correction"):
                continue
            eng = str(r.get("engine") or ("vllm" if r.get("kind") == "ref_point" else ""))
            out.append({"run_id": rid, "t": _t(r.get("t")), "engine": "resin" if "resin" in eng else "vllm" if "vllm" in eng else eng,
                        "conc": r.get("conc"), "standard": str(r.get("mode") or "").startswith("official"),
                        "test": "fixed" if str(r.get("mode") or "").startswith("official") else "dev", "setting": r.get("commit"),
                        "mode": r.get("mode"), "ttft_p50_s": _num(r.get("p50_ttft")), "ttft_p90_s": _num(r.get("p90_ttft")),
                        "itl_p50_ms": _num(r.get("p50_itl_ms")), "itl_p90_ms": _num(r.get("p90_itl_ms")),
                        "valid": r.get("valid") is not False, "invalid_reason": r.get("invalid_reason"),
                        "source": {"file": f"runs/{rid}/ledger/points.jsonl", "line": i + 1, "kind": r.get("kind")}})
    return out


def _host_of(rid: str, rd: Path) -> list[dict]:
    """A run's measured host time per decode step (time the GPU waits for the host between kernels, one user where it
    says): the engine phase's step regimes (host_gap_ms), the profiler's device summaries (profile/*/tool_outputs.json,
    devices[*].gap_ms) and its decode windows (profile/*/D*.json, windows[*].ranks[*].gap_ms)."""
    out = []
    if (rd / "ledger" / "phases.jsonl").exists():
        for i, r in enumerate(_read(rd, "phases")):
            reg = ((r.get("result") or {}).get("step") or {}).get("regimes") if isinstance(r.get("result"), dict) else None
            for g in reg or []:
                if _num(g.get("host_gap_ms")) is not None:
                    out.append({"run_id": rid, "t": _t(r.get("t")), "ms": g["host_gap_ms"], "batch": g.get("batch"),
                                "what": f"engine step at batch {g.get('batch')}: wall time less GPU busy time (context length not recorded)",
                                "source": {"file": f"runs/{rid}/ledger/phases.jsonl", "line": i + 1, "kind": r.get("kind")}})
    for f in sorted((rd / "profile").glob("*/tool_outputs.json")) if (rd / "profile").exists() else []:
        try:
            dev = json.loads(f.read_text()).get("devices") or []
        except (OSError, ValueError, AttributeError):
            continue
        gaps = [_num(x.get("gap_ms")) for x in dev if isinstance(x, dict) and _num(x.get("gap_ms")) is not None]
        if gaps:
            out.append({"run_id": rid, "t": f.stat().st_mtime, "ms": round(max(gaps), 3), "batch": None,
                        "what": "GPU idle between kernels per step, from the profiler (the slowest GPU)",
                        "source": {"file": str(f.relative_to(rd.parent.parent)), "field": "devices[*].gap_ms"}})
    for f in sorted((rd / "profile").glob("*/*.json")) if (rd / "profile").exists() else []:
        if f.name in ("tool_outputs.json", "kernels.json", "job_result.json"):
            continue
        try:
            x = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        sc = x.get("scenario") if isinstance(x, dict) else None
        sc = sc if isinstance(sc, dict) else {"id": sc or f.stem}
        gaps = []
        for w in x.get("windows") or []:
            if not isinstance(w, dict):
                continue
            for rk in (w.get("ranks") or []) + ((w.get("recorded") or {}).get("ranks") or []):
                if isinstance(rk, dict) and _num(rk.get("gap_ms")) is not None:
                    gaps.append((rk["gap_ms"], rk.get("busy_ms"), rk.get("span_ms")))
            if gaps:
                break   # the first window with per-rank times
        if not gaps:
            continue
        g, busy, span = max(gaps, key=lambda z: z[0])
        ran = (x.get("batch_on_this_replica") or {}).get("ran") or sc.get("batch")
        users = f"{ran} user{'s' if ran != 1 else ''}" if ran else "users not stated"
        ctx = f", {sc['prompt_tokens']:,}-token prompts" if _num(sc.get("prompt_tokens")) else ""
        text = f"{sc.get('id')}, {users}{ctx}"
        out.append({"run_id": rid, "t": f.stat().st_mtime, "ms": round(g, 2), "batch": ran, "scenario": sc.get("id"), "kind": sc.get("kind"),
                    "scenario_text": text,
                    "what": f"GPU idle between kernels per decode step, {text} (the profiler, the slowest GPU"
                            + (f"; busy {busy:.2f} ms of a {span:.2f} ms step)" if _num(busy) and _num(span) else ")"),
                    "source": {"file": str(f.relative_to(rd.parent.parent)), "field": "windows[*].ranks[*].gap_ms"}})
    return out


_model_cache: dict = {}


@_ttl_cached   # at most every 30 s: live runs write all the time, and each change re-reads every run of the model
def _model_stamp(run: str) -> tuple:
    """What changes when any run of this model on this machine records something: each run's newest ledger write and
    its profile folder's time (a box of this run may show another run's record)."""
    out = []
    for h in homes():   # the graded quality sessions (runs/bench-*/) of every home: a new one changes the model's pages too
        for b in h.glob("runs/bench-*"):
            try:
                out.append((str(b), b.stat().st_mtime_ns, 0))
            except OSError:
                continue
    for rid, rd in _same_machine_runs(run):
        try:
            out.append((rid, max((f.stat().st_mtime_ns for f in (rd / "ledger").glob("*.jsonl")), default=0),
                        (rd / "profile").stat().st_mtime_ns if (rd / "profile").exists() else 0))
        except OSError:
            continue
    return tuple(sorted(out))


def model_records(run: str) -> dict:
    """Every run of this run's model on this run's machine, read once per change: its latency and host-time records."""
    same = _same_machine_runs(run)
    stamp = _model_stamp(run)
    key = _model_hw(run, run_dir(run)) if run_dir(run) else None
    if key in _model_cache and _model_cache[key][0] == stamp:
        return _model_cache[key][1]
    lat, host = [], []
    for rid, rd in same:
        lat += _latency_of(rid, rd)
        host += _host_of(rid, rd)
    res = {"latency": lat, "host": host}
    _model_cache[key] = (stamp, res)
    return res


def best_latency(recs: list[dict], run: str) -> dict | None:
    """Our engine's TTFT and ITL to show: this run's own first, then the newest valid measurement (the lead, Dec 3:
    newest valid wins; the run's own first); whether it is the standard benchmark is said with it."""
    ours = [r for r in recs if r.get("engine") == "resin" and r.get("valid", True)]
    # v0's question is answered by v0's own measurement first (the app's v0 metrics), then the newest of any test
    return max(ours, key=lambda r: (r["run_id"] == run, r.get("test") == "v0", r.get("t") or 0), default=None)


def best_host(recs: list[dict], run: str) -> dict | None:
    """The host time per decode step to show: a record that names its scenario first (users and context); of those, the
    run's own, else the newest run that has them; and within that run the worst traffic scenario, not the smallest."""
    named = [r for r in recs if r.get("scenario_text") and r.get("kind") in ("decode", None)]
    if named:
        own = [r for r in named if r["run_id"] == run]
        pick = own or [r for r in named if r["run_id"] == max(named, key=lambda r: r.get("t") or 0)["run_id"]]
        return max(pick, key=lambda r: r["ms"])
    return max(recs, key=lambda r: (r["run_id"] == run, "/profile/" in "/" + str(r["source"].get("file")),
                                    r.get("batch") == 1 or r.get("scenario") == "D1", r.get("t") or 0), default=None)


def _from(r: dict, run: str) -> dict | None:
    """Where a value shown on this run's page was measured, when it is another run."""
    return None if r["run_id"] == run else {"run": r["run_id"], "t": r.get("t"), "setting": r.get("setting")}


def _fill_measured(run: str, stages_out: list[dict]) -> None:
    """v0's TTFT and ITL and v3's host time per decode step: this run's own records, else the newest any run of the same
    model on the same machine holds, labelled with that run (the owner, Dec 3: no box empty while a record exists)."""
    try:
        m = model_records(run)
    except (OSError, ValueError, TypeError):
        return
    lat, host = best_latency(m["latency"], run), best_host(m["host"], run)
    for st in stages_out:
        for i, f in enumerate(st.get("findings") or []):
            if f.get("title") == "TTFT and ITL" and f.get("value") is None and lat:
                load = f"{lat['conc']} users" if lat.get("conc") else "load not stated"
                how = ("the standard benchmark" if lat.get("standard") else lat["mode"] if lat.get("test") == "v0"
                       else f"a development run ({lat.get('mode') or 'not standard'})")
                itl = f", ITL p90 {lat['itl_p90_ms']:.1f} ms" if lat.get("itl_p90_ms") is not None else ", ITL not recorded"
                # pairs only within one test (the lead, Dec 3): the reference's number from the same test at the same load,
                # or that it has none; and, when ours is another test, the fixed benchmark's pair beside it, said to be one
                TESTS = {"fixed": "the fixed benchmark (speculative decoding on)", "v0": "v0 metrics (speculative decoding off)",
                         "dev": "a development run", "gate": "a gate's own load"}
                def newest(engine_ours: bool, test: str):
                    c = [r for r in m["latency"] if (r.get("engine") == "resin") == engine_ours and r.get("conc") == lat.get("conc")
                         and r.get("test") == test and (r.get("valid", True) or not engine_ours)]
                    return max(c, key=lambda r: (r.get("valid", True), r.get("t") or 0), default=None)
                ref = newest(False, lat.get("test"))
                def said(r):
                    return (f"TTFT p90 {r['ttft_p90_s']:.3g} s" + (f", ITL p90 {r['itl_p90_ms']:.1f} ms" if r.get("itl_p90_ms") is not None else "")
                            + ("" if r.get("valid", True) else f", not valid: {r.get('invalid_reason') or 'no reason recorded'}"))
                rtxt = (f"; the reference in the same test ({ref['engine']}, run {ref['run_id']}): {said(ref)}" if ref
                        else f"; the reference has no measurement from the same test ({TESTS.get(lat.get('test'), 'this test')}) at this load")
                pair = None
                if lat.get("test") != "fixed":
                    fo, fr = newest(True, "fixed"), newest(False, "fixed")
                    if fo and fr:
                        pair = {"ours": {k: fo.get(k) for k in ("run_id", "t", "ttft_p90_s", "itl_p90_ms", "source", "setting")},
                                "reference": {k: fr.get(k) for k in ("run_id", "t", "ttft_p90_s", "itl_p90_ms", "source", "engine")}, "test": "fixed"}
                        rtxt += (f". A different test, {TESTS['fixed']}, both engines: ours {fo['ttft_p90_s']:.3g} s, "
                                 f"the reference {fr['ttft_p90_s']:.3g} s TTFT p90")
                st["findings"][i] = {**_f("TTFT and ITL", round(lat["ttft_p90_s"], 3), "s", "measured", lat["source"],
                                          note=f"TTFT p90{itl}; {load}, {how}{rtxt}"), "from": _from(lat, run), "test": lat.get("test"),
                                     "reference": {**{k: ref.get(k) for k in ("engine", "run_id", "t", "ttft_p90_s", "itl_p90_ms", "conc", "source", "valid")},
                                                   "test": ref.get("test")} if ref else None,
                                     "fixed_pair": pair}
            if f.get("title") == "Host time per decode step" and f.get("value") is None and host:
                st["findings"][i] = {**_f("Host time per decode step", host["ms"], "ms", "measured", host["source"], note=host["what"]),
                                     "from": _from(host, run)}
                if not _is_evidence(st.get("key")):   # v3's answer, when the run has none of its own: the scenario on the box
                    st["key"] = {"label": "GPU idle per decode step", "value": host["ms"], "unit": "ms", "kind": "measured",
                                 "note": host["scenario_text"].replace(",000-token prompts", "k-token prompts") if host.get("scenario_text") else host["what"],
                                 "detail": host["what"], "source": host["source"], **({"from": _from(host, run)} if _from(host, run) else {})}
        k = st.get("key")
        mine = [r for r in m["latency"] if r["run_id"] == run and r.get("engine") == "resin"]
        if st["id"] == "v0" and k and k.get("value") == "not yet" and mine:   # it served a benchmark: it starts on Resin
            r = max(mine, key=lambda r: r.get("t") or 0)
            st["key"] = k = {"label": "Starts on Resin", "value": "yes", "kind": "measured", "note": "v0 metrics: not measured",
                             "detail": f"It served {r.get('conc')} users in a benchmark ({r['source']['file']}). TTFT and ITL: not measured.",
                             "source": r["source"]}
        if st["id"] == "v0" and k and "not measured" in str(k.get("note") or "") and lat:
            itl = f", ITL p90 {lat['itl_p90_ms']:.1f} ms" if lat.get("itl_p90_ms") is not None else ""
            dev = ("" if lat.get("standard") else f", {lat['mode']}" if lat.get("test") == "v0"
                   else f", a development run ({lat.get('mode') or 'not standard'})")
            st["key"] = {**k, "note": f"TTFT p90 {lat['ttft_p90_s']:.2f} s{itl} at {lat.get('conc')} users{dev}",
                         "detail": f"{k.get('detail', '')} TTFT and ITL from {lat['source']['file']}.".replace("TTFT and ITL: not measured. ", ""),
                         "latency_from": _from(lat, run), "latency_source": lat["source"]}


def with_evidence(own: dict, ev: dict, points: list[dict] | None = None, load: int = 16) -> dict:
    """The page's copy of a run's stages with every empty box filled from the evidence join: a stage whose key is empty
    or "not yet" shows the newest key another run of the model holds (key.from: its run, time and setting; own_key: the
    run's own), the speed of light likewise, and v4 the newest fixed-benchmark result at `load` users (standard first,
    else a development run, labelled). A box nothing fills says what is in progress (pending) or that nothing is."""
    import copy
    out = copy.deepcopy(own)
    run = out["run"]
    for st in out["stages"]:
        e = ev["stages"].get(st["id"])
        if not _is_evidence(st.get("key")) and e:
            st["own_key"] = st.get("key")
            st["key"] = {**e["key"], "from": {"run": e["run_id"], "t": e["t"], "setting": e.get("setting"), "stage": e.get("run_stage")}}
    if not out.get("step") and ev.get("step"):
        e = ev["step"]
        out["step"] = {**e["step"], "from": {"run": e["run_id"], "t": e["t"], "setting": e.get("setting")}}
    v4 = next((st for st in out["stages"] if st["id"] == "v4"), None)
    if v4 is not None and not _is_evidence(v4.get("key")):
        k = _bench_key(points or [], run, load)
        if k:
            v4["own_key"] = v4.get("key")
            v4["key"] = k
    for st in out["stages"]:   # what is in progress for each stage; a red gap when its box is empty and nothing is
        st["pending"] = [p for p in ev.get("pending") or [] if p["stage"] == st["id"]][:3]
        empty = not _is_evidence(st.get("key")) or (st["id"] == "v4" and (st.get("key") or {}).get("development"))
        st["gap"] = "nothing queued" if empty and not st["pending"] else None
    return out


def _bench_key(points: list[dict], run: str, load: int) -> dict | None:
    """v4's answer from the fixed-benchmark points of this model on this machine: ours over the reference at `load`
    users from the newest standard results; with none, the newest development result of ours, said to be one."""
    def newest(role: str, std: bool):
        c = [p for p in points if p.get("role") == role and p.get("conc") == load and p.get("valid") is not False
             and str(p.get("mode") or "").startswith("official") == std and _num(p.get("tput_per_gpu"))]
        return max(c, key=lambda p: p.get("t") or 0, default=None)
    o, r = newest("ours", True), newest("reference", True)
    src = lambda p: {"file": p.get("source") or f"runs/{p.get('run_id')}/ledger/points.jsonl", "run": p.get("run_id")}  # noqa: E731
    fr = lambda p: None if p.get("run_id") == run else {"run": p.get("run_id"), "t": p.get("t"), "setting": p.get("setting") or p.get("commit")}  # noqa: E731
    if o and r:
        return {"label": f"Fixed benchmark, {load} users", "value": round(o["tput_per_gpu"] / r["tput_per_gpu"], 2), "unit": "x the reference",
                "kind": "calculated", "note": f"total tok/s/GPU: ours {o['tput_per_gpu']:,.0f}, reference {r['tput_per_gpu']:,.0f}",
                "source": src(o), "reference_source": src(r), "from": fr(o)}
    o = newest("ours", False)
    if o:
        # the reference's number from the same test (same mode, same load), valid or not, said which: never ours alone
        same = [p for p in points if p.get("role") == "reference" and p.get("conc") == load and p.get("mode") == o.get("mode")
                and _num(p.get("tput_per_gpu"))]
        rd = max(same, key=lambda p: p.get("t") or 0, default=None)
        side = lambda p: {"tput_per_gpu": p.get("tput_per_gpu"), "p50_intvty": p.get("p50_intvty"), "p90_intvty": p.get("p90_intvty"),  # noqa: E731
                          "p90_ttft": p.get("p90_ttft"), "valid": p.get("valid") is not False, "invalid_reason": p.get("invalid_reason"),
                          "run": p.get("run_id"), "t": p.get("t"), "tag": p.get("tag"), "source": src(p)}
        ref_txt = (f"; the reference in the same test: {rd['tput_per_gpu']:,.0f}"
                   + ("" if rd.get("valid") is not False else f" (not valid: {rd.get('invalid_reason') or 'no reason recorded'})")
                   if rd else "; the reference has no result from the same test")
        return {"label": f"Development run, {load} users", "value": round(o["tput_per_gpu"]), "unit": "tok/s/GPU", "kind": "measured",
                "note": f"{o.get('mode') or 'not standard'}: not the standard benchmark{ref_txt}",
                "source": src(o), "from": fr(o), "development": True, "test": o.get("mode"),
                "ours": side(o), "reference": side(rd) if rd else None}
    return None


# ---------- v2 and v4: named settings with their gates, kernel bandwidth, quality sessions ----------
QNAMES = {"gsm8k_http": "GSM8K over the product's HTTP server", "gsm8k": "GSM8K", "math500": "MATH-500", "humaneval": "HumanEval", "humaneval32k": "HumanEval at 32k",
          "mmlu_pro": "MMLU-Pro", "trace32k": "68 long prompts", "long": "Long prompts", "long-8000": "Long prompts, 8,000 tokens",
          "long-32000": "Long prompts, 32,000 tokens"}


# what a benchmark is, when its name does not say it (infra/bench/launch.py, infra/bench/long_compare.py)
QABOUT = {
    "long": "204 long prompts (code, follow-a-variable and lookup tasks at 8,000, 32,000 and 100,000 tokens), answers cut at "
            "8,192 tokens; not in the gate: the gate takes the 68 follow-a-variable prompts with a 32,768-token answer limit "
            "(trace32k), because 8,192 cut answers off (infra/bench/launch.py TRACE, the lead 01:19)",
    "humaneval": "HumanEval's 164 problems at the suite's default answer limit; not in the gate: the gate runs them with a "
                 "32,768-token limit (humaneval32k, infra/bench/launch.py HE32)",
    "trace32k": "the 68 follow-a-variable long prompts, answers up to 32,768 tokens (infra/bench/launch.py TRACE)",
    "humaneval32k": "HumanEval's 164 problems, answers up to 32,768 tokens (infra/bench/launch.py HE32)",
}


SESSION_TAG = re.compile(r"[a-z0-9]+-(?:ours|vllm)[a-z0-9-]*-\d{4}-\d{6}")


def _serving_sessions(facts) -> set[str]:
    """The sessions a gate records as run on the setting's own serving config: those under a key that says so
    (serving_config_gate), or all of a gate written as "on this entry's own serving config"."""
    if isinstance(facts, str):
        return set(SESSION_TAG.findall(facts)) if "own serving config" in facts else set()
    out: set[str] = set()
    if isinstance(facts, dict):
        for k, v in facts.items():
            out |= set(SESSION_TAG.findall(json.dumps(v))) if "serving" in str(k) else _serving_sessions(v) if isinstance(v, dict) else set()
    return out


def settings_registry(run: str) -> list[dict]:
    """The named engine settings of this run's model and machine (infra/launcher/<model>.json in this checkout): each
    with its gate (passed, failed, waiting), what it changes, and its quality scores against the reference when the
    gate recorded them per benchmark."""
    model, gpu, count = _model_hw(run, run_dir(run)) if run_dir(run) else (None, None, None)
    out = []
    for f in sorted((ledger.ROOT / "infra" / "launcher").glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or d.get("model") != model or d.get("gpu") != gpu or d.get("count") != count:
            continue
        for name, st in (d.get("settings") or {}).items():
            facts = st.get("gate_facts")
            facts = facts if isinstance(facts, dict) else {"status": facts} if facts else {}
            scores = []
            for b, v in (facts.get("scores") or {}).items():
                if isinstance(v, dict):
                    scores.append({"bench": b, "ours": v.get("ours"), "reference": v.get("vllm"), "points": v.get("difference_points"),
                                   "result": v.get("result"), "files": v.get("files") or []})
            eng = re.search(r"\bengine ([0-9a-f]{7,12})\b", str(st.get("from") or ""))
            out.append({"name": name, "label": st.get("label"), "gate": st.get("gate"), "status": facts.get("status"), "from": st.get("from") or facts.get("from"),
                        "engine_commit": eng.group(1) if eng else None, "facts_text": json.dumps(st.get("gate_facts")) if st.get("gate_facts") else None,
                        "serving_sessions": sorted(_serving_sessions(st.get("gate_facts"))),
                        "superseded": st.get("superseded") or [],
                        "measured_on": facts.get("measured_on"), "rule": facts.get("rule"), "scores": scores,
                        "source": {"file": str(f.relative_to(ledger.ROOT)), "setting": name}})
    return out


def _kernel_name(name: str) -> str:
    m = re.match(r"\s*(?:void\s+)?([\w:]+)", name)
    shape = re.search(r"Shape<0u?, (\d+)u?, (\d+)u?>", name)
    return f"{(m.group(1) if m else name)[:40]}{f' ({shape.group(1)} x {shape.group(2)})' if shape else ''}"


def kernel_bandwidth(run: str) -> list[dict]:
    """_kernel_bandwidth of the run's model (kept a minute per model: it reads every run's profile folders)."""
    key = _model_hw(run, run_dir(run)) if run_dir(run) else None
    hit = _per_model.get(("k", str(ledger.ROOT), key))
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    v = _kernel_bandwidth(run)
    _per_model[("k", str(ledger.ROOT), key)] = (time.time(), v)
    return v


def _kernel_bandwidth(run: str) -> list[dict]:
    """Per-kernel memory bandwidth measured by the profiler (profile/*/kernels.json, ncu metrics: DRAM bytes over
    kernel time), the slowest kernels of the newest run that has them, as a share of the HBM read bandwidth the
    run's bounds used (artifacts/scenario_bounds.json), each with its run and scenario."""
    found = []
    for rid, rd in _same_machine_runs(run):
        for f in sorted((rd / "profile").glob("*/kernels.json")) if (rd / "profile").exists() else []:
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            # a file measures bandwidth only when its kernels carry time and DRAM bytes as numbers (an ncu-tensor pass does not)
            if d.get("error") or not any(_num(k.get("duration_ns")) and _num(k.get("dram_read_bytes")) is not None for k in d.get("kernels") or []):
                continue
            hbm, basis = None, None
            try:
                sb = json.loads((rd / "artifacts" / "scenario_bounds.json").read_text())
                q = (((sb.get("rows") or [{}])[0].get("bound") or {}).get("hardware") or {}).get("hbm_read_tbs") or {}
                hbm, basis = _num(q.get("value")), q.get("label")
            except (OSError, ValueError, AttributeError, IndexError):
                pass
            found.append((f.stat().st_mtime, rid, f, d, hbm, basis, rd.parent.parent))
    if not found:
        return []
    t, rid, f, d, hbm, basis, home = max(found, key=lambda x: x[0])
    ks = sorted((k for k in d["kernels"] if _num(k.get("duration_ns")) and _num(k.get("dram_read_bytes")) is not None),
                key=lambda k: -k["duration_ns"])[:4]
    out = []
    for k in ks:
        gbs = ((k.get("dram_read_bytes") or 0) + (k.get("dram_write_bytes") or 0)) / k["duration_ns"]   # bytes/ns = GB/s
        out.append({"kernel": _kernel_name(k.get("name", "")), "gb_s": round(gbs), "pct_of_hbm": round(100 * gbs / (hbm * 1000)) if hbm else None,
                    "hbm_tb_s": hbm, "hbm_basis": basis, "ms": round(k["duration_ns"] / 1e6 / max(1, k.get("launches") or 1), 3),
                    "launches": k.get("launches"), "scenarios": d.get("scenarios"), "run_id": rid, "t": t,
                    "source": {"file": str(f.relative_to(home)), "metrics": "dram__bytes_read.sum + dram__bytes_write.sum over gpu__time_duration.sum"}})
    return out


def quality_sessions(run: str) -> list[dict]:
    """quality_sessions_of the run's model (kept a minute per model: it reads every home's graded files)."""
    key = _model_hw(run, run_dir(run)) if run_dir(run) else None
    stamp = tuple(sorted(b.stat().st_mtime_ns for h in homes() for b in h.glob("runs/bench-*")))   # a new graded session counts at once
    hit = _per_model.get(("q", str(ledger.ROOT), key))
    if hit and hit[2] == stamp and time.time() - hit[0] < 60:
        return hit[1]
    v = _quality_sessions(run)
    _per_model[("q", str(ledger.ROOT), key)] = (time.time(), v, stamp)
    return v


_per_model: dict = {}


def _quality_sessions(run: str) -> list[dict]:
    """The graded quality sessions of this run's model (runs/bench-*/graded-<model>-*.json in every home): for each
    benchmark, the newest session of ours and of the reference, with right of total, the setting its tag names, and
    the difference in points; one row per benchmark and setting of ours."""
    model = (_model_hw(run, run_dir(run)) if run_dir(run) else (None,))[0]
    short = {"thinkingmachines/Inkling-2-Mini": "inkling", "deepseek-ai/DeepSeek-V4.1-Flash": "dsv41"}.get(model or "")
    if not short:
        return []
    sess: dict = {}
    backfill: dict = {}   # what each session ran, recorded after the fact (runs/bench-*/session_settings-*.jsonl, the bench lane)
    for h in homes():
        for f in h.glob("runs/bench-*/session_settings-*.jsonl"):
            for ln in f.read_text().splitlines():
                try:
                    x = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(x, dict) and x.get("tag"):
                    backfill.setdefault(x["tag"], {**x, "_file": str(f.relative_to(h))})
    for h in homes():
        for f in h.glob(f"runs/bench-*/graded-{short}-*.json"):
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            for key, v in d.items():
                if key in sess or not isinstance(v, dict) or not v.get("rows"):
                    continue
                tag, bench = key.split("|")[:2]
                m = re.match(r"^[a-z0-9]+-(ours|vllm)(?:-(.+?))?-(\d{4})-(\d{6})$", tag)
                if not m:
                    continue
                right = sum(1 for r in v["rows"] if r and r[1])
                when = datetime.strptime(f"{datetime.fromtimestamp(f.stat().st_mtime).year}{m.group(3)}{m.group(4)}", "%Y%m%d%H%M%S").timestamp()
                try:   # the session's own record: the engine commit it ran (engine_commit, else commit) and whether it ended in an error
                    rec = json.loads((f.parent / f"{tag}.json").read_text())
                except (OSError, ValueError):
                    rec = {}
                bf = backfill.get(tag) or {}
                commit = bf.get("engine_commit") or rec.get("engine_commit") or rec.get("commit")
                setting_t = m.group(2)
                order = None   # a question order other than the suite's own (`--order-seed k`, tag "-o<k>"): the same setting
                om = re.search(r"(?:^|-)o(\d+)$", setting_t or "")
                if om:
                    order, setting_t = int(om.group(1)), setting_t[:om.start()] or None
                if setting_t and setting_t.endswith("-http"):   # the same setting, asked through the product's HTTP server
                    setting_t, bench = setting_t[:-5] or None, f"{bench}_http"
                elif setting_t == "http":
                    setting_t, bench = None, f"{bench}_http"
                sess[key] = {"tag": tag, "bench": bench, "engine": "resin" if m.group(1) == "ours" else "vllm", "setting": setting_t or bf.get("setting"),
                             "commit": commit, "commit_field": ("the bench lane's record: " + str(bf.get("engine_commit_basis"))) if bf.get("engine_commit")
                             else "engine_commit" if rec.get("engine_commit") else "commit" if rec.get("commit") else None,
                             "setting_basis": bf.get("setting_basis"), "settings_record": bf.get("_file"), "harness_config": bool(bf) and bf.get("setting") is None,
                             "session_error": rec.get("error") or None, "right": right, "n": len(v["rows"]), "t": when, "order": order or 0,
                             "config_check": bool((rec.get("config_check") or {}).get("ok")),
                             "file": str(f.relative_to(h)), "home": h.name}
    rows = list(sess.values())
    reg = settings_registry(run)
    for r in rows:   # the config a session ran, as its setting's gate records it (the registry's gate_facts), else the bench lane's record
        serving = [g for g in reg if r["tag"] in g.get("serving_sessions", [])]
        named = [g for g in reg if r["tag"] in (g.get("facts_text") or "")]
        if serving:
            r["config"] = f"{serving[0]['name']}'s own serving config"
        elif r.get("config_check") and r.get("setting"):   # the session's own record read its setting's serving config back, key by key
            r["config"] = f"{r['setting']}'s own serving config"
        elif named:
            r["config"] = f"the bench harness's sizes with {named[0]['name']}'s switches"
        else:
            r["config"] = "the bench harness's own config (not a named setting)" if r.get("harness_config") else "config not recorded"
    for r in rows:   # a session that names no setting: the setting whose gate or source names its engine commit, else none
        if r["engine"] == "resin" and not r["setting"] and r.get("commit") and not r.get("harness_config"):
            c = str(r["commit"])[:7]
            hit = [g["name"] for g in reg if c in json.dumps({k: g.get(k) for k in ("from", "measured_on", "status")})]
            r["setting"] = hit[0] if len(hit) == 1 else None
            r["setting_basis"] = f"the settings registry names engine {c}" if r["setting"] else None
        if r["engine"] == "resin" and not r["setting"]:
            r["group"] = (f"engine {str(r['commit'])[:8]}, bench harness config (not a named setting)" if r.get("harness_config") and r.get("commit")
                          else f"engine {str(r['commit'])[:8]}, setting not recorded" if r.get("commit") else "no engine commit recorded")
        else:
            r["group"] = r["setting"] if r["engine"] == "resin" else None
    # a named setting run on another engine than the one the registry records for it is that setting on that engine: its
    # verdicts are kept apart (the release is engine b49eb730; the launch arms ran "release" on later engines)
    try:
        from infra.bench.order_gate import engine_tree
    except ImportError:
        engine_tree = None
    eng_of = {g["name"]: g.get("engine_commit") for g in reg if g.get("engine_commit")}
    tree = (lambda c: engine_tree(c)) if engine_tree else (lambda c: str(c)[:7])  # noqa: E731  (commits differing outside engine/ are one engine)
    first: dict = {}   # each engine (its tree) named by the first commit seen running it
    for r in sorted(rows, key=lambda r: r["t"]):
        e = eng_of.get(r.get("setting") or "") if r["engine"] == "resin" else None
        if e and r.get("commit") and r["group"] == r["setting"] and not str(r["commit"]).startswith(e[:7]) and tree(r["commit"]) != tree(e):
            rep = first.setdefault(tree(r["commit"]), str(r["commit"])[:8])
            r["group"] = f"{r['setting']} on engine {rep}"   # not the setting's recorded engine (the registry's engine_commit)
            r["recorded_engine"] = e[:8]
    out = []
    # one row per benchmark, setting and config: verdicts of one config are never mixed with another's
    for (bench, setting, config) in sorted({(r["bench"], r["group"], r.get("config")) for r in rows if r["engine"] == "resin"},
                                           key=lambda x: (x[0], x[1] or "", x[2] or "")):
        o = max((r for r in rows if r["engine"] == "resin" and r["bench"] == bench and r["group"] == setting and r.get("config") == config),
                key=lambda r: r["t"])
        rb = bench[:-5] if bench.endswith("_http") else bench
        refs = [r for r in rows if r["engine"] == "vllm" and r["bench"] == rb and r["n"] == o["n"]]
        if rb in ORDER_BENCHES:   # judged by question order: the one-run comparison pairs the same order on both sides
            refs = [r for r in refs if r.get("order", 0) == o.get("order", 0)] or refs
        ref = max(refs, key=lambda r: r["t"], default=None)
        pts = round(100 * (o["right"] - ref["right"]) / o["n"], 2) if ref else None
        out.append({"bench": bench, "name": QNAMES.get(bench, bench), "about": QABOUT.get(bench), "setting": setting, "config": config,
                    "ours": o, "reference": ref, "points": pts,
                    "result": None if pts is None else "pass" if pts >= -QUALITY_POINTS else "fail", "t": o["t"],
                    "results_before": _before(pts)})
    _order_verdicts(out, sorted({h / "runs" / d for h in homes() for d in {f.parent.name for f in h.glob("runs/bench-*/graded-*.json")}}))
    return out


def _before(pts: float | None) -> list[dict]:
    """The one-run result under each earlier line of the owner's rule where it differs from today's (quality_app.RULES)."""
    from arc import quality_app
    f = getattr(quality_app, "results_before", None)
    return f(pts) if f and pts is not None else []


def _tag_time(tag: str | None) -> float | None:
    """A bench session's start, from its tag's stamp (MMDD-HHMMSS, this year)."""
    m = re.search(r"(\d{4})-(\d{6})$", str(tag or ""))
    if not m:
        return None
    try:
        return datetime.strptime(f"{datetime.now().year}{m.group(1)}{m.group(2)}", "%Y%m%d%H%M%S").timestamp()
    except ValueError:
        return None


ORDER_BENCHES = ("trace32k", "humaneval32k")   # the benchmarks infra/bench/order_gate.py judges (its QUESTIONS)


def _order_verdicts(rows: list[dict], dirs: list[Path]) -> None:
    """A benchmark whose single question is worth more than the rule's points (the 68 long prompts, HumanEval at 164) is
    judged by paired question orders (infra/bench/order_gate.py, docs/benchmark_fixed.md, Quality): each row's verdict
    becomes the order gate's over our sessions of that setting (on its own serving config) and the reference's, with the
    pairs and the bounds; the one-run verdict stays beside it as history. The order gate's own code reads the sessions."""
    try:
        from infra.bench import order_gate as og
    except ImportError:
        return
    memo: dict = {}
    def side(bench: str, prefix: str, cc: bool, engines: tuple):
        k = (bench, prefix, cc, engines)
        if k not in memo:
            memo[k] = og.sessions(dirs, bench, prefix, need_config_check=cc, engines=list(engines) or None)
        return memo[k]
    pre = lambda tag: re.sub(r"(?:-o\d+)?-\d{4}-\d{6}$", "", str(tag or ""))  # noqa: E731  (a tag less its order and stamp)
    loss = getattr(og, "LOSS_POINTS", getattr(og, "RULE_POINTS", None))
    for r in rows:
        b = r["bench"]
        if b not in og.QUESTIONS or not og.applies(r["ours"]["n"]) or not r.get("reference"):
            continue
        engines = (str(r["ours"]["commit"])[:12],) if r["ours"].get("commit") else ()   # one engine per verdict: the group's
        ours, left_o = side(b, pre(r["ours"]["tag"]), True, engines)
        ref, left_r = side(b, pre(r["reference"]["tag"]), False, ())
        v = og.verdict(ours, ref, og.QUESTIONS[b])
        r["single_run"] = {"points": r["points"], "result": r["result"], "ours": r["ours"]["tag"], "reference": r["reference"]["tag"],
                           "rule": "one run of each, ours at most the rule's points below (the rule before paired orders, until 2026-12-04 00:25)",
                           "results_before": r.get("results_before") or []}
        r["order_gate"] = {k: v.get(k) for k in ("verdict", "settled", "why", "rule", "n", "pairs", "mean_points", "sd_points", "upper90",
                                                  "lower90", "points_per_question", "unpaired")}
        paired = {p["order"] for p in v.get("pairs") or []}
        def runs(sd: dict) -> list[dict]:   # the sessions the verdict pairs, each with its order, score, graded file and time
            return [{"order": k, "tag": x.get("tag"), "right": x.get("right"), "graded": x.get("graded"), "t": _tag_time(x.get("tag"))}
                    for k, x in sorted(sd.items()) if k in paired]
        r["order_gate"]["sessions"] = {"ours": runs(ours), "ref": runs(ref)}
        r["order_gate"].update({"loss_points": loss, "min_orders": og.MIN_ORDERS, "ours_prefix": pre(r["ours"]["tag"]),
                                "ref_prefix": pre(r["reference"]["tag"]), "code": "infra/bench/order_gate.py",
                                "left_out": [{k: x.get(k) for k in ("tag", "why")} for x in left_o + left_r][:12]})
        r["rule"] = "paired orders"
        r["result"] = {"pass": "pass", "loss": "fail"}.get(v.get("verdict"))   # no verdict (under the minimum orders): not judged


def _fill_quality_and_kernels(run: str, stages_out: list[dict]) -> None:
    """v2: the named settings gated (each with its verdict and what decided it) and the slowest kernels' memory
    bandwidth; v4: the quality of each setting against the reference on the same questions. Each with its source."""
    def safe(f):   # one unreadable source never empties the others' boxes
        try:
            return f(run)
        except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError):
            return []
    reg, kb, qs = safe(settings_registry), safe(kernel_bandwidth), safe(quality_sessions)
    st = {x["id"]: x for x in stages_out}
    if "v2" in st:
        v = st["v2"]
        gated = [r for r in reg if r["gate"] in ("passed", "failed")]
        for r in reg:
            fails = [x for x in r["scores"] if x.get("result") == "fail"]
            what = [f"{QNAMES.get(x['bench'].split(' ')[0], x['bench'])} ({x['ours']} vs {x['reference']})" for x in fails]
            note = f"failed on {', '.join(what)}" if fails else (r["status"] or "")[:160]
            v.setdefault("findings", []).append({**_f(f"Setting {r['name']}: gate {r['gate']}", r["gate"], None, "measured",
                                                       r["source"], note=note), "scores": r["scores"]})
        for k in kb[:3]:
            v["findings"].append({**_f(f"{k['kernel']}: memory bandwidth", k["pct_of_hbm"] if k["pct_of_hbm"] is not None else k["gb_s"],
                                       "% of HBM" if k["pct_of_hbm"] is not None else "GB/s", "measured", k["source"],
                                       note=f"{k['gb_s']:,} GB/s of {k['hbm_tb_s']} TB/s ({k['hbm_basis'] or 'basis not stated'}); "
                                            f"{k['ms']} ms a launch; scenario {', '.join(k['scenarios'] or []) or 'not stated'}"),
                                  "from": None if k["run_id"] == run else {"run": k["run_id"], "t": k["t"], "setting": None}})
        if not _is_evidence(v.get("key")) and (gated or kb):
            if gated:
                ok = [r["name"] for r in gated if r["gate"] == "passed"]
                v["key"] = {"label": "Settings gated", "value": len(gated), "unit": None, "kind": "count",
                            "note": f"{len(ok)} passed ({', '.join(ok) or 'none'}), {len(gated) - len(ok)} failed",
                            "source": gated[0]["source"]}
            else:
                k = kb[0]
                v["key"] = {"label": f"{k['kernel']}: memory bandwidth", "value": k["pct_of_hbm"], "unit": "% of HBM", "kind": "measured",
                            "note": f"{k['gb_s']:,} GB/s", "source": k["source"]}
    if "v4" in st:   # the reference engine's own accuracy runs in the app's reference phase: the newest per benchmark, labelled
        acc: dict = {}
        for rid, rd in _same_machine_runs(run):
            if not (rd / "ledger" / "phases.jsonl").exists():
                continue
            for i, r in enumerate(_read(rd, "phases")):
                a = (r.get("result") or {}).get("accuracy") if r.get("kind") == "phase_done" and r.get("phase") == "reference" and isinstance(r.get("result"), dict) else None
                if isinstance(a, dict) and _num(a.get("acc")) and a.get("eval"):
                    t = _t(r.get("t"))
                    if a["eval"] not in acc or (t or 0) > (acc[a["eval"]]["t"] or 0):
                        acc[a["eval"]] = {"a": a, "t": t, "run": rid, "src": {"file": f"runs/{rid}/ledger/phases.jsonl", "line": i + 1, "kind": "phase_done"}}
        for ev_, x in acc.items():
            a = x["a"]
            graded = [q["reference"]["t"] for q in qs if q["bench"] == ev_ and q.get("reference")]
            if graded and max(graded) > (x["t"] or 0):
                continue   # a newer graded session of the reference on this benchmark is shown already: this one is older
            st["v4"].setdefault("findings", []).append({**_f(f"{QNAMES.get(ev_, ev_)}, reference engine, the app's reference phase", round(100 * a["acc"], 2), "%",
                                                            "measured", x["src"], note=f"{a.get('n')} questions; {a.get('truncated', 0)} cut off at the length limit, "
                                                                                        f"{a.get('no_answer', 0)} with no answer; other settings than the harness's sessions, so shown beside them"),
                                                        "from": None if x["run"] == run else {"run": x["run"], "t": x["t"], "setting": None}})
    if "v4" in st:   # a run's own score box that a newer graded session of the same benchmark and engine supersedes shows that session
        newest_ref: dict = {}
        for q in qs:
            r = q.get("reference")
            if r and (r["bench"] not in newest_ref or r["t"] > newest_ref[r["bench"]]["t"]):
                newest_ref[r["bench"]] = r
        for f in st["v4"].get("findings") or []:
            k = f.pop("_score", None)
            if not k:
                continue
            if k["ref"]:
                cand = [r for r in [newest_ref.get(k["bench"])] if r and r["n"] == k["n"]]
            else:   # ours: a newer session of the same engine commit
                cand = sorted((q["ours"] for q in qs if q["ours"]["bench"] == k["bench"] and q["ours"]["n"] == k["n"] and k["commit"]
                               and str(q["ours"].get("commit") or "").startswith(k["commit"])), key=lambda o: -o["t"])[:1]
            if cand and cand[0]["t"] > (k["t"] or 0) + 60:
                g = cand[0]
                f.update({"value": round(100 * g["right"] / g["n"], 1), "note": f"{g['right']} of {g['n']} right, session {g['tag']} (newer than the run's own score)",
                          "source": {"kind": "graded session", "file": g["file"], "session": g["tag"], "home": g.get("home"), "t": g["t"]}})
    if "v4" in st and qs:   # one row per setting of ours: how many benchmarks pass the quality rule (QUALITY_POINTS), each with its points
        v = st["v4"]
        groups: dict = {}
        for q in qs:
            groups.setdefault((q["setting"], q.get("config")), []).append(q)
        gate_of = {r["name"]: r for r in reg}
        order = sorted(groups.items(), key=lambda g: (-len(g[1]), -max(q["t"] for q in g[1])))
        # the benchmarks that decide a gate: those the settings' own gates scored (Inkling: GSM8K, MATH-500, HumanEval at
        # 32k, the 68 long prompts); the others are listed as also measured
        deciding = {x["bench"].split(" ")[0] for r in reg for x in r["scores"]}
        if deciding and any(q["bench"] == "gsm8k_http" for q in qs):
            deciding.add("gsm8k_http")   # every gate session ends with GSM8K over the product's HTTP server (since Dec 3 evening)
        for (setting, config), g in order:
            judged = [q for q in g if q["result"] and (not deciding or q["bench"] in deciding)]
            unjudged = [q for q in g if not q["result"] and q.get("order_gate") and (not deciding or q["bench"] in deciding)]
            def part(q):   # a paired-orders verdict states its orders, mean and bounds; the one-run comparison stays as history
                og = q.get("order_gate")
                if og:
                    head = (f"{q['name']}: paired orders, {og['verdict']}" + ("" if og.get("settled") else ", not settled")
                            + (f", {og['n']} orders, mean {og['mean_points']:+.2f}, 90% bounds {og['lower90']:+.2f} to {og['upper90']:+.2f}"
                               if og.get("mean_points") is not None else f", {og['n']} of {og.get('min_orders', 4)} orders"))
                    return head + f" (one run, history: {q['ours']['right']:,} vs {q['reference']['right']:,}, {q['points']:+.2f})"
                return (f"{q['name']} {q['ours']['right']:,} vs {q['reference']['right']:,} ({q['points']:+.2f})" if q["reference"]
                        else f"{q['name']} {q['ours']['right']:,} of {q['ours']['n']:,}, no reference session")
            parts = [part(q) for q in sorted(g, key=lambda q: (deciding and q["bench"] not in deciding, q["name"]))]
            extra = [q["name"] for q in g if deciding and q["bench"] not in deciding]
            ok = sum(q["result"] == "pass" for q in judged)
            cfg = [config or "config not recorded"]
            reg_gate = gate_of.get(setting) if setting else None
            v.setdefault("findings", []).append({**_f(f"Quality, {('setting ' + setting) if setting and not setting.startswith(('engine ', 'no engine')) else setting}"
                                                      + (f", {config}" if config and config != "config not recorded" and not str(setting).startswith("engine ") else ""),
                                                       (f"{ok} of {len(judged)} pass" if judged else "not judged")
                                                       + (f", {len(unjudged)} without a verdict" if judged and unjudged else ""), None, "measured",
                                                       {"files": sorted({q['ours']['file'] for q in g}), "sessions": sorted({q['ours']['tag'] for q in g})},
                                                       note="; ".join(parts) + ". The rule: at most " + f"{QUALITY_POINTS:g}" + " point(s) below vLLM on the same questions"
                                                            + (f"; {', '.join(extra)} also measured, not part of the gate." if extra else ".")),
                                                 "setting": setting, "config": cfg, "registry_gate": reg_gate and {"gate": reg_gate["gate"], "source": reg_gate["source"]},
                                                 "sessions": [{"bench": q["bench"], "ours": q["ours"], "reference": q["reference"], "points": q["points"],
                                                               "result": q["result"], "in_gate": not deciding or q["bench"] in deciding, "about": q.get("about"),
                                                               "order_gate": q.get("order_gate"), "single_run": q.get("single_run"),
                                                               "results_before": q.get("results_before") or []}
                                                              for q in sorted(g, key=lambda q: (bool(deciding) and q["bench"] not in deciding, q["name"]))]})


def _live(start: dict) -> dict | None:
    """A running load's latest snapshot for the page (arc/fixed_bench_run.live_of): when it was taken, how far into the
    load, and its lines (infra/launcher/live_load.describe); live, not final. None when the load has none."""
    from arc import fixed_bench_run
    from infra.launcher import live_load
    doc = fixed_bench_run.live_of(start)
    if not doc:
        return None
    return {"t": doc.get("t"), "elapsed_s": doc.get("load_elapsed_s"), "seq": doc.get("seq"), "final": False,
            "note": live_load.NOTE, "lines": live_load.describe(doc),
            "source": f"{start.get('job_dir')}/{fixed_bench_run.LIVE_FILE}"}


@_ttl_cached
def pending(run: str, now: float | None = None) -> list[dict]:
    """What the app is doing for this model on this machine: fixed-benchmark loads, jobs and phases started in the last
    PENDING_HOURS with no result recorded since, each with its run, stage and start time."""
    now = now or time.time()
    out = []
    for rid, rd in _same_machine_runs(run):
        led = rd / "ledger"
        try:
            if (rd / "spec.json").exists() and stages(rid).get("end"):
                continue   # a run that ended has nothing in progress, whatever it started
        except (FileNotFoundError, OSError, ValueError, KeyError, TypeError):
            pass
        if (led / "benchmark.jsonl").exists():
            # one rule for what is in progress (per label; a stop names its start): measuring once the load's GPU lease
            # is acquired (load_start), queued while it waits (load_queued)
            from arc.fixed_bench_run import open_loads, queued_loads
            rows_ = list(_read(rd, "benchmark"))
            for state, r in [("measuring", x) for x in open_loads(rows_)] + [("queued", x) for x in queued_loads(rows_)]:
                eng, conc = r.get("engine"), str(r.get("conc"))
                srv = r.get("server") if isinstance(r.get("server"), dict) else {}
                out.append({"stage": "v4", "what": f"fixed benchmark, {'ours' if eng == 'resin' else eng}"
                            f"{', setting ' + srv['setting'] if srv.get('setting') else ''}, {conc} users", "engine": eng,
                            "conc": int(conc) if str(conc).isdigit() else conc, "run_id": rid, "since": _t(r.get("t")),
                            "label": r.get("label"), "state": state,
                            "source": f"runs/{rid}/ledger/benchmark.jsonl ({'load_start' if state == 'measuring' else 'load_queued'})",
                            "live": _live(r) if state == "measuring" else None})
        if (led / "jobs.jsonl").exists():
            jobs: dict = {}
            for r in _read(rd, "jobs"):
                tag = r.get("tag") or r.get("request")
                if r.get("kind") in ("job_start", "job_started"):
                    jobs[tag] = r
                elif r.get("kind") in ("job_done", "job_verdict", "job_end_confirmed"):
                    jobs.pop(tag, None)
            for tag, r in jobs.items():
                stage = "v1" if re.search(r"profile|nsys|ncu|^[DP]-?\d", str(tag), re.I) else PHASE_STAGE.get(str(r.get("job")), "v0")
                out.append({"stage": stage, "what": f"{r.get('job') or 'job'} job {tag}", "run_id": rid, "since": _t(r.get("t")),
                            "label": r.get("app"), "source": f"runs/{rid}/ledger/jobs.jsonl ({r.get('kind')})"})
        if (led / "phases.jsonl").exists():
            last: dict = {}
            for r in _read(rd, "phases"):
                if r.get("phase"):
                    last[r["phase"]] = r
            for ph, r in last.items():
                if r.get("kind") in ("phase_start", "phase_running", "phase_waiting"):
                    out.append({"stage": PHASE_STAGE.get(ph, "v0"), "what": f"phase {ph}: {r.get('summary') or r.get('kind').replace('_', ' ')}",
                                "run_id": rid, "since": _t(r.get("t")), "label": None, "source": f"runs/{rid}/ledger/phases.jsonl ({r.get('kind')})"})
    return sorted([x for x in out if x["since"] and now - x["since"] < PENDING_HOURS * 3600], key=lambda x: -x["since"])


def evidence(run: str, own: dict | None = None) -> dict:
    return _evidence(run)


@_ttl_cached
def _evidence(run: str) -> dict:
    """For each stage key and for the speed of light: the newest measured value from any other run of this model on this
    machine, with its run, setting and time (`stages`, `step`), and what is in progress (`pending`). The page uses this
    run's own value when it has one."""
    keys: dict = {}
    step = None
    for rid, _rd in _same_machine_runs(run):
        if rid == run:
            continue
        try:
            s = stages(rid)
        except (FileNotFoundError, OSError, ValueError, KeyError, TypeError):
            continue
        for st in s.get("stages") or []:
            k = st.get("key")
            if not _is_evidence(k):
                continue
            t = st.get("last") or (s.get("meta") or {}).get("created")
            cur = keys.get(st["id"])
            if cur is None or (t or 0) > (cur["t"] or 0):
                keys[st["id"]] = {"key": k, "run_id": rid, "t": t, "setting": _setting_of(s), "by_app": s.get("by_app"),
                                  "run_stage": (s.get("meta") or {}).get("stage")}
        if s.get("step") and s["step"].get("measured"):
            t = _when(s, "v1")
            if step is None or (t or 0) > (step["t"] or 0):
                step = {"step": s["step"], "run_id": rid, "t": t, "setting": _setting_of(s)}
    return {"stages": keys, "step": step, "pending": pending(run)}


def runs() -> list[dict]:
    """The runs this page shows: the two flagship runs here, and every run the app started for a stage, in any home."""
    out = []
    for _, d in sorted(run_index().items()):
        h = d.parent.parent
        spec = json.loads((d / "spec.json").read_text()) if (d / "spec.json").exists() else {}
        if spec.get("dry_run") or d.name.endswith("-dry"):
            continue  # a test run of the app itself, not a model's run
        if run_stage(spec) or d.name in ("dsv41-h200", "inkling-2-mini-h200x1-1203"):
            roof = d / "analysis" / "roofline.json"
            model = spec.get("model") or (json.loads(roof.read_text()).get("model") or {}).get("name") if roof.exists() else spec.get("model")
            # when the run started: its own run_created record (the spec file can be rewritten later)
            made = next((r for r in (_read(d, "control") if (d / "ledger" / "control.jsonl").exists() else [])
                         if r.get("kind") == "run_created"), None)
            row = {"id": d.name, "model": model, "hardware": spec.get("hardware"), "stage": run_stage(spec),
                   "by_app": bool(spec), "home": str(h),
                   "created": (made.get("created") or _t(made.get("t"))) if made else ((d / "spec.json").stat().st_mtime if spec else None),
                   "budget_usd": spec.get("budget_usd")}
            try:   # where the run is and its number, for the runs list (cached per run until its files change)
                st = stages(d.name)
                cur = next((x for x in st["stages"] if x["id"] == st["current"]), None)
                row.update({"updated": max([x["last"] or 0 for x in st["stages"]] + [0]) or None, "end": st.get("end"),
                            "hardware": row["hardware"] or st["meta"].get("hardware"), "model": row["model"] or st["meta"].get("model")})
                if spec:   # a run built by hand went through the earlier pipeline, not the stages
                    row.update({"current": cur["id"], "current_name": cur["name"], "state": cur["state"], "label": cur["label"],
                                "key": cur["key"] if (cur["key"] or {}).get("kind") == "measured" else None})
                else:
                    row.update({"current": None, "state": None, "label": "Before stages", "key": None})
                if spec and row["hardware"]:
                    from arc import spend
                    row["spend"] = spend.run_spend(d.name, row["hardware"].get("gpu"), float(spec.get("budget_usd") or 0),
                                                   bool(spec.get("dry_run")), refresh=False)
            except Exception:  # noqa: BLE001  (one unreadable run must not hide the list)
                row.update({"current": None, "state": None, "label": None, "key": None})
            out.append(row)
    return out


_stage_locks: dict = {}


def stages(run: str) -> dict:
    """A run's stages (cached per change of its records); one computation per run at a time: concurrent callers wait
    for it and share its answer instead of each computing it."""
    import threading
    lock = _stage_locks.setdefault(run, threading.Lock())
    with lock:
        return _stages(run)


def _stages(run: str) -> dict:
    d = run_dir(run)
    if d is None:
        raise FileNotFoundError(run)
    files = sorted((d / "ledger").glob("*.jsonl"))
    roof_f = d / "analysis" / "roofline.json"
    spec0 = json.loads((d / "spec.json").read_text()) if (d / "spec.json").exists() else {}
    roof0 = json.loads(roof_f.read_text()) if roof_f.exists() else {}
    hw0 = spec0.get("hardware") or (roof0.get("hardware") or {})
    af = _analysis_file(d, spec0.get("model") or (roof0.get("model") or {}).get("name"), hw0.get("gpu"), hw0.get("count"))
    pf = _profile_dir(spec0.get("model") or (roof0.get("model") or {}).get("name"), hw0.get("gpu"), hw0.get("count"))
    watch = files + [x for x in (roof_f, canonical.state("kb.jsonl", ledger.ROOT), d / "spec.json", af, pf and pf / "job_result.json") if x and x.exists()]
    watch += sorted(pf.glob("D*.json")) + sorted(pf.glob("P*.json")) if pf else []
    watch += [x for x in (d / "artifacts" / "profile_summary.json", d / "artifacts" / "scenario_bounds.json") if x.exists()]
    watch += sorted((d / "profile").glob("*/*.json")) if (d / "profile").exists() else []
    stamp = tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in watch) + (_model_stamp(run),)   # other runs fill boxes too
    if run in _cache and _cache[run][0] == stamp:
        return _cache[run][1]
    spec = json.loads((d / "spec.json").read_text()) if (d / "spec.json").exists() else {}
    by_app = bool(spec)
    by_stage: dict[str, list[dict]] = {s: [] for s in ORDER}
    by_kind: dict[str, list[dict]] = {}
    unsorted: dict[str, int] = {}
    people, phases = [], []
    for f in files:
        stream = f.stem
        for r in _read(d, stream):
            k = r.get("kind")
            signed = str(r.get("by") or "").lower() in ("owner", "lead", "person", "user")
            if stream == "decisions" and k in PEOPLE and (not by_app or signed):
                w = _words(r)
                people.append({"t": r.get("t"), "by": _who(r), "actor": _actor(r), "kind": k, "title": _title(w),
                               "text": w, "when": None})
            if stream == "decisions":
                continue
            if stream == "phases":
                phases.append(r)
                s = run_stage(spec) or PHASE_STAGE.get(r.get("phase"))  # a stage's run: all its phases serve that stage
                if s in by_stage and k != "phase_skipped":
                    by_stage[s].append({**r, "_stream": stream})
                continue
            s = STAGE_OF.get(k) if stream not in ("control", "jobs") else None  # a run's own bookkeeping is no stage's work
            if s:
                by_stage[s].append({**r, "_stream": stream})
                by_kind.setdefault(k, []).append(r)
            elif stream not in ("control", "jobs"):
                unsorted[k] = unsorted.get(k, 0) + 1
    control = _read(d, "control") if (d / "ledger" / "control.jsonl").exists() else []
    people += _interventions(control)
    # what the run is judged against: the launcher's copy in the ledger (targets_set) wins over the spec
    tset = [r for r in control if r.get("kind") == "targets_set"]
    targets = {"items": (tset[-1].get("targets") or tset[-1].get("list") or tset[-1].get("items") or []) if tset else (spec.get("targets") or []),
               "source": "ledger (control, targets_set)" if tset else "the run's spec" if spec.get("targets") else None,
               "who": tset[-1].get("who") if tset else None, "at": (tset[-1].get("at") or tset[-1].get("t")) if tset else None}
    roof = json.loads(roof_f.read_text()) if roof_f.exists() else None
    if roof:
        by_stage["v0.5"].append({"kind": "roofline", "t": roof.get("generated"), "commit": roof.get("commit"),
                                 "summary": "Roofline: lower bounds for each layout, phase and size", "_stream": "analysis"})
    end = _end(_read(d, "control") if (d / "ledger" / "control.jsonl").exists() else [],
               _read(d, "points") if (d / "ledger" / "points.jsonl").exists() else [], run_stage(spec)) if by_app else None
    gpu = (spec.get("hardware") or {}).get("gpu") or ((roof or {}).get("hardware") or {}).get("gpu")
    hw = _hardware(gpu, roof)
    B = _bound(af, roof, hw)
    if B:
        B["own"] = bool(B.get("analysis")) and af is not None and af.parent.parent == d   # this run's own analysis
    prof = profiles(run)
    if B and B.get("analysis") and B["hardware"] == "measured":
        hw["roofline_from"] = "measured"   # the bounds in use come from measured hardware
    skipped = {p.get("phase") for p in phases if p.get("kind") == "phase_skipped"}
    out = []
    for sid, name, question in STAGES:
        recs = sorted(by_stage[sid], key=lambda r: _t(r.get("t")) or 0)
        ts = [x for x in (_t(r.get("t")) for r in recs) if x]
        found = _findings(sid, by_kind, roof, hw, [p for p in phases if (run_stage(spec) or PHASE_STAGE.get(p.get("phase"))) == sid], run, B)
        out.append({"id": sid, "name": name, "question": question, "records": len(recs),
                    "first": min(ts) if ts else None, "last": max(ts) if ts else None,
                    **(_ended_state(end) if end and sid == run_stage(spec)
                       else _state(sid, recs, phases, skipped, hw, by_app, run_stage(spec))),
                    "key": _key(sid, by_kind, roof, phases, found, _tetris(by_kind), B, prof), "findings": found,
                    "latest": [{"t": r.get("t"), "title": _title(_words(r)), "stream": r["_stream"]} for r in recs[-3:]][::-1]})
    for s_ in out:
        s_["people"] = len(people) if by_app and s_["id"] == run_stage(spec) else 0
    live = [s for s in out if s["state"] in ("running", "waiting", "failed") and not (s["state"] == "waiting" and not by_app)]
    # a run built by hand never went through the stages: none of them is its current one
    current = (live[0] if live else max(out, key=lambda s: s["last"] or 0))["id"] if by_app else None
    step = None
    v1 = v1_scenarios(d) if by_app else None
    if by_app and not (v1 or {}).get("scenarios"):   # no profile summary yet: the run's own scenario files
        rows = own_scenarios(d)
        if rows:
            try:
                sb = json.loads((d / "artifacts" / "scenario_bounds.json").read_text())
            except (OSError, ValueError):
                sb = {}
            v1 = {"builds_on": None, "blocking_gaps": [], "summary_file": None, **(v1 or {}), "scenarios": rows,
                  "layout": _layout_text(sb.get("topology")), "setting": sb.get("setting")}
    p = _one_user(by_kind)
    if v1 and _v1_step(v1):  # a stage run's own profile against its own bounds (the v0.5 function, the engine's layout)
        step = _v1_step(v1)
        s1 = next(x for x in out if x["id"] == "v1")
        if not s1.get("key"):   # the v1 answer of a stage run: its measured step against the bound
            s1["key"] = {"label": step["label"], "value": round(step["measured"], 2), "unit": "ms", "kind": "measured",
                         "note": f"{round(100 * step['bound'] / step['measured'])}% of speed of light; {step['context']}; bound {step['bound']:.2f} ms",
                         "detail": f"{step['context']}; bound from {step['bound_source']['file']}", "source": step["source"]}
    elif p and B:
        step = {"label": "Decode step, 1 user", "measured": p["overlap_on_tetris_10"]["step_ms"], "bound": B["bound"],
                "projected": B.get("projected"), "context": _tetris(by_kind), "bound_context": B["context"],
                "layout": B["layout"], "binds": B["binds"], "hardware": B["hardware"],
                "source": _src(p, "stack", settings="turn overlap on"),
                "bound_source": {"file": B["file"], "row": B["row"], "binds": B["binds"]}}
    _fill_measured(run, out)
    _fill_quality_and_kernels(run, out)
    res = {"schema": "arc.stages/2", "run": run, "by_app": by_app, "home": str(d.parent.parent),
           "meta": {"model": spec.get("model") or ((roof or {}).get("model") or {}).get("name"),
                    "hardware": spec.get("hardware") or ({"gpu": gpu, "count": ((roof or {}).get("hardware") or {}).get("count")}
                                                         if gpu else None),
                    "stage": run_stage(spec), "budget_usd": spec.get("budget_usd"), "reference": spec.get("reference"),
                    "created": _created(d, spec)},
           "end": end,
           # the launcher knows only this checkout's runs: for a run in another home the page asks it nothing
           "launcher_knows": d.parent.parent == ledger.ROOT,
           "current": current, "stages": out, "step": step, "v1": v1, "hardware": hw, "targets": targets,
           "unsorted": {"records": sum(unsorted.values()), "kinds": unsorted},
           "people": {"count": len(people), "owner": sum(p["by"] == "owner" for p in people),
                      "lead": sum(p["by"] == "lead" for p in people),
                      "before_launch": sum(p["when"] == "before launch" for p in people),
                      "after_launch": sum(p["when"] == "after launch" for p in people),
                      "items": sorted(people, key=lambda p: _t(p["t"]) or 0, reverse=True)},
           "kinds_by_stage": KINDS, "phase_stage": PHASE_STAGE}
    _cache[run] = (stamp, res)
    return res
