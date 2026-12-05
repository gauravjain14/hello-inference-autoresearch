"""The lever-invention step inside the app (docs/lever_invention.md sections 1 and 3): after a measured load and the rule
loops' diagnosis, the triggers T1-T4 are computed from the records the way the replays framed them; a trigger that
fires starts the invention agent in the background; its answer is checked, each lever's falsify-first check runs (a
CPU check at once, a settings or GPU check queued with its prediction), and the levers that survive join the same
queue as every other lever (stream `levers`, lever_proposed, source "invention:<id>"), the same gates and the same
outcome tracking (sched_loop.after_load's outcome), with the hit or miss of their predictions recorded.

    python -m arc.invent triggers --rid R --model M --load 16 [--setting S]   # compute and print, record nothing
    python -m arc.invent fire --rid R --model M --load 16 [--setting S] [--only T3]
    python -m arc.invent step --rid R --id I        # one invention (what `fire` starts in the background)
    python -m arc.invent collect --rid R            # finished inventions into the run's ledger
    python -m arc.invent prior                      # the inventions' track record, the prior of a new invented lever

Triggers (each a record in stream `invent`, kind `trigger`, with its numbers, the levers it counted as explaining the
gap and its signatures (model, GPU, load, metric or counter, sign)):
  T1  the reference's lead G on a headline metric over noise (10%: run-to-run spread is not measured) and less than
      70% of it explained by open levers' per-metric predictions (E = 1 - prod(1 - c_i)); censoring-aware: a
      throughput gap must hold over the same window (tokens of finished requests / the longer window), a TTFT or
      ITL gap on the requests both engines finished, else the metric is reported as censored and does not fire
  T2  a counter on both engines differs by more than 15% (or is zero on one side only) and no open lever targets it:
      prefix-cache hit rate, acceptance length, cached tokens per matched request (only when the reference reports
      them), running requests, KV pool tokens; and request-level outliers (a matched request whose TTFT is over 10x
      the reference's and over 5 s) that no open lever targets
  T3  a lever measured rejected or neutral that predicted +10% or more, or whose own target counter moved its way by
      more than 15% while the verdict did not follow (the cause model failed): diagnose mode, with every server
      counter of the lever's load against its baseline load
  T4  the reference's served configuration has a feature ours lacks or sets differently, that no open lever targets
Not fired: a load marked not valid, a forced acceptance length, a diagnostic load. A signature fires again only when
its value moves by more than 10% or an invented lever born of it is rejected; at most 3 inventions run at once per
run; after 3 rejected inventions on one signature the gap is recorded as open_gap_no_lever.

The background step writes only files under runs/<rid>/invent/<id>/; its records reach the ledger through `collect`,
called by the step itself when the run's ledger is not anchored, else by the next load's hook (the orchestrator is
the only writer of an anchored ledger: arc/anchor.py).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from arc import caps, ledger

HEADLINE = {"tput_per_gpu": "higher", "p50_ttft": "lower", "p90_ttft": "lower", "p50_itl": "lower",
            "p90_itl": "lower", "p50_intvty": "higher", "p90_intvty": "higher"}
NAMES = {"tput_per_gpu": "tok/s/GPU", "p50_ttft": "TTFT p50 (s)", "p90_ttft": "TTFT p90 (s)", "p50_itl": "ITL p50 (s)",
         "p90_itl": "ITL p90 (s)", "p50_intvty": "interactivity p50 (tok/s/user)",
         "p90_intvty": "interactivity p90 (tok/s/user)", "cache_hit_rate": "prefix-cache hit rate",
         "acceptance_length": "acceptance length", "requests_finished": "requests finished"}
PREDICTABLE = (*HEADLINE, "cache_hit_rate", "acceptance_length", "requests_finished")
U_MAX = 0.30          # T1: fire when the unexplained share of the gap is over this
NOISE_PCT = 10.0      # T1: a gap must exceed this while the run-to-run spread is not measured (docs/gaps.md G11)
DIVERGE = 0.15        # T2: a counter differing by more than this; T3: a target counter moving by more than this
OUTLIER_X, OUTLIER_S = 10.0, 5.0
T3_PREDICTED_PCT = 10.0
REFIRE = 0.10         # a fired signature fires again when its value moves by more than this
MAX_RUNNING = 3
MAX_REJECTED = 3
INVENT_USD, FALSIFY_USD, RUN_CAP_USD = 30.0, 8.0, 400.0
INVENT_WALL_S, FALSIFY_WALL_S = 75 * 60, 30 * 60
OPEN = ("proposed", "staffed", "testing")
LEVER_KEYS = ("lever", "owner_lane", "mechanism", "explains", "evidence", "prediction", "kill_conditions",
              "falsify_first")


# ---- the records of one load ----------------------------------------------------------------------------------------
def _val(rec: dict, key: str):
    m = (rec.get("metrics") or {}).get(key)
    return m.get("value") if isinstance(m, dict) else m


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def requests(path: Path) -> dict:
    """The measured (profiling-phase) requests of one load from aiperf's per-request records: the finished ones by
    (conversation, turn) with TTFT and ITL in seconds, prompt, cached and output tokens and their times; the cancelled
    and failed counts; the span from the first start to the last end (what the scored throughput divides by)."""
    path = Path(path)
    if path.is_dir():
        path = path / "profile_export.jsonl"
    fin: dict = {}
    cancelled = failed = 0
    for ln in path.read_text(errors="replace").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        md = r.get("metadata") or {}
        if md.get("benchmark_phase") != "profiling":
            continue
        if md.get("was_cancelled"):
            cancelled += 1
            continue
        if r.get("error"):
            failed += 1
            continue
        ttft, itl = _val(r, "time_to_first_token"), _val(r, "inter_token_latency")
        fin[(md.get("conversation_id"), md.get("turn_index"))] = {
            "ttft": ttft / 1000 if isinstance(ttft, (int, float)) else None,
            "itl": itl / 1000 if isinstance(itl, (int, float)) else None,
            "prompt": _val(r, "usage_prompt_tokens") or _val(r, "input_sequence_length") or 0,
            "cached": _val(r, "usage_prompt_cache_read_tokens"),
            "out": _val(r, "output_sequence_length") or _val(r, "usage_completion_tokens") or 0,
            "start": md.get("request_start_ns"), "end": md.get("request_end_ns")}
    starts = [v["start"] for v in fin.values() if v["start"]]
    ends = [v["end"] for v in fin.values() if v["end"]]
    span = (max(ends) - min(starts)) / 1e9 if starts and ends else None
    return {"finished": fin, "cancelled": cancelled, "failed": failed, "span_s": span, "file": str(path)}


def matched(ours: dict, ref: dict, window_s: float | None, gpus: tuple[int, int] = (1, 1)) -> dict:
    """The censoring-aware comparison of two loads (docs/lever_invention.md, replay 2): the requests both finished, with
    TTFT and ITL percentiles on them; tokens of the finished requests per GPU over one window for both (the configured
    window, or the longer span); and the request-level outliers (ours over 10x the reference's TTFT and over 5 s)."""
    o, r = ours["finished"], ref["finished"]
    keys = sorted(set(o) & set(r), key=lambda k: (str(k[0]), k[1] if isinstance(k[1], int) else -1))
    window = max(x for x in (window_s, ours["span_s"], ref["span_s"], 0.0) if isinstance(x, (int, float)))

    def tok(side, n):
        return round(sum(v["prompt"] + v["out"] for v in side.values()) / window / max(1, n), 1) if window else None

    def q(side, key, p):
        v = _pct([side[k][key] for k in keys if isinstance(side[k][key], (int, float))], p)
        return round(v, 4) if v is not None else None
    ref_reports_cached = any((v.get("cached") or 0) > 0 for v in r.values())
    outliers = []
    for k in keys:
        a, b = o[k]["ttft"], r[k]["ttft"]
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a > OUTLIER_X * max(b, 1e-3) and a > OUTLIER_S:
            outliers.append({"conversation": str(k[0]), "turn": k[1], "prompt_tokens": o[k]["prompt"],
                             "cached_ours": o[k]["cached"],
                             "cached_ref": r[k]["cached"] if ref_reports_cached else "not reported",
                             "ttft_ours_s": round(a, 2), "ttft_ref_s": round(b, 2)})
    cached = None
    if keys and ref_reports_cached:
        cached = {"ours": round(sum(o[k]["cached"] or 0 for k in keys) / len(keys)),
                  "ref": round(sum(r[k]["cached"] or 0 for k in keys) / len(keys))}
    return {"finished": {"ours": len(o), "ref": len(r)}, "cancelled": {"ours": ours["cancelled"], "ref": ref["cancelled"]},
            "failed": {"ours": ours["failed"], "ref": ref["failed"]}, "matched": len(keys),
            "span_s": {"ours": round(ours["span_s"] or 0, 1), "ref": round(ref["span_s"] or 0, 1)}, "window_s": window,
            "same_window_tok_s_gpu": {"ours": tok(o, gpus[0]), "ref": tok(r, gpus[1])},
            "p50_ttft": {"ours": q(o, "ttft", 50), "ref": q(r, "ttft", 50)},
            "p90_ttft": {"ours": q(o, "ttft", 90), "ref": q(r, "ttft", 90)},
            "p50_itl": {"ours": q(o, "itl", 50), "ref": q(r, "itl", 50)},
            "p90_itl": {"ours": q(o, "itl", 90), "ref": q(r, "itl", 90)},
            "cached_tokens_per_request": cached, "ref_reports_cached": ref_reports_cached,
            "outliers": sorted(outliers, key=lambda x: -x["ttft_ours_s"])}


def _descriptions(art: Path) -> dict[str, str]:
    """Each server metric's own description, from the CSV export (the parsed export drops it)."""
    import csv
    f, out, header = Path(art) / "server_metrics_export.csv", {}, None
    if not f.is_file():
        return out
    for row in csv.reader(ln for ln in f.read_text(errors="replace").splitlines() if not ln.startswith("#")):
        if not row:
            header = None
        elif row[0] == "Endpoint":
            header = row
        elif header:
            r = dict(zip(header, row))
            if r.get("Metric") and r.get("Description"):
                out.setdefault(r["Metric"], r["Description"])
    return out


def counters(art: Path | None) -> dict[str, dict]:
    """Every server series of one load over its window, keyed `name{label=value,...}`: counters' totals, histograms'
    sums and counts, gauges' averages; with the metric's own description."""
    if not art:
        return {}
    from arc import agentx_metrics
    try:
        m, _src = agentx_metrics.export_metrics(art)
    except (ValueError, OSError):
        return {}
    desc, out = _descriptions(art), {}
    keep = ("attn_dp_rank", "rank", "engine_type", "model_name", "group")  # the same on every series of one server
    for name, d in sorted((m or {}).items()):
        for s in d.get("series") or []:
            labels = {k: v for k, v in (s.get("labels") or {}).items() if k not in keep and v not in ("", None)}
            key = name + ("{" + ",".join(f"{k}={v}" for k, v in sorted(labels.items())) + "}" if labels else "")
            st = s.get("stats") or {}
            if d.get("type") == "counter" and "total" in st:
                out[key] = {"type": "counter", "value": st["total"], "description": desc.get(name, "")}
            elif d.get("type") == "histogram" and "sum" in st:
                out[key + ":sum"] = {"type": "histogram", "value": st["sum"], "count": st.get("count"),
                                     "description": desc.get(name, "")}
            elif d.get("type") == "gauge" and "avg" in st:
                out[key + ":avg"] = {"type": "gauge", "value": st["avg"], "description": desc.get(name, "")}
    return out


def counter_diff(base: dict, now: dict) -> list[dict]:
    """Each series both loads export, baseline against now, with the relative change; `moved` beyond DIVERGE."""
    rows = []
    for k in sorted(set(base) | set(now)):
        a, b = (base.get(k) or {}).get("value"), (now.get(k) or {}).get("value")
        ch = None
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            ch = (b / a - 1) if a else (math.inf if b else 0.0)
        rows.append({"series": k, "type": (now.get(k) or base.get(k) or {}).get("type"), "baseline": a, "now": b,
                     "change": None if ch is None else (round(ch, 4) if math.isfinite(ch) else "from 0"),
                     "moved": ch is None or (not math.isfinite(ch)) or abs(ch) > DIVERGE,
                     "description": (now.get(k) or base.get(k) or {}).get("description", "")})
    return rows


# ---- levers: what is open, what each claims ---------------------------------------------------------------------
def lever_states(read) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in read("levers"):
        if r.get("lever"):
            out.setdefault(r["lever"], {}).update({k: v for k, v in r.items() if k not in ("kind",)})
    return out


def targets(name: str, st: dict) -> dict[str, str]:
    """The counters and metrics a lever claims, with the direction it moves them: its own `targets`, else the rule
    loop's table (arc/sched_loop.py TARGETS)."""
    t = st.get("targets")
    if isinstance(t, dict):
        return t
    if isinstance(t, list):
        return {x: "" for x in t}
    from arc import sched_loop
    return dict(getattr(sched_loop, "TARGETS", {}).get(name, {}))


def predicted_pct(st: dict) -> dict[str, tuple[float, float]]:
    """A lever's per-metric prediction as % change of our numbers: its `predicted` ranges; else nothing (a rule
    lever's est_gain_pct is a ranking weight, not a prediction)."""
    out = {}
    for k, v in (st.get("predicted") or {}).items():
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            out[k] = (float(min(v)), float(max(v)))
    return out


# ---- the triggers -------------------------------------------------------------------------------------------------
def _lead(metric: str, ours, ref) -> float | None:
    """The reference's lead over ours on a metric, relative and in its better direction (> 0: the reference leads)."""
    if not (isinstance(ours, (int, float)) and isinstance(ref, (int, float))) or ours <= 0 or ref <= 0:
        return None
    return ref / ours - 1 if HEADLINE.get(metric, "higher") == "higher" else ours / ref - 1


def _closes(metric: str, lead: float, pct: float) -> float:
    """The share of a lead of `lead` that a change of `pct`% in our number closes (0..1)."""
    x = pct / 100.0
    if HEADLINE.get(metric, "higher") == "higher":
        need = lead
        got = x
    else:
        need = lead / (1 + lead)  # our number must fall by this fraction to reach the reference's
        got = -x
    return max(0.0, min(1.0, got / need)) if need > 0 else 0.0


def t1(ours: dict, ref: dict, view: dict | None, levers: dict) -> dict | None:
    """T1 on the headline metrics of one load: the reference's lead, the share open levers' per-metric predictions
    close, the censoring-aware view; the metrics that fire."""
    rows, fire = [], []
    for m in HEADLINE:
        lead = _lead(m, ours.get(m), ref.get(m))
        if lead is None:
            continue
        cs, counted = [], []
        for name, st in levers.items():
            p = predicted_pct(st).get(m)
            if st.get("status") in OPEN and p:
                cs.append(_closes(m, lead, (p[0] + p[1]) / 2))
                counted.append(name)
        e = 1 - math.prod(1 - c for c in cs) if cs else 0.0
        v = None
        if view:
            pair = view.get("same_window_tok_s_gpu") if m == "tput_per_gpu" else view.get(m)
            if isinstance(pair, dict):
                v = _lead(m, pair.get("ours"), pair.get("ref"))
        censored = v is not None and lead * 100 > NOISE_PCT and v * 100 <= NOISE_PCT
        row = {"metric": m, "ours": ours.get(m), "ref": ref.get(m), "lead_pct": round(100 * lead, 1),
               "explained_share": round(e, 3), "unexplained_share": round(1 - e, 3), "explained_by": counted,
               "censoring_aware_lead_pct": None if v is None else round(100 * v, 1), "censored": censored}
        rows.append(row)
        if lead * 100 > NOISE_PCT and round(1 - e, 6) > U_MAX and not censored:
            fire.append(row)
    return {"rows": rows, "fire": fire} if rows else None


def t2(d: dict, view: dict | None, levers: dict) -> dict | None:
    """T2: counters on both engines that diverge with no open lever targeting them, and request-level outliers."""
    o, f = d["sides"].get("ours") or {}, d["sides"].get("ref") or {}
    pairs = {"cache_hit_rate": (o.get("cache_hit_rate"), f.get("cache_hit_rate")),
             "acceptance_length": (o.get("acceptance_length"), f.get("acceptance_length")),
             "pool_tokens": ((o.get("pool") or {}).get("tokens"), (f.get("pool") or {}).get("tokens")),
             "running_requests": (_gauge(o, "resin:num_running_reqs"), _gauge(f, "vllm:num_requests_running"))}
    if view and view.get("cached_tokens_per_request"):
        c = view["cached_tokens_per_request"]
        pairs["cached_tokens_per_request"] = (c["ours"], c["ref"])
    claimed = {k for name, st in levers.items() if st.get("status") in OPEN for k in targets(name, st)}
    rows, fire = [], []
    for k, (a, b) in pairs.items():
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            continue
        zero = (a == 0) != (b == 0)
        diff = abs(a - b) / max(abs(a), abs(b)) if max(abs(a), abs(b)) else 0.0
        by = sorted(name for name, st in levers.items() if st.get("status") in OPEN and k in targets(name, st))
        row = {"counter": k, "ours": a, "ref": b, "differs": round(diff, 3), "zero_vs_nonzero": zero, "targeted_by": by}
        rows.append(row)
        if (diff > DIVERGE or zero) and k not in claimed:
            fire.append(row)
    outl = (view or {}).get("outliers") or []
    out_row = None
    if outl:
        by = sorted(name for name, st in levers.items() if st.get("status") in OPEN and "ttft_outliers" in targets(name, st))
        out_row = {"counter": "ttft_outliers", "count": len(outl), "targeted_by": by}
        if not by:
            fire.append(out_row)
    return {"rows": rows, "outliers": outl, "outlier_row": out_row, "fire": fire} if (rows or outl) else None


def _gauge(side: dict, name: str):
    """A server gauge's average over the load (ours or the reference's), from its export."""
    art = side.get("records")
    if not art or art == "not measured":
        return None
    c = counters(Path(art))
    return (c.get(name + ":avg") or {}).get("value")


def t3(done_t: str | None, levers: dict, read, model: str, load: int, homes=None) -> list[dict]:
    """T3: each lever whose outcome at this load is rejected or neutral, while it predicted +10% or more or its own
    target counter moved its way by more than 15%."""
    out = []
    for name, st in levers.items():
        oc = st.get("outcome") or {}
        if oc.get("verdict") not in ("rejected", "neutral") or (done_t and oc.get("load_done_at") != done_t):
            continue
        base, now, delta = oc.get("against") or {}, oc.get("measured") or {}, oc.get("delta_pct") or {}
        pred = predicted_pct(st).get("tput_per_gpu")
        pred_pct = (pred[0] + pred[1]) / 2 if pred else st.get("est_gain_pct_predicted")
        moved = []
        for k, way in targets(name, st).items():
            a, b = base.get(k), now.get(k)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a:
                ch = b / a - 1
                if abs(ch) > DIVERGE and (way in ("", None) or (way == "up") == (ch > 0)):
                    moved.append({"counter": k, "baseline": a, "now": b, "change_pct": round(100 * ch, 1), "way": way})
        if not ((isinstance(pred_pct, (int, float)) and pred_pct >= T3_PREDICTED_PCT) or moved):
            continue
        first = next((r for r in read("levers") if r.get("kind") == "lever_proposed" and r.get("lever") == name), {})
        out.append({"lever": name, "lane": st.get("lane"), "setting": st.get("setting"), "verdict": oc.get("verdict"),
                    "why": oc.get("why"), "baseline": base, "measured": now, "delta_pct": delta,
                    "predicted_tput_pct": pred_pct, "target_moved": moved, "evidence": st.get("evidence"),
                    "proposed_evidence": first.get("evidence") or st.get("diagnosis_evidence"),
                    "proposed_at": first.get("t"), "source": st.get("source"),
                    "load_done_at": oc.get("load_done_at")})
    return out


# the reference's serve flags (vLLM) as features, and the key of our engine's config that holds the same choice (None:
# ours has no such option); flags that set the deployment (name, port, parallelism, context) are not features
REF_FEATURES = {
    "speculative-config.draft_sample_method": ("draft_sample_method", None),
    "speculative-config.num_speculative_tokens": ("draft_tokens", "draft_tokens"),
    "speculative-config.method": ("draft_method", None),
    "max-num-seqs": ("max_batch", "max_batch"),
    "max-num-batched-tokens": ("chunk", "chunk"),
    "gpu-memory-utilization": ("gmu", "gmu"),
    "kv-cache-dtype": ("kv_dtype", "kv_dtype"),
    "block-size": ("block_size", "block_size"),
    "kv-offloading-size": ("host_tier", "prefix_cache_storage_gb"),
    "kv-transfer-config": ("host_tier", "prefix_cache_storage_gb"),
    "enable-prefix-caching": ("prefix_cache", "prefix_cache"),
    "no-enable-prefix-caching": ("prefix_cache", "prefix_cache"),
    "enable-chunked-prefill": ("chunked_prefill", None),
}
DEPLOYMENT = {"served-model-name", "port", "host", "tensor-parallel-size", "data-parallel-size", "max-model-len",
              "max-logprobs", "disable-uvicorn-access-log", "trust-remote-code", "model", "enable-expert-parallel",
              "pipeline-parallel-size", "disable-log-requests", "disable-log-stats"}
SPEC_DEFAULTS = {"method"}  # the drafter's name is the checkpoint's, not a choice


def serve_flags(args: list[str]) -> dict:
    """vLLM serve args as {flag: value}; a JSON value is flattened to flag.key."""
    out, i = {}, 0
    while i < len(args):
        a = str(args[i])
        if not a.startswith("--"):
            i += 1
            continue
        k = a[2:]
        v = True
        if "=" in k:
            k, v = k.split("=", 1)
        elif i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
            v = args[i + 1]
            i += 1
        i += 1
        if isinstance(v, str) and v.strip().startswith("{"):
            try:
                for kk, vv in json.loads(v).items():
                    out[f"{k}.{kk}"] = vv
                continue
            except ValueError:
                pass
        out[k] = v
    return out


def _same(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(a)))
    except (TypeError, ValueError):
        return str(a).lower() == str(b).lower()


def t4(ref_args: list[str] | None, ours_cfg: dict | None, levers: dict) -> dict | None:
    """T4: the reference's configuration against ours, feature by feature."""
    if not ref_args:
        return None
    flags, cfg = serve_flags(ref_args), ours_cfg or {}
    claimed = {k for name, st in levers.items() if st.get("status") in OPEN for k in targets(name, st)}
    rows, unmapped, fire = [], [], []
    for flag, v in flags.items():
        if flag in DEPLOYMENT or (flag.startswith("speculative-config.") and flag.split(".", 1)[1] in SPEC_DEFAULTS):
            continue
        if flag not in REF_FEATURES:
            unmapped.append({"flag": flag, "value": v})
            continue
        feat, key = REF_FEATURES[flag]
        ours = cfg.get(key) if key else None
        differs = key is None or ours is None or not _same(ours, v)
        if flag == "no-enable-prefix-caching":
            differs = bool(cfg.get("prefix_cache"))
        by = sorted(name for name, st in levers.items() if st.get("status") in OPEN and f"config:{feat}" in targets(name, st))
        row = {"feature": feat, "flag": flag, "ref": v, "ours": ours if key else "no such option",
               "differs": differs, "targeted_by": by}
        rows.append(row)
        if differs and f"config:{feat}" not in claimed:
            fire.append(row)
    return {"rows": rows, "unmapped": unmapped, "fire": fire}


# ---- signatures and the rate rule ----------------------------------------------------------------------------------
def signature(model: str, gpu: str, load: int, key: str, sign: str) -> str:
    return f"{model}|{gpu}|{load}|{key}|{sign}"


def fired(read) -> dict[str, dict]:
    """Each signature's latest firing (its value and the invention it started)."""
    out = {}
    for r in read("invent"):
        if r.get("kind") == "trigger" and r.get("status") in ("started", "queued"):
            for s in r.get("signatures") or []:
                out[s["sig"]] = {"value": s.get("value"), "id": r["id"], "t": r.get("t")}
    return out


def fresh(sig: str, value, last: dict | None, levers: dict) -> tuple[bool, str]:
    if last is None:
        return True, "first firing"
    for name, st in levers.items():
        if st.get("source") == f"invention:{last['id']}" and st.get("status") == "rejected":
            return True, f"invented lever {name!r} of invention {last['id']} was rejected"
    a, b = last.get("value"), value
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if (a == 0 and b != 0) or (a and abs(b / a - 1) > REFIRE):
            return True, f"its value moved from {a} to {b}"
        return False, f"fired as invention {last['id']} at {a}; now {b} (within {REFIRE:.0%})"
    if a != b:
        return True, f"its value changed from {a} to {b}"
    return False, f"fired as invention {last['id']}"


# ---- what a trigger says: the text the agent gets ---------------------------------------------------------------
def _n(x, nd=1):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return str(x)
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.{nd}f}" if isinstance(x, float) and nd else str(x)


def _rel(path: str | Path | None, homes: list[Path]) -> str:
    """A path as the snapshot holds it (records/<path in its checkout>)."""
    if not path or path == "not measured":
        return "not measured"
    p = Path(path)
    for h in homes:
        try:
            return "records/" + str(p.relative_to(h))
        except ValueError:
            continue
    return str(p)


def describe(ctx: dict, kind: str, body: dict, homes: list[Path]) -> str:
    """The trigger's text, from its computed numbers (the replays' framing)."""
    o, f = ctx["ours"], ctx["ref"]
    head = (f"{ctx['model']} on {ctx['gpus']}x {ctx['gpu']}, the fixed benchmark at {ctx['load']} users. Ours (setting "
            f"{o.get('setting') or 'not named'}, records {_rel(o.get('records'), homes)}) against the reference "
            f"{f.get('engine') or 'vllm'} (records {_rel(f.get('records'), homes)}).")
    v = ctx.get("view")
    cens = ""
    if v:
        sw = v["same_window_tok_s_gpu"]
        cens = (f" Censoring-aware: requests finished {v['finished']['ours']} (ours) against {v['finished']['ref']}, "
                f"cancelled {v['cancelled']['ours']} against {v['cancelled']['ref']}; tokens per GPU over the same "
                f"{_n(v['window_s'], 0)} s window {_n(sw['ours'])} against {_n(sw['ref'])}; on the {v['matched']} "
                f"requests both finished, TTFT p50 {v['p50_ttft']['ours']} s against {v['p50_ttft']['ref']} s, p90 "
                f"{v['p90_ttft']['ours']} s against {v['p90_ttft']['ref']} s; ITL p90 {v['p90_itl']['ours']} s against "
                f"{v['p90_itl']['ref']} s.")
    opened = [f"{n} ({st.get('lane')}; {st.get('status')}" + (", per-metric prediction " +
                                                                json.dumps(predicted_pct(st)) if predicted_pct(st)
                                                                else ", no per-metric prediction") + ")"
              for n, st in ctx["levers"].items() if st.get("status") in OPEN]
    lev = " Open levers: " + ("; ".join(opened) if opened else "none") + "."
    rules = ""
    if ctx.get("rule_result") is not None:
        rr = ctx["rule_result"]
        rules = (" After this load the rule loops (arc.sched_loop) proposed "
                 + (", ".join(rr.get("proposed") or []) if rr.get("proposed") else "nothing new")
                 + (f" (re-diagnosed: {', '.join(rr.get('diagnosed_again') or [])})" if rr.get("diagnosed_again") else "")
                 + ".")
    if kind == "T1":
        parts = [f"{NAMES.get(r['metric'], r['metric'])} {_n(r['ours'], 4)} (ours) against {_n(r['ref'], 4)}: the "
                 f"reference leads by {r['lead_pct']}%" + (f" ({r['censoring_aware_lead_pct']}% censoring-aware)"
                                                           if r["censoring_aware_lead_pct"] is not None else "")
                 + f", {r['unexplained_share']:.0%} unexplained" for r in body["fire"]]
        cz = [r["metric"] for r in body["rows"] if r["censored"]]
        return (f"T1, computed. {head} " + "; ".join(parts) + "." + cens
                + (f" Censored (the scored gap does not hold on matched requests or the same window, not fired): "
                   f"{', '.join(cz)}." if cz else "") + lev + rules)
    if kind == "T2":
        parts = []
        for r in body["fire"]:
            if r["counter"] == "ttft_outliers":
                continue
            parts.append(f"{r['counter']} {_n(r['ours'], 4)} (ours) against {_n(r['ref'], 4)} (differs "
                         f"{r['differs']:.0%}{', zero against non-zero' if r['zero_vs_nonzero'] else ''}; no open "
                         f"lever targets it)")
        txt = f"T2, computed. {head} " + ("Counters: " + "; ".join(parts) + "." if parts else "")
        outl = body.get("outliers") or []
        if outl and any(r["counter"] == "ttft_outliers" for r in body["fire"]):
            items = [f"conversation {x['conversation'][:8]} turn {x['turn']}, {_n(x['prompt_tokens'])} prompt tokens, "
                     f"cached {x['cached_ours']} (ours) / {x['cached_ref']} (reference), TTFT {x['ttft_ours_s']} s "
                     f"against {x['ttft_ref_s']} s" for x in outl[:12]]
            txt += (f" Request-level outliers on matched requests (ours over {OUTLIER_X:.0f}x the reference's TTFT and "
                    f"over {OUTLIER_S:.0f} s): {len(outl)}" + (f", the first 12" if len(outl) > 12 else "") + ": "
                    + "; ".join(items) + ". No open lever targets them.")
        if v and not v.get("ref_reports_cached"):
            txt += " The reference does not report per-request cached tokens."
        return txt + cens + lev + rules
    if kind == "T3":
        x = body
        moved = "; ".join(f"{m['counter']} {m['baseline']} -> {m['now']} ({m['change_pct']:+.1f}%)"
                          for m in x["target_moved"]) or "none"
        nums = "; ".join(f"{NAMES.get(k, k)} {_n(x['baseline'].get(k), 4)} -> {_n(x['measured'].get(k), 4)}"
                         + (f" ({x['delta_pct'][k]:+.1f}%)" if isinstance(x['delta_pct'].get(k), (int, float)) else "")
                         for k in PREDICTABLE if x["baseline"].get(k) is not None)
        rows = ctx.get("counter_diff") or []
        lines = [f"  {r['series']} [{r['type']}]: {_n(r['baseline'])} -> {_n(r['now'])}"
                 + (f" ({r['change'] * 100:+.1f}%)" if isinstance(r['change'], float) else f" ({r['change']})")
                 + (" *" if r["moved"] else "") + (f" -- {r['description']}" if r["description"] else "")
                 for r in rows if r["type"] != "gauge" or r["moved"]]
        bl = ctx.get("baseline_load") or {}
        mv = ctx.get("base_view")
        mtxt = ""
        if mv:
            mtxt = (f" The same requests on both loads ({mv['matched']} finished on both): TTFT p50 "
                    f"{mv['p50_ttft']['ref']} s (baseline) -> {mv['p50_ttft']['ours']} s, p90 {mv['p90_ttft']['ref']} s "
                    f"-> {mv['p90_ttft']['ours']} s; tokens per GPU over the same {_n(mv['window_s'], 0)} s window "
                    f"{_n(mv['same_window_tok_s_gpu']['ref'])} -> {_n(mv['same_window_tok_s_gpu']['ours'])}.")
        return (f"T3, a missed prediction (diagnose mode), computed. {ctx['model']} on {ctx['gpus']}x {ctx['gpu']}, the "
                f"fixed benchmark at {ctx['load']} users. The lever {x['lever']!r} (lane {x['lane']}; "
                f"{x.get('source') or 'source not recorded'}) was tried as setting {x['setting']} and measured "
                f"{x['verdict']}: {x['why']}. Its own target moved its way: {moved}. Recorded throughput prediction: "
                + (f"{x['predicted_tput_pct']:+.0f}%" if isinstance(x['predicted_tput_pct'], (int, float))
                   else "none on the ledger") + f". The lever's evidence when proposed ({x.get('proposed_at')}): "
                f"{x.get('proposed_evidence') or x.get('evidence')}"
                f" Numbers, baseline (setting {x['baseline'].get('setting')}, records "
                f"{_rel(bl.get('records'), homes)}) -> the lever's load (records {_rel(o.get('records'), homes)}): "
                f"{nums}.{mtxt} Server series over each load's window (counters: totals; histograms: sums; gauges: "
                f"averages, listed only when they moved), baseline -> the lever's load, * where it moved more than "
                f"{DIVERGE:.0%}, with each metric's own description:\n" + "\n".join(lines) + "\n"
                + (f"The rule loop's own account of the miss (arc.sched_account, term by term): "
                   f"{json.dumps(x['rule_explanation'], default=str)[:1500]}\n" if x.get("rule_explanation") else "")
                + rules.strip() + " Diagnose: why did the measured result not follow the lever's mechanism, from the "
                "records? Name the measured cause, then the lever that removes it.")
    if kind == "T4":
        parts = [f"{r['feature']}: the reference serves --{r['flag']} {json.dumps(r['ref'])}, ours "
                 f"{json.dumps(r['ours'])}" for r in body["fire"]]
        un = ", ".join(f"--{u['flag']}" for u in body.get("unmapped") or [])
        return (f"T4, config diff. {head} " + "; ".join(parts) + ". No open lever targets these."
                + (f" Flags not compared (no mapping to ours): {un}." if un else "") + lev + rules)
    raise ValueError(kind)


# ---- computing every trigger of one load ---------------------------------------------------------------------------
def _window(side: dict) -> float | None:
    res = (side.get("source") or {}).get("result")
    if res:
        p = Path(res).parent / "params.json"
        try:
            return float(json.loads(p.read_text()).get("duration_s"))
        except (OSError, ValueError, TypeError):
            return None
    return None


def _gpus(rec: dict | None) -> int:
    g = (rec or {}).get("gpus")
    return len(g) if isinstance(g, list) and g else 1


def compute(rid: str, model: str, load: int, done: dict, read, d: dict | None, rule_result: dict | None = None,
            homes: list[Path] | None = None) -> list[dict]:
    """Every trigger of one measured load (ours or the reference's) with its text and signatures; nothing recorded."""
    if not d or not d.get("sides"):
        return []
    pt = (done.get("points") or [{}])[0]
    from arc import rule_engine as _re
    allow_synth = bool(_re.get_rule("allow_invent_on_synthetic_al", False))
    if done.get("diagnostic") or done.get("scored") is False or pt.get("valid") is False or (done.get("synthetic_al") and not allow_synth):
        return []
    from arc import invent_replay as ir
    homes = homes if homes is not None else ir.homes()
    o, f = d["sides"].get("ours") or {}, d["sides"].get("ref") or {}
    if "tput_per_gpu" not in o or "tput_per_gpu" not in f:
        return []
    levers = lever_states(read)
    gpu = str(((done.get("gpus") or ["?"])[0])).replace("NVIDIA ", "")
    ours_rec = _load_done(o)
    ref_rec = _load_done(f)
    view = None
    if o.get("records") not in (None, "not measured") and f.get("records") not in (None, "not measured"):
        try:
            view = matched(requests(Path(o["records"])), requests(Path(f["records"])),
                           _window(o) or _window(f), (_gpus(ours_rec), _gpus(ref_rec)))
        except (OSError, ValueError):
            view = None
    ctx = {"rid": rid, "model": model, "load": load, "gpu": gpu, "gpus": _gpus(ours_rec), "ours": o, "ref": f,
           "view": view, "levers": levers, "rule_result": rule_result}
    sig = lambda key, sign: signature(model, gpu, load, key, sign)  # noqa: E731
    loads = {s: {"run": (x.get("source") or {}).get("run"), "sha": (x.get("source") or {}).get("sha"),
                 "measured_at": x.get("measured_at"), "setting": x.get("setting"), "records": x.get("records"),
                 "result": (x.get("source") or {}).get("result")} for s, x in (("ours", o), ("ref", f))}
    out = []
    b1 = t1(o, f, view, levers)
    if b1 and b1["fire"]:
        out.append({"type": "T1", "numbers": b1, "text": describe(ctx, "T1", b1, homes),
                    "signatures": [{"sig": sig(r["metric"], "ref-leads"), "value": r["lead_pct"]} for r in b1["fire"]],
                    "explained_by": sorted({n for r in b1["rows"] for n in r["explained_by"]})})
    b2 = t2(d, view, levers)
    if b2 and b2["fire"]:
        out.append({"type": "T2", "numbers": {k: v for k, v in b2.items() if k != "outliers"} |
                    {"outliers": b2["outliers"][:40]}, "text": describe(ctx, "T2", b2, homes),
                    "signatures": [{"sig": sig(r["counter"], "ours-higher" if r.get("ours", 0) > r.get("ref", 0)
                                               else "ours-lower") if r["counter"] != "ttft_outliers"
                                    else sig("ttft_outliers", "ours-slower"),
                                    "value": r.get("count") if r["counter"] == "ttft_outliers" else r["ours"]}
                                   for r in b2["fire"]],
                    "explained_by": sorted({n for r in b2["rows"] for n in r["targeted_by"]})})
    if o.get("measured_at") == done.get("t"):
        for x in t3(done.get("t"), levers, read, model, load, homes):
            ex = next((e for e in (rule_result or {}).get("explained") or [] if e.get("lever") == x["lever"]), None)
            if ex:  # the rule loop's own account of the miss (arc.sched_account, term by term): the agent starts there
                x["rule_explanation"] = {k: ex.get(k) for k in ("against", "ate_the_gain", "terms",
                                                                 "excess_explained_by_re_read_s", "explanation")}
            base_side = _baseline_side(model, load, x, homes)
            c3 = {**ctx, "baseline_load": base_side,
                  "counter_diff": counter_diff(counters(_path(base_side.get("records"))), counters(_path(o.get("records"))))}
            if base_side.get("records") not in (None, "not measured") and o.get("records") not in (None, "not measured"):
                try:  # the baseline load in the reference's place: the same requests before and after the lever
                    c3["base_view"] = matched(requests(Path(o["records"])), requests(Path(base_side["records"])),
                                              _window(o) or _window(base_side), (_gpus(ours_rec), _gpus(ours_rec)))
                except (OSError, ValueError):
                    pass
            out.append({"type": "T3", "numbers": {**x, "counter_diff": c3["counter_diff"],
                                                   "base_view": {k: v for k, v in (c3.get("base_view") or {}).items()
                                                                 if k != "outliers"}},
                        "text": describe(c3, "T3", x, homes),
                        "signatures": [{"sig": sig(f"lever:{x['lever']}", x["verdict"]), "value": x["load_done_at"]}],
                        "explained_by": [], "baseline_load": {k: base_side.get(k) for k in ("records", "measured_at",
                                                                                              "setting")}})
    b4 = t4((ref_rec or {}).get("serve_args"), (ours_rec or {}).get("engine_config"), levers)
    if b4 and b4["fire"]:
        out.append({"type": "T4", "numbers": b4, "text": describe(ctx, "T4", b4, homes),
                    "signatures": [{"sig": sig(f"config:{r['feature']}", "differs"), "value": json.dumps(r["ref"])}
                                   for r in b4["fire"]],
                    "explained_by": sorted({n for r in b4["rows"] for n in r["targeted_by"]})})
    for t in out:
        t["loads"] = loads
    return out


def _homes() -> list[Path]:
    from arc import invent_replay as ir
    return ir.homes()


def _path(p) -> Path | None:
    return Path(p) if p and p != "not measured" else None


def _load_done(side: dict) -> dict | None:
    """The job's own result behind a side of the diagnosis (serve args, engine config, GPUs)."""
    res = (side.get("source") or {}).get("result")
    try:
        return json.loads(Path(res).read_text()) if res else None
    except (OSError, ValueError):
        return None


def _baseline_side(model: str, load: int, x: dict, homes) -> dict:
    """The load a lever was measured against: the latest scored load of its baseline setting measured before it."""
    from arc import sched_loop
    setting = (x.get("baseline") or {}).get("setting")
    got = sched_loop.latest_loads(model, load, setting, homes=homes)
    side = got.get("ours")
    if not side:
        return {"records": "not measured"}
    r, src = side["record"], side["source"]
    full = sched_loop.job_result(Path(src["home"]), src["run"], r)  # as diagnose() does: the job's own result names
    if full:                                                          # the records folder the ledger line may not
        r = {**r, "artifacts_dir": r.get("artifacts_dir") or full.get("artifacts_dir"), "points": full.get("points")
             or r.get("points")}
        src = {**src, "result": full["_file"]}
    art = sched_loop.load_dir(Path(src["home"]), r)
    return {"records": str(art) if art else "not measured", "measured_at": r.get("t"), "setting": setting,
            "source": src}


# ---- firing: records and the background step ---------------------------------------------------------------------
def base_dir(rid: str) -> Path:
    return ledger.ROOT / "runs" / rid / "invent"


def running(read) -> list[str]:
    """Inventions started and not yet collected."""
    done = {r["id"] for r in read("invent") if r.get("kind") in ("result", "failed")}
    return [r["id"] for r in read("invent") if r.get("kind") == "trigger" and r.get("status") == "started"
            and r["id"] not in done]


def spawn_background(rid: str, iid: str) -> dict:
    """The step as its own process, in its own systemd scope when there is one (a long-lived process: COMMON_BRIEF)."""
    d = base_dir(rid) / iid
    code = Path(__file__).resolve().parents[1]
    argv = [sys.executable, "-m", "arc.invent", "step", "--rid", rid, "--id", iid]
    if subprocess.run(["which", "systemd-run"], capture_output=True).returncode == 0:
        argv = ["systemd-run", "--user", "--scope", "--collect", "--quiet", f"--unit=arc-invent-{iid}"] + argv
    log = open(d / "step.log", "ab")
    p = subprocess.Popen(argv, cwd=str(code), stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                         start_new_session=True, env={**os.environ, "ARC_HOME": str(ledger.ROOT)})
    return {"pid": p.pid, "argv": argv[:8]}


def fire(rid: str, triggers: list[dict], record, read, spawn=None, only: tuple[str, ...] | None = None) -> list[dict]:
    """Record each computed trigger that has a fresh signature and start its invention (queued past MAX_RUNNING)."""
    spawn = spawn or spawn_background
    if os.environ.get("ARC_INVENT", "on").lower() in ("off", "0", "no"):
        spawn = None  # recorded, never started (tests; a run that turned the step off)
    last, levers = fired(read), lever_states(read)
    out, n_run = [], len(running(read))
    for t in triggers:
        if only and t["type"] not in only:
            continue
        sigs = []
        for s in t["signatures"]:
            ok, why = fresh(s["sig"], s["value"], last.get(s["sig"]), levers)
            sigs.append({**s, "fresh": ok, "why": why})
        if not any(s["fresh"] for s in sigs):
            continue
        iid = f"{t['type'].lower()}-{time.strftime('%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        status = "started" if spawn and n_run < MAX_RUNNING else ("queued" if spawn else "recorded")
        d = base_dir(rid) / iid
        d.mkdir(parents=True, exist_ok=False)
        trig = {"kind": "trigger", "id": iid, "type": t["type"], "status": status, "text": t["text"],
                "signatures": [s for s in sigs if s["fresh"]], "stale": [s for s in sigs if not s["fresh"]],
                "explained_by": t.get("explained_by"), "loads": t.get("loads"), "numbers": t.get("numbers"),
                "baseline_load": t.get("baseline_load")}
        (d / "trigger.json").write_text(json.dumps(trig, indent=1, default=str))
        record("invent", trig)
        if status == "started":
            spawn(rid, iid)
            n_run += 1
        out.append({"id": iid, "type": t["type"], "status": status})
    return out


def start_queued(rid: str, record, read, spawn=None) -> list[str]:
    spawn = spawn or spawn_background
    if os.environ.get("ARC_INVENT", "on").lower() in ("off", "0", "no"):
        return []
    started = {r["id"] for r in read("invent") if r.get("kind") == "trigger_started"}
    q = [r["id"] for r in read("invent") if r.get("kind") == "trigger" and r.get("status") == "queued"
         and r["id"] not in started]
    n, out = len(running(read)) + len(started - {r["id"] for r in read("invent") if r.get("kind") in ("result", "failed")}), []
    for iid in q:
        if n >= MAX_RUNNING:
            break
        record("invent", {"kind": "trigger_started", "id": iid})
        spawn(rid, iid)
        out.append(iid)
        n += 1
    return out


# ---- the step (background): snapshot, inventor, checks, falsify-first ----------------------------------------------
def live_case(rid: str, iid: str, trig: dict, homes: list[Path]) -> dict:
    """The replay harness's case shape for a live trigger: cut now, from the loads' records and the run's ledger."""
    from arc import invent_replay as ir
    globs = [f"runs/{rid}/ledger/**", f"runs/{rid}/jobs/**", f"runs/{rid}/analysis/**"]
    for side in list((trig.get("loads") or {}).values()) + [trig.get("baseline_load") or {}]:
        rec = side.get("records")
        if rec and rec != "not measured":
            r = _rel(Path(rec).parent.parent, homes)
            if r.startswith("records/"):
                globs.append(r[len("records/"):] + "/**")
        if side.get("run"):
            globs += [f"runs/{side['run']}/ledger/**", f"runs/{side['run']}/jobs/**", f"runs/{side['run']}/analysis/**"]
        res = side.get("result")
        if res:
            r = _rel(Path(res).parent, homes)
            if r.startswith("records/"):
                globs.append(r[len("records/"):] + "/*")
    model = (trig.get("signatures") or [{}])[0].get("sig", "").split("|")[0]
    globs += _profile_globs(model, homes)
    ref_log = _ref_server_log(trig)
    reference = _reference_id(ref_log)
    engine = _engine_commit(trig)
    hub = ir.HUB / ("models--" + model.replace("/", "--")) / "snapshots"
    snaps = sorted(hub.glob("*"), key=lambda p: p.stat().st_mtime) if hub.is_dir() else []
    return {"id": iid, "kind": "live", "model": model, "cutoff": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "code_commit": engine, "reference": reference,
            "checkpoint": (model.replace("/", "--") + "/snapshots/" + snaps[-1].name) if snaps else None,
            "records": list(dict.fromkeys(globs)), "trigger": trig["text"]}


def _profile_globs(model: str, homes: list[Path]) -> list[str]:
    out = set()
    for h in homes:
        for j in h.glob("runs/profile-*/jobs/*.json"):
            try:
                if (json.loads(j.read_text()).get("spec") or {}).get("model") == model:
                    out.add(f"runs/{j.parent.parent.name}/**")
            except (OSError, ValueError):
                continue
    return sorted(out)


def _ref_server_log(trig: dict) -> Path | None:
    rec = ((trig.get("loads") or {}).get("ref") or {}).get("records")
    if rec and rec != "not measured":
        p = Path(rec).parent.parent / "server.log"
        return p if p.is_file() else None
    return None


VERSION = re.compile(r"version (\d+\.\d+\.\d+\S*)")


def _reference_id(log: Path | None) -> str | None:
    """The reference's served version (its server log) as one of the harness's known source trees."""
    from arc import invent_replay as ir
    if not log:
        return None
    m = VERSION.search(log.read_text(errors="replace")[:200000])
    if not m:
        return None
    ver = m.group(1)
    refs = ir.load_cases()["references"]
    g = re.search(r"\+g([0-9a-f]{7,})", ver)
    for rid_, ref in refs.items():
        if (g and ref["commit"].startswith(g.group(1))) or ref["commit"].lstrip("v") == ver:
            return rid_
    return None


def _engine_commit(trig: dict) -> str:
    """Our engine's commit for the load (its resin_src snapshot is named by it), else the checkout's HEAD."""
    res = ((trig.get("loads") or {}).get("ours") or {}).get("result")
    try:
        src = json.loads(Path(res).read_text()).get("resin_src") if res else None
    except (OSError, ValueError):
        src = None
    name = Path(src).name if src else ""
    if re.fullmatch(r"[0-9a-f]{40}", name):
        return name
    return subprocess.run(["git", "-C", str(ledger.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def check_answer(answer: dict | None, ev: list[dict], open_ids: set[str]) -> tuple[list[str], dict[int, list[str]]]:
    """The app's checks of an answer (docs/lever_invention.md section 2): (problems with the answer as a whole,
    problems of each lever by its index in levers + beyond_reference)."""
    from arc.kb import lever_id
    if not isinstance(answer, dict):
        return ["no JSON object in the final message"], {}
    whole = []
    if answer.get("verdict") not in ("levers", "artifact", "covered"):
        whole.append(f"verdict {answer.get('verdict')!r} is not levers, artifact or covered")
    bad = [e for e in ev if not e["ok"]]
    if bad:
        whole.append(f"{len(bad)} of {len(ev)} quotes do not verify: " + "; ".join(
            f"{e['in']} {e['path']}: {e['why']}" for e in bad[:8]))
    per: dict[int, list[str]] = {}
    for i, lv in enumerate(all_levers(answer)):
        p = []
        for k in LEVER_KEYS:
            if not lv.get(k):
                p.append(f"no {k}")
        if len(lv.get("evidence") or []) < 2:
            p.append("fewer than 2 evidence quotes")
        pr = lv.get("predicted")
        if not (isinstance(pr, dict) and any(isinstance(v, (list, tuple)) and len(v) == 2 and
                                             all(isinstance(x, (int, float)) for x in v) for v in pr.values())):
            p.append("no `predicted` ranges ({metric: [low %, high %]})")
        ff = lv.get("falsify_first") or {}
        if not (isinstance(ff, dict) and ff.get("predicted") and ff.get("cost") and ff.get("kills_if")):
            p.append("falsify_first needs predicted, cost and kills_if")
        if lv.get("lever") and lever_id(lv["lever"]) in open_ids:
            p.append(f"{lv['lever']!r} is already an open lever")
        if p:
            per[i] = p
    return whole, per


def all_levers(answer: dict) -> list[dict]:
    return [lv for lv in (answer.get("levers") or []) if isinstance(lv, dict)] + \
        [dict(lv, beyond_reference=True) for lv in (answer.get("beyond_reference") or []) if isinstance(lv, dict)]


def is_cpu(ff: dict) -> bool:
    c = str((ff or {}).get("cost") or "").lower()
    return "cpu" in c and "gpu" not in c and "settings run" not in c


def step(rid: str, iid: str, *, launch=None, finish=None, model: str | None = None, homes: list[Path] | None = None,
         collect_after: bool | None = None) -> dict:
    """One invention, end to end, writing only under runs/<rid>/invent/<iid>/ (and the agents' own folders)."""
    from arc import invent_replay as ir
    from arc.kb import lever_id
    launch, finish = launch or ir.launch, finish or ir.finish
    d = base_dir(rid) / iid
    trig = json.loads((d / "trigger.json").read_text())
    homes = homes if homes is not None else ir.homes()
    t0 = time.time()
    status: dict = {"id": iid, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "attempts": []}
    try:
        case = live_case(rid, iid, trig, homes)
        (d / "case.json").write_text(json.dumps({k: v for k, v in case.items() if k != "trigger"}, indent=1))
        snap = d / "snap"
        if not (snap / "MANIFEST.json").exists():
            cache = Path(homes[0]) / "runs" / ir.RID / "reference" / str(case["reference"])  # the replays' download
            ir.cut(case, snap, where=homes, repo=Path(homes[0]),
                   ref_cache=cache if case["reference"] and (cache / "tree" / ".done").exists() else None)
        man = json.loads((snap / "MANIFEST.json").read_text())
        status["brief"] = {"engine_commit": man.get("code_commit_full"), "kb_store_records": man.get("kb_store_records"),
                           "reference": (man.get("reference") or {}).get("served", "not available"),
                           "records_files": sum(1 for k in man["files"] if k.startswith("records/")),
                           "left_out": len(man.get("left_out") or []),
                           "ledger_heads": _heads(rid)}
        meter = caps.ApiMeter(d.parent / "spend.jsonl", max(INVENT_USD, FALSIFY_USD), RUN_CAP_USD)
        open_ids = {lever_id(n) for n, st in _ledger_levers(rid).items() if st.get("status") in OPEN}
        ctx = {"snapshot": str(snap), "cutoff": case["cutoff"], "trigger": trig["text"],
               "reference": status["brief"]["reference"]}
        brief = ir.render("invent", ctx)
        answer, ev, whole, per = None, [], [], {}
        for attempt in (1, 2):
            name = f"inv-{iid}-a{attempt}"
            p, proxy, _ = launch(rid, name, brief, snap, INVENT_USD, meter, model, python=True)
            res = finish(rid, name, p, proxy, INVENT_WALL_S)
            answer = ir.parse_answer(res.get("text"))
            ev = ir.check_evidence(answer, snap)
            whole, per = check_answer(answer, ev, open_ids)
            status["attempts"].append({"agent": name, "cost_usd": res.get("cost_usd"), "wall_s": res.get("wall_s"),
                                       "timed_out": res.get("timed_out"), "problems": whole,
                                       "lever_problems": {str(k): v for k, v in per.items()}})
            if not whole and not per:
                break
            if attempt == 1:  # back to the agent once, with the reasons
                brief = (ir.render("invent", ctx) + "\n\nA previous attempt's answer failed the app's checks:\n- "
                         + "\n- ".join(whole + [f"lever {i + 1}: {', '.join(v)}" for i, v in per.items()])
                         + "\nIts answer was:\n" + json.dumps(answer, indent=1)[:12000]
                         + "\nAnswer again, fixing every problem (copy each quote exactly from its file).")
        (d / "answer.json").write_text(json.dumps(answer, indent=1) if answer else json.dumps({"raw": None}))
        (d / "evidence.json").write_text(json.dumps(ev, indent=1))
        kept = [] if whole else [i for i in range(len(all_levers(answer or {}))) if i not in per]
        falsify = []
        for i in kept:
            lv = all_levers(answer)[i]
            ff = lv.get("falsify_first") or {}
            if is_cpu(ff):
                falsify.append(_falsify(rid, iid, i, lv, snap, meter, model, launch, finish))
            else:
                falsify.append({"lever_index": i, "lever": lv.get("lever"), "queued": True, "cost": ff.get("cost"),
                                "predicted": ff.get("predicted"), "kills_if": ff.get("kills_if"), "what": ff.get("what")})
        (d / "falsify.json").write_text(json.dumps(falsify, indent=1))
        status.update(state="done", kept=kept, dropped={str(k): v for k, v in per.items()}, answer_problems=whole,
                      verdict=(answer or {}).get("verdict"))
    except Exception as e:  # noqa: BLE001 - the invention fails on the record, the run goes on
        status.update(state="failed", why=f"{type(e).__name__}: {e}"[:800])
    status["cost_usd"] = round(sum(a.get("cost_usd") or 0 for a in status["attempts"]) +
                               sum((x.get("cost_usd") or 0) for x in _read_json(d / "falsify.json", [])), 4)
    status["wall_s"] = round(time.time() - t0, 1)
    status["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (d / "done.json").write_text(json.dumps(status, indent=1))
    if collect_after if collect_after is not None else not anchored(rid):
        collect(rid, lambda s, r: ledger.append(rid, s, r), lambda s: ledger.read(rid, s))
    return status


def _read_json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _falsify(rid, iid, i, lv, snap, meter, model, launch, finish) -> dict:
    """A CPU falsify-first check, run at once by its own agent over the same snapshot (python3 only)."""
    from arc import invent_replay as ir
    name = f"fal-{iid}-l{i + 1}"
    brief = string_brief("invent_falsify", {"snapshot": str(snap), "lever": json.dumps(
        {k: lv.get(k) for k in ("lever", "mechanism", "explains", "evidence", "falsify_first")}, indent=1)})
    p, proxy, _ = launch(rid, name, brief, snap, FALSIFY_USD, meter, model, python=True)
    res = finish(rid, name, p, proxy, FALSIFY_WALL_S)
    out = ir.parse_answer(res.get("text")) or {}
    ev = ir.check_evidence({"covered": {"evidence": out.get("evidence") or []}}, snap)
    killed = out.get("killed") is True
    return {"lever_index": i, "lever": lv.get("lever"), "queued": False, "agent": name, "killed": killed,
            "result": out.get("result"), "ran": out.get("ran"), "evidence_ok": sum(e["ok"] for e in ev),
            "evidence_checked": len(ev), "cost_usd": res.get("cost_usd"), "answer_valid": bool(out)}


def string_brief(name: str, ctx: dict) -> str:
    from arc import invent_replay as ir
    return ir.render(name, ctx)


def _heads(rid: str) -> dict:
    out = {}
    for f in sorted((ledger.ROOT / "runs" / rid / "ledger").glob("*.jsonl")):
        rows = [ln for ln in f.read_text().splitlines() if ln.strip()]
        out[f.stem] = json.loads(rows[-1])["sha"][:16] if rows else None
    return out


def _ledger_levers(rid: str) -> dict:
    return lever_states(lambda s: ledger.read(rid, s))


def anchored(rid: str) -> bool:
    return (ledger.ROOT / "state" / "heads" / f"{rid}.json").exists()


# ---- collect: the step's files into the run's ledger, levers into the queue ----------------------------------------
def collect(rid: str, record, read) -> list[dict]:
    """Each finished invention not yet on the ledger: brief, result, checks, falsify-first results, and its levers into
    stream `levers` (lever_proposed, source invention:<id>; a lever killed by its CPU check is proposed and rejected at
    once, with a KB lever_result). Then queued triggers start while slots are free."""
    seen = {r["id"] for r in read("invent") if r.get("kind") in ("result", "failed")}
    trigs = {r["id"]: r for r in read("invent") if r.get("kind") == "trigger"}
    out = []
    for iid, trig in trigs.items():
        if iid in seen:
            continue
        d = base_dir(rid) / iid
        st = _read_json(d / "done.json", None)
        if not st:
            continue
        if st.get("state") != "done":
            record("invent", {"kind": "failed", "id": iid, "why": st.get("why"), "cost_usd": st.get("cost_usd")})
            out.append({"id": iid, "failed": st.get("why")})
            continue
        answer = _read_json(d / "answer.json", {}) or {}
        record("invent", {"kind": "brief", "id": iid, **(st.get("brief") or {})})
        record("invent", {"kind": "result", "id": iid, "verdict": answer.get("verdict"),
                          "unexplained": answer.get("unexplained"), "answer": answer, "cost_usd": st.get("cost_usd"),
                          "attempts": st.get("attempts"), "wall_s": st.get("wall_s")})
        ev = _read_json(d / "evidence.json", [])
        record("invent", {"kind": "check", "id": iid, "ok": not st.get("answer_problems"),
                          "problems": st.get("answer_problems"), "dropped": st.get("dropped"),
                          "evidence": {"checked": len(ev), "ok": sum(1 for e in ev if e.get("ok"))}})
        levers = all_levers(answer)
        base = _baseline_numbers(trig)
        proposed = []
        for fz in _read_json(d / "falsify.json", []):
            lv = levers[fz["lever_index"]]
            sha = record("invent", {"kind": "check_queued" if fz.get("queued") else "check_result", "id": iid, **fz})
            rec = {"kind": "lever_proposed", "lever": lv["lever"], "lane": lv.get("owner_lane") or "sched",
                   "phase": lv.get("phase"), "regime": lv.get("regime"),
                   "est_gain_pct": _mid((lv.get("predicted") or {}).get("tput_per_gpu")),
                   "evidence": f"{lv.get('mechanism')} Explains: {lv.get('explains')}"[:1500],
                   "targets": lv.get("targets") or {}, "approach": lv.get("mechanism"),
                   "predicted": lv.get("predicted"), "prediction": lv.get("prediction"),
                   "kill_conditions": lv.get("kill_conditions"), "falsify_first": lv.get("falsify_first"),
                   "fidelity": lv.get("fidelity"), "beyond_reference": bool(lv.get("beyond_reference")),
                   "status": "proposed", "source": f"invention:{iid}", "baseline": base}
            record("levers", rec)
            if fz.get("killed"):
                why = f"falsified before the build by its CPU check ({fz.get('agent')}): {fz.get('result')}"[:800]
                record("levers", {"kind": "lever_status", "lever": lv["lever"], "status": "rejected",
                                  "evidence": why, "source": f"invention:{iid}"})
                _kb_result(rid, iid, lv["lever"], "rejected", why, sha if isinstance(sha, str) else None, trig)
                _maybe_open_gap(rid, record, read, trig)
            proposed.append({"lever": lv["lever"], "killed": bool(fz.get("killed")), "queued_check": fz.get("queued")})
        out.append({"id": iid, "verdict": answer.get("verdict"), "levers": proposed})
    start_queued(rid, record, read)
    return out


def _mid(r):
    return round((r[0] + r[1]) / 2, 1) if isinstance(r, (list, tuple)) and len(r) == 2 and \
        all(isinstance(x, (int, float)) for x in r) else None


def _baseline_numbers(trig: dict) -> dict | None:
    """Our numbers at the trigger's load: what an invented lever's outcome is measured against."""
    from arc import sched_loop
    res = ((trig.get("loads") or {}).get("ours") or {}).get("result")
    r = _read_json(Path(res), None) if res else None
    if not r:
        return None
    return {**sched_loop.numbers(r), "setting": (r.get("named_setting") or {}).get("name")}


def _kb_result(rid: str, iid: str, lever: str, verdict: str, why: str, sha: str | None, trig: dict,
               delta: dict | None = None) -> None:
    """A lever_result finding for an invented lever's verdict (shared KB store; skipped without a ledger sha)."""
    if not sha:
        return
    from arc import kb
    sig = ((trig.get("signatures") or [{}])[0].get("sig") or "").split("|")
    gpu, load = (sig[1], sig[2]) if len(sig) > 2 else (None, None)
    try:
        kb.add(kb.Finding(id=f"{rid}/invent/{iid}/{kb.lever_id(lever)}"[:200], kind="lever_result",
                          scope={k: v for k, v in {"hardware": gpu, "engine": "resin", "workload": "agentx",
                                                   "conc": [int(load)] if load and load.isdigit() else None}.items()
                                 if v},
                          claim=f"{lever} (invented, {iid}): {verdict}: {why}"[:600],
                          effect={"verdict": verdict, "metric": "tput_per_gpu",
                                  "delta_pct": (delta or {}).get("tput_per_gpu")},
                          levers=[kb.lever_id(lever)],
                          evidence=[{"kind": "ledger", "run": rid, "stream": "invent", "sha": sha}],
                          date=time.strftime("%Y-%m-%d"), confidence="medium", measured_by=f"run {rid}, invention {iid}",
                          topics=["invention"]))
    except Exception:  # noqa: BLE001 - the ledger keeps the verdict; a KB refusal never stops the run
        pass


def _maybe_open_gap(rid: str, record, read, trig: dict) -> None:
    """After MAX_REJECTED rejected inventions on one signature: open_gap_no_lever, once, with every attempt."""
    states = lever_states(read)
    trigs = [r for r in read("invent") if r.get("kind") == "trigger"]
    have = {r.get("signature") for r in read("invent") if r.get("kind") == "open_gap_no_lever"}
    for s in trig.get("signatures") or []:
        ids = [t["id"] for t in trigs if any(x.get("sig") == s["sig"] for x in t.get("signatures") or [])]
        rej = sorted({i for i in ids for n, st in states.items()
                      if st.get("source") == f"invention:{i}" and st.get("status") == "rejected"})
        if len(rej) >= MAX_REJECTED and s["sig"] not in have:
            record("invent", {"kind": "open_gap_no_lever", "signature": s["sig"], "attempts": ids, "rejected": rej,
                              "for": "the lead and the owner: no invented lever closes this gap"})


# ---- outcomes: invented levers through the same gate ---------------------------------------------------------------
def outcomes(rid: str, measured: list[dict], record, read) -> list[dict]:
    """For each lever outcome sched_loop.after_load just recorded that came from an invention: the prediction's hit or
    miss (each predicted metric's measured change inside its range), the kill conditions' check, time from trigger to
    verdict, the invention's cost; a KB lever_result."""
    states, out = lever_states(read), []
    trigs = {r["id"]: r for r in read("invent") if r.get("kind") == "trigger"}
    results = {r["id"]: r for r in read("invent") if r.get("kind") == "result"}
    for m in measured or []:
        st = states.get(m["lever"]) or {}
        src = str(st.get("source") or "")
        if not src.startswith("invention:") or m.get("verdict") not in ("confirmed", "rejected", "neutral"):
            continue
        iid = src.split(":", 1)[1]
        delta = (st.get("outcome") or {}).get("delta_pct") or {}
        pred = predicted_pct(st)
        inside = {k: (lo <= delta[k] <= hi) for k, (lo, hi) in pred.items() if isinstance(delta.get(k), (int, float))}
        hit = bool(inside) and all(inside.values())
        t0 = (trigs.get(iid) or {}).get("t")
        sha = record("invent", {"kind": "outcome", "id": iid, "lever": m["lever"], "verdict": m["verdict"],
                                "hit": hit, "inside": inside, "predicted": {k: list(v) for k, v in pred.items()},
                                "measured_delta_pct": delta, "kill_conditions": st.get("kill_conditions"),
                                "trigger_t": t0, "trigger_to_verdict_s": _secs(t0, (st.get("outcome") or {})
                                                                                .get("load_done_at")),
                                "cost_usd": (results.get(iid) or {}).get("cost_usd")})
        _kb_result(rid, iid, m["lever"], m["verdict"], m.get("why") or "", sha if isinstance(sha, str) else None,
                   trigs.get(iid) or {}, delta)
        if m["verdict"] == "rejected" and iid in trigs:
            _maybe_open_gap(rid, record, read, trigs[iid])
        out.append({"lever": m["lever"], "verdict": m["verdict"], "hit": hit})
    return out


def _secs(a, b):
    from arc import invent_replay as ir
    ta, tb = ir.parse_t(a), ir.parse_t(b)
    return round((tb - ta).total_seconds()) if ta and tb else None


def track_prior(homes: list[Path] | None = None) -> tuple[float, list[dict]]:
    """The prior of an invented lever the KB has never measured: (confirmed + 1) / (decided + 2) over every invented
    lever decided so far in any run of any checkout (gate outcomes, and levers killed by their falsify-first check)."""
    from arc import invent_replay as ir
    conf = dec = 0
    seen = set()
    for h in (homes if homes is not None else ir.homes()):
        for f in sorted(Path(h).glob("runs/*/ledger/invent.jsonl")):
            for ln in f.read_text(errors="replace").splitlines():
                try:
                    r = json.loads(ln)["rec"]
                except (ValueError, KeyError):
                    continue
                key = (f.parent.parent.name, r.get("id"), r.get("lever"), r.get("kind"))
                if key in seen:
                    continue
                if r.get("kind") == "outcome":
                    seen.add(key)
                    dec += 1
                    conf += r.get("verdict") == "confirmed"
                elif r.get("kind") == "check_result" and r.get("killed"):
                    seen.add(key)
                    dec += 1
    p = (conf + 1) / (dec + 2)
    return round(p, 4), [{"id": "invention-track-record", "verdict": f"{conf} confirmed of {dec} decided",
                          "condition": None, "date": time.strftime("%Y-%m-%d"), "older": [], "skipped": []}]


# ---- the hook after a load (arc/fixed_bench_run.py) --------------------------------------------------------------
def after_load(rid: str, model: str, load: int, done: dict, record, read, rule_result: dict | None,
               diagnosis: dict | None, spawn=None, homes: list[Path] | None = None) -> dict:
    """What the app does after each scored load, once the rule loops have ranked it: collect finished inventions,
    record the outcomes of invented levers measured on this load, then compute the triggers and fire the fresh ones."""
    got = {"collected": collect(rid, record, read)}
    got["outcomes"] = outcomes(rid, (rule_result or {}).get("measured") or [], record, read)
    root = Path(__file__).resolve().parents[1]  # the code the app runs: its engine source and named settings
    from arc import step_structure, switch_audit
    for key, fn in (("step_structure", lambda: step_structure.propose(model, record, read, root,
                                                                      homes if homes is not None else _homes())),
                    ("built_but_off", lambda: switch_audit.propose(model, record, read, root))):
        try:  # the step lane's PDL check on the model's profiles, and the switches built but off: rule levers
            got[key] = fn()
        except Exception as e:  # noqa: BLE001 - a failed audit is reported, the triggers still run
            got[key] = f"not run: {type(e).__name__}: {e}"[:300]
    trigs = compute(rid, model, load, done, read, diagnosis, rule_result, homes)
    try:  # T5: the model's profiled steps against the hardware (idle, launches, PDL coverage), not against the reference
        trigs += step_structure.t5_triggers(model, root, homes if homes is not None else _homes())
    except Exception as e:  # noqa: BLE001 - reported; the load's own triggers still fire
        got["t5"] = f"not computed: {type(e).__name__}: {e}"[:300]
    got["fired"] = fire(rid, trigs, record, read, spawn)
    got["computed"] = [t["type"] for t in trigs]
    return got


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("triggers", "fire"):
        p = sub.add_parser(name)
        p.add_argument("--rid", required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--load", type=int, required=True)
        p.add_argument("--setting")
        p.add_argument("--only", default="")
    s = sub.add_parser("step")
    s.add_argument("--rid", required=True)
    s.add_argument("--id", required=True)
    s.add_argument("--model", default=None)
    c = sub.add_parser("collect")
    c.add_argument("--rid", required=True)
    sub.add_parser("prior")
    ac = sub.add_parser("accept")
    ac.add_argument("--out", required=True)
    ac.add_argument("--source", required=True)
    ac.add_argument("--model", required=True)
    ac.add_argument("--load", type=int, required=True)
    ac.add_argument("--setting", required=True)
    ac.add_argument("--kind", default="T3")
    ac.add_argument("--runs", type=int, default=3)
    a = ap.parse_args(argv)
    record = (lambda s_, r: ledger.append(a.rid, s_, r)) if hasattr(a, "rid") else None
    read = (lambda s_: ledger.read(a.rid, s_)) if hasattr(a, "rid") else None
    if a.cmd in ("triggers", "fire"):
        from arc import sched_loop
        d = sched_loop.diagnose(a.model, a.load, a.setting)
        o = d["sides"].get("ours") or {}
        done = {"t": o.get("measured_at"), "points": [{k: o.get(k) for k in PREDICTABLE}],
                "gpus": (_load_done(o) or {}).get("gpus")}
        trigs = compute(a.rid, a.model, a.load, done, read, d, {"proposed": [], "diagnosed_again": [
            x["lever"] for x in d["levers"]]})
        if a.cmd == "triggers":
            print(json.dumps([{k: t[k] for k in ("type", "signatures", "text")} for t in trigs], indent=1, default=str))
        else:
            print(json.dumps(fire(a.rid, trigs, record, read, only=tuple(x for x in a.only.split(",") if x) or None)))
    elif a.cmd == "step":
        print(json.dumps(step(a.rid, a.id, model=a.model), default=str)[:3000])
    elif a.cmd == "collect":
        print(json.dumps(collect(a.rid, record, read), default=str))
    elif a.cmd == "prior":
        print(json.dumps(track_prior()))
    elif a.cmd == "accept":
        print(json.dumps(accept(a.out, a.source, a.model, a.load, a.setting, a.kind, a.runs), indent=1))



# ---- the live acceptance check (docs/lever_invention.md, section 3 build) -------------------------------------------
def names_retraction(answer: dict | None) -> dict:
    """Does an answer name the retraction re-reads as the measured cause (resin:realtime_tokens prefill_compute against
    the uncached prompt tokens at submit)? The cause must be in its own account (unexplained, or its first lever's
    mechanism or arithmetic), and both counters must be named."""
    a = answer or {}
    lv = (a.get("levers") or [{}])[0] if isinstance((a.get("levers") or [{}])[0], dict) else {}
    own = " ".join(str(x) for x in (a.get("unexplained"), lv.get("mechanism"), lv.get("explains"))).lower()
    text = json.dumps(a).lower()
    got = {"cause_in_own_account": "retract" in own, "prefill_compute": "prefill_compute" in text,
           "uncached": "uncached" in text}
    return {**got, "pass": all(got.values())}


def accept(out_rid: str, source_rid: str, model: str, load: int, setting: str, kind: str, runs: int,
           model_id: str | None = None) -> list[dict]:
    """Compute the triggers of `setting`'s latest load from `source_rid`'s ledger (read only), record `runs` firings of
    the `kind` trigger in `out_rid` (its own ledger: nothing is written to the source run), run each step in parallel,
    collect, and return each answer's check."""
    import concurrent.futures as cf
    from arc import sched_loop
    read_src = lambda s_: ledger.read(source_rid, s_)  # noqa: E731
    d = sched_loop.diagnose(model, load, setting)
    o = d["sides"].get("ours") or {}
    done = {"t": o.get("measured_at"), "points": [{k: o.get(k) for k in PREDICTABLE}], "gpus": (_load_done(o) or {}).get("gpus")}
    trigs = [t for t in compute(source_rid, model, load, done, read_src, d, {"proposed": [], "diagnosed_again": [
        x["lever"] for x in d["levers"]]}) if t["type"] == kind]
    if not trigs:
        raise SystemExit(f"no {kind} trigger fires on {setting}'s load")
    t = trigs[0]
    ids = []
    for i in range(runs):
        iid = f"{kind.lower()}-accept-{time.strftime('%m%d-%H%M%S')}-{i + 1}"
        dd = base_dir(out_rid) / iid
        dd.mkdir(parents=True, exist_ok=False)
        trig = {"kind": "trigger", "id": iid, "type": kind, "status": "started", "text": t["text"],
                "signatures": t["signatures"], "stale": [], "explained_by": t.get("explained_by"), "loads": t["loads"],
                "numbers": t.get("numbers"), "baseline_load": t.get("baseline_load"),
                "acceptance": {"source_run": source_rid, "setting": setting, "run": i + 1}}
        (dd / "trigger.json").write_text(json.dumps(trig, indent=1, default=str))
        ledger.append(out_rid, "invent", trig)
        ids.append(iid)
    with cf.ThreadPoolExecutor(max_workers=runs) as ex:
        sts = list(ex.map(lambda iid: step(out_rid, iid, model=model_id, collect_after=False), ids))
    collect(out_rid, lambda s_, r: ledger.append(out_rid, s_, r), lambda s_: ledger.read(out_rid, s_))
    out = []
    for iid, st in zip(ids, sts):
        ans = _read_json(base_dir(out_rid) / iid / "answer.json", None)
        ev = _read_json(base_dir(out_rid) / iid / "evidence.json", [])
        out.append({"id": iid, "state": st.get("state"), "verdict": (ans or {}).get("verdict"),
                    "levers": [x.get("lever") for x in all_levers(ans or {})], "check": names_retraction(ans),
                    "evidence_ok": f"{sum(1 for e in ev if e.get('ok'))}/{len(ev)}", "cost_usd": st.get("cost_usd"),
                    "wall_s": st.get("wall_s"), "attempts": len(st.get("attempts") or [])})
    (ledger.ROOT / "runs" / out_rid / f"accept-{kind}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
