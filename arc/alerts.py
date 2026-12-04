"""Alert rules and notifications (lane U's IA, docs/app_ia.md sections 6 and 9; the lead, 2026-12-04).

    python -m arc.alerts evaluate [--every SECONDS]     # one pass (or a loop): every rule, state changes, deliveries

Rules are evaluated from the records the app already has; nothing here measures. Each rule watches a scope (a model by
its slug, a run by its id, or everything) and gives, per subject, firing or not:
  latency_p95       the launch endpoint's p95 of a metered latency (total_s; first_byte_s; per_token_s) over the last
                    window, above `target` seconds (the gateway's records, arc/live/traffic.py)
  error_rate        the share of requests answered 4xx/5xx over the window, above `target` (default 0.05)
  cost_per_1m       the bill's cost per 1M metered tokens over the window's hours, above `target` USD
  traffic_shift     the line's latest traffic check is a shift (arc/live/traffic.py)
  sweep_point_lost  a load of the deployed setting where our latest valid tok/s/GPU is below the reference's
  gate_failed       a named setting of the model whose gate failed (infra/launcher/<model>.json)
  proposal_waiting  a run's proposal awaiting review (steering status proposed)
  run_halted        a run that failed, ran out of budget or time, was refused, or whose orchestrator died without a
                    terminal record
  run_stalled       a running run whose ledger has had no record for `target` minutes (default 60)
  lease_stuck       a GPU lease want waiting more than `target` minutes (default 120)
  unleased_gpu      a GPU container on Modal that no live lease covers (the GPU-fleet audit, arc/gpu_fleet.py)
  gpu_over_cap      Modal's GPU containers above the operator's cap (the same audit, every pass)
  crash_loop        a leased GPU app whose containers keep failing at startup, stopped (arc/gpu_fleet.py)
  slo_burn          an endpoint SLO burning its 30-day error budget fast (arc/endpoint_ops.py: 1 h >= 14.4, 6 h >= 6)
  quality_open      an open correctness finding on a launch line (its stream `alerts`, kind quality_alert, per scope
                    such as release:<version>): firing from the first record until one of its scope says resolved
                    (level resolved or closed, or kind quality_resolved); the newest record's title is the summary
A rule with a target the owner must choose (latency, cost) is inactive until one is set. State per (rule, subject) is
ok until it fires; firing -> resolved when it clears. Only changes are recorded: run `app-alerts`, stream `alerts`
(kind alert_state), with the value, the target and the evidence; rules (kind rule) in stream `rules`.

Notifications: subscriptions (stream `notifications`, kind subscription) name a channel and the alert kinds they want.
Every state change goes to each matching subscription as an HTTP POST, signed: X-Arc-Timestamp and
X-Arc-Signature = "sha256=" + HMAC-SHA256(secret, timestamp + "." + body). Formats: `webhook` (the event as JSON),
`slack` (a Slack incoming-webhook body: {"text": ...}), `email` ({"to", "subject", "text"} for an email-relay webhook).
A subscription's secret is shown once and kept in state/alert_secrets.json (mode 600); the ledger holds its sha256
prefix only. No endpoint is configured here: which ones exist is the owner's call. Each attempt (up to 3) is a record
in stream `deliveries`.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import time
import urllib.request
from pathlib import Path

from arc import canonical, ledger

RUN = "app-alerts"
KINDS = {
    "latency_p95": {"scope": "model", "target": None, "unit": "s", "window_min": 60, "param": {"metric": "total_s"}},
    "error_rate": {"scope": "model", "target": 0.05, "unit": "share", "window_min": 60, "param": {"min_requests": 20}},
    "cost_per_1m": {"scope": "model", "target": None, "unit": "USD per 1M tokens", "window_min": 24 * 60, "param": {}},
    "traffic_shift": {"scope": "model", "target": None, "unit": None, "window_min": None, "param": {}},
    "sweep_point_lost": {"scope": "model", "target": None, "unit": "tok/s/GPU", "window_min": None, "param": {}},
    "gate_failed": {"scope": "model", "target": None, "unit": None, "window_min": None, "param": {}},
    "proposal_waiting": {"scope": "run", "target": None, "unit": None, "window_min": None, "param": {}},
    "run_halted": {"scope": "run", "target": None, "unit": None, "window_min": None, "param": {}},
    "run_stalled": {"scope": "run", "target": 60.0, "unit": "minutes", "window_min": None, "param": {}},
    "lease_stuck": {"scope": "global", "target": 120.0, "unit": "minutes", "window_min": None, "param": {}},
    "unleased_gpu": {"scope": "global", "target": None, "unit": "GPU apps", "window_min": None, "param": {}},
    "gpu_over_cap": {"scope": "global", "target": None, "unit": "GPUs", "window_min": None, "param": {}},
    "slo_burn": {"scope": "global", "target": None, "unit": "burn rate", "window_min": None, "param": {}},
    "quality_open": {"scope": "global", "target": None, "unit": None, "window_min": None, "param": {}},
    "crash_loop": {"scope": "global", "target": None, "unit": "apps", "window_min": None, "param": {}},
}
NEEDS_TARGET = {"latency_p95", "cost_per_1m"}
CHANNELS = ("webhook", "slack", "email")
TIMEOUT_S, ATTEMPTS = 10.0, 3


class Invalid(ValueError):
    pass


def _read(stream: str) -> list[dict]:
    return ledger.read(RUN, stream)


def _record(stream: str, rec: dict) -> str:
    return ledger.append(RUN, stream, rec)


# ---- rules -------------------------------------------------------------------------------------------------------
def rules(read=_read) -> list[dict]:
    """Every rule in force: the built-in ones (one per kind, scope everything) unless a rule of the same id replaced
    them, then the owner's own; each with `active` and why not."""
    by: dict[str, dict] = {}
    for k, d in KINDS.items():
        by[f"default-{k}"] = {"id": f"default-{k}", "alert": k, "scope": {}, "target": d["target"],
                              "window_min": d["window_min"], "param": dict(d["param"]), "enabled": True,
                              "by": "built-in"}
    for r in read("rules"):
        if r.get("kind") == "rule" and r.get("id"):
            by[r["id"]] = {**by.get(r["id"], {}), **{k: v for k, v in r.items() if k not in ("kind",)}}
    out = []
    for r in by.values():
        why = None
        if not r.get("enabled", True):
            why = "disabled"
        elif r["alert"] in NEEDS_TARGET and r.get("target") is None:
            why = "no target set (the owner's call)"
        out.append({**r, "active": why is None, "inactive_because": why})
    return out


def set_rule(body: dict, record=_record) -> dict:
    """Create or replace a rule (POST /app/alerts): {alert, scope {model|run}, target, window_min, param, enabled, id}."""
    k = body.get("alert")
    if k not in KINDS:
        raise Invalid(f"alert must be one of {sorted(KINDS)}")
    scope = body.get("scope") or {}
    if set(scope) - {"model", "run"} or any(not isinstance(v, str) for v in scope.values()):
        raise Invalid("scope: {} for everything, or {\"model\": slug} / {\"run\": id}")
    t = body.get("target")
    if t is not None and (not isinstance(t, (int, float)) or isinstance(t, bool) or t < 0):
        raise Invalid("target: a non-negative number, or null")
    w = body.get("window_min", KINDS[k]["window_min"])
    if w is not None and (not isinstance(w, (int, float)) or w <= 0):
        raise Invalid("window_min: a positive number of minutes")
    rid = str(body.get("id") or f"{k}-{hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()[:8]}")
    rec = {"kind": "rule", "id": rid, "alert": k, "scope": scope, "target": t, "window_min": w,
           "param": {**KINDS[k]["param"], **(body.get("param") or {})}, "enabled": bool(body.get("enabled", True)),
           "by": body.get("by"), "why": str(body.get("why") or "")[:500]}
    record("rules", rec)
    return rec


# ---- what each rule sees -------------------------------------------------------------------------------------------
def _models(scope: dict) -> list[tuple[str, str]]:
    from arc import model_results
    items = list(model_results.MODELS.items())
    return [(s, m) for s, (m, _r) in items if not scope.get("model") or scope["model"] == s]


def _window(reqs: list[dict], minutes: float, now: float) -> list[dict]:
    return [q for q in reqs if q["end"] >= now - minutes * 60]


def _p(xs: list[float], q: float) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def observe(rule: dict, now: float | None = None) -> list[dict]:
    """[{subject, firing, value, target, summary, evidence}] for one active rule."""
    now = now or time.time()
    k, scope, t = rule["alert"], rule.get("scope") or {}, rule.get("target")
    out = []
    if KINDS[k]["scope"] == "model":
        from arc.live import traffic
        for slug, model in _models(scope):
            lines = traffic.lines_for(model)
            if k in ("latency_p95", "error_rate", "cost_per_1m", "traffic_shift"):
                for line in lines:
                    out += _model_line(k, rule, slug, line, now)
            elif k == "sweep_point_lost":
                out += _sweep_lost(slug, model, lines)
            elif k == "gate_failed":
                out += _gates_failed(slug, model)
    elif KINDS[k]["scope"] == "run":
        out += _runs(k, rule, now)
    elif k in ("unleased_gpu", "gpu_over_cap", "crash_loop"):
        out += _fleet(k)
    elif k == "slo_burn":
        out += _slo_burn()
    elif k == "quality_open":
        out += _quality_open()
    else:
        out += _leases(rule, now)
    for o in out:
        o.setdefault("target", t)
    return out


CLOSING_LEVELS = ("resolved", "closed")


def _quality_open() -> list[dict]:
    """Every launch line's correctness findings (runs/launch-*/ledger/alerts.jsonl, kind quality_alert), one subject per
    line and scope: firing from its first record until one says resolved; the newest record's words and every record of
    the scope as evidence (the lead, Dec 4: an open finding on the serving release read "Nothing firing")."""
    out = []
    for d in sorted((ledger.ROOT / "runs").glob("launch-*/ledger/alerts.jsonl")):
        line = d.parent.parent.name
        by: dict[str, list] = {}
        for i, r in enumerate(ledger.read(line, "alerts"), 1):
            if r.get("kind") in ("quality_alert", "quality_resolved") and r.get("scope"):
                by.setdefault(r["scope"], []).append((i, r))
        for scope, recs in by.items():
            first, last = recs[0][1], recs[-1][1]
            closed = last.get("kind") == "quality_resolved" or str(last.get("level") or "").lower() in CLOSING_LEVELS
            out.append({"subject": f"{line}:{scope}", "firing": not closed, "value": len(recs),
                        "summary": f"{last.get('title') or 'correctness finding'} (open since {first.get('t')}; "
                                   f"{len(recs)} record{'s' if len(recs) != 1 else ''})",
                        "evidence": [{"kind": "ledger", "run": line, "stream": "alerts", "record": i, "t": r.get("t"),
                                      "title": r.get("title")} for i, r in recs]})
    return out


def _model_line(k: str, rule: dict, slug: str, line: str, now: float) -> list[dict]:
    from arc.live import traffic
    ev = [{"kind": "artifact", "path": f"runs/{line}/usage"}]
    if k == "traffic_shift":
        last = next((r for r in reversed(ledger.read(line, traffic.STREAM))
                     if r.get("kind") in ("traffic_shift", "traffic_checked")), None)
        if not last:
            return []
        return [{"subject": f"{slug}:{line}", "firing": last["kind"] == "traffic_shift", "value": last["kind"],
                 "summary": last.get("summary"), "evidence": [{"kind": "ledger", "run": line, "stream": traffic.STREAM,
                                                              "t": last.get("t")}]}]
    reqs, _bad = traffic.requests(traffic.load_records(line))
    win = _window(reqs, rule.get("window_min") or 60, now)
    if k == "latency_p95":
        metric = (rule.get("param") or {}).get("metric", "total_s")
        vals = [q["end"] - q["start"] if metric == "total_s" else q.get(metric) for q in win if q["ok"]]
        v = _p(vals, 0.95)
        if v is None:
            return []
        return [{"subject": f"{slug}:{line}", "firing": v > rule["target"], "value": round(v, 4),
                 "summary": f"p95 {metric} {v:.3f} s over {len(vals)} requests in {rule.get('window_min')} min "
                            f"(target {rule['target']} s)", "evidence": ev}]
    if k == "error_rate":
        n = len(win)
        if n < int((rule.get("param") or {}).get("min_requests", 20)):
            return []  # too few requests to say: the state stays as it was
        e = sum(1 for q in win if q["status"] >= 400)
        return [{"subject": f"{slug}:{line}", "firing": e / n > rule["target"], "value": round(e / n, 4),
                 "summary": f"{e} of {n} requests answered 4xx/5xx in {rule.get('window_min')} min "
                            f"(target {rule['target']:.0%})", "evidence": ev}]
    if k == "cost_per_1m":
        c = traffic.bill_cost(win)
        v = c.get("usd_per_1m_tokens")
        if v is None:
            return []
        return [{"subject": f"{slug}:{line}", "firing": v > rule["target"], "value": v,
                 "summary": f"{v} USD per 1M tokens over {c['hours_with_traffic']} billed hours with traffic "
                            f"(target {rule['target']})", "evidence": ev + [{"kind": "artifact",
                                                                              "path": "state/billing_cache.json"}]}]
    return []


def _fixed_runs(model: str) -> list[str]:
    out = []
    for f in sorted((ledger.ROOT / "runs").glob("fixedbench-*/spec.json")):
        try:
            if json.loads(f.read_text()).get("model") == model:
                out.append(f.parent.name)
        except (OSError, ValueError):
            continue
    return out


def _sweep_lost(slug: str, model: str, lines: list[str]) -> list[dict]:
    from arc import sweep
    from arc.live import traffic
    settings = {(traffic.deployed(x) or {}).get("setting") for x in lines} - {None}
    out = []
    for rid in _fixed_runs(model):
        st = sweep.loads_state(lambda s, _r=rid: ledger.read(_r, s), [])
        for (eng, setting, c), v in sorted(st.items(), key=lambda kv: (str(kv[0][1]), kv[0][2])):
            if eng != "resin" or setting not in settings or v.get("status") != "recorded" or not v.get("valid"):
                continue
            ref = st.get(("vllm", None, c)) or {}
            if ref.get("status") != "recorded" or not ref.get("valid"):
                continue
            a, b = (v.get("point") or {}).get("tput_per_gpu"), (ref.get("point") or {}).get("tput_per_gpu")
            if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
                continue
            out.append({"subject": f"{slug}:{setting}@{c}", "firing": a < b, "value": round(a / b, 4),
                        "target": 1.0, "summary": f"{setting} at {c} users: {a:,.1f} against the reference's {b:,.1f} "
                                                  f"tok/s/GPU ({a / b:.3f}x)",
                        "evidence": [{"kind": "ledger", "run": rid, "stream": "benchmark", "t": v.get("t")},
                                     {"kind": "ledger", "run": rid, "stream": "benchmark", "t": ref.get("t")}]})
    return out


def _gates_failed(slug: str, model: str) -> list[dict]:
    out = []
    for f in sorted((Path(__file__).resolve().parents[1] / "infra" / "launcher").glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("model") != model:
            continue
        for name, s in (d.get("settings") or {}).items():
            if isinstance(s, dict) and s.get("gate"):
                out.append({"subject": f"{slug}:{name}", "firing": s["gate"] == "failed", "value": s["gate"],
                            "summary": f"setting {name}: gate {s['gate']}",
                            "evidence": [{"kind": "code", "path": f"infra/launcher/{f.name}"}]})
    return out


def _runs(k: str, rule: dict, now: float) -> list[dict]:
    from arc import runs, steering
    ids = runs.list_ids()
    if (rule.get("scope") or {}).get("run"):
        ids = [x for x in ids if x == rule["scope"]["run"]]
    out = []
    for rid in ids:
        try:
            ctl = ledger.read(rid, "control")
        except Exception:  # noqa: BLE001 - an unreadable run is the audit's, not this rule's
            continue
        alive = runs.pid_alive(runs.orchestrator_pid(rid))
        kinds = [r.get("kind") for r in ctl]
        last_start = max([i for i, x in enumerate(kinds) if x == "orchestrator_start"] or [-1])
        after = kinds[last_start + 1:]
        if k == "proposal_waiting":
            try:
                props = steering.view(rid, 0.0)["proposals"]
            except Exception:  # noqa: BLE001
                continue
            for p in props:
                out.append({"subject": f"{rid}:{p['id']}", "firing": p.get("status") == "proposed",
                            "value": p.get("status"), "summary": f"run {rid}: proposal {p['id']} is {p.get('status')}",
                            "evidence": [{"kind": "ledger", "run": rid, "stream": "proposals"}]})
        elif k == "run_halted":
            if last_start < 0:
                continue
            term = next((x for x in ("run_failed", "run_budget", "run_timeline", "run_refused") if x in after), None)
            died = not alive and not any(x in after for x in ("run_done", "run_stopped", "run_failed", "run_budget",
                                                               "run_timeline", "run_refused"))
            why = term or ("the orchestrator ended without a terminal record" if died else None)
            out.append({"subject": rid, "firing": bool(why), "value": why or "running or ended normally",
                        "summary": f"run {rid}: {why or 'not halted'}",
                        "evidence": [{"kind": "ledger", "run": rid, "stream": "control"}]})
        elif k == "run_stalled":
            if not alive:
                continue
            newest = 0.0
            d = ledger.ROOT / "runs" / rid / "ledger"
            for f in d.glob("*.jsonl"):
                newest = max(newest, f.stat().st_mtime)
            mins = (now - newest) / 60 if newest else None
            if mins is None:
                continue
            out.append({"subject": rid, "firing": mins > (rule.get("target") or 60), "value": round(mins, 1),
                        "summary": f"run {rid}: no ledger record for {mins:.0f} minutes",
                        "evidence": [{"kind": "artifact", "path": f"runs/{rid}/ledger"}]})
    return out


def _leases(rule: dict, now: float, wants=None) -> list[dict]:
    from arc import gpu_lease
    out = []
    for w in (wants if wants is not None else gpu_lease.wants()):
        t = w.get("t")
        start = t if isinstance(t, (int, float)) else _epoch(t)
        if not start:
            continue
        mins = (now - start) / 60
        out.append({"subject": f"lease:{w.get('id')}", "firing": mins > (rule.get("target") or 120),
                    "value": round(mins, 1), "summary": f"{w.get('label')} has waited {mins:.0f} minutes for "
                                                        f"{w.get('gpus')} GPU(s)",
                    "evidence": [{"kind": "artifact", "path": "state/gpu_leases.jsonl"}]})
    return out


def _fleet(k: str, latest=None) -> list[dict]:
    """The GPU-fleet audit's latest pass (arc/gpu_fleet.py): unleased_gpu fires while a GPU app runs with no live
    lease; gpu_over_cap while Modal's GPU containers exceed the operator's cap."""
    from arc import gpu_fleet
    p = (latest or gpu_fleet.latest_pass)()
    if not p:
        return []
    ev = [{"kind": "ledger", "run": gpu_fleet.RUN, "stream": gpu_fleet.STREAM}]
    if k == "crash_loop":
        loops = [f"{c['app']} ({c['why']}; last error: {c.get('last_error') or 'none in its log'})"
                 for c in p.get("crash_loops") or []]
        return [{"subject": "fleet", "firing": bool(loops), "value": len(loops), "evidence": ev,
                 "summary": ("GPU apps in a crash loop, stopped: " + "; ".join(loops)) if loops else
                            "no GPU app in a crash loop"}]
    if k == "unleased_gpu":
        apps = [f"{u['app']} ({u['gpus']} GPU, {u['action']})" for u in p.get("unleased") or []]
        return [{"subject": "fleet", "firing": bool(apps), "value": len(apps), "evidence": ev,
                 "summary": ("GPU containers with no live lease: " + "; ".join(apps)) if apps else
                            "every GPU container on Modal has a live lease"}]
    return [{"subject": "fleet", "firing": bool(p.get("over_cap")), "value": p.get("gpus_in_use"), "target": p.get("cap"),
             "evidence": ev, "summary": f"{p.get('gpus_in_use')} GPUs in use on Modal against the cap of {p.get('cap')}"}]


def _slo_burn(latest=None) -> list[dict]:
    """The endpoint's latest SLO pass (arc/endpoint_ops.py): per SLO, firing while a burn rate is at or above its
    window's (1 h >= 14.4, 6 h >= 6: Google SRE's multiwindow rule)."""
    from arc import endpoint_ops
    p = (latest or endpoint_ops.latest_slo)()
    if not p:
        return []
    out = []
    for name, o in (p.get("slos") or {}).items():
        rates = {w: (o.get(w) or {}).get("burn_rate") for w in endpoint_ops.BURN_WINDOWS}
        out.append({"subject": f"slo:{name}", "firing": bool(o.get("firing")), "value": rates,
                    "summary": f"{name}: burn rates {rates}, error budget left {(o.get('budget') or {}).get('left_share')}",
                    "evidence": [{"kind": "ledger", "run": endpoint_ops.RUN, "stream": endpoint_ops.STREAM}]})
    return out


def _epoch(t) -> float | None:
    if not isinstance(t, str):
        return None
    from datetime import datetime
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(t[:24], fmt).timestamp()
        except ValueError:
            continue
    return None


# ---- state and history ---------------------------------------------------------------------------------------------
def states(read=_read) -> dict[tuple, dict]:
    """The latest recorded state per (rule, subject)."""
    out: dict[tuple, dict] = {}
    for r in read("alerts"):
        if r.get("kind") == "alert_state":
            out[(r["rule"], r["subject"])] = r
    return out


def evaluate(now: float | None = None, record=_record, read=_read, deliver=None, observe_fn=observe) -> dict:
    """One pass: every active rule's observations against the recorded state; each change recorded and delivered."""
    now = now or time.time()
    cur = states(read)
    changes, errors = [], []
    for rule in rules(read):
        if not rule["active"]:
            continue
        try:
            obs = observe_fn(rule, now)
        except Exception as e:  # noqa: BLE001 - one rule failing never stops the others; it is reported
            errors.append({"rule": rule["id"], "why": f"{type(e).__name__}: {e}"[:300]})
            continue
        for o in obs:
            prev = (cur.get((rule["id"], o["subject"])) or {}).get("state", "ok")
            state = "firing" if o["firing"] else ("resolved" if prev == "firing" else prev)
            if state == prev:
                continue
            rec = {"kind": "alert_state", "rule": rule["id"], "alert": rule["alert"], "scope": rule.get("scope"),
                   "subject": o["subject"], "state": state, "previous": prev, "value": o.get("value"),
                   "target": o.get("target"), "summary": o.get("summary"), "evidence": o.get("evidence") or []}
            sha = record("alerts", rec)
            rec = {**rec, "sha": sha}
            changes.append(rec)
    sent = []
    for ch in changes:
        sent += notify(ch, record=record, read=read, deliver=deliver)
    return {"changes": changes, "errors": errors, "deliveries": sent}


def view(read=_read, history: int = 200) -> dict:
    """GET /app/alerts: the rules, every subject's current state, the recent history, the kinds."""
    cur = states(read)
    hist = [r for r in read("alerts") if r.get("kind") == "alert_state"][-history:]
    # open correctness findings read from the launch lines directly, so the page says them before (and whether or not)
    # the evaluator has recorded their state
    found = [{**o, "since": (o["evidence"][0] or {}).get("t"), "line": o["subject"].split(":", 1)[0],
              "scope": o["subject"].split(":", 1)[1]} for o in _quality_open() if o["firing"]]
    return {"open_findings": found,
            "rules": rules(read), "current": sorted(cur.values(), key=lambda r: (r["state"] != "firing", r["rule"])),
            "firing": sum(1 for r in cur.values() if r["state"] == "firing"), "history": hist,
            "kinds": {k: {x: d[x] for x in ("scope", "target", "unit", "window_min")} for k, d in KINDS.items()},
            "now": time.time()}


# ---- notifications -----------------------------------------------------------------------------------------------
def _secrets_file() -> Path:
    return canonical.state("alert_secrets.json", ledger.ROOT)


def _secrets() -> dict:
    f = _secrets_file()
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return {}


def subscribe(body: dict, record=_record) -> dict:
    """A subscription (POST /app/notifications): {channel, url, events, to?, name?}. Returns its secret once."""
    ch, url = body.get("channel"), str(body.get("url") or "")
    if ch not in CHANNELS:
        raise Invalid(f"channel must be one of {CHANNELS}")
    if not url.startswith(("https://", "http://")):
        raise Invalid("url: an http(s) URL the owner chose")
    events = body.get("events") or ["*"]
    if not isinstance(events, list) or any(e != "*" and e not in KINDS for e in events):
        raise Invalid(f"events: alert kinds from {sorted(KINDS)}, or ['*']")
    if ch == "email" and not body.get("to"):
        raise Invalid("email: `to`, the addresses the relay sends to")
    sid = f"sub-{secrets.token_hex(4)}"
    secret = secrets.token_hex(32)
    f = _secrets_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    cur = _secrets()
    cur[sid] = secret
    f.write_text(json.dumps(cur))
    os.chmod(f, 0o600)
    rec = {"kind": "subscription", "id": sid, "channel": ch, "url": url, "events": events,
           "to": body.get("to"), "name": body.get("name"), "enabled": True, "by": body.get("by"),
           "secret_sha256": hashlib.sha256(secret.encode()).hexdigest()[:16]}
    record("notifications", rec)
    return {**rec, "secret": secret, "note": "the secret is shown once: verify X-Arc-Signature with it"}


def subscriptions(read=_read) -> list[dict]:
    by: dict[str, dict] = {}
    for r in read("notifications"):
        if r.get("kind") in ("subscription", "subscription_changed") and r.get("id"):
            by[r["id"]] = {**by.get(r["id"], {}), **{k: v for k, v in r.items() if k != "kind"}}
    return list(by.values())


def set_enabled(sid: str, enabled: bool, by: str | None, record=_record, read=_read) -> dict:
    if sid not in {s["id"] for s in subscriptions(read)}:
        raise Invalid(f"no subscription {sid!r}")
    rec = {"kind": "subscription_changed", "id": sid, "enabled": bool(enabled), "by": by}
    record("notifications", rec)
    return rec


def sign(secret: str, ts: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), ts.encode() + b"." + body, hashlib.sha256).hexdigest()


def payload(sub: dict, ch: dict) -> dict:
    title = f"[{ch['state'].upper()}] {ch['alert']} {ch['subject']}"
    if sub["channel"] == "slack":
        return {"text": f"{title}: {ch.get('summary') or ''}"}
    if sub["channel"] == "email":
        return {"to": sub.get("to"), "subject": title, "text": f"{ch.get('summary') or ''}\n\n"
                                                                 f"value {ch.get('value')}, target {ch.get('target')}\n"
                                                                 f"record {ch.get('sha')}"}
    return {"event": f"alert.{ch['state']}", "alert": {k: ch.get(k) for k in ("rule", "alert", "scope", "subject",
                                                                             "state", "previous", "value", "target",
                                                                             "summary", "evidence", "sha")}}


def _post(url: str, body: bytes, headers: dict) -> int:
    import urllib.error
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:  # noqa: S310 - an owner-chosen http(s) URL
            return r.status
    except urllib.error.HTTPError as e:  # the receiver answered: its status is the outcome
        return e.code


def notify(ch: dict, record=_record, read=_read, deliver=None, sleep=time.sleep) -> list[dict]:
    """Deliver one state change to every enabled subscription that wants its kind; each attempt recorded."""
    deliver = deliver or _post
    sec = _secrets()
    out = []
    for sub in subscriptions(read):
        if not sub.get("enabled", True) or not ("*" in sub["events"] or ch["alert"] in sub["events"]):
            continue
        body = json.dumps(payload(sub, ch), separators=(",", ":"), default=str).encode()
        ts = str(int(time.time()))
        s = sec.get(sub["id"])
        headers = {"Content-Type": "application/json", "User-Agent": "arc-alerts/1",
                   "X-Arc-Timestamp": ts, "X-Arc-Event": f"alert.{ch['state']}"}
        if s:
            headers["X-Arc-Signature"] = sign(s, ts, body)
        for attempt in range(1, ATTEMPTS + 1):
            try:
                status, err = deliver(sub["url"], body, headers), None
            except Exception as e:  # noqa: BLE001 - recorded, retried
                status, err = None, f"{type(e).__name__}: {e}"[:300]
            ok = isinstance(status, int) and 200 <= status < 300
            rec = {"kind": "delivery", "subscription": sub["id"], "channel": sub["channel"], "alert_sha": ch.get("sha"),
                   "alert": ch["alert"], "subject": ch["subject"], "state": ch["state"], "attempt": attempt,
                   "status": status, "ok": ok, "error": err, "signed": bool(s)}
            record("deliveries", rec)
            out.append(rec)
            if ok:
                break
            if attempt < ATTEMPTS:
                sleep(0.5 * 2 ** (attempt - 1))
    return out


def deliveries(read=_read, last: int = 200) -> list[dict]:
    return [r for r in read("deliveries") if r.get("kind") == "delivery"][-last:]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["evaluate", "view"])
    ap.add_argument("--every", type=float, default=0.0)
    a = ap.parse_args(argv)
    while True:
        r = evaluate() if a.what == "evaluate" else view()
        print(json.dumps(r, default=str)[:4000], flush=True)
        if not a.every or a.what != "evaluate":
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
