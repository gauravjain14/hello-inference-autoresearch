"""The launch endpoint's daily operator views (the lead, 2026-12-04 08:0x), all from the gateway's own meter
(infra/launcher/gateway.py Meter: one record per request; launch.usage_records reads them from the gateway volume):

  request_log     the requests, newest first, with filters (key, release, replica, status or its class, finish
                  reason, a limit hit, a time range) and a cursor; per request: time, key id and name, release,
                  replica, status, finish_reason, prompt / output / cached tokens, TTFT, ITL p50, total time, the
                  limit that refused it
  request_detail  one request's record; its prompt and answer text only when its key had opted in to capture
                  (launch.keys_capture, off by default) and the text is within its retention, and only to the
                  operator's token (the route checks it)
  usage_export    requests, tokens and spend per key and day, as JSON rows or CSV; counted as the meter counts
                  (Meter.totals: every record a request, tokens where metered), so the export's sums equal its totals
  slo             per endpoint: availability (answers that are not 5xx and not cut off, of those the release owns:
                  a client's 4xx and a limit's 429 are left out), TTFT p90 and ITL p90 against the operator's
                  targets; each as an SLO with a 30-day error budget (availability: 1 - target of the eligible
                  requests; latency: the 10% of requests a p90 target allows above it), the budget left, and burn
                  rates over 1 h and 6 h (Google SRE's multiwindow rule: 1 h >= 14.4 pages, 6 h >= 6 tickets)
                  recorded per pass (run endpoint-slo, stream slo, kind slo_pass) for arc/alerts.py's slo_burn

    python -m arc.endpoint_ops slo [--every 300]     # one pass, or a loop (its own scope)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
from datetime import datetime

from arc import ledger

RUN, STREAM = "endpoint-slo", "slo"
INTERNAL_KEYS = ("canary", "autoscaler", "replica")  # the doors' own keys: their records are not customers'
BUDGET_DAYS = 30
BURN_WINDOWS = {"1h": (3600, 14.4), "6h": (6 * 3600, 6.0)}  # window: (seconds, the burn rate that fires)
FIELDS = ("t", "request_id", "key_id", "key_name", "path", "release", "replica", "status", "finish_reason",
          "empty_answer", "prompt_tokens", "output_tokens", "cached_tokens", "first_token_s", "itl_p50_s", "total_s",
          "limited", "usd", "stream")
_cache: dict = {}


def epoch(t) -> float | None:
    if isinstance(t, (int, float)):
        return float(t)
    try:
        return datetime.strptime(str(t)[:24], "%Y-%m-%dT%H:%M:%S%z").timestamp()
    except ValueError:
        try:
            return datetime.fromisoformat(str(t).replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None


def records(ttl_s: float = 30.0) -> list[dict]:
    """The meter's records (launch.usage_records), read at most every `ttl_s`."""
    now = time.time()
    if _cache.get("t", 0) > now - ttl_s:
        return _cache["v"]
    from infra.launcher import launch
    v = launch.usage_records()
    _cache.update(t=now, v=v)
    return v


# ---- the request log ------------------------------------------------------------------------------------------------
def _status_match(r: dict, want: str) -> bool:
    st = r.get("status")
    if want in ("2xx", "4xx", "5xx"):
        return st is not None and str(int(st))[0] == want[0]
    if want == "error":  # what the release owns: 5xx or cut off
        return st is None or int(st) >= 500
    return str(st) == str(want)


def request_log(recs: list[dict], key: str | None = None, release: str | None = None, replica: str | None = None,
                status: str | None = None, finish_reason: str | None = None, limited: bool | None = None,
                since=None, until=None, before: str | None = None, limit: int = 100) -> dict:
    """The requests, newest first, filtered; `before`: the cursor of the last row of the previous page."""
    limit = max(1, min(int(limit), 500))
    s, u = epoch(since) if since is not None else None, epoch(until) if until is not None else None
    rows = []
    for r in recs:
        if r.get("key_name") in INTERNAL_KEYS:
            continue
        if key and key not in (r.get("key_id"), r.get("key_name")):
            continue
        if release and r.get("release") != release or replica and r.get("replica") != replica:
            continue
        if status and not _status_match(r, status):
            continue
        if finish_reason and r.get("finish_reason") != finish_reason:
            continue
        if limited is not None and bool(r.get("limited")) != limited:
            continue
        t = epoch(r.get("t"))
        if (s is not None and (t is None or t < s)) or (u is not None and (t is None or t > u)):
            continue
        rows.append(r)
    rows.sort(key=lambda r: (epoch(r.get("t")) or 0, r.get("request_id") or ""), reverse=True)
    if before:
        cut = [i for i, r in enumerate(rows) if _cursor(r) == before]
        rows = rows[cut[0] + 1:] if cut else rows
    page = rows[:limit]
    return {"requests": [{k: r.get(k) for k in FIELDS} for r in page], "count": len(page),
            "next": _cursor(page[-1]) if len(rows) > limit else None}


def _cursor(r: dict) -> str:
    return f"{r.get('t')}|{r.get('request_id')}"


def request_detail(recs: list[dict], request_id: str, texts: list[dict] | None = None, operator: bool = False,
                   now: float | None = None) -> dict | None:
    """One request's record; its text only for the operator, when its key opted in and it is within its retention."""
    r = next((x for x in recs if x.get("request_id") == request_id), None)
    if r is None:
        return None
    out = {"request": {k: r.get(k) for k in FIELDS}, "text": None}
    now = time.time() if now is None else now
    t = next((x for x in (texts or []) if x.get("request_id") == request_id), None)
    if t is None:
        out["text_note"] = "not captured (its key had not opted in to text capture)"
    elif float(t.get("retain_until") or 0) < now:
        out["text_note"] = "captured, and removed at the end of its retention"
    elif not operator:
        out["text_note"] = "captured; shown to the operator only"
    else:
        out["text"] = {"prompt": t.get("prompt"), "answer": t.get("answer"),
                       "retain_until": datetime.utcfromtimestamp(float(t["retain_until"])).strftime("%Y-%m-%dT%H:%M:%SZ")}
    return out


# ---- usage export ---------------------------------------------------------------------------------------------------
EXPORT_COLUMNS = ("day", "key_id", "key_name", "requests", "metered", "unmetered", "prompt_tokens", "cached_tokens",
                  "output_tokens", "usd", "errors", "limited")


def usage_export(recs: list[dict], since=None, until=None, fmt: str = "json", spend: bool = True):
    """Per key and UTC day: requests (every record, as the meter counts), the metered ones' tokens and spend, errors
    (5xx or cut off) and limit refusals. JSON rows, or CSV text."""
    s, u = epoch(since) if since is not None else None, epoch(until) if until is not None else None
    rows: dict = {}
    for r in recs:
        t = epoch(r.get("t"))
        if t is None or (s is not None and t < s) or (u is not None and t > u):
            continue
        day = datetime.utcfromtimestamp(t).strftime("%Y-%m-%d")
        e = rows.setdefault((day, r.get("key_id")), {
            "day": day, "key_id": r.get("key_id"), "key_name": r.get("key_name"), "requests": 0, "metered": 0,
            "unmetered": 0, "prompt_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "usd": 0.0, "errors": 0,
            "limited": 0})
        e["requests"] += 1
        if r.get("prompt_tokens") is None:
            e["unmetered"] += 1
        else:
            e["metered"] += 1
            e["prompt_tokens"] += int(r["prompt_tokens"])
            e["cached_tokens"] += int(r.get("cached_tokens") or 0)
            e["output_tokens"] += int(r.get("output_tokens") or 0)
            e["usd"] = round(e["usd"] + float(r.get("usd") or 0.0), 8)
        if r.get("status") is None or int(r["status"]) >= 500:
            e["errors"] += 1
        if r.get("limited"):
            e["limited"] += 1
    out = sorted(rows.values(), key=lambda e: (e["day"], str(e["key_name"])))
    if not spend:  # a viewer sees no spend (docs/accounts.md): the JSON guard drops it; the CSV leaves its column out
        out = [{k: v for k, v in e.items() if k != "usd"} for e in out]
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=[c for c in EXPORT_COLUMNS if spend or c != "usd"], lineterminator="\n")
        w.writeheader()
        w.writerows(out)
        return buf.getvalue()
    return out


# ---- SLOs -------------------------------------------------------------------------------------------------------------
def _eligible(r: dict) -> bool:
    """A request the release owns: not a client's 4xx and not a limit's 429, nor an internal door's."""
    st = r.get("status")
    return r.get("key_name") not in INTERNAL_KEYS and not (st is not None and 400 <= int(st) < 500)


def _good(r: dict) -> bool:
    return r.get("status") is not None and int(r["status"]) < 500


def _p(xs: list[float], q: float) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, max(0, int(round(q * len(xs) + 0.5)) - 1))]


def slo(recs: list[dict], targets: dict, now: float | None = None) -> dict:
    """The endpoint's SLOs now: per SLI its value over 1 h, 6 h and 30 days, its 30-day error budget and what is left,
    and its burn rates over 1 h and 6 h (bad share / allowed share), firing as Google SRE's multiwindow rule says.
    targets: {"availability": 0.995, "ttft_p90_s": 2.0, "itl_p90_s": 0.05} (any may be missing)."""
    now = time.time() if now is None else now
    win = {name: [r for r in recs if _eligible(r) and (epoch(r.get("t")) or 0) >= now - secs]
           for name, secs in {"1h": 3600, "6h": 6 * 3600, "30d": BUDGET_DAYS * 86400}.items()}
    out = {"t": now, "targets": targets, "slos": {}}

    def one(name: str, bad_of, n_of, allowed: float, value_of) -> None:
        o = {"allowed_bad_share": allowed}
        for w, rs in win.items():
            n, bad = n_of(rs), bad_of(rs)
            o[w] = {"requests": n, "bad": bad, "value": value_of(rs), "burn_rate": None if not n or not allowed
                    else round((bad / n) / allowed, 3)}
        n30, bad30 = o["30d"]["requests"], o["30d"]["bad"]
        budget = allowed * n30
        o["budget"] = {"allowed_bad": round(budget, 2), "bad": bad30,
                       "left_share": None if not n30 else round(max(0.0, 1 - bad30 / budget) if budget else 0.0, 4)}
        o["firing"] = [w for w, (secs, rate) in BURN_WINDOWS.items()
                       if o[w]["burn_rate"] is not None and o[w]["burn_rate"] >= rate]
        out["slos"][name] = o

    if targets.get("availability") is not None:
        a = float(targets["availability"])
        one("availability", lambda rs: sum(1 for r in rs if not _good(r)), len, 1 - a,
            lambda rs: None if not rs else round(sum(1 for r in rs if _good(r)) / len(rs), 6))
    for name, field_ in (("ttft_p90_s", "first_token_s"), ("itl_p90_s", "itl_p50_s")):
        if targets.get(name) is not None:
            tgt = float(targets[name])
            with_v = lambda rs, f=field_: [float(r[f]) for r in rs if _good(r) and r.get(f) is not None]  # noqa: E731
            one(name, lambda rs, w=with_v, t=tgt: sum(1 for v in w(rs) if v > t), lambda rs, w=with_v: len(w(rs)),
                0.10, lambda rs, w=with_v: _p(w(rs), 0.90))
    out["firing"] = sorted({f"{k}:{w}" for k, o in out["slos"].items() for w in o["firing"]})
    return out


def slo_targets(model: str | None = None) -> dict | None:
    from infra.launcher import launch
    import modal
    return modal.Dict.from_name(launch.PRICE_DICT, create_if_missing=True).get(
        f"slo:{launch.stable_app(model or launch.MODEL)}")


def slo_set(availability: float | None, ttft_p90_s: float | None, itl_p90_s: float | None, by: str | None = None,
            why: str = "", model: str | None = None) -> dict:
    """The operator's SLO targets for the endpoint, checked and recorded."""
    from infra.launcher import launch
    import modal
    if availability is not None and not 0.5 <= float(availability) < 1:
        raise ValueError("availability: a share in [0.5, 1), e.g. 0.995")
    for n, v in (("ttft_p90_s", ttft_p90_s), ("itl_p90_s", itl_p90_s)):
        if v is not None and float(v) <= 0:
            raise ValueError(f"{n}: a positive number of seconds")
    t = {"availability": availability, "ttft_p90_s": ttft_p90_s, "itl_p90_s": itl_p90_s}
    modal.Dict.from_name(launch.PRICE_DICT, create_if_missing=True)[f"slo:{launch.stable_app(model or launch.MODEL)}"] = t
    launch.record("slo_targets", targets=t, by=by, why=why, summary=f"SLO targets {t}"
                  f"{f' (by {by}: {why})' if by else ''}")
    return t


def slo_pass(recs: list[dict] | None = None, targets: dict | None = None, now: float | None = None,
             alert: bool = True) -> dict | None:
    """One recorded SLO pass (kind slo_pass), and the slo_burn alert rule evaluated at once."""
    targets = slo_targets() if targets is None else targets
    if not targets:
        return None
    res = slo(records(0) if recs is None else recs, targets, now)
    ledger.append(RUN, STREAM, {"kind": "slo_pass", **res, "summary": "SLOs: " + ", ".join(
        f"{k} {o['1h']['value']} (budget left {o['budget']['left_share']})" for k, o in res["slos"].items())
        + (f"; burning: {', '.join(res['firing'])}" if res["firing"] else "")})
    if alert:
        try:
            from arc import alerts
            res["alerts"] = alerts.evaluate(observe_fn=lambda rule, t: alerts.observe(rule, t)
                                            if rule["alert"] == "slo_burn" else [])["changes"]
        except Exception as e:  # noqa: BLE001 - the pass is recorded; the evaluation's failure is said
            res["alerts_error"] = f"{type(e).__name__}: {e}"[:300]
    return res


def latest_slo() -> dict | None:
    return next((r for r in reversed(ledger.read(RUN, STREAM)) if r.get("kind") == "slo_pass"), None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m arc.endpoint_ops")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("slo")
    s.add_argument("--every", type=float, default=0.0)
    a = ap.parse_args(argv)
    while True:
        try:
            r = slo_pass()
            print(json.dumps({"firing": (r or {}).get("firing"), "slos": list(((r or {}).get("slos") or {}))}), flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[slo] {type(e).__name__}: {e}"[:300], flush=True)
        if not a.every:
            return
        time.sleep(a.every)


if __name__ == "__main__":
    main()
