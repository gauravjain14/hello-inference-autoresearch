"""Insights (GET /app/insights): live traffic on the launch endpoint from the gateway's meter (requests, errors,
tokens, time to first byte and total time percentiles, output speed per request, per hour). Capacity (GPUs in use and
the lease queue) is the knowledge lane's GET /app/capacity; the Insights screen reads both. Measured records only; a
source that cannot be read is said with its error.
"""
from __future__ import annotations

import time

HOURS = 24


def _pct(xs: list[float], q: float) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return round(xs[k], 4)


def traffic(now: float | None = None) -> dict:
    from arc import deployments, stages_app
    now = time.time() if now is None else now
    try:
        recs = deployments.meter_records()
    except Exception as e:  # noqa: BLE001  (an unreadable meter is said)
        return {"error": f"{type(e).__name__}: {str(e)[:200]}", "hours": [], "total": None}
    rows = []
    for r in recs:
        t = stages_app._t(r.get("t"))
        if t is None or t < now - HOURS * 3600:
            continue
        rows.append({**r, "_t": t})

    def summary(rs: list[dict]) -> dict:
        ok = [r for r in rs if r.get("status") == 200]
        speed = [(r.get("output_tokens") or 0) / (r["total_s"] - r["first_byte_s"]) for r in ok
                 if r.get("output_tokens") and r.get("total_s") and r.get("first_byte_s") is not None and r["total_s"] > r["first_byte_s"]]
        return {"requests": len(rs), "errors": len(rs) - len(ok), "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in rs),
                "cached_tokens": sum(int(r.get("cached_tokens") or 0) for r in rs), "output_tokens": sum(int(r.get("output_tokens") or 0) for r in rs),
                "first_byte_p50_s": _pct([r.get("first_byte_s") for r in ok], 0.5), "first_byte_p90_s": _pct([r.get("first_byte_s") for r in ok], 0.9),
                "total_p50_s": _pct([r.get("total_s") for r in ok], 0.5), "total_p90_s": _pct([r.get("total_s") for r in ok], 0.9),
                # TTFT and ITL as the gateway measures them per answer (lane-launch-endpoint 57c5d1be: first_token_s, the
                # first chunk carrying a token; itl_p50_s between token chunks; tpot_s per output token after the first);
                # records metered before that carry none, and are not counted here
                "ttft_p50_s": _pct([r.get("first_token_s") for r in ok], 0.5), "ttft_p90_s": _pct([r.get("first_token_s") for r in ok], 0.9),
                "ttft_n": sum(1 for r in ok if r.get("first_token_s") is not None),
                "itl_p50_s": _pct([r.get("itl_p50_s") for r in ok], 0.5), "tpot_p50_s": _pct([r.get("tpot_s") for r in ok], 0.5),
                "output_tok_s_p50": _pct(speed, 0.5), "usd": round(sum(float(r.get("usd") or 0) for r in rs), 6),
                "keys": sorted({str(r.get("key_name") or r.get("key_id")) for r in rs})}
    hours: dict[int, list] = {}
    for r in rows:
        hours.setdefault(int(r["_t"] // 3600 * 3600), []).append(r)
    return {"error": None, "window_h": HOURS, "total": summary(rows),
            "hours": [{"t": h, **summary(rs)} for h, rs in sorted(hours.items())],
            "source": "the gateway's meter (infra/launcher/gateway.py; launch.usage_records), one record per request"}


def insights() -> dict:
    from infra.launcher import launch as L
    return {"model": L.MODEL, "traffic": traffic(), "now": time.time()}
