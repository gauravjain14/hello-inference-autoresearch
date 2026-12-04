"""Live traffic from the launch endpoint's own metering (docs/live_loop.md, "Live traffic from the gateway's metering";
the owner's v4: "new benchmark or continuous traffic comes, this happens recursively").

    python -m arc.live.traffic pull  [--line LINE]          # the gateway's records from its volume, kept here
    python -m arc.live.traffic check [--line LINE] [--record]  # profile per hour, shift against the gated benchmark

The gateway (infra/launcher/gateway.py) meters every request after its last byte: end time, key, model, status, the
engine's prompt, cached and output tokens, seconds to the first byte and in all, and the price card's charge. From
those records alone:
  requests()   validated requests (start = end - total_s); rejected ones counted by reason, never profiled
  hourly()     per hour of arrival: requests, errors, new prompt tokens (prompt - cached), context depth (the whole
               prompt), output tokens, requests in flight (time-weighted), cache hit rate, and the latency the meter
               has: seconds to the gateway's first byte from the engine, and per output token after it (streamed
               requests only: a whole-body answer's first byte is its last). The first byte of a stream can be the
               role chunk the engine sends before its first token, so it is not the time to the first token: the
               meter does not record that (LATENCY_NOTE)
  live_profile() the window as arc/live/profile.py's profile (the same schema as an upload or the engine's telemetry)
  reference()  the traffic the deployed release was gated on: its measured fixed-benchmark load's per-request records
               (profile.from_aiperf), the AgentX trace as it was actually sent
  check()      arc/live/drift.compare on each trusted hour against the reference; k consecutive hours that drift (real
               by KS at the derived alpha, material by the stated bound: a median or p90 moved 1.5x, concurrency past
               the measured envelope) record `traffic_shift` and plan a re-run (`rerun_planned`): a benchmark built
               from the live trace's shape, the sweep at the live concurrency range, the lever loops on it, each load's
               prediction first, the same gates. Planned, not started: the run waits for the owner or spec.live
  insights()   what the Insights screen reads: per model, traffic per hour, latency percentiles, errors, cost per 1M
               tokens from the bill (the serving app's billed hours over the tokens metered in them), and the shift
               status
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

from arc import ledger
from arc.live import drift
from arc.live import profile as P

STREAM = "live"
LATENCY_NOTE = ("first_byte_s is the gateway's first byte from the engine; on a stream it can arrive before the first "
                "token (the role chunk), so it is not TTFT; per_token_s = (total - first byte) / (output - 1)")
BLOCK = 512


def parse_t(s) -> float | None:
    """A meter record's time (the container writes local time with its offset, UTC in Modal) as unix seconds."""
    if not isinstance(s, str):
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S"):
        try:
            d = datetime.strptime(s, fmt)
            return d.timestamp() if d.tzinfo else d.replace(tzinfo=None).timestamp()
        except ValueError:
            continue
    return None


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


def requests(records: list[dict]) -> tuple[list[dict], dict]:
    """(requests, rejected {reason: n}). A request with no usage (the engine's answer carried none) or an error status
    is kept for the error counts and left out of every token distribution."""
    out, bad, seen = [], {}, set()

    def reject(why):
        bad[why] = bad.get(why, 0) + 1
    for r in records:
        end = parse_t(r.get("t"))
        rid = r.get("request_id")
        if end is None or not _num(r.get("total_s")):
            reject("no time")
            continue
        if rid in seen:
            reject("duplicate request id")
            continue
        seen.add(rid)
        p, c, o = r.get("prompt_tokens"), r.get("cached_tokens"), r.get("output_tokens")
        metered = p is not None and o is not None
        if metered and not (_num(p) and _num(o) and (c is None or _num(c))):
            reject("bad token counts")
            continue
        if metered and (c or 0) > p:
            reject("cached above prompt")
            continue
        status = int(r.get("status") or 0)
        fb, tot = r.get("first_byte_s"), float(r["total_s"])
        stream = bool(r.get("stream"))
        itl = ((tot - fb) / (o - 1) if stream and metered and _num(fb) and o and o > 1 and tot >= fb else None)
        out.append({"id": rid, "key": r.get("key_id"), "key_name": r.get("key_name"), "model": r.get("model"),
                    "status": status, "ok": status < 400 and metered, "metered": metered, "start": end - tot,
                    "end": end, "prompt": p, "cached": (c or 0) if metered else None, "output": o,
                    "first_byte_s": fb if stream and _num(fb) else None, "itl_s": itl, "usd": r.get("usd"), "stream": stream})
    return sorted(out, key=lambda q: q["start"]), bad


def _qs(xs: list[float]) -> dict | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    q = lambda p: round(P._q(xs, p), 4)  # noqa: E731
    return {"n": len(xs), "p10": q(0.1), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "mean": round(sum(xs) / len(xs), 4)}


def in_flight_time(reqs: list[dict], t0: float, t1: float) -> dict | None:
    """Requests in flight over [t0, t1), weighted by time: the mean and the time-weighted p50, p90 and max."""
    ev = []
    for q in reqs:
        a, b = max(q["start"], t0), min(q["end"], t1)
        if b > a:
            ev += [(a, 1), (b, -1)]
    if not ev or t1 <= t0:
        return None
    ev.sort()
    level, last, dur = 0, t0, {}
    for t, d in ev:
        if t > last:
            dur[level] = dur.get(level, 0.0) + t - last
            last = t
        level += d
    if t1 > last:
        dur[level] = dur.get(level, 0.0) + t1 - last
    total = sum(dur.values())

    def wq(p):
        acc = 0.0
        for lv in sorted(dur):
            acc += dur[lv]
            if acc >= p * total:
                return lv
        return max(dur)
    return {"mean": round(sum(lv * d for lv, d in dur.items()) / total, 3), "p50": wq(0.5), "p90": wq(0.9),
            "max": max(lv for lv, d in dur.items() if d > 0)}


def hourly(reqs: list[dict]) -> list[dict]:
    """Per hour of arrival (UTC): the traffic's distributions and latency."""
    out: dict[int, list[dict]] = {}
    for q in reqs:
        out.setdefault(int(q["start"] // 3600), []).append(q)
    rows = []
    for h in sorted(out):
        qs = out[h]
        ok = [q for q in qs if q["ok"]]
        prompt = sum(q["prompt"] for q in ok)
        cached = sum(q["cached"] for q in ok)
        rows.append({
            "hour": time.strftime("%Y-%m-%dT%H:00Z", time.gmtime(h * 3600)), "requests": len(qs),
            "errors": sum(1 for q in qs if q["status"] >= 400), "unmetered": sum(1 for q in qs if not q["metered"]),
            "error_rate": round(sum(1 for q in qs if q["status"] >= 400) / len(qs), 4),
            "keys": len({q["key"] for q in qs}),
            "new_prompt_tokens": _qs([q["prompt"] - q["cached"] for q in ok]),
            "context_tokens": _qs([q["prompt"] for q in ok]), "output_tokens": _qs([q["output"] for q in ok]),
            "in_flight": in_flight_time(qs, h * 3600.0, (h + 1) * 3600.0),
            "cache_hit_rate": round(cached / prompt, 4) if prompt else None,
            "first_byte_s": _qs([q["first_byte_s"] for q in ok]), "per_token_s": _qs([q["itl_s"] for q in ok]),
            "tokens": {"prompt": prompt, "cached": cached, "output": sum(q["output"] for q in ok)},
            "charged_usd": round(sum(q["usd"] or 0 for q in ok), 6)})
    return rows


def live_profile(reqs: list[dict], window: dict | None = None, rejected: dict | None = None,
                 envelope: dict | None = None) -> dict:
    """The window as a workload profile (arc/live/profile.py): open-loop arrivals, each key a session, reuse from the
    engine's own cached tokens, requests in flight from arrival and duration."""
    ok = [q for q in reqs if q["ok"]]
    t0 = ok[0]["start"] if ok else 0.0
    rows, recs, last = [], [], {}
    for i, q in enumerate(ok):
        keep = min(q["cached"], q["prompt"]) // BLOCK
        prev = last.get(q["key"], [])
        ids = prev[:keep] + [10_000_000 * (i + 1) + j for j in range(max(0, math.ceil(q["prompt"] / BLOCK) - keep))]
        rows.append({"session_id": str(q["key"]), "timestamp": round((q["start"] - t0) * 1000, 3),
                     "input_length": q["prompt"], "output_length": q["output"], "hash_ids": ids})
        recs.append({"arrived_at": q["start"], "e2e_s": q["end"] - q["start"], "prompt_tokens": q["prompt"],
                     "reused_prefix_tokens": q["cached"]})
        last[q["key"]] = ids
    excluded = {"error status or no usage": sum(1 for q in reqs if not q["ok"])}
    return P.build(rows, source="live", records=recs, window=window, rejected=rejected or {}, excluded=excluded,
                   envelope=envelope)


def reference(release: dict, homes: list[Path] | None = None) -> tuple[dict | None, str]:
    """The traffic the deployed release was gated on: its measured fixed-benchmark load's per-request records."""
    job = release.get("measured_job")
    res = None
    try:
        res = json.loads(Path(job).read_text()) if job else None
    except (OSError, ValueError):
        res = None
    art = ((res or {}).get("points") or [{}])[0].get("artifacts")
    if not art:
        return None, f"no measured load's records for {release.get('version')}"
    if homes is None:
        from arc import invent_replay as ir
        homes = ir.homes()
    for h in [Path(job).parents[4] if job else None, *homes]:
        f = Path(h) / art / "profile_export.jsonl" if h else None
        if f and f.is_file():
            lines = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            rows, timing, skipped = P.from_aiperf(lines)
            conc = ((res or {}).get("points") or [{}])[0].get("conc")
            prof = P.build(rows, source="benchmark", records=[{**t, "prompt_tokens": r["input_length"]}
                                                              for t, r in zip(timing, rows)])
            return prof, str(f)
    return None, f"{art}/profile_export.jsonl is in no checkout"


def check(reqs: list[dict], ref: dict, settings: drift.Settings | None = None, rejected: dict | None = None,
          envelope: dict | None = None) -> dict:
    """Each hour against the reference; the shift when k consecutive trusted hours drift."""
    s = settings or drift.Settings(window_s=3600.0)
    by: dict[int, list[dict]] = {}
    for q in reqs:
        by.setdefault(int(q["start"] // 3600), []).append(q)
    hours, streak, shift = [], 0, None
    for h in sorted(by):
        win = {"t0": h * 3600.0, "t1": (h + 1) * 3600.0}
        live = live_profile(by[h], win, rejected if not hours else {}, envelope)
        v = drift.compare(ref, live, s, envelope)
        hours.append({"hour": time.strftime("%Y-%m-%dT%H:00Z", time.gmtime(h * 3600)), "requests": live["requests"],
                      "trusted": v.get("trusted"), "enough": v.get("enough"), "drifted": v.get("drifted"),
                      "why": v.get("why"), "n_min": v.get("n_min"),
                      "measures": [{k: m.get(k) for k in ("name", "ref", "live", "threshold", "p_value", "effect", "real",
                                                          "material")} for m in v.get("measures") or []],
                      "live_profile": P.public(live)})
        streak = streak + 1 if v.get("drifted") else 0
        if streak >= s.hysteresis and shift is None:
            shift = {"hours": [x["hour"] for x in hours[-s.hysteresis:]], "measures": hours[-1]["measures"],
                     "live_profile": hours[-1]["live_profile"]}
    return {"hours": hours, "shift": shift,
            "bound": {"shape_shift": s.shape_shift, "alpha_window": round(s.alpha_window, 5),
                      "hysteresis": s.hysteresis, "window_s": s.window_s,
                      "rule": "real (KS at alpha_window over the dimensions, Bonferroni) and material (a median or p90 "
                              f"moved {s.shape_shift}x, or concurrency past the measured envelope), in "
                              f"{s.hysteresis} consecutive trusted hours"}}


def conc_range(prof: dict) -> list[int]:
    """The live concurrency range on the AgentX grid (powers of two): from the time-weighted p50 to the max."""
    d = (prof.get("dims") or {}).get("inflight") or {}
    lo, hi = d.get("p50") or 1, d.get("p99") or d.get("p90") or 1
    out, c = [], 1
    while c < 2 * max(1, hi):
        if c >= max(1, lo) / 2:
            out.append(c)
        c *= 2
    return out or [1]


def plan_rerun(line: str, release: dict, verdict: dict, reqs: list[dict], record, out_dir: Path) -> dict:
    """The re-run a shift calls for, recorded with each load's prediction first: the live window's trace as the
    benchmark (the replay reads it like an upload), the sweep at the live concurrency range, the lever loops on it, the
    same gates. Nothing starts here."""
    prof = verdict["shift"]["live_profile"]
    ok = [q for q in reqs if q["ok"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = out_dir / f"trace-{time.strftime('%m%d-%H%M%S')}.jsonl"
    lp = live_profile(ok)
    rows = []
    t0 = ok[0]["start"] if ok else 0.0
    for q in ok:  # numbers only: lengths, arrival, the key as the session; never content
        rows.append({"session_id": str(q["key"]), "timestamp": round((q["start"] - t0) * 1000, 3),
                     "input_length": q["prompt"], "output_length": q["output"]})
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
    loads = conc_range(lp)
    preds = {}
    for c in loads:
        sha = record("predictions", {"kind": "prediction", "benchmark": "live-trace", "before": "the load starts",
                                     "setting": release.get("setting"), "engine": "resin", "conc": c,
                                     "source": "arc.live.traffic",
                                     "tput_per_gpu": (release.get("launch_rule") or {}).get("ours", {}).get("tok_s_per_gpu"),
                                     "how": "the deployed setting's gated AgentX number, unchanged: no measurement of it "
                                            "on this traffic yet; low confidence",
                                     "confidence": "low"})
        preds[str(c)] = sha if isinstance(sha, str) else None
    rec = {"kind": "rerun_planned", "line": line, "release": release.get("version"), "setting": release.get("setting"),
           "benchmark": {"kind": "trace", "trace_file": str(trace), "rows": len(rows), "shape": lp.get("shape"),
                         "source": "the live hours that shifted"},
           "sweep": {"loads": loads, "from": "the live requests in flight (time-weighted p50 to p99), powers of two"},
           "lever_loops": ["arc.sched_loop", "arc.invent (T1-T5)", "arc.kernel_loop", "arc.overhead_loop"],
           "gates": "the same: the quality gate on the setting's own serving config, then the speed gate on the new "
                    "benchmark at every load against the deployed release", "predictions": preds,
           "status": "planned: starts when the owner approves or spec.live.auto_rerun is on"}
    record(STREAM, rec)
    return rec


# ---- the records, the release, the bill -----------------------------------------------------------------------------
def usage_dir(line: str) -> Path:
    return ledger.ROOT / "runs" / line / "usage"


def pull(line: str, fetch=None) -> dict:
    """The gateway's records from its volume (infra.launcher.launch.usage_records), kept in runs/<line>/usage/
    (append-only, one file per pull; a request already kept is not kept twice)."""
    if fetch is None:
        from infra.launcher.launch import usage_records as fetch
    recs = fetch()
    d = usage_dir(line)
    d.mkdir(parents=True, exist_ok=True)
    have = {r.get("request_id") for r in load_records(line)}
    new = [r for r in recs if r.get("request_id") not in have]
    if new:  # one file per pull, never overwritten
        n = len(list(d.glob("usage-*.jsonl")))
        (d / f"usage-{time.strftime('%Y%m%d-%H%M%S')}-{n:04d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
    return {"records": len(recs), "new": len(new), "dir": str(d)}


def load_records(line: str) -> list[dict]:
    out = []
    for f in sorted(usage_dir(line).glob("usage-*.jsonl")):
        out += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return out


def deployed(line: str) -> dict | None:
    """The release the line serves now: its newest launch_status (else current) record's version, and that release."""
    rows = ledger.read(line, "releases")
    v = next((r.get("version") for r in reversed(rows) if r.get("kind") in ("launch_status", "current")
              and r.get("version")), None)
    f = ledger.ROOT / "runs" / line / "releases" / str(v) / "release.json"
    try:
        return json.loads(f.read_text()) if v else None
    except (OSError, ValueError):
        return None


def bill_cost(reqs: list[dict], app_prefix: str = "arc-rel-", bill: list[dict] | None = None) -> dict:
    """Cost per 1M tokens from the bill: the serving apps' billed hours that metered traffic, over the tokens metered
    in them; the hours billed with no traffic are listed apart (an always-on endpoint pays for them)."""
    if bill is None:
        from arc import model_results
        bill = model_results._bill()
    rows = [b for b in bill if str(b.get("description", "")).startswith(app_prefix)]
    by_hour: dict[str, float] = {}
    for b in rows:
        by_hour[str(b.get("interval_start"))[:13]] = by_hour.get(str(b.get("interval_start"))[:13], 0.0) + float(
            b.get("cost") or 0)
    tok: dict[str, int] = {}
    for q in reqs:
        if q["ok"]:
            h = time.strftime("%Y-%m-%dT%H", time.gmtime(q["start"]))
            tok[h] = tok.get(h, 0) + q["prompt"] + q["output"]
    busy = [h for h in by_hour if tok.get(h)]
    usd, tokens = sum(by_hour[h] for h in busy), sum(tok[h] for h in busy)
    return {"usd_per_1m_tokens": round(usd / tokens * 1e6, 4) if tokens else None, "billed_usd_with_traffic": round(usd, 4),
            "tokens_metered": tokens, "hours_with_traffic": len(busy),
            "billed_usd_idle": round(sum(v for h, v in by_hour.items() if h not in busy), 4),
            "hours_billed_idle": sum(1 for h in by_hour if h not in busy),
            "source": "state/billing_cache.json (Modal's bill by app and hour), apps " + app_prefix + "*",
            "note": "Modal's bill lags about an hour" if by_hour else "no serving app in the bill yet"}


def insights(line: str, model: str | None = None) -> dict:
    """The Insights screen's data for one launch line: traffic per hour, latency, errors, cost per 1M, shift status."""
    reqs, bad = requests(load_records(line))
    if model:
        reqs = [q for q in reqs if q["model"] in (model, None)]
    rel = deployed(line) or {}
    shifts = [r for r in ledger.read(line, STREAM) if r.get("kind") in ("traffic_shift", "traffic_checked",
                                                                        "rerun_planned")]
    last = shifts[-1] if shifts else None
    ok = [q for q in reqs if q["ok"]]
    return {"line": line, "model": model or rel.get("model"), "release": rel.get("version"), "setting": rel.get("setting"),
            "records": len(reqs), "rejected": bad, "hours": hourly(reqs),
            "latency": {"note": LATENCY_NOTE, "first_byte_s": _qs([q["first_byte_s"] for q in ok]),
                        "per_token_s": _qs([q["itl_s"] for q in ok]),
                        "total_s": _qs([q["end"] - q["start"] for q in ok])},
            "errors": {"n": sum(1 for q in reqs if q["status"] >= 400),
                       "by_status": {str(s): sum(1 for q in reqs if q["status"] == s)
                                     for s in sorted({q["status"] for q in reqs if q["status"] >= 400})}},
            "keys": sorted({q["key_name"] or q["key"] for q in reqs}, key=str),
            "cost": bill_cost(reqs),
            "shift": {"status": (last or {}).get("kind", "not checked"), "at": (last or {}).get("t"),
                      "summary": (last or {}).get("summary")},
            "now": time.time()}


def lines_for(model: str) -> list[str]:
    """The launch lines (runs/launch-*) whose releases serve `model`."""
    out = []
    for d in sorted((ledger.ROOT / "runs").glob("launch-*")):
        for f in sorted(d.glob("releases/*/release.json")):
            try:
                if json.loads(f.read_text()).get("model") == model:
                    out.append(d.name)
                    break
            except (OSError, ValueError):
                continue
    return out


def insights_for_model(model: str) -> dict:
    """The Insights screen's route: every launch line of the model (usually one)."""
    lines = lines_for(model)
    return {"model": model, "lines": [insights(x, model) for x in lines],
            "why": None if lines else "no launch line serves this model yet", "now": time.time()}


def run_check(line: str, record=None, read=None, homes: list[Path] | None = None) -> dict:
    """Profile the line's kept records per hour, test them against the gated benchmark, and record the outcome in the
    line's `live` stream: traffic_shift (and rerun_planned) or traffic_checked."""
    record = record or (lambda s, r: ledger.append(line, s, r))
    rel = deployed(line)
    if not rel:
        return {"error": f"no deployed release on {line}"}
    reqs, bad = requests(load_records(line))
    ref, src = reference(rel, homes)
    if ref is None:
        record(STREAM, {"kind": "traffic_checked", "release": rel.get("version"), "summary": f"not checked: {src}"})
        return {"error": src}
    env = {"max_prompt": max(ref["dims"]["prompt_tokens"].get("max") or 0, 0) or None,
           "conc": [int(x) for x in ref.get("conc") or []]}
    v = check(reqs, ref, envelope=env if env["max_prompt"] else None, rejected=bad)
    base = {"release": rel.get("version"), "setting": rel.get("setting"), "reference": src,
            "requests": len(reqs), "rejected": bad, "bound": v["bound"],
            "hours": [{k: h[k] for k in ("hour", "requests", "trusted", "enough", "drifted", "why", "n_min")}
                      for h in v["hours"]]}
    if v["shift"]:
        record(STREAM, {"kind": "traffic_shift", **base, "measures": v["shift"]["measures"],
                        "summary": f"live traffic differs from the gated benchmark in {len(v['shift']['hours'])} "
                                   f"consecutive hours ({', '.join(v['shift']['hours'])})"})
        plan = plan_rerun(line, rel, v, reqs, record, ledger.ROOT / "runs" / line / "live")
        return {"shift": True, "plan": plan, **base}
    why = ("no hour has the requests a material shift needs" if not any(h["enough"] for h in v["hours"])
           else "no shift beyond the bound")
    record(STREAM, {"kind": "traffic_checked", **base, "summary": why})
    return {"shift": False, "why": why, **base}


def main(argv: list[str] | None = None) -> None:
    from infra.launcher.launch import LINE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["pull", "check", "insights"])
    ap.add_argument("--line", default=LINE)
    a = ap.parse_args(argv)
    if a.what == "pull":
        print(json.dumps(pull(a.line)))
    elif a.what == "check":
        print(json.dumps(run_check(a.line), indent=1, default=str)[:6000])
    else:
        print(json.dumps(insights(a.line), indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
