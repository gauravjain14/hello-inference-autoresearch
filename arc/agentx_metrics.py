"""InferenceX-equivalent AgentX point metrics from aiperf artifacts.

Definitions follow InferenceX (infx/results/agentic/request_metrics.py @ b4e8310):
  tput_per_gpu = (total input tokens + total output tokens) / benchmark duration / num_gpus
  p90_intvty   = 1 / p90 of per-record inter_token_latency (seconds)   ("Intvty@P90 TPOT")
  p90_ttft     = p90 of per-record time_to_first_token (seconds)
  p50/p90_itl  ITL percentiles (seconds), the same per-record values the interactivity comes from
  cache_hit_rate     prompt tokens read from the prefix cache / prompt tokens, over the measured window, from the
                     server's own counters in server_metrics_export.json (InferenceX backends/vllm.py:46-57 for vLLM)
  acceptance_length  1 + accepted draft tokens / verifications (InferenceX spec_decode.py:3, 87 for vLLM)
  harness_valid      the harness's own mark as InferenceX applies it: at most 10% of the measured requests failed
                     (infx/bench/agentic/run.py:31, validate_agentic_result.py:60-74); the exit code is checked by the
                     caller. Never our own stricter rule.
Usage: python -m arc.agentx_metrics <artifact_dir> <num_gpus>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _val(rec: dict, key: str):
    m = rec.get("metrics", {}).get(key)
    return m.get("value") if isinstance(m, dict) else m


MAX_FAILED = 0.10  # InferenceX infx/bench/agentic/run.py:31 and the harness's own default (inferencex_agentx_mvp.py:54)
# (cached prompt tokens, prompt tokens) and (accepted draft tokens, verifications) counters of each engine
CACHE = {"vllm": ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries"),
         "resin": ("resin:cached_tokens", "resin:prompt_tokens")}
SPEC = {"vllm": ("vllm:spec_decode_num_accepted_tokens", "vllm:spec_decode_num_drafts"),
        "resin": ("resin:spec_accepted_tokens", "resin:spec_verify_rows")}


def _total(metrics: dict, name: str) -> float | None:
    """The counter's increase over the measured window, summed over every series (ranks, cache sources)."""
    m = metrics.get(name) or metrics.get(name.removesuffix("_total"))
    if not isinstance(m, dict) or not m.get("series"):
        return None
    vals = [s.get("stats", {}).get("total") for s in m["series"]]
    vals = [float(v) for v in vals if isinstance(v, (int, float))]
    return sum(vals) if vals else None


# the stats columns of each section of aiperf's CSV export (server_metrics_export.csv); every other column is a label
CSV_STATS = {"gauge": ("avg", "min", "max", "std", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"),
             "counter": ("total", "rate", "rate_avg", "rate_min", "rate_max", "rate_std"),
             "histogram": ("count", "count_rate", "sum", "sum_rate", "avg", "p1_estimate", "p5_estimate", "p10_estimate",
                           "p25_estimate", "p50_estimate", "p75_estimate", "p90_estimate", "p95_estimate", "p99_estimate")}


def _csv_metrics(f: Path) -> dict:
    """aiperf's CSV export in the JSON export's shape ({name: {type, series: [{labels, stats, buckets}]}}): the same
    window totals, without the 1-second slices."""
    import csv
    metrics: dict = {}
    header: list[str] | None = None
    for row in csv.reader(ln for ln in f.read_text().splitlines() if not ln.startswith("#")):
        if not row:
            header = None
            continue
        if row[0] == "Endpoint":
            header = row
            continue
        if not header or "Type" not in header:
            continue
        r = dict(zip(header, row))
        typ, name = r.get("Type"), r.get("Metric")
        if typ not in CSV_STATS or not name:
            continue
        stats = {}
        for k in CSV_STATS[typ]:
            try:
                if r.get(k) not in (None, ""):
                    stats[k] = float(r[k])
            except ValueError:
                continue
        skip = {"Endpoint", "Type", "Metric", "Unit", "Description", "buckets", *CSV_STATS[typ]}
        s: dict = {"labels": {k: v for k, v in r.items() if k not in skip and v not in (None, "")}, "stats": stats}
        if typ == "histogram" and r.get("buckets"):
            s["buckets"] = {k: float(v) for k, v in (x.split("=", 1) for x in r["buckets"].split(";") if "=" in x)}
        metrics.setdefault(name, {"type": typ, "series": []})["series"].append(s)
    return metrics


def export_metrics(artifact_dir: str | Path) -> tuple[dict | None, str | None]:
    """The server's metrics over the measured window, as aiperf exported them, and the file read: the JSON export,
    else the CSV one. The JSON is ~85 MB for an hour and the collector leaves it behind (infra/launcher/outbox.py),
    so a load pulled back from Modal usually has only the CSV (the time accounting missed every such load, Dec 4)."""
    d = Path(artifact_dir)
    j, c = d / "server_metrics_export.json", d / "server_metrics_export.csv"
    if j.exists():
        return json.loads(j.read_text()).get("metrics") or {}, str(j)
    if c.exists():
        return _csv_metrics(c), str(c)
    return None, None


def server_numbers(artifact_dir: str | Path) -> dict:
    """Cache hit rate and acceptance length from the server's own counters, with their sources; "not measured" when
    the server did not export them."""
    out = {"cache_hit_rate": None, "acceptance_length": None, "server_metrics": "not measured"}
    metrics, _src = export_metrics(artifact_dir)
    if metrics is None:
        return out
    for engine in CACHE:
        hit, total = (_total(metrics, n) for n in CACHE[engine])
        if total:
            out["cache_hit_rate"] = round(hit / total, 4) if hit is not None else None
            out["cache_hit_source"] = f"{CACHE[engine][0]} / {CACHE[engine][1]}"
            out["server_metrics"] = engine
        acc, steps = (_total(metrics, n) for n in SPEC[engine])
        if steps:
            out["acceptance_length"] = round(1 + (acc or 0) / steps, 3)
            out["acceptance_source"] = f"1 + {SPEC[engine][0]} / {SPEC[engine][1]}"
    return out


def harness_valid(aggregate: dict, fallback_ok: int, fallback_failed: int) -> tuple[bool, str | None, int, int]:
    """InferenceX's rule on aiperf's aggregate (request_count = successes, error_request_count = failures, measured phase
    only); the per-record counts when the aggregate lacks them. (valid, reason, ok, failed)."""
    def avg(name):
        m = aggregate.get(name)
        return m.get("avg") if isinstance(m, dict) and isinstance(m.get("avg"), (int, float)) else None
    ok, failed = avg("request_count"), avg("error_request_count")
    ok = fallback_ok if ok is None else ok
    failed = fallback_failed if failed is None else failed
    done = ok + failed
    if done <= 0:
        return False, "the harness completed no request", int(ok), int(failed)
    if failed / done > MAX_FAILED:
        return False, f"{failed:g} of {done:g} requests failed, more than InferenceX's 10%", int(ok), int(failed)
    return True, None, int(ok), int(failed)


def point(artifact_dir: str | Path, num_gpus: int) -> dict:
    d = Path(artifact_dir)
    agg = json.loads((d / "profile_export_aiperf.json").read_text())
    dur = agg["benchmark_duration"]["avg"]
    tin, tout = agg["total_isl"]["avg"], agg["total_osl"]["avg"]
    itl, ttft = [], []
    for line in (d / "profile_export.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        md = r.get("metadata", {})
        if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"):
            continue  # warmup and cancelled requests are not part of the scored window
        v = _val(r, "inter_token_latency")
        if isinstance(v, (int, float)) and v > 0:
            itl.append(v / 1000.0)
        v = _val(r, "time_to_first_token")
        if isinstance(v, (int, float)) and v > 0:
            ttft.append(v / 1000.0)
    p90_itl = _pct(itl, 90)
    p50_itl = _pct(itl, 50)
    return {
        "p50_itl": round(p50_itl, 5) if p50_itl else None, "p90_itl": round(p90_itl, 5) if p90_itl else None,
        "p50_intvty": round(1.0 / p50_itl, 2) if p50_itl else None,
        "p50_ttft": round(_pct(ttft, 50), 3) if ttft else None,
        "output_tput_per_gpu": round(tout / dur / num_gpus, 1),
        **server_numbers(d),
        "tput_per_gpu": round((tin + tout) / dur / num_gpus, 1),
        "p90_intvty": round(1.0 / p90_itl, 2) if p90_itl else None,
        "p90_ttft": round(_pct(ttft, 90), 3) if ttft else None,
        "duration_s": round(dur, 1), "requests": len(ttft), "total_input": tin, "total_output": tout,
    }


if __name__ == "__main__":
    print(json.dumps(point(sys.argv[1], int(sys.argv[2])), indent=1))
