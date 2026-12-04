"""Where a lever's gain went: two scored loads of our engine on the same benchmark, side by side, term by term, from
each load's own server counters and per-request records (the lead, 2026-12-04: a lever that raised the hit rate from
0.208 to 0.343 and lost 4.7% must be explained by the diagnosis, not by hand).

Terms (each "not measured" when the load's export lacks it):
  uncached     prompt tokens not found in any cache at submission (resin:uncached_prompt_tokens_histogram sum)
  computed     tokens prefill actually computed (resin:realtime_tokens{mode=prefill_compute}): uncached plus replays
  re-read      computed - uncached: history read again after a retraction (and other replays)
  retractions  resin:num_retracted_requests; by cause and tokens restored when the engine exports them
  prefill s    resin:forward_execution_seconds{category=prefill}; per 1M computed tokens
  depth model  each request's uncached range [cached, prompt) from its record, costed with a measured prompt-reading
               curve (ms per step at each depth, a chunk-bench record): what the hits saved at the depths they saved
  copies       the host tier's copy seconds and bytes (the job result's host_tier, resin_worker.watch_host_tier)
Then the term that ate the gain: the largest of (re-read tokens added) x (prefill s per token), the depth mix (the
depth model's change against the uncached change) and the excess over the depth model.
"""
from __future__ import annotations

import bisect
import json
from pathlib import Path

from arc import agentx_metrics


def counters(art: Path) -> dict:
    """One load's server counters (aiperf's export, JSON or CSV)."""
    m, src = agentx_metrics.export_metrics(art)
    if not m:
        return {"source": "not measured"}

    def by(name: str, label: str) -> dict:
        return {s.get("labels", {}).get(label): (s.get("stats") or {}).get("total") for s in (m.get(name) or {}).get(
            "series", [])}

    def hist_sum(name: str):
        series = (m.get(name) or {}).get("series") or [{}]
        return (series[0].get("stats") or {}).get("sum")
    forward = by("resin:forward_execution_seconds", "category")
    realtime = by("resin:realtime_tokens", "mode")
    cached = by("resin:cached_tokens", "cache_source")
    out = {"source": src, "prompt": agentx_metrics._total(m, "resin:prompt_tokens"),
           "cached_device": cached.get("device"), "cached_host": cached.get("host"),
           "uncached": hist_sum("resin:uncached_prompt_tokens_histogram"), "computed": realtime.get("prefill_compute"),
           "prefill_s": forward.get("prefill"), "decode_s": forward.get("decode"),
           "retractions": agentx_metrics._total(m, "resin:num_retracted_requests"),
           "retractions_by_cause": {f"{s['labels'].get('victim')}/{s['labels'].get('miss')}": s["stats"].get("total")
                                    for s in (m.get("resin:retractions") or {}).get("series", []) if s.get("labels")}
                                   or "not measured",
           "retraction_tokens": by("resin:retraction_tokens", "kind") or "not measured",
           "scheduler_idle_s": agentx_metrics._total(m, "resin:scheduler_idle_seconds")}
    if isinstance(out["computed"], (int, float)) and isinstance(out["uncached"], (int, float)):
        out["re_read"] = out["computed"] - out["uncached"]
    if isinstance(out["prefill_s"], (int, float)) and out.get("computed"):
        out["prefill_s_per_m_computed"] = round(out["prefill_s"] / out["computed"] * 1e6, 1)
    return out


def curve(record: Path) -> tuple[list[int], list[float]]:
    """A measured prompt-reading curve: (depth, ms per token) for each step of one prompt read at 8,192 tokens a step
    (a chunk-bench record's chunks["8192"].steps), the first step (warm-up compiles) dropped."""
    r = json.loads(Path(record).read_text())
    steps = ((r.get("result") or r).get("chunks") or {}).get("8192", {}).get("steps") or []
    steps = [s for s in steps if s.get("tokens")][1:]
    return [int(s["depth"]) for s in steps], [float(s["ms"]) / int(s["tokens"]) for s in steps]


def range_seconds(lo: int, hi: int, depths: list[int], ms_per_token: list[float]) -> float:
    """Seconds to read tokens [lo, hi) of one prompt: each step's ms per token from the curve's step at that depth
    (the last step's beyond it)."""
    total, pos = 0.0, lo
    while pos < hi:
        i = max(bisect.bisect_right(depths, pos) - 1, 0)
        end = min(hi, depths[i + 1] if i + 1 < len(depths) else hi)
        total += (end - pos) * ms_per_token[i] / 1000
        pos = end
    return total


def depth_model(art: Path, depths: list[int], ms_per_token: list[float]) -> dict:
    """Each measured request's uncached range from its own record (usage prompt tokens and cache-read tokens), costed
    with the curve."""
    f = Path(art) / "profile_export.jsonl"
    if not f.is_file():
        return {"depth_model": "not measured"}
    n = prompt = cached = 0
    seconds = 0.0
    for line in f.read_text().splitlines():
        o = json.loads(line)
        if (o.get("metadata") or {}).get("benchmark_phase") != "profiling":
            continue
        m = o.get("metrics") or {}
        p = (m.get("usage_prompt_tokens") or m.get("input_sequence_length") or {}).get("value")
        c = (m.get("usage_prompt_cache_read_tokens") or {}).get("value") or 0
        if not p:
            continue
        n, prompt, cached = n + 1, prompt + p, cached + c
        seconds += range_seconds(int(c), int(p), depths, ms_per_token)
    return {"records": n, "records_uncached": prompt - cached, "model_s": round(seconds, 1),
            "model_s_per_m_uncached": round(seconds / (prompt - cached) * 1e6, 1) if prompt > cached else None}


def explain(base_art: Path, now_art: Path, curve_record: Path | None, host_tier: dict | None = None) -> dict:
    """The terms of both loads and which one ate the change in prefill time."""
    b, n = counters(Path(base_art)), counters(Path(now_art))
    out: dict = {"base": b, "now": n, "host_tier_copies": host_tier or "not measured"}
    if curve_record:
        depths, ms = curve(curve_record)
        out["curve"] = str(curve_record)
        b.update(depth_model(base_art, depths, ms))
        n.update(depth_model(now_art, depths, ms))
    terms = {}
    if all(isinstance(x.get(k), (int, float)) for x in (b, n) for k in ("re_read", "prefill_s", "computed")):
        per_token = b["prefill_s"] / b["computed"]
        terms["re_read_added_s"] = round((n["re_read"] - b["re_read"]) * per_token, 1)
        terms["uncached_saved_s_flat"] = round((b["uncached"] - n["uncached"]) * per_token, 1)
    if all(isinstance(x.get("model_s"), (int, float)) for x in (b, n)) and b.get("prefill_s"):
        ratio = b["prefill_s"] / b["model_s"]
        expected = n["model_s"] * ratio
        terms["depth_model_saved_s"] = round((b["model_s"] - n["model_s"]) * ratio, 1)
        if "uncached_saved_s_flat" in terms:
            terms["depth_mix_s"] = round(terms["uncached_saved_s_flat"] - terms["depth_model_saved_s"], 1)
        terms["excess_over_depth_model_s"] = round(n["prefill_s"] - expected, 1) if n.get("prefill_s") else None
    if isinstance(b.get("prefill_s"), (int, float)) and isinstance(n.get("prefill_s"), (int, float)):
        terms["prefill_change_s"] = round(n["prefill_s"] - b["prefill_s"], 1)
    out["terms"] = terms
    # the flat saving splits into the depth mix (the tokens saved were cheaper than the average) and what the depth
    # model still expected; the prefill change misses that by the excess, of which re-reads explain re_read_added_s
    eaters = {k: v for k, v in terms.items() if k in ("depth_mix_s", "excess_over_depth_model_s")
              and isinstance(v, (int, float)) and v > 0}
    out["ate_the_gain"] = max(eaters, key=eaters.get) if eaters else "not measured"
    if out["ate_the_gain"] == "excess_over_depth_model_s" and isinstance(terms.get("re_read_added_s"), (int, float)):
        out["excess_explained_by_re_read_s"] = terms["re_read_added_s"]
    return out
